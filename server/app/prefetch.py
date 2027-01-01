"""Downloads the large model files up front, so the first local cartoon / 3D job does not wait for a multi-GB download.

Only the fixed files from app/local3d/weights.py: the cutout model + TripoSR and TripoSG (for local 3D) and, when the local
cartoon engine is enabled, the cartoon model. Downloading needs no graphics card, it just fills MODELS_DIR. The run
is a single background task whose progress the Settings page polls. The packages themselves are already installed by
portable/start.py (uv sync) before the app starts, so "download everything" here means the model files.
"""

import asyncio
import logging

from .config import Config
from .local3d import weights
from .local3d.worker import models_folder

log = logging.getLogger("uvicorn.error")


class Prefetch:
    """One background download at a time. Errors never affect the rest of the app."""

    def __init__(self, cfg: Config, busy, triposg: bool = True):
        self.cfg = cfg
        self.triposg = triposg  # False: the card cannot run it, so it is not downloaded
        self.busy = busy  # () -> bool: a local model/cartoon job is queued or running (they download the same files)
        self.stage: str | None = None  # None | cutout | model3d | cartoon
        self.percent = 0
        self.error: str | None = None
        self.done = False
        self.tasks: set[asyncio.Task] = set()

    @property
    def available(self) -> bool:
        return bool(self.cfg.local_3d or self.cfg.local_cartoon)

    def view(self) -> dict:
        return {
            "available": self.available,
            "running": bool(self.tasks),
            "stage": self.stage,
            "percent": self.percent,
            "error": self.error,
            "done": self.done,
        }

    def start(self) -> None:
        if self.tasks:
            return  # already downloading
        self.error, self.done, self.percent, self.stage = None, False, 0, None
        task = asyncio.create_task(self._run())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def stop(self) -> None:
        for t in list(self.tasks):
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def _run(self) -> None:
        try:
            await asyncio.to_thread(self._download)
            self.stage, self.percent, self.done = None, 100, True
        except asyncio.CancelledError:
            self.stage = None
            raise
        except ValueError as e:  # weights.* raises ValueError("disk_full" / "download_failed")
            self.error, self.stage = str(e) if str(e) in ("disk_full", "download_failed") else "download_failed", None
            log.info("prefetch stopped: %s", self.error)
        except Exception:
            self.error, self.stage = "download_failed", None
            log.info("prefetch failed (the app is unaffected)", exc_info=True)

    def _download(self) -> None:
        folder = models_folder()
        if self.cfg.local_3d:
            self.stage, self.percent = "cutout", 0
            weights.cutout(folder)
            self.stage, self.percent = "model3d", 0
            for which in (weights.TRIPOSR, *([weights.TRIPOSG] if self.triposg else [])):  # default first
                self.percent = 0
                weights.model(folder, which, lambda p: setattr(self, "percent", int(p * 100)))
        if self.cfg.local_cartoon:
            self.stage, self.percent = "cartoon", 0
            weights.model(folder, weights.QWEN_IMAGE, lambda p: setattr(self, "percent", int(p * 100)))
