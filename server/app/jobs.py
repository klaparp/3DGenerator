"""Background jobs: cartoon (paid or LAN), model (paid AI or free relief) and print (local mesh work).

Rules for paid work: a request leaves this server at most once. After a restart a 3D job continues from its saved
remote id; paid work that was interrupted before an id was saved is marked failed instead of being ordered again.
"""

import asyncio
import contextlib
import io
import json
import logging
import os
import secrets
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import httpx
from PIL import Image

from . import dog, images, pose, styles
from .config import Config
from .db import Db, new_id, now
from .errors import AppError
from .keys import KeyStore
from .providers import cloudflare, openai_compat, xai
from .providers.openrouter import OpenRouter
from .store import Store

log = logging.getLogger("jobs")
DEFAULT_PRINT = {"size_mm": 100.0, "base": "none", "base_mm": 3.0, "base_colour": True, "label": "", "level": True, "max_faces": 200_000,
                 "solid": "auto", "drop_loose": True, "colours": 0, "smooth": "normal", "palette": "clean", "replace": []}  # fmt: skip
REMOTE_LIMIT = 45 * 60  # OpenRouter gives up after 30 minutes
MESH_TIMEOUT = 600
LOCAL_TIMEOUT = 12 * 3600  # the first run downloads 8 GB (3D) or 32 GB (cartoon)
QUALITY = {  # local 3D; the mesh grid ends up twice as fine as `cells`
    "triposr": {"fast": {"cells": 64}, "normal": {"cells": 128}},
    "triposg": {"fast": {"steps": 25, "cells": 128}, "normal": {"steps": 50, "cells": 256}},
}
HF_TIMEOUT = 20 * 60
# Nothing was ordered. The free description comes before the paid picture.
REFUSED = {"ai_bad_key", "ai_no_credit", "ai_refused", "ai_busy", "ai_rejected", "describe_failed", "cf_account"}


class Jobs:
    def __init__(self, cfg: Config, db: Db, store: Store, router: OpenRouter, keys: dict[str, KeyStore]):
        self.cfg, self.db, self.store, self.router, self.keys = cfg, db, store, router, keys
        self.slots = {"cartoon": asyncio.Semaphore(2), "model": asyncio.Semaphore(3), "print": asyncio.Semaphore(1)}
        self.mesh_slot = asyncio.Semaphore(1)
        self.tasks: dict[str, asyncio.Task] = {}

    def resume(self) -> None:
        for job in self.db.all("SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY created_at"):
            p = json.loads(job["params"])
            # A local run that was cut short may have hung the computer: the user decides whether to try again.
            external = job["type"] == "cartoon" or (job["type"] == "model" and p["engine"] in ("ai", "local", "hf"))
            if job["status"] == "running" and external and not job["remote_id"]:
                self._finish(job["id"], "failed", error_code="interrupted")
            else:
                self.start(job["id"])

    def start(self, job_id: str) -> None:
        if job_id not in self.tasks:
            task = self.tasks[job_id] = asyncio.create_task(self._run(job_id))
            task.add_done_callback(lambda _: self.tasks.pop(job_id, None))

    async def stop(self) -> None:
        tasks = list(self.tasks.values())
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _update(self, job_id: str, **values) -> None:
        sets = ", ".join(f"{k}=?" for k in values)
        self.db.run(f"UPDATE jobs SET {sets} WHERE id=?", *values.values(), job_id)

    def _finish(self, job_id: str, status: str, **values) -> None:
        self._update(job_id, status=status, stage=None, finished_at=now(), **values)

    async def _run(self, job_id: str) -> None:
        job = self.db.one("SELECT * FROM jobs WHERE id=?", job_id)
        if not job:
            return
        try:
            async with self.slots[job["type"]]:
                self._update(job_id, status="running", started_at=job["started_at"] or now())
                result = await getattr(self, f"_{job['type']}")(job, json.loads(job["params"]))
                self._finish(job_id, "done", result_id=result)
        except asyncio.CancelledError:
            raise  # shutdown: the row keeps its state and resume() decides
        except AppError as e:
            log.warning("job %s (%s) failed: %s", job_id, job["type"], e.code)
            if e.code in REFUSED and not self.db.one("SELECT remote_id r FROM jobs WHERE id=?", job_id)["r"]:
                self.db.run("DELETE FROM paid_calls WHERE job_id=?", job_id)  # nothing was ordered: give the slot back
            self._finish(job_id, "failed", error_code=e.code, error_detail=e.detail)
        except httpx.TimeoutException:
            self._finish(job_id, "failed", error_code="ai_timeout")
        except httpx.HTTPError as e:
            self._finish(job_id, "failed", error_code="ai_unreachable", error_detail=type(e).__name__)
        except Exception as e:
            log.error("job %s (%s) crashed: %s", job_id, job["type"], type(e).__name__, exc_info=True)
            self._finish(job_id, "failed", error_code="internal")

    def _image(self, project_id: str, image_id: str) -> tuple[bytes, str]:
        row = self.db.one("SELECT mime FROM images WHERE id=? AND project_id=?", image_id, project_id)
        if not row:
            raise AppError("not_found", status=404)
        return self.store.path(project_id, image_id, ".img").read_bytes(), row["mime"]

    def save_image(self, project_id: str, data: bytes, kind: str, style: str | None = None) -> str:
        clean, mime, w, h = images.normalise(data)
        image_id = new_id()
        self.store.path(project_id, image_id, ".img").write_bytes(clean)
        self.store.path(project_id, image_id, ".thumb").write_bytes(images.thumbnail(clean))
        self.db.insert(
            "images",
            dict(
                id=image_id,
                project_id=project_id,
                kind=kind,
                style=style,
                mime=mime,
                width=w,
                height=h,
                created_at=now(),
            ),
        )
        return image_id

    async def _cartoon(self, job: dict, p: dict) -> str:
        data, mime = self._image(job["project_id"], p["image_id"])
        if p["provider"] == "gpu":
            return await self._local_cartoon(job, p)
        stick, ratio, cost = None, "", None
        if p.get("figure"):
            prompt, picture = self._posed(p)
            out = io.BytesIO()
            await asyncio.to_thread(picture.save, out, "PNG")
            stick, ratio = out.getvalue(), "4:3" if picture.width > picture.height else "3:4"
        else:
            prompt = styles.build_prompt(p["style"], p["extra"], p.get("looks"))
        if p.get("describe"):
            self._update(job["id"], stage="describing")
            seen = await self.router.describe(data, mime, p["describe"])
            self._update(job["id"], stage="generating")
            prompt += f" For reference, this is what the subject of picture 1 looks like: {seen}"
        if p["provider"] == "local":
            result = await openai_compat.cartoon(self.cfg, data, mime, prompt)
        elif p["provider"] == "xai":
            result, cost = await xai.cartoon(
                self.cfg, self.keys["xai"], data, mime, prompt, p["model"], stick, ratio
            )  # fmt: skip
        elif p["provider"] == "cloudflare":
            account = self.keys["cloudflare_account"].value
            result = await cloudflare.cartoon(
                self.cfg, account, self.keys["cloudflare"], data, prompt, p["model"], stick
            )  # fmt: skip
        else:
            result, cost = await self.router.cartoon(data, mime, prompt, p["model"], stick, ratio)
        if cost is not None:
            self._update(job["id"], cost_usd=cost)
        return await asyncio.to_thread(self.save_image, job["project_id"], result, "cartoon", p["style"])

    @staticmethod
    def _posed(p: dict) -> tuple[str, Image.Image]:
        """Prompt and stick figure for a whole figure, a human or a dog."""
        figure, looks = p["figure"], p.get("looks")
        if figure.get("kind") == "dog":  # jobs queued before dogs have no kind
            picture = dog.draw(figure["joints"], figure["stance"], figure["proportions"])
            return styles.dog_prompt(p["style"], p["extra"], figure, looks), picture
        picture = pose.draw(figure["joints"], figure["proportions"])
        return styles.figure_prompt(p["style"], p["extra"], figure, looks), picture

    async def _local_cartoon(self, job: dict, p: dict) -> str:
        pid = job["project_id"]
        target, stick = self.store.path(pid, new_id(), ".tmp"), self.store.path(pid, new_id(), ".tmp")
        more = {}
        try:
            if p.get("figure"):
                prompt, picture = self._posed(p)
                await asyncio.to_thread(picture.save, stick, "PNG")
                more = {"pose": str(stick), "ratio": picture.width / picture.height}
            else:
                prompt = styles.local_prompt(p["style"], p["extra"], p.get("looks"))
            stats = await self._redraw(job, p["image_id"], target, prompt, p["seed"], **more)
            if stats.get("peak_gb"):
                self._update(job["id"], peak_gb=stats["peak_gb"])
            return await asyncio.to_thread(self.save_image, pid, target.read_bytes(), "cartoon", p["style"])
        finally:
            target.unlink(missing_ok=True)
            stick.unlink(missing_ok=True)

    async def _redraw(self, job: dict, image_id: str, target: Path, prompt: str, seed: int, **more) -> dict:
        return await self._worker(
            self.cfg.local_cartoon, LOCAL_TIMEOUT, lambda stage: self._update(job["id"], stage=stage),
            src=str(self.store.path(job["project_id"], image_id, ".img")), dst=str(target), prompt=prompt, seed=seed, **more,
        )  # fmt: skip

    async def _back(self, job: dict, image_id: str) -> Path:
        """The figure from behind. Kept with the picture, so that more 3D variants of it do not wait again."""
        path = self.store.path(job["project_id"], image_id, ".back")
        if not path.exists():
            part = path.with_suffix(".tmp")
            try:
                await self._redraw(job, image_id, part, styles.BACK, secrets.randbelow(999_999) + 1)
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
        return path

    async def _model(self, job: dict, p: dict) -> str:
        pid, model_id = job["project_id"], new_id()
        target = self.store.path(pid, model_id, ".glb")
        if p["engine"] == "relief":
            source = self.store.path(pid, p["image_id"], ".img")
            await self._mesh(op="relief", src=str(source), dst=str(target), depth=p["depth"], invert=p["invert"])
        elif p["engine"] == "local":
            source = self.store.path(pid, p["image_id"], ".img")
            back = None
            if p.get("back") and p["colour"] and self.cfg.local_cartoon:
                back = await self._back(job, p["image_id"])
            local = p.get("local_model", "triposg")  # jobs queued before TripoSR existed have no choice stored
            stats = await self._worker(
                self.cfg.local_3d, LOCAL_TIMEOUT, lambda stage: self._update(job["id"], stage=stage),
                src=str(source), dst=str(target), colour=p["colour"], seed=p["seed"], back=back and str(back),
                model=local, **QUALITY[local][p["quality"]],
            )  # fmt: skip
            if stats.get("peak_gb"):  # peak graphics memory of the run, for the usage statistics
                self._update(job["id"], peak_gb=stats["peak_gb"])
            if back and not stats.get("back_used"):
                back.unlink(missing_ok=True)  # did not match: the next try draws a new one
        elif p["engine"] == "hf":
            await self._space_model(job, p, target)
        else:
            target.write_bytes(await self._remote_model(job, p))
        # The local models are told apart, so that the usage statistics and the page can name them.
        engine = p.get("local_model", "triposg") if p["engine"] == "local" else p["engine"]
        if engine == "hf":
            engine = f"hf-{p['cloud_model']}"
        self.db.insert(
            "models",
            dict(id=model_id, project_id=pid, image_id=p["image_id"], engine=engine, created_at=now()),
        )
        # A first print version straight away, so there is always something to look at and download.
        coloured = p["engine"] in ("ai", "hf") or (p["engine"] == "local" and p["colour"])
        params = DEFAULT_PRINT | {"model_id": model_id, "colours": 7 if coloured else 0}
        self.start(self.db.add_job(pid, "print", params, f"auto-{model_id}", None, 0)["id"])
        return model_id

    async def _space_model(self, job: dict, p: dict, target: Path) -> None:
        """A public Hugging Face Space. Free, but someone else's computer: slow, and gone without notice."""
        pid, view = job["project_id"], self.store.path(job["project_id"], new_id(), ".tmp")
        try:
            await self._worker(
                self.cfg.hf_worker, HF_TIMEOUT, lambda stage: self._update(job["id"], stage=stage),
                secret={"HF_TOKEN": self.keys["huggingface"].value, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}, crash="hf_failed",
                src=str(self.store.path(pid, p["image_id"], ".img")), dst=str(target), view=str(view),
                model=p["cloud_model"], seed=p["seed"],
            )  # fmt: skip
            if p["cloud_model"] == "triposg":  # returns a grey shape
                self._update(job["id"], stage="finishing")
                await self._mesh(op="paint", src=str(target), view=str(view))
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        finally:
            view.unlink(missing_ok=True)

    async def _remote_model(self, job: dict, p: dict) -> bytes:
        remote = job["remote_id"]
        if not remote:
            data, mime = self._image(job["project_id"], p["image_id"])
            remote = await self.router.submit_3d(data, mime)
            self._update(job["id"], remote_id=remote)
        deadline = time.monotonic() + REMOTE_LIMIT
        while True:
            try:
                status, cost, error = await self.router.poll_3d(remote)
            except (httpx.HTTPError, AppError) as e:
                if isinstance(e, AppError) and e.code not in ("ai_down", "ai_busy"):
                    raise
                status, cost, error = "unreachable", None, ""
            if status == "completed":
                self._update(job["id"], cost_usd=cost, stage="downloading")
                return await self._download(remote)
            if status in ("failed", "expired"):
                raise AppError("ai_failed", error, 502)
            if time.monotonic() > deadline:
                raise AppError("ai_timeout", status=504)
            if status != "unreachable":
                self._update(job["id"], stage="waiting" if status == "queued" else "generating")
            await asyncio.sleep(self.cfg.poll_seconds)

    async def _download(self, remote: str) -> bytes:
        for attempt in range(4):  # already paid for, and downloading again is free
            try:
                return await self.router.download_3d(remote)
            except (httpx.HTTPError, AppError) as e:
                if attempt == 3 or (isinstance(e, AppError) and e.code not in ("ai_down", "ai_busy", "ai_download")):
                    raise
                await asyncio.sleep(self.cfg.poll_seconds * (attempt + 1))
        raise AssertionError

    async def _print(self, job: dict, p: dict) -> str:
        pid, print_id = job["project_id"], new_id()
        params = {k: v for k, v in p.items() if k != "model_id"}
        source = self.store.path(pid, p["model_id"], ".glb")
        target = self.store.path(pid, print_id)
        paint = str(self.store.path(pid, p["paint"], ".paint")) if p.get("paint") else None
        stats = await self._mesh(op="prepare", src=str(source), dst=str(target), params=params, paint=paint)
        self.db.insert(
            "prints",
            dict(id=print_id, project_id=pid, model_id=p["model_id"], params=json.dumps(params), stats=json.dumps(stats),
                 created_at=now()),
        )  # fmt: skip
        return print_id

    async def _mesh(self, **task) -> dict:
        return await self._worker("app.mesh.worker", MESH_TIMEOUT, None, **task)

    async def _worker(
        self, module: str, limit: float, on_stage: Callable[[str], None] | None,
        secret: dict[str, str] | None = None, crash: str = "", **task,
    ) -> dict:  # fmt: skip
        """Runs one heavy task at a time in its own process. Lines with a stage are progress, the last line is the result.

        With `secret` (environment variables) the process only waits for another computer, so it does not hold up others.
        """
        last, errors = "", deque(maxlen=60)

        async def results(stream) -> None:
            nonlocal last
            async for raw in stream:
                line = raw.decode(errors="replace").strip()
                last = line or last
                if on_stage and line.startswith('{"stage"'):
                    p = json.loads(line)
                    on_stage(f"{p['stage']}:{p['percent']}" if "percent" in p else p["stage"])

        async def messages(stream) -> None:
            async for raw in stream:
                line = raw.decode(errors="replace").rstrip()
                errors.append(line)
                if on_stage and " local3d: " in line:
                    log.info("%s", line)

        async with self.mesh_slot if secret is None else contextlib.nullcontext():
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", module, json.dumps(task),
                cwd=Path(__file__).resolve().parents[1], limit=2**22, env=None if secret is None else os.environ | secret,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )  # fmt: skip
            try:
                async with asyncio.timeout(limit):
                    await asyncio.gather(results(proc.stdout), messages(proc.stderr), proc.wait())
            except TimeoutError as e:
                raise AppError("ai_timeout" if secret is not None else "mesh_timeout") from e
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
        try:
            result = json.loads(last)
            ok = result["ok"]
        except (ValueError, KeyError, TypeError) as e:
            log.error("%s died (exit %s): %s", module, proc.returncode, "\n".join(errors))
            raise AppError(crash or ("local3d_failed" if on_stage else "mesh_failed"), f"exit {proc.returncode}") from e
        if not ok:
            log.error("%s: %s", module, "\n".join(errors))
            raise AppError(result["code"], result.get("detail", ""))
        return result["stats"]
