"""Free 3D generation on public Hugging Face Spaces (Gradio). Runs as its own process, because gradio_client blocks and
cannot be cancelled: `python -m app.providers.hf_space '<json>'` with src, dst, view, model and seed.

The token comes through the environment (HF_TOKEN), never through the arguments, which other users can list. The last
stdout line is the result, lines with a stage are progress: the same contract as the local worker. A Space belongs to
somebody else: it can change, sleep or stop, and what it returns is treated as untrusted.
"""

import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import httpx

from ..config import Config
from ..errors import AppError
from .http import MAX_IMAGE, client, upstream_error

# Tried 2026-12-31: trellis works with a free account (120 s of its 5 minutes a day), trellis2 asks for 360 s, which only a
# PRO account may use, TripoSG says it runs but every calculation fails, TripoSR does not start.
SPACES = {
    "trellis": "trellis-community/TRELLIS",
    "trellis2": "microsoft/TRELLIS.2",
    "triposg": "VAST-AI/TripoSG",
    "triposr": "stabilityai/TripoSR",
}
UP = {"RUNNING", "RUNNING_BUILDING", "RUNNING_APP_STARTING", "SLEEPING"}  # a sleeping Space wakes on the first call
MAX_MODEL = 250 * 1024 * 1024
WAIT = 15 * 60  # queue and calculation together
FACES = 200_000


class Status:
    """Which Spaces answer. Asked only when the user looks at this choice, and remembered for five minutes."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._at, self._value = 0.0, {}

    async def get(self) -> dict[str, bool | None]:
        """True = up, False = down, None = unknown (Hugging Face did not answer)."""
        if self._at and time.monotonic() - self._at < 300:
            return self._value
        value: dict[str, bool | None] = {}
        async with client(8) as http:
            for name, space in SPACES.items():
                try:
                    r = await http.get(f"{self.cfg.hf_url}/api/spaces/{space}")
                    value[name] = r.json()["runtime"]["stage"] in UP if r.status_code == 200 else None
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    value[name] = None
        self._at, self._value = time.monotonic(), value
        return value


async def check_key(cfg: Config, token: str) -> None:
    """Free request that proves the token works."""
    try:
        async with client(15) as http:
            r = await http.get(f"{cfg.hf_url}/api/whoami-v2", headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError as e:
        raise AppError("ai_unreachable", status=502) from e
    if r.status_code in (401, 403):
        raise AppError("ai_bad_key")
    if r.status_code != 200:
        raise upstream_error(r, token)


class Problem(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail


def explain(e: Exception, token: str) -> Problem:
    text = re.sub(r"https?://\S+", "", str(e))
    text = " ".join(text.split())
    text = (text.replace(token, "***") if token else text)[:200]
    low = text.lower()
    if "zerogpu" in low or "gpu duration" in low or "quota" in low:
        return Problem("hf_quota", text)
    if "queue is full" in low or "too many" in low or "429" in low:
        return Problem("ai_busy", text)
    if "401" in low or "invalid username or password" in low:
        return Problem("ai_bad_key")
    return Problem("hf_failed", text)


def run(task: dict, stage) -> dict:
    from gradio_client import Client, handle_file

    token = os.environ.get("HF_TOKEN", "")
    folder = Path(tempfile.mkdtemp(prefix="hf-", dir=Path(task["dst"]).parent))
    try:
        stage("waiting")
        space = Client(
            SPACES[task["model"]],
            token=token or None,
            verbose=False,
            analytics_enabled=False,
            download_files=str(folder),
        )
        end = time.monotonic() + WAIT

        def call(*args, api_name: str):
            job = space.submit(*args, api_name=api_name)
            return job.result(timeout=max(1, end - time.monotonic()))

        picture = handle_file(task["src"])
        if task["model"] != "triposr":
            call(api_name="/start_session")  # makes the folder that the Space writes to
        if task["model"] == "trellis":
            view = call(picture, api_name="/preprocess_image")
            stage("generating")
            options = (task["seed"], 7.5, 12, 3.0, 12, "stochastic", 0.9, 1024)
            model = call(handle_file(view), [], *options, api_name="/generate_and_extract_glb")[2]
        elif task["model"] == "trellis2":
            view = call(picture, api_name="/preprocess_image")
            stage("generating")
            model = call(handle_file(view), task["seed"], api_name="/generate_glb")
        elif task["model"] == "triposg":
            view = call(picture, api_name="/run_segmentation")
            stage("generating")
            model = call(handle_file(view), task["seed"], 50, 7.0, True, FACES, api_name="/image_to_3d")
        else:
            view = call(picture, True, 0.85, api_name="/preprocess")
            stage("generating")
            model = call(handle_file(view), 256, api_name="/generate")[1]
        stage("downloading")
        for source, target, limit in ((view, task["view"], MAX_IMAGE), (model, task["dst"], MAX_MODEL)):
            if Path(source).stat().st_size > limit:
                raise Problem("ai_too_large")
            shutil.move(source, target)
        with open(task["dst"], "rb") as f:
            if f.read(4) != b"glTF":
                raise Problem("ai_unexpected", "not a GLB file")
        return {}
    except Problem:
        raise
    except TimeoutError as e:
        raise Problem("ai_timeout") from e
    except Exception as e:
        raise explain(e, token) from e
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        stats = run(json.loads(sys.argv[1]), lambda s: print(json.dumps({"stage": s}), flush=True))
        print(json.dumps({"ok": True, "stats": stats}), flush=True)
    except Problem as e:
        if e.code in ("hf_failed", "ai_unexpected"):
            traceback.print_exc()
        print(json.dumps({"ok": False, "code": e.code, "detail": e.detail}), flush=True)


if __name__ == "__main__":
    main()
