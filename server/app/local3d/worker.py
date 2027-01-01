"""Makes a 3D model on this computer's graphics card. Runs in its own process, so all memory is returned afterwards.

Usage: python -m app.local3d.worker '<json>'. Writes progress lines {"stage": ..., "percent": ...} and last
{"ok": true, "stats": {...}} or {"ok": false, "code": "...", "detail": "..."}. Details and timings go to stderr.
"""

import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

KNOWN = {"gpu_missing", "gpu_memory", "gpu_numbers", "download_failed", "disk_full", "no_subject", "empty_model"}
NEEDS_GB = {"triposr": 2.5, "triposg": 4.0}  # free graphics memory
BACK_FITS = 0.7  # below this the picture from behind shows another pose
log = logging.getLogger("local3d")


class Problem(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail


def say(**line) -> None:
    print(json.dumps(line), flush=True)


def reporter():
    last = [None, 0.0]

    def progress(stage: str, share: float) -> None:
        line = (stage, int(share * 100))
        if line != last[0] and (last[0] is None or stage != last[0][0] or time.monotonic() - last[1] > 0.5):
            last[:] = [line, time.monotonic()]
            say(stage=stage, percent=line[1])

    return progress


def models_folder() -> Path:
    return Path(os.environ.get("MODELS_DIR") or Path(__file__).resolve().parents[2] / "models")


def fetched(download):
    import httpx

    try:
        return download()
    except (httpx.HTTPError, OSError) as e:
        raise Problem("download_failed", type(e).__name__) from e


def pick_device(needs_gb: float) -> str:
    import torch

    wanted = os.environ.get("LOCAL_3D_DEVICE", "cuda")
    if wanted == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        raise Problem("gpu_missing", f"torch {torch.__version__}")
    free, total = (b / 2**30 for b in torch.cuda.mem_get_info())
    log.info("%s, %.1f of %.1f GB free, torch %s", torch.cuda.get_device_name(0), free, total, torch.__version__)
    limit = float(os.environ.get("LOCAL_3D_MAX_GB") or 0)
    if limit:  # for a card that other programs depend on
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total))
        free = min(free, limit)
    if free < needs_gb:
        raise Problem("gpu_memory", f"{free:.1f} / {needs_gb:.0f} GB")
    return "cuda"


def run(task: dict, progress) -> dict:
    import numpy as np
    import trimesh
    from PIL import Image

    from ..mesh.prepare import repair, simplify_solid
    from . import background, paint, weights

    start = time.monotonic()
    engine = task.get("model", "triposr")
    device = pick_device(NEEDS_GB[engine])
    folder = models_folder()
    progress("fetching", 0)
    cutout = fetched(lambda: weights.cutout(folder))
    model = fetched(lambda: weights.model(folder, weights.SHAPE[engine], lambda p: progress("fetching", p)))

    picture = Image.open(task["src"]).convert("RGB")
    raw = background.clean(background.predict(picture, cutout))
    view, mask = background.square(picture, raw)
    if os.environ.get("LOCAL_3D_KEEP_VIEW"):
        view.save(Path(task["dst"]).with_suffix(".view.png"))

    from .gpu import Timer

    Timer.peak_gb = 0.0  # the run's peak graphics memory is the largest of the parts (see Timer)
    if engine == "triposg":
        from .shape import generate

        verts, faces = generate(view, model, device, task["steps"], task["cells"], task["seed"], progress)
    else:
        from .shape_sr import generate

        verts, faces = generate(picture, raw, model, device, task["cells"], progress)
    progress("finishing", 0)
    mesh = repair(trimesh.Trimesh(verts, faces, process=False))
    found = len(mesh.faces)
    mesh = simplify_solid(mesh, 300_000)
    turn, overlap, unturned = paint.orient(mesh, mask)
    log.info("outline match %.2f (unturned %.2f), turn %s", overlap, unturned, turn.astype(int).tolist())
    mesh = trimesh.Trimesh(mesh.vertices @ turn.T, mesh.faces, process=False)
    progress("finishing", 0.6)
    back_used = False
    if task["colour"]:
        back = None
        if task.get("back"):
            behind = Image.open(task["back"]).convert("RGB")
            try:
                back = background.square(behind, background.clean(background.predict(behind, cutout)))
                fit = paint.back_fits(mask, back[1])
                back_used = fit >= BACK_FITS
            except ValueError:  # nothing found in the picture
                fit = 0.0
            log.info("picture from behind: outline match %.2f, %s", fit, "used" if back_used else "not used")
        rgba = paint.paint(mesh, view, mask, back if back_used else None)
    else:
        rgba = np.tile(np.array([200, 200, 200, 255], np.uint8), (len(mesh.vertices), 1))
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=rgba)
    mesh.export(task["dst"], file_type="glb")
    seconds = round(time.monotonic() - start, 1)
    log.info("done in %.1f s, %d faces found, %d kept", seconds, found, len(mesh.faces))
    stats = {"seconds": seconds, "outline_match": round(overlap, 3), "back_used": back_used}
    if device == "cuda":
        stats["peak_gb"] = round(Timer.peak_gb, 2)
    return stats


def answer(run) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stderr)
    try:
        say(ok=True, stats=run(json.loads(sys.argv[1]), reporter()))
    except Exception as e:
        traceback.print_exc()
        code, detail = getattr(e, "code", str(e)), getattr(e, "detail", "")
        if type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower():
            code, detail = "gpu_memory", ""
        elif isinstance(e, MemoryError):
            code, detail = "ram_full", ""
        elif code not in KNOWN:
            code, detail = "local3d_failed", type(e).__name__
        say(ok=False, code=code, detail=detail)


if __name__ == "__main__":
    answer(run)
