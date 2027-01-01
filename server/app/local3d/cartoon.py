"""Redraws a picture on this computer's graphics card. Same protocol as worker.py.

Usage: python -m app.local3d.cartoon '{"src": ..., "dst": ..., "prompt": ..., "seed": ...}'
"""

import logging
import os
import time
from pathlib import Path

from .worker import answer, fetched, models_folder, pick_device

log = logging.getLogger("local3d")
NEEDS_GB = 5.0  # free graphics memory for the fast way
LOW_GB = 2.5  # and for the slower way that keeps less on the card (redraw.py `low`)
LOW_SIZE = 768  # the picture is made smaller too: the 3D engine that fits on such a card reads 512 px


def run(task: dict, progress) -> dict:
    from PIL import Image

    from . import weights

    start = time.monotonic()
    device = pick_device(LOW_GB)
    progress("fetching", 0)
    model = fetched(lambda: weights.model(models_folder(), weights.QWEN_IMAGE, lambda p: progress("fetching", p)))

    from .redraw import redraw, room

    low = device == "cuda" and room(device) < NEEDS_GB * 2**30
    log.info("%s", "little graphics memory: slower way" if low else "normal way")

    pictures = [Image.open(path).convert("RGB") for path in (task["src"], task.get("pose")) if path]
    size = int(os.environ.get("LOCAL_IMAGE_SIZE") or (LOW_SIZE if low else 1024))
    result = redraw(pictures, task["prompt"], model, device, task["seed"], size, progress, task.get("ratio"), low)
    if result.mode == "RGBA":
        result = Image.alpha_composite(Image.new("RGBA", result.size, "white"), result)
    result.convert("RGB").save(Path(task["dst"]), "PNG")
    stats = {"seconds": round(time.monotonic() - start, 1)}
    if device == "cuda":
        import torch

        stats["peak_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return stats


if __name__ == "__main__":
    answer(run)
