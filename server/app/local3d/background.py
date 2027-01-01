"""Cuts the subject out of the picture with IS-Net (Apache 2.0, about 180 MB, runs on the processor)."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def predict(image: Image.Image, weights: Path) -> np.ndarray:
    import onnxruntime

    small = np.asarray(image.resize((1024, 1024), Image.Resampling.LANCZOS), np.float32)
    x = (small / max(small.max(), 1e-6) - 0.5).transpose(2, 0, 1)[None]
    session = onnxruntime.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
    out = session.run(None, {session.get_inputs()[0].name: x})[0][0, 0]
    out = (out - out.min()) / max(float(np.ptp(out)), 1e-6)
    mask = Image.fromarray((out * 255).astype(np.uint8)).resize(image.size, Image.Resampling.LANCZOS)
    return np.asarray(mask) > 127


def clean(mask: np.ndarray) -> np.ndarray:
    """Keeps the parts that matter: dust below 2 % of the largest part goes away."""
    label, count = ndimage.label(mask)
    if not count:
        raise ValueError("no_subject")
    size = np.bincount(label.ravel())
    size[0] = 0
    if size.max() < 0.005 * mask.size:
        raise ValueError("no_subject")
    return (size >= 0.02 * size.max())[label]


def square(
    image: Image.Image, mask: np.ndarray, padding: float = 0.1, fill: int = 255
) -> tuple[Image.Image, np.ndarray]:
    """Plain background, subject centred with a margin. By default white with 10 %: how TripoSG was trained."""
    y, x = np.nonzero(mask)
    top, left, bottom, right = y.min(), x.min(), y.max() + 1, x.max() + 1
    h, w = bottom - top, right - left
    side = int(max(h, w) * (1 + 2 * padding))
    rgb = np.where(mask[..., None], np.asarray(image), fill)[top:bottom, left:right].astype(np.uint8)
    canvas = np.full((side, side, 3), fill, np.uint8)
    cut = np.zeros((side, side), bool)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy : oy + h, ox : ox + w] = rgb
    cut[oy : oy + h, ox : ox + w] = mask[top:bottom, left:right]
    return Image.fromarray(canvas), cut
