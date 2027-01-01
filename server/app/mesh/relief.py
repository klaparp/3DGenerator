"""Free local engine: a flat plate whose height follows the brightness of the picture. Not a full figure."""

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

GRID = 220  # samples along the longest side: 0.45 mm apart at 100 mm, and always below 200 000 faces


def build(path: str, depth: float = 0.08, invert: bool = False) -> trimesh.Trimesh:
    """Longest side = 1, y up (glTF), relief on top. `depth` is relief height relative to the longest side."""
    img = Image.open(path).convert("RGBA")
    img.thumbnail((GRID, GRID), Image.Resampling.LANCZOS)
    rgba = np.asarray(img, dtype=float) / 255
    alpha = rgba[..., 3]
    lum = rgba[..., :3] @ [0.2126, 0.7152, 0.0722]
    visible = lum[alpha > 0.5]
    lo, hi = np.percentile(visible, [1, 99]) if visible.size else (0, 1)
    z = np.clip((lum - lo) / max(hi - lo, 1e-3), 0, 1)
    z = ndimage.gaussian_filter((1 - z if invert else z) * alpha, 1.0)
    h, w = z.shape
    step = 1 / (max(h, w) - 1)
    plate = max(0.02, depth * 0.3)

    row, col = np.mgrid[0:h, 0:w]
    x, zz = (col - (w - 1) / 2) * step, (row - (h - 1) / 2) * step
    top = np.stack([x, plate + z * depth, zz], -1).reshape(-1, 3)
    bottom = np.stack([x, np.zeros_like(x), zz], -1).reshape(-1, 3)
    n = h * w
    i = (row * w + col)[:-1, :-1].ravel()
    a, b, c, d = i, i + 1, i + w, i + w + 1
    up = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    idx = np.arange(n).reshape(h, w)
    # Border walked counter-clockwise seen from above, so that the walls face outwards.
    ring = np.concatenate([idx[:-1, 0], idx[-1, :-1], idx[:0:-1, -1], idx[0, :0:-1]])
    nxt = np.roll(ring, -1)
    walls = np.concatenate([np.stack([ring, ring + n, nxt], 1), np.stack([nxt, ring + n, nxt + n], 1)])
    faces = np.concatenate([up, up[:, ::-1] + n, walls])
    colour = (np.where(alpha[..., None] > 0.5, rgba[..., :3], 1) * 255).astype(np.uint8).reshape(-1, 3)
    colour = np.concatenate([colour, colour])
    colour = np.c_[colour, np.full(len(colour), 255, np.uint8)]
    return trimesh.Trimesh(np.concatenate([top, bottom]), faces, vertex_colors=colour, process=False)
