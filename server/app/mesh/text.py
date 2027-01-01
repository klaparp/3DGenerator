"""Raised text for the base plate (a trophy-style nameplate).

No font-outline/triangulation dependency (the portable build has no fonttools/shapely): PIL rasterises the text, the
raster becomes a thin voxel slab, and marching cubes turns that into a watertight mesh. The result is oriented so it can
be unioned onto the FRONT face of the base (text stands out in -Y, up is +Z).
"""

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).resolve().parent.parent / "data" / "label.ttf"
RENDER_PX = 96  # font size for the raster; enough for crisp letters at base scale, few enough faces to union quickly


def label_mesh(
    text: str, width_mm: float, height_mm: float, depth_mm: float = 0.8, font_path: Path | None = None
) -> trimesh.Trimesh | None:
    """A watertight mesh of `text`, fitted inside width_mm x height_mm, `depth_mm` thick.

    Coordinates: X across the text (centred on 0), Z up (bottom at 0), the slab in -depth_mm..0 on Y so a translate to the
    base's front plane makes it stand out in -Y. Returns None for empty text or an empty raster.
    """
    text = " ".join((text or "").split())  # collapse/strip whitespace; never a blank sign
    if not text or width_mm <= 0 or height_mm <= 0:
        return None
    font = ImageFont.truetype(str(font_path or FONT), RENDER_PX)
    probe = ImageDraw.Draw(Image.new("L", (16, 16)))
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font)
    tw, th = max(1, right - left), max(1, bottom - top)
    pad = max(2, RENDER_PX // 12)
    img = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
    ImageDraw.Draw(img).text((pad - left, pad - top), text, fill=255, font=font)
    mask = np.asarray(img) >= 128  # (rows=image Y, cols=image X)
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h_px, w_px = mask.shape
    mm_per_px = min(width_mm / w_px, height_mm / h_px)
    if mm_per_px <= 0:
        return None
    depth_px = max(2, round(depth_mm / mm_per_px))
    # Volume axes already in target order: axis0 = X (image cols), axis1 = Z (image rows flipped so text is upright),
    # axis2 = depth. Pad by one cell on every side so marching cubes closes all faces.
    plane = np.flip(mask.T, axis=1)  # (w_px, h_px): [x, z], z=0 at the bottom
    vol = np.zeros((w_px + 2, h_px + 2, depth_px + 2), bool)
    vol[1:-1, 1:-1, 1:-1] = plane[:, :, None]
    mesh = trimesh.voxel.ops.matrix_to_marching_cubes(vol, pitch=mm_per_px)
    if mesh.is_empty or not len(mesh.faces):
        return None
    v = mesh.vertices
    # matrix_to_marching_cubes maps index (i,j,k) -> (i,j,k)*pitch, i.e. mesh (x,y,z) = (X, Z, depth).
    # Base coordinates: base_x = X, base_z = Z, base_y = -depth (so the text stands out in -Y).
    out = trimesh.Trimesh(np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]), mesh.faces, process=True)
    lo, hi = out.bounds
    # Centre on X, bottom of the text at z = 0, the slab in -depth..0 on Y (back face at y = 0).
    out.apply_translation([-(lo[0] + hi[0]) / 2, -hi[1], -lo[2]])
    return out
