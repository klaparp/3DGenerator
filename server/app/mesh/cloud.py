"""Colours for a shape that a cloud service returned grey, from the cut-out picture it was made from."""

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from ..local3d import paint as painter
from .prepare import repair


def cutout(view: Image.Image) -> np.ndarray:
    """The subject in a picture on plain white. White parts inside it belong to the subject."""
    mask = np.asarray(view.convert("RGB")).min(axis=2) < 246
    parts, n = ndimage.label(ndimage.binary_fill_holes(mask))
    if not n:
        raise ValueError("empty_model")
    sizes = np.bincount(parts.ravel())[1:]
    return np.isin(parts, np.nonzero(sizes >= sizes.max() * 0.02)[0] + 1)


def paint(path: str, view_path: str) -> dict:
    mesh = repair(trimesh.load(path, file_type="glb").to_geometry())
    view = Image.open(view_path).convert("RGB")
    mask = cutout(view)
    turn, overlap, _ = painter.orient(mesh, mask)
    mesh = trimesh.Trimesh(mesh.vertices @ turn.T, mesh.faces, process=False)
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=painter.paint(mesh, view, mask))
    mesh.export(path, file_type="glb")
    return {"outline_match": round(overlap, 3)}
