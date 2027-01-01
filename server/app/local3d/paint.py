"""Paints a shape with the colours of the picture it was made from. The front is exact. The back comes from a second
picture when there is one. Everything that no picture shows is filled in from its surroundings.

Shapes are y up with the front towards +z, as in glTF.
"""

import itertools

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

GRID = 96


def _outline(points: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Filled front view, scaled to its bounding box with the proportions kept."""
    p = points[:, :2] - points[:, :2].min(0)
    p = p / max(p.max(), 1e-9) * (grid - 1)
    p += (grid - 1 - p.max(0)) / 2
    out = np.zeros((grid, grid), bool)
    i = np.round(p).astype(int)
    out[grid - 1 - i[:, 1], i[:, 0]] = True
    return ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(out, 3), iterations=2))[3:-3, 3:-3]


def _picture_outline(mask: np.ndarray) -> np.ndarray:
    y, x = np.nonzero(mask)
    return _outline(np.c_[x, -y].astype(float))


def rotations() -> list[np.ndarray]:
    out = []
    for order in itertools.permutations(range(3)):
        for sign in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), order] = sign
            if np.linalg.det(m) > 0:
                out.append(m)
    return sorted(out, key=lambda m: -np.trace(m))  # unturned first


def orient(mesh: trimesh.Trimesh, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """The turn that makes the shape's outline match the picture: (rotation, overlap, overlap without turning).

    A front and a back view have mirrored outlines, so a symmetric figure cannot be told apart. The shape is therefore
    only turned when that is clearly better.
    """
    points = trimesh.sample.sample_surface(mesh, 60_000, seed=1)[0]
    target = _picture_outline(mask)

    def overlap(m: np.ndarray) -> float:
        o = _outline(points @ m.T)
        return float((o & target).sum() / max((o | target).sum(), 1))

    options = rotations()
    scores = [overlap(m) for m in options]
    best = int(np.argmax(scores))
    if scores[best] < scores[0] + 0.08:
        best = 0
    return options[best], scores[best], scores[0]


def back_fits(mask: np.ndarray, back: np.ndarray) -> float:
    """How well the outline from behind matches the mirrored outline from the front, 0 to 1."""
    a, b = _picture_outline(mask[:, ::-1]), _picture_outline(back)
    return float((a & b).sum() / max((a | b).sum(), 1))


def _look(mesh: trimesh.Trimesh, points: np.ndarray, image: Image.Image, mask: np.ndarray, side: int):
    """Colour per vertex as seen from the front (side 1) or from behind (side -1), and which vertices are in view."""
    rgb = np.asarray(image.convert("RGB"))
    # Pixels at the outline are mixed with the background: take the nearest one a little further in.
    inside = ndimage.binary_erosion(mask, iterations=max(1, round(mask.shape[0] / 300)))
    if not inside.any():
        inside = mask
    near = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    y, x = np.nonzero(mask)
    turn = np.array([side, 1, side])  # half a turn around the vertical axis
    v, n, points = mesh.vertices * turn, mesh.vertex_normals * turn, points * turn
    lo, size = v.min(0), np.maximum(np.ptp(v, axis=0), 1e-9)
    px = np.round(x.min() + (v[:, 0] - lo[0]) / size[0] * np.ptp(x)).astype(int)
    py = np.round(y.max() - (v[:, 1] - lo[1]) / size[1] * np.ptp(y)).astype(int)
    colour = rgb[near[0][py, px], near[1][py, px]].astype(np.float64)

    # In view: facing us, and nothing nearer to us at the same spot.
    cells = 384
    scale = (cells - 1) / size[:2].max()

    def cell(p: np.ndarray) -> np.ndarray:
        i = np.round((p[:, :2] - lo[:2]) * scale).astype(int)
        return i[:, 0] * cells + i[:, 1]

    depth = np.full(cells * cells, -np.inf)
    np.maximum.at(depth, cell(points), points[:, 2])
    return colour, (n[:, 2] > 0.2) & (v[:, 2] > depth[cell(v)] - 0.03 * size.max())


def paint(mesh: trimesh.Trimesh, image: Image.Image, mask: np.ndarray, back=None) -> np.ndarray:
    """RGBA per vertex. `back` is (picture, mask) of the same figure from behind."""
    points, _ = trimesh.sample.sample_surface(mesh, 1_500_000, seed=1)
    v, size = mesh.vertices, np.ptp(mesh.vertices, axis=0).max()
    colour, seen = _look(mesh, points, image, mask, 1)
    if back:
        behind, visible = _look(mesh, points, *back, -1)
        colour[visible] = behind[visible]
        seen |= visible
    if not seen.any():
        seen[:] = True
    hidden = np.nonzero(~seen)[0]
    if len(hidden):
        # Fill in from many seen points around, so that single whiskers or stripes do not smear over the back.
        source = np.nonzero(seen)[0]
        source = source[:: max(1, len(source) // 40_000)]
        k = min(48, len(source))
        dist, index = cKDTree(v[source]).query(v[hidden], k=k)
        dist, index = dist.reshape(len(hidden), k), index.reshape(len(hidden), k)
        weight = 1 / (dist + 0.02 * size) ** 2
        colour[hidden] = (colour[source][index] * weight[..., None]).sum(1) / weight.sum(1)[:, None]
    return np.c_[np.round(colour), np.full(len(v), 255)].astype(np.uint8)
