"""Turns the model's inside/outside function into triangles, looking closely only near the surface."""

from collections.abc import Callable

import numpy as np
from scipy import ndimage
from skimage import measure


def upright(verts: np.ndarray) -> np.ndarray:
    """TripoSR sees the subject from +x with z up and +y to the right. Here: y up, the front towards +z, as paint.py
    expects and as TripoSG answers. A cyclic swap of the axes, so the triangles keep their facing."""
    return verts[:, [1, 2, 0]]


def extract(
    field: Callable[[np.ndarray], np.ndarray],
    bound: float,
    cells: int,
    progress: Callable[[float], None] = lambda _: None,
) -> tuple[np.ndarray, np.ndarray]:
    """`field` maps N x 3 points to values, positive inside. Samples cells^3, then refines to (2 x cells)^3."""
    axis = np.linspace(-bound, bound, cells + 1, dtype=np.float32)
    coarse = np.empty((cells + 1,) * 3, np.float32)
    slab = max(1, (cells + 1) // 32)
    for i in range(0, cells + 1, slab):
        part = axis[i : i + slab]
        grid = np.stack(np.meshgrid(part, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        coarse[i : i + slab] = field(grid).reshape(len(part), cells + 1, cells + 1)
        progress(0.6 * min(1, (i + slab) / (cells + 1)))
    if not (coarse.min() < 0 < coarse.max()):
        raise ValueError("empty_model")
    inside = coarse > 0
    edge = np.ones_like(inside)
    edge[1:-1, 1:-1, 1:-1] = False
    if inside[edge].mean() > 0.5:  # a filled box with the figure as a hole in it
        raise ValueError("empty_model")
    near = ndimage.binary_dilation(inside, np.ones((3, 3, 3)), iterations=2) & ~ndimage.binary_erosion(
        inside, np.ones((3, 3, 3)), iterations=2, border_value=1
    )
    # Nodes that are faint but not inside: thin things such as whiskers can hide between the coarse nodes.
    near |= ndimage.binary_dilation(np.abs(np.tanh(coarse / 2)) < 0.95)

    def double(a: np.ndarray) -> np.ndarray:
        for ax in range(3):
            a = np.repeat(a, 2, axis=ax)
        return a[: 2 * cells + 1, : 2 * cells + 1, : 2 * cells + 1]

    fine, todo = double(coarse), np.flatnonzero(double(near))
    del coarse, inside, near
    fine = np.ascontiguousarray(fine)
    axis = np.linspace(-bound, bound, 2 * cells + 1, dtype=np.float32)
    batch = 400_000
    for i in range(0, len(todo), batch):
        flat = todo[i : i + batch]
        index = np.stack(np.unravel_index(flat, fine.shape), 1)
        fine.reshape(-1)[flat] = field(axis[index])
        progress(0.6 + 0.4 * min(1, (i + batch) / len(todo)))
    fine[[0, -1]] = fine[:, [0, -1]] = fine[:, :, [0, -1]] = np.minimum(fine.min(), -1)  # closed at the edges
    v, f, _, _ = measure.marching_cubes(fine, 0.0)
    return (v / (2 * cells) * 2 - 1) * bound, f
