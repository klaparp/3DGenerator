"""Reduces a model's colours to a few filaments and gives every triangle exactly one of them.

The palette comes from the AI model itself, not from the print mesh, so colour number n stays the same colour when size,
base or detail change. That is what makes "replace colour n with my filament" safe to store.
"""

import numpy as np
import trimesh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.color import lab2rgb, rgb2lab

# level: (diffusion rounds, smallest patch in mm2)
# Colours are compared with lightness at half weight: shades of one hue matter less than a different hue, otherwise
# all filaments go to shades of the fur and none to green eyes or a pink nose. Chosen by eye on a real model.
SPACE = np.array([0.5, 1.0, 1.0])
# "Clean" colours: shadows count even less, no two filaments may look alike, and the mixed-up greyness is taken away.
CLEAN = np.array([0.35, 1.0, 1.0])
# The base/plate gets its own filament by default (a neutral plinth), shown as an extra colour the user can replace.
BASE_RGB = (58, 58, 58)
# The raised base text ("label") gets its own filament too: a light colour that contrasts the dark plinth, user-replaceable.
LABEL_RGB = (238, 238, 238)
LABEL_RGBA = np.array([*LABEL_RGB, 255], np.uint8)
APART = 11.0
VIVID = 1.2
DAMPING = 0.33
SMOOTH = {"low": (1, 0.5), "normal": (3, 3.0), "high": (8, 10.0)}


def to_lab(rgb: np.ndarray) -> np.ndarray:
    return rgb2lab(np.asarray(rgb, np.float64)[None, :, :3] / 255)[0]


def to_hex(lab: np.ndarray) -> list[str]:
    rgb = np.clip(np.round(lab2rgb(lab[None])[0] * 255), 0, 255).astype(int)
    return ["#{:02X}{:02X}{:02X}".format(*c) for c in rgb]


def from_hex(colours: list[str]) -> np.ndarray:
    return np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] + [255] for c in colours], np.uint8)


def _settle(centres: np.ndarray, points: np.ndarray, weight: np.ndarray) -> np.ndarray:
    for _ in range(40):
        near = cKDTree(centres).query(points)[1]
        new = centres.copy()
        for k in range(len(centres)):
            if (near == k).any():
                new[k] = np.average(points[near == k], axis=0, weights=weight[near == k])
        if np.allclose(new, centres, atol=0.01):
            break
        centres = new
    return centres


def palette(
    source: trimesh.Trimesh, rgba: np.ndarray, count: int, clean: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Up to `count` colours, most common first: (points in comparison space, Lab colours to show). Deterministic."""
    area = np.zeros(len(source.vertices))
    np.add.at(area, source.faces.ravel(), np.repeat(source.area_faces, 3))
    bins, index = np.unique(rgba[:, :3] // 8, axis=0, return_inverse=True)
    index = index.reshape(-1)
    lab, total = to_lab(rgba), np.bincount(index, area)
    used = total > total.sum() * 2e-5
    mean = np.stack([np.bincount(index, area * lab[:, i]) for i in range(3)], 1)[used] / total[used, None]
    weight = total[used] ** DAMPING  # so that eyes and noses count next to a large body
    points = mean * (CLEAN if clean else SPACE)
    apart = APART if clean else 2  # 2: no visible difference left
    centres = points[[weight.argmax()]]
    for _ in range(8 if clean else 1):
        while len(centres) < min(count, len(points)):
            dist = cKDTree(centres).query(points)[0]
            far = np.where(dist >= apart, weight * dist**2, 0)
            if not far.any():
                break
            centres = np.vstack([centres, points[far.argmax()]])
        centres = _settle(centres, points, weight)
        # Averaging can move two colours together: the smaller one goes, and its place is used for something else.
        full = len(centres)
        while clean and len(centres) > 1:
            gap = np.linalg.norm(centres[:, None] - centres[None], axis=2) + np.eye(len(centres)) * 1e9
            if gap.min() >= apart:
                break
            a, b = np.unravel_index(gap.argmin(), gap.shape)
            share = np.bincount(cKDTree(centres).query(points)[1], total[used], minlength=len(centres))
            centres = np.delete(centres, a if share[a] < share[b] else b, axis=0)
        if len(centres) == full:
            break
    near = cKDTree(centres).query(points)[1]
    share = np.bincount(near, total[used], minlength=len(centres))
    order = [k for k in np.argsort(-share, kind="stable") if share[k] > 0]
    show = np.array([np.average(mean[near == k], axis=0, weights=total[used][near == k]) for k in order])
    if clean:
        show[:, 1:] *= VIVID
    return centres[order], show


def _patches(label: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    p = pairs[label[pairs[:, 0]] == label[pairs[:, 1]]]
    return connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), (len(label),) * 2), directed=False)[1]


def base_entry(clean: bool) -> tuple[np.ndarray, np.ndarray]:
    """The extra palette colour for the base: (point in comparison space, Lab colour to show)."""
    lab = to_lab(np.array([BASE_RGB], np.uint8))[0]
    return lab * (CLEAN if clean else SPACE), lab


def label_entry(clean: bool) -> tuple[np.ndarray, np.ndarray]:
    """The extra palette colour for the raised base text: (point in comparison space, Lab colour to show)."""
    lab = to_lab(np.array([LABEL_RGB], np.uint8))[0]
    return lab * (CLEAN if clean else SPACE), lab


def assign(
    m: trimesh.Trimesh,
    tree: cKDTree,
    rgba: np.ndarray,
    centres: np.ndarray,
    level: str,
    plate: np.ndarray | None,
    clean: bool = False,
    base_label: int | None = None,
    label_mask: np.ndarray | None = None,
    label_index: int | None = None,
) -> np.ndarray:
    """Palette index per triangle. `m` must have the same scale and position as the points in `tree`."""
    rounds, smallest = SMOOTH[level]
    space = to_lab(rgba) * (CLEAN if clean else SPACE)
    at_vertex = tree.query(m.vertices)[1]
    at_centre = tree.query(m.triangles_center)[1]

    def cost(points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(space[points][:, None] - centres[None], axis=2)

    vertex_cost = cost(at_vertex)
    c = cost(at_centre) + vertex_cost[m.faces].sum(1)
    pairs, count = m.face_adjacency, len(m.faces)
    if not len(pairs):
        return c.argmin(1)
    length = np.linalg.norm(np.diff(m.vertices[m.face_adjacency_edges], axis=1)[:, 0], axis=1) + 1e-9
    a = coo_matrix((length, (pairs[:, 0], pairs[:, 1])), (count, count)).tocsr()
    a = a + a.T
    a = diags(1 / np.maximum(np.asarray(a.sum(1)).ravel(), 1e-12)) @ a
    for _ in range(rounds):
        c = (c + a @ c) / 2
    label = c.argmin(1)
    if plate is not None:
        if base_label is not None:
            label[plate] = base_label  # the base is its own filament
        else:
            label[plate] = np.bincount(label[~plate], minlength=len(centres)).argmax() if (~plate).any() else 0
    if label_mask is not None and label_index is not None:
        label[label_mask] = label_index  # the raised text is its own filament, not the plate's
    # Patches too small to print take the colour they share the longest border with.
    for _ in range(12):
        patch = _patches(label, pairs)
        small = np.bincount(patch, m.area_faces) < smallest
        i, j = np.concatenate([pairs, pairs[:, ::-1]]).T
        border = small[patch[i]] & (label[i] != label[j])
        solid = border & ~small[patch[j]]  # prefer a neighbour that stays
        if not border.any():
            break
        use = solid if solid.any() else border
        votes = coo_matrix(
            (np.concatenate([length, length])[use], (patch[i[use]], label[j[use]])), (len(small), len(centres))
        ).toarray()
        change = votes.max(1) > 0
        label = np.where(change[patch], votes.argmax(1)[patch], label)
    if label_mask is not None and label_index is not None:
        label[label_mask] = label_index  # keep the letters even if each is a small patch
    return label
