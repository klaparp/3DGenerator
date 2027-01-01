"""Hand-painted colours. Kept as a labelled copy of the painted surface in the source model's own coordinates, so they
can be laid on any later print mesh of the same model: another size, base plate, detail level or rebuild."""

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

NONE = 255  # not painted; in a list of automatic colours: a face that cannot be painted (base plate, raised text)
FACES = "faces.npy"  # in a print folder: per triangle the painted and the automatic number in stats["colours"]
REACH = 0.03  # share of the model: anything further from the painted surface was not there when it was painted
SAMPLES = 300_000
_STL = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def read_stl(path: Path) -> np.ndarray:
    """Triangles of a binary STL. Same order as the mesh it was written from, and so as the GLB."""
    return np.fromfile(path, _STL, offset=84)["v"]


def save(path: Path, model_id: str, tri: np.ndarray, labels: np.ndarray, colours: list, frame: dict | None) -> None:
    """`colours`: (hex, automatic hex of the filament it was picked from) per label. Without a frame (print versions made
    before it was stored) the triangles stay in print coordinates until `transfer` has found it."""
    if frame:
        tri = (tri - np.array(frame["offset"])) / frame["scale"] @ np.array(frame.get("turn", np.eye(3)))
    part = path.with_suffix(".tmp")
    with part.open("wb") as f:
        np.savez_compressed(f, model=model_id, tri=tri.astype(np.float32), labels=labels.astype(np.uint8),
                            colours=np.array(colours), source=bool(frame))  # fmt: skip
    part.replace(path)


def model_of(path: Path) -> str:
    with np.load(path) as d:
        return str(d["model"])


def _samples(tri: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points spread over every triangle, its centroid first, and the triangle each belongs to. A large triangle gets
    many, so that it counts everywhere it reaches and not only in its middle."""
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    count = np.maximum(np.ceil(area / spacing**2), 1).astype(int)
    face = np.repeat(np.arange(len(tri)), count)
    j = np.arange(len(face)) - np.repeat(np.cumsum(count) - count, count)
    u, v = (j * 0.7548776662466927) % 1, (j * 0.5698402909980532) % 1  # R2 sequence: even, and the same every time
    fold = u + v > 1
    u, v = np.where(fold, 1 - u, u), np.where(fold, 1 - v, v)
    u[j == 0] = v[j == 0] = 1 / 3
    a, b, c = tri[face].transpose(1, 0, 2)
    return a + (b - a) * u[:, None] + (c - a) * v[:, None], face


def _normals(tri: np.ndarray) -> np.ndarray:
    return trimesh.util.unitize(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))


class Painted:
    """The painted surface, ready to be asked about other triangles near it."""

    def __init__(self, tri: np.ndarray, labels: np.ndarray):
        self.labels, self.normals = labels, _normals(tri)
        self.spacing = float(np.sqrt(max(trimesh.triangles.area(tri).sum(), 1e-12) / SAMPLES))
        points, self.of = _samples(tri, self.spacing)
        self.tree = cKDTree(points)

    def look(self, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Label per triangle: the one most of its area is closest to, looking only at surfaces that face the same way.
        Also whether the triangle is large and holds more than one."""
        at, face = _samples(tri, self.spacing)
        normals = _normals(tri)
        dist, near = self.tree.query(at, workers=1)
        # On a thin part the other side can be closer than the next point on this side.
        back = np.flatnonzero(np.einsum("ij,ij->i", self.normals[self.of[near]], normals[face]) <= 0)
        if len(back):
            d, k = self.tree.query(at[back], k=min(16, len(self.of)), workers=1)
            d, k = d.reshape(len(back), -1), k.reshape(len(back), -1)
            same = np.einsum("ijk,ik->ij", self.normals[self.of[k]], normals[face[back]]) > 0
            first = same.argmax(1)  # 0, the closest of all, when none faces the same way
            rows = np.arange(len(back))
            dist[back], near[back] = d[rows, first], k[rows, first]
        got = np.where(dist < REACH, self.labels[self.of[near]], NONE).astype(int)
        kinds, got = np.unique(got, return_inverse=True)
        votes = np.bincount(face * len(kinds) + got, minlength=len(tri) * len(kinds)).reshape(-1, len(kinds))
        longest = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2).max(1)
        mixed = (votes.sum(1) - votes.max(1) >= 3) & (longest > 4 * self.spacing)
        return kinds[votes.argmax(1)].astype(np.uint8), mixed


def split(v: np.ndarray, f: np.ndarray, which: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halves the long edges of the triangles in the mask `which`, and cuts their neighbours along so that the mesh stays
    closed. Returns (vertices, faces, the old triangle each came from)."""
    ends = np.sort(np.stack([f, np.roll(f, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    edges, of = np.unique(ends, axis=0, return_inverse=True)
    of = of.reshape(-1, 3)  # edge k runs from corner k to k + 1
    length = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    cut = np.zeros(len(edges), bool)
    cut[of[which][length[of[which]] > length[of[which]].max(1, keepdims=True) / 2]] = True
    middle = np.full(len(edges), -1)
    middle[cut] = len(v) + np.arange(cut.sum())
    v = np.concatenate([v, v[edges[cut]].mean(1)])
    mid = middle[of]
    number = (mid >= 0).sum(1)
    # Turn each triangle so that a single cut edge is its first, and a single whole edge its last.
    turn = np.where(number == 1, (mid >= 0).argmax(1), np.where(number == 2, (mid < 0).argmax(1) + 1, 0))
    order = (np.arange(3) + turn[:, None]) % 3
    f, mid = np.take_along_axis(f, order, 1), np.take_along_axis(mid, order, 1)
    (a, b, c), (ab, bc, ca) = f.T, mid.T
    parts = [
        (number == 0, (a, b, c)),
        (number == 1, (a, ab, c)), (number == 1, (ab, b, c)),
        (number >= 2, (ab, b, bc)), (number == 2, (a, ab, bc)), (number == 2, (a, bc, c)),
        (number == 3, (a, ab, ca)), (number == 3, (ca, bc, c)), (number == 3, (ab, bc, ca)),
    ]  # fmt: skip
    faces = np.concatenate([np.stack(t, 1)[on] for on, t in parts])
    return v, faces, np.concatenate([np.flatnonzero(on) for on, _ in parts])


def lay(tri: np.ndarray, labels: np.ndarray, m: trimesh.Trimesh, scale: float, fixed: np.ndarray):
    """(mesh, label per triangle, which triangle of `m` each came from). Large triangles on a border are divided: the
    flat areas of a simplified or fused mesh have too few to show what was painted there."""
    v, f, parent = np.asarray(m.vertices) / scale, np.asarray(m.faces), np.arange(len(m.faces))
    out = np.full(len(f), NONE, np.uint8)
    if len(tri) == (~fixed).sum() and np.abs(v[f[~fixed]] - tri).max(initial=0) < 5e-4:
        out[~fixed] = labels
        return m, out, parent
    if not len(tri):
        return m, out, parent
    old, ask, limit = Painted(tri, labels), ~fixed, len(f) + 100_000
    while True:
        mixed = np.zeros(len(f), bool)
        out[ask], mixed[ask] = old.look(v[f[ask]])
        if not mixed.any() or len(f) + 3 * mixed.sum() > limit:
            break
        v, f, came = split(v, f, mixed)
        out, parent = out[came], parent[came]
        ask = mixed[came]
    return (trimesh.Trimesh(v * scale, f, process=False) if len(f) > len(m.faces) else m), out, parent


def transfer(
    path: Path, m: trimesh.Trimesh, scale: float, offset: np.ndarray, fixed: np.ndarray, turn: np.ndarray | None = None
):
    """(mesh, label per triangle, came from triangle of `m`, [(hex, automatic hex)]). `m` is turned and scaled but not yet
    moved by `offset`; `fixed` marks the base plate and its text, which are never painted."""
    with np.load(path) as d:
        model, tri, labels, colours = str(d["model"]), d["tri"], d["labels"], d["colours"].tolist()
        source = bool(d["source"])
    turn = np.eye(3) if turn is None else turn
    if not source:
        # Painted on a version without a stored frame. It is built again with its own settings here: only when that gives
        # the very same triangles do we know where they belong.
        if len(tri) != len(m.faces) or np.abs(m.triangles + offset - tri).max() > 0.05:
            raise ValueError("paint_old")
        tri, labels = m.triangles[~fixed] / scale @ turn, labels[~fixed]
        save(path, model, tri, labels, colours, {"scale": 1.0, "offset": [0, 0, 0]})
    return *lay(tri.astype(np.float64) @ turn.T, labels, m, scale, fixed), [tuple(c) for c in colours]
