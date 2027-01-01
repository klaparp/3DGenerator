"""Turns a raw GLB into a solid, scaled, printable mesh. Works in millimetres with z up."""

from pathlib import Path

import fast_simplification
import manifold3d
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from . import colour, painting, text

GREY = np.array([200, 200, 200, 255], np.uint8)
MAX_LEAN = 12  # degrees: a figure leaning more than this is posed that way, such as one that runs
LABEL_EPS = 0.1  # mm: a face standing this far in front of the base plate is part of the raised label
Y_UP_TO_Z_UP = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])


def load(path: str) -> tuple[trimesh.Trimesh, np.ndarray]:
    """One mesh in z-up orientation plus one RGBA colour per vertex, welded across texture seams."""
    scene = trimesh.load_scene(path)
    verts, faces, colours, offset = [], [], [], 0
    for name in scene.graph.nodes_geometry:
        matrix, geom = scene.graph[name]
        mesh = scene.geometry[geom]
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        try:
            visual = mesh.visual.to_color() if mesh.visual.kind == "texture" else mesh.visual
            colour = np.asarray(visual.vertex_colors, np.uint8)
        except Exception:
            colour = np.empty((0, 4), np.uint8)
        if colour.shape != (len(mesh.vertices), 4):
            colour = np.tile(GREY, (len(mesh.vertices), 1))
        f = np.asarray(mesh.faces)
        verts.append(trimesh.transform_points(mesh.vertices, matrix))
        faces.append((f[:, ::-1] if np.linalg.det(matrix[:3, :3]) < 0 else f) + offset)
        colours.append(colour)
        offset += len(mesh.vertices)
    if not verts:
        raise ValueError("empty_model")
    v = np.concatenate(verts)
    if not np.isfinite(v).all() or np.ptp(v, axis=0).max() <= 0:
        raise ValueError("empty_model")
    v = trimesh.transform_points(v, Y_UP_TO_Z_UP)
    v = (v - v.min(0)) / np.ptp(v, axis=0).max()  # longest side = 1
    _, first, inverse = np.unique(np.round(v * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = inverse.reshape(-1)[np.concatenate(faces)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if not len(f):
        raise ValueError("empty_model")
    return trimesh.Trimesh(v[first], f, process=False), np.concatenate(colours)[first]


def is_solid(m: trimesh.Trimesh) -> bool:
    return bool(m.is_watertight and m.is_winding_consistent and m.volume > 0)


def welded(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """The mesh as a slicer sees it: STL has no shared vertices, so points at the same position become one."""
    v, inverse = np.unique(m.vertices.astype(np.float32), axis=0, return_inverse=True)
    f = inverse.reshape(-1)[m.faces]
    return trimesh.Trimesh(v, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])], process=False)


def shells(m: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    label = trimesh.graph.connected_component_labels(m.edges_unique, node_count=len(m.vertices))[m.faces[:, 0]]
    out = []
    for k in np.unique(label):
        part = trimesh.Trimesh(m.vertices, m.faces[label == k], process=False)
        part.remove_unreferenced_vertices()
        out.append(part)
    return out


def drop_specks(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Removes shells smaller than 0.5 % of the model, left over from simplification. They cannot be printed."""
    if m.body_count < 2:
        return m
    label = trimesh.graph.connected_component_labels(m.edges_unique, node_count=len(m.vertices))
    lo, hi = np.full((label.max() + 1, 3), np.inf), np.full((label.max() + 1, 3), -np.inf)
    np.minimum.at(lo, label, m.vertices)
    np.maximum.at(hi, label, m.vertices)
    keep = (hi - lo).max(1) >= 0.005 * np.ptp(m.vertices, axis=0).max()
    if not keep.any():
        return m
    out = trimesh.Trimesh(m.vertices, m.faces[keep[label[m.faces[:, 0]]]], process=False)
    out.remove_unreferenced_vertices()
    return out


def fuse(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Shells that overlap, such as an eye sunk into a head, become one. Only truly loose parts stay separate."""
    if not is_solid(m) or not 1 < m.body_count <= 500:
        return m
    parts = shells(m)
    if any(p.volume <= 0 for p in parts):  # an inner wall: a hollow model
        return m
    bodies = [to_manifold(p) for p in parts]
    if any(b.status() != manifold3d.Error.NoError for b in bodies):
        return m
    out = from_manifold(manifold3d.Manifold.batch_boolean(bodies, manifold3d.OpType.Add))
    return out if len(out.faces) and is_solid(out) else m


def drop_loose(m: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Removes loose parts below 1 % of the largest one's volume (surface, when the model is open)."""
    if m.body_count < 2:
        return m, 0
    parts = shells(m)
    size = np.array([abs(p.volume) if p.is_watertight else 0 for p in parts])
    if not size.any():
        size = np.array([p.area for p in parts])
    keep = size >= 0.01 * size.max()
    if keep.all():
        return m, 0
    return trimesh.util.concatenate([p for p, k in zip(parts, keep, strict=True) if k]), int((~keep).sum())


def part_touching(m: trimesh.Trimesh, step: float = 0.004) -> trimesh.Trimesh:
    """Surfaces that touch along an edge give more than two faces there once welded. Pulls them apart by microns."""
    for _ in range(5):
        v, inverse = np.unique(m.vertices.astype(np.float32), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        edges, count = np.unique(np.sort(inverse[m.edges], axis=1), axis=0, return_counts=True)
        bad = np.isin(inverse, edges[count > 2])
        if not bad.any():
            break
        moved = m.vertices.copy()
        moved[bad] -= m.vertex_normals[bad] * step
        m = trimesh.Trimesh(moved, m.faces, process=False)
    return m


def simplify(m: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    if len(m.faces) <= max_faces:
        return m
    v, f = fast_simplification.simplify(
        m.vertices.astype(np.float32), m.faces.astype(np.int32), target_count=max_faces, agg=5
    )
    return trimesh.Trimesh(v, f, process=True)


def repair(m: trimesh.Trimesh) -> trimesh.Trimesh:
    m = m.copy()
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(m, multibody=True)
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
        trimesh.repair.fix_normals(m, multibody=True)
    return m


def to_manifold(m: trimesh.Trimesh) -> manifold3d.Manifold:
    return manifold3d.Manifold(manifold3d.Mesh64(np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.uint64)))


def from_manifold(body: manifold3d.Manifold) -> trimesh.Trimesh:
    mesh = body.to_mesh64()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts, np.int64), process=False)


def simplify_solid(m: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    """Like simplify, but a solid mesh stays solid: slower manifold-safe method when the quick one tears it."""
    quick = repair(simplify(m, max_faces))
    if is_solid(quick) or not is_solid(m):
        return quick
    body, tolerance = to_manifold(m), 2e-4 * float(np.ptp(m.vertices, axis=0).max())
    if body.status() != manifold3d.Error.NoError:
        return quick
    for _ in range(9):
        body = body.simplify(tolerance)
        if body.num_tri() <= max_faces:
            break
        tolerance *= 2
    out = from_manifold(body)
    return out if is_solid(out) else quick


def solidify(m: trimesh.Trimesh, cells: int = 220) -> trimesh.Trimesh:
    """Voxel rebuild: always closed, but loses detail finer than size/cells."""
    pitch = float(np.ptp(m.vertices, axis=0).max()) / cells
    count = int(min(max(m.area / pitch**2 * 12, 50_000), 6_000_000))
    points, _ = trimesh.sample.sample_surface(m, count, seed=1)
    pad = 12
    origin = m.vertices.min(0) - pad * pitch
    index = np.floor((np.concatenate([points, m.vertices]) - origin) / pitch).astype(int)
    surface = np.zeros(index.max(0) + pad + 1, bool)
    surface[tuple(index.T)] = True
    # Thicken the shell until its holes close, fill the inside, then shrink back by the same amount.
    grid = ndimage.binary_fill_holes(ndimage.binary_dilation(surface, iterations=1))
    for gap in (1, 3, 6, 10):
        thick = ndimage.binary_dilation(surface, iterations=gap)
        filled = ndimage.binary_fill_holes(thick)
        if filled.sum() > 1.2 * thick.sum():  # there is a closed inside now
            grid = ndimage.binary_erosion(filled, iterations=gap) | surface
            break
    field = ndimage.gaussian_filter(grid.astype(np.float32), 0.8)
    v, f, _, _ = measure.marching_cubes(field, 0.5)
    out = trimesh.Trimesh((v + 0.5) * pitch + origin, f, process=True)
    if out.volume < 0:
        out.invert()
    return out


def label_plate(plate: trimesh.Trimesh, thickness: float, text_str: str, inv: float) -> trimesh.Trimesh | None:
    """A raised text mesh placed against the plate's front face (-Y), centred, ready to be unioned.

    `inv` = 1/fit: the whole model is scaled by `fit` after the base is added, so the label's absolute thickness
    (depth, embed) is multiplied by `inv` here to end up ~0.6 mm proud on the finished print whatever the print size.
    Width and height stay proportional to the plate, so they scale with it on their own."""
    lo, hi = plate.bounds
    width = (hi[0] - lo[0]) * 0.8  # keep margins; also keeps a round plate's text near the centre
    height = min(max(thickness * 0.6, 0.8), thickness - 0.5)
    if width <= 0 or height <= 0:
        return None
    tm = text.label_mesh(text_str, width, height, depth_mm=1.0 * inv)
    if tm is None:
        return None
    tlo, thi = tm.bounds
    th = thi[2] - tlo[2]
    embed = 0.4 * inv  # how far the back of the text sinks into the plate so the union fuses
    tm.apply_translation([(lo[0] + hi[0]) / 2, lo[1] + embed, lo[2] + (thickness - th) / 2])
    return tm


def level(m: trimesh.Trimesh) -> np.ndarray:
    """The turn (3x3) that sets the figure down as it would rest on a table. AI models often lean a few degrees, which
    leaves the front or hind paws in the air. No turn for an open mesh, whose centre of mass is unknown."""
    if not is_solid(m):
        return np.eye(3)
    hull = trimesh.convex.convex_hull(m.vertices)
    down = np.flatnonzero(hull.face_normals[:, 2] < -np.cos(np.radians(MAX_LEAN)))
    if not len(down):
        return np.eye(3)
    normals, corners = hull.face_normals[down], hull.triangles[down]
    # It rests on a side of its hull when the centre of mass is straight above that side.
    foot = m.center_mass + normals * np.einsum("ij,ij->i", corners[:, 0] - m.center_mass, normals)[:, None]
    rests = trimesh.triangles.points_to_barycentric(corners, foot).min(1) > -1e-6
    if not rests.any():
        return np.eye(3)
    normal = normals[rests][normals[rests][:, 2].argmin()]
    lean = np.arccos(np.clip(-normal[2], -1, 1))
    if lean < np.radians(0.2):
        return np.eye(3)
    return trimesh.transformations.rotation_matrix(lean, np.cross(normal, [0, 0, -1]))[:3, :3]


def find_post(m: trimesh.Trimesh, body: manifold3d.Manifold) -> tuple[np.ndarray, float, float] | None:
    """Where a pillar can carry the figure: (x and y, radius, height of its top), as near below the centre of mass as possible.

    The pillar must hit the figure with its whole top, on a fairly level spot, and end inside it without coming out above."""
    lo, hi = m.bounds
    size = float((hi - lo).max())
    centre = np.asarray(m.center_mass)[:2]
    for radius in (max(1.5, 0.03 * size), max(1.0, 0.018 * size)):  # a slimmer one for thin figures
        step, reach = radius / 3, 0.3 * size
        axis = np.arange(-reach, reach + step, step)
        under, over = (np.full((len(axis), len(axis)), np.nan) for _ in range(2))
        for i, x in enumerate(centre[0] + axis):
            for j, y in enumerate(centre[1] + axis):
                if lo[0] < x < hi[0] and lo[1] < y < hi[1]:
                    hits = body.ray_cast([x, y, lo[2] - 1], [x, y, hi[2] + 1])
                    if len(hits) > 1:  # where the figure starts, seen from below, and where that part of it ends
                        under[i, j], over[i, j] = sorted(h.position[2] for h in hits)[:2]
        disc = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3.01
        # Outside the figure is NaN, which spreads to every place whose pillar would stick out.
        first = ndimage.generic_filter(under, np.min, footprint=disc, mode="constant", cval=np.nan)
        last = ndimage.generic_filter(under, np.max, footprint=disc, mode="constant", cval=np.nan)
        roof = ndimage.generic_filter(over, np.min, footprint=disc, mode="constant", cval=np.nan)
        top = last + radius / 3
        with np.errstate(invalid="ignore"):
            fits = (last - first < 2 * radius) & (top + radius / 3 < roof)
        if fits.any():
            away = np.where(fits, np.hypot(*np.meshgrid(axis, axis, indexing="ij")), np.inf)
            i, j = np.unravel_index(away.argmin(), away.shape)
            return centre + [axis[i], axis[j]], radius, float(top[i, j])
    return None


def fill_pockets(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Removes sealed air pockets below 1 mm3, such as those between an uneven paw and the plate. They count as parts."""
    if m.body_count < 2:
        return m
    parts = shells(m)
    keep = [p for p in parts if not -1 < p.volume < 0]
    return m if len(keep) == len(parts) else trimesh.util.concatenate(keep)


def add_base(
    m: trimesh.Trimesh, shape: str, thickness: float, label: str = "", size_mm: float = 0.0, post: bool = False
) -> trimesh.Trimesh:
    """Unions a plate under the model (the model sinks slightly in so the parts fuse), plus a raised text label on
    the plate's front face when `label` is set. The label never fails the whole print: if its union fails it is skipped.
    `post`: also a pillar from the plate to the underside of the figure, for one that hardly touches the plate."""
    lo, hi = m.bounds
    margin = max(2.0, 0.05 * float((hi - lo)[:2].max()))
    centre = (lo + hi) / 2
    if shape == "round":
        radius = float(np.linalg.norm(m.vertices[:, :2] - centre[:2], axis=1).max()) + margin
        plate = trimesh.creation.cylinder(radius, thickness, sections=128)
    else:
        plate = trimesh.creation.box([*(hi - lo)[:2] + 2 * margin, thickness])
    sink = min(0.6, thickness / 2)
    plate.apply_translation([centre[0], centre[1], lo[2] - thickness / 2 + sink])
    body = [to_manifold(p) for p in (m, plate)]
    if any(b.status() != manifold3d.Error.NoError for b in body):
        raise ValueError("base_failed")
    merged = body[0] + body[1]
    pillar = None
    if post:
        pillar = find_post(m, body[0])
        if pillar is None:
            raise ValueError("post_failed")
        (x, y), radius, top = pillar
        bottom = float(plate.bounds[0][2]) + thickness / 2
        merged = merged + manifold3d.Manifold.cylinder(top - bottom, radius, radius, 48).translate([x, y, bottom])
    front_y = float(plate.bounds[0][1])  # the plate's front plane; the label stands out in front of it (smaller y)
    # fit (from prepare) is computed on the plated model; mirror it so the label's absolute thickness survives scaling.
    span = np.maximum(m.bounds[1], plate.bounds[1]) - np.minimum(m.bounds[0], plate.bounds[0])
    extent = float(span.max())
    inv = extent / size_mm if size_mm > 0 and extent > 0 else 1.0
    label_mesh = label_plate(plate, thickness, label, inv) if (label or "").strip() else None
    if label_mesh is not None:
        tb = to_manifold(label_mesh)
        if tb.status() == manifold3d.Error.NoError:
            merged = merged + tb
        else:
            label_mesh = None
    out = fill_pockets(from_manifold(merged))
    if not len(out.faces):
        raise ValueError("base_failed")
    # The plate reaches outside the figure on every side, so nothing of the figure is left at or below its top.
    out.metadata["base_faces"] = out.triangles_center[:, 2] < float(plate.bounds[1][2]) + 1e-4
    if pillar is not None:
        # The figure starts above the pillar, so everything this close to its axis and below its top is the pillar.
        near = np.linalg.norm(out.triangles_center[:, :2] - pillar[0], axis=1) < pillar[1] + 1e-4
        out.metadata["base_faces"] |= near & (out.triangles_center[:, 2] < pillar[2])
    if label_mesh is not None:
        out.metadata["label_faces"] = out.triangles_center[:, 1] < front_y - LABEL_EPS
    return out


def prepare(path: str, p: dict, paint: str | None = None) -> tuple[trimesh.Trimesh, dict]:
    """`paint`: file with a hand-painted surface of the same model (see painting.py)."""
    source, colours = load(path)
    m = simplify_solid(repair(source), p["max_faces"])
    rebuilt = False
    if p["solid"] == "always" or (p["solid"] == "auto" and not is_solid(m)):
        m = simplify_solid(solidify(source), p["max_faces"])
        rebuilt = True
    m = fuse(drop_specks(m))
    removed = 0
    if p.get("drop_loose"):
        m, removed = drop_loose(m)
    turn = level(m) if p.get("level") else np.eye(3)  # versions made before this existed lack it and keep their lean
    m = trimesh.Trimesh(m.vertices @ turn.T, m.faces, process=False)
    source = trimesh.Trimesh(source.vertices @ turn.T, source.faces, process=False)
    scale = p["size_mm"] / float(np.ptp(m.vertices, axis=0).max())
    m.apply_scale(scale)
    if p["base"] != "none":
        m = add_base(m, p["base"], p["base_mm"], p.get("label", ""), p["size_mm"], p.get("post", False))
        # The size the user asks for includes the plate.
        fit = p["size_mm"] / float(np.ptp(m.vertices, axis=0).max())
        m.apply_scale(fit)
        scale *= fit
    lo, hi = m.bounds
    offset = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    none = np.zeros(len(m.faces), bool)
    fixed, label_faces = m.metadata.get("base_faces", none), m.metadata.get("label_faces")
    painted, picked = None, []
    if paint:
        m, painted, came, picked = painting.transfer(Path(paint), m, scale, offset, fixed, turn)
        fixed, label_faces = fixed[came], None if label_faces is None else label_faces[came]
    used = [i for i in range(len(picked)) if (painted == i).any()]
    tree = cKDTree(source.vertices * scale)
    dist, near = tree.query(m.vertices, workers=1)
    rgba = colours[near].copy()
    plate = None
    if p["base"] != "none":
        # Vertices far from the original surface belong to the plate.
        far = dist > max(1.5, p["size_mm"] * 0.03)
        rgba[far] = GREY
        plate = far[m.faces].any(1)
        if p.get("post"):
            plate |= fixed  # the top of the pillar is close to the figure
    if label_faces is not None and label_faces.any():
        rgba[np.unique(m.faces[label_faces])] = colour.LABEL_RGBA  # the raised text in the vertex-colour fallback
    else:
        label_faces = None
    label = chosen = None
    suggested, figure = [], 0  # filaments, the figure's own first
    if p.get("colours"):
        clean = p.get("palette") == "clean"  # versions made before 0.6 lack it and keep their colours
        centres, show = colour.palette(source, colours, p["colours"], clean)
        base_label, figure = None, len(centres)
        # The base gets its own filament (an extra colour), unless the print is a single colour or the user turned it off.
        if plate is not None and plate.any() and p.get("base_colour", True):
            comp, lab = colour.base_entry(clean)
            centres, show = np.vstack([centres, comp]), np.vstack([show, lab])
            base_label = len(centres) - 1
        label_index = None
        # The raised text gets its own filament (a contrasting colour) so the sign reads.
        if label_faces is not None:
            comp, lab = colour.label_entry(clean)
            centres, show = np.vstack([centres, comp]), np.vstack([show, lab])
            label_index = len(centres) - 1
        label = colour.assign(
            m, tree, colours, centres, p.get("smooth", "normal"), plate, clean, base_label, label_faces, label_index
        )
        suggested = colour.to_hex(show)
    elif used:  # nothing to keep around the painting: one neutral filament
        label, suggested, figure = np.zeros(len(m.faces), int), ["#{:02X}{:02X}{:02X}".format(*GREY[:3])], 1
    automatic = np.where(fixed, painting.NONE, 0 if label is None else label)
    by_hand = np.full(len(m.faces), painting.NONE)
    if suggested:
        replace = ((p.get("replace") or []) + [None] * len(suggested))[: len(suggested)]
        shown = [(r or a).upper() for a, r in zip(suggested, replace, strict=True)]
        # Painted colours come last and cannot be replaced by number: the base in between comes and goes. One picked from
        # a filament of the figure stays that filament, also when it is replaced later.
        extra = len(suggested)
        for i in used:
            hex_, auto = picked[i]
            own = [k for k in range(figure) if suggested[k] == auto] or [k for k in range(figure) if shown[k] == hex_]
            own = own or [k for k in range(extra, len(shown)) if shown[k] == hex_]
            if not own:
                own = [len(shown)]
                suggested.append(hex_)
                shown.append(hex_)
            by_hand[painted == i] = own[0]
        label = np.where(by_hand < painting.NONE, by_hand, label)
        share = np.bincount(label, m.area_faces, minlength=len(shown)) / m.area
        chosen = [
            {"auto": a, "hex": h, "share": round(float(s), 4)} | ({"painted": True} if k >= extra else {})
            for k, (a, h, s) in enumerate(zip(suggested, shown, share, strict=True))
        ]
    m.apply_translation(offset)
    m = part_touching(m)
    m.metadata["paint"] = np.stack([by_hand, automatic]).astype(np.uint8)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=rgba)
    if chosen:
        table = colour.from_hex([c["hex"] for c in chosen])
        m.metadata["face_colours"] = table[label]
        # Formats with one colour per vertex: the one covering the largest corner area.
        area = np.zeros((len(m.vertices), len(table)))
        np.add.at(area, (m.faces.ravel(), np.repeat(label, 3)), np.repeat(m.area_faces, 3))
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=table[area.argmax(1)])
    solid = is_solid(welded(m))
    size = np.ptp(m.vertices, axis=0)
    volume = float(m.volume) / 1000 if solid else None
    return m, {
        "size_mm": [round(float(s), 2) for s in size],
        "faces": len(m.faces),
        "source_faces": len(source.faces),
        "solid": solid,
        "rebuilt": rebuilt,
        "parts": int(m.body_count),
        "removed_parts": removed,
        "colours": chosen,
        # print = (turn @ model as loaded) * scale + offset
        "frame": {"scale": scale, "offset": offset.tolist(), "turn": turn.tolist()},
        "volume_cm3": round(volume, 2) if volume is not None else None,
        "pla_grams_max": round(volume * 1.24, 1) if volume is not None else None,
    }
