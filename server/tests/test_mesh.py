import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
import trimesh

from app.mesh import export, relief
from app.mesh.prepare import (
    drop_loose,
    drop_specks,
    fill_pockets,
    fuse,
    is_solid,
    level,
    load,
    part_touching,
    prepare,
    welded,
)

from .fake_openrouter import cartoon_png, figure_glb

BASE = {"size_mm": 80.0, "base": "none", "base_mm": 3.0, "max_faces": 200_000, "solid": "auto"}


@pytest.fixture
def glb(tmp_path):
    def write(leaky=False):
        p = tmp_path / "in.glb"
        p.write_bytes(figure_glb(leaky))
        return str(p)

    return write


def test_figure_stands_up_in_millimetres_with_colour(glb):
    m, stats = prepare(glb(), BASE)
    assert stats["solid"]
    assert not stats["rebuilt"]
    assert stats["size_mm"][2] == pytest.approx(80, abs=0.01)
    assert m.bounds[0][2] == pytest.approx(0, abs=1e-6)
    c = np.asarray(m.visual.vertex_colors)
    assert c[m.vertices[:, 2].argmax()][0] > 150  # red head
    assert c[m.vertices[:, 2].argmin()][2] > 150  # blue feet: the texture is not upside down


def test_leaky_model_is_rebuilt_solid_with_same_volume(glb):
    good, _ = prepare(glb(), BASE)
    m, stats = prepare(glb(leaky=True), BASE)
    assert stats["solid"]
    assert stats["size_mm"][2] == pytest.approx(80, abs=0.01)
    assert m.volume == pytest.approx(good.volume, rel=0.06)


def test_solid_off_reports_open_model_honestly(tmp_path):
    p = tmp_path / "open.glb"
    box = trimesh.creation.box()
    box.update_faces(box.face_normals[:, 0] < 0.9)  # one whole side missing
    sides = box.subdivide()
    sides.update_faces(np.arange(len(sides.faces)) % 5 != 0)
    sides.export(p)
    _, stats = prepare(str(p), BASE | {"solid": "off"})
    assert not stats["solid"]
    assert not stats["rebuilt"]
    assert stats["volume_cm3"] is None
    _, stats = prepare(str(p), BASE | {"solid": "always"})
    assert stats["solid"]
    assert stats["rebuilt"]


@pytest.mark.parametrize("faces", [1000, 20_000])
def test_rebuilt_model_stays_solid_when_simplified(glb, faces):
    good, _ = prepare(glb(), BASE)
    m, stats = prepare(glb(leaky=True), BASE | {"max_faces": faces})
    assert stats["solid"]
    assert stats["faces"] <= faces
    assert m.volume == pytest.approx(good.volume, rel=0.1)


@pytest.mark.parametrize("base", ["round", "square"])
def test_base_is_fused_and_included_in_size(glb, base):
    m, stats = prepare(glb(), BASE | {"base": base})
    assert stats["solid"]
    assert stats["parts"] == 1
    assert max(stats["size_mm"]) == pytest.approx(80, abs=0.01)
    bottom = np.asarray(m.visual.vertex_colors)[m.vertices[:, 2] < 0.01]
    assert (np.ptp(bottom[:, :3].astype(int), axis=1) == 0).all()  # grey plate


def runner(tmp_path, body=(10, 3, 3)):
    """A body in the air on one thin leg at its end, y up like every GLB. The ball marks the end with the leg."""
    leg = trimesh.creation.box([0.6, 4, 0.6], trimesh.transformations.translation_matrix([4.5, -3, 0]))
    m = trimesh.boolean.union([trimesh.creation.box(body), leg])
    m.visual.vertex_colors = np.tile([180, 90, 30, 255], (len(m.vertices), 1))
    path = tmp_path / "runner.glb"
    m.export(path)
    return str(path)


def test_pillar_carries_a_figure_that_hardly_touches_the_plate(tmp_path):
    p = BASE | {"base": "round", "colours": 2, "palette": "clean", "smooth": "normal"}
    plain, _ = prepare(runner(tmp_path), p)
    m, stats = prepare(runner(tmp_path), p | {"post": True})
    assert stats["solid"]
    assert stats["parts"] == 1
    assert stats["size_mm"] == pytest.approx(
        [float(v) for v in np.ptp(plain.vertices, axis=0)], abs=0.02
    )  # inside the figure
    cut = lambda mesh: mesh.section(plane_origin=[0, 0, 12], plane_normal=[0, 0, 1]).discrete  # noqa: E731
    assert len(cut(plain)) == 1  # the leg
    assert len(cut(m)) == 2  # and the pillar
    # The whole pillar has the colour of the plate, and nothing of the figure has.
    base = trimesh.visual.color.hex_to_rgba(stats["colours"][-1]["hex"])[:3]
    grey = (m.metadata["face_colours"][:, :3] == base).all(1)
    middle = np.linalg.norm(m.triangles_center[:, :2], axis=1) < 6
    rising = (
        middle
        & (np.abs(m.face_normals[:, 2]) < 0.1)
        & (np.ptp(m.triangles[:, :, 2], axis=1) > 5)
        & (m.triangles_center[:, 2] < 20)
    )
    assert rising.sum() >= 48
    assert grey[rising].all()
    assert not grey[m.triangles_center[:, 2] > m.bounds[1, 2] - 1].any()


def test_pillar_is_refused_when_nothing_can_rest_on_it(tmp_path):
    with pytest.raises(ValueError, match="post_failed"):
        prepare(runner(tmp_path, (10, 3, 0.1)), BASE | {"base": "round", "post": True})


def test_pillar_needs_a_plate(glb):
    plain, _ = prepare(glb(), BASE)
    m, _ = prepare(glb(), BASE | {"post": True})
    assert len(m.faces) == len(plain.faces)


def leaning(tmp_path, degrees, closed=True):
    """A body on four legs with a red head, leaning backwards, y up like every GLB."""
    at = trimesh.transformations.translation_matrix
    parts = [trimesh.creation.box([4, 3, 10], at([0, 5.5, 0])), trimesh.creation.box([2, 3, 2], at([0, 8, 4]))]
    parts += [trimesh.creation.box([1, 5, 1], at([x, 2.5, z])) for x in (-1.4, 1.4) for z in (-4, 4)]
    m = trimesh.boolean.union(parts).subdivide().subdivide()
    head = m.vertices[:, 1] > 7.5
    m.visual.vertex_colors = np.where(head[:, None], [200, 20, 20, 255], [20, 20, 200, 255]).astype(np.uint8)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-degrees), [1, 0, 0]))
    if not closed:
        m.update_faces(np.arange(len(m.faces)) > 0)
    path = tmp_path / "leaning.glb"
    m.export(path)
    return str(path)


def feet(m, height):
    """How many separate legs are cut at this height."""
    return len(m.section(plane_origin=[0, 0, height], plane_normal=[0, 0, 1]).discrete)


@pytest.mark.parametrize("base", ["none", "round"])
def test_leaning_figure_is_set_down_on_all_four_legs(tmp_path, base):
    p = BASE | {"base": base, "colours": 2, "palette": "exact", "smooth": "low"}
    path = leaning(tmp_path, 8)
    low = 0.3 if base == "none" else 3
    old, before = prepare(path, p)
    m, stats = prepare(path, p | {"level": True})
    assert feet(old, low) < 4  # two legs in the air
    assert feet(m, low) == 4
    assert stats["solid"]
    assert before["frame"]["turn"] == np.eye(3).tolist()
    # The colours turned along: the head, and only the head, is red.
    red = m.metadata["face_colours"][:, 0] > 120
    top = m.triangles_center[:, 2] > m.bounds[1, 2] - 1
    assert red[top].all()
    assert not red[m.triangles_center[:, 2] < m.bounds[1, 2] * 0.6].any()


@pytest.mark.parametrize("degrees", [0, 20])
def test_upright_and_strongly_leaning_figures_are_left_alone(tmp_path, degrees):
    path = leaning(tmp_path, degrees)
    m, stats = prepare(path, BASE | {"level": True})
    plain, _ = prepare(path, BASE)
    assert stats["frame"]["turn"] == np.eye(3).tolist()
    assert np.array_equal(m.vertices, plain.vertices)


def test_only_tiny_sealed_pockets_are_filled():
    block = trimesh.creation.box([20, 20, 20])
    small, large = trimesh.creation.box([2, 2, 0.1]), trimesh.creation.box([5, 5, 5])
    for hole in (small, large):
        hole.invert()
    assert fill_pockets(trimesh.util.concatenate([block, small])).body_count == 1
    assert fill_pockets(trimesh.util.concatenate([block, large])).body_count == 2  # a hollow figure stays hollow


def test_open_figure_is_not_turned(tmp_path):
    with_hole = trimesh.load_mesh(leaning(tmp_path, 8, closed=False))
    assert np.array_equal(level(with_hole), np.eye(3))


def test_simplify_respects_limit(glb):
    _, stats = prepare(glb(), BASE | {"max_faces": 1000})
    assert stats["faces"] <= 1000
    assert stats["source_faces"] > 5000
    assert stats["solid"]


def test_every_format_has_the_same_real_size(glb, tmp_path):
    m, stats = prepare(glb(), BASE)
    export.write_all(m, tmp_path / "out")
    stl = trimesh.load_mesh(tmp_path / "out/model.stl")
    assert np.ptp(stl.vertices, axis=0) == pytest.approx(stats["size_mm"], abs=0.02)
    assert is_solid(stl)
    obj = trimesh.load_mesh(tmp_path / "out/model.obj", process=False)
    assert np.ptp(obj.vertices, axis=0) == pytest.approx(stats["size_mm"], abs=0.02)
    assert len(np.unique(np.asarray(obj.visual.vertex_colors), axis=0)) >= 2
    v, _ = load(str(tmp_path / "out/model.glb"))
    glb_scene = trimesh.load_scene(tmp_path / "out/model.glb")
    assert glb_scene.extents[1] == pytest.approx(0.08, abs=1e-4)  # metres, y up
    assert is_solid(v)
    red = np.asarray(m.visual.vertex_colors)[:, 0].max() / 255
    stored = np.asarray(next(iter(glb_scene.geometry.values())).visual.vertex_colors)[:, 0].max() / 255
    assert stored == pytest.approx(((red + 0.055) / 1.055) ** 2.4, abs=0.01)  # linear in glTF
    with zipfile.ZipFile(tmp_path / "out/model.3mf") as z:
        assert z.testzip() is None
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    assert root.get("unit") == "millimeter"
    pts = np.array([[float(e.get(k)) for k in "xyz"] for e in root.iterfind(".//m:vertex", ns)])
    tri = np.array([[int(e.get(k)) for k in ("v1", "v2", "v3")] for e in root.iterfind(".//m:triangle", ns)])
    assert np.ptp(pts, axis=0) == pytest.approx(stats["size_mm"], abs=0.02)
    assert is_solid(trimesh.Trimesh(pts, tri, process=False))


@pytest.mark.parametrize("invert", [False, True])
def test_relief_is_closed_and_inverts(tmp_path, invert):
    (tmp_path / "a.png").write_bytes(cartoon_png())
    m = relief.build(str(tmp_path / "a.png"), 0.1, invert)
    assert is_solid(m)
    assert max(np.ptp(m.vertices, axis=0)) == pytest.approx(1)
    corner = m.vertices[0][1]  # white background corner
    assert (corner < 0.05) if invert else (corner > 0.1)
    m.export(tmp_path / "r.glb")
    out, stats = prepare(str(tmp_path / "r.glb"), BASE)
    assert stats["solid"]
    assert stats["size_mm"][2] < 12  # lies flat on the bed
    assert max(stats["size_mm"]) == pytest.approx(80, abs=0.01)


def test_empty_model_is_refused(tmp_path):
    p = tmp_path / "line.glb"
    trimesh.Scene(trimesh.PointCloud([[0, 0, 0], [1, 1, 1]])).export(p)
    with pytest.raises(ValueError, match="empty_model"):
        prepare(str(p), BASE)


def test_boxes_touching_along_an_edge_are_separated():
    a, b = trimesh.creation.box([10, 10, 10]), trimesh.creation.box([10, 10, 10])
    b.apply_translation([10, 10, 0])
    m = trimesh.util.concatenate([a, b])
    assert m.is_watertight
    assert not welded(m).is_watertight
    out = part_touching(m)
    assert is_solid(welded(out))
    assert out.volume == pytest.approx(2000, rel=0.002)


def test_specks_are_dropped_but_real_loose_parts_stay():
    parts = [trimesh.creation.box([s, s, s]) for s in (100, 5, 0.2)]
    for i, p in enumerate(parts):
        p.apply_translation([i * 80, 0, 0])
    out = drop_specks(trimesh.util.concatenate(parts))
    assert out.body_count == 2
    assert out.volume == pytest.approx(1_000_125)


COLOURS = BASE | {"colours": 2, "smooth": "normal", "drop_loose": True}


def test_colours_are_reduced_and_can_be_replaced(glb):
    m, stats = prepare(glb(), COLOURS)
    blue, red = sorted((c["auto"] for c in stats["colours"]), key=lambda h: int(h[1:3], 16))
    assert int(red[1:3], 16) > 180
    assert int(blue[5:7], 16) > 180
    assert sum(c["share"] for c in stats["colours"]) == pytest.approx(1, abs=0.001)
    faces = m.metadata["face_colours"]
    assert (faces[m.triangles_center[:, 2] > 60][:, 0] > 180).all()  # red head
    assert (faces[m.triangles_center[:, 2] < 20][:, 2] > 180).all()  # blue feet
    swap = [None if c["auto"] == red else "#00ff00" for c in stats["colours"]]
    m, again = prepare(glb(), COLOURS | {"replace": swap, "size_mm": 40.0, "max_faces": 2000, "base": "round"})
    # Same numbering for the model colours; the base adds one filament of its own at the end.
    assert [c["auto"] for c in again["colours"][:2]] == [c["auto"] for c in stats["colours"]]
    assert {tuple(c) for c in m.metadata["face_colours"][:, :3].tolist()} == {
        tuple(int(red[i : i + 2], 16) for i in (1, 3, 5)),
        (0, 255, 0),
        (58, 58, 58),  # the base's own colour
    }


def test_base_gets_its_own_colour_in_colour_prints(glb):
    m, stats = prepare(glb(), COLOURS | {"base": "round", "size_mm": 80.0})
    assert len(stats["colours"]) == 3  # two model colours plus the base
    r, g, b = (int(stats["colours"][-1]["auto"][i : i + 2], 16) for i in (1, 3, 5))
    assert abs(r - 58) <= 2
    assert abs(g - 58) <= 2
    assert abs(b - 58) <= 2
    assert (58, 58, 58) in {tuple(c[:3]) for c in m.metadata["face_colours"][:, :3].tolist()}

    off, stats_off = prepare(glb(), COLOURS | {"base": "round", "size_mm": 80.0, "base_colour": False})
    assert len(stats_off["colours"]) == 2  # the base shares the model's filaments
    assert (58, 58, 58) not in {tuple(c[:3]) for c in off.metadata["face_colours"][:, :3].tolist()}


def test_label_stands_out_on_the_base_front(glb):
    plain, _ = prepare(glb(), BASE | {"base": "square", "size_mm": 80.0})
    signed, _ = prepare(glb(), BASE | {"base": "square", "size_mm": 80.0, "label": "KLÅPARP"})
    # The raised sign reaches further forward (smaller y) than the bare plate front.
    assert signed.vertices[:, 1].min() < plain.vertices[:, 1].min() - 0.3
    assert signed.is_watertight
    # An empty label is exactly the same as no label.
    blank, _ = prepare(glb(), BASE | {"base": "square", "size_mm": 80.0, "label": "   "})
    assert blank.vertices[:, 1].min() == pytest.approx(plain.vertices[:, 1].min())
    # No base, no front to write on: the label is ignored, not a crash.
    none, _ = prepare(glb(), BASE | {"base": "none", "label": "IGNORED"})
    assert "label_faces" not in none.metadata


def test_label_gets_its_own_colour_in_colour_prints(glb):
    m, stats = prepare(glb(), COLOURS | {"base": "square", "size_mm": 80.0, "label": "WIN"})
    shown = {tuple(c[:3]) for c in m.metadata["face_colours"][:, :3].tolist()}
    assert len(stats["colours"]) == 4  # two model colours, the base, and the label
    assert (238, 238, 238) in shown  # the label's own contrasting filament
    assert (58, 58, 58) in shown  # the base keeps its own
    # A single-colour print keeps the geometry but adds no extra filament.
    solo, solo_stats = prepare(glb(), BASE | {"base": "square", "size_mm": 80.0, "label": "WIN", "colours": 0})
    assert solo.is_watertight
    assert not solo_stats["colours"]


def test_label_handles_unicode_and_clips_at_the_api():
    from app.mesh import text

    assert text.label_mesh("ÅÄÖ café", 40, 6) is not None  # Latin + Swedish letters render
    assert text.label_mesh("   ", 40, 6) is None  # whitespace only = no sign
    long = text.label_mesh("A" * 60, 80, 6)  # over-long still builds (the API clips to 40 first)
    assert long is not None
    assert long.is_watertight


def test_small_eye_gets_its_own_colour_but_dots_disappear(tmp_path):
    ball = trimesh.creation.icosphere(subdivisions=6, radius=50)
    c = np.tile([200, 140, 80, 255], (len(ball.vertices), 1)).astype(np.uint8)
    c[ball.vertices[:, 2] < 0] = [150, 95, 45, 255]
    v = ball.vertices
    c[np.linalg.norm(v - [0, 0, 50], axis=1) < 4] = [40, 200, 60, 255]  # eye, about 50 mm2 on a 100 mm model
    c[np.linalg.norm(v - [0, 50, 0], axis=1) < 0.8] = [40, 200, 60, 255]  # dot
    ball.visual = trimesh.visual.ColorVisuals(ball, vertex_colors=c)
    ball.export(tmp_path / "ball.glb")
    m, stats = prepare(str(tmp_path / "ball.glb"), COLOURS | {"size_mm": 100.0, "colours": 3})
    green = m.metadata["face_colours"][:, 1] > 180
    assert 25 < m.area_faces[green].sum() < 80
    spread = np.ptp(m.triangles_center[green], axis=0)
    assert spread.max() < 12
    assert len(stats["colours"]) == 3


def test_clean_colours_ignore_shadows_and_never_look_alike(tmp_path):
    ball = trimesh.creation.icosphere(subdivisions=6, radius=50)
    v = ball.vertices
    shade = 0.75 + 0.25 * v[:, :1] / 50  # lit from one side
    c = np.c_[np.array([210, 150, 90]) * shade, np.full(len(v), 255)]
    c[np.linalg.norm(v - [0, 0, 50], axis=1) < 6, :3] = [40, 200, 60]
    ball.visual = trimesh.visual.ColorVisuals(ball, vertex_colors=c.astype(np.uint8))
    ball.export(tmp_path / "ball.glb")
    found = {}
    for palette in ("exact", "clean"):
        _, stats = prepare(str(tmp_path / "ball.glb"), COLOURS | {"colours": 6, "palette": palette})
        found[palette] = [c["auto"] for c in stats["colours"]]
    assert len(found["exact"]) == 6  # shadows become filaments of their own
    assert len(found["clean"]) <= 3
    assert any(int(h[3:5], 16) > 180 for h in found["clean"])  # the green spot is still there


def test_one_coloured_model_does_not_invent_colours(tmp_path):
    trimesh.creation.box().export(tmp_path / "box.glb")
    _, stats = prepare(str(tmp_path / "box.glb"), COLOURS | {"colours": 8})
    assert len(stats["colours"]) == 1


def test_coloured_files_carry_exactly_the_chosen_colours(glb, tmp_path):
    m, stats = prepare(glb(), COLOURS)
    export.write_all(m, tmp_path / "out")
    wanted = {c["hex"] for c in stats["colours"]}
    with zipfile.ZipFile(tmp_path / "out/model.3mf") as z:
        text = z.read("3D/3dmodel.model").decode()
    assert '<m:colorgroup id="2"><m:color color="#' in text  # Bambu Studio compares the prefix literally
    root = ET.fromstring(text)
    ns = {"c": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
          "m": "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"}  # fmt: skip
    table = [e.get("color") for e in root.iterfind(".//m:color", ns)]
    assert {c[:7] for c in table} == wanted
    triangles = root.findall(".//c:triangle", ns)
    assert all(t.get("pid") == "2" and t.get("p1") == t.get("p2") == t.get("p3") for t in triangles)
    got = np.array([[int(table[int(t.get("p1"))][i : i + 2], 16) for i in (1, 3, 5)] for t in triangles])
    assert (got == m.metadata["face_colours"][:, :3]).all()
    obj = trimesh.load_mesh(tmp_path / "out/model.obj", process=False)
    assert len(np.unique(np.asarray(obj.visual.vertex_colors), axis=0)) == 2
    view = trimesh.load(tmp_path / "out/model.glb", force="mesh", process=False)
    c = np.asarray(view.visual.vertex_colors)[view.faces]
    assert (c == c[:, :1]).all()  # sharp borders: no triangle mixes colours
    assert is_solid(load(str(tmp_path / "out/model.glb"))[0])


def test_loose_parts_are_removed_and_overlapping_ones_fused():
    def ball(r, x):
        b = trimesh.creation.icosphere(subdivisions=3, radius=r)
        b.apply_translation([x, 0, 0])
        return b

    m = fuse(trimesh.util.concatenate([ball(10, 0), ball(2, 10), ball(1.5, 30)]))
    assert m.body_count == 2  # the eye is part of the head now
    out, removed = drop_loose(m)
    assert (out.body_count, removed) == (1, 1)
    assert out.bounds[1][0] == pytest.approx(12, abs=0.1)
    big = trimesh.util.concatenate([ball(10, 0), ball(8, 30)])
    assert drop_loose(big)[1] == 0  # two real figures both stay


def test_hollow_model_keeps_its_inside():
    inner = trimesh.creation.icosphere(radius=5)
    inner.invert()
    m = trimesh.util.concatenate([trimesh.creation.icosphere(radius=10), inner])
    assert fuse(m).volume == pytest.approx(m.volume)
