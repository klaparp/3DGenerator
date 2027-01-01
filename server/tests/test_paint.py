import base64
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from app.mesh import export, painting
from app.mesh.prepare import prepare

from .conftest import upload, wait
from .fake_openrouter import figure_glb
from .test_mesh import leaning

BASE = {"size_mm": 80.0, "base": "none", "base_mm": 3.0, "max_faces": 200_000, "solid": "auto"}
COLOURS = BASE | {"colours": 2, "smooth": "normal"}
GREEN, PINK = "#00C040", "#FF30A0"


def rgb(h):
    return [int(h[i : i + 2], 16) for i in (1, 3, 5)]


def is_colour(m, h):
    return (m.metadata["face_colours"][:, :3] == rgb(h)).all(1)


@pytest.fixture
def glb(tmp_path):
    (tmp_path / "in.glb").write_bytes(figure_glb())
    return str(tmp_path / "in.glb")


def store(tmp_path, m, stats, where, colours=((GREEN, GREEN),), frame=True):
    """Saves a painting made on the print mesh `m`; `where`: label per triangle, 255 = not painted."""
    path = tmp_path / "p.paint"
    keep = m.metadata["paint"][1] != painting.NONE if frame else np.ones(len(m.faces), bool)
    painting.save(path, "m", m.triangles[keep], where[keep], list(colours), stats["frame"] if frame else None)
    return str(path)


def spots(m, height=80.0):
    """Label 0 on the front of the head, 1 on its back."""
    c = m.triangles_center / height
    head = c[:, 2] > 0.8
    return np.select([head & (c[:, 1] < -0.05), head & (c[:, 1] > 0.05)], [0, 1], 255).astype(np.uint8)


def test_print_coordinates_lead_exactly_back_to_the_model(glb):
    for p in (BASE, BASE | {"base": "round", "size_mm": 61.7}, BASE | {"base": "square", "label": "ANNA"}):
        m, stats = prepare(glb, p)
        plain, first = prepare(glb, BASE)
        f, g = stats["frame"], first["frame"]
        top = m.triangles_center[:, 2] > 30
        here = (m.triangles_center[top] - f["offset"]) / f["scale"]
        there = (plain.triangles_center - g["offset"]) / g["scale"]
        assert cKDTree(there).query(here)[0].max() < 1e-5


@pytest.mark.parametrize(
    "change",
    [
        {"size_mm": 40.0, "base": "round", "max_faces": 2000},
        {"size_mm": 200.0, "base": "square", "label": "ANNA"},
        {"solid": "always", "base": "round"},
    ],
)
def test_painting_stays_in_place_front_and_back(glb, tmp_path, change):
    m, stats = prepare(glb, COLOURS)
    path = store(tmp_path, m, stats, spots(m), [(GREEN, GREEN), (PINK, PINK)])
    new, after = prepare(glb, COLOURS | change, path)
    assert [c["auto"] for c in after["colours"][:2]] == [c["auto"] for c in stats["colours"]]  # same numbers
    assert [c["hex"] for c in after["colours"] if c.get("painted")] == [GREEN, PINK]
    # Compare in the model's own coordinates.
    f, g = after["frame"], stats["frame"]
    c = (new.triangles_center - f["offset"]) / f["scale"] * g["scale"] + g["offset"]
    for name, y in ((GREEN, -1), (PINK, 1)):
        on = is_colour(new, name)
        assert on.sum() > 10
        assert (c[on][:, 1] * y > 4 - 2.5).all()
        assert (c[on][:, 2] > 64 - 2.5).all()
        inside = (c[:, 1] * y > 4 + 2.5) & (c[:, 2] > 64 + 2.5)
        assert on[inside].all()
        area = m.area_faces[is_colour(prepare(glb, COLOURS, path)[0], name)].sum()
        assert new.area_faces[on].sum() * (g["scale"] / f["scale"]) ** 2 == pytest.approx(area, rel=0.12)
    fixed = new.metadata["paint"][1] == painting.NONE
    assert fixed.any() == (change.get("base", "none") != "none")
    assert not (is_colour(new, GREEN) | is_colour(new, PINK))[fixed].any()


@pytest.mark.parametrize("first", [False, True])
def test_painting_follows_when_the_figure_is_set_down(tmp_path, first):
    """Painted before or after the turn: the paint sits on the same part of the figure."""
    src = leaning(tmp_path, 8)
    m, stats = prepare(src, COLOURS | {"level": first})
    own = lambda mesh, f: (mesh.triangles_center - f["offset"]) / f["scale"] @ np.array(f["turn"])  # noqa: E731
    at = own(m, stats["frame"])
    where = np.where(at[:, 2] > np.quantile(at[:, 2], 0.9), 0, 255).astype(np.uint8)
    new, after = prepare(src, COLOURS | {"level": not first, "size_mm": 50.0}, store(tmp_path, m, stats, where))
    assert stats["frame"]["turn"] != after["frame"]["turn"]
    assert (is_colour(new, GREEN) == (where == 0)).all()
    assert np.allclose(own(new, after["frame"]), at, atol=1e-4)


def test_same_mesh_gets_exactly_the_same_faces(glb, tmp_path):
    p = COLOURS | {"base": "round", "label": "ANNA"}
    m, stats = prepare(glb, p)
    where = np.where(np.random.default_rng(1).random(len(m.faces)) < 0.3, 0, 255).astype(np.uint8)
    new, _ = prepare(glb, p, store(tmp_path, m, stats, where))
    assert (is_colour(new, GREEN) == ((where == 0) & (m.metadata["paint"][1] != 255))).all()


def test_paint_does_not_go_through_a_thin_sheet(tmp_path):
    def sheet(n):
        box = trimesh.creation.box([1, 1, 0.004])
        while len(box.faces) < n:
            box = box.subdivide()
        return box

    fine, coarse = sheet(12_000), sheet(12)
    for a, b in ((fine, coarse), (coarse, fine), (fine, sheet(3_000))):
        labels = np.where(a.face_normals[:, 2] > 0.5, 0, 255).astype(np.uint8)
        out, got, _ = painting.lay(np.asarray(a.triangles), labels, b, 1.0, np.zeros(len(b.faces), bool))
        assert (got[out.face_normals[:, 2] > 0.5] == 0).all()
        assert (got[out.face_normals[:, 2] < -0.5] == 255).all()


def test_large_painted_triangles_keep_their_shape():
    quad = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]], process=False)
    fine = quad
    for _ in range(6):
        fine = fine.subdivide()
    labels = np.array([0, 255], np.uint8)
    m, got, _ = painting.lay(np.asarray(quad.triangles), labels, fine, 1.0, np.zeros(len(fine.faces), bool))
    below = m.triangles_center[:, 0] > m.triangles_center[:, 1]
    assert ((got == 0) == below).mean() > 0.99


def test_a_spot_on_a_flat_side_survives_large_triangles():
    fine, plain = trimesh.creation.box([1, 1, 1]), trimesh.creation.box([1, 1, 1])
    for _ in range(6):
        fine = fine.subdivide()
    c = fine.triangles_center
    spot = (c[:, 2] > 0.49) & (np.linalg.norm(c[:, :2] - 0.2, axis=1) < 0.1)
    fixed = plain.face_normals[:, 2] < -0.5
    m, got, came = painting.lay(np.asarray(fine.triangles), np.where(spot, 0, 255).astype(np.uint8), plain, 1.0, fixed)
    assert m.is_watertight
    assert m.is_winding_consistent
    assert m.volume == pytest.approx(1)
    assert len(m.faces) < 5000
    assert (np.einsum("ij,ij->i", m.face_normals, plain.face_normals[came]) > 0.999).all()
    assert m.area_faces[got == 0].sum() == pytest.approx(fine.area_faces[spot].sum(), rel=0.05)
    where = m.triangles_center[got == 0]
    assert np.linalg.norm(where - [0.2, 0.2, 0.5], axis=1).max() < 0.115


def test_picked_filament_is_replaced_together_with_the_figure(glb, tmp_path):
    m, stats = prepare(glb, COLOURS)
    first = stats["colours"][0]["auto"]
    path = store(tmp_path, m, stats, spots(m), [(first, first), (PINK, PINK)])
    # Base and text come between, more numbers than there are colours: painted ones are not replaced by number.
    p = COLOURS | {"base": "round", "replace": ["#112233", None, "#445566", "#778899"]}
    new, after = prepare(glb, p, path)
    assert [c["hex"] for c in after["colours"]] == ["#112233", stats["colours"][1]["hex"], "#445566", PINK]
    assert [bool(c.get("painted")) for c in after["colours"]] == [False, False, False, True]
    assert not is_colour(new, first).any()
    # A painted colour equal to a replaced one uses that filament.
    path = store(tmp_path, m, stats, spots(m), [("#112233", "#112233"), (PINK, PINK)])
    assert len(prepare(glb, p, path)[1]["colours"]) == 4
    # The base stays its own entry even in the same colour.
    path = store(tmp_path, m, stats, spots(m), [("#445566", "#445566"), (PINK, PINK)])
    assert [c["hex"] for c in prepare(glb, p, path)[1]["colours"]][2:] == ["#445566", "#445566", PINK]


def test_single_colour_version_turns_grey_around_the_painting(glb, tmp_path):
    m, stats = prepare(glb, BASE)
    assert stats["colours"] is None
    where = spots(m)
    where[where == 1] = 255
    new, after = prepare(glb, BASE, store(tmp_path, m, stats, where, [(GREEN, GREEN), (PINK, PINK)]))
    assert [c["hex"] for c in after["colours"]] == ["#C8C8C8", GREEN]  # PINK has no triangles and is no filament
    export.write_all(new, tmp_path / "out")
    text = zipfile.ZipFile(tmp_path / "out/model.3mf").read("3D/3dmodel.model").decode()
    assert text.count("<m:color ") == 2
    assert f'color="{GREEN}FF"' in text


def test_glb_and_stl_keep_the_triangle_order(glb, tmp_path):
    """The page paints GLB triangle number i, the server reads STL triangle number i."""
    for p in (COLOURS | {"base": "round", "label": "ANNA"}, BASE):
        m, _ = prepare(glb, p)
        export.write_all(m, tmp_path / "out")
        assert np.abs(painting.read_stl(tmp_path / "out/model.stl") - m.triangles).max() < 1e-4
        raw = (tmp_path / "out/model.glb").read_bytes()
        size = int.from_bytes(raw[12:16], "little")
        head, body = json.loads(raw[20 : 20 + size]), raw[28 + size :]
        [mesh] = head["meshes"]
        [part] = mesh["primitives"]  # one primitive: three.js makes one geometry with this index
        assert part.get("mode", 4) == 4

        def read(n, kind, width, head=head, body=body):
            a = head["accessors"][n]
            start = head["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
            return np.frombuffer(body, kind, a["count"] * width, start).reshape(-1, width)

        index = read(part["indices"], "<u4", 1).reshape(-1, 3)
        at = read(part["attributes"]["POSITION"], "<f4", 3)[index]
        assert np.abs(np.stack([at[..., 0], -at[..., 2], at[..., 1]], -1) * 1000 - m.triangles).max() < 1e-3


def test_version_without_a_stored_frame(glb, tmp_path):
    p = COLOURS | {"base": "round"}
    m, stats = prepare(glb, p)
    path = store(tmp_path, m, stats, np.minimum(spots(m), 1 + 254 * (spots(m) > 0)), frame=False)
    # Another size first: cannot be placed, so it is refused and not guessed.
    with pytest.raises(ValueError, match="paint_old"):
        prepare(glb, p | {"max_faces": 2000}, path)
    new, _ = prepare(glb, p, path)
    want = spots(m) == 0
    assert (is_colour(new, GREEN) == want).all()
    small, _ = prepare(glb, p | {"size_mm": 40.0, "max_faces": 2000}, path)  # found once, known from now on
    assert is_colour(small, GREEN).any()
    assert (small.triangles_center[is_colour(small, GREEN)][:, 1] < 0).all()


# --- API ---


def b64(a):
    return base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()


def relief(c, rid="req-model-1"):
    pid, img = upload(c)
    r = c.post(f"/api/projects/{pid}/model", json={"request_id": rid, "image_id": img, "engine": "relief"})
    assert r.status_code == 202
    return pid, wait(c, pid)["prints"][0]


def paint(c, pr, faces, colours=(GREEN,), rid="req-paint-1"):
    body = {"request_id": rid, "colours": list(colours), "faces": faces if isinstance(faces, str) else b64(faces)}
    return c.post(f"/api/prints/{pr['id']}/paint", json=body)


def files(c, pid, suffix=".paint"):
    return list(c.app.state.store.project(pid).glob(f"*{suffix}"))


def shown(c, pr):
    """Colour per triangle in the 3MF."""
    import io
    import re

    text = zipfile.ZipFile(io.BytesIO(c.get(f"/api/prints/{pr['id']}/3mf").content)).read("3D/3dmodel.model").decode()
    table = re.findall(r'<m:color color="(#\w{6})FF"', text)
    return np.array(table)[[int(k) for k in re.findall(r' p1="(\d+)"', text)]]


def test_paint_repaint_erase_and_other_settings(make):
    c = make()
    pid, pr = relief(c)
    n = pr["stats"]["faces"]
    stl = painting.read_stl(c.app.state.store.path(pid, pr["id"]) / "model.stl")
    high = np.argsort(-stl[:, :, 2].mean(1))  # what lies low sinks into a base plate
    faces = np.full(n, 255)
    faces[high[:500]] = 0
    assert paint(c, pr, faces).status_code == 202
    p = wait(c, pid)
    first = p["prints"][0]
    assert len(p["prints"]) == 2
    assert first["params"] == pr["params"] | {"paint": first["params"]["paint"]}
    assert (shown(c, first) == np.where(faces == 0, GREEN, "#C8C8C8")).all()

    more = np.full(n, 255)
    more[high[400:700]], more[high[:100]] = 0, 254  # over some of the first, and back to automatic
    assert paint(c, first, more, (PINK,), "req-paint-2").status_code == 202
    second = wait(c, pid)["prints"][0]
    want = np.full(n, "#C8C8C8")
    want[high[100:400]], want[high[400:700]] = GREEN, PINK
    assert (shown(c, second) == want).all()
    state = c.get(f"/api/prints/{second['id']}/paint").json()
    painted = np.frombuffer(base64.b64decode(state["painted"]), np.uint8)
    assert ((painted == 255) == (want == "#C8C8C8")).all()

    # The ordinary form keeps the painting when it sends the id along.
    form = {k: v for k, v in second["params"].items() if k != "model_id"}
    form |= {"request_id": "req-form-1", "size_mm": 50, "base": "square"}
    assert c.post(f"/api/models/{second['model_id']}/print", json=form).status_code == 202
    third = wait(c, pid)["prints"][0]
    assert {GREEN, PINK} <= set(shown(c, third))
    assert paint(c, third, np.full(third["stats"]["faces"], 254), rid="req-paint-3").status_code == 202
    last = wait(c, pid)["prints"][0]
    assert last["params"]["paint"] is None
    assert last["stats"]["colours"] is None
    assert len(files(c, pid)) == 2
    assert c.delete(f"/api/projects/{pid}").status_code == 200
    assert not c.app.state.store.project(pid).exists()


def test_bad_paintings_are_refused_and_leave_nothing(make):
    c = make()
    pid, pr = relief(c)
    n = pr["stats"]["faces"]
    ok = np.zeros(n)
    nine = [f"#0000{i:02X}" for i in range(9)]
    for faces, colours, code in (
        ("%%%%", (GREEN,), "invalid"),
        (b64(ok)[:-1], (GREEN,), "invalid"),
        (ok[:-1], (GREEN,), "paint_mismatch"),
        (np.ones(n), (GREEN,), "invalid"),
        (np.full(n, 253), (GREEN,), "invalid"),
        (np.full(n, 255), (GREEN,), "paint_empty"),
        (ok, (), "invalid"),
        (ok, ("green",), "invalid"),
        (ok, nine, "invalid"),
        ("A" * 2_000_004, (GREEN,), "invalid"),
    ):
        r = paint(c, pr, faces, colours)
        assert (r.status_code, r.json()["code"]) == (400, code)
    assert paint(c, {"id": "0" * 24}, ok).status_code == 404
    assert c.get(f"/api/prints/{'0' * 24}/paint").status_code == 404
    # More than eight in all, over two rounds.
    assert paint(c, pr, np.minimum(np.arange(n), 7), nine[:8]).status_code == 202
    eight = wait(c, pid)["prints"][0]
    assert (
        paint(c, eight, np.where(np.arange(n) == n - 1, 0, 255), (PINK,), "req-paint-2").json()["code"]
        == "paint_colours"
    )
    assert len(files(c, pid)) == 1
    assert not files(c, pid, ".tmp")


def test_painting_belongs_to_one_model(make):
    c = make()
    pid, pr = relief(c)
    paint(c, pr, np.zeros(pr["stats"]["faces"]))
    paint_id = wait(c, pid)["prints"][0]["params"]["paint"]
    img = c.get(f"/api/projects/{pid}").json()["images"][0]["id"]
    c.post(f"/api/projects/{pid}/model", json={"request_id": "req-model-2", "image_id": img, "engine": "relief"})
    other = wait(c, pid)["models"][0]["id"]
    assert other != pr["model_id"]
    _, elsewhere = relief(c, "req-model-3")

    def send(model, paint, rid):
        return c.post(f"/api/models/{model}/print", json={"request_id": rid, "paint": paint})

    assert send(other, paint_id, "req-other-1").status_code == 400
    assert send(elsewhere["model_id"], paint_id, "req-other-2").status_code == 404
    assert send(pr["model_id"], "../../app.db", "req-other-3").status_code == 404
    assert send(pr["model_id"], "0" * 24, "req-other-4").status_code == 404
    assert send(pr["model_id"], paint_id, "req-other-5").status_code == 202
    wait(c, pid)


def test_retries_and_refusals_leave_no_stray_files(make, monkeypatch):
    c = make()
    pid, pr = relief(c)
    faces = np.zeros(pr["stats"]["faces"])
    with ThreadPoolExecutor(6) as ex:
        answers = list(ex.map(lambda _: paint(c, pr, faces), range(6)))
    assert {r.status_code for r in answers} == {202}
    assert len({r.json()["id"] for r in answers}) == 1
    assert len(wait(c, pid)["prints"]) == 2
    assert paint(c, pr, faces).json()["status"] == "done"
    assert len(files(c, pid)) == 1
    monkeypatch.setattr(c.app.state.db, "add_job", lambda *a: (_ for _ in ()).throw(RuntimeError("disk")))
    with pytest.raises(RuntimeError):
        paint(c, pr, faces, rid="req-paint-9")
    assert len(files(c, pid)) == 1


def test_old_version_can_be_painted(make):
    c = make()
    pid, pr = relief(c)
    old = {k: v for k, v in pr["stats"].items() if k != "frame"}
    c.app.state.db.run("UPDATE prints SET stats=? WHERE id=?", json.dumps(old), pr["id"])
    (c.app.state.store.path(pid, pr["id"]) / painting.FACES).unlink()
    assert c.get(f"/api/prints/{pr['id']}/paint").json() == {"painted": None, "auto": None}
    faces = np.where(np.arange(old["faces"]) % 3 == 0, 0, 255)
    paint(c, pr, faces)
    assert (shown(c, wait(c, pid)["prints"][0]) == np.where(faces == 0, GREEN, "#C8C8C8")).all()


def test_laying_a_painting_on_a_large_mesh_is_quick():
    a, b = trimesh.creation.icosphere(subdivisions=7), trimesh.creation.icosphere(subdivisions=6)
    labels = np.where(a.triangles_center[:, 2] > 0, 0, 255).astype(np.uint8)
    start = time.perf_counter()
    _, got, _ = painting.lay(np.asarray(a.triangles) / 2, labels, b, 2.0, np.zeros(len(b.faces), bool))
    assert time.perf_counter() - start < 30
    assert ((got == 0) == (b.triangles_center[:, 2] > 0)).mean() > 0.99
