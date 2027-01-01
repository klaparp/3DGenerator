"""The local engine without PyTorch: cutting out, forming the surface, painting, and the job around it."""

import hashlib
import importlib.util
import json
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from app import jobs, pose
from app.local3d import background, paint, surface, weights, worker

from .conftest import upload, wait

LOCAL = "tests.fake_local3d"


def order(c, pid, img, rid="req-local-1", **kw):
    body = {"request_id": rid, "image_id": img, "engine": "local"} | kw
    return c.post(f"/api/projects/{pid}/model", json=body)


def test_local_model_is_free_and_becomes_a_coloured_print(make, caplog):
    caplog.set_level(logging.INFO)
    c = make(local_3d=LOCAL)
    assert c.get("/api/config").json()["local_3d"] is True
    pid, img = upload(c)
    assert order(c, pid, img).status_code == 202
    p = wait(c, pid)
    assert [j["status"] for j in p["jobs"]] == ["done", "done"]
    assert c.get("/api/config").json()["models_today"] == 0
    assert len(p["prints"][0]["stats"]["colours"]) == 2
    assert "peak 3.30 GB" in caplog.text


@pytest.mark.parametrize(
    ("asked", "used", "cells"), [({}, "triposr", 128), ({"local_model": "triposg", "quality": "fast"}, "triposg", 128)]
)
def test_the_local_model_is_triposr_unless_another_is_chosen(make, tmp_path, asked, used, cells):
    c = make(local_3d=LOCAL)
    pid, img = upload(c)
    assert order(c, pid, img, **asked).status_code == 202
    p = wait(c, pid)
    assert p["models"][0]["engine"] == used  # also the label in the usage statistics
    with sqlite3.connect(tmp_path / "app.db") as db:
        params = json.loads(db.execute("SELECT params FROM jobs WHERE type = 'model'").fetchone()[0])
    assert (params["engine"], params["local_model"]) == ("local", used)
    assert p["prints"][0]["params"]["colours"] == 7


def test_an_unknown_local_model_is_refused(make):
    c = make(local_3d=LOCAL)
    pid, img = upload(c)
    assert order(c, pid, img, local_model="trellis").status_code == 400


def test_each_local_model_has_its_weights_memory_need_and_quality():
    assert set(weights.SHAPE) == set(worker.NEEDS_GB) == set(jobs.QUALITY)
    assert worker.NEEDS_GB["triposr"] < 3 < worker.NEEDS_GB["triposg"]  # a 4 GB laptop card has about 3 GB free
    repo, revision, size = weights.TRIPOSR
    assert (repo, len(revision), size) == ("stabilityai/TripoSR", 40, weights.CHECKED[repo]["model.ckpt"][0])


def test_a_wrong_weight_file_is_removed(tmp_path):
    path = tmp_path / "model.ckpt"
    path.write_bytes(b"abc")
    good = hashlib.sha256(b"abc").hexdigest()
    weights.verify(path, 3, good)
    assert path.exists()
    with pytest.raises(ValueError, match="download_failed"):
        weights.verify(path, 3, "0" * 64)
    assert not path.exists()


def test_triposr_shapes_are_turned_to_y_up_front_z():
    front, right, up = np.eye(3)[0], np.eye(3)[1], np.eye(3)[2]  # TripoSR: seen from +x, z up, +y to the right
    assert surface.upright(np.array([front, right, up])).tolist() == [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    assert np.linalg.det(surface.upright(np.eye(3))) == pytest.approx(1)  # a turn, not a mirror image


def test_the_cutout_can_have_a_grey_background():
    mask = np.zeros((100, 100), bool)
    mask[10:95, 40:60] = True
    view, cut = background.square(Image.new("RGB", (100, 100), "red"), mask, (1 / 0.85 - 1) / 2, 127)
    assert view.getpixel((0, 0)) == (127, 127, 127)
    assert view.size == (100, 100)  # the subject fills 85 % of the side
    assert cut.sum() == mask.sum()


def test_one_colour_when_painting_is_off(make):
    c = make(local_3d=LOCAL)
    pid, img = upload(c)
    order(c, pid, img, colour=False)
    p = wait(c, pid)
    assert p["prints"][0]["params"]["colours"] == 0
    assert not p["prints"][0]["stats"].get("colours")


@pytest.mark.parametrize(("seed", "code"), [(2, "gpu_memory"), (3, "local3d_failed")])
def test_failures_are_named(make, seed, code):
    c = make(local_3d=LOCAL)
    pid, img = upload(c)
    order(c, pid, img, seed=seed)
    assert wait(c, pid)["jobs"][0]["error_code"] == code


def test_interrupted_run_is_not_started_again_by_itself(make, tmp_path):
    c = make(local_3d=LOCAL)
    pid, img = upload(c)
    order(c, pid, img)
    wait(c, pid)
    c.__exit__(None, None, None)
    with sqlite3.connect(next(tmp_path.glob("*.db"))) as db:
        db.execute("UPDATE jobs SET status = 'running' WHERE type = 'model'")
    jobs = wait(make(local_3d=LOCAL), pid)["jobs"]
    assert "interrupted" in [j["error_code"] for j in jobs]


def redraw(c, pid, img, rid="req-local-9", **kw):
    body = {"request_id": rid, "image_id": img, "style": "toy", "provider": "gpu"} | kw
    return c.post(f"/api/projects/{pid}/cartoon", json=body)


def test_cartoon_on_the_own_card_is_free_and_new_every_time(make, tmp_path):
    c = make(local_cartoon="tests.fake_cartoon")
    assert c.get("/api/config").json()["local_cartoon"] is True
    pid, img = upload(c)
    assert [redraw(c, pid, img, f"req-local-{i}").status_code for i in (1, 2)] == [202, 202]
    p = wait(c, pid)
    assert [i["kind"] for i in p["images"]] == ["original", "cartoon", "cartoon"]
    assert (p["images"][1]["style"], p["images"][1]["width"]) == ("toy", 320)
    assert c.get("/api/config").json()["images_today"] == 0
    seeds = {json.loads(r[0])["seed"] for r in sqlite3.connect(tmp_path / "app.db").execute("SELECT params FROM jobs")}
    assert len(seeds) == 2
    assert not list(tmp_path.rglob("*.tmp"))


STICK = dict(
    head=(0.5, 0.15), neck=(0.5, 0.26), r_shoulder=(0.39, 0.27), r_elbow=(0.23, 0.22), r_wrist=(0.2, 0.08),
    l_shoulder=(0.61, 0.27), l_elbow=(0.65, 0.41), l_wrist=(0.67, 0.54), r_hip=(0.44, 0.52), r_knee=(0.43, 0.72),
    r_ankle=(0.42, 0.92), l_hip=(0.56, 0.52), l_knee=(0.57, 0.72), l_ankle=(0.58, 0.92),
)  # fmt: skip


def test_full_figure_from_a_stick_figure(make, tmp_path):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    figure = {"joints": STICK, "clothes": "custom", "clothes_text": "red overalls", "proportions": "chibi"}
    assert redraw(c, pid, img, figure=figure).status_code == 202
    p = wait(c, pid)
    assert (p["jobs"][0]["status"], p["images"][1]["width"], p["images"][1]["height"]) == ("done", 240, 320)
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize(
    "bad",
    [
        {"joints": {k: v for k, v in STICK.items() if k != "head"}},
        {"joints": STICK | {"head": (0.5, 1.2)}},
        {"joints": STICK | {"tail": (0.5, 0.5)}},
        {"joints": STICK, "clothes": "none"},
        {"joints": STICK, "clothes": "custom", "clothes_text": " "},
    ],
)
def test_a_broken_stick_figure_is_refused(make, bad):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    assert redraw(c, pid, img, figure=bad).status_code == 400


def test_a_lan_server_gets_no_stick_figure(make):
    """It reads one picture only. The cloud services that read two are in test_cloud.py."""
    c = make(local_cartoon="tests.fake_cartoon", local_image_url="http://127.0.0.1:9/v1", local_image_model="x")
    pid, img = upload(c)
    assert redraw(c, pid, img, provider="local", figure={"joints": STICK}).json()["detail"] == "figure"
    assert c.get("/api/config").json()["images_today"] == 0


def test_the_pose_is_drawn_and_described():
    image = np.asarray(pose.draw(STICK))
    assert image.shape == (1024, 768, 3)
    for name in ("head", "r_wrist", "l_ankle"):
        x, y = STICK[name]
        assert image[round(y * 1024), round(x * 768)].max() > 200, name
    text = pose.describe(STICK, "standing")
    assert "left side of the picture is bent and raised" in text or "left side of the picture is raised above" in text
    assert "right side of the picture is hanging down" in text
    hip = pose.describe(STICK | {"r_elbow": (0.24, 0.38), "r_wrist": (0.4, 0.49)}, "standing")
    assert "left side of the picture is bent with the hand on the hip" in hip


def test_the_back_is_drawn_once_per_picture_and_again_when_it_did_not_match(make, tmp_path):
    c = make(local_3d=LOCAL, local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    backs = lambda: [p.stat().st_mtime_ns for p in tmp_path.rglob("*.back")]  # noqa: E731
    order(c, pid, img)
    wait(c, pid)
    assert backs() == []  # only when asked for
    order(c, pid, img, "req-back-1", back=True)
    wait(c, pid)
    first = backs()
    assert len(first) == 1
    order(c, pid, img, "req-back-2", back=True, seed=5)
    wait(c, pid)
    assert backs() == first
    order(c, pid, img, "req-back-3", back=True, seed=4)
    assert wait(c, pid)["jobs"][0]["status"] == "done"
    assert backs() == []


def test_failed_cartoon_on_the_own_card_leaves_nothing(make, tmp_path):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    redraw(c, pid, img, style="custom", extra="FAIL")
    p = wait(c, pid)
    assert (p["jobs"][0]["error_code"], len(p["images"])) == ("gpu_memory", 1)
    assert not list(tmp_path.rglob("*.tmp"))


def test_not_offered_on_the_server(make):
    c = make()
    pid, img = upload(c)
    assert c.get("/api/config").json()["local_3d"] is False
    r = order(c, pid, img)
    assert (r.status_code, r.json()["code"]) == (409, "no_local_3d")
    assert c.get("/api/config").json()["local_cartoon"] is False
    assert redraw(c, pid, img).json()["code"] == "no_local_3d"


def test_surface_of_a_ball_is_exact_and_closed():
    asked = 0

    def ball(p):
        nonlocal asked
        asked += len(p)
        return (0.7 - np.linalg.norm(p, axis=1)) * 20

    v, f = surface.extract(ball, 1.005, 32)
    mesh = trimesh.Trimesh(v, f)
    assert mesh.is_watertight
    assert np.abs(np.linalg.norm(v, axis=1) - 0.7).max() < 0.01
    assert asked < 0.7 * 65**3  # looks closely only near the surface
    with pytest.raises(ValueError, match="empty_model"):
        surface.extract(lambda p: np.full(len(p), -1.0), 1, 8)
    with pytest.raises(ValueError, match="empty_model"):  # inside out: would give a cube
        surface.extract(lambda p: -ball(p), 1.005, 32)


def figure():
    """Tall body with a bump to the right and one towards the viewer, and its picture."""
    parts = [
        trimesh.creation.box([1, 2, 0.6]),
        trimesh.creation.box([0.6, 0.4, 0.4], trimesh.transformations.translation_matrix([0.7, 0.6, 0])),
        trimesh.creation.box([0.4, 0.4, 0.6], trimesh.transformations.translation_matrix([0, 0, 0.4])),
    ]
    mesh = trimesh.boolean.union(parts, engine="manifold")
    mesh = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, 0.06))
    rgb = np.full((300, 300, 3), 255, np.uint8)
    mask = np.zeros((300, 300), bool)
    mask[50:250, 100:200] = mask[70:110, 150:250] = True
    rgb[mask] = [200, 30, 30]
    rgb[:, 200:][mask[:, 200:]] = [30, 30, 200]
    return mesh, Image.fromarray(rgb), mask


def test_shape_is_turned_like_the_picture():
    mesh, _, mask = figure()
    turn, _, _ = paint.orient(mesh, mask)
    assert np.allclose(turn, np.eye(3))
    for wrong in paint.rotations()[1:]:
        turned = trimesh.Trimesh(mesh.vertices @ wrong.T, mesh.faces, process=False)
        turn, overlap, _ = paint.orient(turned, mask)
        # Front and back have the same outline, so only the outline can be promised.
        assert overlap > 0.9, wrong


def test_picture_colours_land_in_the_right_place():
    mesh, picture, mask = figure()
    rgba = paint.paint(mesh, picture, mask)
    v = mesh.vertices
    front = mesh.vertex_normals[:, 2] > 0.9
    assert (rgba[front & (v[:, 0] > 0.6), 2] > 150).all()
    assert (rgba[front & (v[:, 0] < 0.4), 0] > 150).all()
    assert not (rgba[:, :3] > 230).all(axis=1).any()  # the white background is never used
    back = mesh.vertex_normals[:, 2] < -0.9
    assert (rgba[back & (v[:, 0] < 0), 0] > 150).all()


def test_back_picture_is_painted_on_the_back():
    mesh = figure()[0]
    size = np.ptp(mesh.vertices, axis=0)
    h, w = 400, round(400 * size[0] / size[1])
    front, back = (Image.new("RGB", (w, h), c) for c in ("#C83232", "#3232C8"))
    back.paste("#32C832", (0, 0, w // 2, h))  # left in the picture from behind = the figure's left = +x
    mask = np.ones((h, w), bool)
    rgba = paint.paint(mesh, front, mask, (back, mask))
    n, x = mesh.vertex_normals[:, 2], mesh.vertices[:, 0] - mesh.bounds[:, 0].mean()
    assert (rgba[n > 0.5][:, 0] > 150).mean() > 0.95
    behind = n < -0.5
    assert (rgba[behind & (x > 0.1 * size[0])][:, 1] > 150).mean() > 0.95
    assert (rgba[behind & (x < -0.1 * size[0])][:, 2] > 150).mean() > 0.95


def test_a_back_picture_with_another_outline_is_noticed():
    mask = np.zeros((200, 200), bool)
    mask[20:180, 60:140] = mask[20:60, 60:190] = True  # an arm to the right
    assert paint.back_fits(mask, mask[:, ::-1]) > 0.95
    assert paint.back_fits(mask, mask) < 0.75


def test_cutout_drops_dust_and_centres_the_subject():
    mask = np.zeros((200, 300), bool)
    mask[20:180, 40:120] = True
    mask[5:8, 280:283] = True
    kept = background.clean(mask)
    assert kept.sum() == 160 * 80
    view, cut = background.square(Image.new("RGB", (300, 200), "red"), kept)
    assert view.size == (192, 192)
    assert view.getpixel((0, 0)) == (255, 255, 255)
    y, x = np.nonzero(cut)
    assert (y.min(), y.max(), x.min(), x.max()) == (16, 175, 56, 135)
    with pytest.raises(ValueError, match="no_subject"):
        background.clean(np.zeros((50, 50), bool))


# --- the portable start script ---

spec = importlib.util.spec_from_file_location("start", Path(__file__).resolve().parents[2] / "portable" / "start.py")
start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(start)


def test_portable_keeps_everything_in_its_folder(tmp_path):
    mine = {
        "PATH": "x",
        "HF_TOKEN": "secret",
        "PYTHONPATH": "bad",
        "OPENROUTER_API_KEY": "secret",
        "UV_INDEX": "bad",
        "XAI_API_KEY": "secret",
        "CLOUDFLARE_API_TOKEN": "secret",
    }
    env = start.environment(tmp_path, mine)
    assert "secret" not in env.values()
    assert "bad" not in env.values()
    assert env["PATH"] == "x"
    for name in (
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "UV_PROJECT_ENVIRONMENT",
        "TEMP",
        "HF_HOME",
        "MODELS_DIR",
        "DATA_DIR",
    ):
        assert Path(env[name]).is_relative_to(tmp_path), name
    assert env["UV_PYTHON_INSTALL_REGISTRY"] == "0"


@pytest.mark.parametrize("done", ["", "TripoSR-5b521936.complete", "TripoSG-2c1c516d.complete"])
def test_portable_asks_for_model_space_only_without_a_3d_model(tmp_path, done):
    (tmp_path / "models").mkdir()
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "installed").touch()
    if done:
        (tmp_path / "models" / done).touch()
    assert start.needed_gb(tmp_path) == (0 if done else 4)


def test_portable_uses_the_next_port_when_one_is_taken():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        taken = s.getsockname()[1]
        assert start.free_port(taken) > taken


def test_portable_reports_a_failed_installation(tmp_path):
    fake = tmp_path / "uv"
    fake.write_text("#!/bin/sh\necho no network\nexit 2\n")
    fake.chmod(0o755)
    (tmp_path / "app" / "server").mkdir(parents=True)
    start.PACKAGES_GB = start.MODELS_GB = 0
    assert start.main(tmp_path, str(fake), lambda url: pytest.fail("must not open")) == 1
    text = (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")
    assert "no network" in text
    assert "Installationen misslyckades" in text
    assert not (tmp_path / "runtime" / "installed").exists()


def test_start_bat_is_plain_and_registry_free():
    bat = (Path(__file__).resolve().parents[2] / "portable" / "Start.bat").read_text(encoding="utf-8")
    assert bat.isascii()
    assert 'set "UV_PYTHON_INSTALL_REGISTRY=0"' in bat
    for word in ("setx", "reg add", "powershell", "runas"):
        assert word not in bat.lower()


@pytest.mark.parametrize("module", ["worker", "cartoon"])
def test_worker_answers_without_pytorch(module):
    out = subprocess.run(
        [sys.executable, "-m", f"app.local3d.{module}", "{}"], capture_output=True, text=True, timeout=60
    )
    assert json.loads(out.stdout.splitlines()[-1])["code"] == "local3d_failed"
