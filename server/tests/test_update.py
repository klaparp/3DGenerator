"""Update button: what may be installed (app/update.py) and how files are replaced (portable/start.py)."""

import os
import subprocess
import sys
import time
import zipfile

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from app import update
from app.errors import AppError

from . import update_stand as stand
from .conftest import upload

start = stand.load("portable/start.py")
KEY = Ed25519PrivateKey.generate()
NEW = "99.0.1"
SMALL = {
    "Start.bat": b"new bat",
    "uv.exe": b"new uv",
    "app/portable/start.py": b"new start",
    "app/server/pyproject.toml": f'[project]\nversion = "{NEW}"\n'.encode(),
    "app/server/uv.lock": b"",
}


@pytest.fixture
def www(tmp_path):
    folder = tmp_path / "www"
    stand.publish(folder, NEW, KEY, SMALL)
    server = stand.web(folder)
    yield folder, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def app(www, make, tmp_path):
    return make(update_dir=tmp_path / "update", update_url=www[1], update_key=KEY.public_key().public_bytes_raw().hex())


def settle(client, folder):
    end = time.time() + 20
    while time.time() < end:
        u = client.get("/api/update").json()
        if u["stage"] != "downloading" and (u["error"] or u["stage"] is None):
            return u
        if u["stage"] == "installing" and (folder / "ready").exists():
            return u
        time.sleep(0.02)
    raise AssertionError(u)


def run(client, tmp_path):
    assert client.post("/api/update/check", json={}).status_code == 200
    r = client.post("/api/update/install", json={})
    assert r.status_code == 202, r.text
    return settle(client, tmp_path / "update")


def test_no_update_button_outside_the_portable_version(make):
    client = make()
    assert client.get("/api/config").json()["updates"] is False
    for r in (
        client.get("/api/update"),
        client.post("/api/update/check", json={}),
        client.post("/api/update/install", json={}),
    ):
        assert r.status_code == 404


def test_found_by_itself_at_start_and_unpacked_on_request(app, tmp_path):
    end = time.time() + 10
    while not (u := app.get("/api/update").json())["version"] and time.time() < end:
        time.sleep(0.02)
    assert (u["version"], u["notes"], u["stage"], u["error"]) == (NEW, "- Ny färg", None, None)
    assert u["checked_at"] > 1_700_000_000_000
    assert app.get("/api/config").json()["updates"] is True
    assert not (tmp_path / "update").exists()  # nothing is fetched before the click
    assert run(app, tmp_path)["stage"] == "installing"
    folder = tmp_path / "update"
    assert (folder / "ready").read_text() == NEW
    assert {str(p.relative_to(folder / "new")) for p in (folder / "new").rglob("*") if p.is_file()} == set(SMALL)
    _, image = upload(app)
    pid = app.get("/api/projects").json()[0]["id"]
    body = {"request_id": "abcdefgh1", "image_id": image, "engine": "relief"}
    r = app.post(f"/api/projects/{pid}/model", json=body)
    assert (r.status_code, r.json()["code"]) == (409, "updating")  # no work that the restart would interrupt


def test_not_while_a_job_is_running(app):
    pid, image = upload(app)
    app.app.state.db.add_job(pid, "model", {"engine": "local", "image_id": image}, "abcdefgh2", None, 0)
    app.post("/api/update/check", json={})
    r = app.post("/api/update/install", json={})
    assert (r.status_code, r.json()["code"]) == (409, "update_busy")


def test_older_and_equal_versions_are_ignored(app, www):
    for version in ("0.0.1", update.version_of(stand.ROOT / "server/pyproject.toml")):
        stand.publish(www[0], version, KEY, SMALL)
        u = app.post("/api/update/check", json={}).json()
        assert u["version"] is None
    assert app.post("/api/update/install", json={}).json()["code"] == "update_none"
    assert update.newer("0.10.0", "0.9.9")
    assert not update.newer("0.7.0", "0.7.0")


@pytest.mark.parametrize("what", ["other key", "changed sums", "notes", "no zip in sums", "bad signature"])
def test_untrusted_releases_are_never_offered(app, www, what):
    folder = www[0]
    if what == "other key":
        stand.publish(folder, "99.0.2", Ed25519PrivateKey.generate(), SMALL)
    elif what == "changed sums":
        (folder / "SHA256SUMS").write_bytes((folder / "SHA256SUMS").read_bytes().replace(b"a", b"b"))
    elif what == "notes":
        (folder / f"notes-{NEW}.txt").write_text("changed")
    elif what == "no zip in sums":
        (folder / "latest.txt").write_text("3d-generator-portable-99.9.9.zip")
    else:
        (folder / "SHA256SUMS.sig").write_text("<html>")
    r = app.post("/api/update/check", json={})
    assert (r.status_code, r.json()["code"]) == (502, "update_untrusted")


def test_server_problems_are_explained(app, www):
    (www[0] / "latest.txt").write_text("../../evil")
    assert app.post("/api/update/check", json={}).json()["code"] == "update_broken"
    (www[0] / "latest.txt").unlink()
    assert app.post("/api/update/check", json={}).json()["code"] == "update_unreachable"
    assert app.get("/api/health").json() == {"ok": True}


def test_changed_or_cut_download_is_thrown_away(app, www, tmp_path):
    package = www[0] / f"3d-generator-portable-{NEW}.zip"
    data = package.read_bytes()
    app.post("/api/update/check", json={})
    for bad in (data[:-20], data[:50] + b"X" + data[51:]):
        package.write_bytes(bad)
        u = run(app, tmp_path)
        assert (u["stage"], u["error"]) == (None, "update_untrusted")
        assert not (tmp_path / "update" / "ready").exists()
    package.write_bytes(data)
    assert run(app, tmp_path)["error"] is None


@pytest.mark.parametrize(
    "name",
    ["3D-Generator/../x", "3D-Generator/app/../../x", "/etc/x", "3D-Generator/data/app.db", "3D-Generator/DATA/x", "x", "3D-Generator/app/C:x",
     "3D-Generator\\app\\x", "3D-Generator/app//x", "3D-Generator/app/x.", "3D-Generator/data", "3D-Generator/app/a:b"],
)  # fmt: skip
def test_files_cannot_be_put_outside_the_program(tmp_path, name):
    with pytest.raises(AppError):
        update.target_name(name)


def test_incomplete_or_mislabelled_packages(tmp_path):
    for i, files in enumerate(({k: v for k, v in SMALL.items() if k != "Start.bat"}, SMALL)):
        stand.package_windows.write(tmp_path / "p.zip", files)
        with pytest.raises(AppError):
            update.unpack(tmp_path / "p.zip", tmp_path / str(i), "99.0.2")
    (tmp_path / "p.zip").write_text("no zip")
    with pytest.raises(AppError):
        update.unpack(tmp_path / "p.zip", tmp_path / "c", NEW)
    with zipfile.ZipFile(tmp_path / "l.zip", "w") as z:
        info = zipfile.ZipInfo("3D-Generator/app/link")
        info.external_attr = 0o120777 << 16
        z.writestr(info, "/etc/passwd")
    with pytest.raises(AppError):
        update.unpack(tmp_path / "l.zip", tmp_path / "d", NEW)


def test_every_file_of_the_real_package_is_accepted():
    for name in stand.release(NEW, KEY):
        assert update.target_name(f"3D-Generator/{name}") == name


# --- replacing the files ---


OLD_FILES = {"Start.bat": b"old bat", "uv.exe": b"old uv", "app/portable/start.py": b"old start", "app/gone.txt": b"gone",
             "data/app.db": b"mine", "models/big": b"mine", "LAS-MIG.txt": b"text"}  # fmt: skip


@pytest.fixture
def prepared(tmp_path):
    root = stand.unpacked(tmp_path / "prog", OLD_FILES)
    stand.unpacked(root / "runtime/update/new", SMALL)
    (root / "runtime/update/ready").write_text(NEW)
    return root


def state(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file() and p.parts[len(root.parts)] != "runtime" and p.suffix != ".old"}  # fmt: skip


UPDATED = {**SMALL, "data/app.db": b"mine", "models/big": b"mine", "LAS-MIG.txt": b"text"}


def test_files_are_replaced_and_mine_are_kept(prepared):
    said = []
    assert start.apply_update(prepared, said.append)
    assert state(prepared) == UPDATED
    assert os.listdir(prepared / "runtime/update") == []
    assert not start.apply_update(prepared, said.append)


def test_a_locked_file_brings_the_old_version_back(prepared, monkeypatch):
    real = start.put

    def put(src, dst):
        if dst.name == "uv.lock":
            raise PermissionError("locked")
        real(src, dst)

    monkeypatch.setattr(start, "put", put)
    said = []
    assert not start.apply_update(prepared, said.append)
    assert state(prepared) == OLD_FILES
    assert "locked" in " ".join(said)
    assert (prepared / "runtime/update/failed").read_text() == NEW
    assert not (prepared / "runtime/update/ready").exists()


@pytest.mark.parametrize("after", range(6))
def test_power_cut_in_the_middle_is_continued(prepared, monkeypatch, after):
    real, left = start.put, [after]

    def put(src, dst):
        if not left[0]:
            raise KeyboardInterrupt
        left[0] -= 1
        real(src, dst)

    monkeypatch.setattr(start, "put", put)
    try:
        start.apply_update(prepared, print)
    except KeyboardInterrupt:
        monkeypatch.setattr(start, "put", real)
        assert start.apply_update(prepared, print)
    assert state(prepared) == UPDATED


def test_a_file_held_for_a_moment_is_tried_again(monkeypatch):
    monkeypatch.setattr(start.time, "sleep", lambda s: None)
    tries = []

    def action():
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError
        return "ok"

    assert start.patiently(action) == "ok"
    with pytest.raises(FileNotFoundError):
        start.patiently(lambda: os.stat("/nowhere"), 3)


def test_failure_is_shown_after_the_restart(make, www, tmp_path):
    (tmp_path / "update").mkdir()
    (tmp_path / "update/failed").write_text(NEW)
    client = make(update_dir=tmp_path / "update", update_url=www[1])
    assert client.get("/api/update").json()["error"] == "update_failed"
    assert not (tmp_path / "update/failed").exists()


def test_start_bat_survives_being_replaced():
    bat = (stand.ROOT / "portable/Start.bat").read_text()
    block = bat[bat.index("\n(\n") : bat.index("\n)\n\n:notunpacked")]
    assert "start.py" in block
    assert "if errorlevel 75 if not errorlevel 76 (" in block
    assert block.rstrip().endswith("exit /b")  # nothing is read from the file after the program has run


def test_release_zip_is_reproducible(tmp_path):
    assert stand.package_windows.write(tmp_path / "a.zip", SMALL) == stand.package_windows.write(
        tmp_path / "b.zip", SMALL
    )


def test_publishing_refuses_a_foreign_key(tmp_path):
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

    key = tmp_path / "key"
    key.write_bytes(KEY.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    env = {**os.environ, "RELEASE_KEY_FILE": str(key), "LM_PUBLISH_TOKEN": "x", "LM_URL": "http://127.0.0.1:9", "LM_PUBLIC_URL": "http://127.0.0.1:9"}  # fmt: skip
    r = subprocess.run([sys.executable, str(stand.ROOT / "scripts/publish_release.py")], env=env, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 1
    assert "does not match" in r.stderr
