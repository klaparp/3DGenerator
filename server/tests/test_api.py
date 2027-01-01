import io
import logging
import time
import tomllib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from app import db as dbmod
from app.images import normalise
from app.main import host_allowed

from .conftest import upload, wait
from .fake_openrouter import KEY


def cartoon(c, pid, img, rid="req-cartoon-1", **kw):
    return c.post(f"/api/projects/{pid}/cartoon", json={"request_id": rid, "image_id": img, "style": "toy"} | kw)


def model(c, pid, img, rid="req-model-1", engine="ai", **kw):
    return c.post(f"/api/projects/{pid}/model", json={"request_id": rid, "image_id": img, "engine": engine} | kw)


def test_full_ai_journey(ai, fake):
    pid, img = upload(ai)
    assert cartoon(ai, pid, img, extra="röd hatt").status_code == 202
    p = wait(ai, pid)
    toon = next(i for i in p["images"] if i["kind"] == "cartoon")
    assert "röd hatt" in fake.last_image["prompt"]
    assert fake.last_image["input_references"][0]["image_url"]["url"].startswith("data:image/")
    assert p["jobs"][0]["cost_usd"] == 0.04
    assert model(ai, pid, toon["id"]).status_code == 202
    p = wait(ai, pid)
    assert [j["status"] for j in p["jobs"]] == ["done"] * 3, p["jobs"]
    assert next(j for j in p["jobs"] if j["type"] == "model")["cost_usd"] == 1.3
    assert fake.submits == 1
    assert fake.leaks == []
    assert fake.last_3d["face_count"] == 300_000
    pr = p["prints"][0]
    assert pr["stats"]["solid"]
    for fmt, magic in {"3mf": b"PK", "glb": b"glTF", "obj": b"# 3D", "stl": b""}.items():
        r = ai.get(f"/api/prints/{pr['id']}/{fmt}")
        assert r.status_code == 200
        assert r.content.startswith(magic)
        assert f"katt_100mm.{fmt}" in r.headers["content-disposition"]
    cfg = ai.get("/api/config").json()
    assert (cfg["models_today"], cfg["images_today"], cfg["price_3d_usd"]) == (1, 1, 1.3)


def test_print_label_is_cleaned_and_clipped():
    from app.main import PrintIn

    base = {"request_id": "req-label-1", "size_mm": 50}
    assert (
        PrintIn(**base, label="  Anna\u202e\t\x00 Berg  ").label == "Anna Berg"
    )  # control/bidi out, whitespace folded
    assert PrintIn(**base, label="x" * 60).label == "x" * 40  # clipped to 40
    assert PrintIn(**base).label == ""  # default is no label


def test_free_relief_and_new_print_without_key(make):
    c = make()
    pid, img = upload(c)
    assert cartoon(c, pid, img).json()["code"] == "no_key"
    assert model(c, pid, img).json()["code"] == "no_key"
    assert model(c, pid, img, engine="relief").status_code == 202
    p = wait(c, pid)
    mid = p["models"][0]["id"]
    r = c.post(f"/api/models/{mid}/print", json={"request_id": "req-print-1", "size_mm": 50, "base": "square"})
    assert r.status_code == 202
    p = wait(c, pid)
    assert len(p["prints"]) == 2
    assert max(p["prints"][0]["stats"]["size_mm"]) == pytest.approx(50, abs=0.01)
    assert c.get("/api/config").json()["models_today"] == 0


def test_local_openai_compatible_server(fake, make):
    c = make(local_image_url=f"{fake.url}/v1", local_image_model="flux-local")
    pid, img = upload(c)
    assert cartoon(c, pid, img, provider="local").status_code == 202
    p = wait(c, pid)
    assert len(p["images"]) == 2
    assert fake.last_image["model"] == "flux-local"
    assert c.get("/api/config").json()["images_today"] == 0


def test_double_click_orders_once(ai, fake):
    pid, img = upload(ai)
    with ThreadPoolExecutor(8) as ex:
        ids = {r.json()["id"] for r in ex.map(lambda _: model(ai, pid, img), range(8))}
    assert len(ids) == 1
    wait(ai, pid)
    assert fake.submits == 1


def test_daily_limit_holds_under_parallel_requests_and_deletion(fake, make):
    c = make(openrouter_key=KEY, openrouter_url=f"{fake.url}/api", max_images_per_day=3)
    pid, img = upload(c)
    with ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(lambda i: cartoon(c, pid, img, f"req-many-{i}").status_code, range(8)))
    assert sorted(codes) == [202] * 3 + [429] * 5
    wait(c, pid)
    assert fake.images == 3
    assert c.delete(f"/api/projects/{pid}").status_code == 200
    pid, img = upload(c)
    assert cartoon(c, pid, img, "req-after").json()["code"] == "daily_limit"


def test_limit_resets_at_local_midnight(ai, monkeypatch):
    pid, img = upload(ai)
    cartoon(ai, pid, img)
    wait(ai, pid)
    assert ai.get("/api/config").json()["images_today"] == 1
    tomorrow = dbmod.day_start() + 24 * 3600 * 1000
    monkeypatch.setattr(dbmod, "day_start", lambda: tomorrow)
    assert ai.get("/api/config").json()["images_today"] == 0


@pytest.mark.parametrize(("status", "code"), [(401, "ai_bad_key"), (402, "ai_no_credit"), (429, "ai_busy")])
def test_refused_order_is_reported_and_not_counted(ai, fake, status, code):
    fake.submit_status = status
    pid, img = upload(ai)
    model(ai, pid, img)
    p = wait(ai, pid)
    assert p["jobs"][0]["error_code"] == code
    assert fake.submits == 1  # never retried
    assert ai.get("/api/config").json()["models_today"] == 0


def test_provider_failure_counts_and_shows_reason(ai, fake):
    fake.final = "failed"
    pid, img = upload(ai)
    model(ai, pid, img)
    job = wait(ai, pid)["jobs"][0]
    assert (job["error_code"], job["error_detail"]) == ("ai_failed", "content refused")
    assert ai.get("/api/config").json()["models_today"] == 1


def test_key_never_leaks(ai, fake, caplog):
    caplog.set_level(logging.DEBUG)
    fake.image_status = 400  # the fake echoes the key in its error text
    pid, img = upload(ai)
    cartoon(ai, pid, img)
    p = wait(ai, pid)
    assert p["jobs"][0]["error_code"] == "ai_rejected"
    assert KEY not in str(p) + ai.get("/api/config").text
    assert KEY not in repr(ai.app.state.__dict__)
    assert not [r for r in caplog.records if r.name in ("jobs", "root") and KEY in r.getMessage()]


@pytest.mark.parametrize("url", ["http://192.168.1.1/x", "file:///etc/passwd", "ftp://a/b", ""])
def test_unsafe_download_address_is_refused(ai, fake, url):
    fake.location = url or "/relative"
    pid, img = upload(ai)
    model(ai, pid, img)
    assert wait(ai, pid)["jobs"][0]["error_code"] == "ai_unexpected"


def test_restart_continues_the_same_order(fake, make):
    kw = {"openrouter_key": KEY, "openrouter_url": f"{fake.url}/api"}
    fake.polls_needed = 10**9
    c = make(**kw)
    pid, img = upload(c)
    model(c, pid, img)
    for _ in range(200):
        if fake.polls > 1:
            break
        time.sleep(0.02)
    c.__exit__(None, None, None)
    fake.polls_needed = 0
    c = make(**kw)
    p = wait(c, pid)
    assert fake.submits == 1
    assert len(p["models"]) == 1
    assert p["jobs"][-1]["status"] == "done"


def test_restart_never_reorders_interrupted_paid_work(fake, make, tmp_path):
    kw = {"openrouter_key": KEY, "openrouter_url": f"{fake.url}/api"}
    c = make(**kw)
    pid, img = upload(c)
    db = c.app.state.db
    params = {"image_id": img, "engine": "ai"}
    job = db.add_job(pid, "model", params, "req-interrupted", "model", 10)
    db.run("UPDATE jobs SET status='running' WHERE id=?", job["id"])
    c.__exit__(None, None, None)
    p = wait(make(**kw), pid)
    assert p["jobs"][0]["error_code"] == "interrupted"
    assert fake.submits == 0


def test_busy_project_cannot_be_deleted(ai, fake):
    fake.polls_needed = 10**9
    pid, img = upload(ai)
    model(ai, pid, img)
    assert ai.delete(f"/api/projects/{pid}").json()["code"] == "busy"
    fake.polls_needed = 0
    wait(ai, pid)
    assert ai.delete(f"/api/projects/{pid}").status_code == 200
    assert ai.get(f"/api/projects/{pid}").status_code == 404
    assert not (ai.app.state.store.root / pid).exists()


def test_images_of_other_projects_are_not_accepted(make):
    c = make()
    _, img_a = upload(c)
    b, _ = upload(c)
    assert model(c, b, img_a, engine="relief").status_code == 404


def test_bad_uploads(make):
    c = make()
    small = io.BytesIO()
    Image.new("RGB", (50, 50)).save(small, "PNG")
    svg = b"<svg xmlns='http://www.w3.org/2000/svg'/>"
    for data, code in [(b"hello", "bad_image"), (svg, "bad_image"), (small.getvalue(), "image_too_small")]:
        assert c.post("/api/projects", files={"file": ("x.png", data)}).json()["code"] == code
    big = c.post("/api/projects", files={"file": ("x.png", b"0" * (22 * 1024 * 1024))})
    assert (big.status_code, big.json()["code"]) == (413, "file_too_large")
    assert c.get("/api/projects").json() == []
    assert list(c.app.state.store.root.iterdir()) == []


def test_metadata_is_removed_and_rotation_applied():
    img = Image.new("RGB", (600, 300), "red")
    exif = Image.Exif()
    exif[0x0112] = 6
    exif[0x010F] = "SecretCamera"
    exif.get_ifd(0x8825)[1] = "N"
    raw = io.BytesIO()
    img.save(raw, "JPEG", exif=exif)
    assert b"SecretCamera" in raw.getvalue()
    out, mime, w, h = normalise(raw.getvalue())
    assert (mime, w, h) == ("image/jpeg", 300, 600)
    assert b"SecretCamera" not in out
    assert not Image.open(io.BytesIO(out)).getexif()


def test_storage_limit(make):
    c = make(max_storage_gb=0)
    upload(c)
    assert c.post("/api/projects", files={"file": ("x.png", b"")}).json()["code"] == "storage_full"


def test_cross_site_writes_and_rebinding_are_blocked(make):
    c = make()
    pid, _ = upload(c)
    assert c.delete(f"/api/projects/{pid}", headers={"Origin": "http://evil.example"}).status_code == 403
    assert c.delete(f"/api/projects/{pid}", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert c.get("/api/projects", headers={"Host": "evil.example"}).status_code == 421
    assert c.get("/api/projects", headers={"Host": "192.168.1.50:3300"}).status_code == 200
    assert host_allowed("myserver:3300", ())
    assert host_allowed("3d.klaparp.se", ("3d.klaparp.se",))
    assert not host_allowed("", ())


@pytest.mark.parametrize("path", ["/api/images/../../x", "/api/images/zz", "/api/prints/zz/stl", "/api/nope"])
def test_unknown_paths(make, path):
    assert make().get(path).status_code == 404


def test_validation_names_the_field(make):
    c = make()
    pid, img = upload(c)
    r = model(c, pid, img, engine="relief", depth=9)
    assert (r.status_code, r.json()) == (400, {"code": "invalid", "detail": "depth"})
    assert cartoon(c, pid, img, style="custom").json()["code"] == "style_text_missing"


def put_key(c, key):
    return c.put("/api/settings/openrouter-key", json={"key": key})


def test_key_from_the_ui_enables_ai_and_survives_restart(fake, make, tmp_path):
    kw = {"openrouter_url": f"{fake.url}/api"}
    c = make(**kw)
    assert c.get("/api/config").json()["openrouter"] is False
    r = put_key(c, f"  {KEY}\n")
    assert r.status_code == 200
    cfg = c.get("/api/config")
    assert (cfg.json()["openrouter"], cfg.json()["key_source"], cfg.json()["key_hint"]) == (True, "gui", "…CRET")
    assert cfg.json()["price_3d_usd"] == 1.3
    assert KEY not in cfg.text + r.text
    assert (tmp_path / "openrouter.key").stat().st_mode & 0o777 == 0o600
    c.__exit__(None, None, None)
    c = make(**kw)
    pid, img = upload(c)
    assert cartoon(c, pid, img).status_code == 202
    assert wait(c, pid)["jobs"][0]["status"] == "done"
    assert c.delete("/api/settings/openrouter-key").status_code == 200
    assert not (tmp_path / "openrouter.key").exists()
    assert model(c, pid, img).json()["code"] == "no_key"


def test_bad_keys_are_not_saved_and_not_echoed(fake, make, tmp_path):
    c = make(openrouter_url=f"{fake.url}/api")
    r = put_key(c, "sk-or-v1-wrong-key")
    assert (r.status_code, r.json()["code"]) == (400, "ai_bad_key")
    r = put_key(c, "short key with spaces")
    assert r.json() == {"code": "invalid", "detail": "key"}
    fake.management = True
    assert put_key(c, KEY).json()["code"] == "ai_management_key"
    assert not (tmp_path / "openrouter.key").exists()
    c = make(openrouter_url="http://127.0.0.1:9/api")
    assert put_key(c, KEY).json()["code"] == "ai_unreachable"


def test_ui_key_wins_over_env_and_env_returns_after_removal(fake, make):
    c = make(openrouter_key="sk-or-from-env-0000", openrouter_url=f"{fake.url}/api")
    assert c.get("/api/config").json()["key_source"] == "env"
    put_key(c, KEY)
    assert c.get("/api/config").json()["key_source"] == "gui"
    c.delete("/api/settings/openrouter-key")
    assert c.get("/api/config").json()["key_hint"] == "…0000"


def test_key_is_locked_while_an_order_is_running(ai, fake):
    fake.polls_needed = 10**9
    pid, img = upload(ai)
    model(ai, pid, img)
    assert put_key(ai, KEY).json()["code"] == "key_in_use"
    assert ai.delete("/api/settings/openrouter-key").json()["code"] == "key_in_use"
    fake.polls_needed = 0
    wait(ai, pid)
    assert put_key(ai, KEY).status_code == 200


def test_other_sites_cannot_change_the_key(make):
    r = make().put("/api/settings/openrouter-key", json={"key": KEY}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


def test_colours_through_the_api(ai):
    pid, img = upload(ai)
    model(ai, pid, img)
    p = wait(ai, pid)
    first = p["prints"][0]
    assert first["params"]["colours"] == 7
    assert first["params"]["drop_loose"] is True
    assert len(first["stats"]["colours"]) >= 2
    url = f"/api/models/{first['model_id']}/print"
    for bad in (
        {"colours": 9},
        {"colours": 1},
        {"replace": ["red"]},
        {"replace": [None] * 19},  # 8 colours + base + text + 8 painted = 18 rows
        {"smooth": "x"},
        {"palette": "x"},
    ):
        assert ai.post(url, json={"request_id": "req-colour-bad"} | bad).json()["code"] == "invalid"
    r = ai.post(url, json={"request_id": "req-colour-1", "colours": 2, "replace": ["#112233", None]})
    assert r.status_code == 202
    newest = wait(ai, pid)["prints"][0]
    assert newest["stats"]["colours"][0]["hex"] == "#112233"
    assert b'xmlns:m="' in zipfile.ZipFile(io.BytesIO(ai.get(f"/api/prints/{newest['id']}/3mf").content)).read(
        "3D/3dmodel.model"
    )


def test_config_has_prefetch_and_lan_flags_and_prefetch_is_unavailable_without_a_local_engine(ai):
    cfg = ai.get("/api/config").json()
    assert cfg["prefetch"]["available"] is False
    assert cfg["localhost_only"] is False
    assert ai.post("/api/prefetch").status_code == 404  # nothing to download without a local engine


def test_config_tells_the_running_version(ai):
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert ai.get("/api/config").json()["version"] == project["version"]


def test_lan_access_flag_is_written_and_cleared(ai):
    assert ai.put("/api/settings/lan", json={"localhost_only": True}).json()["localhost_only"] is True
    assert ai.get("/api/config").json()["localhost_only"] is True
    assert ai.put("/api/settings/lan", json={"localhost_only": False}).status_code == 200
    assert ai.get("/api/config").json()["localhost_only"] is False


def test_prefetch_waits_for_a_running_local_job(make):
    client = make(local_3d="app.local3d.worker")
    assert client.get("/api/config").json()["prefetch"]["available"] is True
    db = client.app.state.db
    db.insert("projects", {"id": "p1", "name": "n", "created_at": dbmod.now()})
    db.insert(
        "jobs",
        {
            "id": "j1",
            "project_id": "p1",
            "request_id": "rq-prefetch-1",
            "type": "model",
            "params": "{}",
            "status": "running",
            "created_at": dbmod.now(),
        },
    )
    assert client.post("/api/prefetch").json()["code"] == "models_in_use"  # 409: it downloads the same files
