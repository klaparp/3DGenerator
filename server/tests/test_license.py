"""Open, disclosed usage statistics for the portable build (app/license.py).

The central guarantee under test: the payload is counts, categories, versions and hardware only — never images,
prompts, keys, project names or file contents.
"""

import asyncio
import json

import httpx
from fastapi import FastAPI, Request

from app import license as lic
from app.config import Config
from app.db import Db, now

ALLOWED = {
    "projects",
    "images",
    "cartoons",
    "models",
    "prints",
    "jobs_total",
    "jobs_failed",
    "paid_calls_total",
    "paid_today_image",
    "paid_today_model",
    "jobs_by_type",
    "models_by_engine",
    "images_by_style",
    "errors_top",
    "timing_by_type",
    "timing_model_by_engine",
}
TIMING = {"timing_by_type", "timing_model_by_engine"}


def seeded(tmp_path) -> Db:
    db = Db(tmp_path / "app.db")
    db.insert("projects", {"id": "p1", "name": "secretname", "created_at": now()})
    db.insert("images", {"id": "i1", "project_id": "p1", "kind": "source", "mime": "image/png", "created_at": now()})
    db.insert(
        "images",
        {"id": "i2", "project_id": "p1", "kind": "cartoon", "style": "pixar", "mime": "image/png", "created_at": now()},
    )
    db.insert("models", {"id": "m1", "project_id": "p1", "engine": "ai", "created_at": now()})
    db.insert(
        "prints", {"id": "r1", "project_id": "p1", "model_id": "m1", "params": "{}", "stats": "{}", "created_at": now()}
    )
    db.insert(
        "jobs",
        {
            "id": "j1",
            "project_id": "p1",
            "request_id": "rq1",
            "type": "cartoon",
            "params": json.dumps({"extra": "myprompt"}),
            "status": "done",
            "created_at": now(),
        },
    )
    db.insert(
        "jobs",
        {
            "id": "j2",
            "project_id": "p1",
            "request_id": "rq2",
            "type": "model",
            "params": "{}",
            "status": "failed",
            "error_code": "provider_error",
            "created_at": now(),
        },
    )
    db.insert("paid_calls", {"job_id": "j1", "kind": "image", "created_at": now()})
    return db


def test_key_and_instance_are_made_once_and_kept(tmp_path):
    a = lic.load_or_create(tmp_path)
    assert a["key"].startswith("3DG-")
    assert len(a["instance_id"]) == 32
    b = lic.load_or_create(tmp_path)
    assert (a["key"], a["instance_id"]) == (b["key"], b["instance_id"])  # a restart keeps the same identity
    assert json.loads((tmp_path / "license.json").read_text())["key"] == a["key"]


def test_stats_are_counts_and_categories_only(tmp_path):
    db = seeded(tmp_path)
    stats = lic.collect_stats(db)
    assert set(stats).issubset(ALLOWED)
    assert (stats["projects"], stats["images"], stats["cartoons"], stats["models"], stats["prints"]) == (1, 2, 1, 1, 1)
    assert stats["jobs_by_type"] == {"cartoon": 1, "model": 1}
    assert stats["models_by_engine"] == {"ai": 1}
    assert stats["images_by_style"] == {"pixar": 1}
    assert stats["errors_top"] == {"provider_error": 1}
    assert stats["jobs_failed"] == 1
    assert stats["paid_today_image"] == 1
    # empty timing when no job carries both timestamps
    assert stats["timing_by_type"] == {}
    assert stats["timing_model_by_engine"] == {}
    # every value is a number, a {label: number} map, or (timing) a {label: {metric: number}} map, nothing else
    for k, v in stats.items():
        if k in TIMING:
            assert isinstance(v, dict)
            for row in v.values():
                assert isinstance(row, dict)
                assert all(isinstance(n, (int, float)) for n in row.values())
        else:
            assert isinstance(v, int) or (isinstance(v, dict) and all(isinstance(n, int) for n in v.values()))


def test_timing_is_derived_from_finished_jobs_only(tmp_path):
    """Duration (seconds) and peak graphics memory (GB) per job type and model engine, counts/numbers only."""
    db = Db(tmp_path / "app.db")
    db.insert("projects", {"id": "p1", "name": "n", "created_at": now()})
    db.insert("models", {"id": "ml", "project_id": "p1", "engine": "local", "created_at": now()})

    def job(jid, type_, status, start, dur_s, result_id=None, peak=None):
        db.insert("jobs", {
            "id": jid, "project_id": "p1", "request_id": jid, "type": type_, "params": "{}", "status": status,
            "result_id": result_id, "peak_gb": peak, "created_at": start,
            "started_at": start, "finished_at": None if dur_s is None else start + int(dur_s * 1000),
        })  # fmt: skip

    t = now()
    job("a", "model", "done", t, 30, result_id="ml", peak=5.5)
    job("b", "model", "done", t, 50, result_id="ml", peak=6.0)
    job("c", "print", "done", t, 10)  # no peak: not a GPU job
    job("d", "model", "running", t, None, result_id="ml")  # unfinished: ignored
    job("e", "cartoon", "failed", t, 99)  # not done: ignored

    stats = lic.collect_stats(db)
    model = stats["timing_by_type"]["model"]
    assert model["n"] == 2  # the unfinished/failed ones are not counted
    assert (model["median_s"], model["p90_s"], model["max_s"]) == (30.0, 50.0, 50.0)
    assert (model["peak_gb_median"], model["peak_gb_max"]) == (5.5, 6.0)
    assert stats["timing_by_type"]["print"] == {"n": 1, "median_s": 10.0, "p90_s": 10.0, "max_s": 10.0}
    assert "cartoon" not in stats["timing_by_type"]  # only failed cartoon jobs exist
    assert stats["timing_model_by_engine"]["local"]["n"] == 2
    assert stats["timing_model_by_engine"]["local"]["peak_gb_max"] == 6.0


def test_no_content_can_leak_into_the_payload(tmp_path):
    """Project names, prompts and other free text must never appear in what is sent."""
    db = seeded(tmp_path)
    blob = json.dumps(lic.collect_stats(db))
    for secret in ("secretname", "myprompt"):
        assert secret not in blob


def _cfg(tmp_path, **kw) -> Config:
    return Config(data_dir=tmp_path, update_dir=tmp_path / "u", update_url="http://host:8084/apps/3d-generator", **kw)


def test_url_is_the_server_root_not_the_apps_path(tmp_path):
    r = lic.Reporter(_cfg(tmp_path), Db(tmp_path / "a.db"))
    assert r.url == "http://host:8084"
    assert r.info() == {"enabled": True, "app": "3d-generator", "key": r.license["key"], "url": "http://host:8084"}
    r2 = lic.Reporter(_cfg(tmp_path, license_url="http://other:9000"), Db(tmp_path / "b.db"))
    assert r2.url == "http://other:9000"


def test_register_and_report_send_the_expected_shape(tmp_path, monkeypatch):
    seen = []
    fake = FastAPI()

    @fake.post("/api/v1/app/{path}")
    async def catch(path: str, request: Request):
        seen.append((path, await request.json()))
        return {"status": "ok"}

    transport = httpx.ASGITransport(app=fake)
    real = httpx.AsyncClient
    monkeypatch.setattr(lic.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))

    r = lic.Reporter(_cfg(tmp_path, license_url="http://test"), seeded(tmp_path))

    async def drive():
        await r._post("register", r._base() | {"env": r.env})
        await r._post("report", r._base() | {"env": r.env, "stats": lic.collect_stats(r.db)})

    asyncio.run(drive())

    assert [p for p, _ in seen] == ["register", "report"]
    reg = seen[0][1]
    assert reg["app"] == "3d-generator"
    assert reg["key"].startswith("3DG-")
    assert len(reg["instance_id"]) == 32
    assert reg["version"]
    assert "python" in reg["env"]
    rep = seen[1][1]
    assert rep["stats"]["projects"] == 1
    # the whole report carries no project name or prompt
    assert "secretname" not in json.dumps(rep)
    assert "myprompt" not in json.dumps(rep)
