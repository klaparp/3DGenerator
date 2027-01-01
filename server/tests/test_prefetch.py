"""Up-front model download (app/prefetch.py). No network: weights.* and models_folder are faked."""

import asyncio

import app.prefetch as pf_mod
from app.config import Config
from app.prefetch import Prefetch


def _fake_weights(monkeypatch, tmp_path, calls, cutout=None):
    monkeypatch.setattr(pf_mod, "models_folder", lambda: tmp_path)

    def fake_cutout(folder):
        calls.append(("cutout", None))
        if cutout:
            cutout()
        return folder / "cut"

    def fake_model(folder, which, progress):
        calls.append(("model", which))
        progress(1.0)  # drives Prefetch.percent to 100 via the real callback
        return folder / "m"

    monkeypatch.setattr(pf_mod.weights, "cutout", fake_cutout)
    monkeypatch.setattr(pf_mod.weights, "model", fake_model)


def test_download_fetches_only_the_enabled_engines(tmp_path, monkeypatch):
    calls: list = []
    _fake_weights(monkeypatch, tmp_path, calls)

    p = Prefetch(Config(data_dir=tmp_path, local_3d="x"), lambda: False)
    assert p.available is True
    p._download()
    assert [c[0] for c in calls] == ["cutout", "model", "model"]  # 3D only: cutout + both shape models, no cartoon
    assert [c[1] for c in calls[1:]] == [pf_mod.weights.TRIPOSR, pf_mod.weights.TRIPOSG]
    assert p.percent == 100

    calls.clear()
    both = Prefetch(Config(data_dir=tmp_path, local_3d="x", local_cartoon="y"), lambda: False)
    both._download()
    assert [c[0] for c in calls] == ["cutout", "model", "model", "model"]  # + the cartoon model
    assert calls[3][1] is pf_mod.weights.QWEN_IMAGE

    calls.clear()
    Prefetch(Config(data_dir=tmp_path, local_3d="x"), lambda: False, triposg=False)._download()
    assert [c[1] for c in calls[1:]] == [pf_mod.weights.TRIPOSR]  # a small card skips TripoSG


def test_not_available_without_a_local_engine(tmp_path):
    assert Prefetch(Config(data_dir=tmp_path), lambda: False).available is False


def test_run_records_done_then_error(tmp_path, monkeypatch):
    calls: list = []
    _fake_weights(monkeypatch, tmp_path, calls)
    p = Prefetch(Config(data_dir=tmp_path, local_3d="x"), lambda: False)
    asyncio.run(p._run())
    assert p.done is True
    assert p.error is None
    assert p.stage is None
    assert p.percent == 100

    def boom():
        raise ValueError("disk_full")

    _fake_weights(monkeypatch, tmp_path, calls, cutout=boom)
    q = Prefetch(Config(data_dir=tmp_path, local_3d="x"), lambda: False)
    asyncio.run(q._run())
    assert q.error == "disk_full"
    assert q.done is False
    assert q.stage is None
