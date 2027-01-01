"""A small graphics card: what it cannot run is neither offered nor downloaded."""

import pytest

from app import gpu_card

from .conftest import upload


@pytest.mark.parametrize(
    ("total", "cartoon", "low", "triposg"),
    [(3.0, False, False, False), (4.0, True, True, False), (6.0, True, False, True), (None, True, False, True)],
)
def test_the_card_decides_what_is_offered(make, monkeypatch, total, cartoon, low, triposg):
    monkeypatch.setattr(gpu_card, "total_gb", lambda: total)
    client = make(local_3d="tests.fake_local3d", local_cartoon="tests.fake_local3d")
    config = client.get("/api/config").json()
    assert (config["local_cartoon"], config["cartoon_low"], config["triposg"]) == (cartoon, low, triposg)
    if not triposg:
        pid, image = upload(client)
        body = {"image_id": image, "engine": "local", "local_model": "triposg", "request_id": "req-small-card"}
        assert client.post(f"/api/projects/{pid}/model", json=body).json()["code"] == "gpu_memory"


def test_total_memory_is_read_from_nvidia_smi_and_capped(monkeypatch):
    class Out:
        stdout = "4096\n"

    monkeypatch.delenv("LOCAL_3D_DEVICE", raising=False)
    monkeypatch.delenv("LOCAL_3D_MAX_GB", raising=False)
    monkeypatch.setattr(gpu_card.subprocess, "run", lambda *a, **k: Out())
    assert gpu_card.total_gb() == 4.0
    monkeypatch.setenv("LOCAL_3D_MAX_GB", "3")
    assert gpu_card.total_gb() == 3.0
