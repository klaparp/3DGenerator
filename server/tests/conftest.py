import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app import jobs
from app.config import Config
from app.main import create_app

from . import fake_openrouter


@pytest.fixture
def fake():
    app = fake_openrouter.create()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    app.state.url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    yield app.state
    server.should_exit = True
    thread.join(5)


@pytest.fixture
def make(tmp_path):
    """make(**config) -> TestClient on the same data folder every time, so a second call acts as a restart."""
    open_clients = []

    def _make(**kw):
        client = TestClient(create_app(Config(data_dir=tmp_path, poll_seconds=0.05, **kw)), base_url="http://127.0.0.1")
        client.__enter__()
        open_clients.append(client)
        return client

    yield _make
    for c in open_clients:
        try:
            c.__exit__(None, None, None)
        except Exception:
            pass


@pytest.fixture
def ai(fake, make):
    return make(openrouter_key=fake_openrouter.KEY, openrouter_url=f"{fake.url}/api")


def upload(client, data=None, name="katt.png"):
    r = client.post("/api/projects", files={"file": (name, data or fake_openrouter.cartoon_png())})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    return pid, client.get(f"/api/projects/{pid}").json()["images"][0]["id"]


def wait(client, pid, seconds=40):
    end = time.time() + seconds
    while time.time() < end:
        p = client.get(f"/api/projects/{pid}").json()
        if all(j["status"] in ("done", "failed") for j in p["jobs"]):
            return p
        time.sleep(0.05)
    raise AssertionError(p["jobs"])


@pytest.fixture
def seen(monkeypatch):
    """The prompts that reach the worker on the own card."""
    got, real = [], jobs.Jobs._redraw

    async def spy(self, job, image_id, target, prompt, seed, **more):
        got.append(prompt)
        return await real(self, job, image_id, target, prompt, seed, **more)

    monkeypatch.setattr(jobs.Jobs, "_redraw", spy)
    return got
