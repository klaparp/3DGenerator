"""Cloud services other than OpenRouter's own picture and 3D calls: xAI, Cloudflare, describing models, Hugging Face."""

import asyncio
import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from app import config, dog, pose
from app.providers import cloudflare, hf_space
from app.providers.http import plain

from .conftest import upload, wait
from .fake_openrouter import CF_ACCOUNT, CF_TOKEN, HF_TOKEN, KEY, XAI_KEY

JOINTS = {name: [0.5, 0.1 + i * 0.05] for i, name in enumerate(pose.JOINTS)}
SECRETS = (KEY, XAI_KEY, CF_TOKEN, HF_TOKEN)


@pytest.fixture
def urls(fake):
    return dict(openrouter_url=f"{fake.url}/api", xai_url=f"{fake.url}/xai", cloudflare_url=f"{fake.url}/cf",
                hf_url=f"{fake.url}/hf", hf_worker="tests.fake_hf")  # fmt: skip


@pytest.fixture
def cloud(make, urls):
    return make(openrouter_key=KEY, xai_key=XAI_KEY, cloudflare_account=CF_ACCOUNT, cloudflare_token=CF_TOKEN,
                hf_token=HF_TOKEN, **urls)  # fmt: skip


def draw(c, pid, image, n=1, **kw):
    body = {"request_id": f"cartoon-{n:04}", "image_id": image, "style": "cartoon3d"} | kw
    return c.post(f"/api/projects/{pid}/cartoon", json=body)


def build(c, pid, image, n=1, **kw):
    body = {"request_id": f"model-{n:06}", "image_id": image, "engine": "hf"} | kw
    return c.post(f"/api/projects/{pid}/model", json=body)


def test_xai_gets_the_picture_once_and_the_price_is_stored(cloud, fake):
    pid, image = upload(cloud)
    assert draw(cloud, pid, image, provider="xai").status_code == 202
    p = wait(cloud, pid)
    assert p["jobs"][0]["status"] == "done", p["jobs"][0]
    assert p["jobs"][0]["cost_usd"] == pytest.approx(0.02)
    assert len(p["images"]) == 2
    assert fake.images == 1
    sent = fake.last_image
    assert sent["model"] == "grok-imagine-image"
    assert sent["response_format"] == "b64_json"
    assert sent["image"]["url"].startswith("data:image/")
    assert "images" not in sent
    assert cloud.get("/api/config").json()["images_today"] == 1


def test_cloudflare_gets_a_small_picture_and_the_same_proportions(cloud, fake):
    pid, image = upload(cloud)  # 512 x 640
    assert draw(cloud, pid, image, provider="cloudflare").status_code == 202
    assert wait(cloud, pid)["jobs"][0]["status"] == "done"
    sent = fake.last_image
    assert sent["model"] == "@cf/black-forest-labs/flux-2-klein-4b"
    assert max(Image.open(io.BytesIO(sent["files"]["input_image_0"])).size) == 512
    assert (sent["width"], sent["height"]) == ("816", "1024")
    assert "steps" not in sent
    draw(cloud, pid, image, 2, provider="cloudflare", model="flux-2-dev")
    wait(cloud, pid)
    assert fake.last_image["steps"] == "25"


@pytest.mark.parametrize(
    ("ratio", "expected"), [(1, (1024, 1024)), (0.75, (768, 1024)), (4 / 3, (1024, 768)), (9, (1024, 256))]
)
def test_cloudflare_sizes(ratio, expected):
    assert cloudflare.size(ratio) == expected


@pytest.mark.parametrize("provider", ["xai", "cloudflare", "openrouter"])
def test_a_failure_is_not_retried_and_never_shows_a_key(cloud, fake, provider):
    fake.image_status = 429
    pid, image = upload(cloud)
    draw(cloud, pid, image, provider=provider)
    job = wait(cloud, pid)["jobs"][0]
    assert (job["status"], job["error_code"]) == ("failed", "ai_busy")
    assert not any(k in str(job) for k in SECRETS)
    assert fake.images == 1  # and no other service was tried
    assert cloud.get("/api/config").json()["images_today"] == 0


@pytest.mark.parametrize(
    ("provider", "model"),
    [("openrouter", "meta/muse-image-2"), ("xai", "grok-imagine-image-2.0"), ("cloudflare", "flux-2-klein-4b")],
)
def test_full_figure_sends_the_stick_figure_as_picture_two(cloud, fake, provider, model):
    pid, image = upload(cloud)
    r = draw(cloud, pid, image, provider=provider, model=model, figure={"joints": JOINTS})
    assert r.status_code == 202, r.text
    assert wait(cloud, pid)["jobs"][0]["status"] == "done"
    sent = fake.last_image
    assert "stick figure" in sent["prompt"]
    if provider == "openrouter":
        assert len(sent["input_references"]) == 2
        assert sent["aspect_ratio"] == "3:4"
    elif provider == "xai":
        assert len(sent["images"]) == 2
        assert "image" not in sent
        assert "<IMAGE_1>" in sent["prompt"]
        assert sent["aspect_ratio"] == "3:4"
    else:
        assert set(sent["files"]) == {"input_image_0", "input_image_1"}
        assert (sent["width"], sent["height"]) == ("768", "1024")


def test_choices_that_cannot_work_are_refused(cloud, make, urls):
    pid, image = upload(cloud)
    assert (
        draw(cloud, pid, image, provider="xai", figure={"joints": JOINTS}).json()["detail"] == "figure"
    )  # 1.0: one picture
    assert draw(cloud, pid, image, provider="xai", model="flux-2-dev").json()["detail"] == "model"
    assert draw(cloud, pid, image, provider="xai", describe="some/paid-model").json()["detail"] == "describe"
    bare = make(xai_key=XAI_KEY, **urls)
    assert draw(bare, pid, image, provider="cloudflare").json()["code"] == "no_key"
    free = "nvidia/nemotron-3.5-super-vl:free"
    assert draw(bare, pid, image, provider="xai", describe=free).json()["code"] == "no_key"


def test_the_description_is_cleaned_and_added_to_the_prompt(cloud, fake):
    pid, image = upload(cloud)
    draw(cloud, pid, image, provider="cloudflare", describe="nvidia/nemotron-3.5-super-vl:free")
    assert wait(cloud, pid)["jobs"][0]["status"] == "done"
    assert fake.describes == 1
    assert fake.last_describe["model"] == "nvidia/nemotron-3.5-super-vl:free"
    assert fake.last_image["prompt"].endswith("A brown dog with a white chest. Floppy ears.")


def test_a_failed_description_orders_nothing(cloud, fake):
    fake.describe_status = 429
    pid, image = upload(cloud)
    draw(cloud, pid, image, provider="xai", describe="google/gemma-4-26b-a4b-it:free")
    job = wait(cloud, pid)["jobs"][0]
    assert job["error_code"] == "describe_failed"
    assert fake.images == 0
    assert cloud.get("/api/config").json()["images_today"] == 0


def test_plain_text():
    assert plain("<think>hm\nhm</think># A  `cat`\u202e\n") == "A cat"
    assert plain("word " * 300).endswith("word")
    assert len(plain("word " * 300)) <= 500
    assert plain(None) == ""


@pytest.mark.parametrize("model", ["trellis", "triposg"])
def test_a_space_makes_a_coloured_model(cloud, model):
    pid, image = upload(cloud)
    assert build(cloud, pid, image, cloud_model=model).status_code == 202
    p = wait(cloud, pid, 60)
    assert all(j["status"] == "done" for j in p["jobs"]), p["jobs"]
    assert p["models"][0]["engine"] == f"hf-{model}"
    assert p["prints"][0]["params"]["colours"] == 7
    assert cloud.get("/api/config").json()["models_today"] == 0  # free
    folder = cloud.app.state.store.path(pid, p["models"][0]["id"], ".glb").parent
    assert not list(folder.glob("*.tmp"))
    if model == "triposg":
        mesh = trimesh.load(cloud.app.state.store.path(pid, p["models"][0]["id"], ".glb")).to_geometry()
        red = np.asarray(mesh.visual.vertex_colors)[:, 0]
        assert np.median(red) > 150


@pytest.mark.parametrize(("seed", "code"), [(2, "hf_quota"), (3, "hf_failed")])
def test_a_space_that_fails(cloud, seed, code):
    pid, image = upload(cloud)
    build(cloud, pid, image, seed=seed)
    p = wait(cloud, pid)
    assert p["jobs"][0]["error_code"] == code
    assert not p["models"]


def test_the_token_reaches_the_space_through_the_environment(cloud, make, urls):
    pid, image = upload(cloud)
    build(cloud, pid, image, seed=4)
    assert wait(cloud, pid, 60)["jobs"][-1]["status"] == "done"


def test_space_status(cloud, fake):
    assert cloud.get("/api/spaces").json() == {"trellis": True, "trellis2": None, "triposg": None, "triposr": False}


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("You have exceeded your ZeroGPU quota (120s requested vs. 173s left)", "hf_quota"),
        ("The requested GPU duration (360s) is larger than the maximum allowed. https://huggingface.co/x", "hf_quota"),
        ("Queue is full", "ai_busy"),
        ("RuntimeError hf_test_SECRET", "hf_failed"),
    ],
)
def test_errors_from_a_space(text, code):
    p = hf_space.explain(Exception(text), HF_TOKEN)
    assert p.code == code
    assert HF_TOKEN not in p.detail
    assert "http" not in p.detail


@pytest.mark.parametrize(
    ("service", "key", "account"),
    [
        ("xai", XAI_KEY, ""),
        ("cloudflare", CF_TOKEN, CF_ACCOUNT),
        ("huggingface", HF_TOKEN, ""),
        ("openrouter", KEY, ""),
    ],
)
def test_keys_are_checked_saved_and_removed(make, urls, tmp_path, service, key, account):
    c = make(**urls)
    path = f"/api/settings/keys/{service}"
    assert c.put(path, json={"key": "wrong-key-000", "account": account}).json()["code"] == "ai_bad_key"
    assert c.put(path, json={"key": key, "account": account}).status_code == 200
    seen = c.get("/api/config").json()
    assert seen["services"][service] == {"source": "gui", "hint": f"…{key[-4:]}"}
    assert key not in str(seen)
    assert (tmp_path / f"{service}.key").stat().st_mode & 0o777 == 0o600
    assert make(**urls).get("/api/config").json()["services"][service]["source"] == "gui"  # after a restart
    c.delete(path)
    assert c.get("/api/config").json()["services"][service]["source"] is None
    assert not list(tmp_path.glob("*.key"))


def test_cloudflare_needs_a_real_account_id(make, urls):
    r = make(**urls).put("/api/settings/keys/cloudflare", json={"key": CF_TOKEN, "account": "../../x"})
    assert r.json()["code"] == "cf_account"


def test_a_key_in_use_cannot_be_changed(cloud):
    db = cloud.app.state.db
    pid, image = upload(cloud)
    db.add_job(pid, "model", {"engine": "hf", "image_id": image}, "waiting-0001", None, 0)
    assert cloud.delete("/api/settings/keys/huggingface").json()["code"] == "key_in_use"
    assert cloud.delete("/api/settings/keys/xai").status_code == 200
    db.run("DELETE FROM jobs")


def test_env_file_never_wins_over_the_environment(tmp_path, monkeypatch):
    file = tmp_path / ".env"
    file.write_text("# note\nexport XAI_API_KEY='from-file'\nHF_TOKEN=from-file\nbroken line\n")
    monkeypatch.setenv("HF_TOKEN", "from-env")
    monkeypatch.setenv("XAI_API_KEY", "x")
    monkeypatch.delenv("XAI_API_KEY")
    config._dotenv(file)
    cfg = config.load()
    assert (cfg.xai_key, cfg.hf_token) == ("from-file", "from-env")
    assert "from-" not in repr(cfg)


def test_an_unreachable_hugging_face_is_unknown_not_broken(tmp_path):
    status = hf_space.Status(config.Config(data_dir=tmp_path, hf_url="http://127.0.0.1:9"))
    assert set(asyncio.run(status.get()).values()) == {None}


def test_a_dog_goes_to_the_cloud_in_landscape(cloud, fake):
    pid, image = upload(cloud)
    joints = {name: [0.1 + i * 0.04, 0.5] for i, name in enumerate(dog.JOINTS)}
    r = draw(
        cloud, pid, image, provider="cloudflare", figure={"kind": "dog", "joints": joints}, looks={"ears": "erect"}
    )
    assert r.status_code == 202, r.text
    assert wait(cloud, pid)["jobs"][0]["status"] == "done"
    assert (fake.last_image["width"], fake.last_image["height"]) == ("1024", "768")
    assert "upright pointed ears" in fake.last_image["prompt"]
