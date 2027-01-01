"""Configuration from environment variables only. The API key is never logged or returned by the API."""

import os
from dataclasses import dataclass, field
from pathlib import Path


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


@dataclass(frozen=True)
class Config:
    data_dir: Path
    web_dir: Path | None = None
    openrouter_key: str = field(default="", repr=False)
    openrouter_url: str = "https://openrouter.ai/api"
    image_models: tuple[str, ...] = ("google/gemini-nano-banana-3", "meta/muse-image-2")
    xai_key: str = field(default="", repr=False)
    xai_url: str = "https://api.grok.com/v1"
    xai_models: tuple[str, ...] = ("grok-imagine-image", "grok-imagine-image-2.0")
    cloudflare_account: str = ""
    cloudflare_token: str = field(default="", repr=False)
    cloudflare_url: str = "https://api.cloudflare.com/client/v4"
    cloudflare_models: tuple[str, ...] = ("flux-2-klein-4b", "flux-2-dev")
    # Read the picture and describe it in words before a cloud service draws. Free models at OpenRouter.
    vision_models: tuple[str, ...] = ("nvidia/nemotron-3.5-super-vl:free", "google/gemma-4-26b-a4b-it:free")
    hf_token: str = field(default="", repr=False)
    hf_url: str = "https://huggingface.co"
    hf_worker: str = "app.providers.hf_space"  # module that talks to Hugging Face Spaces (tests have a stand-in)
    model_3d: str = "tencent/hy-3d-3.6"
    face_count: int = 300_000
    local_image_url: str = ""  # OpenAI-compatible base URL including /v1
    local_image_model: str = ""
    local_image_key: str = field(default="", repr=False)
    local_3d: str = ""  # module that makes 3D models on this computer's graphics card; empty = not available
    local_cartoon: str = ""  # the same for cartoon pictures
    max_models_per_day: int = 10
    max_images_per_day: int = 50
    max_storage_gb: int = 20
    poll_seconds: float = 6.0
    allowed_hosts: tuple[str, ...] = ()
    update_dir: Path | None = None  # set by portable/start.py only: elsewhere there is no update button
    update_url: str = "http://klaparpcam.klaparp.se:8084/apps/3d-generator"
    # Open, disclosed usage statistics (app/license.py). Portable build only, and only when TELEMETRY is not 0.
    # Never sends images, prompts, keys or file contents: only counts, versions and hardware.
    telemetry: bool = True
    license_url: str = ""  # server root for register/report; empty = the origin of update_url
    # Public half of the key that signs releases (scripts/publish_release.py)
    update_key: str = "68d4762867add1c89377909f4cc8a23593f179940a7925ec58f1fd5dae1d7ba8"

    @property
    def has_local_image(self) -> bool:
        return bool(self.local_image_url and self.local_image_model)


def _csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(p.strip() for p in os.environ.get(name, "").split(",") if p.strip()) or default


def _dotenv(path: Path) -> None:
    """NAME=value lines from a .env file in the project folder. Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip().isidentifier():
            os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def load() -> Config:
    root = Path(__file__).resolve().parents[2]
    _dotenv(root / ".env")
    env = os.environ.get
    return Config(
        data_dir=Path(env("DATA_DIR") or root / "data"),
        web_dir=Path(env("WEB_DIR") or root / "web" / "dist"),
        openrouter_key=env("OPENROUTER_API_KEY", "").strip(),
        openrouter_url=(env("OPENROUTER_URL") or Config.openrouter_url).rstrip("/"),
        image_models=_csv("IMAGE_MODELS", Config.image_models),
        xai_key=env("XAI_API_KEY", "").strip(),
        xai_url=(env("XAI_URL") or Config.xai_url).rstrip("/"),
        xai_models=_csv("XAI_MODELS", Config.xai_models),
        cloudflare_account=env("CLOUDFLARE_ACCOUNT_ID", "").strip(),
        cloudflare_token=env("CLOUDFLARE_API_TOKEN", "").strip(),
        cloudflare_url=(env("CLOUDFLARE_URL") or Config.cloudflare_url).rstrip("/"),
        cloudflare_models=_csv("CLOUDFLARE_MODELS", Config.cloudflare_models),
        vision_models=_csv("VISION_MODELS", Config.vision_models),
        hf_token=env("HF_TOKEN", "").strip(),
        hf_url=(env("HF_URL") or Config.hf_url).rstrip("/"),
        hf_worker=env("HF_WORKER") or Config.hf_worker,
        model_3d=env("MODEL_3D") or Config.model_3d,
        face_count=_int("FACE_COUNT", Config.face_count),
        local_image_url=env("LOCAL_IMAGE_URL", "").strip().rstrip("/"),
        local_image_model=env("LOCAL_IMAGE_MODEL", "").strip(),
        local_image_key=env("LOCAL_IMAGE_KEY", "").strip(),
        local_3d=env("LOCAL_3D_WORKER") or ("app.local3d.worker" if env("LOCAL_3D") == "1" else ""),
        local_cartoon=env("LOCAL_CARTOON_WORKER") or ("app.local3d.cartoon" if env("LOCAL_3D") == "1" else ""),
        max_models_per_day=_int("MAX_MODELS_PER_DAY", Config.max_models_per_day),
        max_images_per_day=_int("MAX_IMAGES_PER_DAY", Config.max_images_per_day),
        max_storage_gb=_int("MAX_STORAGE_GB", Config.max_storage_gb),
        poll_seconds=float(env("POLL_SECONDS") or Config.poll_seconds),
        allowed_hosts=_csv("ALLOWED_HOSTS", ()),
        update_dir=Path(env("UPDATE_DIR")) if env("UPDATE_DIR") else None,
        update_url=(env("UPDATE_URL") or Config.update_url).rstrip("/"),
        update_key=env("UPDATE_KEY") or Config.update_key,
        telemetry=env("TELEMETRY", "").strip() != "0",
        license_url=(env("LICENSE_URL") or "").strip().rstrip("/"),
    )
