"""Downloads the model files once, at fixed versions, into MODELS_DIR. Interrupted downloads continue."""

import hashlib
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import httpx

# repository, revision, size in bytes
TRIPOSG = ("VAST-AI/TripoSG", "2c1c516d22d58db486a058d98d31bb6177344e06", 7_946_500_000)
TRIPOSR = ("stabilityai/TripoSR", "5b521936b01fbe1890f6f9baed0254ab6351c04a", 1_677_246_742)
SHAPE = {"triposr": TRIPOSR, "triposg": TRIPOSG}  # the local shape models
QWEN_IMAGE = ("Qwen/Qwen-Image-2.1-Turbo", "fc13ba1986fcb905854dc8de2f52eee395f49b5b", 32_450_000_000)
PATTERNS = ["*.json", "*.safetensors", "*.jinja", "LICENSE*"]
# Repositories where only these files are wanted, checked against (size, SHA-256): TripoSR's weights are a pickle.
CHECKED = {
    TRIPOSR[0]: {"model.ckpt": (1_677_246_742, "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee")}
}
CUTOUT_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
CUTOUT_SIZE = 178_648_008
CUTOUT_SHA256 = "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"


def cutout(folder: Path) -> Path:
    target = folder / "isnet-general-use.onnx"
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    part, digest = target.with_suffix(".part"), hashlib.sha256()
    with part.open("wb") as f, httpx.stream("GET", CUTOUT_URL, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        for block in r.iter_bytes(1 << 20):
            digest.update(block)
            f.write(block)
    if digest.hexdigest() != CUTOUT_SHA256:
        part.unlink()
        raise ValueError("download_failed")
    part.replace(target)
    return target


def verify(path: Path, size: int, sha256: str) -> None:
    """A wrong file is removed, so that the next try downloads it again."""
    with path.open("rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if path.stat().st_size != size or found != sha256:
        path.unlink()
        raise ValueError("download_failed")


def model(folder: Path, which: tuple[str, str, int], progress: Callable[[float], None]) -> Path:
    repo, revision, size = which
    name = repo.split("/")[1]
    target, done = folder / name, folder / f"{name}-{revision[:8]}.complete"
    if done.is_file():
        return target
    from huggingface_hub import snapshot_download

    folder.mkdir(parents=True, exist_ok=True)
    have = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) if target.is_dir() else 0
    if shutil.disk_usage(folder).free < size - have + 2 * 10**9:
        raise ValueError("disk_full")
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(2):
            now = 0
            for p in target.rglob("*"):
                try:
                    now += p.stat().st_size if p.is_file() else 0
                except OSError:
                    continue
            progress(min(0.99, now / size))

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        files = CHECKED.get(repo)
        snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=list(files) if files else PATTERNS)
    finally:
        stop.set()
        thread.join()
    for file, expected in CHECKED.get(repo, {}).items():
        verify(target / file, *expected)
    done.touch()
    return target
