"""The real portable program with a release server beside it, on Linux: python -m tests.update_stand <port>.

Everything is the shipped code except the signing key and `uv` (which would download several GB): it links this test environment.
The program runs as 0.7.0-like OLD and is offered NEW. Prints the address when it is ready.
"""

import hashlib
import http.server
import importlib.util
import os
import shutil
import subprocess
import sys
import threading
from functools import partial
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from app.config import Config

ROOT = Path(__file__).resolve().parents[2]
OLD, NEW = "0.7.0", "99.0.1"


def load(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package_windows = load("scripts/package_windows.py")


def release(version: str, key: Ed25519PrivateKey) -> dict[str, bytes]:
    package_windows.uv_exe = lambda: f"uv for {version}".encode()
    files = package_windows.contents()
    config = files["app/server/app/config.py"].decode()
    assert Config.update_key in config
    files["app/server/app/config.py"] = config.replace(
        Config.update_key, key.public_key().public_bytes_raw().hex()
    ).encode()
    project = files["app/server/pyproject.toml"].decode()
    line = next(x for x in project.splitlines() if x.startswith("version = "))
    files["app/server/pyproject.toml"] = project.replace(line, f'version = "{version}"').encode()
    files["app/server/app/only.txt"] = version.encode()
    files[f"app/server/app/only_in_{version}.txt"] = b"x"
    return files


def unpacked(folder: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    return folder


def publish(
    folder: Path, version: str, key: Ed25519PrivateKey, files: dict[str, bytes], notes: str = "- Ny färg"
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    name = f"3d-generator-portable-{version}.zip"
    sha256 = package_windows.write(folder / name, files)
    (folder / f"notes-{version}.txt").write_text(notes, encoding="utf-8")
    sums = f"{sha256}  {name}\n{hashlib.sha256(notes.encode()).hexdigest()}  notes-{version}.txt\n".encode()
    (folder / "SHA256SUMS").write_bytes(sums)
    (folder / "SHA256SUMS.sig").write_text(key.sign(sums).hex())
    (folder / "latest.txt").write_text(name + "\n")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def web(folder: Path) -> http.server.ThreadingHTTPServer:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def fake_uv(path: Path) -> Path:
    path.write_text(f'#!/bin/sh\n[ -e "$UV_PROJECT_ENVIRONMENT" ] || ln -s "{sys.prefix}" "$UV_PROJECT_ENVIRONMENT"\n')
    path.chmod(0o755)
    return path


def program(root: Path, uv: Path, port: int, url: str) -> subprocess.Popen:
    """One start of start.py, the way Start.bat does it."""
    code = (
        "import importlib.util, sys; from pathlib import Path\n"
        "root, uv, port = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])\n"
        "s = importlib.util.spec_from_file_location('start', root / 'app/portable/start.py')\n"
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m)\n"
        "m.PACKAGES_GB = m.MODELS_GB = 0\n"
        "free = m.free_port; m.free_port = lambda wanted=None: free(port, wanted)\n"
        "sys.exit(m.main(root, uv, lambda url: print('OPEN', url, flush=True)))\n"
    )
    env = {**os.environ, "UPDATE_URL": url, "UPDATE_KEY": "00" * 32}  # start.py must not pass the key on
    env.pop("PYTHONPATH", None)
    return subprocess.Popen([sys.executable, "-c", code, str(root), str(uv), str(port)], cwd=root, env=env, stdout=subprocess.PIPE, text=True)  # fmt: skip


def main(port: int) -> None:
    import signal
    import tempfile

    base = Path(tempfile.mkdtemp(prefix="3dgen-update-"))
    key = Ed25519PrivateKey.generate()
    root = unpacked(base / "prog", release(OLD, key))
    publish(base / "www", NEW, key, release(NEW, key))
    server = web(base / "www")
    running = []

    def stop(*_):
        for p in running:
            p.send_signal(signal.SIGINT)
            p.wait(20)
        shutil.rmtree(base, ignore_errors=True)
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    while True:
        p = program(root, fake_uv(base / "uv"), port, f"http://127.0.0.1:{server.server_port}")
        running[:] = [p]
        for line in p.stdout:
            if line.startswith("OPEN"):
                print(line.strip(), flush=True)
        if p.wait() != 75:
            stop()


if __name__ == "__main__":
    main(int(sys.argv[1]))
