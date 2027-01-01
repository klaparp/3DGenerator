#!/usr/bin/env python3
"""Builds portable/build/3d-generator-portable-<version>.zip. Run `pnpm build` first (`pnpm package:windows` does)."""

import hashlib
import subprocess
import tomllib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UV = "0.14.0"
UV_FILE = "uv-x86_64-pc-windows-msvc.zip"
UV_SHA256 = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"
OUT = ROOT / "portable" / "build"


def uv_exe() -> bytes:
    path = OUT / UV_FILE
    if not path.is_file():
        urllib.request.urlretrieve(f"https://github.com/astral-sh/uv/releases/download/{UV}/{UV_FILE}", path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != UV_SHA256:
        raise SystemExit(f"wrong checksum: {path}")
    with zipfile.ZipFile(path) as z:
        return z.read("uv.exe")


def windows_text(path: Path) -> bytes:
    data = path.read_text(encoding="utf-8").replace("\n", "\r\n").encode()
    return data if path.suffix == ".bat" else b"\xef\xbb\xbf" + data


def contents() -> dict[str, bytes]:
    files = {"uv.exe": uv_exe(), "app/portable/start.py": (ROOT / "portable/start.py").read_bytes()}
    for name in ("Start.bat", "LAS-MIG.txt", "THIRD-PARTY.txt", "NYTT.txt"):
        files[name] = windows_text(ROOT / "portable" / name)
    # Only files git knows: nothing private or left over can slip in.
    listed = subprocess.check_output(
        ["git", "ls-files", "server/app", "server/pyproject.toml", "server/uv.lock"], cwd=ROOT
    )
    for name in listed.decode().splitlines():
        files[f"app/{name}"] = (ROOT / name).read_bytes()
    dist = ROOT / "web" / "dist"
    if not (dist / "index.html").is_file():
        raise SystemExit("web/dist is missing: run pnpm build")
    for path in dist.rglob("*"):
        if path.is_file():
            files[f"app/web/dist/{path.relative_to(dist).as_posix()}"] = path.read_bytes()
    return files


def version() -> str:
    return tomllib.loads((ROOT / "server/pyproject.toml").read_text())["project"]["version"]


def write(target: Path, files: dict[str, bytes]) -> str:
    """The same files always give the same zip, so a release can be built again and compared."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(f"3D-Generator/{name}", (2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, zipfile.ZIP_DEFLATED, 9)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def build() -> tuple[Path, str]:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"3d-generator-portable-{version()}.zip"
    sha256 = write(target, contents())
    print(f"{target} {target.stat().st_size / 1e6:.1f} MB sha256 {sha256}")
    return target, sha256


if __name__ == "__main__":
    build()
