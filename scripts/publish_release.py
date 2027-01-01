#!/usr/bin/env python3
"""Publishes the portable version to the folder the update button reads. Run it as `pnpm publish:windows`.

Uses KlaparpCam's license server and its publish token (LAN only). Every release is signed here; the server is not trusted by the program.
Files: ../_keys/3d_generator_release_key (signing key, lose it and the next version must be unpacked by hand) and
../_keys/license_publish_token. Env: RELEASE_KEY_FILE, LM_PUBLISH_TOKEN, LM_URL (admin part), LM_PUBLIC_URL.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import httpx
from cryptography.hazmat.primitives.serialization import load_pem_private_key

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "scripts")]

import package_windows  # noqa: E402
from app.config import Config  # noqa: E402
from app.update import LATEST, newer, signed_sums  # noqa: E402

KEYS = ROOT.parent / "_keys"
APP = "3d-generator"


def main() -> None:
    env = os.environ.get
    admin = env("LM_URL", "http://127.0.0.1:8092").rstrip("/")
    public = env("LM_PUBLIC_URL", "http://klaparpcam.klaparp.se:8084").rstrip("/") + f"/apps/{APP}"
    token = env("LM_PUBLISH_TOKEN") or (KEYS / "license_publish_token").read_text().strip()
    key = load_pem_private_key(Path(env("RELEASE_KEY_FILE") or KEYS / "3d_generator_release_key").read_bytes(), None)
    trusted = Config.update_key
    if key.public_key().public_bytes_raw().hex() != trusted:
        raise SystemExit("this signing key does not match update_key in server/app/config.py")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        raise SystemExit("commit first: a release must be possible to find in git")

    version = package_windows.version()
    first, _, notes = (ROOT / "portable/NYTT.txt").read_text(encoding="utf-8").partition("\n")
    if first.strip() != version or not notes.strip():
        raise SystemExit(f"portable/NYTT.txt must start with {version} and say what is new")
    package, sha256 = package_windows.build()

    with httpx.Client(timeout=120) as web:

        def fetch(name: str) -> bytes | None:
            r = web.get(f"{public}/{name}")
            if r.status_code == 404:
                return None
            return r.raise_for_status().content

        latest, known = fetch("latest.txt"), {}
        if latest:
            published = LATEST.fullmatch(latest.decode().strip())[1]
            if newer(published, version):
                raise SystemExit(f"version {published} is already published")
            known = signed_sums(fetch("SHA256SUMS"), fetch("SHA256SUMS.sig"), trusted)
        if known.get(package.name, sha256) != sha256:
            raise SystemExit(f"{package.name} is already published with other content: raise the version")

        text = notes.strip().encode()
        sums = known | {package.name: sha256, f"notes-{version}.txt": hashlib.sha256(text).hexdigest()}
        listing = "".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items())).encode()
        # A fixed "latest" link is served by the server itself (it resolves latest.txt): see the stable-link route in
        # LicenseManager-apps. We do NOT upload a *-latest.zip here, because the server keeps every .zip immutable, so
        # a second release could never overwrite it (HTTP 409).
        files = [
            (package.name, package.read_bytes()),
            (f"notes-{version}.txt", text),
            ("SHA256SUMS", listing),
            ("SHA256SUMS.sig", key.sign(listing).hex().encode()),
            ("latest.txt", package.name.encode()),  # last: until now nobody is offered the new version
        ]
        for name, data in files:
            r = web.post(
                f"{admin}/admin/publish/app/{APP}",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": (name, data)},
            )
            if r.status_code != 200 or r.json()["sha256"] != hashlib.sha256(data).hexdigest():
                raise SystemExit(f"{name}: HTTP {r.status_code} {r.text[:200]}")
            if fetch(name) != data:
                raise SystemExit(f"{name}: {public} gives something else than was uploaded")
            print(f"ok {name}")
    print(f"published {version}: {public}/{package.name}")
    print(f"stable link: {public}/{APP}-latest.zip (served by the server from latest.txt)")


if __name__ == "__main__":
    main()
