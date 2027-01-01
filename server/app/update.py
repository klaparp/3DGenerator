"""Finds, checks and unpacks new releases of the portable version. portable/start.py then replaces the files.

The server answers over plain HTTP, so nothing it says is trusted: SHA256SUMS carries an Ed25519 signature, and every file must match
the checksum in it. A release that is not newer than this one is ignored, so an old signed release cannot be pushed back.
"""

import asyncio
import hashlib
import logging
import re
import shutil
import stat
import tomllib
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .config import Config
from .db import now
from .errors import AppError

log = logging.getLogger("uvicorn.error")
EVERY, RETRY = 12 * 3600, 3600
MAX_ZIP, MAX_UNPACKED, MAX_TEXT = 400 * 1024**2, 1024**3, 64 * 1024
PACKAGE = "3d-generator-portable-{}.zip"
LATEST = re.compile(r"3d-generator-portable-(\d{1,4}\.\d{1,4}\.\d{1,4})\.zip")
TOP = "3D-Generator"
KEEP = {"data", "models", "runtime", "logs"}  # folders of the user, never part of a release
NEEDED = ("Start.bat", "uv.exe", "app/portable/start.py", "app/server/pyproject.toml", "app/server/uv.lock")


def version_of(pyproject: Path) -> str:
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]


def newer(a: str, b: str) -> bool:
    return tuple(map(int, a.split("."))) > tuple(map(int, b.split(".")))


def signed_sums(sums: bytes, signature: bytes, key: str) -> dict[str, str]:
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(bytes.fromhex(signature.decode().strip()), sums)
    except (InvalidSignature, ValueError) as e:
        raise AppError("update_untrusted", "signature", 502) from e
    lines = (re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9._-]+)", x) for x in sums.decode().splitlines())
    return {m[2]: m[1] for m in lines if m}


def target_name(name: str) -> str:
    """The path inside the program folder, or an error for anything that could end up somewhere else."""
    parts = name.split("/")
    ok = (
        len(parts) > 1
        and parts[0] == TOP
        and all(
            re.fullmatch(r"[A-Za-z0-9_@+\-][A-Za-z0-9_@+.\- ]*", p) and not p.endswith((".", " ")) for p in parts[1:]
        )
        and (len(parts) == 2 or parts[1] == "app")
        and parts[1].lower() not in KEEP
    )
    if not ok:
        raise AppError("update_broken", name[:100], 502)
    return str(PurePosixPath(*parts[1:]))


def unpack(package: Path, folder: Path, version: str) -> None:
    try:
        with zipfile.ZipFile(package) as z:
            files = {target_name(i.filename): i for i in z.infolist()}
            links = any(stat.S_ISLNK(i.external_attr >> 16) for i in files.values())
            if links or sum(i.file_size for i in files.values()) > MAX_UNPACKED or any(n not in files for n in NEEDED):
                raise AppError("update_broken", "contents", 502)
            for name, info in files.items():
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as e:
        raise AppError("update_broken", "zip", 502) from e
    if version_of(folder / "app/server/pyproject.toml") != version:
        raise AppError("update_broken", "version", 502)


class Updates:
    def __init__(self, cfg: Config, busy: Callable[[], bool]):
        self.cfg, self.busy, self.folder = cfg, busy, cfg.update_dir
        self.current = version_of(Path(__file__).resolve().parents[1] / "pyproject.toml")
        self.version: str | None = None
        self.notes = ""
        self.sha256 = ""
        self.checked_at: int | None = None
        self.stage: str | None = None  # None, downloading, installing
        self.percent = 0
        self.error: str | None = None
        self.lock = asyncio.Lock()
        self.tasks: set[asyncio.Task] = set()
        failed = self.folder / "failed"
        if failed.is_file():  # written by start.py after it put the old files back
            self.error = "update_failed"
            failed.unlink(missing_ok=True)

    def view(self) -> dict:
        return {
            "current": self.current,
            "version": self.version,
            "notes": self.notes,
            "checked_at": self.checked_at,
            "stage": self.stage,
            "percent": self.percent,
            "error": self.error,
        }

    def start(self) -> None:
        self._spawn(self._watch())

    def _spawn(self, work) -> None:
        task = asyncio.create_task(work)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def stop(self) -> None:
        for t in list(self.tasks):
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def _watch(self) -> None:
        while True:
            wait = EVERY
            try:
                await self.check()
            except AppError as e:
                log.info("update check: %s", e)
                wait = RETRY
            except Exception:
                log.exception("update check")
                wait = RETRY
            await asyncio.sleep(wait)

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=20, headers={"User-Agent": "3d-generator-update"})

    async def _fetch(self, client: httpx.AsyncClient, name: str, limit: int, save: Path | None = None) -> bytes | str:
        """Small files are returned, large ones saved; then the checksum is returned."""
        digest, size, parts = hashlib.sha256(), 0, []
        try:
            async with client.stream("GET", f"{self.cfg.update_url}/{name}") as r:
                if r.status_code != 200:
                    raise AppError("update_unreachable", f"HTTP {r.status_code}", 502)
                total = int(r.headers.get("content-length") or 0)
                out = save.open("wb") if save else None
                try:
                    async for chunk in r.aiter_bytes(256 * 1024):
                        size += len(chunk)
                        if size > limit:
                            raise AppError("update_broken", "size", 502)
                        digest.update(chunk)
                        if out:
                            out.write(chunk)
                            self.percent = min(99, size * 100 // total) if total else 0
                        else:
                            parts.append(chunk)
                finally:
                    if out:
                        out.close()
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise AppError("update_unreachable", type(e).__name__, 502) from e
        return digest.hexdigest() if save else b"".join(parts)

    async def check(self) -> None:
        async with self.lock:
            if self.stage:
                return
            async with self._client() as client:
                latest = LATEST.fullmatch(
                    (await self._fetch(client, "latest.txt", 512)).decode("utf-8", "replace").strip()
                )
                if not latest:
                    raise AppError("update_broken", "latest.txt", 502)
                version, notes, sha256 = latest[1], "", ""
                if newer(version, self.current):
                    sums = signed_sums(
                        await self._fetch(client, "SHA256SUMS", MAX_TEXT),
                        await self._fetch(client, "SHA256SUMS.sig", 512),
                        self.cfg.update_key,
                    )
                    sha256 = sums.get(PACKAGE.format(version), "")
                    if not sha256:
                        raise AppError("update_untrusted", "SHA256SUMS", 502)
                    name = f"notes-{version}.txt"
                    if name in sums:
                        text = await self._fetch(client, name, MAX_TEXT)
                        if hashlib.sha256(text).hexdigest() != sums[name]:
                            raise AppError("update_untrusted", name, 502)
                        notes = text.decode("utf-8", "replace").strip()[:4000]
                else:
                    version = None
            self.version, self.notes, self.sha256 = version, notes, sha256
            self.checked_at = now()

    def install(self) -> None:
        if self.stage:
            return
        if not self.version:
            raise AppError("update_none", status=409)
        if self.busy():
            raise AppError("update_busy", status=409)
        self.stage, self.percent, self.error = "downloading", 0, None  # from here on no new work is accepted
        self._spawn(self._install(self.version, self.sha256))

    async def _install(self, version: str, sha256: str) -> None:
        try:
            await asyncio.to_thread(self._clear)
            package = self.folder / "package.zip"
            async with self._client() as client:
                if await self._fetch(client, PACKAGE.format(version), MAX_ZIP, package) != sha256:
                    raise AppError("update_untrusted", "zip", 502)
            self.stage, self.percent = "installing", 100
            await asyncio.to_thread(unpack, package, self.folder / "new", version)
            package.unlink()
            log.info("update %s is ready", version)
            (self.folder / "ready").write_text(version)  # last: start.py waits for this file
        except AppError as e:
            log.warning("update: %s", e)
            self.stage, self.error = None, e.code
        except Exception:
            log.exception("update")
            self.stage, self.error = None, "update_failed"

    def _clear(self) -> None:
        if self.folder.exists():
            shutil.rmtree(self.folder)
        self.folder.mkdir(parents=True)
