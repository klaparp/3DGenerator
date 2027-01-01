"""OpenRouter: image edits (/v1/images) and image-to-3D (/alpha/3d, an alpha API that may change).

A submit is sent exactly once. The API key goes only to the configured OpenRouter address, never to the signed
download address it redirects to.
"""

import re
import time
from urllib.parse import urlsplit

import httpx

from ..config import Config
from ..errors import AppError
from ..keys import KeyStore
from .http import MAX_IMAGE, client, cost, data_uri, fetch_limited, picture, plain, upstream_error

MAX_MODEL = 250 * 1024 * 1024
DESCRIBE = (
    "Describe the main subject of this picture for an artist who has to draw it, in at most 60 words of plain English. "
    "Say what it is, its shape and colours, hair or fur, markings, clothes and accessories. "
    "Do not name or guess who a person is. Do not mention the background, the light or the camera. Only the description."
)
JOB_ID = re.compile(r"^[A-Za-z0-9_-]{4,120}$")


class OpenRouter:
    def __init__(self, cfg: Config, keys: KeyStore):
        self.cfg, self.keys = cfg, keys
        self._price: tuple[float, float | None] = (0, None)

    @property
    def _auth(self) -> dict:
        return {"Authorization": f"Bearer {self.keys.value}"}

    async def check_key(self, key: str) -> None:
        """Free request that proves the key works. Raises AppError when it does not."""
        try:
            async with client(15) as http:
                r = await http.get(f"{self.cfg.openrouter_url}/v1/key", headers={"Authorization": f"Bearer {key}"})
            if r.status_code in (401, 403):
                raise AppError("ai_bad_key")
            if r.status_code != 200:
                raise upstream_error(r, key)
            info = r.json()["data"]
            if info.get("is_management_key") or info.get("is_provisioning_key"):
                raise AppError("ai_management_key")
        except httpx.HTTPError as e:
            raise AppError("ai_unreachable", status=502) from e
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise AppError("ai_unexpected", status=502) from e

    def key_changed(self) -> None:
        self._price = (0, None)

    async def cartoon(
        self, image: bytes, mime: str, prompt: str, model: str, stick: bytes | None = None, ratio: str = ""
    ) -> tuple[bytes, float | None]:
        """`stick` is a PNG with the pose, sent as picture 2 together with the wanted proportions."""
        uris = [data_uri(image, mime), *([data_uri(stick, "image/png")] if stick else [])]
        body = {
            "model": model,
            "prompt": prompt,
            "input_references": [{"type": "image_url", "image_url": {"url": uri}} for uri in uris],
        }
        if ratio:
            body["aspect_ratio"] = ratio
        async with client(300) as http:
            r = await http.post(f"{self.cfg.openrouter_url}/v1/images", json=body, headers=self._auth)
        if r.status_code != 200:
            raise upstream_error(r, self.keys.value)
        data = r.json()
        result = picture(data)
        if len(result) > MAX_IMAGE:
            raise AppError("ai_too_large", status=502)
        return result, cost(data)

    async def describe(self, image: bytes, mime: str, model: str) -> str:
        """What a free vision model sees in the picture, as one short line for the drawing prompt."""
        ask = [{"type": "text", "text": DESCRIBE}, {"type": "image_url", "image_url": {"url": data_uri(image, mime)}}]
        body = {"model": model, "messages": [{"role": "user", "content": ask}], "max_tokens": 2000}
        try:
            async with client(120) as http:
                r = await http.post(f"{self.cfg.openrouter_url}/v1/chat/completions", json=body, headers=self._auth)
            if r.status_code != 200:
                raise upstream_error(r, self.keys.value)
            text = plain(r.json()["choices"][0]["message"]["content"])
        except AppError as e:
            raise AppError("describe_failed", e.detail, 502) from e
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
            raise AppError("describe_failed", type(e).__name__, 502) from e
        if not text:
            raise AppError("describe_failed", "empty answer", 502)
        return text

    async def submit_3d(self, image: bytes, mime: str) -> str:
        body = {
            "model": self.cfg.model_3d,
            "image_url": data_uri(image, mime),
            "output_format": "glb",
            "face_count": self.cfg.face_count,
        }
        async with client(120) as http:
            r = await http.post(f"{self.cfg.openrouter_url}/alpha/3d", json=body, headers=self._auth)
        if r.status_code not in (200, 201, 202):
            raise upstream_error(r, self.keys.value)
        job = str(r.json().get("id", ""))
        if not JOB_ID.match(job):
            raise AppError("ai_unexpected", "no job id", 502)
        return job

    async def poll_3d(self, job: str) -> tuple[str, float | None, str]:
        """(status, cost, error text). Raises httpx errors for the caller to retry; polling is free."""
        async with client(30) as http:
            r = await http.get(f"{self.cfg.openrouter_url}/alpha/3d/{job}", headers=self._auth)
        if r.status_code != 200:
            raise upstream_error(r, self.keys.value)
        body = r.json()
        return str(body.get("status")), cost(body), str(body.get("error") or "")

    async def download_3d(self, job: str) -> bytes:
        async with client(180) as http:
            r = await http.get(f"{self.cfg.openrouter_url}/alpha/3d/{job}/content", headers=self._auth)
            if r.status_code not in (302, 303, 307):
                raise upstream_error(r, self.keys.value)
            url = r.headers.get("location", "")
            if not self._safe(url):
                raise AppError("ai_unexpected", "unsafe download address", 502)
            data = await fetch_limited(http, url, MAX_MODEL)
        if data[:4] != b"glTF":
            raise AppError("ai_unexpected", "not a GLB file", 502)
        return data

    def _safe(self, url: str) -> bool:
        part, own = urlsplit(url), urlsplit(self.cfg.openrouter_url)
        if part.scheme == "https" and part.hostname:
            return True
        # Only a test server on this machine may hand out plain http.
        return own.hostname == "127.0.0.1" and part.scheme == "http" and part.netloc == own.netloc

    async def price_3d(self) -> float | None:
        """Listed USD price for one image-to-3D run, cached for an hour. None when unknown."""
        if not self.keys.value or time.monotonic() < self._price[0]:
            return self._price[1]
        value = None
        try:
            async with client(8) as http:
                r = await http.get(f"{self.cfg.openrouter_url}/alpha/3d/models", headers=self._auth)
            for m in r.json()["data"]:
                if m["id"] == self.cfg.model_3d:
                    value = float(m["pricing"].get("image_request") or m["pricing"]["request"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            pass
        self._price = (time.monotonic() + (3600 if value is not None else 120), value)
        return value
