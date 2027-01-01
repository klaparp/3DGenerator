"""Shared HTTP helpers. Error texts from upstream are cleaned and never contain our key."""

import base64
import binascii
import re
import unicodedata

import httpx

from ..errors import AppError

MAX_IMAGE = 40 * 1024 * 1024


def client(timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=15), follow_redirects=False)


def upstream_error(r: httpx.Response, key: str) -> AppError:
    text = ""
    try:
        body = r.json()
        err = body.get("error")
        if not err and isinstance(body.get("errors"), list) and body["errors"]:
            err = body["errors"][0]  # Cloudflare
        text = err.get("message", "") if isinstance(err, dict) else str(err or body.get("detail") or "")
    except Exception:
        pass
    if key:
        text = text.replace(key, "***")
    text = re.sub(r"\s+", " ", re.sub(r"[^\x20-\x7e\u00a0-\uffff]", " ", str(text))).strip()
    code = {401: "ai_bad_key", 402: "ai_no_credit", 403: "ai_refused", 413: "ai_too_large", 429: "ai_busy"}.get(
        r.status_code, "ai_rejected" if r.status_code < 500 else "ai_down"
    )
    return AppError(code, f"HTTP {r.status_code} {text}".strip(), 502)


def plain(text: str, limit: int = 500) -> str:
    """Text from a model as one clean line, cut at a word."""
    text = re.sub(r"<think>.*?</think>", " ", str(text or ""), flags=re.S)
    text = "".join(" " if c in "*#`" or unicodedata.category(c)[0] == "C" else c for c in text)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0]


async def fetch_limited(http: httpx.AsyncClient, url: str, limit: int) -> bytes:
    """Plain GET without credentials and without redirects, stopped at `limit` bytes."""
    out = bytearray()
    async with http.stream("GET", url) as r:
        if r.status_code != 200:
            raise AppError("ai_download", f"HTTP {r.status_code}", 502)
        async for chunk in r.aiter_bytes():
            out += chunk
            if len(out) > limit:
                raise AppError("ai_too_large", status=502)
    return bytes(out)


def data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def picture(body: dict) -> bytes:
    """The first inline picture in an OpenAI-style image response."""
    try:
        return base64.b64decode(body["data"][0]["b64_json"], validate=True)
    except (KeyError, IndexError, TypeError, binascii.Error) as e:
        raise AppError("ai_no_image", status=502) from e


def cost(body: dict) -> float | None:
    value = (body.get("usage") or {}).get("cost")
    return float(value) if isinstance(value, int | float) else None
