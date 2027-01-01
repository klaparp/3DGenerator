"""Cloudflare Workers AI: FLUX.2 with pictures as input, multipart form. Read at developers.cloudflare.com on 2026-12-31.

10,000 neurons a day are free. flux-2-klein-4b uses roughly 130 per picture, flux-2-dev some thousands. On a paid Workers
plan the rest costs money, so a request is sent exactly once and counts towards the daily limit.
"""

import base64
import binascii
import io
import re

import httpx
from PIL import Image

from ..config import Config
from ..errors import AppError
from ..keys import KeyStore
from .http import MAX_IMAGE, client, upstream_error

INPUT = 512  # largest side the service reads
LONG = 1024
ACCOUNT = re.compile(r"^[0-9a-f]{32}$")
STEPS = {"flux-2-dev": "25"}  # klein has a fixed number


async def check_key(cfg: Config, account: str, token: str) -> None:
    """Free request that proves the account and the token belong together and may use Workers AI."""
    if not ACCOUNT.match(account):
        raise AppError("cf_account")
    try:
        async with client(15) as http:
            r = await http.get(
                f"{cfg.cloudflare_url}/accounts/{account}/ai/models/search",
                params={"per_page": 1}, headers={"Authorization": f"Bearer {token}"},
            )  # fmt: skip
    except httpx.HTTPError as e:
        raise AppError("ai_unreachable", status=502) from e
    if r.status_code in (400, 401, 403, 404):
        raise AppError("ai_bad_key")
    if r.status_code != 200:
        raise upstream_error(r, token)


def small(data: bytes) -> tuple[bytes, float]:
    img = Image.open(io.BytesIO(data)).convert("RGBA")
    ratio = img.width / img.height
    img.thumbnail((INPUT, INPUT), Image.Resampling.LANCZOS)
    flat = Image.new("RGB", img.size, "white")
    flat.paste(img, mask=img.getchannel("A"))
    out = io.BytesIO()
    flat.save(out, "PNG")
    return out.getvalue(), ratio


def size(ratio: float) -> tuple[int, int]:
    """Width and height with these proportions, the long side LONG, in whole steps of 16."""
    short = max(256, round(LONG * min(ratio, 1 / ratio) / 16) * 16)
    return (LONG, short) if ratio > 1 else (short, LONG)


async def cartoon(
    cfg: Config, account: str, keys: KeyStore, image: bytes, prompt: str, model: str, stick: bytes | None
) -> bytes:
    if not ACCOUNT.match(account):
        raise AppError("cf_account")
    files, ratio = {}, 1.0
    for i, data in enumerate(filter(None, (image, stick))):  # the last one decides the proportions
        png, ratio = small(data)
        files[f"input_image_{i}"] = (f"{i}.png", png, "image/png")
    if stick:
        prompt = f"Picture 1 is image 0 and picture 2 is image 1. {prompt}"
    width, height = size(ratio)
    form = {"prompt": prompt, "width": str(width), "height": str(height)}
    if model in STEPS:
        form["steps"] = STEPS[model]
    async with client(300) as http:
        r = await http.post(
            f"{cfg.cloudflare_url}/accounts/{account}/ai/run/@cf/black-forest-labs/{model}",
            data=form, files=files, headers={"Authorization": f"Bearer {keys.value}"},
        )  # fmt: skip
    if r.status_code != 200:
        raise upstream_error(r, keys.value)
    try:
        body = r.json()
        result = base64.b64decode((body.get("result") or body)["image"], validate=True)
    except (ValueError, KeyError, TypeError, AttributeError, binascii.Error) as e:
        raise AppError("ai_no_image", status=502) from e
    if len(result) > MAX_IMAGE:
        raise AppError("ai_too_large", status=502)
    return result
