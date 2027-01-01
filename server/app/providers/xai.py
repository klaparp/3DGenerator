"""xAI (Grok): image edits, POST /v1/images/edits with JSON (their API does not take the OpenAI multipart form).

Read at docs.grok.com on 2026-12-31. A request costs money and is sent exactly once.
"""

import httpx

from ..config import Config
from ..errors import AppError
from ..keys import KeyStore
from .http import MAX_IMAGE, client, data_uri, picture, upstream_error

TICKS = 10**10  # per USD


async def check_key(cfg: Config, key: str) -> None:
    """Free request that proves the key works."""
    try:
        async with client(15) as http:
            r = await http.get(f"{cfg.xai_url}/api-key", headers={"Authorization": f"Bearer {key}"})
    except httpx.HTTPError as e:
        raise AppError("ai_unreachable", status=502) from e
    if r.status_code in (400, 401, 403):
        raise AppError("ai_bad_key")
    if r.status_code != 200:
        raise upstream_error(r, key)


async def cartoon(
    cfg: Config, keys: KeyStore, image: bytes, mime: str, prompt: str, model: str, stick: bytes | None, ratio: str
) -> tuple[bytes, float | None]:
    body: dict = {"model": model, "prompt": prompt, "response_format": "b64_json"}
    if stick:
        body["prompt"] = f"Picture 1 is <IMAGE_0> and picture 2 is <IMAGE_1>. {prompt}"
        body["images"] = [{"url": data_uri(image, mime)}, {"url": data_uri(stick, "image/png")}]
        body["aspect_ratio"] = ratio
    else:
        body["image"] = {"url": data_uri(image, mime), "type": "image_url"}
    async with client(300) as http:
        r = await http.post(f"{cfg.xai_url}/images/edits", json=body, headers={"Authorization": f"Bearer {keys.value}"})
    if r.status_code != 200:
        raise upstream_error(r, keys.value)
    data = r.json()
    result = picture(data)
    if len(result) > MAX_IMAGE:
        raise AppError("ai_too_large", status=502)
    ticks = (data.get("usage") or {}).get("cost_in_usd_ticks")
    return result, ticks / TICKS if isinstance(ticks, int | float) else None
