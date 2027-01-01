"""An OpenAI-compatible image server on the LAN: POST {LOCAL_IMAGE_URL}/images/edits."""

from ..config import Config
from .http import client, picture, upstream_error


async def cartoon(cfg: Config, image: bytes, mime: str, prompt: str) -> bytes:
    headers = {"Authorization": f"Bearer {cfg.local_image_key}"} if cfg.local_image_key else {}
    name = "input.png" if mime == "image/png" else "input.jpg"
    async with client(900) as http:  # local GPUs can be slow
        r = await http.post(
            f"{cfg.local_image_url}/images/edits",
            headers=headers,
            data={"model": cfg.local_image_model, "prompt": prompt, "n": "1", "response_format": "b64_json"},
            files={"image": (name, image, mime)},
        )
    if r.status_code != 200:
        raise upstream_error(r, cfg.local_image_key)
    return picture(r.json())
