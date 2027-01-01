"""Validates untrusted pictures by content, applies EXIF rotation and strips all metadata."""

import io
import warnings

from PIL import Image, ImageOps

from .errors import AppError

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 60_000_000
MAX_SIDE = 2048
MIN_SIDE = 128  # smallest side the 3D API accepts


def normalise(data: bytes) -> tuple[bytes, str, int, int]:
    """Returns (bytes, mime, width, height): PNG when transparent, otherwise JPEG. Always below 4 MB."""
    if len(data) > MAX_BYTES:
        raise AppError("file_too_large", "20 MB", 413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP"))
            if img.width * img.height > MAX_PIXELS:
                raise AppError("too_many_pixels")
            img = ImageOps.exif_transpose(img)
            alpha = "A" in img.getbands() or "transparency" in img.info
            img = img.convert("RGBA" if alpha else "RGB")
    except AppError:
        raise
    except Exception as e:
        raise AppError("bad_image") from e
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    if min(img.size) < MIN_SIDE:
        raise AppError("image_too_small", f"{MIN_SIDE} px")
    if alpha and img.getchannel("A").getextrema()[0] == 255:
        img = img.convert("RGB")
    clean = Image.new(img.mode, img.size)  # a fresh image carries no metadata
    clean.paste(img)
    while True:
        out = io.BytesIO()
        if clean.mode == "RGBA":
            clean.save(out, "PNG", optimize=False)
        else:
            clean.save(out, "JPEG", quality=92)
        if out.tell() < 4_000_000:
            break
        clean = clean.resize((max(MIN_SIDE, clean.width * 3 // 4), max(MIN_SIDE, clean.height * 3 // 4)))
    return out.getvalue(), "image/png" if clean.mode == "RGBA" else "image/jpeg", clean.width, clean.height


def thumbnail(data: bytes) -> bytes:
    img = Image.open(io.BytesIO(data)).convert("RGBA")
    img.thumbnail((400, 400))
    flat = Image.new("RGB", img.size, "white")
    flat.paste(img, mask=img.getchannel("A"))
    out = io.BytesIO()
    flat.save(out, "JPEG", quality=82)
    return out.getvalue()
