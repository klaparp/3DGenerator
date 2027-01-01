"""TripoSR (MIT) on a small graphics card: one pass through the network, then the density is read where the surface is.

It is fast and needs little memory. There is no random part, so every run of a picture gives the same shape."""

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .background import square
from .gpu import Timer, free
from .surface import extract, upright
from .triposr import TripoSR
from .triposr.model import PICTURE, RADIUS

log = logging.getLogger("local3d")
DENSITY = 25.0  # the surface is where the density passes this
FOREGROUND = 0.85  # share of the picture's side that the subject fills
GREY = 127  # the background the model was trained with
CHECKPOINT = "model.ckpt"


def pixels(image: Image.Image, mask: np.ndarray) -> torch.Tensor:
    """What the model was trained on: the subject on grey, PICTURE px, ImageNet normalisation."""
    framed, _ = square(image, mask, (1 / FOREGROUND - 1) / 2, GREY)
    small = framed.resize((PICTURE, PICTURE), Image.Resampling.BILINEAR)
    x = (np.asarray(small, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None]


def _planes(net: TripoSR, picture: torch.Tensor, device: str, dtype: torch.dtype) -> torch.Tensor:
    for part in (net.image_tokenizer, net.tokenizer, net.backbone, net.post_processor):
        part.to(device, dtype)
    return net.planes(picture.to(device, dtype)).float()


@torch.inference_mode()
def generate(
    image: Image.Image,
    mask: np.ndarray,
    weights: Path,
    device: str,
    cells: int,
    progress: Callable[[str, float], None],
) -> tuple[np.ndarray, np.ndarray]:
    progress("loading", 0)
    with Timer("loading", device):
        net = TripoSR.load(weights / CHECKPOINT)

    progress("generating", 0)
    with Timer("shape model", device):
        picture = pixels(image, mask)
        planes = _planes(net, picture, device, torch.float16 if device == "cuda" else torch.float32)
        if not torch.isfinite(planes).all() and device == "cuda":
            # Some cards (GTX 16 series) fail in half precision. Full precision still fits: about 1.7 GB of weights.
            log.warning("half precision gave no numbers, using full precision")
            del net, planes
            free()
            net = TripoSR.load(weights / CHECKPOINT)
            planes = _planes(net, picture, device, torch.float32)
    if not torch.isfinite(planes).all():
        raise ValueError("gpu_numbers")
    decoder = net.decoder.to(device, torch.float32)
    del net.image_tokenizer, net.backbone, net.post_processor
    net.decoder = decoder
    free()

    with Timer("surface", device):
        chunk = 100_000

        def field(points: np.ndarray) -> np.ndarray:
            nonlocal chunk
            while True:
                try:
                    out = [
                        net.density(planes, torch.from_numpy(points[i : i + chunk].copy()).to(device)).cpu()
                        for i in range(0, len(points), chunk)
                    ]
                    return torch.cat(out).numpy() - DENSITY
                except torch.OutOfMemoryError:
                    if chunk < 4000:
                        raise
                    chunk //= 2
                    free()

        verts, faces = extract(field, RADIUS, cells, lambda p: progress("surface", p))
    return upright(verts), faces
