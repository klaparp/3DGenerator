"""TripoSG (MIT) on a small graphics card: the three networks are loaded one at a time instead of all together."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Dinov2Model

from .gpu import Timer, free
from .surface import extract
from .triposg.models.autoencoders import TripoSGVAEModel
from .triposg.models.transformers import TripoSGDiTModel
from .triposg.schedulers import RectifiedFlowScheduler

BOUND = 1.005
TOKENS = 2048
GUIDANCE = 7.0


def _pixels(image: Image.Image) -> torch.Tensor:
    """What the model's own preprocessor does: 256 px, centre 224 px, ImageNet normalisation."""
    small = image.resize((256, 256), Image.Resampling.BICUBIC).crop((16, 16, 240, 240))
    x = (np.asarray(small, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None]


@torch.inference_mode()
def generate(
    image: Image.Image,
    weights: Path,
    device: str,
    steps: int,
    cells: int,
    seed: int,
    progress: Callable[[str, float], None],
) -> tuple[np.ndarray, np.ndarray]:
    dtype = torch.float16 if device == "cuda" else torch.float32

    def load(cls, folder: str, dtype: torch.dtype):
        return cls.from_pretrained(str(weights / folder), torch_dtype=dtype, local_files_only=True).to(device).eval()

    progress("loading", 0)
    with Timer("image encoder", device):
        net = load(Dinov2Model, "image_encoder_dinov2", dtype)
        seen = net(_pixels(image).to(device, dtype)).last_hidden_state
        condition = torch.cat([torch.zeros_like(seen), seen])
    del net, seen
    free()

    with Timer("shape model", device):
        net = load(TripoSGDiTModel, "transformer", dtype)
        scheduler = RectifiedFlowScheduler.from_pretrained(str(weights / "scheduler"))
        scheduler.set_timesteps(steps, device=device)
        noise = torch.randn((1, TOKENS, net.config.in_channels), generator=torch.Generator().manual_seed(seed))
        latents = noise.to(device, dtype)
        for i, t in enumerate(scheduler.timesteps):
            progress("generating", i / steps)
            out = net(torch.cat([latents] * 2), t.expand(2), encoder_hidden_states=condition, return_dict=False)[0]
            blank, guided = out.chunk(2)
            latents = scheduler.step(blank + GUIDANCE * (guided - blank), t, latents, return_dict=False)[0].to(dtype)
    del net, condition, out, blank, guided
    free()
    if not torch.isfinite(latents).all():
        raise ValueError("gpu_numbers")

    with Timer("surface", device):
        decoder = load(TripoSGVAEModel, "vae", torch.float32)
        latents, chunk = latents.float(), 50_000

        def field(points: np.ndarray) -> np.ndarray:
            nonlocal chunk
            x = torch.from_numpy(points)[None]
            while True:
                try:
                    # The network says plus outside and minus inside.
                    return -decoder._decode(latents, x, num_chunks=chunk, to_cpu=True).sample[0, :, 0].float().numpy()
                except torch.OutOfMemoryError:
                    if chunk < 4000:
                        raise
                    chunk //= 2
                    free()

        result = extract(field, BOUND, cells, lambda p: progress("surface", p))
    return result
