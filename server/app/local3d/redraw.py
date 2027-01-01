"""Redraws a picture with Qwen-Image-2.1-Turbo (8 steps). Works from about 5 GB of free graphics memory.

With `low` about half of that is enough: the picture coder runs on the processor and what the model remembers of the
text and the original picture waits in ordinary memory. The numbers are the same, it only takes longer.
"""

import gc
import json
import logging
import math
import os
import time
from pathlib import Path

import torch
from PIL import Image

from .stream import Streamed

log = logging.getLogger("local3d")
RESERVE_GB = 4.5  # for calculations; graphics memory above this keeps parts of the model loaded


def precisions(device: str) -> tuple[torch.dtype, torch.dtype]:
    """For the text encoder and for the image model. Cards before the RTX 30 series only emulate bf16."""
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float32, torch.float16
    return (torch.bfloat16, torch.bfloat16) if device == "cuda" else (torch.float32, torch.float32)


def reading_size(size: int, count: int) -> int:
    """What is read stays on the card during the drawing: two pictures together may take what one does.

    Never below 320: the reader enlarges smaller pictures by itself, and then the parts no longer match.
    """
    return max(320, round(size / math.sqrt(max(1, count)) / 32) * 32)


def room(device: str) -> float:
    """Bytes of free graphics memory. Respects the limit for cards other programs depend on."""
    if device != "cuda":
        return 0
    free, limit = torch.cuda.mem_get_info()[0], float(os.environ.get("LOCAL_3D_MAX_GB") or 0) * 2**30
    if limit:
        free = min(free, limit - torch.cuda.memory_allocated())
    return free


def spare(device: str) -> float:
    """Bytes of graphics memory that model parts may keep."""
    return room(device) - RESERVE_GB * 2**30 if device == "cuda" else 0


def remember_in_ram(device: str) -> None:
    """The model keeps about 2 GB of intermediate results for a 1024 px original: park them outside the card."""
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVLayerCache as Cache

    def store(self, k, v):
        self.k, self.v = k.to("cpu"), v.to("cpu")

    def get(self):
        if self.k is None:
            raise RuntimeError("KV cache has not been populated yet.")
        return self.k.to(device), self.v.to(device)

    Cache.store, Cache.get = store, get  # this process draws one picture and ends


def empty(factory):
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        return factory().eval().requires_grad_(False)


def release(device: str, streamed: Streamed) -> None:
    streamed.close()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def develop(decode, latents: torch.Tensor, tile=32, overlap=12, scale=16) -> torch.Tensor:
    """Turns the result into pixels in overlapping tiles of full size, faded into each other, to save memory."""

    def starts(length: int) -> list[int]:
        last = max(0, length - tile)
        count = math.ceil(last / (tile - overlap)) + 1
        return [round(last * i / max(1, count - 1)) for i in range(count)]

    def ramp(start: int, length: int, size: int, like: torch.Tensor) -> torch.Tensor:
        """0 for the 32 pixels next to a cut, where the picture is unreliable, then rising to 1."""
        n = torch.arange(size, device=like.device, dtype=like.dtype)
        rise = overlap * scale - 64
        left = ((n - 31) / rise).clamp(0, 1) if start else torch.ones_like(n)
        right = ((size - 32 - n) / rise).clamp(0, 1) if start + tile < length else torch.ones_like(n)
        return torch.minimum(left, right)

    height, width = latents.shape[-2:]
    total = weight = None
    for y in starts(height):
        for x in starts(width):
            part = decode(latents[..., y : y + tile, x : x + tile])
            h, w = part.shape[-2:]
            fade = [ramp(y, height, h, part), ramp(x, width, w, part)]
            mask = fade[0][:, None] * fade[1]
            if weight is None:
                total = part.new_zeros(*part.shape[:-2], height * scale, width * scale)
                weight = part.new_zeros(height * scale, width * scale)
            top, left = y * scale, x * scale
            total[..., top : top + h, left : left + w] += part * mask
            weight[top : top + h, left : left + w] += mask
    return total / weight


@torch.inference_mode()
def redraw(
    pictures: list[Image.Image],
    prompt: str,
    folder: Path,
    device: str,
    seed: int,
    size: int,
    progress,
    ratio: float | None = None,
    low: bool = False,
) -> Image.Image:
    """`ratio` is width / height of the result, by default that of the first picture."""
    from diffusers import (
        AutoencoderKLQwenImage21,
        FlowMatchEulerDiscreteScheduler,
        QwenImage21Pipeline,
        QwenImage21Transformer2DModel,
    )
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    start = time.monotonic()
    text_type, image_type = precisions(device)
    progress("loading", 0)
    if low:
        remember_in_ram(device)

    encoder = empty(lambda: Qwen3VLForConditionalGeneration._from_config(
        AutoConfig.from_pretrained(folder / "text_encoder"), dtype=text_type
    ))  # fmt: skip
    encoder.lm_head = torch.nn.Identity()  # writes text, not used here
    see = [f"model.visual.blocks.{i}" for i in range(len(encoder.model.visual.blocks))]
    read = [f"model.language_model.layers.{i}" for i in range(len(encoder.model.language_model.layers))]
    parts = [*see, "model.language_model.embed_tokens", *read]
    reading = Streamed(encoder, folder / "text_encoder", parts, device, text_type)

    vae = AutoencoderKLQwenImage21.from_pretrained(folder / "vae", torch_dtype=torch.float32)
    vae = vae.to("cpu" if low else device).eval()

    network = empty(lambda: QwenImage21Transformer2DModel.from_config(
        QwenImage21Transformer2DModel.load_config(folder / "transformer")
    ))  # fmt: skip
    drawing: list[Streamed] = []

    class Pipeline(QwenImage21Pipeline):
        _execution_device = torch.device(device)

        def _get_qwen_prompt_embeds(self, *args, **kw):
            embeds, *rest = super()._get_qwen_prompt_embeds(*args, **kw)
            release(device, reading)
            keep = 0 if low else spare(device)
            blocks = [f"transformer_blocks.{i}" for i in range(len(network.transformer_blocks))]
            drawing.append(Streamed(network, folder / "transformer", blocks, device, image_type, keep))
            log.info(
                "picture read: %.1f s, %d of %d parts stay loaded",
                time.monotonic() - start,
                drawing[0].kept,
                len(blocks),
            )
            return embeds.to(image_type), *rest

        def _encode_vae_image(self, image, generator):
            return super()._encode_vae_image(image.to(self.vae.device, self.vae.dtype), generator).to(image)

    settings = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
    pipe = Pipeline(
        FlowMatchEulerDiscreteScheduler.from_pretrained(folder / "scheduler"),
        vae,
        encoder,
        AutoProcessor.from_pretrained(folder / "processor"),
        network,
        settings["sample_sigmas"],
    )
    pipe.set_progress_bar_config(disable=True)
    steps = len(settings["sample_sigmas"])

    def after(_pipe, i, _t, values):
        if not torch.isfinite(values["latents"]).all():
            raise ValueError("gpu_numbers")
        log.info("redraw step %d of %d: %.1f s", i + 1, steps, time.monotonic() - start)
        progress("drawing", (i + 1) / steps)
        return values

    # Never so narrow that the subject gets few pixels.
    ratio = min(2.0, max(0.5, ratio or pictures[0].width / pictures[0].height))
    width, height = (round(size * math.sqrt(r) / 32) * 32 for r in (ratio, 1 / ratio))
    latents = pipe(
        prompt, image=pictures or None, width=width, height=height, output_resolution=reading_size(size, len(pictures)), output_type="latent",
        generator=torch.Generator("cpu").manual_seed(seed), callback_on_step_end=after,
    ).images  # fmt: skip
    release(device, drawing[0])
    progress("finishing", 0)
    latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor).to(vae.device, vae.dtype)
    mean, std = (torch.tensor(v, device=vae.device, dtype=vae.dtype).view(1, -1, 1, 1, 1)
                 for v in (vae.config.latents_mean, vae.config.latents_std))  # fmt: skip
    pixels = develop(lambda part: vae.decode(part, return_dict=False)[0][:, :, 0], latents * std + mean)
    if not torch.isfinite(pixels).all():
        raise ValueError("gpu_numbers")
    result = pipe.image_processor.postprocess(pixels, output_type="pil")[0]
    if device == "cuda":
        log.info("redraw: %.1f s, peak %.2f GB", time.monotonic() - start, torch.cuda.max_memory_allocated() / 2**30)
    return result
