"""What both shape models need on a small graphics card: timing with peak memory, and giving memory back."""

import gc
import logging
import time

import torch

log = logging.getLogger("local3d")


class Timer:
    """Logs time and peak graphics memory of each part: the numbers we need to judge a card.

    The largest per-part peak is kept in the class attribute `peak_gb` (reset per run by the worker), so the whole
    run's peak graphics memory can be reported to the usage statistics."""

    peak_gb = 0.0

    def __init__(self, name: str, device: str):
        self.name, self.device = name, device

    def __enter__(self):
        self.t = time.monotonic()
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def __exit__(self, *_):
        gb = torch.cuda.max_memory_reserved() / 2**30 if self.device == "cuda" else 0.0
        Timer.peak_gb = max(Timer.peak_gb, gb)
        log.info("%s: %.1f s%s", self.name, time.monotonic() - self.t, f", peak {gb:.2f} GB" if gb else "")


def free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
