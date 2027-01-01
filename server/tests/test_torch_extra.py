"""portable/start.py picks the PyTorch build that has code for the graphics card."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("start", Path(__file__).resolve().parents[2] / "portable" / "start.py")
start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(start)


@pytest.mark.parametrize(
    ("answer", "extra"), [("12.0", "gpu-cu130"), ("10.0", "gpu-cu130"), ("8.6", "gpu"), ("6.1", "gpu")]
)
def test_the_build_follows_the_card(monkeypatch, answer, extra):
    class Out:
        stdout = answer + "\n"

    monkeypatch.setattr(start.subprocess, "run", lambda *a, **k: Out())
    assert start.torch_extra() == extra


@pytest.mark.parametrize(("card", "extra"), [("NVIDIA GeForce RTX 5080, 16303 MiB", "gpu-cu130"), (None, "gpu")])
def test_without_compute_cap_the_name_decides(monkeypatch, card, extra):
    def fail(*a, **k):
        raise OSError

    monkeypatch.setattr(start.subprocess, "run", fail)
    monkeypatch.setattr(start, "graphics_card", lambda: card)
    assert start.torch_extra() == extra
