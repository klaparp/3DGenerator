"""Needs the packages of the portable version: run with portable/build/env, skipped elsewhere."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
from safetensors.torch import save_file  # noqa: E402

from app.local3d.redraw import develop, empty, reading_size, spare  # noqa: E402
from app.local3d.stream import Streamed  # noqa: E402


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(8, 16)
        self.blocks = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.GELU()) for _ in range(5)
        )
        self.register_buffer("scale", torch.tensor(2.0), persistent=False)

    def forward(self, x):
        x = self.first(x) * self.scale
        for b in self.blocks:
            x = x + b(x)
        return x


@pytest.mark.parametrize(("keep", "kept"), [(0, 0), (2 * 272 * 4, 2), (10**9, 5)])
def test_streaming_gives_the_same_numbers(tmp_path, keep, kept):
    torch.manual_seed(1)
    whole, x = Net(), torch.randn(3, 8)
    state = whole.state_dict()
    save_file({k: v for k, v in state.items() if "blocks.3" not in k}, tmp_path / "a.safetensors")
    save_file({k: v for k, v in state.items() if "blocks.3" in k}, tmp_path / "b.safetensors")
    model = empty(Net)
    streamed = Streamed(model, tmp_path, [f"blocks.{i}" for i in range(5)], "cpu", torch.float32, keep)
    assert streamed.kept == kept
    with torch.inference_mode():
        for _ in range(3):
            assert torch.equal(model(x), whole(x))
    assert sum(not p.is_meta for p in model.blocks.parameters()) == 2 * kept  # nothing else is left in memory
    streamed.close()
    assert all(p.is_meta for p in model.parameters())


@pytest.mark.parametrize("size", [(26, 40), (64, 64), (20, 90)])
def test_tiles_leave_no_seams(size):
    latents = torch.randn(1, 1, 1, *size)
    calls = []

    def decode(part):
        calls.append(part.shape[-2:])
        return part[:, :, 0].repeat_interleave(16, -1).repeat_interleave(16, -2)

    assert torch.allclose(develop(decode, latents), decode(latents), atol=1e-4)
    assert all(h == min(32, size[0]) and w == min(32, size[1]) for h, w in calls[:-1])


@pytest.mark.parametrize(("limit", "gb"), [(None, 17.5), ("8", 2.5)])
def test_the_memory_limit_is_respected(monkeypatch, limit, gb):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (22 * 2**30, 24 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 2**30)
    monkeypatch.setenv("LOCAL_3D_MAX_GB", limit) if limit else monkeypatch.delenv("LOCAL_3D_MAX_GB", raising=False)
    assert spare("cuda") == gb * 2**30


def test_two_pictures_share_the_room_of_one_but_never_get_too_small():
    assert [reading_size(1024, n) for n in (0, 1, 2)] == [1024, 1024, 736]
    assert reading_size(384, 2) == 320


def test_a_small_card_keeps_only_what_works_right_now(tmp_path, monkeypatch):
    from . import fake_card

    whole, x = Net(), torch.randn(3, 8)
    save_file(whole.state_dict(), tmp_path / "a.safetensors")
    fake_card.pretend(monkeypatch, 3.3)
    with fake_card.Card(), torch.inference_mode():
        streamed = Streamed(empty(Net), tmp_path, [f"blocks.{i}" for i in range(5)], "cuda", torch.float32)
        y = streamed.model(x.to("cuda"))
        assert y.device.type == "cuda"
        assert torch.equal(y.cpu(), whole(x))
        with pytest.raises(RuntimeError, match="others are on the card"):
            streamed.model(x)
        streamed.close()


def test_what_the_model_remembers_waits_outside_the_card(monkeypatch):
    cache = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21").QwenImage21KVLayerCache
    from app.local3d.redraw import remember_in_ram

    from . import fake_card

    monkeypatch.setattr(cache, "store", cache.store)  # restored after the test
    monkeypatch.setattr(cache, "get", cache.get)
    with fake_card.Card():
        remember_in_ram("cuda")
        one, k = cache(), torch.ones(1, 4, 2, 8).to("cuda")
        with pytest.raises(RuntimeError):
            one.get()
        one.store(k, k)
        assert (one.k.device.type, one.v.device.type) == ("cpu", "cpu")
        assert [t.device.type for t in one.get()] == ["cuda", "cuda"]


@pytest.mark.parametrize(("free", "low", "size"), [(3.3, True, 768), (5.5, False, 1024)])
def test_little_free_memory_selects_the_slow_way(tmp_path, monkeypatch, free, low, size):
    from PIL import Image

    from app.local3d import cartoon, redraw, weights

    from . import fake_card

    fake_card.pretend(monkeypatch, free)
    for name in ("LOCAL_3D_DEVICE", "LOCAL_3D_MAX_GB", "LOCAL_IMAGE_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(weights, "model", lambda *_: tmp_path)
    monkeypatch.setattr(fake_card, "used", {"now": 0, "peak": 0})
    seen = []
    monkeypatch.setattr(redraw, "redraw", lambda *a: seen.append(a) or Image.new("RGB", (32, 32)))
    Image.new("RGB", (32, 32)).save(tmp_path / "in.png")
    task = {"src": str(tmp_path / "in.png"), "dst": str(tmp_path / "out"), "prompt": "x", "seed": 1}
    assert "peak_gb" in cartoon.run(task, lambda *_: None)
    assert (seen[0][5], seen[0][8]) == (size, low)
