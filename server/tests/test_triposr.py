"""The TripoSR network itself. Needs PyTorch, so it is run like test_stream.py, with the portable environment."""

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from app.local3d.shape_sr import pixels  # noqa: E402
from app.local3d.triposr import TripoSR  # noqa: E402
from app.local3d.triposr.model import Attention, Seeing  # noqa: E402


def test_parameters_have_the_names_and_sizes_of_the_checkpoint():
    with torch.device("meta"):
        state = TripoSR().state_dict()
    # The published checkpoint without its unused pooler.
    assert (len(state), sum(v.numel() for v in state.values())) == (547, 418_685_036)
    for name, shape in {
        "image_tokenizer.model.embeddings.position_embeddings": (1, 197, 768),
        "image_tokenizer.model.encoder.layer.11.attention.attention.query.weight": (768, 768),
        "tokenizer.embeddings": (3, 1024, 32, 32),
        "backbone.transformer_blocks.15.attn2.to_k.weight": (1024, 768),
        "backbone.transformer_blocks.0.ff.net.0.proj.weight": (8192, 1024),
        "post_processor.upsample.weight": (1024, 40, 2, 2),
        "decoder.layers.18.weight": (4, 64),
    }.items():
        assert tuple(state[name].shape) == shape, name


def test_small_parts_run_and_positions_stretch_to_a_larger_picture():
    see = Seeing(width=24, layers=0)
    assert see.places(32).shape == (1, 1 + 32 * 32, 24)
    assert see(torch.zeros(1, 3, 64, 64)).shape == (1, 17, 24)
    assert Attention(16, 8, 2)(torch.zeros(1, 5, 16), torch.zeros(1, 3, 8)).shape == (1, 5, 16)


def test_the_picture_is_framed_on_grey():
    mask = np.zeros((300, 200), bool)
    mask[50:250, 60:140] = True
    x = pixels(Image.new("RGB", (200, 300), "black"), mask)
    assert x.shape == (1, 3, 512, 512)
    grey = (127 / 255 - 0.485) / 0.229
    assert x[0, 0, 0, 0] == pytest.approx(grey, abs=1e-3)
    assert x[0, 0, 256, 256] == pytest.approx(-0.485 / 0.229, abs=1e-3)
