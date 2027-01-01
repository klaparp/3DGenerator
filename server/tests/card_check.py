"""Runs the local cartoon with the real weights, but few layers, on a pretend graphics card (fake_card.py).

    cd server && PYTHONPATH=. ../portable/build/env/bin/python -m tests.card_check <picture> [size] [low|same]

`low` prints the peak graphics memory of the reading and the drawing. `same` compares the slow way with the normal way.
The picture itself is meaningless: the model has 2 of its 32 layers. 320 takes 1 minute, 768 about 4 on 4 cores.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.local3d import redraw as engine
from tests import fake_card

MODEL = Path(__file__).resolve().parents[2] / "portable/build/models/Qwen-Image-2.1-Turbo"
LAYERS, STEPS = 2, 2


def small_copy(folder: Path) -> None:
    for f in MODEL.rglob("*"):
        if f.is_file():
            t = folder / f.relative_to(MODEL)
            t.parent.mkdir(parents=True, exist_ok=True)
            t.symlink_to(f)

    def change(name, edit):
        path = folder / name
        data = json.loads(path.read_text())
        edit(data)
        path.unlink()  # the link, not the real file
        path.write_text(json.dumps(data))

    change("transformer/config.json", lambda d: d.update(num_layers=LAYERS))
    change("text_encoder/config.json", lambda d: d["text_config"].update(num_hidden_layers=LAYERS))
    change("model_index.json", lambda d: d.update(sample_sigmas=d["sample_sigmas"][:STEPS]))


def main() -> None:
    picture = Image.open(sys.argv[1]).convert("RGB")
    size, what = int((sys.argv[2:] or [320])[0]), (sys.argv[3:] or ["low"])[0]

    class Patch:
        setattr = staticmethod(setattr)

    fake_card.pretend(Patch, 3.3)
    release, peaks = engine.release, []

    def note(device, streamed):
        peaks.append(round(fake_card.used["peak"] / 2**30, 2))
        release(device, streamed)
        fake_card.used["peak"] = fake_card.used["now"]

    engine.release = note
    engine.precisions = lambda _device: (torch.bfloat16, torch.bfloat16)
    with tempfile.TemporaryDirectory() as tmp:
        small_copy(Path(tmp))

        def draw(device, low):
            return engine.redraw([picture], "a clay figure", Path(tmp), device, 1, size, lambda *_: None, None, low)

        plain = draw("cpu", False) if what == "same" else None
        peaks.clear()
        with fake_card.Card():
            slow = draw("cuda", True)
    print(f"{slow.size}, peak GiB: reading {peaks[0]}, drawing {peaks[1]}")
    if plain:
        print("largest difference in a pixel:", int(np.abs(np.int16(plain) - np.int16(slow)).max()))


if __name__ == "__main__":
    main()
