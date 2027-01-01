"""Stands in for app.providers.hf_space: same input and output, no network. The seed picks the outcome."""

import json
import os
import sys

import trimesh
from PIL import Image, ImageDraw

from .fake_openrouter import figure_glb

task = json.loads(sys.argv[1])
assert "HF_TOKEN" not in sys.argv[1]
print(json.dumps({"stage": "waiting"}), flush=True)
if task["seed"] == 2:
    print(json.dumps({"ok": False, "code": "hf_quota", "detail": "120s requested"}))
elif task["seed"] == 3:
    sys.exit(5)
elif task["seed"] == 4 and not os.environ.get("HF_TOKEN"):
    print(json.dumps({"ok": False, "code": "ai_bad_key"}))
else:
    print(json.dumps({"stage": "generating"}), flush=True)
    view = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(view)
    draw.ellipse((100, 100, 300, 300), fill=(200, 40, 30))
    draw.rectangle((180, 180, 220, 220), fill="white")  # a white spot inside belongs to the subject
    view.save(task["view"], "PNG")
    if task["model"] == "triposg":  # grey, as from the real one
        trimesh.creation.icosphere(subdivisions=4).export(task["dst"], file_type="glb")
    else:
        with open(task["dst"], "wb") as f:
            f.write(figure_glb())
    print(json.dumps({"ok": True, "stats": {}}))
