"""Stands in for app.local3d.cartoon: same input and output, no graphics card."""

import json
import sys

from PIL import Image

task = json.loads(sys.argv[1])
print(json.dumps({"stage": "drawing", "percent": 25}), flush=True)
if "FAIL" in task["prompt"]:
    print(json.dumps({"ok": False, "code": "gpu_memory", "detail": "2.1 / 5 GB"}))
else:
    if task.get("pose"):
        width, height = Image.open(task["pose"]).size
        assert (width, height) in ((768, 1024), (1024, 768))
        assert width / height == task["ratio"]
    picture = Image.new("RGB", (round(320 * task.get("ratio", 1)), 320), "white")
    picture.paste((40, 90 + task["seed"] % 100, 200), (90, 60, 230, 300))
    picture.save(task["dst"], "PNG")
    print(json.dumps({"ok": True, "stats": {}}))
