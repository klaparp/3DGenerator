"""Stands in for app.local3d.worker: same input and output, no graphics card. The seed picks the outcome."""

import json
import sys

import numpy as np
import trimesh

task = json.loads(sys.argv[1])
print(json.dumps({"stage": "fetching", "percent": 40}), flush=True)
print("some library writes here too", flush=True)
print("2026 local3d: shape model: 1.0 s, peak 3.30 GB", file=sys.stderr, flush=True)
if task["seed"] == 2:
    print(json.dumps({"ok": False, "code": "gpu_memory", "detail": "2.1 / 4 GB"}))
elif task["seed"] == 3:
    sys.exit(5)
else:
    mesh = trimesh.creation.icosphere(subdivisions=5)
    grey = np.tile([200, 200, 200, 255], (len(mesh.vertices), 1))
    left = np.where(mesh.vertices[:, :1] < 0, [[200, 40, 30, 255]], [[30, 60, 200, 255]])
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=(left if task["colour"] else grey).astype(np.uint8))
    mesh.export(task["dst"], file_type="glb")
    print(
        json.dumps(
            {
                "ok": True,
                "stats": {
                    "model": task["model"],
                    "cells": task["cells"],
                    "back_used": bool(task.get("back")) and task["seed"] != 4,
                },
            }
        )
    )
