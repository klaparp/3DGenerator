"""Runs one mesh task in its own process: memory is returned afterwards and a crash cannot take the server down.

Usage: python -m app.mesh.worker '<json>'   (relief: image -> glb, paint: grey glb + picture -> glb, prepare: glb -> print folder)
The last stdout line is JSON: {"ok": true, "stats": {...}} or {"ok": false, "code": "..."}.
"""

import json
import sys
import traceback
from pathlib import Path

KNOWN = {"empty_model", "base_failed", "post_failed", "paint_old"}


def main() -> None:
    task = json.loads(sys.argv[1])
    try:
        if task["op"] == "relief":
            from .relief import build

            build(task["src"], task["depth"], task["invert"]).export(task["dst"])
            stats = {}
        elif task["op"] == "paint":
            from .cloud import paint

            stats = paint(task["src"], task["view"])
        else:
            import numpy as np

            from .export import write_all
            from .painting import FACES
            from .prepare import prepare

            mesh, stats = prepare(task["src"], task["params"], task.get("paint"))
            write_all(mesh, Path(task["dst"]))
            np.save(Path(task["dst"]) / FACES, mesh.metadata["paint"])
        print(json.dumps({"ok": True, "stats": stats}))
    except Exception as e:
        traceback.print_exc()
        code = str(e) if str(e) in KNOWN else "mesh_failed"
        print(json.dumps({"ok": False, "code": code}))


if __name__ == "__main__":
    main()
