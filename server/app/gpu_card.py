"""How much the graphics card can hold, so the app only offers and downloads what can run on it.

Asks nvidia-smi (no torch in the server process). Unknown card = nothing is hidden: the workers still check free memory.
"""

import os
import subprocess

# total memory of the card, a bit above what each worker demands free (cartoon.py, worker.py 4 GB for TripoSG)
CARTOON_GB = 3.5  # the slower way with little memory (cartoon.LOW_GB)
CARTOON_FULL_GB = 5.5
TRIPOSG_GB = 4.5


def total_gb() -> float | None:
    if os.environ.get("LOCAL_3D_DEVICE", "cuda") != "cuda":
        return None
    query = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=10, check=True).stdout
        total = float(out.splitlines()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    limit = float(os.environ.get("LOCAL_3D_MAX_GB") or 0)
    return min(total, limit) if limit else total


def fits(total: float | None, needed: float) -> bool:
    return total is None or total >= needed
