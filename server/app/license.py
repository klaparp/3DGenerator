"""Open, disclosed registration and usage statistics for the portable build.

This reports to Klåparp's license server (the same server the update button uses) so the owner can see how many
installations run and how they are used. It is NOT hidden and NOT enforced: it is disclosed in the UI (Inställningar)
and in LAS-MIG.txt, and the owner turns it off with TELEMETRY=0.

IMPORTANT — what is sent, by design and forever: only COUNTS, CATEGORIES, VERSIONS and HARDWARE. The payload is built
by collect_stats() from the fixed whitelist below, which runs COUNT/GROUP BY over non-content columns only. Images,
cartoon pictures, prompts, the OpenRouter key, project names, file contents and file paths are NEVER read here and can
never be sent. If you add a figure, keep it a number or a short category — never free user text.

Active only in the portable build (cfg.update_dir set) and only when cfg.telemetry is true.
"""

import asyncio
import logging
import platform
import secrets
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .config import Config
from .db import Db, now
from .update import version_of

log = logging.getLogger("uvicorn.error")
APP = "3d-generator"
REGISTER_AFTER, REPORT_EVERY, RETRY = 20, 6 * 3600, 1800  # seconds
_B32 = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _new_key() -> str:
    """A human-readable id for this installation, shown in the UI. Not a secret and not checked by the server."""
    chars = "".join(secrets.choice(_B32) for _ in range(15))
    return "3DG-" + "-".join(chars[i : i + 5] for i in range(0, 15, 5))


def load_or_create(data_dir: Path) -> dict:
    """The installation's own key + random instance id, made once on first run and kept in data/license.json."""
    import json

    path = data_dir / "license.json"
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(info, dict) and info.get("instance_id") and info.get("key"):
            return info
    except (OSError, ValueError):
        pass
    info = {"key": _new_key(), "instance_id": secrets.token_hex(16), "created_at": now()}
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info), encoding="utf-8")
    try:
        tmp.chmod(0o600)
    except OSError:
        pass
    tmp.replace(path)
    return info


def _gpu() -> str:
    """The graphics card name and memory, e.g. 'NVIDIA GeForce RTX 2060 (8192 MiB)'. Empty string if unknown."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    line = out.splitlines()[0].strip() if out else ""
    if not line:
        return ""
    parts = [p.strip() for p in line.split(",")]
    return f"{parts[0]} ({parts[1]})" if len(parts) >= 2 else parts[0]


def _env() -> dict:
    """Static, non-identifying facts about the computer. platform.platform() carries no host or user name."""
    try:
        import os

        cpus = os.cpu_count() or 0
    except Exception:
        cpus = 0
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": cpus}


def _counts(db: Db, sql: str) -> dict:
    """{category: count} from a GROUP BY, only ever category labels and integers."""
    return {str(r["k"]): int(r["n"]) for r in db.all(sql) if r["k"] is not None}


def _pct(values: list[float], q: float) -> float:
    """Nearest-rank percentile of an already numeric list (q in 0..1); the list must be non-empty."""
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))]


def _timing(db: Db, sql: str) -> dict:
    """{category: {n, median_s, p90_s, max_s[, peak_gb_median, peak_gb_max]}} from finished jobs.

    Only numbers and category labels: how long a kind of job took (seconds) and how much graphics memory it used (GB).
    Rows come from jobs that finished with status 'done' and have both timestamps; `k`=label, `s`/`f`=epoch-ms, `p`=peak_gb.
    """
    groups: dict[str, dict[str, list[float]]] = {}
    for r in db.all(sql):
        if r["k"] is None or r["s"] is None or r["f"] is None or r["f"] <= r["s"]:
            continue
        g = groups.setdefault(str(r["k"]), {"secs": [], "peaks": []})
        g["secs"].append((r["f"] - r["s"]) / 1000.0)
        if r["p"] is not None:
            g["peaks"].append(float(r["p"]))
    out: dict[str, dict] = {}
    for label, g in groups.items():
        secs = g["secs"]
        row = {
            "n": len(secs),
            "median_s": round(_pct(secs, 0.5), 1),
            "p90_s": round(_pct(secs, 0.9), 1),
            "max_s": round(max(secs), 1),
        }
        if g["peaks"]:
            row["peak_gb_median"] = round(_pct(g["peaks"], 0.5), 2)
            row["peak_gb_max"] = round(max(g["peaks"]), 2)
        out[label] = row
    return out


def collect_stats(db: Db) -> dict:
    """The usage figures. WHITELIST ONLY — counts and categories, never names, prompts, images or paths."""
    one = lambda sql: int((db.one(sql) or {"n": 0})["n"])  # noqa: E731
    return {
        "projects": one("SELECT count(*) n FROM projects"),
        "images": one("SELECT count(*) n FROM images"),
        "cartoons": one("SELECT count(*) n FROM images WHERE kind='cartoon'"),
        "models": one("SELECT count(*) n FROM models"),
        "prints": one("SELECT count(*) n FROM prints"),
        "jobs_total": one("SELECT count(*) n FROM jobs"),
        "jobs_failed": one("SELECT count(*) n FROM jobs WHERE status='failed'"),
        "paid_calls_total": one("SELECT count(*) n FROM paid_calls"),
        "paid_today_image": db.paid_today("image"),
        "paid_today_model": db.paid_today("model"),
        "jobs_by_type": _counts(db, "SELECT type k, count(*) n FROM jobs GROUP BY type"),
        "models_by_engine": _counts(db, "SELECT engine k, count(*) n FROM models GROUP BY engine"),
        "images_by_style": _counts(
            db, "SELECT style k, count(*) n FROM images WHERE style IS NOT NULL GROUP BY style ORDER BY n DESC LIMIT 10"
        ),
        "errors_top": _counts(
            db,
            "SELECT error_code k, count(*) n FROM jobs WHERE error_code IS NOT NULL "
            "GROUP BY error_code ORDER BY n DESC LIMIT 5",
        ),
        # Time taken and peak graphics memory, so the owner can compare performance across graphics cards (grouped
        # on the server by the reported `gpu`). Only numbers and category labels, never content.
        "timing_by_type": _timing(
            db,
            "SELECT type k, started_at s, finished_at f, peak_gb p FROM jobs "
            "WHERE status='done' AND started_at IS NOT NULL AND finished_at IS NOT NULL",
        ),
        "timing_model_by_engine": _timing(
            db,
            "SELECT m.engine k, j.started_at s, j.finished_at f, j.peak_gb p FROM jobs j JOIN models m "
            "ON j.result_id = m.id WHERE j.type='model' AND j.status='done' "
            "AND j.started_at IS NOT NULL AND j.finished_at IS NOT NULL",
        ),
    }


class Reporter:
    """Registers this installation once, then reports usage every few hours. Errors never affect the app."""

    def __init__(self, cfg: Config, db: Db):
        self.cfg, self.db = cfg, db
        self.license = load_or_create(cfg.data_dir)
        self.version = version_of(Path(__file__).resolve().parents[1] / "pyproject.toml")
        self.env = _env()
        self.gpu = _gpu()
        self.tasks: set[asyncio.Task] = set()

    @property
    def url(self) -> str:
        if self.cfg.license_url:
            return self.cfg.license_url
        u = urlsplit(self.cfg.update_url)  # strip the "/apps/3d-generator" path: the API is at the server root
        return f"{u.scheme}://{u.netloc}"

    def info(self) -> dict:
        """Shown in the UI so the user can see exactly what runs. No figures, just the disclosure."""
        return {"enabled": True, "app": APP, "key": self.license["key"], "url": self.url}

    def _base(self) -> dict:
        return {
            "app": APP,
            "instance_id": self.license["instance_id"],
            "key": self.license["key"],
            "version": self.version,
            "os": self.env["platform"],
            "gpu": self.gpu,
        }

    def start(self) -> None:
        task = asyncio.create_task(self._watch())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def stop(self) -> None:
        for t in list(self.tasks):
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def _watch(self) -> None:
        await asyncio.sleep(REGISTER_AFTER)
        await self._post("register", self._base() | {"env": self.env})
        while True:
            try:
                stats = await asyncio.to_thread(collect_stats, self.db)
                await self._post("report", self._base() | {"env": self.env, "stats": stats})
                wait = REPORT_EVERY
            except asyncio.CancelledError:
                raise
            except Exception:
                log.info("usage report failed (the app is unaffected)", exc_info=True)
                wait = RETRY
            await asyncio.sleep(wait)

    async def _post(self, path: str, body: dict) -> None:
        async with httpx.AsyncClient(timeout=20, headers={"User-Agent": "3d-generator"}) as client:
            r = await client.post(f"{self.url}/api/v1/app/{path}", json=body)
            r.raise_for_status()
