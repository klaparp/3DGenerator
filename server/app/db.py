"""SQLite storage. All calls are short; one connection guarded by a lock."""

import json
import secrets
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

from .errors import AppError

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS images (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, style TEXT, mime TEXT NOT NULL, width INTEGER, height INTEGER, created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS models (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  image_id TEXT REFERENCES images(id) ON DELETE SET NULL, engine TEXT NOT NULL, created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS prints (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
  params TEXT NOT NULL, stats TEXT NOT NULL, created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  request_id TEXT NOT NULL UNIQUE, type TEXT NOT NULL, params TEXT NOT NULL,
  status TEXT NOT NULL, stage TEXT, error_code TEXT, error_detail TEXT,
  remote_id TEXT, result_id TEXT, cost_usd REAL, peak_gb REAL,
  created_at INTEGER NOT NULL, started_at INTEGER, finished_at INTEGER);
CREATE INDEX IF NOT EXISTS jobs_project ON jobs(project_id);
-- Paid calls live outside projects so that deleting a project never gives daily quota back.
CREATE TABLE IF NOT EXISTS paid_calls (job_id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS paid_calls_time ON paid_calls(kind, created_at);
"""


def new_id() -> str:
    return secrets.token_hex(12)


def now() -> int:
    return int(time.time() * 1000)


def day_start() -> int:
    """Local midnight in the host's time zone (Europe/Stockholm on myserver)."""
    return int(datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)


class Db:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.con = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA foreign_keys=ON")
        self.con.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Additive column migrations for databases made by an older version (CREATE TABLE IF NOT EXISTS never alters)."""
        have = {r["name"] for r in self.con.execute("PRAGMA table_info(jobs)")}
        if "peak_gb" not in have:  # added 0.8.4: peak graphics memory of a local run, for the usage statistics
            self.con.execute("ALTER TABLE jobs ADD COLUMN peak_gb REAL")

    def close(self) -> None:
        with self.lock:
            self.con.close()

    def all(self, sql: str, *args) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.con.execute(sql, args).fetchall()]

    def one(self, sql: str, *args) -> dict | None:
        rows = self.all(sql, *args)
        return rows[0] if rows else None

    def run(self, sql: str, *args) -> int:
        with self.lock:
            return self.con.execute(sql, args).rowcount

    def insert(self, table: str, row: dict) -> None:
        cols = ", ".join(row)
        self.run(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(row))})", *row.values())

    def paid_today(self, kind: str) -> int:
        return self.one("SELECT count(*) n FROM paid_calls WHERE kind=? AND created_at>=?", kind, day_start())["n"]

    def add_job(self, project_id: str, type_: str, params: dict, request_id: str, paid: str | None, limit: int) -> dict:
        """Create a job. The same request_id returns the same job, so a double click never orders twice.
        The daily limit is checked and reserved in the same transaction."""
        with self.lock:
            self.con.execute("BEGIN IMMEDIATE")
            try:
                old = self.one("SELECT * FROM jobs WHERE request_id=?", request_id)
                if old:
                    if old["project_id"] != project_id or old["type"] != type_:
                        raise AppError("request_id_reused", status=409)
                    self.con.execute("COMMIT")
                    return old
                if paid and self.paid_today(paid) >= limit:
                    raise AppError("daily_limit", str(limit), 429)
                job = dict(
                    id=new_id(), project_id=project_id, request_id=request_id, type=type_,
                    params=json.dumps(params), status="queued", created_at=now(),
                )  # fmt: skip
                self.insert("jobs", job)
                if paid:
                    self.insert("paid_calls", dict(job_id=job["id"], kind=paid, created_at=now()))
                self.con.execute("COMMIT")
            except BaseException:
                self.con.execute("ROLLBACK")
                raise
        return self.one("SELECT * FROM jobs WHERE id=?", job["id"])
