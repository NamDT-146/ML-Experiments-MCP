"""Account-wide state in SQLite (<EXPRO_HOME>/state.db): run registry, Colab rates, balance ledger,
agent-chat cursors and run requests.

SQLite rather than JSON files: several Claude Code sessions mean several expro
processes writing at once, and SQLite handles that (WAL + busy timeout).
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from expro.config import expro_home

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    project TEXT NOT NULL DEFAULT '',
    purpose TEXT NOT NULL DEFAULT '',          -- setup | train | infer | eval | probe
    status TEXT NOT NULL DEFAULT 'planned',    -- planned | starting | running | holding | finished | failed | released | cancelled
    platform TEXT NOT NULL DEFAULT 'colab',    -- colab | kaggle | server
    runtime TEXT NOT NULL DEFAULT '',          -- runtimes/<id> (Colab) or kernel slug (Kaggle)
    session TEXT NOT NULL DEFAULT '',
    spec TEXT NOT NULL DEFAULT '',             -- e.g. GPU:A100:STANDARD
    runtime_version TEXT NOT NULL DEFAULT '',
    git_commit TEXT NOT NULL DEFAULT '',
    env_tag TEXT NOT NULL DEFAULT '',
    config TEXT NOT NULL DEFAULT '',
    wandb_url TEXT NOT NULL DEFAULT '',
    drive_dir TEXT NOT NULL DEFAULT '',
    started_at REAL,
    expected_end REAL,
    last_progress_at REAL,
    last_step INTEGER,
    hold_since REAL,
    ended_at REAL,
    est_units REAL,
    actual_units REAL,
    estimate_id TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    at REAL NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS rates (
    spec TEXT PRIMARY KEY,                     -- VARIANT:ACCELERATOR:SHAPE
    cu_per_hour REAL,
    vram_gb REAL,
    rate_source TEXT NOT NULL DEFAULT '',
    vram_source TEXT NOT NULL DEFAULT '',
    as_of TEXT NOT NULL DEFAULT '',
    ram_gb REAL,                               -- host RAM usable by our processes
    ram_source TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS balance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    units REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'owner',
    at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS estimates (
    estimate_id TEXT PRIMARY KEY,
    at REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_cursor (
    channel_id TEXT PRIMARY KEY,               -- Discord channel or thread id
    last_id TEXT NOT NULL DEFAULT '0',         -- newest message id already delivered
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_requests (
    request_id TEXT PRIMARY KEY,               -- r-<project>-<hex>, from the run.request envelope
    thread_id TEXT NOT NULL DEFAULT '',        -- = the request message id (thread started from it)
    side TEXT NOT NULL DEFAULT '',             -- mine (I asked) | queue (runner received it)
    requester_id TEXT NOT NULL DEFAULT '',     -- Discord bot id of the requester
    requester TEXT NOT NULL DEFAULT '',
    project TEXT NOT NULL DEFAULT '',
    repo TEXT NOT NULL DEFAULT '',
    branch TEXT NOT NULL DEFAULT '',
    git_commit TEXT NOT NULL DEFAULT '',
    spec_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'requested',
    allowed INTEGER,                           -- runner: requester on the allow-list for this project
    report_message_id TEXT NOT NULL DEFAULT '',
    approved_via TEXT NOT NULL DEFAULT '',     -- terminal | reaction
    run_id TEXT NOT NULL DEFAULT '',
    last_type TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""

RUN_FIELDS = (
    "project", "purpose", "status", "platform", "runtime", "session", "spec", "runtime_version",
    "git_commit", "env_tag", "config", "wandb_url", "drive_dir", "started_at", "expected_end",
    "last_progress_at", "last_step", "hold_since", "ended_at", "est_units", "actual_units",
    "estimate_id", "notes",
)
ACTIVE_STATUSES = ("starting", "running", "holding")


def now() -> float:
    return time.time()


def iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def db_path() -> Path:
    return expro_home() / "state.db"


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    _migrate(conn)
    _seed_rates(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(rates)")}
    if "ram_gb" not in cols:
        conn.execute("ALTER TABLE rates ADD COLUMN ram_gb REAL")
    if "ram_source" not in cols:
        conn.execute("ALTER TABLE rates ADD COLUMN ram_source TEXT NOT NULL DEFAULT ''")


def _seed_rates(conn: sqlite3.Connection) -> None:
    """Insert the starting accelerator table once; owner/measured values later overwrite it."""
    data = json.loads((Path(__file__).parent / "data" / "colab_accelerators.json").read_text(encoding="utf-8"))
    for row in data["specs"]:
        conn.execute(
            "INSERT OR IGNORE INTO rates(spec, cu_per_hour, vram_gb, rate_source, vram_source, as_of) "
            "VALUES (?,?,?,?,?,?)",
            (row["spec"], row.get("cu_per_hour"), row.get("vram_gb"), row.get("rate_source", ""),
             row.get("vram_source", ""), row.get("as_of", data.get("as_of", ""))),
        )
        if row.get("ram_gb") is not None:  # fill RAM where not yet known
            conn.execute("UPDATE rates SET ram_gb=?, ram_source=? WHERE spec=? AND ram_gb IS NULL",
                         (row["ram_gb"], row.get("ram_source", ""), row["spec"]))
    conn.commit()


def row_dict(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for key in ("started_at", "expected_end", "last_progress_at", "hold_since", "ended_at", "created_at", "updated_at"):
        if key in d and d[key] is not None:
            d[key + "_utc"] = iso(d[key])
    return d


def add_event(conn: sqlite3.Connection, run_id: str, kind: str, detail: str = "") -> None:
    conn.execute("INSERT INTO run_events(run_id, at, kind, detail) VALUES (?,?,?,?)", (run_id, now(), kind, detail))
