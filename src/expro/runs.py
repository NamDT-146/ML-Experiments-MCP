"""Run registry and the stale-run check (reconcile against Colab's list_runtimes)."""
from __future__ import annotations

import json
import re

from expro import state
from expro.colab_plan import parse_spec

STALL_MINUTES = 20        # no training progress for this long → STALLED
HOLD_LIMIT_MINUTES = 30   # owner decision 2026-12-10: a crashed/stalled runtime is kept 30 min, then released
OVERDUE_FACTOR = 1.2      # past expected end by 20 % → OVERDUE
RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,80}$")
PLATFORMS = {"colab", "kaggle", "server"}
PURPOSES = {"setup", "train", "infer", "eval", "probe"}
STATUSES = {"planned", "starting", "running", "holding", "finished", "failed", "released", "cancelled"}


def register(*, run_id: str, project: str = "", purpose: str = "train", platform: str = "colab",
             spec: str = "", runtime: str = "", session: str = "", runtime_version: str = "",
             git_commit: str = "", env_tag: str = "", config: str = "", wandb_url: str = "",
             drive_dir: str = "", expected_hours: float = 0.0, est_units: float | None = None,
             estimate_id: str = "", status: str = "planned", notes: str = "", conn=None) -> dict:
    conn = conn or state.connect()
    problems = []
    if not RUN_ID_RE.match(run_id or ""):
        problems.append("run_id must be lowercase letters, digits, . _ - (3-80 chars), e.g. 20261210-lora-libero-s0")
    if purpose not in PURPOSES:
        problems.append(f"purpose must be one of {sorted(PURPOSES)}")
    if platform not in PLATFORMS:
        problems.append(f"platform must be one of {sorted(PLATFORMS)}")
    if status not in STATUSES:
        problems.append(f"status must be one of {sorted(STATUSES)}")
    key = parse_spec(spec) if spec else ""
    if platform == "colab" and purpose == "setup" and key and not key.startswith("CPU"):
        problems.append(f"setup work runs on a CPU runtime, not {key} (rule: no expensive minutes on setup)")
    if purpose in {"train", "infer", "eval"} and git_commit and not re.fullmatch(r"[0-9a-f]{7,40}|v[\w.\-]+", git_commit):
        problems.append("git_commit must be a commit hash or a tag (not a branch name) so the run is reproducible")
    if platform == "colab" and purpose in {"train", "infer", "eval"} and key.startswith(("GPU", "TPU")) and not estimate_id:
        problems.append("GPU/TPU runs need an estimate_id from colab_estimate (the pre-run report shown to the user)")
    if conn.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
        problems.append(f"run_id {run_id} already exists (use run_update)")
    if problems:
        return {"ok": False, "problems": problems}
    t = state.now()
    started = t if status in {"starting", "running"} else None
    conn.execute(
        "INSERT INTO runs(run_id, project, purpose, status, platform, runtime, session, spec, runtime_version, git_commit, "
        "env_tag, config, wandb_url, drive_dir, started_at, expected_end, est_units, estimate_id, notes, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, project, purpose, status, platform, runtime, session, key, runtime_version, git_commit, env_tag,
         config, wandb_url, drive_dir, started, (started + expected_hours * 3600) if started and expected_hours else None,
         est_units, estimate_id, notes, t, t),
    )
    if expected_hours and not started:
        conn.execute("UPDATE runs SET notes = notes || ? WHERE run_id=?", (f" expected_hours={expected_hours}", run_id))
    state.add_event(conn, run_id, "registered", status)
    conn.commit()
    return {"ok": True, "run": get(run_id, conn=conn)["run"]}


def update(run_id: str, fields: dict, conn=None) -> dict:
    conn = conn or state.connect()
    if not conn.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
        return {"ok": False, "error": f"unknown run_id {run_id}"}
    bad = [k for k in fields if k not in state.RUN_FIELDS and k not in {"expected_hours", "progress_step"}]
    if bad:
        return {"ok": False, "error": f"unknown fields {bad}; allowed: {list(state.RUN_FIELDS)} + expected_hours, progress_step"}
    if "status" in fields and fields["status"] not in STATUSES:
        return {"ok": False, "error": f"status must be one of {sorted(STATUSES)}"}
    t = state.now()
    row = dict(conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone())
    sets = dict(fields)
    if "spec" in sets and sets["spec"]:
        sets["spec"] = parse_spec(sets["spec"])
    new_status = sets.get("status")
    if new_status in {"starting", "running"} and row["started_at"] is None:
        sets["started_at"] = t
    if new_status == "holding" and row["hold_since"] is None:
        sets["hold_since"] = t
    if new_status in {"finished", "failed", "released", "cancelled"} and row["ended_at"] is None:
        sets["ended_at"] = t
    if "progress_step" in sets:
        sets["last_step"] = int(sets.pop("progress_step"))
        sets["last_progress_at"] = t
    if "expected_hours" in sets:
        hours = float(sets.pop("expected_hours"))
        start = sets.get("started_at") or row["started_at"] or t
        sets["expected_end"] = start + hours * 3600
    sets["updated_at"] = t
    cols = ", ".join(f"{k}=?" for k in sets)
    conn.execute(f"UPDATE runs SET {cols} WHERE run_id=?", (*sets.values(), run_id))
    state.add_event(conn, run_id, "update", json.dumps({k: v for k, v in fields.items() if k != "notes"}, default=str))
    conn.commit()
    return {"ok": True, "run": get(run_id, conn=conn)["run"]}


def get(run_id: str, conn=None) -> dict:
    conn = conn or state.connect()
    row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        return {"ok": False, "error": f"unknown run_id {run_id}"}
    events = [dict(e) for e in conn.execute(
        "SELECT at, kind, detail FROM run_events WHERE run_id=? ORDER BY at DESC LIMIT 20", (run_id,)).fetchall()]
    for e in events:
        e["at_utc"] = state.iso(e.pop("at"))
    return {"ok": True, "run": state.row_dict(row), "events": events}


def list_runs(active_only: bool = False, project: str = "", limit: int = 50, conn=None) -> dict:
    conn = conn or state.connect()
    q = "SELECT * FROM runs"
    args: list = []
    cond = []
    if active_only:
        cond.append(f"status IN ({','.join('?' * len(state.ACTIVE_STATUSES))})")
        args += list(state.ACTIVE_STATUSES)
    if project:
        cond.append("project=?")
        args.append(project)
    if cond:
        q += " WHERE " + " AND ".join(cond)
    q += " ORDER BY created_at DESC LIMIT ?"
    args.append(int(limit))
    return {"ok": True, "runs": [state.row_dict(r) for r in conn.execute(q, args).fetchall()]}


# ---------------------------------------------------------------------------
# Reconcile
# ---------------------------------------------------------------------------


def _live_runtimes(live: dict | list) -> list[dict]:
    """Runtimes from the colab MCP list_runtimes output, without connection tokens."""
    items = live.get("runtimes", []) if isinstance(live, dict) else list(live or [])
    out = []
    for rt in items:
        spec = rt.get("runtimeSpec") or {}
        out.append({
            "name": rt.get("name", ""),
            "spec": parse_spec(f"{spec.get('variant', '')}:{spec.get('accelerator', '')}:{spec.get('shape', '')}") if spec else "",
            "version": rt.get("version", ""),
        })
    return out


def _overdue(run, t: float) -> bool:
    start, end = run["started_at"], run["expected_end"]
    if not start or not end:
        return False
    return t > start + (end - start) * OVERDUE_FACTOR


def _rate(conn, spec: str) -> float | None:
    r = conn.execute("SELECT cu_per_hour FROM rates WHERE spec=?", (spec,)).fetchone()
    return r["cu_per_hour"] if r else None


def reconcile(live: dict | list, conn=None, stall_minutes: float = STALL_MINUTES) -> dict:
    """
    Compare the runtimes alive on the Colab account with the registry.

    Flags: ORPHAN (runtime alive, no active run), VANISHED (active run, runtime gone),
    OVERDUE, STALLED (no progress for stall_minutes), HOLDING (kept after crash/stall,
    still burning units). Returns the warning text to put at the top of answers.
    """
    conn = conn or state.connect()
    t = state.now()
    runtimes = _live_runtimes(live)
    alive = {r["name"]: r for r in runtimes}
    active = [dict(r) for r in conn.execute(
        f"SELECT * FROM runs WHERE platform='colab' AND status IN ({','.join('?' * len(state.ACTIVE_STATUSES))})",
        state.ACTIVE_STATUSES).fetchall()]
    by_runtime = {r["runtime"]: r for r in active if r["runtime"]}
    flags = []

    for name, rt in alive.items():
        if name not in by_runtime:
            rate = _rate(conn, rt["spec"])
            flags.append({"flag": "ORPHAN", "runtime": name, "spec": rt["spec"],
                          "detail": f"alive with no active run; burns {rate if rate is not None else '?'} units/h"})
    for run in active:
        rid = run["run_id"]
        if run["runtime"] and run["runtime"] not in alive:
            flags.append({"flag": "VANISHED", "run_id": rid, "runtime": run["runtime"],
                          "detail": "runtime is gone but the run is still active: check Drive for its final state, then run_update"})
            continue
        if run["status"] == "holding":
            since = run["hold_since"] or t
            rate = _rate(conn, run["spec"])
            burn = f"{rate * (t - since) / 3600:.1f} units so far" if rate is not None else "rate unknown"
            held_min = (t - since) / 60
            if held_min > HOLD_LIMIT_MINUTES:
                flags.append({"flag": "HOLD_EXPIRED", "run_id": rid, "runtime": run["runtime"],
                              "detail": f"held {held_min:.0f} min > {HOLD_LIMIT_MINUTES} min limit ({burn}): "
                                        "confirm logs/checkpoints are on Drive, then delete the runtime"})
            else:
                flags.append({"flag": "HOLDING", "run_id": rid, "runtime": run["runtime"],
                              "detail": f"kept after crash/stall for {held_min:.0f} of {HOLD_LIMIT_MINUTES} min ({burn}); "
                                        "user may debug or release"})
        if _overdue(run, t):
            flags.append({"flag": "OVERDUE", "run_id": rid, "runtime": run["runtime"],
                          "detail": f"expected end {state.iso(run['expected_end'])}"})
        last = run["last_progress_at"] or run["started_at"]
        if run["status"] == "running" and last and t - last > stall_minutes * 60:
            flags.append({"flag": "STALLED", "run_id": rid, "runtime": run["runtime"],
                          "detail": f"no progress for {(t - last) / 60:.0f} min (last step {run['last_step']})"})

    banner = ""
    if flags:
        banner = "⚠ Colab: " + "; ".join(
            f"{f['flag']} {f.get('run_id') or f.get('runtime')} ({f['detail']})" for f in flags
        )
    return {"ok": True, "checked_at_utc": state.iso(t), "runtimes_alive": runtimes,
            "active_runs": [r["run_id"] for r in active], "flags": flags, "banner": banner}


def alerts(conn=None) -> str:
    """Registry-only warning line (no network): runs holding, overdue or without recent progress."""
    conn = conn or state.connect()
    t = state.now()
    out = []
    for run in conn.execute(
        f"SELECT * FROM runs WHERE status IN ({','.join('?' * len(state.ACTIVE_STATUSES))})", state.ACTIVE_STATUSES
    ).fetchall():
        if run["status"] == "holding":
            out.append(f"{run['run_id']} HOLDING since {state.iso(run['hold_since'])}")
        elif _overdue(run, t):
            out.append(f"{run['run_id']} OVERDUE")
        else:
            last = run["last_progress_at"] or run["started_at"]
            if run["status"] == "running" and last and t - last > STALL_MINUTES * 60:
                out.append(f"{run['run_id']} no progress for {(t - last) / 60:.0f} min")
    return ("⚠ expro runs: " + "; ".join(out)) if out else ""
