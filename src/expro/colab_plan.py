"""Colab cost planning: accelerator ledger, balance, and the pre-run estimate/report.

Nothing here talks to Colab (an MCP server cannot call another one). The agent
feeds in what it learned from the colab MCP (specs, measured step times) and
shows the returned report to the user before asking to start a run.
"""
from __future__ import annotations

import json
import uuid

from expro import state

VRAM_MARGIN = 0.9          # plan to use at most 90 % of device memory
PRO_PLUS_MAX_HOURS = 24.0  # Colab Pro+ continuous execution limit
RESUME_PLAN_HOURS = 22.0   # longer than this needs a checkpoint/resume plan


def spec_key(variant: str, accelerator: str, shape: str = "STANDARD") -> str:
    """Normalise a Colab runtime spec to VARIANT:ACCELERATOR:SHAPE (e.g. GPU:A100:STANDARD)."""
    v = (variant or "").upper().replace("VARIANT_", "")
    a = (accelerator or "NONE").upper()
    s = (shape or "STANDARD").upper().replace("SHAPE_", "")
    return f"{v}:{a}:{s}"


def parse_spec(text: str) -> str:
    """Accept 'GPU:A100:STANDARD', 'A100', 'a100 highmem', 'cpu' and return a spec key."""
    t = (text or "").strip().upper().replace(" ", ":").replace("/", ":")
    parts = [p for p in t.split(":") if p]
    if len(parts) == 3:
        return spec_key(*parts)
    shape = "HIGHMEM" if "HIGHMEM" in parts else "STANDARD"
    rest = [p for p in parts if p not in {"HIGHMEM", "STANDARD"}]
    acc = rest[-1] if rest else "NONE"
    if acc in {"CPU", "NONE"}:
        return spec_key("CPU", "NONE", shape)
    variant = "TPU" if acc.startswith("V5E") or acc.startswith("V6E") else "GPU"
    return spec_key(variant, acc, shape)


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


def rates_set(spec: str, cu_per_hour: float | None = None, vram_gb: float | None = None,
              source: str = "measured", conn=None) -> dict:
    conn = conn or state.connect()
    key = parse_spec(spec)
    cur = conn.execute("SELECT * FROM rates WHERE spec=?", (key,)).fetchone()
    today = state.iso(state.now())[:10]
    if cur is None:
        conn.execute(
            "INSERT INTO rates(spec, cu_per_hour, vram_gb, rate_source, vram_source, as_of) VALUES (?,?,?,?,?,?)",
            (key, cu_per_hour, vram_gb, source if cu_per_hour is not None else "",
             source if vram_gb is not None else "", today),
        )
    else:
        if cu_per_hour is not None:
            conn.execute("UPDATE rates SET cu_per_hour=?, rate_source=?, as_of=? WHERE spec=?",
                         (cu_per_hour, source, today, key))
        if vram_gb is not None:
            conn.execute("UPDATE rates SET vram_gb=?, vram_source=? WHERE spec=?", (vram_gb, source, key))
    conn.commit()
    return {"ok": True, "spec": key, "rate": dict(conn.execute("SELECT * FROM rates WHERE spec=?", (key,)).fetchone())}


def balance_set(units: float, source: str = "owner", conn=None) -> dict:
    conn = conn or state.connect()
    conn.execute("INSERT INTO balance(units, source, at) VALUES (?,?,?)", (float(units), source, state.now()))
    conn.commit()
    return {"ok": True, **balance_get(conn)}


def balance_get(conn=None) -> dict:
    """Last reported balance minus the estimated burn of runs active since then."""
    conn = conn or state.connect()
    row = conn.execute("SELECT units, source, at FROM balance ORDER BY at DESC LIMIT 1").fetchone()
    if row is None:
        return {"reported_units": None, "estimated_units_now": None,
                "note": "No balance recorded: ask the user for the current compute-unit balance (colab_balance_set)."}
    since = row["at"]
    burned = 0.0
    unknown = []
    for run in conn.execute("SELECT * FROM runs WHERE platform='colab'").fetchall():
        start = max(run["started_at"] or since, since)
        end = run["ended_at"] or state.now()
        if run["started_at"] is None or end <= start:
            continue
        rate = conn.execute("SELECT cu_per_hour FROM rates WHERE spec=?", (run["spec"],)).fetchone()
        if not rate or rate["cu_per_hour"] is None:
            unknown.append(run["run_id"])
            continue
        burned += rate["cu_per_hour"] * (end - start) / 3600
    return {
        "reported_units": row["units"],
        "reported_at_utc": state.iso(since),
        "source": row["source"],
        "estimated_burn_since": round(burned, 2),
        "estimated_units_now": round(row["units"] - burned, 1),
        "runs_with_unknown_rate": unknown,
    }


def ledger_get(conn=None) -> dict:
    conn = conn or state.connect()
    rates = [dict(r) for r in conn.execute("SELECT * FROM rates ORDER BY spec").fetchall()]
    return {"ok": True, "rates": rates, "balance": balance_get(conn), "db": str(state.db_path())}


# ---------------------------------------------------------------------------
# Estimate
# ---------------------------------------------------------------------------


def estimate(workload: dict, candidates: list[str] | None = None, conn=None) -> dict:
    """
    workload keys:
      name, purpose (train|infer|eval|setup), vram_gb (need per device), vram_source
      (measured|upstream|estimate), steps, seconds_per_step {spec or accelerator: seconds}
      (measured values only), fixed_overhead_s (setup, weight load, compile), checkpoints
      (number of saves) and checkpoint_s (seconds per save), end_action.
    candidates: spec keys or accelerator names; default = every spec with known VRAM.
    """
    conn = conn or state.connect()
    rates = {r["spec"]: dict(r) for r in conn.execute("SELECT * FROM rates").fetchall()}
    sps = {parse_spec(k): float(v) for k, v in (workload.get("seconds_per_step") or {}).items()}
    need = float(workload.get("vram_gb") or 0)
    ram_need = float(workload.get("ram_gb") or 0)
    steps = int(workload.get("steps") or 0)
    overhead = float(workload.get("fixed_overhead_s") or 0) + \
        float(workload.get("checkpoints") or 0) * float(workload.get("checkpoint_s") or 0)
    keys = [parse_spec(c) for c in candidates] if candidates else sorted(rates)
    bal = balance_get(conn)
    balance_now = bal.get("estimated_units_now")

    rows = []
    for key in keys:
        r = rates.get(key, {"spec": key, "cu_per_hour": None, "vram_gb": None, "rate_source": "", "vram_source": ""})
        vram = r.get("vram_gb")
        row = {"spec": key, "vram_gb": vram, "vram_source": r.get("vram_source"),
               "ram_gb": r.get("ram_gb"), "ram_source": r.get("ram_source"),
               "cu_per_hour": r.get("cu_per_hour"), "rate_source": r.get("rate_source")}
        ram = r.get("ram_gb")
        if ram_need and ram is not None and ram_need > ram * VRAM_MARGIN:
            row["status"] = "does_not_fit_ram"
        elif need and vram is not None and vram > 0 and need > vram * VRAM_MARGIN:
            row["status"] = "does_not_fit"
        elif need and (vram is None or vram == 0) and key.startswith(("GPU", "TPU")):
            row["status"] = "vram_unknown"
        elif need and key.startswith("CPU"):
            row["status"] = "does_not_fit"
        elif key not in sps:
            row["status"] = "needs_benchmark"
        elif r.get("cu_per_hour") is None:
            row["status"] = "rate_unknown"
            row["hours"] = round((steps * sps[key] + overhead) / 3600, 2)
        else:
            hours = (steps * sps[key] + overhead) / 3600
            units = hours * r["cu_per_hour"]
            row.update(status="ok", hours=round(hours, 2), units=round(units, 1),
                       units_per_1k_steps=round(1000 * sps[key] / 3600 * r["cu_per_hour"], 2))
            if balance_now:
                row["pct_of_balance"] = round(100 * units / balance_now, 1)
            if ram_need and ram is None:
                row["warning"] = f"host RAM of {key} not measured yet; run needs ~{ram_need} GB"
            if hours > RESUME_PLAN_HOURS:
                row["warning"] = f"{hours:.1f} h exceeds {RESUME_PLAN_HOURS:.0f} h: Pro+ stops at {PRO_PLUS_MAX_HOURS:.0f} h, so plan checkpoint + resume."
        rows.append(row)

    ok = [r for r in rows if r["status"] == "ok"]
    best = min(ok, key=lambda r: r["units"]) if ok else None
    est = {
        "estimate_id": "est-" + uuid.uuid4().hex[:8],
        "at_utc": state.iso(state.now()),
        "workload": workload,
        "candidates": rows,
        "cheapest": best["spec"] if best else None,
        "balance": bal,
    }
    est["report_md"] = render_report(est)
    conn.execute("INSERT INTO estimates(estimate_id, at, payload) VALUES (?,?,?)",
                 (est["estimate_id"], state.now(), json.dumps(est)))
    conn.commit()
    return {"ok": True, **est}


def render_report(est: dict) -> str:
    w = est["workload"]
    lines = [
        f"**Pre-run report: {w.get('name', 'run')}** ({w.get('purpose', '?')})",
        f"- Needs ~{w.get('vram_gb', '?')} GB per device (source: {w.get('vram_source', 'not given')}), "
        f"~{w.get('ram_gb', '?')} GB host RAM (source: {w.get('ram_source', 'not given')}); "
        f"{w.get('steps', '?')} steps; fixed overhead {w.get('fixed_overhead_s', 0)} s"
        + (f" + {w.get('checkpoints')} checkpoint saves × {w.get('checkpoint_s')} s" if w.get("checkpoints") else ""),
        "",
        "| Runtime | Device mem | Host RAM | Units/h | Hours | Units | % of balance | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in est["candidates"]:
        lines.append(
            f"| {r['spec']} | {r.get('vram_gb', '?')} GB | {r.get('ram_gb') if r.get('ram_gb') is not None else '?'} GB | {r.get('cu_per_hour') if r.get('cu_per_hour') is not None else '?'} "
            f"| {r.get('hours', '–')} | {r.get('units', '–')} | {r.get('pct_of_balance', '–')} | {r['status']} |"
        )
    bal = est["balance"]
    if bal.get("estimated_units_now") is not None:
        lines.append(f"\nBalance: ~{bal['estimated_units_now']} units (reported {bal['reported_units']} at {bal['reported_at_utc']}, minus estimated burn).")
    else:
        lines.append("\nBalance: unknown, ask the user for the current number.")
    if est.get("cheapest"):
        lines.append(f"Cheapest that fits: **{est['cheapest']}**.")
    warn = [r["warning"] for r in est["candidates"] if r.get("warning")]
    lines += [f"⚠ {x}" for x in warn]
    srcs = {r["rate_source"] for r in est["candidates"] if r.get("status") == "ok" and "third-party" in (r.get("rate_source") or "")}
    if srcs:
        lines.append("Rates marked third-party are not yet measured on this account.")
    lines.append(f"At the end: {w.get('end_action', 'clean finish → sync to Drive → release runtime; crash/stall → sync, flag, keep runtime')}.")
    return "\n".join(lines)
