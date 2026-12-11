from __future__ import annotations

import json

import pytest

from expro import colab_plan, runs, state


@pytest.fixture()
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("EXPRO_HOME", str(tmp_path / "home"))
    c = state.connect()
    yield c
    c.close()


def test_parse_spec_variants():
    assert colab_plan.parse_spec("A100") == "GPU:A100:STANDARD"
    assert colab_plan.parse_spec("a100 highmem") == "GPU:A100:HIGHMEM"
    assert colab_plan.parse_spec("cpu") == "CPU:NONE:STANDARD"
    assert colab_plan.parse_spec("V5E1") == "TPU:V5E1:STANDARD"
    assert colab_plan.parse_spec("VARIANT_GPU:L4:SHAPE_STANDARD") == "GPU:L4:STANDARD"


def test_seeded_rates_have_sources(conn):
    rows = {r["spec"]: dict(r) for r in conn.execute("SELECT * FROM rates")}
    assert rows["GPU:T4:STANDARD"]["cu_per_hour"] > 0
    assert "third-party" in rows["GPU:T4:STANDARD"]["rate_source"]
    assert rows["GPU:H100:STANDARD"]["cu_per_hour"] is None  # unknown is kept unknown


def test_estimate_fit_cost_and_cheapest(conn):
    colab_plan.balance_set(1000, conn=conn)
    est = colab_plan.estimate(
        {"name": "lora", "purpose": "train", "vram_gb": 22.5, "vram_source": "upstream", "steps": 3000,
         "seconds_per_step": {"A100": 0.5, "L4": 1.5}, "fixed_overhead_s": 300},
        ["T4", "L4", "A100", "H100"], conn=conn,
    )
    by = {r["spec"]: r for r in est["candidates"]}
    assert by["GPU:T4:STANDARD"]["status"] == "does_not_fit"     # 15 GB < 22.5 / 0.9
    assert by["GPU:L4:STANDARD"]["status"] == "does_not_fit"     # 22.5 GB device, 90 % margin
    assert by["GPU:A100:STANDARD"]["status"] == "ok"
    assert by["GPU:H100:STANDARD"]["status"] == "needs_benchmark"
    a = by["GPU:A100:STANDARD"]
    assert a["hours"] == pytest.approx((3000 * 0.5 + 300) / 3600, abs=0.01)
    assert a["units"] == pytest.approx(a["hours"] * 5.4, abs=0.1)
    assert a["pct_of_balance"] == pytest.approx(100 * a["units"] / 1000, abs=0.1)
    assert est["cheapest"] == "GPU:A100:STANDARD"
    assert "Pre-run report" in est["report_md"] and "does_not_fit" in est["report_md"]


def test_estimate_flags_long_runs(conn):
    est = colab_plan.estimate({"name": "long", "vram_gb": 5, "steps": 100000, "seconds_per_step": {"T4": 1.0}}, ["T4"], conn=conn)
    assert "resume" in est["candidates"][0]["warning"]


def test_measured_rate_overrides_seed(conn):
    colab_plan.rates_set("A100", cu_per_hour=6.1, source="measured 2026-12-11", conn=conn)
    row = conn.execute("SELECT * FROM rates WHERE spec='GPU:A100:STANDARD'").fetchone()
    assert row["cu_per_hour"] == 6.1 and row["rate_source"].startswith("measured")
    assert row["vram_gb"] == 40.0  # untouched


def test_register_refuses_rule_breaks(conn):
    r = runs.register(run_id="x1-setup", purpose="setup", spec="A100", conn=conn)
    assert not r["ok"] and any("CPU runtime" in p for p in r["problems"])
    r = runs.register(run_id="x2-train", purpose="train", spec="A100", git_commit="main", conn=conn)
    assert any("commit hash or a tag" in p for p in r["problems"])
    assert any("estimate_id" in p for p in r["problems"])
    ok = runs.register(run_id="x3-setup", purpose="setup", spec="cpu", conn=conn)
    assert ok["ok"] and ok["run"]["spec"] == "CPU:NONE:STANDARD"


def _live(*names, acc="A100"):
    return {"runtimes": [{"name": n, "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": acc, "shape": "SHAPE_STANDARD"},
                          "connectionInfo": {"token": "SECRET", "url": "https://x"}} for n in names]}


def test_reconcile_orphan_and_token_dropped(conn):
    out = runs.reconcile(_live("runtimes/abc"), conn=conn)
    assert [f["flag"] for f in out["flags"]] == ["ORPHAN"]
    assert "SECRET" not in json.dumps(out)
    assert out["banner"].startswith("⚠ Colab: ORPHAN")


def test_reconcile_running_vanished_stalled_holding(conn, monkeypatch):
    runs.register(run_id="r-train-1", purpose="train", spec="A100", git_commit="e5e6147", estimate_id="est-1",
                  runtime="runtimes/aaa", status="running", expected_hours=1, conn=conn)
    runs.register(run_id="r-train-2", purpose="train", spec="A100", git_commit="e5e6147", estimate_id="est-2",
                  runtime="runtimes/bbb", status="running", conn=conn)
    runs.update("r-train-2", {"status": "holding"}, conn=conn)
    t0 = state.now()
    out = runs.reconcile(_live("runtimes/bbb"), conn=conn)
    flags = {(f["flag"], f.get("run_id")) for f in out["flags"]}
    assert ("VANISHED", "r-train-1") in flags
    assert ("HOLDING", "r-train-2") in flags
    # 30 min later with no progress on a run whose runtime is alive → STALLED
    monkeypatch.setattr(state, "now", lambda: t0 + 1800)
    runs.update("r-train-2", {"status": "running"}, conn=conn)
    out = runs.reconcile(_live("runtimes/bbb"), conn=conn, stall_minutes=20)
    assert ("STALLED", "r-train-2") in {(f["flag"], f.get("run_id")) for f in out["flags"]}
    runs.update("r-train-2", {"progress_step": 500}, conn=conn)
    out = runs.reconcile(_live("runtimes/bbb"), conn=conn, stall_minutes=20)
    assert ("STALLED", "r-train-2") not in {(f["flag"], f.get("run_id")) for f in out["flags"]}


def test_hold_expires_after_limit(conn, monkeypatch):
    runs.register(run_id="hold-1", purpose="train", spec="A100", git_commit="abc1234", estimate_id="e",
                  runtime="runtimes/h", status="running", conn=conn)
    t0 = state.now()
    runs.update("hold-1", {"status": "holding"}, conn=conn)
    flags = runs.reconcile(_live("runtimes/h"), conn=conn)["flags"]
    assert [f["flag"] for f in flags] == ["HOLDING"]
    monkeypatch.setattr(state, "now", lambda: t0 + (runs.HOLD_LIMIT_MINUTES + 1) * 60)
    flags = runs.reconcile(_live("runtimes/h"), conn=conn)["flags"]
    assert [f["flag"] for f in flags] == ["HOLD_EXPIRED"]


def test_balance_burn_estimate(conn, monkeypatch):
    t0 = state.now()
    colab_plan.balance_set(1000, conn=conn)
    runs.register(run_id="b-train", purpose="train", spec="A100", git_commit="abc1234", estimate_id="e",
                  runtime="runtimes/z", status="running", conn=conn)
    monkeypatch.setattr(state, "now", lambda: t0 + 2 * 3600)
    bal = colab_plan.balance_get(conn)
    assert bal["estimated_burn_since"] == pytest.approx(10.8, abs=0.2)  # 2 h × 5.4
    assert bal["estimated_units_now"] == pytest.approx(989.2, abs=0.3)


def test_alerts_cli_hook_output(conn, capsys):
    from expro.cli import main

    runs.register(run_id="h-train", purpose="train", spec="cpu", runtime="runtimes/q", status="running", conn=conn)
    runs.update("h-train", {"status": "holding"}, conn=conn)
    assert main(["alerts", "--hook"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "HOLDING" in payload["hookSpecificOutput"]["additionalContext"]


def test_estimate_checks_host_ram(conn):
    est = colab_plan.estimate({"name": "ram", "vram_gb": 3, "ram_gb": 10, "steps": 100,
                               "seconds_per_step": {"T4": 1.0, "T4 HIGHMEM": 1.0}}, ["T4", "T4 HIGHMEM"], conn=conn)
    by = {r["spec"]: r for r in est["candidates"]}
    assert by["GPU:T4:STANDARD"]["status"] == "does_not_fit_ram"      # 10 GB > 9.2 GB limit
    assert by["GPU:T4:HIGHMEM"]["status"] == "ok"
    assert "not measured" in by["GPU:T4:HIGHMEM"]["warning"]
    assert "Host RAM" in est["report_md"]


def test_old_db_gets_ram_columns(tmp_path, monkeypatch):
    import sqlite3
    monkeypatch.setenv("EXPRO_HOME", str(tmp_path / "old"))
    (tmp_path / "old").mkdir()
    db = sqlite3.connect(str(tmp_path / "old" / "state.db"))
    db.execute("CREATE TABLE rates (spec TEXT PRIMARY KEY, cu_per_hour REAL, vram_gb REAL, rate_source TEXT NOT NULL DEFAULT '', vram_source TEXT NOT NULL DEFAULT '', as_of TEXT NOT NULL DEFAULT '')")
    db.execute("INSERT INTO rates(spec, cu_per_hour, vram_gb) VALUES ('GPU:T4:STANDARD', 1.2, 15.0)")
    db.commit(); db.close()
    c = state.connect()
    row = c.execute("SELECT ram_gb FROM rates WHERE spec='GPU:T4:STANDARD'").fetchone()
    assert row["ram_gb"] == 9.2
