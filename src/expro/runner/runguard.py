#!/usr/bin/env python3
"""runguard: supervise one training/inference command on a Colab runtime.

Standard library only (runs in the runtime's system Python, before any env exists).
expro pushes this file to the runtime (colab_push_file); the agent starts it detached:

    setsid nohup python3 /content/runguard.py --run-id ID --cmd "..." [options] > /content/runs/ID/runguard.out 2>&1 &

What it does
- Starts --cmd in its own process group; all output goes to <workdir>/train.log.
- Every --poll-s seconds: parses the newest step number from the log (--step-regex),
  reads GPU utilisation/memory (nvidia-smi, if present), writes <workdir>/state.json.
- Every --sync-min minutes and at the end: rclone-copies --ckpt-dir, train.log and
  state.json to --drive-dest (skipped with a note if rclone is not configured).
- Clean finish (exit 0): final sync, status "finished", release the runtime (unless
  --no-release). Crash (exit != 0) or stall (no new step for --stall-min, or GPU idle
  for --gpu-idle-min): final sync, status "failed"/"stalled", keep the runtime for
  --hold-min minutes for debugging, then release it (owner rule, 2026-12-10).
- Release = POST http://$TBE_RUNTIME_ADDR/unassign (what google.colab.runtime.unassign
  does first; needs no browser).
A stop file <workdir>/STOP makes it stop the command, sync, and release.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

VERSION = "1"


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[runguard {utc()}] {msg}", flush=True)


def gpu_stats() -> dict:
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip().splitlines()
        util = [float(x.split(",")[0]) for x in out]
        used = [float(x.split(",")[1]) for x in out]
        total = [float(x.split(",")[2]) for x in out]
        return {"gpu_util_pct": max(util), "gpu_mem_used_mb": sum(used), "gpu_mem_total_mb": sum(total)}
    except Exception as exc:
        return {"gpu_error": type(exc).__name__}


def last_step(log_path: str, pattern: re.Pattern, tail_bytes: int = 65536) -> int | None:
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - tail_bytes))
            text = fh.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return None
    # first non-empty group of each match (the default pattern has two alternatives)
    steps = [int(next(g for g in m.groups() if g)) for m in pattern.finditer(text) if any(m.groups())]
    return steps[-1] if steps else None


def write_json(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)  # atomic


def ensure_rclone() -> bool:
    """Install the rclone binary if missing (a run that cannot sync must not lose its results)."""
    if shutil.which("rclone"):
        return True
    log("rclone missing: installing it")
    r = subprocess.run(
        "cd /tmp && curl -fsSL -o rclone.zip https://downloads.rclone.org/rclone-current-linux-amd64.zip"
        " && unzip -q -o rclone.zip && install -m 755 rclone-*-linux-amd64/rclone /usr/local/bin/rclone",
        shell=True, capture_output=True, text=True, timeout=300,
    )
    if r.returncode != 0:
        log(f"rclone install FAILED: {r.stderr.strip()[-200:]}")
    return bool(shutil.which("rclone"))


def rclone_ready() -> bool:
    conf = os.path.expanduser("~/.config/rclone/rclone.conf")
    return os.path.isfile(conf) and ensure_rclone()


def sync(args, reason: str) -> str:
    if not args.drive_dest:
        return "no --drive-dest"
    if not rclone_ready():
        log(f"sync ({reason}) SKIPPED: rclone or ~/.config/rclone/rclone.conf missing")
        return "FAILED: rclone not configured"
    srcs = [(args.workdir, "")]  # train.log, state.json, runguard.out
    if args.ckpt_dir and os.path.isdir(args.ckpt_dir):
        srcs.append((args.ckpt_dir, "ckpt"))
    results = []
    for src, sub in srcs:
        dest = args.drive_dest.rstrip("/") + ("/" + sub if sub else "")
        cmd = ["rclone", "copy", src, dest, "--transfers", "4", "--drive-chunk-size", "128M",
               # skip checkpoints still being written (orbax/tmp dirs); they sync once renamed
               "--exclude", "*.orbax-checkpoint-tmp*/**", "--exclude", "*.tmp", "--exclude", "*tmp-*/**"]
        if src == args.workdir and args.ckpt_dir and os.path.abspath(args.ckpt_dir).startswith(os.path.abspath(args.workdir)):
            cmd += ["--exclude", os.path.relpath(args.ckpt_dir, args.workdir) + "/**"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.sync_timeout_s)
            results.append(f"{sub or 'workdir'}:{'ok' if r.returncode == 0 else 'rc' + str(r.returncode)}")
            if r.returncode != 0:
                log(f"sync {sub or 'workdir'} failed: {r.stderr.strip()[-300:]}")
        except subprocess.TimeoutExpired:
            results.append(f"{sub or 'workdir'}:timeout")
    log(f"sync ({reason}): {' '.join(results)}")
    return " ".join(results)


def sync_ok(result: str) -> bool:
    """True when every synced part reported ok (e.g. 'workdir:ok ckpt:ok')."""
    parts = result.split()
    return bool(parts) and all(p.endswith(":ok") for p in parts)


def release(dry: bool) -> str:
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if dry:
        return "release skipped (--no-release)"
    if not addr:
        return "release impossible: TBE_RUNTIME_ADDR not set"
    try:
        req = urllib.request.Request(f"http://{addr}/unassign", method="POST", data=b"")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return f"release requested: HTTP {resp.status}"
    except Exception as exc:
        return f"release failed: {type(exc).__name__}: {exc}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Supervise one command on a Colab runtime.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--cmd", required=True, help="shell command to run (e.g. 'cd /content/repo && .venv/bin/python train.py ...')")
    p.add_argument("--workdir", default="", help="default /content/runs/<run-id>")
    p.add_argument("--ckpt-dir", default="", help="checkpoint folder to sync to <drive-dest>/ckpt")
    p.add_argument("--drive-dest", default="", help="rclone destination, e.g. gdrive:vla/runs/<run-id>")
    p.add_argument("--step-regex", default=r"(?:[Ss]tep[\s=:#]+(\d+))|(?:\b(\d+)(?:\.\d+)?it/\d+(?:\.\d+)?it\b)",
                   help="newest match = current step; default handles 'Step 120:' and tqdm '14.0it/300it' (openpi)")
    p.add_argument("--poll-s", type=float, default=30)
    p.add_argument("--sync-min", type=float, default=15)
    p.add_argument("--sync-timeout-s", type=float, default=3600)
    p.add_argument("--stall-min", type=float, default=20)
    p.add_argument("--gpu-idle-min", type=float, default=15)
    p.add_argument("--hold-min", type=float, default=30)
    p.add_argument("--no-release", action="store_true", help="never release the runtime (testing)")
    args = p.parse_args(argv)
    args.workdir = args.workdir or f"/content/runs/{args.run_id}"
    os.makedirs(args.workdir, exist_ok=True)
    state_path = os.path.join(args.workdir, "state.json")
    log_path = os.path.join(args.workdir, "train.log")
    stop_path = os.path.join(args.workdir, "STOP")
    pattern = re.compile(args.step_regex)

    state = {"run_id": args.run_id, "runguard": VERSION, "status": "running", "cmd": args.cmd,
             "started_utc": utc(), "pid": None, "last_step": None, "last_progress_utc": utc(),
             "peak_gpu_mem_mb": 0, "exit_code": None, "notes": []}
    with open(log_path, "ab") as logf:
        proc = subprocess.Popen(["bash", "-lc", args.cmd], stdout=logf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    state["pid"] = proc.pid
    log(f"started pid {proc.pid}: {args.cmd}")
    write_json(state_path, state)

    t_start = time.time()
    last_progress = t_start
    gpu_busy_at = t_start
    last_sync = t_start
    prev_step = None
    outcome = None

    while True:
        rc = proc.poll()
        step = last_step(log_path, pattern)
        now = time.time()
        if step is not None and step != prev_step:
            prev_step, last_progress = step, now
        g = gpu_stats()
        if g.get("gpu_util_pct", 0) >= 5:
            gpu_busy_at = now
        state.update(last_step=prev_step, last_progress_utc=datetime.fromtimestamp(last_progress, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     heartbeat_utc=utc(), elapsed_min=round((now - t_start) / 60, 1), **g)
        state["peak_gpu_mem_mb"] = max(state["peak_gpu_mem_mb"], g.get("gpu_mem_used_mb", 0))
        write_json(state_path, state)

        if rc is not None:
            state["exit_code"] = rc
            outcome = "finished" if rc == 0 else "failed"
            break
        if os.path.exists(stop_path):
            outcome = "stopped"
            break
        if now - last_progress > args.stall_min * 60:
            outcome = "stalled"
            state["notes"].append(f"no new step for {args.stall_min} min")
            break
        # GPU idleness only counts once training has started (loading/compiling is often GPU-idle).
        if prev_step is not None and "gpu_util_pct" in g and now - gpu_busy_at > args.gpu_idle_min * 60:
            outcome = "stalled"
            state["notes"].append(f"GPU idle for {args.gpu_idle_min} min")
            break
        if now - last_sync > args.sync_min * 60:
            state["last_sync"] = sync(args, "periodic")
            last_sync = now
        time.sleep(args.poll_s)

    log(f"outcome: {outcome} (exit code {state['exit_code']})")
    if outcome == "stopped":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    state.update(status=outcome, ended_utc=utc())
    write_json(state_path, state)
    state["last_sync"] = sync(args, "final")
    write_json(state_path, state)

    if outcome in ("failed", "stalled"):
        state.update(status="holding", hold_until_utc=datetime.fromtimestamp(time.time() + args.hold_min * 60, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        write_json(state_path, state)
        sync(args, "hold start")
        log(f"holding runtime {args.hold_min} min for debugging (touch {stop_path} to release now)")
        deadline = time.time() + args.hold_min * 60
        while time.time() < deadline and not os.path.exists(stop_path):
            time.sleep(min(30, args.poll_s))
        state["notes"].append("hold ended")
        if outcome == "stalled":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    state.update(status=f"{outcome}-released" if not args.no_release else outcome, released_utc=utc())
    write_json(state_path, state)
    final = sync(args, "before release")
    if args.drive_dest and not sync_ok(final):
        log(f"NOT releasing: results did not reach Drive ({final}); hold {args.hold_min} min for rescue")
        state.update(status="holding-unsynced", notes=state["notes"] + [f"final sync failed: {final}"])
        write_json(state_path, state)
        deadline = time.time() + args.hold_min * 60
        while time.time() < deadline and not os.path.exists(stop_path):
            time.sleep(min(30, args.poll_s))
            final = sync(args, "retry")
            if sync_ok(final):
                break
    msg = release(args.no_release)
    log(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
