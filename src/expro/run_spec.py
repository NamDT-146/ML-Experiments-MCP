"""Run spec `run-spec/1`: the file a teammate commits to ask for a run (projects/<p>/runs/<name>.yaml).

The chat message only points to it (repo commit + path); the runner reads it from git at that commit,
so what runs is reviewable and versioned, and no chat text is ever executed.
The same validator runs on the member's side (run_request_validate), on the runner's side
(run_queue) and in the team repo's CI (tools/validate_run_spec.py).
"""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import yaml

SCHEMA = "run-spec/1"
PURPOSES = ("smoke", "bench", "train", "eval", "setup")
TIERS = ("T0", "T1", "T2", "T3")
ACCEL = ("cpu", "gpu")
SOURCES = ("measured", "upstream", "estimate")
SMOKE = ("passed", "runner")
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{1,48}$")
SECRETISH = re.compile(r"(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_\w{20,}|sk-[A-Za-z0-9]{20,}"
                       r"|[A-Za-z0-9_-]{24}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,}|wandb_v1_\w+|[0-9a-f]{40}\b(?=.*key))",
                       re.I)

EXAMPLE = """\
schema: run-spec/1
project: manip3d                  # folder under projects/
name: t0-smoke                    # unique within the project
purpose: smoke                    # smoke | bench | train | eval | setup
tier: T0                          # T0 smoke to T3 main experiments (docs/team/04_run_contract.md)
env: openpi                       # envs/<env>/ — which environment image; `none` = plain system Python (stdlib-only code)
entry: projects/manip3d/scripts/train.sh   # what the runner executes (inside the repo)
args: ["--steps", "50"]
data:                             # must already be on Drive (a CPU job prepares it)
  - drive: vla/data/manip3d/t0/v1
resources:
  accelerator: cpu                # cpu | gpu
  gpu_mem_gb: 0                   # peak device memory
  ram_gb: 8                       # peak host RAM
  hours: 0.2                      # expected wall time
  source: measured                # measured | upstream | estimate
smoke:
  status: passed                  # passed (you ran it) | runner (ask the runner to smoke-test)
  commit: "abc1234"               # commit where it passed (quoted)
  command: bash projects/manip3d/scripts/smoke.sh
resume: true                      # can continue from $RUN_DIR/ckpt
wandb: {project: Robo-MME}
outputs: [metrics.json]           # written to $OUT_DIR, returned to you
"""


def load(text: str) -> dict:
    try:
        spec = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"not valid YAML: {exc}") from None
    if not isinstance(spec, dict):
        raise ValueError("a run spec is a YAML mapping")
    return spec


def validate(spec: dict, *, path: str = "", repo_root: Path | None = None, raw: str = "") -> dict:
    """Return {ok, errors, warnings, summary}. `path` is the spec's repo-relative path."""
    err: list[str] = []
    warn: list[str] = []

    def need(key, kind, choices=None):
        v = spec.get(key)
        if v is None:
            err.append(f"missing `{key}`")
        elif not isinstance(v, kind):
            err.append(f"`{key}` must be {kind.__name__ if isinstance(kind, type) else 'one of ' + str(kind)}")
        elif choices and v not in choices:
            err.append(f"`{key}` must be one of {', '.join(choices)} (got {v!r})")
        return v

    if spec.get("schema") != SCHEMA:
        err.append(f"`schema` must be {SCHEMA}")
    project = need("project", str)
    name = need("name", str)
    for k, v in (("project", project), ("name", name)):
        if isinstance(v, str) and not NAME.match(v):
            err.append(f"`{k}` must be lower-case letters, digits, - or _ (2–49 chars)")
    need("purpose", str, PURPOSES)
    tier = need("tier", str, TIERS)
    env = need("env", str)
    entry = need("entry", str)
    if isinstance(entry, str):
        p = PurePosixPath(entry)
        if p.is_absolute() or ".." in p.parts:
            err.append("`entry` must be a path inside the repo")
        elif isinstance(project, str) and not (entry.startswith(f"projects/{project}/") or entry.startswith("scripts/colab/")):
            err.append(f"`entry` must be under projects/{project}/ (or a shared scripts/colab/ script)")
        elif repo_root and not (repo_root / entry).is_file():
            err.append(f"`entry` {entry} does not exist at this commit")
    if isinstance(env, str) and env != "none" and repo_root and not (repo_root / "envs" / env).is_dir():
        err.append(f"`env` {env}: no envs/{env}/ folder")
    args = spec.get("args", [])
    if not isinstance(args, (list, dict)):
        err.append("`args` must be a list or a mapping")

    res = spec.get("resources")
    if not isinstance(res, dict):
        err.append("missing `resources` (accelerator, gpu_mem_gb, ram_gb, hours, source)")
        res = {}
    else:
        if res.get("accelerator") not in ACCEL:
            err.append("`resources.accelerator` must be cpu or gpu")
        for k in ("ram_gb", "hours"):
            if not isinstance(res.get(k), (int, float)) or res[k] <= 0:
                err.append(f"`resources.{k}` must be a positive number")
        if res.get("accelerator") == "gpu" and not isinstance(res.get("gpu_mem_gb"), (int, float)):
            err.append("`resources.gpu_mem_gb` is required for gpu runs")
        if res.get("source") not in SOURCES:
            err.append("`resources.source` must be measured, upstream or estimate")
        if isinstance(res.get("hours"), (int, float)) and res["hours"] > 24:
            err.append("`resources.hours` over 24: split the run (resume) into parts")
        if res.get("source") == "estimate" and res.get("accelerator") == "gpu" and spec.get("purpose") in ("train", "eval"):
            warn.append("GPU numbers are only estimated: the runner will ask for a short bench first")

    smoke = spec.get("smoke")
    if not isinstance(smoke, dict) or smoke.get("status") not in SMOKE:
        err.append("`smoke.status` must be passed (with commit + command) or runner")
    else:
        if not smoke.get("command"):
            err.append("`smoke.command` is required (how to smoke-test this on CPU / T0)")
        if smoke["status"] == "passed" and not re.fullmatch(r"[0-9a-f]{7,40}", str(smoke.get("commit") or "")):
            err.append("`smoke.commit` must be the commit (7-40 hex, in quotes) where your smoke test passed")
    if tier in ("T1", "T2", "T3") and isinstance(smoke, dict) and smoke.get("status") == "runner":
        warn.append("tier above T0 without your own smoke test: the runner smoke-tests first (slower)")
    if spec.get("purpose") in ("train",) and spec.get("resume") is not True:
        err.append("`resume: true` is required for train runs (Colab runtimes can stop; see the run contract)")
    outs = spec.get("outputs", [])
    if not isinstance(outs, list) or not all(isinstance(o, str) and not o.startswith("/") and ".." not in o for o in outs):
        err.append("`outputs` must be a list of relative file names")
    data = spec.get("data", [])
    if not isinstance(data, list):
        err.append("`data` must be a list")
    if path and isinstance(project, str) and not path.replace("\\", "/").startswith(f"projects/{project}/runs/"):
        err.append(f"spec file must live in projects/{project}/runs/")
    text = raw or yaml.safe_dump(spec)
    if SECRETISH.search(text):
        err.append("looks like a secret/token in the spec: remove it (secrets never go in the repo)")

    known = {"schema", "project", "name", "purpose", "tier", "env", "entry", "args", "data", "resources",
             "smoke", "resume", "wandb", "outputs", "notes"}
    extra = sorted(set(spec) - known)
    if extra:
        warn.append(f"unknown keys ignored: {', '.join(extra)}")
    summary = {k: spec.get(k) for k in ("project", "name", "purpose", "tier", "env", "entry")}
    summary["resources"] = res
    return {"ok": not err, "errors": err, "warnings": warn, "summary": summary}


def validate_file(path: Path, repo_root: Path | None = None) -> dict:
    raw = path.read_text(encoding="utf-8")
    rel = ""
    if repo_root:
        try:
            rel = path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel = ""
    try:
        spec = load(raw)
    except ValueError as exc:
        return {"ok": False, "errors": [str(exc)], "warnings": [], "summary": {}}
    return validate(spec, path=rel, repo_root=repo_root, raw=raw)
