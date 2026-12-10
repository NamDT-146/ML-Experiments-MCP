"""Kaggle datasets and script kernels through the official `kaggle` client (>= 2.2.5).

What changed against the old (aiaun) version, and why:
- Logs: the saved log blob only exists after a session ends, so the old
  output download showed nothing while a kernel ran. Logs now come from
  Kaggle's log stream endpoint (KaggleApi.kernels_logs_stream), which serves
  live events while running and the saved log afterwards, in one shape.
- Push: the push response is used (error, ref, version number) instead of
  guessing the slug from recent kernels; draft is a real Kaggle draft (no_run).
- Accelerators: machine_shape first; enable_gpu/enable_tpu are deprecated.
- Auth: the client calls exit(1) when every sign-in method fails; that is
  caught and reported instead of killing the MCP server.
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
from pathlib import Path

from expro.config import ConfigError, Settings, redact
from expro.fsutil import (
    dir_size_bytes,
    git_head,
    machine_shape_warnings,
    resolve_machine_shape,
    write_dataset_metadata,
    write_kernel_metadata,
    write_manifest,
)

# KernelWorkerStatus values that will not change any more.
TERMINAL_STATUSES = frozenset({"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"})

_API_CACHE: dict[tuple[str, str], object] = {}


def _full_slug(settings: Settings, slug: str) -> str:
    slug = (slug or "").strip().strip("/")
    return slug if "/" in slug else f"{settings.kaggle_owner}/{slug}"


def build_api(settings: Settings):
    """Authenticated KaggleApi for this token (cached per token)."""
    settings.require_kaggle()
    username = settings.kaggle_username or settings.kaggle_owner
    key = (settings.kaggle_token, username)
    if key in _API_CACHE:
        return _API_CACHE[key]
    # The client reads the token from the environment during authenticate().
    os.environ["KAGGLE_API_TOKEN"] = settings.kaggle_token
    os.environ["KAGGLE_USERNAME"] = username
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit:
        raise ConfigError(
            "Kaggle sign-in failed: KAGGLE_API_TOKEN is missing, invalid or expired. "
            "Create a new token at https://www.kaggle.com/settings (API section)."
        ) from None
    except Exception as exc:  # network errors during token check
        raise ConfigError("Kaggle sign-in failed: " + redact(str(exc))) from None
    _API_CACHE[key] = api
    return api


def token_username(api) -> str:
    """Kaggle user the token belongs to (set by authenticate)."""
    try:
        return str(api.config_values.get("username") or "")
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def dataset_exists(settings: Settings, dataset_slug: str) -> dict:
    """exists: True / False / None (None = Kaggle refused to say, e.g. 403 on someone else's private dataset)."""
    dataset_slug = _full_slug(settings, dataset_slug)
    owner, slug = dataset_slug.split("/", 1)
    api = build_api(settings)
    try:
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetStatusRequest

        req = ApiGetDatasetStatusRequest()
        req.owner_slug = owner
        req.dataset_slug = slug
        with api.build_kaggle_client() as client:
            resp = client.datasets.dataset_api_client.get_dataset_status(req)
        status = getattr(resp, "status", None)
        status_name = getattr(status, "name", None) or (str(status) if status else None)
        return {
            "ok": True,
            "exists": bool(status),
            "dataset_slug": dataset_slug,
            "status": status_name,
            "ready": status_name in {"READY", "DatasetStatus.READY"} if status_name else False,
        }
    except Exception as exc:
        msg = redact(str(exc))
        low = msg.lower()
        if "404" in low or "not found" in low:
            return {"ok": True, "exists": False, "dataset_slug": dataset_slug, "status": None}
        if "403" in low or "forbidden" in low or "denied" in low:
            return {
                "ok": True,
                "exists": None,
                "dataset_slug": dataset_slug,
                "status": None,
                "note": "Kaggle refused to say (403): private dataset of another account, or wrong owner.",
            }
        return {"ok": False, "exists": None, "dataset_slug": dataset_slug, "error": msg}


def dataset_push(
    settings: Settings,
    local_path: str,
    dataset_slug: str,
    title: str,
    *,
    force: bool = False,
    version_message: str = "expro upload",
    required_paths: list[str] | None = None,
) -> dict:
    """Create or version a Kaggle dataset from a local folder; stamps expro_manifest.json first."""
    settings.require_kaggle()
    folder = Path(local_path).expanduser().resolve()
    if not folder.is_dir():
        return {"ok": False, "error": f"not a directory: {folder}"}
    dataset_slug = _full_slug(settings, dataset_slug)
    write_dataset_metadata(folder, owner_slug=dataset_slug, title=title)
    manifest = write_manifest(
        folder, required_paths=required_paths, git_sha=git_head(folder), source_dir=str(folder)
    )
    size = dir_size_bytes(folder)
    check = dataset_exists(settings, dataset_slug)
    api = build_api(settings)
    try:
        if check.get("exists"):
            api.dataset_create_version(str(folder), version_message, quiet=False, dir_mode="zip")
            action = "version"
        else:
            try:
                api.dataset_create_new(str(folder), quiet=False, dir_mode="zip")
                action = "create"
            except Exception:
                api.dataset_create_version(str(folder), version_message, quiet=False, dir_mode="zip")
                action = "version"
        return {
            "ok": True,
            "action": action,
            "dataset_slug": dataset_slug,
            "bytes": size,
            "manifest": json.loads(manifest.read_text(encoding="utf-8")),
            "url": f"https://www.kaggle.com/datasets/{dataset_slug}",
            "note": "A new version takes a minute or two to be usable: wait for kaggle_dataset_check ready=true before attaching it.",
            "tracking": settings.tracking_links(dataset_slug=dataset_slug),
        }
    except Exception as exc:
        return {"ok": False, "error": redact(str(exc)), "dataset_slug": dataset_slug}


# ---------------------------------------------------------------------------
# Kernels: push / status / quota
# ---------------------------------------------------------------------------


def slug_from_ref(ref: str, url: str = "", fallback: str = "") -> str:
    """owner/slug from a push response: ref comes as a URL path ("/code/owner/slug"), url as a full URL."""
    for raw in (ref, url):
        text = (raw or "").strip()
        if not text:
            continue
        if "/code/" in text:
            text = text.split("/code/", 1)[1]
        text = text.strip("/")
        if text.startswith("code/"):
            text = text[len("code/"):]
        parts = [p for p in text.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
    return fallback


def _title_slug(title: str) -> str:
    try:
        from slugify import slugify

        return slugify(title)
    except Exception:
        return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def kernel_push(
    settings: Settings,
    *,
    kernel_slug: str,
    script_content: str,
    dataset_slugs: list[str],
    title: str,
    enable_gpu: bool = False,
    machine_shape: str = "",
    run_mode: str = "auto",
    timeout_s: int = 0,
    work_dir: Path | None = None,
) -> dict:
    """
    Push a Kaggle script kernel.

    run_mode: 'auto' = save and run; 'draft' = save on Kaggle without running
    (Quick Save), for attaching User Secrets in the UI; 'local' = only write the
    files under .kaggle_work (nothing sent to Kaggle).
    timeout_s: optional session time limit in seconds (Kaggle stops the run).
    """
    if run_mode not in {"auto", "draft", "local"}:
        return {"ok": False, "error": "run_mode must be auto, draft or local"}
    settings.require_kaggle()
    kernel_slug = _full_slug(settings, kernel_slug)
    shape = resolve_machine_shape(machine_shape, enable_gpu)
    warnings = machine_shape_warnings(shape)
    slug_part = kernel_slug.split("/", 1)[1]
    if _title_slug(title) != slug_part.lower():
        warnings.append(
            f"title '{title}' does not turn into the slug '{slug_part}'; Kaggle derives the slug "
            "from the title, so use the kernel_slug returned here, not the requested one"
        )
    work = work_dir or (settings.root / ".kaggle_work" / kernel_slug.replace("/", "_"))
    work.mkdir(parents=True, exist_ok=True)
    (work / "script.py").write_text(script_content, encoding="utf-8")
    write_kernel_metadata(
        work,
        owner_slug=kernel_slug,
        title=title,
        dataset_sources=dataset_slugs,
        enable_gpu=enable_gpu,
        enable_internet=True,
        machine_shape=shape,
    )
    base = {
        "kernel_slug": kernel_slug,
        "machine_shape": shape or "CPU",
        "work_dir": str(work),
        "warnings": warnings,
    }
    if run_mode == "local":
        return {
            "ok": True,
            "run_mode": "local",
            **base,
            "note": "Files written locally only; nothing was sent to Kaggle (local draft).",
        }

    api = build_api(settings)
    try:
        resp = api.kernels_push(
            str(work),
            timeout=str(int(timeout_s)) if timeout_s else None,
            acc=shape or None,
            no_run=(run_mode == "draft"),
        )
    except Exception as exc:
        return {"ok": False, "error": redact(str(exc)), **base}

    error = getattr(resp, "error", None)
    if error:
        hint = ""
        if "session" in str(error).lower() and "maximum" in str(error).lower():
            hint = " At most 2 GPU batch sessions run per account: wait for one to finish."
        return {"ok": False, "error": redact(str(error)) + hint, **base}

    url = getattr(resp, "url", "") or ""
    real_slug = slug_from_ref(getattr(resp, "ref", "") or "", url, fallback=kernel_slug)
    invalid = {
        name: list(getattr(resp, name, []) or [])
        for name in (
            "invalid_dataset_sources",
            "invalid_kernel_sources",
            "invalid_competition_sources",
            "invalid_model_sources",
        )
    }
    invalid = {k: v for k, v in invalid.items() if v}
    if invalid:
        warnings.append(f"Kaggle dropped sources it could not attach: {invalid}")
    out = {
        "ok": True,
        "run_mode": run_mode,
        **base,
        "kernel_slug": real_slug,
        "requested_slug": kernel_slug,
        "version_number": getattr(resp, "version_number", None),
        "url": url or f"https://www.kaggle.com/code/{real_slug}",
        "tracking": settings.tracking_links(kernel_slug=real_slug),
        "warnings": warnings,
    }
    if run_mode == "draft":
        out["note"] = (
            "Draft saved on Kaggle without running. Attach User Secrets in the UI, then Save & Run "
            "(or push again with run_mode=auto)."
        )
    else:
        out["note"] = "Submitted, not yet successful: poll kaggle_kernel_status and kaggle_kernel_logs."
    return out


def kernel_status(settings: Settings, kernel_slug: str) -> dict:
    kernel_slug = _full_slug(settings, kernel_slug)
    api = build_api(settings)
    try:
        st = api.kernels_status(kernel_slug)
    except Exception as exc:
        return {"ok": False, "error": redact(str(exc)), "kernel_slug": kernel_slug}
    status = getattr(st, "status", None)
    name = getattr(status, "name", None) or str(status or "UNKNOWN").split(".")[-1]
    return {
        "ok": True,
        "kernel_slug": kernel_slug,
        "status": name,
        "terminal": name in TERMINAL_STATUSES,
        "failure_message": getattr(st, "failure_message", None) or None,
        "tracking": settings.tracking_links(kernel_slug=kernel_slug),
    }


def _hours(td) -> float | None:
    try:
        return round(td.total_seconds() / 3600, 2)
    except Exception:
        return None


def kaggle_quota(settings: Settings) -> dict:
    """Weekly GPU/TPU hours used, reserved by running sessions, and allowed."""
    api = build_api(settings)
    try:
        resp = api.quota_view()
    except Exception as exc:
        return {"ok": False, "error": redact(str(exc))}
    out: dict = {"ok": True}
    refresh = getattr(resp, "quota_refresh_time", None)
    out["refresh_at_utc"] = refresh.isoformat() if refresh is not None else None
    for name in ("gpu", "tpu"):
        q = getattr(resp, f"{name}_quota", None)
        if q is None:
            continue
        used = _hours(getattr(q, "time_used", None))
        total = _hours(getattr(q, "total_time_allowed", None))
        out[name] = {
            "used_h": used,
            "reserved_h": _hours(getattr(q, "time_reserved", None)),
            "allowed_h": total,
            "left_h": round(max(0.0, total - used), 2) if used is not None and total is not None else None,
        }
    return out


# ---------------------------------------------------------------------------
# Kernels: logs
# ---------------------------------------------------------------------------


def decode_log_text(raw: str) -> list[dict]:
    """Decode a saved Kaggle log (JSON array of {stream_name, time, data}) into events.

    Unknown formats fall back to one event per line.
    """
    raw = raw or ""
    try:
        payload = json.loads(raw)
    except (ValueError, TypeError):
        return [{"data": line} for line in raw.splitlines() if line]
    events = payload if isinstance(payload, list) else [payload]
    return [e for e in events if isinstance(e, dict)]


def _event_lines(events: list[dict]) -> list[str]:
    lines: list[str] = []
    for ev in events:
        data = ev.get("data")
        if data is None:
            continue
        prefix = "[stderr] " if ev.get("stream_name") == "stderr" else ""
        for part in str(data).splitlines() or [""]:
            lines.append(prefix + part)
    return lines


def read_log_window(stream_factory, *, cursor: int = 0, wait_s: float = 20.0, max_events: int = 5000) -> dict:
    """Read one bounded window of a replaying log stream.

    stream_factory() returns an iterator of events that starts from the
    beginning on every call (Kaggle replays the whole log on each connect), so
    events before `cursor` are skipped. Returns at most `max_events` new events,
    after at most ~`wait_s` seconds, plus `ended` when the stream finished.
    The reader runs in a daemon thread so an idle connection cannot block the
    caller; it stops at its next event once the window closes.
    """
    q: queue.Queue = queue.Queue()
    stop = threading.Event()

    def reader():
        try:
            for index, event in enumerate(stream_factory()):
                if stop.is_set():
                    return
                q.put(("event", index, event))
            q.put(("end", None, None))
        except Exception as exc:  # network drop, permission error
            q.put(("error", None, exc))

    threading.Thread(target=reader, name="kaggle-log-window", daemon=True).start()
    deadline = time.monotonic() + max(0.5, wait_s)
    new: list[dict] = []
    next_cursor = cursor
    ended = False
    error = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or len(new) >= max_events:
            break
        try:
            kind, index, payload = q.get(timeout=remaining)
        except queue.Empty:
            break
        if kind == "end":
            ended = True
            break
        if kind == "error":
            error = payload
            break
        if index < cursor:
            continue
        new.append(payload)
        next_cursor = index + 1
    stop.set()
    return {"events": new, "next_cursor": next_cursor, "ended": ended, "error": error}


def kernel_logs(
    settings: Settings,
    kernel_slug: str,
    *,
    cursor: int = 0,
    wait_s: float = 20.0,
    tail_lines: int = 200,
) -> dict:
    """
    Log lines of a running or finished kernel, read from Kaggle's log stream.

    Pass back `next_cursor` as `cursor` on the next call to get only newer lines.
    Each call returns within about `wait_s` seconds. `ended` means the log is
    complete (session finished). Only the last `tail_lines` new lines are
    returned; `new_lines_total` says how many there were.
    """
    kernel_slug = _full_slug(settings, kernel_slug)
    api = build_api(settings)
    window = read_log_window(
        lambda: api.kernels_logs_stream(kernel_slug), cursor=cursor, wait_s=wait_s
    )
    lines = _event_lines(window["events"])
    shown = lines[-tail_lines:] if tail_lines > 0 else lines
    result = {
        "ok": window["error"] is None or bool(window["events"]),
        "kernel_slug": kernel_slug,
        "cursor": cursor,
        "next_cursor": window["next_cursor"],
        "ended": window["ended"],
        "new_lines_total": len(lines),
        "lines": redact("\n".join(shown)),
        "tracking": settings.tracking_links(kernel_slug=kernel_slug),
    }
    if window["error"] is not None:
        result["error"] = redact(str(window["error"]))
    if not lines and not window["ended"]:
        result["note"] = "No new lines in this window; the kernel may be queued or quiet. Call again with the same cursor."
    return result


# ---------------------------------------------------------------------------
# Kernels: output files (after the session ends)
# ---------------------------------------------------------------------------

_LOG_PRIORITY_GLOBS = [
    "*.log",
    "artifacts/*_train.log",
    "artifacts/*.log",
]

_VENDOR_SKIP_PATTERNS = [
    "vendor/",
    "thirdparty/",
    "node_modules/",
    ".git/",
]


def _is_vendor(path: Path, root: Path) -> bool:
    rel = str(path.relative_to(root)).replace("\\", "/")
    return any(pat in rel for pat in _VENDOR_SKIP_PATTERNS)


def _priority_files(out_dir: Path) -> list[Path]:
    """Log files first (main logs, then artifact logs), then other small non-vendor files."""
    seen: set[Path] = set()
    result: list[Path] = []
    for pattern in _LOG_PRIORITY_GLOBS:
        for p in sorted(out_dir.glob(pattern)):
            if p.is_file() and p not in seen and not _is_vendor(p, out_dir):
                seen.add(p)
                result.append(p)
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p not in seen and not _is_vendor(p, out_dir) and p.stat().st_size < 256_000:
            seen.add(p)
            result.append(p)
    return result


def kernel_output_fetch(
    settings: Settings,
    kernel_slug: str,
    *,
    file_pattern: str = "",
    preview_files: int = 6,
    tail_bytes: int = 8000,
) -> dict:
    """Download a finished kernel's output files (optionally only those matching a regex)."""
    kernel_slug = _full_slug(settings, kernel_slug)
    st = kernel_status(settings, kernel_slug)
    if not st.get("ok"):
        return st
    if not st.get("terminal"):
        return {
            "ok": False,
            "kernel_slug": kernel_slug,
            "status": st.get("status"),
            "error": "Kernel has not finished; output exists only after the session ends. Use kaggle_kernel_logs for live lines.",
        }
    out_dir = settings.root / ".kaggle_work" / "output" / kernel_slug.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    api = build_api(settings)
    try:
        api.kernels_output(kernel_slug, str(out_dir), file_pattern=file_pattern or None, force=True, quiet=True)
    except Exception as exc:
        return {"ok": False, "error": redact(str(exc)), "kernel_slug": kernel_slug}

    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    previews: dict[str, str] = {}
    for p in _priority_files(out_dir)[:preview_files]:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if p.suffix == ".log":
            text = "\n".join(_event_lines(decode_log_text(text)))
        previews[str(p.relative_to(out_dir)).replace("\\", "/")] = redact(text[-tail_bytes:])
    return {
        "ok": True,
        "kernel_slug": kernel_slug,
        "status": st.get("status"),
        "output_dir": str(out_dir),
        "files": [
            {"path": str(p.relative_to(out_dir)).replace("\\", "/"), "bytes": p.stat().st_size}
            for p in files
        ],
        "previews": previews,
        "tracking": settings.tracking_links(kernel_slug=kernel_slug),
    }


# ---------------------------------------------------------------------------
# Classify kernel failures from log text
# ---------------------------------------------------------------------------

_FAILURE_PATTERNS: list[tuple[str, str]] = [
    # (pattern, error_class)
    (r"secret .+? unavailable|UserSecretsClient.*unavailable|WANDB_API_KEY.*unavailable", "MISSING_SECRET"),
    (r"Maximum batch GPU session count|session count of \d+ reached", "SESSION_LIMIT"),
    (r"FATAL: need T4|FATAL: need gpu|need T4 x2|cuda devices=1.*P100", "WRONG_ACCELERATOR"),
    (r"CUDA error: no kernel image", "CUDA_ARCH_INCOMPATIBLE"),
    (r"CUDA out of memory|OutOfMemoryError|RESOURCE_EXHAUSTED: Out of memory", "OUT_OF_MEMORY"),
    (r"ModuleNotFoundError", "MODULE_NOT_FOUND"),
    (r"FileNotFoundError|No such file or directory", "FILE_NOT_FOUND"),
    (r"FileExistsError", "FILE_EXISTS"),
    (r"ImportError", "IMPORT_ERROR"),
    (r"ENOSPC|No space left on device", "DISK_FULL"),
    (r"ConnectionError|connection error", "NETWORK_ERROR"),
    (r"Traceback \(most recent call last\)", "TRACEBACK"),
]


def classify_kernel_failure(log_text: str) -> dict:
    """
    Scan log text and return a classified failure reason.

    Returns error_class (first matched class or "UNKNOWN"), matched_lines
    (up to 6), all_classes (de-duplicated) and a remediation hint.
    """
    classes_found: list[str] = []
    matched_lines: list[str] = []
    for line in log_text.splitlines():
        for pattern, cls in _FAILURE_PATTERNS:
            if re.search(pattern, line, re.IGNORECASE):
                if cls not in classes_found:
                    classes_found.append(cls)
                if len(matched_lines) < 6:
                    matched_lines.append(line.strip())
                break

    primary = classes_found[0] if classes_found else "UNKNOWN"
    return {
        "error_class": primary,
        "matched_lines": matched_lines[:6],
        "all_classes": classes_found,
        "remediation": _remediation(primary),
    }


def _remediation(cls: str) -> str:
    return {
        "MISSING_SECRET": (
            "API auto-run has no User Secrets. "
            "Use runtime_env_dataset_push to attach secrets as a private dataset, "
            "or use run_mode=draft and attach secrets via the Kaggle UI."
        ),
        "SESSION_LIMIT": (
            "The account already runs its maximum of 2 GPU batch sessions. "
            "Wait for one to finish (kaggle_kernel_status), then push again."
        ),
        "WRONG_ACCELERATOR": (
            "The kernel did not get the GPU it needs. Pass machine_shape explicitly "
            "(NvidiaTeslaT4 = T4 x2, NvidiaL4, NvidiaL4X1; A100/H100 are restricted). "
            "P100 is retired and is run on T4 instead."
        ),
        "CUDA_ARCH_INCOMPATIBLE": (
            "The installed PyTorch does not support this GPU's compute capability. "
            "Install a build matching the accelerator, or pick another machine_shape."
        ),
        "OUT_OF_MEMORY": (
            "Out of GPU/TPU memory. Lower the batch size or sequence length, or pick an "
            "accelerator with more memory (check kaggle_quota first)."
        ),
        "MODULE_NOT_FOUND": (
            "A Python module is missing. Check that all required packages are installed "
            "in the kernel script (pip install in setup) and that code dataset paths are correct."
        ),
        "FILE_NOT_FOUND": (
            "A required file is missing under /kaggle/input or /kaggle/working. "
            "Run preflight_experiment to check required_paths in attached datasets."
        ),
        "FILE_EXISTS": (
            "A symlink or directory conflict in the working tree. "
            "Common cause: git clone leaves a dangling thirdparty symlink."
        ),
        "DISK_FULL": (
            "Kaggle /kaggle/working is full. "
            "Reduce checkpoint saves; purge work_dirs after each epoch."
        ),
        "NETWORK_ERROR": (
            "Transient network failure (often Kaggle → Google Drive). "
            "Host backup: call kaggle_kernel_output_to_drive after the kernel finishes."
        ),
        "UNKNOWN": "Review the matched_lines for manual diagnosis.",
    }.get(cls, "Review the matched_lines for manual diagnosis.")


def kernel_output_to_drive(settings: Settings, kernel_slug: str) -> dict:
    """Pull a finished kernel's output with the Kaggle API, then upload it to Drive (no browser)."""
    from expro.drive_ops import _service, ensure_run_folder, upload_file

    fetched = kernel_output_fetch(settings, kernel_slug)
    if not fetched.get("ok"):
        return fetched
    slug = str(fetched.get("kernel_slug") or kernel_slug)
    out_dir = Path(fetched["output_dir"])
    try:
        svc = _service(settings, for_write=True)
        parent_id = ensure_run_folder(svc, settings.drive_folder_id, slug, "run")
    except Exception as exc:
        return {
            "ok": False,
            "error": redact(str(exc)),
            "kernel_slug": slug,
            "note": "could not create experiment Drive folder",
        }
    uploaded = []
    skipped = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        r = upload_file(settings, str(p), name=p.name, parent_id=parent_id)
        if r.get("ok"):
            uploaded.append({"name": p.name, "id": (r.get("file") or {}).get("id")})
        else:
            skipped.append({"name": p.name, "error": r.get("error")})
    return {
        "ok": True,
        "kernel_slug": slug,
        "output_dir": str(out_dir),
        "uploaded": uploaded,
        "skipped": skipped,
        "drive_run_folder_id": parent_id,
        "note": "Host-side backup. Prefer kernel-side Drive upload when it works.",
        "tracking": settings.tracking_links(kernel_slug=slug, experiment_folder_id=parent_id),
    }
