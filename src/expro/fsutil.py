from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


def dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def inspect_local_dir(path: str, *, max_samples: int = 20) -> dict:
    root = Path(path).expanduser()
    if not root.exists():
        return {"ok": False, "error": f"path does not exist: {root}"}
    if not root.is_dir():
        return {"ok": False, "error": f"not a directory: {root}"}
    files = [p for p in root.rglob("*") if p.is_file()]
    samples = [str(p.relative_to(root)) for p in files[:max_samples]]
    return {
        "ok": True,
        "path": str(root.resolve()),
        "file_count": len(files),
        "total_bytes": dir_size_bytes(root),
        "samples": samples,
    }


def write_dataset_metadata(
    folder: Path,
    *,
    owner_slug: str,
    title: str,
    licenses: list[dict] | None = None,
) -> Path:
    if "/" not in owner_slug:
        raise ValueError("dataset id must be owner/slug")
    meta = {
        "title": title,
        "id": owner_slug,
        "licenses": licenses or [{"name": "CC0-1.0"}],
    }
    path = folder / "dataset-metadata.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


# Kaggle accelerator names (kaggle-cli docs/kernels.md, Sep 2026). Some are
# restricted to certain competitions or to Kaggle staff.
KAGGLE_MACHINE_SHAPES = (
    "NvidiaTeslaT4",  # T4 x2
    "NvidiaL4",
    "NvidiaL4X1",
    "NvidiaTeslaA100",
    "NvidiaH100",
    "NvidiaRtxPro6000",
    "TpuV5E8",
    "TpuV6E8",
)
# Retired shapes the server silently swaps (kaggle_api_extended.py, retired-accelerator table).
RETIRED_MACHINE_SHAPES = {
    "NvidiaTeslaP100": "NvidiaTeslaT4",
    "TpuV38": "TpuV5E8",
    "Tpu1VmV38": "TpuV5E8",
    "TpuV232": "CPU",
    "TpuV2256": "CPU",
}


def resolve_machine_shape(machine_shape: str = "", enable_gpu: bool = False) -> str:
    """Accelerator to request: the explicit shape, else T4 when a GPU is wanted, else "" (CPU)."""
    shape = (machine_shape or "").strip()
    if shape.lower() in {"cpu", "none"}:
        return ""
    return shape or ("NvidiaTeslaT4" if enable_gpu else "")


def machine_shape_warnings(shape: str) -> list[str]:
    if not shape:
        return []
    if shape in RETIRED_MACHINE_SHAPES:
        return [f"{shape} is retired; Kaggle runs it on {RETIRED_MACHINE_SHAPES[shape]} instead"]
    if shape not in KAGGLE_MACHINE_SHAPES:
        return [f"{shape} is not a known Kaggle accelerator ({', '.join(KAGGLE_MACHINE_SHAPES)})"]
    return []


def write_kernel_metadata(
    folder: Path,
    *,
    owner_slug: str,
    title: str,
    code_file: str = "script.py",
    dataset_sources: list[str] | None = None,
    enable_gpu: bool = False,
    enable_internet: bool = True,
    is_private: bool = True,
    machine_shape: str = "",
) -> Path:
    """Write kernel-metadata.json. The accelerator is chosen by machine_shape.

    enable_gpu/enable_tpu are deprecated by Kaggle in favour of machine_shape;
    they are still written, derived from the shape, for older servers.
    A GPU request without a shape gets T4 (enable_gpu alone once landed on P100).
    """
    if "/" not in owner_slug:
        raise ValueError("kernel id must be owner/slug")
    shape = resolve_machine_shape(machine_shape, enable_gpu)
    meta = {
        "id": owner_slug,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": is_private,
        "enable_gpu": shape.startswith("Nvidia"),
        "enable_tpu": shape.startswith("Tpu"),
        "enable_internet": enable_internet,
        "dataset_sources": dataset_sources or [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    if shape:
        meta["machine_shape"] = shape
    path = folder / "kernel-metadata.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def content_hash(folder: Path) -> str:
    """SHA-256 of sorted relative-path:size pairs (fast, not content)."""
    h = hashlib.sha256()
    entries = sorted(
        (str(p.relative_to(folder)).replace("\\", "/"), p.stat().st_size)
        for p in folder.rglob("*")
        if p.is_file() and p.name not in MANIFEST_NAMES
    )
    for name, size in entries:
        h.update(f"{name}:{size}\n".encode())
    return h.hexdigest()[:16]


MANIFEST_NAME = "expro_manifest.json"
MANIFEST_NAMES = (MANIFEST_NAME, "aiaun_manifest.json")  # old name still excluded from the hash


def write_manifest(
    folder: Path,
    *,
    required_paths: list[str] | None = None,
    git_sha: str = "",
    source_dir: str = "",
) -> Path:
    """Write expro_manifest.json into a dataset folder just before it is pushed."""
    manifest = {
        "pushed_at": int(time.time()),
        "content_hash": content_hash(folder),
        "git_sha": git_sha,
        "source_dir": source_dir,
        "required_paths": required_paths or [],
    }
    path = folder / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def git_head(path: Path) -> str:
    """Commit of the git checkout containing path, or "" (no git, not a repo)."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def list_repo_configs(base: Path, *, glob: str = "**/configs/**/*.yaml") -> list[str]:
    """Config files under base matching glob, as base-relative posix paths."""
    if not base.is_dir():
        return []
    hits = sorted(base.glob(glob))
    return [str(p.relative_to(base)).replace("\\", "/") for p in hits if p.is_file()]
