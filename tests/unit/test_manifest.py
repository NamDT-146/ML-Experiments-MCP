from __future__ import annotations

import json
import time
from pathlib import Path

from expro.fsutil import content_hash, write_manifest, write_kernel_metadata


def test_content_hash_deterministic(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.txt").write_text("world")
    h1 = content_hash(tmp_path)
    h2 = content_hash(tmp_path)
    assert h1 == h2
    assert len(h1) == 16


def test_content_hash_changes_on_new_file(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    h1 = content_hash(tmp_path)
    (tmp_path / "b.txt").write_text("world")
    h2 = content_hash(tmp_path)
    assert h1 != h2


def test_write_manifest(tmp_path):
    (tmp_path / "data.csv").write_text("a,b\n1,2")
    path = write_manifest(
        tmp_path,
        required_paths=["data.csv", "labels.csv"],
        git_sha="abc123",
        source_dir="/local/source",
    )
    assert path.name == "expro_manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest["git_sha"] == "abc123"
    assert "data.csv" in manifest["required_paths"]
    assert manifest["content_hash"]
    assert manifest["pushed_at"] > 0


def test_manifest_excluded_from_hash(tmp_path):
    """expro_manifest.json must not affect the content_hash (circular)."""
    (tmp_path / "a.txt").write_text("x")
    h1 = content_hash(tmp_path)
    write_manifest(tmp_path)
    h2 = content_hash(tmp_path)
    assert h1 == h2


def test_machine_shape_override(tmp_path):
    write_kernel_metadata(
        tmp_path,
        owner_slug="owner/slug",
        title="T",
        enable_gpu=True,
        machine_shape="NvidiaTeslaA100",
    )
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "NvidiaTeslaA100"


def test_machine_shape_default_t4(tmp_path):
    write_kernel_metadata(tmp_path, owner_slug="owner/slug", title="T", enable_gpu=True)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "NvidiaTeslaT4"


def test_machine_shape_absent_when_cpu(tmp_path):
    write_kernel_metadata(tmp_path, owner_slug="owner/slug", title="T", enable_gpu=False)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert "machine_shape" not in meta


def test_tpu_shape_sets_enable_tpu(tmp_path):
    write_kernel_metadata(tmp_path, owner_slug="owner/slug", title="T", machine_shape="TpuV5E8")
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "TpuV5E8"
    assert meta["enable_tpu"] is True
    assert meta["enable_gpu"] is False


def test_shape_without_enable_gpu_flag(tmp_path):
    """machine_shape alone selects the accelerator (enable_gpu is deprecated)."""
    write_kernel_metadata(tmp_path, owner_slug="owner/slug", title="T", machine_shape="NvidiaL4")
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "NvidiaL4"
    assert meta["enable_gpu"] is True


def test_machine_shape_warnings():
    from expro.fsutil import machine_shape_warnings

    assert machine_shape_warnings("NvidiaTeslaT4") == []
    assert "retired" in machine_shape_warnings("NvidiaTeslaP100")[0]
    assert "not a known" in machine_shape_warnings("NvidiaTeslaT4Highmem")[0]


def _settings(tmp_path, monkeypatch):
    from expro.config import get_settings

    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "docs").mkdir(exist_ok=True)
    monkeypatch.setenv("KAGGLE_USERNAME", "namdtgk14")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "tok")
    return get_settings(tmp_path)


class _FakeResp:
    def __init__(self, ref="", url="", error=None, version_number=3, invalid_dataset_sources=()):
        self.ref = ref
        self.url = url
        self.error = error
        self.version_number = version_number
        self.invalid_dataset_sources = list(invalid_dataset_sources)


def _fake_api(calls, resp):
    class A:
        def kernels_push(self, folder, timeout=None, acc=None, no_run=False):
            calls.append({"folder": folder, "timeout": timeout, "acc": acc, "no_run": no_run})
            return resp

    return A()


def test_kernel_push_local_does_not_call_kaggle(tmp_path, monkeypatch):
    from expro import kaggle_ops

    calls = []
    monkeypatch.setattr(kaggle_ops, "build_api", lambda s: _fake_api(calls, _FakeResp()))
    result = kaggle_ops.kernel_push(
        _settings(tmp_path, monkeypatch),
        kernel_slug="owner/test-kernel",
        script_content="print('hi')",
        dataset_slugs=[],
        title="Test Kernel",
        run_mode="local",
    )
    assert result["ok"] is True and result["run_mode"] == "local"
    assert calls == []
    assert (Path(result["work_dir"]) / "script.py").read_text() == "print('hi')"


def test_kernel_push_draft_is_real_kaggle_draft(tmp_path, monkeypatch):
    """run_mode=draft saves on Kaggle without running (no_run=True) and returns Kaggle's ref."""
    from expro import kaggle_ops

    calls = []
    # The real API returns ref as a URL path (seen live on 2026-12-10).
    resp = _FakeResp(ref="/code/owner/real-slug", url="https://www.kaggle.com/code/owner/real-slug")
    monkeypatch.setattr(kaggle_ops, "build_api", lambda s: _fake_api(calls, resp))
    result = kaggle_ops.kernel_push(
        _settings(tmp_path, monkeypatch),
        kernel_slug="owner/requested",
        script_content="print('hi')",
        dataset_slugs=[],
        title="Some Other Title",
        machine_shape="NvidiaTeslaT4",
        run_mode="draft",
        timeout_s=600,
    )
    assert result["ok"] is True
    assert calls[0]["no_run"] is True
    assert calls[0]["acc"] == "NvidiaTeslaT4"
    assert calls[0]["timeout"] == "600"
    assert result["kernel_slug"] == "owner/real-slug"
    assert result["requested_slug"] == "owner/requested"
    assert result["version_number"] == 3
    assert any("slug" in w for w in result["warnings"])  # title does not match requested slug


def test_slug_from_ref_forms():
    from expro.kaggle_ops import slug_from_ref

    assert slug_from_ref("/code/namdtgk14/expro-color-smoke") == "namdtgk14/expro-color-smoke"
    assert slug_from_ref("code/a/b") == "a/b"
    assert slug_from_ref("a/b") == "a/b"
    assert slug_from_ref("", "https://www.kaggle.com/code/a/b?scriptVersionId=1".split("?")[0]) == "a/b"
    assert slug_from_ref("", "", fallback="x/y") == "x/y"


def test_kernel_push_error_is_reported(tmp_path, monkeypatch):
    from expro import kaggle_ops

    calls = []
    resp = _FakeResp(error="Maximum batch GPU session count of 2 reached")
    monkeypatch.setattr(kaggle_ops, "build_api", lambda s: _fake_api(calls, resp))
    result = kaggle_ops.kernel_push(
        _settings(tmp_path, monkeypatch),
        kernel_slug="owner/k",
        script_content="x=1",
        dataset_slugs=[],
        title="k",
        machine_shape="NvidiaTeslaT4",
    )
    assert result["ok"] is False
    assert "2 GPU batch sessions" in result["error"]


def test_kernel_push_reports_dropped_sources(tmp_path, monkeypatch):
    from expro import kaggle_ops

    resp = _FakeResp(ref="owner/k", invalid_dataset_sources=["owner/missing-ds"])
    monkeypatch.setattr(kaggle_ops, "build_api", lambda s: _fake_api([], resp))
    result = kaggle_ops.kernel_push(
        _settings(tmp_path, monkeypatch),
        kernel_slug="owner/k",
        script_content="x=1",
        dataset_slugs=["owner/missing-ds"],
        title="k",
    )
    assert result["ok"] is True
    assert any("owner/missing-ds" in w for w in result["warnings"])
