from __future__ import annotations

import json
from pathlib import Path

from expro.config import env_setting, expro_home, get_settings, is_tool_setting, project_dir, project_home
from expro.runtime_env import build_env_pack, env_dataset_slug


def test_expro_prefix_wins_over_legacy(monkeypatch):
    monkeypatch.setenv("AIAUN_OWNER_MODE", "org")
    monkeypatch.setenv("EXPRO_OWNER_MODE", "personal")
    assert env_setting("OWNER_MODE") == "personal"


def test_legacy_prefix_still_read(monkeypatch):
    monkeypatch.delenv("EXPRO_OWNER_MODE", raising=False)
    monkeypatch.setenv("AIAUN_OWNER_MODE", "org")
    assert env_setting("OWNER_MODE") == "org"


def test_project_home_uses_private_expro_folder(monkeypatch, tmp_path):
    (tmp_path / ".expro").mkdir()
    (tmp_path / ".expro" / ".env").write_text("KAGGLE_USERNAME=fromproject\n", encoding="utf-8")
    monkeypatch.setenv("EXPRO_PROJECT_DIR", str(tmp_path))
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    assert project_home() == (tmp_path / ".expro").resolve()
    assert project_dir() == tmp_path.resolve()
    s = get_settings()
    assert s.root == (tmp_path / ".expro").resolve()
    assert s.kaggle_username == "fromproject"


def test_project_home_without_private_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("EXPRO_PROJECT_DIR", str(tmp_path))
    assert project_home() == tmp_path.resolve()


def test_expro_home_default_and_override(monkeypatch, tmp_path):
    monkeypatch.delenv("EXPRO_HOME", raising=False)
    assert expro_home() == Path.home() / ".expro"
    monkeypatch.setenv("EXPRO_HOME", str(tmp_path))
    assert expro_home() == tmp_path.resolve()


def test_tool_settings_never_packed(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / ".env.run").write_text(
        "WANDB_PROJECT=p\nEXPRO_OWNER_MODE=org\nAIAUN_OWNER_MODE=org\nEXPRO_HOME=x\nKAGGLE_API_TOKEN=t\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("KAGGLE_USERNAME", "u")
    s = get_settings(tmp_path)
    pack = build_env_pack(s, env_file=".env.run")
    assert pack == {"WANDB_PROJECT": "p"}
    assert is_tool_setting("EXPRO_X") and is_tool_setting("AIAUN_X") and not is_tool_setting("WANDB_X")


def test_env_dataset_slug_naming():
    assert env_dataset_slug("me") == "me/expro-run-env"
    assert env_dataset_slug("me", "VLA pi05") == "me/expro-run-env-vla-pi05"
    assert len(env_dataset_slug("me", "x" * 200).split("/")[1]) <= 50


def test_kernel_loader_reads_new_and_legacy_names():
    from expro.runtime_env import KERNEL_ENV_LOADER

    assert "**/expro.env" in KERNEL_ENV_LOADER
    assert "**/aiaun.env" in KERNEL_ENV_LOADER
    compile(KERNEL_ENV_LOADER, "<loader>", "exec")


def test_guarded_tool_turns_errors_into_json():
    from expro.config import ConfigError
    from expro.server import guarded

    @guarded
    def boom_config():
        raise ConfigError("no token")

    @guarded
    def boom_other():
        raise RuntimeError("bad")

    assert json.loads(boom_config()) == {"ok": False, "error": "no token"}
    assert json.loads(boom_other())["error"].startswith("RuntimeError")
