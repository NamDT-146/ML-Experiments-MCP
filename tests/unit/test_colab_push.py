from __future__ import annotations

import json

from expro.colab_push import push_file, rclone_conf_text


def test_rclone_conf_from_installed_client(tmp_path):
    client = tmp_path / "client.json"
    client.write_text(json.dumps({"installed": {"client_id": "cid.apps.googleusercontent.com", "client_secret": "csec"}}))
    token = tmp_path / "token.json"
    token.write_text(json.dumps({"token": "ya29.x", "refresh_token": "1//r", "expiry": "2026-12-10T10:00:00Z"}))
    text = rclone_conf_text(client, token)
    assert text.startswith("[gdrive]\ntype = drive\n")
    assert "client_id = cid.apps.googleusercontent.com" in text
    tok_line = [l for l in text.splitlines() if l.startswith("token = ")][0]
    tok = json.loads(tok_line[len("token = "):])
    assert tok["refresh_token"] == "1//r" and tok["token_type"] == "Bearer"


def test_push_rejects_relative_and_large(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    assert push_file("https://x", "t", f, "relative/a.txt")["ok"] is False
    big = tmp_path / "big.bin"
    big.write_bytes(b"0" * (21 * 1024 * 1024))
    r = push_file("https://x", "t", big, "/content/big.bin")
    assert r["ok"] is False and "too large" in r["error"]


def test_push_creates_parents_then_file(tmp_path, monkeypatch):
    from expro import colab_push

    calls = []
    monkeypatch.setattr(colab_push, "_exists", lambda url, tok, path: path == "root")
    monkeypatch.setattr(colab_push, "_put", lambda url, tok, path, body: calls.append((path, body["type"])))
    f = tmp_path / "rclone.conf"
    f.write_text("[gdrive]\n")
    r = push_file("https://x", "t", f, "/root/.config/rclone/rclone.conf")
    assert r["ok"] is True
    assert calls == [("root/.config", "directory"), ("root/.config/rclone", "directory"),
                     ("root/.config/rclone/rclone.conf", "file")]


def test_run_env_only_chosen_keys(tmp_path, monkeypatch):
    from expro.colab_push import write_run_env
    from expro.config import get_settings

    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / ".env").write_text('WANDB_API_KEY=w1\nKAGGLE_API_TOKEN=k\nGITHUB_TOKEN=g h"x\n', encoding="utf-8")
    r = write_run_env(get_settings(tmp_path), ("WANDB_API_KEY", "GITHUB_TOKEN", "WANDB_ENTITY"))
    text = (tmp_path / ".secret" / "run.env").read_text()
    assert r["keys"] == ["GITHUB_TOKEN", "WANDB_API_KEY"] and r["missing"] == ["WANDB_ENTITY"]
    assert "KAGGLE" not in text and 'export GITHUB_TOKEN="g h\\"x"' in text


def test_generated_runtime_files_have_no_crlf(tmp_path):
    from expro.colab_push import write_run_env
    from expro.config import get_settings

    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / ".env").write_bytes(b"GITHUB_TOKEN=abc\r\nWANDB_API_KEY=w\r\n")
    write_run_env(get_settings(tmp_path), ("GITHUB_TOKEN", "WANDB_API_KEY"))
    assert b"\r" not in (tmp_path / ".secret" / "run.env").read_bytes()
