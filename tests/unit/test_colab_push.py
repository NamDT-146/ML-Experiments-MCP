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
