"""Send small files (keys, configs, scripts) from this machine to a Colab runtime.

Uses the runtime's Jupyter contents API with the short-lived proxy token from
the colab MCP's get_runtime / create_runtime (connectionInfo.url + .token).
File bytes go straight from disk to the runtime: secrets never appear in the
agent's context. Not for datasets or checkpoints — those move cloud-to-cloud.
"""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

from expro.config import Settings, redact

MAX_PUSH_BYTES = 20 * 1024 * 1024  # small files only


def _put(url: str, token: str, path: str, body: dict) -> None:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/contents/{path}",
        data=json.dumps(body).encode("utf-8"),
        method="PUT",
        headers={"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp.read()


def _exists(url: str, token: str, path: str) -> bool:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/contents/{path}?content=0",
        headers={"X-Colab-Runtime-Proxy-Token": token},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def push_file(connection_url: str, proxy_token: str, local_path: str | Path, remote_path: str) -> dict:
    """Upload one local file to an absolute path on the runtime (parent folders are created)."""
    src = Path(local_path).expanduser().resolve()
    if not src.is_file():
        return {"ok": False, "error": f"not a file: {src}"}
    size = src.stat().st_size
    if size > MAX_PUSH_BYTES:
        return {"ok": False, "error": f"{size} bytes is too large for a push; move large data cloud-to-cloud"}
    remote = PurePosixPath(remote_path)
    if not remote.is_absolute():
        return {"ok": False, "error": "remote_path must be absolute, e.g. /root/.config/rclone/rclone.conf"}
    rel = str(remote).lstrip("/")
    try:
        parts = PurePosixPath(rel).parts
        for i in range(1, len(parts)):
            d = "/".join(parts[:i])
            if not _exists(connection_url, proxy_token, d):
                _put(connection_url, proxy_token, d, {"type": "directory"})
        content = base64.b64encode(src.read_bytes()).decode("ascii")
        _put(connection_url, proxy_token, rel, {"type": "file", "format": "base64", "content": content})
    except urllib.error.HTTPError as exc:
        hint = " (proxy token expired? call colab get_runtime for a new one)" if exc.code in (401, 403, 404) else ""
        return {"ok": False, "error": f"HTTP {exc.code}{hint}"}
    except Exception as exc:
        return {"ok": False, "error": redact(f"{type(exc).__name__}: {exc}")}
    return {"ok": True, "remote_path": str(remote), "bytes": size}


RUN_ENV_DEFAULT_KEYS = ("WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT", "GITHUB_TOKEN")
RUN_ENV_REMOTE_PATH = "/root/.expro/run.env"


def write_run_env(settings: Settings, keys: tuple[str, ...] = RUN_ENV_DEFAULT_KEYS, env_file: str = "") -> dict:
    """Write <project>/.expro/.secret/run.env with only the chosen keys (values never returned)."""
    from expro.runtime_env import parse_env_file, resolve_env_file_path

    src = resolve_env_file_path(settings.root, env_file) if env_file else settings.root / ".env"
    values = parse_env_file(src) if src.is_file() else {}
    chosen = {k: values[k] for k in keys if values.get(k)}
    missing = [k for k in keys if k not in chosen]
    dest = settings.root / ".secret" / "run.env"
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"export {k}={json.dumps(v)}" for k, v in chosen.items()]  # shell-sourceable, quoted
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")  # files run on Linux: never CRLF
    return {"ok": True, "path": str(dest), "keys": sorted(chosen), "missing": missing}


def rclone_conf_text(client_json: Path, token_json: Path, remote: str = "gdrive") -> str:
    """rclone config for Google Drive from expro's OAuth client + user token (drive_login)."""
    client = json.loads(client_json.read_text(encoding="utf-8"))
    client = client.get("installed") or client.get("web") or client
    tok = json.loads(token_json.read_text(encoding="utf-8"))
    rtoken = {
        "access_token": tok.get("token") or tok.get("access_token", ""),
        "token_type": "Bearer",
        "refresh_token": tok["refresh_token"],
        "expiry": tok.get("expiry") or "2000-01-01T00:00:00Z",
    }
    return (
        f"[{remote}]\n"
        "type = drive\n"
        f"client_id = {client['client_id']}\n"
        f"client_secret = {client['client_secret']}\n"
        "scope = drive\n"
        f"token = {json.dumps(rtoken)}\n"
    )


def write_rclone_conf(settings: Settings) -> dict:
    """Write <project>/.expro/.secret/rclone.conf from the Drive sign-in (values never returned)."""
    client = Path(settings.drive_oauth_client_json) if settings.drive_oauth_client_json else settings.root / ".secret" / "gdrive-oauth-client.json"
    token = Path(settings.drive_oauth_token_json)
    missing = [str(p) for p in (client, token) if not p.is_file()]
    if missing:
        return {"ok": False, "error": f"missing {missing}: run `python -m expro.drive_login` first"}
    dest = settings.root / ".secret" / "rclone.conf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(rclone_conf_text(client, token), encoding="utf-8", newline="\n")
    return {"ok": True, "path": str(dest)}
