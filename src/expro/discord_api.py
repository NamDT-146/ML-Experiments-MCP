"""Minimal Discord REST client (API v10, standard library only, no Gateway connection).

Proven against a real server by scripts/discord_probe.py (docs/CHAT.md, "Feasibility"):
bots send and read with plain HTTPS; bot B reads bot A's text when both have the
Message Content switch on; threads, reactions, nonce de-duplication and attachments work.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

API = "https://discord.com/api/v10"
UA = "DiscordBot (https://github.com/NamDT-146/ML-Experiments-MCP, 0.3) expro"
MAX_CONTENT = 2000
CHECK = "✅"  # ✅


class DiscordError(RuntimeError):
    def __init__(self, status: int, payload, where: str):
        self.status, self.payload = status, payload
        msg = payload.get("message") if isinstance(payload, dict) else str(payload)[:200]
        super().__init__(f"Discord {where} -> HTTP {status}: {msg}")


class Discord:
    """One bot. Every call returns parsed JSON or raises DiscordError (token never in messages)."""

    def __init__(self, token: str, *, timeout: float = 30.0, opener=None):
        if not token:
            raise ValueError("Discord bot token is empty")
        self._token = token
        self.timeout = timeout
        self._open = opener or urllib.request.urlopen
        self.last_ratelimit: dict = {}

    # -- transport ---------------------------------------------------------
    def request(self, method: str, path: str, body=None, *, files=None, query: dict | None = None):
        url = API + path + ("?" + urllib.parse.urlencode(query) if query else "")
        headers = {"Authorization": f"Bot {self._token}", "User-Agent": UA}
        data = None
        if files:
            boundary = uuid.uuid4().hex
            parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
                     f"Content-Type: application/json\r\n\r\n{json.dumps(body or {})}\r\n".encode()]
            for i, (name, blob, ctype) in enumerate(files):
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="files[{i}]"; '
                             f'filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode() + blob + b"\r\n")
            parts.append(f"--{boundary}--\r\n".encode())
            data = b"".join(parts)
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        elif body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        for attempt in range(4):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with self._open(req, timeout=self.timeout) as r:
                    self._note_limits(r.headers)
                    raw = r.read()
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                self._note_limits(e.headers)
                raw = e.read()
                try:
                    payload = json.loads(raw)
                except Exception:  # noqa: BLE001
                    payload = raw.decode(errors="replace")[:300]
                if e.code == 429 and attempt < 3:
                    wait = payload.get("retry_after", 1.0) if isinstance(payload, dict) else 1.0
                    time.sleep(min(float(wait), 30.0) + 0.25)
                    continue
                raise DiscordError(e.code, payload, f"{method} {path}") from None
        raise DiscordError(429, {"message": "rate limited"}, f"{method} {path}")

    def _note_limits(self, headers) -> None:
        if headers is None:
            return
        low = {k.lower(): v for k, v in headers.items()}  # Discord sends lower-case names
        self.last_ratelimit = {k: low.get(f"x-ratelimit-{k}") for k in ("limit", "remaining", "reset-after", "bucket")}
        if low.get("x-ratelimit-remaining") == "0":  # be polite: wait out the bucket
            try:
                time.sleep(min(float(low.get("x-ratelimit-reset-after", "0")), 10.0))
            except ValueError:
                pass

    # -- endpoints ---------------------------------------------------------
    def me(self) -> dict:
        return self.request("GET", "/users/@me")

    def channel(self, channel_id: str) -> dict:
        return self.request("GET", f"/channels/{channel_id}")

    def send(self, channel_id: str, content: str, *, nonce: str = "", files=None,
             mention_users: list[str] | None = None) -> dict:
        if len(content) > MAX_CONTENT:
            raise ValueError(f"message is {len(content)} characters; Discord allows {MAX_CONTENT}")
        body: dict = {"content": content, "allowed_mentions": {"parse": [], "users": mention_users or []}}
        if nonce:
            body.update(nonce=nonce[:25], enforce_nonce=True)
        return self.request("POST", f"/channels/{channel_id}/messages", body, files=files)

    def messages(self, channel_id: str, *, after: str = "", limit: int = 100) -> list[dict]:
        """Messages newer than `after` (oldest first). Without `after`, the latest `limit`."""
        q: dict = {"limit": max(1, min(limit, 100))}
        if after:
            q["after"] = after
        out = self.request("GET", f"/channels/{channel_id}/messages", query=q) or []
        return sorted(out, key=lambda m: int(m["id"]))

    def message(self, channel_id: str, message_id: str) -> dict:
        return self.request("GET", f"/channels/{channel_id}/messages/{message_id}")

    def start_thread(self, channel_id: str, message_id: str, name: str, archive_minutes: int = 10080) -> dict:
        return self.request("POST", f"/channels/{channel_id}/messages/{message_id}/threads",
                            {"name": name[:100], "auto_archive_duration": archive_minutes})

    def active_threads(self, guild_id: str) -> list[dict]:
        return (self.request("GET", f"/guilds/{guild_id}/threads/active") or {}).get("threads", [])

    def archived_threads(self, channel_id: str, limit: int = 50) -> list[dict]:
        return (self.request("GET", f"/channels/{channel_id}/threads/archived/public",
                             query={"limit": limit}) or {}).get("threads", [])

    def react(self, channel_id: str, message_id: str, emoji: str) -> None:
        self.request("PUT", f"/channels/{channel_id}/messages/{message_id}/reactions/"
                            f"{urllib.parse.quote(emoji)}/@me")

    def reactors(self, channel_id: str, message_id: str, emoji: str) -> list[str]:
        users = self.request("GET", f"/channels/{channel_id}/messages/{message_id}/reactions/"
                                    f"{urllib.parse.quote(emoji)}", query={"limit": 100}) or []
        return [u["id"] for u in users if isinstance(u, dict)]

    def fetch_attachment(self, url: str, max_bytes: int = 2_000_000) -> bytes:
        host = urllib.parse.urlparse(url).hostname or ""
        if not (host.endswith("discordapp.com") or host.endswith("discordapp.net") or host.endswith("discord.com")):
            raise ValueError("attachment URL is not on Discord's CDN")
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with self._open(req, timeout=self.timeout) as r:
            blob = r.read(max_bytes + 1)
        if len(blob) > max_bytes:
            raise ValueError("attachment too large")
        return blob
