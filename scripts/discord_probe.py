"""Phase 1 feasibility probe: agent-to-agent messaging over Discord's REST API (no Gateway).

    python scripts/discord_probe.py [--env PATH/.env] [--wait-reaction MINUTES]

Needs in the .env (values never printed):
  DISCORD_RUNNER_TOKEN, DISCORD_TEST_TOKEN      two bot tokens (runner = owner's agent, test = stand-in teammate)
  EXPRO_DISCORD_RUNS_CHANNEL, EXPRO_DISCORD_AGENTS_CHANNEL   text channel ids
  EXPRO_DISCORD_GUILD_ID, EXPRO_OWNER_DISCORD_ID           server id, owner's own user id
Prints one PASS/FAIL/INFO line per check and writes probe_result.json next to the .env.
Uses only the standard library (urllib) so teammates need no extra dependency.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

API = "https://discord.com/api/v10"
UA = "DiscordBot (https://github.com/NamDT-146/ML-Experiments-MCP, 0.3) expro-probe"
results: list[dict] = []


def load_env(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def call(token: str, method: str, path: str, body=None, files=None, query: str = ""):
    """Return (status, json_or_text, headers). Retries once on 429 using retry_after."""
    url = API + path + (("?" + query) if query else "")
    headers = {"Authorization": f"Bot {token}", "User-Agent": UA}
    data = None
    if files:
        boundary = uuid.uuid4().hex
        parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
                 f"Content-Type: application/json\r\n\r\n{json.dumps(body or {})}\r\n".encode()]
        for i, (name, blob, ctype) in enumerate(files):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="files[{i}]"; filename="{name}"\r\n'
                         f"Content-Type: {ctype}\r\n\r\n".encode() + blob + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        data = b"".join(parts)
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else None), dict(r.headers)
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                payload = json.loads(raw)
            except Exception:  # noqa: BLE001
                payload = raw.decode(errors="replace")[:300]
            if e.code == 429 and attempt < 2:
                time.sleep(float(payload.get("retry_after", 1.0)) + 0.2)
                continue
            return e.code, payload, dict(e.headers)
    return 429, None, {}


def check(name: str, ok: bool | None, detail: str = "") -> None:
    tag = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    results.append({"check": name, "result": tag, "detail": detail})
    print(f"{tag:4s} {name}" + (f" — {detail}" if detail else ""), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=".expro/.env", help="the .env holding the bot tokens and ids")
    ap.add_argument("--wait-reaction", type=float, default=0.0, help="minutes to wait for the owner's ✅")
    a = ap.parse_args()
    env = Path(a.env)
    load_env(env)
    need = ["DISCORD_RUNNER_TOKEN", "DISCORD_TEST_TOKEN", "EXPRO_DISCORD_RUNS_CHANNEL",
            "EXPRO_DISCORD_AGENTS_CHANNEL", "EXPRO_DISCORD_GUILD_ID"]
    missing = [k for k in need if not os.environ.get(k)]
    if missing:
        sys.exit(f"missing in {env}: {', '.join(missing)}")
    R, T = os.environ["DISCORD_RUNNER_TOKEN"], os.environ["DISCORD_TEST_TOKEN"]
    runs, agents = os.environ["EXPRO_DISCORD_RUNS_CHANNEL"], os.environ["EXPRO_DISCORD_AGENTS_CHANNEL"]
    guild, owner = os.environ["EXPRO_DISCORD_GUILD_ID"], os.environ.get("EXPRO_OWNER_DISCORD_ID", "")
    tag = time.strftime("%H%M%S")

    # 0. identities
    s, me_r, _ = call(R, "GET", "/users/@me")
    s2, me_t, _ = call(T, "GET", "/users/@me")
    check("0 both tokens valid", s == 200 and s2 == 200, f"runner={me_r.get('username') if s == 200 else s}, "
          f"test={me_t.get('username') if s2 == 200 else s2}")
    if s != 200 or s2 != 200:
        return finish(env)
    rid, tid = me_r["id"], me_t["id"]

    # 1. send without any Gateway connection
    s, m1, h = call(T, "POST", f"/channels/{agents}/messages",
                    {"content": f"[probe {tag}] hello from test bot (REST only)", "allowed_mentions": {"parse": []}})
    check("1 send via REST only, no Gateway", s == 200, f"status {s}" + ("" if s == 200 else f" {m1}"))

    # 2. runner reads test bot's message text (needs Message Content on the runner)
    s, msgs, _ = call(R, "GET", f"/channels/{agents}/messages", query="limit=10")
    found = next((m for m in (msgs or []) if isinstance(m, dict) and m.get("author", {}).get("id") == tid), None)
    check("2 bot reads other bot's message text", bool(found and found.get("content")),
          "content visible, author.bot=%s" % (found or {}).get("author", {}).get("bot") if found and found.get("content")
          else f"status {s}; message {'found but content empty → Message Content switch off for runner' if found else 'not found'}")

    # 3. thread per request
    s, m3, _ = call(T, "POST", f"/channels/{runs}/messages",
                    {"content": f"[probe {tag}] run.request (test)", "allowed_mentions": {"parse": []}})
    s, th, _ = call(T, "POST", f"/channels/{runs}/messages/{m3['id']}/threads",
                    {"name": f"probe-{tag}", "auto_archive_duration": 1440}) if s == 200 else (s, None, {})
    check("3a create thread from a message", s in (200, 201), f"status {s}" + ("" if s in (200, 201) else f" {th}"))
    if th and "id" in th:
        thread = th["id"]
        s, _, _ = call(R, "POST", f"/channels/{thread}/messages", {"content": "[probe] run.ack from runner"})
        check("3b other bot posts in the thread", s == 200, f"status {s}")
        s, tmsgs, _ = call(T, "GET", f"/channels/{thread}/messages", query="limit=10")
        check("3c requester reads the reply in the thread", s == 200 and any(
            m.get("author", {}).get("id") == rid and m.get("content") for m in tmsgs or []), f"status {s}")
        s, act, _ = call(R, "GET", f"/guilds/{guild}/threads/active")
        mine = next((t for t in (act or {}).get("threads", []) if t.get("id") == thread), None)
        check("3d list active threads (guild)", mine is not None,
              f"status {s}; thread has last_message_id={bool(mine and mine.get('last_message_id'))}")
        s, _, _ = call(T, "PATCH", f"/channels/{thread}", {"archived": True})
        check("3e creator archives its thread", s == 200, f"status {s}")
        s, amsgs, _ = call(R, "GET", f"/channels/{thread}/messages", query="limit=5")
        check("3f read an archived thread", s == 200 and bool(amsgs), f"status {s}")
        s, _, _ = call(R, "POST", f"/channels/{thread}/messages", {"content": "[probe] post reopens it"})
        s2, tinfo, _ = call(R, "GET", f"/channels/{thread}")
        check("3g posting unarchives", s == 200 and not (tinfo or {}).get("thread_metadata", {}).get("archived", True),
              f"post {s}, archived now={(tinfo or {}).get('thread_metadata', {}).get('archived')}")
        s, arch, _ = call(R, "GET", f"/channels/{runs}/threads/archived/public", query="limit=5")
        check("3h list archived threads", s == 200, f"status {s}")
    else:
        thread = None

    # 4. reactions: bot reaction + owner's ✅
    target = m3["id"] if m3 and "id" in m3 else None
    if target:
        s, _, _ = call(R, "PUT", f"/channels/{runs}/messages/{target}/reactions/%F0%9F%91%80/@me")
        check("4a bot adds a reaction", s == 204, f"status {s}")
        if a.wait_reaction > 0 and owner:
            call(T, "POST", f"/channels/{runs}/messages",
                 {"content": f"<@{owner}> probe: please react ✅ on the message '[probe {tag}] run.request (test)' above",
                  "allowed_mentions": {"users": [owner]}})
            deadline, who = time.time() + a.wait_reaction * 60, []
            while time.time() < deadline:
                s, users, _ = call(R, "GET", f"/channels/{runs}/messages/{target}/reactions/%E2%9C%85")
                who = [u["id"] for u in users or [] if isinstance(u, dict)]
                if who:
                    break
                time.sleep(15)
            check("4b owner's ✅ seen with owner's user id", owner in who,
                  f"reactors={len(who)}, owner among them={owner in who}")
        else:
            check("4b owner's ✅ (skipped: needs EXPRO_OWNER_DISCORD_ID and --wait-reaction 5)", None)

    # 5. idempotent send, size limit, attachment
    nonce = uuid.uuid4().hex[:25]
    body = {"content": f"[probe {tag}] nonce test", "nonce": nonce, "enforce_nonce": True}
    s1, a1, _ = call(T, "POST", f"/channels/{agents}/messages", body)
    s2, a2, _ = call(T, "POST", f"/channels/{agents}/messages", body)
    check("5a duplicate send returns the same message", s1 == 200 and s2 == 200 and a1["id"] == a2["id"],
          f"ids equal={s1 == 200 and s2 == 200 and a1.get('id') == a2.get('id')}")
    s, big, _ = call(T, "POST", f"/channels/{agents}/messages", {"content": "x" * 2001})
    check("5b 2001 characters rejected", s == 400, f"status {s}")
    envelope = json.dumps({"v": "expro/1", "type": "note", "id": tag, "body": {"pad": "y" * 5000}}).encode()
    s, att, _ = call(T, "POST", f"/channels/{agents}/messages", {"content": f"[probe {tag}] json attachment"},
                     files=[("envelope.json", envelope, "application/json")])
    ok = s == 200 and att.get("attachments")
    if ok:
        req = urllib.request.Request(att["attachments"][0]["url"], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            ok = json.loads(r.read())["id"] == tag
    check("5c JSON attachment round trip", bool(ok), f"status {s}")

    # 6. rate limits while polling
    rem = []
    for _ in range(4):
        s, _, h = call(R, "GET", f"/channels/{agents}/messages", query="limit=1")
        rem.append((s, h.get("X-RateLimit-Limit"), h.get("X-RateLimit-Remaining"), h.get("X-RateLimit-Bucket", "")[:8]))
        time.sleep(15)
    check("6 polling every 15 s stays well inside limits", all(r[0] == 200 for r in rem),
          "status/limit/remaining: " + ", ".join(f"{r[0]}/{r[1]}/{r[2]}" for r in rem))
    finish(env)


def finish(env: Path) -> None:
    out = env.parent / "probe_result.json"
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    n = {k: sum(r["result"] == k for r in results) for k in ("PASS", "FAIL", "INFO")}
    print(f"\n{n['PASS']} pass, {n['FAIL']} fail, {n['INFO']} info → {out}")


if __name__ == "__main__":
    main()
