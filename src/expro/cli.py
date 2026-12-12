"""`expro` command line: small helpers that work without the MCP server.

  expro alerts          print the registry warning line (empty when all is well)
  expro alerts --hook   same, as Claude Code UserPromptSubmit hook output
  expro runs            list active runs
  expro chat doctor     check the Discord bot setup (token, channels, Message Content, permissions)
  expro chat inbox      print new chat messages (advances the cursor); --hook: one-line prompt-hook summary
  expro chat watch [--timeout S] [--interval S]
                        wait until something new arrives for this agent (exit 0) or time out (exit 1);
                        for agents without push: run it in the background / a loop while waiting for a reply
  expro chat validate <spec.yaml>   check a run spec (same rules as the runner and the repo CI)
"""
from __future__ import annotations

import json
import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "alerts"
    if cmd == "alerts":
        from expro.runs import alerts

        try:
            text = alerts()
        except Exception as exc:  # a hook must never block the user's prompt
            text = f"expro alerts unavailable: {type(exc).__name__}"
        if "--hook" in argv:
            if text:
                print(json.dumps({"hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": text + " — put this warning at the top of the answer until the user decides.",
                }}))
            return 0
        if text:
            print(text)
        return 0
    if cmd == "runs":
        from expro.runs import list_runs

        for r in list_runs(active_only=True)["runs"]:
            print(f"{r['run_id']}  {r['status']}  {r['spec']}  {r['runtime']}")
        return 0
    if cmd == "chat":
        return chat_cmd(argv[1:])
    print(__doc__)
    return 2


def chat_cmd(argv: list[str]) -> int:
    sub = argv[0] if argv else "doctor"
    if sub == "validate":
        from pathlib import Path

        from expro.run_spec import validate_file

        if len(argv) < 2:
            print("usage: expro chat validate <spec.yaml> [--repo DIR]")
            return 2
        repo = Path(argv[argv.index("--repo") + 1]) if "--repo" in argv else None
        res = validate_file(Path(argv[1]), repo)
        print(json.dumps(res, indent=1, default=str))
        return 0 if res["ok"] else 1
    if sub == "inbox" and "--hook" in argv:
        from expro.chat import hook_line

        text = hook_line()
        if text:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                                                     "additionalContext": "expro chat: " + text}}))
        return 0
    from expro.chat import Chat

    try:
        c = Chat()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL settings: {exc}")
        return 1
    if sub == "doctor":
        return doctor(c)
    if sub == "inbox":
        res = c.inbox()
        print(res["notice"])
        for m in res["messages"]:
            env = m.get("envelope") or {}
            print(f"[{m.get('channel')}] {m.get('author')}: {env.get('type', '')} {m.get('text', m.get('error', ''))[:300]}")
        return 0
    if sub == "watch":
        import time

        timeout = float(argv[argv.index("--timeout") + 1]) if "--timeout" in argv else 600
        every = max(15.0, float(argv[argv.index("--interval") + 1]) if "--interval" in argv else 30)
        end = time.time() + timeout
        while time.time() < end:
            res = c.inbox(peek=True)
            if res["count"]:
                print(f"{res['count']} new message(s): read them with chat_inbox / run_request_status")
                return 0
            time.sleep(every)
        print("nothing new")
        return 1
    print(__doc__)
    return 2


def doctor(c) -> int:
    from expro.discord_api import DiscordError

    ok = True

    def line(good, what, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"{'PASS' if good else 'FAIL'} {what}" + (f" — {detail}" if detail else ""))

    try:
        me = c.me
        line(True, "bot token", f"bot {me.get('username')} ({c.cfg.role})")
    except DiscordError as exc:
        line(False, "bot token", str(exc))
        return 1
    for cid, label in ((c.cfg.runs, "#exp-runs"), (c.cfg.agents, "#exp-agents")):
        try:
            ch = c.api.channel(cid)
            msgs = c.api.messages(cid, limit=20)
            line(True, f"read {label}", f"#{ch.get('name')}")
            others = [m for m in msgs if m["author"]["id"] != me["id"]]
            empty = [m for m in others if not m.get("content") and not m.get("attachments") and not m.get("embeds")]
            if others:
                line(not empty, f"Message Content in {label}",
                     "other agents' text visible" if not empty else
                     "messages arrive empty: switch on Message Content Intent (Developer Portal > Bot)")
        except DiscordError as exc:
            line(False, f"read {label}", f"{exc} — is the bot invited with permissions 309237763136 and can it see the channel?")
    if c.cfg.role == "runner":
        line(c.cfg.team_file.is_file(), "team allow-list", str(c.cfg.team_file))
    line((c.cfg.repo_dir / ".git").exists(), "team repo clone", str(c.cfg.repo_dir))
    print("all good" if ok else "fix the FAIL lines (docs/CHAT.md)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
