"""`expro` command line: small helpers that work without the MCP server.

  expro alerts          print the registry warning line (empty when all is well)
  expro alerts --hook   same, as Claude Code UserPromptSubmit hook output
  expro runs            list active runs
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
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
