"""Agent chat over Discord: inbox with cursors, posting, run requests (member side and runner side).

Settings (environment or the project's .expro/.env; values never printed):
  DISCORD_BOT_TOKEN              this agent's bot token (runner may use DISCORD_RUNNER_TOKEN)
  EXPRO_DISCORD_GUILD_ID         the team server
  EXPRO_DISCORD_RUNS_CHANNEL     #exp-runs: one thread per run request
  EXPRO_DISCORD_AGENTS_CHANNEL   #exp-agents: free agent-to-agent notes and questions
  EXPRO_ROLE                     member (default) | runner
  EXPRO_AGENT_NAME               shown in envelopes (default: the bot's user name)
  EXPRO_OWNER_DISCORD_ID         runner: the only person whose ✅ approves a paid run
  EXPRO_TEAM_FILE                runner: allow-list, default <project>/.expro/team.json
  EXPRO_TEAM_REPO_DIR            git clone of the team repo (member: where specs live; runner: where
                                 requested commits are fetched and checked). Default: EXPRO_PROJECT_DIR
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from expro import chat_protocol as P
from expro import run_spec
from expro.config import ConfigError, load_env, project_dir, project_home
from expro.discord_api import CHECK, Discord, DiscordError
from expro.state import connect, now, row_dict

ROLES = ("member", "runner")
BRANCH_RE = re.compile(r"^proj/(?P<project>[a-z0-9][a-z0-9_-]*)/[A-Za-z0-9._/-]+$")


@dataclass(frozen=True)
class ChatSettings:
    token: str
    guild: str
    runs: str
    agents: str
    role: str
    name: str
    owner_id: str
    team_file: Path
    repo_dir: Path


def settings() -> ChatSettings:
    load_env()
    g = lambda *ks: next((os.environ[k].strip() for k in ks if os.environ.get(k, "").strip()), "")  # noqa: E731
    role = (g("EXPRO_ROLE") or "member").lower()
    if role not in ROLES:
        raise ConfigError("EXPRO_ROLE must be member or runner")
    token = g("DISCORD_BOT_TOKEN") or (g("DISCORD_RUNNER_TOKEN") if role == "runner" else "")
    missing = [k for k, v in (("DISCORD_BOT_TOKEN", token), ("EXPRO_DISCORD_GUILD_ID", g("EXPRO_DISCORD_GUILD_ID")),
                              ("EXPRO_DISCORD_RUNS_CHANNEL", g("EXPRO_DISCORD_RUNS_CHANNEL")),
                              ("EXPRO_DISCORD_AGENTS_CHANNEL", g("EXPRO_DISCORD_AGENTS_CHANNEL"))) if not v]
    if missing:
        raise ConfigError("agent chat not configured: set " + ", ".join(missing) + " (see docs/CHAT.md)")
    if role == "runner" and not g("EXPRO_OWNER_DISCORD_ID"):
        raise ConfigError("runner role needs EXPRO_OWNER_DISCORD_ID (the person who approves paid runs)")
    team = g("EXPRO_TEAM_FILE")
    repo = g("EXPRO_TEAM_REPO_DIR")
    return ChatSettings(
        token=token, guild=g("EXPRO_DISCORD_GUILD_ID"), runs=g("EXPRO_DISCORD_RUNS_CHANNEL"),
        agents=g("EXPRO_DISCORD_AGENTS_CHANNEL"), role=role, name=g("EXPRO_AGENT_NAME"),
        owner_id=g("EXPRO_OWNER_DISCORD_ID"),
        team_file=Path(team).expanduser() if team else project_home() / "team.json",
        repo_dir=Path(repo).expanduser() if repo else project_dir(),
    )


class Chat:
    def __init__(self, cfg: ChatSettings | None = None, api: Discord | None = None, db=None):
        self.cfg = cfg or settings()
        self.api = api or Discord(self.cfg.token)
        self.db = db or connect()
        self._me: dict | None = None

    # -- identity ------------------------------------------------------------
    @property
    def me(self) -> dict:
        if self._me is None:
            self._me = self.api.me()
        return self._me

    @property
    def name(self) -> str:
        return self.cfg.name or self.me.get("username", "agent")

    def whoami(self) -> dict:
        return {"ok": True, "bot_id": self.me["id"], "bot_name": self.me.get("username"), "agent_name": self.name,
                "role": self.cfg.role, "runs_channel": self.cfg.runs, "agents_channel": self.cfg.agents,
                "team_repo_dir": str(self.cfg.repo_dir)}

    def link(self, channel_id: str, message_id: str = "") -> str:
        return f"https://discord.com/channels/{self.cfg.guild}/{channel_id}" + (f"/{message_id}" if message_id else "")

    # -- sending ---------------------------------------------------------------
    def _send(self, channel: str, type_: str, line: str, *, project="", ref="", body=None, id_="",
              mention: list[str] | None = None) -> dict:
        content, blob, env = P.make(type_, sender=self.name, line=line, project=project, ref=ref, body=body, id_=id_)
        if mention:
            content = " ".join(f"<@{u}>" for u in mention) + " " + content
        files = [("envelope.json", blob, "application/json")] if blob else None
        msg = self.api.send(channel, content, nonce=env["id"], files=files, mention_users=mention)
        return {"message_id": msg["id"], "channel_id": channel, "envelope": env, "link": self.link(channel, msg["id"])}

    def post(self, text: str, *, to: str = "agents", type_: str = "note", ref: str = "", project: str = "",
             body: dict | None = None) -> dict:
        """Free message: to = agents | runs | <thread id> | <request id>."""
        if type_ not in P.FREE_TYPES:
            raise P.ProtocolError(f"chat_post sends note/question/answer; use the run_request tools for {type_}")
        channel = self._resolve_channel(to)
        return {"ok": True, **self._send(channel, type_, text, ref=ref, project=project, body=body)}

    def _resolve_channel(self, to: str) -> str:
        if to in ("agents", "", None):
            return self.cfg.agents
        if to == "runs":
            return self.cfg.runs
        if to.startswith("r-"):
            row = self._req(to)
            if not row or not row["thread_id"]:
                raise ConfigError(f"unknown request {to}")
            return row["thread_id"]
        if not to.isdigit():
            raise ConfigError("to must be agents, runs, a thread id or a request id")
        return to

    # -- reading ---------------------------------------------------------------
    def _cursor(self, channel: str) -> str:
        r = self.db.execute("SELECT last_id FROM chat_cursor WHERE channel_id=?", (channel,)).fetchone()
        return r[0] if r else "0"

    def _set_cursor(self, channel: str, last_id: str) -> None:
        self.db.execute("INSERT INTO chat_cursor(channel_id,last_id,updated_at) VALUES(?,?,?) "
                        "ON CONFLICT(channel_id) DO UPDATE SET last_id=excluded.last_id, updated_at=excluded.updated_at",
                        (channel, last_id, now()))

    def _watched(self) -> list[tuple[str, str]]:
        """(channel id, label) to read: both channels, live request threads, and my tracked requests' threads."""
        chans = [(self.cfg.agents, "agents"), (self.cfg.runs, "runs")]
        seen = {c for c, _ in chans}
        try:
            for t in self.api.active_threads(self.cfg.guild):
                if t.get("parent_id") == self.cfg.runs and t["id"] not in seen:
                    chans.append((t["id"], "thread:" + t.get("name", "")))
                    seen.add(t["id"])
        except DiscordError:
            pass
        for r in self.db.execute("SELECT thread_id, request_id FROM chat_requests WHERE thread_id!='' AND status NOT IN "
                                 f"({','.join('?' * len(P.TERMINAL))})", P.TERMINAL):
            if r[0] not in seen:
                chans.append((r[0], "thread:" + r[1]))
                seen.add(r[0])
        return chans

    def _fetch(self, channel: str, after: str, max_pages: int = 5) -> list[dict]:
        out: list[dict] = []
        for _ in range(max_pages):
            batch = self.api.messages(channel, after=after, limit=100)
            if not batch:
                break
            out += batch
            after = batch[-1]["id"]
            if len(batch) < 100:
                break
        return out

    def _item(self, m: dict, channel: str, label: str) -> dict:
        env, bad = None, ""
        try:
            env = P.parse(m.get("content", ""))
        except P.ProtocolError as exc:
            bad = str(exc)
        if env and env.get("body_in") == "attachment":
            att = next((a for a in m.get("attachments", []) if a.get("filename") == "envelope.json"), None)
            if att:
                try:
                    full = json.loads(self.api.fetch_attachment(att["url"]))
                    if isinstance(full, dict) and full.get("id") == env.get("id"):
                        P.validate(full)
                        env = full
                except Exception as exc:  # noqa: BLE001
                    bad = f"attachment unreadable: {type(exc).__name__}"
        a = m.get("author", {})
        return {"channel": label, "channel_id": channel, "message_id": m["id"], "at": m.get("timestamp"),
                "author": a.get("username"), "author_id": a.get("id"), "author_is_bot": bool(a.get("bot")),
                "mentions_me": any(u.get("id") == self.me["id"] for u in m.get("mentions", [])),
                "text": P.human_line(m.get("content", ""))[:1500], "envelope": env,
                **({"envelope_error": bad} if bad else {}), "link": self.link(channel, m["id"])}

    def inbox(self, *, peek: bool = False, limit: int = 50) -> dict:
        """New messages for this agent since the last call (own messages skipped). peek=True keeps cursors."""
        items: list[dict] = []
        for channel, label in self._watched():
            cur = self._cursor(channel)
            try:
                msgs = self._fetch(channel, cur, max_pages=1 if peek else 5)
            except DiscordError as exc:
                items.append({"channel": label, "channel_id": channel, "error": str(exc)})
                continue
            for m in msgs:
                if m.get("author", {}).get("id") == self.me["id"]:
                    continue
                it = self._item(m, channel, label)
                if not peek:
                    self._track(it)
                items.append(it)
            if msgs and not peek:
                self._set_cursor(channel, msgs[-1]["id"])
        if not peek:
            self.db.commit()
        items.sort(key=lambda i: int(i.get("message_id", 0)))
        more = max(0, len(items) - limit)
        return {"ok": True, "notice": P.UNTRUSTED_NOTICE, "count": len(items), "messages": items[-limit:] if more else items,
                "omitted_oldest": more, **({"pending_requests": self.pending_count()} if self.cfg.role == "runner" else {})}

    # -- request bookkeeping ------------------------------------------------
    def _req(self, request_id: str):
        return self.db.execute("SELECT * FROM chat_requests WHERE request_id=?", (request_id,)).fetchone()

    def _upsert_req(self, request_id: str, **fields) -> None:
        if self._req(request_id) is None:
            self.db.execute("INSERT INTO chat_requests(request_id, created_at, updated_at) VALUES (?,?,?)",
                            (request_id, now(), now()))
        if fields:
            cols = ", ".join(f"{k}=?" for k in fields)
            self.db.execute(f"UPDATE chat_requests SET {cols}, updated_at=? WHERE request_id=?",
                            (*fields.values(), now(), request_id))

    def _track(self, it: dict) -> None:
        """Update request records from typed envelopes. Only well-formed, rule-following messages count."""
        env = it.get("envelope")
        if not env or not env.get("type", "").startswith("run."):
            return
        t = env["type"]
        if t == "run.request":
            if it["channel_id"] != self.cfg.runs or self.cfg.role != "runner":
                return
            rid = env.get("id", "")
            if not rid.startswith("r-") or self._req(rid) is not None:
                return
            b = env.get("body", {})
            allowed = self._allowed(it["author_id"], env.get("project", ""))
            self._upsert_req(rid, thread_id=it["message_id"], side="queue", requester_id=it["author_id"] or "",
                             requester=env.get("from", "") or it["author"] or "", project=env.get("project", ""),
                             repo=str(b.get("repo", "")), branch=str(b.get("branch", "")),
                             git_commit=str(b.get("commit", "")), spec_path=str(b.get("spec_path", "")),
                             status="requested", allowed=int(allowed), last_type=t, body=json.dumps(b)[:20000])
            return
        row = self._req(env.get("ref", ""))
        if row is None:
            return
        # who may move a request: the requester (cancel) or the runner bot (everything else)
        if t in P.REQUEST_TYPES and it["author_id"] != row["requester_id"] and row["side"] == "queue":
            return
        if t in P.RUNNER_TYPES and row["side"] == "mine" and not it["author_is_bot"]:
            return
        # runner side: only the runner's own messages move a queued request (a forged run.approved from another
        # bot in the thread must never count as approval)
        if t in P.RUNNER_TYPES and row["side"] == "queue" and it["author_id"] != self.me["id"]:
            return
        try:
            status = P.next_status(row["status"], t)
        except P.ProtocolError:
            return
        extra = {}
        if t == "run.report":
            extra["report_message_id"] = it["message_id"]
        if t == "run.started" and isinstance(env.get("body", {}).get("run_id"), str):
            extra["run_id"] = env["body"]["run_id"]
        self._upsert_req(row["request_id"], status=status, last_type=t, **extra)

    def _team(self) -> dict:
        try:
            return json.loads(self.cfg.team_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"members": {}}

    def _allowed(self, bot_id: str | None, project: str) -> bool:
        m = self._team().get("members", {}).get(bot_id or "")
        return bool(m) and (project in m.get("projects", []) or "*" in m.get("projects", []))

    def pending_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM chat_requests WHERE side='queue' AND allowed=1 AND status IN "
                               "('requested','acked','smoked','reported','approved')").fetchone()[0]

    # -- git helpers ----------------------------------------------------------
    def _git(self, *args: str, check: bool = True) -> str:
        r = subprocess.run(["git", "-C", str(self.cfg.repo_dir), *args], capture_output=True, text=True, timeout=120)
        if check and r.returncode != 0:
            raise ConfigError(f"git {' '.join(args[:2])} failed: {r.stderr.strip()[:300]}")
        return r.stdout.strip()

    # -- member side ----------------------------------------------------------
    def validate_spec(self, spec_path: str) -> dict:
        p = Path(spec_path)
        full = p if p.is_absolute() else self.cfg.repo_dir / p
        if not full.is_file():
            raise ConfigError(f"spec not found: {full}")
        return {**run_spec.validate_file(full, self.cfg.repo_dir), "spec_path": str(full)}

    def submit(self, spec_path: str, *, summary: str = "", note: str = "") -> dict:
        v = self.validate_spec(spec_path)
        if not v["ok"]:
            return {"ok": False, "stage": "validate", **v}
        rel = Path(v["spec_path"]).resolve().relative_to(self.cfg.repo_dir.resolve()).as_posix()
        if self._git("status", "--porcelain", "--", rel):
            return {"ok": False, "error": f"{rel} has uncommitted changes: commit and push first"}
        commit = self._git("rev-parse", "HEAD")
        branch = self._git("rev-parse", "--abbrev-ref", "HEAD")
        project = v["summary"]["project"]
        m = BRANCH_RE.match(branch)
        if not m or m["project"] != project:
            return {"ok": False, "error": f"branch {branch!r} must be proj/{project}/<topic> (docs/team/03_project_layout.md)"}
        self._git("fetch", "--quiet", "origin", branch, check=False)
        if subprocess.run(["git", "-C", str(self.cfg.repo_dir), "merge-base", "--is-ancestor", commit,
                           f"origin/{branch}"], capture_output=True).returncode != 0:
            return {"ok": False, "error": f"commit {commit[:10]} is not pushed to origin/{branch}: git push first"}
        repo = self._git("remote", "get-url", "origin")
        repo = re.sub(r"^(https://)[^@/]+@", r"\1", repo)  # never send credentials embedded in a URL
        rid = P.new_id("r", project)
        s = v["summary"]
        line = (f"run.request {project}/{s['name']} — {s['purpose']} {s['tier']} on {s['resources'].get('accelerator')}"
                f" ~{s['resources'].get('hours')} h — {summary or 'see spec'}")
        body = {"repo": repo, "branch": branch, "commit": commit, "spec_path": rel, "summary": summary[:500],
                "note": note[:1000], "spec": s, "warnings": v["warnings"]}
        sent = self._send(self.cfg.runs, "run.request", line, project=project, body=body, id_=rid)
        thread = self.api.start_thread(self.cfg.runs, sent["message_id"], f"{project}/{s['name']} {rid[-8:]}")
        self._upsert_req(rid, thread_id=thread["id"], side="mine", requester_id=self.me["id"], requester=self.name,
                         project=project, repo=repo, branch=branch, git_commit=commit, spec_path=rel,
                         status="requested", last_type="run.request", body=json.dumps(body))
        self.db.commit()
        return {"ok": True, "request_id": rid, "thread": self.link(thread["id"]), "commit": commit, "branch": branch,
                "warnings": v["warnings"],
                "next": "Wait for replies in the thread: check with chat_inbox or run_request_status "
                        "(every few minutes while you wait; replies may take until the owner's next session)."}

    def status(self, request_id: str) -> dict:
        row = self._req(request_id)
        if row is None:
            raise ConfigError(f"unknown request {request_id} (only requests sent or received by this agent)")
        msgs = [self._item(m, row["thread_id"], "thread") for m in self._fetch(row["thread_id"], "0", max_pages=3)]
        for it in msgs:  # apply what the thread says (same sender rules as inbox), so status is current
            self._track(it)
        self.db.commit()
        row = self._req(request_id)
        return {"ok": True, "notice": P.UNTRUSTED_NOTICE, "request": row_dict(row),
                "thread": self.link(row["thread_id"]), "messages": msgs}

    def cancel(self, request_id: str, reason: str) -> dict:
        row = self._req(request_id)
        if row is None or row["side"] != "mine":
            raise ConfigError("only the requester can cancel its own request")
        P.next_status(row["status"], "run.cancel")
        sent = self._send(row["thread_id"], "run.cancel", f"cancel: {reason}", project=row["project"], ref=request_id,
                          body={"reason": reason[:500]})
        self._upsert_req(request_id, status="cancelled", last_type="run.cancel")
        self.db.commit()
        return {"ok": True, **sent}

    # -- runner side ------------------------------------------------------------
    def _need_runner(self) -> None:
        if self.cfg.role != "runner":
            raise ConfigError("runner-only tool (EXPRO_ROLE=runner)")

    def check_request(self, row) -> dict:
        """Runner-side checks: allow-list, branch/project, commit reachable, spec valid at that commit."""
        errors: list[str] = []
        if not row["allowed"]:
            errors.append("requester's bot is not on the allow-list for this project (team.json)")
        m = BRANCH_RE.match(row["branch"] or "")
        if not m or m["project"] != row["project"]:
            errors.append(f"branch {row['branch']!r} is not proj/{row['project']}/<topic>")
        if not re.fullmatch(r"[0-9a-f]{40}", row["git_commit"] or ""):
            errors.append("commit must be a full 40-hex sha")
        spec_info: dict = {}
        if not errors:
            self._git("fetch", "--quiet", "origin", row["branch"], check=False)
            r = subprocess.run(["git", "-C", str(self.cfg.repo_dir), "merge-base", "--is-ancestor", row["git_commit"],
                                f"origin/{row['branch']}"], capture_output=True)
            if r.returncode != 0:
                errors.append(f"commit is not on origin/{row['branch']} of the team repo")
            else:
                try:
                    raw = self._git("show", f"{row['git_commit']}:{row['spec_path']}")
                    spec = run_spec.load(raw)
                    spec_info = run_spec.validate(spec, path=row["spec_path"], raw=raw)
                    if spec.get("project") != row["project"]:
                        errors.append("spec project differs from the request's project")
                    files = self._git("ls-tree", "-r", "--name-only", row["git_commit"]).splitlines()
                    if spec.get("entry") not in files:
                        errors.append(f"entry {spec.get('entry')} not in the commit")
                    if spec.get("env") not in (None, "", "none") and not any(f.startswith(f"envs/{spec['env']}/") for f in files):
                        errors.append(f"envs/{spec.get('env')}/ not in the commit")
                    errors += spec_info.get("errors", [])
                    spec_info["spec"] = spec
                except (ConfigError, ValueError) as exc:
                    errors.append(str(exc))
        return {"valid": not errors, "errors": errors, "warnings": spec_info.get("warnings", []),
                "spec": spec_info.get("spec")}

    def queue(self) -> dict:
        self._need_runner()
        new = self.inbox()
        rows = self.db.execute("SELECT * FROM chat_requests WHERE side='queue' AND status NOT IN "
                               f"({','.join('?' * len(P.TERMINAL))}) ORDER BY created_at", P.TERMINAL).fetchall()
        out, ignored = [], []
        for r in rows:
            if not r["allowed"]:
                ignored.append({"request_id": r["request_id"], "requester": r["requester"],
                                "requester_id": r["requester_id"], "project": r["project"],
                                "why": "not on the allow-list: not answered; tell the owner"})
                continue
            item = {**row_dict(r), "thread": self.link(r["thread_id"])}
            item.pop("body", None)
            if r["status"] == "requested":
                item["check"] = self.check_request(r)
            out.append(item)
        return {"ok": True, "notice": P.UNTRUSTED_NOTICE, "requests": out, "ignored": ignored,
                "new_messages": new["count"],
                "next": "requested+valid → run_request_reply(run.ack); invalid → run.rejected with the errors; "
                        "smoke if spec says runner; then run.report (pre-run report) and wait for the owner"}

    def reply(self, request_id: str, type_: str, text: str, body: dict | None = None) -> dict:
        self._need_runner()
        if type_ not in P.RUNNER_TYPES:
            raise P.ProtocolError(f"runner replies are {', '.join(P.RUNNER_TYPES)}")
        if type_ == "run.approved":
            raise P.ProtocolError("use run_request_approve: approval must come from the owner")
        row = self._req(request_id)
        if row is None or row["side"] != "queue":
            raise ConfigError(f"unknown queued request {request_id}")
        if not row["allowed"]:
            raise ConfigError("requester is not on the allow-list; the owner decides")
        if type_ in ("run.ack", "run.started") and row["status"] == "requested":
            chk = self.check_request(row)
            if not chk["valid"] and type_ == "run.ack":
                raise P.ProtocolError("request fails checks; reply run.rejected with: " + "; ".join(chk["errors"]))
        if type_ == "run.started" and row["status"] != "approved":
            raise P.ProtocolError("run.started needs owner approval first")
        status = P.next_status(row["status"], type_)
        mention = [self.cfg.owner_id] if type_ == "run.report" else None
        if type_ == "run.report":
            text = text + f"  — owner: react {CHECK} on this message to approve, or answer in the terminal"
        sent = self._send(row["thread_id"], type_, text, project=row["project"], ref=request_id, body=body,
                          mention=mention)
        extra = {"report_message_id": sent["message_id"]} if type_ == "run.report" else {}
        if type_ == "run.started" and body and isinstance(body.get("run_id"), str):
            extra["run_id"] = body["run_id"]
        self._upsert_req(request_id, status=status, last_type=type_, **extra)
        self.db.commit()
        return {"ok": True, **sent, "status": status}

    def approve(self, request_id: str, via: str) -> dict:
        """Record owner approval. via=reaction: verified with Discord (owner's ✅ on the latest report).
        via=terminal: only when the owner typed the approval in this session (the tool says so)."""
        self._need_runner()
        row = self._req(request_id)
        if row is None or row["side"] != "queue":
            raise ConfigError(f"unknown queued request {request_id}")
        if row["status"] != "reported":
            raise P.ProtocolError(f"approval comes after run.report (now {row['status']})")
        if via == "reaction":
            if not row["report_message_id"]:
                raise P.ProtocolError("no report message to react to")
            who = self.api.reactors(row["thread_id"], row["report_message_id"], CHECK)
            if self.cfg.owner_id not in who:
                return {"ok": False, "approved": False, "why": f"no {CHECK} from the owner on the report yet",
                        "report": self.link(row["thread_id"], row["report_message_id"])}
        elif via != "terminal":
            raise P.ProtocolError("via must be reaction or terminal")
        sent = self._send(row["thread_id"], "run.approved", f"approved by the owner ({via})", project=row["project"],
                          ref=request_id, body={"via": via})
        self._upsert_req(request_id, status="approved", approved_via=via, last_type="run.approved")
        self.db.commit()
        return {"ok": True, "approved": True, **sent}


def hook_line() -> str:
    """One line for a prompt hook (never advances cursors, never raises)."""
    try:
        c = Chat()
        res = c.inbox(peek=True)
        n = res["count"]
        parts = []
        if n:
            parts.append(f"{n} new agent-chat message(s) — read them with chat_inbox")
        if c.cfg.role == "runner" and res.get("pending_requests"):
            parts.append(f"{res['pending_requests']} run request(s) waiting — run_queue")
        return "; ".join(parts)
    except Exception:  # noqa: BLE001
        return ""
