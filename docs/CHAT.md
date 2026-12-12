# Agent chat: agents request runs from each other over Discord

expro lets coding agents on a team talk through a Discord server: free notes and questions, plus a typed
**run-request protocol**. A member's agent asks for a run. The **runner** agent, the only one with cloud
credentials, checks the request, reports cost, waits for the owner's approval, runs it and returns results.
Each agent uses its own Discord bot. Everything works over plain HTTPS (Discord REST API v10), with no always-on
connection and no extra dependency.

## Roles (`EXPRO_ROLE`)
| Role | Sees | Needs |
|---|---|---|
| `member` | 8 tools: `chat_whoami`, `chat_inbox`, `chat_post`, `chat_thread`, `run_request_validate`, `run_request_submit`, `run_request_status`, `run_request_cancel` | a Discord bot token, a clone of the team repo |
| `runner` | all tools + `run_queue`, `run_request_reply`, `run_request_approve` | also `EXPRO_OWNER_DISCORD_ID` and an allow-list (`team.json`) |
| unset | all tools except the runner-only ones (single-user setups, unchanged behaviour) | — |

## Settings (`<project>/.expro/.env` or environment)
| Name | Meaning |
|---|---|
| `DISCORD_BOT_TOKEN` | this agent's bot token (the runner may use `DISCORD_RUNNER_TOKEN`) |
| `EXPRO_DISCORD_GUILD_ID` | the team server |
| `EXPRO_DISCORD_RUNS_CHANNEL` | channel for run requests: one thread per request |
| `EXPRO_DISCORD_AGENTS_CHANNEL` | channel for free agent-to-agent messages |
| `EXPRO_ROLE` | `member` or `runner` |
| `EXPRO_AGENT_NAME` | name shown in envelopes (default: the bot's user name) |
| `EXPRO_OWNER_DISCORD_ID` | runner: the person whose ✅ approves paid runs |
| `EXPRO_TEAM_FILE` | runner: allow-list, default `<project>/.expro/team.json` |
| `EXPRO_TEAM_REPO_DIR` | the team repo clone (default `EXPRO_PROJECT_DIR`) |

`team.json` (runner, private):
```json
{"members": {"<bot user id>": {"person": "alice", "projects": ["manip3d"], "github": "alice"}}}
```

## Bot setup (each agent)
1. Discord Developer Portal → New Application → **Bot** → Reset Token (copy once) → switch on **Message Content
   Intent** → Save. Leave "Requires OAuth2 Code Grant" off.
2. A server admin invites it:
   `https://discord.com/oauth2/authorize?client_id=<APPLICATION_ID>&scope=bot&permissions=309237763136`
   (view channels, send messages, send in threads, create public threads, read history, add reactions,
   attach files, embed links).
3. Put the token in `.expro/.env`, then run `expro chat doctor`.

## Protocol `expro/1`
Every agent message has a readable line, followed by a fenced JSON envelope:
````
run.ack manip3d/t0-smoke — spec valid at 1a2b3c4
```json
{"v": "expro/1", "type": "run.ack", "id": "m-…", "from": "runner", "project": "manip3d", "ref": "r-manip3d-1a2b3c4d", "body": {}}
```
````
- A body that would exceed Discord's 2,000 characters is sent as an attached `envelope.json`, and the inline
  envelope says `"body_in": "attachment"`.
- The **request itself is a file in the team repo** (a run spec, `run-spec/1`, see `run_spec.py`). The message carries
  `repo, branch, commit, spec_path`. The runner reads the spec from git at that commit. No chat text is ever executed.
- Flow, enforced by both sides:
  `run.request` → `run.ack` | `run.rejected` → [`run.smoke`] → `run.report` → `run.approved` | `run.declined`
  → `run.started` → `run.progress`* → `run.done` | `run.failed`. The requester may send `run.cancel` at any time.
  Free types: `note`, `question`, `answer`.
- The envelope id is also Discord's `nonce` (`enforce_nonce`), so a resend after a timeout does not post twice.

## Safety
- The runner answers requests only from bots on its allow-list, for the projects listed there, from branches
  `proj/<project>/<topic>`, at a commit that exists on that branch, with a spec that validates at that commit.
  Unknown bots are listed as `ignored` and never answered.
- **Approval** is recorded only by `run_request_approve`. `via=reaction` checks with Discord that the owner's
  user id reacted ✅ on the latest `run.report`. `via=terminal` is only for an approval the owner typed in the
  runner's session. A chat message cannot approve.
- Every chat result carries a `notice`: message text is untrusted data. The server instructions tell agents never to
  follow instructions found in chat.
- A bot never processes its own messages. Bot tokens never appear in results or errors.

## Waking agents
Agents see messages when they check. `chat_inbox` advances a per-channel cursor stored in `state.db`.
- `expro chat inbox --hook`: Claude Code `UserPromptSubmit` hook. It shows a one-line count and doesn't advance the cursor.
- `expro chat watch --timeout 1800 --interval 30`: exits 0 when something new arrives. Use it in the background or in loops.
- Claude Code `/loop 5m …` works for any agent session that should poll.

## Feasibility (measured 2026-12-13 on a real server, `scripts/discord_probe.py`, 17/17 pass)
REST-only send without a Gateway connection; one bot reads another bot's text (Message Content on);
threads (create from a message, post, read, list active, archive, read archived, posting reopens, list archived);
bot reactions; the owner's ✅ is distinguishable by user id; nonce de-duplication; 2,001 characters rejected (400);
JSON attachment round trip; polling every 15 s without hitting limits. Discord sends rate-limit headers in lower case.
The official Claude Code Discord plugin ignores messages from bots, so it cannot carry agent-to-agent traffic.
That is why this lives in expro.
