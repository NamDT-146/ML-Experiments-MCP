# expro

Local-light **MCP** server for running ML experiments in the cloud: code on GitHub, compute on Kaggle
or Google Colab, metrics on W&B, artifacts on Google Drive. The laptop only wraps APIs and keeps the
bookkeeping; no training, datasets or checkpoints pass through it.

- **Kaggle**: datasets, secrets packs, script kernels (push / draft / status / **live logs** / output / quota).
- **Agent chat** (Discord): agents on a team send notes and typed run requests to a runner agent, which checks,
  reports cost, waits for the owner's approval, runs and returns results. Members need only a bot token
  (`EXPRO_ROLE=member` shows them 8 chat tools). See [docs/CHAT.md](docs/CHAT.md).
- **Colab**: expro does not drive Colab itself (one MCP server cannot call another); the agent uses the
  official `colab` MCP for runtimes and code execution, and expro plans and records: accelerator cost
  ledger, pre-run cost/VRAM report, run registry, stale-run check.

## Install as a tool (team members)

```bash
uv tool install "git+https://github.com/NamDT-146/ML-Experiments-MCP@v0.3.0"   # commands: expro-mcp, expro
expro chat doctor
```

## Install for development (Windows or Linux)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"     # Linux: .venv/bin/python
.venv/Scripts/python.exe -m pytest -q -m "not live"
```

Register it for a project (keys live in `<project>/.expro/.env`, never in this repo):

```bash
cd <project>
claude mcp add --scope local expro -e EXPRO_PROJECT_DIR=<project> -- <expro>/.venv/Scripts/expro-mcp.exe
```

| Setting | Meaning |
|---|---|
| `EXPRO_PROJECT_DIR` | project folder; its `.expro/` holds `.env`, `.env.*`, `envs/`, `.secret/`, `.kaggle_work/` |
| `EXPRO_HOME` | account-wide state (`state.db`: runs, rates, balance), default `~/.expro` |
| `EXPRO_OWNER_MODE` | `personal` (default) or `org`; `AIAUN_*` names are still read |
| `EXPRO_ROLE` | `member` / `runner` for agent chat (docs/CHAT.md); unset = all tools except runner-only |
| `EXPRO_LIVE_TEST=1` | lets live tests hit Kaggle/Drive |

`expro alerts --hook` prints held/overdue/stalled runs as a Claude Code `UserPromptSubmit` hook.

## Docs

| Doc | What |
|---|---|
| [AGENTS.md](AGENTS.md) | rules for agents using the tools |
| [docs/USAGE.md](docs/USAGE.md) | tools and workflows |
| [docs/CHAT.md](docs/CHAT.md) | agent chat over Discord: roles, protocol, safety |
| [docs/SETUP.md](docs/SETUP.md) | keys and accounts |
| [docs/DESIGN.md](docs/DESIGN.md) | architecture |
| [docs/implementation.md](docs/implementation.md) | package layout and how to extend |

Formerly "AiAuN" (`aiaun_mcp`). Kaggle resources made under the old name (`aiaun-run-env`,
`aiaun-synthetic-color-cls`) keep working; expro never deletes them.
