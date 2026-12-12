# ClipForge: rules for every coding agent

## Product goal
Automate short-form clips for streamers:
- **Live capture**: record several Twitch/Kick streams at once, cut into overlapping segment jobs (`clipforge/capture/`).
- **Style presets**: per-category styles and recipes drive layout, captions and audio (`styles/`, `recipes/`, `layout/`).
- **Quality-gate cascade**: cheap hard checks first, then soft checks as strikes. A clip is deleted only after several checks fail (`max_strikes`, default 2). One weak signal never deletes a clip (`quality/gate.py`).
- **Campaign finder**: find paid clipping campaigns, check their rules, route clips to allowed accounts (`campaigns/`, `compliance/`).

Stages talk only through JSON files in the job dir. See `docs/ARCHITECTURE.md`.

## Roles
| Agent | Role |
|---|---|
| Claude (claude.ai chat) | Head/PM: writes tickets and agent prompts. Writes no code. |
| Claude Code | Tech lead: contracts, integration, hard bugs, review and the final merge of every PR |
| Codex | Main builder. Works lane A and lane B tickets as separate parallel tasks. |
| Gemini | Outside research only. Has no repo access. |

## Ownership map (paths under `clipforge/` unless written in full)
| Lane (owner) | May touch |
|---|---|
| A, upstream (Codex) | `capture/`, `intake/`, `ingest/`, `transcribe/` (except `schema.py`), `highlight/` (except `schema.py`), `refine/` |
| B, downstream (Codex) | `reframe/`, `layout/`, `render/`, `edit/`, `audio/`, `styles/`, `quality/`, `compliance/`, `campaigns/`, `platforms/`, `review/`, `server/`, and `campaigns/*.yaml` at the repo root |
| Claude Code | `schemas/`, `common/`, `transcribe/schema.py`, `highlight/schema.py`, `pipeline.py`, `cli.py`, `AGENTS.md`, `CLAUDE.md`, `docs/`, `.github/`, `.claude/`, `scripts/` |
| Anyone | Tests for your own paths (`tests/test_<module>*.py`), plus appends to `docs/progress.md` and `docs/findings.log` |

Lanes are by area. Two tickets may run in parallel only if their allowed paths don't overlap, even when both are in the same lane. Unlisted paths (`recipes/`, `bench.py`, `settings.py`, `doctor.py`, `requirements*.txt`) belong to Claude Code. Ask in the ticket before touching one.

## Contract files change only via a Claude Code PR
Contract files:
- `schemas/*.schema.json`
- `clipforge/common/manifest.py`
- `clipforge/transcribe/schema.py`
- `clipforge/highlight/schema.py`
- the `RefinedClip` and `RefinedSet` classes in `clipforge/refine/refine.py`
- the job-dir file names in `docs/ARCHITECTURE.md`

Contract changes come only from a PR that Claude Code opens, labeled `contract-change`. If your work needs a contract change, stop. Label the ticket `blocked` and describe the change you need.

## Workflow
1. **Ticket**: Claude writes it from `.github/ISSUE_TEMPLATE/ticket.md`, with the owner and lane, allowed paths, files to read and acceptance criteria. It is labeled `ready`.
2. **Build**: the owner labels the ticket `building` and works on a branch named `codex/<issue#>-<slug>` or `claude/<issue#>-<slug>`. The owner touches only the allowed paths.
3. **Review**: the owner opens a PR using the template and labels it `needs-review`. CI (pytest and schema validation) must be green. Claude Code PRs also get a `@codex review` comment, and its findings are answered before merge.
4. **Merge**: Claude Code reviews and merges. Nobody else merges.

## Rules
- Every agent session, Claude Code and each Codex task included, works in its own git worktree. Never switch branches in a shared checkout.
- Tests: `python -m pytest tests/ -q`. Lint: `python -m pyflakes clipforge tests`. Schemas: `python scripts/validate_schemas.py` (needs `jsonschema`).
- Tests run offline on mock engines (`CLIPFORGE_ASR=mock CLIPFORGE_HL=mock CLIPFORGE_DETECTOR=haar`). Never call a paid API, and never download models in tests.
- Every stage is idempotent and checks its own outputs.
- Never read or commit secrets (`.env`, keys, tokens) or video files.
- Record or fetch only channels listed in a joined, unexpired campaign. Nothing posts to social platforms automatically.
- Never edit a test just to make it pass.
- Keep PRs under 400 diff lines.
- Lessons from past mistakes: `docs/LESSONS.md`.
