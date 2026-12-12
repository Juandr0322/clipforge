<!-- Save as `~/.codex/prompts/ticket.md`; run `/prompts:ticket 12` (Codex substitutes `$1`). -->
Work on ticket #$1 as the **Codex** agent (lane A or lane B, as the issue says).

1. Read `AGENTS.md`. Follow its rules and the ownership map for your lane.
2. Read the Current Focus issue: `gh issue list --state open --search 'in:title "Current Focus"'`, then `gh issue view <its number>`. If ticket #$1 is on its "Don't touch" list, stop and say so.
3. Read issue #$1: `gh issue view $1`. Then read only the files in its **Context pack**. If you need anything else, ask in a comment on the issue.
4. If the owner lane is not `codex (lane A)` or `codex (lane B)`, the issue is not labeled `ready`, or the work needs a contract file (see AGENTS.md), stop. Run `gh issue edit $1 --add-label blocked` and comment why.
5. Run `gh issue edit $1 --remove-label ready --add-label building`. Create a branch `codex/$1-<short-slug>` from the current base.
6. Change only files under the issue's **Allowed paths**, which must sit inside that lane in the AGENTS.md ownership map. Write or update tests for every acceptance criterion in `tests/test_<module>*.py`.
7. Run `python -m pytest tests/ -q` and `python scripts/validate_schemas.py`. Both must pass. Never edit a test just to make it pass.
8. Push and open a PR with the template (`.github/pull_request_template.md`). Put `Closes #$1` in it, show how each acceptance criterion is met, and include the test summary lines only. Keep it under 400 diff lines.
9. Run `gh pr edit <pr> --add-label needs-review` and `gh issue edit $1 --remove-label building --add-label needs-review`. Do not merge. Claude Code reviews and merges.
