<!-- Save as an Antigravity workflow (e.g. `.agent/workflows/ticket.md`); run `/ticket 12`. -->
N is the issue number given after `/ticket`.
Work on ticket #N as the **Gemini / Antigravity** agent (lane: `gemini`).

1. Read `AGENTS.md`. Follow its rules and the ownership map for your lane.
2. Read the Current Focus issue: `gh issue list --state open --search 'in:title "Current Focus"'`, then `gh issue view <its number>`. If ticket #N is on its "Don't touch" list, stop and say so.
3. Read issue #N: `gh issue view N`. Then read only the files in its **Context pack**. If you need anything else, ask in a comment on the issue.
4. If the owner lane is not `gemini`, the issue is not labeled `ready`, or the work needs a contract file (see AGENTS.md), stop. Run `gh issue edit N --add-label blocked` and comment why.
5. Run `gh issue edit N --remove-label ready --add-label building`. Create a branch `gemini/N-<short-slug>` from the current base.
6. Change only files under the issue's **Allowed paths**. Write or update tests for every acceptance criterion in `tests/test_<module>*.py`.
7. Run `python -m pytest tests/ -q` and `python scripts/validate_schemas.py`. Both must pass. Never edit a test just to make it pass.
8. Push and open a PR with the template (`.github/pull_request_template.md`). Put `Closes #N` in it, show how each acceptance criterion is met, and include the test summary lines only. Keep it under 400 diff lines.
9. Run `gh pr edit <pr> --add-label needs-review` and `gh issue edit N --remove-label building --add-label needs-review`. Do not merge. Claude reviews and merges.
