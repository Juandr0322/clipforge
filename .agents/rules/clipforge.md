# ClipForge rules for Antigravity (Gemini lane)

1. **Read first, every session:** `AGENTS.md`, then the pinned issue #17, "📌 Current Focus" (`gh issue view 17`). Then read your ticket and only the files in its context pack.
2. **Gemini lane only.** Under `clipforge/`, the lane covers `reframe/`, `layout/`, `render/`, `edit/`, `audio/`, `styles/`, `quality/`, `compliance/`, `campaigns/`, `platforms/`, `review/` and `server/`. It also covers `campaigns/*.yaml` at the repo root, `docs/plans/`, and tests for these paths. Tickets for any other lane are not yours.
3. **Worktree:** work only in the `clipforge-gemini` worktree. Never switch branches in another checkout.
4. **Branch:** `gemini/<issue#>-<slug>`, created from `togi-campaign`. When you start, relabel the issue from `ready` to `building`.
5. **Paths:** change only the paths listed under the ticket's "Allowed paths". If you need another file, stop and comment on the issue.
6. **Never touch contract files:**
   - `schemas/`
   - `clipforge/common/manifest.py`
   - `clipforge/transcribe/schema.py`
   - `clipforge/highlight/schema.py`
   - the `RefinedClip`/`RefinedSet` classes in `clipforge/refine/refine.py`

   If the work needs a contract change, label the issue `blocked` and explain why.
7. **Before the PR:** run `python -m pytest tests/ -q` and `python -m pyflakes clipforge tests`, with `CLIPFORGE_ASR=mock CLIPFORGE_HL=mock CLIPFORGE_DETECTOR=haar`. Never edit a test just to make it pass.
8. **Finish:** open a PR into `togi-campaign` using `.github/pull_request_template.md`. Include `Closes #<issue>`, show how each acceptance criterion is met, and label the PR `needs-review`. Keep it under 400 diff lines. Do not merge.
