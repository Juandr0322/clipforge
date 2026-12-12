---
description: Review every PR labeled needs-review; merge the passing ones that don't touch contracts
allowed-tools: Bash(gh pr list:*), Bash(gh pr view:*), Bash(gh pr review:*), Bash(gh pr merge:*), Bash(gh pr edit:*), Bash(gh pr diff:*), Bash(gh pr checks:*), Bash(gh issue view:*), Read
---
Review the queue. Follow the review rules in CLAUDE.md.

1. `gh pr list --label needs-review --state open --json number,title,author,headRefName,additions,deletions,labels`
2. For each PR N, read only:
   - the description: `gh pr view N --json body,files,closingIssuesReferences,labels`
   - the diff: `gh pr diff N`
   - CI: `gh pr checks N`
   - the linked issue (from `closingIssuesReferences`, or `Closes #M` in the body): `gh issue view M`, for its owner lane, allowed paths and acceptance criteria.
   Never check out the branch.
3. Check:
   - every acceptance criterion is shown met in the description (test name, command or file:line)
   - every changed file is inside the issue's allowed paths and the owner lane in the AGENTS.md ownership map
   - no contract file changed (AGENTS.md "Contract files"), unless the PR is labeled `contract-change`
   - additions + deletions ≤ 400
   - CI is green
4. Verdict:
   - **APPROVE**: all checks pass and no contract file changed. Run `gh pr review N --approve`, then `gh pr merge N --merge --delete-branch`, then `gh pr edit N --remove-label needs-review`.
   - **CHANGES**: give specific comments (file:line, what to change, which criterion fails) with `gh pr review N --request-changes --body "..."`.
   - **ESCALATE**: the PR touches a contract file or is labeled `contract-change`, has no linked issue, or the right call is unclear. Do not approve or merge. Ask me first, with the reason.
5. Output exactly one line per PR: `#N <title> — APPROVE|CHANGES|ESCALATE — <reason in ≤12 words>`.
