---
description: Propose an updated priority list for the Current Focus issue (edits nothing until approved)
allowed-tools: Bash(gh issue list:*), Bash(gh issue view:*), Bash(gh pr list:*), Bash(gh api:*), Read
---
1. Find the Current Focus issue. Prefer the pinned one, from `gh api graphql -f query='{repository(owner:"Juandr0322",name:"clipforge"){pinnedIssues(first:3){nodes{issue{number title}}}}}'`. Otherwise use `gh issue list --state open --search 'in:title "Current Focus"'`. Read it with `gh issue view N`. If none exists, say so and stop.
2. Read the PRs merged in the last 7 days: `gh pr list --state merged --search "merged:>=$(date -d '7 days ago' +%F)" --json number,title,labels,closingIssuesReferences`.
3. Read the open issues: `gh issue list --state open --json number,title,labels --limit 100`.
4. Propose, without editing anything:
   - **Priorities** (at most 5, in order): `#N title — lane — why now (≤12 words)`. Leave out anything already merged, and flag `blocked` issues that need a decision.
   - **Don't touch** (paths or issues to leave alone right now, with one reason each).
   - **Changes vs current focus**: what moved up, down, in and out.
5. Stop. Only after I approve, update the Current Focus issue body to match its template (.github/ISSUE_TEMPLATE/focus.md) with `gh issue edit N --body-file -`.
