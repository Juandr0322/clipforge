---
description: Weigh a design question, recommend an option, and record the decision once confirmed
argument-hint: <design question>
---
Design question: $ARGUMENTS

1. Read only what the question needs: AGENTS.md, docs/ARCHITECTURE.md, and the files the question names.
2. Give exactly 2 options. For each, give 1-2 lines on what it is, its trade-offs (cost, risk, what it blocks or unblocks), and which lane and paths it touches. Say if it changes a contract file.
3. Recommend one, in 1-2 sentences, with the deciding reason.
4. Stop and wait for my confirmation. Do not edit anything yet.
5. After I confirm, append to the `## Decisions` section at the end of docs/ARCHITECTURE.md (create the section if it is missing). Keep the file at 80 lines or fewer, and condense the oldest decisions if needed. Use one entry:
   `- YYYY-MM-DD — <question in ≤10 words>: <chosen option>. Why: <reason>. Rejected: <other option>.`
   If the decision changes a contract, also say that it needs a `contract-change` PR.
