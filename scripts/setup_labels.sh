#!/usr/bin/env bash
# Create (or update) the agent-workflow labels on the current GitHub repo.
# Usage: bash scripts/setup_labels.sh   (needs an authenticated `gh`)
set -euo pipefail

create() { gh label create "$1" --color "$2" --description "$3" --force; }

create ready           0e8a16 "Ticket is specified and can be picked up"
create building        fbca04 "An agent is working on it"
create needs-review    1d76db "PR is ready for Claude's review"
create blocked         b60205 "Waiting on a decision or a contract change"
create contract-change 5319e7 "Changes schemas/ or another contract file (Claude PRs only)"
