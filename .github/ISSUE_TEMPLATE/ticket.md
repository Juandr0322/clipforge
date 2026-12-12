---
name: Ticket
about: One unit of work for one agent lane
title: "[lane] "
labels: ready
---

## Objective
<!-- One or two sentences: the outcome, not the steps. -->

## Owner lane
<!-- One of: codex (lane A) | codex (lane B) | claude-code. Must match the AGENTS.md ownership map. -->

## Allowed paths
<!-- Exact files/dirs this ticket may change. Anything else needs a new ticket. -->
- 

## Context pack (read these, nothing else unless blocked)
<!-- Exact files, e.g. docs/ARCHITECTURE.md, schemas/refined.schema.json, clipforge/refine/run.py -->
- AGENTS.md
- 

## Acceptance criteria
<!-- Each one checkable by a test or a command. -->
- [ ] 
- [ ] `python -m pytest tests/ -q` passes
- [ ] `python scripts/validate_schemas.py` passes
