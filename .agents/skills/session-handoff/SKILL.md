---
name: session-handoff
description: >-
  Use at the start or end of a working session in the mover repository to
  orient from docs/PROGRESS.md, record new architectural decisions as ADRs,
  and leave clean handoff notes for future agent sessions.
---

# Session Start & Handoff for `mover`

## Starting a Session

1. Read `docs/PROGRESS.md` to see the current phase, active priorities, and open questions.
2. Run `git status` and `git log -n 5 --oneline` to confirm workspace state.
3. Load only the additional `docs/` files needed for the requested task (progressive disclosure).

## Recording Decisions

Whenever you make a non-trivial technical decision (e.g., contract syntax, IR target, solver encoding, MAX fork strategy):
1. Create `docs/decisions/ADR-XXXX-<short-kebab-title>.md` using the template in `docs/decisions/README.md`.
2. Add the new ADR to the index table in `docs/decisions/README.md`.

## Wrapping Up a Session or Milestone

1. Update `docs/PROGRESS.md`:
   - Refresh **Current State** and check off completed items under **Milestone Checklist**.
   - Add a dated entry to **Session Log** summarizing what changed, key empirical findings, and concrete next steps.
   - Surface any open questions or blockers for Dominic clearly.
2. Follow the `git-workflow` skill to commit your work cleanly.
