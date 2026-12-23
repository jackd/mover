# ADR-0001: Repository Layout, Progressive Disclosure, and Agent Conventions

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

`mover` is a greenfield, agentically driven research project developed with Gemini / Antigravity. We need a repository layout and documentation structure that:
- Lets fresh agent sessions orient quickly without blowing up context budgets.
- Enforces strict workspace boundaries (repo root only) and repo-local git identity (`Dominic Jack <thedomjack@gmail.com>`).
- Avoids premature architectural lock-in before empirical Phase 0 hint benchmarks are run.

## Decision

1. **Progressive Disclosure via `AGENTS.md` + `.agents/skills/` + `docs/`:**
   - `AGENTS.md` at the repo root holds only hard constraints and a concise routing map (staying well under Antigravity's 24 KB rule cap).
   - Repeatable multi-step agent procedures live in `.agents/skills/<name>/SKILL.md`, which Antigravity discovers and loads on demand.
   - Durable project memory lives in git-tracked `docs/`:
     - `docs/PROGRESS.md` — living session tracker (read first each session)
     - `docs/GOALS.md` — vision, non-goals, success criteria
     - `docs/ROADMAP.md` — phased execution plan
     - `docs/WORKFLOW.md` — git and agent conventions
     - `docs/research/` — deep technical research and benchmark studies
     - `docs/decisions/` — lightweight ADRs
2. **Hypothesis-first phasing:** Defer locking in contract syntax (pure-Mojo markers vs. structured comments) and Phase 1 IR layer (`--emit=llvm` vs. MLIR) until Phase 0 empirically validates which compiler hints yield real IR/assembly/runtime improvements in Mojo.
3. **Repo-local git configuration:** Configure `user.name` and `user.email` exclusively via `git config --local`.
4. **Python via `uv`, `ruff`, and `ty`; hooks via `prek`:** Manage all Python tooling, dependencies, and script execution exclusively through `uv`, lint/format with `ruff`, type-check with `ty` (kept as a separate quality gate outside `prek`), and enforce repo-wide hygiene checks (EOF newlines, LF line endings, JSON/YAML/TOML validation, large-file checks) via `prek.toml`.

## Consequences

- Every new Antigravity session can get up to speed in 2 file reads (`AGENTS.md` + `docs/PROGRESS.md`).
- Major technical choices (ADR-0002, ADR-0003) will be grounded in real Mojo IR and benchmark data rather than guesses.
- Using `AGENTS.md` also maintains compatibility across other coding agents if ever needed.
