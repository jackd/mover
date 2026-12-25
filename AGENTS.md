---
description: Root instructions and progressive-disclosure map for the mover repository.
---

# mover — Agent Instructions

**mover** (Mojo Verifier) is a research prototype for proving runtime value contracts (`requires`/`ensures`, invariants, alignment, bounds, aliasing) in Mojo programs and emitting sound compiler hints (`assume`, LLVM operand bundles, IR attributes) to unlock better optimization—especially in MAX neural-network kernels.

## Hard Constraints

1. **Stay strictly inside the repo root.** Never read, write, list, or run commands targeting files outside this repository root. Do not inspect parent directories, `~/.gitconfig`, or other local projects.
2. **Repo-local git identity only.** All git commits must use `Dominic Jack <thedomjack@gmail.com>` configured with `git config --local`. Never read or modify global git config (`--global`).
3. **Soundness over convenience.** Never emit an unproven compiler hint silently. Any assumption accepted without proof (e.g., at a Python/FFI/kernel-launch boundary) must be explicitly marked as a trusted axiom and surfaced in verification output.
4. **Use `uv`, `ruff`, `ty`, and `prek`.** Manage all Python dependencies, environments, and execution exclusively with `uv` (`uv init`, `uv add`, `uv sync`, `uv run`). Format/lint Python with `ruff`, type-check with `ty` (`uv run ty check` — intentionally excluded from `prek`), and run `prek` hygiene checks before committing. See [docs/WORKFLOW.md](docs/WORKFLOW.md) for all quality gates.
5. **Measure before building.** Validate that a compiler hint actually improves generated IR/assembly and runtime performance before building verifier machinery around it.
6. **Accessible technical communication.** The project owner has written neural-network kernels and understands rough concepts, but is not a compiler engineer. Explain compiler, MLIR, LLVM, and formal verification concepts plainly with short concrete Mojo/IR examples; avoid unexplained jargon.

## Progressive Disclosure Map

Start every session by reading [docs/PROGRESS.md](docs/PROGRESS.md). Load other docs only when relevant to the current task:

| Need | Read |
| :--- | :--- |
| Current status, active phase, next actions | [docs/PROGRESS.md](docs/PROGRESS.md) |
| Project vision, non-goals, success criteria | [docs/GOALS.md](docs/GOALS.md) |
| Phased engineering plan & exit criteria | [docs/ROADMAP.md](docs/ROADMAP.md) |
| Git workflow, branching, commits, Antigravity conventions | [docs/WORKFLOW.md](docs/WORKFLOW.md) |
| Deep research on Rattle, Mojo/MLIR, LLVM/GPU hints, design options | [docs/research/01-landscape-and-design.md](docs/research/01-landscape-and-design.md) |
| Architectural Decision Records (ADRs) | [docs/decisions/README.md](docs/decisions/README.md) |

## Project Skills (`.agents/skills/`)

Repeatable procedures live as Antigravity skills and load on demand:
- `git-workflow` — verifying repo-local git identity, branching, and Conventional Commits.
- `mover-usage` — verifying, diagnosing, 3-way diffing, and lowering Mojo/MAX kernels with `mover`.
- `session-handoff` — starting a session, updating `docs/PROGRESS.md`, and recording ADRs.

## Working Rules

- Keep `AGENTS.md` concise; put deep details in `docs/` or `.agents/skills/`.
- Record non-trivial architectural choices in `docs/decisions/ADR-XXXX-*.md` before building on them.
- Keep temporary scratch files and generated IR dumps in `.mover-cache/` or `tmp/` (both gitignored) unless intentionally checked in as test fixtures.
- After completing a milestone or ending a working session, update [docs/PROGRESS.md](docs/PROGRESS.md).
