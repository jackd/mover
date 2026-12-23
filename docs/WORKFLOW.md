# Workflow & Conventions

This project is designed to be **agentically driven** from Day 1 using Gemini / Antigravity. These conventions keep human and agent collaboration clean, auditable, and low-friction.

## 1. Repository, Toolchain & Sandbox Boundaries

- **Repo-root only:** Agents must only read, write, and inspect files inside this repository root. Never access parent folders, other local repos, or global dotfiles (such as `~/.gitconfig`).
- **Python via `uv` + `ruff` + `ty`:** All Python tooling, dependencies (e.g., `z3-solver`, `pytest`, `ruff`, `ty`), and execution must use `uv` (`uv run`, `uv add`, `uv sync`). Commit `pyproject.toml` and `uv.lock`; keep `.venv/` gitignored.
- **Pre-commit via `prek`:** Repository hygiene and formatting hooks are defined in [prek.toml](../prek.toml). Install locally with `prek install` or run manually with `prek run --all-files`. (`ty` is intentionally excluded from `prek` and runs as a dedicated quality gate.)
- **Local scratch space:** Put disposable IR dumps, `.smt2` queries, and temporary scripts in `.mover-cache/` or `tmp/` (both gitignored). Only check in minimal, deterministic fixtures under `tests/` or `benchmarks/`.

## 2. Quality Gates

Before merging a branch or declaring a coding milestone complete, pass the applicable quality gates:

| Gate | Scope | Command(s) | Notes |
| :--- | :--- | :--- | :--- |
| **1. Hygiene & Formatting** | All commits | `prek run --all-files` | Enforces EOF newlines, LF line endings, no trailing whitespace, valid JSON/YAML/TOML, large-file & symlink checks, plus `ruff` on Python files. |
| **2. Python Lint & Type Check** | Any Python changes | `uv run ruff check .`<br>`uv run ruff format --check .`<br>`uv run ty check` | `ty` is required before merge/handoff even though it is intentionally excluded from `prek`. |
| **3. Tests & Soundness** | Any code changes | `uv run pytest` *(and Mojo test commands once added)* | Verifier changes must include both positive proofs and negative/counterexample tests; no silent unproven hints. |
| **4. IR & Benchmark Evidence** | Optimization / hint claims | Inspect `--emit=llvm` / `--emit=asm` + benchmark script | Never claim an optimization works without IR/assembly diff and reproducible timing data. |

## 3. Git Configuration & Workflow

### Identity (Repo-Local Only)
Every commit in this repository must be authored as:
- **Name:** `Dominic Jack`
- **Email:** `thedomjack@gmail.com`

Configured exclusively via `git config --local` (never `--global`). Verify with:
```bash
git config --local --list
```

### Branching Strategy
- `main` is always clean, documented, and passing all checks/tests.
- Do non-trivial feature, benchmark, or experiment work on short-lived branches:
  - `feat/<topic>` — new verifier or hint-lowering capability
  - `bench/<topic>` — microbenchmarks and IR/assembly studies
  - `research/<topic>` — deep dives and design spikes
  - `fix/<topic>` — bug or soundness fixes
  - `docs/<topic>` — documentation-only updates
- Direct commits to `main` are fine during early repo bootstrap and small doc/progress updates when explicitly working cleanly.

### Commit Messages
Use **Conventional Commits**:
```text
<type>(<optional-scope>): <imperative summary under 72 chars>

<optional body explaining WHY, key trade-offs, or verification results>
```
Types: `feat`, `fix`, `docs`, `research`, `bench`, `refactor`, `test`, `chore`.

### Atomic Commits
- Keep commits focused on one logical change.
- Never commit untracked build outputs, `.mover-cache/`, or generated binaries.

## 4. Agentic Operating Loop (Antigravity Best Practices)

### Progressive Disclosure
Antigravity loads `AGENTS.md` automatically (with a 24 KB per-file cap and a 20,000-token aggregate rules budget), while `.agents/skills/*/SKILL.md` files only inject their short name + description until activated. To keep context sharp:
1. Keep `AGENTS.md` short and stable—a routing table + hard invariants only.
2. Put repeatable multi-step runbooks in `.agents/skills/<name>/SKILL.md`.
3. Put deep research, roadmaps, and history in `docs/`.
4. Keep durable project memory in git-tracked `docs/` (rather than relying solely on ephemeral chat artifacts).

### Session Lifecycle
1. **Orient:** Read `docs/PROGRESS.md` and check `git status` / recent `git log`.
2. **Load on demand:** Read only the `docs/` or `.agents/skills/` relevant to the current task.
3. **Decide explicitly:** Before committing to a major technical choice (syntax, IR layer, solver, fork strategy), record an ADR in `docs/decisions/`.
4. **Verify:** Run relevant tests/benchmarks/IR checks before claiming completion.
5. **Handoff:** Update `docs/PROGRESS.md` with what was done, what was learned, any blockers, and clear next actions.

### Useful Antigravity Slash Commands (for the Human Operator)
If you are coming from Codex, these built-in Antigravity chat shortcuts pair nicely with this repo:
- `/grill-me` — Interactive design interview to align on open architectural questions before coding.
- `/plan` — Produce a step-by-step plan for approval before execution.
- `/goal` — Thorough, autonomous execution toward a clear milestone (e.g., building & running a benchmark suite).
- `/learn` — Capture a workflow correction or newly discovered quirk into project rules/skills.
- `/compact` — Summarize long conversation history to keep context fresh.
