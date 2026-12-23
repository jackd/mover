# Progress Tracker

> **Start here at the beginning of every session.** Update this file whenever a milestone finishes, an architectural decision is made, or a session wraps up.

## Current State

- **Active Phase:** Phase 0 — Setup & Hint-Effectiveness Study (in progress)
- **Overall Status:** Bootstrap & contract syntax design (ADR-0002) complete. Initializing `uv` + Mojo toolchain and target-aware (local CPU + remote NVIDIA GPU) Phase 0 microbenchmarks.

## Milestone Checklist

### Bootstrap (Complete)
- [x] Configure repo-local git identity (`Dominic Jack <thedomjack@gmail.com>`)
- [x] Create `.gitignore` and `prek.toml` (built-in hygiene hooks + `ruff`; `ty` as separate quality gate)
- [x] Establish `AGENTS.md` + Antigravity skills (`.agents/skills/`) with progressive disclosure
- [x] Document goals (`docs/GOALS.md`), git/agent workflow & quality gates (`docs/WORKFLOW.md`), and ADR framework (`docs/decisions/`)
- [x] Complete initial landscape & architecture research (`docs/research/01-landscape-and-design.md`)
- [x] Draft phased implementation roadmap (`docs/ROADMAP.md`)
- [x] Record ADR-0002: Pure-Mojo contract markers as primary surface (scalar/index `requires`/`ensures` first; optional comment desugaring later for MAX forks)

### Phase 0: Hint-Effectiveness Study (In Progress)
- [x] Author `pyproject.toml` (unified `uv` manifest for `mojo`, `z3-solver`, `ruff`, `ty`, `pytest`) + minimal `src/mover` / `tests` scaffold
- [x] Run `uv sync`, `prek install`, and verify `mojo 1.3.0`, `z3 5.5.0`, `ruff 0.17.8`, `ty 1.5.0`, `pytest 9.2.0`, and `prek` all green
- [ ] Build target-aware (local Apple Silicon CPU + Metal/NVPTX cross-compiled IR/ASM + remote NVIDIA GPU runnable) Mojo microbenchmarks covering key hint categories (divisibility/vectorization, bounds-check elimination, division/modulo strength reduction, alignment, pointer disjointness)
- [ ] Compare `assume(bool)` vs LLVM operand bundles (`__mlir_op` / attributes) in `--emit=llvm` and `--emit=asm`
- [ ] Record findings in `docs/research/02-phase0-hint-benchmarks.md` and lock Phase 1 IR target (ADR-0003)

## Resolved Alignment Decisions (2026-12-23)

1. **Target hardware:** Multi-target — design Phase 0 benchmarks to run locally on Apple Silicon CPU **and** on remote NVIDIA GPUs (e.g., Google-hosted agents with NVIDIA GPUs).
2. **Contract frontend (ADR-0002):** Pure-Mojo markers primary (`mover.requires(...)` / `mover.ensures(...)`, with optional `debug_assert` mode); optional comment desugaring later if needed for zero-dep MAX forks. Phase 1–2 focus on scalar/index `requires`/`ensures` (ranges, divisibility, non-zero, overflow).
3. **Toolchain:** Manage Python in-repo via `uv` (`pyproject.toml` + `uv.lock`) and Mojo via in-repo environment config (`pixi.toml` or detected `mojo`).

## Session Log

### 2026-12-23 — Project Bootstrap & Deep Research
- **Completed:** Repo-local git identity, `.gitignore`, `AGENTS.md`, `.agents/skills/{git-workflow,session-handoff}`, `README.md`, `docs/GOALS.md`, `docs/WORKFLOW.md`, `docs/ROADMAP.md`, `docs/research/01-landscape-and-design.md`, and `docs/decisions/ADR-0001`.
- **Key findings:**
  - Anthropic open-sourced Rattle in Dec 2026 (`requires`/`ensures`, AnTT proof assistant, explicit axiom tracking).
  - Modular open-sourced Mojo 1.0 + the Mojo compiler (`/Mojo`) in Aug 2026 alongside MAX kernels (`/max/kernels`, migrated from `LayoutTensor` to `TileTensor`).
  - Raw boolean `llvm.assume` has known pitfalls on GPUs (NVPTX/AMDGPU) and can block optimizations or inflate `AssumptionCache`; LLVM operand bundles (`align`, `nonnull`, `dereferenceable`, `separate_storage`) and direct IR attributes are often far more effective.
  - Because Mojo relies heavily on `comptime` elaboration, verifying post-elaboration IR (starting via `mojo build --emit=llvm`, later MLIR `pop`/`kgen`) with pure-Mojo contract markers avoids rebuilding a Mojo parser and `comptime` interpreter.
- **Next:** Align with Dominic on target hardware, contract syntax, and toolchain, then kick off Phase 0 microbenchmarks.
