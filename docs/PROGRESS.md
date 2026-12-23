# Progress Tracker

> **Start here at the beginning of every session.** Update this file whenever a milestone finishes, an architectural decision is made, or a session wraps up.

## Current State

- **Active Phase:** Phase 0 — Setup & Hint-Effectiveness Study (ready to begin)
- **Overall Status:** Repository bootstrapped; initial deep research and roadmap complete; awaiting alignment on open questions and local toolchain check (`mojo`, `python3`/`z3`, target hardware).

## Milestone Checklist

### Bootstrap (Complete)
- [x] Configure repo-local git identity (`Dominic Jack <thedomjack@gmail.com>`)
- [x] Create `.gitignore` and `prek.toml` (built-in hygiene hooks + `ruff`; `ty` as separate quality gate)
- [x] Establish `AGENTS.md` + Antigravity skills (`.agents/skills/`) with progressive disclosure
- [x] Document goals (`docs/GOALS.md`), git/agent workflow & quality gates (`docs/WORKFLOW.md`), and ADR framework (`docs/decisions/`)
- [x] Complete initial landscape & architecture research (`docs/research/01-landscape-and-design.md`)
- [x] Draft phased implementation roadmap (`docs/ROADMAP.md`)

### Phase 0: Hint-Effectiveness Study (Next)
- [ ] Check available local/remote hardware & toolchain (Mojo version, CPU/GPU target, `uv` / Z3)
- [ ] Build 4–5 small Mojo kernel microbenchmarks covering the main hint categories (alignment/vectorization, bounds-check elimination, divisibility/modulo, pointer disjointness)
- [ ] Compare `assume(bool)` vs LLVM operand bundles (`__mlir_op` / attributes) in `--emit=llvm` and `--emit=asm`
- [ ] Record findings and finalize Phase 1 design decisions (ADRs for contract syntax + IR layer)

## Open Questions for Alignment

1. **Target hardware for benchmarking:** Are we initially benchmarking on local Apple Silicon CPU (macOS), a remote NVIDIA/AMD GPU box, or CPU first + GPU later?
2. **Contract syntax preference:** After reviewing [docs/research/01-landscape-and-design.md](research/01-landscape-and-design.md#5-architectural-design-space), do you prefer:
   - Pure-Mojo contract markers (`mover.requires(...)` / `mover.ensures(...)`) — typechecked by Mojo and automatically aware of `comptime` parameters & `TileTensor`, OR
   - Structured comments (`# @requires ...`) — invisible to stock Mojo without importing anything, OR
   - Hybrid?
3. **Toolchain setup:** Is `mojo` / `pixi` already installed in the shell environment (or should we manage the project environment with `pixi.toml` inside the repo)?

## Session Log

### 2026-12-23 — Project Bootstrap & Deep Research
- **Completed:** Repo-local git identity, `.gitignore`, `AGENTS.md`, `.agents/skills/{git-workflow,session-handoff}`, `README.md`, `docs/GOALS.md`, `docs/WORKFLOW.md`, `docs/ROADMAP.md`, `docs/research/01-landscape-and-design.md`, and `docs/decisions/ADR-0001`.
- **Key findings:**
  - Anthropic open-sourced Rattle in Dec 2026 (`requires`/`ensures`, AnTT proof assistant, explicit axiom tracking).
  - Modular open-sourced Mojo 1.0 + the Mojo compiler (`/Mojo`) in Aug 2026 alongside MAX kernels (`/max/kernels`, migrated from `LayoutTensor` to `TileTensor`).
  - Raw boolean `llvm.assume` has known pitfalls on GPUs (NVPTX/AMDGPU) and can block optimizations or inflate `AssumptionCache`; LLVM operand bundles (`align`, `nonnull`, `dereferenceable`, `separate_storage`) and direct IR attributes are often far more effective.
  - Because Mojo relies heavily on `comptime` elaboration, verifying post-elaboration IR (starting via `mojo build --emit=llvm`, later MLIR `pop`/`kgen`) with pure-Mojo contract markers avoids rebuilding a Mojo parser and `comptime` interpreter.
- **Next:** Align with Dominic on target hardware, contract syntax, and toolchain, then kick off Phase 0 microbenchmarks.
