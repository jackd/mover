# Progress Tracker

> **Start here at the beginning of every session.** Update this file whenever a milestone finishes, an architectural decision is made, or a session wraps up.

## Current State

- **Active Phase:** Phase 0 Complete (CPU baseline); ready for Phase 1 (`mover` v0.1 prototype verifier) + optional remote NVIDIA GPU Phase 0 benchmark run
- **Overall Status:** Toolchain (`uv`, `mojo 1.3.0`, `z3 5.5.0`, `ruff`, `ty`, `pytest`, `prek`) is locked and green. Phase 0 CPU microbenchmarks on Apple M4 validated **1.33x–2.24x speedups** and **54%–98.4% instruction reductions**, while uncovering two real LLVM lowering pitfalls. ADR-0002 and ADR-0003 are accepted.

## Milestone Checklist

### Bootstrap (Complete)
- [x] Configure repo-local git identity (`Dominic Jack <thedomjack@gmail.com>`)
- [x] Create `.gitignore` and `prek.toml` (built-in hygiene hooks + `ruff`; `ty` as separate quality gate)
- [x] Establish `AGENTS.md` + Antigravity skills (`.agents/skills/`) with progressive disclosure
- [x] Document goals (`docs/GOALS.md`), git/agent workflow & quality gates (`docs/WORKFLOW.md`), and ADR framework (`docs/decisions/`)
- [x] Complete initial landscape & architecture research (`docs/research/01-landscape-and-design.md`)
- [x] Draft phased implementation roadmap (`docs/ROADMAP.md`)
- [x] Record ADR-0002: Pure-Mojo contract markers as primary surface (scalar/index `requires`/`ensures` first; optional comment desugaring later for MAX forks)

### Phase 0: Hint-Effectiveness Study (CPU Complete; GPU Ready for Remote Agent)
- [x] Author `pyproject.toml` (unified `uv` manifest for `mojo`, `z3-solver`, `ruff`, `ty`, `pytest`) + minimal `src/mover` / `tests` scaffold
- [x] Run `uv sync`, `prek install`, and verify `mojo 1.3.0`, `z3 5.5.0`, `ruff 0.17.8`, `ty 1.5.0`, `pytest 9.2.0`, and `prek` all green
- [x] Build & run CPU Mojo microbenchmarks (`benchmarks/phase0/cpu_hints.mojo`) covering div/mod indexing, `Span` bounds checks, `vectorize[4]` tail elimination, gather lookup, runtime power-of-2 divisors, and alignment hints
- [x] Compare `assume(bool)` vs explicit alignment parameter in `--emit=llvm` / `compile_info` and record findings in `docs/research/02-phase0-hint-benchmarks.md`
- [x] Lock Phase 1 IR target in `docs/decisions/ADR-0003-phase1-verification-ir.md`
- [ ] *(Deferred to remote NVIDIA GPU agent)* Mirror B1–B5 on NVPTX (`sm_90`) with `max` installed to measure GPU register/occupancy and `div.s64` speedups

### Phase 1: End-to-End Prototype Verifier (`mover` v0.1 — Next)
- [ ] Create Mojo contract library (`mojo/mover/contracts.mojo`) supporting `-D MOVER_MODE={off,debug_assert,verify,assume}`
- [ ] Build LLVM IR → VIR parser (`src/mover/llvm_ir.py`) for unoptimized `mojo build --emit llvm -g1` output
- [ ] Build Z3 bitvector prover (`src/mover/prover.py`) with branch propagation, simple loop invariants, interprocedural `requires`/`ensures`, and counterexamples
- [ ] Build `mover verify` / `mover build` CLI with Rattle-style Axiom Audit Report
- [ ] Add positive + negative soundness test suite and run Phase 0 benchmark kernels end-to-end through `mover`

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

### 2026-12-23 — Toolchain Lock & Phase 0 CPU Hint Benchmarks
- **Completed:** ADR-0002 (pure-Mojo contract markers), unified `uv` manifest (`mojo 1.3.0`, `z3 5.5.0`, `ruff`, `ty`, `pytest`), `prek` hook install, `benchmarks/phase0/cpu_hints.mojo`, `docs/research/02-phase0-hint-benchmarks.md`, and ADR-0003 (Phase 1 LLVM IR `--emit llvm -g1` + Z3 architecture).
- **Empirical findings (Apple M4, Mojo 1.3.0 `-O3`, 15-trial medians):**
  - `div_mod_index`: **26 → 11 insns (-58%), 2.02x speedup** (`idx >= 0` eliminates Mojo's Python-style floor-division adjustment).
  - `runtime_pow2_div`: **27 → 11 insns (-59%), `sdiv` eliminated, 2.24x speedup** (`d > 0 and (d & (d-1)) == 0` hoists `rbit + clz` and replaces `sdiv` with `lsr`).
  - `gather_checked`: **450 → 7 insns (-98.4%), 1.33x speedup** (`Span` bounds checks and panic paths completely eliminated).
  - `span_scale`: **429 → 7 insns (-98.4%), 1.01x**; `vec_affine(n=64)`: **24 → 11 insns (-54%), 1.02x** (scalar tail loop + 2 live registers eliminated).
  - **Pitfall 1:** `@llvm.assume` downgrades pure functions from `memory(none)` to `memory(inaccessiblemem: write)`, blocking caller-side LICM.
  - **Pitfall 2:** Boolean `assume((Int(ptr) & 15) == 0)` failed to upgrade loads to `align 16` and leaked `ptrtoint` into optimized IR (whereas Mojo's explicit `alignment=16` parameter succeeded cleanly).
- **Next:** Start Phase 1 (`mojo/mover/contracts.mojo` + LLVM IR → VIR → Z3 prover + CLI + soundness tests).
