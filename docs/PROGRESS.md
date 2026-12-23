# Progress Tracker

> **Start here at the beginning of every session.** Update this file whenever a milestone finishes, an architectural decision is made, or a session wraps up.

## Current State

- **Active Phase:** Phase 1.5 Complete (`mover` v0.2 capabilities — 27/27 tests passing); ready for **Phase 1.75 (Remote NVIDIA GPU validation & GPU/slice modeling)** or **Phase 2 (MLIR compiler integration)**
- **Overall Status:** All quality gates (`prek`, `ruff`, `ty`, `pytest` 27/27) are green. `mover` now verifies nested 2D/3D loops, strided step-$k$ loops, 64-bit signed overflow, pointer alignment/non-null/disjointness (lowering directly to native LLVM `["align"]` / `["separate_storage"]` / `["nonnull"]` operand bundles), and optional zero-dependency `--comments` desugaring. All 4 real NN kernels (`RMSNorm`, `Softmax`, `RoPE`, `MatMul`) verify with zero manual loop invariants and deliver up to **1.56x** speedup and **85%–94%** assembly reduction on Apple M4.

## Milestone Checklist

### Bootstrap (Complete)
- [x] Configure repo-local git identity (`Dominic Jack <thedomjack@gmail.com>`)
- [x] Create `.gitignore` and `prek.toml` (built-in hygiene hooks + `ruff`; `ty` as separate quality gate)
- [x] Establish `AGENTS.md` + Antigravity skills (`.agents/skills/`) with progressive disclosure
- [x] Document goals (`docs/GOALS.md`), git/agent workflow & quality gates (`docs/WORKFLOW.md`), and ADR framework (`docs/decisions/`)
- [x] Complete initial landscape & architecture research (`docs/research/01-landscape-and-design.md`)
- [x] Record ADR-0002 (pure-Mojo primary + optional comment desugaring) and ADR-0003 (Phase 1 `--emit llvm -g1` + Z3)

### Phase 0: Hint-Effectiveness Study (CPU Complete; GPU Deferred to Phase 1.75)
- [x] Lock unified `uv` toolchain (`mojo 1.3.0`, `z3-solver 5.5.0`, `ruff`, `ty`, `pytest`, `prek`)
- [x] Build & run CPU microbenchmarks (`benchmarks/phase0/cpu_hints.mojo`): **2.02x** `div_mod_index`, **2.24x** `runtime_pow2_div`, **1.33x** `gather_checked`, **54%–98.4%** insn drops
- [x] Document results & two real LLVM pitfalls in `docs/research/02-phase0-hint-benchmarks.md`

### Phase 1: End-to-End Prototype Verifier (`mover` v0.1 — Complete)
- [x] Pure-Mojo `mojo/mover/contracts.mojo` (`-D MOVER_MODE={off,debug_assert,verify,assume}`)
- [x] Verification IR (`src/mover/vir.py`) + LLVM IR parser (`src/mover/llvm_parser.py`) + `!DILocation` unwinding
- [x] Z3 bitvector prover (`src/mover/prover.py`) + `mover verify` / `mover build` CLI (`src/mover/pipeline.py`, `src/mover/cli.py`)

### Phase 1.5: NN Kernel Hardening, Pointer Contracts & Comment Desugaring (Complete)
- [x] Nested 2D/3D loop verification + Z3-verified strided step-$k$ auto-invariants
- [x] Sound non-circular overflow-guarded hybrid SMT (`src/mover/smt_hybrid.py`: 18.8 ms vs. >3,000 ms timeout on 2D `row * stride + col`)
- [x] Sound post-dominator diamond collapsing (`_compute_ipdom`) eliminating `Span.__getitem__` panic-formatter path explosion
- [x] Human-readable source diagnostics with real Mojo parameter names & caret snippets (`src/mover/diagnostics.py`)
- [x] Verified pointer alignment, non-null, and disjointness contracts lowered directly to native LLVM operand bundles (`["align"]`, `["nonnull"]`, `["separate_storage"]`) — solving Phase 0 Pitfall 2!
- [x] Build, verify, and benchmark 4 real NN kernels (`benchmarks/nn_kernels/nn_kernels.mojo`): `RMSNorm` (**1.11x**, -93.8% insns), `Softmax` (0.98x, -85.1% insns), `RoPE` (**1.56x**, -94.4% insns), `MatMul` (**1.12x**, -93.0% insns)
- [x] Implement optional zero-dependency `--comments` desugaring adapter (`src/mover/desugar.py`) for MAX forks
- [x] Record ADR-0004 (`docs/decisions/ADR-0004-hybrid-smt-and-operand-bundles.md`) and Research Note 03 (`docs/research/03-phase15-nn-kernels-and-hints.md`), extend `docs/ROADMAP.md`

### Phase 1.75: Remote NVIDIA GPU Validation & GPU/Slice Modeling (Next)
- [ ] Run Phase 0 + 4 NN kernels on remote NVIDIA GPU (`sm_80`/`sm_90` with `max` installed); measure PTX register counts, warp occupancy, and GPU speedups
- [ ] Add verified GPU launch-coordinate bounds (`thread_idx`, `block_idx`, `block_dim`, `grid_dim`) + warp-uniformity lint
- [ ] Add sub-slice / interval disjointness proofs (`span[0:mid]` vs `span[mid:n]`, distinct matrix rows `r1 != r2`)
- [ ] Test verification on real MAX `TileTensor` dynamic layout IR

## Resolved Alignment Decisions

1. **Target hardware (2026-12-23):** Multi-target — local Apple Silicon CPU + remote NVIDIA GPU agents.
2. **Contract frontend (ADR-0002):** Pure-Mojo markers primary, optional `--comments` desugaring adapter (now implemented!) for zero-dependency MAX forks.
3. **Toolchain (`uv` + `ruff` + `ty` + `prek`):** Unified `pyproject.toml` + `uv.lock` manages both Mojo and Python; `ty` runs as Gate 2 (outside `prek`).

## Session Log

### 2026-12-23 — Bootstrap, Phase 0 Benchmarks, Phase 1 (`mover` v0.1), and Phase 1.5 (NN Kernels + Pointers + Comments)
- **Completed:**
  - Repo bootstrap (`633ae18`, `de3157b`, `cfcfc47`), Phase 0 CPU benchmarks (`1ce8b0f`), Phase 1 end-to-end verifier (`88e04e8`), Phase 1.5 prover hardening (`822f9c3`), verified pointer contracts + native LLVM operand bundles (`84ec574`), 4 verified NN kernels (`c4037a1`), optional `--comments` desugaring adapter (`c7d2366`), plus ADR-0004, Research Note 03, and extended Roadmap.
- **Key empirical highlights:**
  - Phase 0 CPU microbenchmarks: **2.02x** (`div_mod_index`), **2.24x** (`runtime_pow2_div`), **1.33x** (`gather_checked`).
  - Phase 1.5 real NN kernels (same safe `Span` Mojo source, `MOVER_MODE=off` vs `mover build`): **RoPE 1.56x** (554 → 31 insns), **MatMul 1.12x** (489 → 34 insns), **RMSNorm 1.11x** (499 → 31 insns), **Softmax 0.98x** (578 → 86 insns).
  - `mover` caught a real 64-bit integer overflow bug in our own `rope_kernel` spec (`head_dim <= len(cos_tab) * 2` wrapping on negative `len(cos_tab)`).
  - Solved Phase 0 Pitfall 2 natively via `__mlir_op.\`llvm.intr.assume\`` operand bundles (`["align"]`, `["separate_storage"]`, `["nonnull"]`).
  - All **27/27 tests** (`test_e2e_mojo`, `test_smt_hybrid`, `test_prover_unit`, `test_llvm_parser`, `test_desugar`, `test_smoke`) + `prek` + `ruff` + `ty` passing.
- **Next:** Launch Phase 1.75 on a remote NVIDIA GPU agent (with `max` installed) for PTX/GPU benchmarks and add GPU coordinate + sub-slice disjointness verification, or begin Phase 2 (MLIR pass in `modular/modular` to solve Phase 0 Pitfall 1 on pure-function LICM).
