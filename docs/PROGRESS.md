# Progress Tracker

> **Start here at the beginning of every session.** Update this file whenever a milestone finishes, an architectural decision is made, or a session wraps up.

## Current State

- **Active Phase:** Phase 1.75 CPU/Prover Work Complete (`mover` v0.3 capabilities — all quality gates green); remaining Phase 1.75 item is running NVIDIA GPU benchmarks on a remote GPU host with `max` installed ([benchmarks/gpu_kernels/README.md](../benchmarks/gpu_kernels/README.md)), followed by Phase 2 (MLIR compiler integration).
- **Overall Status:** All quality gates (`prek`, `ruff`, `ty`, `pytest` **45/45 passing**) are green. Across **6 real neural-network kernels** (`RMSNorm`, `Softmax`, `RoPE`, `MatMul`, `TileView2D` fused `SwiGLU`, and 4-loop `MHA QK^T`), `mover` proves **31/31 obligations automatically** with zero manual loop invariants, zero warnings, bit-exact checksums, and up to **1.76x** (`RoPE`) / **1.37x** (`MHA QK^T`) wall-clock speedups on Apple M4 (`-O3`).

## Milestone Checklist

### Bootstrap (Complete)
- [x] Configure repo-local git identity (`Dominic Jack <thedomjack@gmail.com>`)
- [x] Create `.gitignore` and `prek.toml` (built-in hygiene hooks + `ruff`; `ty` as separate quality gate)
- [x] Establish `AGENTS.md` + Antigravity skills (`.agents/skills/`) with progressive disclosure
- [x] Document goals (`docs/GOALS.md`), git/agent workflow & quality gates (`docs/WORKFLOW.md`), and ADR framework (`docs/decisions/`)
- [x] Complete initial landscape & architecture research (`docs/research/01-landscape-and-design.md`)
- [x] Record ADR-0002 (pure-Mojo primary + optional comment desugaring) and ADR-0003 (Phase 1 `--emit llvm -g1` + Z3)

### Phase 0: Hint-Effectiveness Study (CPU Complete; GPU Deferred to Remote Host)
- [x] Lock unified `uv` toolchain (`mojo 1.3.0`, `z3-solver 5.5.0`, `ruff`, `ty`, `pytest`, `prek`)
- [x] Build & run CPU microbenchmarks (`benchmarks/phase0/cpu_hints.mojo`): **2.02x** `div_mod_index`, **2.24x** `runtime_pow2_div`, **1.33x** `gather_checked`, **54%–98.4%** insn drops
- [x] Document results & two real LLVM pitfalls in `docs/research/02-phase0-hint-benchmarks.md`

### Phase 1: End-to-End Prototype Verifier (`mover` v0.1 — Complete)
- [x] Pure-Mojo `mojo/mover/contracts.mojo` (`-D MOVER_MODE={off,debug_assert,verify,assume}`)
- [x] Verification IR (`src/mover/vir.py`) + LLVM IR parser (`src/mover/llvm_parser.py`) + `!DILocation` unwinding
- [x] Z3 bitvector prover (`src/mover/prover.py`) + `mover verify` / `mover build` CLI (`src/mover/pipeline.py`, `src/mover/cli.py`)

### Phase 1.5: NN Kernel Hardening, Pointer Contracts & Comment Desugaring (Complete)
- [x] Nested 2D/3D loop verification + Z3-verified strided step-$k$ auto-invariants
- [x] Sound non-circular overflow-guarded hybrid SMT (`src/mover/smt_hybrid.py`)
- [x] Sound post-dominator diamond collapsing (`_compute_ipdom`) eliminating `Span.__getitem__` panic-formatter path explosion
- [x] Human-readable source diagnostics with real Mojo parameter names & caret snippets (`src/mover/diagnostics.py`)
- [x] Verified pointer alignment, non-null, and disjointness contracts lowered directly to native LLVM operand bundles (`["align"]`, `["nonnull"]`, `["separate_storage"]`) — solving Phase 0 Pitfall 2!
- [x] Build, verify, and benchmark 4 real NN kernels (`benchmarks/nn_kernels/nn_kernels.mojo`): `RMSNorm`, `Softmax`, `RoPE`, `MatMul`
- [x] Implement optional zero-dependency `--comments` desugaring adapter (`src/mover/desugar.py`) for MAX forks
- [x] Record ADR-0004 (`docs/decisions/ADR-0004-hybrid-smt-and-operand-bundles.md`) and Research Note 03 (`docs/research/03-phase15-nn-kernels-and-hints.md`)

### Phase 1.75: Transformer Kernels, Hint Workbench & Remote GPU Prep (CPU/Prover Complete; GPU Hardware Run Pending)
- [x] Zero-axiom sub-slice interval disjointness (`requires_disjoint_slices`, `prove_disjoint_slices`) via `(base_id, relative_byte_offset)`
- [x] GPU launch-coordinate bounds (`mojo/mover/gpu.mojo`: `gpu_launch_bounds`, `mark_divergent`) + static warp-divergence lint (`src/mover/divergence.py`: `[WARN: DIVERGENT_ASSUME]`)
- [x] Pure-function LICM/DCE hazard lint (`src/mover/lints.py`: `[WARN: PURE_FN_ASSUME]`) empirically backed on Mojo 1.3.0 / LLVM 20
- [x] `mover diff` CLI assembly diff workbench (`src/mover/diff.py`) + `--forbid-axioms` / `--deny-warnings` strict CI policy flags
- [x] Stratified non-circular fixed-point overflow promotion + sign-guarded `sdiv`/`srem`/`shl`/`ashr`/`lshr` in `src/mover/smt_hybrid.py`
- [x] Loop-exit upper-bound & unconditional invariant propagation + interprocedural `ensures` export for loop-bearing functions
- [x] Differential soundness fuzz suite (`tests/test_soundness_fuzz.py`) — 0 false proofs across adversarial 64-bit wrapping traps & 120 random formulas
- [x] `TileView2D` fused SwiGLU (zero-axiom split) & 4-loop `MHA QK^T` (**1.37x** speedup) + unified `benchmarks/run_all.py` harness
- [x] Record ADR-0005 (`docs/decisions/ADR-0005-subslice-gpu-and-cli-workbench.md`), Research Note 04 (`docs/research/04-tile-kernels-lints-and-soundness.md`), and remote GPU runbook (`benchmarks/gpu_kernels/README.md`)
- [ ] Run Phase 0 + 6 NN kernels on a remote NVIDIA GPU host (`sm_80`/`sm_90` with `max` installed); measure PTX register counts, warp occupancy, and GPU speedups (`docs/research/05-gpu-hint-benchmarks.md`)

## Resolved Alignment Decisions

1. **Target hardware (2026-12-23):** Multi-target — local Apple Silicon CPU + remote NVIDIA GPU agents.
2. **Contract frontend (ADR-0002):** Pure-Mojo markers primary, optional `--comments` desugaring adapter for zero-dependency MAX forks.
3. **Toolchain (`uv` + `ruff` + `ty` + `prek`):** Unified `pyproject.toml` + `uv.lock` manages both Mojo and Python; `ty` runs as Gate 2 (outside `prek`).

## Session Log

### 2026-12-23 — Bootstrap through Phase 1.75 (CPU/Prover Complete, 6 Verified NN Kernels)
- **Completed:**
  - Built `mover` from scratch through v0.3: pure-Mojo contract markers + `--comments` desugaring, decoupled VIR + LLVM IR parser (`--emit llvm -g1`), Z3 `BitVec(64)` + stratified overflow-guarded `Int` hybrid solver, recursive nested loops (up to 4D), loop-exit invariants & loop-function `ensures` export, pointer alignment/non-null/disjointness lowered to native LLVM operand bundles, zero-axiom sub-slice interval disjointness, GPU launch-coordinate bounds + `[WARN: DIVERGENT_ASSUME]` + `[WARN: PURE_FN_ASSUME]`, `mover diff`, `--forbid-axioms`/`--deny-warnings` CI flags, and differential soundness fuzzing.
- **Unified Apple M4 (`-O3`) NN Kernel Results (`benchmarks/run_all.py`, 31/31 obligations proven, 100% bit-exact checksums):**
  - `RoPE`: **1.76x** (`68 -> 31` insns, -54.4%, `9 -> 3` branches)
  - `MHA QK^T` (4-level nested loop): **1.37x** (`85 -> 72` insns, -15.3%, `14 -> 10` branches)
  - `MatMul` (3-level nested loop): **1.13x** (`59 -> 34` insns, -42.4%, `11 -> 5` branches)
  - `RMSNorm`: **1.12x** (`52 -> 31` insns, -40.4%, `8 -> 4` branches)
  - `Softmax`: **1.01x** (`114 -> 86` insns, -24.6%, `13 -> 5` branches; scalar `exp`-bound)
  - `SwiGLU` (`TileView2D`, zero-axiom sub-slice split): **0.97x** (`89 -> 77` insns, -13.5%, `6 -> 3` branches; scalar `exp`-bound)
- **Next:** Run `benchmarks/gpu_kernels/README.md` on a remote NVIDIA GPU agent (with `max` installed) for PTX register/occupancy & latency measurements, then begin Phase 2 (native MLIR pass in `modular/modular` to preserve `memory(none)` on pure `@no_inline` helpers and address any NVPTX lowering gaps).
