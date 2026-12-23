# Progress Tracker

> **Start here at the beginning of every session.** Update this file whenever a milestone finishes, an architectural decision is made, or a session wraps up.

## Current State

- **Active Phase:** **Phase 1.75 Complete** (CPU + NVIDIA GPU verification, PTX/SASS analysis, and hardware benchmarks green); ready to begin **Phase 2: MLIR Compiler Integration** (`modular/modular` fork).
- **Overall Status:** All quality gates (`prek`, `ruff`, `ty`, `pytest` **49/49 passing**) are green on Linux x86_64 and Apple Silicon.
  - **CPU (Apple M4, `-O3`):** Across 6 NN kernels, `mover` proves **31/31 obligations**, zero warnings, up to **1.76x** (`RoPE`) / **1.37x** (`MHA QK^T`).
  - **NVIDIA GPU (Tesla T4 `sm_75` + `sm_80`/`sm_90a` `ptxas`, `-O3`):** Across **13 GPU kernels** (7 Phase 0 + 6 Transformer kernels), `mover` proves **24/24 obligations**, **0 warnings** (`--deny-warnings`), **0 regressions**, **100% upgrade to 128-bit `ld/st.global.v4.b32`** across all 6 NN kernels, **0 register spills** across `sm_75`/`sm_80`/`sm_90a`, and up to **7.90x** (`gpu_disjoint_store_hoist`), **4.96x** (`gpu_runtime_pow2`), **3.97x** (`gpu_div_mod_const`), **1.68x** (`gpu_matmul`), **1.63x** (`gpu_mha_qk`), and **1.19x** (`gpu_align16_vec4`, ~230 GB/s GDDR6).

## Milestone Checklist

### Bootstrap (Complete)
- [x] Configure repo-local git identity (`Dominic Jack <thedomjack@gmail.com>`)
- [x] Create `.gitignore` and `prek.toml` (built-in hygiene hooks + `ruff`; `ty` as separate quality gate)
- [x] Establish `AGENTS.md` + Antigravity skills (`.agents/skills/`) with progressive disclosure
- [x] Document goals (`docs/GOALS.md`), git/agent workflow & quality gates (`docs/WORKFLOW.md`), and ADR framework (`docs/decisions/`)
- [x] Complete initial landscape & architecture research (`docs/research/01-landscape-and-design.md`)
- [x] Record ADR-0002 (pure-Mojo primary + optional comment desugaring) and ADR-0003 (Phase 1 `--emit llvm -g1` + Z3)

### Phase 0: Hint-Effectiveness Study (Complete — CPU & NVIDIA GPU)
- [x] Lock unified `uv` toolchain (`mojo 1.3.0`, `z3-solver 5.5.0`, `ruff`, `ty`, `pytest`, `prek`)
- [x] Build & run CPU microbenchmarks (`benchmarks/phase0/cpu_hints.mojo`): **2.02x** `div_mod_index`, **2.24x** `runtime_pow2_div`, **1.33x** `gather_checked`, **54%–98.4%** insn drops
- [x] Document CPU results & two real LLVM pitfalls in `docs/research/02-phase0-hint-benchmarks.md`
- [x] Build & run NVIDIA GPU Phase 0 microbenchmarks (`benchmarks/gpu_kernels/gpu_phase0_hints.mojo`): **7.90x** `gpu_disjoint_store_hoist`, **4.96x** `gpu_runtime_pow2`, **3.97x** `gpu_div_mod_const`, **1.19x** `gpu_align16_vec4`, **1.16x** `gpu_vec4_tail`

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

### Phase 1.75: Transformer Kernels, Hint Workbench & NVIDIA GPU Validation (Complete)
- [x] Zero-axiom sub-slice interval disjointness (`requires_disjoint_slices`, `prove_disjoint_slices`) via `(base_id, relative_byte_offset)`
- [x] GPU launch-coordinate bounds (`mojo/mover/gpu.mojo`: `gpu_launch_bounds`, `mark_divergent`) + static warp-divergence lint (`src/mover/divergence.py`: `[WARN: DIVERGENT_ASSUME]`)
- [x] Pure-function LICM/DCE hazard lint (`src/mover/lints.py`: `[WARN: PURE_FN_ASSUME]`) empirically backed on Mojo 1.3.0 / LLVM 20
- [x] `mover diff` CLI assembly diff workbench (`src/mover/diff.py`) + `--forbid-axioms` / `--deny-warnings` strict CI policy flags + `--target-accelerator` GPU sidecar `.nvptx.ll`/`.ptx` support
- [x] Stratified non-circular fixed-point overflow promotion + sign-guarded `sdiv`/`srem`/`shl`/`ashr`/`lshr` + sound `ZeroExt` narrow-leaf support in `src/mover/smt_hybrid.py`
- [x] Loop-exit upper-bound & unconditional invariant propagation + interprocedural `ensures` export for loop-bearing functions
- [x] Differential soundness fuzz suite (`tests/test_soundness_fuzz.py`) — 0 false proofs across adversarial 64-bit wrapping traps & 120 random formulas
- [x] `TileView2D` fused SwiGLU (zero-axiom split) & 4-loop `MHA QK^T` (**1.37x** speedup) + unified `benchmarks/run_all.py` harness
- [x] Record ADR-0005 (`docs/decisions/ADR-0005-subslice-gpu-and-cli-workbench.md`), Research Note 04 (`docs/research/04-tile-kernels-lints-and-soundness.md`), and GPU benchmark suite (`benchmarks/gpu_kernels/`)
- [x] Run Phase 0 + 6 NN GPU kernels on real NVIDIA GPU hardware (Tesla T4 `sm_75` + `sm_80`/`sm_90a` `ptxas`); measure PTX/SASS register counts, `v4` vectorization, and GPU speedups (`docs/research/05-gpu-hint-benchmarks.md`)

## Resolved Alignment Decisions

1. **Target hardware (2026-12-23):** Multi-target — local Apple Silicon CPU + remote NVIDIA GPU agents.
2. **Contract frontend (ADR-0002):** Pure-Mojo markers primary, optional `--comments` desugaring adapter for zero-dependency MAX forks.
3. **Toolchain (`uv` + `ruff` + `ty` + `prek`):** Unified `pyproject.toml` + `uv.lock` manages both Mojo and Python; `ty` runs as Gate 2 (outside `prek`).

## Session Log

### 2026-12-23 (Session 2) — NVIDIA GPU Benchmarks, First-Class NVPTX Support & Phase 1.75 Completion
- **Completed:**
  - Fixed Linux x86_64 portability in `src/mover/diff.py` (`idivq`/`divq`) and `tests/test_e2e_mojo.py` (ELF labels & `shrq`).
  - Fixed NVPTX `MOVER_MODE=verify` crash (`LLVM ERROR: Symbol name with unsupported characters`) via lossless `comptime` hex-encoding (`__mover_axiom*_hex_<hex>`) in `mojo/mover/contracts.mojo` and `src/mover/llvm_parser.py`.
  - Added end-to-end `--target-accelerator` support across `mover verify`, `mover build`, and `mover diff`: `ptx_kernel`/`amdgpu_kernel` IR parsing, GPU sidecar `.nvptx.ll` merging, PTX sidecar `.ptx` diffing, deterministic `llvm.nvvm.read.ptx.sreg.*` CSE in `src/mover/prover.py`, and sound `ZeroExt` narrow-leaf translation in `src/mover/smt_hybrid.py`.
  - Built and ran the 13-kernel NVIDIA GPU benchmark suite (`benchmarks/gpu_kernels/gpu_phase0_hints.mojo`, `gpu_nn_kernels.mojo`, `run_gpu_benchmarks.py`) on a Colab NVIDIA Tesla T4 (`sm_75`, CUDA 13.0, MAX `26.8.0`), plus `ptxas --verbose` SASS analysis across `sm_75`, `sm_80`, and `sm_90a`.
  - Recorded complete findings and 3 concrete Phase 2 MLIR compiler gaps in `docs/research/05-gpu-hint-benchmarks.md`, added `tests/test_gpu_nvptx.py`, and tore down the Colab GPU session cleanly (`Active assignments: 0`).
- **Tesla T4 (`sm_75`, `-O3`) Headline Results (24/24 obligations proven, 0 warnings, 0 regressions, 100% checksum match):**
  - `gpu_disjoint_store_hoist`: **7.90x** (`97.5 -> 12.3 us`, LICM load hoisting + store sinking)
  - `gpu_runtime_pow2`: **4.96x** (`883.6 -> 178.1 us`, `div.s64`/`div.u32` `2 -> 0`, regs `22 -> 20`)
  - `gpu_div_mod_const`: **3.97x** (`588.9 -> 148.3 us`, -39.0% PTX, regs `28 -> 18`)
  - `gpu_matmul` (`[512, 512, 1024]`): **1.68x** (`2244.6 -> 1337.2 us`, `ld.global.v4` `0 -> 2`, regs `38 -> 36`)
  - `gpu_mha_qk` (`[16, 512, 128]`): **1.63x** (`5409.0 -> 3308.5 us`, `ld.global.v4` `0 -> 2`)
  - `gpu_align16_vec4` (`[8192, 4096]`): **1.19x** (`1390.3 -> 1166.1 us`, 193 -> 230 GB/s, regs `22 -> 16`)
  - `gpu_vec4_tail`: **1.16x** (`-41.1%` PTX insns, `v4` `0 -> 2`)
  - `gpu_rmsnorm` (**1.07x**, `v4` `0 -> 4`), `gpu_rope` (**1.05x**, -25.8% PTX, regs `48 -> 40`, `v4` `0 -> 6`), `gpu_swiglu` (**1.02x**, zero-axiom split, `v4` `0 -> 3`), `gpu_softmax` (**1.01x**, regs `32 -> 26`, `v4` `0 -> 5`).
  - Empirical `[WARN: DIVERGENT_ASSUME]` probe (`bounds_divergent_prove`): confirmed a **0.94x** slowdown (`38.3 -> 40.7 us`) from emitting divergent per-element `assume` inside a GPU loop.
- **Next:** Begin **Phase 2 (MLIR Compiler Integration)** in a `modular/modular` fork to solve the 3 empirically isolated compiler gaps: (1) automatic `align 16` propagation across dynamic `r * cols` row offsets, (2) direct MLIR elimination of proven multi-term bounds checks without divergent `llvm.assume`, and (3) pure LLVM attribute lowering (`range`, `align`, `noalias`, `noundef`) to preserve `memory(none)` on pure `@no_inline` helpers.

### 2026-12-23 (Session 1) — Bootstrap through Phase 1.75 (CPU/Prover Complete, 6 Verified NN Kernels)
- **Completed:**
  - Built `mover` from scratch through v0.3: pure-Mojo contract markers + `--comments` desugaring, decoupled VIR + LLVM IR parser (`--emit llvm -g1`), Z3 `BitVec(64)` + stratified overflow-guarded `Int` hybrid solver, recursive nested loops (up to 4D), loop-exit invariants & loop-function `ensures` export, pointer alignment/non-null/disjointness lowered to native LLVM operand bundles, zero-axiom sub-slice interval disjointness, GPU launch-coordinate bounds + `[WARN: DIVERGENT_ASSUME]` + `[WARN: PURE_FN_ASSUME]`, `mover diff`, `--forbid-axioms`/`--deny-warnings` CI flags, and differential soundness fuzzing.
- **Unified Apple M4 (`-O3`) NN Kernel Results (`benchmarks/run_all.py`, 31/31 obligations proven, 100% bit-exact checksums):**
  - `RoPE`: **1.76x** (`68 -> 31` insns, -54.4%, `9 -> 3` branches)
  - `MHA QK^T` (4-level nested loop): **1.37x** (`85 -> 72` insns, -15.3%, `14 -> 10` branches)
  - `MatMul` (3-level nested loop): **1.13x** (`59 -> 34` insns, -42.4%, `11 -> 5` branches)
  - `RMSNorm`: **1.12x** (`52 -> 31` insns, -40.4%, `8 -> 4` branches)
  - `Softmax`: **1.01x** (`114 -> 86` insns, -24.6%, `13 -> 5` branches; scalar `exp`-bound)
  - `SwiGLU` (`TileView2D`, zero-axiom sub-slice split): **0.97x** (`89 -> 77` insns, -13.5%, `6 -> 3` branches; scalar `exp`-bound)
