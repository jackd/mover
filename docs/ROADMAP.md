# Roadmap

`mover` follows a **hypothesis-driven roadmap**: prove that compiler hints deliver real speedups first (Phase 0), build a rock-solid end-to-end verifier on stock Mojo (Phases 1–1.75), then integrate into Mojo's MLIR compiler and real MAX kernels (Phases 2–3).

---

## Phase 0: Hint-Effectiveness Study & Environment Setup *(CPU Complete; GPU Deferred to Remote Host)*

**Goal:** Empirically answer *"Which runtime assumptions actually make Mojo kernels faster, and what IR hint form (`assume(bool)` vs. LLVM operand bundles vs. IR attributes) does the backend actually exploit?"*

### Completed Deliverables
- Unified `uv` toolchain ([pyproject.toml](../pyproject.toml), [uv.lock](../uv.lock)): `mojo 1.3.0`, `z3-solver 5.5.0`, `ruff`, `ty`, `pytest`, plus `prek` pre-commit hygiene hooks.
- CPU microbenchmark suite ([benchmarks/phase0/cpu_hints.mojo](../benchmarks/phase0/cpu_hints.mojo)) and empirical study ([docs/research/02-phase0-hint-benchmarks.md](research/02-phase0-hint-benchmarks.md)):
  - **2.02x** on static power-of-2 index unpacking (`idx // 64`, `idx % 64`), **2.24x** on runtime power-of-2 coordinate unpacking (`sdiv` eliminated), **1.33x** on checked `Span` gather, and **54%–98.4%** assembly reduction.
  - Uncovered **two real LLVM pitfalls**: (1) `@llvm.assume` downgrades pure functions to `memory(inaccessiblemem: write)`, blocking caller LICM; (2) boolean `assume((Int(p) & 15) == 0)` fails to emit `align 16` and leaks `ptrtoint`.
- Accepted [ADR-0002](decisions/ADR-0002-contract-frontend-syntax.md) (pure-Mojo primary surface + optional comment desugaring) and [ADR-0003](decisions/ADR-0003-phase1-verification-ir.md) (`--emit llvm -g1` + Z3).

---

## Phase 1: End-to-End Prototype Verifier (`mover` v0.1) *(Complete)*

**Goal:** Build a sound end-to-end verifier on stock `mojo 1.3.0` that proves runtime contracts with Z3, reports counterexamples, audits trusted axioms, and refuses to emit hints if any obligation fails.

### Completed Deliverables
- Pure-Mojo contract module ([mojo/mover/contracts.mojo](../mojo/mover/contracts.mojo)) with `-D MOVER_MODE={off,debug_assert,verify,assume}`.
- Decoupled Verification IR ([src/mover/vir.py](../src/mover/vir.py)) + LLVM IR parser ([src/mover/llvm_parser.py](../src/mover/llvm_parser.py)) with `!DILocation` source-line unwinding and `Span` (`extractvalue`/`insertvalue`) tracking.
- Z3 bitvector prover ([src/mover/prover.py](../src/mover/prover.py)) with path-sensitive branching, short-circuit `requires` summaries, inductive natural-loop verification, interprocedural `requires`/`ensures`, concrete counterexamples, and Rattle-style Axiom Audit Report.
- `mover verify` / `mover build` CLI ([src/mover/pipeline.py](../src/mover/pipeline.py), [src/mover/cli.py](../src/mover/cli.py)) + unit & E2E soundness test suite.

---

## Phase 1.5: NN Kernel Hardening, Pointer Contracts & Comment Desugaring *(Complete)*

**Goal:** Scale `mover` from single-loop microbenchmarks to real multi-loop neural-network kernels, solve Phase 0 Pitfall 2 via native LLVM operand bundles, and prove out zero-dependency MAX-fork comment desugaring.

### Completed Deliverables
- **Nested & strided loops + Hybrid SMT ([src/mover/smt_hybrid.py](../src/mover/smt_hybrid.py), [ADR-0004](decisions/ADR-0004-hybrid-smt-and-operand-bundles.md)):**
  - Recursive nested-loop verification (2D/3D) + Z3-verified strided step-$k$ auto-invariants (`i % k == 0`).
  - Sound non-circular overflow-guarded `BitVec64 → Int` fallback (18.8 ms vs. >3,000 ms timeout on 2D `row * stride + col` bounds).
  - Post-dominator diamond collapsing (`_compute_ipdom`) eliminating `Span.__getitem__` panic-formatter path explosion.
  - Real Mojo parameter names & source snippets with carets in failure diagnostics ([src/mover/diagnostics.py](../src/mover/diagnostics.py)).
- **Verified Pointer Contracts + Native LLVM Operand Bundles:**
  - `requires_aligned`, `prove_aligned`, `axiom_aligned`, `requires_nonnull`, `requires_disjoint`, `prove_disjoint`, `axiom_disjoint` modeled via `(addr, base_id)` across `getelementptr` offsets and lowered directly to LLVM `["align"]`, `["nonnull"]`, `["separate_storage"]` bundles (solving Phase 0 Pitfall 2!).
- **4 Verified Neural-Network Kernels ([benchmarks/nn_kernels/nn_kernels.mojo](../benchmarks/nn_kernels/nn_kernels.mojo), [Research Note 03](research/03-phase15-nn-kernels-and-hints.md)):**
  - `RMSNorm` (**1.11x**, -93.8% insns), `Softmax` (0.98x, -85.1% insns), `RoPE` (**1.56x**, -94.4% insns), `MatMul` (**1.12x**, -93.0% insns) — all 13 obligations proven automatically with zero manual loop invariants.
- **Optional Comment-to-Marker Desugaring (`--comments`, [src/mover/desugar.py](../src/mover/desugar.py)):**
  - Zero-dependency `# @requires` / `# @ensures` / `# @axiom` support for MAX forks with exact original file/line remapping.

---

## Phase 1.75: Transformer Kernels, Hint Workbench & NVIDIA GPU Validation *(Complete)*

**Goal:** Add the remaining kernel-level verification primitives needed for real MAX transformer & GPU kernels (sub-slice disjointness, GPU launch coordinates + divergence lint, pure-function hazard lint, `mover diff`, strict CI policies), then validate on real NVIDIA GPU hardware.

### Completed Deliverables
1. **Zero-axiom sub-slice interval disjointness (`requires_disjoint_slices`, `prove_disjoint_slices`):**
   - Tracks `(addr, base_id, relative_byte_offset)` across `getelementptr` and `Span` views, proving non-overlapping splits inside the *same* allocation (e.g., fused SwiGLU `gate`/`up` rows) with zero trusted axioms.
2. **`TileView2D` SwiGLU & 4-loop Multi-Head Attention `QK^T` (`benchmarks/nn_kernels/tile_attention_swiglu.mojo`, `benchmarks/run_all.py`):**
   - Verified `TileView2D[origin]` dynamic strided struct (`swiglu_fused_kernel`: -13.5% insns, 6 → 3 branches) and 4-level nested `mha_qk_scores_kernel` (**1.37x** speedup, -15.3% insns, 14 → 10 branches on Apple M4).
   - Unified benchmark harness (`benchmarks/run_all.py`) automating `mover verify`, `mover diff`, timing, and bit-exact checksum checks across all 6 NN kernels.
3. **GPU launch-coordinate bounds, first-class NVPTX support & static hazard lints:**
   - `mojo/mover/gpu.mojo` (`gpu_launch_bounds`, `mark_divergent`) and `src/mover/divergence.py` (`[WARN: DIVERGENT_ASSUME]` for explicit markers + NVPTX/AMDGPU thread-ID intrinsics).
   - `src/mover/lints.py` (`[WARN: PURE_FN_ASSUME]`) catching Phase 0 Pitfall 1 on pure non-inlined helpers.
   - First-class `--target-accelerator` support across `verify`/`build`/`diff`, PTX-safe hex-encoded axiom symbols, sidecar `.nvptx.ll`/`.ptx` parsing, deterministic GPU sreg CSE, and sound `ZeroExt` narrow-leaf hybrid SMT.
4. **Prover completeness & soundness hardening ([ADR-0005](decisions/ADR-0005-subslice-gpu-and-cli-workbench.md), [Research Note 04](research/04-tile-kernels-lints-and-soundness.md)):**
   - Stratified non-circular overflow promotion + sign-guarded `sdiv`/`srem`/`shl`/`ashr`/`lshr` in `src/mover/smt_hybrid.py`.
   - Loop-exit upper-bound & unconditional invariant propagation + interprocedural `ensures` export for loop-bearing functions.
   - `mover diff` CLI command (`src/mover/diff.py`), `--forbid-axioms` / `--deny-warnings` strict CI policy flags, and randomized differential soundness fuzz testing (`tests/test_soundness_fuzz.py`).
5. **NVIDIA GPU Benchmark Suite & Empirical Study ([benchmarks/gpu_kernels/](../benchmarks/gpu_kernels/), [Research Note 05](research/05-gpu-hint-benchmarks.md)):**
   - Verified 13 NVPTX GPU kernels (7 Phase 0 + 6 Transformer kernels: `RMSNorm`, `Softmax`, `RoPE`, `MatMul`, `SwiGLU`, `MHA QK^T`) with 24/24 obligations proven and 0 warnings (`--deny-warnings`).
   - Measured real Tesla T4 (`sm_75`) speedups up to **7.90x** (`gpu_disjoint_store_hoist`), **4.96x** (`gpu_runtime_pow2`), **3.97x** (`gpu_div_mod_const`), **1.68x** (`gpu_matmul`), **1.63x** (`gpu_mha_qk`), and **1.19x** (`gpu_align16_vec4`, ~230 GB/s), 100% upgrade to 128-bit `ld/st.global.v4.b32`, 0 register spills across `sm_75`/`sm_80`/`sm_90a`, and empirical validation of `[WARN: DIVERGENT_ASSUME]` (0.94x regression under divergent `assume`).

### Exit Criteria *(Met)*
- [x] Reproducible NVIDIA GPU benchmark report (`docs/research/05-gpu-hint-benchmarks.md`) with PTX diffs, `ptxas` SASS register counts (`sm_75`/`sm_80`/`sm_90a`), and wall-clock GPU kernel timings.
- [x] Verified GPU kernel suite (using `mover.gpu_launch_bounds`) passing `mover verify --target-accelerator <sm> --deny-warnings` and `mover build`.

---

## Phase 2: MLIR Compiler Integration & Target-Specific Lowering

**Goal:** Move verification and hint-lowering into Mojo's MLIR stack (`modular/modular` fork) to solve the compiler-level gaps that pure Mojo user code cannot address alone.

### Deliverables
1. **Modular compiler fork setup** (built with Bazel in gitignored `external/` or tracked patch series).
2. **Native MLIR pass (`pop`/`kgen`/`llvm` dialects):**
   - Feeds post-elaboration MLIR directly into `mover`'s existing VIR → Z3 prover (reusing Phase 1–1.75's solver core unchanged!).
   - Integrates with MLIR's `IntegerRangeAnalysis` / `ValueBoundsOpInterface` for fast local bound propagation.
3. **Target-specific lowering fixes (driven by empirical data from Phases 0–1.75):**
   - **Solve Phase 0 Pitfall 1:** Preserve `memory(none)` / `memory(argmem: read)` on pure verified helpers (by encoding proven facts as pure LLVM parameter/return attributes like `range`, `noundef`, `align`, `noalias` or stripping consumed `@llvm.assume` late so caller LICM is never blocked!).
   - **Address any NVPTX/AMDGPU lowering gaps** uncovered in Phase 1.75 (e.g., warp-uniformity checks before emitting GPU `llvm.assume`, ensuring `align 16` lowers to `ld.global.v4`).

### Exit Criteria
- `mover` runs natively inside the Mojo compiler pipeline, preserving caller LICM on pure helpers and matching or beating Phase 1.75's GPU/CPU speedups.

---

## Phase 3: MAX Kernel Fork & Real-World Evaluation

**Goal:** Demonstrate practical effectiveness on real upstream MAX neural-network kernels with minimal, clean diffs.

### Deliverables
1. **Candidate kernel audit:** Identify 2–4 real MAX kernels in `/max/kernels` handling dynamic `TileTensor` shapes/strides where runtime guards, tail branches, or conservative memory ops cost performance.
2. **Minimal-diff MAX fork:** Annotate kernels using either pure-Mojo `mover` markers or `--comments` structured comments (zero `BUILD.bazel` edits!).
3. **Verification + Axiom Audit + End-to-End Benchmark Report:**
   - Prove internal kernel contracts automatically.
   - Publish the complete Rattle-style Axiom Audit Report (every assumption the MAX runtime/graph compiler must guarantee at kernel entry).
   - Benchmark verified MAX kernels vs. upstream MAX across realistic dynamic shapes and report honest wins and remaining limitations.

### Exit Criteria
- Reproducible end-to-end benchmark report on real MAX kernels with clear, actionable findings for upstream Mojo/MAX adoption.
