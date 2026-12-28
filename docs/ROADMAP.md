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

## Phase 2: Compiler Integration & Target-Specific Lowering *(Phase 2A Complete; Phase 2B Planned)*

**Goal:** Solve the three empirically isolated compiler-level gaps that source-level `@llvm.assume` hints cannot address alone, first via a standalone Verified LLVM IR Lowering Pass on stock Mojo (Phase 2A) and then via an upstream C++ LLVM pass inside `modular/modular` (Phase 2B).

### Phase 2A Completed Deliverables ([ADR-0006](decisions/ADR-0006-phase2-verified-ir-lowering.md), [Research Note 06](research/06-phase2-verified-ir-lowering.md))
- **Structured `ProvenModuleFacts` export (`src/mover/prover.py`):** Exports Z3-proven pure function signature bounds (`range`, `align`, `nonnull`), path-intersected per-instruction `load`/`store` alignment upgrades (with symbolic power-of-2 loop strides), non-loop-header constant branch folds, and warp-divergent contract line sets.
- **Verified LLVM IR Lowering Pass (`src/mover/ir_lower.py`, `mover lower` CLI):**
  - **Gap 1 solved (Pure `@no_inline` helpers):** Emits pure `range`/`align`/`nonnull` signature attributes and strips `__mover_*` markers with zero `@llvm.assume` calls, preserving LLVM `memory(none)`, folding `x // 4 -> lshr 2`, and restoring caller DCE and caller LICM (`O(1)` hoisted multiply vs. `O(n)` loop).
  - **Gap 2 solved (Automatic NVPTX `align 16`):** Upgrades `align 4 -> align 16` directly on proven vector loads/stores, emitting `ld/st.global.v4.b32` with zero manual `prove_aligned[16]` annotations (22 automatic vector alignment upgrades across all 6 Transformer GPU kernels).
  - **Gap 3 solved (Direct GPU bounds-check elimination):** Rewrites proven inner-loop `br i1 %cond` to `br i1 true`/`false` so `SimplifyCFG` eliminates inner-loop bounds checks and dead `cap` parameter loads with zero `@llvm.assume` calls and zero warp-divergence warnings.
- **Native Execution, Per-Instruction Rewrites & Agent DX ([ADR-0007](decisions/ADR-0007-phase2a-native-lowering-and-agent-dx.md), [Research Note 08](research/08-phase2a-native-lowering-and-max-expansion.md)):**
  - `mover lower --emit {llvm,asm,object,obj,shared-lib,exe}` compiling verified IR into native executables and `ctypes`-loadable shared libraries, plus 3-way `mover diff --lower` (`Off -> Assume -> Lower`) and hardened `--json` envelopes.
  - Per-instruction `sdiv`/`srem` → `udiv`/`lshr`/`and` rewrites, `noalias` + scoped `!alias.scope`/`!noalias` metadata, `"no-builtin-memcpy"` (eliminating Pitfall 4 `callq memcpy@PLT`), and LLVM 22→20 NVVM CTA barrier downgrade (`barrier.sync 0;`).
  - Human- and agent-readable counterexamples (`addr(p)`/`len(p)`, Mojo loop variable names, small minimized witnesses, boundary tags, callee `requires` snippets + repair hints) and `.agents/skills/mover-usage/SKILL.md`.

### Phase 2B Planned Deliverables (Upstream `modular/modular` C++ Pass)
1. **In-process C++ LLVM pass (`Mojo/lib/Compiler/ObjectCompiler/LLVM/Transforms/ApplyMoverFacts.cpp`):** Mirror `src/mover/ir_lower.py`'s exact `ProvenModuleFacts` contract directly inside `LLVMPassesPipeline.cpp` (eliminating the LLVM 22→20 syntax shim and enabling single-command native executable & CUDA cubin compilation).
2. **MLIR-level integration (`pop`/`kgen`/`llvm` dialects):** Optionally feed post-elaboration MLIR directly into `mover`'s VIR → Z3 prover alongside MLIR `IntegerRangeAnalysis`.

### Exit Criteria
- [x] **Phase 2A:** All three empirically isolated compiler gaps solved, native `--emit exe|shared-lib|object` + per-instruction div/rem/aliasing lowering verified across CPU x86_64 and NVPTX `sm_80`/`sm_89` (`tests/test_ir_lower.py`, `tests/e2e/`), and documented in Research Notes 06 & 08.
- [ ] **Phase 2B:** `mover` lowering pass integrated natively into a `modular/modular` C++ build on a high-memory build host.

---

## Phase 3: MAX Kernel Fork & Real-World Evaluation *(Complete)*

**Goal:** Demonstrate practical effectiveness on real upstream MAX neural-network kernels with minimal, clean diffs.

### Completed Deliverables ([Research Note 07](research/07-phase3-max-kernel-evaluation.md), [Research Note 08](research/08-phase2a-native-lowering-and-max-expansion.md))
1. **Candidate kernel audit (`modular/modular @ 342bd6a4`):** Audited 4 real upstream MAX kernel files (`nn/normalization.mojo`, `nn/softmax.mojo`, `nn/rope.mojo`, `nn/gather_scatter.mojo`) handling dynamic `TileTensor` shapes/strides, identifying hardcoded `alignment=1` loads, runtime `aligned_loads` branches, scalar tail loops, and per-token/per-thread bounds checks.
2. **Minimal-diff zero-dependency 9-kernel MAX suite ([benchmarks/max_kernels/](../benchmarks/max_kernels/)):** Annotated 5 CPU kernels (`max_rms_norm_cpu`, `max_softmax_step3_cpu`, `max_rope_apply_cpu`, `max_gather_checked_cpu`, plus zero-axiom `max_swiglu_fused` passing `--forbid-axioms --deny-warnings`) and 4 GPU kernels (`max_rms_norm_gpu_block`, `max_softmax_gpu_block`, `max_rope_gpu`, `max_gather_gpu`) using only `# @...` comments (`--comments`, zero `BUILD.bazel` or runtime edits, zero `mojo build` warnings).
3. **Verification + Axiom Audit + Live CPU & NVIDIA L4 GPU Benchmarks ([tests/test_max_kernels.py](../tests/test_max_kernels.py), [Research Note 07](research/07-phase3-max-kernel-evaluation.md), [Research Note 08](research/08-phase2a-native-lowering-and-max-expansion.md)):**
   - Proved **36/36** CPU obligations automatically (`0` warnings) and published the complete Rattle-style Axiom Audit across CPU and GPU kernels.
   - Measured `-48.6%` to `-65.8%` CPU x86_64 instruction drops + `19` automatic `align 1 -> align 16` upgrades, `0` external `memcpy@PLT` calls on `max_gather_checked_cpu` under Phase 2A, and `1.10x` on `max_rope_apply_cpu`.
   - Across all 4 MAX GPU kernels, eliminated **100%** of 1-byte global ops (`224 -> 0 -> 0` `b8` ops), emitted `40` 128-bit `ld/st.global.v4` ops, and measured live **NVIDIA L4 (`sm_89`, CUDA 13.0)** hardware speedups of **`2.41x` (`Assume`) / `2.40x` (`Lower`)** on `max_softmax_gpu_block` and **`1.55x` (`Assume`) / `1.57x` (`Lower`, bit-exact `0.0` diff)** on `max_gather_gpu` (`0` SASS spills across all 12 cubins).

### Exit Criteria *(Met)*
- [x] Reproducible end-to-end evaluation & benchmark reports on 9 real upstream MAX CPU/GPU kernels ([Research Note 07](research/07-phase3-max-kernel-evaluation.md), [Research Note 08](research/08-phase2a-native-lowering-and-max-expansion.md)) with automated tests (`tests/test_max_kernels.py`) and live NVIDIA L4 hardware timings.

---

## Phase 4: Targeted Lowering Polish, Agent Discovery & Advanced LLM Kernels *(Complete)*

**Goal:** Close the concrete performance and ergonomics gaps surfaced by our Phase 2A/3 CPU and NVIDIA L4 GPU measurements—without feature bloat—and extend verification to the most division-, bit-packing-, and shared-memory-heavy LLM kernels. *(Phase 2B upstream `modular/modular` C++ changes remain deferred/excluded.)*

### Completed Deliverables ([Research Note 09](research/09-phase4-lowering-suggest-and-llm-kernels.md))
1. **Host CPU target-feature lowering (`--mcpu` / `-mcpu=native` in `src/mover/ir_lower.py`):**
   - Passes `-mcpu=native` by default (overridable via `--mcpu`) to `opt-22` and `llc-22` on host CPU targets only (strictly isolated from NVPTX GPU targets), unlocking 512-bit AVX-512 codegen (`max_swiglu_fused` **~9.3x faster** than `--mcpu generic`, `1.31 ms` vs `12.15 ms`, bit-exact checksum; `max_gather_checked_cpu` down to `42` insns with `0` `memcpy@PLT`). Upgraded Phase 2A lowering to **LLVM 22 (`opt-22`/`llc-22`)**, dropped the LLVM 22→20 downgrade shim, and enabled automatic `-nvptx-short-ptr` for 32-bit NVPTX datalayouts.
2. **GPU loop-unroll & SASS register-pressure control (`--loop-unroll {auto,disable,<N>}`):**
   - Exports natural-loop backedge IR lines (`loop_backedge_lines`) in `ProvenFunctionFacts` and injects `!llvm.loop.unroll.disable` / `!llvm.loop.unroll.count` metadata with a duplicate-metadata guard, cutting live GPU SASS registers by **-34% to -70%** (`Softmax 60 -> 32`, `RMSNorm 47 -> 31`, `MoE 42 -> 24`, `Gather 46 -> 14`) with zero spills (`--loop-unroll 2` boosts Softmax `Lower` by `+4.8%` to **3.32x** over `Off`).
3. **Contract discovery assistant (`mover suggest`):**
   - Strictly read-only CLI (`src/mover/suggest.py`) reusing `verify_module(collect_facts=True)` across 5 impact-ranked detectors (`alignment`/`div_rem` high, `loop_bounds`/`aliasing` medium, `float_math` low) to propose minimal `# @requires` / `# @requires_aligned` / `# @requires_disjoint` / float contracts—never editing files or proposing `axiom`.
4. **Sound per-instruction fast-math flags (`isfinite` / `positive` / `nonneg` float preconditions):**
   - Added 9 float contract primitives (`requires_*`/`prove_*`/`axiom_*` across `SIMD`, `Pointer`, and `Span`, plus `# @requires(eps > 0.0)`) backed by a sound 7-state IEEE-754 abstract-interpretation lattice (`src/mover/fp_analysis.py`) with flow-sensitive disjointness and mixed-width store type-punning invalidation, emitting per-instruction `nnan`/`ninf` without unsafe global `-ffast-math`.
5. **Quantized MatMul (`int4`/`int8`/`fp8`) & MoE routing kernel suite:**
   - Added zero-dependency `--comments` MAX GPU kernels (`max_gpu_quant_matmul.mojo`, `max_gpu_moe_routing.mojo`), eliminating PTX group-index divisions and achieving live GPU speedups of **1.70x (`int4`)**, **1.44x (`int8`)**, **1.43x (`fp8`)** (**1.32x–1.55x** over `Assume`, `0.0` diff vs `Off`) and **3.01x** on MoE Top-K Routing (`0.0` diff vs NumPy reference).
6. **FlashAttention / Fused Attention verification (`ptr addrspace(3)` shared memory) & Verified Mojo-Level Intrinsics:**
   - Modeled `ptr addrspace(3)` shared-memory alignment and strict global-vs-shared disjointness (conservatively keeping `external addrspace(3)` dynamic smem non-disjoint) in `vir.py`/`llvm_parser.py`/`prover.py`, and fixed GPU sidecar shared-global merging (`_merge_sidecar_vir`).
   - Added `@always_inline` verified Mojo-level intrinsics (`verified_load`, `verified_store`, `verified_div_pow2`, `verified_mod_pow2`) in `mojo/mover/contracts.mojo` that enforce Z3 obligations in `verify` mode and lower natively inside stock `mojo build -O3` (`assume` mode), proving **14/14** obligations on Causal FlashAttention (`411 -> 207` PTX lines, `b8: 128 -> 0`, `v4: 0 -> 8`, `loc_r=6`) and **17/17** on Quantized MatMul with zero standalone `opt-22` regression.

### Exit Criteria *(Met)*
- [x] `mover lower --emit exe` with host target features matches or outperforms `MOVER_MODE=assume` on `max_gather_checked_cpu` and `max_swiglu_fused` with 100% checksum parity.
- [x] `mover suggest` accurately identifies missing alignment, division, bounds, aliasing, and float-math contracts on unannotated MAX kernels (`tests/test_suggest.py`, `tests/e2e/`).
- [x] Verified quantized MatMul / MoE and FlashAttention kernels benchmarked in a single batched Colab GPU session (`NVIDIA Tesla T4`, `sm_75`, `0` spills across all 38 cubins, verified session teardown) with measurable PTX/SASS and runtime wins ([Research Note 09](research/09-phase4-lowering-suggest-and-llm-kernels.md)).

---

## Phase 5: GPU Correctness Verification, Host→GPU Proofs & Agent Scale *(Complete — Live GPU Execution Benchmarks Deferred)*

**Goal:** Extend `mover` beyond compiler hints into high-value GPU safety/performance verification that no existing Mojo/CUDA compiler performs statically, close the host→GPU trust boundary, and make iterative agent verification fast across multi-file kernel codebases.

### Completed Deliverables ([ADR-0008](decisions/ADR-0008-phase5-gpu-correctness-launch-and-scale.md), [Research Note 10](research/10-phase5-gpu-correctness-launch-and-scale.md))
1. **Static GPU Correctness & Performance Proofs (`F19`–`F21`, Zero-Cost Static Bug-Finding):**
   - **Divergent-barrier deadlock detection (`[ERROR: DIVERGENT_BARRIER]`):** Extended `src/mover/divergence.py` with a coupled `div_vars` ↔ `div_blocks` fixed-point (tainting `PhiInst` on divergent predecessors and guarding 2D/3D `tid.x // 32` sanitization on `bdim.x % 32 == 0`) to flag any `barrier()` / `syncwarp()` (`@llvm.nvvm.barrier.*`, `bar.warp.sync`, `amdgcn.s.barrier`, or inline PTX `bar.sync`/`barrier.sync`) reached under a thread-divergent path condition as a failing `divergent_barrier` obligation.
   - **Shared-memory bank-conflict verification (`prove_bank_conflict_free`):** Reuses `mover`'s `ptr addrspace(3)` symbolic address model to run a 2-thread QF_BV Z3 query (`tid1 <u tid2` in the same warp transaction group), returning an explicit `{"tid1", "tid2", "bank"}` counterexample on collision. Proves FlashAttention's 8-way XOR swizzle (`tid & 7`) conflict-free (`9/9` obligations) while rejecting colliding `tid & 3` / unswizzled layouts.
   - **Hopper/Blackwell (`sm_90a` / `sm_100`) async-copy & TMA invariants:** Added `AddressSpace.global`/`AddressSpace.shared` (`_as1`/`_as3`) alignment overloads and 4-argument `(p1, len1, p2, len2)` slice disjointness, verifying 16B `cp.async.cg`, 128B TMA tile alignment, and pairwise non-overlap of multi-stage ping-pong shared-memory buffers (`stage 0` vs. `stage 1`) on `sm_90a` and `sm_100`.
2. **End-to-End Host → GPU Launch Verification & Multi-Versioning (`F22`–`F23`):**
   - **Host-to-GPU launch contract checking:** Automatically asserts zero-axiom NVPTX/AMDGPU ISA sreg invariants on `is_gpu_kernel` functions, models `LegacyDeviceContext::enqueue_create_buffer` as fresh 256B-aligned disjoint device buffers, and verifies `_load_function`/`_enqueue_packed_checked` call sites (`block_dim` → `bdim`, `grid_dim` → `gdim`, host buffer alignment/disjointness/scalars/floats) against the target GPU kernel's `requires*`. Proves `benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo` end-to-end with **0 boundary axioms, 0 entrypoint preconditions, and 0 warnings** (`--forbid-axioms --deny-warnings`).
   - **Verified runtime fast-path multi-versioning:** Single-source CPU and GPU kernels with an explicit runtime guard (`if Int(p) % 16 == 0 and cols % 4 == 0:`) verify all `verified_*` intrinsics in the fast branch with 0 axioms while keeping a safe unaligned/odd fallback.
3. **Targeted Verified Mojo-Level Intrinsics & Interprocedural Coverage (`F24`–`F25`):**
   - **`verified_inbounds_load`, `verified_inbounds_store`, and `verified_unreachable()`:** Prove `0 <= idx < len` (or dead error branches) in `verify` mode using verify-only markers (`emits_assume=False`, zero false `DIVERGENT_ASSUME`/`PURE_FN_ASSUME` warnings) and lower to zero-bounds-check access or `assume(False)` in native `mojo build -O3` (`assume` mode).
   - **Interprocedural pointer & float summaries:** Propagate `ensures_aligned[align]`, `ensures_disjoint`, and `ensures_isfinite`/`positive`/`nonneg` (pure-Mojo and body/signature `--comments`) across `@no_inline` helper boundaries in `prover.py` and `fp_analysis.py` (fail-closed: only exported when callee `ensures` are `PROVEN` and caller satisfies all callee `requires`).
4. **Agent-First Scale & Ergonomics (`F26`–`F28`):**
   - **Function-level incremental Z3 cache (`src/mover/cache.py`):** Content-hashes normalized VIR (per-file relative lines), options, and transitive callee summaries into `.mover-cache/z3_cache/v1/` with `--no-cache` / `--cache-dir`, strict fail-closed JSON validation, and additive `--json` `"cache"` stats.
   - **Actionable missing-precondition synthesis in `--json` (`src/mover/diagnostics.py`):** Emits structured `candidate_preconditions` (`contract_mojo`, `contract_comment`, `category`, `confidence`, `rationale`) on every failed/unknown obligation (`[]` on `PROVEN`, never emitting `axiom`).
   - **Repo-wide `mover audit` (`src/mover/audit.py`):** Strictly read-only directory summary reporting verified kernels, proven obligations, axioms by file, cache stats, and top `mover suggest` opportunities in human or `--json` format, documented in `.agents/skills/mover-usage/SKILL.md`.

### Explicit Non-Goals (Anti-Bloat Guardrails)
- **No `inbounds` / `nsw` / `nuw` lowering pass:** Empirically measured as `0` PTX change on 5/7 GPU kernels and `0` AVX-512 change on CPU ([Research Note 09 § 5.5](research/09-phase4-lowering-suggest-and-llm-kernels.md)).
- **No general nonlinear invariant synthesis or full ULP floating-point error proofs:** High solver fragility and timeout risk with low ROI for NN kernels.
- **No legacy LLVM/Mojo compatibility shims:** Track MAX/Mojo's current LLVM version cleanly.

### Exit Criteria *(Met Offline; Live GPU Execution Benchmarks Deferred)*
- [x] Static `[ERROR: DIVERGENT_BARRIER]` and `prove_bank_conflict_free` verified on positive and adversarial negative GPU kernels (including FlashAttention XOR swizzle `tid & 7` vs. unswizzled/colliding `tid & 3` baseline) (`tests/test_gpu_correctness.py`, `tests/e2e/`).
- [x] Host → GPU launch contract checking proves `benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo` with **0 boundary axioms** (`--forbid-axioms --deny-warnings`) from host launcher through `sm_80` GPU PTX (`tests/test_host_gpu_launch.py`, `tests/e2e/`).
- [x] `verified_inbounds_load`/`verified_inbounds_store`/`verified_unreachable`, interprocedural pointer/float summaries, incremental Z3 caching, `candidate_preconditions`, and `mover audit` covered by automated unit, Tier 5 white-box adversarial (`41/41`), and opaque-box E2E (`231/231`) tests (**584/584** total passing, `0` skipped).
- [ ] *Deferred (no GPU access in current environment):* Live GPU hardware execution benchmarks for Phase 5 kernels (all NVPTX compilation targeting `sm_75`/`sm_80`/`sm_90a`/`sm_100` and local LLVM 22 / Z3 verification passed locally).
