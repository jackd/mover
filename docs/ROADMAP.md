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

## Phase 5: GPU Correctness Verification, Host→GPU Proofs & Agent Scale *(Complete)*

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

### Exit Criteria *(Met)*
- [x] Static `[ERROR: DIVERGENT_BARRIER]` and `prove_bank_conflict_free` verified on positive and adversarial negative GPU kernels (including FlashAttention XOR swizzle `tid & 7` vs. unswizzled/colliding `tid & 3` baseline) (`tests/test_gpu_correctness.py`, `tests/e2e/`).
- [x] Host → GPU launch contract checking proves `benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo` with **0 boundary axioms** (`--forbid-axioms --deny-warnings`) from host launcher through `sm_80` GPU PTX (`tests/test_host_gpu_launch.py`, `tests/e2e/`).
- [x] `verified_inbounds_load`/`verified_inbounds_store`/`verified_unreachable`, interprocedural pointer/float summaries, incremental Z3 caching, `candidate_preconditions`, and `mover audit` covered by automated unit, Tier 5 white-box adversarial (`41/41`), and opaque-box E2E (`231/231`) tests (**584/584** total passing, `0` skipped).
- [x] Live single-session batched Colab Tesla T4 (`sm_75`) benchmarks completed (`0` spills across all 12 cubins, verified session teardown): Causal FlashAttention `verified_load`/`store` + `tid & 7` swizzle hits **`555.30 μs`** (**`9.72x`** vs. `Off`, **`2.76x`** faster than `mover lower`, **`+6.6%`** over unswizzled), Zero-Axiom Host→GPU RMSNorm **`2.44x`**, Verified Multi-Versioning **`2.22x`** fast path / **`1.00x`** safe fallback ([Research Note 10 § 5](research/10-phase5-gpu-correctness-launch-and-scale.md)).

---

## Phase 6: Verbatim Production MAX Kernel Audit & Missed-Optimization Hunting *(Complete)*

**Goal:** Target **verbatim, hand-optimized production serving kernels** from `modular/modular` (via concrete specialization harnesses, zero upstream C++ changes) to systematically hunt for missed optimizations (surviving `sdiv`/`srem`, `alignment=1` fallbacks, missing `noalias`, NaN-guard overhead, bank conflicts) and latent GPU safety bugs—measuring every candidate on real GPU hardware before claiming any win.

### Completed Deliverables
1. **Milestone 6A — Verbatim Production Instantiation Harnesses & PTX Opportunity Scanner (`benchmarks/upstream_max_audit/`):**
   - Built 5 thin concrete specialization harnesses (`01_kv_cache_flash_attention.mojo`, `02_moe_routing_gather.mojo`, `03_quant_dequant_matmul.mojo`, `04_rmsnorm_softmax.mojo`, `05_rope.mojo`) instantiating verbatim production MAX `.mojoc` packages (`107/107` NVPTX `.nvptx.ll` and `-O3` `.ptx` sidecars, `100,175` PTX instructions on `sm_80`).
   - Built `benchmarks/upstream_max_audit/scan_opportunities.py` (counting `div`/`rem`, unaligned `b8` loads/stores, `v4` vector loads/stores, genuine PTX NaN guards, branches, barriers, and shared-memory ops + `mover suggest`/`mover audit` probes) and published the ranked [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (`28` recorded IR/prover friction items).
2. **Milestone 6B — Production IR & Prover Hardening (`tests/test_phase6b_ir_hardening.py`: `25/25`):**
   - Added sound BF16/FP16 (`bfloat`/`half`) packed `bitcast`/`i128` tracking and NVPTX `.ftz.` abstract-interpretation rules in `src/mover/fp_analysis.py`, `half`/`bfloat`/`±inf`/`f0x<8-hex>` literal normalization and implicit-align injection in `src/mover/ir_lower.py`, and backward-compatible `address_space` FP `Pointer` overloads in `mojo/mover/contracts.mojo`.
   - Added `"i128"` layout + multi-index constant/dynamic GEP lowering in `src/mover/llvm_parser.py`, multi-level `extractvalue` pointer-root tracking in `src/mover/fp_analysis.py`, 128B alignment upgrades + `_MAX_EXPANDED_AGG_LEAVES = 128` + fail-closed tiny pure stdlib/MAX wrapper summaries in `src/mover/prover.py`.
3. **Milestone 6C — Verified Minimal-Diff Patches & Apples-to-Apples GPU Evaluation ([Research Note 11](research/11-phase6-verbatim-max-audit.md)):**
   - Applied minimal-diff `# @...` / `verified_*` patches to local copies of the top 5 opportunities under `benchmarks/upstream_max_audit/patched/` (`40/40` proven, `0` failed, `0` unknown, `0` warnings under `--deny-warnings`; `01_rope_ragged_patched.mojo` and `02_kv_cache_gather_patched.mojo` pass `--forbid-axioms`).
   - Executed a single batched Colab NVIDIA Tesla T4 (`sm_75`) benchmark (`benchmarks/upstream_max_audit/run_phase6c_gpu_bench.py`, `phase6c_gpu_results.json`; `0` spills, `0` stack bytes, `0.0` `max_abs_diff_vs_off` across all 15 variants, verified session teardown): `rope_ragged_patched` **`5.45x`** (`805.5 -> 147.7 μs`), `kv_cache_gather_ragged_patched` **`2.59x`** (`120.9 -> 46.6 μs`), `topk_bitonic_patched` **`1.78x`** (`746.7 -> 419.4 μs`), `softmax_split_partial_patched` **`1.49x`** (`957.9 -> 642.9 μs`), `scaled_fp8_quant_patched` **`1.23x`** (`328.5 -> 267.1 μs`).

### Exit Criteria *(Met)*
- [x] Ranked Production Opportunity Matrix across 5 verbatim `modular/modular` GPU kernel families (`107` NVPTX kernels, `100,175` PTX instructions) with exact PTX metrics and `mover suggest` output ([`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md)).
- [x] `bfloat16`/`float16` float analysis and verbatim `LayoutTensor`/`i128` IR gaps resolved with unit + adversarial tests (`tests/test_phase6b_ir_hardening.py`: `25/25`, plus Tier 5 adversarial regression coverage).
- [x] Apples-to-apples live Tesla T4 GPU benchmark comparing verbatim production MAX `Off` vs. `mover`-verified patches (`1.23x`–`5.45x`, `0` spills, `0.0` diff) documented in [Research Note 11](research/11-phase6-verbatim-max-audit.md).

---

## Phase 7: High-Payoff Moonshots *(Complete — Empirical Kill-Switches Evaluated)*

**Goal:** Explore ambitious, high-upside directions where formal proofs unlock capabilities that neither human kernel engineers nor existing compilers have today. Every moonshot was **time-boxed with an explicit empirical kill-switch** so we failed fast on dead ends and doubled down only on genuine breakthroughs ([Research Note 12](research/12-phase7-moonshots-and-killswitches.md), [ADR-0009](decisions/ADR-0009-phase6-7-production-and-moonshots.md)).

### Evaluated Moonshots & Honest Kill-Switch Verdicts
1. **Moonshot 7.1 — Swizzle & Shared-Memory Layout Synthesis (`mover synth-swizzle`) — PASS (`0.602 s` total across 6 tiles, budget `< 10 s`):**
   - Implemented finite verified template search over CuTe `Swizzle<B,M,S>` + minimal row padding backed by Z3 `QF_BV` bank-conflict, bijection, in-bounds, and alignment proofs (`src/mover/synth_swizzle.py`, `tests/test_synth_swizzle.py`: `8/8`).
   - Synthesized and proved all 6 benchmark tiles in **`601.5 ms` (`0.602 s`)** total with **`0.0%`** shared-memory overhead (independent brute-force verification across 33 tile configs confirmed 100% soundness).
2. **Moonshot 7.2 — Proof-Guided Automatic Kernel Multi-Versioning (`mover multiversion`) — PARTIAL PASS (`2/3` live T4 kernels pass):**
   - Implemented Mojo source-level fast-path cloning (`src/mover/multiversion.py`, `tests/test_multiversion_synth.py`: `8/8`) with per-site Z3 alignment-upgrade probes and strict `--forbid-axioms --deny-warnings` gating.
   - Live Tesla T4 (`sm_75`) kill-switch (`4096×4096` aligned / `4096×4095` odd): `max_gpu_rmsnorm` (**`5.73x`** aligned, `-1.00%` odd, `+9.52%` regs, `0` spills) and `max_gpu_softmax` (**`3.69x`** aligned, `+1.57%` odd, `0%` regs, `0` spills) **PASS**; `max_gpu_rope` (**`1.73x`** aligned, `+6.27%` odd > `5%` cap) **FAILS** the fallback threshold (honestly documented; host-side dispatch recommended when odd shapes are hot on very short kernels).
3. **Moonshot 7.3 — Static GPU Shared-Memory Data-Race Verification (`prove_race_free`) — PASS (`227–886 ms/kernel`, budget `< 5 s/kernel`):**
   - Implemented CTA-barrier-delimited phase extraction with loop-backedge separation (`src/mover/divergence.py`) and 3D CTA 2-thread `QF_BV` conflict checking (`src/mover/prover.py`, `mojo/mover/gpu.mojo`, `tests/test_race_free.py`: `11/11`).
   - Proved all 3 real MAX kernels non-vacuously (`max_gpu_flash_attention.mojo` **`227.1 ms`**, `max_gpu_rmsnorm.mojo` **`290.8 ms`**, `max_gpu_softmax.mojo` **`886.1 ms`**) while catching removed mid-loop and trailing barriers with exact `{"tid1", "tid2", "offset"}` witnesses (`[ERROR: SHARED_MEM_RACE]`).
4. **Moonshot 7.4 — Closed-Loop Proof-Guided GPU Auto-Tuner (`mover tune`) — KILL-SWITCH TRIGGERED (`4/9 < 7/9` within 5% of empirical T4 winner -> `advisory` mode):**
   - Implemented single-verify (`verify_passes == 1`) multi-variant Pareto search (`src/mover/tune.py`, `tests/test_tune.py`: `6/6`) over `native_assume` + `lower --loop-unroll {auto,disable,2,4}` with `ptxas --verbose` and offline PTX fallback.
   - Live Tesla T4 (`sm_75`) 9-kernel validation: static heuristics landed within 5% of the empirical winner on **`4/9`** kernels (`4/4` HIT on memory-bound `rmsnorm`/`rope`/`gather`/`moe_routing`; `0/4` MISS on compute/ILP-bound unrolled loops `quant_matmul_{int4,int8,fp8}` and `flash_attention`; `0/1` MISS on `softmax`). Kill-switch honestly enforced by locking `TuneReport.selection_mode = "advisory"` and documenting the root cause in [Research Note 12](research/12-phase7-moonshots-and-killswitches.md).
5. **Moonshot 7.5 — Verified Tensor-Core (`mma`) & TMA Fragment Layout Proofs (`prove_mma_fragment_layout`, `prove_tma_swizzle_box`) — IR-ONLY KILL-SWITCH TRIGGERED -> PURE-MOJO PIVOT PASS:**
   - Live `sm_80` probe confirmed Mojo flattens `TileTensor` to 1D GEPs and scatters `d_frag` through `[4 x ptr]` stack arrays before LLVM IR, triggering the IR-only recovery kill-switch.
   - Pivoted cleanly to verify-only pure-Mojo coordinate contracts (`prove_mma_fragment_layout[shape, operand](lane_id, reg_idx, row, col)` and `prove_tma_swizzle_box[swizzle_bytes](base_ptr, box_rows, box_cols, elem_bytes)`) backed by Z3 `QF_BV` proofs against exact NVIDIA PTX ISA specs (`tests/test_mma_tma_layouts.py`: `6/6`).

---

## Phase 8: High-Leverage Follow-Ups & Modern GPU Validation *(Complete — 8.1–8.4; 8.5 External / Deferred)*

**Goal:** Turn the empirical lessons from Phases 6 and 7 into lean, high-payoff upgrades—zero speculative bloat, every item directly motivated by measured gaps—while tracking standalone upstream MAX PR candidates in [`docs/UPSTREAM_MAX_PRS.md`](UPSTREAM_MAX_PRS.md).

### Completed Workstreams ([Research Note 13](research/13-phase8-modern-gpu-and-followups.md))
1. **8.1 — Host-Side Kernel Multi-Versioning (`mover multiversion --dispatch=host`) — COMPLETE:**
   - *Delivered:* Emits separate `<kernel>_aligned` (pure-Mojo `requires_aligned[16]`/`requires` + Z3-probed `alignment=16`) and unmodified `<kernel>_fallback` GPU kernels, hoisting the runtime guard into `DeviceContext.enqueue_function` via `__mv_dispatch_<K>` helpers with once-evaluated host temps and strict `--forbid-axioms --deny-warnings` verification (`src/mover/multiversion.py`, `tests/test_multiversion_host.py`: `27/27`, plus Tier-5 hardening).
   - *Measured Result (Tesla T4 `sm_75`):* Eliminated Phase 7.2's RoPE odd-shape penalty (`+6.55% -> +0.04%`), Softmax (`+0.99% -> -0.01%`), and RMSNorm (`-0.84%`), with **`1.56×–3.60×`** aligned speedups, `0 B` spills, and **`-23.8%` to `-40.5%`** aligned register reductions (strict harness parity-gate caveats documented honestly in Research Note 13 §4.3).
2. **8.2 — Live Empirical Micro-Benchmarking Backend for `mover tune` (`mover tune --bench`) — COMPLETE:**
   - *Delivered:* Added `--bench`, `--bench-cmd`, `--bench-results`, `--emit-variants-dir`, and fail-closed `--max-abs-diff-tol` parity gating with `verify_passes == 1` verify-before-bench enforcement (`src/mover/tune.py`, `tests/test_tune.py`: `60/60`, plus Tier-5 hardening), elevating `TuneReport.selection_mode` from `"advisory"` to `"empirical"`.
   - *Measured Result (Tesla T4 `sm_75`):* Selected the exact empirical optimal variant on **`9/9`** MAX GPU kernels (`1.0000×` ratio on all `9/9`, `0.0` `max_abs_diff`) vs **`4/9`** static advisory (`ptxas` and offline).
3. **8.3 — Fold Phase 6A PTX Opportunity Scanner & `--include-imports` into `mover audit` — COMPLETE:**
   - *Delivered:* Promoted reusable PTX scanner (`src/mover/ptx_scanner.py`: `b8`/`v4`, `div`/`rem`, NaN guards, `local_mem_insns`, `ptxas` `regs`/`spill_bytes`/`stack_bytes`) + `--ptx`, `--include-imports` (with `500 KB` sidecar IR cap), `--filter-module`, and `--format markdown`/`--output-md` into `mover audit` (`src/mover/audit.py`, `tests/test_audit_ptx.py`: `23/23`), preserving exact 15-key JSON backward compatibility when `--ptx` is off.
   - *Measured Result:* Reproduces Phase 6A's 5-harness opportunity matrix bit-for-bit (**`107/107`** kernels, **`100,175`** PTX insns, `257` div/rem, `1,101` `b8`, `812` `v4`, `498` NaN guards, `6,200` smem ops, `710` barriers) with zero ad-hoc scripts.
4. **8.4 — Newer NVIDIA GPU Architecture Validation & Research Note 13 — COMPLETE (`sm_75` Fallback; `sm_80+` Blocked by Colab HTTP 503):**
   - *Delivered:* Unified single-session GPU driver (`benchmarks/phase8_gpu_validation/run_phase8_gpu_validation.py`), committed raw JSON (`benchmarks/phase8_gpu_validation/results_phase8_gpu.json`), and [Research Note 13](research/13-phase8-modern-gpu-and-followups.md).
   - *Measured Result:* Probed `L4` (`sm_89`), `A100` (`sm_80`), and `H100` (`sm_90a`) first — all three returned Google Colab HTTP 503 (`H100` after ~194 s wait, logged verbatim). Executed all 4 parts (`78` cubins) in one batched Colab **Tesla T4 (`sm_75`)** session with immediate verified teardown: Part A Phase 6C `1.22×–5.59×` (`0.0` diff, `0 B` spills), Part B 8.1 host-dispatch, Part C 8.2 `9/9` empirical tune, and Part D FlashAttention `3.45×` + Ping-Pong Swizzle `8.93×` (`0.0` diff vs both `off` and NumPy).
5. **8.5 — Upstream `modular/modular` PR Submissions *(External / Deferred)*:**
   - Tracked separately in [`docs/UPSTREAM_MAX_PRS.md`](UPSTREAM_MAX_PRS.md) (`nn/rope.mojo`, `nn/kv_cache_gather.mojo`, `linalg/fp8_quantization.mojo`, and `block.sum[256]` 3D CTA launch guard); no upstream repository modifications in Phase 8.

### Exit Criteria *(Met for 8.1–8.4; 8.5 External/Deferred)*
- [x] `mover multiversion --dispatch=host` eliminates odd-shape GPU latency overhead (`+6.55% -> +0.04%` on RoPE, `0 B` spills) while preserving aligned speedups (`1.56×–3.60×`) and passing `--forbid-axioms --deny-warnings`.
- [x] `mover tune --bench` selects the true empirical winner on `9/9` MAX GPU kernels (`selection_mode == "empirical"`, `0.0` diff, `verify_passes == 1`).
- [x] `mover audit --ptx --include-imports` reproduces Phase 6A's `107`-kernel opportunity matrix bit-for-bit with unified JSON/Markdown output and full E2E/Tier-5 coverage.
- [x] Single-session batched live GPU validation + Research Note 13 published (`results_phase8_gpu.json`, verified Colab teardown, honest `L4`/`A100`/`H100` HTTP 503 provenance).
- [ ] Upstream `modular/modular` PR submissions *(external / deferred — tracked in [`docs/UPSTREAM_MAX_PRS.md`](UPSTREAM_MAX_PRS.md))*.

---

## Engineering Polish & Architectural Opportunities *(Post-Review Backlog)*

High-ROI, low-risk improvements identified during the full-codebase audit that tighten existing phases without introducing new solver theories:

1. **Shared `.mover-cache` IR-emit reuse across `mover suggest`, `mover audit`, and `mover tune`:**
   - `suggest_file` ([src/mover/pipeline.py](../src/mover/pipeline.py)), `tune_file` ([src/mover/tune.py](../src/mover/tune.py)), and `audit_directory`'s suggestion pass ([src/mover/audit.py](../src/mover/audit.py)) currently compile inside ephemeral `TemporaryDirectory` workspaces when `cache_dir` is omitted, discarding the SHA-256 content-addressed `.ll` cache (`ir_cache/v1/`). Routing read-only IR emission through `<repo>/.mover-cache` (honoring `--cache-dir` and `--no-cache`) cuts warm `suggest → verify → tune` agent iterations by **3–5×**.
2. **Selective `@llvm.assume` preservation alongside `div_rem` rewrites in `ir_lower.py`:**
   - When `lower_llvm_ir` ([src/mover/ir_lower.py](../src/mover/ir_lower.py)) rewrites `sdiv`/`srem` instructions in a non-pure CPU function, `fn_has_div_rem_rewrites` currently suppresses all remaining `@llvm.assume` calls in that function—dropping unrelated scalar range or `["separate_storage"]` hints not already captured by signature attributes or `!alias.scope`. Filtering only assumptions whose condition operands solely guard rewritten division/remainder sites preserves orthogonal CPU vectorization and CSE hints.
3. **32-bit shared-memory warp-broadcast awareness in `prove_bank_conflict_free` & `mover synth-swizzle`:**
   - NVIDIA shared memory broadcasts an identical 32-bit word (`byte_addr_1 >> 2 == byte_addr_2 >> 2`) to multiple threads in a warp in a single cycle without a bank conflict (e.g., reading a per-row scale factor or shared bias). Supporting an explicit read-broadcast mode (`allow_broadcast: Bool = False` on `prove_bank_conflict_free` and `--broadcast-reads` on `mover synth-swizzle`) prevents false bank-conflict failures and unnecessary padding on broadcast-heavy reduction/quantization tiles.
4. **Shared-memory (`smem`) aware SM occupancy estimation in `mover tune`:**
   - `parse_ptxas_verbose` ([src/mover/tune.py](../src/mover/tune.py)) currently parses register, spill, and stack bytes from `ptxas --verbose` while ignoring `<N> bytes smem`, so `estimate_sm_occupancy_pct` bounds active warps per SM by register count alone. Parsing static shared-memory bytes (plus optional `--dynamic-smem-bytes`) and intersecting against per-architecture SM shared-memory limits (`64 KB` `sm_75`, `164 KB` `sm_80`, `228 KB` `sm_90a`) sharpens occupancy ranking for tile-heavy GEMM and FlashAttention kernels.
5. **Symmetric `AddressSpace` (`GLOBAL` / `SHARED`) overloads on `*_disjoint` and `*_nonnull` ([mojo/mover/contracts.mojo](../mojo/mover/contracts.mojo)):**
   - `*_aligned` and float pointer contracts accept parameterized `address_space: AddressSpace` pointers directly, whereas `requires_disjoint` / `prove_disjoint` / `axiom_disjoint` and `*_nonnull` currently require generic `addrspace(0)` pointers. Adding matching `address_space` overloads removes manual `.address_space_cast` boilerplate on Hopper/Blackwell shared-memory pointers.
6. **Dynamic array indexing behind non-zero struct headers in multi-index GEPs ([src/mover/llvm_parser.py](../src/mover/llvm_parser.py)):**
   - `_parse_getelementptr` folds symbolic trailing indices when leading struct fields sit at byte offset `0` (`TileTensor` `[0, idx]`), falling back to an opaque fresh pointer when a dynamic array sits after a header field (e.g., `struct RingTile { var count: Int64; var data: InlineArray[Float32, 64] }` → `gep %RingTile, %p, 0, 1, %i`). Emitting `PtrOffset(base, const_header_bytes + sym_idx * elem_bytes)` extends alignment and sub-slice disjointness proofs to header-prefixed buffers.
7. **Package version & `README.md` CLI inventory alignment:**
   - Sync `pyproject.toml` `version` with `src/mover/__init__.py` (`__version__`) and refresh [`README.md`](../README.md) with the complete Phases 4–7 CLI commands (`mover suggest`, `mover audit`, `mover synth-swizzle`, `mover multiversion`, `mover tune`) and verified Mojo intrinsics (`verified_load`/`store`, `verified_inbounds_load`/`store`, `verified_div_pow2`/`mod_pow2`, `prove_race_free`).

---

## Phase 9: Next-Generation Kernel Verification & Native KGEN Fast-Math *(Planned — Empirically Gated)*

**Goal:** Push `mover` into high-impact verification and optimization capabilities beyond Phase 8 where formal proofs eliminate real GPU bugs or unlock native `mojo build -O3` speedups. Following `AGENTS.md` Hard Constraint #5 (*Measure before building*), every workstream carries an explicit **empirical gate / kill-switch**.

### Planned Workstreams

1. **9.1 — Verified Source-Level Fast-Math Intrinsics for Native `mojo build -O3` (`verified_rsqrt`, `verified_fdiv`, `verified_max`):**
   - *Motivation:* Today `requires_isfinite` / `requires_positive` emit per-instruction `nnan`/`ninf` flags only in `mover lower` (`opt-22`), whereas Phases 4–5 showed native `mojo build -O3` (`KGEN`) beats standalone `opt-22` on register-heavy GPU kernels (`FlashAttention` `555 μs` vs. `1,531 μs`). Under native `mojo build -O3`, expressions like `1.0 / sqrt(var_sum + eps)` and `max(x, clip_min)` still emit IEEE-754 NaN/special-value branches (`65` `setp.nan.f32` guards in `scaled_fp8_quant`) even when `mover` has already proven every operand finite and strictly positive.
   - *Plan:* Add `@always_inline` pure-Mojo intrinsics in `mojo/mover/contracts.mojo` that emit `prove_isfinite` / `prove_positive` markers in `MOVER_MODE=verify` (checked by `fp_analysis.py` + Z3) and lower to target fast-math operations in `MOVER_MODE=assume` (e.g., `verified_max(a, b)` lowering to NaN-free `select(a > b, a, b)` / PTX `max.f32`, and `verified_rsqrt(x)` / `verified_fdiv(a, b)` lowering to `nnan ninf` MLIR `llvm.intr` / NVVM approx-or-ftz intrinsics).
   - *Empirical Gate / Kill-Switch:* Benchmark `Off` vs. native `mojo build -O3` with `verified_rsqrt`/`verified_max` on `RMSNorm`, `Softmax`, `FlashAttention`, and `scaled_fp8_quant`. Retain only intrinsics delivering **≥ 5% wall-clock GPU speedup** with `< 1e-6` (`fp32`) / `0.0` (`bf16`/`fp8`) max error and `0` spills.

2. **9.2 — Zero-Annotation Static Shared-Memory (`addrspace(3)`) Out-of-Bounds Verification (`[ERROR: SHARED_MEM_OOB]`):**
   - *Motivation:* Shared-memory out-of-bounds reads/writes (such as indexing `smem[tid + halo]` past `[256 x float]` when `bdim == 256`, or forgetting padding capacity after applying a swizzle) silently corrupt adjacent shared-memory allocations in the same CTA without raising a CUDA illegal-address fault. Unlike global device pointers whose buffer lengths live on the host, static shared-memory arrays declare exact sizes directly in LLVM IR (`@tile = internal addrspace(3) global [N x float]`).
   - *Plan:* Record exact byte capacities `N * sizeof(T)` for all internal `addrspace(3)` globals during `llvm_parser.py` VIR construction and automatically verify `0 <=u byte_offset` and `byte_offset + access_bytes <=u capacity_bytes` at every reachable shared-memory `load`/`store`—requiring **zero contract annotations** beyond launch bounds and reporting concrete `{"tid", "byte_offset", "capacity_bytes"}` witnesses on failure.
   - *Empirical Gate / Kill-Switch:* Must verify all existing shared-memory MAX benchmark kernels (`RMSNorm`, `Softmax`, `FlashAttention`) with **0 false positives** and **< 500 ms/kernel** added Z3 time while catching seeded off-by-one halo and swizzle-stride overruns.

3. **9.3 — Asynchronous Copy (`cp.async`) & Multi-Stage Pipeline Race Verification (`[ERROR: ASYNC_PIPELINE_RACE]`):**
   - *Motivation:* Ampere/Hopper (`sm_80` / `sm_90a`) GEMM and FlashAttention-2/3 pipelines overlap global-to-shared DMA with Tensor Core compute using `cp.async.commit_group` and `cp.async.wait_group N` across 2–4 ring-buffer stages (`smem[stage]`) rather than full-CTA `bar.sync` after every load. An off-by-one wait count (`cp.async.wait_group 2` instead of `1` in a 2-stage loop) reads `smem[stage]` while hardware DMA is still writing it—causing nondeterministic numerical corruption that passes synchronous barrier checks.
   - *Plan:* Extend `prove_race_free()`'s phase extractor ([src/mover/divergence.py](../src/mover/divergence.py), [src/mover/prover.py](../src/mover/prover.py)) with bounded abstract FIFO group tracking for `@llvm.nvvm.cp.async.*` / inline PTX `cp.async.{ca,cg}.shared.global`: each async copy marks its target `addrspace(3)` byte range *in-flight* in the current uncommitted batch; `commit_group` pushes the batch onto the FIFO; `wait_group N` drains batches until at most `N` remain in-flight; any read/write overlapping a still-in-flight range (or cross-thread read before a subsequent CTA barrier) fails with a concrete stage/thread counterexample.
   - *Empirical Gate / Kill-Switch:* Must verify 2-stage and 3-stage `cp.async` tiled MatMul/FlashAttention kernels in **< 2 s/kernel** with `0` false positives while catching `wait_group` off-by-one and missing post-wait `bar.sync` bugs; drop general unbounded-loop symbolic `mbarrier` phase tracking if solver time exceeds `2 s`.

4. **9.4 — Launch-Grid Coverage & Write-Uniqueness Proofs (`prove_covers_range`, `prove_unique_writes`):**
   - *Motivation:* Existing contracts verify *per-thread safety* ("if a thread writes `out[idx]`, `idx` is aligned and `< N`"), not *whole-grid completeness* ("every output index `0 <= i < N` is written by at least one thread, and no two threads silently overwrite each other"). Tiled or ragged kernels with floor-division launch bugs (`grid_dim = N // 256` instead of `ceildiv(N, 256)`) or broken strided tail loops pass every safety proof while leaving tail elements uninitialized.
   - *Plan:* Add opt-in verify-only contracts in `mojo/mover/gpu.mojo`:
     - `prove_unique_writes(write_idx, write_active)` — pure quantifier-free 2-thread `QF_BV` collision check over `(bid1, tid1) != (bid2, tid2)` within `(gdim, bdim)`, reporting exact colliding `{"bid1", "tid1", "bid2", "tid2", "idx"}` witnesses.
     - `prove_covers_range(write_idx, write_active, total_len)` — checks that for every target `i` in `[0, total_len)`, some valid `(bid, tid)` (and unrolled/strided loop step) writes `i`, using fast linear index inversion (`i -> (bid, tid)`) with bounded Z3 `BV` fallback and failing closed as `UNKNOWN` on nonlinear maps.
   - *Empirical Gate / Kill-Switch:* `prove_unique_writes` must solve in **< 500 ms/kernel** and `prove_covers_range` in **< 2 s/kernel** on `RMSNorm`, `RoPE`, and `Gather`, catching truncated `N // block_size` grids on unaligned `N`.

5. **9.5 — SARIF 2.1.0 Code-Scanning Output (`--sarif`) & Incremental Diff Auditing (`mover audit --changed-only`):**
   - *Motivation:* `mover` already produces exact Mojo source spans, counterexample witnesses, `candidate_preconditions` repair patches, and transitive-import IR/Z3 caches—everything needed to run as a fast, zero-GPU pull-request check in GitHub Actions on Mojo/MAX repositories.
   - *Plan:* Add `--sarif <file>` to `mover verify` and `mover audit` (emitting OASIS SARIF 2.1.0 `results` with source locations, counterexample tables, and suggested `fixes` from high-confidence `candidate_preconditions` for native GitHub Code Scanning PR annotations) alongside `mover audit --changed-only [--base <git-ref>]` (using `mover`'s transitive `.mojo` import graph so editing a shared helper automatically re-audits every kernel that imports it while skipping unaffected files).
   - *Empirical Gate / Kill-Switch:* Must validate cleanly against the official SARIF 2.1.0 JSON schema and complete a single-file PR diff audit across the repository's `benchmarks/` suite in **< 3 s** warm wall-clock time.
