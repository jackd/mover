# Progress Tracker

> **Start here at the beginning of every session.** Update this file whenever a milestone finishes, an architectural decision is made, or a session wraps up.

## Current State

- **Active Phase:** **Phase 5 Complete (F19–F28 + Live NVIDIA Tesla T4 `sm_75` Benchmarks)** — Divergent-Barrier Deadlock Detection (`[ERROR: DIVERGENT_BARRIER]`), Shared-Memory Bank-Conflict Verification (`prove_bank_conflict_free`), Hopper/Blackwell (`sm_90a`/`sm_100`) Async-Copy & TMA Invariants, Zero-Axiom End-to-End Host→GPU Launch Verification (`max_gpu_rmsnorm_host_launch.mojo`), Verified Runtime Fast-Path Multi-Versioning, Verified Mojo Intrinsics (`verified_inbounds_*`, `verified_unreachable`), Interprocedural Pointer & Float Summaries, Function-Level Incremental Z3 Cache, Actionable `candidate_preconditions`, Repo-Wide `mover audit`, `231/231` E2E Tiers 1–4, `41/41` Tier 5 White-Box Adversarial Hardening, and Live Single-Session Batched Tesla T4 GPU Benchmarks. *(Only Phase 2B upstream `modular/modular` C++ pass remains deferred.)*
- **Overall Status:** All quality gates (`prek`, `ruff check`, `ruff format --check`, `ty check`, **`353/353`** non-E2E unit/integration/Tier-5 tests + **`231/231`** E2E tests across Tiers 1–4 = **`584/584` passing, `0` failed, `0` skipped**) are green on Linux x86_64 (`Mojo 1.3.0`, `max 26.8.0`, `llvm-22` `22.1.8`, `z3-solver 5.5.0`; live GPU benchmarks verified on NVIDIA Tesla T4 `sm_75` & L4 `sm_89`).
  - **Phase 5 GPU Correctness, Host→GPU Proofs & Agent Scale (`ADR-0008`, Research Note `10-phase5-gpu-correctness-launch-and-scale.md`):**
    - **Static GPU Correctness & Performance Proofs (`F19`–`F21`):** Coupled `div_vars` ↔ `div_blocks` fixed-point in `src/mover/divergence.py` flags any NVVM/AMDGPU/PTX barrier under thread-divergent control flow as a failing `divergent_barrier` obligation (`[ERROR: DIVERGENT_BARRIER]`). 2-thread QF_BV Z3 query (`prove_bank_conflict_free`) proves FlashAttention's 8-way XOR swizzle (`tid & 7`) conflict-free (**9/9 obligations**) while rejecting colliding `tid & 3` / unswizzled layouts with explicit `{"tid1", "tid2", "bank"}` counterexamples. Address-space alignment overloads (`_as1`/`_as3`) and 4-arg `(p1, len1, p2, len2)` slice disjointness verify Hopper/Blackwell (`sm_90a`/`sm_100`) 16B `cp.async.cg`, 128B TMA alignment, and multi-stage ping-pong shared-memory non-overlap.
    - **Zero-Axiom Host→GPU Launch Verification & Multi-Versioning (`F22`–`F23`):** Automatic zero-axiom ISA sreg invariants on `is_gpu_kernel` functions + 256B-aligned disjoint `enqueue_create_buffer` modeling + `_load_function`/`_enqueue_packed_checked` call-site checking prove `benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo` end-to-end with **10/10 proven obligations, 0 boundary axioms, 0 entrypoint preconditions, and 0 warnings** (`--forbid-axioms --deny-warnings`). Verified runtime fast-path multi-versioning (`if Int(p) % 16 == 0 and cols % 4 == 0:`) proves `verified_*` fast branches with 0 axioms and safe unaligned fallbacks.
    - **Verified Mojo Intrinsics & Interprocedural Summaries (`F24`–`F25`):** Added `verified_inbounds_load`, `verified_inbounds_store` (`Span` + `(Pointer, length, idx)` generic/`AddressSpace.shared`), and `verified_unreachable()` using verify-only markers (`emits_assume=False`, zero false `DIVERGENT_ASSUME`/`PURE_FN_ASSUME` warnings). Added sound fail-closed interprocedural propagation for `ensures_aligned`, `ensures_disjoint`, and `ensures_isfinite`/`positive`/`nonneg` across `@no_inline` helper boundaries.
    - **Agent-First Scale & Ergonomics (`F26`–`F28`):** Function-level incremental Z3 cache (`src/mover/cache.py`, `.mover-cache/z3_cache/v1/`, `--no-cache`/`--cache-dir`), structured `candidate_preconditions` in `--json` (`src/mover/diagnostics.py`, never emitting `axiom`), read-only repo-wide `mover audit <path>` (`src/mover/audit.py`), and updated `.agents/skills/mover-usage/SKILL.md`.
    - **Live Single-Session Batched Colab Tesla T4 (`sm_75`) Benchmarks (Research Note 10 § 5, `0` spills across all 12 cubins, verified session teardown):**
      - **Causal FlashAttention (`16×512×64`, `26/26` proven):** `verified_load`/`store` + Z3-proven `tid & 7` bank-conflict-free swizzle in native `mojo build -O3` hits **`555.30 μs`** (**`9.72x`** vs. `Off` `5,399.86 μs`, **`2.76x` faster than `mover lower`** `1,531.23 μs`, and **`+6.6%` faster than unswizzled** `591.89 μs`, `163` regs).
      - **Zero-Axiom Host → GPU RMSNorm (`4096×4096`, `10/10` proven, `0` axioms):** **`2.44x`** (`1,694.62 → 694.06 μs`, `32` regs).
      - **Verified Runtime Fast-Path Multi-Versioning (`4096×4096` / `4096×4095`, `0` axioms):** **`2.22x`** on aligned fast path (`1,278.27 → 575.49 μs`, regs `38 → 16`) and **`1.00x`** (`0.0` diff) on odd-shape safe fallback.
      - **Quantized MatMul `int4` (`256×1024×1024`, `0.0` diff):** `verified_native` `1.13x` (`9,100.89 μs`) vs. `mover lower` **`1.70x`** (`6,051.54 μs`), showing cleanly where automatic IR lowering vs. verified Mojo intrinsics each shine.
    - **E2E & Tier 5 Adversarial Hardening:** Expanded opaque-box E2E suite to **231/231** passing across Tiers 1–4 (`0` skipped) and Tier 5 white-box adversarial suite (`tests/test_tier5_adversarial.py`) to **41/41** passing, fixing 6 genuine soundness/correctness bugs (`BUG-A1`–`BUG-B3` across `divergence.py`, `fp_analysis.py`, `prover.py`, and `cache.py`).
  - **Phase 4 Targeted Lowering Polish, Agent Discovery & Advanced LLM Kernels (Research Note `09-phase4-lowering-suggest-and-llm-kernels.md`):**
    - **Host CPU `--mcpu` & GPU `!llvm.loop.unroll.*` (`F11`–`F12`):** Default `-mcpu=native` on host CPU (strictly isolated from NVPTX GPU targets) unlocks 512-bit AVX-512 codegen (`max_swiglu_fused` **~9.3x faster** than `--mcpu generic`, `1.31 ms` vs `12.15 ms`, bit-exact checksum; `max_gather_checked_cpu` down to `42` insns with `0` `memcpy@PLT`). Explicit `--loop-unroll {auto,disable,<N>}` injects `!llvm.loop.unroll.*` metadata on natural-loop backedges, cutting live GPU SASS registers by **-34%** on RMSNorm (`47 -> 31`), **-47%** on Softmax (`60 -> 32`), **-43%** on MoE (`42 -> 24`), and **-70%** on Gather (`46 -> 14`) with zero spills (`--loop-unroll 2` boosts Softmax `Lower` by `+4.8%` to **3.32x** over `Off`).
    - **Sound Float Preconditions & Per-Instruction `nnan`/`ninf` (`F13`):** 9 typed float contract primitives (`requires_isfinite`/`requires_positive`/`requires_nonneg` + `prove_*`/`axiom_*` across `SIMD`/`Pointer`/`Span` + `# @requires(eps > 0.0)`) backed by a sound 7-state IEEE-754 abstract-interpretation lattice (`src/mover/fp_analysis.py`) with flow-sensitive disjointness and mixed-width FP store type-punning invalidation, emitting per-instruction `nnan`/`ninf` with zero `@llvm.assume` calls.
    - **Contract Discovery Assistant (`mover suggest`, `F14`):** Strictly read-only CLI (`src/mover/suggest.py`) reusing `verify_module(collect_facts=True)` to skip already-proven sites and proposing concrete `# @requires` / `# @requires_aligned` / `# @requires_disjoint` / float contracts across 5 detectors (never editing files or proposing `axiom`), documented in `.agents/skills/mover-usage/SKILL.md`.
    - **Advanced LLM GPU Kernels & `ptr addrspace(3)` Shared Memory (`F15`–`F17`, single-session batched Colab Tesla T4 `sm_75`, `0` spills across all 38 cubins):**
      - **Causal FlashAttention (`max_flash_attention_causal_gpu`, `16×512×64`):** Sound `ptr addrspace(3)` shared-memory alignment & disjointness (including conservative handling of `external addrspace(3)` dynamic smem) eliminates all `128` byte-level memory ops (`128 -> 0`) and delivers **3.66x speedup over `Off`** (`5,858 -> 1,599 μs`) and **2.74x over `Assume`** (`4,374 -> 1,599 μs`), `1.86e-7` max error vs NumPy reference.
      - **Quantized MatMul (`int4`/`int8`/`fp8`, `256×1024×1024`, `group_size=64`):** Direct `sdiv`/`srem -> lshr`/`and` rewrites eliminate all PTX divisions and deliver **1.70x (`int4`)**, **1.44x (`int8`)**, and **1.43x (`fp8`)** over `Off` (**1.32x–1.55x** over `Assume`) with **`0.0`** diff vs `Off`.
      - **MoE Top-K Routing (`max_moe_routing_gpu`, `2048×2×4096`):** Audited router `# @axiom` + `align 16` + div/rem lowering delivers **3.01x speedup** (`1,362 -> 452 μs`) with **`0.0`** error vs NumPy reference.
      - **Targeted `alignment=16` apples-to-apples control & LLVM 22 upgrade (Research Note 09 § 5.5):** Upgraded `mover lower` from `llvm-20` to **LLVM 22 (`opt-22`/`llc-22`)**, enabled automatic `-nvptx-short-ptr` for 32-bit NVPTX datalayouts, and removed the LLVM 22→20 downgrade shim. When `alignment=16` is already hardcoded in `Off`, residual `Lower` speedups are **`+0.2%` to `+2.0%`**, while standalone `opt-22` on `-g1` IR still lags `Off` on `softmax` (`0.885x`) and `flash_attn` (`0.336x`, `80` vs `166` regs).
      - **Verified Mojo-level intrinsics (Research Note 09 § 5.6):** Added `verified_load`, `verified_store` (generic + `AddressSpace.shared`), `verified_div_pow2`, and `verified_mod_pow2` in `mojo/mover/contracts.mojo` plus `_merge_sidecar_vir` in `src/mover/pipeline.py` (preserving GPU sidecar `global_aligns`/`shared_globals`). Proves **14/14** obligations on Causal FlashAttention and **17/17** on Quantized MatMul, emitting native `mojo build -O3` PTX (`207` lines, `v4=8`, `b8=0`, `loc_r=6`) matching hand-tuned `alignment=16` `mojo build -O3` with zero `opt-22` regression.
  - **Phase 2A Native Lowering & Agent DX (`ADR-0007`, Research Note `08-phase2a-native-lowering-and-max-expansion.md`):**
    - **Native artifact emission (`mover lower --emit {llvm,asm,object,obj,shared-lib,exe}`):** Compiles Z3-verified, IR-lowered kernels via `opt-22` + `llc-22` + `clang` linked against `libKGENCompilerRTShared.so`, refusing emission on any failed/unknown obligation or `--forbid-axioms`/`--deny-warnings` violation.
    - **Per-instruction `sdiv`/`srem` & aliasing lowering (0 `@llvm.assume` calls):** Directly rewrites proven `sdiv`/`srem` to `udiv`[`exact`]/`urem` or `lshr`/`and`, attaches `noalias` and scoped `!alias.scope`/`!noalias` metadata for disjoint sub-slices, and adds `"no-builtin-memcpy"` to eliminate Pitfall 4 (`callq memcpy@PLT` drops `1 -> 0` on `max_gather_checked_cpu`).
    - **3-way `mover diff --lower` & bulletproof `--json`:** Compares `Off -> Assume -> Lower` with `call_insns`, GPU `v4_mem_insns`, and `byte_mem_insns`, guarantees valid JSON across exit codes `0`/`1`/`2`, and ships the `.agents/skills/mover-usage/SKILL.md` agent playbook.
  - **Expanded 14-Kernel Upstream MAX Suite (`benchmarks/max_kernels/`, `modular/modular @ 342bd6a4`):** 5 CPU kernels + 9 GPU kernels across 7 `.mojo` files (with live x86_64 AVX-512, NVIDIA L4 `sm_89`, and NVIDIA Tesla T4 `sm_75` benchmarks).
  - **NVIDIA GPU Hardware Baseline (Phase 1.75 Tesla T4 `sm_75` + `sm_80`/`sm_90a` `ptxas`, Research Note 05):** Across **13 GPU kernels**, `mover` proved **24/24 obligations**, **0 warnings**, **0 regressions**, **100% upgrade to 128-bit `ld/st.global.v4.b32`**, and up to **7.90x** (`gpu_disjoint_store_hoist`), **4.96x** (`gpu_runtime_pow2`), **3.97x** (`gpu_div_mod_const`), **1.68x** (`gpu_matmul`), and **1.63x** (`gpu_mha_qk`).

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

### Phase 2A: Verified LLVM IR Lowering Pass, Native Execution & Full E2E/Adversarial Hardening (Complete — M1–M5)
- [x] Record ADR-0006 (`docs/decisions/ADR-0006-phase2-verified-ir-lowering.md`) and ADR-0007 (`docs/decisions/ADR-0007-phase2a-native-lowering-and-agent-dx.md`)
- [x] Hardened `--comments` fail-closed desugaring (`[WARN: UNPARSED_COMMENT_CONTRACTS]`), LLVM 22 IR parser (`ptrtoint`, `addrspace`, fast-math & LLVM 22 attrs), purity lint, and unsigned/division hybrid SMT (`M1`)
- [x] Prover `ptrtoint` + strided/nested loop strengthening, structured `ProvenFunctionFacts` export (`div_rem_rewrites`, `param_noalias`, `disjoint_slice_scopes`), and human/agent-readable counterexamples with callee `requires` locations, `unknown_reason`, and repair `hint`s (`M2`)
- [x] Phase 2A native execution (`mover lower --emit {llvm,asm,object,obj,shared-lib,exe}`), per-instruction `sdiv`/`srem` & aliasing lowering, Pitfall 4 `"no-builtin-memcpy"` fix, 3-way `mover diff --lower`, and bulletproof `--json` across exit codes `0`/`1`/`2` (`M3`)
- [x] Expanded 9-kernel upstream MAX CPU/GPU suite (`max_swiglu_fused` zero-axiom CPU + `max_gpu_softmax`, `max_gpu_rope`, `max_gpu_gather`), 3-way CPU & batched GPU (`DeviceContext.load_function` + `--ptx-only`) runners, `.agents/skills/mover-usage/SKILL.md`, and Research Note `08-phase2a-native-lowering-and-max-expansion.md` (`M4`)
- [x] Full opaque-box E2E suite (`tests/e2e/`: **130/130** passing across Tiers 1–4) + Tier 5 white-box adversarial regression suite (`tests/test_tier5_adversarial.py`: **13/13** passing) + `select_divisor_nonzero` floor-mod soundness hardening in `src/mover/prover.py` and `src/mover/ir_lower.py` (`M5`)

### Phase 3: Real Upstream MAX Kernel Evaluation (Complete)
- [x] Audit 4 real upstream MAX kernel files (`modular/modular @ 342bd6a4`: `nn/normalization.mojo`, `nn/softmax.mojo`, `nn/rope.mojo`, `nn/gather_scatter.mojo`) handling dynamic `TileTensor` shapes/strides
- [x] Build zero-dependency (`--comments`) verified MAX kernel suite (`benchmarks/max_kernels/max_cpu_kernels.mojo`, `max_gpu_rmsnorm.mojo`, `max_swiglu_fused.mojo`, `max_gpu_softmax.mojo`, `max_gpu_rope.mojo`, `max_gpu_gather.mojo`, `run_max_eval.py`, `run_max_gpu_benchmarks.py`) using real `layout.TileTensor` & `max.gpu`
- [x] Publish full Rattle-style Axiom Audit, Phase 1 vs. Phase 2A CPU/GPU codegen tables, honest interleaved x86_64 timings, and LLVM Pitfall 4 resolution in Research Notes 07 & 08 + automated tests (`tests/test_max_kernels.py`)

### Phase 4: Targeted Lowering Polish, Agent Discovery & Advanced LLM Kernels (Complete — F11–F18)
- [x] Host CPU `--mcpu` lowering (`-mcpu=native` default, overridable via `--mcpu`, strictly isolated from NVPTX GPU targets) matching/beating `Assume` on `max_swiglu_fused` (**~9.3x** vs `generic`) and `max_gather_checked_cpu` (`42` insns, `0` `memcpy@PLT`) (`F11`)
- [x] GPU `!llvm.loop.unroll.*` register-pressure control (`--loop-unroll {auto,disable,<N>}`) with natural-loop backedge export (`loop_backedge_lines`) and duplicate-metadata guard, cutting live GPU SASS registers by **-34% to -70%** with zero spills (`F12`)
- [x] Sound float preconditions (`requires_isfinite`/`requires_positive`/`requires_nonneg` + `prove_*`/`axiom_*` + `# @requires(eps > 0.0)`) and 7-state IEEE-754 abstract interpretation (`src/mover/fp_analysis.py`) with per-instruction `nnan`/`ninf` lowering in `src/mover/ir_lower.py` (`F13`)
- [x] Read-only contract discovery assistant (`mover suggest`, `src/mover/suggest.py`) across 5 detectors with zero-false-promises guardrails (never edits files or proposes `axiom`) + `.agents/skills/mover-usage/SKILL.md` update (`F14`)
- [x] Quantized MatMul (`int4`/`int8`/`fp8`, `max_gpu_quant_matmul.mojo`) and MoE Top-K Routing (`max_gpu_moe_routing.mojo`) verified and lowered on `sm_80`/`sm_75` (`F15`)
- [x] Sound `ptr addrspace(3)` shared-memory alignment & disjointness model (excluding `external addrspace(3)` dynamic smem from pairwise disjointness) + Causal FlashAttention (`max_gpu_flash_attention.mojo`) (`F16`)
- [x] Single-session batched Colab Tesla T4 (`sm_75`) live GPU benchmarks across all 9 MAX GPU kernels × 38 PTX modules (`0` spills, immediate verified session teardown) documented in Research Note `09-phase4-lowering-suggest-and-llm-kernels.md` (`F17`)
- [x] Phase 4 opaque-box E2E suite (**170/170** passing across Tiers 1–4) + Tier 5 white-box adversarial hardening (**25/25** passing in `tests/test_tier5_adversarial.py`, fixing 5 confirmed white-box soundness/correctness bugs across `fp_analysis.py`, `llvm_parser.py`, `prover.py`, and `suggest.py`) (`F18`)

### Phase 5: GPU Correctness Verification, Host→GPU Proofs & Agent Scale (Complete Offline — F19–F28)
- [x] Divergent-barrier deadlock detection (`[ERROR: DIVERGENT_BARRIER]`, coupled `div_vars` ↔ `div_blocks` fixed-point in `src/mover/divergence.py`) (`F19`)
- [x] Shared-memory bank-conflict verification (`prove_bank_conflict_free`, 2-thread QF_BV Z3 query with `{"tid1", "tid2", "bank"}` counterexamples; FlashAttention `tid & 7` proven conflict-free 9/9) (`F20`)
- [x] Hopper/Blackwell (`sm_90a`/`sm_100`) async-copy & TMA invariants (`AddressSpace.global`/`AddressSpace.shared` alignment overloads + 4-arg ping-pong slice disjointness) (`F21`)
- [x] End-to-end Host→GPU launch contract checking (automatic zero-axiom ISA sreg invariants + 256B disjoint `enqueue_create_buffer` + `_enqueue_packed_checked` unpacking; `max_gpu_rmsnorm_host_launch.mojo` proven 10/10 with **0 axioms, 0 warnings**) (`F22`)
- [x] Verified runtime fast-path multi-versioning (`if Int(p) % 16 == 0 and cols % 4 == 0:`) across CPU & GPU with 0 axioms and safe unaligned fallback (`F23`)
- [x] Verified Mojo-level intrinsics (`verified_inbounds_load`, `verified_inbounds_store`, `verified_unreachable`) with verify-only `emits_assume=False` markers (`F24`)
- [x] Interprocedural pointer & float summaries (`ensures_aligned`, `ensures_disjoint`, `ensures_isfinite`/`positive`/`nonneg`, pure-Mojo & body/signature `--comments`) across `@no_inline` helpers (`F25`)
- [x] Function-level incremental Z3 cache (`src/mover/cache.py`, `.mover-cache/z3_cache/v1/`, `--no-cache`/`--cache-dir`, per-file relative line anchoring, strict fail-closed JSON validation) (`F26`)
- [x] Actionable missing-precondition synthesis (`candidate_preconditions` in `--json`, `src/mover/diagnostics.py`, never emitting `axiom`) (`F27`)
- [x] Repo-wide read-only `mover audit` (`src/mover/audit.py`), `.agents/skills/mover-usage/SKILL.md` update, `ADR-0008`, Research Note `10-phase5-gpu-correctness-launch-and-scale.md`, **231/231** opaque-box E2E pass, and **41/41** Tier 5 white-box adversarial hardening (`BUG-A1`–`BUG-B3`) (`F28`)
- [ ] *Deferred (no GPU access):* Live GPU hardware execution benchmarks for Phase 5 kernels (all NVPTX compilation targeting `sm_75`/`sm_80`/`sm_90a`/`sm_100` and local LLVM 22 / Z3 proofs verified locally)

## Resolved Alignment Decisions

1. **Target hardware (2026-12-23):** Multi-target — local Apple Silicon CPU + Linux x86_64 + remote NVIDIA GPU agents.
2. **Contract frontend (ADR-0002):** Pure-Mojo markers primary, optional `--comments` desugaring adapter for zero-dependency MAX forks.
3. **Toolchain (`uv` + `ruff` + `ty` + `prek`):** Unified `pyproject.toml` + `uv.lock` manages both Mojo/MAX and Python; `ty` runs as Gate 2 (outside `prek`).
4. **Phase 2 integration strategy (ADR-0006, ADR-0007):** Build and empirically validate Phase 2A verified LLVM IR lowering + native `--emit exe` on stock `mojo 1.3.0` + `llvm-20` first, then port the exact `ProvenModuleFacts` pass specification to `modular/modular` C++ (`Mojo/lib/Compiler/ObjectCompiler/LLVM/Transforms/`) in Phase 2B.

## Session Log

### 2026-12-27 (Session 7) — Phase 5 Complete (F19–F28): GPU Correctness, Zero-Axiom Host→GPU Proofs, Verified Intrinsics, Incremental Cache & `mover audit`
- **Completed:**
  - **M1 (`F19`–`F21`):** Built coupled `div_vars` ↔ `div_blocks` divergent-barrier detection (`[ERROR: DIVERGENT_BARRIER]`), 2-thread QF_BV shared-memory bank-conflict verification (`prove_bank_conflict_free`, proving FlashAttention's `tid & 7` swizzle 9/9 conflict-free), and Hopper/Blackwell (`sm_90a`/`sm_100`) address-space alignment + 4-arg ping-pong slice disjointness (`tests/test_gpu_correctness.py`: `19/19`).
  - **M2 (`F24`–`F25`):** Added `verified_inbounds_load`, `verified_inbounds_store`, and `verified_unreachable()` intrinsics in `mojo/mover/contracts.mojo` and fail-closed interprocedural `ensures_aligned`/`ensures_disjoint`/`ensures_isfinite`/`positive`/`nonneg` summaries across `@no_inline` helpers (`tests/test_verified_intrinsics.py`: `6/6`, `tests/test_interproc_summaries.py`: `4/4`).
  - **M3 (`F22`–`F23`):** Added end-to-end Host→GPU launch verification (`is_gpu_kernel` automatic ISA sreg invariants, 256B disjoint `enqueue_create_buffer`, `_load_function`/`_enqueue_packed_checked` unpacking) proving `benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo` with **0 axioms and 0 warnings**, plus verified runtime fast-path multi-versioning (`tests/test_host_gpu_launch.py`: `18/18`, `tests/test_multiversion.py`: `6/6`).
  - **M4 (`F26`–`F28`):** Built function-level incremental Z3 cache (`src/mover/cache.py`, `tests/test_cache.py`: `9/9`), structured `candidate_preconditions` in `--json` (`src/mover/diagnostics.py`, `tests/test_candidate_preconditions.py`: `5/5`), read-only repo-wide `mover audit` (`src/mover/audit.py`, `tests/test_audit.py`: `9/9`), and updated `.agents/skills/mover-usage/SKILL.md`.
  - **M5 (E2E, Tier 5 Hardening & Docs):** Achieved **231/231** opaque-box E2E pass across Tiers 1–4, uncovered and fixed 6 genuine soundness/correctness bugs (`BUG-A1`–`BUG-B3` in `divergence.py`, `fp_analysis.py`, `prover.py`, `cache.py`) with **41/41** Tier 5 adversarial tests passing, published `ADR-0008` and Research Note `10-phase5-gpu-correctness-launch-and-scale.md`, and verified **584/584** total tests (`353` non-E2E + `231` E2E, `0` failed, `0` skipped) and all quality gates (`ruff`, `ty`, `prek`) green.
- **Next:** Phase 5 is complete to the extent possible without GPU access. Live GPU execution benchmarks for Phase 5 kernels and Phase 2B (upstream `modular/modular` C++ pass) remain deferred.

### 2026-12-26 (Session 6) — Phase 4 Complete (F11–F18): Lowering Polish, Sound Float FMF, `mover suggest`, Advanced LLM GPU Kernels & Tier 5 Hardening
- **Completed:**
  - **M1 (`F11`–`F12`):** Added host CPU `--mcpu` (`-mcpu=native` default) to `src/mover/ir_lower.py`/`cli.py`/`diff.py` (strictly isolated from NVPTX GPU targets) and GPU `--loop-unroll {auto,disable,<N>}` (`!llvm.loop.unroll.*` on `loop_backedge_lines`).
  - **M2 (`F13`):** Added 9 float contract primitives (`requires_isfinite`/`positive`/`nonneg`, `prove_*`, `axiom_*`) across `mojo/mover/contracts.mojo` and `src/mover/desugar.py`, built the 7-state IEEE-754 abstract-interpretation engine (`src/mover/fp_analysis.py`), and wired sound per-instruction `nnan`/`ninf` lowering in `src/mover/ir_lower.py` (`19` unit/soundness tests in `tests/test_fp_fast_math.py`).
  - **M3 (`F14`):** Built strictly read-only `mover suggest` (`src/mover/suggest.py`, `11` tests in `tests/test_suggest.py`) with 5 detectors and updated `.agents/skills/mover-usage/SKILL.md`.
  - **M4 (`F15`–`F17`):** Added sound `ptr addrspace(3)` shared-memory modeling in `vir.py`/`llvm_parser.py`/`prover.py`, added 3 new zero-dependency MAX GPU kernels (`max_gpu_quant_matmul.mojo`, `max_gpu_moe_routing.mojo`, `max_gpu_flash_attention.mojo`), ran a single-session batched Colab Tesla T4 (`sm_75`) GPU benchmark across all 9 MAX GPU kernels (FlashAttention **3.66x** vs Off / **2.74x** vs Assume, MoE **3.01x**, QuantMatMul **1.70x`/`1.44x`/`1.43x**, `0` spills, verified session teardown), and published `docs/research/09-phase4-lowering-suggest-and-llm-kernels.md`.
  - **M5 (`F18`):** Fixed 5 white-box soundness/correctness bugs found during adversarial auditing (flow-sensitive `disjoint_env` and mixed-width FP store type-punning invalidation in `fp_analysis.py`; `external addrspace(3)` dynamic shared-memory aliasing in `vir.py`/`llvm_parser.py`/`prover.py`; `prove_*` filtering, `positive`/`nonneg` -> `isfinite` implication, and `o_idx in param_noalias` in `suggest.py`), added 12 new Phase 4 Tier 5 tests (`25/25` passing), and verified **430/430** tests passing (`260/260` non-E2E + `170/170` E2E Tiers 1–4, `0` failed, `0` skipped) with all quality gates (`ruff`, `ty`, `prek`) green.
- **Next:** Phase 4 is complete. Phase 2B (upstream `modular/modular` C++ `ApplyMoverFactsPass`) remains deferred/excluded per project scope.

### 2026-12-25 (Session 5) — Milestones M1–M5: Phase 2A Native Lowering, Expanded MAX Suite, E2E Tiers 1–4 & Tier 5 Adversarial Hardening
- **Completed:**
  - **M1–M3:** Hardened fail-closed `--comments` desugaring, LLVM 22 parser (`ptrtoint`/`addrspace`/attrs), purity lint, hybrid SMT (`ult`/`ule`/`sdiv`/`srem`), prover fact export (`div_rem_rewrites`, `param_noalias`, `disjoint_slice_scopes`), explainable counterexamples + `hint`s, Phase 2A native `--emit {llvm,asm,object,obj,shared-lib,exe}`, `"no-builtin-memcpy"` Pitfall 4 fix, 3-way `mover diff --lower`, and bulletproof `--json` across exit codes `0`/`1`/`2`.
  - **M4:** Added 4 new upstream MAX `--comments` kernels (`benchmarks/max_kernels/max_swiglu_fused.mojo` zero-axiom CPU `TileTensor` kernel passing `--forbid-axioms --deny-warnings`, plus `max_gpu_softmax.mojo`, `max_gpu_rope.mojo`, `max_gpu_gather.mojo` on `sm_80`), upgraded `benchmarks/run_all.py` and `benchmarks/max_kernels/run_max_eval.py` to 3-way CPU benchmarking (`Off` vs `Assume` vs `Lower --emit exe`), added `benchmarks/max_kernels/run_max_gpu_benchmarks.py` (`--ptx-only` + batched `DeviceContext.load_function` + Colab CLI OAuth token JSON workflow), expanded `tests/test_max_kernels.py` (`8/8` passing), and published `.agents/skills/mover-usage/SKILL.md`, `ADR-0007`, and `docs/research/08-phase2a-native-lowering-and-max-expansion.md`.
  - **M5 (E2E + Tier 5 Adversarial Hardening):** Achieved **130/130** E2E pass across Tiers 1–4 (`tests/e2e/run_e2e.py`), fixed two white-box soundness gaps in floor-mod `select`-guard lowering (validating `icmp eq/ne %d, 0` in `src/mover/ir_lower.py` and requiring Z3-proven `select_divisor_nonzero` across all reachable paths in `src/mover/prover.py`), and added **13/13** Tier 5 adversarial regression tests (`tests/test_tier5_adversarial.py`) bringing the repository to **324/324** tests passing (`0` failed, `0` skipped) with all quality gates (`ruff`, `ty`, `prek`) green.
- **Next:** Ready for Phase 2B C++ `ApplyMoverFactsPass` integration in `modular/modular` or batched live GPU execution via `benchmarks/max_kernels/run_max_gpu_benchmarks.py` when a Colab GPU session is desired.

### 2026-12-23 (Session 4) — Phase 3 Real Upstream MAX Kernel Evaluation
- **Completed:**
  - Audited 4 real upstream MAX kernel files from `modular/modular @ 342bd6a4` (`nn/normalization.mojo`, `nn/softmax.mojo`, `nn/rope.mojo`, `nn/gather_scatter.mojo`) and built a 5-kernel zero-dependency (`--comments`) evaluation suite (`benchmarks/max_kernels/`) using real `layout.TileTensor`, `layout.Coord`, and `max.gpu`.
  - Extended `src/mover/desugar.py` (`# @gpu_launch_bounds`, `# @prove_aligned`) and hardened `src/mover/prover.py` with sound function-level `ipdom` boilerplate-diamond collapsing (`_can_collapse_fn_diamond`) so multi-buffer `List`/`TileTensor` callers verify without hitting `max_paths=128`.
  - Verified all 5 kernels (`36/36` CPU obligations, `0` warnings across CPU & GPU) with complete Rattle-style Axiom & Trust Boundary Audits, Phase 1 `mover diff` (`-48.6%` to `-65.8%` CPU insns; `-52.2%` GPU PTX), Phase 2A `mover lower` (`19` CPU + `4` GPU `alignment=1 -> align 16` upgrades; `64` 1-byte `ld/st.global.b8` → `9` `ld.global.v4.f32` + `3` `st.global.v4.f32`, `0` integer divs, `2` inner-loop bounds folds on `max_rms_norm_gpu_block`), and honest interleaved x86_64 CPU timings surfacing LLVM Pitfall 4 (`LoopIdiomRecognize` `memcpy@PLT` regression on `max_gather_checked_cpu`).
  - Added automated tests (`tests/test_max_kernels.py`) and Research Note 07 (`docs/research/07-phase3-max-kernel-evaluation.md`).
- **Next:** Execute **Phase 2B** (`ApplyMoverFactsPass` C++ integration inside `modular/modular/Mojo/lib/Compiler/ObjectCompiler/LLVMPassesPipeline.cpp`) on a high-memory build host, or evaluate additional MAX GPU kernels (`softmax`, `rope`, `gather`) on NVIDIA GPU hardware via Phase 2B native cubin lowering.

### 2026-12-23 (Session 3) — Phase 2A Verified LLVM IR Lowering Pass (`mover lower`)
- **Completed:**
  - Accepted **ADR-0006** (`docs/decisions/ADR-0006-phase2-verified-ir-lowering.md`) and installed `llvm-20` (`opt-20`, `llc-20`).
  - Added 1-indexed IR line tracking to VIR (`src/mover/vir.py`, `src/mover/llvm_parser.py`), exported `is_pure_value_function` (`src/mover/lints.py`) and `find_divergent_contract_lines` (`src/mover/divergence.py`), and implemented structured `ProvenModuleFacts` export (`collect_facts=True`) in `src/mover/prover.py` (including root-pointer + offset alignment splitting, symbolic power-of-2 loop-stride congruence invariants, and deterministic hybrid-SMT loop auto-invariants).
  - Implemented `src/mover/ir_lower.py` (`lower_llvm_ir`, `downgrade_llvm_ir_for_opt20`, `verify_llvm_ir_syntax`, `optimize_llvm_ir`, `compile_llvm_ir_to_asm`), `lower_verified` in `src/mover/pipeline.py`, and `mover lower` in `src/mover/cli.py`.
  - Empirically verified all 3 compiler fixes via new fixtures (`tests/fixtures/phase2_pure_helper.mojo`, `tests/fixtures/phase2_gpu_kernels.mojo`), automated tests (`tests/test_ir_lower.py`), and full lowering of all 13 GPU benchmark kernels (`benchmarks/gpu_kernels/gpu_phase0_hints.mojo`, `gpu_nn_kernels.mojo`).
  - Wrote Research Note 06 (`docs/research/06-phase2-verified-ir-lowering.md`) with plain-English walkthroughs, IR/PTX diffs, and a 1-to-1 Phase 2B C++ pass blueprint for `modular/modular`.
- **Next:** Either (a) execute **Phase 2B** C++ `ApplyMoverFactsPass` inside `modular/modular/Mojo/lib/Compiler/ObjectCompiler/LLVMPassesPipeline.cpp` on a high-memory host, or (b) proceed to **Phase 3** (audit and verify 2–4 real upstream MAX kernels using `mover verify`/`mover lower`/`--comments`).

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
