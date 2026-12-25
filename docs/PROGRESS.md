# Progress Tracker

> **Start here at the beginning of every session.** Update this file whenever a milestone finishes, an architectural decision is made, or a session wraps up.

## Current State

- **Active Phase:** **Milestones 1–5 Complete** (Toolchain & Fail-Closed Desugaring, Prover Fact Export & Explainable Counterexamples, Phase 2A Native Execution `--emit exe|shared-lib|object` & Per-Instruction Div/Rem/Alias Lowering, 9-Kernel Upstream MAX CPU/GPU Suite & `mover-usage` Skill, `130/130` E2E Tiers 1–4, and Tier 5 White-Box Adversarial Hardening).
- **Overall Status:** All quality gates (`prek`, `ruff check`, `ruff format --check`, `ty check`, **`194/194`** non-E2E unit/integration/Tier-5 tests + **`130/130`** E2E tests across Tiers 1–4 = **`324/324` passing, `0` failed, `0` skipped**) are green on Linux x86_64 (`Mojo 1.3.0`, `max 26.8.0`, `llvm-20`, `z3-solver 5.5.0`).
  - **Phase 2A Native Lowering & Agent DX (`ADR-0007`, Research Note `08-phase2a-native-lowering-and-max-expansion.md`):**
    - **Native artifact emission (`mover lower --emit {llvm,asm,object,obj,shared-lib,exe}`):** Compiles Z3-verified, IR-lowered kernels via `opt-20` + `llc-20` + `clang` linked against `libKGENCompilerRTShared.so`, refusing emission on any failed/unknown obligation or `--forbid-axioms`/`--deny-warnings` violation.
    - **Per-instruction `sdiv`/`srem` & aliasing lowering (0 `@llvm.assume` calls):** Directly rewrites proven `sdiv`/`srem` to `udiv`[`exact`]/`urem` or `lshr`/`and` (for example, a Mojo integer division `x // 4` where Z3 proves `x >= 0` and `x % 4 == 0` lowers from `%q = sdiv i64 %x, 4` directly to `%q = lshr exact i64 %x, 2`; Mojo's floor-mod `x % d` lowers to bitwise `and i64 %x, (d - 1)` only when Z3 proves both `d` is a power of 2 and `d != 0` across all reachable paths), attaches `noalias` and scoped `!alias.scope`/`!noalias` metadata for disjoint sub-slices, and adds `"no-builtin-memcpy"` to eliminate Pitfall 4 (`callq memcpy@PLT` drops `1 -> 0` on `max_gather_checked_cpu`).
    - **3-way `mover diff --lower` & bulletproof `--json`:** Compares `Off -> Assume -> Lower` with `call_insns`, GPU `v4_mem_insns`, and `byte_mem_insns`, guarantees valid JSON across exit codes `0`/`1`/`2`, and ships the `.agents/skills/mover-usage/SKILL.md` agent playbook.
  - **Expanded 9-Kernel Upstream MAX Suite (`benchmarks/max_kernels/`, `modular/modular @ 342bd6a4`):**
    - **5 CPU kernels** (`max_rms_norm_cpu`, `max_softmax_step3_cpu`, `max_rope_apply_cpu`, `max_gather_checked_cpu`, plus zero-axiom standalone `max_swiglu_fused` passing `--forbid-axioms --deny-warnings` with `# @prove_disjoint_slices(gate, up)`): live 3-way CPU benchmarks (`benchmarks/run_all.py`) confirm **100% bit-exact checksum parity**, `1.10x` on `max_rope_apply_cpu` (`114 -> 39 -> 37` insns), `1.01x` on `max_rms_norm_cpu`, `0` external `memcpy@PLT` calls on `max_gather_checked_cpu` (`145 -> 56 -> 42` insns), and up to **`3.02x`** (`rope`) / **`1.57x`** (`mha_qk`) / **`1.43x`** (`rmsnorm`) across the pure-Mojo NN suites.
    - **4 GPU kernels (`sm_80` offline PTX + live Colab NVIDIA L4 `sm_89` hardware timings, Research Note 08):** `max_rms_norm_gpu_block`, `max_softmax_gpu_block`, `max_rope_gpu`, and `max_gather_gpu` (with audited vocab/token `# @axiom`) eliminate **100%** of 1-byte global ops (`224 -> 0 -> 0` `b8` ops), emit **`40`** 128-bit `ld/st.global.v4` ops (`0 -> 14 -> 40`), fold **`8`** inner-loop bounds guards directly in IR with zero warnings, and deliver live NVIDIA L4 (`[4096, 4096]`, CUDA 13.0 `ptxas`, `0` spills across all 12 cubins) speedups of **`2.41x` (`Assume`) / `2.40x` (`Lower`)** on `max_softmax_gpu_block` (`1349 -> 560 / 563 us`) and **`1.55x` (`Assume`) / `1.57x` (`Lower`, bit-exact `0.0` diff)** on `max_gather_gpu` (`867 -> 558 / 554 us`), while DRAM-saturated `max_rms_norm_gpu_block` (`0.97x`) and `max_rope_gpu` (`0.95x`, `-34%` regs) confirm bandwidth-bound parity (and caught & fixed an LLVM 22→20 `@llvm.nvvm.barrier.cta.sync.aligned.all` → `@llvm.nvvm.barrier.sync` shim bug in `src/mover/ir_lower.py`).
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

## Resolved Alignment Decisions

1. **Target hardware (2026-12-23):** Multi-target — local Apple Silicon CPU + Linux x86_64 + remote NVIDIA GPU agents.
2. **Contract frontend (ADR-0002):** Pure-Mojo markers primary, optional `--comments` desugaring adapter for zero-dependency MAX forks.
3. **Toolchain (`uv` + `ruff` + `ty` + `prek`):** Unified `pyproject.toml` + `uv.lock` manages both Mojo/MAX and Python; `ty` runs as Gate 2 (outside `prek`).
4. **Phase 2 integration strategy (ADR-0006, ADR-0007):** Build and empirically validate Phase 2A verified LLVM IR lowering + native `--emit exe` on stock `mojo 1.3.0` + `llvm-20` first, then port the exact `ProvenModuleFacts` pass specification to `modular/modular` C++ (`Mojo/lib/Compiler/ObjectCompiler/LLVM/Transforms/`) in Phase 2B.

## Session Log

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
