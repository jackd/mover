# Research Note 10 — Phase 5: GPU Correctness Verification, Zero-Axiom Host→GPU Launch Proofs & Agent Scale

- **Date:** 2026-12-27
- **Toolchain:** `Mojo 1.3.0 (421b1046)`, `max 26.8.0`, `z3-solver 5.5.0`, `opt-22` / `llc-22` (LLVM 22.1.8), Linux x86_64 host (local NVPTX compilation targeting `sm_75`/`sm_80`/`sm_90a`/`sm_100`; live GPU hardware execution benchmarks deferred due to no GPU access in this environment)
- **Architecture Decision:** [ADR-0008](../decisions/ADR-0008-phase5-gpu-correctness-launch-and-scale.md)
- **Evaluation & Verification Suites:** `benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo`, `benchmarks/max_kernels/max_gpu_flash_attention.mojo`, 9 Phase 5 / Tier 5 pytest suites + 18 existing unit/integration suites (`353` non-E2E tests) + opaque-box E2E Tiers 1–4 (`231` tests) = **`584/584` passing (`0` failed, `0` skipped)**

---

## 1. Plain-English Executive Summary

Phase 5 turns `mover` from a single-function compiler-hint verifier into a full GPU correctness, cross-boundary launch, and agent-scale verification workbench—while respecting our anti-bloat guardrails (no `inbounds`/`nsw`/`nuw` lowering pass, no general nonlinear invariant synthesis, no legacy LLVM shims, no upstream MAX C++ edits):

1. **Static GPU Correctness & Performance Proofs (`F19`–`F21`):**
   - **Divergent-barrier deadlock detection (`[ERROR: DIVERGENT_BARRIER]`):** Statically catches `barrier()` / `syncwarp()` calls that only *some* threads in a warp can reach (which hang real GPUs), failing `mover verify`/`build`/`lower`/`diff` with exit code `1`.
   - **Shared-memory bank-conflict verification (`prove_bank_conflict_free`):** Proves mathematically with a 2-thread Z3 query whether a shared-memory (`ptr addrspace(3)`) layout is conflict-free across a 32-thread warp, or prints the exact colliding thread pair and bank (`{"tid1", "tid2", "bank"}`). Verified on `benchmarks/max_kernels/max_gpu_flash_attention.mojo`, proving its 8-way XOR swizzle (`tid & 7`) conflict-free (**9/9 obligations**) while catching a buggy `tid & 3` or unswizzled layout.
   - **Hopper/Blackwell (`sm_90a`/`sm_100`) async-copy & TMA invariants:** Verifies 16B `cp.async.cg`, 128B TMA tile alignment, and pairwise non-overlap of multi-stage ping-pong shared-memory buffers (`stage 0` vs. `stage 1`) via address-space alignment overloads (`_as1`/`_as3`) and 4-argument slice disjointness.
2. **Zero-Axiom Host → GPU Launch Verification & Runtime Multi-Versioning (`F22`–`F23`):**
   - `benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo` verifies end-to-end from host `main()` (`DeviceContext.enqueue_create_buffer` + `enqueue_function`) through the `sm_80` GPU RMSNorm kernel with **10/10 proven obligations, 0 boundary axioms, 0 entrypoint preconditions, and 0 warnings** (`--forbid-axioms --deny-warnings`).
   - Single-source CPU and GPU kernels with runtime fast-path guards (`if Int(p) % 16 == 0 and cols % 4 == 0:`) verify `verified_*` intrinsics in the fast branch with **0 axioms** while keeping a safe unaligned fallback.
3. **Verified Mojo-Level Intrinsics & Interprocedural Pointer/Float Summaries (`F24`–`F25`):**
   - `verified_inbounds_load`, `verified_inbounds_store`, and `verified_unreachable()` prove bounds/dead-code obligations in `verify` mode (with zero false `DIVERGENT_ASSUME`/`PURE_FN_ASSUME` warnings) and compile natively to unchecked loads/stores or `assume(False)` inside stock `mojo build -O3`.
   - `ensures_aligned[align]`, `ensures_disjoint`, and `ensures_isfinite`/`positive`/`nonneg` propagate soundly across `@no_inline` helper boundaries in both pure-Mojo and `--comments` modes.
4. **Agent-First Scale & Ergonomics (`F26`–`F28`):**
   - Function-level incremental Z3 caching (`.mover-cache/z3_cache/v1/`) skips re-proving unchanged functions across agent edit loops while preserving exact line remapping and fail-closed soundness.
   - Failed/unknown obligations now emit machine-parseable `candidate_preconditions` in `--json` (never proposing `axiom`).
   - Read-only `mover audit <path>` scans an entire directory in a single pass, summarizing verification status, remaining axioms by file, cache hit rates, and top `mover suggest` opportunities.

---

## 2. Key Technical Findings & Concrete Examples

### 2.1 Divergent-Barrier Detection & Shared-Memory Bank-Conflict Proofs (`F19`–`F21`)

In `src/mover/divergence.py`, `mover` tracks a coupled fixed-point between thread-varying SSA values (`div_vars`) and basic blocks whose execution depends on a thread-varying branch (`div_blocks`). Any `PhiInst` merging values from divergent predecessors also becomes divergent. If any NVVM/AMDGPU barrier (`llvm.nvvm.barrier.*`, `bar.warp.sync`, `amdgcn.s.barrier`, or inline PTX `bar.sync`/`barrier.sync`) appears in a divergent block, `mover` emits a hard `FAILED` `divergent_barrier` obligation rather than a soft warning.

For `prove_bank_conflict_free[access_bytes=16](ptr)` on `benchmarks/max_kernels/max_gpu_flash_attention.mojo`:

```mojo
var bank_swz = tid & 7  # 8-way XOR swizzle for 16-byte (4-bank) float4 vectors
for c in range(vecs_per_row):
    var swz_col = (c ^ bank_swz) * simd_width
    var smem_idx = tid * head_dim + swz_col
    # @prove_bank_conflict_free[16](k_smem.unsafe_offset(smem_idx))  # PROVEN (9/9)
```

`mover` duplicates the symbolic byte-offset expression for two distinct threads `tid1 <u tid2` in the same warp transaction group and checks whether their 4-byte bank ranges modulo `32` overlap. Changing `tid & 7` to `tid & 3` immediately yields `FAILED` with an explicit colliding witness (`tid1`, `tid2`, `bank`).

### 2.2 Zero-Axiom Host → GPU Launch Proof (`F22`)

Previously, `max_gpu_rmsnorm.mojo` needed `# @gpu_launch_bounds` and entrypoint `requires` because the GPU kernel was verified without seeing its host caller. In Phase 5:
- Functions with `ptx_kernel` / `amdgpu_kernel` calling convention (`VIRFunction.is_gpu_kernel = True`) automatically receive hardware ISA sreg invariants (`0 <= tid < ntid`, `0 <= ctaid < nctaid`, `1 <= ntid <= 1024`, `1 <= nctaid <= 2^31 - 1`) with **0 axioms**.
- `LegacyDeviceContext::enqueue_create_buffer` return pointers are modeled as fresh, non-null, 256-byte-aligned, pairwise-disjoint device buffers.
- At host `_load_function` + `_enqueue_packed_checked` call sites, `mover` unpacks `dense_args_addrs`, `grid_dim`, and `block_dim` (1D/2D/3D) and proves every kernel `requires*` as a `call_requires` obligation:

```mojo
var d_in = ctx.enqueue_create_buffer[DType.float32](n)
var d_out = ctx.enqueue_create_buffer[DType.float32](n)
var d_g = ctx.enqueue_create_buffer[DType.float32](Int(cols))
ctx.enqueue_function[max_rms_norm_gpu_block](
    d_out.unsafe_ptr(), d_in.unsafe_ptr(), d_g.unsafe_ptr(),
    rows, cols, Float32(1e-5),
    grid_dim=Int(rows), block_dim=256,
)
```

Running `mover verify benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo --comments --target-accelerator sm_80 --forbid-axioms --deny-warnings` proves **10/10** obligations with **0 axioms, 0 entrypoint preconditions, and 0 warnings**.

### 2.3 Verify-Only Intrinsics & Interprocedural Summaries (`F24`–`F25`)

During E2E testing, we found that `verified_*` intrinsics (`verified_load`, `verified_store`, `verified_inbounds_load`, `verified_inbounds_store`, `verified_div_pow2`, `verified_mod_pow2`) never emit `@llvm.assume` in `MOVER_MODE=assume`, yet their `verify`-mode markers were triggering false `DIVERGENT_ASSUME` / `PURE_FN_ASSUME` warnings. Separating verify-only markers (`__mover_prove_noassume` / `__mover_prove_aligned_noassume*` with `emits_assume=False`) keeps 100% of Z3 verification intact while eliminating false-positive lint warnings. Likewise, Z3-proven dead `verified_unreachable()` blocks are passed as `dead_blocks` to `divergence.py` so provably dead error paths never falsely taint uniform barriers.

---

## 3. Tier 5 White-Box Adversarial Hardening (`BUG-A1`–`BUG-B3`)

After achieving `231/231` opaque-box E2E pass, an adversarial white-box audit (`tests/test_tier5_adversarial.py`, expanded from `25` to **`41/41`** tests) uncovered and fixed **6 genuine soundness/correctness bugs**:

| ID | Feature | File | Bug Uncovered & Sound Fix |
| :--- | :---: | :--- | :--- |
| **BUG-A1** | `F19` | `src/mover/divergence.py` | In 2D/3D CTAs referencing Y/Z sregs, `tid.x // 32` is NOT warp-uniform unless `bdim.x % 32 == 0`. Disabled warp-uniform sanitization on 2D/3D kernels without `bdim.x % 32 == 0`, closing a missed `bar.warp.sync` deadlock. |
| **BUG-A2** | `F19` | `src/mover/divergence.py` | Restricted `_has_warp_aligned_block_dim_x` to the entry post-dominator (`ipdom`) chain so a conditional `if mode: requires(bdim.x % 32 == 0)` never leaks into sibling branches, while preserving unconditional `requires(bdim == 256)`. |
| **BUG-A3** | `F22`/`F25` | `src/mover/fp_analysis.py` | When a callee FP `requires_*` referenced `param_idx >= len(call_args)` at a call or GPU `_enqueue_packed_checked` launch site, it was silently skipped. Now fails closed by emitting `FAILED` (`call_requires` + `hint` + `candidate_preconditions`) or `UNKNOWN` (`fp_non_convergence`). |
| **BUG-B1** | `F26` | `src/mover/prover.py` | Shared callees recorded during verification were not persisted per function in the Z3 cache, causing false `--forbid-axioms` entrypoint failures on cache hits. Now tracks `self._fn_called_functions` across all 6 call-recording sites and replays them on cache hit. |
| **BUG-B2** | `F26` | `src/mover/cache.py` | Corrupt non-bool JSON fields (e.g., `"false"` or `1`) could coerce truthily on cache decode, and corrupt `PROVEN` entries with `candidate_preconditions` or `"axiom"` were not rejected. Added strict `_require_bool` validation and fail-closed decode rejection. |
| **BUG-B3** | `F26` | `src/mover/cache.py` | `_encode_loc` anchored `callee_loc` to a single base instead of the enclosing same-file callee, causing inaccurate line remapping in multi-callee functions after line shifts. Now anchors to the largest `c_loc.line <= loc.line` (with deterministic nearest-callee fallback). |

---

## 4. Verification & Quality-Gate Summary

All verification, E2E, Tier 5 adversarial, and static quality gates pass after the `BUG-A1`–`BUG-B3` fixes:

- **Non-E2E Pytest Suites (`27` files in `tests/`, excluding `tests/e2e/`):** **`353/353` PASS** (`0` failed, `0` skipped), including `tests/test_tier5_adversarial.py` (`41/41`), `tests/test_gpu_correctness.py` (`19/19`), `tests/test_host_gpu_launch.py` (`18/18`), `tests/test_cache.py` (`9/9`), `tests/test_audit.py` (`9/9`), `tests/test_verified_intrinsics.py` (`6/6`), `tests/test_multiversion.py` (`6/6`), `tests/test_candidate_preconditions.py` (`5/5`), and `tests/test_interproc_summaries.py` (`4/4`).
- **Opaque-Box E2E Suite (`tests/e2e/run_e2e.py`, zero `mover` imports, zero mocks, zero skips):** **`231/231` PASS** across Tier 1 (`100/100`), Tier 2 (`97/97`), Tier 3 (`23/23`), and Tier 4 (`11/11`).
- **Combined Total:** **`584/584` PASS (`0` failed, `0` skipped)**.
- **Quality Gates (`rc=0`):** `uv run ruff check .`, `uv run ruff format --check .`, `uv run ty check`, and `uv run prek run --all-files`.

---

## 5. Live Single-Session Batched Colab GPU Benchmarks (`NVIDIA Tesla T4`, `sm_75`)

All 4 Phase 5 GPU experiments (12 PTX modules) ran in **one** batched Colab Tesla T4 session (`run-0d0e23`, `ptxas --verbose --gpu-name=sm_75`, 5 warmup launches + 5 interleaved rounds × 20 timed CUDA-event launches, auto-terminated and verified via `colab sessions` → `No active sessions found on server`). **All 12 cubins had `0` spill bytes.**

### 5.1 Causal FlashAttention (`16×512×64`): Verified Intrinsics + Bank-Conflict-Free Swizzle

| Variant | `ptxas` Regs | Spills | Median Latency (μs) | Speedup vs. `Off` | Max Abs Diff vs. `Off` |
| :--- | :---: | :---: | ---: | :---: | :---: |
| `Off (alignment=1)` | 56 | 0 | 5,399.86 | 1.00x | `0.00e+00` |
| `mover lower` (`opt-22` + `-nvptx-short-ptr`) | 80 | 0 | 1,531.23 | 3.53x | `2.99e-05` |
| `verified_load`/`store` (native `mojo -O3`, **unswizzled** `0`) | 165 | 0 | 591.89 | 9.12x | `2.99e-05` |
| **`verified_load`/`store` + Z3-proven `tid & 7` swizzle (native `mojo -O3`)** | **163** | **0** | **555.30** | **9.72x** | `2.99e-05` |

- **Takeaway 1 (Verified Mojo-Level Intrinsics eliminate the `opt-22` regression):** Running `verified_load` / `verified_store` (26/26 Z3-proven) through native `mojo build -O3` retains Modular's 163-register local-array promotion and runs **2.76x faster than standalone `mover lower`** (`1,531 → 555 μs`) and **9.72x faster than `Off (alignment=1)`**.
- **Takeaway 2 (Bank-conflict-free swizzle delivers a real `+6.6%` hardware win):** Proving `prove_bank_conflict_free[16]` with the 8-way XOR swizzle (`tid & 7`) cuts FlashAttention latency from **`591.89 → 555.30 μs` (+6.6%)** while using 2 fewer registers (`165 → 163`).

### 5.2 Zero-Axiom Host → GPU Launch RMSNorm (`max_gpu_rmsnorm_host_launch.mojo`, `4096×4096`)

| Variant (`10/10` proven, `0` axioms, `0` entrypoints, `0` warnings) | `ptxas` Regs | Spills | Median Latency (μs) | Speedup vs. `Off` | Max Abs Diff |
| :--- | :---: | :---: | ---: | :---: | :---: |
| `Off` | 42 | 0 | 1,694.62 | 1.00x | `0.00e+00` |
| **`Assume` (native `mojo -O3`)** | **32** | **0** | **694.06** | **2.44x** | `1.22e-04` |
| `Lower` (`opt-22` + `-nvptx-short-ptr`) | 49 | 0 | 704.31 | 2.41x | `1.22e-04` |

### 5.3 Quantized MatMul `int4` (`256×1024×1024`, `group_size=64`)

| Variant (`15/15` proven) | `ptxas` Regs | Spills | Median Latency (μs) | Speedup vs. `Off` | Max Abs Diff |
| :--- | :---: | :---: | ---: | :---: | :---: |
| `Off` | 50 | 0 | 10,314.46 | 1.00x | `0.00e+00` |
| `verified_native` (`verified_load` on `act` + `verified_div/mod_pow2`) | 36 | 0 | 9,100.89 | 1.13x | `0.00e+00` |
| **`Lower` (`opt-22`, automatic alignment + all div/rem rewrites)** | **36** | **0** | **6,051.54** | **1.70x** | **`0.00e+00`** |

- **Honest comparison:** `verified_native` only annotated `act.load` + inner-loop `kk // 64` / `kk % 64` / `kk // 2` (`1.13x`), whereas `mover lower` automatically upgraded `out.store`/`scales.load` and rewrote outer divisions too (`1.70x`, `0.0` diff) — showing cleanly when automatic IR lowering (`mover lower`) vs. native verified intrinsics (`verified_*` + `mover build`) each win.

### 5.4 Verified Runtime Fast-Path Multi-Versioning (`4096×4096` & `4096×4095`, `0` Axioms)

| Input Shape (Single-Source Kernel, `4/4` proven, `0` axioms) | `ptxas` Regs (`Off / Assume`) | `Off` (μs) | `Assume` (μs) | Speedup | Max Diff vs. NumPy |
| :--- | :---: | ---: | ---: | :---: | :---: |
| `4096×4096` (aligned fast path, `v4` vectorized) | `38 / 16` | 1,278.27 | **575.49** | **2.22x** | `2.43e-04` |
| `4096×4095` (odd shape, safe scalar fallback) | `38 / 16` | 667.53 | **667.63** | **1.00x** | **`0.00e+00`** |
