# Upstream `modular/modular` (MAX Kernels) PR Candidates

> **Status:** Backlog notes collected from `mover` Phases 6–8 (`Mojo 1.3.0`, `max 26.8.0`). Ready to turn into standalone upstream PRs/issues against `modular/modular` — **none of these require `mover` upstream**.

---

## Summary Table

| # | Upstream File (`max/kernels/src/`) | Category | Unmodified PTX Evidence (`sm_80`) | Standalone T4 Impact (`sm_75`) | Priority |
| :-: | :--- | :--- | :--- | :--- | :---: |
| **1** | `nn/rope.mojo` (`97-111, 219-229, 314-332`) | Perf (Alignment / Host Dispatch) | `192` scalar `ld.global.b8`, `0` `v4` loads (`rope_r3_w8_b256_gs_True`) | **5.45×–5.59×** (`829.7 → 148.4 μs`, regs `61 → 28`); host-dispatch cuts odd overhead `+6.55% → +0.04%` & regs `-40.5%` | **High** |
| **2** | `nn/kv_cache_gather.mojo` (`60-61, 89-100`) | Perf (Signed Div + Alignment) | `10` `div.s64` (`20` div/rem) + `130` `st.global.b8` (`kv_cache_gather_rows_ragged_r3`) | **2.59×–2.92×** (`125.3 → 42.9 μs`, regs `48 → 16`) | **High** |
| **3** | `linalg/fp8_quantization.mojo` (`135-143`) | Perf (Alignment + NaN Guards + Div) | `33` `st.global.b8`, `65` `setp.nan.f32`, `5` `div.s64` (`scaled_fp8_quant_r2`) | **1.22×–1.23×** (`326.5 → 266.8 μs`) | **Medium** |
| **4** | `gpu/primitives/block.mojo` (`block.sum[256]`) | Correctness (3D CTA Race) | Static 2-thread `QF_BV` counterexample (`prove_race_free`) | Silent WAW race if `block_dim.y > 1` or `block_dim.z > 1` | **Medium** |
| **5** | `nn/topk_per_row.mojo` (`150-199, 215`) & `nn/topk_bitonic.mojo` | Perf (Redundant NaN Guards) | `61` `setp.nan.f32` in both `split_partial_topk_float32` and `streaming_topk_float32` | **1.78×–1.81×** (`750.9 → 414.9 μs`, combined with alignment/unroll) | **Medium** |
| **6** | `nn/softmax.mojo` (`1314-1388`) | Perf (Signed Div on `num_splits`) | `6–10` `div.s64`/`rem.s64` in `softmax_split_partial` & `softmax_split_combine` | **1.49×** (`535.3 → 360.2 μs`, regs `28 → 21`) | **Medium** |

---

## PR 1 — `nn/rope.mojo`: Hoist `aligned_loads` Out of `rope_fn` Closure

- **Target:** `max/kernels/src/nn/rope.mojo` (lines `97-111`, `219-229`, `314-332`)
- **Affected Kernel:** `rope_r3_w8_b256_gs_True` (all 4 `rope_r3` specializations in `05_rope.mojo` emitted `192` `ld.global.b8` and `0` `v4` loads).
- **Root Cause:**
  - The `aligned_loads` check branches *inside* the GPU `elementwise` closure `rope_fn`.
  - Because NVPTX compiles both sides of the branch, it still emits the `alignment=1` fallback for `freqs_cis.load[width=8, alignment=1]` (32 bytes → 32 `ld.global.b8` per unrolled step) and `x.load[width=8, alignment=1]` (16 bytes), while `output_fn[alignment=alignment]` receives `alignment=1` from `elementwise`.
- **Proposed Upstream Fix:**
  - Hoist the `aligned_loads` dispatch **outside** the `elementwise` GPU kernel launch (compile-time parameter `aligned_loads: Bool` specialized into two separate `elementwise` launches on the host, or pass `alignment=align_of[SIMD[dtype, width]]()` on the aligned launch path).
  - Verify with `mojo build --emit asm --target-accelerator sm_80` that `ld.global.b8` drops `192 → 0` and `ld.global.v4` / `st.global.v4` appear on the aligned specialization.
- **Evidence:**
  - Phase 6A [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (Rank #1), Phase 6C [`11-phase6-verbatim-max-audit.md`](research/11-phase6-verbatim-max-audit.md) (**5.45×** on T4, `0.0` diff, `0` spills), and Phase 8.4 [`13-phase8-modern-gpu-and-followups.md`](research/13-phase8-modern-gpu-and-followups.md) (**5.59×** re-confirmed on CUDA 13.0 `ptxas`).
  - **Phase 8.1 A/B host-vs-device dispatch proof:** Directly comparing in-kernel branching (`--dispatch=device`) vs. CPU host dispatch (`--dispatch=host`) on `max_gpu_rope` proved that branching inside the GPU kernel adds **`+6.55%`** overhead on odd shapes and keeps `42` registers, whereas hoisting the branch to the CPU host cuts odd-shape overhead to **`+0.04%`** and slashes aligned-path registers by **`-40.5%`** (`42 → 25`).

---

## PR 2 — `nn/kv_cache_gather.mojo`: Enforce `slot >= 0` & Propagate Alignment into `copy_row`

- **Target:** `max/kernels/src/nn/kv_cache_gather.mojo` (lines `60-61`, `89-100`)
- **Affected Kernel:** `kv_cache_gather_rows_ragged_r3_w8_b256_gs_True` (`10` `div.s64`, `20` total div/rem, `130` `st.global.b8`).
- **Root Cause:**
  1. The docstring explicitly states *"Every slot must be non-negative"*, yet `slot = Int(slots[r, j])` is a signed integer with no compiler-visible non-negativity invariant. Consequently, `slot // page_size` and `slot % page_size` compile to expensive 64-bit signed `div.s64` / `rem.s64` instead of unsigned shifts/masks (even when `page_size` is a power of 2 like `128`).
  2. `copy_row[width, alignment=1]` hardcodes `alignment=1` on `output.store`, splitting 16-byte BF16 vector stores into byte-by-byte `st.global.b8`.
- **Proposed Upstream Fix:**
  1. Cast `slot` to `UInt` (after a debug assertion `debug_assert(slot >= 0)` or `assume(slot >= 0)`) before `// page_size` and `% page_size` so NVPTX emits shift/mask for power-of-2 `page_size` and `div.u64` otherwise.
  2. Propagate vector alignment (e.g., `alignment = align_of[SIMD[dtype, width]]()` when `head_dim * size_of[dtype]() % 16 == 0` and base pointers are 16B-aligned) into `copy_row` instead of hardcoding `alignment=1`.
- **Evidence:** Phase 6A [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (Rank #2), Phase 6C [`11-phase6-verbatim-max-audit.md`](research/11-phase6-verbatim-max-audit.md) (**2.59×** on T4, registers `48 → 16`, `0.0` diff), and Phase 8.4 [`13-phase8-modern-gpu-and-followups.md`](research/13-phase8-modern-gpu-and-followups.md) (**2.92×** on CUDA 13.0 `ptxas`).

---

## PR 3 — `linalg/fp8_quantization.mojo`: Propagate Store Alignment & Optional Finite Fast-Math

- **Target:** `max/kernels/src/linalg/fp8_quantization.mojo` (lines `135-143`)
- **Affected Kernel:** `scaled_fp8_quant_r2_w8_b256_gs_True` (`33` `st.global.b8`, `65` `setp.nan.f32`, `5` `div.s64`).
- **Root Cause:**
  1. `out_tensor.store(idx, ...)` defaults to `alignment=1`, emitting 8 scalar `st.global.b8` instructions per 8-element FP8 vector store.
  2. `fp8_quantize[use_clamp=True]` clamps in FP32 without `nnan`/`ninf`, emitting 65 FP32 NaN-guard instructions in PTX.
  3. Flat-index `idx // cols` / `idx % cols` emits signed `div.s64`.
- **Proposed Upstream Fix:**
  1. Pass `alignment=align_of[SIMD[out_dtype, width]]()` (when row stride is a multiple of `width`) to `out_tensor.store`.
  2. Use `UInt` for non-negative flat index `divmod`.
  3. Consider an opt-in compile-time flag or fast-clamp path when callers guarantee finite activations (or verify whether `max`/`min` NaN semantics are intentionally relied upon by callers).
- **Evidence:** Phase 6A [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (Rank #3), Phase 6C [`11-phase6-verbatim-max-audit.md`](research/11-phase6-verbatim-max-audit.md) (**1.23×** on T4, `0.0` diff), and Phase 8.4 [`13-phase8-modern-gpu-and-followups.md`](research/13-phase8-modern-gpu-and-followups.md) (**1.22×** on CUDA 13.0 `ptxas`).

---

## PR 4 — `block.sum[256]`: Guard or Document 3D CTA Launch-Shape Assumption

- **Target:** MAX GPU block reduction primitive (`block.sum[block_size]`, used by `rms_norm_gpu` / `softmax`)
- **Root Cause (discovered by `mover`'s `prove_race_free()` in Phase 7.3):**
  - `block.sum[256]` indexes its shared-memory reduction buffer solely by `thread_idx.x` (flattened 1D assumption).
  - If a caller launches the kernel with a 2D/3D CTA (`block_dim.y > 1` or `block_dim.z > 1`), two distinct threads `(tid.x, 0, 0)` and `(tid.x, 1, 0)` write to the **exact same shared-memory slot** in the same barrier phase without synchronization — a silent write-after-write (WAW) data race.
- **Proposed Upstream Fix:**
  - Add `debug_assert(block_dim.y == 1 and block_dim.z == 1, "block.sum requires a 1D thread block")` (or document the 1D CTA precondition explicitly in the docstring and consider linearizing `(tid.z * block_dim.y + tid.y) * block_dim.x + tid.x` if 2D/3D blocks are intended to be supported).
- **Evidence:** Phase 7.3 [`12-phase7-moonshots-and-killswitches.md`](research/12-phase7-moonshots-and-killswitches.md) (§ 3, "Bonus finding").

---

## PR 5 — `nn/topk_per_row.mojo` & `nn/topk_bitonic.mojo`: Remove Redundant NaN Guards in Bitonic Sort

- **Target:** `max/kernels/src/nn/topk_per_row.mojo` (lines `150-199`, `215`) and `max/kernels/src/nn/topk_bitonic.mojo`
- **Affected Kernels:** `split_partial_topk_float32` (`61` `setp.nan.f32`) and `streaming_topk_float32` (`61` `setp.nan.f32`).
- **Root Cause:**
  - Line `215` of `topk_per_row.mojo` already documents that NaNs are mapped away by the caller before entering the shared-memory bitonic sort/merge.
  - Because the inner compare-and-swap still uses IEEE NaN-preserving comparisons, NVPTX emits `61` `setp.nan.f32` guard instructions per kernel.
- **Proposed Upstream Fix:**
  - Replace the IEEE NaN-checking compare-and-swap inside the bitonic sort tree with a NaN-free fast compare-and-swap (`select(a > b, a, b)` / ordered comparison), keeping the caller's existing NaN-sanitization step.
- **Evidence:** Phase 6A [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (Rank #4), Phase 6C [`11-phase6-verbatim-max-audit.md`](research/11-phase6-verbatim-max-audit.md) (**1.78×** on T4, `0.0` diff), and Phase 8.4 [`13-phase8-modern-gpu-and-followups.md`](research/13-phase8-modern-gpu-and-followups.md) (**1.81×** on CUDA 13.0 `ptxas`, noting standalone gains combine alignment, NaN-guard removal, and unrolling).

---

## PR 6 — `nn/softmax.mojo`: Avoid Signed `div.s64` on Positive `num_splits` in Split-K Softmax

- **Target:** `max/kernels/src/nn/softmax.mojo` (lines `1314-1388`)
- **Affected Kernels:** `softmax_split_partial_*` and `softmax_split_combine_*` (`6–10` signed `div.s64`/`rem.s64` ops across both `bfloat16` and `float32` specializations).
- **Root Cause:**
  - `divmod(pair_idx, num_splits)` and `ceildiv(ceildiv(row_size, BLOCK_SPAN), num_splits)` compile to signed 64-bit `div.s64` because `num_splits > 0` (and power-of-2 split counts) are not expressed via `UInt` or compile-time specialization.
- **Proposed Upstream Fix:**
  - Cast non-negative indices and `num_splits` to `UInt` (or specialize/bit-shift when `num_splits` is a power of 2) before `divmod` / `ceildiv` so NVPTX emits shifts/masks or unsigned `div.u64` instead of `div.s64`.
- **Evidence:** Phase 6A [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (Rank #5), Phase 6C [`11-phase6-verbatim-max-audit.md`](research/11-phase6-verbatim-max-audit.md) (**1.49×** on T4, regs `28 → 21`, `0.0` diff), and Phase 8.4 [`13-phase8-modern-gpu-and-followups.md`](research/13-phase8-modern-gpu-and-followups.md) (**1.49×** re-confirmed on CUDA 13.0 `ptxas`).

---

## Reusable Upstream Pattern & Non-Issues

- **General host-dispatch pattern (beyond `nn/rope.mojo`):** Anywhere upstream MAX currently branches `if aligned:` *inside* an `elementwise` GPU closure, hoisting that branch to the CPU host launch site avoids compiling the `alignment=1` byte-load fallback into the aligned kernel and cuts aligned-path register pressure (`-23.8%` to `-40.5%` in Phase 8.1).
- **Not an upstream bug (`cols=4095` tail-write race):** The unmasked `offset < num_cols` tail-write race noted in Research Note 13 § 4.3 exists only in `mover`'s simplified `benchmarks/max_kernels/max_gpu_{rmsnorm,softmax,rope}.mojo` benchmark copies — **not** in upstream `modular/modular` (do not file upstream).

---

## Pre-Submission Checklist (When Filing Upstream)

1. Reproduce each finding on the latest `modular/modular` `main` branch (confirm lines haven't already been refactored since `max 26.8.0`).
2. Attach before/after `mojo build --emit asm --target-accelerator sm_80` PTX diff showing `b8` / `div.s64` / NaN-guard reductions.
3. Run upstream MAX's own kernel unit tests + benchmark harness on NVIDIA GPU hardware to confirm parity and end-to-end speedup.
