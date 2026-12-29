# Upstream `modular/modular` (MAX Kernels) PR Candidates

> **Status:** Backlog notes collected from `mover` Phases 6 & 7 (`Mojo 1.3.0`, `max 26.8.0`). Ready to turn into standalone upstream PRs/issues against `modular/modular` — **none of these require `mover` upstream**.

---

## Summary Table

| # | Upstream File (`max/kernels/src/`) | Category | Unmodified PTX Evidence (`sm_80`) | Standalone T4 Impact (`sm_75`) | Priority |
| :-: | :--- | :--- | :--- | :--- | :---: |
| **1** | `nn/rope.mojo` (`97-111, 219-229, 314-332`) | Perf (Alignment / Vectorization) | `192` scalar `ld.global.b8`, `0` `v4` loads (`rope_r3_w8_b256_gs_True`) | **5.45×** (`805.5 → 147.7 μs`, regs `61 → 28`) | **High** |
| **2** | `nn/kv_cache_gather.mojo` (`60-61, 89-100`) | Perf (Signed Div + Alignment) | `10` `div.s64` (`20` div/rem) + `130` `st.global.b8` (`kv_cache_gather_rows_ragged_r3`) | **2.59×** (`120.9 → 46.6 μs`, regs `48 → 16`) | **High** |
| **3** | `linalg/fp8_quantization.mojo` (`135-143`) | Perf (Alignment + NaN Guards + Div) | `33` `st.global.b8`, `65` `setp.nan.f32`, `5` `div.s64` (`scaled_fp8_quant_r2`) | **1.23×** (`328.5 → 267.1 μs`) | **Medium** |
| **4** | `gpu/primitives/block.mojo` (`block.sum[256]`) | Correctness (3D CTA Race) | Static 2-thread `QF_BV` counterexample (`prove_race_free`) | Silent WAW race if `block_dim.y > 1` or `block_dim.z > 1` | **Medium** |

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
- **Evidence:** Phase 6A [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (Rank #1) and Phase 6C [`11-phase6-verbatim-max-audit.md`](research/11-phase6-verbatim-max-audit.md) (§ 2.2, § 4.2 — **5.45×** on Tesla T4, `0.0` `max_abs_diff`, `0` spills).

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
- **Evidence:** Phase 6A [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (Rank #2) and Phase 6C [`11-phase6-verbatim-max-audit.md`](research/11-phase6-verbatim-max-audit.md) (§ 2.2, § 4.2 — **2.59×** on Tesla T4, registers `48 → 16`, `0.0` `max_abs_diff`).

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
- **Evidence:** Phase 6A [`OPPORTUNITY_MATRIX.md`](../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md) (Rank #3) and Phase 6C [`11-phase6-verbatim-max-audit.md`](research/11-phase6-verbatim-max-audit.md) (§ 2.2, § 4.2 — **1.23×** on Tesla T4, `0.0` `max_abs_diff`).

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

## Pre-Submission Checklist (When Filing Upstream)

1. Reproduce each finding on the latest `modular/modular` `main` branch (confirm lines haven't already been refactored since `max 26.8.0`).
2. Attach before/after `mojo build --emit asm --target-accelerator sm_80` PTX diff showing `b8` / `div.s64` / NaN-guard reductions.
3. Run upstream MAX's own kernel unit tests + benchmark harness on NVIDIA GPU hardware to confirm parity and end-to-end speedup.
