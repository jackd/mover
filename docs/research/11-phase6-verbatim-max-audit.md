# Research Note 11 — Phase 6: Verbatim Production MAX Kernel Audit, IR Hardening & Live GPU Evaluation

- **Date:** 2026-12-28
- **Toolchain:** `Mojo 1.3.0 (421b1046)`, `max 26.8.0`, `llvm-22` (`opt-22` / `llc-22`), `z3-solver 5.5.0`
- **Live GPU Hardware:** NVIDIA **Tesla T4** (`sm_75`, single batched Google Colab session, immediately torn down and verified with `colab sessions`)
- **Raw Auditable GPU Data:** [`benchmarks/upstream_max_audit/phase6c_gpu_results.json`](../../benchmarks/upstream_max_audit/phase6c_gpu_results.json)
- **Phase 6A Opportunity Matrix:** [`benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md`](../../benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md)

---

## 1. Plain-English Executive Summary

Earlier phases of `mover` proved that contract-guided compiler hints and verified LLVM IR lowering can speed up standalone GPU kernels. **Phase 6** asked a harder question: *do real, unmodified production MAX kernels shipped inside `modular/max` actually leave performance on the table in their compiled GPU code (PTX), and can minimal-diff `mover` contracts recover it without breaking numerical accuracy?*

To answer this honestly, we split Phase 6 into three stages:

1. **Phase 6A — Verbatim Production MAX Audit:** We wrote five thin Mojo harnesses importing unmodified production MAX kernels directly from the installed `.mojoc` packages (`nn`, `kv_cache`, `quantization`, `linalg`) at realistic LLM serving shapes. Compiling them to NVPTX emitted **107 GPU kernels** totaling **100,175 PTX instructions** across 5 families. Our PTX opportunity scanner automatically ranked the biggest missed optimizations and logged **28** real IR/prover friction points.
2. **Phase 6B — Production IR & Prover Hardening:** Real MAX kernels overwhelmingly use `bfloat16`/`float16`, 128-bit (`i128`) packed loads, multi-level `TileTensor`/`LayoutTensor` structs, and LLVM 23 float literals (`f0x...`, `-inf`). We closed all 10 Phase 6B IR/prover gaps plus 3 verbatim MAX IR compatibility fixes (verified by 25 new unit & adversarial soundness tests).
3. **Phase 6C — Minimal-Diff Patches & Live Batched GPU Evaluation:** We extracted the exact inner kernel math and dtypes (`bfloat16`, `float8_e4m3fn`, `float32`) of the top 5 missed-optimization targets into standalone `.mojo` kernels annotated **only** with zero-dependency `# @...` structured comments. Every kernel verified cleanly (`40` total proven obligations, `0` failed, `0` unknown, `0` warnings; **0 axioms** on RoPE and KV-Cache Gather, 1 explicit `# @axiom_isfinite` boundary axiom on FP8 Quant, Softmax, and Top-K). In a single batched Colab **Tesla T4 (`sm_75`)** session, `mover` achieved **1.23× to 5.45×** wall-clock speedups with **`0.0` `max_abs_diff` vs stock `Off`** and **`0` bytes of register spills** on all 5 kernels.

---

## 2. Production Opportunity Matrix & Upstream MAX Root Causes

### 2.1 Family-Level Scan Summary (Phase 6A, `sm_80`)

| Family | Harness | Kernels (PTX) | Total PTX Insns | `div/rem` (`s64`) | `b8` ld/st | `v4` ld/st | NaN Guards | Shared Ops | Barriers |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| Paged/Ragged KV-Cache & FlashAttention | `01_kv_cache_flash_attention.mojo` | 13 | 13,669 | 100 (31) | 264 | 49 | 5 | 115 | 33 |
| MoE Top-K Routing, Token Permutation & Gather | `02_moe_routing_gather.mojo` | 51 | 54,626 | 92 (20) | 0 | 317 | 285 | 4,845 | 585 |
| Quantized Dequantization & Group-Wise MatMul | `03_quant_dequant_matmul.mojo` | 11 | 20,003 | 30 (10) | 69 | 273 | 196 | 1,136 | 28 |
| Production RMSNorm & Softmax | `04_rmsnorm_softmax.mojo` | 27 | 7,816 | 35 (9) | 0 | 171 | 12 | 104 | 64 |
| Production RoPE & Fused QK-Norm-RoPE | `05_rope.mojo` | 5 | 4,061 | 0 (0) | 768 | 2 | 0 | 0 | 0 |
| **Total** | **5 families** | **107** | **100,175** | **257 (70)** | **1,101** | **812** | **498** | **6,200** | **710** |

### 2.2 Five Concrete Upstream MAX Root Causes

Inspecting the emitted PTX alongside upstream `modular/modular/max/kernels/src/` uncovered five concrete, upstream-PR-worthy missed optimizations:

1. **Rank #1 — Family 5 (`nn/rope.mojo:97-111,219-229,314-332`, `rope_r3_w8_b256_gs_True`):**
   - *Symptom:* `192` scalar 1-byte `ld.global.b8` loads and `0` wide 16-byte `v4` loads.
   - *Root cause:* The `aligned_loads` check branches *inside* the GPU closure `rope_fn`, so NVPTX still compiles the `alignment=1` fallback for `freqs_cis.load[width=8, alignment=1]` (32 bytes = 32 `ld.global.b8` instructions per unrolled iteration) and `x.load[width=8, alignment=1]` (16 bytes), while `output_fn[alignment=alignment]` receives `alignment=1` from `elementwise`.
2. **Rank #2 — Family 1 (`nn/kv_cache_gather.mojo:60-61,89-100`, `kv_cache_gather_rows_ragged_r3`):**
   - *Symptom:* `10` signed 64-bit `div.s64` (`20` total div/rem) and `130` scalar `st.global.b8` stores.
   - *Root cause:* The docstring states *"Every slot must be non-negative"*, yet `slot = Int(slots[r, j])` has no compiler-visible non-negativity contract, forcing expensive signed `div.s64`/`rem.s64` for `slot // page_size` and `slot % page_size`. Simultaneously, `copy_row[width, alignment=1]` passes `alignment=1` to `output.store`, splitting 16-byte BF16 stores into byte-by-byte `st.global.b8`.
3. **Rank #3 — Family 3 (`linalg/fp8_quantization.mojo:135-143`, `scaled_fp8_quant_r2`):**
   - *Symptom:* `5` `div.s64` (`10` div/rem), `33` `st.global.b8` stores, `65` FP32 `setp.nan.f32` NaN guards, and `3` direct `mover suggest` hits.
   - *Root cause:* `out_tensor.store(idx, ...)` defaults to `alignment=1` (emitting 8 scalar `st.global.b8` per 8 FP8 elements), `fp8_quantize[use_clamp=True]` clamps in FP32 without `nnan`/`ninf` flags, and flat-index `idx // cols` / `idx % cols` emits signed `div.s64`.
4. **Rank #4 — Family 2 (`nn/topk_per_row.mojo:150-199` & `nn/topk_bitonic.mojo`, `split_partial_topk_float32`):**
   - *Symptom:* `61` FP32 `setp.nan.f32` NaN guards, `540` shared-memory ops, and `24` `bar.sync` barriers.
   - *Root cause:* The shared-memory bitonic sort/merge emits NaN guards on every compare-and-swap even though `topk_per_row.mojo:215` documents that NaNs are already mapped away by the caller.
5. **Rank #5 — Family 4 (`nn/softmax.mojo:1314-1388`, `softmax_split_partial_bfloat16_float32_4`):**
   - *Symptom:* `2` `div.s64` (`6` div/rem), `3` NaN guards, `8` shared-memory ops, and `6` barriers.
   - *Root cause:* `divmod(pair_idx, num_splits)` and `ceildiv(ceildiv(row_size, BLOCK_SPAN), num_splits)` emit signed `div.s64` because `num_splits > 0` (power-of-2) is unproven, and FP32 `max` emits NaN guards without `isfinite`.

---

## 3. Phase 6B Production IR & Prover Hardening Impact

Running Phase 6A against real MAX `.nvptx.ll` sidecars immediately revealed why toy-kernel verifiers fail on production code: **107/107** verbatim MAX kernels used `i128` packed types, **9/107** used `bfloat`/`half` `bitcast` loads, and `mha_depth128` / `softmax_split_partial` emitted LLVM 23 `f0x<8-hex>` and bare `-inf`/`+inf` float literals that `opt-22` rejected.

Phase 6B (`src/mover/{fp_analysis,llvm_parser,prover,ir_lower}.py`, `mojo/mover/contracts.mojo`) closed all 10 production gaps plus the 3 verbatim MAX IR bugs (backed by 25 unit & adversarial soundness tests in `tests/test_phase6b_ir_hardening.py`):

| Hardening Area | Before Phase 6B | After Phase 6B |
| :--- | :--- | :--- |
| **BF16/FP16 packed loads** | `bitcast` between `i16`/`i128` and `bfloat`/`half`/`<8 x bfloat>` lost finiteness facts | Sound load-time snapshotting & `bitcast` tracking (`fp_analysis.py`), fail-closed on `half <-> bfloat` reinterpretation |
| **NVPTX `.ftz.` & FP intrinsics** | Unknown call invalidated float facts | Sound abstract transfer for `llvm.nvvm.{fma,sqrt,fmax,fmin,fabs,ex2.approx}.*` (downgrading `pos -> nonneg` under FTZ) |
| **Verbatim MAX `opt-22` IR** | `opt-22` rejected `f0x<8-hex>`, bare `-inf`/`+inf`, and `half`/`bfloat` NaN literals | `normalize_llvm_ir_for_opt22` normalizes all three cleanly (verified with `opt-22 -passes=verify`) |
| **128-bit & multi-index GEP** | `i128` size unknown; multi-index struct/array GEPs fell back to `UnknownInst` | `"i128": (16, 16)`, recursive struct/packed-struct offsets, and constant/dynamic multi-index GEP lowering |
| **128B alignment & implicit align** | Max upgrade capped at 64B; loads without explicit `, align N` skipped | Checks `(128, 64, 32, 16, 8)` and injects `, align N` safely on non-atomic loads/stores |
| **Tiny pure stdlib helpers** | Any un-inlined stdlib wrapper dropped pointer/FP dataflow | Fail-closed summaries for tiny acyclic pure helpers (`<=8` blocks, `<=64` insts, zero axioms/requires/writes) |

### Concrete Example: Minimal-Diff `# @...` Contract on BF16 RoPE

In `benchmarks/upstream_max_audit/patched/01_rope_ragged_patched.mojo`, the kernel body is standard `TileTensor` Mojo code with `alignment=1` loads/stores (so stock `mojo build -O3` compiles the exact unaligned baseline):

```mojo
# @requires(total_tokens > 0 and total_tokens <= 65536 and num_batches > 0 and num_batches <= 1024 and num_heads == 32 and head_dim == 128)
# @requires_aligned[16](out_ptr)
# @requires_aligned[16](x_ptr)
# @requires_aligned[16](freqs_ptr)
# @requires_disjoint(out_ptr, x_ptr)
# @requires_disjoint(out_ptr, freqs_ptr)
```

In `Off` mode, NVPTX emits **64** scalar `ld.global.b8` / `st.global.b8` instructions and **4** integer `div`/`rem` ops. Under `mover lower --comments`, Z3 proves all 8 obligations with **0 axioms** (the `main()` host `DeviceContext.enqueue_function` launch proves every kernel precondition end-to-end), collapsing all 64 byte ops into **6** wide 128-bit `ld.global.v4` / `st.global.v4` instructions and cutting registers from **61 -> 28**.

---

## 4. Live Single-Session Batched Colab GPU Evaluation (`Tesla T4`, `sm_75`)

All 5 patched kernels were pre-compiled locally to `sm_75` PTX in three modes (`off` = stock `mojo build -O3`, `assume` = `mover build --comments -O3`, `lower_auto` = `mover lower --comments -O3`) and executed in **one** batched Colab session via `benchmarks/upstream_max_audit/run_phase6c_gpu_bench.py`. Timing used interleaved CUDA events (`5` warmup launches, `7` rounds × `25` launches, median reported), `ptxas --verbose --gpu-name=sm_75` reported exact SASS register/spill/stack usage, and every variant was checked against both `Off` and a NumPy CPU reference.

### 4.1 Verification & PTX Codegen Summary (`sm_75`, `-O3`)

| Kernel | Family | Proven / Axioms / Warns | PTX Insns (`Off -> Ass -> Low`) | `v4` Mem (`Off -> Ass -> Low`) | `b8` Mem (`Off -> Ass -> Low`) | Divs (`Off -> Ass -> Low`) | NaN Guards (`Off -> Ass -> Low`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_ragged_patched` | Family 5 (RoPE) | **8 / 0 / 0** | `362 -> 313 -> 238` | `0 -> 0 -> 6` | `64 -> 64 -> 0` | `4 -> 0 -> 0` | `8 -> 8 -> 16` |
| `kv_cache_gather_ragged_patched` | Family 1 (KV-Cache) | **6 / 0 / 0** | `164 -> 63 -> 61` | `0 -> 2 -> 2` | `32 -> 0 -> 0` | `4 -> 0 -> 0` | `0 -> 0 -> 0` |
| `scaled_fp8_quant_patched` | Family 3 (Quant/FP8) | **7 / 1 / 0** | `544 -> 490 -> 452` | `0 -> 1 -> 1` | `24 -> 0 -> 0` | `2 -> 2 -> 0` | `8 -> 8 -> 0` |
| `softmax_split_partial_patched` | Family 4 (Softmax) | **10 / 1 / 0** | `208 -> 159 -> 207` | `0 -> 0 -> 1` | `8 -> 8 -> 0` | `4 -> 0 -> 0` | `0 -> 0 -> 0` |
| `topk_bitonic_patched` | Family 2 (MoE/TopK) | **9 / 1 / 0** | `173 -> 125 -> 805` | `0 -> 1 -> 3` | `16 -> 0 -> 0` | `2 -> 2 -> 0` | `0 -> 0 -> 0` |

*Note on axioms & GPU correctness:* `rope_ragged_patched` and `kv_cache_gather_ragged_patched` pass `--forbid-axioms --deny-warnings` (**0 axioms**). The three floating-point kernels (`03`, `04`, `05`) each declare exactly **1** explicit `# @axiom_isfinite` trust-boundary axiom on caller-provided device input buffers; `softmax_split_partial_patched` and `topk_bitonic_patched` additionally prove **0 divergent barriers** across their shared-memory reduction / bitonic sort trees.

### 4.2 Live Tesla T4 (`sm_75`) Latency, `ptxas` SASS Registers & Numerical Parity

All values below are copied verbatim from [`benchmarks/upstream_max_audit/phase6c_gpu_results.json`](../../benchmarks/upstream_max_audit/phase6c_gpu_results.json). Every variant across all 5 kernels had **`0` spill bytes** and **`0` stack bytes**.

| Kernel (Shape) | Variant | `ptxas` Regs | Spills / Stack (B) | Median Latency (μs) | Speedup vs `Off` | Max Abs Diff vs `Off` | Max Abs Diff vs NumPy Ref |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: |
| **`rope_ragged_patched`** | `off` | 61 | 0 / 0 | 805.503 | 1.00× | `0.0` | `0.015625` (1-ULP bf16) |
| `(2048 tok × 32h × 128d, bf16)` | `assume` | 59 | 0 / 0 | 435.272 | 1.85× | `0.0` | `0.015625` |
| | `lower_auto` | **28** | 0 / 0 | **147.685** | **5.45×** | `0.0` | `0.015625` |
| **`kv_cache_gather_ragged_patched`** | `off` | 48 | 0 / 0 | 120.850 | 1.00× | `0.0` | `0.0` |
| `(4096 × 8 slots × 128d, bf16)` | `assume` | **16** | 0 / 0 | **46.604** | **2.59×** | `0.0` | `0.0` |
| | `lower_auto` | **16** | 0 / 0 | 46.671 | **2.59×** | `0.0` | `0.0` |
| **`scaled_fp8_quant_patched`** | `off` | 36 | 0 / 0 | 328.499 | 1.00× | `0.0` | `1.0` (E4M3FN step) |
| `(4096 × 4096, bf16 -> fp8)` | `assume` | 51 | 0 / 0 | 293.443 | 1.12× | `0.0` | `1.0` |
| | `lower_auto` | 38 | 0 / 0 | **267.059** | **1.23×** | `0.0` | `1.0` |
| **`softmax_split_partial_patched`** | `off` | 28 | 0 / 0 | 957.925 | 1.00× | `0.0` | `3.05e-05` |
| `(4096 × 4096, 4 splits, bf16->f32)` | `assume` | 24 | 0 / 0 | 850.719 | 1.13× | `0.0` | `3.05e-05` |
| | `lower_auto` | **21** | 0 / 0 | **642.909** | **1.49×** | `0.0` | `3.05e-05` |
| **`topk_bitonic_patched`** | `off` | 31 | 0 / 0 | 746.725 | 1.00× | `0.0` | `0.0` |
| `(4096 × 4096, K=32, f32)` | `assume` | 37 | 0 / 0 | 450.145 | 1.66× | `0.0` | `0.0` |
| | `lower_auto` | 47 | 0 / 0 | **419.361** | **1.78×** | `0.0` | `0.0` |

### 4.3 Honest Analysis of Positive, Neutral, and Trade-Off Results

Following Hard Constraint #5 (*Measure before building*), we report both the wins and the nuanced trade-offs observed on live hardware:

- **Largest win (`rope_ragged_patched`, 5.45×):** `Assume` alone could not eliminate the `64` scalar `b8` loads/stores (Mojo's native backend kept `alignment=1` on `TileTensor.load`/`store`, giving 1.85× solely from eliminating `div.s64` and folding branches). `mover lower` directly upgraded the LLVM IR `load`/`store` alignments to 16B (`64 b8 -> 0`, `0 v4 -> 6`), slashing register usage from `61 -> 28` and delivering **5.45×** (`805.5 -> 147.7 μs`).
- **Neutral `Assume` vs `Lower` tie (`kv_cache_gather_ragged_patched`, 2.59× vs 2.59×):** Here native `Assume` already collapsed all `32 b8 -> 0` and `4 divs -> 0` and dropped registers `48 -> 16`. `Lower` matched it identically (`46.60 μs` vs `46.67 μs`, within 0.1% noise). When native `Assume` already achieves full vectorization, `Lower` adds no extra runtime gain.
- **Register growth trade-off (`scaled_fp8_quant_patched` `Assume` & `topk_bitonic_patched` `Lower`):**
  - On `scaled_fp8_quant_patched`, `Assume` increased registers from `36 -> 51` (still 1.12× faster), whereas `Lower` eliminated the remaining `2` `div.s64`, `8` NaN guards, and `3` branches while holding registers at `38` (**1.23×**).
  - On `topk_bitonic_patched`, `opt-22 -O3` aggressively unrolled the bitonic sort loop (`173 -> 805` PTX insns, `31 -> 47` registers). On Tesla T4 this stayed spill-free (`0` spills) and won at **1.78×** (`419.4 μs` vs `450.1 μs` for `Assume`), but on heavier kernels this unroll expansion can hurt occupancy — directly motivating Phase 7's `mover tune` Pareto register/unroll auto-tuner.
- **NaN-guard count nuance on `rope_ragged_patched`:** `Lower` unrolled the `iters=2` BF16 conversion loop, causing static PTX `nan_guards` to count `8 -> 16` (two unrolled copies of the BF16 conversion sequence) even though total PTX instructions dropped `362 -> 238` and runtime improved **5.45×**.

---

## 5. Honest Limitations & Upstream Takeaways

1. **Imported `.mojoc` `!DIFile` filtering:** When auditing unmodified MAX harnesses that import precompiled `.mojoc` libraries, emitted `.nvptx.ll` sidecars carry `!DIFile` metadata pointing to `max/kernels/src/...` rather than the caller's harness file. Running `mover suggest` with default source filtering therefore skips imported device kernels (`0 functions scanned`); direct sidecar inspection (`target_source=None`, as in `scan_opportunities.py`) is required.
2. **Standalone patched kernels vs opaque packed closures:** Verbatim `elementwise` MAX kernels compile to packed 160-byte struct ABI parameters that cannot be cleanly launched through `ctypes libcuda.so.1`. Our Phase 6C patches isolate the exact inner kernel math, dtypes, and missed-optimization patterns behind flat pointer/scalar signatures so `Off`, `Assume`, and `Lower` are measured strictly apples-to-apples on the exact same GPU hardware.
3. **Directly upstreamable PRs to `modular/modular`:** Even without `mover`, three findings are immediately actionable in upstream MAX:
   - Hoist `aligned_loads` out of `rope_fn` in `nn/rope.mojo` so the unaligned `b8` fallback is not compiled into aligned specializations.
   - Guard/prove `slot >= 0` and propagate alignment into `copy_row` in `nn/kv_cache_gather.mojo`.
   - Propagate vector alignment into `out_tensor.store` and allow caller-guaranteed finite fast-math on `fp8_quantize[use_clamp=True]` in `linalg/fp8_quantization.mojo`.
