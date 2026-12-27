# Research Note 09 — Phase 4: Targeted Lowering Polish, Contract Discovery & Advanced LLM Kernels

- **Date:** 2026-12-26
- **Upstream Baseline:** `modular/modular @ 342bd6a4` (zero upstream MAX edits)
- **Toolchain:** `Mojo 1.3.0 (421b1046)`, `max 26.8.0`, `z3-solver 5.5.0`, `opt-20` / `llc-20` (Ubuntu LLVM 20.1.2), Linux x86_64 host (AVX-512) + NVIDIA Tesla T4 (`sm_75`, Turing, Colab single-session batched run)
- **Evaluation Suites:** `benchmarks/max_kernels/` (9 GPU kernels across 7 `.mojo` files + 5 CPU kernels), `tests/test_max_kernels.py`, `tests/test_fp_fast_math.py`, `tests/test_suggest.py`, `tests/e2e/`

---

## 1. Plain-English Executive Summary

Phase 4 focused on four practical gaps surfaced by Phase 3's hardware measurements:

1. **Host CPU target-feature lowering (`--mcpu`):** Passing `-mcpu=native` to `opt-20` and `llc-20` on host CPU unlocks full 512-bit AVX-512 instructions (`vmovups %zmm0`, `vfmadd213ps`), making `max_swiglu_fused` **~9.3x faster** than `--mcpu generic` (`1.31 ms` vs `12.15 ms`, bit-exact checksum) and cutting `max_gather_checked_cpu` to `42` instructions with zero `memcpy@PLT` calls.
2. **GPU loop-unroll & register-pressure control (`--loop-unroll`):** Injecting `!llvm.loop.unroll.disable` or `!llvm.loop.unroll.count` metadata on natural-loop backedges lets developers cap `ptxas` SASS register pressure directly. On live NVIDIA Tesla T4 (`sm_75`), `--loop-unroll disable` cuts `ptxas` SASS registers by **-34% on RMSNorm** (`47 -> 31`), **-47% on Softmax** (`60 -> 32`), **-43% on MoE Routing** (`42 -> 24`), and **-70% on Gather** (`46 -> 14`) with zero spills; `--loop-unroll 2` on Softmax speeds up `Lower` by **4.8%** (`857.40 -> 816.30 μs`, **3.32x** over `Off`).
3. **Sound float preconditions (`nnan`/`ninf`) & contract discovery (`mover suggest`):** A 7-state IEEE-754 abstract-interpretation lattice (`src/mover/fp_analysis.py`) proves per-instruction `nnan`/`ninf` fast-math flags without ever triggering NaN/Inf/signed-zero unsoundness, while read-only `mover suggest` scans any Mojo/MAX file and proposes concrete `# @requires` / `# @requires_aligned` / `# @requires_disjoint` / float contracts for unverified optimization sites (never editing files or proposing `axiom`).
4. **Advanced LLM GPU kernels (Quantized MatMul `int4`/`int8`/`fp8`, MoE Routing, Causal FlashAttention with `ptr addrspace(3)` shared memory):**
   - **Causal FlashAttention (`max_flash_attention_causal_gpu`, `16×512×64`):** `mover lower` proves shared-memory tile bounds, causal mask (`kv_pos <= q_pos`), and 16-byte XOR bank-conflict-free swizzle alignment across `ptr addrspace(3)` (`AddressSpace.shared`), eliminating all `128` byte-level memory ops (`128 -> 0`) and delivering **3.66x speedup over `Off`** (`5,858.41 -> 1,599.39 μs`) and **2.74x speedup over `Assume`** (`4,374.40 -> 1,599.39 μs`), with **`1.86e-7`** max error vs a CPU NumPy reference.
   - **Quantized MatMul (`int4`, `int8`, `fp8`, `256×1024×1024`, `group_size=64`):** Rewriting group-index `sdiv`/`srem` (`kk // 64`, `kk % 64`) into `lshr`/`and` eliminates all `div.s64`/`rem.s64` in PTX and delivers **1.70x (`int4`)**, **1.44x (`int8`)**, and **1.43x (`fp8`)** live GPU speedups over `Off` — beating `Assume` by **1.32x–1.55x** with `0.0` diff vs `Off` and `<= 1.1e-4` diff vs CPU NumPy reference.
   - **MoE Top-K Routing (`max_moe_routing_gpu`, `2048×2×4096`):** Explicitly audits the router boundary (`0 <= expert_id < num_experts`) via `# @axiom`, rewrites `flat_idx // top_k` and `flat_idx % top_k`, upgrades all vector loads/stores to `align 16`, and achieves **3.01x speedup** (`1,361.59 -> 451.66 μs`) with **`0.0`** error vs CPU NumPy reference.

---

## 2. Milestone 1 — Host CPU `--mcpu` & GPU `!llvm.loop.unroll.*` Control

### 2.1 Host CPU Target-Feature Lowering (`--mcpu`)

In Phase 3, `llc-20` defaulted to a generic x86-64 baseline (SSE2), leaving AVX-512 instructions unused on host CPUs. In Phase 4 (M1), `src/mover/ir_lower.py` passes `-mcpu=native` by default (overridable via `--mcpu <cpu>`) to `opt-20` and `llc-20` on host CPU targets only (strictly isolated from NVPTX GPU targets), and strips/rewrites Mojo's pinned `"target-cpu"`/`"target-features"` function attributes when `--mcpu` is explicitly overridden.

**Measured CPU Results (`run_max_eval.py`, `-O3`, x86_64 AVX-512 host, 100% bit-exact checksum parity):**

| Kernel | `Lower` vs `Assume` / `Generic` | Codegen Highlights | Checksum Parity |
| :--- | :---: | :--- | :---: |
| `max_swiglu_fused` (`--mcpu native` vs `generic`) | **`1.31 ms` vs `12.15 ms` (~9.3x faster)** | `281` `vfmadd/zmm/ymm` hits vs `0`; `56` insns (`Lower`) < `59` (`Assume`) < `73` (`Off`) | Exact (`33.48722103203181`) |
| `max_gather_checked_cpu` | Matches/beats `Assume` | Full 512-bit AVX-512 inline copies (`vmovups %zmm0`), **`42` insns** vs `56` (`Assume`) / `145` (`Off`), `0` `memcpy@PLT` | Exact (`1.1399998161941767`) |
| `max_rms_norm_cpu` | **`1.01x`** vs `Assume` | Vectorized AVX-512 + direct IR lowering | Exact |
| `max_rope_apply_cpu` | **`1.09x`** vs `Assume` | Vectorized AVX-512 + direct IR lowering | Exact |
| `max_softmax_step3_cpu` | **`0.99x`** vs `Assume` | Vectorized AVX-512 + direct IR lowering | Exact |

### 2.2 GPU Loop-Unroll & Register-Pressure Control (`--loop-unroll`)

When `mover lower` folds inner-loop bounds checks, `opt-20 -O3` can aggressively unroll the simplified loop, increasing GPU register count (e.g., `32 -> 60` SASS registers on Softmax). Phase 4 tracks natural-loop backedge IR lines (`loop_backedge_lines` in `ProvenFunctionFacts`) and injects LLVM loop metadata when `--loop-unroll disable` or `--loop-unroll <N>` is requested:

```llvm
; Before (--loop-unroll auto): opt-20 unrolls freely -> 60 SASS regs on Softmax
br i1 %cond, label %loop.body, label %loop.exit

; After (--loop-unroll disable): capped unrolling -> 32 SASS regs (-47%)
br i1 %cond, label %loop.body, label %loop.exit, !llvm.loop !99
!99 = distinct !{!99, !100}
!100 = !{!"llvm.loop.unroll.disable"}
```

Offline `sm_80` PTX reductions:
- `max_gpu_softmax.mojo` (`loop_unroll_hints_added=3`): PTX lines `716 -> 550–558` (`-22%` to `-23%`), `.f32` virtual registers `%f<188> -> %f<100>` (`-47%`).
- `max_gpu_rmsnorm.mojo` (`loop_unroll_hints_added=2`): PTX lines `432 -> 334` (`-23%`), `.f32` virtual registers `%f<123> -> %f<63>` (`-49%`).

*(See Section 5.2 below for live GPU `ptxas` SASS register counts and latency across `auto`, `disable`, and `2`.)*

---

## 3. Milestone 2 — Sound Float Preconditions & Per-Instruction `nnan`/`ninf`

Instead of a blanket `-ffast-math` flag (which silently breaks NaN/Inf/signed-zero semantics), Phase 4 adds 9 typed float contract primitives (`requires_isfinite`, `requires_positive`, `requires_nonneg`, plus `prove_*` and `axiom_*` variants) across `SIMD`, `Pointer`, and `Span`, backed by a sound 7-state IEEE-754 abstract-interpretation lattice (`src/mover/fp_analysis.py`):

- **Lattice states:** `POS_FINITE`, `NONNEG_FINITE`, `NONZERO_FINITE`, `FINITE`, `POS_NO_NAN`, `NO_NAN`, `TOP` (with RPO fixed-point iteration bridged to Z3 integer proofs for `sitofp`/`uitofp`, including `[-65504, 65504]` bounds for `half`).
- **Strict IEEE-754 soundness invariants** (verified by 19 unit & adversarial tests in `tests/test_fp_fast_math.py`):
  - Never emits `ninf` on potentially overflowing `fadd`/`fsub`/`fmul`/`fdiv` or PTX `.ftz.` `rsqrt`.
  - `fdiv` with `NONNEG_FINITE` divisor emits neither `nnan` nor `ninf` (`0.0 / 0.0 -> NaN`, `x / 0.0 -> Inf`).
  - `fmul` guards `0.0 * Inf -> NaN`; `# @requires(eps > 0.0)` refines to `POS_NO_NAN` (not `FINITE`, because `+Inf > 0.0` is true).
  - Pointer memory facts (`ptr_env`) invalidate soundly on aliasing `store`, opaque/indirect `call`, `invoke`, `callbr`, `atomicrmw`, and `cmpxchg`, while preserving facts across `requires_disjoint`/`param_noalias`.
- **IR emission:** `src/mover/ir_lower.py` injects per-instruction `nnan`/`ninf` directly on proven FP instructions (`LoweringStats.fp_fast_math_added`), preserving existing flags (e.g., `contract`) and emitting zero `@llvm.assume` calls.

---

## 4. Milestone 3 — Contract Discovery Assistant (`mover suggest`)

Writing contracts by hand on unfamiliar kernels is tedious for both humans and coding agents. `mover suggest` (`src/mover/suggest.py`) provides a strictly read-only discovery pass:

- Reuses `verify_module(vir_module, collect_facts=True)` first so already-proven sites are skipped and summarized in `already_proven_summary`.
- Runs 5 focused detectors with cycle-safe SSA-to-Mojo-parameter backtracing:
  1. `alignment` (under-aligned `>= 8B` loads/stores -> `# @requires_aligned[16](ptr)`)
  2. `div_rem` (unrewritten `sdiv`/`srem` -> `# @requires(x >= 0)` / power-of-2 divisor)
  3. `loop_bounds` (unfolded inner-loop `CondBrTerm` inside natural loops)
  4. `aliasing` (written pointer/Span params potentially aliasing other pointer/Span params -> `# @requires_disjoint`)
  5. `float_math` (unflagged FP hot ops -> `# @requires_positive` / `# @requires_isfinite`)
- **Zero-False-Promises discipline:** Never edits source files, never proposes `axiom*` (enforced by assertion), and attaches a `trust_note` to every suggestion. Tested by 11/11 unit & real-MAX (`sm_80`) tests (`tests/test_suggest.py`) and 8/8 opaque-box E2E tests.

---

## 5. Milestone 4 — Advanced LLM GPU Kernels, `ptr addrspace(3)` Shared Memory & Batched GPU Benchmarks

### 5.1 Sound `ptr addrspace(3)` Shared-Memory Model

On NVIDIA GPUs, `stack_allocation[..., alignment=16, address_space=AddressSpace.shared]()` lowers to a module-level `internal addrspace(3) global ..., align 16` with 32-bit shared-memory pointers (`p3:32:32`), while global memory (`addrspace(1)`) and generic pointers (`ptr`) are 64-bit.

To verify shared-memory alignment and XOR bank-conflict-free swizzles soundly without ever conflating shared and global memory:
- `src/mover/vir.py` & `src/mover/llvm_parser.py` record module-level `shared_globals` and their declared `global_aligns`.
- `src/mover/prover.py` models `addrspacecast ptr addrspace(3) -> ptr` (PTX `cvta.shared.u64`) using a symbolic 4096-byte page-aligned window base (`(smem_window_base & 4095) == 0`):
  - `addrspace(3) -> generic ptr`: `values[dest] = win + src_addr` (preserving all alignments `<= 4096` and pointer offsets `delta`).
  - `generic ptr -> addrspace(3)`: `values[dest] = src_addr - win`.
  - **Strict disjointness:** `ptr addrspace(3)` parameters and shared globals are constrained strictly disjoint (`ptr_bases[a] != ptr_bases[b]`) from `ptr addrspace(1)` / global pointers, and a cross-space `addrspacecast ptr addrspace(3) <-> ptr addrspace(1)` produces fresh symbolic values/bases/offsets (never equating addresses).

### 5.2 Offline `sm_80` 3-Way PTX Summary (All 9 MAX GPU Kernels)

Measured via `uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py --ptx-only --arch sm_80` (`-O3`, `--loop-unroll auto`, 0 warnings across all 9 kernels):

| Kernel | Insns (`Off -> Assume -> Lower`) | `v4` Ops (`Off -> Assume -> Lower`) | `b8` Ops (`Off -> Assume -> Lower`) | Divs (`Off -> Assume -> Lower`) | Branches (`Off -> Assume -> Lower`) | Lower Stats (`align`/`fold`/`divrem`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `max_rms_norm_gpu_block` | `291 -> 139 -> 196` | `0 -> 4 -> 12` | `64 -> 0 -> 0` | `2 -> 2 -> 0` | `12 -> 12 -> 10` | `4 / 2 / 2` |
| `max_softmax_gpu_block` | `374 -> 196 -> 271` | `0 -> 5 -> 15` | `80 -> 0 -> 0` | `2 -> 2 -> 0` | `19 -> 19 -> 16` | `5 / 3 / 2` |
| `max_rope_gpu` | `176 -> 64 -> 40` | `0 -> 3 -> 3` | `48 -> 0 -> 0` | `2 -> 2 -> 0` | `5 -> 5 -> 1` | `3 / 1 / 2` |
| `max_gather_gpu` | `102 -> 44 -> 68` | `0 -> 2 -> 10` | `32 -> 0 -> 0` | `2 -> 0 -> 0` | `6 -> 4 -> 4` | `2 / 2 / 2` |
| `max_quant_matmul_int4_gpu` | `178 -> 121 -> 99` | `0 -> 1 -> 1` | `26 -> 10 -> 2` | `2 -> 2 -> 0` | `6 -> 4 -> 4` | `3 / 3 / 17` |
| `max_quant_matmul_int8_gpu` | `180 -> 128 -> 100` | `0 -> 1 -> 1` | `25 -> 9 -> 4` | `2 -> 2 -> 0` | `7 -> 5 -> 4` | `3 / 3 / 17` |
| `max_quant_matmul_fp8_gpu` | `253 -> 201 -> 180` | `0 -> 1 -> 1` | `25 -> 9 -> 4` | `2 -> 2 -> 0` | `7 -> 5 -> 4` | `3 / 3 / 17` |
| `max_moe_routing_gpu` | `195 -> 57 -> 100` | `0 -> 3 -> 9` | `48 -> 0 -> 0` | `2 -> 0 -> 0` | `6 -> 2 -> 3` | `3 / 2 / 3` |
| `max_flash_attention_causal_gpu` | `363 -> 291 -> 321` | `6 -> 10 -> 96` | `128 -> 64 -> 0` | `0 -> 0 -> 0` | `8 -> 8 -> 9` | `4 / 1 / 4` |

### 5.3 Live Single-Session Batched Colab GPU Benchmarks (`NVIDIA Tesla T4`, `sm_75`)

> **Hardware note:** Colab L4 allocation returned transient `HTTP 503` capacity unavailable during this run, so the single batched GPU session executed on an **NVIDIA Tesla T4 (`sm_75`, Turing)** using forward-compatible `sm_75` PTX compiled via `run_max_gpu_benchmarks.py --prepare-colab-bundle --arch sm_75`. Every kernel ran 5 warmup launches followed by 5 interleaved rounds × 20 timed CUDA-event (`cuEventElapsedTime`) launches, with `ptxas --verbose --gpu-name=sm_75` SASS register & spill reporting and full numerical parity checks. All 38 PTX modules had **0 spill bytes**.

| Kernel (Problem Size) | `ptxas` Regs (`Off / Assume / Lower / Disable`) | `Off` (μs) | `Assume` (μs) | `Lower` (μs) | `Lower Disable` (μs) | Speedup (`Lower` vs `Off` / `Assume`) | Max Abs Diff (`Lower` vs `Off` / CPU Ref) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `max_flash_attention_causal_gpu` (`16×512×64`) | `56 / 58 / 76 / 76` | 5,858.41 | 4,374.40 | **1,599.39** | 1,862.07 | **3.66x** / **2.74x** | `2.88e-5` / **`1.86e-7`** |
| `max_moe_routing_gpu` (`2048×2×4096`) | `43 / 28 / 42 / 24` | 1,361.59 | 452.09 | **451.66** | 451.89 | **3.01x** / **1.00x** | `1.16e-4` / **`0.0`** |
| `max_softmax_gpu_block` (`4096×4096`) | `46 / 32 / 60 / 32` *(u2: 54)* | 2,707.56 | 759.74 | 857.40 *(u2: 816.30)* | 854.02 | **3.16x** *(u2: **3.32x**)* / 0.89x | `8.01e-7` / — |
| `max_rms_norm_gpu_block` (`4096×4096`) | `42 / 32 / 47 / 31` *(u2: 47)* | 2,056.89 | 693.53 | 705.01 *(u2: 704.93)* | **703.90** | **2.92x** / 0.99x | `2.43e-4` / — |
| `max_gather_gpu` (`4096×4096`) | `44 / 29 / 46 / 14` | 1,170.87 | 573.24 | **571.74** | 573.27 | **2.05x** / **1.00x** | **`0.0`** / — |
| `max_quant_matmul_int4_gpu` (`256×1024×1024`) | `50 / 36 / 36 / 36` | 10,375.36 | 9,419.50 | 6,096.49 | **6,095.61** | **1.70x** / **1.55x** | **`0.0`** / `1.14e-5` |
| `max_quant_matmul_int8_gpu` (`256×1024×1024`) | `46 / 38 / 31 / 33` | 15,304.77 | 14,088.84 | **10,642.08** | 11,039.85 | **1.44x** / **1.32x** | **`0.0`** / `8.39e-5` |
| `max_quant_matmul_fp8_gpu` (`256×1024×1024`) | `46 / 42 / 39 / 41` | 15,324.26 | 14,085.00 | **10,679.84** | 11,366.08 | **1.43x** / **1.32x** | **`0.0`** / `1.07e-4` |
| `max_rope_gpu` (`4096×4096`) | `42 / 25 / 30 / 24` | 1,244.70 | 827.45 | **825.99** | 828.49 | **1.51x** / **1.00x** | `4.58e-4` / — |

### 5.4 Honest Hardware Takeaways

1. **Where `Lower` decisively beats BOTH `Off` and `Assume`:**
   - **Shared-memory vectorization (`FlashAttention`):** `MOVER_MODE=assume` left `64` byte-level `ld.shared.b8`/`st.shared.b8` operations intact (`4,374 μs`), whereas `mover lower` used our `addrspace(3)` shared-global alignment proof to upgrade every shared-memory load/store to `align 16` (`ld.shared.v4`/`st.shared.v4`), cutting runtime by **2.74x vs `Assume`** and **3.66x vs `Off`**.
   - **Inner-loop integer division elimination (`QuantMatMul` `int4`/`int8`/`fp8`):** `MOVER_MODE=assume` failed to eliminate `kk // 64` and `kk % 64` in PTX (`divs = 2`), whereas `mover lower` directly rewrote `sdiv`/`srem` to `lshr`/`and` (`divs = 0`), beating `Assume` by **1.32x–1.55x** with **`0.0`** bit-for-bit difference vs `Off`.
2. **Where `--loop-unroll` helps vs hurts:**
   - On memory-bound block reductions (`Softmax`, `RMSNorm`, `Gather`, `MoE Routing`), `--loop-unroll disable` slashes SASS registers by **34%–70%** (`60 -> 32`, `47 -> 31`, `46 -> 14`, `42 -> 24`) with equal or better latency, and `--loop-unroll 2` recovers **4.8%** on Softmax (`857.40 -> 816.30 μs`).
   - On compute-heavy inner loops (`FlashAttention`, `QuantMatMul int8`/`fp8`), disabling unrolling hurts latency by **6%–16%** because loop unrolling hides instruction latency; keeping `--loop-unroll auto` as the default and exposing `--loop-unroll {disable,<N>}` as an explicit tuning knob is the right design.
3. **Colab Session Teardown Hygiene:**
   - All 9 kernels × 4–5 variants (38 PTX modules) ran in **one** `colab run` session (`run-7fd5e4`), which auto-terminated immediately on completion.
   - Immediately verified via `colab sessions`:
     ```text
     [colab] No active sessions found on server.
     ```
   - Temporary `tmp/colab_home` and bundle directories were deleted immediately afterward.

### 5.5 Targeted Apples-to-Apples Control (`alignment=16` Already Hardcoded in `Off`)

Because MAX's production GPU dispatchers already hardcode `alignment=16` by hand (claiming `align_of[SIMD[dtype, width]]()` without a formal proof), we ran a second targeted single-session batched benchmark on **NVIDIA Tesla T4 (`sm_75`, CUDA 13.0 `ptxas`)** where every `Off` baseline already had `alignment=16` (`b8 = 0`), isolating `mover lower`'s *residual* impact beyond alignment:

| Kernel (`alignment=16` in `Off`) | `ptxas` Regs (`Off / Lower / Disable`) | `Off [align16]` (μs) | `Lower` (μs) | `Lower Disable` (μs) | Speedup (`Lower` vs `Off`) | Max Abs Diff |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| `max_quant_matmul_int4_gpu` (`256×1024×1024`) | `38 / 36 / 36` | 4,082.89 | **4,004.19** | 4,047.46 | **1.020x** (+2.0%) | `0.0` |
| `max_moe_routing_gpu` (`2048×2×4096`) | `21 / 42 / 24` | 454.94 | **452.98** | 453.51 | **1.004x** (+0.4%) | `0.0` |
| `max_rope_gpu` (`4096×4096`) | `22 / 30 / 24` | 839.31 | **836.30** | 836.68 | **1.004x** (+0.4%) | `0.0` |
| `max_gather_gpu` (`4096×4096`) | `20 / 46 / 14` | 562.40 | **561.00** | 561.56 | **1.002x** (+0.2%) | `0.0` |
| `max_rms_norm_gpu_block` (`4096×4096`) | `34 / 47 / 31` | **682.92** | 698.34 | 695.96 | **0.978x** (-2.2%) | `0.0` |
| `max_softmax_gpu_block` (`4096×4096`) | `35 / 60 / 32` | **749.47** | 845.65 | 844.11 | **0.886x** (-11.4%) | `0.0` |
| `max_flash_attention_causal_gpu` (`16×512×64`) | **`166` / `76` / `76`** | **567.28** | 1,673.19 | 1,760.77 | **0.339x** (-66%) | `6.0e-8` |

**Critical findings from the `alignment=16` control:**
1. **Alignment dominates the headline `Off -> Lower` numbers:** Once `alignment=16` is already hardcoded in `Off`, the residual speedup from div/rem + bounds folding on these 7 kernels is **`+0.2%` to `+2.0%`** (`quant_int4`, `moe`, `rope`, `gather`), while `--loop-unroll disable` still cuts `gather` registers below `Off` (`20 -> 14`). The primary alignment win against hand-tuned serving code is **provable soundness from clean `alignment=1` generic code**, not outperforming hand-hardcoded `alignment=16`.
2. **Testing the LLVM 20 vs. LLVM 22 hypothesis (and discovering the real root cause):**
   - We initially suspected the `flash_attn` (`0.339x`) and `softmax` (`0.886x`) regressions were caused by running Ubuntu **LLVM 20** (`opt-20`/`llc-20`) against Mojo 1.3.0's bundled **LLVM 22**.
   - We upgraded `mover lower` to **LLVM 22 (`opt-22`/`llc-22`, Ubuntu LLVM 22.1.8)**, dropped the LLVM 22→20 IR downgrade shim completely (retaining only a small `normalize_llvm_ir_for_opt22` helper for Modular's `f0x<8-hex>` / `+qnan` float literal extensions), and re-ran the same `alignment=16` control on Tesla T4 (`sm_75`, single session `run-4ef32f`, auto-terminated and verified):
     - `max_moe_routing_gpu`: `Off=457.26 μs`, `Lower=454.70 μs` (**1.006x**, `0.0` diff, regs `21 / 42 / 24`)
     - `max_gather_gpu`: `Off=583.35 μs`, `Lower=582.66 μs` (**1.001x**, `Disable=581.77 μs` **1.003x**, `0.0` diff, regs `20 / 46 / 14`)
     - `max_rope_gpu`: `Off=838.66 μs`, `Lower=837.12 μs` (**1.002x**, `0.0` diff, regs `22 / 30 / 24`)
     - `max_rms_norm_gpu_block`: `Off=680.96 μs`, `Lower=695.24 μs` (**0.979x**, `0.0` diff, regs `34 / 49 / 28`)
     - `max_softmax_gpu_block`: `Off=752.57 μs`, `Lower=843.98 μs` (**0.892x**, `0.0` diff, regs `35 / 62 / 32`)
     - `max_flash_attention_causal_gpu`: `Off=522.69 μs` (**166** regs), `Lower=1,526.82 μs` (**76** regs, **0.342x**, `0.0` diff)
   - **Real root cause (PTX inspection):** Matching LLVM 22 eliminated the downgrade shim cleanly, but produced nearly identical GPU timings (`flash_attn`: `1,527 μs` vs `1,673 μs`, still `76` regs vs `Off`'s `166` regs). Direct PTX comparison showed why: `mojo build -O3` (`Off`) runs **Modular's in-tree MLIR/KGEN GPU pass pipeline**, emitting a compact **205-line** PTX kernel with only **6** 32-bit local-memory accesses (`st.local.v4.b32 [%r77]`), which `ptxas` promotes cleanly into **166 hardware registers**. By contrast, Phase 2A `mover lower` starts from unoptimized `mojo build --emit llvm -g1` and runs standalone upstream `opt-22 -O3` + `llc-22 -O3` (bypassing Modular's GPU-specific MLIR/LLVM passes), which unrolls the `[64 x float]` accumulator loops into **897 lines** with **53** 64-bit `[%rd]` `.local` accesses that `ptxas` cannot promote into registers.
   - **Architectural takeaway:** Upgrading to LLVM 22 simplified `src/mover/ir_lower.py` substantially (removing all LLVM 22→20 syntax translation and native `@llvm.nvvm.barrier.cta.sync` workarounds). Follow-up PTX experiments further revealed two concrete levers:
     1. **32-bit NVPTX local/shared pointers (`-nvptx-short-ptr`):** Mojo's NVPTX `target datalayout` declares `p3:32:32-p4:32:32-p5:32:32`, and passing `-nvptx-short-ptr` to `llc-22` (now enabled automatically in `compile_llvm_ir_to_asm` whenever `p3:32:32`/`p5:32:32` is present) converts all 53 `.local [%rd]` ops on `flash_attn` (and all `.shared [%rd]` ops on `rmsnorm`/`softmax`/`flash_attn`) into 32-bit `[%r]` addressing matching `mojo build -O3`.
     2. **GPU `opt-22 -O2` vs `-O3` (live Tesla T4 `sm_75` verification, session `run-8e9b65`, auto-terminated & verified):** Even though `opt-22 -O2` + `-nvptx-short-ptr` matched `Off`'s PTX op count (`flash_attn`: `316 -> 175` ops, `.local` `53 -> 7`; `softmax`: `286 -> 220` ops, `ld.global` `7 -> 3`), live T4 hardware timing confirmed that **`-O2` did NOT close the runtime gap** and was slightly slower than `-O3 + -nvptx-short-ptr`:
        - `rmsnorm`: `Off=681.66 μs`, `O3+short=695.04 μs` (`0.981x`, `49` regs), `O2+short=697.05 μs` (`0.978x`, `28` regs), `diff=0.0`
        - `softmax`: `Off=756.12 μs`, `O3+short=854.32 μs` (`0.885x`, `62` regs), `O2+short=858.52 μs` (`0.881x`, `46` regs), `diff=0.0`
        - `rope`: `Off=838.34 μs`, `O3+short=836.74 μs` (`1.002x`), `O2+short=837.06 μs` (`1.002x`), `diff=0.0`
        - `gather`: `Off=580.61 μs`, `O3+short=579.61 μs` (`1.002x`), `O2+short=579.27 μs` (`1.002x`), `diff=0.0`
        - `moe`: `Off=454.76 μs`, `O3+short=452.92 μs` (`1.004x`), `O2+short=453.53 μs` (`1.003x`), `diff=0.0`
        - `flash_attn`: `Off=602.62 μs` (`166` regs), `O3+short=1,795.71 μs` (`0.336x`, `80` regs), `O2+short=1,821.84 μs` (`0.331x`, `76` regs), `diff=0.0`
        - **Takeaway:** Keep `-O3` as default (with `-nvptx-short-ptr` enabled, which slightly beats 64-bit pointers across the board with 0 regressions). Closing the `flash_attn`/`softmax` gap requires either **verified Mojo-level intrinsics** (compiled by stock `mojo build -O3`) or **Phase 2B** (in-tree Modular MLIR/LLVM pass).
     3. **`inbounds` / `nsw` / `nuw` upper-bound check (negative result):** Optimistically tagging all GEPs `inbounds` and all `add`/`mul` `nsw nuw` produced **0** PTX instruction change on 5/7 GPU kernels (`rmsnorm`, `softmax`, `rope`, `gather`, `moe`), `-1%` on `flash_attn`, `-7.7%` on `quant_int4`, and `0` change in CPU AVX-512 `%zmm`/`%ymm` counts — intentionally skipped to avoid prover/lowering bloat.

### 5.6 Verified Mojo-Level Intrinsics (`verified_load`, `verified_store`, `verified_div_pow2`, `verified_mod_pow2`)

To combine **Z3-proven soundness** with **100% of Modular's native `mojo build -O3` MLIR/KGEN GPU compiler pipeline** (zero standalone `opt-22` `-g1` regression on `flash_attn` or `softmax`, and zero upstream MAX changes), we added 4 `@always_inline` verified intrinsics in `mojo/mover/contracts.mojo` (re-exported from `mover`), plus a fix in `src/mover/pipeline.py` (`_merge_sidecar_vir`) so GPU sidecar `.nvptx.ll` merges preserve `global_aligns` and `shared_globals`:
- **`verified_load[width, align](ptr, offset)` / `verified_store[width, align](ptr, offset, val)`:** Support both generic (`AddressSpace.generic`) and shared/local (`AddressSpace.shared` / `AddressSpace.local`) pointers via address-space-suffixed `__mover_prove_aligned_as*` markers. In `off` mode they execute safe `alignment=1` ops; in `verify` mode they emit Z3 `prove_aligned[align]` obligations; in `assume` mode (`mover build`) they lower directly to native Mojo `unsafe_load`/`unsafe_store[alignment=align]`.
- **`verified_div_pow2[divisor](x)` / `verified_mod_pow2[divisor](x)`:** In `off` mode they execute exact floor `//` / `%`; in `verify` mode they emit `prove(x >= 0)` for Z3; in `assume` mode they lower directly to native `x >> log2(divisor)` / `x & (divisor - 1)`.
- **End-to-end validation (`sm_75` native `mojo build -O3`):**
  - **Causal FlashAttention (`max_flash_attention_causal_gpu`):** All **14/14 obligations PROVEN** (`ok=True`, covering all 8 global + `ptr addrspace(3)` XOR-swizzled shared-memory sites), dropping native `mojo build -O3` PTX from **`411` lines (`b8=128`, `v4=0`) -> `207` lines (`b8=0`, `v4=8`, `loc_r=6`, `loc_rd=0`)** — matching hand-tuned `alignment=16` `mojo build -O3` (`205` lines, `166` hardware regs, `~522–602 μs`) with zero standalone `opt-22` regression!
  - **Quantized MatMul (`int4`/`int8`/`fp8`):** All **17/17 obligations PROVEN** (`ok=True`), dropping `int4` native PTX from `211` lines (`b8=26`) -> `145` lines (`b8=10`, `v4=1`, all inner-loop divisions/modulos eliminated).
