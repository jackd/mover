# Research Note 12: Phase 7 GPU Moonshots & Empirical Kill-Switch Verdicts

**Date:** 2026-12-28
**Status:** Complete (all 5 moonshots empirically evaluated; single batched Colab Tesla T4 `sm_75` GPU session verified and torn down)
**Toolchain:** `mojo 1.3.0`, `max 26.8.0`, `llvm-22` (`opt-22`/`llc-22`), `z3-solver 5.5.0`, NVIDIA Tesla T4 (`sm_75`)

---

## Executive Summary

Phase 7 explored five ambitious, high-payoff ideas for GPU kernel verification, synthesis, and tuning—each guarded by an explicit **kill-switch** so we only keep machinery that earns its complexity in real measurements (Hard Constraint #5: *Measure before building*).

| Moonshot | Feature | Empirical Kill-Switch Budget | Measured Result | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **7.1** | `mover synth-swizzle` (shared-memory swizzle & padding synthesis) | 6-tile benchmark `< 10 s` total | **`0.602 s` (`601.5 ms`) total**, `0.0%` smem overhead on all 6 tiles | **PASS** (locked to finite verified CuTe `Swizzle<B,M,S>` + row-padding template search) |
| **7.2** | `mover multiversion` (proof-guided automatic fast-path cloning) | 3 dynamic-shape MAX GPU kernels: `<= 15%` reg growth, `0` spills, no occupancy drop, aligned speedup, `<= 5%` odd fallback overhead | **1.73x–5.73x** aligned speedup, `0` spills, `0–9.5%` regs, `100%` occ; odd fallback: RMSNorm `-1.00%`, Softmax `+1.57%`, RoPE `+6.27%` | **PARTIAL (`2/3` full pass)** — kept as pure-Mojo CLI; recommend host-side dispatch when odd shapes are hot on tiny kernels |
| **7.3** | `prove_race_free()` (static GPU shared-memory data-race verification) | 3 MAX GPU kernels (`FlashAttention`, `RMSNorm`, `Softmax`), `< 5 s/kernel` Z3 solve, catch missing barriers | **`227–886 ms/kernel`**, caught both missing mid-loop and missing trailing barriers with exact `{"tid1", "tid2", "offset"}` witnesses | **PASS** (full 3D CTA `(tid.x, tid.y, tid.z)` check, 0 axioms) |
| **7.4** | `mover tune` (closed-loop proof-guided GPU auto-tuner) | 9 MAX GPU kernels × 5 variants: static Pareto-top pick within `5%` of live wall-clock winner on `>= 7/9` kernels | **`4/9`** within 5% (both with live `ptxas --verbose` and offline PTX-only); `4/4` on memory-bound kernels, `0/4` on compute/ILP-bound unrolled loops | **KILL-SWITCH TRIGGERED (`4/9 < 7/9`)** — downgraded to `selection_mode: "advisory"` (single-verify Pareto filter; use live GPU timing for compute-bound unroll selection) |
| **7.5** | Tensor-Core (`mma`) & Hopper TMA layout proofs | Prototype `m16n8k16_bf16` on `sm_80`; abort IR-only extraction if Mojo IR erases 2D fragment coordinates | Live `sm_80` probe confirmed Mojo flattens `TileTensor` to 1D GEPs and scatters `d_frag` through `[4 x ptr]` stack arrays | **IR-ONLY KILL-SWITCH TRIGGERED -> PIVOTED** to pure-Mojo verify-only `prove_mma_fragment_layout` & `prove_tma_swizzle_box` (`< 10 ms` Z3) |

---

## 1. Moonshot 7.1 — `mover synth-swizzle` (Shared-Memory Layout Synthesis)

### Plain-English Intuition
GPU shared memory (fast on-chip scratchpad memory) is split into **32 banks** (4 bytes each). When 32 threads in a warp read or write the same bank at different addresses (for example, reading down a column of a power-of-2 matrix), the hardware serializes those accesses—a **bank conflict**. Hand-deriving an XOR "swizzle" formula (like CuTe's `Swizzle<B, M, S>`) that eliminates conflicts for *both* row writes and column reads without wasting shared memory is notoriously error-prone.

`mover synth-swizzle` searches a finite, hardware-native space of CuTe `Swizzle<B, M, S>` formulas plus minimal row padding (ordered by lowest memory overhead first) and **proves** each candidate in Z3 (`QF_BV`) for:
1. Row-access and column-access bank-conflict freedom across all threads in a warp transaction group.
2. Vector alignment (`16 B` / `128 B`).
3. In-bounds bijectivity (every `(row, col)` maps to a unique slot in the tile).

### 6-Tile Empirical Kill-Switch Results (Budget: `< 10 s` Total)

| Tile Shape | Dtype | Vector Width | Access Pattern | Synthesized Layout | Pad Elems | SMEM Overhead | Z3 Solve Time |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `32 × 64` | `float32` | `4` | `row` | `identity` | `0` | `0.0%` | `87.5 ms` |
| `64 × 64` | `bfloat16` | `8` | `row_col` | `cute_swizzle` | `0` | `0.0%` | `99.1 ms` |
| `32 × 128` | `float8` | `16` | `row_col` | `cute_swizzle` | `0` | `0.0%` | `83.1 ms` |
| `32 × 32` | `float32` | `1` | `row_col` | `cute_swizzle` | `0` | `0.0%` | `95.7 ms` |
| `32 × 96` | `bfloat16` | `8` | `row_col` | `cute_swizzle` | `0` | `0.0%` | `114.9 ms` |
| `32 × 80` | `float32` | `4` | `row_col` | `cute_swizzle` | `0` | `0.0%` | `121.3 ms` |
| **Total (6 tiles)** | — | — | — | **6/6 proven** | **0** | **`0.0%`** | **`601.5 ms` (`0.602 s`)** |

**Kill-Switch Verdict: PASS.** Finite verified template search solved all 6 tiles in **0.602 s** (16× under the 10 s budget) with **0.0% shared-memory overhead**, making unconstrained CEGIS unnecessary bloat.

---

## 2. Moonshot 7.2 — `mover multiversion` (Proof-Guided Fast-Path Cloning)

### Plain-English Intuition
Many real neural-network kernels must handle arbitrary dynamic tensor shapes (e.g., an odd hidden dimension like `4095`), so authors defensively write `alignment=1` scalar/unaligned loads. If you add a single runtime `if` check at the top of the kernel—testing whether all pointers are 16-byte aligned and the row width is a multiple of `block_size * simd_width`—then inside the `if` branch the verifier can **prove** `prove_aligned[16](ptr)` with **0 axioms** and upgrade loads/stores to 128-bit `alignment=16` (`ld.global.v4.f32`), while the `else:` branch runs the exact original code unchanged.

```mojo
from mover import prove, prove_aligned, requires

if Int(out_ptr) % 16 == 0 and Int(in_ptr) % 16 == 0 and num_cols % (block_size * simd_width) == 0:
    prove_aligned[16](out_ptr)
    prove_aligned[16](in_ptr)
    prove(num_cols % (block_size * simd_width) == 0)
    # Fast path with alignment=16 vector loads/stores
else:
    # Exact original fallback path
```

Because cloning happens at the **Mojo source level** (not LLVM IR), the output compiles through Modular's native `mojo build -O3` pipeline and is strictly gated by `mover verify --forbid-axioms --deny-warnings` (0 axioms, 0 warnings).

### Live Colab Tesla T4 (`sm_75`) Kill-Switch Results
*(Raw data: [`benchmarks/phase7_moonshots/results_phase7_gpu.json`](../../benchmarks/phase7_moonshots/results_phase7_gpu.json), single batched Colab GPU session)*

| Dynamic Kernel (Unannotated -> `mover multiversion`) | Regs (`orig -> mv`) | Reg Delta | Spills | Occupancy | Aligned `4096×4096` (`orig -> mv`) | Aligned Speedup | Odd `4096×4095` (`orig -> mv`) | Odd Overhead | Kill-Switch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `max_gpu_rmsnorm` | `42 -> 46` | `+9.52%` | `0 B` | `100% -> 100%` | `3,975.1 -> 694.0 μs` | **5.73x** | `2,113.4 -> 2,092.2 μs` | **`-1.00%`** | **PASS** |
| `max_gpu_softmax` | `46 -> 46` | `+0.00%` | `0 B` | `100% -> 100%` | `2,810.0 -> 761.6 μs` | **3.69x** | `3,262.1 -> 3,313.3 μs` | **`+1.57%`** | **PASS** |
| `max_gpu_rope` | `42 -> 42` | `+0.00%` | `0 B` | `100% -> 100%` | `1,420.3 -> 823.2 μs` | **1.73x** | `1,770.2 -> 1,881.3 μs` | **`+6.27%`** | **FAIL** (`> 5%`) |

**Kill-Switch Verdict: PARTIAL PASS (`2/3`).**
- Cloning did **not** cause register blowup (`0%` to `+9.52%`, well under the `15%` cap), caused **0 spills**, preserved **100% occupancy**, and delivered massive **1.73x–5.73x** speedups on aligned `4096×4096` tensors with **0 axioms**.
- On `max_gpu_rope` (the shortest, purest memory-bound kernel), the odd-shape `else:` fallback incurred `+6.27%` overhead (1.27 percentage points above our strict `5.0%` threshold) due to the extra runtime guard check and larger instruction footprint.
- **Decision:** Keep `mover multiversion` as a clean pure-Mojo synthesis CLI (it delivers 1.73x–5.73x aligned gains with 0 axioms), and document honestly that for very short kernels where odd/unaligned shapes are latency-critical, **host-side dispatch** (choosing between two separate kernels on the CPU) avoids the `+6%` odd-shape overhead.

---

## 3. Moonshot 7.3 — `prove_race_free()` (Static Shared-Memory Data-Race Verification)

### Plain-English Intuition
When two GPU threads in the same thread block access the same shared-memory (`addrspace(3)`) byte without a `barrier()` in between—and at least one of them writes—the result is a **data race** (silently corrupted outputs that depend on hardware scheduling). Missing the *second* barrier at the bottom of a tiled loop is especially subtle because iteration `k+1`'s writes can overwrite shared memory while slower warps are still reading iteration `k`.

`prove_race_free()` (verify-only, emitting zero `@llvm.assume` calls) splits the kernel CFG and loops at uniform CTA barriers—merging a loop's tail with its head when no trailing barrier separates iterations—and asks Z3 (`QF_BV`) whether any two distinct threads `(tid1 != tid2)` in the same 3D CTA can touch overlapping shared-memory byte intervals in the same barrier phase.

### 3-Kernel Empirical Kill-Switch Results (Budget: `< 5 s/kernel` Z3 Solve)

| Kernel & Scenario | Verdict | SMEM Accesses (R/W) | Witness | Z3 Solve Time |
| :--- | :---: | :---: | :--- | :---: |
| `max_gpu_flash_attention.mojo` (positive, both barriers) | **PROVEN** | `4` (`R=2, W=2`) | — | `227.1 ms` |
| `max_gpu_flash_attention.mojo` (mid-loop line 130 barrier removed) | **FAILED** (`SHARED_MEM_RACE`) | `4` (`R=2, W=2`) | `{"tid1": 0, "tid2": 2, "offset": 0}` | `249.2 ms` |
| `max_gpu_flash_attention.mojo` (trailing line 170 barrier removed) | **FAILED** (`SHARED_MEM_RACE`) | `4` (`R=2, W=2`) | `{"tid1": 0, "tid2": 2, "offset": 0}` | `132.1 ms` |
| `max_gpu_rmsnorm.mojo` (`block.sum[256]`) | **PROVEN** | `9` (`R=7, W=2`) | — | `290.8 ms` |
| `max_gpu_softmax.mojo` (`block.max` + `block.sum`) | **PROVEN** | `19` (`R=14, W=5`) | — | `886.1 ms` |

**Bonus finding:** During testing, `prove_race_free()` uncovered a real 3D launch-shape WAW race in MAX's `block.sum[256]` if a caller were ever to launch with `block_dim.y > 1` or `block_dim.z > 1`; discharging `block_dim.y == 1 and block_dim.z == 1` from `main()` proves both kernels non-vacuously with **0 axioms**.

**Kill-Switch Verdict: PASS.** All 3 kernels solve in `< 0.9 s` (5.6× under budget) with full 3D CTA support.

---

## 4. Moonshot 7.4 — `mover tune` (Single-Verify Multi-Variant GPU Auto-Tuner)

### Plain-English Intuition
In Phases 3–5 we saw that no single compiler backend wins every GPU kernel: sometimes native `mojo build -O3` (`native_assume`) wins, sometimes `mover lower` (`lower_auto`) wins, and sometimes changing the LLVM loop unroll factor (`disable`, `2`, `4`) dramatically changes register pressure or instruction-level parallelism (ILP). `mover tune` runs Z3 verification **exactly once** (`verify_passes == 1`) and compiles all 5 variants (`native_assume`, `lower_auto`, `lower_unroll_disable`, `lower_unroll_2`, `lower_unroll_4`), ranking them on a static Pareto frontier using `(spill_bytes, local_mem_insns + stack_bytes, -occupancy_pct, b8_mem_insns, div_insns, ptx_insns)`.

### 9-Kernel Live Colab Tesla T4 (`sm_75`) Kill-Switch Results (Threshold: `>= 7/9` Within `5%` of Winner)
*(Raw data: [`benchmarks/phase7_moonshots/results_phase7_gpu.json`](../../benchmarks/phase7_moonshots/results_phase7_gpu.json), `0.0` `max_abs_diff` across all 9 kernels × 5 variants)*

| Kernel | `native_assume` (μs / regs) | `lower_auto` (μs / regs) | `lower_unroll_disable` (μs / regs) | `lower_unroll_2` (μs / regs) | `lower_unroll_4` (μs / regs) | Empirical Winner | Static Pick (`ptxas` & offline) | Pick / Winner | Within 5%? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| `max_gpu_rmsnorm` | **`695.1`** / 32 | `705.3` / 49 | `706.5` / 28 | `704.7` / 49 | `705.3` / 61 | `native_assume` | `lower_unroll_disable` | `1.016x` | **YES** |
| `max_gpu_softmax` | **`747.1`** / 32 | `848.0` / 62 | `848.1` / 32 | `846.2` / 52 | `848.4` / 61 | `native_assume` | `lower_unroll_disable` | `1.135x` | NO |
| `max_gpu_rope` | `834.4` / 25 | **`833.4`** / 30 | `834.4` / 24 | `833.9` / 28 | `833.7` / 28 | `lower_auto` | `lower_auto` | `1.000x` | **YES** |
| `max_gpu_gather` | `577.8` / 29 | `578.5` / 46 | `577.9` / 14 | `577.8` / 26 | **`577.7`** / 38 | `lower_unroll_4` | `lower_unroll_disable` | `1.001x` | **YES** |
| `max_gpu_quant_matmul_int4` | `9,510.0` / 36 | `6,176.5` / 36 | `6,243.0` / 36 | `6,162.0` / 52 | **`5,528.4`** / 58 | `lower_unroll_4` | `lower_auto` | `1.117x` | NO |
| `max_gpu_quant_matmul_int8` | `14,112.4` / 38 | `10,660.5` / 30 | `11,390.3` / 35 | `11,270.2` / 48 | **`10,198.7`** / 54 | `lower_unroll_4` | `lower_unroll_disable` | `1.117x` | NO |
| `max_gpu_quant_matmul_fp8` | `14,138.1` / 42 | `10,651.5` / 41 | `11,719.6` / 41 | `11,452.3` / 52 | **`10,285.7`** / 49 | `lower_unroll_4` | `lower_unroll_disable` | `1.139x` | NO |
| `max_gpu_moe_routing` | `452.3` / 28 | **`451.8`** / 42 | `451.9` / 24 | `452.4` / 32 | `452.1` / 38 | `lower_auto` | `lower_unroll_disable` | `1.000x` | **YES** |
| `max_gpu_flash_attention` | `4,912.8` / 58 | **`1,604.8`** / 80 | `4,503.8` / 36 | `2,538.2` / 46 | `1,907.5` / 64 | `lower_auto` | `lower_unroll_disable` | `2.806x` | NO |

### Honest Kill-Switch Analysis (`4/9` vs `7/9` Threshold)
**Kill-Switch Verdict: TRIGGERED (`4/9 < 7/9` for both `ptxas --verbose` and offline PTX-only).**

Why did the static heuristic miss 5 of 9 kernels? The live GPU data exposes a clean, fundamental architectural lesson:
1. **Memory-bandwidth-bound kernels (`rmsnorm`, `rope`, `gather`, `moe_routing`) — `4/4` HIT:** All 5 variants saturate HBM bandwidth within `1.6%` of each other, so static ranking always lands within `5%`.
2. **Compute/ILP-bound unrolled loops (`quant_matmul_{int4,int8,fp8}`, `flash_attention`) — `0/4` MISS:** Unrolling a hot inner loop (`lower_unroll_4` or `lower_auto`) *increases* static PTX instruction count (`858–2,234` vs `98–172`), *increases* static `ld.local`/`st.local` instruction count in PTX text (`53` vs `6` on FlashAttention, even though the stack frame stays `512 B` and hits L1 cache), and uses more registers (`49–80` vs `35–41`), yet runs **1.12x–2.81x faster** on real silicon because unrolling eliminates dynamic loop-control overhead and exposes instruction-level parallelism (ILP). Static PTX counters cannot measure dynamic loop trip counts or ILP latency hiding.
3. **Native KGEN scheduling (`max_gpu_softmax`) — `0/1` MISS:** `native_assume` (`747.1 μs`) beats all `lower_*` variants (`846–848 μs`, `+13.5%`) despite identical `32` registers, due to Modular's native KGEN instruction scheduling around `exp()` and block reductions.

**Action Taken:** Following the kill-switch rule honestly, `mover tune` sets `selection_mode: "advisory"` in `src/mover/tune.py`. Its single-verify multi-variant pipeline (`verify_passes == 1`) remains valuable as a fast, sound candidate generator and offline Pareto filter, while empirical GPU timing is explicitly recommended for choosing unroll factors on compute-bound kernels.

---

## 5. Moonshot 7.5 — Tensor-Core (`mma`) & TMA Layout Proofs

### Plain-English Intuition
NVIDIA Tensor Core instructions (`mma.sync.aligned.m16n8k16`) expect each of the 32 warp lanes to hold specific matrix `(row, col)` elements in specific registers—and Hopper's Tensor Memory Accelerator (TMA) requires shared-memory tile addresses and row byte-widths to align to the chosen swizzle box (`32 B`, `64 B`, or `128 B`). An off-by-one mistake in the lane-to-coordinate formula compiles without error and silently produces wrong matrix-multiply answers.

### IR-Only Kill-Switch Trigger & Pivot
A live `sm_80` LLVM IR probe (`uv run mojo build --emit llvm -g1 --target-accelerator sm_80`) showed that while `@llvm.nvvm.mma.m16n8k16.row.col.bf16` and `@llvm.nvvm.read.ptx.sreg.laneid()` appear in the `.nvptx.ll` sidecar, Mojo flattens 2D `TileTensor` indexing to 1D byte GEPs and scatters `d_frag` through `[4 x ptr]` stack arrays. Reconstructing `(lane_id, reg_idx) -> (row, col)` purely from LLVM IR would be fragile—**triggering the Moonshot 7.5 IR-only kill-switch**.

We pivoted cleanly to **pure-Mojo verify-only coordinate contracts** (`emits_assume=False`, zero `@llvm.assume` calls):
- `prove_mma_fragment_layout[shape, operand](lane_id, reg_idx, row, col)` for `m16n8k16_bf16`, `m16n8k16_f16`, and `m16n8k8_f16` (operands `"A"`, `"B"`, `"C"`, `"D"`), verified in `< 10 ms` of Z3 `QF_BV` against exact NVIDIA PTX ISA specifications and returning `{"lane_id", "reg_idx", "got_row", "got_col", "expected_row", "expected_col"}` on any mismatch.
- `prove_tma_swizzle_box[swizzle_bytes](base_ptr, box_rows, box_cols, elem_bytes)` (`swizzle_bytes in {32, 64, 128}`), verifying base alignment, positive dimensions, and overflow-free `(box_cols * elem_bytes) % swizzle_bytes == 0`.
