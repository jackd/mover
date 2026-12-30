# Research Note 13 — Phase 8: High-Leverage Follow-Ups & Modern NVIDIA GPU Validation

- **Date:** 2026-12-29
- **Status:** Complete (all 4 Phase 8 workstreams empirically validated; single batched Colab `Tesla T4` (`sm_75`) GPU session verified and torn down after `L4`/`A100`/`H100` returned HTTP 503)
- **Toolchain:** `Mojo 1.3.0`, `max 26.8.0`, `llvm-22` (`opt-22` / `llc-22`), `z3-solver 5.5.0`, `ptxas` `Cuda compilation tools, release 13.0, V13.0.88`
- **Live GPU Hardware:** NVIDIA **Tesla T4** (`sm_75`, driver `580.82.07`, `15360 MiB`, single batched Google Colab session, immediately torn down and verified with `No active sessions found on server`) — *newer `L4` (`sm_89`), `A100` (`sm_80`), and `H100` (`sm_90a`) runtimes were probed first and rejected by Google Colab with HTTP 503 (verbatim error log in §2)*
- **Raw Auditable GPU Data:** [`benchmarks/phase8_gpu_validation/results_phase8_gpu.json`](../../benchmarks/phase8_gpu_validation/results_phase8_gpu.json)
- **Prior Baselines:** [Research Note 11 (`sm_75` Phase 6C)](11-phase6-verbatim-max-audit.md), [Research Note 12 (`sm_75` Phase 7)](12-phase7-moonshots-and-killswitches.md)

---

## 1. Plain-English Executive Summary

Phase 7 proved that `mover` can synthesize conflict-free shared-memory swizzles, clone fast paths for dynamic tensor shapes, and verify shared-memory race freedom—but its empirical kill-switches also exposed **two real limitations** and **one workflow gap**:

1. **In-kernel multi-versioning penalized short odd-shape kernels:** Putting an `if (aligned) ... else ...` check *inside* a GPU kernel (`mover multiversion --dispatch=device`) added **`+6.27%`** overhead on odd `4096×4095` shapes for `max_gpu_rope` (exceeding our `5%` cap). **Phase 8.1** adds **`mover multiversion --dispatch=host`**, which splits the kernel into two completely separate GPU kernels—`<kernel>_aligned` (vectorized 16-byte loads/stores) and `<kernel>_fallback` (unmodified original body)—and moves the `if` check onto the CPU right before `DeviceContext.enqueue_function`.
2. **Static PTX heuristics missed compute-bound unrolling winners:** Phase 7.4's `mover tune` static Pareto heuristic only picked within `5%` of the true GPU winner on **`4/9`** MAX kernels (triggering its `< 7/9` kill-switch). **Phase 8.2** adds **`mover tune --bench`** (`--bench-results`, `--bench-cmd`, `--emit-variants-dir`, `--max-abs-diff-tol`) so `mover` verifies once in Z3 (`verify_passes == 1`), compiles all 5 safe variants, gates numerical parity fail-closed, and ranks by **real GPU wall-clock latency** (`selection_mode: "empirical"`).
3. **Phase 6A's PTX opportunity scanner lived in a standalone script:** **Phase 8.3** folds that scanner directly into **`mover audit --ptx --include-imports`** (with a `500 KB` sidecar IR cap so oversized imported kernels never hang Z3), allowing one command to audit any Mojo repository for missed vectorization, signed 64-bit divisions, NaN guards, and local-memory spills.
4. **End-to-end validation & swizzled ping-pong shared memory:** **Phase 8.4** bundles all four GPU suites (Phase 6C `bf16`/`fp8`, Phase 8.1 host-dispatch, Phase 8.2 empirical `mover tune`, and a new 2-stage ping-pong + XOR-swizzled shared-memory microbenchmark) into a single batched Colab GPU session.

### Phase 8 Scorecard

| Workstream | Feature | Exit Criterion | Measured Result | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **8.1** | `mover multiversion --dispatch=host` | Eliminate Phase 7.2's `+6.27%` RoPE odd-shape penalty; `0` spills; aligned speedup | RoPE odd overhead **`+6.55% -> +0.04%`**; Softmax **`+0.99% -> -0.01%`**; RMSNorm **`-0.84%`**; aligned speedups **`1.56×–3.60×`**; `0 B` spills; aligned regs cut **`-23.8%` to `-40.5%`** *(see §4.3 for strict parity-gate caveats)* | **PASS (latency & regs)** *(harness odd-tail race noted in §4.3)* |
| **8.2** | `mover tune --bench` (`--bench-results`) | Real empirical ranking on all `9` MAX GPU kernels (`selection_mode == "empirical"`, `0.0` diff, `>= 7/9` within `2%` of optimal) | **`9/9`** exact optimal (`1.0000×` ratio on all `9/9`, `0.0` `max_abs_diff`, `verify_passes == 1`) vs **`4/9`** static advisory (`ptxas` and offline) | **PASS (`9/9`)** |
| **8.3** | `mover audit --ptx --include-imports` | Reproduce Phase 6A's 5-harness opportunity matrix (`107` kernels) with zero ad-hoc scripts | **`107/107` kernels**, **`100,175` PTX insns**, **`257` div/rem (`70` `s64`)**, **`1,101` `b8`**, **`812` `v4`**, **`498` NaN guards**, **`6,200` smem ops**, **`710` barriers** — exact bit-for-bit match across all 5 families | **PASS (exact parity)** |
| **8.4** | Modern GPU (`sm_80+`) & Swizzle/Ping-Pong Validation | Try `L4`/`A100`/`H100` first (honest fallback if blocked); validate Part A (`bf16`/`fp8`) + Part D (ping-pong + swizzle) | `L4`/`A100`/`H100` all returned Colab HTTP 503; ran single batched **`Tesla T4` (`sm_75`)** session: Part A **`1.22×–5.59×`** (`0.0` diff), Part D FlashAttention **`3.45×`**, Part D Ping-Pong Swizzle **`8.93×`** (`0.0` diff vs both `off` and NumPy) | **PASS on `sm_75` fallback** *(`sm_80+` blocked by Colab HTTP 503)* |
| **8.5** | Upstream `modular/modular` PR Submissions | External / deferred | Tracked separately in [`docs/UPSTREAM_MAX_PRS.md`](../UPSTREAM_MAX_PRS.md); no upstream repo modifications in Phase 8 | **DEFERRED (out of scope)** |

---

## 2. Hardware Setup & Colab Session Provenance

### 2.1 Modern GPU Probes (`L4`, `A100`, `H100`) and Honest Fallback to `T4` (`sm_75`)

Before falling back to `sm_75`, we compiled the full Phase 8 bundle targeting `sm_80` (forward-compatible across Ampere `A100`, Ada `L4`, and Hopper `H100`) and probed all three modern Google Colab GPU tiers in order. Every request was rejected by the Google Colab backend with HTTP 503 (recorded verbatim in `results_phase8_gpu.json["colab_attempt_log"]`):

| Timestamp (UTC) | Requested GPU | Compiled PTX Arch | Exit Code | Verbatim Backend Error |
| :--- | :---: | :---: | :---: | :--- |
| `2026-12-29T22:26:57Z` | `L4` (`sm_89`) | `sm_80` | `1` | `[colab] Backend returned HTTP 503 while allocating L4. If this is a newly entitled or first-time Colab account, open https://colab.research.google.com/ once in a browser to accept the Colab Terms of Service. Otherwise, capacity for this runtime may be temporarily unavailable; wait and retry, try another accelerator, or check 'colab sessions'.` |
| `2026-12-29T22:30:17Z` | `A100` (`sm_80`) | `sm_80` | `1` | `[colab] Backend returned HTTP 503 while allocating A100. ...` |
| `2026-12-29T22:33:33Z` | `H100` (`sm_90a`) | `sm_80` | `1` | `[colab] Backend returned HTTP 503 while allocating H100. ...` *(returned HTTP 503 after ~194 s wait)* |

Following the honest-fallback protocol, we re-compiled the standalone driver for `sm_75` (`--prepare tmp/phase8_driver_sm75.py --arch sm_75`) and executed all four parts (Parts A–D: `15 + 12 + 45 + 6 = 78` cubins) inside **one** batched Google Colab **Tesla T4** session.

### 2.2 Live GPU Environment & Timing Protocol

- **GPU (`nvidia-smi`):** `Tesla T4, 580.82.07, 7.5, 15360 MiB` (`gpu_sm_arch: "sm_75"`, `compiled_ptx_arch: "sm_75"`)
- **Assembler (`ptxas --version`):** `Cuda compilation tools, release 13.0, V13.0.88 | Build cuda_13.0.r13.0/compiler.36424714_0`
- **Session hygiene:** Immediately after stdout returned `PHASE8_GPU_JSON_END`, the Colab session was torn down, verified with `No active sessions found on server`, and `tmp/colab_home` was deleted.
- **Timing protocol:** Interleaved CUDA event timing (`cuEventRecord` / `cuEventElapsedTime`), reporting the **median** per-launch latency in microseconds (`μs`) across rounds:
  - **Part A (Phase 6C):** `warmup=5`, `rounds=7`, `reps=25`
  - **Part B (Phase 8.1):** `warmup=5`, `rounds=7`, `reps=15`
  - **Part C (Phase 8.2):** `warmup=5`, `rounds=5`, `reps=15`
  - **Part D (Swizzle & Ping-Pong):** `warmup=5`, `rounds=7`, `reps=25`

---

## 3. Part A: Phase 6C `bf16`/`fp8` Patched MAX Kernels on Tesla T4 (`sm_75`) vs Research Note 11

Part A re-validates all 5 production-extracted MAX kernels (`benchmarks/upstream_max_audit/patched/01..05_*.mojo`, `15` cubins) under the current Phase 8 toolchain and CUDA 13.0 `ptxas`, comparing directly against Research Note 11's Tesla T4 (`sm_75`) baseline.

| Kernel (`Family`) | Variant | `ptxas` Regs | Spills / Stack (B) | Occ | Median (`μs`) | Speedup vs `Off` | Note 11 `sm_75` Speedup | Max Abs Diff vs `Off` | Max Abs Diff vs NumPy |
| :--- | :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| **`01_rope_ragged_patched`** | `off` | `61` | `0 / 0` | `100%` | `829.676` | `1.00×` | `1.00×` | `0.0` | `0.015625` |
| *(Family 5: RoPE, `nn/rope.mojo`)* | `assume` | `59` | `0 / 0` | `100%` | `578.870` | `1.4333×` | `1.8506×` | `0.0` | `0.015625` |
| | `lower_auto` | **`28`** | `0 / 0` | `100%` | **`148.357`** | **`5.5924×`** | `5.4542×` | **`0.0`** | `0.015625` |
| **`02_kv_cache_gather_patched`** | `off` | `48` | `0 / 0` | `100%` | `125.348` | `1.00×` | `1.00×` | `0.0` | `0.0` |
| *(Family 1: KV-Cache, `nn/kv_cache_gather.mojo`)* | `assume` | **`16`** | `0 / 0` | `100%` | `44.787` | `2.7987×` | `2.5932×` | `0.0` | `0.0` |
| | `lower_auto` | **`16`** | `0 / 0` | `100%` | **`42.902`** | **`2.9217×`** | `2.5894×` | **`0.0`** | **`0.0`** |
| **`03_scaled_fp8_quant_patched`** | `off` | `36` | `0 / 0` | `100%` | `326.524` | `1.00×` | `1.00×` | `0.0` | `1.0` |
| *(Family 3: Quant/FP8, `linalg/fp8_quantization.mojo`)* | `assume` | `51` | `0 / 0` | `100%` | `291.885` | `1.1187×` | `1.1195×` | `0.0` | `1.0` |
| | `lower_auto` | `38` | `0 / 0` | `100%` | **`266.831`** | **`1.2237×`** | `1.2301×` | **`0.0`** | `1.0` |
| **`04_softmax_split_partial_patched`** | `off` | `28` | `0 / 0` | `100%` | `535.286` | `1.00×` | `1.00×` | `0.0` | `3.05e-05` |
| *(Family 4: Softmax, `nn/softmax.mojo`)* | `assume` | `24` | `0 / 0` | `100%` | `474.712` | `1.1276×` | `1.1260×` | `0.0` | `3.05e-05` |
| | `lower_auto` | **`21`** | `0 / 0` | `100%` | **`360.191`** | **`1.4861×`** | `1.4900×` | **`0.0`** | `3.05e-05` |
| **`05_topk_bitonic_patched`** | `off` | `31` | `0 / 0` | `100%` | `750.941` | `1.00×` | `1.00×` | `0.0` | `0.0` |
| *(Family 2: MoE/TopK, `nn/topk_per_row.mojo`)* | `assume` | `37` | `0 / 0` | `100%` | `449.103` | `1.6721×` | `1.6589×` | `0.0` | `0.0` |
| | `lower_auto` | `47` | `0 / 0` | `100%` | **`414.925`** | **`1.8098×`** | `1.7806×` | **`0.0`** | **`0.0`** |

**Takeaways:**
- Every single kernel reproduces Research Note 11's speedups cleanly (**`1.22×` to `5.59×`** under `lower_auto`), with **`0.0`** `max_abs_diff_vs_off`, **`0 B`** register spills, **`0 B`** stack frame, and **`100%`** SM occupancy across all `15/15` cubins.
- `04_softmax_split_partial_patched` ran ~1.79× faster in absolute time across *all three* variants (`535.3` vs `957.9 μs` on `off`) compared to Note 11 (reflecting higher boost clock / CUDA 13.0 runtime on this T4 instance), while preserving the exact same **`1.49×`** (`1.4861×` vs `1.4900×`) `lower_auto` speedup ratio.

---

## 4. Part B: Phase 8.1 Host-Side Kernel Multi-Versioning (`--dispatch=host`)

### 4.1 Plain-English Intuition

In Phase 7.2, `mover multiversion` placed the alignment/shape guard *inside* the GPU kernel (`--dispatch=device`). That gave `1.73×–5.73×` speedups on aligned `4096×4096` inputs, but on short memory-bound kernels like `max_gpu_rope`, the extra branch and code footprint inside the GPU binary cost **`+6.27%`** on odd `4096×4095` shapes.

**Phase 8.1 (`mover multiversion --dispatch=host`)** moves that `if` check onto the **CPU host** right before `DeviceContext.enqueue_function`, emitting two separate GPU kernels:
- `<kernel>_aligned`: carries pure-Mojo `requires_aligned[16]` / `requires` contracts and Z3-probed `alignment=16` vector loads/stores (`ld.global.v4.f32`).
- `<kernel>_fallback`: the exact unmodified original kernel body with zero contracts.

```mojo
# Generated by: mover multiversion max_gpu_rope.mojo --dispatch host
if (
    Int(out_ptr) % 16 == 0 and Int(x_ptr) % 16 == 0 and Int(freqs_ptr) % 16 == 0
    and Int(head_size_arg) % (256 * 4) == 0 and __mv_bdim == 256
    and Int(num_tokens_arg) > 0 and Int(num_tokens_arg) <= 65536
):
    ctx.enqueue_function[max_rope_gpu_aligned](out_ptr, x_ptr, freqs_ptr, ...)
else:
    ctx.enqueue_function[max_rope_gpu_fallback](out_ptr, x_ptr, freqs_ptr, ...)
```

Because `mover`'s Phase 5 Host→GPU launch verifier checks the host `if` guard directly against `<kernel>_aligned`'s `requires` clauses, the entire multi-versioned file passes `mover verify --forbid-axioms --deny-warnings` with **0 axioms and 0 warnings**.

### 4.2 Live Tesla T4 (`sm_75`) Comparison: `orig` vs `--dispatch=device` vs `--dispatch=host`

| Dynamic Kernel | Variant | `ptxas` Regs (`Δ vs orig`) | Spills | Occ | Aligned `4096×4096` (`μs`) | Aligned Speedup | Odd `4096×4095` (`μs`) | Odd Overhead |
| :--- | :--- | :---: | :---: | :---: | ---: | :---: | ---: | :---: |
| **`max_gpu_rmsnorm`** | `orig` | `42` (`0.00%`) | `0 B` | `100%` | `1,735.48` | `1.000×` | `2,074.55` | `0.00%` |
| | `mv_device` (7.2) | `46` (`+9.52%`) | `0 B` | `100%` | `696.48` | `2.492×` | `2,051.66` | `-1.10%` |
| | **`mv_host` (8.1)** | **`32`** (`-23.81%`) aligned / `46` (`+9.52%`) fb | `0 B` | `100%` | **`701.09`** | **`2.475×`** | **`2,057.04`** | **`-0.84%`** |
| **`max_gpu_softmax`** | `orig` | `46` (`0.00%`) | `0 B` | `100%` | `2,747.87` | `1.000×` | `3,253.20` | `0.00%` |
| | `mv_device` (7.2) | `46` (`0.00%`) | `0 B` | `100%` | `764.99` | `3.592×` | `3,285.26` | `+0.99%` |
| | **`mv_host` (8.1)** | **`31`** (`-32.61%`) aligned / `48` (`+4.35%`) fb | `0 B` | `100%` | **`764.45`** | **`3.595×`** | **`3,252.72`** | **`-0.01%`** |
| **`max_gpu_rope`** | `orig` | `42` (`0.00%`) | `0 B` | `100%` | `1,292.42` | `1.000×` | `1,702.80` | `0.00%` |
| *(Phase 7.2 FAIL)* | `mv_device` (7.2) | `42` (`0.00%`) | `0 B` | `100%` | `828.47` | `1.560×` | `1,814.27` | **`+6.55%`** *(FAIL)* |
| | **`mv_host` (8.1)** | **`25`** (`-40.48%`) aligned / **`42`** (`0.00%`) fb | `0 B` | `100%` | **`828.42`** | **`1.560×`** | **`1,703.42`** | **`+0.04%`** *(FIXED)* |

### 4.3 Key Findings & Honest Caveats on `host_dispatch_pass`

1. **Phase 7.2's RoPE odd-shape regression is completely eliminated:** On `max_gpu_rope`, `--dispatch=device` reproduced Phase 7.2's penalty almost identically (`+6.55%` vs `+6.27%`), whereas `--dispatch=host` cut odd-shape overhead to **`+0.04%`** (`1,702.80 → 1,703.42 μs`, within measurement noise) while matching the full **`1.560×`** aligned speedup and slashing aligned-path register usage by **`-40.48%`** (`42 → 25` regs).
2. **Aligned-path register savings across all 3 kernels:** Splitting the fast path into its own binary eliminated the dead fallback registers from the hot kernel, cutting aligned-path register counts by **`-23.81%`** (RMSNorm: `42 → 32`), **`-32.61%`** (Softmax: `46 → 31`), and **`-40.48%`** (RoPE: `42 → 25`).
3. **Why the strict automated `host_dispatch_pass` flag in `results_phase8_gpu.json` is `false` (`0/3`):** Rather than loosening the scorer retroactively, we report the exact three reasons why the strict `== 0.0` boolean gate triggered:
   - **Odd-shape `cols=4095` cross-row write race in the unannotated benchmark kernels:** All three `benchmarks/max_kernels/max_gpu_{rmsnorm,softmax,rope}.mojo` kernels guard their `width=4` vector store with `if offset < num_cols:` without tail-masking for `cols % 4 != 0`. At `cols=4095`, `offset=4092 < 4095` writes 4 floats `(row, 4092..4094)` plus `(row+1, 0)`, creating a non-deterministic cross-block write race between consecutive rows across launches (`max_abs_diff_vs_orig` of `6.093`, `0.00602`, and `10.458` on `odd_4096x4095`, even though `max_rope_gpu_fallback` PTX is instruction-for-instruction identical to `orig`).
   - **FP32 vector vs scalar rounding on `4096×4096`:** `mv_device` and `mv_host` match each other bit-for-bit on `4096×4096`, but both differ from scalar `alignment=1` `orig` by `2.43e-4` (RMSNorm), `4.41e-7` (Softmax), and `3.97e-4` (RoPE) due to vectorized FP32 FMA/reduction scheduling, tripping the strict `host_diff_al == 0.0` check.
   - **Minor fallback register delta under `-D MOVER_MODE=assume`:** Compiling `mv_host` with `-D MOVER_MODE=assume` left RoPE fallback at `0.00%` (`42 → 42`) but added `+4` regs (`+9.52%`) on RMSNorm fallback (`42 → 46`) and `+2` regs (`+4.35%`) on Softmax fallback (`46 → 48`), with `0 B` spills and `100%` occupancy on all three.

---

## 5. Part C: Phase 8.2 Empirical `mover tune --bench` (9 MAX GPU Kernels × 5 Variants)

Part C benchmarks all `9` MAX GPU kernels × `5` pre-verified variants (`45` cubins) on live Tesla T4 (`sm_75`), then feeds the measured timing JSON directly into **`mover tune --bench-results <json> --max-abs-diff-tol 0.0`** (`src/mover/tune.py`). Every single `tune_file` call verified the source once (`verify_passes == 1`), hydrated live `ptxas` register/spill/stack counts, passed the strict `0.0` parity gate on all `45/45` cubins, and elevated `selection_mode` from `"advisory"` to `"empirical"`.

### 5.1 Live 9-Kernel × 5-Variant Matrix (`μs / ptxas regs`)

*(All `45/45` cubins had **`0.0` `max_abs_diff_vs_native`** and **`0 B` spill bytes**; `max_gpu_flash_attention` used `512 B` stack frame across all 5 variants, while all other 8 kernels used `0 B` stack.)*

| # | Kernel | `native_assume` (`μs / reg`) | `lower_auto` (`μs / reg`) | `lower_unroll_disable` (`μs / reg`) | `lower_unroll_2` (`μs / reg`) | `lower_unroll_4` (`μs / reg`) | Empirical Winner (`μs`) | Static Advisory Pick (`ratio`, `<=5%`?) | Empirical `mover tune` Pick (`ratio`, `<=2%`?) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| 1 | `max_gpu_rmsnorm` | **`697.36`** / 32 | `706.97` / 49 | `708.64` / 28 | `707.55` / 49 | `707.38` / 61 | `native_assume` (`697.361`) | `lower_unroll_disable` (`1.0162×`, HIT) | **`native_assume`** (`1.0000×`, **HIT**) |
| 2 | `max_gpu_softmax` | **`755.58`** / 32 | `852.65` / 62 | `854.43` / 32 | `851.22` / 52 | `853.06` / 61 | `native_assume` (`755.575`) | `lower_unroll_disable` (`1.1308×`, MISS) | **`native_assume`** (`1.0000×`, **HIT**) |
| 3 | `max_gpu_rope` | `837.83` / 25 | `835.65` / 30 | `835.23` / 24 | **`835.17`** / 28 | `835.68` / 28 | `lower_unroll_2` (`835.174`) | `lower_auto` (`1.0006×`, HIT) | **`lower_unroll_2`** (`1.0000×`, **HIT**) |
| 4 | `max_gpu_gather` | `579.59` / 29 | `580.27` / 46 | `579.40` / 14 | **`579.21`** / 26 | `579.58` / 38 | `lower_unroll_2` (`579.211`) | `lower_unroll_disable` (`1.0003×`, HIT) | **`lower_unroll_2`** (`1.0000×`, **HIT**) |
| 5 | `max_gpu_quant_matmul_int4` | `9,466.95` / 36 | `6,153.01` / 36 | `6,198.31` / 36 | `6,100.45` / 52 | **`5,508.71`** / 58 | `lower_unroll_4` (`5,508.710`) | `lower_auto` (`1.1170×`, MISS) | **`lower_unroll_4`** (`1.0000×`, **HIT**) |
| 6 | `max_gpu_quant_matmul_int8` | `14,004.22` / 38 | `10,576.55` / 30 | `11,318.89` / 35 | `11,149.45` / 48 | **`10,114.66`** / 54 | `lower_unroll_4` (`10,114.663`) | `lower_unroll_disable` (`1.1191×`, MISS) | **`lower_unroll_4`** (`1.0000×`, **HIT**) |
| 7 | `max_gpu_quant_matmul_fp8` | `14,102.06` / 42 | `10,628.91` / 41 | `11,547.72` / 41 | `11,309.82` / 52 | **`10,222.25`** / 49 | `lower_unroll_4` (`10,222.250`) | `lower_unroll_disable` (`1.1297×`, MISS) | **`lower_unroll_4`** (`1.0000×`, **HIT**) |
| 8 | `max_gpu_moe_routing` | `452.35` / 28 | **`452.34`** / 42 | `452.71` / 24 | `452.55` / 32 | `452.90` / 38 | `lower_auto` (`452.337`) | `lower_unroll_disable` (`1.0008×`, HIT) | **`lower_auto`** (`1.0000×`, **HIT**) |
| 9 | `max_gpu_flash_attention` | `4,804.71` / 58 | **`1,585.02`** / 80 | `4,572.17` / 36 | `2,521.90` / 46 | `1,841.26` / 64 | `lower_auto` (`1,585.015`) | `lower_unroll_disable` (`2.8846×`, MISS) | **`lower_auto`** (`1.0000×`, **HIT**) |

### 5.2 Empirical vs Static Advisory Hit Rate

| Selection Mode | Hit Criterion | Phase 7.4 (`sm_75`) | Phase 8.4 (`sm_75`) | Worst Miss Ratio |
| :--- | :---: | :---: | :---: | :---: |
| Static `"advisory"` (offline PTX only) | Within `5%` of optimal | `4/9` | `4/9` | `2.8846×` (FlashAttention) |
| Static `"advisory"` (with live `ptxas`) | Within `5%` of optimal | `4/9` | `4/9` | `2.8846×` (FlashAttention) |
| **Phase 8.2 `"empirical"` (`mover tune --bench-results`)** | **Within `2%` of optimal** | *N/A* | **`9/9` (`100%`)** | **`1.0000×` (exact optimal on all 9)** |

**Why this matters:** On compute/ILP-bound kernels (`quant_matmul_{int4,int8,fp8}` and `flash_attention`), static register-minimizing heuristics systematically pick `lower_unroll_disable` or `lower_auto` and leave **`11.7%` to `188.5%`** performance on the table (`2.88×` slower on FlashAttention!). Phase 8.2's empirical backend recovers **`100%` (`9/9`)** of that speedup while still guaranteeing Z3 soundness (`verify_passes == 1`) and strict `0.0` numerical parity.

---

## 6. Part D: 2-Stage Ping-Pong & Swizzled Shared-Memory Microbenchmark

Part D evaluates two shared-memory-intensive kernels that combine `mover`'s GPU layout and concurrency proofs:

1. **D.1 — `max_gpu_flash_attention` (`benchmarks/max_kernels/max_gpu_flash_attention.mojo`):** Causal FlashAttention (`16 × 512 × 64`, `Float32`) with `tid & 7` XOR shared-memory swizzling and `prove_bank_conflict_free[16]` (`19` proven obligations, `0` failed, `1` boundary axiom, `0` warnings).
2. **D.2 — `part_d_ping_pong_swizzle_gpu` (embedded in `run_phase8_gpu_validation.py`):** A portable 2-stage ping-pong shared-memory pipeline (`1024` blocks × `8` stages × `32×32` `Float32` tiles, `8192 B` shared memory at `alignment=128`) using `verified_load[4, 16]` / `verified_store[4, 16]` across both global and `AddressSpace.shared` memory. Z3 verifies **`16` obligations** (`0` failed, `1` axiom, `0` warnings), simultaneously proving:
   - `requires_aligned[16](out_ptr)`, `requires_aligned[16](in_ptr)`, `requires_disjoint(out_ptr, in_ptr)`
   - `prove_aligned[128](s_cur)`, `prove_aligned[128](s_nxt)`, and `prove_disjoint_slices(s_cur, 1024, s_nxt, 1024)` (ping-pong stages never alias)
   - `prove_tma_swizzle_box[128](s_cur, 32, 32, 4)` (128-byte TMA swizzle box alignment)
   - `prove_bank_conflict_free[16]` on both XOR-swizzled writes and cross-thread shifted reads
   - `prove_race_free()` across the mid-loop and trailing CTA barriers

### Live Tesla T4 (`sm_75`) Results

| Kernel | Verification (`Proven / Fail / Axioms / Warns`) | Variant | `ptxas` Regs | Spills / Stack (B) | Occ | Median (`μs`) | Speedup vs `Off` | Max Abs Diff vs `Off` | Max Abs Diff vs NumPy |
| :--- | :---: | :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **`max_gpu_flash_attention`** | `19 / 0 / 1 / 0` | `off` | `56` | `0 / 512` | `100.0%` | `5,626.020` | `1.0000×` | `0.0` | — |
| *(Causal FlashAttention, XOR swizzle)* | | `assume` | `58` | `0 / 512` | `100.0%` | `4,347.085` | `1.2942×` | `3.00e-05` | — |
| | | `lower_auto` | `80` | `0 / 512` | `78.12%` | **`1,630.298`** | **`3.4509×`** | `3.00e-05` | — |
| **`part_d_ping_pong_swizzle_gpu`** | `16 / 0 / 1 / 0` | `off` | `64` | `0 / 0` | `100.0%` | `1,615.695` | `1.0000×` | `0.0` | `0.0` |
| *(2-stage ping-pong + XOR swizzle + TMA box)* | | `assume` | **`64`** | `0 / 0` | **`100.0%`** | **`180.984`** | **`8.9273×`** | **`0.0`** | **`0.0`** |
| | | `lower_auto` | `67` | `0 / 0` | `87.50%` | `181.944` | `8.8802×` | **`0.0`** | **`0.0`** |

**Takeaways:**
- On `part_d_ping_pong_swizzle_gpu`, upgrading proven `verified_load[4, 16]` / `verified_store[4, 16]` global and shared-memory accesses delivers an **`8.93×`** speedup (`1,615.695 → 180.984 μs`) with **`0.0`** `max_abs_diff` against both `off` and the exact NumPy CPU reference, **`0 B`** spills, and **`0 B`** stack frame.
- Notice the instructive contrast between `assume` and `lower_auto`: because `part_d_ping_pong_swizzle_gpu` uses pure-Mojo `verified_load` / `verified_store`, native `MOVER_MODE=assume` *already* emits 128-bit `v4` loads/stores at `64` registers (`100%` occupancy, `180.984 μs`), slightly edging out `lower_auto` (`67` registers, `87.5%` occupancy, `181.944 μs`). Conversely, `max_gpu_flash_attention` uses unaligned `TileTensor.load(..., alignment=1)`, where `lower_auto` upgrades alignment in IR and unrolls the inner loop for a **`3.45×`** speedup (`5,626.02 → 1,630.30 μs`) despite growing registers from `56 → 80`.

---

## 7. Phase 8.3 Offline Verification: `mover audit --ptx --include-imports`

During offline scoring, `run_phase8_gpu_validation.py --score-raw` invoked Phase 8.3's production `audit_directory(..., target_accelerator="sm_80", ptx_scan=True, include_imports=True, include_suggest=False)` directly on each of the 5 unpatched Phase 6A MAX harnesses (`benchmarks/upstream_max_audit/01..05_*.mojo`) — zero ad-hoc scanner scripts.

### 7.1 Family-Level Reproduction vs Phase 6A (`OPPORTUNITY_MATRIX.md`, `sm_80`)

| Family Harness | Kernels (PTX) | Total PTX Insns | `div/rem` (`s64`) | `b8` ld/st | `v4` ld/st | NaN Guards | Shared Ops | Barriers | Local Mem | Skipped Sidecars (`>500 KB`) | Top-Ranked Kernel (Score) |
| :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `01_kv_cache_flash_attention.mojo` | `13` | `13,669` | `100 (31)` | `264` | `49` | `5` | `115` | `33` | `0` | `2` | `kv_cache_gather_rows_ragged_r3_w8_b256_gs_True` (`837.25`) |
| `02_moe_routing_gather.mojo` | `51` | `54,626` | `92 (20)` | `0` | `317` | `285` | `4,845` | `585` | `80` | `11` | `split_partial_topk_float32` (`215.0`) |
| `03_quant_dequant_matmul.mojo` | `11` | `20,003` | `30 (10)` | `69` | `273` | `196` | `1,136` | `28` | `0` | `6` | `scaled_fp8_quant_r2_w8_b256_gs_True` (`406.0`) |
| `04_rmsnorm_softmax.mojo` | `27` | `7,816` | `35 (9)` | `0` | `171` | `12` | `104` | `64` | `0` | `1` | `softmax_split_partial_bfloat16_float32_4` (`66.8`) |
| `05_rope.mojo` | `5` | `4,061` | `0 (0)` | `768` | `2` | `0` | `0` | `0` | `0` | `0` | `rope_r3_w8_b256_gs_True` (`965.25`) |
| **Phase 8.3 Aggregate** | **`107`** | **`100,175`** | **`257 (70)`** | **`1,101`** | **`812`** | **`498`** | **`6,200`** | **`710`** | **`80`** | **`20`** | **5/5 families match Phase 6A top target** |
| *Phase 6A Baseline (Note 11)* | *`107`* | *`100,175`* | *`257 (70)`* | *`1,101`* | *`812`* | *`498`* | *`6,200`* | *`710`* | *—* | *—* | *Exact parity on all 5 families* |

**Notes on exact reproduction:**
- Every instruction-level counter matches Phase 6A's `OPPORTUNITY_MATRIX.md` **bit-for-bit** (`107` kernels, `100,175` PTX instructions, `257` `div/rem`, `70` `div.s64`, `1,101` `b8`, `812` `v4`, `498` NaN guards, `6,200` shared ops, `710` barriers), and Phase 8.3 additionally surfaces **`80` local-memory instructions** in `02_moe_routing_gather.mojo` and transparently logs all **`20` oversized `.nvptx.ll` sidecars (`> 500 KB`)** skipped by the Z3 safety cap (so the audit never hangs on multi-megabyte `mha_depth128` / `multistage_qgemm` IR).
- The top-ranked kernel in each of the 5 families is identical to Phase 6A (`rope_r3_w8_b256_gs_True` `965.25`, `kv_cache_gather_rows_ragged_r3_w8_b256_gs_True` `837.25`, `scaled_fp8_quant_r2_w8_b256_gs_True` `406.0`, `split_partial_topk_float32` `215.0`, `softmax_split_partial_bfloat16_float32_4` `66.8`). The `9.0`-point difference on `scaled_fp8_quant` (`406.0` vs Phase 6A's `415.0`) is expected because `include_suggest=False` omits the `3 × 3 = 9.0` `mover suggest` bonus points.

---

## 8. Honest Analysis of Positive, Neutral, and Negative Trade-Offs & Limitations

Following Hard Constraint #5 (*Measure before building*), we summarize what worked, where approaches tied, and what remains limited:

### Positive Results
- **Host-side multi-versioning (`8.1`) solved the odd-shape penalty:** Moving the runtime guard to the host fixed `max_gpu_rope`'s `+6.55%` odd-shape overhead (`→ +0.04%`), kept Softmax at `-0.01%` and RMSNorm at `-0.84%`, and cut aligned-path register usage by `23.8%–40.5%` with `0` axioms.
- **Empirical `mover tune --bench` (`8.2`) closed the static-heuristic gap:** Replacing static Pareto guesses (`4/9` within `5%`) with live empirical timing hit **`9/9` (`100%`)** exact optimal (`1.0000×`), recovering up to **`2.88×`** over the static pick on FlashAttention with `verify_passes == 1` and `0.0` numerical diff.
- **Unified `mover audit --ptx --include-imports` (`8.3`) reproduced Phase 6A verbatim:** `107/107` kernels and `100,175/100,175` PTX instructions matched `OPPORTUNITY_MATRIX.md` with zero custom scripts and bounded Z3 memory/runtime via the `500 KB` sidecar cap.
- **Verified swizzled ping-pong shared memory (`8.4` Part D):** Proving 128B alignment, disjoint ping-pong slices, TMA box alignment, bank-conflict freedom, and race freedom unlocked an **`8.93×`** speedup with `0.0` error vs NumPy.

### Neutral / Trade-Off Results
- **`Assume` ties `Lower` when kernels already use `verified_load` / `verified_store`:** On `part_d_ping_pong_swizzle_gpu`, native `MOVER_MODE=assume` (`180.984 μs`, `64` regs, `100%` occ) slightly beat `lower_auto` (`181.944 μs`, `67` regs, `87.5%` occ) because `verified_load`/`verified_store` already lower to `alignment=16` in KGEN without needing `opt-22`.
- **Higher register count can still win via ILP:** On `max_gpu_flash_attention`, `lower_auto` increased registers from `56 → 80` (dropping occupancy from `100% → 78.12%`) yet ran **`3.45×` faster** than `off` and **`2.88×` faster** than `lower_unroll_disable` (`36` regs) because loop unrolling hid shared-memory and FP latency.

### Negative Findings & Scope Limitations
- **Modern `sm_80+` hardware (`L4` / `A100` / `H100`) was unavailable on Google Colab:** All three newer GPU tiers returned HTTP 503 during this session (§2.1). As a result, native Ampere/Ada/Hopper hardware effects—such as native `bf16` MMA throughput, `cp.async` asynchronous global-to-shared copies, larger L2 caches (`40–50 MB` vs T4's `4 MB`), and Hopper TMA hardware execution—remain to be measured when `sm_80+` capacity is available.
- **Part B odd-shape `4096×4095` tail-race in unannotated benchmark harnesses:** As documented in §4.3, `max_gpu_{rmsnorm,softmax,rope}.mojo` do not mask `width=4` stores when `cols % 4 != 0`, which caused non-deterministic cross-row diffs on `4096×4095` and tripped the strict `host_dispatch_pass` boolean (`0/3`) even when fallback PTX was instruction-identical to `orig`.
- **Phase 8.5 (`modular/modular` upstream PRs) is out of scope:** Upstream patch plans and PR drafts remain tracked separately in [`docs/UPSTREAM_MAX_PRS.md`](../UPSTREAM_MAX_PRS.md).
