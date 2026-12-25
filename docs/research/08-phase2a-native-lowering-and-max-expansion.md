# Research Note 08: Phase 2A Native Lowering, Pitfall 4 Resolution & Expanded MAX CPU/GPU Suite

- **Date:** 2026-12-25
- **Upstream Baseline:** `modular/modular @ 342bd6a4` (`max/kernels/src/nn/*.mojo`)
- **Toolchain:** `Mojo 1.3.0 (421b1046)`, `max 26.8.0`, `z3-solver 5.5.0`, `opt-20` / `llc-20` (Ubuntu LLVM 20.1.2), Linux x86_64 (4 vCPUs, CPU-only host)
- **Evaluation Suites:** [`benchmarks/run_all.py`](../../benchmarks/run_all.py), [`benchmarks/max_kernels/run_max_gpu_benchmarks.py`](../../benchmarks/max_kernels/run_max_gpu_benchmarks.py), [`benchmarks/max_kernels/run_max_eval.py`](../../benchmarks/max_kernels/run_max_eval.py)

---

## 1. Plain-English Executive Summary

In [Research Note 07](07-phase3-max-kernel-evaluation.md), we verified 5 real upstream MAX kernels and uncovered two practical gaps: (1) `mover lower` could only emit `.ll` or `.s`/`.ptx` files rather than runnable native executables, and (2) under Phase 1 (`MOVER_MODE=assume`), LLVM's `LoopIdiomRecognize` pass could turn an inline copy loop into an external `callq memcpy@PLT` (Pitfall 4).

In this milestone, we completed **Phase 2A Native Execution (`mover lower --emit exe|shared-lib|object`)**, added **per-instruction `sdiv`/`srem` and aliasing lowering** (`noalias`, `!alias.scope`/`!noalias`, and `"no-builtin-memcpy"`), built **3-way `mover diff --lower` (`Off -> Assume -> Lower`)**, and expanded our upstream MAX suite from 5 to **9 real `layout.TileTensor` / `max.gpu` kernels** (5 CPU + 4 GPU), including a **100% zero-axiom standalone `max_swiglu_fused`** kernel that passes `--forbid-axioms --deny-warnings`.

### Headline Findings (Real Measured Results, `-O3`)

1. **All 4 upstream MAX GPU kernels (`sm_80` offline PTX via `run_max_gpu_benchmarks.py --ptx-only`)**:
   - **100% elimination of 1-byte global memory ops (`b8`):** `224 -> 0 -> 0` across `max_rms_norm_gpu_block` (`64 -> 0`), `max_softmax_gpu_block` (`80 -> 0`), `max_rope_gpu` (`48 -> 0`), and `max_gather_gpu` (`32 -> 0`).
   - **128-bit vector global ops (`ld/st.global.v4`):** `0 -> 14 -> 40` (`12` on RMSNorm, `15` on Softmax, `3` on RoPE, `10` on Gather).
   - **Direct IR branch folding:** `8` inner-loop bounds checks folded directly in IR (`2` RMSNorm, `3` Softmax, `1` RoPE, `2` Gather) with **zero divergent `@llvm.assume` calls** and **zero warnings**.
   - **RoPE GPU (`max_rope_gpu`):** PTX instruction count drops **`176 -> 64 -> 40` (`-77.3%`)**, branches drop **`5 -> 5 -> 1`**, and integer divisions drop **`2 -> 2 -> 0`**.
2. **Pitfall 4 `callq memcpy@PLT` eliminated in assembly (`max_gather_checked_cpu`)**:
   - `mover diff --lower` directly measures external `call` instructions: `0 (Off) -> 1 (Assume: callq memcpy@PLT) -> 0 (Lower: "no-builtin-memcpy")`, while reducing total instructions from **`145 -> 56 -> 42` (`-71.0%`)**.
3. **Live 3-way CPU runtime benchmarks (`benchmarks/run_all.py`, 3 interleaved rounds, 100% bit-exact checksum parity)**:
   - On `max_rope_apply_cpu`, Phase 2A `Lower --emit exe` is the fastest of all three builds (**`1.10x`**, `190.3 -> 174.4 -> 172.3 us`, `114 -> 39 -> 37` insns).
   - On `max_rms_norm_cpu`, Phase 2A `Lower --emit exe` is also the fastest (**`1.01x`**, `575.7 -> 572.9 -> 568.0 us`).
   - Across the pure-Mojo NN suites (`nn_kernels` + `tile_attention_swiglu`) on this x86_64 Linux host, `Assume` achieves **`3.02x`** on `rope`, **`1.57x`** on `mha_qk`, **`1.43x`** on `rmsnorm`, **`1.14x`** on `softmax`, and **`1.14x`** on `matmul`.
   - **Honest LLVM 20 cross-version finding:** On `nn_kernels` and `tile_attention_swiglu`, `opt-20` rejects non-binary32 decimal `float` literals emitted by Mojo's LLVM 22 frontend (e.g., `5.000000e-02`), so `run_all.py` falls back cleanly to 2-way (`Off` vs. `Assume`) on those suites. On `max_gather_checked_cpu`, `llc-20` emits baseline x86-64 scalar/SSE code (`1040.7 us`, `0.94x`) unless target CPU features are passed, whereas glibc's AVX-512 `memcpy@PLT` under `Assume` runs at `547.7 us` on this host — showing why Phase 2B (in-tree C++ pass inside `modular/modular`) is the right long-term home for native target-feature parity.

---

## 2. How Phase 2A Per-Instruction Lowering Works (Plain English + Concrete IR)

Instead of leaving `@llvm.assume` calls in the IR and hoping LLVM's optimizer infers the consequence, Phase 2A rewrites the IR directly from Z3-proven facts (`ProvenModuleFacts`):

```llvm
; Example 1: Proven non-negative power-of-2 division (n >= 0 and n % 4 == 0)
; Before (stock Mojo LLVM IR):
%q = sdiv i64 %n, 4
; After (Phase 2A mover lower — zero @llvm.assume calls):
%q = lshr exact i64 %n, 2

; Example 2: Proven disjoint sub-slices inside the same buffer (max_swiglu_fused)
; Gate slice [r*stride, r*stride + d) and Up slice [r*stride + d, r*stride + 2*d)
; Phase 2A attaches scoped !alias.scope / !noalias metadata to loads/stores
; and "no-builtin-memcpy" to prevent LoopIdiomRecognize from emitting memcpy@PLT.
```

---

## 3. Expanded 9-Kernel Upstream MAX Suite

| Kernel | File | Target | Axioms | Warnings | Key Verified Contracts & Lowering |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `max_rms_norm_cpu` | `max_cpu_kernels.mojo` | CPU | Host alloc | `0` | `alignment=1 -> align 16`, tail-loop elimination |
| `max_softmax_step3_cpu` | `max_cpu_kernels.mojo` | CPU | Host alloc | `0` | `alignment=1 -> align 16`, unroll-4 tail elimination |
| `max_rope_apply_cpu` | `max_cpu_kernels.mojo` | CPU | Host alloc | `0` | `aligned_loads` runtime check folded via `ptrtoint`, `sdiv` rewritten |
| `max_gather_checked_cpu` | `max_cpu_kernels.mojo` | CPU | Vocab + alloc | `0` | Negative-wrap + OOB bounds folded, `"no-builtin-memcpy"` (`0` calls) |
| `max_swiglu_fused` | `max_swiglu_fused.mojo` | **CPU (0-axiom)** | **0** | **`0`** | Zero-axiom `# @prove_disjoint_slices(gate, up)`, `!alias.scope`, `--forbid-axioms` PASS |
| `max_rms_norm_gpu_block` | `max_gpu_rmsnorm.mojo` | GPU (`sm_80`) | GPU launch | `0` | `4` align-16 upgrades, `2` bounds folded, `2` div/rem rewrites |
| `max_softmax_gpu_block` | `max_gpu_softmax.mojo` | GPU (`sm_80`) | GPU launch | `0` | `5` align-16 upgrades, `3` bounds folded, `2` div/rem rewrites |
| `max_rope_gpu` | `max_gpu_rope.mojo` | GPU (`sm_80`) | GPU launch | `0` | `3` align-16 upgrades, `1` bounds folded, `2` div/rem rewrites, `1` `noalias` |
| `max_gather_gpu` | `max_gpu_gather.mojo` | GPU (`sm_80`) | GPU + **vocab** | `0` | Audited vocab axiom, `2` align-16 upgrades, `2` bounds folded, `2` div/rem rewrites |

---

## 4. Real Measured 3-Way CPU Benchmarks (`benchmarks/run_all.py --rounds 3`)

Measured on Linux x86_64 (`-O3`, 3 interleaved rounds, median of medians). Every single kernel verified **100% checksum parity (`OK`)** across all built executables (`70` total obligations proven, `0` warnings).

| Kernel | Insns (`Off -> Assume -> Lower`) | Calls (`Off -> Assume -> Lower`) | `Off` (us) | `Assume` (us) | `Lower` (us) | Speedup (`Assume` / `Lower`) | Checksum |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |
| `rmsnorm` (`rmsnorm_kernel`) | `136 -> 32 -> n/a` | `3 -> 0 -> n/a` | 50490.6 | 35193.2 | n/a | 1.43x / n/a | OK |
| `softmax` (`softmax_kernel`) | `187 -> 68 -> n/a` | `2 -> 0 -> n/a` | 50633.4 | 44452.3 | n/a | 1.14x / n/a | OK |
| `rope` (`rope_kernel`) | `203 -> 37 -> n/a` | `6 -> 0 -> n/a` | 26499.5 | 8784.8 | n/a | **3.02x** / n/a | OK |
| `matmul` (`matmul_kernel`) | `138 -> 54 -> n/a` | `3 -> 0 -> n/a` | 30826.9 | 27044.7 | n/a | 1.14x / n/a | OK |
| `swiglu` (`swiglu_fused_kernel`) | `149 -> 77 -> n/a` | `3 -> 0 -> n/a` | 9458.7 | 9307.9 | n/a | 1.02x / n/a | OK |
| `mha_qk` (`mha_qk_scores_kernel`) | `172 -> 92 -> n/a` | `3 -> 0 -> n/a` | 41622.1 | 26443.3 | n/a | **1.57x** / n/a | OK |
| `max_rms_norm_cpu` | `92 -> 40 -> 65` | `0 -> 0 -> 0` | 575.7 | 572.9 | 568.0 | 1.00x / **1.01x** | OK |
| `max_softmax_step3_cpu` | `37 -> 19 -> 23` | `0 -> 0 -> 0` | 36.8 | 37.5 | 37.6 | 0.98x / **0.98x** | OK |
| `max_rope_apply_cpu` | `114 -> 39 -> 37` | `0 -> 0 -> 0` | 190.3 | 174.4 | 172.3 | 1.09x / **1.10x** | OK |
| `max_gather_checked_cpu` | `145 -> 56 -> 42` | `0 -> 1 -> 0` | 974.9 | 547.7 | 1040.7 | 1.78x / **0.94x** | OK |
| `max_swiglu_fused` | `73 -> 59 -> 56` | `0 -> 0 -> 0` | 535.2 | 530.3 | 559.2 | 1.01x / **0.96x** | OK |

---

## 5. Real Measured 3-Way GPU PTX & Live NVIDIA L4 (`sm_89`) Hardware Benchmarks

### 5.1 Offline 3-Way PTX Metrics (`sm_80`, `--ptx-only`)

Measured via `uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py --ptx-only` (`sm_80`, `-O3`):

| Kernel | PTX Insns (`Off -> Assume -> Lower`) | `v4` Ops (`Off -> Assume -> Lower`) | `b8` Ops (`Off -> Assume -> Lower`) | Divs (`Off -> Assume -> Lower`) | Branches (`Off -> Assume -> Lower`) | Lower Stats (`align`/`fold`/`divrem`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `max_rms_norm_gpu_block` | `291 -> 139 -> 217` | `0 -> 4 -> 12` | `64 -> 0 -> 0` | `3 -> 3 -> 1` | `12 -> 12 -> 10` | `4 / 2 / 2` |
| `max_softmax_gpu_block` | `374 -> 196 -> 313` | `0 -> 5 -> 15` | `80 -> 0 -> 0` | `2 -> 2 -> 0` | `19 -> 19 -> 16` | `5 / 3 / 2` |
| `max_rope_gpu` | `176 -> 64 -> 40` | `0 -> 3 -> 3` | `48 -> 0 -> 0` | `2 -> 2 -> 0` | `5 -> 5 -> 1` | `3 / 1 / 2` |
| `max_gather_gpu` | `102 -> 44 -> 68` | `0 -> 2 -> 10` | `32 -> 0 -> 0` | `2 -> 0 -> 0` | `6 -> 4 -> 4` | `2 / 2 / 2` |

> **Why `Lower` emits more `v4` ops (`12`, `15`, `10`) than `Assume` (`4`, `5`, `2`) on RMSNorm/Softmax/Gather:** Once Phase 2A folds the inner-loop `if offset < num_cols` branch directly in IR and upgrades `alignment=1 -> align 16`, `opt-20 -O3` unrolls the now-branchless vector loop, issuing multiple 128-bit `ld.global.v4.f32` / `st.global.v4.f32` transactions per iteration with zero 1-byte `b8` ops.

### 5.2 Live NVIDIA L4 (`sm_89`) Hardware Timings & `ptxas` SASS Registers

Measured in a **single batched Colab GPU session** on **NVIDIA L4** (`sm_89`, Ada Lovelace, 23,034 MiB GDDR6, 300 GB/s peak bandwidth, Driver `580.82.07`, `ptxas` CUDA `13.0.r13.0`), using CUDA hardware events (`cuEventElapsedTime`), 5 interleaved rounds × 25 reps per kernel, full output numerical parity checks across all 16.8M `Float32` elements (`[4096, 4096]`, plus `[32768, 4096]` vocab table for gather), and immediate session teardown (`Active assignments: 0`):

| Kernel (`[4096, 4096]`) | `ptxas` Regs (`Off / Assume / Lower`) | Spills | `Off` (μs) | `Assume` (μs) | `Lower` (μs) | Speedup (`Assume` / `Lower`) | Max Abs Diff (`Assume` / `Lower`) |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |
| `max_softmax_gpu_block` | `40 / 31 / 40` | `0` | 1,348.98 | 560.29 | 562.59 | **2.41x** / **2.40x** | `2.7e-8` / `2.7e-8` |
| `max_gather_gpu` | `40 / 27 / 40` | `0` | 866.63 | 558.49 | 553.82 | **1.55x** / **1.57x** | **`0.0`** / **`0.0`** |
| `max_rms_norm_gpu_block` | `40 / 32 / 39` | `0` | 553.74 | 571.19 | 570.90 | 0.97x / 0.97x | `6.1e-5` / `6.1e-5` |
| `max_rope_gpu` | `38 / 25 / 31` | `0` | 799.78 | 846.97 | 843.74 | 0.94x / 0.95x | `1.2e-4` / `1.2e-4` |

**Honest hardware findings:**
- **Big real-hardware wins on Softmax (`2.41x` / `2.40x`) and Gather (`1.55x` / `1.57x`):** Eliminating `80` 1-byte `b8` ops across Softmax's 3 passes cut runtime from `1,348.98 μs -> 560.29 μs` (`Assume`) / `562.59 μs` (`Lower`). On `max_gather_gpu`, random vocabulary rows miss L2 cache, so eliminating `32` 1-byte `b8` ops + folding negative-wrap/OOB bounds pushed throughput right to L4's ~242 GB/s practical GDDR6 ceiling, with Phase 2A `Lower` fastest of all three (**`1.57x`**, bit-exact `0.0` diff).
- **L2/DRAM bandwidth saturation on RMSNorm (`0.97x`) and RoPE (`0.95x`):** Both kernels stream contiguous rows at ~240–251 GB/s on L4's 300 GB/s peak GDDR6 (with L4's 48 MiB L2 cache coalescing contiguous byte accesses), while `Assume`/`Lower` still cut SASS registers by up to **-34%** (`38 -> 25` / `31` on RoPE, `0` spills across all 12 compiled cubins).
- **Real LLVM 22 → LLVM 20 hardware catch fixed:** Running real `ptxas` (CUDA 13.0) on Colab immediately caught that Mojo 1.3.0 (LLVM 22) emits `@llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)`, which LLVM 20 (`llc-20`) emitted as an unresolved `.extern .func`. Adding the 1-line downgrade rewrite to `@llvm.nvvm.barrier.sync` in `src/mover/ir_lower.py` (`downgrade_llvm_ir_for_opt20`) restored native `barrier.sync 0;` emission and clean `ptxas` assembly across all 4 MAX GPU kernels.

### Batched GPU Execution & Colab CLI OAuth Workflow

When an NVIDIA GPU host (local or Colab) is available, `benchmarks/max_kernels/run_max_gpu_benchmarks.py` compiles `Off`, `Assume`, and `Lower` `.ptx` files for all MAX GPU kernels and executes them inside a **single** GPU session. On Colab:
1. Authenticate using a **Colab CLI OAuth token JSON** (via `COLAB_TOKEN_JSON` — never print or commit token contents).
2. Run all GPU benchmarks in a single batched session (e.g. `colab run --gpu L4`).
3. Tear down the Colab session immediately upon completion and verify `No active sessions found on server`.
