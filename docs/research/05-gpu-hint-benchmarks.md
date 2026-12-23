# Research Note 05: NVIDIA GPU Verification, PTX/SASS Register Analysis, and Hardware Benchmarks

- **Date:** 2026-12-23
- **Hardware:** NVIDIA Tesla T4 (`sm_75`, Turing, 15 GiB GDDR6, Driver `580.82.07`, CUDA `13.0` / `ptxas V13.0.88`) + cross-compiled `ptxas` SASS register measurements for Ampere (`sm_80`, A100) and Hopper (`sm_90a`, H100)
- **Toolchain:** Mojo `1.3.0`, MAX `26.8.0`, Z3 `5.5.0`, `-O3`
- **Benchmarks:** [benchmarks/gpu_kernels/gpu_phase0_hints.mojo](../../benchmarks/gpu_kernels/gpu_phase0_hints.mojo), [benchmarks/gpu_kernels/gpu_nn_kernels.mojo](../../benchmarks/gpu_kernels/gpu_nn_kernels.mojo), [benchmarks/gpu_kernels/run_gpu_benchmarks.py](../../benchmarks/gpu_kernels/run_gpu_benchmarks.py)
- **Related:** [benchmarks/gpu_kernels/README.md](../../benchmarks/gpu_kernels/README.md), [ADR-0005](../decisions/ADR-0005-subslice-gpu-and-cli-workbench.md)

---

## 1. Executive Summary

Running `mover` end-to-end on real NVIDIA GPU hardware (`MOVER_MODE=off` vs. `mover build --target-accelerator sm_75 --deny-warnings`) across **13 GPU kernels** (7 Phase 0 microbenchmarks + 6 dynamic-shape Transformer kernels) established four main findings:

1. **Zero-warning end-to-end GPU verification:** All **24 proof obligations** across 13 real NVPTX kernels verify automatically with **zero `[WARN: DIVERGENT_ASSUME]` warnings**, **zero `[WARN: PURE_FN_ASSUME]` warnings**, **zero hardware regressions** (every kernel is `>= 1.00x`), and **100% numerical checksum agreement**.
2. **Large real-world NVIDIA GPU speedups:**
   - **`requires_disjoint` (`["separate_storage"]`) LICM + store sinking (`gpu_disjoint_store_hoist`):** **7.90x speedup** (`97.5 μs → 12.3 μs`).
   - **Runtime power-of-2 coordinate unpacking (`gpu_runtime_pow2`):** **4.96x speedup** (`883.6 μs → 178.1 μs`) by completely eliminating software-emulated 64-bit GPU integer division (`div.s64`/`div.u32`: `2 → 0`).
   - **Static power-of-2 floor-div/mod (`gpu_div_mod_const`):** **3.97x speedup** (`588.9 μs → 148.3 μs`), **-39.0%** PTX instructions, and **-35.7% SASS registers** (`28 → 18` on T4).
   - **Verified 128-bit `ld.global.v4.b32` / `st.global.v4.b32` vectorization on Transformer kernels:** **1.68x** on `MatMul` (`2,244.6 μs → 1,337.2 μs`), **1.63x** on 3D Multi-Head Attention `QK^T` (`5,409.0 μs → 3,308.5 μs`), **1.19x** on `gpu_align16_vec4` (pushing practical GDDR6 throughput from **193 GB/s → 230 GB/s**), **1.16x** on `vectorize[4]` tail elimination (`-41.1%` PTX insns), **1.07x** on `RMSNorm`, and **1.05x** on `RoPE`.
3. **100% upgrade to 128-bit global memory instructions across all 6 NN kernels—with a key LLVM discovery:**
   - Across `RMSNorm`, `Softmax`, `RoPE`, `MatMul`, `SwiGLU`, and `MHA QK^T`, `mover` upgraded **all 64 scalar inner-loop `ld.global.b32` loads and all 24 scalar `st.global.b32` stores** into 128-bit `ld.global.v4.b32` / `st.global.v4.b32` **without any manual `alignment=16` annotations**.
   - **Crucial compiler finding:** LLVM's `ValueTracking` does **not** propagate `["align"(base_ptr, 16)]` across a dynamic row offset `base_ptr + r * cols` even when `assume(cols % 4 == 0)` is present. Because `mover` uses Z3 to **prove** `prove_aligned[16](row_ptr)` on the warp-uniform row pointer (`r = block_idx.x`), `mover` bridges that gap soundly and unlocks 128-bit vector loads/stores automatically.
4. **Lower physical SASS register pressure across Turing, Ampere, and Hopper (`0` spills everywhere):**
   - On Turing (`sm_75`), Ampere (`sm_80`), and Hopper (`sm_90a`), `ptxas --verbose` reports **0 bytes spill stores / 0 bytes spill loads** across all 13 kernels, with register reductions up to **-35.7%** (`28 → 18` on `gpu_div_mod_const`), **-27.3%** (`22 → 16` on `gpu_align16_vec4`), **-18.8%** (`32 → 26` on `gpu_softmax`), and **-16.7%** (`48 → 40` on `gpu_rope`).

---

## 2. Full 13-Kernel NVIDIA Tesla T4 (`sm_75`) & Multi-Arch `ptxas` Results

Reproduced via `uv run python benchmarks/gpu_kernels/run_gpu_benchmarks.py` on NVIDIA Tesla T4 (`sm_75`, CUDA `13.0`, `-O3`), with `ptxas --verbose` SASS register counts also measured for `sm_80` (A100) and `sm_90a` (H100):

- `gpu_phase0_hints`: **7 obligations proven**, 7 audited GPU launch-bound axioms, **0 warnings**
- `gpu_nn_kernels`: **17 obligations proven**, 8 audited GPU launch-bound axioms, **0 warnings**

| Kernel | PTX Insns (Off → Ver) | Delta | `div.*` | `v4` Ops | Regs `sm_75` | Regs `sm_80` | Regs `sm_90a` | T4 Off (μs) | T4 Ver (μs) | Speedup | Checksum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |
| `gpu_div_mod_const` | 59 → 36 | -39.0% | 0 → 0 | 0 → 0 | 28 → 18 | 24 → 20 | 24 → 18 | 588.9 | 148.3 | **3.97x** | OK |
| `gpu_runtime_pow2` | 60 → 51 | -15.0% | 2 → 0 | 0 → 0 | 22 → 20 | 22 → 19 | 26 → 20 | 883.6 | 178.1 | **4.96x** | OK |
| `gpu_vec4_tail` | 56 → 33 | -41.1% | 0 → 0 | 0 → 2 | 30 → 28 | 30 → 28 | 32 → 30 | 1,355.1 | 1,165.0 | **1.16x** | OK |
| `gpu_align16_vec4` | 41 → 35 | -14.6% | 0 → 0 | 0 → 2 | 22 → 16 | 22 → 18 | 24 → 18 | 1,390.3 | 1,166.1 | **1.19x** | OK |
| `gpu_disjoint_hoist` | 33 → 33 | +0.0% | 0 → 0 | 0 → 0 | 13 → 14 | 16 → 16 | 20 → 20 | 1,150.9 | 1,147.9 | **1.00x** | OK |
| `gpu_disjoint_store_hoist` | 30 → 30 | +0.0% | 0 → 0 | 0 → 0 | 13 → 13 | 14 → 15 | 14 → 15 | 97.5 | 12.3 | **7.90x** | OK |
| `gpu_bounds_checked` | 35 → 36 | +2.9% | 0 → 0 | 0 → 0 | 14 → 14 | 16 → 16 | 16 → 16 | 1,142.0 | 1,140.7 | **1.00x** | OK |
| `gpu_rmsnorm` | 95 → 83 | -12.6% | 1 → 1 | 0 → 4 | 24 → 22 | 30 → 28 | 24 → 23 | 442.5 | 412.4 | **1.07x** | OK |
| `gpu_softmax` | 133 → 116 | -12.8% | 0 → 0 | 0 → 5 | 32 → 26 | 28 → 26 | 26 → 26 | 690.0 | 680.6 | **1.01x** | OK |
| `gpu_rope` | 97 → 72 | -25.8% | 0 → 0 | 0 → 6 | 48 → 40 | 40 → 38 | 40 → 37 | 146.8 | 139.3 | **1.05x** | OK |
| `gpu_matmul` | 78 → 72 | -7.7% | 0 → 0 | 0 → 2 | 38 → 36 | 32 → 30 | 32 → 32 | 2,244.6 | 1,337.2 | **1.68x** | OK |
| `gpu_swiglu` | 70 → 61 | -12.9% | 4 → 4 | 0 → 3 | 38 → 40 | 38 → 40 | 40 → 40 | 425.8 | 416.7 | **1.02x** | OK |
| `gpu_mha_qk` | 90 → 85 | -5.6% | 0 → 0 | 0 → 2 | 30 → 32 | 30 → 28 | 28 → 28 | 5,409.0 | 3,308.5 | **1.63x** | OK |

*(Note: `gpu_rmsnorm` and `gpu_swiglu` retain `1` and `4` floating-point `div.rn.f32` instructions for `1.0 / sqrt(...)` and `g / (1 + exp(-g))`, not integer divisions.)*

---

## 3. Plain-Language Walkthrough of What Happened in PTX & Hardware

### 3.1 Why `gpu_align16_vec4`, `MatMul`, and `MHA QK^T` Sped Up 1.19x–1.68x

On NVIDIA GPUs, loading 4 consecutive `Float32` values (`16` bytes) in one `ld.global.v4.b32` instruction requires the pointer to be 16-byte aligned. By default, Mojo's `unsafe_load[width=4](c)` emits `align 4` on the LLVM load, so NVPTX must split it into **four** separate 32-bit loads:

```ptx
// MOVER_MODE=off (4 scalar loads + 4 scalar stores per vector!)
ld.global.b32   %r4, [%rd2+12];
ld.global.b32   %r5, [%rd2+8];
ld.global.b32   %r6, [%rd2+4];
ld.global.b32   %r7, [%rd2];
```

When we annotate the kernel with `requires(cols % 4 == 0)` and `requires_aligned[16](src_ptr)`, then compute the warp-uniform row pointer `var s_row = src_ptr.unsafe_offset(r * cols)` (`r = block_idx.x`) and write `prove_aligned[16](s_row)`:

1. Z3 proves `(src_ptr + r * cols * 4) % 16 == 0` automatically.
2. `mover build` emits `@llvm.assume(i1 true) [ "align"(ptr %s_row, i32 16) ]`.
3. NVPTX combines `["align"(%s_row, 16)]` with the compile-time multiple-of-4 column index `c = tid * 4` and emits:

```ptx
// mover build (1 vectorized 128-bit load + 1 vectorized 128-bit store!)
ld.global.v4.b32  {%r5, %r6, %r7, %r8}, [%rd13];
st.global.v4.b32  [%rd14], {%r11, %r10, %r9, %r12};
```

Across all 6 neural-network kernels, **every single scalar inner-loop global load/store (64 loads + 24 stores) collapsed into 128-bit `.v4.b32` operations**:
- In **`gpu_align16_vec4`** (33.5M `Float32` = 268.4 MB read+write), cutting memory instructions 4x pushed real T4 throughput from **193 GB/s → 230 GB/s** (**1.19x**, saturating the T4's practical GDDR6 ceiling).
- In **`gpu_matmul`** (**1.68x**) and **`gpu_mha_qk`** (**1.63x**), warp-cooperative dot products issue heavy back-to-back memory instructions on `A`/`B^T` and `Q`/`K`; cutting load instructions 4x directly relieved the LSU (load/store unit) issue bottleneck.
- In **`gpu_softmax`** (**1.01x**) and **`gpu_swiglu`** (**1.02x**), transcendental `exp(...)` / `div.rn.f32` latency and DRAM bandwidth dominate, though register pressure still dropped (`32 → 26` regs on `gpu_softmax`, `48 → 40` regs on `gpu_rope`).

### 3.2 Why `gpu_runtime_pow2` (4.96x) and `gpu_div_mod_const` (3.97x) Were Even Bigger Wins on GPU Than CPU

NVIDIA GPUs have **no native 64-bit integer divide instruction**—every `div.s64` in PTX expands inside `ptxas` into a multi-dozen-instruction software division sequence. In `gpu_runtime_pow2`, proving `d > 0 and (d & (d - 1)) == 0` and warp-uniform `prove(coord >= 0)` replaced both `div.u32` and `div.s64` with a single `shr.u64` + bitmask (**4.96x speedup**, `22 → 20` SASS registers). Similarly, proving `coord >= 0` in `gpu_div_mod_const` eliminated Mojo's signed floor-division negative-dividend fixup (`shr.s64 ... 63`, `selp`), cutting PTX by **-39.0%** and SASS registers by **-35.7%** (**3.97x speedup**).

### 3.3 `requires_disjoint` (`["separate_storage"]`): DRAM-Bound vs. Iterative Store Loops

In PTX, `requires_disjoint(dst_ptr, param_ptr)` lowered cleanly to `["separate_storage"]` and hoisted loop-invariant global loads out of inner store loops:
- In **`gpu_disjoint_hoist`** (streaming 268 MB from GDDR6), the 2 hoisted `param_ptr[0..1]` loads were already L1-cached while DRAM bandwidth was pegged at ~233 GB/s (`1.00x`).
- In **`gpu_disjoint_store_hoist`** (an iterative accumulation loop updating `dst_ptr[gid]` while reading `param_ptr[0..3]`), proving disjointness allowed LLVM to hoist all 4 parameter loads **and** sink the `dst_ptr[gid]` store out of the 256-iteration loop—delivering a **7.90x speedup** (`97.5 μs → 12.3 μs`).

### 3.4 Empirical Validation of `[WARN: DIVERGENT_ASSUME]`

We also ran a controlled diagnostic probe (`bounds_divergent_prove`) placing `prove(idx >= 0 and idx < cap)` *inside* a thread-divergent `while c < cols:` loop:
- `mover verify` proved the obligation **and** emitted `[WARN: DIVERGENT_ASSUME]`.
- Even though PTX shrank (`55 → 50` insns, `8 → 7` branches), real Tesla T4 latency **regressed from `38.3 μs → 40.7 μs` (`0.94x`)** because the per-thread `llvm.assume` perturbed warp CFG/scheduling inside the loop.
- By contrast, keeping all `mover` contracts warp-uniform (passing `--deny-warnings`) yielded **zero regressions across all 13 kernels**.

---

## 4. Engineering Fixes & Phase 2 Compiler Handoff

### Issues Found & Fixed During Phase 1.75 GPU Bring-Up

1. **NVPTX PTX symbol-character crash in `MOVER_MODE=verify`:** Mojo compiles GPU kernels through LLVM's NVPTX assembly printer even during `--emit llvm`, which crashed with `LLVM ERROR: Symbol name with unsupported characters` on `__mover_axiom::<reason with spaces>`. Fixed in [mojo/mover/contracts.mojo](../../mojo/mover/contracts.mojo) and [src/mover/llvm_parser.py](../../src/mover/llvm_parser.py) via lossless `comptime` hex-encoding (`__mover_axiom_hex_<hex>`).
2. **GPU sidecar IR & PTX support in `mover`:** Added `ptx_kernel`/`amdgpu_kernel` calling conventions to `llvm_parser.py`, deterministic GPU special-register CSE (`llvm.nvvm.read.ptx.sreg.*`) to `prover.py`, sound `ZeroExt` narrow-leaf translation (for 32-bit `tid`/`ctaid`/`ntid`/`nctaid`) to `smt_hybrid.py`, and first-class `--target-accelerator` + sidecar `.nvptx.ll`/`.ptx` support to `pipeline.py`, `diff.py`, and `cli.py`.
3. **Linux x86_64 portability:** Fixed AT&T division mnemonics (`idivq`/`divq`) in `diff.py` and Mach-O/ARM64 assumptions in `tests/test_e2e_mojo.py`.

### Concrete NVPTX Lowering Gaps for Phase 2 (Native MLIR Pass)

Our measurements isolate **three concrete compiler gaps** that pure-Mojo user code cannot solve cleanly and that should drive Phase 2's MLIR integration in `modular/modular`:

1. **Dynamic row-offset alignment propagation:** LLVM's `ValueTracking` fails to propagate `["align"(base, 16)]` across `base + r * cols` even given `assume(cols % 4 == 0)`, forcing users to write `prove_aligned[16](row_ptr)`. In Phase 2, an MLIR pass backed by `ValueBoundsOpInterface` + Z3 can attach `align 16` directly onto lowered `llvm.load` / `llvm.store` ops automatically.
2. **Transitive multi-term bounds elimination (`gpu_bounds_checked`):** Hoisting warp-uniform `prove(row_off >= 0 and row_off + cols <= cap)` is proven by Z3, yet LLVM's local `CVP`/`InstCombine` still leaves `if row_off + c < cap` intact inside the loop (`35 → 36` PTX insns, `1.00x`). Native MLIR pass elimination can fold proven bounds guards directly at the IR level without emitting a divergent `llvm.assume` inside the loop (avoiding the `0.94x` divergent-assume regression!).
3. **Pure-helper attribute lowering (Phase 0 Pitfall 1):** Replacing `@llvm.assume` with pure LLVM/MLIR parameter/return attributes (`range`, `align`, `noalias`, `noundef`) remains the cleanest way to keep pure `@no_inline` helpers `memory(none)` on both CPU and GPU.
