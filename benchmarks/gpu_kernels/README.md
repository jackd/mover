# NVIDIA GPU Benchmarks (Phase 1.75 Suite)

This directory contains `mover`'s verified NVIDIA GPU benchmark suite and automated PTX / `ptxas` SASS register / hardware timing runner (`sm_75` Turing, `sm_80` Ampere, `sm_89` Ada, `sm_90a` Hopper).

## Suite Contents

- [gpu_phase0_hints.mojo](gpu_phase0_hints.mojo) — 7 NVPTX hint-effectiveness microbenchmarks (`gpu_div_mod_const`, `gpu_runtime_pow2`, `gpu_vec4_tail`, `gpu_align16_vec4`, `gpu_disjoint_hoist`, `gpu_disjoint_store_hoist`, `gpu_bounds_checked`).
- [gpu_nn_kernels.mojo](gpu_nn_kernels.mojo) — 6 verified Transformer GPU kernels (`gpu_rmsnorm_kernel`, `gpu_softmax_kernel`, `gpu_rope_kernel`, `gpu_matmul_kernel`, `gpu_swiglu_kernel`, `gpu_mha_qk_kernel`) using barrier-free warp reductions (`max.gpu.primitives.warp`), zero-axiom `prove_disjoint_slices`, and warp-uniform `prove_aligned[16]`.
- [run_gpu_benchmarks.py](run_gpu_benchmarks.py) — unified harness that runs `mover verify --deny-warnings`, `mover diff --target-accelerator <sm>`, `ptxas --verbose` SASS register/spill extraction, and GPU wall-clock timing + checksum validation.

## 1. Environment Setup

```bash
uv sync
# Install Modular MAX accelerator package (`max.gpu` + NVPTX runtime) into .venv
uv pip install --python .venv/bin/python max
uv run mojo build --print-supported-accelerators | grep -i sm_
```

## 2. Run Verification, PTX Diff, & Hardware Benchmarks

```bash
# Full GPU verification + PTX diff + ptxas SASS regs + hardware timing (auto-detects GPU SM)
uv run python benchmarks/gpu_kernels/run_gpu_benchmarks.py

# Offline PTX + ptxas SASS register analysis on a CPU-only host or cross-target (sm_80 / sm_90)
uv run python benchmarks/gpu_kernels/run_gpu_benchmarks.py --arch sm_80 --ptx-only
uv run python benchmarks/gpu_kernels/run_gpu_benchmarks.py --arch sm_90 --ptx-only

# Individual CLI commands
uv run mover diff --target-accelerator sm_80 --deny-warnings benchmarks/gpu_kernels/gpu_phase0_hints.mojo
uv run mover diff --target-accelerator sm_80 --deny-warnings benchmarks/gpu_kernels/gpu_nn_kernels.mojo
```

## 3. Recorded Results

See [docs/research/05-gpu-hint-benchmarks.md](../../docs/research/05-gpu-hint-benchmarks.md) for the complete Tesla T4 (`sm_75`) hardware timings (up to **7.90x** on `gpu_disjoint_store_hoist`, **4.96x** on `gpu_runtime_pow2`, **3.97x** on `gpu_div_mod_const`, **1.68x** on `gpu_matmul`, **1.63x** on `gpu_mha_qk`), `sm_75`/`sm_80`/`sm_90a` `ptxas` register tables, and Phase 2 MLIR lowering findings.
