# Remote NVIDIA GPU Benchmarks (Phase 1.75 Runbook)

This directory holds the runbook for evaluating `mover`'s verified compiler hints on NVIDIA GPUs (e.g., L4, A100 `sm_80`, H100 `sm_90`) in a remote agent environment with Modular's `max` accelerator package installed.

## 1. Environment Setup on a GPU Host

```bash
uv sync
# Install Modular MAX accelerator runtime for NVPTX codegen & GPU execution
uv pip install max
uv run mojo build --print-supported-accelerators | grep -i sm_
```

## 2. Verify Contracts & Inspect Warp-Divergence Warnings

```bash
# Verify SPMD launch bounds + check for warp-divergent `assume` hazards
uv run mover verify tests/fixtures/gpu_kernel_model.mojo

# Verify CPU/portable NN kernels + generate automatic assembly diff tables
uv run mover diff benchmarks/nn_kernels/nn_kernels.mojo
uv run mover diff benchmarks/nn_kernels/tile_attention_swiglu.mojo
```

## 3. Target Questions to Measure on NVIDIA GPUs (Phase 1.75 Exit Criteria)

1. **PTX register & instruction count:** Compare `mojo build --target-accelerator sm_90 --emit asm` under `-D MOVER_MODE=off` vs. `mover build` (`-D MOVER_MODE=assume`) across:
   - Signed floor-div/mod index unpacking (`div.s64` → `shr.u64` / `and.b64`)
   - `Span` / `TileTensor` bounds-check elimination
   - `vectorize[4]` scalar tail-loop elimination
   - `requires_aligned[16]` (`["align"(ptr, 16)]`) → does NVPTX emit `ld.global.v4.f32`?
   - `requires_disjoint` (`["separate_storage"]`) → does NVPTX hoist invariant loads out of loops?
2. **Warp occupancy & wall-clock kernel latency:** Measure with `ptxas --verbose` register count + CUDA event timing across realistic dynamic transformer shapes (`[B, S, H]`).
3. **Record findings** in `docs/research/04-gpu-hint-benchmarks.md` and feed any NVPTX lowering gaps directly into Phase 2.
