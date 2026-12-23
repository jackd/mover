# Verified Neural-Network Kernel Benchmarks

Four real neural-network kernels written with safe Mojo `Span` indexing and verified by `mover` (Z3 bitvector + overflow-guarded Int prover):

1. **RMSNorm** (`[256, 512]`) — nested 2-pass variance + normalization with verified 16-byte alignment (`["align"]`) and pointer disjointness (`["separate_storage"]`).
2. **Row Softmax** (`[256, 512]`) — 3-pass numerically stable softmax (`max` → `exp/sum` → normalize).
3. **RoPE** (`[1024, 128]`) — rotary position embeddings with runtime power-of-2 `head_dim` and paired half-dim rotation.
4. **MatMul** (`[64, 128] @ [128, 64]`) — 3-level nested GEMM with 2D coordinate bounds proved automatically (zero manual loop invariants).

## Reproducing Baseline vs. Verified (`mover build`)

The exact same `.mojo` file compiles in both modes:

```bash
# 1. Baseline (contracts compile to zero-cost no-ops)
uv run mojo build -O3 -I mojo -D MOVER_MODE=off benchmarks/nn_kernels/nn_kernels.mojo -o tmp/nn_baseline
./tmp/nn_baseline

# 2. Verified (runs Z3 verification first, audits axioms, then builds with -D MOVER_MODE=assume)
uv run mover build -O3 benchmarks/nn_kernels/nn_kernels.mojo -o tmp/nn_verified
./tmp/nn_verified
```

See [docs/research/03-phase15-nn-kernels-and-hints.md](../../docs/research/03-phase15-nn-kernels-and-hints.md) for measured Apple M4 results and analysis.
