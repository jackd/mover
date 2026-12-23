# Verified Neural-Network Kernel Benchmarks

Six real neural-network kernels across two suites, written with safe Mojo `Span` / `TileView2D` indexing and verified by `mover` (Z3 bitvector + stratified overflow-guarded Int prover):

1. **RMSNorm** (`[256, 512]`, `nn_kernels.mojo`) — nested 2-pass variance + normalization with verified 16-byte alignment (`["align"]`) and pointer disjointness (`["separate_storage"]`).
2. **Row Softmax** (`[256, 512]`, `nn_kernels.mojo`) — 3-pass numerically stable softmax (`max` → `exp/sum` → normalize).
3. **RoPE** (`[1024, 128]`, `nn_kernels.mojo`) — rotary position embeddings with runtime power-of-2 `head_dim` and paired half-dim rotation.
4. **MatMul** (`[64, 128] @ [128, 64]`, `nn_kernels.mojo`) — 3-level nested GEMM with 2D coordinate bounds proved automatically (zero manual loop invariants).
5. **Fused SwiGLU** (`[128, 512]`, `tile_attention_swiglu.mojo`) — `TileView2D[origin]` dynamic strided struct with zero-axiom `prove_disjoint_slices(gate, up)` per row.
6. **Multi-Head Attention `QK^T`** (`[4, 64, 64]`, `tile_attention_swiglu.mojo`) — 4-level nested loop (`for h: for qi: for ki: for d:`) computing scaled dot-product attention scores.

## Reproducing Baseline vs. Verified (`mover build` & `mover diff`)

Run the unified benchmark & assembly-diff harness across all 6 kernels:

```bash
uv run python benchmarks/run_all.py
```

Or run an individual file directly:

```bash
# Inspect verified assembly diff (MOVER_MODE=off vs MOVER_MODE=assume)
uv run mover diff benchmarks/nn_kernels/tile_attention_swiglu.mojo

# Compare baseline vs. verified executables
uv run mojo build -O3 -I mojo -D MOVER_MODE=off benchmarks/nn_kernels/nn_kernels.mojo -o tmp/nn_baseline
uv run mover build -O3 benchmarks/nn_kernels/nn_kernels.mojo -o tmp/nn_verified
./tmp/nn_baseline && ./tmp/nn_verified
```

See [docs/research/03-phase15-nn-kernels-and-hints.md](../../docs/research/03-phase15-nn-kernels-and-hints.md) and [docs/research/04-tile-kernels-lints-and-soundness.md](../../docs/research/04-tile-kernels-lints-and-soundness.md) for measured Apple M4 results and analysis.
