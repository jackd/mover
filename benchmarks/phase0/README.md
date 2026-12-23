# Phase 0 Hint-Effectiveness Benchmarks

Reproducible microbenchmarks measuring how runtime compiler hints (`assume(...)` and explicit alignment parameters) affect generated LLVM IR, target assembly, and runtime performance in Mojo 1.3.0.

## Running Locally (Host CPU)

```bash
uv run mojo build -O3 benchmarks/phase0/cpu_hints.mojo -o tmp/cpu_hints && ./tmp/cpu_hints
```

This prints:
1. **Codegen metrics** (compiled via `std.compile.compile_info` at `-O3`): instruction counts in host assembly, presence of `sdiv`, and presence of `align 16` / `ptrtoint` in optimized LLVM IR.
2. **Runtime timings** (median of 15 trials per benchmark, verifying bit-exact output match between baseline and assumed variants).

## Running on NVIDIA GPUs (Remote Agents / `max` Package)

GPU accelerator codegen (`--target-accelerator sm_90`, `--emit asm` PTX, or device execution) requires Modular's `max` accelerator runtime in addition to `mojo`. When running on an NVIDIA GPU host:
1. Install MAX accelerator support (`uv pip install max` or `modular`).
2. Add a GPU kernel harness (`gpu_hints.mojo`) targeting the same five patterns (coordinate unpacking, bounds elimination, `vectorize` tail elimination, gather bounds, and pointer alignment/disjointness) and inspect sidecar `.ptx` / `.ll` files with `mojo build --target-accelerator sm_90 --emit asm`.

See [docs/research/02-phase0-hint-benchmarks.md](../../docs/research/02-phase0-hint-benchmarks.md) for full Apple M4 results and analysis.
