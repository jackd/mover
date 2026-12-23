# mover — Mojo Verifier for Sound Compiler Hints

**mover** is a prototype verifier for [Mojo](https://www.modular.com/mojo) that proves runtime value assumptions (`requires`/`ensures`, bounds, alignment, divisibility, pointer disjointness) and lowers proven facts into safe compiler optimization hints—with [MAX](https://github.com/modular/modular) neural-network kernels as the primary target use case.

## Why?

Mojo 1.0 already excels at **compile-time** constraints (`where` clauses and `comptime assert`). However, high-performance kernels frequently operate on **runtime** values—dynamic batch sizes, sequence lengths, strided `TileTensor` shapes, and raw pointers.

Writing manual `assume(...)` calls to help the optimizer is error-prone: a single violated assumption introduces silent **undefined behavior (UB)**. Inspired by [Rattle](https://rattlelang.net/), `mover` aims to prove runtime contracts statically and emit optimization hints *only* where mathematically justified (or explicitly audited at trust boundaries).

## Quickstart (`mover` v0.4)

```bash
# Install Mojo 1.3.0, Z3, and dev tooling
uv sync

# Verify pure-Mojo runtime contracts (nested loops, pointers, zero-axiom sub-slices)
uv run mover verify benchmarks/nn_kernels/tile_attention_swiglu.mojo

# Verify with strict CI policies (zero axioms, zero compiler-hint warnings)
uv run mover verify --forbid-axioms --deny-warnings tests/fixtures/valid_slice_disjoint.mojo

# Verify and inspect per-function assembly diff (MOVER_MODE=off vs MOVER_MODE=assume)
uv run mover diff benchmarks/nn_kernels/tile_attention_swiglu.mojo

# Verify first, then build with sound compiler hints (-D MOVER_MODE=assume)
uv run mover build benchmarks/nn_kernels/nn_kernels.mojo -o tmp/nn_verified
./tmp/nn_verified

# Phase 2A: Verified LLVM IR lowering (pure memory(none) attrs, auto align 16, direct branch folding)
uv run mover lower tests/fixtures/phase2_pure_helper.mojo -o tmp/pure.ll --emit llvm
uv run mover lower tests/fixtures/phase2_gpu_kernels.mojo -o tmp/gpu.ptx --emit asm --target-accelerator sm_80

# Run the unified 6-kernel NN benchmark & verification report
uv run python benchmarks/run_all.py

# Phase 3: Run the real upstream MAX kernel evaluation (TileTensor CPU + GPU sm_80)
uv run python benchmarks/max_kernels/run_max_eval.py

# Or verify/build a zero-dependency structured-comment file (for MAX forks)
uv run mover verify --comments tests/fixtures/comment_contracts_valid.mojo

# Run the full test suite and quality gates
uv run pytest -v
uv run ruff check . && uv run ruff format --check . && uv run ty check
uvx prek run --all-files
```

## Documentation

- [AGENTS.md](AGENTS.md) — Entry point and rules for AI agents working in this repo
- [docs/GOALS.md](docs/GOALS.md) — Problem statement, non-goals, and success criteria
- [docs/PROGRESS.md](docs/PROGRESS.md) — Current status, milestones, and session log
- [docs/ROADMAP.md](docs/ROADMAP.md) — Phased plan from microbenchmarks to MAX kernel verification
- [docs/WORKFLOW.md](docs/WORKFLOW.md) — Git conventions, quality gates, and agentic workflow
- [docs/research/01-landscape-and-design.md](docs/research/01-landscape-and-design.md) — Rattle, Mojo/MLIR, LLVM/GPU hints, and design trade-offs
- [docs/research/02-phase0-hint-benchmarks.md](docs/research/02-phase0-hint-benchmarks.md) — Phase 0 CPU microbenchmarks and LLVM pitfalls
- [docs/research/03-phase15-nn-kernels-and-hints.md](docs/research/03-phase15-nn-kernels-and-hints.md) — Verified NN kernels (`RMSNorm`, `Softmax`, `RoPE`, `MatMul`), hybrid SMT, and LLVM operand bundles
- [docs/research/04-tile-kernels-lints-and-soundness.md](docs/research/04-tile-kernels-lints-and-soundness.md) — `TileView2D` SwiGLU, 4-loop MHA `QK^T`, compiler-hint lints, and differential soundness fuzzing
- [docs/research/05-gpu-hint-benchmarks.md](docs/research/05-gpu-hint-benchmarks.md) — 13-kernel NVIDIA GPU benchmark study (Tesla T4 hardware timings + `sm_75`/`sm_80`/`sm_90a` SASS)
- [docs/research/06-phase2-verified-ir-lowering.md](docs/research/06-phase2-verified-ir-lowering.md) — Phase 2A verified LLVM IR lowering (`mover lower`) & Phase 2B `modular/modular` C++ pass blueprint
- [docs/research/07-phase3-max-kernel-evaluation.md](docs/research/07-phase3-max-kernel-evaluation.md) — Phase 3 evaluation on 5 real upstream MAX kernels (`TileTensor` CPU + GPU `sm_80`), Axiom Audit, and LLVM Pitfall 4
- [docs/decisions/README.md](docs/decisions/README.md) — Architectural Decision Records (ADRs)
