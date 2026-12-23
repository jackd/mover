# mover — Mojo Verifier for Sound Compiler Hints

**mover** is a prototype verifier for [Mojo](https://www.modular.com/mojo) that proves runtime value assumptions (`requires`/`ensures`, bounds, alignment, divisibility, pointer disjointness) and lowers proven facts into safe compiler optimization hints—with [MAX](https://github.com/modular/modular) neural-network kernels as the primary target use case.

## Why?

Mojo 1.0 already excels at **compile-time** constraints (`where` clauses and `comptime assert`). However, high-performance kernels frequently operate on **runtime** values—dynamic batch sizes, sequence lengths, strided `TileTensor` shapes, and raw pointers.

Writing manual `assume(...)` calls to help the optimizer is error-prone: a single violated assumption introduces silent **undefined behavior (UB)**. Inspired by [Rattle](https://rattlelang.net/), `mover` aims to prove runtime contracts statically and emit optimization hints *only* where mathematically justified (or explicitly audited at trust boundaries).

## Quickstart (`mover` v0.2)

```bash
# Install Mojo 1.3.0, Z3, and dev tooling
uv sync

# Verify pure-Mojo runtime contracts (scalar, nested loops, pointer alignment & disjointness)
uv run mover verify benchmarks/nn_kernels/nn_kernels.mojo

# Verify first, then build with sound compiler hints (-D MOVER_MODE=assume)
uv run mover build benchmarks/nn_kernels/nn_kernels.mojo -o tmp/nn_verified
./tmp/nn_verified

# Or verify/build a zero-dependency structured-comment file (for MAX forks)
uv run mover verify --comments tests/fixtures/comment_contracts_valid.mojo

# Run the full test suite and quality gates
uv run pytest -v
uv run ruff check . && uv run ruff format --check . && uv run ty check
prek run --all-files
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
- [docs/decisions/README.md](docs/decisions/README.md) — Architectural Decision Records (ADRs)
