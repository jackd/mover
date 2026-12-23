# mover — Mojo Verifier for Sound Compiler Hints

**mover** is a prototype verifier for [Mojo](https://www.modular.com/mojo) that proves runtime value assumptions (`requires`/`ensures`, bounds, alignment, divisibility, pointer disjointness) and lowers proven facts into safe compiler optimization hints—with [MAX](https://github.com/modular/modular) neural-network kernels as the primary target use case.

## Why?

Mojo 1.0 already excels at **compile-time** constraints (`where` clauses and `comptime assert`). However, high-performance kernels frequently operate on **runtime** values—dynamic batch sizes, sequence lengths, strided `TileTensor` shapes, and raw pointers.

Writing manual `assume(...)` calls to help the optimizer is error-prone: a single violated assumption introduces silent **undefined behavior (UB)**. Inspired by [Rattle](https://rattlelang.net/), `mover` aims to prove runtime contracts statically and emit optimization hints *only* where mathematically justified (or explicitly audited at trust boundaries).

## Documentation

- [AGENTS.md](AGENTS.md) — Entry point and rules for AI agents working in this repo
- [docs/GOALS.md](docs/GOALS.md) — Problem statement, non-goals, and success criteria
- [docs/PROGRESS.md](docs/PROGRESS.md) — Current status, milestones, and session log
- [docs/ROADMAP.md](docs/ROADMAP.md) — Phased plan from microbenchmarks to MAX kernel verification
- [docs/WORKFLOW.md](docs/WORKFLOW.md) — Git conventions and agentic development workflow
- [docs/research/01-landscape-and-design.md](docs/research/01-landscape-and-design.md) — Deep research on Rattle, Mojo/MLIR, LLVM/GPU hints, and design trade-offs
- [docs/decisions/README.md](docs/decisions/README.md) — Architectural Decision Records (ADRs)
