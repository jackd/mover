# mover — Mojo Verifier for Sound Compiler Hints

**mover** is a prototype verifier for [Mojo](https://www.modular.com/mojo) that proves runtime value assumptions (`requires`/`ensures`, bounds, alignment, divisibility, pointer disjointness) and lowers proven facts into safe compiler optimization hints and direct LLVM IR transformations—with [MAX](https://github.com/modular/modular) neural-network kernels as the primary target use case.

## Why?

Mojo 1.0 already excels at **compile-time** constraints (`where` clauses and `comptime assert`). However, high-performance kernels frequently operate on **runtime** values—dynamic batch sizes, sequence lengths, strided `TileTensor` shapes, and raw pointers.

Writing manual `assume(...)` calls to help the optimizer is error-prone: a single violated assumption introduces silent **undefined behavior (UB)**. Inspired by [Rattle](https://rattlelang.net/), `mover` proves runtime contracts statically with Z3 and lowers proven facts into compiler optimizations *only* where mathematically justified (or explicitly audited at trust boundaries).

## Quickstart (`mover` v0.5)

```bash
# Install Mojo 1.3.0, MAX 26.8.0, Z3, and dev tooling
uv sync

# Verify pure-Mojo runtime contracts (nested loops, pointers, zero-axiom sub-slices)
uv run mover verify benchmarks/nn_kernels/tile_attention_swiglu.mojo

# Verify a zero-dependency MAX kernel with strict CI policies (zero axioms, zero warnings)
uv run mover verify benchmarks/max_kernels/max_swiglu_fused.mojo --comments --forbid-axioms --deny-warnings --json

# 3-way assembly/PTX diff: Off vs. Phase 1 (Assume) vs. Phase 2A (Lower)
uv run mover diff --lower benchmarks/max_kernels/max_cpu_kernels.mojo --comments
uv run mover diff --lower benchmarks/max_kernels/max_gpu_rmsnorm.mojo --comments --target-accelerator sm_80

# Phase 2A: Verified native lowering to executable, shared library, object, or GPU PTX
uv run mover lower benchmarks/max_kernels/max_swiglu_fused.mojo --comments --forbid-axioms --deny-warnings --emit exe -o tmp/swiglu_exe
./tmp/swiglu_exe
uv run mover lower benchmarks/max_kernels/max_swiglu_fused.mojo --comments --emit object -o tmp/swiglu.o
uv run mover lower benchmarks/max_kernels/max_swiglu_fused.mojo --comments --emit shared-lib -o tmp/libswiglu.so
uv run mover lower benchmarks/max_kernels/max_gpu_softmax.mojo --comments --target-accelerator sm_80 --emit asm -o tmp/softmax.ptx

# Run 3-way CPU runtime benchmarks (Off vs. Assume vs. Lower --emit exe) across NN & MAX suites
uv run python benchmarks/run_all.py

# Run 3-way offline PTX analysis (or live batched GPU benchmarks on NVIDIA hardware) across all 4 MAX GPU kernels
uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py --ptx-only

# Run the full test suite and quality gates
uv run pytest -v
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run prek run --all-files
```

## Documentation

- [AGENTS.md](AGENTS.md) — Entry point and rules for AI agents working in this repo
- [.agents/skills/mover-usage/SKILL.md](.agents/skills/mover-usage/SKILL.md) — Agent playbook for verifying, diagnosing, diffing, and lowering kernels with `mover`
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
- [docs/research/08-phase2a-native-lowering-and-max-expansion.md](docs/research/08-phase2a-native-lowering-and-max-expansion.md) — Phase 2A native execution (`--emit exe`), per-instruction div/rem & alias lowering, Pitfall 4 resolution, and expanded 9-kernel MAX CPU/GPU evaluation
- [docs/decisions/README.md](docs/decisions/README.md) — Architectural Decision Records (ADRs)
