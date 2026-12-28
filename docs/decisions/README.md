# Architectural Decision Records (ADRs)

We record non-trivial architectural and workflow decisions here so future agents and human contributors understand *why* things are built the way they are—without having to rediscover past trade-offs.

## Index

| ID | Title | Status | Date |
| :--- | :--- | :--- | :--- |
| [ADR-0001](ADR-0001-repo-and-agent-conventions.md) | Repository Layout, Progressive Disclosure, and Agent Conventions | Accepted | 2026-12-23 |
| [ADR-0002](ADR-0002-contract-frontend-syntax.md) | Pure-Mojo Contract Markers as Primary Surface | Accepted | 2026-12-23 |
| [ADR-0003](ADR-0003-phase1-verification-ir.md) | Phase 1 Verification over Unoptimized Post-Elaboration LLVM IR (`--emit llvm -g1`) with Z3 | Accepted | 2026-12-23 |
| [ADR-0004](ADR-0004-hybrid-smt-and-operand-bundles.md) | Hybrid Overflow-Guarded SMT, Post-Dominator Pruning, and Native LLVM Operand Bundles | Accepted | 2026-12-23 |
| [ADR-0005](ADR-0005-subslice-gpu-and-cli-workbench.md) | Sub-Slice Disjointness, Static Hint Lints, Stratified Overflow Promotion, and Strict CI Workbench | Accepted | 2026-12-23 |
| [ADR-0006](ADR-0006-phase2-verified-ir-lowering.md) | Phase 2 Verified LLVM IR Lowering Pass (Solving All Three Empirical Compiler Gaps) | Accepted | 2026-12-23 |
| [ADR-0007](ADR-0007-phase2a-native-lowering-and-agent-dx.md) | Phase 2A Native Execution, Per-Instruction Div/Rem & Alias Lowering, and Agent DX | Accepted | 2026-12-25 |
| [ADR-0008](ADR-0008-phase5-gpu-correctness-launch-and-scale.md) | Phase 5 GPU Correctness Proofs, Zero-Axiom Host→GPU Launch Checking, Verified Intrinsics, and Incremental Agent Scale | Accepted | 2026-12-27 |
| [ADR-0009](ADR-0009-phase6-7-production-and-moonshots.md) | Phases 6 & 7: Verbatim Production MAX Audit, IR Hardening, and Empirically Kill-Switched GPU Moonshots | Accepted | 2026-12-28 |

## Template (for new ADRs)

Create `docs/decisions/ADR-XXXX-short-kebab-title.md` with:

```markdown
# ADR-XXXX: <Title>

- **Status:** Proposed | Accepted | Superseded by ADR-YYYY
- **Date:** YYYY-MM-DD

## Context
What problem or decision are we facing, and what constraints apply?

## Options Considered
1. Option A — pros / cons
2. Option B — pros / cons

## Decision
What we chose and why.

## Consequences
What becomes easier, harder, or needs follow-up.
```
