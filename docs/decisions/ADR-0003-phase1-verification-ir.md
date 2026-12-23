# ADR-0003: Phase 1 Verification over Unoptimized Post-Elaboration LLVM IR (`--emit llvm -g1`) with Z3

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Following [ADR-0002](ADR-0002-contract-frontend-syntax.md) (pure-Mojo contract markers) and the empirical results of [Phase 0](../research/02-phase0-hint-benchmarks.md), we need to choose the **verification IR layer** and **compilation flow** for Phase 1 (`mover` v0.1).

During Phase 0 we inspected Mojo `1.3.0`'s compiler CLI (`mojo build --help`) and confirmed two key capabilities built into stock PyPI `mojo`:
1. `mojo build --emit llvm -g1` emits **unoptimized, post-elaboration LLVM IR** (`.ll`) with source file/line debug tables (`!DILocation`), and even emits per-kernel sidecar `.ll` files for GPU targets.
2. `-D <KEY=VALUE>` (read via `std.defines`) allows pure-Mojo compile-time mode switching with zero custom preprocessing.

## Options Considered

1. **Option 1: Parse raw Mojo source AST (e.g., tree-sitter)**
   - *Pros:* No dependency on LLVM IR parsing.
   - *Cons:* Blind to Mojo `comptime` parameters, generic instantiation, trait resolution, `where` clauses, and `TileTensor` layout math; requires re-implementing a substantial fraction of Mojo's frontend.
2. **Option 2: Build a native MLIR pass in a `modular/modular` fork immediately**
   - *Pros:* Direct access to `kgen`/`pop` MLIR dialects and direct emission of LLVM operand bundles / parameter attributes.
   - *Cons:* Requires full Bazel LLVM+MLIR+Mojo source builds on Day 1, slowing Phase 1 iteration dramatically before our SMT encoding and contract ergonomics are battle-tested.
3. **Option 3 (Chosen for Phase 1): Post-elaboration unoptimized LLVM IR (`mojo build --emit llvm -g1`) + Z3 SMT solver**
   - *Pros:*
     - Uses stock `uv`-installed `mojo 1.3.0` (seconds to build, works identically on macOS and Linux GPU hosts).
     - All `comptime` parameters, generics, overloads, and `where` clauses are already resolved by Mojo's own compiler.
     - Unoptimized SSA IR preserves `mover` contract marker calls intact without optimizer distortion, while `-g1` preserves Mojo file + line numbers for diagnostics.
     - Exact fixed-width bitvector semantics (`i64`, `i32`, `i1`) map cleanly to Z3 (`BitVec`), catching signed/unsigned overflow edge cases soundly.
   - *Cons:*
     - High-level Mojo struct layout is already lowered to LLVM structs/GEPs (manageable for Phase 1's scalar/index contract scope).
     - Hint emission in Phase 1 uses Mojo's `assume(...)` (controlled via `-D MOVER_MODE=assume`), deferring LLVM operand bundles and pure-function attribute lowering (Pitfalls 1 & 2 from Phase 0) to Phase 2's MLIR/LLVM pass.

## Decision

1. **Pure-Mojo `mover` contract module supports four compile-time modes via `-D MOVER_MODE=...`:**
   - `off` (default): zero-cost no-op.
   - `debug_assert`: lowers contracts to `debug_assert(...)` for runtime spec testing.
   - `verify`: lowers `requires`, `ensures`, and `axiom` to `@no_inline` / external marker calls preserved in `mojo build --emit llvm -g1`.
   - `assume`: lowers contracts to `std.sys.intrinsics.assume(...)` — **invoked only by `mover build` after `mover verify` succeeds with zero open obligations**.
2. **Phase 1 verifier pipeline (`src/mover/`):**
   - Runs `mojo build --emit llvm -g1 -D MOVER_MODE=verify` into `.mover-cache/`.
   - Parses the unoptimized LLVM IR subset into a clean internal **Verification IR (VIR)** (decoupled from LLVM syntax so Phase 2 can feed MLIR directly into the exact same VIR → Z3 engine!).
   - Encodes scalar/index SSA ops, branches, structured loops, and interprocedural `requires`/`ensures` contracts into **Z3 (`z3-solver`)** using exact bitvectors (`BitVec(64)` / `BitVec(1)`).
   - Rejects any unsupported operation conservatively as `UNKNOWN` (soundness-first: never falsely proves a contract).
   - Maps failed proofs back to Mojo file/line locations via `!DILocation` and prints concrete Z3 counterexamples plus a Rattle-style **Axiom Audit Report**.

## Consequences

- Phase 1 ships fast using only `uv` (`mojo 1.3.0` + `z3-solver 5.5.0`) with zero Bazel compiler builds.
- Decoupling LLVM IR parsing from the internal Verification IR (`VIR → Z3`) guarantees Phase 1's solver investment carries directly into Phase 2's MLIR compiler pass.
- Phase 2 remains clearly motivated by the two Phase 0 compiler pitfalls (preserving `memory(none)` on pure functions and emitting `align`/`separate_storage` LLVM operand bundles).
