# ADR-0004: Hybrid Overflow-Guarded SMT, Post-Dominator Pruning, and Native LLVM Operand Bundles

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Stress-testing `mover` v0.1 on real 2D/3D neural-network kernels (`RMSNorm`, `Softmax`, `RoPE`, `MatMul`) revealed three major technical bottlenecks and one major opportunity:

1. **64-bit `BitVec` multiplication timeouts:** Proving `0 <= row * stride + col < len(buf)` in `z3.BitVec(64)` timed out (>3,000 ms) because Z3 bit-blasts symbolic 64×64 multiplication into ~20,000 SAT clauses, whereas Z3's nonlinear integer solver (`Int`) solves the exact same inequality in **18.8 ms**. However, switching naively to `Int` would break 64-bit overflow soundness!
2. **`Span.__getitem__` panic-path explosion inside loops:** In unoptimized LLVM IR (`--emit llvm -g1`), every safe `Span[i]` access inlines ~25 basic blocks of error-formatting branches (`_FixedWriteBuffer`, `_write_int`) before rejoining the loop backedge, exploding path counts (`2^8 = 256`) even on a single 2D loop.
3. **Pointer alignment & aliasing hints (Phase 0 Pitfall 2):** Boolean `assume((Int(p) & 15) == 0)` failed to produce `align 16` loads in Phase 0 and leaked `ptrtoint` into optimized IR. Yet probing Mojo 1.3.0 revealed we can emit native LLVM operand bundles (`["align"(ptr, 16)]`, `["separate_storage"(p1, p2)]`, `["nonnull"(ptr)]`) directly from pure Mojo via `__mlir_op.\`llvm.intr.assume\``!

## Decisions

1. **Two-Stage Hybrid SMT Solver (`src/mover/smt_hybrid.py`):**
   - **Stage 1 (Fast `BitVec(64)`, 500 ms budget):** Exact 64-bit two's-complement bitvector solving handles all linear arithmetic, bitwise ops (`(d & (d - 1)) == 0`), shifts, and signed overflow counterexamples (`INT64_MAX + 1`) in <10 ms.
   - **Stage 2 (Non-Circular Overflow-Guarded `Int` Fallback, triggered only when Stage 1 returns `unknown`):**
     - Translates 64-bit `BitVec` arithmetic into mathematical `Int` with explicit signed 64-bit bounds `[-2^63, 2^63 - 1]` on every variable and every arithmetic sub-expression (`add`, `sub`, `mul`, `neg`).
     - **Non-circularity rule (critical soundness invariant):** Proves no-overflow of every goal/assumption arithmetic op using **ONLY arithmetic-free atomic assumptions** (such as `0 <= rows <= 1_000_000`), never circularly using a potentially-wrapped compound assumption like `rows * stride <= len(buf)` to prove its own non-overflow.
     - Untranslatable or unprovably-overflow-free assumptions (e.g., irrelevant pointer bitmasks or `sdiv` facts) may be soundly dropped when proving `PROVEN` (strictly stronger proof from fewer assumptions); if any assumption was dropped, we conservatively return `UNKNOWN` instead of `FAILED`.
2. **Sound Post-Dominator Diamond Collapsing (`_compute_ipdom` in `src/mover/prover.py`):**
   - Inside loop bodies, any conditional diamond `B -> R -> ipdom(B)` whose interior region `R` contains zero `mover` contracts, zero user calls, zero child loops, zero exits, and zero `PhiInst` dependencies in `ipdom(B)` is collapsed in $O(1)$ directly to `ipdom(B)`.
   - Cuts nested 2D kernel verification time from >30s timeout to <2s while remaining 100% sound.
3. **Address + Provenance Pointer Model & Native LLVM Operand Bundles (`mojo/mover/contracts.mojo`):**
   - Every pointer SSA value carries `(addr: BitVec(64), base_id: BitVec(64))`, propagated cleanly across `getelementptr` (`addr' = addr + idx * elem_bytes`, `base_id' = base_id`) and `Span` (`extractvalue` / `insertvalue` field 0).
   - In `MOVER_MODE=assume`, verified `requires_aligned` / `prove_aligned` / `axiom_aligned`, `*_nonnull`, and `*_disjoint` emit native LLVM operand bundles (`["align"]`, `["nonnull"]`, `["separate_storage"]`) via `__mlir_op.\`llvm.intr.assume\``, upgrading downstream SIMD loads/stores to `align 16` with zero `ptrtoint` overhead and hoisting loop-invariant loads across stores.

## Consequences

- Real 2D/3D neural-network kernels (`RMSNorm`, `Softmax`, `RoPE`, `MatMul`) verify cleanly in seconds with zero manual loop invariants.
- Phase 0 Pitfall 2 (boolean pointer alignment failure) is **already solved** in Phase 1.5 without requiring a Mojo compiler fork.
- Phase 2 compiler-fork work can focus narrowly on the remaining true backend gaps (such as Phase 0 Pitfall 1: preserving `memory(none)` on pure helper functions so caller LICM is not blocked by `@llvm.assume`).
