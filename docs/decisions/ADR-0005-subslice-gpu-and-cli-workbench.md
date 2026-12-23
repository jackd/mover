# ADR-0005: Sub-Slice Disjointness, Static Hint Lints, Stratified Overflow Promotion, and Strict CI Workbench

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

After Phase 1.5 established core 2D/3D neural-network kernel verification (`RMSNorm`, `Softmax`, `RoPE`, `MatMul`) and native LLVM operand bundles (`ADR-0004`), pushing `mover` toward real MAX transformer kernels (`TileView2D` fused SwiGLU, 4-loop Multi-Head Attention `Q @ K^T`, and upcoming GPU kernels) exposed four practical gaps:

1. **Same-buffer sub-slice aliasing:** Transformer kernels frequently split a single contiguous tensor into two views (for example, a fused `[rows, 2 * d]` gate/up SwiGLU projection split into `gate = row[0:d]` and `up = row[d:2*d]`). Requiring a trusted `axiom_disjoint` for two views into the *same* allocation defeats the point of formal verification—disjointness is a pure integer interval fact!
2. **Derived bounds in hybrid SMT (`smt_hybrid.py`):** In fused projections, contracts naturally write derived equalities like `fused.cols == 2 * d and fused.cols <= fused.stride`. Single-pass non-circular overflow checking rejected `r * fused.stride` because `fused.stride >= 0` was only implied *after* promoting `fused.cols == 2 * d`. Similarly, kernels mixing 2D/3D multiplication with constant division/modulo/shifts (`d // 2`, `d % 2`, `d << 2`, `d >> 1`) needed exact sign-guarded `Int` translations.
3. **Compiler-hint hazard visibility (`DIVERGENT_ASSUME` and `PURE_FN_ASSUME`):**
   - On GPU targets (NVPTX / AMDGPU), emitting `@llvm.assume` on a thread-divergent condition or inside a divergent branch can interfere with CFG structurization and warp uniformity analyses.
   - Empirically on Mojo 1.3.0 / LLVM 20 (Phase 0 Pitfall 1), emitting `@llvm.assume` inside a pure non-inlined value-returning helper degrades `memory(none)` to `memory(inaccessiblemem: write)`, blocking caller-side dead-call elimination (4 ARM64 instructions with 0 calls vs. 7 instructions + an uneliminable `bl` call) and speculative hoisting.
4. **Loop-function composition and CI ergonomics:** Real kernel helpers often contain loops and return a bounded index or count (e.g., `ensures(count >= 0 and count <= n)`), and teams adopting `mover` in CI need both an automated assembly diff workbench (`mover diff`) and strict policy gates (`--forbid-axioms`, `--deny-warnings`).

## Decision

1. **Zero-axiom sub-slice interval disjointness (`requires_disjoint_slices`, `prove_disjoint_slices`):**
   - Extend pointer tracking in `src/mover/prover.py` from `(addr, base_id)` to `(addr, base_id, relative_byte_offset)` across `getelementptr` offsets and `Span` struct copies.
   - Prove disjointness whenever either base allocations differ (`base_a != base_b`), either slice is empty (`len == 0`), or the signed 64-bit byte intervals `[off_a, off_a + len_a * elem_bytes_a)` and `[off_b, off_b + len_b * elem_bytes_b)` do not wrap and do not overlap (`end_a <= off_b or end_b <= off_a`).
2. **Stratified non-circular fixed-point promotion + sign-guarded `sdiv`/`srem`/`shl`/`ashr`/`lshr` in `src/mover/smt_hybrid.py`:**
   - Promote compound assumptions inductively in strata: starting from arithmetic-free atomic bounds $B_0$, promote a compound assumption $a$ to $B_{k+1}$ *only* if $B_k$ proves all arithmetic inside $a$ stays within signed 64-bit bounds `[INT64_MIN, INT64_MAX]`. Circular assumptions (e.g. unbounded `rows * stride <= cap`) can never prove their own non-overflow and remain soundly dropped.
   - Translate `sdiv`/`srem` by positive constants and `ashr`/`lshr` by constants `0..62` *only* when the dividend is provably non-negative (`x >= 0`), where trunc-toward-zero BV64 matches Euclidean Z3 `Int` identically.
   - Stress-test the translator with randomized differential soundness fuzzing (`tests/test_soundness_fuzz.py`) against exact 64-bit two's-complement semantics.
3. **Loop-exit invariant propagation & interprocedural `ensures` for loop functions:**
   - Auto-infer Z3-verified loop upper bounds (`i <= limit`), yielding exact exit equalities (`i == limit`) on loop exit (`Not(i < limit)`).
   - Promote explicit `mover.invariant(...)` formulas to the post-loop exit path *only* when Z3 proves they hold unconditionally at the loop header (both on 0-iteration entry without the loop guard and on the final exiting backedge).
   - Export verified `ensures(...)` summaries from loop-bearing functions by soundly havocing loop-body definitions before walking post-loop return paths.
4. **Static compiler-hint hazard lints & strict CI workbench (`mover diff`, `--forbid-axioms`, `--deny-warnings`):**
   - Add `mojo/mover/gpu.mojo` (`gpu_launch_bounds`, `mark_divergent`) and `src/mover/divergence.py` (`[WARN: DIVERGENT_ASSUME]`) tracking both explicit divergence markers and hardware NVPTX/AMDGPU thread-ID intrinsics across data and post-dominator control dependence.
   - Add `src/mover/lints.py` (`[WARN: PURE_FN_ASSUME]`) warning on pure non-inlined value-returning helpers that emit `@llvm.assume` (recommending `@always_inline` or hoisting hints to callers).
   - Add `mover diff` (`src/mover/diff.py`) for one-command verified assembly diffing (`MOVER_MODE=off` vs. `MOVER_MODE=assume`) and `--forbid-axioms` / `--deny-warnings` strict CI policy flags across `verify`, `build`, and `diff`.

## Consequences

- **Positive:**
  - `TileView2D` fused SwiGLU verifies `prove_disjoint_slices(gate, up)` with **zero axioms** on the split itself, while cutting kernel instructions by 13.5% and inner-loop branches from 6 to 3.
  - 4-level nested loop Multi-Head Attention `QK^T` (`mha_qk_scores_kernel`) verifies automatically with zero manual loop invariants and runs **1.39x faster** on Apple M4 (`-O3`).
  - Zero-axiom math/index libraries can enforce `--forbid-axioms --deny-warnings` in CI so accidental axioms or compiler-hint hazards fail the build immediately.
  - GPU kernel verification primitives and warp-divergence linting are ready ahead of remote NVIDIA GPU benchmarking.
- **Trade-offs / Follow-up:**
  - `PURE_FN_ASSUME` is a diagnostic/workaround on stock Mojo; eliminating the underlying `memory(inaccessiblemem: write)` downgrade for `@no_inline` pure helpers still belongs in Phase 2 (native MLIR attribute lowering).
  - Real PTX register-pressure and GPU wall-clock measurements still require running `benchmarks/gpu_kernels/README.md` on a remote NVIDIA GPU host with `max` installed.
