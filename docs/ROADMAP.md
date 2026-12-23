# Roadmap

`mover` follows a **hypothesis-driven roadmap**: prove that compiler hints deliver real speedups first (Phase 0), then build the smallest sound end-to-end verifier (Phase 1), then integrate deeply into Mojo/MLIR and MAX kernels (Phases 2–3).

---

## Phase 0: Hint-Effectiveness Study & Environment Setup

**Goal:** Empirically answer *"Which runtime assumptions actually make Mojo kernels faster, and what IR hint form (`assume(bool)` vs. LLVM operand bundles vs. IR attributes) does the backend actually exploit?"*

### Deliverables
1. **Toolchain setup** inside the repo (`uv` for Python/Z3 tooling + `pixi.toml` or documented Mojo setup) and hardware baseline notes.
2. **Microbenchmark suite (`benchmarks/phase0/`)** with 4–5 small, realistic Mojo kernels using runtime values:
   - **Divisibility & vectorization:** Dynamic-length vector loop where `n % width == 0` (eliminating scalar tail loop).
   - **Alignment:** Dynamic pointer load/store where `ptr` is 16-byte / 32-byte aligned.
   - **Bounds & branch elimination:** Indexed access / tiled loop where `0 <= idx < len` removes bounds checks or predication.
   - **Division/modulo strength reduction:** Runtime positive/multiple-of-power-of-2 index calculations (`idx // tile`, `idx % tile`).
   - **Pointer disjointness (`noalias` / `separate_storage`):** Elementwise or fused op (`out[i] = f(a[i], b[i])`) where `out` does not alias `a`/`b`.
3. **IR & Assembly study report (`docs/research/02-phase0-hint-benchmarks.md`):**
   - Diff of `--emit=llvm` and `--emit=asm` for baseline vs. `assume(bool)` vs. `__mlir_op` operand bundles.
   - Measured speedups (and honest documentation of any cases where LLVM ignores hints—these become Phase 2 lowering targets!).
4. **ADRs locking Phase 1 design:**
   - `ADR-0002`: Contract frontend syntax (Pure-Mojo markers vs. structured comments vs. hybrid).
   - `ADR-0003`: Verification IR target for Phase 1 (`--emit=llvm` vs. source AST vs. MLIR).

### Exit Criteria
- At least 2–3 benchmark patterns show clear, reproducible IR simplification and measurable speedup from runtime hints (or clearly documented lowering gaps that explain *why* not).
- Phase 1 contract syntax and IR layer are decided and recorded in ADRs.

---

## Phase 1: End-to-End Prototype Verifier (`mover` v0.1)

**Goal:** Build a small, rock-solid, end-to-end verifier that takes annotated Mojo code, proves runtime contracts with Z3, reports counterexamples on bugs, audits trusted axioms, and emits verified compiler hints.

### Scope (Intentionally Narrow & Sound)
- **Contract primitives:**
  - `requires(cond)` / `ensures(cond)` for integer/index expressions
  - `requires_aligned(ptr, bytes)`
  - `requires_disjoint(ptr_a, ptr_b)`
  - `axiom_*(..., reason)` for explicit trust boundaries
- **Supported code subset:**
  - Scalar integer & index arithmetic (exact fixed-width bitvectors for overflow soundness)
  - Conditional branches (`if`/`else`) and guard propagation
  - Simple structured `for` loops (automatic induction invariants for `range(0, n, step)`)
  - Interprocedural call verification (caller must prove callee's `requires`; caller gets to assume callee's `ensures`)
- **Conservative fallback:** Any unsupported instruction or alias pattern produces `UNKNOWN` (verification fails safely; never emits an unverified hint).

### Deliverables
1. **`mover` Mojo library** (contract markers + hint-emission mode toggle, or preprocessor if comments are chosen in ADR-0002).
2. **Verifier CLI (`mover verify <file.mojo>`):**
   - Extracts post-elaboration IR (using stock `mojo` via `--emit=llvm` or chosen IR).
   - Encodes functions & contracts into Z3 SMT queries.
   - Outputs clear pass/fail diagnostics with concrete Z3 counterexamples mapped back to Mojo source lines.
   - Emits a Rattle-style **Axiom Audit Report** listing every trusted boundary assumption.
3. **Verified hint emission (`mover build` / verified mode):**
   - Only emits compiler hints (`assume` / operand bundles) when all obligations pass.
4. **Test suite:**
   - Positive tests (valid contracts proven and hints emitted).
   - Negative / soundness tests (off-by-one bugs, integer overflow edge cases, missing alignment guards — all must be rejected with counterexamples).
   - Re-run Phase 0 benchmarks through `mover` end-to-end.

### Exit Criteria
- End-to-end pipeline verifies all Phase 0 benchmark kernels, rejects injected bugs with concrete counterexamples, prints a clean axiom audit, and reproduces the Phase 0 speedups automatically.

---

## Phase 2: MLIR Compiler Integration & Target-Specific Lowering

**Goal:** Graduate from a standalone prototype into Mojo's MLIR stack so verification operates directly on post-elaboration MLIR (`pop`/`kgen`/`llvm`) and emits optimal target-specific hints without source-to-source round-trips.

### Deliverables
1. **Modular compiler fork setup** (local checkout in gitignored `external/` or tracked patch set / submodule, built with Bazel).
2. **MLIR verification & lowering pass:**
   - Consumes `mover` contract ops in post-elaboration `kgen`/`pop` MLIR (preserving high-level structure like `TileTensor` dims where helpful).
   - Bridges to the Z3 prover (and optionally leverages MLIR's `ValueBoundsOpInterface` / `IntegerRangeAnalysis` for fast local bounds).
   - Lowers proven facts directly into the best LLVM form: operand bundles (`align`, `nonnull`, `dereferenceable`, `separate_storage`), function/load attributes, and warp-uniform GPU metadata.
3. **Target-specific lowering improvements (if needed):**
   - Address any gaps discovered in Phase 0–1 where CPU or GPU (NVPTX/AMDGPU) backends fail to exploit proven alignment, divisibility, or disjointness hints.

### Exit Criteria
- `mover` runs as part of the Mojo compilation pipeline on real GPU/CPU targets with zero source-rewrite overhead and measurably better codegen than naive boolean `assume(bool)`.

---

## Phase 3: MAX Kernel Fork & Real-World Evaluation

**Goal:** Demonstrate practical effectiveness on real MAX neural-network kernels with minimal, clean diffs.

### Deliverables
1. **Candidate kernel audit:** Identify 2–4 MAX kernels in `/max/kernels` that handle dynamic `TileTensor` shapes/strides where runtime guards, tail branches, or conservative memory ops cost performance (e.g., RMSNorm, Softmax, RoPE, elementwise/fused kernels, or dynamic-shape GEMM epilogues).
2. **Minimal-diff MAX fork:** Add only `mover` contracts and explicit entrypoint axioms (zero invasive rewrites to kernel logic).
3. **Verification + Axiom Audit + Benchmark Report:**
   - Prove internal kernel contracts automatically.
   - Publish complete axiom list (what MAX runtime / graph compiler must guarantee at kernel entry).
   - Benchmark verified-hint builds vs. stock MAX on realistic dynamic shapes and report honest numbers (both wins and limitations).

### Exit Criteria
- Reproducible benchmark report demonstrating verified compiler hints on real MAX kernels, with clear lessons learned for upstream Mojo/MAX adoption.
