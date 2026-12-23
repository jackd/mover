# Project Goals & Scope

## Vision

Enable Mojo developers—especially neural-network kernel authors working in MAX—to declare runtime contracts (`requires`, `ensures`, loop invariants, alignment/aliasing guarantees), prove them automatically before compilation, and safely emit compiler hints that deliver measurable runtime speedups without risking silent undefined behavior.

## The Problem We Are Solving

1. **Mojo already nails compile-time contracts.** Features like `where` clauses and `comptime assert` catch invalid compile-time parameters (`Int` sizes, types, traits) with zero runtime cost. We must **not** reinvent these.
2. **Runtime values still block optimizations.** Real ML workloads have runtime shapes (batch size, sequence length, dynamic strides in `TileTensor`, runtime pointer addresses). Without guarantees on those values, the compiler must generate conservative code:
   - Scalar fallback loops instead of wide vectorized loads/stores (e.g., 128-bit GPU vector loads).
   - Redundant bounds checks and tail-handling branches inside hot loops.
   - Expensive general integer division/modulo instead of bit-shifts and masks.
   - Conservative memory-aliasing assumptions that prevent reordering or keeping values in registers.
3. **Unverified `assume(...)` is a footgun.** Mojo exposes `assume(...)` (lowering to LLVM's `@llvm.assume`), which tells the optimizer to trust a condition unconditionally. If a caller or refactor violates that condition, the compiler can silently miscompile the program (undefined behavior).

## Inspiration vs. Constraints

- **Inspired by [Rattle](https://rattlelang.net/):** Rattle demonstrates how static `requires`/`ensures` contracts can eliminate runtime checks safely, and how explicit tracking of unproved "axioms" keeps trust boundaries auditable.
- **No imposed design constraints:** Rattle is a standalone dependently-typed language with an interactive proof assistant. `mover` targets **existing Mojo code** and aims for **automated verification** focused on the properties that actually matter for compiler optimization.

## Primary Target Use Case

- **Language-level tool:** The verification mechanism and contract syntax should target Mojo generally, not be hardcoded to one framework.
- **MAX kernels as the proving ground:** To demonstrate real-world value, we intend to evaluate `mover` on a fork of MAX kernels—ideally with minimal, non-invasive annotations—and, if needed, add target-specific lowering rules where CPU/GPU backends do not fully exploit emitted hints.

## Explicit Non-Goals (For Now)

- **Not replacing Mojo's compile-time checks** (`where`, `comptime assert`).
- **Not verifying floating-point numerical accuracy** (e.g., proving softmax error bounds in FP16/BF16). Our initial domain is integer/index arithmetic, value ranges, divisibility, alignment, non-nullability, pointer bounds, and memory disjointness.
- **Not building a full general-purpose theorem prover** requiring manual proof scripts for routine kernel code.
- **Not guaranteeing full memory safety or termination** of arbitrary Mojo programs (unlike Rattle's `#[total]`).

## Success Criteria

We will consider this prototype successful when we can demonstrate:

1. **Empirical hint payoff (Phase 0):** Reproducible Mojo kernel microbenchmarks where compiler hints measurably improve generated IR/assembly and execution speed on real hardware.
2. **Sound automated verification (Phase 1):** An end-to-end prototype that checks runtime `requires`/`ensures` contracts, rejects invalid or unprovable contracts with clear counterexamples, explicitly reports all trust-boundary axioms, and emits compiler hints *only* for proven facts.
3. **Backend effectiveness (Phase 2):** Proven facts lower cleanly into backend-friendly hints (e.g., LLVM operand bundles / IR attributes, not just naive boolean `llvm.assume`), verified by inspecting generated IR and assembly.
4. **Real kernel impact (Phase 3):** At least 2–4 real MAX kernels annotated with minimal diffs, verified cleanly, with documented trust boundaries and measurable speedups (or concrete, documented findings on where compiler lowering improvements are needed).
