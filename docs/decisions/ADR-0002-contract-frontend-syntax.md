# ADR-0002: Pure-Mojo Contract Markers as Primary Surface (with Optional Comment Desugaring)

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

`mover` needs a way for Mojo developers (and AI agents) to write runtime contracts (`requires`, `ensures`, `axiom`, and later pointer/tensor invariants) on Mojo functions. We compared two main approaches in [Research Note 01](../research/01-landscape-and-design.md):

1. **Pure-Mojo library markers** (e.g., `mover.requires(n > 0 and n % width == 0)`, `mover.ensures(ret >= 0)`, `mover.axiom(cond, "reason")`).
2. **Structured comments** (e.g., `# @requires n > 0`), either parsed directly by a custom frontend or desugared into Mojo markers before compilation.

Our long-term north star is idiomatic ergonomics suitable for upstream Mojo/MAX adoption, while still keeping diffs clean if we annotate a MAX fork in Phase 3.

## Decision

1. **Primary frontend: Pure-Mojo library markers (`mover.*`).**
   - Contracts are written as normal Mojo expressions inside a tiny `mover` module.
   - Mojo's own parser, name resolver, typechecker, and `comptime` elaborator validate every contract—eliminating the need to maintain a custom Mojo parser and giving first-class support for `comptime` parameters and `TileTensor` expressions.
   - Compile-time modes supported by the same markers:
     - **Unverified / release:** zero-cost no-op.
     - **Debug testing (`-D MOVER_DEBUG_ASSERT`):** lowers to `debug_assert(...)` to catch bad specs during ordinary test runs.
     - **Verification extraction:** lowers to recognizable IR marker calls preserved past elaboration for the `mover` verifier.
     - **Verified hint emission:** lowers *only* proven facts into sound compiler hints (`assume`, LLVM operand bundles, IR attributes).
2. **Phase 1–2 expressiveness focus:** Prioritize **scalar/index `requires` and `ensures`** (value ranges, divisibility, non-zero, overflow safety) first. Pointer alignment/disjointness and quantified tensor properties (`forall`) can be added incrementally once the core prover is rock-solid (and will still be benchmarked in Phase 0 to measure their payoff).
3. **Optional future adapter for MAX forks:** If adding a `mover` dependency to `BUILD.bazel` in a MAX fork becomes noisy in Phase 3, a thin comment-to-marker desugaring preprocessor (`# @requires ...` → `mover.requires(...)`) can sit *on top* of the exact same pure-Mojo backend markers without duplicating any parser or verifier logic.

## Consequences

- **Pros:** Native IDE highlighting/typechecking, automatic `comptime` resolution, optional `debug_assert` testing mode, and one unified internal IR marker contract.
- **Trade-offs:** Postconditions (`ensures`) on functions with multiple return paths require either wrapping return values (`return mover.ensuring(val, val >= 0)`) or structuring a single return; if that ergonomics gap becomes painful in real MAX kernels, we can revisit a small desugaring preprocessor or upstream Mojo decorator/syntax proposal.
