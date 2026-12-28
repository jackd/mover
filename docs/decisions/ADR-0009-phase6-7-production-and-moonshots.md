# ADR-0009: Phases 6 & 7 — Verbatim Production MAX Audit, IR Hardening, and Empirically Kill-Switched GPU Moonshots

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

By the end of Phase 5, `mover` verified standalone and adapted MAX kernels with zero-axiom host→GPU launch proofs, verified Mojo intrinsics, bank-conflict proofs, divergent-barrier checks, and incremental Z3 caching. Two open questions remained:
1. **Phase 6 (Production MAX Reality Check):** Do `mover`'s IR parser, float analyzer, and prover handle *verbatim* production MAX kernels instantiated from `.mojoc` packages (including `BFloat16`/`Float16` packed loads, `i128` 16-byte accesses, multi-level `LayoutTensor`/`TileTensor` descriptors, and tiny stdlib wrapper functions), and do minimal-diff verified patches produce measurable speedups on live NVIDIA GPUs?
2. **Phase 7 (High-Payoff GPU Moonshots):** Which of five ambitious GPU capabilities—shared-memory swizzle synthesis (`7.1`), automatic kernel multi-versioning (`7.2`), static shared-memory data-race proofs (`7.3`), closed-loop proof-guided GPU auto-tuning (`7.4`), and Tensor-Core/TMA layout proofs (`7.5`)—justify their engineering complexity under strict empirical kill-switches?

Hard Constraints #3 (*Soundness over convenience*) and #5 (*Measure before building*), plus the user's explicit anti-bloat directive (*"I don't want excessive feature bloat - I do want a clean, elegant, focused implementation"*), required us to measure every moonshot honestly and narrow or pivot any component that tripped its kill-switch.

## Options Considered

1. **Unconstrained synthesis & IR-level transformations everywhere:**
   - Use full ∀∃ Z3 CEGIS for swizzle synthesis (`7.1`), clone LLVM IR basic blocks/PHIs for multi-versioning (`7.2`), reconstruct Tensor-Core fragments purely from flattened LLVM IR (`7.5`), and ship static PTX ranking as an unconditional auto-selector (`7.4`).
   - *Cons:* Fragile on real Mojo/MAX IR, prone to Z3 timeouts on non-power-of-2 tiles, loses Modular's native KGEN register promotion, and over-promises static GPU performance prediction.
2. **Focused, empirically gated architectures with explicit kill-switches (Selected):**
   - Harden core IR/FP/prover passes directly for real verbatim MAX `.nvptx.ll` patterns (`Phase 6B`), validate minimal-diff patches on live GPU (`Phase 6C`), and apply each Phase 7 kill-switch transparently based on measured offline Z3 and live Colab Tesla T4 (`sm_75`) data.

## Decision

We adopt the following architectural decisions across Phases 6 and 7:

1. **Phase 6 Verbatim MAX Audit & IR Hardening:**
   - Keep zero upstream `modular/modular` C++ modifications. Instantiate verbatim MAX `.mojoc` kernels via thin harnesses in `benchmarks/upstream_max_audit/` and scan emitted PTX/LLVM IR with `scan_opportunities.py`.
   - Extend `fp_analysis.py`, `llvm_parser.py`, `prover.py`, `ir_lower.py`, and `mojo/mover/contracts.mojo` for BF16/FP16 packed `bitcast` tracking, NVPTX BF16/FP16 intrinsics, `"i128"` / multi-index GEP / multi-level `extractvalue` tracing, `128`-byte alignment upgrades, and fail-closed pure stdlib wrapper summaries.
   - Validate top minimal-diff patches on live Colab Tesla T4 (`sm_75`), documented in [Research Note 11](../research/11-phase6-verbatim-max-audit.md) (`1.23x–5.45x` speedups, `0.0` `max_abs_diff`).

2. **Moonshot 7.1 (`mover synth-swizzle`) — Lock to Finite Verified Template Search:**
   - Finite verified CuTe `Swizzle<B,M,S>` + minimal row padding (`< 200` candidates ordered by minimum smem overhead, verified in Z3 `QF_BV`) solves the 6-tile benchmark in **`0.602 s`** (`0.0%` smem overhead), passing the `< 10 s` kill-switch by 16×. Unconstrained CEGIS is intentionally omitted to avoid bloat and timeouts.

3. **Moonshot 7.2 (`mover multiversion`) — Pure-Mojo Source-Level Cloning with Honest Scope:**
   - Clone at the Mojo source level (never LLVM IR) using pure-Mojo `prove_aligned` / `prove` / `requires` contracts gated by `mover verify --forbid-axioms --deny-warnings` (0 axioms, 0 warnings).
   - Live Tesla T4 validation showed **1.73x–5.73x** aligned speedups with `0` spills and `<= 9.52%` register growth across `rmsnorm`/`softmax`/`rope`, passing `2/3` full kill-switches (`rmsnorm` `-1.00%`, `softmax` `+1.57%`, `rope` `+6.27%` odd-shape fallback overhead vs `5%` threshold). We keep `mover multiversion` and document host-side dispatch as the preferred alternative when odd shapes are hot on very short kernels.

4. **Moonshot 7.3 (`prove_race_free`) — Full 3D CTA Barrier-Phase Verification:**
   - Verify-only contract (`emits_assume=False`, zero `@llvm.assume`) using uniform CTA barrier phase partitioning (with loop tail→head merge when no trailing barrier separates iterations) and 2-thread 3D CTA `QF_BV` overlap queries returning `{"tid1", "tid2", "offset"}`. Passed all 3 MAX GPU kernels (`FlashAttention`, `RMSNorm`, `Softmax`) in `227–886 ms/kernel` (`< 5 s` budget).

5. **Moonshot 7.4 (`mover tune`) — Kill-Switch Triggered; Downgrade Static Pick to `advisory`:**
   - Single-verify (`verify_passes == 1`) multi-variant compilation (`native_assume` + `lower --loop-unroll {auto,disable,2,4}`) works cleanly with `ptxas --verbose` and graceful offline PTX-only fallback.
   - However, live Tesla T4 validation across all 9 MAX GPU kernels scored **`4/9`** within 5% of the empirical wall-clock winner (`4/4` on memory-bound kernels, `0/4` on compute/ILP-bound unrolled loops where static PTX instruction/local-op counts penalize beneficial unrolling, `0/1` on Softmax native scheduling)—below the `7/9` kill-switch threshold.
   - Accordingly, `TuneReport.selection_mode` is set to `"advisory"`: `mover tune` serves as a sound single-verify candidate generator and offline Pareto filter, not a blind static auto-selector.

6. **Moonshot 7.5 (`prove_mma_fragment_layout` & `prove_tma_swizzle_box`) — Pure-Mojo Coordinate Contracts:**
   - Live `sm_80` LLVM IR probing triggered the IR-only recovery kill-switch (1D GEP flattening + `[4 x ptr]` stack-array scatter-gather). We pivoted to verify-only pure-Mojo coordinate contracts (`emits_assume=False`) proven in `< 10 ms` of Z3 `QF_BV` against exact NVIDIA PTX ISA fragment formulas and Hopper TMA swizzle-box invariants.

## Consequences

- **Positive:** Every shipped Phase 6 & 7 feature is grounded in real verbatim MAX IR and measured Tesla T4 GPU data, with zero unsound shortcuts and zero dead-weight heuristics masquerading as proven optima.
- **Trade-offs:** `mover tune` requires live GPU timing to pick optimal unroll factors on compute-bound kernels; `prove_mma_fragment_layout` requires explicit coordinate assertions rather than automatic IR reverse-engineering; `mover multiversion` is best paired with host-side dispatch on tiny kernels where odd shapes dominate.
- **References:** [Research Note 11](../research/11-phase6-verbatim-max-audit.md), [Research Note 12](../research/12-phase7-moonshots-and-killswitches.md), [`benchmarks/phase7_moonshots/results_phase7_gpu.json`](../../benchmarks/phase7_moonshots/results_phase7_gpu.json).
