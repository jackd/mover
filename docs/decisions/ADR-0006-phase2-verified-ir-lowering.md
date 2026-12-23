# ADR-0006: Phase 2 Verified LLVM IR Lowering Pass (Solving All Three Empirical Compiler Gaps)

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Phases 0–1.75 proved that `mover`'s Z3 verifier unlocks major CPU (up to 2.24x / 1.76x) and NVIDIA GPU (up to 7.90x / 4.96x / 1.68x) speedups, while isolating **three concrete compiler-level gaps** that source-level `MOVER_MODE=assume` (`@llvm.assume` calls) cannot solve on stock Mojo:

1. **Gap 1 — Pure `@no_inline` helper LICM/DCE downgrade (Phase 0 Pitfall 1):** Emitting `@llvm.assume(cond)` inside a pure `@no_inline` value-returning helper downgrades its LLVM memory effect from `memory(none)` to `memory(inaccessiblemem: write)`, blocking caller-side dead-call elimination and loop-invariant code motion (`LICM`).
2. **Gap 2 — Dynamic row-offset alignment propagation on NVPTX (Phase 1.75):** LLVM's `ValueTracking` does not propagate `["align"(base_ptr, 16)]` across a dynamic row multiply `base_ptr + r * cols` even given `assume(cols % 4 == 0)`, forcing kernel authors to write manual `prove_aligned[16](row_ptr)` annotations to unlock 128-bit `ld.global.v4.b32` / `st.global.v4.b32`.
3. **Gap 3 — Multi-term bounds-check elimination without divergent `@llvm.assume` (Phase 1.75):** In `gpu_bounds_checked`, hoisting warp-uniform `prove(row_off >= 0 and row_off + cols <= cap)` is proven by Z3, yet LLVM's local `CVP`/`InstCombine` fails to eliminate `if row_off + c < cap` inside the inner loop (`1.00x`). Conversely, placing `prove(idx >= 0 and idx < cap)` inside the thread-divergent loop triggers `[WARN: DIVERGENT_ASSUME]` and **regresses** real Tesla T4 latency (`0.94x`).

We also evaluated building `modular/modular` (`//Mojo:mojo`) from C++ source via Bazel on standard developer/cloud VMs (4–8 vCPUs, 15 GiB RAM). Because `modular/modular` compiles LLVM, MLIR, Mojo, and stdlib from source with no prebuilt-compiler mode, a Bazel fork build is prohibitive as a day-one Phase 2 iteration loop—whereas stock `mojo 1.3.0 --emit llvm -g1` already emits complete, unoptimized host `.ll` and GPU sidecar `.nvptx.ll` IR compatible with standard `llvm-20` (`opt-20` / `llc-20`) after a 3-line LLVM 22→20 syntax shim (`nocreateundeforpoison`, `captures(none)` → `nocapture`, `llvm.lifetime.{start,end}.p0`).

## Options Considered

1. **Option 1 — Full `modular/modular` Bazel fork first:** Write a C++ MLIR/LLVM pass inside `Mojo/lib/Compiler/ObjectCompiler/LLVMPassesPipeline.cpp` immediately.
   - *Pros:* Native single-binary Mojo driver integration.
   - *Cons:* Multi-hour 64+ GiB RAM builds, tight coupling to internal Modular C++ APIs, slow iteration on lowering semantics.
2. **Option 2 — Two-Stage Phase 2 (Phase 2A Verified LLVM IR Lowering Pass + Phase 2B Upstream C++ Pass Design)** *(Selected)*:
   - **Phase 2A:** Extend `mover`'s prover to export structured, Z3-proven `ProvenIRFacts` (parameter/return `range` & `align`/`nonnull` attributes, per-`load`/`store` proven alignment upgrades, and per-branch proven always-true/always-false constants), then run a dedicated **Verified IR Lowering Pass** (`src/mover/ir_lower.py`) directly on `mojo --emit llvm -g1` (host `.ll` and GPU `.nvptx.ll`) before `opt-20 -O3` + `llc-20`.
   - **Phase 2B:** Once all three compiler fixes are empirically validated on x86_64 and NVPTX PTX in Phase 2A, mirror the exact pass specification into a clean C++ pass targeting `modular/modular`'s `Mojo/lib/Compiler/ObjectCompiler/LLVM/Transforms/` (alongside `SetFunctionAttributes.cpp`).

## Decision

Adopt **Option 2 (Phase 2A Verified LLVM IR Lowering Pass)** now:

1. **Zero `@llvm.assume` inside pure `@no_inline` helpers (solves Gap 1):**
   - For functions with proven parameter bounds/alignment (`requires`) or return bounds (`ensures`), attach pure LLVM IR attributes directly to the function signature (`range(i64 lo, hi)`, `align A`, `nonnull`) and strip `__mover_*` verify markers without emitting `@llvm.assume` when the function is a pure non-inlined value-returning helper.
   - LLVM's `FunctionAttrs` (`PostOrderFunctionAttrsPass`) therefore infers `memory(none)` on the helper, preserving full caller DCE and LICM while the callee still optimizes `x // 4 -> lsr/shrq` from its parameter `range` attribute!
2. **Automatic per-instruction `align` promotion on proven loads/stores (solves Gap 2):**
   - During verification, track `(base_id, base_align, byte_offset)` for every `load`/`store` pointer operand. Whenever Z3 proves `base_align >= A` and `byte_offset % A == 0` (e.g., `src_ptr + (r * cols + c) * 4` with `requires_aligned[16](src_ptr)` and `cols % 4 == 0`), record `(line/ssa, align=16)` in `ProvenIRFacts` and rewrite `align 4` → `align 16` directly on the LLVM `load`/`store` instruction.
   - NVPTX emits 128-bit `ld.global.v4.b32` / `st.global.v4.b32` **automatically without manual `prove_aligned[16](row_ptr)`**!
3. **Direct proven-branch folding without divergent `@llvm.assume` (solves Gap 3):**
   - Whenever Z3 proves a `CondBrTerm` (`br i1 %cond, label %t, label %f`) is **invariantly `true`** (or **invariantly `false`**) across all reachable executions of the verified function (including inside loops), directly rewrite `br i1 %cond, label %t, label %f` → `br label %t` (or `%f`) in the LLVM IR.
   - Eliminates `gpu_bounds_checked`'s inner bounds check cleanly with **zero `@llvm.assume` instructions** and **zero warp-divergence hazard**.
4. **Warp-uniform operand bundles & non-pure scalar assumes:**
   - For non-pure kernels where a verified `requires`/`axiom` cannot be represented purely as a parameter attribute or branch fold (e.g., `d > 0 and (d & (d - 1)) == 0`, `n % 4 == 0`, or `requires_disjoint(p1, p2)`), lower warp-uniform contracts to `@llvm.assume` or LLVM operand bundles (`["align"]`, `["separate_storage"]`, `["nonnull"]`), while suppressing divergent `@llvm.assume` emission cleanly.
5. **CLI & Pipeline Integration:**
   - Expose `mover lower <source.mojo> -o <out>` (`--emit llvm|asm`, `--target-accelerator <sm>`) so users and benchmarks can compare `MOVER_MODE=off`, Phase 1.75 `mover build` (`MOVER_MODE=assume`), and Phase 2 `mover lower` (verified IR lowering + `opt-20 -O3` + `llc-20`) side by side.

## Consequences

- **Positive:**
  - Directly solves all 3 empirically measured compiler gaps on stock `mojo 1.3.0` (both x86_64/ARM64 CPU and NVIDIA NVPTX GPU) in seconds, with zero Bazel fork overhead.
  - Every rewritten IR module is validated by `opt-20 -passes=verify` before optimization and codegen, ensuring structural IR soundness.
  - The exact `ProvenIRFacts` data contract maps 1-to-1 onto a future C++ LLVM/MLIR pass inside `modular/modular/Mojo/lib/Compiler/ObjectCompiler/LLVM/Transforms/`.
- **Trade-offs / Follow-up:**
  - Uses `opt-20` + `llc-20` (with a tiny LLVM 22→20 syntax compatibility pass) for Phase 2A optimization and assembly/PTX emission; native integration inside Mojo's bundled LLVM 22 `LLVMPassesPipeline.cpp` remains Phase 2B when building `modular/modular` on a high-memory host.
  - Care is required when folding `br i1 %cond, label %t, label %f` → `br label %t` to preserve valid SSA `phi` nodes in the dropped successor block (standard LLVM trick: rewrite `br i1 %cond` to `br i1 true` / `br i1 false` so `opt -O3`'s `SimplifyCFG` cleans up `phi` predecessors and dead blocks cleanly and soundly!).
