# ADR-0007: Phase 2A Native Execution, Per-Instruction Div/Rem & Alias Lowering, and Agent DX

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

In [ADR-0006](ADR-0006-phase2-verified-ir-lowering.md), we introduced Phase 2A (`mover lower`), which rewrote verified LLVM IR directly (pure-helper `range` attributes, automatic `align 16` upgrades, and direct constant branch folding) and emitted `.ll` or `.s`/`.ptx` files. However, four practical gaps remained before `mover lower` could serve as an end-to-end build and agent-optimization tool:

1. **No runnable CPU binaries from `mover lower`**: Users could only emit `.ll` or `.s`/`.ptx`, so they could not benchmark or run Phase 2A lowered CPU kernels directly against stock `mojo build -O3` or Phase 1 `mover build`.
2. **Remaining `@llvm.assume` reliance for division/modulo and pointer aliasing**: Signed division (`sdiv`/`srem`) and disjointness (`requires_disjoint`, `prove_disjoint_slices`) still relied on `@llvm.assume` intrinsics or operand bundles, which can interfere with pure functions or trigger LLVM's `LoopIdiomRecognize` pass to replace an inline AVX-512 copy loop with `callq memcpy@PLT` (Pitfall 4, documented in Research Note 07).
3. **2-way diff only (`Off` vs. `Assume`)**: `mover diff` could not show the incremental codegen improvement of Phase 2A `Lower` over Phase 1 `Assume` (including `call` counts for `memcpy@PLT` and NVPTX `ld/st.global.v4` vs. 1-byte `b8` ops).
4. **Agent ergonomics**: AI agents running `mover` in a closed loop needed guaranteed valid `--json` output even on `exit 2` errors, actionable failure diagnostics (minimal counterexamples, callee `requires` locations, `unknown_reason`, repair hints), fail-closed `--comments` validation, and a concise `mover-usage` skill.

## Options Considered

1. **Wait for Phase 2B (`modular/modular` C++ compiler fork) for native execution and div/rem lowering**:
   - *Pros:* Avoids linking lowered object files against `libKGENCompilerRTShared.so` externally.
   - *Cons:* Requires a high-memory LLVM/MLIR build host and blocks measuring real CPU runtime speedups and Pitfall 4 elimination today.
2. **Complete Phase 2A end-to-end on stock `mojo 1.3.0` + `llvm-20` + `clang` (Chosen)**:
   - *Pros:* Works out of the box on any Linux/macOS host via `uv sync`; proves every IR rewrite against real execution parity and live 3-way benchmarks before porting to C++.
   - *Cons:* Requires maintaining the small LLVM 22 → LLVM 20 syntax compatibility shim in `src/mover/ir_lower.py`.

## Decision

We extend Phase 2A and the CLI workbench with four cohesive capabilities:

1. **Native Artifact Emission (`mover lower --emit {llvm,asm,object,obj,shared-lib,exe}`)**:
   - After Z3 verification passes and `opt-20 -passes=verify` validates the lowered IR, `mover lower` optimizes with `opt-20 -O<N>`, compiles to relocatable object code with `llc-20 -filetype=obj`, and links executables (`--emit exe`) or shared libraries (`--emit shared-lib`) via `clang` against Modular's runtime (`libKGENCompilerRTShared.so` discovered via `Path(sys.prefix)` / `importlib.util.find_spec("modular")`).
   - Refuses to write any output artifact and exits `1` on any failed/unknown obligation or policy violation (`--forbid-axioms`, `--deny-warnings`).
2. **Per-Instruction Div/Rem, Aliasing Lowering & Pitfall 4 Fix**:
   - Export path-intersected `div_rem_rewrites`, `param_noalias`, and `disjoint_slice_scopes` in `ProvenFunctionFacts` (`src/mover/prover.py`).
   - Rewrite `sdiv`/`srem` directly in `src/mover/ir_lower.py` (`sdiv` → `udiv`[`exact`] or `llvm.cttz.i64` + `lshr`; `srem` → `urem` or `and (d - 1)`) with zero `@llvm.assume` calls:
     ```llvm
     ; Before (unverified signed division):
     %q = sdiv i64 %n, 4
     ; After (Z3 proved n >= 0 and n % 4 == 0):
     %q = lshr exact i64 %n, 2
     ```
   - Attach LLVM `noalias` parameter attributes and scoped `!alias.scope` / `!noalias` metadata for proven disjoint sub-slices.
   - Attach `"no-builtin-memcpy"` on lowered functions so `opt-20 -O3` preserves inline vectorized copy loops instead of emitting `callq memcpy@PLT` (Pitfall 4).
   - Filter suppressed `DIVERGENT_ASSUME` warnings in `lower_verified` when `ir_lower.py` emits zero divergent `@llvm.assume` calls.
3. **3-Way `mover diff --lower` Workbench**:
   - Compares `Off -> Assume -> Lower` side-by-side and reports `call_insns`, `v4_mem_insns` (128-bit GPU vector ops), and `byte_mem_insns` (1-byte GPU scalar ops) alongside `lower_stats`.
4. **Bulletproof Agent DX (`--json` + `mover-usage` Skill)**:
   - Guarantee valid JSON on `stdout` across all exit codes (`0`, `1`, and `2` error envelope `{"ok": false, "passed": false, "error": {"type": ..., "message": ...}}`), enrich obligations with `loc`, `snippet`, `counterexample`, `callee_requires_location`, `unknown_reason`, and `hint`, and ship `.agents/skills/mover-usage/SKILL.md`.

## Consequences

- **Positive:** Developers and AI agents can now verify, 3-way diff, compile, and run native Phase 2A executables (`mover lower --emit exe`) on real upstream MAX kernels with bit-exact numerical parity checks and zero Pitfall 4 `memcpy@PLT` regressions.
- **Positive:** All 4 upstream MAX GPU kernels (`max_rms_norm_gpu_block`, `max_softmax_gpu_block`, `max_rope_gpu`, `max_gather_gpu`) lower cleanly to `sm_80` PTX with 128-bit `ld/st.global.v4.f32` vectorization, zero 1-byte `b8` ops, and direct bounds-check folding.
- **Trade-off:** External LLVM 20 lowering still requires exact binary32 float constants when lowering LLVM 22 IR through `opt-20`; Phase 2B (in-tree C++ pass inside `modular/modular`) will remove the LLVM version bridge entirely.
