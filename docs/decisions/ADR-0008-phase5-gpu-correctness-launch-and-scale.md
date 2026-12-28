# ADR-0008: Phase 5 GPU Correctness Proofs, Zero-Axiom Host→GPU Launch Checking, Verified Intrinsics, and Incremental Agent Scale

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

Through Phases 0–4, `mover` proved value, alignment, disjointness, and float-finiteness contracts for individual CPU and GPU functions and lowered them into faster code (`mover lower` and `verified_*` Mojo intrinsics). Four practical gaps remained before `mover` could protect GPU kernel authors from silent hardware bugs and scale cleanly across multi-file agent edit loops:

1. **Silent GPU correctness & performance bugs (`F19`–`F21`):** Existing Mojo/CUDA compilers do not statically reject a `barrier()` reached by only *some* threads in a warp (which deadlocks the GPU), nor do they check whether a shared-memory XOR swizzle actually avoids 32-bank collisions or whether Hopper/Blackwell (`sm_90a`/`sm_100`) async-copy (`cp.async` / TMA) ping-pong buffers are aligned and non-overlapping.
2. **Trust gap at the Host → GPU launch boundary (`F22`–`F23`):** Every Phase 3–4 GPU kernel still needed boundary assumptions (`# @gpu_launch_bounds` and entrypoint `requires`) because `mover` verified the GPU kernel in isolation from the host `DeviceContext.enqueue_function[kernel](..., grid_dim=..., block_dim=...)` call that launches it. And kernels handling dynamic shapes still needed a clean zero-axiom pattern for runtime fast-path multi-versioning.
3. **Bounds checks & multi-function kernels (`F24`–`F25`):** `verified_load` / `verified_store` handled alignment, but checked `Span` / `Pointer` indexing and unreachable error branches still lacked native `mojo build -O3` intrinsics (`verified_inbounds_*`, `verified_unreachable`). Meanwhile, splitting a kernel into `@no_inline` helpers lost pointer alignment/disjointness and float finiteness across function calls.
4. **Iterative agent latency & repo-wide visibility (`F26`–`F28`):** Re-proving unchanged functions with Z3 on every edit slowed down AI-agent edit loops; failed obligations lacked machine-parseable candidate fixes; and CI had no single read-only command to audit a directory of Mojo kernels for verification status, remaining axioms, and top optimization opportunities.

## Options Considered

1. **Separate standalone linters/tools for GPU bugs, launch checking, and repo auditing:**
   - *Pros:* Smaller individual modules.
   - *Cons:* Forces repeated `mojo build --emit llvm -g1` compilations and duplicates LLVM IR parsing, pointer modeling, and Z3 reasoning.
2. **Extend `mover`'s unified VIR + Z3 + abstract-interpretation pipeline with targeted, sound analyses (`F19`–`F28`) (Chosen):**
   - *Pros:* Reuses the exact same LLVM 22 IR, `ptr addrspace(3)` address model, 7-state IEEE-754 float lattice, and single-pass `verify_module` pipeline; keeps zero-dependency `--comments` parity everywhere; respects anti-bloat non-goals (no `inbounds`/`nsw`/`nuw` lowering pass, no general nonlinear invariant synthesis, no legacy LLVM shims).
   - *Cons:* Requires careful cache-key soundness and fail-closed cross-function propagation so optimizations never weaken proofs.

## Decision

We adopt five tightly scoped architectural mechanisms across Phase 5:

1. **Coupled `div_vars` ↔ `div_blocks` Divergent-Barrier Detection & 2-Thread QF_BV Bank-Conflict Proofs (`F19`–`F21`):**
   - In `src/mover/divergence.py`, run a coupled fixed-point over thread-varying values (`div_vars`) and thread-divergent basic blocks (`div_blocks`), tainting `PhiInst` results whose incoming blocks are divergent. Any NVVM/AMDGPU barrier (`llvm.nvvm.barrier.*`, `bar.warp.sync`, `amdgcn.s.barrier`, or inline PTX `bar.sync`/`barrier.sync`) inside a divergent block fails verification with `ObligationResult(kind="divergent_barrier", status="FAILED", detail="[ERROR: DIVERGENT_BARRIER] ...")`. In 2D/3D CTAs, `tid.x // 32` is only treated as warp-uniform when `bdim.x % 32 == 0` holds along the entry post-dominator chain.
   - For `prove_bank_conflict_free[access_bytes=4, num_banks=32, warp_size=32](p)` (and `# @prove_bank_conflict_free`), clone the symbolic `ptr addrspace(3)` byte-offset formula for two threads `tid1 <u tid2` in the same warp transaction group and ask Z3 whether their accessed 4-byte bank sets overlap (`SAT` → explicit `{"tid1", "tid2", "bank"}` counterexample; `UNSAT` → `PROVEN`):
     ```mojo
     var bank_swz = tid & 7  # 8-way XOR swizzle on 16-byte (4-bank) vectors
     var smem_idx = tid * head_dim + ((c ^ bank_swz) * 4)
     # @prove_bank_conflict_free[16](k_smem.unsafe_offset(smem_idx))  # PROVEN
     ```
   - Extend `requires_aligned`/`prove_aligned`/`axiom_aligned` to accept `AddressSpace.global`/`AddressSpace.shared` (`_as1`/`_as3`) and extend `requires_disjoint_slices`/`prove_disjoint_slices` to 4-argument `(p1, len1, p2, len2)` slices so Hopper/Blackwell (`sm_90a`/`sm_100`) 16B `cp.async.cg`, 128B TMA alignment, and multi-stage ping-pong shared-memory non-overlap verify natively.

2. **Zero-Axiom Host → GPU Launch Checking & Runtime Fast-Path Multi-Versioning (`F22`–`F23`):**
   - Tag GPU kernels with `VIRFunction.is_gpu_kernel = True` (`ptx_kernel` / `amdgpu_kernel` calling convention) and assert hardware ISA sreg invariants automatically (`0 <= tid < ntid`, `0 <= ctaid < nctaid`, `1 <= ntid <= 1024`, `1 <= nctaid <= 2^31 - 1`) with **0 axioms**.
   - Model `LegacyDeviceContext::enqueue_create_buffer` return pointers as fresh, non-null, 256-byte-aligned, pairwise-disjoint device buffers.
   - At host `_load_function` + `_enqueue_packed_checked` call sites, unpack `dense_args_addrs`, `grid_dim`, and `block_dim` (1D/2D/3D) and prove every target GPU kernel's scalar, alignment, disjointness, float, and launch-dim `requires*` as `call_requires`, marking the kernel as called so end-to-end programs pass `--forbid-axioms --deny-warnings` with **0 axioms and 0 entrypoint preconditions**.
   - Support runtime multi-versioning (`if Int(p) % 16 == 0 and cols % 4 == 0: ... else: ...`) so Z3 proves `verified_*` intrinsics in the fast branch with 0 axioms while keeping a safe unaligned fallback.

3. **Verified Mojo-Level Bounds/Unreachable Intrinsics & Interprocedural Pointer/Float Summaries (`F24`–`F25`):**
   - Add `verified_inbounds_load`, `verified_inbounds_store` (`Span` and `(Pointer, length, idx)` across generic and `AddressSpace.shared`), and `verified_unreachable()` in `mojo/mover/contracts.mojo`. In `verify` mode, `verified_*` intrinsics emit verify-only markers (`__mover_prove_noassume` / `__mover_unreachable`) that Z3 proves without triggering false `DIVERGENT_ASSUME` / `PURE_FN_ASSUME` warnings; in `assume` mode, they compile to unchecked loads/stores or `assume(False)` directly inside stock `mojo build -O3`.
   - Propagate `ensures_aligned[align]`, `ensures_disjoint`, and `ensures_isfinite`/`positive`/`nonneg` (both pure-Mojo and body/signature `# @ensures_*`) across `@no_inline` helper boundaries in `prover.py` and `fp_analysis.py`, strictly fail-closed (summaries are only exported when the callee's own `ensures` are `PROVEN` and the caller satisfies every callee `requires`).

4. **Function-Level Incremental Z3 Cache (`F26`, `src/mover/cache.py`):**
   - Store per-function results in `.mover-cache/z3_cache/v1/` keyed by a SHA-256 hash of schema/mover/Z3 versions, prover options, relative-line-normalized `VIRFunction`, `mojo_param_names`, shared-memory globals, and transitive callee VIR + summaries.
   - On cache hit, replay all verification side effects (`obligations`, `axioms`, `proven_facts`, `called_functions`, `ensures_verified`, `fp_ensures`) with exact per-file relative line remapping (`compute_fn_file_bases`), strict JSON type validation (rejecting corrupt entries fail-closed), and `--no-cache` / `--cache-dir` controls.

5. **Structured `candidate_preconditions` & Repo-Wide `mover audit` (`F27`–`F28`):**
   - Attach `candidate_preconditions` (`contract_mojo`, `contract_comment`, `category`, `confidence`, `rationale`) to every failed/unknown obligation in `diagnostics.py` (`[]` on `PROVEN`, never emitting `axiom`).
   - Add strictly read-only `mover audit <path>` (`src/mover/audit.py`) to run single-pass verification + contract suggestion across a directory, aggregating pass/fail counts, axioms by file, cache stats, and top suggestions in human or `--json` format.

## Consequences

- **Positive:** `mover` now catches real GPU deadlocks (`[ERROR: DIVERGENT_BARRIER]`) and shared-memory bank collisions statically with concrete counterexamples, proves `benchmarks/max_kernels/max_gpu_rmsnorm_host_launch.mojo` from host `main()` through `sm_80` PTX with **0 axioms and 0 warnings**, and cuts repeat verification time during agent edit loops via `.mover-cache/z3_cache/v1/`.
- **Positive:** All Phase 5 analyses fail closed: unmapped/corrupt cache entries trigger a fresh Z3 run, unverified callee summaries are never propagated, and missing FP call arguments emit `FAILED`/`UNKNOWN` rather than being dropped.
- **Trade-off:** Live GPU hardware execution benchmarks for the new Phase 5 kernels are deferred until GPU hardware is attached; all NVPTX codegen (`sm_75`/`sm_80`/`sm_90a`/`sm_100`) and local LLVM 22 / Z3 proofs are verified locally without a GPU.
