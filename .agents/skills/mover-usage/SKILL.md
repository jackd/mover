---
name: mover-usage
description: >-
  Use when auditing a repository, discovering contracts, verifying, diagnosing,
  diffing, lowering, synthesizing swizzles/fast-paths, or GPU-tuning Mojo and MAX
  neural-network kernels with mover (`mover audit`, `mover suggest`, `mover verify`,
  `mover diff --lower`, `mover lower --emit exe`, `mover synth-swizzle`,
  `mover multiversion`, `mover tune`) using pure-Mojo contracts or `--comments`.
---

# Using `mover` to Verify and Optimize Mojo / MAX Kernels

`mover` proves runtime contracts (`requires`, `ensures`, `prove`, alignment, bounds, pointer disjointness, GPU barrier uniformity, shared-memory bank-conflict freedom, shared-memory race freedom, Tensor-Core MMA/TMA layouts, and IEEE-754 float preconditions) with Z3 and abstract interpretation, lowering proven facts into safe compiler optimizations—without emitting unproven assumptions.

## 1. Soundness Guardrails (Read First)

- **Never silence a failed proof with an unproven `axiom`.** An `axiom` tells the verifier to trust a claim without proof. If that claim is false at runtime, the compiler can introduce silent undefined behavior (UB).
- Use `axiom` / `# @axiom` **only at genuine trust boundaries** where the invariant is enforced outside Mojo (for example: host tensor allocator 16-byte alignment, tokenizer vocabulary bounds `0 <= token_id < vocab_size`, or GPU launch bounds).
- Audit every trust boundary in CI with `--forbid-axioms` and `--deny-warnings` (or repo-wide with `mover audit <dir> --forbid-axioms --deny-warnings --json`).

## 2. Closed-Loop Agent Workflow

Follow this closed-loop workflow when working on a Mojo or MAX kernel repository:

0a. **Repo-wide read-only triage (`mover audit`)**:
    ```bash
    uv run mover audit path/to/kernels --json
    ```
    `mover audit` is strictly read-only on the target directory (compiles in isolated temp dirs, skips `.git`, `.venv`, `.mover-cache`, `tmp`, `bazel-*`, `*.desugared.mojo`), auto-detects `# @...` comment contracts per file (override with `--comments` or `--no-auto-comments`), shares the incremental Z3 cache across files, and reports `axioms_by_file` and ranked `top_suggestions` (`--top N`, `--no-suggest`).

0b. **Single-file contract discovery (`mover suggest`, read-only)**:
    ```bash
    uv run mover suggest kernel.mojo --comments --json
    ```
    `mover suggest` never edits files and never proposes `axiom`; it scans for under-aligned vector loads/stores, signed `sdiv`/`srem`, unfolded inner-loop bounds checks, aliasing pointer pairs, and unflagged FP ops (`fdiv`, `sqrt`/`rsqrt`, `maxnum`/`fcmp`), skipping sites already proven by existing contracts. Use `--style mojo` for pure-Mojo syntax or `--target-accelerator sm_80` for GPU kernels.

1. **Verify with `--json` (with incremental Z3 caching)**:
   ```bash
   uv run mover verify kernel.mojo --comments --deny-warnings --json
   ```
   (Add `--forbid-axioms` when zero trust-boundary axioms are expected, and `--target-accelerator sm_80` / `sm_90a` / `sm_100` for NVIDIA GPU kernels. Function-level Z3 results are cached under `.mover-cache/z3_cache/v1/` and reported in `"cache": {"enabled", "hits", "misses"}`; pass `--cache-dir <dir>` to customize or `--no-cache` to bypass.)

2. **Diagnose failures (`exit 1`)**:
   Inspect each failed/unknown entry in `"obligations"`:
   - `loc` (`file`, `line`, `column`) and `snippet` pinpoint the exact contract.
   - `counterexample` shows a minimal concrete input violating the obligation (e.g., `addr(p)`, `len(s)`, `INT64_MAX`, or `{"tid1", "tid2", "bank"}` for bank conflicts).
   - `callee_requires_location` and `callee_snippet` show which callee precondition failed.
   - `unknown_reason` explains why Z3 returned `UNKNOWN` (`overflow_unguarded`, `unsupported_int_op`, `dropped_compound_assumption`, `solver_timeout`, `path_limit`, `loop_unsupported`, `fp_non_convergence`).
   - `hint` gives a human-readable fix.
   - `candidate_preconditions` provides structured, machine-actionable repairs (`contract_mojo`, `contract_comment`, `category`, `confidence`, `rationale`)—empty `[]` on `PROVEN` and **never** emits `axiom`.
   - `[ERROR: DIVERGENT_BARRIER]` (`kind: "divergent_barrier"`) is a hard verification failure when a GPU `barrier()` / `syncwarp()` executes under thread-divergent control flow (move the barrier to uniform control flow).

3. **Measure 3-way codegen impact (`Off -> Assume -> Lower`)**:
   ```bash
   uv run mover diff --lower kernel.mojo --comments --deny-warnings --json
   ```
   Check `insns_lower`, `branch_insns_lower`, `call_insns_lower` (verifying no `memcpy@PLT` regression), and on GPU `v4_mem_insns_lower` vs `byte_mem_insns_lower`. Pass `--mcpu <cpu>` (default `native`) on host CPU or `--loop-unroll {auto,disable,<N>}` to tune register pressure.

4. **Lower to a verified native artifact**:
   ```bash
   uv run mover lower kernel.mojo --comments --forbid-axioms --deny-warnings --emit exe -o tmp/kernel_bin --json
   ```

## 3. Quick Command Reference

| Goal | Command |
| :--- | :--- |
| Repo-wide read-only audit | `uv run mover audit path/to/dir --forbid-axioms --deny-warnings --json` |
| Repo-wide PTX opportunity audit (with imports) | `uv run mover audit path/to/dir --ptx --target-accelerator sm_80 --include-imports --filter-module rope --format markdown --output-md tmp/report.md` |
| Discover missing contracts (read-only) | `uv run mover suggest kernel.mojo --comments --json` |
| Verify pure-Mojo file | `uv run mover verify kernel.mojo --json` |
| Cold / uncached verification | `uv run mover verify kernel.mojo --no-cache --json` |
| Verify zero-dependency MAX file | `uv run mover verify kernel.mojo --comments --deny-warnings --json` |
| Strict zero-axiom CI check | `uv run mover verify kernel.mojo --comments --forbid-axioms --deny-warnings --json` |
| Hopper/Blackwell GPU verification | `uv run mover verify gpu_kernel.mojo --target-accelerator sm_90a --json` |
| 3-way assembly/PTX diff | `uv run mover diff --lower kernel.mojo --comments --json` |
| Lower to native executable (host CPU) | `uv run mover lower kernel.mojo --comments --mcpu native --emit exe -o tmp/app --json` |
| Lower to object / shared lib | `uv run mover lower kernel.mojo --comments --emit object -o tmp/k.o` / `--emit shared-lib -o tmp/libk.so` |
| Lower GPU kernel to `sm_80` PTX | `uv run mover lower gpu_kernel.mojo --comments --target-accelerator sm_80 --loop-unroll disable --emit asm -o tmp/k.ptx --json` |
| Synthesize conflict-free SMEM swizzle | `uv run mover synth-swizzle --rows 32 --cols 64 --dtype bfloat16 --width 8 --json` |
| Synthesize verified multi-versioned kernel (device/host) | `uv run mover multiversion dynamic_kernel.mojo --dispatch host -o tmp/mv.mojo --target-accelerator sm_80 --json` |
| Single-verify Pareto GPU auto-tuner (advisory/empirical) | `uv run mover tune gpu_kernel.mojo --target-accelerator sm_80 --comments --bench --bench-results timings.json --max-abs-diff-tol 0.0 --json` |

## 4. Exit Codes & `--json` Schema

| Exit Code | Meaning | Artifact Emission (`build` / `lower`) |
| :---: | :--- | :--- |
| `0` | All obligations `PROVEN` (`failed == 0`, `unknown == 0`) and policy flags (`--forbid-axioms`, `--deny-warnings`) satisfied (for `audit`, also requires `files_scanned > 0` and `files_errored == 0`). | Writes `-o` output. |
| `1` | One or more `FAILED` or `UNKNOWN` obligations, a policy violation (`--forbid-axioms` / `--deny-warnings`), or (for `audit`) any errored file or empty target directory. | Refuses to write `-o`. |
| `2` | Input, Mojo compile, desugar (`ValueError`), or IR lowering (`IRLoweringError`) error. Under `--json`, prints `{"ok": false, "passed": false, "error": {"type": "...", "message": "..."}}` to `stdout`. | Refuses to write `-o`. |

## 5. Pure-Mojo vs. `--comments` Contracts

- **Pure-Mojo (`from mover import ...`)**: Best for standalone projects where importing `mover` is convenient.
- **Zero-dependency `--comments` (`# @...`)**: Best for upstream MAX kernels so stock `mojo build` ignores comments with zero `BUILD.bazel` or import changes.

```mojo
def scale_pair(out_p: Pointer[Float32, MutAnyOrigin], buf_p: Pointer[Float32, MutAnyOrigin], n: Int, eps: Float32):
    # @requires(n > 0 and n <= 65536 and n % 4 == 0)
    # @requires(Int(out_p) % 16 == 0)
    # @requires_disjoint(out_p, buf_p)
    # @requires_isfinite(buf_p)
    # @requires_positive(eps)
    # @axiom("Host allocator guarantees 16B alignment") Int(buf_p) % 16 == 0
    ...
```

- **Verified Mojo-level intrinsics (`verified_load`, `verified_store`, `verified_inbounds_load`, `verified_inbounds_store`, `verified_div_pow2`, `verified_mod_pow2`, `verified_unreachable`)**: For complex CPU/GPU kernels where you want **both** Z3 soundness proofs and 100% of Modular's native `mojo build -O3` MLIR/KGEN pipeline, import these intrinsics from `mover` and compile with `mover build` (`MOVER_MODE=assume` after `mover verify` passes). In `verify` mode they emit Z3 bounds/alignment/dead-branch obligations (supporting generic and `AddressSpace.shared` pointers); in `assume` mode they lower directly to unchecked/aligned ops and `assume(False)`.
- **GPU correctness, shared-memory race freedom, & Tensor-Core (`sm_80`/`sm_90a`/`sm_100`) proofs**:
  - `[ERROR: DIVERGENT_BARRIER]` statically catches thread-divergent GPU `barrier()` / `syncwarp()` deadlocks.
  - `prove_bank_conflict_free[access_bytes=4, num_banks=32, warp_size=32](p)` (and `# @prove_bank_conflict_free`) runs a 2-thread Z3 query on symbolic `addrspace(3)` addresses, returning `{"tid1", "tid2", "bank"}` on collision and proving XOR-swizzled layouts (e.g. `c ^ (tid & 7)`) conflict-free. Use `mover synth-swizzle` to synthesize and formally prove conflict-free CuTe `Swizzle<B,M,S>` + minimal row padding layouts in milliseconds.
  - `prove_race_free()` (and `# @prove_race_free()`, verify-only, zero `@llvm.assume`) partitions GPU loops and CFGs at uniform CTA barriers (merging loop tail→head when no trailing barrier separates iterations) and checks 2-thread CTA-wide `addrspace(3)` R/W overlap in Z3, returning `[ERROR: SHARED_MEM_RACE]` with `{"tid1", "tid2", "offset"}` on races.
  - `prove_mma_fragment_layout[shape, operand](lane_id, reg_idx, row, col)` (verify-only, supports `m16n8k16_bf16`, `m16n8k16_f16`, `m16n8k8_f16`, operands `"A"`/`"B"`/`"C"`/`"D"`) verifies exact NVIDIA PTX ISA Tensor-Core fragment coordinates in Z3, returning `{"lane_id", "reg_idx", "got_row", "got_col", "expected_row", "expected_col"}` on mismatch.
  - `prove_tma_swizzle_box[swizzle_bytes](base_ptr, box_rows, box_cols, elem_bytes)` (verify-only, `swizzle_bytes in {32, 64, 128}`) verifies Hopper/Blackwell TMA shared-memory base alignment and swizzle-box row byte-width invariants.
  - Address-space-aware `*_aligned` (including 128B TMA alignment) and 4-argument `*_disjoint_slices(p1, len1, p2, len2)` verify 16B `cp.async` / 128B TMA alignment and multi-stage ping-pong shared-memory non-overlap.
- **Proof-guided multi-versioning, empirical GPU auto-tuning & PTX opportunity auditing**:
  - `mover multiversion <file.mojo> --dispatch {device,host} -o <out.mojo> --target-accelerator <sm>` supports both in-kernel cloning (`--dispatch device`, default) and host-side kernel splitting (`--dispatch host`, emitting separate `<K>_aligned` + unmodified `<K>_fallback` kernels and hoisting the guard into `DeviceContext.enqueue_function` with 0% odd-shape overhead), strictly gated by `mover verify --forbid-axioms --deny-warnings`.
  - `mover tune <file.mojo> --target-accelerator <sm> [--comments] [--bench] [--bench-cmd <cmd>] [--bench-results <path.json>] [--emit-variants-dir <dir>] [--max-abs-diff-tol <float>] --json` verifies the kernel **once** (`verify_passes == 1`) before compiling/exporting/benchmarking; defaults to `"advisory"` Pareto ranking (`ptxas --verbose` + PTX metrics) and elevates to `"empirical"` ranking with fail-closed numerical parity gating when real GPU timings are supplied via `--bench-results` or `--bench-cmd`.
  - `mover audit <path> [--ptx --target-accelerator <sm>] [--include-imports] [--filter-module <pattern> ...] [--format {text,markdown}] [--output-md <path>] [--json]` adds ranked PTX missed-optimization scanning (`b8`/`v4`, `div`/`rem`, NaN guards, `local_mem_insns`, `ptxas` spills/regs) and opt-in imported `.mojoc` kernel auditing (with a 500 KB sidecar IR cap for Z3 safety) while keeping the default 15-key JSON schema backward-compatible and read-only on the audited repo.
- **Host→GPU launch verification**: For GPU kernels (`is_gpu_kernel`), NVPTX/AMDGPU ISA thread/block bounds are asserted automatically (0 axioms), and host `LegacyDeviceContext` buffer allocations + `_enqueue_packed*` launches verify target kernel `requires*` end-to-end with **0 boundary axioms** (`--forbid-axioms --deny-warnings`).
- **Interprocedural `ensures_*` summaries**: `ensures_aligned[A](p)`, `ensures_disjoint(p, q)`, `ensures_isfinite(x)`, `ensures_positive(x)`, and `ensures_nonneg(x)` (pure-Mojo and `--comments` body-level or signature-level `result`) are verified in the callee and propagated to callers across `@no_inline` boundaries.
- **Float preconditions (FP32, BF16, FP16)**: `requires_isfinite(x)`, `requires_positive(x)` (`isfinite(x) and x > 0`), and `requires_nonneg(x)` (`isfinite(x) and x >= 0`) support scalars/SIMD and `Pointer`/`Span` buffers (including `BFloat16`/`Float16` packed loads and NVPTX intrinsics), unlocking sound per-instruction LLVM `nnan`/`ninf` flags in `mover lower` without global `-ffast-math`.
- **Fail-closed validation**: Under `--comments`, a typo in `# @requries(...)` raises `ValueError` (exit `2`) instead of silently skipping the contract.
- **Forgotten `--comments` detection**: Running without `--comments` on a file containing `# @requires(...)` emits `[WARN: UNPARSED_COMMENT_CONTRACTS]` (blocking `--deny-warnings`).

## 6. Further Reading

- [README.md](README.md) — Project overview and quickstart
- [docs/PROGRESS.md](docs/PROGRESS.md) — Current milestone status and measured results
- [docs/decisions/ADR-0007-phase2a-native-lowering-and-agent-dx.md](docs/decisions/ADR-0007-phase2a-native-lowering-and-agent-dx.md) — Phase 2A native lowering and agent DX architecture
- [docs/decisions/ADR-0009-phase6-7-production-and-moonshots.md](docs/decisions/ADR-0009-phase6-7-production-and-moonshots.md) — Phase 6 & 7 production MAX audit and moonshot kill-switch decisions
- [docs/research/11-phase6-verbatim-max-audit.md](docs/research/11-phase6-verbatim-max-audit.md) — Phase 6 verbatim production MAX audit and live GPU results
- [docs/research/12-phase7-moonshots-and-killswitches.md](docs/research/12-phase7-moonshots-and-killswitches.md) — Phase 7 moonshots and empirical kill-switch verdicts
- [docs/research/13-phase8-modern-gpu-and-followups.md](docs/research/13-phase8-modern-gpu-and-followups.md) — Phase 8 host multi-versioning, empirical `tune --bench`, unified `audit --ptx`, and live GPU validation
