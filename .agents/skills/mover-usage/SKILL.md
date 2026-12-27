---
name: mover-usage
description: >-
  Use when discovering contracts, verifying, diagnosing, diffing, or lowering
  Mojo and MAX neural-network kernels with mover (`mover suggest`, `mover verify`,
  `mover diff --lower`, `mover lower --emit exe`) using pure-Mojo contracts or `--comments`.
---

# Using `mover` to Verify and Optimize Mojo / MAX Kernels

`mover` proves runtime contracts (`requires`, `ensures`, `prove`, alignment, bounds, pointer disjointness, and IEEE-754 float preconditions) with Z3 and abstract interpretation, lowering proven facts into safe compiler optimizations—without emitting unproven assumptions.

## 1. Soundness Guardrails (Read First)

- **Never silence a failed proof with an unproven `axiom`.** An `axiom` tells the verifier to trust a claim without proof. If that claim is false at runtime, the compiler can introduce silent undefined behavior (UB).
- Use `axiom` / `# @axiom` **only at genuine trust boundaries** where the invariant is enforced outside Mojo (for example: host tensor allocator 16-byte alignment, tokenizer vocabulary bounds `0 <= token_id < vocab_size`, or GPU launch bounds).
- Audit every trust boundary in CI with `--forbid-axioms` and `--deny-warnings`.

## 2. Closed-Loop Agent Workflow

Follow this five-step loop when working on a Mojo or MAX kernel:

0. **Discover missing contracts (read-only)**:
   ```bash
   uv run mover suggest kernel.mojo --comments --json
   ```
   `mover suggest` never edits files and never proposes `axiom`; it scans for under-aligned vector loads/stores, signed `sdiv`/`srem`, unfolded inner-loop bounds checks, aliasing pointer pairs, and unflagged FP ops (`fdiv`, `sqrt`/`rsqrt`, `maxnum`/`fcmp`), skipping sites already proven by existing contracts. Use `--style mojo` for pure-Mojo syntax or `--target-accelerator sm_80` for GPU kernels.
1. **Verify with `--json`**:
   ```bash
   uv run mover verify kernel.mojo --comments --deny-warnings --json
   ```
   (Add `--forbid-axioms` when zero trust-boundary axioms are expected, and `--target-accelerator sm_80` for NVIDIA GPU kernels.)
2. **Diagnose failures (`exit 1`)**:
   Inspect each failed/unknown entry in `"obligations"`:
   - `loc` (`file`, `line`, `column`) and `snippet` pinpoint the exact contract.
   - `counterexample` shows a minimal concrete input violating the obligation (e.g., `addr(p)`, `len(s)`, `INT64_MAX`).
   - `callee_requires_location` and `callee_snippet` show which callee precondition failed.
   - `unknown_reason` explains why Z3 returned `UNKNOWN` (`overflow_unguarded`, `unsupported_int_op`, `dropped_compound_assumption`, `solver_timeout`).
   - `hint` gives an actionable fix (e.g., tighten `# @requires(...)` upper bounds to prevent 64-bit signed overflow).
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
| Discover missing contracts (read-only) | `uv run mover suggest kernel.mojo --comments --json` |
| Verify pure-Mojo file | `uv run mover verify kernel.mojo --json` |
| Verify zero-dependency MAX file | `uv run mover verify kernel.mojo --comments --deny-warnings --json` |
| Strict zero-axiom CI check | `uv run mover verify kernel.mojo --comments --forbid-axioms --deny-warnings --json` |
| 3-way assembly/PTX diff | `uv run mover diff --lower kernel.mojo --comments --json` |
| Lower to native executable (host CPU) | `uv run mover lower kernel.mojo --comments --mcpu native --emit exe -o tmp/app --json` |
| Lower to object / shared lib | `uv run mover lower kernel.mojo --comments --emit object -o tmp/k.o` / `--emit shared-lib -o tmp/libk.so` |
| Lower GPU kernel to `sm_80` PTX | `uv run mover lower gpu_kernel.mojo --comments --target-accelerator sm_80 --loop-unroll disable --emit asm -o tmp/k.ptx --json` |

## 4. Exit Codes & `--json` Schema

| Exit Code | Meaning | Artifact Emission (`build` / `lower`) |
| :---: | :--- | :--- |
| `0` | All obligations `PROVEN` (`failed == 0`, `unknown == 0`) and policy flags (`--forbid-axioms`, `--deny-warnings`) satisfied. | Writes `-o` output. |
| `1` | One or more `FAILED` or `UNKNOWN` obligations, or a policy violation (`--forbid-axioms` / `--deny-warnings`). | Refuses to write `-o`. |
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

- **Verified Mojo-level intrinsics (`verified_load`, `verified_store`, `verified_div_pow2`, `verified_mod_pow2`)**: For complex GPU kernels (e.g., register-tiled FlashAttention or block Softmax) where you want **both** Z3 soundness proofs and 100% of Modular's native `mojo build -O3` MLIR/KGEN GPU compiler pipeline (avoiding standalone `opt-22` `-g1` regressions), import these intrinsics from `mover` and compile with `mover build` (`MOVER_MODE=assume` after `mover verify` passes). In `off` mode they fall back safely to `alignment=1` / `//` / `%`; in `verify` mode they emit Z3 `prove_aligned` / `prove(x >= 0)` obligations (supporting both generic and `AddressSpace.shared` pointers); in `assume` mode they lower directly to native aligned loads/stores and single-cycle shifts/masks inside `mojo build -O3`.
- **Float preconditions**: `requires_isfinite(x)`, `requires_positive(x)` (`isfinite(x) and x > 0`), and `requires_nonneg(x)` (`isfinite(x) and x >= 0`) support scalars/SIMD and `Pointer`/`Span` buffers, unlocking sound per-instruction LLVM `nnan`/`ninf` flags in `mover lower` without global `-ffast-math`.
- **Fail-closed validation**: Under `--comments`, a typo in `# @requries(...)` raises `ValueError` (exit `2`) instead of silently skipping the contract.
- **Forgotten `--comments` detection**: Running without `--comments` on a file containing `# @requires(...)` emits `[WARN: UNPARSED_COMMENT_CONTRACTS]` (blocking `--deny-warnings`).

## 6. Further Reading

- [README.md](README.md) — Project overview and quickstart
- [docs/PROGRESS.md](docs/PROGRESS.md) — Current milestone status and measured results
- [docs/decisions/ADR-0007-phase2a-native-lowering-and-agent-dx.md](docs/decisions/ADR-0007-phase2a-native-lowering-and-agent-dx.md) — Phase 2A native lowering and agent DX architecture
