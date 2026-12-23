# Research Note 04: `TileView2D` Kernels, Zero-Axiom Sub-Slice Disjointness, Compiler-Hint Lints, and Soundness Fuzzing

- **Date:** 2026-12-23
- **Platform:** Apple M4 (`arm64-apple-darwin`), Mojo `1.3.0`, Z3 `5.5.0`, `-O3`
- **Benchmarks:** [benchmarks/run_all.py](../../benchmarks/run_all.py), [benchmarks/nn_kernels/nn_kernels.mojo](../../benchmarks/nn_kernels/nn_kernels.mojo), [benchmarks/nn_kernels/tile_attention_swiglu.mojo](../../benchmarks/nn_kernels/tile_attention_swiglu.mojo)
- **Related ADR:** [ADR-0005](../decisions/ADR-0005-subslice-gpu-and-cli-workbench.md)

---

## 1. Executive Summary

Extending `mover` beyond Phase 1.5 toward MAX-style transformer kernels (`TileView2D` fused SwiGLU and 4-level nested Multi-Head Attention `Q @ K^T`) delivered four concrete advances:

1. **Unified 6-kernel NN benchmark suite (Apple M4, `-O3`):** All **31 proof obligations** across 6 kernels verify automatically with **zero manual loop invariants**, **zero compiler-hint warnings**, and **100% bit-exact checksums** between baseline (`MOVER_MODE=off`) and verified (`mover build`) binaries—delivering **1.76x** on RoPE, **1.37x** on 4-loop MHA `QK^T`, **1.13x** on MatMul, and **1.12x** on RMSNorm.
2. **Zero-axiom same-buffer sub-slice disjointness:** `swiglu_fused_kernel` splits each row of a single `[rows, 2 * d]` `TileView2D` buffer into `gate = row[0:d]` and `up = row[d:2*d]` and proves `prove_disjoint_slices(gate, up)` **without any trusted axiom**, cutting kernel instructions by **13.5%** (`89 -> 77`) and inner-loop branches in half (`6 -> 3`).
3. **Empirically backed static hazard lints (`DIVERGENT_ASSUME` & `PURE_FN_ASSUME`) + strict CI flags:** We measured Phase 0 Pitfall 1 directly in ARM64 assembly (a pure `@no_inline` helper with `@llvm.assume` prevents LLVM from deleting dead calls in callers), added `[WARN: PURE_FN_ASSUME]` alongside GPU `[WARN: DIVERGENT_ASSUME]`, and added `--forbid-axioms` / `--deny-warnings` strict CI policy gates plus `mover diff`.
4. **Hardened prover & differential soundness fuzzing:** Stratified non-circular overflow promotion, sign-guarded `sdiv`/`srem`/`ashr`/`lshr` in hybrid SMT, loop-exit invariant propagation + loop-function `ensures` export, and a 120-trial randomized differential soundness fuzzer (`tests/test_soundness_fuzz.py`) confirming **zero false proofs** across 64-bit two's-complement wrapping traps.

---

## 2. Unified 6-Kernel Benchmark Results (Apple M4, `-O3`)

Reproduced via `uv run python benchmarks/run_all.py` (exact same safe `Span` / `TileView2D` Mojo source compiled with `MOVER_MODE=off` vs. `mover build`):

| Kernel | Suite | Obligations Proven | Insns (Off → Verified) | Delta | Branches | Time Off (μs) | Time Verified (μs) | Speedup | Checksum |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |
| `rmsnorm` (`rmsnorm_kernel`) | `nn_kernels` | 22 (suite) | 52 → 31 | -40.4% | 8 → 4 | 17,643.0 | 15,802.0 | **1.12x** | OK |
| `softmax` (`softmax_kernel`) | `nn_kernels` | 22 (suite) | 114 → 86 | -24.6% | 13 → 5 | 11,123.0 | 10,987.0 | **1.01x** | OK |
| `rope` (`rope_kernel`) | `nn_kernels` | 22 (suite) | 68 → 31 | -54.4% | 9 → 3 | 5,664.0 | 3,210.0 | **1.76x** | OK |
| `matmul` (`matmul_kernel`) | `nn_kernels` | 22 (suite) | 59 → 34 | -42.4% | 11 → 5 | 13,277.0 | 11,761.0 | **1.13x** | OK |
| `swiglu` (`swiglu_fused_kernel`) | `tile_attention_swiglu` | 9 (suite) | 89 → 77 | -13.5% | 6 → 3 | 1,992.0 | 2,047.0 | **0.97x** | OK |
| `mha_qk` (`mha_qk_scores_kernel`) | `tile_attention_swiglu` | 9 (suite) | 85 → 72 | -15.3% | 14 → 10 | 14,739.0 | 10,720.0 | **1.37x** | OK |

### Interpreting the Numbers Plainly

- **Why `mha_qk` jumped 1.37x:** A 4-level nested loop (`for h: for qi: for ki: for d:`) computes `Q[h, qi, d] * K[h, ki, d]` in its innermost loop. Without verification, Mojo emits runtime bounds checks inside that tight FMA loop. Once `mover` proves `0 <= q_idx < len(q_buf)` and `0 <= k_idx < len(k_buf)` across all 4 nested loop indices, LLVM eliminates 4 branches (`14 -> 10`) and tightens the inner dot-product loop, saving ~4 ms per batch.
- **Why `softmax` (1.01x) and `swiglu` (0.97x) are ~flat despite fewer instructions and half as many branches:** Both inner loops call scalar `exp(...)`, whose latency completely dominates integer bounds-check branches on an out-of-order Apple M4 CPU. Eliminating the bounds checks still shrinks code size (-24.6% and -13.5%) and removes branches (`13 -> 5` and `6 -> 3`) that would otherwise block SIMD auto-vectorization once `exp` is vectorized.

---

## 3. Zero-Axiom Sub-Slice Disjointness on `TileView2D`

In a fused SwiGLU projection, one allocation holds `[rows, 2 * d]` floats (`[gate | up]` side-by-side in each row). `TileView2D[origin: MutOrigin]` slices each row into two views into the *same* underlying buffer:

```mojo
var gate = fused.row_slice(r, 0, d)   # offset = (r * stride) * 4,     len = d
var up   = fused.row_slice(r, d, d)   # offset = (r * stride + d) * 4, len = d
prove_disjoint_slices(gate, up)       # PROVEN with ZERO axioms!
```

Internally, `mover` tracks `(addr, base_id, relative_byte_offset)` through `getelementptr` and struct copies. Because `gate` and `up` share the same `base_id`, `mover` asks Z3 to prove that their byte intervals `[off_a, off_a + d * 4)` and `[off_b, off_b + d * 4)` neither wrap 64-bit signed integers nor overlap—which holds algebraically because `(r * stride) * 4 + d * 4 == (r * stride + d) * 4`. If the programmer accidentally wrote `fused.row_slice(r, d - 1, d)`, `mover` immediately rejects the proof (`tests/fixtures/bug_overlapping_slices.mojo`).

### Stratified Fixed-Point Overflow Promotion

Verifying `swiglu_fused_kernel` revealed an interesting subtlety in our hybrid `BitVec(64) -> Int` solver ([src/mover/smt_hybrid.py](../../src/mover/smt_hybrid.py)):

- The kernel's contract writes `d >= 0 and fused.cols == 2 * d and fused.cols <= fused.stride`.
- Notice that `fused.stride >= 0` is **not** written directly—it is *derived* via the compound equality `fused.cols == 2 * d`.
- Single-pass atomic overflow checking couldn't rule out `fused.stride = INT64_MIN` when checking `r * fused.stride` for overflow.
- **Solution:** Promote compound assumptions in **stratified rounds**:
  - Stratum 0 ($B_0$): arithmetic-free atomic bounds (`0 <= d <= 32768`, `fused.cols <= fused.stride <= 65536`).
  - Stratum 1 ($B_1$): under $B_0$, `2 * d` provably stays in `[0, 65536]` (cannot overflow!), so `fused.cols == 2 * d` is soundly promoted into $B_1$.
  - Under $B_1$, `0 <= fused.stride <= 65536` now holds, so `r * fused.stride` is provably overflow-free—while circular assumptions (like unbounded `rows * stride <= cap`) can still *never* promote themselves!

---

## 4. Empirical Measurement of Phase 0 Pitfall 1 & `[WARN: PURE_FN_ASSUME]`

To make sure our pure-function hint lint was grounded in real Mojo 1.3.0 / LLVM 20 behavior, we tested a pure `@no_inline` helper called from a caller where its return value is unused:

```mojo
@no_inline
def pure_noinline(x: Int) -> Int:
    requires(x >= 0)
    return x // 4

@no_inline
def caller_dce(k: Int) -> Int:
    if k < 0:
        return 0
    var _unused = pure_noinline(k)
    return 42
```

Observed ARM64 `-O3` assembly:

- **`MOVER_MODE=off` (4 instructions, 0 calls):** LLVM proves `pure_noinline` is `memory(none)` and deletes the dead call completely (`mov w8, #42; cmp x0, #0; csel x0, xzr, x8, mi; ret`).
- **`MOVER_MODE=assume` (7 instructions + stack frame + uneliminable `bl`):** `@llvm.assume` degrades `pure_noinline` to `memory(inaccessiblemem: write)`, forcing the caller to keep `bl pure_noinline`!
- **Fix with `@always_inline`:** Marking small pure helpers `@always_inline` eliminates the call overhead, collapses `x // 4` directly into a single `lsr x8, x3, #2` hoisted above caller loops, and restores full DCE/LICM.

`src/mover/lints.py` now automatically flags pure non-inlined value-returning helpers that emit `@llvm.assume` with `[WARN: PURE_FN_ASSUME]` (without triggering false positives on void mutating kernels like `rmsnorm_kernel` or `matmul_kernel`).

---

## 5. Differential Soundness Fuzzing

To stress-test the hybrid SMT translator (`+`, `-`, `*`, `-x`, `<< k`, `& mask`, `sdiv c`, `srem c`, `ashr k`, `lshr k`, plus stratified promotion) against silent unsoundness, `tests/test_soundness_fuzz.py` runs:

1. **Adversarial wrapping & sign traps** (`INT64_MIN` negation, `INT64_MAX + 1`, negative `sdiv`/`srem`/`lshr` where trunc-toward-zero BV64 diverges from Euclidean Z3 `Int`, unbounded `<< 1`, circular multiplication assumptions) — confirming `try_prove_bv_via_guarded_int` **never** returns `PROVEN`.
2. **120 seeded random 64-bit arithmetic formulas** cross-checked over a 484-point grid of adversarial 64-bit boundary pairs (`0, ±1, ±2, -7, ±2^31, 2^32, 2^62, INT64_MIN, INT64_MAX`): every `PROVEN` verdict is verified to have **zero** counterexamples in exact 64-bit two's-complement Python arithmetic, and every `FAILED` counterexample is verified to actually satisfy all assumptions while falsifying the goal.
