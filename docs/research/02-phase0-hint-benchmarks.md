# Research Note 02: Phase 0 Hint-Effectiveness Study (Mojo 1.3.0, Apple M4)

*Date: 2026-12-23*
*Environment: Apple M4 (`arm64-apple-darwin`), Mojo `1.3.0 (421b1046)`, `-O3`, median of 15 trials ([benchmarks/phase0/cpu_hints.mojo](../../benchmarks/phase0/cpu_hints.mojo)).*

---

## 1. Executive Summary

Phase 0 validated our core hypothesis **before** writing any verifier code:

1. **Scalar/index runtime hints deliver large, real speedups in Mojo 1.3.0**—**2.02x** on static power-of-2 index unpacking, **2.24x** on runtime power-of-2 coordinate unpacking, and **1.33x** on checked `Span` gather—while shrinking generated assembly by **54% to 98.4%**.
2. **Two concrete compiler-lowering pitfalls showed up immediately** in real IR and timings:
   - `@llvm.assume` degrades a pure function's LLVM memory effect to `memory(inaccessiblemem: write)`, which **blocks caller-side loop-invariant code motion (LICM)**!
   - Boolean pointer alignment (`assume((Int(ptr) & 15) == 0)`) **fails** to attach `align 16` to SIMD loads/stores and **leaks `ptrtoint` instructions** into optimized LLVM IR.
3. **Phase 1 IR extraction is directly supported by stock `mojo 1.3.0`:** `mojo build --emit llvm -g1` emits clean, **unoptimized** post-elaboration LLVM IR with source line tables—no custom Mojo parser and no `modular/modular` Bazel build needed for Phase 1.

---

## 2. Benchmark Results (Apple M4 CPU)

Every benchmark verified bit-exact equality (`match = True`) between baseline and hinted outputs.

| Benchmark | Kernel Pattern | Runtime Hint | ARM64 ASM Insns | Baseline | Assumed | Speedup |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **B1** `div_mod_index` | 2D index unpack (`idx // 64`, `idx % 64`) | `n >= 0`, `idx >= 0` | **26 → 11** (-58%) | 8,146 us | 4,028 us | **2.02x** |
| **B2** `span_scale` | Safe `Span` elementwise (`dst[i] = src[i]*a + b`) | `0 <= n <= len(dst), len(src)` | **429 → 7** (-98.4%) | 8,208 us | 8,161 us | **1.01x** |
| **B3** `vec_affine` (`n=64`) | `std.algorithm.vectorize[4]` affine | `n >= 0`, `n % 4 == 0` | **24 → 11** (-54%) | 1,062 us | 1,046 us | **1.02x** |
| **B4** `gather_checked` | Checked embedding gather (`table[indices[i]]`) | `0 <= n <= len(...)`, `0 <= idx < len(table)` | **450 → 7** (-98.4%) | 2,767 us | 2,075 us | **1.33x** |
| **B5a** `runtime_pow2_div` | Runtime power-of-2 unpack (`x // d + x % d`, `d ∈ {64, 128}`) | `d > 0`, `(d & (d-1)) == 0`, `x >= 0` | **27 → 11** (-59%, `sdiv`: `True → False`) | 5,759 us | 2,568 us | **2.24x** |
| **B5b** `align_hint` | 4-wide `Float32` load/store alignment | `(Int(p) & 15) == 0` vs `alignment=16` | `align 16`: `False` (bool) vs `True` (param) | — | — | See Pitfall 2 |

---

## 3. Why These Gains Happen (Plain-English Walkthrough)

### A. Mojo's Python-Style `//` and `%` Tax on Signed `Int` (B1: 2.02x, B5a: 2.24x)
In Mojo, `Int` is **signed**, and `//` / `%` follow Python's **floor-division** semantics (rounding toward $-\infty$, not toward zero like C). Even for a compile-time constant `x // 4`, Mojo must emit **9 ARM64 instructions** to adjust negative inputs:
```asm
; Baseline: x // 4 (signed floor division)
add  x8, x0, #3
cmp  x0, #0
csel x8, x8, x0, mi
and  x9, x8, #0xfffffffffffffffc
asr  x10, x0, #63
cmp  x9, x0
csel x9, xzr, x10, eq
add  x0, x9, x8, asr #2
ret
```
Adding `assume(x >= 0)` collapses this to **2 instructions**:
```asm
; Assumed: x >= 0
lsr  x0, x0, #2
ret
```
Even more impressively, in **B5a** (where divisor `d` is a **runtime** power of 2 unknown at compile time), `assume(x >= 0 and d > 0 and (d & (d - 1)) == 0)` lets LLVM completely eliminate the hardware `sdiv` instruction, hoist `rbit + clz` (compute $\log_2 d$) *outside* the loop, and replace every division inside the loop with a single-cycle `lsr` shift (**2.24x speedup**).

### B. `Span` Bounds-Check Elimination (B2: 429 → 7 insns, B4: 450 → 7 insns, 1.33x)
In Mojo 1.3.0, indexing a `Span` (`dst[i]`, `table[idx]`) includes runtime bounds checks and error-formatting panic paths by default (~420+ instructions).
- When `mover` proves `0 <= n <= len(dst)` and `0 <= idx < len(table)`, **100% of bounds checks and panic helpers vanish**, collapsing 450 instructions down to a 7-instruction tight loop.
- On B2 (a simple sequential loop), Apple M4's wide out-of-order predictor hides the always-taken branch (1.01x), whereas on B4 (3 checked accesses per iteration with indirect gather), eliminating the checks yields a **1.33x** speedup—and on GPUs (where code size, branch instructions, and register pressure directly affect warp occupancy), dropping 450 → 7 instructions matters even more.

### C. `std.algorithm.vectorize[W]` Scalar Tail-Loop Elimination (B3: 24 → 11 insns)
`vectorize[4](n, body)` is a workhorse idiom across Mojo and MAX kernels. Without knowing `n % 4 == 0`, Mojo emits both the 4-wide SIMD loop *and* a scalar remainder loop plus 3 extra branches and 2 extra live pointer registers. With `assume(n >= 0 and n % 4 == 0)`, the entire scalar tail loop vanishes and register usage drops by 2—modest on M4 CPU (1.02x at `n=64`), high-value on register-constrained GPU kernels.

---

## 4. Two Critical Compiler Pitfalls Caught Live

These two empirical findings directly guide Phase 1 and Phase 2 design:

### Pitfall 1: `@llvm.assume` Breaks Caller LICM on Pure Functions
When inspecting `compile_info[div_by_4_assumed, emission_kind="llvm-opt"]()`, we noticed:
- `div_by_4_baseline` had LLVM attribute `memory(none)` (pure!).
- `div_by_4_assumed` had LLVM attribute **`memory(inaccessiblemem: write)`** (from `@llvm.assume`).

In our first benchmark draft (where the caller passed constant arguments in a timing loop), LLVM hoisted the pure baseline function call *out* of the 500-iteration loop, while **refusing to hoist** the `assumed` version—turning a 2.02x speedup into an accidental 250x slowdown!

**Implication for `mover`:**
- In Phase 1, avoid emitting `assume(...)` inside tiny pure helper functions that callers might expect LLVM to LICM-hoist—prefer placing verified `assume` hints at loop/kernel boundaries (or inside functions that already write memory).
- In Phase 2 (MLIR/LLVM pass), explore stripping consumed `@llvm.assume` intrinsics late or encoding facts via pure IR attributes (`range`, `noundef`, `align`, `noalias`) that preserve `memory(none)`.

### Pitfall 2: Boolean Alignment `assume((Int(ptr) & 15) == 0)` Fails
In **B5b**, we tested whether boolean `assume((Int(d) & 15) == 0)` upgrades `unsafe_load[width=4]` from `align 4` to `align 16`:
- `base`: `align 16` = **False**, `ptrtoint` = **False**
- `bool_assume`: `align 16` = **False**, `ptrtoint` = **True** *(failed to optimize AND leaked dead `ptrtoint` arithmetic into optimized IR!)*
- `explicit_param` (`unsafe_load[width=4, alignment=16]`): `align 16` = **True**, `ptrtoint` = **False**

**Implication for `mover`:** Never lower pointer alignment contracts to boolean `assume((Int(p) & (A - 1)) == 0)`. Use Mojo's `alignment=A` parameter or LLVM `["align"(ptr, A)]` operand bundles (Phase 2).

---

## 5. Next Steps

1. **Record ADR-0003** locking in Phase 1's verification IR (`mojo build --emit llvm -g1` + Z3 bitvectors + `-D MOVER_MODE=...`).
2. **Remote GPU follow-up (when running on NVIDIA GPU agents with `max` installed):** Re-run the same 5 patterns as NVPTX (`sm_90`) kernels to measure PTX instruction/register reduction and actual GPU kernel speedup.
3. **Begin Phase 1 (`mover` v0.1):** Build the pure-Mojo `mover` contract module + Z3 verifier over `--emit llvm -g1` and verify all Phase 0 scalar/index benchmarks end-to-end.
