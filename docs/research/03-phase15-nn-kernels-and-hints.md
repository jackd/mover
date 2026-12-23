# Research Note 03: Verified Neural-Network Kernels, Hybrid SMT, and Native LLVM Operand Bundles

*Date: 2026-12-23*
*Environment: Apple M4 (`arm64-apple-darwin`), Mojo `1.3.0`, Z3 `5.5.0`, `-O3`, median of 11 trials ([benchmarks/nn_kernels/nn_kernels.mojo](../../benchmarks/nn_kernels/nn_kernels.mojo)).*

---

## 1. Executive Summary

Extending `mover` from single-loop microbenchmarks to four complete neural-network kernels (**RMSNorm**, **Softmax**, **RoPE**, and **3-level nested MatMul**) produced three headline results:

1. **Real end-to-end speedups and 85%–94% code-size reductions from the *exact same* safe Mojo source file**—simply toggling `-D MOVER_MODE=off` vs. `mover build` (`-D MOVER_MODE=assume`):
   - **RoPE:** **1.56x speedup (+56%)**, **554 → 31 ARM64 instructions (-94.4%)**
   - **MatMul (3D nested):** **1.12x speedup (+12%)**, **489 → 34 ARM64 instructions (-93.0%)**
   - **RMSNorm:** **1.11x speedup (+11%)**, **499 → 31 ARM64 instructions (-93.8%)**
   - **Softmax:** **0.98x** (`exp()`-bound on CPU), **578 → 86 ARM64 instructions (-85.1%)**
2. **`mover` caught a real 64-bit integer overflow bug in our own `RoPE` specification** (`head_dim <= len(cos_tab) * 2` can wrap when `len(cos_tab)` is negative) on the very first run, handing back a concrete counterexample (`len(cos_tab) = -6917529027641085952`, `head_dim = 4096`).
3. **Phase 0 Pitfall 2 is solved without a compiler fork:** Pure Mojo 1.3.0 can emit native LLVM `assume` operand bundles (`["align"(ptr, 16)]`, `["separate_storage"(p1, p2)]`, `["nonnull"(ptr)]`) directly via `__mlir_op.\`llvm.intr.assume\``, upgrading SIMD loads/stores to `align 16` with **zero `ptrtoint` overhead** and hoisting loop-invariant loads across stores.

---

## 2. Measured Results: Baseline (`MOVER_MODE=off`) vs. Verified (`mover build`)

All four kernels use **safe `Span` indexing** (`x[idx]`, `dst[idx]`, `c_buf[c_idx]`)—no unsafe raw pointer indexing—and verify bit-exact checksum equality between baseline and verified builds.

| Kernel | Dynamic Shape | Verified Contracts | ARM64 Insns (Off → Verified) | Baseline (us) | Verified (us) | Speedup | Checksum |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RMSNorm** | `[256, 512]` (100x) | 2D bounds, `hidden % 4 == 0`, 16B `align`, `disjoint` | **499 → 31** (-93.8%) | 18,052 | 16,294 | **1.11x** | `0.37079218` ✓ |
| **Softmax** | `[256, 512]` (40x) | 2D bounds across 3 sequential inner loops, `disjoint` | **578 → 86** (-85.1%) | 11,012 | 11,275 | **0.98x** | `0.00210233` ✓ |
| **RoPE** | `[1024, 128]` (100x) | Power-of-2 `head_dim`, paired `(i0, i1)` bounds, `disjoint` | **554 → 31** (-94.4%) | 5,067 | 3,245 | **1.56x** | `0.07170567` ✓ |
| **MatMul** | `[64, 128] @ [128, 64]` (40x) | 3-level nested loops (`row`, `col`, `kk`), `disjoint` | **489 → 34** (-93.0%) | 13,190 | 11,728 | **1.12x** | `9.547501` ✓ |

**Verification summary:** `12 functions checked | 13 obligations proven, 0 failed, 0 unknown | 9 explicit allocator/graph axioms audited` — **zero manual loop invariants required** across 2D and 3D nested loops.

### Why RoPE Won Biggest (+56%) and Softmax Stayed Flat
- **RoPE** performs **6 checked `Span` accesses per inner iteration** (`x[i0]`, `x[i1]`, `cos_tab[d]`, `sin_tab[d]`, `dst[i0]`, `dst[i1]`) plus `head_dim // 2` signed floor division. Eliminating all 6 bounds checks + panic paths collapsed 554 instructions to 31 and removed branch/dispatch pressure inside a lightweight FMUL/FADD body (**1.56x**).
- **Softmax** also dropped 492 instructions (**578 → 86**), but on Apple M4 CPU its wall-clock time is dominated by scalar `expf()` calls. On GPUs (where code size and branch instructions directly constrain instruction cache and warp occupancy), removing 492 instructions of bounds-check panic code is expected to matter much more—making Softmax a prime remote-GPU Phase 1.75 benchmark.

---

## 3. Three Technical Breakthroughs Behind These Results

### A. Non-Circular Overflow-Guarded Hybrid SMT (`BitVec64 → Int`)
Testing 2D index bounds (`0 <= row * stride + col < len(buf)`) revealed a dramatic Z3 performance cliff:

| Solver Encoding | Query (`0 <= row * stride + col < cap`) | Result | Time |
| :--- | :--- | :---: | :---: |
| Pure `z3.BitVec(64)` | 64×64 symbolic multiplication bit-blasting | `unknown` (timeout) | >3,000 ms |
| Overflow-Guarded `z3.Int` | Non-circular Step-1 overflow proof + Step-2 NIA proof | **`unsat` (PROVEN)** | **18.8 ms** |

During development, our adversarial soundness test (`test_unbounded_mul_overflow_is_conservatively_rejected`) caught a classic subtle bug: using a compound assumption `rows * stride <= cap` inside the Step-1 overflow proof circularly assumed `rows * stride` didn't wrap around! Stratifying Step 1 to use **only arithmetic-free atomic assumptions** (`0 <= rows <= 1_000_000`, `0 <= stride <= 1_000_000`) closed the loophole cleanly and permanently ([ADR-0004](../decisions/ADR-0004-hybrid-smt-and-operand-bundles.md)).

### B. Post-Dominator Diamond Collapsing for Real Mojo IR
In unoptimized `--emit llvm -g1` IR, every `Span.__getitem__` inlines an 8-diamond error-formatting subgraph (25 blocks) that rejoins the main loop before the backedge (`2^8 = 256` spurious paths per `Span` access!). Computing immediate post-dominators (`_compute_ipdom`) inside loop bodies and collapsing obligation-free, phi-free interior diamonds in $O(1)$ reduced `mat2d_index_bounds` verification from **>30s timeout to <2s** while remaining 100% sound.

### C. Native LLVM Operand Bundles Directly from Pure Mojo
In Phase 0, boolean `assume((Int(p) & 15) == 0)` failed to upgrade vector loads to `align 16` and leaked `ptrtoint` into optimized IR. Using Mojo 1.3.0's `__mlir_op.\`llvm.intr.assume\``, `mover` now lowers verified pointer contracts directly to:
```llvm
call void @llvm.assume(i1 true) [ "align"(ptr %4, i32 16), "separate_storage"(ptr %4, ptr %5) ]
```
Verified effects in live Mojo 1.3.0 `-O3` output:
- `load <4 x float>` / `store <4 x float>` automatically upgrade from `align 4` to **`align 16`** with **zero `ptrtoint`**.
- `separate_storage` hoists loop-invariant memory loads (`ldr s0, [x2]`) completely **out of mutating loops**.
- Our Z3 address + base-provenance model automatically proves alignment preservation across strided `getelementptr` offsets (`Float32` pointer + `i += 4` stays 16B aligned; `i += 2` is rejected!) and catches self-aliasing calls (`needs_disjoint(buf, buf)` rejected!).

---

## 4. Zero-Dependency Structured Comments (`--comments`) for MAX Forks

Implementing [src/mover/desugar.py](../../src/mover/desugar.py) proved out ADR-0002's hybrid strategy:
- Files annotated only with `# @requires`, `# @ensures`, `# @prove`, `# @axiom("reason")`, `# @requires_aligned`, and `# @requires_disjoint` compile **unmodified with stock `mojo`** (zero `-I`, zero `BUILD.bazel` edits).
- `mover verify --comments` and `mover build --comments` desugar *only* those comment directives into pure-Mojo `mover.*` calls in `.mover-cache/`, delegate 100% of typechecking and `comptime` elaboration to Mojo itself, and remap diagnostics/counterexamples back to exact original `.mojo` line numbers.

---

## 5. Remaining Gaps & Next Priorities

1. **Remote NVIDIA GPU (`sm_90`) benchmarks (Phase 1.75):** Measure PTX register counts, warp occupancy, and real GPU kernel speedups for Phase 0 + our 4 NN kernels once running on a GPU host with `max` installed.
2. **GPU launch intrinsics & slice-interval disjointness (Phase 1.75):** Model `thread_idx`, `block_idx`, `block_dim`, `grid_dim` bounds and prove non-overlapping sub-slices (`span[0:mid]` vs `span[mid:n]`) disjoint without needing an axiom!
3. **Phase 0 Pitfall 1 (`@llvm.assume` blocking caller LICM on pure helpers):** Still requires Phase 2 MLIR/LLVM integration (late assume stripping or pure IR parameter/return attributes) since Mojo user code cannot remove `memory(inaccessiblemem: write)` from `@llvm.assume`.
