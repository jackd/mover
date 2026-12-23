# Research Note 01: Landscape, Compiler Internals, and Design Options

*Date: 2026-12-23*

This document surveys the technical landscape behind **mover**—covering Rattle, Mojo 1.0's open-source compiler and MLIR stack, MAX kernels, how LLVM and GPU backends actually use compiler hints, and the concrete architectural options for building `mover`.

---

## 1. Plain-English Glossary

Because this project bridges neural-network kernels, compilers, and formal verification, here are the key terms used throughout the repo:

- **Elaboration (`comptime` evaluation):** When Mojo compiles a generic or parameterized function (e.g., `fn matmul[BM: Int, BN: Int](...)`), the compiler plugs in concrete compile-time values (`BM = 128`, `BN = 64`), evaluates `comptime assert` / `where` clauses, and produces specialized code. Everything that stays unknown until the program runs is a **runtime value**.
- **MLIR (Multi-Level Intermediate Representation):** The compiler framework Mojo is built on. Instead of jumping straight from source code to machine instructions, Mojo lowers code through several structured intermediate "dialects" (`lit` → `kgen` / `pop` → `llvm`).
- **SSA (Static Single Assignment):** The shape of both MLIR and LLVM IR: every variable is assigned exactly once (`%2 = add %0, %1`). This makes mathematical reasoning dramatically easier than reasoning over raw source code with mutable variables.
- **`llvm.assume`:** A special LLVM instruction that produces no machine code of its own, but tells the optimizer *"you may assume condition `C` is true right here."* If `C` is ever false at runtime, the compiler is allowed to generate broken code (**Undefined Behavior / UB**).
- **Operand bundles on `llvm.assume`:** A modern LLVM feature (`call void @llvm.assume(i1 true) ["align"(ptr %p, i32 16)]`) that attaches structured facts (alignment, non-null, pointer disjointness) directly without generating extra arithmetic instructions that can confuse or slow down the optimizer.
- **SMT Solver (e.g., Z3):** An automated mathematical engine that answers *"is there any input that violates this claim?"* If Z3 says **UNSAT** (no counterexample exists), the claim is mathematically proven for *all* possible inputs. If it says **SAT**, it hands back a concrete counterexample (e.g., `n = 3, stride = 0`).
- **Presburger Arithmetic:** Linear integer math (addition, subtraction, inequalities, divisibility by constants—no variable×variable multiplication). MLIR has a built-in Presburger solver used for loop and tensor-bound analysis.
- **Trusted Computing Base (TCB) & Axioms:** The parts you *trust* without proving. Every verifier has boundaries (e.g., "Python passed a valid 16-byte aligned buffer"). Making those boundary assumptions explicit as **axioms** lets humans audit them instead of hiding UB.

---

## 2. Inspiration: Rattle (`rattlelang.net`)

Open-sourced by Anthropic in December 2026, **Rattle** is a Rust-like, dependently-typed systems language built around formal verification.

### How Rattle Works
- **Contracts (`requires` / `ensures`):** Functions declare preconditions (`requires`) that callers must statically prove, and postconditions (`ensures`) that the callee guarantees. Inside the callee, `requires` is trusted at zero runtime cost—enabling things like bounds-check-free indexing without runtime panics.
- **Verification is compilation:** Rattle lowers code to MIR (Mid-level IR), discharges routine obligations automatically, and refuses to build if any proof goal remains open.
- **AnTT proof assistant:** Complex properties are proved in separate `specs/` and `proofs/` files using Rattle's integrated proof assistant, checked incrementally (`--only <function>`).
- **Explicit axiom tracking:** Unproven external assumptions (e.g., FFI boundaries) must be declared explicitly, and a verified build reports every axiom it relies on.

### What `mover` Should Borrow vs. Do Differently

| Aspect | Rattle | `mover` (Proposed) |
| :--- | :--- | :--- |
| **Core idea** | Prove `requires`/`ensures` statically so runtime overhead can be removed safely | **Borrow:** Prove runtime contracts statically and lower *only proven facts* into compiler hints |
| **Trust boundaries** | Explicit axiom tracking & audit report at FFI/environment boundaries | **Borrow:** Explicitly label and report every unproven boundary assumption (e.g., kernel launch / Python entrypoint) |
| **Proof workflow** | Interactive proof assistant (AnTT) + dependent types; proofs down to x86-64 bytes | **Diverge:** Automated SMT solving (Z3) for a focused domain (indices, bounds, alignment, divisibility, aliasing)—no manual proof scripts for routine kernel math |
| **Target ecosystem** | Brand-new language | **Diverge:** Existing Mojo 1.0 code and MAX kernels with minimal friction |

---

## 3. The Mojo 1.0 & MAX Ecosystem

Two major 2025–2026 milestones directly shape how `mover` can be built:

1. **Mojo 1.0 and the Mojo compiler are open source (August 2026):** The unified `modular/modular` repository on GitHub (Apache 2.0 with LLVM exceptions, built via Bazel) includes:
   - `/Mojo` — the Mojo compiler, parser, semantic analyzer, and MLIR lowering passes
   - `/Mojo/stdlib` — the standard library
   - `/max/kernels` — optimized CPU and GPU compute kernels
   - `/max/mojo/max/gpu` — GPU programming abstractions
2. **MAX kernel layouts moved from `LayoutTensor` to `TileTensor`:** `LayoutTensor` was deprecated in MAX 26.7 and removed in MAX 26.8. `TileTensor` unifies static and dynamic (`UNKNOWN_VALUE`) shapes/strides in the type system. When dimensions are static, MAX generates tight vectorized/TMA code; when dimensions are `UNKNOWN_VALUE` (runtime batch sizes, variable sequence lengths), the compiler falls back to dynamic offset math, scalar tail paths, and conservative checks.

### What Mojo Already Does Statically (Do Not Reinvent)
- **`where` clauses:** Compile-time preconditions on parameterized functions/structs (e.g., `where size >= 4 and size % 2 == 0, "msg"`).
- **`comptime assert`:** Compile-time assertions inside bodies that vanish after elaboration and register known static facts.

### How Mojo Compiles Code (The Pipeline)
```text
Mojo source (.mojo)
  │
  ▼  Parser / Frontend (kgen-translate)
MLIR: `lit` dialect (high-level syntax, lifetimes, borrow checking)
  │
  ▼  Elaboration (`comptime` evaluation, generics, `where` clauses resolved)
MLIR: `kgen` & `pop` dialects (parametric SIMD, pointers, concrete shapes)
  │
  ▼  LowerKGENToLLVM / LowerPOPToLLVM (kgen-opt)
LLVM IR (.ll)  ◄── inspectable with stock `mojo build --emit=llvm`
  │
  ▼  LLVM Optimizer + Target Backends (x86_64, ARM64, NVPTX, AMDGPU)
Machine code / PTX / GCN ISA  ◄── inspectable with `mojo build --emit=asm`
```

**Why this pipeline matters for `mover`:**
- Before elaboration, Mojo code is full of compile-time metaprogramming, generic parameters, trait dispatch, and `TileTensor` layout algebra.
- **After elaboration**, all static parameters have been folded into concrete constants! Only the *actual* runtime values remain—which is the exact level where `mover` needs to prove facts.
- Even better: we can inspect concrete LLVM IR right away with a stock `mojo` install (`mojo build --emit=llvm` or `compile.compile_info`), without needing to compile the full `modular/modular` C++/MLIR tree on Day 1.

---

## 4. Compiler Hints in Practice: What Works & What Breaks (CPU & GPU)

### High-Value Hints for Neural-Network Kernels
Drawing from LLVM's optimization passes and OpenAI **Triton**'s compiler hints (`tl.assume`, `tl.multiple_of`, `tl.max_contiguous`), the highest-leverage runtime facts for kernels are:

1. **Alignment & Divisibility (`ptr` aligned to 16B, `N % 8 == 0`, `stride % 4 == 0`):**
   - Unlocks wide vectorized loads/stores (e.g., 128-bit `ld.global.v4` on NVIDIA GPUs, `global_load_dwordx4` on AMD GPUs, NEON/AVX vectors on CPU).
   - Eliminates scalar epilogue/tail loops when tensor dimensions are multiples of the vector or tile width.
2. **Value Ranges & Bounds (`0 <= idx < len`, `N > 0`, `block_dim <= 1024`):**
   - Eliminates redundant bounds checks and dead branches inside inner loops.
   - Enables strength-reducing signed division/modulo (`x // 4` → `x >> 2` when `x >= 0`).
   - Helps loop unrolling and trip-count estimation.
3. **Pointer Disjointness / Non-Aliasing (`separate_storage(out, a)`, `separate_storage(out, b)`):**
   - Allows the compiler to keep loaded values in registers across stores to `out`, reorder loads/stores, and auto-vectorize loops that otherwise assume `out` might overlap `a`.
4. **Non-Null & Dereferenceability (`nonnull(ptr)`, `dereferenceable(ptr, bytes)`):**
   - Enables safe speculative loads and hoisting memory reads out of conditional branches (LICM).

### Critical Pitfalls of Naive `assume(bool)` (Especially on GPUs!)
A crucial finding from LLVM and GPU backend literature is that **sprinkling plain `assume(bool)` everywhere can actually hurt performance**:

1. **Dead instruction / `AssumptionCache` bloat:** A boolean `assume((ptr_as_int & 15) == 0)` forces LLVM to keep the `ptrtoint` + `and` + `icmp` instructions alive in the IR until late passes. This pins values, hurts register allocation/LICM, and slows compile times.
2. **GPU divergence hazards:** On NVPTX and AMDGPU, if an `llvm.assume` depends on a *divergent* per-thread condition inside complex control flow, it can confuse control-flow structurization (`StructurizeCFG`) or uniformity analysis. Grid/block-wide assumptions should be warp-uniform.
3. **Backend blindness to middle-end assumes:** GPU instruction selectors (`NVPTX`, `AMDGPU`) rely heavily on **direct IR attributes** (`align 16`, `noalias`, `nonnull`, `range` metadata) and **`llvm.assume` operand bundles**:
   ```llvm
   call void @llvm.assume(i1 true) ["align"(ptr %p, i32 16), "nonnull"(ptr %p)]
   call void @llvm.assume(i1 true) ["separate_storage"(ptr %out, ptr %in)]
   ```
   Operand bundles communicate facts directly to LLVM's optimizers with **zero ephemeral arithmetic instructions**, and accept *dynamic* runtime values too.

**Design takeaway:** `mover` shouldn't assume that emitting `assume(bool)` is always optimal. Phase 0 must measure `assume(bool)` vs. LLVM operand bundles vs. parameter/load attributes on real Mojo kernels first!

---

## 5. Architectural Design Space

There are three mostly independent design decisions. Here is an honest comparison of the trade-offs.

### Decision A: How Developers Write Contracts (Frontend Surface)

| Option | Example | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **A1. Structured Comments** | `# @requires n > 0 and n % 4 == 0`<br>`# @ensures ret >= 0` | Zero dependency on a `mover` library; stock `mojo` ignores comments automatically; minimal diff in a MAX fork | Comments are **not typechecked** by Mojo (can silently rot on renames); requires a custom parser; cannot easily refer to `comptime` expressions or `TileTensor` methods |
| **A2. Pure-Mojo Library Markers** *(Recommended to explore first)* | `mover.requires(n > 0 and n % 4 == 0)`<br>`mover.aligned(ptr, 16)`<br>`mover.disjoint(out, inp)` | **Mojo itself parses, name-resolves, typechecks, and `comptime`-elaborates every contract!** Zero custom Mojo parser; can compile to `debug_assert` in dev mode, no-op in unverified mode, or verified hints in `mover` mode | Harder to express pure mathematical quantifiers (`forall i`) or `old(x)` without small helper conventions; requires importing `mover` (tiny 1-line import in a MAX fork) |
| **A3. Hybrid** | Pure-Mojo markers for runtime predicates + optional comment directives for spec-only constructs (e.g., `ensures` on return values or module-level axioms) | Gets Mojo typechecking for 95% of kernel predicates while keeping escape hatch for spec-only syntax | Two syntaxes to maintain |

**Why Option A2 is unusually compelling in Mojo:**
In Mojo, a tiny module `mover` can define functions like `requires(cond: Bool)`, `ensures(cond: Bool)`, `aligned[align: Int](ptr)`, `disjoint(a, b)`, and `axiom(cond: Bool, reason: StringLiteral)`.
- Under normal compilation, `mover` can compile them to zero-cost no-ops (or `debug_assert` in debug builds!).
- Under `mover` verification, they lower into recognizable marker calls in the elaborated IR—**after** Mojo has already resolved all `comptime` parameters, traits, overloads, and `TileTensor` static dims!

### Decision B: Where the Verifier Operates (IR Layer)

| Option | How It Works | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **B1. Raw Mojo Source AST** | Parse `.mojo` files (e.g., tree-sitter) and translate functions to SMT | No compiler internals needed; fast initial toy demo | Breaks on real MAX kernels: blind to `comptime` parameters, generics, struct methods, traits, and `TileTensor` algebra |
| **B2. Post-Elaboration LLVM IR** *(Best Phase 1 stepping stone)* | Compile with stock `mojo build --emit=llvm` (with `mover` marker calls preserved at `-O0`/pre-opt), verify SSA IR in Z3, emit verified hints | Works with **stock prebuilt `mojo`** (no hours-long Bazel compiler build!); all `comptime` & generics already resolved; exact bitvector overflow semantics | Loses some high-level Mojo type info (e.g. `TileTensor` structure is lowered to pointers + ints); source-level error reporting requires mapping debug locations back to `.mojo` lines |
| **B3. MLIR Pass in Mojo Compiler (`pop`/`kgen`/`llvm` dialects)** *(Best Phase 2+ target)* | Native pass in a `modular/modular` fork running after elaboration, before LLVM lowering | Cleanest long-term architecture; full access to MLIR `ValueBoundsOpInterface` / `IntegerRangeAnalysis` / `Presburger`; emits optimal LLVM operand bundles, parameter attributes, and custom target-specific lowering rules directly | Higher setup cost (building `modular/modular` via Bazel); maintaining a compiler fork |

**Recommended trajectory:** Start with **B2 (post-elaboration LLVM IR via stock `mojo`)** for rapid Phase 0–1 prototyping and validation, designed with a clean internal verification IR so the solver core plugs straight into **B3 (MLIR pass in a `modular/modular` fork)** in Phase 2!

### Decision C: Proof Engine (Solver)

| Option | Strengths | Limitations |
| :--- | :--- | :--- |
| **C1. SMT Solver — Z3 (Bitvectors + LIA/NIA)** *(Recommended core)* | Industry-standard for automated program verification (used by Verus, Kani, Alive2, Dafny); handles exact fixed-width integer overflow, bitwise ops (`&`, `>>`, power-of-2 alignment), linear & some nonlinear arithmetic, pointer offset arithmetic; produces **concrete counterexamples** when a proof fails | Nonlinear multiplication (`a * b` with two variables) and unbounded loops require loop invariants or bounded/inductive reasoning |
| **C2. MLIR Built-in Analyses (`ValueBoundsOpInterface`, `IntegerRangeAnalysis`, `mlir::presburger`)** | Fast, native C++ inside MLIR, great for propagating linear bounds across `scf.for` / `index` / `arith` ops | Limited to linear/interval domains; doesn't easily prove arbitrary bitwise/alignment or interprocedural `requires`/`ensures` contracts |

**Recommended trajectory:** Use **Z3 (via Python `z3-solver` initially)** as the core contract prover—it is fast to iterate on, mathematically rigorous, and produces human-readable counterexamples. In Phase 2 (inside MLIR), MLIR's `IntegerRangeAnalysis` / `ValueBoundsOpInterface` can act as a fast pre-pass or consumer of verified facts.

---

## 6. How Verification & Trust Boundaries Work (Concrete Sketch)

Consider a simplified kernel helper called from a top-level kernel:

```mojo
fn scale_row(out: UnsafePointer[Float32], inp: UnsafePointer[Float32], n: Int):
    mover.requires(n > 0 and n % 4 == 0)
    mover.requires_aligned[16](out)
    mover.requires_aligned[16](inp)
    mover.requires_disjoint(out, inp)
    ...

fn launch_scale(out: UnsafePointer[Float32], inp: UnsafePointer[Float32], n: Int):
    # Explicit runtime guard (proven by control flow)
    if n <= 0 or n % 4 != 0:
        return
    # Explicit trust-boundary axiom (cannot be proved internally; reported in audit!)
    mover.axiom_aligned[16](out, "caller tensor allocator guarantees 16B alignment")
    mover.axiom_aligned[16](inp, "caller tensor allocator guarantees 16B alignment")
    mover.axiom_disjoint(out, inp, "MAX graph planner guarantees distinct buffers")

    # mover PROVES all preconditions of scale_row hold here!
    scale_row(out, inp, n)
```

What `mover` does:
1. **Checks `launch_scale` → `scale_row` call site:** Given the branch guard (`!(n <= 0 or n % 4 != 0)`) and the declared axioms, Z3 proves `n > 0 and n % 4 == 0`, alignment, and disjointness.
2. **Rejects bugs with counterexamples:** If someone accidentally wrote `if n < 0 or n % 4 != 0:` (forgetting `n == 0`), Z3 fails verification and reports: `Counterexample: n = 0 violates scale_row precondition (n > 0)`.
3. **Emits an Axiom Audit Report** (Rattle-style): Lists every `mover.axiom_*` the build trusts, with file, line, and rationale.
4. **Emits sound compiler hints inside `scale_row`:** Only once verified, `scale_row` gets LLVM `assume` / operand bundles (`align`, `separate_storage`, range info)—enabling 4-wide SIMD loads/stores and eliminating tail checks safely.

---

## 7. Key Risks & Mitigations

| Risk | Why It Matters | Mitigation |
| :--- | :--- | :--- |
| **Hints don't speed up target kernels** | LLVM/Mojo may already optimize a case, or ignore `assume(bool)` on GPU backends | **Phase 0 benchmarks first!** Measure IR, ASM, and wall-clock speedups before building the verifier |
| **Loop invariants are tedious to write** | Loops over dynamic ranges need invariants for inductive SMT proofs | Start with structured/common kernel loops (simple `for i in range(0, n, step)`) where loop invariants (`0 <= i <= n`, `i % step == 0`) can be inferred automatically! |
| **Aliasing / memory model complexity** | Full C/LLVM memory models are notoriously hard to verify | Start with a clean, sound subset: scalar integer/index reasoning + explicit pointer alignment & disjointness contracts (what NN kernels need most) |
| **Building `modular/modular` from source is heavy** | Full LLVM+MLIR+Mojo Bazel builds require significant RAM/disk/time | Prototype Phase 0–1 on stock prebuilt `mojo` (`--emit=llvm`), only moving to a `modular/modular` Bazel build once the core value is empirically proven |
| **Soundness bugs in our IR-to-SMT translation** | A bug in the translator could falsely "prove" an invalid hint | Test with differential/fuzz testing (compare SMT model vs concrete execution), explicit bitwidth modeling, and reject unsupported ops conservatively ("unknown", never "proven") |
