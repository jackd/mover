# Research Note 06: Phase 2A Verified LLVM IR Lowering (Solving All Three Empirical Compiler Gaps)

- **Date:** 2026-12-23
- **ADR:** [ADR-0006](../decisions/ADR-0006-phase2-verified-ir-lowering.md)
- **Toolchain:** Stock `mojo 1.3.0`, `max 26.8.0`, `z3-solver 5.5.0.0`, LLVM `20.1.2` (`opt-20`, `llc-20`)

---

## 1. Plain-English Motivation: Why Source-Level `@llvm.assume` Wasn't Enough

In Phases 0–1.75, `mover` proved contracts using Z3 and then handed facts to Mojo's optimizer by emitting **`@llvm.assume` calls** in source code (`MOVER_MODE=assume`). That unlocked up to **2.24x** CPU speedups and **7.90x** GPU speedups — *but* it also exposed **three hard limits of source-level `@llvm.assume` hints**:

1. **Gap 1 — Pure `@no_inline` helpers lose `memory(none)` (Phase 0 Pitfall 1):**
   In LLVM, `@llvm.assume` is modeled as writing to "inaccessible memory" (`memory(inaccessiblemem: write)`) so the optimizer does not accidentally delete it. Inside a pure `@no_inline` helper like `pure_div4(x)`, that side effect poisons callers: LLVM can no longer delete unused calls (DCE) or hoist loop-invariant calls out of loops (LICM), turning an $O(1)$ hoisted multiply back into an $O(n)$ loop!
2. **Gap 2 — LLVM won't propagate pointer alignment across dynamic row multiplies (`r * cols`):**
   Even when `requires_aligned[16](src_ptr)` and `requires(cols % 4 == 0)` mathematically guarantee every row starts on a 16-byte boundary, LLVM's local `ValueTracking` does not multiply through `r * cols` to prove `align 16` on `load <4 x float>, ptr %p, align 4`. In Phase 1.75, kernel authors had to write manual `prove_aligned[16](row_ptr)` annotations to unlock coalesced 128-bit GPU vector loads (`ld.global.v4.b32`).
3. **Gap 3 — Multi-term GPU bounds checks need branch folding, NOT divergent `@llvm.assume`:**
   In `gpu_bounds_checked`, Z3 easily proves that `idx = r * stride + c` always satisfies `0 <= idx < cap` inside the inner loop. Yet LLVM's local `CVP`/`InstCombine` cannot simplify the inner `if idx >= 0 and idx < cap` from a warp-uniform `assume` placed outside the loop (`1.00x`), while placing `prove(idx >= 0 and idx < cap)` *inside* the loop emits a warp-divergent `@llvm.assume` that **regressed** Tesla T4 runtime to **0.94x** (caught by `[WARN: DIVERGENT_ASSUME]`).

**Phase 2A's key insight:** Instead of squeezing Z3's proofs through fragile source-level `@llvm.assume` calls and hoping LLVM re-discovers them, **`mover` now exports structured, Z3-proven facts (`ProvenModuleFacts`) and applies them directly to the LLVM IR** before `opt-20 -O3` and `llc-20` via `mover lower`.

---

## 2. Architecture: How `mover lower` Works

```
source.mojo
   │  mojo build --emit llvm -g1 -D MOVER_MODE=verify [--target-accelerator sm_80]
   ▼
Unoptimized host `.ll` + GPU sidecar `.nvptx.ll`
   │  parse_llvm_ir()  (records exact 1-indexed `ir_line` on every contract, load/store, branch)
   ▼
ModuleVerifier(..., collect_facts=True)  (Z3 BitVec64 + sound overflow-guarded Int fallback)
   │  SOUNDNESS GATE: aborts with zero output if ANY proof obligation or policy check fails!
   ▼
ProvenModuleFacts  (per-function pure signature attrs, load/store align upgrades, constant branch folds, divergent lines)
   │  lower_llvm_ir()  (src/mover/ir_lower.py)
   ▼
opt-20 -passes=verify   (structural LLVM IR verification on EVERY lowered module!)
   │
   ▼
opt-20 -O3  ──►  llc-20 [-march=nvptx64 -mcpu=sm_80]  ──►  x86_64/ARM64 asm or NVPTX PTX
```

### Soundness Guarantees of Fact Export
- **Intersection across all reachable paths:** A `load`/`store` alignment upgrade is emitted ONLY if Z3 proves alignment $\ge A$ on *every* reachable path to that instruction (taking `min` across paths). A branch is folded to `br i1 true` / `br i1 false` ONLY if Z3 proves it constant on *every* reachable path (non-loop-header branches only).
- **Conservative bailout on truncation:** If path exploration hits `max_paths` or encounters an unsupported loop shape in a function, all per-instruction alignment upgrades and branch folds for that function are cleared automatically.
- **SSA-safe branch folding:** Rewriting `br i1 %cond, label %t, label %f` to `br i1 true, label %t, label %f` keeps all `phi` nodes in the dead successor structurally valid for `opt-20 -passes=verify`, and `opt-20 -O3`'s `SimplifyCFG` cleanly removes the dead block and updates `phi` predecessors.
- **LLVM 22 → LLVM 20 syntax shim (`downgrade_llvm_ir_for_opt20`):** Bridges the 4 syntax differences between stock `mojo 1.3.0`'s bundled LLVM 22 IR and system `llvm-20` (`nocreateundeforpoison`, `captures(none)` → `nocapture`, 1-arg → 2-arg `@llvm.lifetime.{start,end}.p0`, and non-exact decimal/`f0x` float32 literals → LLVM 20 double-encoded `0x<16-hex>`). Empirically verified against host x86_64 IR and **all 13 GPU benchmark kernels** (including all 6 Transformer NN kernels).

---

## 3. Empirical Results: All Three Compiler Gaps Solved

### Fix 1 — Pure `@no_inline` Helpers Preserve `memory(none)` + Caller DCE & LICM

Fixture: [`tests/fixtures/phase2_pure_helper.mojo`](../../tests/fixtures/phase2_pure_helper.mojo) (`pure_div4`, `caller_dce`, `caller_licm` exported with `abi("C")` so LLVM optimizes for arbitrary runtime inputs, not constant-folded arguments).

| Function | `MOVER_MODE=off` (`opt-20 -O3`) | Phase 1 `MOVER_MODE=assume` (`opt-20 -O3`) | **Phase 2A `mover lower` (`opt-20 -O3`)** |
| :--- | :--- | :--- | :--- |
| **`pure_div4(x)`** | `memory(none)`, **7 ops** (`sdiv`, `shl`, `icmp`, `ashr`, `select`, `add`, `ret`) | `memory(inaccessiblemem: write)`, `lshr 2` + `@llvm.assume` | **`memory(none)`**, **2 ops (`lshr i64 %0, 2`, `ret`)**, **0 `@llvm.assume`** |
| **`caller_dce(x)`** | `memory(none)`, **0 calls** (dead call deleted) | **REGRESSED:** `memory(inaccessiblemem: write)`, **keeps dead `tail call @pure_div4`** | **`memory(none)`**, **0 calls** (`add nuw i64 %0, 1`, `ret`) |
| **`caller_licm(x, n)`** | `memory(none)`, hoisted out of loop → `mul` (**O(1)**) | **REGRESSED:** `memory(inaccessiblemem: write)`, **calls `@pure_div4` inside O(n) loop!** | **`memory(none)`**, hoisted out of loop → `mul` (**O(1)**) + tighter `icmp eq %1, 0` |

**Before (Phase 1 `MOVER_MODE=assume`):**
```llvm
; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(inaccessiblemem: write)
define dso_local range(i64 0, 2305843009213693952) i64 @pure_div4(i64 noundef %0) {
  %2 = icmp sgt i64 %0, -1
  tail call void @llvm.assume(i1 %2)
  %3 = lshr i64 %0, 2
  ret i64 %3
}
; caller_dce STILL calls @pure_div4(x), and caller_licm runs an O(n) loop calling @pure_div4(x)!
```

**After (Phase 2A `mover lower`):**
```llvm
; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(none)
define dso_local range(i64 0, 2305843009213693952) i64 @pure_div4(i64 noundef range(i64 0, -9223372036854775808) %0) {
  %2 = lshr i64 %0, 2
  ret i64 %2
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(none)
define dso_local range(i64 1, -9223372036854775807) i64 @caller_dce(i64 noundef range(i64 0, -9223372036854775808) %0) {
  %2 = add nuw i64 %0, 1
  ret i64 %2
}
```
Notice how `pure_div4` gets the **exact same `lshr i64 %0, 2`** optimization *solely* from its parameter attribute `range(i64 0, -9223372036854775808)` with **zero `@llvm.assume` instructions**, so LLVM keeps `memory(none)` and both caller DCE and caller LICM work at full strength!

---

### Fix 2 — Automatic NVPTX 128-Bit `ld/st.global.v4.b32` Without Manual `prove_aligned`

Fixture: `gpu_auto_align16_vec4` in [`tests/fixtures/phase2_gpu_kernels.mojo`](../../tests/fixtures/phase2_gpu_kernels.mojo) — declares **only** `requires_aligned[16](dst_ptr)`, `requires_aligned[16](src_ptr)`, and `requires(cols % 4 == 0)` with **zero `prove_aligned[16]` calls** inside the kernel body.

`mover`'s Z3 verifier auto-infers the inductive loop congruence `((c - tid * 4) & 3) == 0` for the symbolic stride `step = bdim * 4`, proves `(dst_ptr + (r * cols + c) * 4) & 15 == 0` and `(src_ptr + (r * cols + c) * 4) & 15 == 0` across all paths, and upgrades `align 4` → `align 16` directly on the vector `load`/`store` instructions:

| Mode (`sm_80` PTX) | Total PTX Insns | `ld.global.v4` | `st.global.v4` | Scalar `ld.global.f32` | Scalar `st.global.f32` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Phase 0 (`MOVER_MODE=off`) | 41 | 0 | 0 | 4 | 4 |
| Phase 1 (`MOVER_MODE=assume`, no manual `prove_aligned`) | 41 | 0 | 0 | 4 | 4 |
| **Phase 2A (`mover lower`, no manual `prove_aligned`)** | **37** | **1** | **1** | **0** | **0** |

On the full 6-kernel Transformer suite (`benchmarks/gpu_kernels/gpu_nn_kernels.mojo`), `mover lower --target-accelerator sm_80` automatically upgraded **22 vector loads/stores** to `align 16` across RMSNorm, Softmax, RoPE, MatMul, SwiGLU, and MHA QK^T and passed `opt-20 -passes=verify` + `llc-20` on **all 13 GPU kernels** (7 microbenchmarks + 6 Transformer kernels).

---

### Fix 3 — Direct NVPTX Bounds-Check Elimination Without Divergent `@llvm.assume`

Fixture: `gpu_auto_bounds_fold` (proven) vs. `gpu_unproven_control` (negative soundness control) in [`tests/fixtures/phase2_gpu_kernels.mojo`](../../tests/fixtures/phase2_gpu_kernels.mojo) — **zero `prove(...)` calls** anywhere in the kernel!

| Kernel & Mode (`sm_80` PTX) | Total PTX Insns | Branches | Loads `cap` (`_param_5`)? | Inner-Loop Bounds Check (`setp.lt 0` / `setp.ge cap`) |
| :--- | ---: | ---: | :--- | :--- |
| `gpu_auto_bounds_fold` — Phase 0 (`off`) | 35 | 3 | Yes | Present inside inner loop |
| `gpu_auto_bounds_fold` — Phase 1 (`assume`) | 35 | 3 | Yes | Present inside inner loop |
| **`gpu_auto_bounds_fold` — Phase 2A (`mover lower`)** | **31** | **2** | **No (eliminated!)** | **Completely eliminated (0 `@llvm.assume`, 0 warnings!)** |
| `gpu_unproven_control` — Phase 2A (`mover lower`) | 39 | 6 | Yes | **Preserved (soundness control: unproven branch NOT folded)** |

Resulting inner loop of `gpu_auto_bounds_fold` under Phase 2A `mover lower --emit asm --target-accelerator sm_80`:
```ptx
$L__BB0_2:                              // %.lr.ph (Depth=1)
	add.s64 	%rd20, %rd2, %rd22;
	add.s64 	%rd21, %rd1, %rd22;
	ld.global.f32 	%f1, [%rd21];
	fma.rn.f32 	%f2, %f1, 0f3FC00000, 0f3E800000;
	st.global.f32 	[%rd20], %f2;
	add.s64 	%rd23, %rd23, %rd5;
	add.s64 	%rd22, %rd22, %rd7;
	setp.lt.s64 	%p4, %rd23, %rd13;
	@%p4 bra 	$L__BB0_2;
```
On the existing `benchmarks/gpu_kernels/gpu_phase0_hints.mojo` benchmark suite (`gpu_bounds_checked`), `mover lower` also deterministically folds the inner bounds check (`Branches folded: 1`, `Mem align upgrades: 4`) after routing loop auto-invariant checks through the hybrid BV64 + overflow-guarded Int prover (`_check_entails`).

---

## 4. Phase 2B Integration Blueprint: Upstream `modular/modular` C++ Pass

Because Phase 2A cleanly separates **proof generation (`ProvenModuleFacts`)** from **IR rewriting (`ir_lower.py`)**, porting Phase 2A directly into Modular's open-source compiler (`modular/modular`) requires **zero changes to `mover`'s Z3 verifier** and maps 1-to-1 onto a small LLVM C++ `PassInfoMixin` pass:

| Component | Phase 2A (`mover` standalone) | Phase 2B (`modular/modular` C++ pass) |
| :--- | :--- | :--- |
| **Pass location** | [`src/mover/ir_lower.py`](../../src/mover/ir_lower.py) | `Mojo/lib/Compiler/ObjectCompiler/LLVM/Transforms/ApplyMoverFacts.cpp` (alongside `SetFunctionAttributes.cpp`) |
| **Pipeline hook** | Before `opt-20 -O3` | `Mojo/lib/Compiler/ObjectCompiler/LLVMPassesPipeline.cpp` — run once right before `buildPerModuleDefaultPipeline(OptLevel)` |
| **Gap 1 (Pure helpers)** | `_rewrite_define_header` + strip `__mover_*` | `F.addParamAttr(i, Attribute::getWithRange(Ctx, ConstantRange(lo, hi)))`, `F.addRetAttr(...)`, `CI->eraseFromParent()` |
| **Gap 2 (Mem alignment)** | `_ALIGN_TOKEN_RE` on `load`/`store` | `LI->setAlignment(Align(provenAlign))`, `SI->setAlignment(Align(provenAlign))` |
| **Gap 3 (Branch folding)** | `br i1 %c` → `br i1 true/false` | `BI->setCondition(ConstantInt::get(Type::getInt1Ty(Ctx), val))` (let `SimplifyCFGPass` clean up phis & dead blocks) |
| **LLVM version shim** | `downgrade_llvm_ir_for_opt20` (4 rules) | **Eliminated** (runs in-process on Mojo's native LLVM 22 `llvm::Module`!) |
| **Artifact delivery** | Standalone `.ll` / `.s` / `.ptx` via `mover lower` | Native single-command `mojo build` / MAX kernel compilation (CPU executables + live CUDA cubin launch!) |

### Recommended Next Milestone (Phase 2B / Phase 3)
1. **Native Executable / GPU Runtime Verification for Phase 2A:** Link `mover lower --emit asm` PTX via CUDA driver (`cuModuleLoadData`) or `clang++` for CPU object files to benchmark Phase 2A's live T4 speedup on `gpu_bounds_checked` (measuring the exact runtime win from eliminating the inner-loop bounds check!) and `caller_licm`.
2. **Upstream C++ Pass Prototype (Phase 2B):** When a high-memory build host (32–64 GiB RAM) is available, serialize `ProvenModuleFacts` as JSON (matching `mover lower --json`) and consume it from `ApplyMoverFactsPass` inside `modular/modular/Mojo/lib/Compiler/ObjectCompiler/LLVMPassesPipeline.cpp`.
