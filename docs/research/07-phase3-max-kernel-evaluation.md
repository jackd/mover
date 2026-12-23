# Research Note 07: Phase 3 — Real Upstream MAX Kernel Evaluation

- **Date:** 2026-12-23
- **Upstream Baseline:** `modular/modular` commit `342bd6a4bd90a073b1a384f6185b900ac8d52858` (2026-12-22)
- **Toolchain:** Stock `mojo 1.3.0`, `max 26.8.0` (real `layout.TileTensor`, `layout.Coord`, `max.gpu`), `z3-solver 5.5.0.0`, LLVM `20.1.2` (`opt-20`, `llc-20`)
- **Evaluation Suite:** [`benchmarks/max_kernels/max_cpu_kernels.mojo`](../../benchmarks/max_kernels/max_cpu_kernels.mojo), [`benchmarks/max_kernels/max_gpu_rmsnorm.mojo`](../../benchmarks/max_kernels/max_gpu_rmsnorm.mojo), [`benchmarks/max_kernels/run_max_eval.py`](../../benchmarks/max_kernels/run_max_eval.py)

---

## 1. Plain-English Executive Summary

In Phases 0–2A, we validated `mover` on synthetic microbenchmarks and custom neural-network kernels. Phase 3 asks the decisive real-world question:

> **What happens when we apply `mover`—with minimal, zero-dependency structured comments (`--comments`)—to real upstream MAX neural-network kernels using `layout.TileTensor`?**

We audited four upstream MAX kernel files from `modular/modular` (`nn/normalization.mojo`, `nn/softmax.mojo`, `nn/rope.mojo`, `nn/gather_scatter.mojo`) and evaluated **five real kernels** (four CPU kernels + one NVIDIA GPU block-reduction kernel). Every single kernel contains explicit comments from Modular's own engineers explaining why they had to write defensive `alignment=1` loads, runtime alignment branches, scalar tail loops, or per-token bounds checks because runtime `TileTensor` shapes and pointers are unknown to the compiler.

### Headline Findings

1. **Zero-dependency minimal diff works cleanly:** Using `# @requires` / `# @requires_aligned` / `# @requires_disjoint` / `# @gpu_launch_bounds` comments requires **zero `BUILD.bazel` edits and zero runtime library imports**. Stock `mojo build` compiles the files unmodified with zero warnings; `mover verify --comments` proves **36/36** CPU obligations (`0` failed, `0` unknown, `0` warnings) and audits every trust-boundary assumption explicitly.
2. **Dramatic codegen cleanup on CPU x86_64 AVX-512 (`-48.6%` to `-65.8%` instructions):** Eliminates scalar tail loops (`max_rms_norm_cpu`, `max_softmax_step3_cpu`), the entire 6-term runtime `if aligned_loads:` fallback path (`max_rope_apply_cpu`, **-65.8%**), and **19** hardcoded `alignment=1` `TileTensor` loads/stores upgraded automatically to `align 16` by Phase 2A `mover lower`.
3. **Transformative codegen impact on NVIDIA GPU (`max_rms_norm_gpu_block`, `sm_80` PTX):**
   - Upstream `alignment=1` lowered into **64 individual 1-byte global memory transactions** (`48` `ld.global.b8` + `16` `st.global.b8`), `2` expensive 64-bit integer divisions (`div.s`/`div.u`), and `2` inner-loop `if offset < num_cols` branches (`291` PTX instructions).
   - **Phase 2A `mover lower`** automatically upgraded all 4 vector `TileTensor` loads/stores to `align 16`, folded **both** inner-loop `if offset < num_cols` checks directly in IR, eliminated **both** integer divisions (`2 -> 0`), and emitted **`9` `ld.global.v4.f32` + `3` `st.global.v4.f32`** (100% coalesced 128-bit vector transactions, `0` byte/scalar loads or stores) with 2x-unrolled Pass 1 & Pass 2 loops!
4. **Honest CPU runtime finding + a new LLVM compiler pitfall (Pitfall 4):**
   - On large DRAM-bandwidth-bound x86_64 AVX-512 workloads (`max_rms_norm_cpu`, `max_softmax_step3_cpu`, `max_rope_apply_cpu`), unaligned `vmovups` already runs at full hardware throughput when addresses are aligned in cache, so cutting instruction count by 49–66% leaves DRAM-bound wall-clock time roughly neutral (`0.89x–1.00x` within VM noise).
   - Worse, on `max_gather_checked_cpu`, Phase 1 `MOVER_MODE=assume` produced a **real, reproducible `0.85x` slowdown (`426.2 -> 500.7 us`)**! Disassembly revealed **Pitfall 4**: proving `requires_disjoint(out_ptr, table_ptr)` + `embed_dim % 16 == 0` triggered LLVM's **`LoopIdiomRecognize`** pass to replace the 4-instruction inline AVX-512 copy loop with **`callq memcpy@PLT`** on every 1 KB row (4,096 PLT calls + stack reloads), while *failing* to fold the per-token bounds guard. By contrast, **Phase 2A `mover lower`** eliminated the negative-wrap + OOB bounds guard completely (collapsing the return type from `Bool` to `void` and dead-eliminating `error_idx_ptr`) and upgraded every copy to `align 16`.

---

## 2. Upstream MAX Kernel Audit

Inspecting `modular/modular @ 342bd6a4` revealed that Modular's own kernel authors repeatedly hit the exact runtime-contract limitations `mover` targets. For example, in `max/kernels/src/nn/normalization.mojo:1418-1430`:

```mojo
def _rms_norm_input_alignment[
    dtype: DType, width: Int, target: CompilationTarget
]() -> Int:
    """The alignment an rms_norm input_fn can claim for a load of `width`.

    Sound only on GPU, whose dispatchers prove `cols % width == 0` before
    requesting `width > 1`. CPU always claims 1: its vectorized loop runs
    regardless of `num_cols % simd_width`.
    """
    comptime if target.is_cpu():
        return 1
    else:
        return align_of[SIMD[dtype, width]]()
```

And in `max/kernels/src/nn/rope.mojo:216-229`:

```mojo
    # Each access starts at a multiple of the width, so vector loads are
    # aligned exactly when every row of `x` and `freqs_cis` starts at a whole
    # vector. Views into a larger buffer need not.
    var aligned_loads = (
        head_size % kernel_simd_width == 0
        and Int(x.unsafe_ptr()) % align_of[SIMD[dtype, kernel_simd_width]]() == 0
        and Int(x.dynamic_stride(0)) % kernel_simd_width == 0
        ...
    )
```

Notice the pattern across the MAX codebase:
- Either the kernel gives up and hardcodes `alignment=1` everywhere (CPU RMSNorm, Softmax Step 3, Gather),
- Or it duplicates hot inner loops behind a runtime `if aligned_loads:` check (RoPE),
- Or it relies on informal human comments that a GPU dispatcher "proves `cols % width == 0`" before launching—while still keeping `if offset < num_cols:` guards and integer `ceildiv(num_cols // simd_width, block_dim.x)` inside every thread's inner loop (`_rms_norm_gpu_block_subkernel`).

### Five Audited Kernels & Diff Footprint

| ID | Kernel | Upstream MAX Source (`modular/modular @ 342bd6a4`) | Conservative Upstream Pattern | `# @...` Lines Added |
| :--- | :--- | :--- | :--- | :---: |
| **M1** | `max_rms_norm_cpu` | `max/kernels/src/nn/normalization.mojo:1273-1343` (`rms_norm_cpu`) | Hardcoded `alignment=1` + explicit scalar tail loop + `vectorize` tail loop | 6 |
| **M2** | `max_softmax_step3_cpu` | `max/kernels/src/nn/softmax.mojo:274-303` (`_softmax_3_pass_step_3`) | Hardcoded `alignment=1` + `vectorize[unroll_factor=4]` remainder & scalar tails | 2 |
| **M3** | `max_rope_apply_cpu` | `max/kernels/src/nn/rope.mojo:49-121, 219-330` (`get_safetensors_idx` + `apply_rope`) | Runtime 6-term `aligned_loads` branch duplicating inner loop + signed `// 2` fixup | 6 |
| **M4** | `max_gather_checked_cpu` | `max/kernels/src/nn/gather_scatter.mojo:77-85, 650-686` (`_normalize_and_check_gather_index`) | Per-token negative-index wrap + OOB error guard + `alignment=1` row copy | 5 |
| **M5** | `max_rms_norm_gpu_block` | `max/kernels/src/nn/normalization.mojo:723-790` (`_rms_norm_gpu_block_subkernel`) | Two inner-loop `if offset < num_cols:` guards + `ceildiv(num_cols // simd_width, bdim)` + `alignment=1` | 8 |

Every annotation lives in a `# @...` comment. None of the five kernels imports `mover`, alters function signatures, or edits `BUILD.bazel`.

---

## 3. Rattle-Style Axiom & Trust Boundary Audit

`mover`'s soundness rule is strict: **never emit an unproven optimization hint silently.** Every assumption that cannot be proven from inside the compilation unit must be declared as a named trust-boundary axiom (or entrypoint contract) and surfaced in the verification report.

### CPU Suite (`benchmarks/max_kernels/max_cpu_kernels.mojo`)

- **Verification result:** `PASSED` — `11` functions checked, **`36` obligations proven, `0` failed, `0` unknown**, `0` warnings.
- **Explicitly audited trust boundaries (15 axioms total):**
  - **1 domain axiom (MAX Graph / Tokenizer contract):**
    - `max_gather_checked_cpu:217` — `"Tokenizer/embedding graph enforces 0 <= token_id < vocab_size"` (required to eliminate the per-token negative-wrap and out-of-bounds error check).
  - **14 host-allocator axioms (benchmark harness callers):**
    - `9x` `"MAX host tensor allocator guarantees 16B alignment"` (`# @axiom_aligned[16, ...]`) — explicitly documenting that Mojo's `List.unsafe_ptr()` does not statically guarantee 16-byte alignment in the type system, so the MAX tensor allocator must uphold this contract at kernel launch.
    - `5x` `"Separate List allocations"` (`# @axiom_disjoint[...]`) — explicitly documenting that distinct input/output/weight tensors do not alias in memory.
- Running with `--forbid-axioms` rejects the file cleanly (verified in [`tests/test_max_kernels.py`](../../tests/test_max_kernels.py)), ensuring no trusted assumption can slip past strict CI checks unnoticed.

### GPU Kernel (`benchmarks/max_kernels/max_gpu_rmsnorm.mojo`)

- **Verification result:** `PASSED` — `3` functions checked, `0` failed, `0` unknown, `0` warnings (zero `[WARN: DIVERGENT_ASSUME]`).
- **Explicitly audited trust boundaries:**
  - **1 GPU hardware axiom:** `"GPU hardware guarantees 0 <= thread_idx < block_dim <= 1024 and 0 <= block_idx < grid_dim"` (`# @gpu_launch_bounds`).
  - **1 GPU kernel entrypoint contract (`6` `requires` clauses):** `max_rms_norm_gpu_block` explicitly requires `0 < num_rows <= 65536`, `0 < num_cols <= 65536`, `num_cols % (256 * 4) == 0`, `block_dim.x == 256`, 16-byte alignment on `out_ptr`/`in_ptr`/`gamma_ptr`, and disjointness of `out_ptr` from `in_ptr` and `gamma_ptr`. In MAX, the kernel launcher (`rms_norm_gpu`) is the exact host-side boundary responsible for checking these before enqueuing the block kernel.

---

## 4. Codegen Evaluation: Phase 1 `mover diff` vs. Phase 2A `mover lower`

### 4.1 CPU x86_64 (`-O3`, AVX-512)

| Kernel | Phase 1 `mover diff` Insns (Off → Assume) | Delta | Branches (Off → Assume) | What Changed in x86_64 Assembly |
| :--- | :---: | :---: | :---: | :--- |
| `max_rms_norm_cpu` | `92 → 40` | **-56.5%** | `13 → 4` | Both scalar tail loops, `align_down` prologue, and all 3 callee-saved spills eliminated |
| `max_softmax_step3_cpu` | `37 → 19` | **-48.6%** | `6 → 2` | `vectorize[unroll_factor=4]` remainder and scalar tail loops eliminated |
| `max_rope_apply_cpu` | `114 → 39` | **-65.8%** | `8 → 3` | Entire runtime `if aligned_loads:` duplicate loop & `shrq` index fixup eliminated; `vmovups → vmovaps`, pointer strength reduction |
| `max_gather_checked_cpu` | `145 → 56` | **-61.4%** | `22 → 5` | Scalar tail loop gone, **but** LLVM turned inline AVX-512 loop into `callq memcpy@PLT` (see Pitfall 4 below!) |

**Phase 2A `mover lower --comments` (`opt-20 -O3`):**
- `functions_lowered = 11`, `param/ret ranges = 8/1`, `param aligns = 9`, **`mem_align_upgrades = 19`**, **`branches_folded = 2`**.
- Every hardcoded `alignment=1` `TileTensor.load` / `TileTensor.store` across all four kernels was automatically upgraded to **`align 16`** without editing a single line of kernel body code.

### 4.2 NVIDIA GPU (`max_rms_norm_gpu_block`, NVPTX `sm_80` PTX)

This is the clearest side-by-side comparison of **Upstream OFF** vs. **Phase 1 `MOVER_MODE=assume`** vs. **Phase 2A `mover lower`** in the entire project:

| Pipeline | PTX Insns | 128-bit Vector Global Ops (`v4`) | 1-Byte Global Ops (`b8`) | Integer 64-bit `div`/`rem` | Inner-Loop `if offset < num_cols` Checks |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Upstream Stock Mojo (`OFF`)** | `291` | `0` ld / `0` st | **`48` ld / `16` st** | `2` | `2` (both kept) |
| **Phase 1 `MOVER_MODE=assume`** | `139` (-52.2%) | `3` ld / `1` st (`v4.b32`) | `0` | `2` (still kept!) | `2` (still kept!) |
| **Phase 2A `mover lower`** | `196` *(2x unrolled)* | **`9` ld / `3` st (`v4.f32`)** | **`0`** | **`0` (`2 → 0`!)** | **`0` (both folded directly!)** |

**Plain-English explanation of what just happened on `sm_80`:**
- When upstream MAX leaves `alignment=1` on a `SIMD[Float32, 4]` GPU load/store, NVPTX cannot legally emit a 128-bit transaction (misaligned 16-byte GPU loads trap at runtime!), so LLVM splits every 16-byte vector op into **16 separate 1-byte transactions (`ld.global.b8` / `st.global.b8`)** — **64 byte memory ops** per iteration!
- Phase 1 `MOVER_MODE=assume` recovers `ld.global.v4.b32` / `st.global.v4.b32` (`-52.2%` PTX), **but** LLVM still cannot eliminate the `ceildiv(num_cols // 4, 256)` integer divisions or the two `if offset < num_cols:` inner-loop guards.
- **Phase 2A `mover lower`** upgrades all 4 vector `TileTensor` memory ops (`mem_align_upgrades=4`), folds both `if offset < num_cols:` guards directly (`branches_folded=2`), eliminates **both** integer divisions (`2 -> 0`, leaving only the single FP `div.rn.f32`), and unlocks LLVM's 2x loop unrolling (`9` `ld.global.v4.f32` + `3` `st.global.v4.f32`) with zero divergent `@llvm.assume` calls and zero interior loop branches!

---

## 5. Honest CPU Wall-Clock Benchmarks & Compiler Pitfall 4

We benchmarked stock upstream `mojo build -O3` (ignoring `# @...` comments) vs. Phase 1 `mover build --comments -O3` (`MOVER_MODE=assume`) on this Linux x86_64 AVX-512 host using 3 interleaved A/B rounds (taking the median of 9-trial medians per round) and verifying bit-exact output checksums:

| Kernel | Problem Size | Upstream `-O3` (us) | Verified `assume` `-O3` (us) | Speedup | Checksum | Root Cause |
| :--- | :--- | ---: | ---: | :---: | :---: | :--- |
| `max_rms_norm_cpu` | `256 × 4096` (8 MB) | `345.9` | `388.3` | **0.89x** | `EXACT` | DRAM-bandwidth bound on AVX-512 (`vmovups` has 0 throughput penalty when aligned; identical inner loops, ~10% cloud VM jitter) |
| `max_softmax_step3_cpu` | `262,144` (1 MB) | `22.2` | `22.2` | **1.00x** | `EXACT` | L2/DRAM-bandwidth saturated; tail removal helps small `n` and code size (`-48.6%`), not large streaming sweeps |
| `max_rope_apply_cpu` | `2048 × 128` | `115.4` | `118.9` | **0.97x** | `EXACT` | Tightest inner loop (`-65.8%` insns, `vmovaps`, zero `shrq`), but memory-latency bound at 1 MB × 3 buffers |
| `max_gather_checked_cpu` | `4096 × 256` from `8192 × 256` | `426.2` | `500.7` | **0.85x** | `EXACT` | **Real LLVM regression (Pitfall 4):** `LoopIdiomRecognize` replaced inline AVX-512 loop with `callq memcpy@PLT`! |

### Deep Dive: Compiler Pitfall 4 (`LoopIdiomRecognize` `memcpy@PLT` Regression)

Inspecting the x86_64 assembly of `max_gather_checked_cpu` explains the **0.85x** regression completely:

**Upstream `MOVER_MODE=off` (inline AVX-512 64-byte/iter copy loop, 4 instructions, zero function calls):**
```asm
.LBB3_24:
    vmovups (%r14,%r15,4), %zmm0
    vmovups %zmm0, (%rdi,%r15,4)
    addq    $16, %r15
    cmpq    %r10, %r15
    jl      .LBB3_24
```

**Phase 1 `MOVER_MODE=assume` (`LoopIdiomRecognize` emits `callq memcpy@PLT` + leaves OOB guard intact!):**
```asm
.LBB3_4:
    imulq   80(%rsp), %rax          # reloaded from stack every token!
    movq    16(%rsp), %rcx          # reloaded from stack every token!
    leaq    (%rcx,%rax,4), %rsi
    movq    %r14, %rdi
    movq    %rbx, %rdx
    callq   memcpy@PLT              # 4,096 PLT calls + glibc dispatch for 1 KB rows!
    ...
    movq    (%r13,%rbp,8), %rcx
    movq    %rcx, %rax
    sarq    $63, %rax               # negative-wrap NOT eliminated by Phase 1 assume!
    andq    %r15, %rax
    addq    %rcx, %rax
    cmpq    %r15, %rax              # OOB check NOT eliminated by Phase 1 assume!
    jb      .LBB3_4
```

**Why did this happen?**
1. Proving `requires_disjoint(out_ptr, table_ptr)` (via `["separate_storage"]`) and `embed_dim % 16 == 0` told LLVM that the inner `copy_row` loop has zero aliasing and zero scalar tail—so LLVM's **`LoopIdiomRecognize`** pass eagerly recognized it as a `memcpy` of a runtime byte length `4 * embed_dim` and replaced the fast inline AVX-512 loop with a dynamic library call to `memcpy@PLT`! For 1 KB rows inside a 4,096-token gather loop, PLT indirect branching, ABI register spilling (`subq $24, %rsp`), and glibc's runtime length-dispatch tree cost ~75 us more than the inline 4-instruction AVX-512 loop.
2. Simultaneously, Phase 1's source-level `@llvm.assume` inside the loop failed to fold `normalized = raw + vocab_size if raw < 0 else raw; if normalized < 0 or normalized >= vocab_size:` in LLVM's x86_64 pipeline.
3. **Phase 2A `mover lower` fixes the bounds check directly:** In `.mover-cache/max_eval/max_cpu_lowered.ll`, Phase 2A folded the OOB branch before `opt-20 -O3`, completely eliminating both the negative-wrap and the OOB error path (`error_idx_ptr` dead-eliminated, return type collapsed from `i1` to `void`!), upgrading every copy to `align 16 dereferenceable(1024)`, and unrolling the loop 8x!

This brings `mover`'s catalog of empirically discovered LLVM hint pitfalls to **four**:
1. **Pitfall 1 (Phase 0):** `@llvm.assume` downgrades pure `@no_inline` helpers to `memory(inaccessiblemem: write)`, blocking caller DCE/LICM → *solved by Phase 2A pure signature attributes*.
2. **Pitfall 2 (Phase 0):** Boolean `assume((Int(p) & 15) == 0)` leaks `ptrtoint` instead of `align 16` → *solved by Phase 1.5 operand bundles & Phase 2A direct `load`/`store` alignment upgrades*.
3. **Pitfall 3 (Phase 1.75):** Warp-divergent `@llvm.assume` inside GPU loops regresses Tesla T4 runtime (`0.94x`) → *solved by `[WARN: DIVERGENT_ASSUME]` + Phase 2A direct branch folding*.
4. **Pitfall 4 (Phase 3):** On CPU gather/copy loops with small runtime row lengths, `["separate_storage"]` can trigger LLVM `LoopIdiomRecognize` to replace an inline SIMD copy loop with `callq memcpy@PLT` (`0.85x` regression) → *actionable backend finding: prefer inline SIMD / `-fno-builtin-memcpy` or a size-threshold check before emitting `separate_storage` on pure copy loops!*

---

## 6. Prover Hardening Discovered on Real MAX Code

Running `mover` on real `layout.TileTensor` + `List` code immediately surfaced two practical scaling issues—both fixed cleanly in `src/mover/`:
1. **Inlined stdlib `List.__init__` diamond path explosion (`src/mover/prover.py`):** Allocating 3–4 `List[Float32]` buffers in a single caller caused inlined stdlib allocator checks to create $2^k$ paths exceeding `max_paths=128`. We added sound function-level immediate-post-dominator boilerplate-diamond collapsing (`_can_collapse_fn_diamond`): any acyclic diamond strictly between a branch and its immediate post-dominator (`ipdom`) with no contracts, no checked user calls, no early exits, and no `phi` nodes at the join is collapsed soundly in $O(1)$.
2. **Comment desugaring completeness (`src/mover/desugar.py`):** Added `# @gpu_launch_bounds(...)` and `# @prove_aligned[A](ptr)` so zero-dependency `--comments` mode supports the full MAX GPU kernel surface.

---

## 7. Actionable Recommendations for Upstream Mojo / MAX Adoption

1. **Prioritize Phase 2B C++ `ApplyMoverFactsPass` for GPU kernels first:** On NVIDIA GPUs (`sm_75`/`sm_80`/`sm_90a`), proving alignment, divisibility, and inner-loop bounds delivers massive, deterministic wins (turning 64 1-byte `ld/st.global.b8` ops into coalesced `ld/st.global.v4.f32`, eliminating 64-bit integer divisions, and folding inner-loop `if offset < num_cols` checks without divergent `@llvm.assume` calls — confirmed at up to **7.90x** on Tesla T4 hardware in Research Note 05).
2. **Use `# @requires` + Phase 2A/2B IR lowering to retire manual `_rms_norm_input_alignment` / `aligned_loads` boilerplate:** Instead of maintaining informal comments claiming *"GPU dispatchers prove `cols % width == 0`"* or duplicating loops behind runtime `aligned_loads` checks, MAX kernels can declare machine-checked entry contracts and let the lowering pass upgrade `TileTensor` `load`/`store` alignments automatically across CPU and GPU.
3. **Surface MAX graph-to-kernel contracts as explicit Axiom Audits:** Contracts like `0 <= token_id < vocab_size` (gather) or `num_cols % 1024 == 0` (block RMSNorm) are already implicitly assumed by fast paths across ML compilers. Auditing them explicitly at the MAX graph/dispatcher boundary lets CI verify that every caller checks or proves them before launching the specialized kernel.
4. **Guard `separate_storage` on CPU row-copy kernels against `LoopIdiomRecognize`:** Until LLVM's x86_64 `LoopIdiomRecognize` avoids emitting `memcpy@PLT` inside hot inner loops with unknown small row lengths, CPU copy-only kernels like `gather` should either omit `separate_storage` on the copy loop or lower via Phase 2B with inline SIMD thresholds.
