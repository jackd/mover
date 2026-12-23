"""Phase 0 hint-effectiveness microbenchmarks and IR/ASM study (CPU).

Measures both codegen impact (optimized LLVM IR & target assembly) and runtime
execution speed across five representative neural-network kernel patterns:
  B1: div_mod_index   - signed floor-div/mod index unpacking (idx // 64, idx % 64)
  B2: span_scale      - Span bounds-check elimination on dynamic runtime length n
  B3: vec_affine      - std.algorithm.vectorize[4] scalar tail-loop elimination
  B4: gather_checked  - embedding/gather inner-loop bounds-guard elimination
  B5: runtime_pow2    - diagnostic test: runtime power-of-2 divisor & alignment assume
"""

from std.algorithm import vectorize
from std.compile import compile_info
from std.sys.intrinsics import assume
from std.time import perf_counter_ns


# ---------------------------------------------------------------------------
# B1: Coordinate unpacking (2D/ND tensor index math)
# ---------------------------------------------------------------------------
@no_inline
def b1_div_mod_base(
    indices: Span[Int, MutAnyOrigin],
    n: Int,
    cols: Int,
) -> Int:
    var acc = 0
    for i in range(n):
        var idx = indices.unsafe_ptr().unsafe_load(i)
        var row = idx // 64
        var col = idx % 64
        acc += row * cols + col
    return acc


@no_inline
def b1_div_mod_assumed(
    indices: Span[Int, MutAnyOrigin],
    n: Int,
    cols: Int,
) -> Int:
    assume(n >= 0)
    var acc = 0
    for i in range(n):
        var idx = indices.unsafe_ptr().unsafe_load(i)
        assume(idx >= 0)
        var row = idx // 64
        var col = idx % 64
        acc += row * cols + col
    return acc


# ---------------------------------------------------------------------------
# B2: Span bounds-check elimination
# ---------------------------------------------------------------------------
@no_inline
def b2_span_scale_base(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
    a: Float32,
    b: Float32,
):
    for i in range(n):
        dst[i] = src[i] * a + b


@no_inline
def b2_span_scale_assumed(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
    a: Float32,
    b: Float32,
):
    assume(n >= 0 and n <= len(dst) and n <= len(src))
    for i in range(n):
        dst[i] = src[i] * a + b


# ---------------------------------------------------------------------------
# B3: std.algorithm.vectorize[4] scalar tail-loop elimination
# ---------------------------------------------------------------------------
@no_inline
@__allow_legacy_any_origin_fields
def b3_vec_affine_base(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
    a: Float32,
    b: Float32,
):
    var d = dst.unsafe_ptr()
    var s = src.unsafe_ptr()

    def body[width: Int](i: Int) {imm d, imm s, imm a, imm b}:
        var v = s.unsafe_load[width=width](i)
        d.unsafe_store(i, v * a + b)

    vectorize[4](n, body)


@no_inline
@__allow_legacy_any_origin_fields
def b3_vec_affine_assumed(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
    a: Float32,
    b: Float32,
):
    assume(n >= 0 and n % 4 == 0)
    var d = dst.unsafe_ptr()
    var s = src.unsafe_ptr()

    def body[width: Int](i: Int) {imm d, imm s, imm a, imm b}:
        var v = s.unsafe_load[width=width](i)
        d.unsafe_store(i, v * a + b)

    vectorize[4](n, body)


# ---------------------------------------------------------------------------
# B4: Gather / embedding lookup bounds-guard elimination
# ---------------------------------------------------------------------------
@no_inline
def b4_gather_base(
    dst: Span[Float32, MutAnyOrigin],
    table: Span[Float32, MutAnyOrigin],
    indices: Span[Int, MutAnyOrigin],
    n: Int,
):
    for i in range(n):
        var idx = indices[i]
        dst[i] = table[idx]


@no_inline
def b4_gather_assumed(
    dst: Span[Float32, MutAnyOrigin],
    table: Span[Float32, MutAnyOrigin],
    indices: Span[Int, MutAnyOrigin],
    n: Int,
):
    assume(n >= 0 and n <= len(dst) and n <= len(indices))
    var tlen = len(table)
    for i in range(n):
        var idx = indices[i]
        assume(idx >= 0 and idx < tlen)
        dst[i] = table[idx]


# ---------------------------------------------------------------------------
# B5: Diagnostic tests — where does assume(bool) NOT get exploited?
#   (a) Runtime power-of-2 divisor: x // d where d is unknown at compile time
#   (b) Pointer alignment hint via boolean assume((Int(ptr) & 15) == 0)
# ---------------------------------------------------------------------------
@no_inline
def b5a_runtime_pow2_div_base(
    dst: Span[Int, MutAnyOrigin],
    indices: Span[Int, MutAnyOrigin],
    n: Int,
    d: Int,
):
    var out_p = dst.unsafe_ptr()
    var in_p = indices.unsafe_ptr()
    for i in range(n):
        var x = in_p.unsafe_load(i)
        out_p.unsafe_store(i, x // d + x % d)


@no_inline
def b5a_runtime_pow2_div_assumed(
    dst: Span[Int, MutAnyOrigin],
    indices: Span[Int, MutAnyOrigin],
    n: Int,
    d: Int,
):
    assume(n >= 0 and d > 0 and (d & (d - 1)) == 0)
    var out_p = dst.unsafe_ptr()
    var in_p = indices.unsafe_ptr()
    for i in range(n):
        var x = in_p.unsafe_load(i)
        assume(x >= 0)
        out_p.unsafe_store(i, x // d + x % d)


@no_inline
def b5b_align_bool_base(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
):
    var d = dst.unsafe_ptr()
    var s = src.unsafe_ptr()
    var i = 0
    while i < n:
        var v = s.unsafe_load[width=4](i)
        d.unsafe_store(i, v * 2.0)
        i += 4


@no_inline
def b5b_align_bool_assumed(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
):
    var d = dst.unsafe_ptr()
    var s = src.unsafe_ptr()
    assume((Int(d) & 15) == 0 and (Int(s) & 15) == 0 and n >= 0 and n % 4 == 0)
    var i = 0
    while i < n:
        var v = s.unsafe_load[width=4](i)
        d.unsafe_store(i, v * 2.0)
        i += 4


@no_inline
def b5b_align_explicit(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
):
    var d = dst.unsafe_ptr()
    var s = src.unsafe_ptr()
    assume(n >= 0 and n % 4 == 0)
    var i = 0
    while i < n:
        var v = s.unsafe_load[width=4, alignment=16](i)
        d.unsafe_store[alignment=16](i, v * 2.0)
        i += 4


# ---------------------------------------------------------------------------
# Helpers: counting assembly instructions & median timing
# ---------------------------------------------------------------------------
def count_asm_instructions(asm: String) -> Int:
    var count = 0
    for line_slice in asm.split("\n"):
        var s = line_slice.strip()
        if s.byte_length() == 0:
            continue
        if s.startswith(".") or s.startswith(";") or s.startswith("//"):
            continue
        if s.endswith(":"):
            continue
        count += 1
    return count


def median_ns(mut samples: List[Int]) -> Int:
    for i in range(1, len(samples)):
        var key = samples[i]
        var j = i - 1
        while j >= 0 and samples[j] > key:
            samples[j + 1] = samples[j]
            j -= 1
        samples[j + 1] = key
    return samples[len(samples) // 2]


def report_code_metrics():
    print("=== CODEGEN METRICS (Host ARM64 / LLVM-opt) ===")

    var b1_b_asm = String(compile_info[b1_div_mod_base, emission_kind="asm"]())
    var b1_a_asm = String(compile_info[b1_div_mod_assumed, emission_kind="asm"]())
    print(
        "B1 div_mod_index     asm_insns:",
        count_asm_instructions(b1_b_asm),
        "->",
        count_asm_instructions(b1_a_asm),
    )

    var b2_b_asm = String(compile_info[b2_span_scale_base, emission_kind="asm"]())
    var b2_a_asm = String(compile_info[b2_span_scale_assumed, emission_kind="asm"]())
    print(
        "B2 span_scale        asm_insns:",
        count_asm_instructions(b2_b_asm),
        "->",
        count_asm_instructions(b2_a_asm),
    )

    var b3_b_asm = String(compile_info[b3_vec_affine_base, emission_kind="asm"]())
    var b3_a_asm = String(compile_info[b3_vec_affine_assumed, emission_kind="asm"]())
    print(
        "B3 vec_affine        asm_insns:",
        count_asm_instructions(b3_b_asm),
        "->",
        count_asm_instructions(b3_a_asm),
    )

    var b4_b_asm = String(compile_info[b4_gather_base, emission_kind="asm"]())
    var b4_a_asm = String(compile_info[b4_gather_assumed, emission_kind="asm"]())
    print(
        "B4 gather_checked    asm_insns:",
        count_asm_instructions(b4_b_asm),
        "->",
        count_asm_instructions(b4_a_asm),
    )

    var b5a_b_asm = String(
        compile_info[b5a_runtime_pow2_div_base, emission_kind="asm"]()
    )
    var b5a_a_asm = String(
        compile_info[b5a_runtime_pow2_div_assumed, emission_kind="asm"]()
    )
    print(
        "B5a runtime_pow2_div asm_insns:",
        count_asm_instructions(b5a_b_asm),
        "->",
        count_asm_instructions(b5a_a_asm),
        " has_sdiv:",
        "sdiv" in b5a_b_asm,
        "->",
        "sdiv" in b5a_a_asm,
    )

    var b5b_b_ir = String(
        compile_info[b5b_align_bool_base, emission_kind="llvm-opt"]()
    )
    var b5b_a_ir = String(
        compile_info[b5b_align_bool_assumed, emission_kind="llvm-opt"]()
    )
    var b5b_e_ir = String(
        compile_info[b5b_align_explicit, emission_kind="llvm-opt"]()
    )
    print(
        "B5b align_hint       has_align16_in_ir: base=",
        "align 16" in b5b_b_ir,
        " bool_assume=",
        "align 16" in b5b_a_ir,
        " explicit_param=",
        "align 16" in b5b_e_ir,
    )
    print(
        "B5b align_hint       has_ptrtoint_in_ir: base=",
        "ptrtoint" in b5b_b_ir,
        " bool_assume=",
        "ptrtoint" in b5b_a_ir,
        " explicit_param=",
        "ptrtoint" in b5b_e_ir,
    )


def run_timings():
    print("\n=== RUNTIME TIMINGS (median of 15 trials) ===")
    comptime TRIALS = 15

    var n_idx = 16384
    var indices = List[Int](capacity=n_idx)
    var vocab = 4096
    for i in range(n_idx):
        indices.append((i * 37 + 13) % vocab)

    var n_vec = 65536
    var src = List[Float32](capacity=n_vec)
    var dst_b = List[Float32](capacity=n_vec)
    var dst_a = List[Float32](capacity=n_vec)
    for i in range(n_vec):
        src.append(Float32(i % 100) * 0.01)
        dst_b.append(0.0)
        dst_a.append(0.0)

    var table = List[Float32](capacity=vocab)
    for i in range(vocab):
        table.append(Float32(i) * 0.125)

    var idx_sp = Span[Int, MutAnyOrigin](
        unsafe_ptr=indices.unsafe_ptr(), length=n_idx
    )
    var src_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=src.unsafe_ptr(), length=n_vec
    )
    var dst_b_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=dst_b.unsafe_ptr(), length=n_vec
    )
    var dst_a_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=dst_a.unsafe_ptr(), length=n_vec
    )
    var tbl_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=table.unsafe_ptr(), length=vocab
    )

    # --- B1: div_mod_index ---
    # Pass a loop-varying `cols` argument (128 + (it & 3)) so LLVM cannot
    # hoist the pure `base` call out of the timing loop (whereas `assumed`
    # carries `memory(inaccessiblemem: write)` from @llvm.assume).
    var b1_iters = 500
    var b1_base_s = List[Int]()
    var b1_assm_s = List[Int]()
    var chk_b1_b = 0
    var chk_b1_a = 0
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        var acc = 0
        for it in range(b1_iters):
            acc += b1_div_mod_base(idx_sp, n_idx, 128 + (it & 3))
        var t1 = perf_counter_ns()
        chk_b1_b = acc
        b1_base_s.append(t1 - t0)

        var t2 = perf_counter_ns()
        var acc2 = 0
        for it in range(b1_iters):
            acc2 += b1_div_mod_assumed(idx_sp, n_idx, 128 + (it & 3))
        var t3 = perf_counter_ns()
        chk_b1_a = acc2
        b1_assm_s.append(t3 - t2)
    var m1_b = median_ns(b1_base_s)
    var m1_a = median_ns(b1_assm_s)
    print(
        "B1 div_mod_index     base_us:",
        Float64(m1_b) / 1e3,
        "assumed_us:",
        Float64(m1_a) / 1e3,
        "speedup:",
        Float64(m1_b) / Float64(m1_a),
        "match:",
        chk_b1_b == chk_b1_a,
    )

    # --- B2: span_scale ---
    var b2_iters = 500
    var b2_base_s = List[Int]()
    var b2_assm_s = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(b2_iters):
            b2_span_scale_base(dst_b_sp, src_sp, n_vec, 2.0, 1.0)
        var t1 = perf_counter_ns()
        b2_base_s.append(t1 - t0)

        var t2 = perf_counter_ns()
        for _ in range(b2_iters):
            b2_span_scale_assumed(dst_a_sp, src_sp, n_vec, 2.0, 1.0)
        var t3 = perf_counter_ns()
        b2_assm_s.append(t3 - t2)
    var m2_b = median_ns(b2_base_s)
    var m2_a = median_ns(b2_assm_s)
    print(
        "B2 span_scale        base_us:",
        Float64(m2_b) / 1e3,
        "assumed_us:",
        Float64(m2_a) / 1e3,
        "speedup:",
        Float64(m2_b) / Float64(m2_a),
        "match:",
        dst_b[1234] == dst_a[1234],
    )

    # --- B3: vec_affine (short rows n=64, simulating per-row norm/activation) ---
    var n_short = 64
    var b3_iters = 200000
    var b3_base_s = List[Int]()
    var b3_assm_s = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(b3_iters):
            b3_vec_affine_base(dst_b_sp, src_sp, n_short, 2.0, 1.0)
        var t1 = perf_counter_ns()
        b3_base_s.append(t1 - t0)

        var t2 = perf_counter_ns()
        for _ in range(b3_iters):
            b3_vec_affine_assumed(dst_a_sp, src_sp, n_short, 2.0, 1.0)
        var t3 = perf_counter_ns()
        b3_assm_s.append(t3 - t2)
    var m3_b = median_ns(b3_base_s)
    var m3_a = median_ns(b3_assm_s)
    print(
        "B3 vec_affine(n=64)  base_us:",
        Float64(m3_b) / 1e3,
        "assumed_us:",
        Float64(m3_a) / 1e3,
        "speedup:",
        Float64(m3_b) / Float64(m3_a),
        "match:",
        dst_b[63] == dst_a[63],
    )

    # --- B4: gather_checked ---
    var b4_iters = 500
    var b4_base_s = List[Int]()
    var b4_assm_s = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(b4_iters):
            b4_gather_base(dst_b_sp, tbl_sp, idx_sp, n_idx)
        var t1 = perf_counter_ns()
        b4_base_s.append(t1 - t0)

        var t2 = perf_counter_ns()
        for _ in range(b4_iters):
            b4_gather_assumed(dst_a_sp, tbl_sp, idx_sp, n_idx)
        var t3 = perf_counter_ns()
        b4_assm_s.append(t3 - t2)
    var m4_b = median_ns(b4_base_s)
    var m4_a = median_ns(b4_assm_s)
    print(
        "B4 gather_checked    base_us:",
        Float64(m4_b) / 1e3,
        "assumed_us:",
        Float64(m4_a) / 1e3,
        "speedup:",
        Float64(m4_b) / Float64(m4_a),
        "match:",
        dst_b[512] == dst_a[512],
    )

    # --- B5a: runtime power-of-2 divisor (d in {64, 128} unknown at compile time) ---
    # Store to an output buffer (no artificial serial accumulator dependency).
    var out_i_b = List[Int](capacity=n_idx)
    var out_i_a = List[Int](capacity=n_idx)
    for _ in range(n_idx):
        out_i_b.append(0)
        out_i_a.append(0)
    var out_ib_sp = Span[Int, MutAnyOrigin](
        unsafe_ptr=out_i_b.unsafe_ptr(), length=n_idx
    )
    var out_ia_sp = Span[Int, MutAnyOrigin](
        unsafe_ptr=out_i_a.unsafe_ptr(), length=n_idx
    )
    var b5_iters = 500
    var b5_base_s = List[Int]()
    var b5_assm_s = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for it in range(b5_iters):
            var d = 64 if (it & 1) == 0 else 128
            b5a_runtime_pow2_div_base(out_ib_sp, idx_sp, n_idx, d)
        var t1 = perf_counter_ns()
        b5_base_s.append(t1 - t0)

        var t2 = perf_counter_ns()
        for it in range(b5_iters):
            var d = 64 if (it & 1) == 0 else 128
            b5a_runtime_pow2_div_assumed(out_ia_sp, idx_sp, n_idx, d)
        var t3 = perf_counter_ns()
        b5_assm_s.append(t3 - t2)
    var m5_b = median_ns(b5_base_s)
    var m5_a = median_ns(b5_assm_s)
    print(
        "B5a runtime_pow2_div base_us:",
        Float64(m5_b) / 1e3,
        "assumed_us:",
        Float64(m5_a) / 1e3,
        "speedup:",
        Float64(m5_b) / Float64(m5_a),
        "match:",
        out_i_b[512] == out_i_a[512],
    )


def main():
    report_code_metrics()
    run_timings()
