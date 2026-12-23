"""Phase 3 Evaluation: Four Real Upstream MAX Kernels (`modular/modular @ 342bd6a4`).

Each kernel is adapted directly from upstream MAX (`max/kernels/src/nn/*.mojo`)
using real `layout.TileTensor` and `layout.Coord`, annotated ONLY with zero-dependency
`# @requires` / `# @requires_aligned` / `# @requires_disjoint` structured comments:
  - Stock `mojo build` ignores the comments completely (upstream baseline).
  - `mover verify --comments` / `mover build --comments` / `mover lower --comments`
    desugars the comments in a shadow file, verifies all contracts with Z3, emits
    an Axiom & Trust Boundary Audit, and applies sound compiler hints / IR lowering.

Kernels audited:
  M1. `max_rms_norm_cpu`      <- `max/kernels/src/nn/normalization.mojo:1273-1343`
  M2. `max_softmax_step3_cpu` <- `max/kernels/src/nn/softmax.mojo:274-303`
  M3. `max_rope_apply_cpu`    <- `max/kernels/src/nn/rope.mojo:49-121, 219-330`
  M4. `max_gather_checked_cpu`<- `max/kernels/src/nn/gather_scatter.mojo:77-85, 650-686`
"""

from std.algorithm import vectorize
from std.complex import ComplexSIMD
from std.math import align_down, rsqrt
from std.memory import Pointer
from std.sys.info import align_of, simd_width_of
from std.time import perf_counter_ns
from layout import Coord, TileTensor, row_major


# ---------------------------------------------------------------------------
# M1: Upstream MAX `nn/normalization.mojo:1273-1343` (`rms_norm_cpu`)
#     Upstream hardcodes `alignment=1` on CPU and emits two scalar tail loops
#     (`for col in range(simd_loop_end, num_cols)` + `vectorize`'s tail loop).
# ---------------------------------------------------------------------------
@no_inline
def max_rms_norm_cpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    gamma_ptr: Pointer[Float32, MutAnyOrigin],
    num_rows: Int,
    num_cols: Int,
    eps: Float32,
):
    comptime simd_width = simd_width_of[DType.float32]()
    # @requires(num_rows >= 0 and num_rows <= 65536 and num_cols > 0 and num_cols <= 65536 and num_cols % simd_width == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](in_ptr)
    # @requires_aligned[16](gamma_ptr)
    # @requires_disjoint(out_ptr, in_ptr)
    # @requires_disjoint(out_ptr, gamma_ptr)

    var inp = TileTensor(in_ptr, row_major(Coord(num_rows, num_cols)))
    var out = TileTensor(out_ptr, row_major(Coord(num_rows, num_cols)))
    var gamma = TileTensor(gamma_ptr, row_major(Coord(num_cols)))

    var simd_loop_end = align_down(num_cols, simd_width)

    for row in range(num_rows):
        var sum_simd = SIMD[DType.float32, simd_width](0)
        for col in range(0, simd_loop_end, simd_width):
            var v = inp.load[width=simd_width, alignment=1]((row, col))
            sum_simd += v * v

        var sum_val = sum_simd.reduce_add()
        for col in range(simd_loop_end, num_cols):
            var s = inp.load[width=1, alignment=1]((row, col))
            sum_val += s * s

        var mean_val = sum_val / Float32(num_cols)
        var norm_factor = rsqrt(mean_val + eps)

        @always_inline
        @__allow_legacy_any_origin_fields
        def _normalize[width: Int](col: Int) {imm inp, imm gamma, imm out, var row, var norm_factor}:
            var input_val = inp.load[width=width, alignment=1]((row, col))
            var gamma_val = gamma.load[width=width, alignment=1]((col,))
            var norm_val = input_val * norm_factor * gamma_val
            out.store[width=width, alignment=1]((row, col), norm_val)

        vectorize[simd_width](num_cols, _normalize)


# ---------------------------------------------------------------------------
# M2: Upstream MAX `nn/softmax.mojo:274-303` (`_softmax_3_pass_step_3`)
#     Upstream hardcodes `alignment=1` on `output.load`/`output.store` and runs
#     `vectorize[simd_width, unroll_factor=4](output.num_elements(), step_3)`
#     which emits both an unrolled remainder loop and a scalar tail loop.
# ---------------------------------------------------------------------------
@no_inline
def max_softmax_step3_cpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int,
    accum: Float32,
):
    comptime simd_width = simd_width_of[DType.float32]()
    comptime unroll_factor = 4
    # @requires(n >= 0 and n <= 1_000_000 and n % (simd_width * unroll_factor) == 0)
    # @requires_aligned[16](out_ptr)

    var output = TileTensor(out_ptr, row_major(Coord(n)))
    var inv_accum = Float32(1.0) / accum

    @always_inline
    @__allow_legacy_any_origin_fields
    def step_3[width: Int](idx: Int) {var inv_accum, imm output}:
        var accum_simd = SIMD[DType.float32, width](inv_accum)
        var elem = output.load[width=width, alignment=1]((idx,))
        output.store[width=width, alignment=1]((idx,), elem * accum_simd)

    vectorize[simd_width, unroll_factor=unroll_factor](
        output.num_elements(), step_3
    )


# ---------------------------------------------------------------------------
# M3: Upstream MAX `nn/rope.mojo:49-121, 219-330` (`get_safetensors_idx`,
#     runtime `aligned_loads` guard, and non-interleaved `apply_rope`)
#     Upstream checks a 6-term `aligned_loads` boolean at runtime and branches
#     inside the inner loop between `alignment=16` and `alignment=1`, plus
#     computes `head_dim_idx // 2` and `head_size // 2` via signed floor-div.
# ---------------------------------------------------------------------------
@always_inline
def _get_safetensors_idx(head_dim_idx: Int, head_size: Int) -> Tuple[Int, Int]:
    return (head_dim_idx // 2, head_dim_idx // 2 + head_size // 2)


@no_inline
def max_rope_apply_cpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    x_ptr: Pointer[Float32, MutAnyOrigin],
    freqs_ptr: Pointer[Float32, MutAnyOrigin],
    num_tokens: Int,
    head_size: Int,
):
    comptime width = 4
    comptime width_2 = width // 2
    comptime vec_align = align_of[SIMD[DType.float32, width]]()
    comptime half_align = align_of[SIMD[DType.float32, width_2]]()
    # @requires(num_tokens >= 0 and num_tokens <= 65536 and head_size > 0 and head_size <= 4096 and head_size % width == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](x_ptr)
    # @requires_aligned[16](freqs_ptr)
    # @requires_disjoint(out_ptr, x_ptr)
    # @requires_disjoint(out_ptr, freqs_ptr)

    var x = TileTensor(x_ptr, row_major(Coord(num_tokens, head_size)))
    var out = TileTensor(out_ptr, row_major(Coord(num_tokens, head_size)))
    var freqs = TileTensor(freqs_ptr, row_major(Coord(num_tokens, head_size)))

    # Verbatim upstream MAX runtime alignment check (`nn/rope.mojo:219-229`).
    var aligned_loads = (
        head_size % width == 0
        and Int(x.unsafe_ptr()) % vec_align == 0
        and Int(x.dynamic_stride(0)) % width == 0
        and Int(freqs.unsafe_ptr()) % vec_align == 0
        and Int(freqs.dynamic_stride(0)) % width == 0
    )

    for tok in range(num_tokens):
        for head_dim_idx in range(0, head_size, width):
            var indices = _get_safetensors_idx(head_dim_idx, head_size)
            var idx_re = indices[0]
            var idx_im = indices[1]

            var f_val: SIMD[DType.float32, width]
            var val: SIMD[DType.float32, width]
            if aligned_loads:
                f_val = freqs.load[width=width, alignment=vec_align](
                    (tok, head_dim_idx)
                )
                var x_re = x.load[width=width_2, alignment=half_align](
                    (tok, idx_re)
                )
                var x_im = x.load[width=width_2, alignment=half_align](
                    (tok, idx_im)
                )
                val = x_re.interleave(x_im)
            else:
                f_val = freqs.load[width=width, alignment=1](
                    (tok, head_dim_idx)
                )
                var x_re = x.load[width=width_2, alignment=1]((tok, idx_re))
                var x_im = x.load[width=width_2, alignment=1]((tok, idx_im))
                val = x_re.interleave(x_im)

            var v_re, v_im = val.deinterleave()
            var f_re, f_im = f_val.deinterleave()
            var r = ComplexSIMD(v_re, v_im) * ComplexSIMD(f_re, f_im)
            out.store[width=width_2, alignment=1]((tok, idx_re), r.re)
            out.store[width=width_2, alignment=1]((tok, idx_im), r.im)


# ---------------------------------------------------------------------------
# M4: Upstream MAX `nn/gather_scatter.mojo:77-85, 650-686`
#     (`_unsafe_normalize_neg_index` + `_normalize_and_check_gather_index`)
#     Upstream normalizes negative indices (`if raw < 0: idx += axis_dim`) and
#     checks `if idx < 0 or idx >= axis_dim:` on every gathered element.
#     Under a validated vocabulary contract (`0 <= raw_idx < vocab_size`, e.g.
#     from masked/clamped token IDs), both branches are dead and eliminated!
# ---------------------------------------------------------------------------
@no_inline
def max_gather_checked_cpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    table_ptr: Pointer[Float32, MutAnyOrigin],
    idx_ptr: Pointer[Int64, MutAnyOrigin],
    error_idx_ptr: Pointer[Int, MutAnyOrigin],
    num_tokens: Int,
    vocab_size: Int,
    embed_dim: Int,
) -> Bool:
    comptime simd_width = simd_width_of[DType.float32]()
    # @requires(num_tokens >= 0 and num_tokens <= 65536 and vocab_size > 0 and vocab_size <= 1_000_000 and embed_dim > 0 and embed_dim <= 65536 and embed_dim % simd_width == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](table_ptr)
    # @requires_disjoint(out_ptr, table_ptr)

    var table = TileTensor(table_ptr, row_major(Coord(vocab_size, embed_dim)))
    var out = TileTensor(out_ptr, row_major(Coord(num_tokens, embed_dim)))

    for t in range(num_tokens):
        var raw = Int(idx_ptr.unsafe_load(t))
        # @axiom("Tokenizer/embedding graph enforces 0 <= token_id < vocab_size") raw >= 0 and raw < vocab_size
        # Verbatim upstream MAX negative-wrap + bounds guard (`nn/gather_scatter.mojo:77-85, 663-676`).
        var normalized = raw + vocab_size if raw < 0 else raw
        if normalized < 0 or normalized >= vocab_size:
            error_idx_ptr.unsafe_store(0, raw)
            return False

        @always_inline
        @__allow_legacy_any_origin_fields
        def copy_row[width: Int](d: Int) {imm table, imm out, var t, var normalized}:
            var v = table.load[width=width, alignment=1]((normalized, d))
            out.store[width=width, alignment=1]((t, d), v)

        vectorize[simd_width](embed_dim, copy_row)

    return True


def median_ns(mut samples: List[Int]) -> Int:
    for i in range(1, len(samples)):
        var key = samples[i]
        var j = i - 1
        while j >= 0 and samples[j] > key:
            samples[j + 1] = samples[j]
            j -= 1
        samples[j + 1] = key
    return samples[len(samples) // 2]


def bench_rms_norm():
    comptime TRIALS = 9
    var rows = 256
    var hidden_dim = 4096
    var total = rows * hidden_dim
    var inp = List[Float32](length=total, fill=Float32(0.0))
    var out = List[Float32](length=total, fill=Float32(0.0))
    var gamma = List[Float32](length=hidden_dim, fill=Float32(1.0))
    for i in range(total):
        inp[i] = Float32((i % 127) - 63) * Float32(0.015625)
    for i in range(hidden_dim):
        gamma[i] = Float32(0.75) + Float32(i % 17) * Float32(0.03125)
    var out_p = out.unsafe_ptr()
    var inp_p = inp.unsafe_ptr()
    var gam_p = gamma.unsafe_ptr()
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](out_p)
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](inp_p)
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](gam_p)
    # @axiom_disjoint["Separate List allocations"](out_p, inp_p)
    # @axiom_disjoint["Separate List allocations"](out_p, gam_p)
    for _ in range(3):
        max_rms_norm_cpu(out_p, inp_p, gam_p, rows, hidden_dim, Float32(1e-5))
    var s1 = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(10):
            max_rms_norm_cpu(out_p, inp_p, gam_p, rows, hidden_dim, Float32(1e-5))
        s1.append(Int(perf_counter_ns() - t0) // 10)
    var chk1: Float64 = 0.0
    for i in range(0, total, 131):
        chk1 += Float64(out[i])
    print("max_rms_norm_cpu", median_ns(s1), chk1)


def bench_softmax_step3():
    comptime TRIALS = 9
    var sm_n = 262144
    var sm_buf = List[Float32](length=sm_n, fill=Float32(0.0))
    for i in range(sm_n):
        sm_buf[i] = Float32((i % 64) + 1) * Float32(0.01)
    var sm_p = sm_buf.unsafe_ptr()
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](sm_p)
    for _ in range(3):
        max_softmax_step3_cpu(sm_p, sm_n, Float32(1.0001))
    var s2 = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(50):
            max_softmax_step3_cpu(sm_p, sm_n, Float32(1.0001))
        s2.append(Int(perf_counter_ns() - t0) // 50)
    var chk2: Float64 = 0.0
    for i in range(0, sm_n, 131):
        chk2 += Float64(sm_buf[i])
    print("max_softmax_step3_cpu", median_ns(s2), chk2)


def bench_rope_apply():
    comptime TRIALS = 9
    var rope_toks = 2048
    var head_dim = 128
    var rope_n = rope_toks * head_dim
    var rx = List[Float32](length=rope_n, fill=Float32(0.0))
    var ro = List[Float32](length=rope_n, fill=Float32(0.0))
    var rf = List[Float32](length=rope_n, fill=Float32(0.0))
    for i in range(rope_n):
        rx[i] = Float32((i % 97) - 48) * Float32(0.01)
        rf[i] = Float32(0.8) if (i % 2 == 0) else Float32(0.6)
    var ro_p = ro.unsafe_ptr()
    var rx_p = rx.unsafe_ptr()
    var rf_p = rf.unsafe_ptr()
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](ro_p)
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](rx_p)
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](rf_p)
    # @axiom_disjoint["Separate List allocations"](ro_p, rx_p)
    # @axiom_disjoint["Separate List allocations"](ro_p, rf_p)
    for _ in range(3):
        max_rope_apply_cpu(ro_p, rx_p, rf_p, rope_toks, head_dim)
    var s3 = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(25):
            max_rope_apply_cpu(ro_p, rx_p, rf_p, rope_toks, head_dim)
        s3.append(Int(perf_counter_ns() - t0) // 25)
    var chk3: Float64 = 0.0
    for i in range(0, rope_n, 67):
        chk3 += Float64(ro[i])
    print("max_rope_apply_cpu", median_ns(s3), chk3)


@no_inline
def _init_gather_inputs(
    tbl_p: Pointer[Float32, MutAnyOrigin],
    gidx_p: Pointer[Int64, MutAnyOrigin],
    vocab: Int,
    embed: Int,
    g_toks: Int,
):
    for i in range(vocab * embed):
        tbl_p.unsafe_store(i, Float32((i % 89) - 44) * Float32(0.01))
    for i in range(g_toks):
        gidx_p.unsafe_store(i, Int64((i * 73) % vocab))


def bench_gather_checked():
    comptime TRIALS = 9
    var g_toks = 4096
    var vocab = 8192
    var embed = 256
    var table = List[Float32](length=vocab * embed, fill=Float32(0.0))
    var gout = List[Float32](length=g_toks * embed, fill=Float32(0.0))
    var gidx = List[Int64](length=g_toks, fill=Int64(0))
    var gerr = List[Int](length=1, fill=0)
    var gout_p = gout.unsafe_ptr()
    var tbl_p = table.unsafe_ptr()
    var gidx_p = gidx.unsafe_ptr()
    var gerr_p = gerr.unsafe_ptr()
    _init_gather_inputs(tbl_p, gidx_p, vocab, embed, g_toks)
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](gout_p)
    # @axiom_aligned[16, "MAX host tensor allocator guarantees 16B alignment"](tbl_p)
    # @axiom_disjoint["Separate List allocations"](gout_p, tbl_p)
    for _ in range(3):
        _ = max_gather_checked_cpu(gout_p, tbl_p, gidx_p, gerr_p, g_toks, vocab, embed)
    var s4 = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(10):
            _ = max_gather_checked_cpu(gout_p, tbl_p, gidx_p, gerr_p, g_toks, vocab, embed)
        s4.append(Int(perf_counter_ns() - t0) // 10)
    var chk4: Float64 = 0.0
    for i in range(0, g_toks * embed, 131):
        chk4 += Float64(gout[i])
    print("max_gather_checked_cpu", median_ns(s4), chk4)


def main():
    bench_rms_norm()
    bench_softmax_step3()
    bench_rope_apply()
    bench_gather_checked()
