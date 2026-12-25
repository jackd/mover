"""Zero-dependency `--comments` fixture covering all F2 comment directives and Mojo decorators."""

from std.memory import Pointer


# @requires(n >= 0 and n <= 4096)
# @ensures(result >= 0)
@no_inline
def fn_scalar_loop_comments(out_p: Pointer[Int64, MutAnyOrigin], n: Int) -> Int:
    var acc = 0
    for i in range(n):
        # @invariant(i >= 0 and i <= n and acc >= 0 and acc <= i)
        # @prove(i >= 0 and i < n)
        if i >= 0:
            acc += 1
    out_p.unsafe_store(0, Int64(acc))
    return acc


@no_inline
def fn_aligned_comments(p: Pointer[Float32, MutAnyOrigin], n: Int) -> Int:
    # @requires(n >= 8 and n <= 1024)
    # @requires_aligned[16](p)
    # @prove_aligned[16](p.unsafe_offset(4))
    p.unsafe_store(0, p.unsafe_load(0) + Float32(1.0))
    return n


@no_inline
def fn_nonnull_comments(p: Pointer[Float32, MutAnyOrigin]) -> Int:
    # @requires_nonnull(p)
    # @prove_nonnull(p)
    p.unsafe_store(0, p.unsafe_load(0) + Float32(2.0))
    return 1


@no_inline
def fn_disjoint_comments(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
) -> Int:
    # @requires_disjoint(a, b)
    # @prove_disjoint(a, b)
    a.unsafe_store(0, a.unsafe_load(0) + b.unsafe_load(0))
    return 2


@no_inline
def fn_slice_pair_callee(
    s1: Span[Float32, MutAnyOrigin],
    s2: Span[Float32, MutAnyOrigin],
    d: Int,
):
    # @requires(d >= 0 and d <= len(s1) and d <= len(s2))
    # @requires_disjoint_slices(s1, s2)
    for i in range(d):
        # @invariant(i >= 0 and i <= d)
        s1[i] = s1[i] + s2[i]


@no_inline
def fn_disjoint_slices_comments(
    buf: Span[Float32, MutAnyOrigin],
    d: Int,
) -> Int:
    if d < 0 or d > 1024 or 2 * d > len(buf):
        return 0
    var p = buf.unsafe_ptr()
    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=d)
    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=p.unsafe_offset(d), length=d)
    # @prove_disjoint_slices(gate, up)
    fn_slice_pair_callee(gate, up, d)
    return d


@no_inline
def fn_gpu_and_dual_axioms_comments(
    sink: Pointer[Int64, MutAnyOrigin],
    lane: Int,
    tid: Int,
    bid: Int,
    bdim: Int,
    gdim: Int,
    x: Int,
    y: Int,
) -> Int:
    # @mark_divergent(lane)
    # @gpu_launch_bounds(tid, bid, bdim, gdim)
    # @axiom["bracket_syntax_reason"](x >= 0 and x <= 1_000_000)
    # @axiom("paren_syntax_reason") y >= 0 and y <= 1_000_000
    # @prove(bdim >= 1 and bdim <= 1024 and bid >= 0 and bid < gdim and x + y >= 0)
    sink.unsafe_store(0, Int64(x + y + bid))
    return x + y


# Commented-out standard Mojo decorators MUST NOT be rejected under `--comments`:
# @always_inline
# @no_inline
# @parameter
# @fieldwise_init
# @value
# @register_passable
# @export
# @compiler
@no_inline
def fn_commented_mojo_decorators(
    sink: Pointer[Int64, MutAnyOrigin],
    v: Int,
) -> Int:
    # @requires(v >= 0 and v <= 1000)
    # @prove(v >= 0)
    sink.unsafe_store(0, Int64(v))
    return v


def main():
    var a = List[Float32](length=32, fill=Float32(1.0))
    var b = List[Float32](length=32, fill=Float32(2.0))
    var out_i = List[Int64](length=4, fill=Int64(0))
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var pi = out_i.unsafe_ptr()
    # @axiom_aligned[16, "host buffer aligned"](pa)
    # @axiom_nonnull["host buffer nonnull"](pa)
    # @axiom_disjoint["distinct allocations"](pa, pb)
    var r1 = fn_scalar_loop_comments(pi, 16)
    var r2 = fn_aligned_comments(pa, 16)
    var r3 = fn_nonnull_comments(pa)
    var r4 = fn_disjoint_comments(pa, pb)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=pa, length=32)
    var r5 = fn_disjoint_slices_comments(sp, 8)
    var r6 = fn_gpu_and_dual_axioms_comments(pi, 0, 0, 0, 32, 4, 10, 20)
    var r7 = fn_commented_mojo_decorators(pi, 5)
    print("T1_F2_COMMENTS_OK", r1 + r2 + r3 + r4 + r5 + r6 + r7)
