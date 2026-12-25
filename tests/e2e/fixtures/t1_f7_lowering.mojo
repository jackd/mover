"""Tier 1 F7 & Tier 3 C10 fixture: per-instruction sdiv/srem rewrites, noalias, alias.scope, Pitfall 4 fix."""

from std.memory import Pointer
from mover import (
    axiom_aligned,
    axiom_disjoint,
    invariant,
    mark_divergent,
    prove,
    prove_disjoint_slices,
    requires,
    requires_aligned,
    requires_disjoint,
    requires_disjoint_slices,
)


@export("fn_sdiv_srem_nonneg_and_exact")
@no_inline
def fn_sdiv_srem_nonneg_and_exact(
    sink: Pointer[Int64, MutAnyOrigin],
    a: Int,
    b: Int,
    c: Int,
    d1: Int,
    d2: Int,
    d3: Int,
) abi("C") -> Int:
    requires(
        a >= 0
        and a <= 1_000_000
        and b >= 0
        and b <= 1_000_000
        and c >= 0
        and c <= 1_000_000
        and d1 >= 1
        and d1 <= 4096
        and d2 >= 1
        and d2 <= 4096
        and d3 >= 1
        and d3 <= 4096
        and c % d3 == 0
    )
    var q_nonexact = a // d1
    var r_nonneg = b % d2
    var q_exact = c // d3
    var total = q_nonexact + r_nonneg + q_exact
    sink.unsafe_store(0, Int64(total))
    return total


@export("fn_const_pow2_div_rem16")
@no_inline
def fn_const_pow2_div_rem16(
    sink: Pointer[Int64, MutAnyOrigin],
    x: Int,
    y: Int,
) abi("C") -> Int:
    requires(x >= 0 and x <= 1_000_000 and y >= 0 and y <= 1_000_000)
    var q = x // 16
    var r = y % 16
    var total = q + r
    sink.unsafe_store(0, Int64(total))
    return total


@export("fn_dyn_pow2_div_rem")
@no_inline
def fn_dyn_pow2_div_rem(
    sink: Pointer[Int64, MutAnyOrigin],
    x: Int,
    y: Int,
    d: Int,
) abi("C") -> Int:
    requires(
        x >= 0
        and x <= 1_000_000
        and y >= 0
        and y <= 1_000_000
        and d > 0
        and d <= 4096
        and (d & (d - 1)) == 0
    )
    var q = x // d
    var r = y % d
    var res = q ^ r
    sink.unsafe_store(0, Int64(res))
    return res


@export("fn_disjoint_noalias_params")
@no_inline
def fn_disjoint_noalias_params(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    requires(n >= 0 and n <= 4096 and n % 4 == 0)
    requires_aligned[16](dst)
    requires_aligned[16](src)
    requires_disjoint(dst, src)
    var i = 0
    while i < n:
        var v = src.unsafe_load[width=4](i)
        dst.unsafe_store(i, v * Float32(2.0))
        i += 4


@no_inline
def fn_disjoint_slices_alias_scope(
    gate: Span[Float32, MutAnyOrigin],
    up: Span[Float32, MutAnyOrigin],
    d: Int,
):
    requires(d >= 0 and d <= len(gate) and d <= len(up))
    requires_disjoint_slices(gate, up)
    for i in range(d):
        invariant(i >= 0 and i <= d)
        prove(i >= 0 and i < len(gate) and i < len(up))
        gate[i] = gate[i] * up[i] + Float32(1.0)


@export("fn_pitfall4_no_builtin_memcpy")
@no_inline
def fn_pitfall4_no_builtin_memcpy(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C") -> Int:
    requires(n >= 0 and n <= 4096 and n % 16 == 0)
    requires_aligned[16](dst)
    requires_aligned[16](src)
    requires_disjoint(dst, src)
    for i in range(n):
        dst.unsafe_store(i, src.unsafe_load(i))
    return n


@export("fn_suppressed_divergent_ok")
@no_inline
def fn_suppressed_divergent_ok(
    sink: Pointer[Int64, MutAnyOrigin],
    tid: Int,
) abi("C") -> Int:
    mark_divergent(tid)
    if tid >= 0 and tid < 32:
        prove(tid >= 0)
        sink.unsafe_store(0, Int64(tid))
        return tid
    return 0


def main():
    var sink = List[Int64](length=4, fill=Int64(0))
    var a = List[Float32](length=32, fill=Float32(3.0))
    var b = List[Float32](length=32, fill=Float32(2.0))
    var ps = sink.unsafe_ptr()
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()

    var r1 = fn_sdiv_srem_nonneg_and_exact(ps, 100, 53, 96, 7, 9, 12)
    var r2 = fn_const_pow2_div_rem16(ps, 105, 47)
    var e1 = fn_dyn_pow2_div_rem(ps, 0, 0, 1)
    var e2 = fn_dyn_pow2_div_rem(ps, 1024, 1024, 64)
    var e3 = fn_dyn_pow2_div_rem(ps, 99, 99, 32)
    var rd = fn_suppressed_divergent_ok(ps, 7)

    axiom_aligned[16, "host List allocator 16B alignment"](pa)
    axiom_aligned[16, "host List allocator 16B alignment"](pb)
    axiom_disjoint["distinct host List buffers"](pa, pb)
    fn_disjoint_noalias_params(pa, pb, 16)
    _ = fn_pitfall4_no_builtin_memcpy(pa, pb, 16)

    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=pa, length=8)
    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=pa.unsafe_offset(8), length=8)
    prove_disjoint_slices(gate, up)
    fn_disjoint_slices_alias_scope(gate, up, 8)
    print("T1_F7_OK", r1, r2, e1, e2, e3, rd, Int(a[0]))
