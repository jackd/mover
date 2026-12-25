"""Tier 1 F5 & Tier 3 C11 fixture: `ptrtoint` % 16 folding, SGT/ULT/NE loops, pow2 strides, nested child facts."""

from std.memory import Pointer
from mover import (
    axiom_aligned,
    axiom_disjoint,
    ensures,
    invariant,
    prove,
    requires,
    requires_aligned,
    requires_disjoint,
)


@no_inline
def fn_ptrtoint_align16_fold(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) -> Int:
    requires(n >= 4 and n <= 4096 and n % 4 == 0)
    requires_aligned[16](p)
    prove(Int(p) % 16 == 0)
    if Int(p) % 16 == 0:
        var v = p.unsafe_load[width=4](0)
        p.unsafe_store(0, v + Float32(1.0))
        return 1
    else:
        return 0


@no_inline
def fn_countdown_sgt_loop(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) -> Int:
    requires(n >= 1 and n <= 4096)
    var i = n - 1
    while i > 0:
        prove(i >= 1 and i < n)
        p.unsafe_store(i, p.unsafe_load(i) + Float32(1.0))
        i -= 1
    return n


@no_inline
def fn_ult_and_ne_loops(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
    u_lim: UInt64,
) -> Int:
    requires(n >= 0 and n <= 4096 and u_lim <= 4096)
    var i = 0
    while i != n:
        prove(i >= 0 and i < n)
        p.unsafe_store(i, p.unsafe_load(i) + Float32(0.5))
        i += 1
    var u: UInt64 = 0
    while u < u_lim:
        prove(u < u_lim)
        p.unsafe_store(Int(u), p.unsafe_load(Int(u)) + Float32(0.5))
        u += 1
    return i


@no_inline
def fn_pow2_strides_4_8_16_32_64(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) -> Int:
    requires(n >= 0 and n <= 65536 and n % 64 == 0)

    var i4 = 0
    while i4 < n:
        prove(i4 >= 0 and i4 + 4 <= n and i4 % 4 == 0)
        p.unsafe_store(i4, Float32(1.0))
        i4 += 4

    var i8 = 0
    while i8 < n:
        prove(i8 >= 0 and i8 + 8 <= n and i8 % 8 == 0)
        p.unsafe_store(i8, Float32(2.0))
        i8 += 8

    var i16 = 0
    while i16 < n:
        prove(i16 >= 0 and i16 + 16 <= n and i16 % 16 == 0)
        p.unsafe_store(i16, Float32(3.0))
        i16 += 16

    var i32 = 0
    while i32 < n:
        prove(i32 >= 0 and i32 + 32 <= n and i32 % 32 == 0)
        p.unsafe_store(i32, Float32(4.0))
        i32 += 32

    var i64 = 0
    while i64 < n:
        prove(i64 >= 0 and i64 + 64 <= n and i64 % 64 == 0)
        p.unsafe_store(i64, Float32(5.0))
        i64 += 64

    return n


@no_inline
def fn_nested_child_fact_export(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
):
    requires(rows >= 0 and rows <= 4096 and cols >= 0 and cols <= 4096 and cols % 4 == 0)
    requires_aligned[16](dst)
    requires_aligned[16](src)
    requires_disjoint(dst, src)
    for r in range(rows):
        var c = 0
        while c < cols:
            var off = r * cols + c
            if off >= 0 and off + 4 <= rows * cols:
                var v = src.unsafe_load[width=4, alignment=1](off)
                dst.unsafe_store[alignment=1](off, v * Float32(2.0))
            c += 4


@no_inline
def fn_uncond_invariant_entail(
    sink: Pointer[Int64, MutAnyOrigin],
    base: Int,
    n: Int,
) -> Int:
    requires(base >= 10 and base <= 1000 and n >= 0 and n <= 1000)
    var acc = base
    for i in range(n):
        invariant(i >= 0 and i <= n and acc >= base and acc <= 2000)
        if acc < 1500:
            acc += 1
    sink.unsafe_store(0, Int64(acc))
    ensures(acc >= 10)
    return acc


@no_inline
def caller_entailed_ensures(
    sink: Pointer[Int64, MutAnyOrigin],
    n: Int,
) -> Int:
    if n < 0 or n > 1000:
        return 0
    var res = fn_uncond_invariant_entail(sink, 12, n)
    prove(res >= 10)
    return res


def main():
    var a = List[Float32](length=64, fill=Float32(1.0))
    var b = List[Float32](length=64, fill=Float32(2.0))
    var sink = List[Int64](length=4, fill=Int64(0))
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var ps = sink.unsafe_ptr()
    axiom_aligned[16, "host List allocator 16B alignment"](pa)
    axiom_aligned[16, "host List allocator 16B alignment"](pb)
    axiom_disjoint["distinct host List buffers"](pa, pb)
    _ = fn_ptrtoint_align16_fold(pa, 64)
    _ = fn_countdown_sgt_loop(pa, 16)
    _ = fn_ult_and_ne_loops(pa, 16, 16)
    _ = fn_pow2_strides_4_8_16_32_64(pa, 64)
    fn_nested_child_fact_export(pa, pb, 4, 16)
    _ = caller_entailed_ensures(ps, 8)
