"""Tier 1 F3 fixture: pointer casts (`ptrtoint`), fast-math float IR, LLVM 22 attrs, pure helper."""

from std.math import rsqrt
from std.memory import Pointer
from mover import (
    axiom_aligned,
    axiom_disjoint,
    ensures,
    prove,
    requires,
    requires_aligned,
    requires_disjoint,
)


@no_inline
def fn_ptrtoint_arith(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) -> Int:
    requires(n >= 4 and n <= 1024 and n % 4 == 0)
    requires_aligned[16](p)
    var base_addr = Int(p)
    var roundtrip_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr)
    prove(n >= 4 and n % 4 == 0)
    p.unsafe_store(0, roundtrip_p.unsafe_load(0) + Float32(1.0))
    return n


@no_inline
def fn_fast_math_and_int_contract(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n >= 0 and n <= 4096 and n % 4 == 0)
    requires_aligned[16](dst)
    requires_aligned[16](src)
    requires_disjoint(dst, src)
    var i = 0
    while i < n:
        prove(i >= 0 and i + 4 <= n)
        var v = src.unsafe_load[width=4](i)
        var inv = rsqrt(v * v + Float32(1e-5))
        dst.unsafe_store(i, v * inv + Float32(0.5))
        i += 4


@no_inline
def fn_llvm22_span_list_attrs(
    sp: Span[Float32, MutAnyOrigin],
    count: Int,
) -> Int:
    if count < 0 or count > len(sp):
        return 0
    prove(count >= 0 and count <= len(sp))
    var scratch = List[Int64](length=4, fill=Int64(1))
    return count + Int(scratch[0])


@export("pure_scale_div8")
@no_inline
def pure_scale_div8(x: Int) abi("C") -> Int:
    requires(x >= 0 and x <= 1_000_000)
    var q = x // 8
    ensures(q >= 0)
    return q


@export("caller_dead_and_loop_pure")
@no_inline
def caller_dead_and_loop_pure(x: Int) abi("C") -> Int:
    requires(x >= 0 and x <= 1_000_000)
    var dead_val = pure_scale_div8(x)
    _ = dead_val
    return x + 1


def main():
    var a = List[Float32](length=32, fill=Float32(2.0))
    var b = List[Float32](length=32, fill=Float32(4.0))
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    axiom_aligned[16, "host List allocator 16B alignment"](pa)
    axiom_aligned[16, "host List allocator 16B alignment"](pb)
    axiom_disjoint["distinct host List buffers"](pa, pb)
    _ = fn_ptrtoint_arith(pa, 16)
    fn_fast_math_and_int_contract(pa, pb, 16)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=pa, length=32)
    _ = fn_llvm22_span_list_attrs(sp, 8)
    _ = caller_dead_and_loop_pure(64)
