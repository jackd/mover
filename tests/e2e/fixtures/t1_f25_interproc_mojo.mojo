"""Tier 1 F25 pure-Mojo fixture: interprocedural pointer & float ensures_* across @no_inline."""

from std.memory import Pointer
from mover import (
    axiom_aligned,
    axiom_disjoint,
    axiom_isfinite,
    ensures_aligned,
    ensures_disjoint,
    ensures_isfinite,
    ensures_nonneg,
    ensures_positive,
    prove_aligned,
    prove_disjoint,
    prove_isfinite,
    prove_nonneg,
    prove_positive,
    requires,
    requires_aligned,
    requires_disjoint,
    requires_isfinite,
    requires_nonneg,
)


@no_inline
def helper_aligned_ptr(
    p: Pointer[Float32, MutAnyOrigin],
    k: Int,
) -> Pointer[Float32, MutAnyOrigin]:
    requires_aligned[16](p)
    requires(k >= 0 and k <= 256)
    var q = p.unsafe_offset(k * 4)
    ensures_aligned[16](q)
    return q


@no_inline
def helper_preserve_disjoint(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
) -> Pointer[Float32, MutAnyOrigin]:
    requires_disjoint(a, b)
    ensures_disjoint(a, b)
    return a


@no_inline
def helper_make_positive(n: Int) -> Float32:
    requires(n > 0)
    var y = Float32(n)
    ensures_positive(y)
    return y


@no_inline
def helper_make_nonneg(x: Float32) -> Float32:
    requires_isfinite(x)
    var y = abs(x)
    ensures_nonneg(y)
    return y


@no_inline
def helper_fill_finite(
    out_p: Pointer[Float32, MutAnyOrigin],
    in_p: Pointer[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n > 0 and n <= 64)
    requires_isfinite(out_p)
    requires_isfinite(in_p)
    for i in range(n):
        out_p.unsafe_store(i, in_p.unsafe_load(i))
    ensures_isfinite(out_p)


@export("fn_caller_uses_summaries")
@no_inline
def fn_caller_uses_summaries(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C") -> Float32:
    requires_aligned[16](a)
    requires_disjoint(a, b)
    requires_isfinite(a)
    requires_isfinite(b)
    requires(n > 0)

    var qa = helper_aligned_ptr(a, 2)
    prove_aligned[16](qa)

    var da = helper_preserve_disjoint(a, b)
    prove_disjoint(da, b)

    var pos = helper_make_positive(n)
    prove_positive(pos)
    prove_isfinite(pos)

    var nn = helper_make_nonneg(pos)
    prove_nonneg(nn)

    helper_fill_finite(b, a, 8)
    prove_isfinite(b)

    return pos + nn + b.unsafe_load(0)


def main():
    var a = List[Float32](length=32, fill=Float32(2.0))
    var b = List[Float32](length=32, fill=Float32(0.0))
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    axiom_aligned[16, "aligned host buffer"](pa)
    axiom_disjoint["distinct host buffers"](pa, pb)
    axiom_isfinite["finite host input"](pa)
    axiom_isfinite["finite host output"](pb)
    var r = fn_caller_uses_summaries(pa, pb, 3)
    print("F25_MOJO_OK", Int(r))
