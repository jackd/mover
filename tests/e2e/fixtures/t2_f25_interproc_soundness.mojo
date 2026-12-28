"""Tier 2 F25 fixture: unproven callee ensures_* MUST NOT be trusted in caller."""

from std.memory import Pointer
from mover import (
    ensures_aligned,
    ensures_isfinite,
    ensures_positive,
    prove_aligned,
    prove_isfinite,
    prove_positive,
    requires_aligned,
    requires_nonneg,
)


@no_inline
def bad_aligned_callee(
    p: Pointer[Float32, MutAnyOrigin],
) -> Pointer[Float32, MutAnyOrigin]:
    requires_aligned[16](p)
    var res = p.unsafe_offset(1)  # +4B breaks 16B alignment!
    ensures_aligned[16](res)
    return res


@no_inline
def caller_bad_align(p: Pointer[Float32, MutAnyOrigin]) -> Float32:
    requires_aligned[16](p)
    var q = bad_aligned_callee(p)
    prove_aligned[16](q)
    return q.unsafe_load(0)


@no_inline
def bad_finite_callee(x: Float32) -> Float32:
    ensures_isfinite(x)  # Unproven: x has no requires_isfinite!
    return x


@no_inline
def caller_bad_finite(x: Float32) -> Float32:
    var y = bad_finite_callee(x)
    prove_isfinite(y)
    return y


@no_inline
def bad_positive_callee(x: Float32) -> Float32:
    requires_nonneg(x)
    ensures_positive(x)  # Unproven: x can be 0.0!
    return x


@no_inline
def caller_bad_positive(x: Float32) -> Float32:
    requires_nonneg(x)
    var y = bad_positive_callee(x)
    prove_positive(y)
    return y


def main():
    var buf = List[Float32](length=8, fill=Float32(1.0))
    _ = caller_bad_align(buf.unsafe_ptr())
    _ = caller_bad_finite(Float32(1.0))
    _ = caller_bad_positive(Float32(1.0))
