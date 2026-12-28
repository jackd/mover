"""Tier 1/2 F27 fixture: scalar, pointer, float, and proven obligations for candidate_preconditions."""

from std.memory import Pointer
from mover import (
    prove,
    prove_aligned,
    prove_disjoint,
    prove_isfinite,
    prove_nonnull,
    prove_positive,
    requires,
)


@no_inline
def fn_proven_control(x: Int) -> Int:
    requires(x >= 0 and x <= 100)
    prove(x >= 0)
    return x


@no_inline
def fn_fail_scalar_nonneg(n: Int) -> Int:
    prove(n >= 0)
    return n


@no_inline
def fn_fail_ptr_align_nonnull_disjoint(
    p: Pointer[Float32, MutAnyOrigin],
    q: Pointer[Float32, MutAnyOrigin],
) -> Float32:
    prove_aligned[16](p)
    prove_nonnull(p)
    prove_disjoint(p, q)
    return p.unsafe_load(0) + q.unsafe_load(0)


@no_inline
def fn_fail_float_contracts(x: Float32, eps: Float32) -> Float32:
    prove_isfinite(x)
    prove_positive(eps)
    return x / eps


def main():
    var a = List[Float32](length=4, fill=Float32(1.0))
    var b = List[Float32](length=4, fill=Float32(2.0))
    _ = fn_proven_control(5)
    _ = fn_fail_scalar_nonneg(1)
    _ = fn_fail_ptr_align_nonnull_disjoint(a.unsafe_ptr(), b.unsafe_ptr())
    _ = fn_fail_float_contracts(Float32(1.0), Float32(0.5))
