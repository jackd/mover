"""Tier 2 F6 fixture: INT64_MIN tag, exact 0/1 boundaries, cone-of-influence filtering, loop PtrContractInst detail, clean neighbor."""

from std.memory import Pointer
from mover import ensures, prove, prove_aligned, requires, requires_aligned


@export("fn_int64_min_negation")
@no_inline
def fn_int64_min_negation(x: Int) abi("C") -> Int:
    requires(x < 0)
    prove(-x > 0)
    return -x


@export("fn_boundary_zero")
@no_inline
def fn_boundary_zero(n: Int) abi("C") -> Int:
    requires(n >= 0)
    prove(n > 0)
    return n


@export("fn_boundary_one")
@no_inline
def fn_boundary_one(n: Int) abi("C") -> Int:
    requires(n >= 1)
    prove(n > 1)
    return n


@export("fn_coi_five_params")
@no_inline
def fn_coi_five_params(
    used_a: Int,
    unused_b: Int,
    unused_c: Int,
    unused_d: Int,
    unused_e: Int,
) abi("C") -> Int:
    prove(used_a > 0)
    return used_a + unused_b + unused_c + unused_d + unused_e


@export("fn_loop_ptr_align_fail")
@no_inline
def fn_loop_ptr_align_fail(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    requires(n >= 2 and n <= 32)
    requires_aligned[16](p)
    for step_i in range(n):
        prove_aligned[16](p.unsafe_offset(step_i))
        p.unsafe_store(step_i, Float32(1.0))


@export("fn_clean_proven_neighbor")
@no_inline
def fn_clean_proven_neighbor(
    p: Pointer[Int64, MutAnyOrigin],
    x: Int,
) abi("C") -> Int:
    requires(x >= 10 and x <= 1000)
    prove(x >= 10)
    p.unsafe_store(0, Int64(x))
    ensures(x >= 10)
    return x
