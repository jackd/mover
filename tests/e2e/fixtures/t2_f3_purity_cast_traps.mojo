"""Tier 2 F3 fixture: pure helper PURE_FN_ASSUME warning, unconstrained inttoptr, and float-to-int cast traps."""

from std.memory import Pointer
from mover import prove, prove_aligned, prove_nonnull, requires


@export("pure_helper_warns")
@no_inline
def pure_helper_warns(x: Int) abi("C") -> Int:
    requires(x >= 0 and x <= 1_000_000)
    return x // 4


@export("fn_opaque_ptr_unaligned")
@no_inline
def fn_opaque_ptr_unaligned(raw_addr: Int) abi("C") -> Int:
    var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=1).unsafe_offset(
        raw_addr
    )
    prove_aligned[16](p)
    prove_nonnull(p)
    return raw_addr


@export("fn_float_to_int_unguarded")
@no_inline
def fn_float_to_int_unguarded(f: Float32) abi("C") -> Int:
    var k = Int(f * Float32(2.0))
    prove(k >= 0)
    return k
