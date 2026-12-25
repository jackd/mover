"""Tier 1 F4 & Tier 2 F8 fixture: non-CSE 64-bit prime factorization obligation producing UNKNOWN under --timeout-ms 1."""

from mover import prove, requires


@export("fn_unknown_obligation")
@no_inline
def fn_unknown_obligation(a: UInt64, b: UInt64) abi("C") -> UInt64:
    requires(a >= 2 and a <= 4_294_967_295 and b >= 2 and b <= 4_294_967_295)
    # 18446744073709551557 (2^64 - 59) is prime, so no two integers >= 2 with
    # product < 2^64 can multiply to it; bit-blasting a 64-bit multiplier SAT check
    # deterministically exceeds --timeout-ms 1.
    var prod = a * b
    prove(prod != 18446744073709551557)
    return prod
