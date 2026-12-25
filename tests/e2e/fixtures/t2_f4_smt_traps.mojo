"""Tier 2 F4 fixture: Hybrid-SMT signed overflow, negative-to-UInt64 ult wrap, div-by-zero, negative dividend, nonlinear overflow."""

from mover import prove, requires


@export("fn_signed_overflow_plus1")
@no_inline
def fn_signed_overflow_plus1(x: Int) abi("C") -> Int:
    requires(x >= 0)
    prove(x + 1 > x)
    return x + 1


@export("fn_neg_to_uint64_wrap")
@no_inline
def fn_neg_to_uint64_wrap(x: Int) abi("C") -> Int:
    requires(x >= -1 and x < 50)
    prove(UInt64(x) < 100)
    return x


@export("fn_div_by_zero_unguarded")
@no_inline
def fn_div_by_zero_unguarded(x: Int, d: Int) abi("C") -> Int:
    requires(x >= 0 and x <= 1000 and d >= 0 and d <= 1000)
    prove((x // d) * d + (x % d) == x and (x % d) < d)
    return x


@export("fn_neg_dividend_floor_div")
@no_inline
def fn_neg_dividend_floor_div(x: Int, d: Int) abi("C") -> Int:
    requires(x >= -16 and x <= 100 and d >= 2 and d <= 16)
    prove(x // d >= 0)
    return x // d


@export("fn_nonlinear_mul_overflow")
@no_inline
def fn_nonlinear_mul_overflow(b: Int, block_sz: Int) abi("C") -> Int:
    requires(b >= 1 and block_sz >= 1)
    prove(b * block_sz > 0)
    return b * block_sz
