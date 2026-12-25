"""Tier 1 F4 & Tier 3 C04 fixture: Hybrid-SMT unsigned comparisons and symbolic sdiv/udiv/srem/urem."""

from mover import ensures, prove, requires


@export("fn_uint64_cmp_nonlinear")
@no_inline
def fn_uint64_cmp_nonlinear(
    u_row: UInt64,
    u_col: UInt64,
    u_rows: UInt64,
    u_cols: UInt64,
) abi("C") -> UInt64:
    requires(
        u_rows > 0
        and u_cols >= 1
        and u_rows <= 65536
        and u_cols <= 65536
        and u_row < u_rows
        and u_col <= u_cols - 1
    )
    var idx = u_row * u_cols + u_col
    var cap = u_rows * u_cols
    prove(idx < cap and cap >= u_cols)
    return idx


@export("fn_sym_sdiv_srem")
@no_inline
def fn_sym_sdiv_srem(x: Int, d: Int) abi("C") -> Int:
    requires(x >= 0 and x <= 1_000_000_000 and d >= 1 and d <= 65536)
    var q = x // d
    var r = x % d
    prove(q >= 0 and r >= 0 and r < d and q * d + r == x)
    return q + r


@export("fn_sym_udiv_urem")
@no_inline
def fn_sym_udiv_urem(u: UInt64, d: UInt64) abi("C") -> UInt64:
    requires(u <= 1_000_000_000 and d >= 1 and d <= 65536)
    var q = u // d
    var r = u % d
    prove(r < d and q * d + r == u)
    return q + r


@export("fn_nonlinear_tile_bounds")
@no_inline
def fn_nonlinear_tile_bounds(
    b: Int,
    tid: Int,
    block_sz: Int,
    grid_sz: Int,
    total_n: Int,
) abi("C") -> Int:
    requires(
        block_sz >= 1
        and block_sz <= 1024
        and grid_sz >= 1
        and grid_sz <= 65536
        and total_n == grid_sz * block_sz
        and b >= 0
        and b < grid_sz
        and tid >= 0
        and tid < block_sz
    )
    var idx = b * block_sz + tid
    prove(idx >= 0 and idx < total_n)
    return idx


@export("pure_u64_div_helper")
@no_inline
def pure_u64_div_helper(u: UInt64) abi("C") -> UInt64:
    requires(u <= 1_000_000)
    var q = u // 16
    ensures(q <= 62500)
    return q


@export("caller_pure_u64")
@no_inline
def caller_pure_u64(u: UInt64) abi("C") -> UInt64:
    requires(u <= 1_000_000)
    var dead_q = pure_u64_div_helper(u)
    _ = dead_q
    return u + 1


def main():
    _ = fn_uint64_cmp_nonlinear(2, 3, 8, 16)
    _ = fn_sym_sdiv_srem(100, 7)
    _ = fn_sym_udiv_urem(100, 7)
    _ = fn_nonlinear_tile_bounds(2, 5, 32, 8, 256)
    _ = caller_pure_u64(128)
