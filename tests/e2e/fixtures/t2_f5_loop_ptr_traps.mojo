"""Tier 2 F5 & Tier 3 C06 fixture: 1-byte misalignment, stride-8 non-multiple, countdown OOB, exit leak, nested 2D OOB."""

from std.memory import Pointer
from mover import prove, prove_aligned, requires, requires_aligned


@export("fn_misaligned_by_1_elem")
@no_inline
def fn_misaligned_by_1_elem(p: Pointer[UInt8, MutAnyOrigin]) abi("C") -> Int:
    requires_aligned[16](p)
    var p1 = p.unsafe_offset(1)
    prove(Int(p1) % 16 == 0)
    prove_aligned[16](p1)
    return Int(p1.unsafe_load(0))


@export("fn_stride8_non_multiple_n")
@no_inline
def fn_stride8_non_multiple_n(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    requires(n >= 0 and n <= 1024)
    var i = 0
    while i < n:
        prove(i + 8 <= n)
        p.unsafe_store(i, Float32(1.0))
        i += 8


@export("fn_countdown_entry_oob")
@no_inline
def fn_countdown_entry_oob(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    requires(n >= 1 and n <= 64)
    var i = n
    while i > 0:
        prove(i < n)
        p.unsafe_store(i - 1, Float32(1.0))
        i -= 1


@export("fn_loop_exit_leak_trap")
@no_inline
def fn_loop_exit_leak_trap(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C") -> Int:
    requires(n >= 0 and n <= 64)
    var last = 0
    for i in range(n):
        last = i
        p.unsafe_store(i, Float32(1.0))
    prove(last < n)
    return last


@export("fn_nested_2d_stride_oob")
@no_inline
def fn_nested_2d_stride_oob(
    p: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    stride: Int,
    cap: Int,
) abi("C"):
    requires(
        rows >= 0
        and rows <= 64
        and cols >= 0
        and cols <= 64
        and stride >= 0
        and stride <= 128
        and cap == rows * cols
    )
    for r in range(rows):
        for c in range(cols):
            prove(r * stride + c < cap)
            p.unsafe_store(0, Float32(1.0))


@export("fn_nonlinear_tile_tail_oob")
@no_inline
def fn_nonlinear_tile_tail_oob(
    p: Pointer[Float32, MutAnyOrigin],
    b: Int,
    block_sz: Int,
    grid_sz: Int,
    total_n: Int,
) abi("C"):
    requires(
        block_sz >= 1
        and block_sz <= 128
        and grid_sz >= 1
        and grid_sz <= 128
        and total_n == grid_sz * block_sz
        and b >= 0
        and b < grid_sz
    )
    var step_k = 0
    while step_k < block_sz:
        prove(b * block_sz + step_k + 8 <= total_n)
        p.unsafe_store(0, Float32(1.0))
        step_k += 8
