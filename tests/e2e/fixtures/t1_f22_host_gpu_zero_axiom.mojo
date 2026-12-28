"""Tier 1 F22 fixture: end-to-end Host->GPU launch contract checking with 0 boundary axioms."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import (
    prove,
    requires,
    requires_aligned,
    requires_disjoint,
    verified_load,
    verified_store,
)


def zero_axiom_scale_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
):
    comptime block_size = 256
    comptime simd_width = 4
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    requires(
        rows > 0
        and rows <= 4096
        and cols > 0
        and cols <= 4096
        and cols % (block_size * simd_width) == 0
    )
    requires_aligned[16](out_ptr)
    requires_aligned[16](in_ptr)
    requires_disjoint(out_ptr, in_ptr)

    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    requires(bdim == block_size and gdim == rows)

    prove(row >= 0 and row < rows)
    var off = row * cols + tid * simd_width
    var v = verified_load[simd_width, 16](in_ptr, off)
    verified_store[simd_width, 16](out_ptr, off, v * Float32(2.0))


def main() raises:
    with DeviceContext() as ctx:
        var rows: Int64 = 64
        var cols: Int64 = 1024
        var n = Int(rows * cols)
        var d_out = ctx.enqueue_create_buffer[DType.float32](n)
        var d_in = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[zero_axiom_scale_gpu](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            rows,
            cols,
            grid_dim=Int(rows),
            block_dim=256,
        )
        ctx.synchronize()
