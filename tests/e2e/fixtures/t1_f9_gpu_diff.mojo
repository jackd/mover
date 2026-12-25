"""Tier 1 F9 GPU fixture: 3-way `mover diff --lower --target-accelerator sm_80` PTX v4 & byte mem metrics."""

from std.math import ceildiv
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext

from mover import (
    gpu_launch_bounds,
    requires,
    requires_aligned,
    requires_disjoint,
)


def gpu_vec4_and_div_kernel(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
):
    comptime simd_width = 4
    comptime block_size = 256
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    requires(
        rows > 0
        and rows <= 65536
        and cols > 0
        and cols <= 65536
        and cols % (block_size * simd_width) == 0
    )
    requires_aligned[16](dst_ptr)
    requires_aligned[16](src_ptr)
    requires_disjoint(dst_ptr, src_ptr)

    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, row, bdim, gdim)
    requires(bdim == block_size)

    var inp = TileTensor(src_ptr, row_major(Coord(rows, cols)))
    var out = TileTensor(dst_ptr, row_major(Coord(rows, cols)))
    var iters = ceildiv(cols // simd_width, bdim)

    if row < rows:
        for step in range(iters):
            var offset = step * bdim * simd_width + tid * simd_width
            if offset < cols:
                var v = inp.load[width=simd_width, alignment=1]((row, offset))
                out.store[width=simd_width, alignment=1]((row, offset), v * Float32(2.0))


def main() raises:
    with DeviceContext() as ctx:
        var rows: Int64 = 16
        var cols: Int64 = 1024
        var n = Int(rows * cols)
        var d_out = ctx.enqueue_create_buffer[DType.float32](n)
        var d_in = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[gpu_vec4_and_div_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            rows,
            cols,
            grid_dim=Int(rows),
            block_dim=256,
        )
        ctx.synchronize()
