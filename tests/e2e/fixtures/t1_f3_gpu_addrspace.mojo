"""Tier 1 F3 & Tier 3 C05 NVPTX GPU fixture: `ptr addrspace(N)` / shared memory & vec4 lowering."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import block

from mover import (
    gpu_launch_bounds,
    prove,
    requires,
    requires_aligned,
    requires_disjoint,
)


def gpu_addrspace_vec_kernel(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
):
    comptime block_size = 256
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    requires(
        rows > 0
        and rows <= 65536
        and cols > 0
        and cols <= 65536
        and cols % (block_size * 4) == 0
    )
    requires_aligned[16](dst_ptr)
    requires_aligned[16](src_ptr)
    requires_disjoint(dst_ptr, src_ptr)

    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == block_size)

    # Thread-divergent obligation suppressed cleanly in Phase 2A `mover lower --deny-warnings`
    prove(tid >= 0 and tid < block_size)

    if bid < rows:
        var row_off = bid * cols
        var s_row = src_ptr.unsafe_offset(row_off)
        var d_row = dst_ptr.unsafe_offset(row_off)
        var acc = SIMD[DType.float32, 4](0.0)
        var c = tid * 4
        while c < cols:
            var v = s_row.unsafe_load[width=4](c)
            acc += v
            c += bdim * 4

        # `block.sum` uses NVPTX shared memory (`ptr addrspace(3)` / `addrspacecast`)
        var row_sum = block.sum[block_size=256](acc.reduce_add())

        c = tid * 4
        while c < cols:
            var v2 = s_row.unsafe_load[width=4](c)
            d_row.unsafe_store(c, v2 + row_sum)
            c += bdim * 4


def main() raises:
    with DeviceContext() as ctx:
        var rows: Int64 = 4
        var cols: Int64 = 1024
        var n = Int(rows * cols)
        var d_out = ctx.enqueue_create_buffer[DType.float32](n)
        var d_in = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[gpu_addrspace_vec_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            rows,
            cols,
            grid_dim=Int(rows),
            block_dim=256,
        )
        ctx.synchronize()
