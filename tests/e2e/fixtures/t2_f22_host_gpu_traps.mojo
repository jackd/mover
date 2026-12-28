"""Tier 2 F22 fixture: Host->GPU launch traps (bad block_dim, aliased buffers, bad scalar)."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import requires, requires_aligned, requires_disjoint


def bad_block_dim_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
):
    var bdim = Int(block_dim.x)
    var tid = Int(thread_idx.x)
    requires(bdim == 256)
    out_ptr[tid] = in_ptr[tid]


def aliased_buffers_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
):
    var tid = Int(thread_idx.x)
    requires_aligned[16](out_ptr)
    requires_aligned[16](in_ptr)
    requires_disjoint(out_ptr, in_ptr)
    out_ptr[tid] = in_ptr[tid] * Float32(2.0)


def bad_cols_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    cols_arg: Int64,
):
    var cols = Int(cols_arg)
    var tid = Int(thread_idx.x)
    requires(cols > 0 and cols % 1024 == 0)
    out_ptr[tid] = Float32(cols)


def launch_bad_block_dim() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](256)
        var d_in = ctx.enqueue_create_buffer[DType.float32](256)
        ctx.enqueue_function[bad_block_dim_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            grid_dim=1,
            block_dim=128,
        )
        ctx.synchronize()


def launch_aliased_buffers() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](256)
        var p1 = d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p2 = d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[aliased_buffers_kernel](
            p1,
            p2,
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()


def launch_bad_cols() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](256)
        ctx.enqueue_function[bad_cols_kernel](
            d_out.unsafe_ptr(),
            Int64(1020),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()


def main() raises:
    launch_bad_block_dim()
    launch_aliased_buffers()
    launch_bad_cols()
