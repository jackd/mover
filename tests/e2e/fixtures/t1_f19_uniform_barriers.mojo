"""Tier 1 F19 fixture: uniform barrier() and syncwarp() inside uniform branch and loop."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, syncwarp, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import gpu_launch_bounds, requires


def uniform_barrier_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    num_tiles_arg: Int64,
):
    var num_tiles = Int(num_tiles_arg)
    requires(num_tiles > 0 and num_tiles <= 64)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        32, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    if bid < gdim:
        for t in range(num_tiles):
            smem[tid] = in_ptr[t * 32 + tid]
            barrier()
            syncwarp()
            out_ptr[t * 32 + tid] = smem[31 - tid]
            barrier()


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](128)
        var d_in = ctx.enqueue_create_buffer[DType.float32](128)
        ctx.enqueue_function[uniform_barrier_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(4),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
