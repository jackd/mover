"""Tier 2 F19 `--comments` fixture: divergent barrier line-remapping check."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def comments_divergent_barrier_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, bid, bdim, gdim)
    # @requires(bdim == 32)
    var smem = stack_allocation[
        32, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    if tid < 16:
        smem[tid] = Float32(1.0)
        barrier()
    out_ptr[tid] = smem[tid]


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[comments_divergent_barrier_kernel](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
