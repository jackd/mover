"""Tier 2 F19 fixture: four distinct divergent-barrier deadlock patterns."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import gpu_launch_bounds, requires


def barrier_in_div_if(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var smem = stack_allocation[
        32, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    if tid < 16:
        smem[tid] = Float32(1.0)
        barrier()
    out_ptr[tid] = smem[tid]


def barrier_after_early_return(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var smem = stack_allocation[
        32, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    if tid == 0:
        return
    smem[tid] = Float32(2.0)
    barrier()
    out_ptr[tid] = smem[tid]


def barrier_in_div_loop(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var smem = stack_allocation[
        32, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var lim = tid & 7
    for i in range(lim):
        smem[tid] = Float32(i)
        barrier()
    out_ptr[tid] = smem[tid]


def barrier_after_phi_flag(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var smem = stack_allocation[
        32, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var flag: Int = 0
    if tid < 16:
        flag = 1
    if flag == 1:
        smem[tid] = Float32(3.0)
        barrier()
    out_ptr[tid] = smem[tid]


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[barrier_in_div_if](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[barrier_after_early_return](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[barrier_in_div_loop](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[barrier_after_phi_flag](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
