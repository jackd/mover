"""Tier 1 F34 fixture: static GPU shared-memory race-freedom with barriers and loops."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import gpu_launch_bounds, prove_race_free, requires


def smem_disjoint_and_raw_ok(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        64, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    smem[tid] = Float32(tid)
    barrier()
    out_ptr[tid] = smem[31 - tid]
    prove_race_free()


def smem_loop_trailing_barrier_ok(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    iters: Int64,
):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var n = Int(iters)
    requires(n >= 1 and n <= 8)

    var smem = stack_allocation[
        64, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var acc = Float32(0.0)
    for k in range(n):
        smem[tid] = Float32(tid + k)
        barrier()
        acc += smem[(tid + 1) & 31]
        barrier()
    out_ptr[tid] = acc
    prove_race_free()


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[smem_disjoint_and_raw_ok](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[smem_loop_trailing_barrier_ok](
            d_out.unsafe_ptr(), Int64(4), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
