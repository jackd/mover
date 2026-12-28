"""Tier 1 F24 GPU fixture: AddressSpace.shared verified_inbounds_* and divergent verified_unreachable."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import (
    gpu_launch_bounds,
    requires,
    verified_inbounds_load,
    verified_inbounds_store,
    verified_unreachable,
)


def gpu_shared_inbounds_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var n = Int(n_arg)
    requires(n == 32)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32 and gdim == 1)

    if tid < 0 or tid >= 32:
        verified_unreachable()
        return

    var smem = stack_allocation[
        32, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var v = verified_inbounds_load(in_ptr, n, tid)
    verified_inbounds_store(smem, 32, tid, v + Float32(1.0))
    barrier()
    var s = verified_inbounds_load(smem, 32, tid)
    verified_inbounds_store(out_ptr, n, tid, s)


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        var d_in = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[gpu_shared_inbounds_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(32),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
