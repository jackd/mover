"""Tier 2 F3 GPU fixture: divergent `prove` triggering DIVERGENT_ASSUME under Phase 1 `mover build --deny-warnings`."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext

from mover import gpu_launch_bounds, prove, requires


def gpu_divergent_prove_trap(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var n = Int(n_arg)
    requires(n >= 0 and n <= 65536)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    if tid < n:
        prove(tid >= 0)
        dst_ptr.unsafe_store(tid, Float32(1.0))


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](64)
        ctx.enqueue_function[gpu_divergent_prove_trap](
            d_out.unsafe_ptr(),
            Int64(64),
            grid_dim=1,
            block_dim=64,
        )
        ctx.synchronize()
