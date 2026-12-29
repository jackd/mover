"""Phase 8 negative fixture: GPU kernel with an unprovable obligation for fail-closed tune tests."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def p8_unverified_gpu_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    cols_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, bid, bdim, gdim)
    # @requires(bdim == 32)
    var cols = Int(cols_arg)
    # @requires(cols >= 32 and cols <= 1024)
    # @prove(cols > 10000)
    var idx = bid * bdim + tid
    if idx < cols:
        out_ptr.unsafe_store(idx, in_ptr.unsafe_load(idx))


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](128)
        var d_in = ctx.enqueue_create_buffer[DType.float32](128)
        ctx.enqueue_function[p8_unverified_gpu_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(128),
            grid_dim=4,
            block_dim=32,
        )
        ctx.synchronize()
