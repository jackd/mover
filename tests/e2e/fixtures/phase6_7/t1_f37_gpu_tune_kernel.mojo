"""Tier 1 F37 fixture: verified GPU kernel with loop & # @... contracts for `mover tune`."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def tune_vector_scale_loop_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    cols_arg: Int64,
    scale: Float32,
):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, bid, bdim, gdim)
    # @requires(bdim == 32)
    var cols = Int(cols_arg)
    # @requires(cols >= 32 and cols <= 1024 and cols % 32 == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](in_ptr)
    # @requires_disjoint(out_ptr, in_ptr)
    # @axiom_isfinite["host finite input"](in_ptr)
    # @requires_isfinite(scale)
    var base = bid * cols
    var iters = cols // 32
    for k in range(iters):
        # @invariant(k >= 0 and k <= iters)
        var idx = base + k * 32 + tid
        var x = in_ptr.unsafe_load(idx)
        out_ptr.unsafe_store(idx, x * scale + Float32(0.25))


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](256)
        var d_in = ctx.enqueue_create_buffer[DType.float32](256)
        ctx.enqueue_function[tune_vector_scale_loop_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(128),
            Float32(0.5),
            grid_dim=2,
            block_dim=32,
        )
        ctx.synchronize()
