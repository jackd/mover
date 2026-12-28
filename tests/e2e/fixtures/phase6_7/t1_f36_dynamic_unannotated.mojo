"""Tier 1 F36 fixture: unannotated dynamic-shape GPU kernel for proof-guided multi-versioning."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def dynamic_scale_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
    scale: Float32,
):
    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    var bid = Int(block_idx.x)
    var n = Int(n_arg)
    var idx = bid * bdim + tid
    if idx < n:
        var v = in_ptr.unsafe_load(idx)
        out_ptr.unsafe_store(idx, v * scale + Float32(0.5))


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](128)
        var d_in = ctx.enqueue_create_buffer[DType.float32](128)
        ctx.enqueue_function[dynamic_scale_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(128),
            Float32(0.5),
            grid_dim=4,
            block_dim=32,
        )
        ctx.synchronize()
