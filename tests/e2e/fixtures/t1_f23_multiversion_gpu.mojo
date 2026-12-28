"""Tier 1 F23 GPU fixture: zero-axiom runtime fast-path multi-versioning on sm_80."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from mover import verified_div_pow2, verified_load, verified_store


def gpu_scale_multiversion(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    cols_arg: Int64,
):
    var cols = Int(cols_arg)
    if cols <= 0 or cols > 4096:
        return
    var row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    if row < 0 or row >= 64:
        return
    var row_off = row * cols
    if Int(out_ptr) % 16 == 0 and Int(in_ptr) % 16 == 0 and cols % 4 == 0:
        var vecs = verified_div_pow2[4](cols)
        var v = tid
        while v < vecs:
            var off = row_off + v * 4
            var x = verified_load[4, 16](in_ptr, off)
            verified_store[4, 16](out_ptr, off, x * Float32(2.0))
            v += bdim
    else:
        var c = tid
        while c < cols:
            var off = row_off + c
            out_ptr[off] = in_ptr[off] * Float32(2.0)
            c += bdim


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](1024)
        var d_in = ctx.enqueue_create_buffer[DType.float32](1024)
        ctx.enqueue_function[gpu_scale_multiversion](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(128),
            grid_dim=8,
            block_dim=32,
        )
        ctx.synchronize()
