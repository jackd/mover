"""Phase 8 fixture: unannotated GPU kernel with multi-line / tuple block_dim launch site."""

from std.math import ceildiv
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext


def p8_vec_scale_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
    scale: Float32,
):
    comptime simd_width = 4
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)

    var inp = TileTensor(in_ptr, row_major(Coord(rows, cols)))
    var out = TileTensor(out_ptr, row_major(Coord(rows, cols)))
    var iters = ceildiv(cols // simd_width, bdim)
    for x in range(iters):
        var offset = x * bdim * simd_width + tid * simd_width
        if offset < cols:
            var v = inp.load[width=simd_width, alignment=1]((row, offset))
            out.store[width=simd_width, alignment=1]((row, offset), v * scale)


def main() raises:
    with DeviceContext() as ctx:
        var rows: Int64 = 16
        var cols: Int64 = 1024
        var n = Int(rows * cols)
        var d_in = ctx.enqueue_create_buffer[DType.float32](n)
        var d_out = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[p8_vec_scale_kernel](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            rows,
            cols,
            Float32(2.0),
            grid_dim=(Int(rows), 1),
            block_dim=(256, 1),
        )
        ctx.synchronize()
