"""Upstream MAX GPU Block Softmax (`modular/modular @ 342bd6a4`, `nn/softmax.mojo`).

Adapted from upstream MAX 3-pass block softmax using real `layout.TileTensor`
and `max.gpu`, annotated ONLY with zero-dependency `# @...` structured comments
(`--comments`):
  - Upstream runs three `if offset < num_cols:` bounds guards inside the block
    loops plus signed floor-div `num_cols // simd_width` and `ceildiv(...)`.
  - Under the standard Transformer contract (`num_cols % (bdim * simd_width) == 0`),
    Phase 2A `mover lower` proves all three `if offset < num_cols:` branches always
    true, folds them directly, rewrites integer divisions, and upgrades `alignment=1`
    vector loads/stores to `align 16` (`ld.global.v4.f32` / `st.global.v4.f32`).
"""

from std.math import ceildiv, exp
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import block


def max_softmax_gpu_block(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    num_rows_arg: Int64,
    num_cols_arg: Int64,
):
    comptime simd_width = 4
    comptime block_size = 256
    var num_rows = Int(num_rows_arg)
    var num_cols = Int(num_cols_arg)
    # @requires(num_rows > 0 and num_rows <= 65536 and num_cols > 0 and num_cols <= 65536 and num_cols % (block_size * simd_width) == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](in_ptr)
    # @requires_disjoint(out_ptr, in_ptr)

    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, row, bdim, gdim)
    # @requires(bdim == block_size)

    var inp = TileTensor(in_ptr, row_major(Coord(num_rows, num_cols)))
    var out = TileTensor(out_ptr, row_major(Coord(num_rows, num_cols)))

    var iters = ceildiv(num_cols // simd_width, bdim)

    # Pass 1: block max
    var local_max = Float32(-65536.0)
    for x in range(iters):
        var offset = x * bdim * simd_width + tid * simd_width
        if offset < num_cols:
            var v = inp.load[width=simd_width, alignment=1]((row, offset))
            var v_max = v.reduce_max()
            if v_max > local_max:
                local_max = v_max

    var row_max = block.max[block_size=256](local_max)

    # Pass 2: exp(x - max) and block sum
    var local_sum = Float32(0.0)
    for x in range(iters):
        var offset = x * bdim * simd_width + tid * simd_width
        if offset < num_cols:
            var v = inp.load[width=simd_width, alignment=1]((row, offset))
            var ex = exp(v - SIMD[DType.float32, simd_width](row_max))
            out.store[width=simd_width, alignment=1]((row, offset), ex)
            local_sum += ex.reduce_add()

    var row_sum = block.sum[block_size=256](local_sum)
    var inv_sum = Float32(1.0) / row_sum

    # Pass 3: normalize
    for x in range(iters):
        var offset = x * bdim * simd_width + tid * simd_width
        if offset < num_cols:
            var v = out.load[width=simd_width, alignment=1]((row, offset))
            out.store[width=simd_width, alignment=1](
                (row, offset), v * SIMD[DType.float32, simd_width](inv_sum)
            )


def main() raises:
    with DeviceContext() as ctx:
        var rows: Int64 = 128
        var cols: Int64 = 4096
        var n = Int(rows * cols)
        var d_in = ctx.enqueue_create_buffer[DType.float32](n)
        var d_out = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[max_softmax_gpu_block](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            rows,
            cols,
            grid_dim=Int(rows),
            block_dim=256,
        )
        ctx.synchronize()
