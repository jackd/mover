"""Phase 5 M3 (F22): End-to-End Zero-Axiom Host->GPU MAX RMSNorm Kernel.

Adapted directly from `benchmarks/max_kernels/max_gpu_rmsnorm.mojo` (upstream MAX
`max/kernels/src/nn/normalization.mojo:723-790`), demonstrating full end-to-end
Host->GPU launch contract verification with:
  - 0 boundary axioms (`--forbid-axioms`): NVPTX ISA sreg bounds are automatically
    asserted on `ptx_kernel` functions without needing `# @gpu_launch_bounds`.
  - 0 entrypoint preconditions: `main()`'s `DeviceContext.enqueue_function` call
    proves all kernel `requires*` (shape, 16B alignment from 256B `enqueue_create_buffer`,
    buffer disjointness, `block_dim == 256`, `grid_dim == num_rows`, `requires_positive(eps)`,
    and hardware launch-dim bounds).
  - 0 warnings (`--deny-warnings`).
"""

from std.math import ceildiv, rsqrt
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import block


def max_rms_norm_gpu_block(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    gamma_ptr: Pointer[Float32, MutAnyOrigin],
    num_rows_arg: Int64,
    num_cols_arg: Int64,
    eps: Float32,
):
    comptime simd_width = 4
    comptime block_size = 256
    var num_rows = Int(num_rows_arg)
    var num_cols = Int(num_cols_arg)
    # @requires(num_rows > 0 and num_rows <= 65536 and num_cols > 0 and num_cols <= 65536 and num_cols % (block_size * simd_width) == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](in_ptr)
    # @requires_aligned[16](gamma_ptr)
    # @requires_disjoint(out_ptr, in_ptr)
    # @requires_disjoint(out_ptr, gamma_ptr)
    # @requires_positive(eps)

    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @requires(bdim == block_size)
    # @requires(gdim == num_rows)

    var inp = TileTensor(in_ptr, row_major(Coord(num_rows, num_cols)))
    var out = TileTensor(out_ptr, row_major(Coord(num_rows, num_cols)))
    var gamma = TileTensor(gamma_ptr, row_major(Coord(num_cols)))

    var thread_m2 = Float32(0.0)
    var iters = ceildiv(num_cols // simd_width, bdim)

    # Pass 1 (verbatim `nn/normalization.mojo:757-761`)
    for x in range(iters):
        var offset = x * bdim * simd_width + tid * simd_width
        if offset < num_cols:
            var vec_data = inp.load[width=simd_width, alignment=1]((row, offset))
            thread_m2 += (vec_data * vec_data).reduce_add()

    var row_m2 = block.sum[block_size=256](thread_m2)
    var norm_factor = rsqrt((row_m2 / Float32(num_cols)) + eps)

    # Pass 2 (verbatim `nn/normalization.mojo:769-789`)
    for x in range(iters):
        var offset = x * bdim * simd_width + tid * simd_width
        if offset < num_cols:
            var vec_data = inp.load[width=simd_width, alignment=1]((row, offset))
            var gamma_val = gamma.load[width=simd_width, alignment=1]((offset,))
            out.store[width=simd_width, alignment=1](
                (row, offset), vec_data * norm_factor * gamma_val
            )


def main() raises:
    with DeviceContext() as ctx:
        var rows: Int64 = 128
        var cols: Int64 = 4096
        var n = Int(rows * cols)
        var d_in = ctx.enqueue_create_buffer[DType.float32](n)
        var d_out = ctx.enqueue_create_buffer[DType.float32](n)
        var d_g = ctx.enqueue_create_buffer[DType.float32](Int(cols))
        ctx.enqueue_function[max_rms_norm_gpu_block](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            d_g.unsafe_ptr(),
            rows,
            cols,
            Float32(1e-5),
            grid_dim=Int(rows),
            block_dim=256,
        )
        ctx.synchronize()
