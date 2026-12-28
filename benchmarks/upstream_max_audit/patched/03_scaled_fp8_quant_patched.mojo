"""Phase 6C Patched Production MAX Kernel 3: Static Scaled FP8 Quantization (`linalg/fp8_quantization.mojo`).

Targets Rank #3 in `benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md`:
  - Verbatim `scaled_fp8_quant_r2` emitted 5 `div.s64` (10 div/rem), 33 scalar
    `st.global.b8` stores, and 65 FP32 NaN guards because `out_tensor.store`
    defaulted to `alignment=1`, `fp8_quantize[use_clamp=True]` lacked `nnan`/`ninf`,
    and flat-index 2D decomposition emitted signed `div.s64`.
  - Annotated ONLY with zero-dependency `# @...` structured comments (`--comments`)
    and 1 explicit `# @axiom_isfinite` boundary axiom for caller-provided bf16 inputs.
"""

from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def scaled_fp8_quant_patched(
    out_ptr: Pointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    in_ptr: Pointer[Scalar[DType.bfloat16], MutAnyOrigin],
    scale: Float32,
    num_rows_arg: Int64,
    num_cols_arg: Int64,
):
    comptime simd_width = 8
    comptime block_size = 256
    var num_rows = Int(num_rows_arg)
    var num_cols = Int(num_cols_arg)
    # @requires(num_rows > 0 and num_rows <= 65536 and num_cols > 0 and num_cols <= 65536 and num_cols % (block_size * simd_width) == 0)
    # @requires_aligned[16](in_ptr)
    # @requires_aligned[8](out_ptr)
    # @requires_disjoint(out_ptr, in_ptr)
    # @requires_positive(scale)
    # @axiom_isfinite["caller-guaranteed finite bf16 activations"](in_ptr)

    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @requires(bdim == block_size and gdim == (num_rows * num_cols) // (block_size * simd_width))

    var total_elems = num_rows * num_cols
    var elem_idx = (bid * bdim + tid) * simd_width
    var inp = TileTensor(in_ptr, row_major(Coord(num_rows, num_cols)))
    var out = TileTensor(out_ptr, row_major(Coord(num_rows, num_cols)))

    if elem_idx < total_elems:
        var row = elem_idx // num_cols
        var col = elem_idx % num_cols
        var v = inp.load[width=simd_width, alignment=1]((row, col)).cast[
            DType.float32
        ]()
        var inv_scale = Float32(1.0) / scale
        var scaled = v * SIMD[DType.float32, simd_width](inv_scale)
        var lo = SIMD[DType.float32, simd_width](-448.0)
        var hi = SIMD[DType.float32, simd_width](448.0)
        var clamped = min(max(scaled, lo), hi)
        var fp8_vals = clamped.cast[DType.float8_e4m3fn]()
        out.store[width=simd_width, alignment=1]((row, col), fp8_vals)


def main() raises:
    with DeviceContext() as ctx:
        var rows: Int64 = 4096
        var cols: Int64 = 4096
        var n = Int(rows * cols)
        var d_in = ctx.enqueue_create_buffer[DType.bfloat16](n)
        var d_out = ctx.enqueue_create_buffer[DType.float8_e4m3fn](n)
        ctx.enqueue_function[scaled_fp8_quant_patched](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Float32(0.5),
            rows,
            cols,
            grid_dim=n // (256 * 8),
            block_dim=256,
        )
        ctx.synchronize()
