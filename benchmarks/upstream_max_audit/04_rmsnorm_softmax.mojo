"""Verbatim production MAX Family 4 harness: Production RMSNorm & Softmax.

Instantiates verbatim MAX 26.8.0 GPU kernels directly from installed `.mojoc`
packages:
- `nn.normalization.rms_norm_gpu`
- `nn.softmax._softmax_gpu`
"""

from layout import Coord, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.normalization import rms_norm_gpu
from nn.softmax import _softmax_gpu


def _run_rmsnorm(ctx: DeviceContext) raises:
    var rows = 128
    var cols = 4096
    var n = rows * cols
    var d_in = ctx.enqueue_create_buffer[DType.bfloat16](n)
    var d_out = ctx.enqueue_create_buffer[DType.bfloat16](n)
    var d_gamma = ctx.enqueue_create_buffer[DType.bfloat16](cols)

    var in_tensor = TileTensor(d_in, row_major(rows, cols))
    var out_tensor = TileTensor(d_out, row_major(rows, cols))
    var gamma_tensor = TileTensor(d_gamma, row_major(cols))

    @always_inline
    def input_fn[
        width: Int
    ](coords: Coord) {var in_tensor} -> SIMD[DType.bfloat16, width]:
        return in_tensor.load[width=width](coords)

    @always_inline
    def output_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[DType.bfloat16, width]) {var out_tensor}:
        out_tensor.store[alignment=alignment](coords, val)

    rms_norm_gpu[
        rank=2,
        epsilon=Float32(1e-5),
        weight_offset=Float32(0.0),
        multiply_before_cast=True,
    ](input_fn, output_fn, Coord(rows, cols), gamma_tensor, ctx)


def _run_softmax(ctx: DeviceContext) raises:
    var rows = 128
    var cols = 4096
    var n = rows * cols
    var d_in = ctx.enqueue_create_buffer[DType.bfloat16](n)
    var d_out = ctx.enqueue_create_buffer[DType.bfloat16](n)

    var in_tensor = TileTensor(d_in, row_major(rows, cols))
    var out_tensor = TileTensor(d_out, row_major(rows, cols))

    @always_inline
    def input_fn[
        width: Int
    ](coords: Coord) {var in_tensor} -> SIMD[DType.bfloat16, width]:
        return in_tensor.load[width=width](coords)

    _softmax_gpu[DType.bfloat16, simd_width=4](
        input_fn, Coord(rows, cols), out_tensor, axis=1, ctx=ctx
    )


def main() raises:
    with DeviceContext() as ctx:
        _run_rmsnorm(ctx)
        _run_softmax(ctx)
        ctx.synchronize()
