"""Verbatim production MAX Family 3 harness: Quantized Dequantization & MatMul.

Instantiates verbatim MAX 26.8.0 GPU kernels directly from installed `.mojoc`
packages:
- `quantization.qmatmul_gpu.matmul_gpu_qint4[group_size=128]`
- `linalg.fp8_quantization.quantize_static_scaled_fp8`
- `linalg.mxfp4_dequant.dequant_mxfp4`
"""

from layout import Coord, Idx, TileTensor, row_major
from linalg.fp8_quantization import quantize_static_scaled_fp8
from linalg.mxfp4_dequant import dequant_mxfp4
from max.gpu.host import DeviceContext
from quantization.qmatmul_gpu import matmul_gpu_qint4


def _run_qint4_matmul(ctx: DeviceContext) raises:
    comptime hidden = 4096
    comptime group_size = 128
    comptime packed_k = (hidden // group_size) * (group_size // 2 + 2)

    var m = 128
    var d_a = ctx.enqueue_create_buffer[DType.bfloat16](m * hidden)
    var d_b = ctx.enqueue_create_buffer[DType.uint8](hidden * packed_k)
    var d_c = ctx.enqueue_create_buffer[DType.bfloat16](m * hidden)

    var a = TileTensor(d_a.unsafe_ptr(), row_major(Coord(m, Idx[hidden])))
    var b = TileTensor(
        d_b.unsafe_ptr(), row_major(Coord(Idx[hidden], Idx[packed_k]))
    )
    var c = TileTensor(d_c.unsafe_ptr(), row_major(Coord(m, Idx[hidden])))
    matmul_gpu_qint4[group_size=group_size](c, a, b, ctx)


def _run_fp8_and_mxfp4(ctx: DeviceContext) raises:
    comptime hidden = 4096

    var m = 128
    var d_in = ctx.enqueue_create_buffer[DType.bfloat16](m * hidden)
    var d_fp8 = ctx.enqueue_create_buffer[DType.float8_e4m3fn](m * hidden)

    var inp = TileTensor(d_in.unsafe_ptr(), row_major(Coord(m, Idx[hidden])))
    var fp8 = TileTensor(d_fp8.unsafe_ptr(), row_major(Coord(m, Idx[hidden])))
    quantize_static_scaled_fp8[DType.float8_e4m3fn, DType.bfloat16](
        fp8, inp, Float32(1.0), ctx
    )

    var d_packed = ctx.enqueue_create_buffer[DType.uint8](m * (hidden // 2))
    var d_scales = ctx.enqueue_create_buffer[DType.float8_e8m0fnu](
        m * (hidden // 32)
    )
    var d_deq = ctx.enqueue_create_buffer[DType.bfloat16](m * hidden)

    var packed = TileTensor(
        d_packed.unsafe_ptr(),
        row_major(Coord(m, Idx[hidden // 2])),
    )
    var scales = TileTensor(
        d_scales.unsafe_ptr(),
        row_major(Coord(m, Idx[hidden // 32])),
    )
    var deq = TileTensor(d_deq.unsafe_ptr(), row_major(Coord(m, Idx[hidden])))
    dequant_mxfp4(ctx, deq, packed, scales, m, hidden)


def main() raises:
    with DeviceContext() as ctx:
        _run_qint4_matmul(ctx)
        _run_fp8_and_mxfp4(ctx)
        ctx.synchronize()
