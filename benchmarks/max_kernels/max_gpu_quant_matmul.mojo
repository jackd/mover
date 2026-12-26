"""Phase 4 GPU Evaluation (F15): Quantized MatMul (`int4`, `int8`, `fp8`) in MAX Mojo.

Zero-dependency `--comments` MAX GPU kernels using `layout.TileTensor` and `max.gpu`:
  - `max_quant_matmul_int4_gpu`: Packed 4-bit weights (2 nibbles per `UInt8`) + per-group
    `Float32` scales with group-index division/modulo (`kk // group_size`, `kk % group_size`)
    and bit-unpacking shifts (`& 0x0F`, `>> 4`).
  - `max_quant_matmul_int8_gpu`: Per-group `Int8` weights + `Float32` scales.
  - `max_quant_matmul_fp8_gpu`: `UInt8`-encoded IEEE FP8 E4M3FN weights (branchless decode
    compatible with both `sm_80` and `sm_89`) + per-group `Float32` scales.

Under standard LLM power-of-2 group-size contracts (`group_size = 64`), `mover lower`
proves all group/column bounds, rewrites every `sdiv`/`srem` to `lshr`/`and` (zero
`div.s64`/`rem.s64` in PTX), folds inner bounds checks, and upgrades activation
`alignment=1` vector loads to `align 16` (`ld.global.v4.f32`).
"""

from std.memory import Pointer, bitcast
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def max_quant_matmul_int4_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    act_ptr: Pointer[Float32, MutAnyOrigin],
    w_packed_ptr: Pointer[UInt8, MutAnyOrigin],
    scales_ptr: Pointer[Float32, MutAnyOrigin],
    m_arg: Int64,
    n_arg: Int64,
    k_arg: Int64,
):
    comptime group_size = 64
    comptime simd_width = 4
    comptime block_size = 256

    var m = Int(m_arg)
    var n = Int(n_arg)
    var k = Int(k_arg)
    # @requires(m > 0 and m <= 4096 and n > 0 and n <= 4096 and n % block_size == 0 and k > 0 and k <= 4096 and k % group_size == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](act_ptr)
    # @requires_aligned[16](scales_ptr)
    # @requires_disjoint(out_ptr, act_ptr)
    # @requires_disjoint(out_ptr, scales_ptr)

    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, row, bdim, gdim)
    # @requires(bdim == block_size and gdim == m)

    var num_groups = k // group_size
    var half_k = k // 2
    var col_tiles = n // bdim
    # @prove(num_groups >= 1 and half_k >= 32 and col_tiles >= 1)

    var act = TileTensor(act_ptr, row_major(Coord(m, k)))
    var out = TileTensor(out_ptr, row_major(Coord(m, n)))
    var w_packed = TileTensor(w_packed_ptr, row_major(Coord(n, half_k)))
    var scales = TileTensor(scales_ptr, row_major(Coord(n, num_groups)))

    for ct in range(col_tiles):
        var col_base = ct * bdim
        # @prove(col_base >= 0 and col_base + bdim <= n)
        var col = col_base + tid
        var acc = Float32(0.0)
        for kk in range(0, k, simd_width):
            var grp = kk // group_size
            var in_grp = kk % group_size
            var byte_idx = kk // 2
            # @prove(grp >= 0 and grp < num_groups and in_grp >= 0 and in_grp < group_size)
            if kk < k:
                var a_vec = act.load[width=simd_width, alignment=1]((row, kk))
                var sc = scales.load[width=1, alignment=1]((col, grp))[0]
                var b0 = w_packed.load[width=1, alignment=1]((col, byte_idx))[0]
                var b1 = w_packed.load[width=1, alignment=1](
                    (col, byte_idx + 1)
                )[0]
                var w0 = Float32(Int(b0 & UInt8(0x0F)) - 8)
                var w1 = Float32(Int(b0 >> UInt8(4)) - 8)
                var w2 = Float32(Int(b1 & UInt8(0x0F)) - 8)
                var w3 = Float32(Int(b1 >> UInt8(4)) - 8)
                var w_vec = SIMD[DType.float32, 4](w0, w1, w2, w3) * sc
                acc += (a_vec * w_vec).reduce_add()
        out.store[width=1, alignment=1]((row, col), acc)


def max_quant_matmul_int8_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    act_ptr: Pointer[Float32, MutAnyOrigin],
    w_i8_ptr: Pointer[Int8, MutAnyOrigin],
    scales_ptr: Pointer[Float32, MutAnyOrigin],
    m_arg: Int64,
    n_arg: Int64,
    k_arg: Int64,
):
    comptime group_size = 64
    comptime simd_width = 4
    comptime block_size = 256

    var m = Int(m_arg)
    var n = Int(n_arg)
    var k = Int(k_arg)
    # @requires(m > 0 and m <= 4096 and n > 0 and n <= 4096 and n % block_size == 0 and k > 0 and k <= 4096 and k % group_size == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](act_ptr)
    # @requires_aligned[16](scales_ptr)
    # @requires_disjoint(out_ptr, act_ptr)
    # @requires_disjoint(out_ptr, scales_ptr)

    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, row, bdim, gdim)
    # @requires(bdim == block_size and gdim == m)

    var num_groups = k // group_size
    var col_tiles = n // bdim
    # @prove(num_groups >= 1 and col_tiles >= 1)

    var act = TileTensor(act_ptr, row_major(Coord(m, k)))
    var out = TileTensor(out_ptr, row_major(Coord(m, n)))
    var w_i8 = TileTensor(w_i8_ptr, row_major(Coord(n, k)))
    var scales = TileTensor(scales_ptr, row_major(Coord(n, num_groups)))

    for ct in range(col_tiles):
        var col_base = ct * bdim
        # @prove(col_base >= 0 and col_base + bdim <= n)
        var col = col_base + tid
        var acc = Float32(0.0)
        for kk in range(0, k, simd_width):
            var grp = kk // group_size
            # @prove(grp >= 0 and grp < num_groups)
            if kk < k:
                var a_vec = act.load[width=simd_width, alignment=1]((row, kk))
                var w_vec = w_i8.load[width=simd_width, alignment=1](
                    (col, kk)
                ).cast[DType.float32]()
                var sc = scales.load[width=1, alignment=1]((col, grp))[0]
                acc += (a_vec * (w_vec * sc)).reduce_add()
        out.store[width=1, alignment=1]((row, col), acc)


def _decode_e4m3fn_u8(
    raw: SIMD[DType.uint8, 4],
) -> SIMD[DType.float32, 4]:
    """Branchless IEEE FP8 E4M3FN (`1s 4e 3m`, bias 7) decode to Float32."""
    var bits = raw.cast[DType.uint32]()
    var sign = (bits >> UInt32(7)) & UInt32(1)
    var exp_bits = (bits >> UInt32(3)) & UInt32(0x0F)
    var mant = bits & UInt32(0x07)
    var norm_bits = (sign << UInt32(31)) | ((exp_bits + UInt32(120)) << UInt32(23)) | (
        mant << UInt32(20)
    )
    var norm_val = bitcast[DType.float32, 4](norm_bits)
    # Subnormal E4M3FN: (-1)^sign * mant * 2^-9 (0.001953125 is exact in binary float32).
    var sub_mag = mant.cast[DType.float32]() * Float32(0.001953125)
    var sub_val = sign.eq(UInt32(1)).select(-sub_mag, sub_mag)
    return exp_bits.eq(UInt32(0)).select(sub_val, norm_val)


def max_quant_matmul_fp8_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    act_ptr: Pointer[Float32, MutAnyOrigin],
    w_fp8_u8_ptr: Pointer[UInt8, MutAnyOrigin],
    scales_ptr: Pointer[Float32, MutAnyOrigin],
    m_arg: Int64,
    n_arg: Int64,
    k_arg: Int64,
):
    comptime group_size = 64
    comptime simd_width = 4
    comptime block_size = 256

    var m = Int(m_arg)
    var n = Int(n_arg)
    var k = Int(k_arg)
    # @requires(m > 0 and m <= 4096 and n > 0 and n <= 4096 and n % block_size == 0 and k > 0 and k <= 4096 and k % group_size == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](act_ptr)
    # @requires_aligned[16](scales_ptr)
    # @requires_disjoint(out_ptr, act_ptr)
    # @requires_disjoint(out_ptr, scales_ptr)

    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, row, bdim, gdim)
    # @requires(bdim == block_size and gdim == m)

    var num_groups = k // group_size
    var col_tiles = n // bdim
    # @prove(num_groups >= 1 and col_tiles >= 1)

    var act = TileTensor(act_ptr, row_major(Coord(m, k)))
    var out = TileTensor(out_ptr, row_major(Coord(m, n)))
    var w_fp8 = TileTensor(w_fp8_u8_ptr, row_major(Coord(n, k)))
    var scales = TileTensor(scales_ptr, row_major(Coord(n, num_groups)))

    for ct in range(col_tiles):
        var col_base = ct * bdim
        # @prove(col_base >= 0 and col_base + bdim <= n)
        var col = col_base + tid
        var acc = Float32(0.0)
        for kk in range(0, k, simd_width):
            var grp = kk // group_size
            # @prove(grp >= 0 and grp < num_groups)
            if kk < k:
                var a_vec = act.load[width=simd_width, alignment=1]((row, kk))
                var w_raw = w_fp8.load[width=simd_width, alignment=1]((col, kk))
                var w_vec = _decode_e4m3fn_u8(w_raw)
                var sc = scales.load[width=1, alignment=1]((col, grp))[0]
                acc += (a_vec * (w_vec * sc)).reduce_add()
        out.store[width=1, alignment=1]((row, col), acc)


def main() raises:
    with DeviceContext() as ctx:
        var m: Int64 = 64
        var n: Int64 = 512
        var k: Int64 = 512
        var ng: Int64 = k // 64
        var d_act = ctx.enqueue_create_buffer[DType.float32](Int(m * k))
        var d_out = ctx.enqueue_create_buffer[DType.float32](Int(m * n))
        var d_w4 = ctx.enqueue_create_buffer[DType.uint8](Int(n * (k // 2)))
        var d_w8 = ctx.enqueue_create_buffer[DType.int8](Int(n * k))
        var d_wf8 = ctx.enqueue_create_buffer[DType.uint8](Int(n * k))
        var d_sc = ctx.enqueue_create_buffer[DType.float32](Int(n * ng))
        ctx.enqueue_function[max_quant_matmul_int4_gpu](
            d_out.unsafe_ptr(),
            d_act.unsafe_ptr(),
            d_w4.unsafe_ptr(),
            d_sc.unsafe_ptr(),
            m,
            n,
            k,
            grid_dim=Int(m),
            block_dim=256,
        )
        ctx.enqueue_function[max_quant_matmul_int8_gpu](
            d_out.unsafe_ptr(),
            d_act.unsafe_ptr(),
            d_w8.unsafe_ptr(),
            d_sc.unsafe_ptr(),
            m,
            n,
            k,
            grid_dim=Int(m),
            block_dim=256,
        )
        ctx.enqueue_function[max_quant_matmul_fp8_gpu](
            d_out.unsafe_ptr(),
            d_act.unsafe_ptr(),
            d_wf8.unsafe_ptr(),
            d_sc.unsafe_ptr(),
            m,
            n,
            k,
            grid_dim=Int(m),
            block_dim=256,
        )
        ctx.synchronize()
