"""Verified NVIDIA GPU neural-network kernel benchmark suite (6 Transformer kernels).

Compiles the exact same Mojo GPU source under `MOVER_MODE=off` vs.
`mover build --target-accelerator <sm>` (`MOVER_MODE=assume`) across 6 real
dynamic-shape neural-network kernels with zero `[WARN: DIVERGENT_ASSUME]` warnings:
  1. `gpu_rmsnorm_kernel` - barrier-free warp-per-row RMSNorm (`[4096, 2048]`)
  2. `gpu_softmax_kernel` - barrier-free warp-per-row 3-pass Softmax (`[4096, 2048]`)
  3. `gpu_rope_kernel`    - RoPE with runtime pow2 `head_dim` + zero-axiom half split (`[8192, 128]`)
  4. `gpu_matmul_kernel`  - warp-cooperative dot-product GEMM `A @ B^T` (`[512, 512, 1024]`)
  5. `gpu_swiglu_kernel`  - fused `[4096, 2*2048]` SwiGLU with zero-axiom `prove_disjoint_slices`
  6. `gpu_mha_qk_kernel`  - 3D Multi-Head Attention `Q @ K^T` (`[16, 512, 128]`)
"""

from std.math import exp, sqrt
from std.memory import Pointer
from std.time import perf_counter_ns
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp

from mover import (
    gpu_launch_bounds,
    prove,
    prove_aligned,
    prove_disjoint_slices,
    requires,
    requires_aligned,
    requires_disjoint,
)


# ---------------------------------------------------------------------------
# Kernel 1: Barrier-free Warp-per-Row RMSNorm
# ---------------------------------------------------------------------------
def gpu_rmsnorm_kernel(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    x_ptr: Pointer[Float32, MutAnyOrigin],
    w_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    hidden_arg: Int64,
    eps: Float32,
):
    var rows = Int(rows_arg)
    var hidden = Int(hidden_arg)
    requires(
        rows >= 0
        and rows <= 65536
        and hidden > 0
        and hidden <= 65536
        and hidden % 4 == 0
    )
    requires_aligned[16](dst_ptr)
    requires_aligned[16](x_ptr)
    requires_aligned[16](w_ptr)
    requires_disjoint(dst_ptr, x_ptr)
    requires_disjoint(dst_ptr, w_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var r = bid
    if r < rows:
        var row_off = r * hidden
        var x_row = x_ptr.unsafe_offset(row_off)
        var d_row = dst_ptr.unsafe_offset(row_off)
        prove_aligned[16](x_row)
        prove_aligned[16](d_row)

        var step = bdim * 4
        var acc = SIMD[DType.float32, 4](0.0)
        var c = tid * 4
        while c < hidden:
            var v = x_row.unsafe_load[width=4](c)
            acc += v * v
            c += step

        var lane_sq = acc.reduce_add()
        var total_sq = warp.sum(lane_sq)
        var scale = Float32(1.0) / sqrt(total_sq / Float32(hidden) + eps)

        c = tid * 4
        while c < hidden:
            var v = x_row.unsafe_load[width=4](c)
            var w = w_ptr.unsafe_load[width=4](c)
            d_row.unsafe_store(c, v * scale * w)
            c += step


# ---------------------------------------------------------------------------
# Kernel 2: Barrier-free Warp-per-Row Numerically Stable Softmax (3-pass)
# ---------------------------------------------------------------------------
def gpu_softmax_kernel(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    x_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
):
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    requires(
        rows >= 0
        and rows <= 65536
        and cols > 0
        and cols <= 65536
        and cols % 4 == 0
    )
    requires_aligned[16](dst_ptr)
    requires_aligned[16](x_ptr)
    requires_disjoint(dst_ptr, x_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var r = bid
    if r < rows:
        var row_off = r * cols
        var x_row = x_ptr.unsafe_offset(row_off)
        var d_row = dst_ptr.unsafe_offset(row_off)
        prove_aligned[16](x_row)
        prove_aligned[16](d_row)

        var step = bdim * 4
        var local_max = SIMD[DType.float32, 4](-1e30)
        var c = tid * 4
        while c < cols:
            var v = x_row.unsafe_load[width=4](c)
            local_max = max(local_max, v)
            c += step
        var row_max = warp.max(local_max.reduce_max())

        var local_sum = SIMD[DType.float32, 4](0.0)
        c = tid * 4
        while c < cols:
            var v = x_row.unsafe_load[width=4](c)
            var e = exp(v - row_max)
            d_row.unsafe_store(c, e)
            local_sum += e
            c += step
        var inv_sum = Float32(1.0) / warp.sum(local_sum.reduce_add())

        c = tid * 4
        while c < cols:
            var e = d_row.unsafe_load[width=4](c)
            d_row.unsafe_store(c, e * inv_sum)
            c += step


# ---------------------------------------------------------------------------
# Kernel 3: Rotary Position Embeddings (RoPE) with runtime pow2 head_dim
#           and zero-axiom half-row sub-slice disjointness + 128-bit v4 loads
# ---------------------------------------------------------------------------
def gpu_rope_kernel(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    x_ptr: Pointer[Float32, MutAnyOrigin],
    cos_ptr: Pointer[Float32, MutAnyOrigin],
    sin_ptr: Pointer[Float32, MutAnyOrigin],
    n_tokens_arg: Int64,
    head_dim_arg: Int64,
):
    var n_tokens = Int(n_tokens_arg)
    var head_dim = Int(head_dim_arg)
    requires(
        n_tokens >= 0
        and n_tokens <= 65536
        and head_dim >= 8
        and head_dim <= 4096
        and head_dim % 8 == 0
        and (head_dim & (head_dim - 1)) == 0
    )
    requires_aligned[16](dst_ptr)
    requires_aligned[16](x_ptr)
    requires_aligned[16](cos_ptr)
    requires_aligned[16](sin_ptr)
    requires_disjoint(dst_ptr, x_ptr)
    requires_disjoint(dst_ptr, cos_ptr)
    requires_disjoint(dst_ptr, sin_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var t = bid
    if t < n_tokens:
        var half = head_dim // 2
        var base = t * head_dim
        var x_lo = x_ptr.unsafe_offset(base)
        var x_hi = x_ptr.unsafe_offset(base + half)
        var d_lo = dst_ptr.unsafe_offset(base)
        var d_hi = dst_ptr.unsafe_offset(base + half)
        # Zero-axiom proof that lower & upper halves of the token row don't overlap!
        prove_disjoint_slices(
            Span[Float32, MutAnyOrigin](unsafe_ptr=x_lo, length=half),
            Span[Float32, MutAnyOrigin](unsafe_ptr=x_hi, length=half),
        )
        prove_aligned[16](x_lo)
        prove_aligned[16](x_hi)
        prove_aligned[16](d_lo)
        prove_aligned[16](d_hi)

        var step = bdim * 4
        var d = tid * 4
        while d < half:
            var x0 = x_lo.unsafe_load[width=4](d)
            var x1 = x_hi.unsafe_load[width=4](d)
            var cs = cos_ptr.unsafe_load[width=4](d)
            var sn = sin_ptr.unsafe_load[width=4](d)
            d_lo.unsafe_store(d, x0 * cs - x1 * sn)
            d_hi.unsafe_store(d, x0 * sn + x1 * cs)
            d += step


# ---------------------------------------------------------------------------
# Kernel 4: Warp-Cooperative Vectorized GEMM (C[r, c] = dot(A[r, :], B_T[c, :]))
#           Each warp computes one output element (r = bid_y, c = bid_x)
#           with warp-uniform `prove_aligned[16]` on both A and B_T rows!
# ---------------------------------------------------------------------------
def gpu_matmul_kernel(
    c_ptr: Pointer[Float32, MutAnyOrigin],
    a_ptr: Pointer[Float32, MutAnyOrigin],
    bt_ptr: Pointer[Float32, MutAnyOrigin],
    m_arg: Int64,
    n_arg: Int64,
    k_arg: Int64,
):
    var m = Int(m_arg)
    var n = Int(n_arg)
    var k = Int(k_arg)
    requires(
        m >= 0
        and n >= 0
        and k > 0
        and m <= 16384
        and n <= 16384
        and k <= 16384
        and k % 4 == 0
    )
    requires_aligned[16](a_ptr)
    requires_aligned[16](bt_ptr)
    requires_disjoint(c_ptr, a_ptr)
    requires_disjoint(c_ptr, bt_ptr)
    var tid = Int(thread_idx.x)
    var bx = Int(block_idx.x)
    var by = Int(block_idx.y)
    var bdim = Int(block_dim.x)
    var gdx = Int(grid_dim.x)
    var gdy = Int(grid_dim.y)
    gpu_launch_bounds(tid, bx, bdim, gdx)
    gpu_launch_bounds(tid, by, bdim, gdy)

    var r = by
    var col = bx
    if r < m and col < n:
        var a_row = a_ptr.unsafe_offset(r * k)
        var b_row = bt_ptr.unsafe_offset(col * k)
        prove_aligned[16](a_row)
        prove_aligned[16](b_row)

        var step = bdim * 4
        var acc = SIMD[DType.float32, 4](0.0)
        var kk = tid * 4
        while kk < k:
            var va = a_row.unsafe_load[width=4](kk)
            var vb = b_row.unsafe_load[width=4](kk)
            acc += va * vb
            kk += step

        var dot = warp.sum(acc.reduce_add())
        if tid == 0:
            c_ptr.unsafe_store(r * n + col, dot)


# ---------------------------------------------------------------------------
# Kernel 5: Fused SwiGLU on Strided `[rows, 2 * d]` Buffer
#           Zero-axiom `prove_disjoint_slices(gate, up)` + 128-bit v4 loads!
# ---------------------------------------------------------------------------
def gpu_swiglu_kernel(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    fused_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    d_arg: Int64,
    stride_arg: Int64,
):
    var rows = Int(rows_arg)
    var d = Int(d_arg)
    var stride = Int(stride_arg)
    requires(
        rows >= 0
        and rows <= 65536
        and d >= 0
        and d <= 32768
        and d % 4 == 0
        and stride >= 2 * d
        and stride <= 65536
        and stride % 4 == 0
    )
    requires_aligned[16](dst_ptr)
    requires_aligned[16](fused_ptr)
    requires_disjoint(dst_ptr, fused_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var r = bid
    if r < rows:
        var f_row = r * stride
        var gate_ptr = fused_ptr.unsafe_offset(f_row)
        var up_ptr = fused_ptr.unsafe_offset(f_row + d)
        var d_row = dst_ptr.unsafe_offset(r * d)
        # Zero-axiom proof that gate and up halves inside ONE buffer are disjoint!
        prove_disjoint_slices(
            Span[Float32, MutAnyOrigin](unsafe_ptr=gate_ptr, length=d),
            Span[Float32, MutAnyOrigin](unsafe_ptr=up_ptr, length=d),
        )
        prove_aligned[16](gate_ptr)
        prove_aligned[16](up_ptr)
        prove_aligned[16](d_row)

        var step = bdim * 4
        var c = tid * 4
        while c < d:
            var g = gate_ptr.unsafe_load[width=4](c)
            var u = up_ptr.unsafe_load[width=4](c)
            var silu_g = g / (Float32(1.0) + exp(-g))
            d_row.unsafe_store(c, silu_g * u)
            c += step


# ---------------------------------------------------------------------------
# Kernel 6: Multi-Head Attention Q @ K^T Scores (`[n_heads, seq_len, head_dim]`)
#           Grid `(seq_len, n_heads)` -> each warp computes one `(h, qi)` row
#           of scores against all `ki in range(seq_len)` with 128-bit v4 loads!
# ---------------------------------------------------------------------------
def gpu_mha_qk_kernel(
    scores_ptr: Pointer[Float32, MutAnyOrigin],
    q_ptr: Pointer[Float32, MutAnyOrigin],
    k_ptr: Pointer[Float32, MutAnyOrigin],
    n_heads_arg: Int64,
    seq_len_arg: Int64,
    head_dim_arg: Int64,
    scale: Float32,
):
    var n_heads = Int(n_heads_arg)
    var seq_len = Int(seq_len_arg)
    var head_dim = Int(head_dim_arg)
    requires(
        n_heads >= 0
        and n_heads <= 128
        and seq_len >= 0
        and seq_len <= 4096
        and head_dim > 0
        and head_dim <= 256
        and head_dim % 4 == 0
    )
    requires_aligned[16](q_ptr)
    requires_aligned[16](k_ptr)
    requires_disjoint(scores_ptr, q_ptr)
    requires_disjoint(scores_ptr, k_ptr)
    var tid = Int(thread_idx.x)
    var qi = Int(block_idx.x)
    var h = Int(block_idx.y)
    var bdim = Int(block_dim.x)
    var gdx = Int(grid_dim.x)
    var gdy = Int(grid_dim.y)
    gpu_launch_bounds(tid, qi, bdim, gdx)
    gpu_launch_bounds(tid, h, bdim, gdy)

    if h < n_heads and qi < seq_len:
        var head_qk_base = h * seq_len * head_dim
        var q_row = q_ptr.unsafe_offset(head_qk_base + qi * head_dim)
        var s_row = scores_ptr.unsafe_offset(h * seq_len * seq_len + qi * seq_len)
        prove_aligned[16](q_row)

        var step = bdim * 4
        for ki in range(seq_len):
            var k_row = k_ptr.unsafe_offset(head_qk_base + ki * head_dim)
            prove_aligned[16](k_row)
            var acc = SIMD[DType.float32, 4](0.0)
            var d = tid * 4
            while d < head_dim:
                var vq = q_row.unsafe_load[width=4](d)
                var vk = k_row.unsafe_load[width=4](d)
                acc += vq * vk
                d += step
            var dot = warp.sum(acc.reduce_add())
            if tid == 0:
                s_row.unsafe_store(ki, dot * scale)


def median_ns(mut samples: List[Int]) -> Int:
    for i in range(1, len(samples)):
        var key = samples[i]
        var j = i - 1
        while j >= 0 and samples[j] > key:
            samples[j + 1] = samples[j]
            j -= 1
        samples[j + 1] = key
    return samples[len(samples) // 2]


def main() raises:
    comptime WARP = 32
    comptime BLOCK = 256
    comptime TRIALS = 9
    comptime REPS = 25

    with DeviceContext() as ctx:
        # 1. RMSNorm: [4096, 2048]
        var rows: Int64 = 4096
        var hidden: Int64 = 2048
        var n_elem = Int(rows * hidden)
        var d_x = ctx.enqueue_create_buffer[DType.float32](n_elem)
        var d_y = ctx.enqueue_create_buffer[DType.float32](n_elem)
        var d_w = ctx.enqueue_create_buffer[DType.float32](Int(hidden))
        var h_x = ctx.enqueue_create_host_buffer[DType.float32](n_elem)
        var h_y = ctx.enqueue_create_host_buffer[DType.float32](n_elem)
        var h_w = ctx.enqueue_create_host_buffer[DType.float32](Int(hidden))
        ctx.synchronize()
        for i in range(n_elem):
            h_x[i] = Float32((i % 23) - 11) * 0.1
        for i in range(Int(hidden)):
            h_w[i] = Float32(0.8) + Float32(i % 7) * 0.05
        ctx.enqueue_copy(d_x, h_x)
        ctx.enqueue_copy(d_w, h_w)
        ctx.synchronize()

        ctx.enqueue_function[gpu_rmsnorm_kernel](
            d_y.unsafe_ptr(), d_x.unsafe_ptr(), d_w.unsafe_ptr(), rows, hidden, Float32(1e-5),
            grid_dim=Int(rows), block_dim=WARP,
        )
        ctx.synchronize()
        var s_rms = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_rmsnorm_kernel](
                    d_y.unsafe_ptr(), d_x.unsafe_ptr(), d_w.unsafe_ptr(), rows, hidden, Float32(1e-5),
                    grid_dim=Int(rows), block_dim=WARP,
                )
            ctx.synchronize()
            s_rms.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_y, d_y)
        ctx.synchronize()
        print("TIME_US gpu_rmsnorm=", Float64(median_ns(s_rms)) / (1e3 * REPS), "chk=", h_y[17])

        # 2. Softmax: [4096, 2048]
        ctx.enqueue_function[gpu_softmax_kernel](
            d_y.unsafe_ptr(), d_x.unsafe_ptr(), rows, hidden,
            grid_dim=Int(rows), block_dim=WARP,
        )
        ctx.synchronize()
        var s_sm = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_softmax_kernel](
                    d_y.unsafe_ptr(), d_x.unsafe_ptr(), rows, hidden,
                    grid_dim=Int(rows), block_dim=WARP,
                )
            ctx.synchronize()
            s_sm.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_y, d_y)
        ctx.synchronize()
        print("TIME_US gpu_softmax=", Float64(median_ns(s_sm)) / (1e3 * REPS), "chk=", h_y[17])

        # 3. RoPE: [32768, 128]
        var n_tok: Int64 = 32768
        var hdim: Int64 = 128
        var rope_n = Int(n_tok * hdim)
        var d_rx = ctx.enqueue_create_buffer[DType.float32](rope_n)
        var d_ry = ctx.enqueue_create_buffer[DType.float32](rope_n)
        var d_cos = ctx.enqueue_create_buffer[DType.float32](Int(hdim // 2))
        var d_sin = ctx.enqueue_create_buffer[DType.float32](Int(hdim // 2))
        var h_rx = ctx.enqueue_create_host_buffer[DType.float32](rope_n)
        var h_ry = ctx.enqueue_create_host_buffer[DType.float32](rope_n)
        var h_cos = ctx.enqueue_create_host_buffer[DType.float32](Int(hdim // 2))
        var h_sin = ctx.enqueue_create_host_buffer[DType.float32](Int(hdim // 2))
        ctx.synchronize()
        for i in range(rope_n):
            h_rx[i] = Float32((i % 19) - 9) * 0.1
        for i in range(Int(hdim // 2)):
            h_cos[i] = Float32(0.866)
            h_sin[i] = Float32(0.5)
        ctx.enqueue_copy(d_rx, h_rx)
        ctx.enqueue_copy(d_cos, h_cos)
        ctx.enqueue_copy(d_sin, h_sin)
        ctx.synchronize()

        ctx.enqueue_function[gpu_rope_kernel](
            d_ry.unsafe_ptr(), d_rx.unsafe_ptr(), d_cos.unsafe_ptr(), d_sin.unsafe_ptr(), n_tok, hdim,
            grid_dim=Int(n_tok), block_dim=WARP,
        )
        ctx.synchronize()
        var s_rope = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_rope_kernel](
                    d_ry.unsafe_ptr(), d_rx.unsafe_ptr(), d_cos.unsafe_ptr(), d_sin.unsafe_ptr(), n_tok, hdim,
                    grid_dim=Int(n_tok), block_dim=WARP,
                )
            ctx.synchronize()
            s_rope.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_ry, d_ry)
        ctx.synchronize()
        print("TIME_US gpu_rope=", Float64(median_ns(s_rope)) / (1e3 * REPS), "chk=", h_ry[17])

        # 4. MatMul: [512, 512, 1024]
        var mm: Int64 = 512
        var nn: Int64 = 512
        var kk: Int64 = 1024
        var d_a = ctx.enqueue_create_buffer[DType.float32](Int(mm * kk))
        var d_bt = ctx.enqueue_create_buffer[DType.float32](Int(nn * kk))
        var d_c = ctx.enqueue_create_buffer[DType.float32](Int(mm * nn))
        var h_a = ctx.enqueue_create_host_buffer[DType.float32](Int(mm * kk))
        var h_bt = ctx.enqueue_create_host_buffer[DType.float32](Int(nn * kk))
        var h_c = ctx.enqueue_create_host_buffer[DType.float32](Int(mm * nn))
        ctx.synchronize()
        for i in range(Int(mm * kk)):
            h_a[i] = Float32(i % 13) * 0.05
            h_bt[i] = Float32(i % 11) * 0.05
        ctx.enqueue_copy(d_a, h_a)
        ctx.enqueue_copy(d_bt, h_bt)
        ctx.synchronize()

        ctx.enqueue_function[gpu_matmul_kernel](
            d_c.unsafe_ptr(), d_a.unsafe_ptr(), d_bt.unsafe_ptr(), mm, nn, kk,
            grid_dim=(Int(nn), Int(mm)), block_dim=WARP,
        )
        ctx.synchronize()
        var s_mm = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(10):
                ctx.enqueue_function[gpu_matmul_kernel](
                    d_c.unsafe_ptr(), d_a.unsafe_ptr(), d_bt.unsafe_ptr(), mm, nn, kk,
                    grid_dim=(Int(nn), Int(mm)), block_dim=WARP,
                )
            ctx.synchronize()
            s_mm.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_c, d_c)
        ctx.synchronize()
        print("TIME_US gpu_matmul=", Float64(median_ns(s_mm)) / (1e3 * 10), "chk=", h_c[17])

        # 5. SwiGLU: [4096, 2 * 2048]
        var sw_rows: Int64 = 4096
        var sw_d: Int64 = 2048
        var sw_stride: Int64 = 4096
        var d_fused = ctx.enqueue_create_buffer[DType.float32](Int(sw_rows * sw_stride))
        var d_sw_out = ctx.enqueue_create_buffer[DType.float32](Int(sw_rows * sw_d))
        var h_fused = ctx.enqueue_create_host_buffer[DType.float32](Int(sw_rows * sw_stride))
        var h_sw_out = ctx.enqueue_create_host_buffer[DType.float32](Int(sw_rows * sw_d))
        ctx.synchronize()
        for i in range(Int(sw_rows * sw_stride)):
            h_fused[i] = Float32((i % 19) - 9) * 0.1
        ctx.enqueue_copy(d_fused, h_fused)
        ctx.synchronize()

        ctx.enqueue_function[gpu_swiglu_kernel](
            d_sw_out.unsafe_ptr(), d_fused.unsafe_ptr(), sw_rows, sw_d, sw_stride,
            grid_dim=Int(sw_rows), block_dim=BLOCK,
        )
        ctx.synchronize()
        var s_sw = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_swiglu_kernel](
                    d_sw_out.unsafe_ptr(), d_fused.unsafe_ptr(), sw_rows, sw_d, sw_stride,
                    grid_dim=Int(sw_rows), block_dim=BLOCK,
                )
            ctx.synchronize()
            s_sw.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_sw_out, d_sw_out)
        ctx.synchronize()
        print("TIME_US gpu_swiglu=", Float64(median_ns(s_sw)) / (1e3 * REPS), "chk=", h_sw_out[17])

        # 6. MHA QK^T: [16, 512, 128]
        var nh: Int64 = 16
        var sl: Int64 = 512
        var hd: Int64 = 128
        var d_q = ctx.enqueue_create_buffer[DType.float32](Int(nh * sl * hd))
        var d_k = ctx.enqueue_create_buffer[DType.float32](Int(nh * sl * hd))
        var d_sc = ctx.enqueue_create_buffer[DType.float32](Int(nh * sl * sl))
        var h_q = ctx.enqueue_create_host_buffer[DType.float32](Int(nh * sl * hd))
        var h_k = ctx.enqueue_create_host_buffer[DType.float32](Int(nh * sl * hd))
        var h_sc = ctx.enqueue_create_host_buffer[DType.float32](Int(nh * sl * sl))
        ctx.synchronize()
        for i in range(Int(nh * sl * hd)):
            h_q[i] = Float32(i % 13) * 0.05
            h_k[i] = Float32(i % 11) * 0.05
        ctx.enqueue_copy(d_q, h_q)
        ctx.enqueue_copy(d_k, h_k)
        ctx.synchronize()

        ctx.enqueue_function[gpu_mha_qk_kernel](
            d_sc.unsafe_ptr(), d_q.unsafe_ptr(), d_k.unsafe_ptr(), nh, sl, hd, Float32(0.08838835),
            grid_dim=(Int(sl), Int(nh)), block_dim=WARP,
        )
        ctx.synchronize()
        var s_qk = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(10):
                ctx.enqueue_function[gpu_mha_qk_kernel](
                    d_sc.unsafe_ptr(), d_q.unsafe_ptr(), d_k.unsafe_ptr(), nh, sl, hd, Float32(0.08838835),
                    grid_dim=(Int(sl), Int(nh)), block_dim=WARP,
                )
            ctx.synchronize()
            s_qk.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_sc, d_sc)
        ctx.synchronize()
        print("TIME_US gpu_mha_qk=", Float64(median_ns(s_qk)) / (1e3 * 10), "chk=", h_sc[17])
