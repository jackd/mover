"""Verified TileView2D SwiGLU (zero-axiom split) & 4-loop Multi-Head Attention QK^T.

Exercises two real-world MAX / transformer patterns:
  1. `TileView2D`: dynamic strided 2D tensor struct (mirroring MAX's `TileTensor`
     dynamic dims/strides) verified across `extractvalue` / `insertvalue`.
  2. `swiglu_fused_kernel`: fused `[rows, 2 * d]` gate/up projection with zero-axiom
     sub-slice disjointness (`prove_disjoint_slices`) per row.
  3. `mha_qk_scores_kernel`: 4-level nested loop (`for h: for q: for k: for d:`)
     computing `S[h, q, k] = dot(Q[h, q, :], K[h, k, :]) * scale` over 3D tensors.
"""

from std.math import exp
from std.time import perf_counter_ns

from mover import (
    axiom_disjoint,
    prove,
    prove_disjoint_slices,
    requires,
    requires_disjoint,
)


@fieldwise_init
struct TileView2D[origin: MutOrigin](Copyable, Movable):
    """Minimal TileTensor-style dynamic 2D strided view."""

    var data: Span[Float32, Self.origin]
    var rows: Int
    var cols: Int
    var stride: Int

    @always_inline
    def row_slice(
        self, r: Int, col_start: Int, length: Int
    ) -> Span[Float32, MutAnyOrigin]:
        return Span[Float32, MutAnyOrigin](
            unsafe_ptr=self.data.unsafe_ptr().unsafe_offset(
                r * self.stride + col_start
            ),
            length=length,
        )


@no_inline
def swiglu_fused_kernel[
    origin: MutOrigin
](
    dst: Span[Float32, MutAnyOrigin],
    fused: TileView2D[origin],
    d: Int,
):
    requires(
        fused.rows >= 0
        and d >= 0
        and fused.cols == 2 * d
        and fused.cols <= fused.stride
        and fused.rows <= 65536
        and fused.stride <= 65536
        and d <= 32768
        and fused.rows * fused.stride <= len(fused.data)
        and fused.rows * d <= len(dst)
        and len(fused.data) <= 1_000_000_000_000
        and len(dst) <= 1_000_000_000_000
    )
    requires_disjoint(dst, fused.data)

    for r in range(fused.rows):
        var gate = fused.row_slice(r, 0, d)
        var up = fused.row_slice(r, d, d)
        # Zero-axiom proof that gate and up sub-slices inside the SAME buffer don't overlap!
        prove_disjoint_slices(gate, up)
        var dst_row = r * d
        var f_row = r * fused.stride
        for c in range(d):
            var g_idx = f_row + c
            var u_idx = f_row + d + c
            var o_idx = dst_row + c
            prove(
                g_idx >= 0
                and g_idx < len(fused.data)
                and u_idx >= 0
                and u_idx < len(fused.data)
                and o_idx >= 0
                and o_idx < len(dst)
            )
            var g = fused.data[g_idx]
            var silu_g = g / (Float32(1.0) + exp(-g))
            dst[o_idx] = silu_g * fused.data[u_idx]


@no_inline
def mha_qk_scores_kernel(
    scores: Span[Float32, MutAnyOrigin],
    q_buf: Span[Float32, MutAnyOrigin],
    k_buf: Span[Float32, MutAnyOrigin],
    n_heads: Int,
    seq_len: Int,
    head_dim: Int,
    scale: Float32,
):
    requires(
        n_heads >= 0
        and seq_len >= 0
        and head_dim >= 0
        and n_heads <= 128
        and seq_len <= 4096
        and head_dim <= 256
        and n_heads * seq_len * seq_len <= len(scores)
        and n_heads * seq_len * head_dim <= len(q_buf)
        and n_heads * seq_len * head_dim <= len(k_buf)
        and len(scores) <= 1_000_000_000_000
        and len(q_buf) <= 1_000_000_000_000
        and len(k_buf) <= 1_000_000_000_000
    )
    requires_disjoint(scores, q_buf)
    requires_disjoint(scores, k_buf)

    for h in range(n_heads):
        var head_qk_base = h * seq_len * head_dim
        var head_s_base = h * seq_len * seq_len
        for qi in range(seq_len):
            var q_row = head_qk_base + qi * head_dim
            var s_row = head_s_base + qi * seq_len
            for ki in range(seq_len):
                var k_row = head_qk_base + ki * head_dim
                var acc: Float32 = 0.0
                for d in range(head_dim):
                    var q_idx = q_row + d
                    var k_idx = k_row + d
                    prove(
                        q_idx >= 0
                        and q_idx < len(q_buf)
                        and k_idx >= 0
                        and k_idx < len(k_buf)
                    )
                    acc += q_buf[q_idx] * k_buf[k_idx]
                var s_idx = s_row + ki
                prove(s_idx >= 0 and s_idx < len(scores))
                scores[s_idx] = acc * scale


@no_inline
def launch_swiglu[
    origin: MutOrigin
](
    dst: Span[Float32, MutAnyOrigin],
    fused: TileView2D[origin],
    d: Int,
):
    if (
        fused.rows < 0
        or d < 0
        or fused.cols != 2 * d
        or fused.cols > fused.stride
        or fused.rows > 65536
        or fused.stride > 65536
        or d > 32768
        or fused.rows * fused.stride > len(fused.data)
        or fused.rows * d > len(dst)
        or len(fused.data) > 1_000_000_000_000
        or len(dst) > 1_000_000_000_000
    ):
        return
    axiom_disjoint["graph runtime guarantees distinct dst/fused tensors"](
        dst, fused.data
    )
    swiglu_fused_kernel(dst, fused, d)


@no_inline
def launch_mha_qk(
    scores: Span[Float32, MutAnyOrigin],
    q_buf: Span[Float32, MutAnyOrigin],
    k_buf: Span[Float32, MutAnyOrigin],
    n_heads: Int,
    seq_len: Int,
    head_dim: Int,
    scale: Float32,
):
    if (
        n_heads < 0
        or seq_len < 0
        or head_dim < 0
        or n_heads > 128
        or seq_len > 4096
        or head_dim > 256
        or n_heads * seq_len * seq_len > len(scores)
        or n_heads * seq_len * head_dim > len(q_buf)
        or n_heads * seq_len * head_dim > len(k_buf)
        or len(scores) > 1_000_000_000_000
        or len(q_buf) > 1_000_000_000_000
        or len(k_buf) > 1_000_000_000_000
    ):
        return
    axiom_disjoint["graph runtime guarantees distinct scores/Q tensors"](
        scores, q_buf
    )
    axiom_disjoint["graph runtime guarantees distinct scores/K tensors"](
        scores, k_buf
    )
    mha_qk_scores_kernel(scores, q_buf, k_buf, n_heads, seq_len, head_dim, scale)


def median_ns(mut samples: List[Int]) -> Int:
    for i in range(1, len(samples)):
        var key = samples[i]
        var j = i - 1
        while j >= 0 and samples[j] > key:
            samples[j + 1] = samples[j]
            j -= 1
        samples[j + 1] = key
    return samples[len(samples) // 2]


def main():
    comptime TRIALS = 9
    var rows = 128
    var d = 256
    var fused_buf = List[Float32](capacity=rows * 2 * d)
    var dst_buf = List[Float32](capacity=rows * d)
    for i in range(rows * 2 * d):
        fused_buf.append(Float32((i % 19) - 9) * 0.1)
    for _ in range(rows * d):
        dst_buf.append(0.0)
    var fused_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=fused_buf.unsafe_ptr(), length=rows * 2 * d
    )
    var dst_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=dst_buf.unsafe_ptr(), length=rows * d
    )
    var fused_tile = TileView2D(fused_sp, rows, 2 * d, 2 * d)

    var s_sw = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(40):
            launch_swiglu(dst_sp, fused_tile, d)
        s_sw.append(perf_counter_ns() - t0)
    print("TIME_US swiglu=", Float64(median_ns(s_sw)) / 1e3, "chk=", dst_buf[17])

    var nh = 4
    var sl = 64
    var hd = 64
    var q_list = List[Float32](capacity=nh * sl * hd)
    var k_list = List[Float32](capacity=nh * sl * hd)
    var sc_list = List[Float32](capacity=nh * sl * sl)
    for i in range(nh * sl * hd):
        q_list.append(Float32(i % 13) * 0.05)
        k_list.append(Float32(i % 11) * 0.05)
    for _ in range(nh * sl * sl):
        sc_list.append(0.0)
    var q_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=q_list.unsafe_ptr(), length=nh * sl * hd
    )
    var k_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=k_list.unsafe_ptr(), length=nh * sl * hd
    )
    var sc_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=sc_list.unsafe_ptr(), length=nh * sl * sl
    )

    var s_qk = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(25):
            launch_mha_qk(sc_sp, q_sp, k_sp, nh, sl, hd, Float32(0.125))
        s_qk.append(perf_counter_ns() - t0)
    print("TIME_US mha_qk=", Float64(median_ns(s_qk)) / 1e3, "chk=", sc_list[17])
