"""Verbatim production MAX Family 5 harness: Production RoPE & Fused QK-Norm-RoPE.

Instantiates verbatim MAX 26.8.0 GPU kernels directly from installed `.mojoc`
packages:
- `nn.rope.rope_ragged`
- `nn.head_rms_norm_rope.qk_norm_rope_store`
"""

from layout import Coord, Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.head_rms_norm_rope import QkArgs, qk_norm_rope_store
from nn.rope import rope_ragged


def _run_rope_ragged(ctx: DeviceContext) raises:
    var total_tokens = 128
    comptime NUM_HEADS = 32
    comptime HEAD_DIM = 128
    var batch = 4
    var max_seq = 512

    var d_x = ctx.enqueue_create_buffer[DType.bfloat16](
        total_tokens * NUM_HEADS * HEAD_DIM
    )
    var d_out = ctx.enqueue_create_buffer[DType.bfloat16](
        total_tokens * NUM_HEADS * HEAD_DIM
    )
    var d_offsets = ctx.enqueue_create_buffer[DType.uint32](batch + 1)
    var d_start_pos = ctx.enqueue_create_buffer[DType.uint32](batch)
    var d_freqs = ctx.enqueue_create_buffer[DType.float32](max_seq * HEAD_DIM)

    var x_t = TileTensor(
        d_x, row_major(total_tokens, Idx[NUM_HEADS], Idx[HEAD_DIM])
    )
    var out_t = TileTensor(
        d_out, row_major(total_tokens, Idx[NUM_HEADS], Idx[HEAD_DIM])
    )
    var offsets_t = TileTensor(d_offsets, row_major(batch + 1))
    var start_pos_t = TileTensor(d_start_pos, row_major(batch))
    var freqs_t = TileTensor(d_freqs, row_major(max_seq, Idx[HEAD_DIM]))

    @always_inline
    def output_fn[
        width: SIMDLength, alignment: Int
    ](idx: Coord, val: SIMD[DType.bfloat16, width]) {var out_t}:
        out_t.store[alignment=alignment](idx, val)

    rope_ragged[DType.bfloat16, DType.float32, interleaved=True](
        x_t, offsets_t, start_pos_t, freqs_t, ctx, output_fn
    )


def _run_qk_norm_rope_store(ctx: DeviceContext) raises:
    var tokens = 128
    var batch = 4
    var n_q = 32
    var n_kv = 8
    var head_dim = 64
    var page_size = 128
    var qkv_stride = (n_q + 2 * n_kv) * head_dim
    var lut_cols = 4
    var page_rows = page_size

    var d_qkv = ctx.enqueue_create_buffer[DType.bfloat16](tokens * qkv_stride)
    var d_q_out = ctx.enqueue_create_buffer[DType.bfloat16](
        tokens * n_q * head_dim
    )
    var d_freqs = ctx.enqueue_create_buffer[DType.float32](512 * head_dim)
    var d_offsets = ctx.enqueue_create_buffer[DType.uint32](batch + 1)
    var d_cache_lens = ctx.enqueue_create_buffer[DType.uint32](batch)
    var d_lut = ctx.enqueue_create_buffer[DType.uint32](batch * lut_cols)
    var d_k_rows = ctx.enqueue_create_buffer[DType.bfloat16](
        batch * lut_cols * page_rows * n_kv * head_dim
    )
    var d_v_rows = ctx.enqueue_create_buffer[DType.bfloat16](
        batch * lut_cols * page_rows * n_kv * head_dim
    )

    var args = QkArgs[DType.bfloat16, DType.float32](
        qkv=d_qkv.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
        q_out=d_q_out.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        freqs=d_freqs.unsafe_ptr()
        .as_imm()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
        offsets=d_offsets.unsafe_ptr()
        .as_imm()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
        cache_lengths=d_cache_lens.unsafe_ptr()
        .as_imm()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
        lut=d_lut.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
        k_rows=d_k_rows.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        v_rows=d_v_rows.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        qkv_stride=Int64(qkv_stride),
        tokens=Int64(tokens),
        batch=Int64(batch),
        lut_cols=Int64(lut_cols),
        page_rows=Int64(page_rows),
        eps=Float32(1e-5),
        q_scale=Float32(1.0),
    )
    qk_norm_rope_store[n_q=32, n_kv=8, page_size=128](args, ctx)


def main() raises:
    with DeviceContext() as ctx:
        _run_rope_ragged(ctx)
        _run_qk_norm_rope_store(ctx)
        ctx.synchronize()
