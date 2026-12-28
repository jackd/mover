"""Verbatim production MAX Family 1 harness: Paged/Ragged KV-Cache & FlashAttention.

Instantiates verbatim MAX 26.8.0 GPU kernels directly from installed `.mojoc`
packages:
- `nn.attention.gpu.mha.flash_attention[ragged=True]` with `PagedKVCacheCollection`
- `nn.kv_cache_gather.kv_cache_gather_rows_ragged` with `PagedKVCacheCollection`
"""

from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Coord, Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.attention.gpu.mha import flash_attention
from nn.attention.mha_mask import CausalMask
from nn.kv_cache_gather import kv_cache_gather_rows_ragged


def _run_paged_flash_attention(ctx: DeviceContext) raises:
    comptime dtype = DType.bfloat16
    comptime num_q_heads = 32
    comptime num_kv_heads = 8
    comptime head_dim = 128
    comptime page_size = 128  # Required by sm_80 BN=128 tile_size constraint
    comptime kv_params = KVCacheStaticParams(
        num_heads=num_kv_heads, head_size=head_dim
    )

    var total_tokens = 128
    var batch_size = 4
    var num_blocks = 64
    var num_layers = 1

    var d_q = ctx.enqueue_create_buffer[dtype](
        total_tokens * num_q_heads * head_dim
    )
    var d_out = ctx.enqueue_create_buffer[dtype](
        total_tokens * num_q_heads * head_dim
    )
    var d_blocks = ctx.enqueue_create_buffer[dtype](
        num_blocks * 2 * num_layers * page_size * num_kv_heads * head_dim
    )
    var d_cache_lens = ctx.enqueue_create_buffer[DType.uint32](batch_size)
    var d_lut = ctx.enqueue_create_buffer[DType.uint32](batch_size * 16)
    var d_row_offsets = ctx.enqueue_create_buffer[DType.uint32](batch_size + 1)

    var q = TileTensor(
        d_q.unsafe_ptr(),
        row_major(Coord(total_tokens, Idx[num_q_heads], Idx[head_dim])),
    )
    var out = TileTensor(
        d_out.unsafe_ptr(),
        row_major(Coord(total_tokens, Idx[num_q_heads], Idx[head_dim])),
    )
    var blocks = TileTensor(
        d_blocks.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        row_major(
            Coord(
                num_blocks,
                Idx[2],
                num_layers,
                Idx[page_size],
                Idx[num_kv_heads],
                Idx[head_dim],
            )
        ),
    )
    var cache_lens = TileTensor(
        d_cache_lens.unsafe_ptr(), row_major(Coord(batch_size))
    )
    var lut = TileTensor(
        d_lut.unsafe_ptr(), row_major(Coord(batch_size, 16))
    )
    var row_offsets = TileTensor(
        d_row_offsets.unsafe_ptr(), row_major(Coord(batch_size + 1))
    )

    var kv_coll = PagedKVCacheCollection[
        dtype, kv_params, page_size, scales_origin=MutAnyOrigin
    ](blocks, cache_lens, lut, UInt32(32), UInt32(256))
    var k_cache = kv_coll.get_key_cache(0)
    var v_cache = kv_coll.get_value_cache(0)

    flash_attention[ragged=True](
        out,
        q,
        k_cache,
        v_cache,
        CausalMask(),
        row_offsets,
        Float32(0.0883883476),
        ctx,
    )


def _run_kv_cache_gather(ctx: DeviceContext) raises:
    comptime dtype = DType.bfloat16
    comptime num_kv_heads = 1  # Required by kv_cache_gather_rows_ragged
    comptime head_dim = 128
    comptime page_size = 16
    comptime kv_params = KVCacheStaticParams(
        num_heads=num_kv_heads, head_size=head_dim
    )

    var num_rows = 128
    var num_slots = 8
    var batch_size = 4
    var num_blocks = 64
    var num_layers = 1

    var d_out = ctx.enqueue_create_buffer[dtype](
        num_rows * num_slots * head_dim
    )
    var d_slots = ctx.enqueue_create_buffer[DType.int32](num_rows * num_slots)
    var d_row_offsets = ctx.enqueue_create_buffer[DType.uint32](batch_size + 1)
    var d_blocks = ctx.enqueue_create_buffer[dtype](
        num_blocks * 2 * num_layers * page_size * num_kv_heads * head_dim
    )
    var d_cache_lens = ctx.enqueue_create_buffer[DType.uint32](batch_size)
    var d_lut = ctx.enqueue_create_buffer[DType.uint32](batch_size * 16)

    var out = TileTensor(
        d_out.unsafe_ptr(),
        row_major(Coord(num_rows, num_slots, Idx[head_dim])),
    )
    var slots = TileTensor(
        d_slots.unsafe_ptr(), row_major(Coord(num_rows, num_slots))
    )
    var row_offsets = TileTensor(
        d_row_offsets.unsafe_ptr(), row_major(Coord(batch_size + 1))
    )
    var blocks = TileTensor(
        d_blocks.unsafe_ptr(),
        row_major(
            Coord(
                num_blocks,
                Idx[2],
                num_layers,
                Idx[page_size],
                Idx[num_kv_heads],
                Idx[head_dim],
            )
        ),
    )
    var cache_lens = TileTensor(
        d_cache_lens.unsafe_ptr(), row_major(Coord(batch_size))
    )
    var lut = TileTensor(
        d_lut.unsafe_ptr(), row_major(Coord(batch_size, 16))
    )

    var kv_coll = PagedKVCacheCollection[
        dtype, kv_params, page_size, scales_origin=MutAnyOrigin
    ](blocks, cache_lens, lut, UInt32(32), UInt32(256))
    var k_cache = kv_coll.get_key_cache(0)
    kv_cache_gather_rows_ragged(out, slots, row_offsets, k_cache, ctx)


def main() raises:
    with DeviceContext() as ctx:
        _run_paged_flash_attention(ctx)
        _run_kv_cache_gather(ctx)
        ctx.synchronize()
