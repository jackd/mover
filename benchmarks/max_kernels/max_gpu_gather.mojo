"""Upstream MAX GPU Gather (`modular/modular @ 342bd6a4`, `nn/gather_scatter.mojo`).

Adapted from upstream MAX embedding gather using real `layout.TileTensor`
and `max.gpu`, annotated ONLY with zero-dependency `# @...` structured comments
(`--comments`):
  - Explicitly audits the vocabulary trust boundary via `# @axiom`:
    `"Tokenizer/embedding graph enforces 0 <= token_id < vocab_size"`.
  - Under that audited axiom + standard embedding shape contract, Phase 2A
    `mover lower` folds both the negative-wrap / OOB gather guard and the
    inner-loop `if offset < embed_dim:` check, and upgrades `alignment=1`
    vector loads/stores to `align 16` (`ld.global.v4.f32` / `st.global.v4.f32`).
"""

from std.math import ceildiv
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def max_gather_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    table_ptr: Pointer[Float32, MutAnyOrigin],
    idx_ptr: Pointer[Int64, MutAnyOrigin],
    num_tokens_arg: Int64,
    vocab_size_arg: Int64,
    embed_dim_arg: Int64,
):
    comptime simd_width = 4
    comptime block_size = 256
    var num_tokens = Int(num_tokens_arg)
    var vocab_size = Int(vocab_size_arg)
    var embed_dim = Int(embed_dim_arg)
    # @requires(num_tokens > 0 and num_tokens <= 65536 and vocab_size > 0 and vocab_size <= 1_000_000 and embed_dim > 0 and embed_dim <= 65536 and embed_dim % (block_size * simd_width) == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](table_ptr)
    # @requires_disjoint(out_ptr, table_ptr)

    var tid = Int(thread_idx.x)
    var tok = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, tok, bdim, gdim)
    # @requires(bdim == block_size)

    var table = TileTensor(table_ptr, row_major(Coord(vocab_size, embed_dim)))
    var out = TileTensor(out_ptr, row_major(Coord(num_tokens, embed_dim)))

    var raw = Int(idx_ptr.unsafe_load(tok))
    # @axiom("Tokenizer/embedding graph enforces 0 <= token_id < vocab_size") raw >= 0 and raw < vocab_size
    var normalized = raw + vocab_size if raw < 0 else raw
    if normalized >= 0 and normalized < vocab_size:
        var iters = ceildiv(embed_dim // simd_width, bdim)
        for x in range(iters):
            var offset = x * bdim * simd_width + tid * simd_width
            if offset < embed_dim:
                var v = table.load[width=simd_width, alignment=1](
                    (normalized, offset)
                )
                out.store[width=simd_width, alignment=1]((tok, offset), v)


def main() raises:
    with DeviceContext() as ctx:
        var toks: Int64 = 128
        var vocab: Int64 = 8192
        var embed: Int64 = 2048
        var d_tbl = ctx.enqueue_create_buffer[DType.float32](Int(vocab * embed))
        var d_out = ctx.enqueue_create_buffer[DType.float32](Int(toks * embed))
        var d_idx = ctx.enqueue_create_buffer[DType.int64](Int(toks))
        ctx.enqueue_function[max_gather_gpu](
            d_out.unsafe_ptr(),
            d_tbl.unsafe_ptr(),
            d_idx.unsafe_ptr(),
            toks,
            vocab,
            embed,
            grid_dim=Int(toks),
            block_dim=256,
        )
        ctx.synchronize()
