"""Phase 6C Patched Production MAX Kernel 1: Ragged BF16 RoPE (`nn/rope.mojo`).

Targets Rank #1 in `benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md`:
  - Verbatim `rope_r3_w8_b256_gs_True` emitted 192 scalar `ld.global.b8` loads
    and 0 `v4` loads because `aligned_loads` branches inside the GPU closure,
    leaving `alignment=1` fallbacks for `x` (bf16, width=8) and `freqs_cis`
    (f32, width=8) as well as `output_fn[alignment=1]`.
  - Annotated ONLY with zero-dependency `# @...` structured comments (`--comments`)
    and 0 boundary axioms (`--forbid-axioms --deny-warnings`).
"""

from std.complex import ComplexSIMD
from std.math import ceildiv
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def rope_ragged_patched(
    out_ptr: Pointer[Scalar[DType.bfloat16], MutAnyOrigin],
    x_ptr: Pointer[Scalar[DType.bfloat16], MutAnyOrigin],
    freqs_ptr: Pointer[Float32, MutAnyOrigin],
    row_offsets_ptr: Pointer[UInt32, MutAnyOrigin],
    start_pos_ptr: Pointer[UInt32, MutAnyOrigin],
    total_tokens_arg: Int64,
    num_batches_arg: Int64,
    num_heads_arg: Int64,
    head_dim_arg: Int64,
):
    comptime simd_width = 8
    comptime block_size = 256
    var total_tokens = Int(total_tokens_arg)
    var num_batches = Int(num_batches_arg)
    var num_heads = Int(num_heads_arg)
    var head_dim = Int(head_dim_arg)
    # @requires(total_tokens > 0 and total_tokens <= 65536 and num_batches > 0 and num_batches <= 1024 and num_heads == 32 and head_dim == 128)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](x_ptr)
    # @requires_aligned[16](freqs_ptr)
    # @requires_disjoint(out_ptr, x_ptr)
    # @requires_disjoint(out_ptr, freqs_ptr)

    var tid = Int(thread_idx.x)
    var tok = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @requires(bdim == block_size and gdim == total_tokens)

    # Exact upstream `get_batch_from_row_offsets` binary search.
    var lo = 0
    var hi = num_batches
    while lo + 1 < hi:
        var mid = (lo + hi) >> 1
        if Int(row_offsets_ptr[mid]) <= tok:
            lo = mid
        else:
            hi = mid
    var batch_idx = lo
    var seq_pos = Int(start_pos_ptr[batch_idx]) + (
        tok - Int(row_offsets_ptr[batch_idx])
    )

    var hidden = num_heads * head_dim
    var inp = TileTensor(x_ptr, row_major(Coord(total_tokens, hidden)))
    var out = TileTensor(out_ptr, row_major(Coord(total_tokens, hidden)))
    var freqs = TileTensor(freqs_ptr, row_major(Coord(total_tokens, head_dim)))

    var iters = ceildiv(hidden // simd_width, bdim)
    for it in range(iters):
        var elem_off = (it * bdim + tid) * simd_width
        if elem_off < hidden:
            var d = elem_off % head_dim
            var xv = inp.load[width=simd_width, alignment=1](
                (tok, elem_off)
            ).cast[DType.float32]()
            var fv = freqs.load[width=simd_width, alignment=1]((seq_pos, d))
            var x_re, x_im = xv.deinterleave()
            var f_re, f_im = fv.deinterleave()
            var res = ComplexSIMD(x_re, x_im) * ComplexSIMD(f_re, f_im)
            out.store[width=simd_width, alignment=1](
                (tok, elem_off), res.re.interleave(res.im).cast[DType.bfloat16]()
            )


def main() raises:
    with DeviceContext() as ctx:
        var total_tokens: Int64 = 2048
        var num_batches: Int64 = 8
        var num_heads: Int64 = 32
        var head_dim: Int64 = 128
        var n_elems = Int(total_tokens * num_heads * head_dim)
        var d_out = ctx.enqueue_create_buffer[DType.bfloat16](n_elems)
        var d_x = ctx.enqueue_create_buffer[DType.bfloat16](n_elems)
        var d_freqs = ctx.enqueue_create_buffer[DType.float32](
            Int(total_tokens * head_dim)
        )
        var d_offsets = ctx.enqueue_create_buffer[DType.uint32](
            Int(num_batches + 1)
        )
        var d_start = ctx.enqueue_create_buffer[DType.uint32](Int(num_batches))
        ctx.enqueue_function[rope_ragged_patched](
            d_out.unsafe_ptr(),
            d_x.unsafe_ptr(),
            d_freqs.unsafe_ptr(),
            d_offsets.unsafe_ptr(),
            d_start.unsafe_ptr(),
            total_tokens,
            num_batches,
            num_heads,
            head_dim,
            grid_dim=Int(total_tokens),
            block_dim=256,
        )
        ctx.synchronize()
