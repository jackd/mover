"""Upstream MAX GPU RoPE (`modular/modular @ 342bd6a4`, `nn/rope.mojo`).

Adapted from upstream MAX rotary positional embedding using real
`layout.TileTensor` and `max.gpu`, annotated ONLY with zero-dependency `# @...`
structured comments (`--comments`):
  - Upstream loads `x` and `freqs` with conservative `alignment=1` and checks
    `if offset < head_size:` inside the block loop.
  - Phase 2A `mover lower` proves the bounds check always true, folds it directly,
    rewrites integer division, and upgrades vector loads/stores to `align 16`
    (`ld.global.v4.f32` / `st.global.v4.f32`) in NVPTX `sm_80` PTX.
"""

from std.complex import ComplexSIMD
from std.math import ceildiv
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def max_rope_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    x_ptr: Pointer[Float32, MutAnyOrigin],
    freqs_ptr: Pointer[Float32, MutAnyOrigin],
    num_tokens_arg: Int64,
    head_size_arg: Int64,
):
    comptime simd_width = 4
    comptime block_size = 256
    var num_tokens = Int(num_tokens_arg)
    var head_size = Int(head_size_arg)
    # @requires(num_tokens > 0 and num_tokens <= 65536 and head_size > 0 and head_size <= 65536 and head_size % (block_size * simd_width) == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](x_ptr)
    # @requires_aligned[16](freqs_ptr)
    # @requires_disjoint(out_ptr, x_ptr)
    # @requires_disjoint(out_ptr, freqs_ptr)

    var tid = Int(thread_idx.x)
    var tok = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, tok, bdim, gdim)
    # @requires(bdim == block_size)

    var inp = TileTensor(x_ptr, row_major(Coord(num_tokens, head_size)))
    var out = TileTensor(out_ptr, row_major(Coord(num_tokens, head_size)))
    var freqs = TileTensor(freqs_ptr, row_major(Coord(num_tokens, head_size)))

    var iters = ceildiv(head_size // simd_width, bdim)

    for x in range(iters):
        var offset = x * bdim * simd_width + tid * simd_width
        if offset < head_size:
            var xv = inp.load[width=simd_width, alignment=1]((tok, offset))
            var fv = freqs.load[width=simd_width, alignment=1]((tok, offset))
            var v_re, v_im = xv.deinterleave()
            var f_re, f_im = fv.deinterleave()
            var r = ComplexSIMD(v_re, v_im) * ComplexSIMD(f_re, f_im)
            out.store[width=simd_width, alignment=1](
                (tok, offset), r.re.interleave(r.im)
            )


def main() raises:
    with DeviceContext() as ctx:
        var toks: Int64 = 128
        var head_size: Int64 = 2048
        var n = Int(toks * head_size)
        var d_x = ctx.enqueue_create_buffer[DType.float32](n)
        var d_f = ctx.enqueue_create_buffer[DType.float32](n)
        var d_out = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[max_rope_gpu](
            d_out.unsafe_ptr(),
            d_x.unsafe_ptr(),
            d_f.unsafe_ptr(),
            toks,
            head_size,
            grid_dim=Int(toks),
            block_dim=256,
        )
        ctx.synchronize()
