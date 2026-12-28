"""Phase 6C Patched Production MAX Kernel 5: Shared-Memory Bitonic Top-K (`nn/topk_per_row.mojo`).

Targets Rank #4 in `benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md`:
  - Verbatim `split_partial_topk_float32` emitted 61 FP32 NaN guards and 24
    `bar.sync` barriers across its shared-memory bitonic sort/merge even though
    upstream documents NaNs are already mapped away by the caller.
  - Annotated ONLY with zero-dependency `# @...` structured comments (`--comments`),
    1 explicit `# @axiom_isfinite` boundary axiom, and statically proves 0
    divergent barriers (`F19`) across the full 256-element bitonic sort tree.
"""

from std.math import ceildiv
from std.memory import Pointer, stack_allocation
from layout import Coord, TileTensor, row_major
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace


def topk_bitonic_patched(
    out_vals_ptr: Pointer[Float32, MutAnyOrigin],
    out_idxs_ptr: Pointer[Int32, MutAnyOrigin],
    scores_ptr: Pointer[Float32, MutAnyOrigin],
    num_rows_arg: Int64,
    row_size_arg: Int64,
):
    comptime block_size = 256
    comptime simd_width = 4
    comptime top_k = 32
    var num_rows = Int(num_rows_arg)
    var row_size = Int(row_size_arg)
    # @requires(num_rows > 0 and num_rows <= 65536 and row_size > 0 and row_size <= 65536 and row_size % (block_size * simd_width) == 0)
    # @requires_aligned[16](scores_ptr)
    # @requires_aligned[16](out_vals_ptr)
    # @requires_aligned[16](out_idxs_ptr)
    # @requires_disjoint(out_vals_ptr, scores_ptr)
    # @requires_disjoint(out_idxs_ptr, scores_ptr)
    # @requires_disjoint(out_vals_ptr, out_idxs_ptr)
    # @axiom_isfinite["caller-guaranteed finite f32 scores"](scores_ptr)

    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @requires(bdim == block_size and gdim == num_rows)

    var scores = TileTensor(scores_ptr, row_major(Coord(num_rows, row_size)))
    var s_vals = stack_allocation[
        block_size,
        Float32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()
    var s_idxs = stack_allocation[
        block_size,
        Int32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()

    # Stage 1: Per-thread strided max reduction over row_size.
    var best_val = Float32(-65536.0)
    var best_idx = Int32(0)
    var iters = ceildiv(row_size // simd_width, bdim)
    for it in range(iters):
        var offset = (it * bdim + tid) * simd_width
        if offset < row_size:
            var vec = scores.load[width=simd_width, alignment=1]((row, offset))
            comptime for lane in range(simd_width):
                var v = vec[lane]
                if v > best_val:
                    best_val = v
                    best_idx = Int32(offset + lane)

    s_vals[tid] = best_val
    s_idxs[tid] = best_idx
    barrier()

    # Stage 2: Full 256-element descending bitonic sort in shared memory.
    var k_size = 2
    while k_size <= block_size:
        var j = k_size >> 1
        while j > 0:
            var ixj = tid ^ j
            if ixj > tid:
                var va = s_vals[tid]
                var vb = s_vals[ixj]
                var descending = (tid & k_size) == 0
                var should_swap = (va < vb) if descending else (va > vb)
                if should_swap:
                    var ia = s_idxs[tid]
                    var ib = s_idxs[ixj]
                    s_vals[tid] = vb
                    s_vals[ixj] = va
                    s_idxs[tid] = ib
                    s_idxs[ixj] = ia
            barrier()
            j >>= 1
        k_size <<= 1

    if tid < top_k:
        out_vals_ptr[row * top_k + tid] = s_vals[tid]
        out_idxs_ptr[row * top_k + tid] = s_idxs[tid]


def main() raises:
    with DeviceContext() as ctx:
        var num_rows: Int64 = 4096
        var row_size: Int64 = 4096
        var d_scores = ctx.enqueue_create_buffer[DType.float32](
            Int(num_rows * row_size)
        )
        var d_vals = ctx.enqueue_create_buffer[DType.float32](
            Int(num_rows * 32)
        )
        var d_idxs = ctx.enqueue_create_buffer[DType.int32](Int(num_rows * 32))
        ctx.enqueue_function[topk_bitonic_patched](
            d_vals.unsafe_ptr(),
            d_idxs.unsafe_ptr(),
            d_scores.unsafe_ptr(),
            num_rows,
            row_size,
            grid_dim=Int(num_rows),
            block_dim=256,
        )
        ctx.synchronize()
