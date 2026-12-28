"""Phase 6C Patched Production MAX Kernel 4: Split-K Online BF16->FP32 Softmax (`nn/softmax.mojo`).

Targets Rank #5 in `benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md`:
  - Verbatim `softmax_split_partial_bfloat16_float32_4` emitted 2 `div.s64`
    (6 div/rem), 3 NaN guards, and 6 barriers because `num_splits == 4` was
    unproven (`divmod(pair_idx, num_splits)` & `ceildiv(...)`) and FP32 `max`
    lacked `nnan`/`ninf`.
  - Annotated ONLY with zero-dependency `# @...` structured comments (`--comments`),
    1 explicit `# @axiom_isfinite` boundary axiom, and statically proves 0
    divergent barriers (`F19`) across the shared-memory block max & sum reductions.
"""

from std.math import ceildiv, exp
from std.memory import Pointer, stack_allocation
from layout import Coord, TileTensor, row_major
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace


def softmax_split_partial_patched(
    partial_max_ptr: Pointer[Float32, MutAnyOrigin],
    partial_sum_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Scalar[DType.bfloat16], MutAnyOrigin],
    temperature: Float32,
    num_rows_arg: Int64,
    row_size_arg: Int64,
    num_splits_arg: Int64,
):
    comptime block_size = 256
    comptime simd_width = 4
    comptime block_span = block_size * simd_width  # 1024
    var num_rows = Int(num_rows_arg)
    var row_size = Int(row_size_arg)
    var num_splits = Int(num_splits_arg)
    # @requires(num_rows > 0 and num_rows <= 65536 and row_size > 0 and row_size <= 65536 and row_size % 4096 == 0 and num_splits == 4)
    # @requires_aligned[16](in_ptr)
    # @requires_aligned[16](partial_max_ptr)
    # @requires_aligned[16](partial_sum_ptr)
    # @requires_disjoint(partial_max_ptr, partial_sum_ptr)
    # @requires_disjoint(partial_max_ptr, in_ptr)
    # @requires_disjoint(partial_sum_ptr, in_ptr)
    # @requires_positive(temperature)
    # @axiom_isfinite["caller-guaranteed finite bf16 logits"](in_ptr)

    var tid = Int(thread_idx.x)
    var pair_idx = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @requires(bdim == block_size and gdim == num_rows * num_splits)

    var row_idx = pair_idx // num_splits
    var split = pair_idx % num_splits
    var inv_temp = Float32(1.0) / temperature

    var tiles_per_split = ceildiv(ceildiv(row_size, block_span), num_splits)
    var col_lo = split * tiles_per_split * block_span
    var col_hi = min(col_lo + tiles_per_split * block_span, row_size)

    var inp = TileTensor(in_ptr, row_major(Coord(num_rows, row_size)))
    var smem = stack_allocation[
        block_size,
        Float32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()

    var row_max = Float32(-65536.0)
    var exp_sum = Float32(0.0)

    for t in range(tiles_per_split):
        var lane_base = col_lo + t * block_span + tid * simd_width
        if lane_base < col_hi:
            var v = inp.load[width=simd_width, alignment=1](
                (row_idx, lane_base)
            ).cast[DType.float32]()
            var lane_max = v.reduce_max()
            var new_max = max(row_max, lane_max)
            exp_sum = (
                exp_sum * exp((row_max - new_max) * inv_temp)
                + exp(
                    (v - SIMD[DType.float32, simd_width](new_max)) * inv_temp
                ).reduce_add()
            )
            row_max = new_max

    # Block-wide max reduction in shared memory (uniform CTA barriers).
    smem[tid] = row_max
    barrier()
    var stride = block_size >> 1
    while stride > 0:
        if tid < stride:
            smem[tid] = max(smem[tid], smem[tid + stride])
        barrier()
        stride >>= 1
    var chunk_max = smem[0]
    barrier()

    # Rescale per-thread online exp_sum to chunk_max and reduce sum across CTA.
    smem[tid] = exp_sum * exp((row_max - chunk_max) * inv_temp)
    barrier()
    stride = block_size >> 1
    while stride > 0:
        if tid < stride:
            smem[tid] = smem[tid] + smem[tid + stride]
        barrier()
        stride >>= 1

    if tid == 0:
        partial_max_ptr[pair_idx] = chunk_max
        partial_sum_ptr[pair_idx] = smem[0]


def main() raises:
    with DeviceContext() as ctx:
        var num_rows: Int64 = 4096
        var row_size: Int64 = 4096
        var num_splits: Int64 = 4
        var total_pairs = Int(num_rows * num_splits)
        var d_in = ctx.enqueue_create_buffer[DType.bfloat16](
            Int(num_rows * row_size)
        )
        var d_pmax = ctx.enqueue_create_buffer[DType.float32](total_pairs)
        var d_psum = ctx.enqueue_create_buffer[DType.float32](total_pairs)
        ctx.enqueue_function[softmax_split_partial_patched](
            d_pmax.unsafe_ptr(),
            d_psum.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Float32(1.0),
            num_rows,
            row_size,
            num_splits,
            grid_dim=total_pairs,
            block_dim=256,
        )
        ctx.synchronize()
