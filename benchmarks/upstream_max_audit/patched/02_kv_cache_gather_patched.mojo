"""Phase 6C Patched Production MAX Kernel 2: Ragged Paged KV-Cache Gather (`nn/kv_cache_gather.mojo`).

Targets Rank #2 in `benchmarks/upstream_max_audit/OPPORTUNITY_MATRIX.md`:
  - Verbatim `kv_cache_gather_rows_ragged_r3` emitted 10 `div.s64` (20 div/rem)
    and 130 scalar `st.global.b8` stores because `slot // page_size` / `slot % page_size`
    lacked a non-negativity proof and `copy_row` passed `alignment=1` to `output.store`.
  - Annotated ONLY with zero-dependency `# @...` structured comments (`--comments`)
    and 0 boundary axioms (`--forbid-axioms --deny-warnings`).
"""

from std.math import ceildiv
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def kv_cache_gather_ragged_patched(
    out_ptr: Pointer[Scalar[DType.bfloat16], MutAnyOrigin],
    blocks_ptr: Pointer[Scalar[DType.bfloat16], MutAnyOrigin],
    slots_ptr: Pointer[Int32, MutAnyOrigin],
    row_offsets_ptr: Pointer[UInt32, MutAnyOrigin],
    lut_ptr: Pointer[UInt32, MutAnyOrigin],
    num_rows_arg: Int64,
    num_slots_arg: Int64,
    num_batches_arg: Int64,
    lut_cols_arg: Int64,
    head_dim_arg: Int64,
):
    comptime simd_width = 8
    comptime page_size = 16
    comptime block_size = 128
    var num_rows = Int(num_rows_arg)
    var num_slots = Int(num_slots_arg)
    var num_batches = Int(num_batches_arg)
    var lut_cols = Int(lut_cols_arg)
    var head_dim = Int(head_dim_arg)
    # @requires(num_rows > 0 and num_rows <= 65536 and num_slots == 8 and num_batches > 0 and num_batches <= 1024 and lut_cols == 16 and head_dim == 128)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](blocks_ptr)
    # @requires_disjoint(out_ptr, blocks_ptr)

    var tid = Int(thread_idx.x)
    var r = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @requires(bdim == block_size and gdim == num_rows)

    # Exact upstream `get_batch_from_row_offsets` binary search.
    var lo = 0
    var hi = num_batches
    while lo + 1 < hi:
        var mid = (lo + hi) >> 1
        if Int(row_offsets_ptr[mid]) <= r:
            lo = mid
        else:
            hi = mid
    var batch_idx = lo

    var row_elems = num_slots * head_dim
    var out = TileTensor(out_ptr, row_major(Coord(num_rows, row_elems)))
    var blocks = TileTensor(
        blocks_ptr, row_major(Coord(128 * page_size, head_dim))
    )
    var iters = ceildiv(row_elems // simd_width, bdim)

    for it in range(iters):
        var elem_off = (it * bdim + tid) * simd_width
        if elem_off < row_elems:
            var j = elem_off // head_dim
            var d = elem_off % head_dim
            var slot = Int(slots_ptr[r * num_slots + j])
            if slot >= 0:
                var page_idx = slot // page_size
                var in_page = slot % page_size
                var phys_block = Int(lut_ptr[batch_idx * lut_cols + page_idx])
                var val = blocks.load[width=simd_width, alignment=1](
                    (phys_block * page_size + in_page, d)
                )
                out.store[width=simd_width, alignment=1]((r, elem_off), val)


def main() raises:
    with DeviceContext() as ctx:
        var num_rows: Int64 = 4096
        var num_slots: Int64 = 8
        var num_batches: Int64 = 8
        var lut_cols: Int64 = 16
        var head_dim: Int64 = 128
        var d_out = ctx.enqueue_create_buffer[DType.bfloat16](
            Int(num_rows * num_slots * head_dim)
        )
        var d_blocks = ctx.enqueue_create_buffer[DType.bfloat16](
            Int(128 * 16 * head_dim)
        )
        var d_slots = ctx.enqueue_create_buffer[DType.int32](
            Int(num_rows * num_slots)
        )
        var d_offsets = ctx.enqueue_create_buffer[DType.uint32](
            Int(num_batches + 1)
        )
        var d_lut = ctx.enqueue_create_buffer[DType.uint32](
            Int(num_batches * lut_cols)
        )
        ctx.enqueue_function[kv_cache_gather_ragged_patched](
            d_out.unsafe_ptr(),
            d_blocks.unsafe_ptr(),
            d_slots.unsafe_ptr(),
            d_offsets.unsafe_ptr(),
            d_lut.unsafe_ptr(),
            num_rows,
            num_slots,
            num_batches,
            lut_cols,
            head_dim,
            grid_dim=Int(num_rows),
            block_dim=128,
        )
        ctx.synchronize()
