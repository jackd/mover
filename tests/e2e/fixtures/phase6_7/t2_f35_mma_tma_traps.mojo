"""Tier 2 F35 negative traps: off-by-one MMA fragment bug & invalid TMA swizzle-box contracts."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def mma_off_by_one_bug(out_ptr: Pointer[Int64, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, bid, bdim, gdim)
    # @requires(bdim == 32)

    var lane_id = tid & 31
    var group_id = lane_id >> 2
    var tid_in_group = lane_id & 3
    var row = group_id
    # Intentional off-by-one column bug for reg_idx=0 (expected tid_in_group * 2)
    var bad_col = tid_in_group * 2 + 1
    # @prove_mma_fragment_layout["m16n8k16_bf16", "C"](lane_id, 0, row, bad_col)
    out_ptr[tid] = Int64(row + bad_col)


def tma_misaligned_base_and_width_bug(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, bid, bdim, gdim)
    # @requires(bdim == 32)

    var smem = stack_allocation[
        1024, BFloat16, alignment=128, address_space=AddressSpace.shared
    ]()
    var misaligned = smem.unsafe_offset(8)  # +16 bytes, violates 128B TMA alignment
    # @prove_tma_swizzle_box[128](misaligned, 16, 64, 2)
    # Bad box-row byte width: 17 * 2 = 34 bytes (not divisible by 64B swizzle)
    # @prove_tma_swizzle_box[64](smem, 16, 17, 2)
    out_ptr[tid] = Float32(misaligned[tid])


def main() raises:
    with DeviceContext() as ctx:
        var d_i64 = ctx.enqueue_create_buffer[DType.int64](32)
        var d_f32 = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[mma_off_by_one_bug](
            d_i64.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[tma_misaligned_base_and_width_bug](
            d_f32.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
