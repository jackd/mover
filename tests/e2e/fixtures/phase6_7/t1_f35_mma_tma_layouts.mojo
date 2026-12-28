"""Tier 1 F35 fixture: verified MMA fragment layouts (bf16/f16) & TMA swizzle-box contracts."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import (
    gpu_launch_bounds,
    prove_mma_fragment_layout,
    prove_tma_swizzle_box,
    requires,
)


def mma_m16n8k16_bf16_ok(out_ptr: Pointer[Int64, MutAnyOrigin], r_a: Int64, r_bc: Int64):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var ra = Int(r_a)
    var rbc = Int(r_bc)
    requires(ra >= 0 and ra < 8)
    requires(rbc >= 0 and rbc < 4)

    var lane_id = tid & 31
    var group_id = lane_id >> 2
    var tid_in_group = lane_id & 3

    var a_row = group_id + ((ra >> 1) & 1) * 8
    var a_col = (ra >> 2) * 8 + tid_in_group * 2 + (ra & 1)
    prove_mma_fragment_layout["m16n8k16_bf16", "A"](lane_id, ra, a_row, a_col)

    var b_row = (rbc >> 1) * 8 + tid_in_group * 2 + (rbc & 1)
    var b_col = group_id
    prove_mma_fragment_layout["m16n8k16_bf16", "B"](lane_id, rbc, b_row, b_col)

    var cd_row = group_id + (rbc >> 1) * 8
    var cd_col = tid_in_group * 2 + (rbc & 1)
    prove_mma_fragment_layout["m16n8k16_bf16", "C"](lane_id, rbc, cd_row, cd_col)
    prove_mma_fragment_layout["m16n8k16_bf16", "D"](lane_id, rbc, cd_row, cd_col)

    out_ptr[tid] = Int64(a_row + a_col + b_row + b_col + cd_row + cd_col)


def mma_f16_shapes_ok(out_ptr: Pointer[Int64, MutAnyOrigin], r_idx: Int64):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var r = Int(r_idx)
    requires(r >= 0 and r < 4)

    var lane_id = tid & 31
    var group_id = lane_id >> 2
    var tid_in_group = lane_id & 3

    var row = group_id + (r >> 1) * 8
    var col = tid_in_group * 2 + (r & 1)
    prove_mma_fragment_layout["m16n8k8_f16", "A"](lane_id, r, row, col)
    prove_mma_fragment_layout["m16n8k8_f16", "C"](lane_id, r, row, col)
    prove_mma_fragment_layout["m16n8k16_f16", "D"](lane_id, r, row, col)
    out_ptr[tid] = Int64(row + col)


def tma_swizzle_boxes_ok(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        1024, BFloat16, alignment=128, address_space=AddressSpace.shared
    ]()
    prove_tma_swizzle_box[128](smem, 16, 64, 2)
    prove_tma_swizzle_box[64](smem, 16, 32, 2)
    prove_tma_swizzle_box[32](smem, 16, 16, 2)
    out_ptr[tid] = Float32(smem[tid])


def main() raises:
    with DeviceContext() as ctx:
        var d_i64 = ctx.enqueue_create_buffer[DType.int64](32)
        var d_f32 = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[mma_m16n8k16_bf16_ok](
            d_i64.unsafe_ptr(), Int64(0), Int64(0), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[mma_f16_shapes_ok](
            d_i64.unsafe_ptr(), Int64(0), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[tma_swizzle_boxes_ok](
            d_f32.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
