"""Tier 2 F21 fixture: overlapping ping-pong stages and broken 128B TMA alignment traps."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import (
    gpu_launch_bounds,
    prove_aligned,
    prove_disjoint_slices,
    requires,
)


def pingpong_overlap_trap(out_ptr: Pointer[Float32, MutAnyOrigin]):
    comptime STAGE_ELEMS = 512
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        2 * STAGE_ELEMS, Float32, alignment=128, address_space=AddressSpace.shared
    ]()
    var stage0 = smem.unsafe_offset(0)
    var stage1 = smem.unsafe_offset(STAGE_ELEMS // 2)
    prove_disjoint_slices(stage0, STAGE_ELEMS, stage1, STAGE_ELEMS)
    out_ptr[tid] = smem[tid]


def tma_align128_trap(out_ptr: Pointer[Float32, MutAnyOrigin]):
    comptime STAGE_ELEMS = 512
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        STAGE_ELEMS, Float32, alignment=128, address_space=AddressSpace.shared
    ]()
    var bad_tile = smem.unsafe_offset(4)  # 16B aligned, NOT 128B aligned
    prove_aligned[128](bad_tile)
    out_ptr[tid] = smem[tid]


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[pingpong_overlap_trap](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[tma_align128_trap](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
