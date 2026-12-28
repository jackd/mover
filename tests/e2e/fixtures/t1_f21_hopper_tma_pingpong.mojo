"""Tier 1 F21 fixture: Hopper/Blackwell sm_90a/sm_100 128B TMA alignment & ping-pong disjointness."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import async_copy, async_copy_commit_group, async_copy_wait_all
from mover import (
    gpu_launch_bounds,
    prove_aligned,
    prove_disjoint_slices,
    requires,
    requires_aligned,
)


def hopper_pingpong_tma_kernel(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_global: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.global],
    num_stages_arg: Int64,
):
    comptime STAGE_ELEMS = 512  # 512 * 4B = 2048B (128B TMA & 16B cp.async.cg multiple)
    var num_stages = Int(num_stages_arg)
    requires(num_stages > 0 and num_stages <= 16)
    requires_aligned[128](src_global)
    requires_aligned[16](dst_ptr)

    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        2 * STAGE_ELEMS, Float32, alignment=128, address_space=AddressSpace.shared
    ]()

    for k in range(num_stages):
        var cur_stage = k & 1
        var nxt_stage = (k + 1) & 1
        var cur_base = smem.unsafe_offset(cur_stage * STAGE_ELEMS)
        var nxt_base = smem.unsafe_offset(nxt_stage * STAGE_ELEMS)

        prove_aligned[128](cur_base)
        prove_aligned[128](nxt_base)
        prove_disjoint_slices(cur_base, STAGE_ELEMS, nxt_base, STAGE_ELEMS)

        var g_ptr = src_global.unsafe_offset(k * STAGE_ELEMS + tid * 4)
        var s_ptr = cur_base.unsafe_offset(tid * 4)
        prove_aligned[16](g_ptr)
        prove_aligned[16](s_ptr)
        async_copy[size=16](g_ptr, s_ptr)
        async_copy_commit_group()
        async_copy_wait_all()
        barrier()
        dst_ptr[tid] = cur_base[tid]
        barrier()


def main() raises:
    with DeviceContext() as ctx:
        var d_dst = ctx.enqueue_create_buffer[DType.float32](512)
        var d_src = ctx.enqueue_create_buffer[DType.float32](2048)
        ctx.enqueue_function[hopper_pingpong_tma_kernel](
            d_dst.unsafe_ptr(),
            d_src.unsafe_ptr().unsafe_address_space_cast[AddressSpace.global](),
            Int64(4),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
