"""Tier 1 F20 `--comments` fixture: zero-import # @prove_bank_conflict_free."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def comments_bank_conflict_free_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, bid, bdim, gdim)
    # @requires(bdim == 32)

    var smem = stack_allocation[
        2048, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var p4 = smem.unsafe_offset(tid)
    # @prove_bank_conflict_free(p4)
    var bank_swz = tid & 7
    var p16 = smem.unsafe_offset(tid * 64 + bank_swz * 4)
    # @prove_bank_conflict_free[16](p16)
    smem[tid] = Float32(tid)
    out_ptr[tid] = smem[tid]


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[comments_bank_conflict_free_kernel](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
