"""Tier 2 F20 fixture: colliding 4B stride-2 and 16B XOR tid & 3 bank-conflict traps."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import gpu_launch_bounds, prove_bank_conflict_free, requires


def smem_stride2_trap(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        128, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var p = smem.unsafe_offset(tid * 2)
    prove_bank_conflict_free(p)
    out_ptr[tid] = smem[tid * 2]


def smem_xor_swizzle_bad_tid3(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var k_smem = stack_allocation[
        32 * 64, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var bank_swz = tid & 3
    var swz_col = (0 ^ bank_swz) * 4
    var p16 = k_smem.unsafe_offset(tid * 64 + swz_col)
    prove_bank_conflict_free[16](p16)
    out_ptr[tid] = k_smem[tid * 64]


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[smem_stride2_trap](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[smem_xor_swizzle_bad_tid3](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
