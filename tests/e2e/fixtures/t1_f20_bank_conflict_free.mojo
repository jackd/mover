"""Tier 1 F20 fixture: bank-conflict-free linear, padded stride-33, and XOR-swizzled smem."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import gpu_launch_bounds, prove_bank_conflict_free, requires


def smem_linear_and_padded(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        2048, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    prove_bank_conflict_free(smem.unsafe_offset(tid))
    prove_bank_conflict_free(smem.unsafe_offset(tid * 33))
    out_ptr[tid] = smem[tid]


def smem_xor_swizzle_v4_ok(out_ptr: Pointer[Float32, MutAnyOrigin]):
    comptime head_dim = 64
    comptime simd_width = 4
    comptime vecs_per_row = 16
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var k_smem = stack_allocation[
        32 * head_dim, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var bank_swz = tid & 7
    for c in range(vecs_per_row):
        var swz_col = (c ^ bank_swz) * simd_width
        var smem_idx = tid * head_dim + swz_col
        prove_bank_conflict_free[16](k_smem.unsafe_offset(smem_idx))
        k_smem.unsafe_store[width=simd_width, alignment=16](
            smem_idx, SIMD[DType.float32, 4](Float32(c))
        )
    out_ptr[tid] = k_smem[tid * head_dim]


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[smem_linear_and_padded](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.enqueue_function[smem_xor_swizzle_v4_ok](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
