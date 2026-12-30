"""Tier 1 F30 fixture: BF16/FP16 AddressSpace.global/shared finiteness & packed 128-bit loads."""

from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import (
    axiom_isfinite,
    gpu_launch_bounds,
    prove_isfinite,
    requires,
    requires_aligned,
    requires_isfinite,
)


def bf16_global_shared_fast_math_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin, address_space=AddressSpace.global],
    in_ptr: Pointer[BFloat16, MutAnyOrigin, address_space=AddressSpace.global],
    scale: BFloat16,
):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    requires_aligned[16](out_ptr)
    requires_aligned[16](in_ptr)
    axiom_isfinite["host finite bf16 input"](in_ptr)
    requires_isfinite(scale)

    var smem = stack_allocation[
        64, BFloat16, alignment=16, address_space=AddressSpace.shared
    ]()
    var x = in_ptr.unsafe_load(tid)
    prove_isfinite(x)
    smem[tid] = x
    barrier()
    axiom_isfinite["CTA threads populated finite bf16 smem before barrier"](smem)
    var y = smem[tid]
    prove_isfinite(y)
    var prod = y * scale + BFloat16(0.5)
    if y < scale:
        out_ptr.unsafe_store(tid, prod)
    else:
        out_ptr.unsafe_store(tid, y)


def fp16_packed_i128_load_kernel(
    out_ptr: Pointer[Float16, MutAnyOrigin, address_space=AddressSpace.global],
    in_ptr: Pointer[Float16, MutAnyOrigin, address_space=AddressSpace.global],
):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    requires_aligned[16](out_ptr)
    requires_aligned[16](in_ptr)
    axiom_isfinite["host finite fp16 input"](in_ptr)

    var vec = in_ptr.unsafe_load[width=8, alignment=16](tid * 8)
    var lane0 = vec[0]
    prove_isfinite(lane0)
    out_ptr.unsafe_store[width=8, alignment=16](tid * 8, vec + SIMD[DType.float16, 8](Float16(1.0)))


def main() raises:
    with DeviceContext() as ctx:
        var d_out_bf16 = ctx.enqueue_create_buffer[DType.bfloat16](32)
        var d_in_bf16 = ctx.enqueue_create_buffer[DType.bfloat16](32)
        var d_out_fp16 = ctx.enqueue_create_buffer[DType.float16](256)
        var d_in_fp16 = ctx.enqueue_create_buffer[DType.float16](256)
        ctx.enqueue_function[bf16_global_shared_fast_math_kernel](
            d_out_bf16.unsafe_ptr().unsafe_address_space_cast[AddressSpace.global](),
            d_in_bf16.unsafe_ptr().unsafe_address_space_cast[AddressSpace.global](),
            BFloat16(0.5),
            grid_dim=1,
            block_dim=32,
        )
        ctx.enqueue_function[fp16_packed_i128_load_kernel](
            d_out_fp16.unsafe_ptr().unsafe_address_space_cast[AddressSpace.global](),
            d_in_fp16.unsafe_ptr().unsafe_address_space_cast[AddressSpace.global](),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
