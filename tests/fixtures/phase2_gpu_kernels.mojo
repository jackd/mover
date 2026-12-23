"""Phase 2A GPU fixtures for Gap 2 (automatic align 16) and Gap 3 (direct branch folding).

1. `gpu_auto_align16_vec4`:
   Has NO manual `prove_aligned[16](row_ptr)` calls! Only boundary contracts
   `requires_aligned[16](dst_ptr)`, `requires_aligned[16](src_ptr)`, and
   `requires(cols % 4 == 0)`. Phase 2A `mover lower` automatically proves every
   4-wide vector load/store address is 16-byte aligned and upgrades `align 4` ->
   `align 16` directly in LLVM IR, emitting `ld.global.v4.b32`/`st.global.v4.b32`.

2. `gpu_auto_bounds_fold`:
   Has NO `prove(...)` calls at all! Only boundary `requires(...)`. Phase 2A
   `mover lower` proves `idx >= 0 and idx < cap` holds on every iteration of the
   inner loop and directly folds `br i1 %cond` -> `br i1 true`, eliminating the
   bounds check with ZERO `@llvm.assume` calls and ZERO warp-divergence warnings.

3. `gpu_unproven_control`:
   Negative soundness control: omits `rows * stride <= cap` and omits
   `requires_aligned[16]`. Phase 2A MUST NOT fold the bounds branch and MUST NOT
   upgrade `align 4` on loads/stores.
"""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext

from mover import gpu_launch_bounds, requires, requires_aligned, requires_disjoint


def gpu_auto_align16_vec4(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
    scale: Float32,
):
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    requires(
        rows >= 0
        and rows <= 65536
        and cols >= 0
        and cols <= 65536
        and cols % 4 == 0
    )
    requires_aligned[16](dst_ptr)
    requires_aligned[16](src_ptr)
    requires_disjoint(dst_ptr, src_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var r = bid
    if r < rows:
        var row_off = r * cols
        var d_row = dst_ptr.unsafe_offset(row_off)
        var s_row = src_ptr.unsafe_offset(row_off)
        var step = bdim * 4
        var c = tid * 4
        while c < cols:
            var v = s_row.unsafe_load[width=4](c)
            d_row.unsafe_store(c, v * scale + Float32(1.0))
            c += step


def gpu_auto_bounds_fold(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
    stride_arg: Int64,
    cap_arg: Int64,
):
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    var stride = Int(stride_arg)
    var cap = Int(cap_arg)
    requires(
        rows >= 0
        and cols >= 0
        and cols <= stride
        and rows <= 65536
        and stride <= 65536
        and rows * stride <= cap
        and cap <= 1_000_000_000_000
    )
    requires_disjoint(dst_ptr, src_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var r = bid
    if r < rows:
        var row_off = r * stride
        var c = tid
        while c < cols:
            var idx = row_off + c
            if idx >= 0 and idx < cap:
                dst_ptr.unsafe_store(
                    idx, src_ptr.unsafe_load(idx) * Float32(1.5) + Float32(0.25)
                )
            c += bdim


def gpu_unproven_control(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
    stride_arg: Int64,
    cap_arg: Int64,
):
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    var stride = Int(stride_arg)
    var cap = Int(cap_arg)
    requires(rows >= 0 and cols >= 0 and rows <= 65536 and stride <= 65536)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var r = bid
    if r < rows:
        var row_off = r * stride
        var c = tid
        while c < cols:
            var idx = row_off + c
            if idx >= 0 and idx < cap:
                dst_ptr.unsafe_store(idx, src_ptr.unsafe_load(idx))
            c += bdim


def main() raises:
    with DeviceContext() as ctx:
        var a = ctx.enqueue_create_buffer[DType.float32](64)
        var b = ctx.enqueue_create_buffer[DType.float32](64)
        ctx.enqueue_function[gpu_auto_align16_vec4](
            a.unsafe_ptr(), b.unsafe_ptr(), Int64(1), Int64(64), Float32(2.0),
            grid_dim=1, block_dim=16,
        )
        ctx.enqueue_function[gpu_auto_bounds_fold](
            a.unsafe_ptr(), b.unsafe_ptr(), Int64(1), Int64(64), Int64(64), Int64(64),
            grid_dim=1, block_dim=16,
        )
        ctx.enqueue_function[gpu_unproven_control](
            a.unsafe_ptr(), b.unsafe_ptr(), Int64(1), Int64(64), Int64(64), Int64(64),
            grid_dim=1, block_dim=16,
        )
        ctx.synchronize()
