"""Phase 0 NVIDIA GPU hint-effectiveness microbenchmarks (NVPTX).

Compiles the exact same Mojo GPU kernel source under `MOVER_MODE=off` vs.
`mover build --target-accelerator <sm>` (`MOVER_MODE=assume`) to empirically
measure the five NVPTX codegen & hardware questions in README.md:
  G1: gpu_div_mod_const   - signed floor-div/mod index unpacking (`// 64`, `% 64`)
  G2: gpu_runtime_pow2    - runtime power-of-2 divisor (`// d`, `% d`) software-div elimination
  G3: gpu_vec4_tail       - `vectorize[4]` scalar tail-loop elimination + aligned v4 loads
  G4: gpu_align16_vec4    - coalesced 128-bit `ld.global.v4.b32`/`st.global.v4.b32` from `prove_aligned[16]`
  G5: gpu_disjoint_hoist  - `requires_disjoint` (`["separate_storage"]`) -> LICM global load hoisting
  G6: gpu_bounds_checked  - dynamic 2D `row * stride + col < cap` guard elimination
"""

from std.algorithm import vectorize
from std.memory import Pointer
from std.time import perf_counter_ns
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext

from mover import (
    gpu_launch_bounds,
    prove,
    prove_aligned,
    requires,
    requires_aligned,
    requires_disjoint,
)


# ---------------------------------------------------------------------------
# G1: Static power-of-2 signed floor-div/mod index unpacking (// 64, % 64)
#     Warp-uniform block coordinate `coord = bid * iters + k` proven >= 0 by Z3.
# ---------------------------------------------------------------------------
def gpu_div_mod_const(
    dst_ptr: Pointer[Int64, MutAnyOrigin],
    src_ptr: Pointer[Int64, MutAnyOrigin],
    n_blocks_arg: Int64,
    cols_arg: Int64,
    iters_arg: Int64,
):
    var n_blocks = Int(n_blocks_arg)
    var cols = Int(cols_arg)
    var iters = Int(iters_arg)
    requires(
        n_blocks >= 0
        and n_blocks <= 65536
        and cols > 0
        and cols <= 65536
        and iters >= 0
        and iters <= 4096
    )
    requires_disjoint(dst_ptr, src_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    if bid < n_blocks:
        var gid = bid * bdim + tid
        var base = Int(src_ptr.unsafe_load(gid))
        var acc: Int = 0
        for k in range(iters):
            var coord = bid * iters + k
            prove(coord >= 0)
            var row = coord // 64
            var col = coord % 64
            acc += row * cols + col + base
        dst_ptr.unsafe_store(gid, Int64(acc))


# ---------------------------------------------------------------------------
# G2: Runtime power-of-2 coordinate unpacking (// d, % d)
#     On NVIDIA GPUs, 64-bit signed div/rem is software-emulated (~40+ PTX insns).
#     With warp-uniform `d > 0 and (d & (d - 1)) == 0` + `prove(coord >= 0)`,
#     LLVM eliminates `div.s64`/`div.u32` completely!
# ---------------------------------------------------------------------------
def gpu_runtime_pow2(
    dst_ptr: Pointer[Int64, MutAnyOrigin],
    n_blocks_arg: Int64,
    d_arg: Int64,
    cols_arg: Int64,
    iters_arg: Int64,
):
    var n_blocks = Int(n_blocks_arg)
    var d = Int(d_arg)
    var cols = Int(cols_arg)
    var iters = Int(iters_arg)
    requires(
        n_blocks >= 0
        and n_blocks <= 65536
        and d > 0
        and d <= 65536
        and (d & (d - 1)) == 0
        and cols > 0
        and cols <= 65536
        and iters >= 0
        and iters <= 4096
    )
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    if bid < n_blocks:
        var gid = bid * bdim + tid
        var acc: Int = 0
        for k in range(iters):
            var coord = bid * iters + k
            prove(coord >= 0)
            var row = coord // d
            var col = coord % d
            acc += row * cols + col + tid
        dst_ptr.unsafe_store(gid, Int64(acc))


# ---------------------------------------------------------------------------
# G3: `vectorize[4]` scalar tail-loop elimination + verified row alignment
#     1 block per row (`r = bid`, warp-uniform), `tid` slices the row into chunks.
# ---------------------------------------------------------------------------
@__allow_legacy_any_origin_fields
def gpu_vec4_tail(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
    a: Float32,
    b: Float32,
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
        # Warp-uniform! Z3 proves 16-byte row alignment across dynamic `r * cols`.
        prove_aligned[16](d_row)
        prove_aligned[16](s_row)

        if tid == 0:
            def body[width: Int](c: Int) {imm d_row, imm s_row, imm a, imm b}:
                var v = s_row.unsafe_load[width=width](c)
                d_row.unsafe_store(c, v * a + b)

            vectorize[4](cols, body)


# ---------------------------------------------------------------------------
# G4: Coalesced `requires_aligned[16]` + `prove_aligned[16]` -> `ld.global.v4.b32`
#     1 block per row (`r = bid`, warp-uniform); threads stride by `bdim * 4`
#     so adjacent threads issue coalesced 128-bit global memory transactions.
# ---------------------------------------------------------------------------
def gpu_align16_vec4(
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
        prove_aligned[16](d_row)
        prove_aligned[16](s_row)

        var step = bdim * 4
        var c = tid * 4
        while c < cols:
            var v = s_row.unsafe_load[width=4](c)
            d_row.unsafe_store(c, v * scale + Float32(1.0))
            c += step


# ---------------------------------------------------------------------------
# G5: `requires_disjoint` (`["separate_storage"]`) -> LICM global load hoisting
#     1 block per row (`r = bid`), coalesced thread stride across `cols`.
#     Hoists invariant `param_ptr[0..1]` out of the store loop.
# ---------------------------------------------------------------------------
def gpu_disjoint_hoist(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_ptr: Pointer[Float32, MutAnyOrigin],
    param_ptr: Pointer[Float32, MutAnyOrigin],
    rows_arg: Int64,
    cols_arg: Int64,
):
    var rows = Int(rows_arg)
    var cols = Int(cols_arg)
    requires(rows >= 0 and rows <= 65536 and cols >= 0 and cols <= 65536)
    requires_disjoint(dst_ptr, param_ptr)
    requires_disjoint(dst_ptr, src_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var r = bid
    if r < rows:
        var base = r * cols
        var c = tid
        while c < cols:
            var alpha = param_ptr.unsafe_load(0)
            var beta = param_ptr.unsafe_load(1)
            var x = src_ptr.unsafe_load(base + c)
            dst_ptr.unsafe_store(base + c, x * alpha + beta)
            c += bdim


# ---------------------------------------------------------------------------
# G5b: `requires_disjoint` (`["separate_storage"]`) on an iterative store loop
#      Without disjointness, LLVM must reload `param_ptr[0..3]` AND keep
#      `dst_ptr[gid]` stores inside the loop on every iteration. With
#      `requires_disjoint`, NVPTX hoists all 4 loads AND sinks the store!
# ---------------------------------------------------------------------------
def gpu_disjoint_store_hoist(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    param_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
    iters_arg: Int64,
):
    var n = Int(n_arg)
    var iters = Int(iters_arg)
    requires(n >= 0 and n <= 1_000_000 and iters >= 0 and iters <= 4096)
    requires_disjoint(dst_ptr, param_ptr)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var gid = bid * bdim + tid
    if gid < n:
        var x = dst_ptr.unsafe_load(gid)
        for _ in range(iters):
            var a = param_ptr.unsafe_load(0)
            var b = param_ptr.unsafe_load(1)
            var c = param_ptr.unsafe_load(2)
            var d = param_ptr.unsafe_load(3)
            x = x * a + b * c + d
            dst_ptr.unsafe_store(gid, x)


# ---------------------------------------------------------------------------
# G6: Checked dynamic 2D bounds guard elimination (`r * stride + c < cap`)
#     Warp-uniform `prove(row_off >= 0 and row_off + cols <= cap)` lets LLVM
#     eliminate the per-element bounds check inside the inner coalesced loop!
# ---------------------------------------------------------------------------
def gpu_bounds_checked(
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
        prove(row_off >= 0 and row_off + cols <= cap)
        var c = tid
        while c < cols:
            var idx = row_off + c
            if idx >= 0 and idx < cap:
                dst_ptr.unsafe_store(
                    idx, src_ptr.unsafe_load(idx) * Float32(1.5) + Float32(0.25)
                )
            c += bdim


def median_ns(mut samples: List[Int]) -> Int:
    for i in range(1, len(samples)):
        var key = samples[i]
        var j = i - 1
        while j >= 0 and samples[j] > key:
            samples[j + 1] = samples[j]
            j -= 1
        samples[j + 1] = key
    return samples[len(samples) // 2]


def main() raises:
    comptime BLOCK = 256
    comptime TRIALS = 9
    comptime REPS = 25

    with DeviceContext() as ctx:
        # --- G1 & G2: 1024 blocks x 256 threads x 256 iters ---
        var n_blocks: Int64 = 1024
        var n_int = Int(n_blocks) * BLOCK
        var d_i_src = ctx.enqueue_create_buffer[DType.int64](n_int)
        var d_i_dst = ctx.enqueue_create_buffer[DType.int64](n_int)
        var h_i_src = ctx.enqueue_create_host_buffer[DType.int64](n_int)
        var h_i_dst = ctx.enqueue_create_host_buffer[DType.int64](n_int)
        ctx.synchronize()
        for i in range(n_int):
            h_i_src[i] = Int64(i % 97)
        ctx.enqueue_copy(d_i_src, h_i_src)
        ctx.synchronize()

        var cols_g: Int64 = 128
        var iters_g: Int64 = 256
        var d_pow2: Int64 = 64

        # G1
        ctx.enqueue_function[gpu_div_mod_const](
            d_i_dst.unsafe_ptr(), d_i_src.unsafe_ptr(), n_blocks, cols_g, iters_g,
            grid_dim=Int(n_blocks), block_dim=BLOCK,
        )
        ctx.synchronize()
        var s_g1 = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_div_mod_const](
                    d_i_dst.unsafe_ptr(), d_i_src.unsafe_ptr(), n_blocks, cols_g, iters_g,
                    grid_dim=Int(n_blocks), block_dim=BLOCK,
                )
            ctx.synchronize()
            s_g1.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_i_dst, d_i_dst)
        ctx.synchronize()
        print("TIME_US gpu_div_mod_const=", Float64(median_ns(s_g1)) / (1e3 * REPS), "chk=", h_i_dst[17])

        # G2
        ctx.enqueue_function[gpu_runtime_pow2](
            d_i_dst.unsafe_ptr(), n_blocks, d_pow2, cols_g, iters_g,
            grid_dim=Int(n_blocks), block_dim=BLOCK,
        )
        ctx.synchronize()
        var s_g2 = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_runtime_pow2](
                    d_i_dst.unsafe_ptr(), n_blocks, d_pow2, cols_g, iters_g,
                    grid_dim=Int(n_blocks), block_dim=BLOCK,
                )
            ctx.synchronize()
            s_g2.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_i_dst, d_i_dst)
        ctx.synchronize()
        print("TIME_US gpu_runtime_pow2=", Float64(median_ns(s_g2)) / (1e3 * REPS), "chk=", h_i_dst[17])

        # --- G3, G4, G5, G6: 8192 rows x 4096 cols (33.5M float32 = 134 MB) ---
        var rows: Int64 = 8192
        var cols: Int64 = 4096
        var total = Int(rows * cols)
        var d_f_src = ctx.enqueue_create_buffer[DType.float32](total)
        var d_f_dst = ctx.enqueue_create_buffer[DType.float32](total)
        var d_f_param = ctx.enqueue_create_buffer[DType.float32](16)
        var h_f_src = ctx.enqueue_create_host_buffer[DType.float32](total)
        var h_f_dst = ctx.enqueue_create_host_buffer[DType.float32](total)
        var h_f_param = ctx.enqueue_create_host_buffer[DType.float32](16)
        ctx.synchronize()
        for i in range(total):
            h_f_src[i] = Float32(i % 29) * 0.1
        h_f_param[0] = Float32(1.75)
        h_f_param[1] = Float32(0.25)
        ctx.enqueue_copy(d_f_src, h_f_src)
        ctx.enqueue_copy(d_f_param, h_f_param)
        ctx.synchronize()

        # G3 (1 block per row, 1 thread vectorizes row)
        var rows_v3: Int64 = 2048
        ctx.enqueue_function[gpu_vec4_tail](
            d_f_dst.unsafe_ptr(), d_f_src.unsafe_ptr(), rows_v3, cols, Float32(1.75), Float32(0.25),
            grid_dim=Int(rows_v3), block_dim=32,
        )
        ctx.synchronize()
        var s_g3 = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_vec4_tail](
                    d_f_dst.unsafe_ptr(), d_f_src.unsafe_ptr(), rows_v3, cols, Float32(1.75), Float32(0.25),
                    grid_dim=Int(rows_v3), block_dim=32,
                )
            ctx.synchronize()
            s_g3.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_f_dst, d_f_dst)
        ctx.synchronize()
        print("TIME_US gpu_vec4_tail=", Float64(median_ns(s_g3)) / (1e3 * REPS), "chk=", h_f_dst[17])

        # G4 (coalesced 128-bit v4 loads/stores across 33.5M floats)
        ctx.enqueue_function[gpu_align16_vec4](
            d_f_dst.unsafe_ptr(), d_f_src.unsafe_ptr(), rows, cols, Float32(2.0),
            grid_dim=Int(rows), block_dim=BLOCK,
        )
        ctx.synchronize()
        var s_g4 = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_align16_vec4](
                    d_f_dst.unsafe_ptr(), d_f_src.unsafe_ptr(), rows, cols, Float32(2.0),
                    grid_dim=Int(rows), block_dim=BLOCK,
                )
            ctx.synchronize()
            s_g4.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_f_dst, d_f_dst)
        ctx.synchronize()
        print("TIME_US gpu_align16_vec4=", Float64(median_ns(s_g4)) / (1e3 * REPS), "chk=", h_f_dst[17])

        # G5 (coalesced disjoint LICM load hoisting across 33.5M floats)
        ctx.enqueue_function[gpu_disjoint_hoist](
            d_f_dst.unsafe_ptr(), d_f_src.unsafe_ptr(), d_f_param.unsafe_ptr(), rows, cols,
            grid_dim=Int(rows), block_dim=BLOCK,
        )
        ctx.synchronize()
        var s_g5 = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_disjoint_hoist](
                    d_f_dst.unsafe_ptr(), d_f_src.unsafe_ptr(), d_f_param.unsafe_ptr(), rows, cols,
                    grid_dim=Int(rows), block_dim=BLOCK,
                )
            ctx.synchronize()
            s_g5.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_f_dst, d_f_dst)
        ctx.synchronize()
        print("TIME_US gpu_disjoint_hoist=", Float64(median_ns(s_g5)) / (1e3 * REPS), "chk=", h_f_dst[17])

        # G5b (disjoint LICM + store sinking in iterative store loop)
        var n_5b: Int64 = 65536
        var d_5b = ctx.enqueue_create_buffer[DType.float32](Int(n_5b))
        var h_5b = ctx.enqueue_create_host_buffer[DType.float32](Int(n_5b))
        h_f_param[0] = Float32(0.999)
        h_f_param[1] = Float32(0.001)
        h_f_param[2] = Float32(0.5)
        h_f_param[3] = Float32(0.0005)
        ctx.synchronize()
        for i in range(Int(n_5b)):
            h_5b[i] = Float32(i % 13) * 0.1
        ctx.enqueue_copy(d_5b, h_5b)
        ctx.enqueue_copy(d_f_param, h_f_param)
        ctx.synchronize()
        ctx.enqueue_function[gpu_disjoint_store_hoist](
            d_5b.unsafe_ptr(), d_f_param.unsafe_ptr(), n_5b, Int64(256),
            grid_dim=256, block_dim=BLOCK,
        )
        ctx.synchronize()
        var s_g5b = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_disjoint_store_hoist](
                    d_5b.unsafe_ptr(), d_f_param.unsafe_ptr(), n_5b, Int64(256),
                    grid_dim=256, block_dim=BLOCK,
                )
            ctx.synchronize()
            s_g5b.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_5b, d_5b)
        ctx.synchronize()
        print("TIME_US gpu_disjoint_store_hoist=", Float64(median_ns(s_g5b)) / (1e3 * REPS), "chk=", h_5b[17])

        # G6 (coalesced dynamic 2D bounds guard elimination across 33.5M floats)
        ctx.enqueue_function[gpu_bounds_checked](
            d_f_dst.unsafe_ptr(), d_f_src.unsafe_ptr(), rows, cols, cols, Int64(total),
            grid_dim=Int(rows), block_dim=BLOCK,
        )
        ctx.synchronize()
        var s_g6 = List[Int]()
        for _ in range(TRIALS):
            var t0 = perf_counter_ns()
            for _ in range(REPS):
                ctx.enqueue_function[gpu_bounds_checked](
                    d_f_dst.unsafe_ptr(), d_f_src.unsafe_ptr(), rows, cols, cols, Int64(total),
                    grid_dim=Int(rows), block_dim=BLOCK,
                )
            ctx.synchronize()
            s_g6.append(perf_counter_ns() - t0)
        ctx.enqueue_copy(h_f_dst, d_f_dst)
        ctx.synchronize()
        print("TIME_US gpu_bounds_checked=", Float64(median_ns(s_g6)) / (1e3 * REPS), "chk=", h_f_dst[17])
