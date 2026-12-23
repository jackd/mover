"""SPMD GPU kernel model exercising gpu_launch_bounds and warp-divergence lint."""

from mover import gpu_launch_bounds, prove, requires


@no_inline
def spmd_scale_uniform_and_divergent(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
    tid: Int,
    bid: Int,
    bdim: Int,
    gdim: Int,
):
    # Warp-uniform precondition: should produce ZERO divergence warnings!
    requires(n >= 0 and n <= len(dst) and n <= len(src) and n % 4 == 0)
    gpu_launch_bounds(tid, bid, bdim, gdim)

    var gid = bid * bdim + tid
    if gid < n:
        # Proved from gpu_launch_bounds (bid >= 0, bdim >= 1, tid >= 0) + gid < n!
        # Also triggers `[WARN: DIVERGENT_ASSUME]` because it's inside `if gid < n`!
        prove(gid >= 0 and gid < len(dst) and gid < len(src))
        dst[gid] = src[gid] * 2.0


def main():
    var src = List[Float32](length=64, fill=1.5)
    var dst = List[Float32](length=64, fill=0.0)
    var src_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=src.unsafe_ptr(), length=64)
    var dst_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=dst.unsafe_ptr(), length=64)
    spmd_scale_uniform_and_divergent(dst_sp, src_sp, 64, 3, 1, 32, 2)
    print(dst[35])
