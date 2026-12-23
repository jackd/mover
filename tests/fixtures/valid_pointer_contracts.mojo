"""Valid pointer alignment + disjointness contracts lowered to LLVM operand bundles."""

from mover import (
    axiom_aligned,
    axiom_disjoint,
    prove_aligned,
    prove_disjoint,
    requires,
    requires_aligned,
    requires_disjoint,
)


@no_inline
def aligned_scale_kernel(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n >= 0 and n <= len(dst) and n <= len(src) and n % 4 == 0)
    requires_aligned[16](dst)
    requires_aligned[16](src)
    requires_disjoint(dst, src)

    var d = dst.unsafe_ptr()
    var s = src.unsafe_ptr()
    var i = 0
    while i < n:
        var di = d.unsafe_offset(i)
        var si = s.unsafe_offset(i)
        # Proved automatically from 16B base alignment + step-4 Float32 offset!
        prove_aligned[16](di)
        prove_aligned[16](si)
        prove_disjoint(di, si)
        di.unsafe_store(0, si.unsafe_load[width=4](0) * 2.0 + 1.0)
        i += 4


@no_inline
def launch_aligned_scale(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
):
    if n < 0 or n > len(dst) or n > len(src) or n % 4 != 0:
        return
    axiom_aligned[16, "tensor allocator aligns buffers to 16 bytes"](dst)
    axiom_aligned[16, "tensor allocator aligns buffers to 16 bytes"](src)
    axiom_disjoint["graph planner guarantees distinct input/output buffers"](
        dst, src
    )
    aligned_scale_kernel(dst, src, n)


def main():
    var src = List[Float32](length=16, fill=3.0)
    var dst = List[Float32](length=16, fill=0.0)
    var src_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=src.unsafe_ptr(), length=16
    )
    var dst_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=dst.unsafe_ptr(), length=16
    )
    launch_aligned_scale(dst_sp, src_sp, 16)
    print(dst[0], dst[15])
