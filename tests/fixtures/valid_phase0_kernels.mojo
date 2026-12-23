"""Phase 0 kernels annotated with pure-Mojo mover contracts for end-to-end verification."""

from std.algorithm import vectorize
from mover import axiom, prove, requires


@no_inline
def kernel_span_scale(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n >= 0 and n <= len(dst) and n <= len(src))
    for i in range(n):
        prove(i >= 0 and i < len(dst) and i < len(src))
        dst[i] = src[i] * 2.0 + 1.0


@no_inline
@__allow_legacy_any_origin_fields
def kernel_vec_affine(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n >= 0 and n % 4 == 0)
    var d = dst.unsafe_ptr()
    var s = src.unsafe_ptr()

    def body[width: Int](i: Int) {imm d, imm s}:
        var v = s.unsafe_load[width=width](i)
        d.unsafe_store(i, v * 2.0 + 1.0)

    vectorize[4](n, body)


@no_inline
def kernel_runtime_pow2_div(x: Int, d: Int) -> Int:
    requires(x >= 0 and d > 0 and (d & (d - 1)) == 0)
    return x // d + x % d


@no_inline
def launch_kernels(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
    x: Int,
    d: Int,
) -> Int:
    if n < 0 or n > len(dst) or n > len(src) or n % 4 != 0:
        return 0
    kernel_span_scale(dst, src, n)
    kernel_vec_affine(dst, src, n)

    axiom["runtime tile size is positive power of two"](
        d > 0 and (d & (d - 1)) == 0
    )
    if x < 0:
        return 0
    return kernel_runtime_pow2_div(x, d)


def main():
    var src = List[Float32](length=16, fill=2.0)
    var dst = List[Float32](length=16, fill=0.0)
    var src_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=src.unsafe_ptr(), length=16
    )
    var dst_sp = Span[Float32, MutAnyOrigin](
        unsafe_ptr=dst.unsafe_ptr(), length=16
    )
    var r = launch_kernels(dst_sp, src_sp, 16, 130, 64)
    print(r, dst[0])
