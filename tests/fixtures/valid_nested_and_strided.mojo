from mover import prove, requires


@no_inline
def mat2d_index_bounds(
    buf: Span[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    stride: Int,
) -> Float32:
    requires(
        rows >= 0
        and cols >= 0
        and cols <= stride
        and rows <= 1_000_000
        and stride <= 1_000_000
        and rows * stride <= len(buf)
        and len(buf) <= 1_000_000_000_000
    )
    var acc: Float32 = 0.0
    for r in range(rows):
        for c in range(cols):
            var off = r * stride + c
            prove(off >= 0 and off < len(buf))
            acc += buf[off]
    return acc


@no_inline
def strided_vec_loop(
    buf: Span[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n >= 0 and n <= len(buf) and n % 4 == 0)
    var i = 0
    while i < n:
        prove(i >= 0 and i % 4 == 0 and i + 4 <= len(buf))
        buf.unsafe_ptr().unsafe_store(
            i, buf.unsafe_ptr().unsafe_load[width=4](i) * 2.0
        )
        i += 4


def main():
    var xs = List[Float32](length=32, fill=1.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=xs.unsafe_ptr(), length=32)
    strided_vec_loop(sp, 32)
    print(mat2d_index_bounds(sp, 4, 8, 8))
