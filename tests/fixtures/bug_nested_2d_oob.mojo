from mover import prove, requires


@no_inline
def buggy_mat2d(
    buf: Span[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    stride: Int,
) -> Float32:
    # Bug: allows cols > stride (cols <= stride + 1), so off = r*stride + c
    # can exceed rows*stride <= len(buf) on the last row!
    requires(
        rows >= 0
        and cols >= 0
        and cols <= stride + 1
        and rows <= 1024
        and stride <= 1024
        and rows * stride <= len(buf)
        and len(buf) <= 1_000_000_000
    )
    var acc: Float32 = 0.0
    for r in range(rows):
        for c in range(cols):
            var off = r * stride + c
            prove(off >= 0 and off < len(buf))
            acc += buf[off]
    return acc


def main():
    var xs = List[Float32](length=16, fill=1.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=xs.unsafe_ptr(), length=16)
    print(buggy_mat2d(sp, 4, 4, 4))
