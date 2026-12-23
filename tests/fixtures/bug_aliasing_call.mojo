from mover import requires_disjoint


@no_inline
def needs_disjoint(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
):
    requires_disjoint(dst, src)


@no_inline
def buggy_self_alias(buf: Span[Float32, MutAnyOrigin]):
    # Bug: passing the same buffer for both `dst` and `src` violates disjointness!
    needs_disjoint(buf, buf)


def main():
    var xs = List[Float32](length=8, fill=1.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=xs.unsafe_ptr(), length=8)
    buggy_self_alias(sp)
