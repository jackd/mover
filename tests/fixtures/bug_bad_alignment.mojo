from mover import prove_aligned, requires, requires_aligned


@no_inline
def buggy_step2_align(
    dst: Span[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n >= 0 and n <= len(dst) and n % 2 == 0)
    requires_aligned[16](dst)
    var d = dst.unsafe_ptr()
    var i = 0
    while i < n:
        # Bug: step is 2 Float32s (8 bytes), so d + i is NOT guaranteed 16B aligned!
        prove_aligned[16](d.unsafe_offset(i))
        i += 2


def main():
    var dst = List[Float32](length=8, fill=0.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=dst.unsafe_ptr(), length=8)
    buggy_step2_align(sp, 8)
