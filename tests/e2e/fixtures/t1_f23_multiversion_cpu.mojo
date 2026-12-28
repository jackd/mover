"""Tier 1 F23 CPU fixture: zero-axiom runtime fast-path multi-versioning + parity harness."""

from std.memory import Pointer, stack_allocation
from mover import verified_div_pow2, verified_load, verified_store


@no_inline
def scale_2d_multiversion(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    scale: Float32,
):
    if rows <= 0 or cols <= 0 or rows > 4096 or cols > 4096:
        return
    if Int(out_ptr) % 16 == 0 and Int(in_ptr) % 16 == 0 and cols % 4 == 0:
        var vecs = verified_div_pow2[4](cols)
        for r in range(rows):
            var row_off = r * cols
            for v in range(vecs):
                var off = row_off + v * 4
                var x = verified_load[4, 16](in_ptr, off)
                verified_store[4, 16](out_ptr, off, x * scale)
    else:
        for r in range(rows):
            var row_off = r * cols
            for c in range(cols):
                var off = row_off + c
                out_ptr[off] = in_ptr[off] * scale


def main():
    var src = stack_allocation[32, Float32, alignment=16]()
    var dst = stack_allocation[32, Float32, alignment=16]()
    for i in range(32):
        src[i] = Float32(i + 1)
        dst[i] = Float32(0.0)

    # Case 1: Aligned + cols % 4 == 0 -> fast path (2 x 8)
    scale_2d_multiversion(dst, src, 2, 8, Float32(2.0))
    var s_fast = Float32(0.0)
    for i in range(16):
        s_fast += dst[i]

    # Case 2: Unaligned pointer (+1 float = +4B) -> fallback path (2 x 8)
    scale_2d_multiversion(
        dst.unsafe_offset(1), src.unsafe_offset(1), 2, 8, Float32(2.0)
    )
    var s_unaligned = Float32(0.0)
    for i in range(16):
        s_unaligned += dst[i + 1]

    # Case 3: Aligned pointer + odd cols=5 -> fallback path (2 x 5)
    scale_2d_multiversion(dst, src, 2, 5, Float32(3.0))
    var s_odd = Float32(0.0)
    for i in range(10):
        s_odd += dst[i]

    print("MV_OK", Int(s_fast), Int(s_unaligned), Int(s_odd))
