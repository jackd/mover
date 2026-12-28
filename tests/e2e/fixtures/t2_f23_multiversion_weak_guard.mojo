"""Tier 2 F23 fixture: weakened 8-byte alignment guard failing 16-byte verified_store."""

from std.memory import Pointer, stack_allocation
from mover import verified_div_pow2, verified_load, verified_store


@no_inline
def scale_2d_weak_guard(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    scale: Float32,
):
    if rows <= 0 or cols <= 0 or rows > 4096 or cols > 4096:
        return
    # Weakened guard: out_ptr only checked % 8 == 0, NOT % 16 == 0!
    if Int(out_ptr) % 8 == 0 and Int(in_ptr) % 16 == 0 and cols % 4 == 0:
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
    var src = stack_allocation[16, Float32, alignment=16]()
    var dst = stack_allocation[16, Float32, alignment=16]()
    scale_2d_weak_guard(dst, src, 2, 8, Float32(2.0))
