"""Tier 2 F31 soundness traps: unaligned 16B offset vs 128B align & impure/looping helper."""

from std.memory import Pointer


@no_inline
def _impure_loop_shift(
    base: Pointer[Float32, MutAnyOrigin],
    steps: Int,
) -> Pointer[Float32, MutAnyOrigin]:
    var cur = base
    for i in range(steps):
        cur.unsafe_store(0, Float32(i))
        cur = cur.unsafe_offset(1)
    return cur


@export("fn_unaligned_16b_offset_fail")
@no_inline
def fn_unaligned_16b_offset_fail(
    base: Pointer[Float32, MutAnyOrigin],
) abi("C") -> Float32:
    # @requires_aligned[16](base)
    var shifted = base.unsafe_offset(4)  # +16 bytes: aligned to 16B, NOT guaranteed 128B
    # @prove_aligned[128](shifted)
    return shifted.unsafe_load(0)


@export("fn_impure_helper_summary_fail")
@no_inline
def fn_impure_helper_summary_fail(
    base: Pointer[Float32, MutAnyOrigin],
    steps: Int,
) abi("C") -> Float32:
    # @requires(steps >= 1 and steps <= 4)
    # @requires_aligned[16](base)
    var moved = _impure_loop_shift(base, steps)
    # @prove_aligned[16](moved)
    return moved.unsafe_load(0)


def main():
    var buf = List[Float32](length=32, fill=Float32(1.0))
    var p = buf.unsafe_ptr()
    # @axiom_aligned[16, "host buf aligned"](p)
    _ = fn_unaligned_16b_offset_fail(p)
    _ = fn_impure_helper_summary_fail(p, 2)
