"""Buggy overlapping sub-slice split (off-by-one overlap caught by Z3)."""

from mover import prove_disjoint_slices


@no_inline
def buggy_overlap_split(
    fused: Span[Float32, MutAnyOrigin],
    d: Int,
):
    if d <= 0 or d > 1_000_000 or 2 * d > len(fused):
        return
    var p = fused.unsafe_ptr()
    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=d)
    # Bug: starts at `d - 1` instead of `d`, overlapping `gate[d - 1]`!
    var up = Span[Float32, MutAnyOrigin](
        unsafe_ptr=p.unsafe_offset(d - 1), length=d
    )
    prove_disjoint_slices(gate, up)


def main():
    var buf = List[Float32](length=16, fill=1.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=buf.unsafe_ptr(), length=16)
    buggy_overlap_split(sp, 8)
