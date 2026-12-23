"""Zero-axiom sub-slice disjointness verification (SwiGLU gate/up split)."""

from mover import prove_disjoint_slices, requires, requires_disjoint_slices


@no_inline
def swiglu_pair(
    gate: Span[Float32, MutAnyOrigin],
    up: Span[Float32, MutAnyOrigin],
    d: Int,
):
    requires(d >= 0 and d <= len(gate) and d <= len(up))
    requires_disjoint_slices(gate, up)
    for i in range(d):
        gate[i] = gate[i] * up[i]


@no_inline
def split_and_run_swiglu(
    fused: Span[Float32, MutAnyOrigin],
    d: Int,
):
    if d < 0 or d > 1_000_000 or 2 * d > len(fused):
        return
    var p = fused.unsafe_ptr()
    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=d)
    var up = Span[Float32, MutAnyOrigin](
        unsafe_ptr=p.unsafe_offset(d), length=d
    )
    prove_disjoint_slices(gate, up)
    swiglu_pair(gate, up, d)


def main():
    var buf = List[Float32](length=16, fill=2.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=buf.unsafe_ptr(), length=16)
    split_and_run_swiglu(sp, 8)
    print(buf[0])
