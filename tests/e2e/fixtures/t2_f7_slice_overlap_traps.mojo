"""Tier 2 F7/F8/F9 fixture: overlapping sub-slices rejected while zero-length empty slices prove vacuously."""

from mover import prove_disjoint_slices, requires


@no_inline
def fn_overlap_0_16_and_15_31(buf: Span[Float32, MutAnyOrigin]):
    requires(len(buf) >= 32)
    var p = buf.unsafe_ptr()
    var s1 = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=16)
    var s2 = Span[Float32, MutAnyOrigin](unsafe_ptr=p.unsafe_offset(15), length=16)
    prove_disjoint_slices(s1, s2)


@no_inline
def fn_symbolic_overlap_d_minus_1(buf: Span[Float32, MutAnyOrigin], d: Int):
    requires(d >= 1 and d <= 4096 and 2 * d <= len(buf))
    var p = buf.unsafe_ptr()
    var s1 = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=d)
    var s2 = Span[Float32, MutAnyOrigin](unsafe_ptr=p.unsafe_offset(d - 1), length=d)
    prove_disjoint_slices(s1, s2)


@no_inline
def fn_empty_slice_vacuous(buf: Span[Float32, MutAnyOrigin]):
    requires(len(buf) >= 4)
    var p = buf.unsafe_ptr()
    var s1 = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=0)
    var s2 = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=0)
    prove_disjoint_slices(s1, s2)


def main():
    var a = List[Float32](length=32, fill=Float32(1.0))
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=a.unsafe_ptr(), length=32)
    fn_overlap_0_16_and_15_31(sp)
    fn_symbolic_overlap_d_minus_1(sp, 8)
    fn_empty_slice_vacuous(sp)
