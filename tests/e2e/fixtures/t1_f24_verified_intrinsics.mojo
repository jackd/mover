"""Tier 1 F24 fixture: verified_inbounds_load/store (Span & Pointer) and verified_unreachable."""

from std.memory import Pointer
from mover import (
    requires,
    verified_inbounds_load,
    verified_inbounds_store,
    verified_unreachable,
)


@no_inline
def fn_span_inbounds_copy(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    n: Int,
) -> Float32:
    requires(n > 0 and n <= 1024 and n <= len(dst) and n <= len(src))
    var acc = Float32(0.0)
    for i in range(n):
        var v = verified_inbounds_load(src, i)
        verified_inbounds_store(dst, i, v + Float32(1.0))
        acc += v
    return acc


@no_inline
def fn_ptr_len_inbounds_and_unreachable(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
    idx: Int,
) -> Float32:
    requires(n > 0 and n <= 1024 and idx >= 0 and idx < n)
    if idx < 0 or idx >= n:
        verified_unreachable()
        return Float32(-1.0)
    var v = verified_inbounds_load(src, n, idx)
    verified_inbounds_store(dst, n, idx, v * Float32(2.0))
    return v * Float32(2.0)


def main():
    var src_list = List[Float32](length=16, fill=Float32(3.0))
    var dst_list = List[Float32](length=16, fill=Float32(0.0))
    var src_span = Span[Float32, MutAnyOrigin](
        unsafe_ptr=src_list.unsafe_ptr(), length=16
    )
    var dst_span = Span[Float32, MutAnyOrigin](
        unsafe_ptr=dst_list.unsafe_ptr(), length=16
    )
    var s1 = fn_span_inbounds_copy(dst_span, src_span, 16)
    var s2 = fn_ptr_len_inbounds_and_unreachable(
        dst_list.unsafe_ptr(), src_list.unsafe_ptr(), 16, 4
    )
    print("F24_OK", Int(s1), Int(s2), Int(dst_list[0]), Int(dst_list[4]))
