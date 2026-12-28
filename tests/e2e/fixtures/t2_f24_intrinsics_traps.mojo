"""Tier 2 F24 fixture: OOB verified_inbounds_load and reachable verified_unreachable traps."""

from mover import (
    requires,
    verified_inbounds_load,
    verified_unreachable,
)


@no_inline
def fn_oob_span_load(src: Span[Float32, MutAnyOrigin], n: Int) -> Float32:
    requires(n > 0 and n <= len(src))
    # Off-by-one OOB: index n == len(src) is out of bounds!
    return verified_inbounds_load(src, n)


@no_inline
def fn_reachable_unreachable(x: Int) -> Int:
    requires(x >= 0 and x <= 10)
    if x == 5:
        verified_unreachable()
        return -1
    return x


def main():
    var data = List[Float32](length=8, fill=Float32(1.0))
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=data.unsafe_ptr(), length=8)
    _ = fn_oob_span_load(sp, 4)
    _ = fn_reachable_unreachable(2)
