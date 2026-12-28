"""Tier 1 F25 `--comments` fixture: signature-level result and body-level ensures_*."""

from std.memory import Pointer


# @requires_aligned[16](p)
# @requires(k >= 0 and k <= 128)
# @ensures_aligned[16](result)
@no_inline
def c_aligned_ptr(
    p: Pointer[Float32, MutAnyOrigin],
    k: Int,
) -> Pointer[Float32, MutAnyOrigin]:
    return p.unsafe_offset(k * 4)


# @requires(n > 0)
# @ensures_positive(result)
@no_inline
def c_make_positive(n: Int) -> Float32:
    return Float32(n)


@no_inline
def c_fill_finite(
    out_p: Pointer[Float32, MutAnyOrigin],
    in_p: Pointer[Float32, MutAnyOrigin],
    n: Int,
):
    # @requires(n > 0 and n <= 32)
    # @requires_isfinite(out_p)
    # @requires_isfinite(in_p)
    for i in range(n):
        out_p.unsafe_store(i, in_p.unsafe_load(i))
    # @ensures_isfinite(out_p)


@export("fn_comments_caller")
@no_inline
def fn_comments_caller(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C") -> Float32:
    # @requires_aligned[16](a)
    # @requires_isfinite(a)
    # @requires_isfinite(b)
    # @requires(n > 0)
    var q = c_aligned_ptr(a, 1)
    # @prove_aligned[16](q)
    var pos = c_make_positive(n)
    # @prove_positive(pos)
    c_fill_finite(b, a, 8)
    # @prove_isfinite(b)
    return pos + b.unsafe_load(0)


def main():
    var a = List[Float32](length=16, fill=Float32(1.0))
    var b = List[Float32](length=16, fill=Float32(0.0))
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    # @axiom_aligned[16, "host aligned"](pa)
    # @axiom_isfinite["host finite"](pa)
    # @axiom_isfinite["host finite out"](pb)
    var r = fn_comments_caller(pa, pb, 2)
    print("F25_COMMENTS_OK", Int(r))
