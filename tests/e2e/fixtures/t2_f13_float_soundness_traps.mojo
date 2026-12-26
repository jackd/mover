"""Zero-dependency `--comments` fixture for F13 negative/soundness lowering controls."""

from std.memory import Pointer


@export("fn_unconstrained_fp_ops")
@no_inline
def fn_unconstrained_fp_ops(
    out_p: Pointer[Float32, MutAnyOrigin],
    a: Float32,
    b: Float32,
) abi("C") -> Float32:
    # Intentionally NO requires_isfinite / requires_positive / requires_nonneg:
    # mover MUST NOT inject `nnan` or `ninf` on any FP instruction here.
    var s = a + b
    var p = a * b
    var q = a / b
    var neg_a = -a
    var chosen = neg_a if a < b else b
    var total = s + p + q + chosen
    out_p.unsafe_store(0, total)
    return total


@export("fn_finite_overflowing_fp_ops")
@no_inline
def fn_finite_overflowing_fp_ops(
    out_p: Pointer[Float32, MutAnyOrigin],
    a: Float32,
    b: Float32,
    pos: Float32,
) abi("C") -> Float32:
    # Even with finite operands, fadd/fmul/fdiv can overflow to +-inf;
    # mover MUST NOT inject `ninf` on fadd, fmul, or fdiv.
    # @requires_isfinite(a)
    # @requires_isfinite(b)
    # @requires_positive(pos)
    var s = a + b
    var p = a * b
    var q = a / pos
    var total = s + p + q
    out_p.unsafe_store(0, total)
    return total


def main():
    var out_buf = List[Float32](length=4, fill=Float32(0.0))
    var po = out_buf.unsafe_ptr()
    var r1 = fn_unconstrained_fp_ops(po, Float32(2.0), Float32(0.5))
    var r2 = fn_finite_overflowing_fp_ops(po, Float32(2.0), Float32(4.0), Float32(0.5))
    print("T2_F13_OK", Int(r1), Int(r2))
