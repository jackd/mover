"""Zero-dependency `--comments` fixture for F13 sound float preconditions and `nnan`/`ninf`."""

from std.memory import Pointer


@export("fn_fp_preconditions_basic")
@no_inline
def fn_fp_preconditions_basic(
    out_p: Pointer[Float32, MutAnyOrigin],
    x: Float32,
    eps: Float32,
    s: Float32,
) abi("C") -> Float32:
    # @requires_isfinite(x)
    # @requires_positive(eps)
    # @requires_nonneg(s)
    # @prove_isfinite(x)
    # @prove_positive(eps)
    # @prove_nonneg(s)
    # @prove_nonneg(eps)
    var y = x + eps + s
    out_p.unsafe_store(0, y)
    return y


@export("fn_fp_natural_gt_zero_and_isfinite")
@no_inline
def fn_fp_natural_gt_zero_and_isfinite(
    out_p: Pointer[Float32, MutAnyOrigin],
    eps: Float32,
) abi("C") -> Float32:
    # @requires_isfinite(eps)
    # @requires(eps > 0.0)
    # @prove_positive(eps)
    var inv = Float32(1.0) / eps
    out_p.unsafe_store(0, inv)
    return inv


@export("fn_fp_non_overflowing_ops")
@no_inline
def fn_fp_non_overflowing_ops(
    out_p: Pointer[Float32, MutAnyOrigin],
    x: Float32,
    y: Float32,
) abi("C") -> Int:
    # @requires_isfinite(x)
    # @requires_isfinite(y)
    # @prove_isfinite(x)
    # @prove_isfinite(y)
    var neg_x = -x
    var is_lt = x < y
    var chosen = neg_x if is_lt else y
    out_p.unsafe_store(0, chosen)
    return 1 if is_lt else 0


@export("fn_fp_pointer_scale")
@no_inline
def fn_fp_pointer_scale(
    a: Pointer[Float32, MutAnyOrigin],
    out_p: Pointer[Float32, MutAnyOrigin],
    n: Int,
    scale: Float32,
) abi("C") -> Int:
    # @requires(n >= 4 and n <= 1024 and n % 4 == 0)
    # @requires_aligned[16](a)
    # @requires_aligned[16](out_p)
    # @requires_disjoint(a, out_p)
    # @requires_isfinite(a)
    # @requires_positive(scale)
    for i in range(n):
        # @invariant(i >= 0 and i <= n)
        out_p.unsafe_store(i, a.unsafe_load(i) * scale + Float32(0.5))
    return n


def main():
    var a = List[Float32](length=16, fill=Float32(2.0))
    var out_buf = List[Float32](length=16, fill=Float32(0.0))
    var pa = a.unsafe_ptr()
    var po = out_buf.unsafe_ptr()
    # @axiom_aligned[16, "host input aligned"](pa)
    # @axiom_aligned[16, "host output aligned"](po)
    # @axiom_disjoint["distinct host buffers"](pa, po)
    # @axiom_isfinite["host input finite"](pa)
    var r1 = fn_fp_preconditions_basic(po, Float32(2.0), Float32(0.5), Float32(1.0))
    var r2 = fn_fp_natural_gt_zero_and_isfinite(po, Float32(0.5))
    var r3 = fn_fp_non_overflowing_ops(po, Float32(1.0), Float32(4.0))
    var r4 = fn_fp_pointer_scale(pa, po, 8, Float32(0.5))
    print("T1_F13_OK", Int(r1 * Float32(2.0)), Int(r2), r3, r4, Int(out_buf[0] * Float32(2.0)))
