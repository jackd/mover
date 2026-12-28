"""Tier 2 F30 soundness traps: unannotated BF16/FP16 finiteness & no-ninf on fadd/fmul."""

from std.memory import Pointer


@export("bf16_unannotated_fail")
@no_inline
def bf16_unannotated_fail(
    out_p: Pointer[BFloat16, MutAnyOrigin],
    x: BFloat16,
    y: BFloat16,
) abi("C") -> BFloat16:
    # @prove_isfinite(x)
    var s = x + y
    out_p.unsafe_store(0, s)
    return s


@export("bf16_fadd_fmul_no_ninf")
@no_inline
def bf16_fadd_fmul_no_ninf(
    out_p: Pointer[BFloat16, MutAnyOrigin],
    a: BFloat16,
    b: BFloat16,
) abi("C") -> BFloat16:
    # @requires_isfinite(a)
    # @requires_isfinite(b)
    # @prove_isfinite(a)
    # @prove_isfinite(b)
    var s = a + b
    var p = a * b
    var r = s + p
    out_p.unsafe_store(0, r)
    return r


@export("fp16_fadd_fmul_no_ninf")
@no_inline
def fp16_fadd_fmul_no_ninf(
    out_p: Pointer[Float16, MutAnyOrigin],
    a: Float16,
    b: Float16,
) abi("C") -> Float16:
    # @requires_isfinite(a)
    # @requires_isfinite(b)
    # @prove_isfinite(a)
    # @prove_isfinite(b)
    var r = (a + b) * a
    out_p.unsafe_store(0, r)
    return r


def main():
    var bf = List[BFloat16](length=4, fill=BFloat16(1.0))
    var fp = List[Float16](length=4, fill=Float16(1.0))
    _ = bf16_unannotated_fail(bf.unsafe_ptr(), BFloat16(1.0), BFloat16(2.0))
    _ = bf16_fadd_fmul_no_ninf(bf.unsafe_ptr(), BFloat16(1.0), BFloat16(2.0))
    _ = fp16_fadd_fmul_no_ninf(fp.unsafe_ptr(), Float16(1.0), Float16(2.0))
