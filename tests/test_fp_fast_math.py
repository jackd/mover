"""Unit and adversarial soundness tests for F13 sound float preconditions & nnan/ninf."""

from __future__ import annotations

from pathlib import Path

from mover.fp_analysis import (
    FINITE,
    NO_NAN,
    NONNEG_FINITE,
    NONZERO_FINITE,
    POS_FINITE,
    POS_NO_NAN,
    TOP,
    fp_state_from_const,
    fp_state_satisfies,
    join_fp_state,
    meet_fp_state,
)
from mover.ir_lower import lower_llvm_ir, verify_llvm_ir_syntax
from mover.llvm_parser import parse_llvm_ir
from mover.prover import verify_module
from mover.vir import FCmpInst, FPBinOpInst, FPContractInst, FPUnaryInst, IntrinsicInst


def test_fp_lattice_join_meet_and_constants() -> None:
    assert join_fp_state(POS_FINITE, NONNEG_FINITE) == NONNEG_FINITE
    assert join_fp_state(POS_FINITE, NONZERO_FINITE) == NONZERO_FINITE
    assert join_fp_state(POS_FINITE, FINITE) == FINITE
    assert join_fp_state(FINITE, NO_NAN) == NO_NAN
    assert join_fp_state(FINITE, TOP) == TOP

    assert meet_fp_state(FINITE, POS_NO_NAN) == POS_FINITE
    assert meet_fp_state(NONNEG_FINITE, NONZERO_FINITE) == POS_FINITE

    assert fp_state_satisfies(POS_FINITE, FINITE)
    assert fp_state_satisfies(POS_FINITE, NONNEG_FINITE)
    assert fp_state_satisfies(POS_FINITE, POS_FINITE)
    assert not fp_state_satisfies(NONNEG_FINITE, POS_FINITE)
    assert not fp_state_satisfies(POS_NO_NAN, FINITE)
    assert not fp_state_satisfies(POS_NO_NAN, POS_FINITE)

    assert fp_state_from_const(1.0) == POS_FINITE
    assert fp_state_from_const(0.0) == NONNEG_FINITE
    assert fp_state_from_const(-0.0) == NONNEG_FINITE
    assert fp_state_from_const(-2.5) == NONZERO_FINITE
    assert fp_state_from_const(float("inf")) == POS_NO_NAN
    assert fp_state_from_const(float("nan")) == TOP


def test_parser_float_types_constants_and_instructions() -> None:
    ir = """\
define float @fp_parse_test(float %x, <4 x float> %v, ptr %p) {
entry:
  call void @__mover_requires_isfinite(float %x)
  call void @__mover_axiom_isfinite_ptr_hex_66696e697465(ptr %p)
  %neg = fneg float %x
  %sum = fadd contract float %x, 1.500000e+00
  %mulv = fmul contract <4 x float> %v, splat (float f0x3F800000)
  %cmp = fcmp ogt float %x, 0.000000e+00
  %sq = call float @llvm.sqrt.f32(float %sum)
  %mx = call float @llvm.vector.reduce.fmax.v4f32(<4 x float> %mulv)
  ret float %mx
}
"""
    mod = parse_llvm_ir(ir)
    fn = mod.functions["fp_parse_test"]
    assert fn.params[0].ty.kind == "float" and fn.params[0].ty.bits == 32
    assert fn.params[1].ty.kind == "float" and fn.params[1].ty.vec_lanes == 4
    insts = fn.blocks[0].instructions

    assert isinstance(insts[0], FPContractInst)
    assert insts[0].kind == "requires_isfinite" and not insts[0].is_ptr_elems
    assert isinstance(insts[1], FPContractInst)
    assert insts[1].kind == "axiom_isfinite" and insts[1].is_ptr_elems
    assert insts[1].reason == "finite"
    assert isinstance(insts[2], FPUnaryInst) and insts[2].op == "fneg" and insts[2].ir_line > 0
    assert isinstance(insts[3], FPBinOpInst) and insts[3].op == "fadd"
    assert insts[3].fast_math_flags == ("contract",)
    assert insts[3].rhs.const_float == 1.5
    assert isinstance(insts[4], FPBinOpInst) and insts[4].rhs.const_float == 1.0
    assert isinstance(insts[5], FCmpInst) and insts[5].pred == "ogt"
    assert insts[5].rhs.const_float == 0.0
    assert (
        isinstance(insts[6], IntrinsicInst) and insts[6].name == "fp_sqrt" and insts[6].ir_line > 0
    )
    assert isinstance(insts[7], IntrinsicInst) and insts[7].name == "fp_reduce_fmax"


def test_softmax_and_rmsnorm_patterns_emit_sound_fmf() -> None:
    ir = """\
define float @softmax_rmsnorm_kernel(ptr %in_ptr, i64 %num_cols, float %eps) {
entry:
  %c_pos = icmp sgt i64 %num_cols, 0
  call void @__mover_requires(i1 %c_pos)
  call void @__mover_requires_isfinite_ptr(ptr %in_ptr)
  call void @__mover_requires_positive(float %eps)
  %v = load <4 x float>, ptr %in_ptr, align 16
  %rmax = call float @llvm.vector.reduce.fmax.v4f32(<4 x float> %v)
  %m2 = call float @llvm.maxnum.f32(float %rmax, float 0.000000e+00)
  %gt = fcmp ogt float %m2, %eps
  %diff = fsub float %m2, %eps
  %sq = fmul contract <4 x float> %v, %v
  %s0 = extractelement <4 x float> %sq, i32 0
  %nf = sitofp i64 %num_cols to float
  %mean = fdiv float %s0, %nf
  %meps = fadd contract float %mean, %eps
  %r = call float @llvm.nvvm.rsqrt.approx.ftz.f(float %meps)
  %sr = call float @llvm.sqrt.f32(float %eps)
  ret float %r
}

declare void @__mover_requires(i1)
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_requires_positive(float)
declare float @llvm.vector.reduce.fmax.v4f32(<4 x float>)
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.nvvm.rsqrt.approx.ftz.f(float)
declare float @llvm.sqrt.f32(float)
"""
    mod = parse_llvm_ir(ir)
    mod.functions["softmax_rmsnorm_kernel"].is_user_defined = True
    rep = verify_module(mod, collect_facts=True)
    assert rep.ok
    assert rep.proven_facts is not None
    facts = rep.proven_facts.functions["softmax_rmsnorm_kernel"]

    # Check lowered IR passes opt-20 -passes=verify and has exact expected flags.
    res = lower_llvm_ir(ir, rep.proven_facts)
    verify_llvm_ir_syntax(res.ir_text)
    assert res.stats.fp_fast_math_added >= 8

    # Non-overflowing ops on finite inputs get `nnan ninf`:
    assert "call nnan ninf float @llvm.vector.reduce.fmax.v4f32" in res.ir_text
    assert "call nnan ninf float @llvm.maxnum.f32" in res.ir_text
    assert "fcmp nnan ninf ogt float" in res.ir_text
    assert "call nnan ninf float @llvm.sqrt.f32" in res.ir_text

    # Overflowing ops (`fsub`, `fmul`, `fdiv`, `fadd`) get `nnan` ONLY (NEVER `ninf`!):
    for ln in res.ir_text.splitlines():
        if any(op in ln for op in ("fsub ", "fmul ", "fdiv ", "fadd ")):
            assert "nnan" in ln, ln
            assert "ninf" not in ln, f"Unsound ninf on overflowing op: {ln}"

    # `%meps` is POS_NO_NAN (from `fadd` of nonneg + pos), so `rsqrt(%meps)` gets `nnan` ONLY
    # (input could be +Inf, so `ninf` is NOT emitted!).
    for ln in res.ir_text.splitlines():
        if "@llvm.nvvm.rsqrt.approx.ftz.f" in ln and "call " in ln:
            assert "nnan" in ln, ln
            assert "ninf" not in ln, ln

    assert facts.fp_fast_math_flags


def test_soundness_trap_fdiv_by_nonneg_allows_zero() -> None:
    """`fdiv 1.0, b` with only `requires_nonneg(b)` (allowing +-0.0) MUST NOT emit nnan/ninf."""
    ir = """\
define float @div_nonneg(float %b) {
entry:
  call void @__mover_requires_nonneg(float %b)
  %q = fdiv float 1.000000e+00, %b
  ret float %q
}
"""
    mod = parse_llvm_ir(ir)
    mod.functions["div_nonneg"].is_user_defined = True
    rep = verify_module(mod, collect_facts=True)
    assert rep.ok
    assert rep.proven_facts is not None
    assert rep.proven_facts.functions["div_nonneg"].fp_fast_math_flags == {}


def test_soundness_trap_fmul_zero_times_inf_no_nnan() -> None:
    """`fmul (x*x), y` where `x*x` may be +Inf and `y` may be 0.0 MUST NOT emit `nnan`."""
    ir = """\
define float @mul_zero_inf(float %x, float %y) {
entry:
  call void @__mover_requires_isfinite(float %x)
  call void @__mover_requires_isfinite(float %y)
  %sq = fmul float %x, %x
  %prod = fmul float %sq, %y
  ret float %prod
}
"""
    mod = parse_llvm_ir(ir)
    mod.functions["mul_zero_inf"].is_user_defined = True
    rep = verify_module(mod, collect_facts=True)
    assert rep.ok
    assert rep.proven_facts is not None
    flags = rep.proven_facts.functions["mul_zero_inf"].fp_fast_math_flags
    # Line 5 (`%sq = fmul %x, %x`) safely gets `nnan`, but line 6 (`%prod = fmul %sq, %y`)
    # MUST NOT get `nnan` because `%sq` can be +Inf and `%y` can be 0.0 (0 * Inf = NaN)!
    assert 5 in flags and flags[5] == ("nnan",)
    assert 6 not in flags, f"Unsound nnan on possible 0*Inf: {flags}"


def test_soundness_trap_gt_zero_allows_pos_inf() -> None:
    """`fcmp ogt %eps, 0.0` alone allows +Inf and MUST fail `prove_isfinite` & `prove_positive`."""
    ir = """\
define float @gt_zero_only(float %eps) {
entry:
  %c = fcmp ogt float %eps, 0.000000e+00
  call void @__mover_requires(i1 %c)
  call void @__mover_prove_isfinite(float %eps)
  call void @__mover_prove_positive(float %eps)
  ret float %eps
}
"""
    mod = parse_llvm_ir(ir)
    mod.functions["gt_zero_only"].is_user_defined = True
    rep = verify_module(mod, collect_facts=True)
    assert not rep.ok
    assert rep.failed_count == 2


def test_soundness_trap_aliasing_store_invalidates_ptr_isfinite() -> None:
    """An unverified store to a possibly-aliasing ptr MUST invalidate `requires_isfinite(buf)`."""
    ir = """\
define float @aliasing_store_trap(ptr %buf, ptr %maybe_alias, float %untrusted) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %buf)
  store float %untrusted, ptr %maybe_alias, align 4
  %v = load float, ptr %buf, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}
"""
    mod = parse_llvm_ir(ir)
    mod.functions["aliasing_store_trap"].is_user_defined = True
    rep = verify_module(mod, collect_facts=True)
    assert not rep.ok
    assert rep.failed_count == 1


def test_disjoint_store_preserves_ptr_isfinite() -> None:
    """With `requires_disjoint(in_ptr, out_ptr)`, storing to `out_ptr` keeps `in_ptr` finite."""
    ir = """\
define float @disjoint_store_ok(ptr %in_ptr, ptr %out_ptr, float %untrusted) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %in_ptr)
  call void @__mover_requires_disjoint(ptr %in_ptr, ptr %out_ptr)
  store float %untrusted, ptr %out_ptr, align 4
  %v = load float, ptr %in_ptr, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}
"""
    mod = parse_llvm_ir(ir)
    mod.functions["disjoint_store_ok"].is_user_defined = True
    rep = verify_module(mod, collect_facts=True)
    assert rep.ok
    assert rep.proven_count >= 1


def test_soundness_trap_sitofp_half_bound() -> None:
    """`sitofp i64 %n to half` requires `|n| <= 65504`; unbounded `i64 -> half` MUST fail."""
    ir_unbounded = """\
define half @i64_to_half_unbounded(i64 %n) {
entry:
  %h = sitofp i64 %n to half
  call void @__mover_prove_isfinite(half %h)
  ret half %h
}
"""
    mod_u = parse_llvm_ir(ir_unbounded)
    mod_u.functions["i64_to_half_unbounded"].is_user_defined = True
    rep_u = verify_module(mod_u)
    assert not rep_u.ok
    assert rep_u.failed_count == 1

    ir_bounded = """\
define half @i64_to_half_bounded(i64 %n) {
entry:
  %lo = icmp sge i64 %n, -100
  %hi = icmp sle i64 %n, 100
  %ok = and i1 %lo, %hi
  call void @__mover_requires(i1 %ok)
  %h = sitofp i64 %n to half
  call void @__mover_prove_isfinite(half %h)
  ret half %h
}
"""
    mod_b = parse_llvm_ir(ir_bounded)
    mod_b.functions["i64_to_half_bounded"].is_user_defined = True
    rep_b = verify_module(mod_b)
    assert rep_b.ok
    assert rep_b.proven_count >= 1


def test_soundness_trap_fptrunc_drops_finiteness_and_positivity() -> None:
    """`fptrunc double -> float` can overflow to +-Inf or underflow >0 to 0.0."""
    ir = """\
define float @trunc_trap(double %d) {
entry:
  call void @__mover_requires_positive(double %d)
  %f = fptrunc double %d to float
  call void @__mover_prove_isfinite(float %f)
  call void @__mover_prove_positive(float %f)
  ret float %f
}
"""
    mod = parse_llvm_ir(ir)
    mod.functions["trunc_trap"].is_user_defined = True
    rep = verify_module(mod)
    assert not rep.ok
    assert rep.failed_count == 2


def test_soundness_trap_sqrt_and_rsqrt_domain_boundaries() -> None:
    """`sqrt` on possibly-negative finite and `rsqrt` on nonneg (allowing 0.0) emit no FMF."""
    ir = """\
define float @sqrt_rsqrt_traps(float %x, float %nn) {
entry:
  call void @__mover_requires_isfinite(float %x)
  call void @__mover_requires_nonneg(float %nn)
  %s = call float @llvm.sqrt.f32(float %x)
  %r = call float @llvm.nvvm.rsqrt.approx.ftz.f(float %nn)
  ret float %r
}
"""
    mod = parse_llvm_ir(ir)
    mod.functions["sqrt_rsqrt_traps"].is_user_defined = True
    rep = verify_module(mod, collect_facts=True)
    assert rep.ok
    assert rep.proven_facts is not None
    assert rep.proven_facts.functions["sqrt_rsqrt_traps"].fp_fast_math_flags == {}


def test_interprocedural_fp_call_requires_and_entrypoint_audit() -> None:
    """Caller must satisfy callee `requires_positive`; uncalled function is audited."""
    ir_fail = """\
define float @callee_pos(float %eps) {
entry:
  call void @__mover_requires_positive(float %eps)
  ret float %eps
}

define float @bad_caller(float %x) {
entry:
  %r = call float @callee_pos(float %x)
  ret float %r
}
"""
    mod_f = parse_llvm_ir(ir_fail)
    for f in mod_f.functions.values():
        f.is_user_defined = True
    rep_f = verify_module(mod_f)
    assert not rep_f.ok
    assert any(o.kind == "call_requires" and o.status == "FAILED" for o in rep_f.obligations)

    ir_uncalled = """\
define float @entry_fp(float %x) {
entry:
  call void @__mover_requires_isfinite(float %x)
  ret float %x
}
"""
    mod_u = parse_llvm_ir(ir_uncalled)
    mod_u.functions["entry_fp"].is_user_defined = True
    rep_u = verify_module(mod_u)
    assert rep_u.ok
    assert len(rep_u.entrypoint_preconditions) == 1
    assert rep_u.entrypoint_preconditions[0].function == "entry_fp"


def test_b2_stronger_fcmp_requires_not_falsely_proven() -> None:
    """`requires(x > 10.0)` or `requires(a > b)` MUST NOT be popped from Z3 or falsely PROVEN."""
    ir_gt10 = """\
define float @callee_gt10(float %x) {
entry:
  %c = fcmp ogt float %x, 1.000000e+01
  call void @__mover_requires(i1 %c)
  ret float %x
}

define float @caller_violates() {
entry:
  %r = call float @callee_gt10(float 1.000000e+00)
  ret float %r
}

declare void @__mover_requires(i1)
"""
    mod = parse_llvm_ir(ir_gt10)
    for f in mod.functions.values():
        f.is_user_defined = True
    rep = verify_module(mod)
    assert not rep.ok
    assert any(o.kind == "call_requires" and o.status != "PROVEN" for o in rep.obligations)

    ir_ab = """\
define float @callee_ab(float %a, float %b) {
entry:
  %c = fcmp ogt float %a, %b
  call void @__mover_requires(i1 %c)
  ret float %a
}

define float @caller_ab_violates() {
entry:
  %r = call float @callee_ab(float 1.000000e+00, float 2.000000e+00)
  ret float %r
}

declare void @__mover_requires(i1)
"""
    mod_ab = parse_llvm_ir(ir_ab)
    for f in mod_ab.functions.values():
        f.is_user_defined = True
    rep_ab = verify_module(mod_ab)
    assert not rep_ab.ok
    assert any(o.kind == "call_requires" and o.status != "PROVEN" for o in rep_ab.obligations)

    # Exact `requires(x > 0.0)` with constant `1.0` IS logically equivalent to POS_NO_NAN.
    ir_exact = """\
define float @callee_pos0(float %x) {
entry:
  %c = fcmp ogt float %x, 0.000000e+00
  call void @__mover_requires(i1 %c)
  ret float %x
}

define float @caller_ok() {
entry:
  %r = call float @callee_pos0(float 1.000000e+00)
  ret float %r
}

declare void @__mover_requires(i1)
"""
    mod_ok = parse_llvm_ir(ir_exact)
    for f in mod_ok.functions.values():
        f.is_user_defined = True
    rep_ok = verify_module(mod_ok)
    assert rep_ok.ok


def test_b3_ptx_ftz_rsqrt_no_ninf_and_prove_isfinite_fails() -> None:
    """PTX FTZ rsqrt flushes positive subnormals to +0.0 -> +Inf (never ninf or finite)."""
    ir_fail = """\
define float @ftz_rsqrt_prove(float %eps) {
entry:
  call void @__mover_requires_positive(float %eps)
  %r = call float @llvm.nvvm.rsqrt.approx.ftz.f(float %eps)
  call void @__mover_prove_isfinite(float %r)
  ret float %r
}

declare void @__mover_requires_positive(float)
declare void @__mover_prove_isfinite(float)
declare float @llvm.nvvm.rsqrt.approx.ftz.f(float)
"""
    mod_f = parse_llvm_ir(ir_fail)
    mod_f.functions["ftz_rsqrt_prove"].is_user_defined = True
    rep_f = verify_module(mod_f, collect_facts=True)
    assert not rep_f.ok
    assert any(o.kind == "prove" and o.status == "FAILED" for o in rep_f.obligations)

    # Without the failing prove, FTZ rsqrt emits `("nnan",)` ONLY (NO `ninf`).
    ir_ok = """\
define float @ftz_rsqrt_fmf(float %eps) {
entry:
  call void @__mover_requires_positive(float %eps)
  %r = call float @llvm.nvvm.rsqrt.approx.ftz.f(float %eps)
  ret float %r
}

declare void @__mover_requires_positive(float)
declare float @llvm.nvvm.rsqrt.approx.ftz.f(float)
"""
    mod_ok = parse_llvm_ir(ir_ok)
    mod_ok.functions["ftz_rsqrt_fmf"].is_user_defined = True
    rep_ok = verify_module(mod_ok, collect_facts=True)
    assert rep_ok.ok
    assert rep_ok.proven_facts is not None
    flags = rep_ok.proven_facts.functions["ftz_rsqrt_fmf"].fp_fast_math_flags
    assert flags == {4: ("nnan",)}


def test_b4_callinst_span_struct_and_opaque_mutator_invalidate_ptr_env() -> None:
    """Calls with Span (`{ ptr, i64 }`), struct ptr, or 0-arg opaque mutator invalidate ptr_env."""
    ir_span = """\
define float @span_call_trap({ ptr, i64 } %s) {
entry:
  %p = extractvalue { ptr, i64 } %s, 0
  call void @__mover_requires_isfinite_ptr(ptr %p)
  call void @mutate_span({ ptr, i64 } %s)
  %v = load float, ptr %p, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @mutate_span({ ptr, i64 })
declare void @__mover_prove_isfinite(float)
"""
    mod_s = parse_llvm_ir(ir_span)
    mod_s.functions["span_call_trap"].is_user_defined = True
    rep_s = verify_module(mod_s)
    assert not rep_s.ok
    assert any(o.kind == "prove" and o.status == "FAILED" for o in rep_s.obligations)

    # Even when the struct-mutator is DEFINED in the same module, it MUST invalidate ptr_env!
    ir_defined_struct = """\
define void @write_wrap({ ptr, i64 } %w, float %val) {
entry:
  %wp = extractvalue { ptr, i64 } %w, 0
  store float %val, ptr %wp, align 4
  ret void
}

define float @defined_struct_call_trap({ ptr, i64 } %s, float %untrusted) {
entry:
  %p = extractvalue { ptr, i64 } %s, 0
  call void @__mover_requires_isfinite_ptr(ptr %p)
  call void @write_wrap({ ptr, i64 } %s, float %untrusted)
  %v = load float, ptr %p, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(float)
"""
    mod_ds = parse_llvm_ir(ir_defined_struct)
    for f in mod_ds.functions.values():
        f.is_user_defined = True
    rep_ds = verify_module(mod_ds)
    assert not rep_ds.ok
    assert any(o.kind == "prove" and o.status == "FAILED" for o in rep_ds.obligations)

    ir_opaque = """\
define float @opaque_call_trap(ptr %buf) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %buf)
  call void @unknown_mutator()
  %v = load float, ptr %buf, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @unknown_mutator()
declare void @__mover_prove_isfinite(float)
"""
    mod_o = parse_llvm_ir(ir_opaque)
    mod_o.functions["opaque_call_trap"].is_user_defined = True
    rep_o = verify_module(mod_o)
    assert not rep_o.ok
    assert any(o.kind == "prove" and o.status == "FAILED" for o in rep_o.obligations)

    # Disjoint llvm.memset preserves ptr_env, while aliasing llvm.memset invalidates it.
    ir_memset_disjoint = """\
define float @memset_disjoint_ok(ptr %in_ptr, ptr %out_ptr) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %in_ptr)
  call void @__mover_requires_disjoint(ptr %in_ptr, ptr %out_ptr)
  call void @llvm.memset.p0.i64(ptr %out_ptr, i8 -1, i64 16, i1 false)
  %v = load float, ptr %in_ptr, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void @__mover_prove_isfinite(float)
"""
    mod_md = parse_llvm_ir(ir_memset_disjoint)
    mod_md.functions["memset_disjoint_ok"].is_user_defined = True
    assert verify_module(mod_md).ok


def test_b1_real_mojo_mixed_simd_float_contracts_compile_verify_and_lower(
    tmp_path: Path,
) -> None:
    """Real Mojo file mixing Float32, Float64, Float16, BFloat16, and SIMD[float32, 4]."""
    from mover.pipeline import lower_verified

    src = tmp_path / "mixed_simd_fp.mojo"
    src.write_text(
        """\
from mover import (
    requires_isfinite,
    prove_isfinite,
    axiom_isfinite,
    requires_positive,
    prove_positive,
    axiom_positive,
    requires_nonneg,
    prove_nonneg,
    axiom_nonneg,
)

@export("fn_f32")
@no_inline
def fn_f32(x: Float32) abi("C") -> Float32:
    requires_isfinite(x)
    var y = -x
    prove_isfinite(y)
    return y

@export("fn_f64")
@no_inline
def fn_f64(x: Float64) abi("C") -> Float64:
    requires_isfinite(x)
    requires_positive(x)
    prove_isfinite(x)
    prove_positive(x)
    return -x

@export("fn_f16")
@no_inline
def fn_f16(x: Float16) abi("C") -> Float16:
    requires_isfinite(x)
    requires_nonneg(x)
    prove_isfinite(x)
    prove_nonneg(x)
    return -x

@export("fn_bf16")
@no_inline
def fn_bf16(x: BFloat16) abi("C") -> BFloat16:
    requires_isfinite(x)
    prove_isfinite(x)
    return -x

@export("fn_simd4")
@no_inline
def fn_simd4(x: SIMD[DType.float32, 4]) abi("C") -> Float32:
    axiom_isfinite["caller bounded"](x)
    axiom_isfinite["caller f32"](Float32(1.0))
    axiom_positive["caller pos"](Float32(1.0))
    axiom_nonneg["caller nonneg"](Float64(0.0))
    var neg = -x
    prove_isfinite(neg)
    return neg[0]
""",
        encoding="utf-8",
    )
    out_ll = tmp_path / "mixed_simd_fp.ll"
    lrep = lower_verified(src, out_ll, emit="llvm", cache_dir=tmp_path / "cache")
    assert lrep.verification.ok, lrep.verification.obligations
    assert out_ll.exists()
    ir_text = out_ll.read_text(encoding="utf-8")
    assert "@__mover_" not in ir_text
    assert "@llvm.assume" not in ir_text
    assert lrep.stats.fp_fast_math_added >= 5
    verify_llvm_ir_syntax(ir_text)


def test_ptr_float_axiom_all_digit_hex_reason_gpu() -> None:
    """_ptr float axiom with all-digit hex reason ('GPU' -> 475055) parses cleanly."""
    ir = """\
define float @gpu_axiom_ptr(ptr %buf) {
entry:
  call void @__mover_axiom_isfinite_ptr_hex_475055(ptr %buf)
  %v = load float, ptr %buf, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}

declare void @__mover_axiom_isfinite_ptr_hex_475055(ptr)
declare void @__mover_prove_isfinite(float)
"""
    mod = parse_llvm_ir(ir)
    fn = mod.functions["gpu_axiom_ptr"]
    fn.is_user_defined = True
    fp_contracts = [
        inst for blk in fn.blocks for inst in blk.instructions if isinstance(inst, FPContractInst)
    ]
    axioms = [c for c in fp_contracts if c.kind == "axiom_isfinite"]
    assert len(axioms) == 1
    assert axioms[0].is_ptr_elems is True
    assert axioms[0].reason == "GPU"

    rep = verify_module(mod)
    assert rep.ok
    assert any(a.reason == "GPU" for a in rep.axioms)


def test_fpclass_nonzero_finite_requires_rejects_zero_and_accepts_one() -> None:
    """requires(llvm.is.fpclass(x, 408)) (NONZERO_FINITE) rejects 0.0 and accepts 1.0."""
    ir_bad = """\
define float @callee(float %x) {
entry:
  %ok = call i1 @llvm.is.fpclass.f32(float %x, i32 408)
  call void @__mover_requires(i1 %ok)
  ret float %x
}

define float @caller_zero() {
entry:
  %r = call float @callee(float 0.0)
  ret float %r
}

declare i1 @llvm.is.fpclass.f32(float, i32)
declare void @__mover_requires(i1)
"""
    mod_bad = parse_llvm_ir(ir_bad)
    for f in mod_bad.functions.values():
        f.is_user_defined = True
    rep_bad = verify_module(mod_bad)
    assert not rep_bad.ok
    assert any(o.status == "FAILED" for o in rep_bad.obligations)

    ir_ok = """\
define float @callee(float %x) {
entry:
  %ok = call i1 @llvm.is.fpclass.f32(float %x, i32 408)
  call void @__mover_requires(i1 %ok)
  ret float %x
}

define float @caller_one() {
entry:
  %r = call float @callee(float 1.0)
  ret float %r
}

declare i1 @llvm.is.fpclass.f32(float, i32)
declare void @__mover_requires(i1)
"""
    mod_ok = parse_llvm_ir(ir_ok)
    for f in mod_ok.functions.values():
        f.is_user_defined = True
    rep_ok = verify_module(mod_ok)
    assert rep_ok.ok


def test_indirect_call_and_atomicrmw_invalidate_ptr_env() -> None:
    """Indirect calls and atomicrmw between requires_isfinite_ptr and load must fail."""
    ir_indirect = """\
define float @indirect_call_clobber(ptr %buf, ptr %cb, float %u) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %buf)
  call void %cb(ptr %buf, float %u)
  %v = load float, ptr %buf, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(float)
"""
    mod_ind = parse_llvm_ir(ir_indirect)
    mod_ind.functions["indirect_call_clobber"].is_user_defined = True
    rep_ind = verify_module(mod_ind)
    assert not rep_ind.ok
    assert any(o.kind == "prove" and o.status == "FAILED" for o in rep_ind.obligations)

    ir_atomic = """\
define float @atomicrmw_clobber(ptr %buf, float %u) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %buf)
  %old = atomicrmw fadd ptr %buf, float %u seq_cst, align 4
  %v = load float, ptr %buf, align 4
  call void @__mover_prove_isfinite(float %v)
  ret float %v
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(float)
"""
    mod_at = parse_llvm_ir(ir_atomic)
    mod_at.functions["atomicrmw_clobber"].is_user_defined = True
    rep_at = verify_module(mod_at)
    assert not rep_at.ok
    assert any(o.kind == "prove" and o.status == "FAILED" for o in rep_at.obligations)
