"""Phase 6B (F30 & F31) production IR & prover hardening tests.

Covers all 10 Phase 6B gaps with positive functional tests and adversarial
negative soundness tests:
1. Packed integer load/store & `bitcast` FP tracking (BF16/FP16 vectorization)
2. Pure NVPTX BF16/FP16 intrinsics (`fp_fma`, `fp_sqrt_ftz`, `fp_exp`, etc.)
3. Multi-level `ExtractValueInst` / `InsertValueInst` in `_trace_ptr_root`
4. `i128` + struct/packed-struct/array layout & multi-index GEP in `llvm_parser.py`
5. AddressSpace-suffixed FP `Pointer` contracts in `mojo/mover/contracts.mojo` & `llvm_parser.py`
6. `half`/`bfloat` NaN & decimal literal normalization in `ir_lower.py`
7. 128B alignment upgrades & implicit-align `, align N` injection in `prover.py`/`ir_lower.py`
8. `_MAX_EXPANDED_AGG_LEAVES == 128` in `prover.py`
9. Fail-closed tiny pure stdlib/MAX wrapper summaries (Z3 + FP) in `prover.py`
"""

from __future__ import annotations

from pathlib import Path

from mover.fp_analysis import _build_def_map, _trace_ptr_root, analyze_function_fp
from mover.ir_lower import _inject_mem_align, lower_llvm_ir, normalize_llvm_ir_for_opt22
from mover.llvm_parser import (
    _llvm_struct_field_offset,
    _llvm_type_byte_size,
    _llvm_type_size_and_align,
    parse_llvm_ir,
)
from mover.pipeline import verify_file
from mover.prover import (
    _MAX_EXPANDED_AGG_LEAVES,
    ProvenFunctionFacts,
    ProvenModuleFacts,
    verify_module,
)
from mover.vir import GepInst, UnknownInst, VIRFunction


def _analyze_fp(fn: VIRFunction):
    return analyze_function_fp(
        fn,
        fn_display_name=fn.display_name,
        disjoint_ptr_pairs=set(),
        callee_fp_requires={},
    )


# ---------------------------------------------------------------------------
# 1. Packed Integer Load/Store & `bitcast` FP Tracking (F30)
# ---------------------------------------------------------------------------


def test_bitcast_packed_i128_load_to_8x_bfloat_proven() -> None:
    ir = """
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(<8 x bfloat>)

define void @packed_bf16_load(ptr %p) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %raw = load i128, ptr %p, align 16
  %vec = bitcast i128 %raw to <8 x bfloat>
  call void @__mover_prove_isfinite(<8 x bfloat> %vec)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["packed_bf16_load"])
    assert len(res.obligations) == 1
    assert res.obligations[0].status == "PROVEN"


def test_bitcast_packed_i128_via_4xi32_to_8x_half_proven() -> None:
    ir = """
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(<8 x half>)

define void @packed_f16_via_vec(ptr %p) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %raw = load i128, ptr %p, align 16
  %v4 = bitcast i128 %raw to <4 x i32>
  %h8 = bitcast <4 x i32> %v4 to <8 x half>
  call void @__mover_prove_isfinite(<8 x half> %h8)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["packed_f16_via_vec"])
    assert len(res.obligations) == 1
    assert res.obligations[0].status == "PROVEN"


def test_bitcast_packed_float_int_float_roundtrip_and_store_proven() -> None:
    ir = """
declare void @__mover_requires_isfinite(<8 x bfloat>)
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(<8 x bfloat>)

define void @packed_roundtrip(ptr %p, <8 x bfloat> %x) {
entry:
  call void @__mover_requires_isfinite(<8 x bfloat> %x)
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %bits = bitcast <8 x bfloat> %x to i128
  store i128 %bits, ptr %p, align 16
  %raw = load i128, ptr %p, align 16
  %out = bitcast i128 %raw to <8 x bfloat>
  call void @__mover_prove_isfinite(<8 x bfloat> %out)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["packed_roundtrip"])
    assert len(res.obligations) == 1
    assert res.obligations[0].status == "PROVEN"


def test_bitcast_snapshot_not_corrupted_by_later_store_but_second_load_fails() -> None:
    ir = """
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(half)

define void @snapshot_soundness(ptr %p, half %unverified) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %raw1 = load i16, ptr %p, align 2
  store half %unverified, ptr %p, align 2
  %h1 = bitcast i16 %raw1 to half
  call void @__mover_prove_isfinite(half %h1)
  %raw2 = load i16, ptr %p, align 2
  %h2 = bitcast i16 %raw2 to half
  call void @__mover_prove_isfinite(half %h2)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["snapshot_soundness"])
    assert len(res.obligations) == 2
    assert res.obligations[0].status == "PROVEN"
    assert res.obligations[1].status == "FAILED"


def test_bitcast_unverified_integer_to_float_fails_closed() -> None:
    ir = """
declare void @__mover_prove_isfinite(<8 x bfloat>)
declare void @__mover_prove_isfinite_h(half)

define void @unverified_int_bits(i128 %raw, i16 %s) {
entry:
  %v = bitcast i128 %raw to <8 x bfloat>
  call void @__mover_prove_isfinite(<8 x bfloat> %v)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["unverified_int_bits"])
    assert len(res.obligations) == 1
    assert res.obligations[0].status == "FAILED"


def test_bitcast_half_to_bfloat_reinterpretation_fails_closed() -> None:
    ir = """
declare void @__mover_requires_isfinite(half)
declare void @__mover_prove_isfinite(bfloat)

define void @half_to_bf16_direct(half %h) {
entry:
  call void @__mover_requires_isfinite(half %h)
  %bf = bitcast half %h to bfloat
  call void @__mover_prove_isfinite(bfloat %bf)
  ret void
}

define void @half_to_bf16_via_i16(half %h) {
entry:
  call void @__mover_requires_isfinite(half %h)
  %bits = bitcast half %h to i16
  %bf = bitcast i16 %bits to bfloat
  call void @__mover_prove_isfinite(bfloat %bf)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    r1 = _analyze_fp(mod.functions["half_to_bf16_direct"])
    r2 = _analyze_fp(mod.functions["half_to_bf16_via_i16"])
    assert r1.obligations[0].status == "FAILED"
    assert r2.obligations[0].status == "FAILED"


def test_bitcast_mixed_format_type_punning_on_pointer_fails_closed() -> None:
    ir = """
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(half)
declare void @__mover_prove_isfinite__bfloat_1(bfloat)

define void @ptr_pun(ptr %p) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %raw = load i16, ptr %p, align 2
  %h = bitcast i16 %raw to half
  call void @__mover_prove_isfinite(half %h)
  %bf = bitcast i16 %raw to bfloat
  call void @__mover_prove_isfinite__bfloat_1(bfloat %bf)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["ptr_pun"])
    assert len(res.obligations) == 2
    assert res.obligations[0].status == "PROVEN"
    assert res.obligations[1].status == "FAILED"


# ---------------------------------------------------------------------------
# 2. Pure NVPTX BF16/FP16 Intrinsics (F30)
# ---------------------------------------------------------------------------


def test_nvptx_fma_and_ex2_sound_no_inf_and_pure() -> None:
    ir = """
declare void @__mover_requires_isfinite(bfloat)
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(bfloat)
declare void @__mover_prove_isfinite__half_1(half)
declare bfloat @llvm.nvvm.fma.rn.bf16(bfloat, bfloat, bfloat)
declare half @llvm.nvvm.ex2.approx.f16(half)

define void @nvptx_fma_exp(ptr %p, bfloat %a, bfloat %b, bfloat %c, half %x) {
entry:
  call void @__mover_requires_isfinite(bfloat %a)
  call void @__mover_requires_isfinite(bfloat %b)
  call void @__mover_requires_isfinite(bfloat %c)
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %fma = call bfloat @llvm.nvvm.fma.rn.bf16(bfloat %a, bfloat %b, bfloat %c)
  call void @__mover_prove_isfinite(bfloat %fma)
  %ld = load half, ptr %p, align 2
  %ex = call half @llvm.nvvm.ex2.approx.f16(half %ld)
  call void @__mover_prove_isfinite__half_1(half %ex)
  %ld2 = load half, ptr %p, align 2
  call void @__mover_prove_isfinite__half_1(half %ld2)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["nvptx_fma_exp"])
    # fma can overflow -> prove_isfinite FAILS; ex2 can overflow -> prove_isfinite FAILS;
    # ld2 after pure NVPTX intrinsics -> ptr_env preserved -> PROVEN!
    assert len(res.obligations) == 3
    assert res.obligations[0].status == "FAILED"
    assert res.obligations[1].status == "FAILED"
    assert res.obligations[2].status == "PROVEN"
    # Fast-math flags: both fma and ex2 get ("nnan",) only (NOT "ninf").
    assert ("nnan",) in res.fp_fast_math_flags.values()
    for flags in res.fp_fast_math_flags.values():
        assert "ninf" not in flags


def test_nvptx_sqrt_ftz_yields_nonneg_not_positive() -> None:
    ir = """
declare void @__mover_requires_positive(float)
declare void @__mover_prove_nonneg(float)
declare void @__mover_prove_positive(float)
declare float @llvm.nvvm.sqrt.approx.ftz.f32(float)

define void @sqrt_ftz_test(float %x) {
entry:
  call void @__mover_requires_positive(float %x)
  %s = call float @llvm.nvvm.sqrt.approx.ftz.f32(float %x)
  call void @__mover_prove_nonneg(float %s)
  call void @__mover_prove_positive(float %s)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["sqrt_ftz_test"])
    assert len(res.obligations) == 2
    assert res.obligations[0].status == "PROVEN"
    assert res.obligations[1].status == "FAILED"


# ---------------------------------------------------------------------------
# 3. `ir_lower.py`: half/bfloat NaN Normalization & Implicit Align Injection
# ---------------------------------------------------------------------------


def test_normalize_llvm_ir_half_and_bfloat_literals() -> None:
    ir = """
  %a = fadd half %x, half +qnan
  %b = fadd half %x, half -qnan
  %c = fadd bfloat %y, bfloat +qnan
  %d = fadd bfloat %y, bfloat -qnan
  %e = fadd half %x, half 1.000000e-01
  %f = fadd bfloat %y, bfloat 1.000000e-01
  %g = fadd half %x, half 1.000000e+00
  %h = fadd bfloat %y, bfloat 1.000000e+00
"""
    out = normalize_llvm_ir_for_opt22(ir)
    assert "half 0xH7E00" in out
    assert "half 0xHFE00" in out
    assert "bfloat 0xR7FC0" in out
    assert "bfloat 0xRFFC0" in out
    assert "half 0xH2E66" in out
    assert "bfloat 0xR3DCD" in out
    # Exact literals remain unchanged.
    assert "half 1.000000e+00" in out
    assert "bfloat 1.000000e+00" in out


def test_inject_mem_align_implicit_and_atomic_guard() -> None:
    assert (
        _inject_mem_align("  %v = load float, ptr %p", 128)
        == "  %v = load float, ptr %p, align 128"
    )
    assert (
        _inject_mem_align("  %v = load float, ptr %p, !tbaa !3, !dbg !5", 128)
        == "  %v = load float, ptr %p, align 128, !tbaa !3, !dbg !5"
    )
    assert (
        _inject_mem_align("  store float %x, ptr %p ; trailing comment", 128)
        == "  store float %x, ptr %p, align 128 ; trailing comment"
    )
    assert _inject_mem_align("  %v = load atomic float, ptr %p acquire", 128) is None
    assert _inject_mem_align("  store atomic float %x, ptr %p release", 128) is None


def test_lower_llvm_ir_injects_align_128_on_implicit_load_and_skips_atomic() -> None:
    ir = """define void @k(ptr %p) {
entry:
  %v1 = load <8 x bfloat>, ptr %p, !tbaa !0
  store <8 x bfloat> %v1, ptr %p
  %v2 = load atomic i64, ptr %p acquire
  ret void
}
"""
    # Lines are 1-indexed: line 3 is %v1 load, line 4 is store, line 5 is load atomic
    facts = ProvenModuleFacts(
        functions={
            "k": ProvenFunctionFacts(
                linkage_name="k",
                display_name="k",
                mem_align_upgrades={3: 128, 4: 128, 5: 128},
            )
        }
    )
    res = lower_llvm_ir(ir, facts)
    assert res.stats.mem_aligns_upgraded == 2
    assert "%v1 = load <8 x bfloat>, ptr %p, align 128, !tbaa !0" in res.ir_text
    assert "store <8 x bfloat> %v1, ptr %p, align 128" in res.ir_text
    assert "%v2 = load atomic i64, ptr %p acquire" in res.ir_text
    assert "acquire, align 128" not in res.ir_text


# ---------------------------------------------------------------------------
# 4. Real Mojo Compilation + Verification: AddressSpace FP Pointer Contracts
# ---------------------------------------------------------------------------


def test_mojo_fp_pointer_address_space_contracts_compile_and_verify(tmp_path: Path) -> None:
    mojo_src = """
from mover.contracts import (
    requires_isfinite,
    prove_isfinite,
    axiom_isfinite,
    requires_positive,
    prove_positive,
)

@export
def test_addrspace_fp(
    g: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.global],
    s: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
    gen: Pointer[Float32, MutAnyOrigin],
) -> Float32:
    requires_isfinite(g)
    requires_positive(s)
    axiom_isfinite["host_boundary"](gen)
    var a = g[]
    var b = s[]
    var c = gen[]
    prove_isfinite(a)
    prove_positive(b)
    prove_isfinite(c)
    return a + b + c
"""
    mojo_file = tmp_path / "addrspace_fp_test.mojo"
    mojo_file.write_text(mojo_src)
    report = verify_file(mojo_file)
    assert len(report.obligations) >= 3
    assert all(ob.status == "PROVEN" for ob in report.obligations), report.obligations
    assert len(report.axioms) == 1
    assert report.axioms[0].reason == "host_boundary"


# ---------------------------------------------------------------------------
# 5. `llvm_parser.py`: i128, Struct/Packed-Struct Layout, Multi-Index GEP (F31)
# ---------------------------------------------------------------------------


def test_llvm_type_layout_helpers() -> None:
    assert _llvm_type_byte_size("i128") == 16
    assert _llvm_type_size_and_align("i128") == (16, 16)
    assert _llvm_type_size_and_align("{ i8, i64 }") == (16, 8)
    assert _llvm_struct_field_offset("{ i8, i64 }", 0) == (0, "i8")
    assert _llvm_struct_field_offset("{ i8, i64 }", 1) == (8, "i64")
    assert _llvm_type_size_and_align("<{ i8, i64 }>") == (9, 1)
    assert _llvm_struct_field_offset("<{ i8, i64 }>", 1) == (1, "i64")
    tdefs = {
        "%Pair": "{ i32, i64 }",
        "%Opaque": "opaque",
        "%CycleA": "%CycleB",
        "%CycleB": "%CycleA",
    }
    assert _llvm_type_size_and_align("%Pair", type_defs=tdefs) == (16, 8)
    assert _llvm_type_size_and_align("%Opaque", type_defs=tdefs) is None
    assert _llvm_type_size_and_align("%Missing", type_defs=tdefs) is None
    assert _llvm_type_size_and_align("%CycleA", type_defs=tdefs) is None
    # Non-power-of-2 vector fails closed.
    assert _llvm_type_size_and_align("<3 x float>") is None


def test_multi_index_gep_lowering_positive_and_fail_closed() -> None:
    ir = """
%Opaque = type opaque
%Desc = type { i8, [4 x i64] }

define void @gep_cases(ptr %p, i64 %i) {
entry:
  %g_i128 = getelementptr i128, ptr %p, i64 %i
  %g_struct = getelementptr { i8, i64 }, ptr %p, i64 0, i32 1
  %g_packed = getelementptr <{ i8, i64 }>, ptr %p, i64 0, i32 1
  %g_nested = getelementptr %Desc, ptr %p, i64 0, i32 1, i64 2
  %g_dyn_arr = getelementptr [16 x float], ptr %p, i64 0, i64 %i
  %g_opaque = getelementptr %Opaque, ptr %p, i64 0, i32 0
  %g_nonzero_dyn = getelementptr [16 x float], ptr %p, i64 1, i64 %i
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    insts = {
        getattr(inst, "dest", None): inst
        for inst in mod.functions["gep_cases"].blocks[0].instructions
    }
    g_i128 = insts["%g_i128"]
    assert isinstance(g_i128, GepInst) and g_i128.elem_bytes == 16

    g_struct = insts["%g_struct"]
    assert isinstance(g_struct, GepInst)
    assert g_struct.elem_bytes == 1 and g_struct.index.const_int == 8

    g_packed = insts["%g_packed"]
    assert isinstance(g_packed, GepInst)
    assert g_packed.elem_bytes == 1 and g_packed.index.const_int == 1

    # %Desc = { i8, [4 x i64] }: field 1 at offset 8, elem 2 -> 8 + 16 = 24
    g_nested = insts["%g_nested"]
    assert isinstance(g_nested, GepInst)
    assert g_nested.elem_bytes == 1 and g_nested.index.const_int == 24

    g_dyn = insts["%g_dyn_arr"]
    assert isinstance(g_dyn, GepInst)
    assert g_dyn.elem_bytes == 4 and g_dyn.index.var == "%i"

    # Fail-closed cases must remain UnknownInst.
    assert isinstance(insts["%g_opaque"], UnknownInst)
    assert isinstance(insts["%g_nonzero_dyn"], UnknownInst)


# ---------------------------------------------------------------------------
# 6. Multi-Level `ExtractValueInst` in `_trace_ptr_root` (F31)
# ---------------------------------------------------------------------------


def test_multilevel_extractvalue_ptr_root_and_anti_aliasing() -> None:
    ir = """
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(float)

define void @nested_tensor({ { ptr, i64 }, ptr } %arg) {
entry:
  %inner = extractvalue { { ptr, i64 }, ptr } %arg, 0
  %p0 = extractvalue { ptr, i64 } %inner, 0
  %p1 = extractvalue { { ptr, i64 }, ptr } %arg, 1
  call void @__mover_requires_isfinite_ptr(ptr %p0)
  %v0 = load float, ptr %p0, align 4
  call void @__mover_prove_isfinite(float %v0)
  %v1 = load float, ptr %p1, align 4
  call void @__mover_prove_isfinite(float %v1)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    fn = mod.functions["nested_tensor"]
    def_map = _build_def_map(fn)
    assert _trace_ptr_root("%p0", def_map) == "%arg"
    assert _trace_ptr_root("%p1", def_map) == "%arg#1"

    res = _analyze_fp(fn)
    assert len(res.obligations) == 2
    assert res.obligations[0].status == "PROVEN"
    assert res.obligations[1].status == "FAILED"


# ---------------------------------------------------------------------------
# 7. `prover.py`: `_MAX_EXPANDED_AGG_LEAVES == 128` & 128B / Implicit Align
# ---------------------------------------------------------------------------


def test_prover_max_expanded_agg_leaves_and_128b_implicit_align() -> None:
    assert _MAX_EXPANDED_AGG_LEAVES == 128

    ir = """
declare void @__mover_requires_aligned(ptr, i64)

define void @tma_align_kernel(ptr %p) {
entry:
  call void @__mover_requires_aligned(ptr %p, i64 128)
  %v1 = load <8 x bfloat>, ptr %p, align 4
  %v2 = load <8 x bfloat>, ptr %p
  store <8 x bfloat> %v1, ptr %p
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod, collect_facts=True)
    assert report.proven_facts is not None
    fn_facts = report.proven_facts.functions["tma_align_kernel"]
    assert len(fn_facts.mem_align_upgrades) == 3
    assert set(fn_facts.mem_align_upgrades.values()) == {128}

    lowered = lower_llvm_ir(ir, report.proven_facts)
    assert lowered.stats.mem_aligns_upgraded == 3
    assert "%v1 = load <8 x bfloat>, ptr %p, align 128" in lowered.ir_text
    assert "%v2 = load <8 x bfloat>, ptr %p, align 128" in lowered.ir_text
    assert "store <8 x bfloat> %v1, ptr %p, align 128" in lowered.ir_text


# ---------------------------------------------------------------------------
# 8. `prover.py`: Fail-Closed Tiny Pure Stdlib/MAX Helper Summaries (F31)
# ---------------------------------------------------------------------------


def test_stdlib_pure_wrapper_propagates_z3_and_fp_summaries() -> None:
    ir = """
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_prove_positive(float)

define i64 @"std::descriptor::add_four"(i64 %x) {
entry:
  %r = add i64 %x, 4
  ret i64 %r
}

define float @"std::math::const_eps"() {
entry:
  ret float 1.000000e-06
}

define void @user_kernel(i64 %n) {
entry:
  %c_lo = icmp sge i64 %n, 0
  call void @__mover_requires(i1 %c_lo)
  %c_hi = icmp slt i64 %n, 100
  call void @__mover_requires(i1 %c_hi)
  %m = call i64 @"std::descriptor::add_four"(i64 %n)
  %ok = icmp sge i64 %m, 4
  call void @__mover_prove(i1 %ok)
  %eps = call float @"std::math::const_eps"()
  call void @__mover_prove_positive(float %eps)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert len(report.obligations) == 2
    assert all(ob.status == "PROVEN" for ob in report.obligations), report.obligations


def test_stdlib_impure_cyclic_oversized_and_axiom_wrappers_fail_closed() -> None:
    # Build an oversized pure stdlib wrapper (>64 instructions).
    many_adds = "\n".join(
        f"  %v{i} = add i64 %{'x' if i == 0 else f'v{i - 1}'}, 1" for i in range(66)
    )
    ir = f"""
declare void @__mover_prove(i1)
declare void @__mover_prove_isfinite(float)
declare void @__mover_axiom_hex_74657374(i1)
declare i64 @external_opaque(i64)

define i64 @"std::impure_store"(ptr %p, i64 %x) {{
entry:
  store i64 %x, ptr %p, align 8
  %r = add i64 %x, 1
  ret i64 %r
}}

define i64 @"std::impure_ext"(i64 %x) {{
entry:
  %e = call i64 @external_opaque(i64 %x)
  ret i64 42
}}

define i64 @"std::cyclic_loop"(i64 %n) {{
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %next = add i64 %i, 1
  %cond = icmp slt i64 %next, %n
  br i1 %cond, label %loop, label %exit
exit:
  ret i64 7
}}

define i64 @"std::oversized"(i64 %x) {{
entry:
{many_adds}
  ret i64 99
}}

define i64 @"std::axiom_bearing"(i64 %x) {{
entry:
  %c = icmp eq i64 %x, 5
  call void @__mover_axiom_hex_74657374(i1 %c)
  ret i64 %x
}}

define void @caller(ptr %p, i64 %x) {{
entry:
  %a = call i64 @"std::impure_store"(ptr %p, i64 10)
  %ok_a = icmp eq i64 %a, 11
  call void @__mover_prove(i1 %ok_a)

  %b = call i64 @"std::impure_ext"(i64 %x)
  %ok_b = icmp eq i64 %b, 42
  call void @__mover_prove(i1 %ok_b)

  %c = call i64 @"std::cyclic_loop"(i64 %x)
  %ok_c = icmp eq i64 %c, 7
  call void @__mover_prove(i1 %ok_c)

  %d = call i64 @"std::oversized"(i64 %x)
  %ok_d = icmp eq i64 %d, 99
  call void @__mover_prove(i1 %ok_d)

  %e = call i64 @"std::axiom_bearing"(i64 %x)
  %ok_e = icmp eq i64 %e, 5
  call void @__mover_prove(i1 %ok_e)
  ret void
}}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert len(report.obligations) == 5
    for ob in report.obligations:
        assert ob.status == "FAILED", f"Expected FAILED for fail-closed stdlib helper: {ob}"


# ---------------------------------------------------------------------------
# 9. Verbatim MAX IR Regressions (`-inf`/`+inf` in `phi`/`fcmp`, `f0x...`)
# ---------------------------------------------------------------------------


def test_normalize_inf_and_f0x_literals_and_opt22_verify() -> None:
    import math
    import shutil
    import subprocess

    from mover.llvm_parser import _parse_float_literal
    from mover.vir import FPBinOpInst, PhiInst

    ir = """define float @verbatim_max_literals(i1 %cond, float %x, half %h, bfloat %bf) {
entry:
  br i1 %cond, label %left, label %right
left:
  %m = fmul contract float %x, f0x3FB8AA3B
  br label %merge
right:
  br label %merge
merge:
  %p_f = phi float [ -inf, %right ], [ %m, %left ]
  %p_h = phi half [ -inf, %right ], [ %h, %left ]
  %p_bf = phi bfloat [ +inf, %right ], [ %bf, %left ]
  %cmp = fcmp ogt float %p_f, -inf
  %sel = select i1 %cmp, float %p_f, float +inf
  ret float %sel
}
"""
    # 1) Parser handles `-inf`, `+inf`, `+qnan`, and `f0x3FB8AA3B` cleanly.
    assert _parse_float_literal("-inf") == float("-inf")
    assert _parse_float_literal("+inf") == float("inf")
    assert math.isnan(_parse_float_literal("+qnan") or 0.0)
    f0x_val = _parse_float_literal("f0x3FB8AA3B")
    assert f0x_val is not None and abs(f0x_val - 1.442695) < 1e-5

    mod = parse_llvm_ir(ir)
    fn = mod.functions["verbatim_max_literals"]
    left_insts = [i for i in fn.block_map()["left"].instructions if isinstance(i, FPBinOpInst)]
    assert len(left_insts) == 1
    assert left_insts[0].rhs.const_float is not None
    assert abs(left_insts[0].rhs.const_float - 1.442695) < 1e-5

    merge_phis = [i for i in fn.block_map()["merge"].instructions if isinstance(i, PhiInst)]
    assert merge_phis[0].incoming[0][0].const_float == float("-inf")
    assert merge_phis[1].incoming[0][0].const_float == float("-inf")
    assert merge_phis[2].incoming[0][0].const_float == float("inf")

    # 2) `normalize_llvm_ir_for_opt22` normalizes all `-inf`/`+inf` and `f0x...` literals.
    norm = normalize_llvm_ir_for_opt22(ir)
    assert "f0x3FB8AA3B" not in norm
    assert "0x3FF7154760000000" in norm
    assert "[ 0xFFF0000000000000, %right ]" in norm
    assert "[ 0xHFC00, %right ]" in norm
    assert "[ 0xR7F80, %right ]" in norm
    assert "fcmp ogt float %p_f, 0xFFF0000000000000" in norm
    assert "float 0x7FF0000000000000" in norm

    # 3) Upstream `opt-22` verifies the normalized IR cleanly.
    opt22 = shutil.which("opt-22")
    if opt22 is not None:
        proc = subprocess.run(
            [opt22, "-passes=verify", "-disable-output"],
            input=norm,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, f"opt-22 verify failed:\n{proc.stderr}\n{norm}"


# ---------------------------------------------------------------------------
# 10. Iteration 2 Soundness Regression Tests (F30 & F31)
# ---------------------------------------------------------------------------


def test_nonuser_helper_requires_fp_summary_does_not_leak() -> None:
    ir = """
declare void @__mover_requires_isfinite(float)
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(float)

define float @"std::math::derived_req"(float %x) !dbg !3 {
entry:
  %y = fadd float %x, 0.000000e+00
  call void @__mover_requires_isfinite(float %y)
  ret float %y
}

define float @"std::math::field1_req"({ ptr, ptr } %s) !dbg !3 {
entry:
  %p1 = extractvalue { ptr, ptr } %s, 1
  call void @__mover_requires_isfinite_ptr(ptr %p1)
  %v = load float, ptr %p1, align 4
  ret float %v
}

define float @other_lib_helper(float %x) !dbg !4 {
entry:
  call void @__mover_requires_isfinite(float %x)
  ret float %x
}

define void @user_caller(float %unverified, { ptr, ptr } %s) !dbg !5 {
entry:
  %r1 = call float @"std::math::derived_req"(float %unverified)
  call void @__mover_prove_isfinite(float %r1)
  %r2 = call float @"std::math::field1_req"({ ptr, ptr } %s)
  call void @__mover_prove_isfinite(float %r2)
  %r3 = call float @other_lib_helper(float %unverified)
  call void @__mover_prove_isfinite(float %r3)
  ret void
}

!0 = !DIFile(filename: "stdlib/math.mojo", directory: "/repo")
!1 = !DIFile(filename: "other_lib.mojo", directory: "/repo")
!2 = !DIFile(filename: "user.mojo", directory: "/repo")
!3 = distinct !DISubprogram(name: "std_helper", file: !0, line: 1)
!4 = distinct !DISubprogram(name: "other_lib_helper", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "user_caller", file: !2, line: 1)
"""
    mod = parse_llvm_ir(ir, target_source="/repo/user.mojo")
    assert mod.functions["user_caller"].is_user_defined is True
    assert mod.functions["other_lib_helper"].is_user_defined is False
    report = verify_module(mod)
    assert len(report.obligations) == 3
    for ob in report.obligations:
        assert ob.status == "FAILED", f"Expected FAILED for unchecked non-user requires: {ob}"


def test_nvptx_ftz_fma_fabs_fmax_fmin_downgrade_pos_and_block_fdiv_nnan() -> None:
    ir = """
declare void @__mover_requires_positive(float)
declare void @__mover_prove_nonneg(float)
declare void @__mover_prove_positive(float)
declare float @llvm.nvvm.fabs.ftz.f32(float)
declare float @llvm.nvvm.fmax.ftz.f32(float, float)
declare float @llvm.nvvm.fmin.ftz.f32(float, float)
declare float @llvm.nvvm.fma.rn.ftz.f32(float, float, float)

define float @ftz_variants_test(float %x, float %y) {
entry:
  call void @__mover_requires_positive(float %x)
  call void @__mover_requires_positive(float %y)

  %r_abs = call float @llvm.nvvm.fabs.ftz.f32(float %x)
  call void @__mover_prove_nonneg(float %r_abs)
  call void @__mover_prove_positive(float %r_abs)
  %d_abs = fdiv float 0.000000e+00, %r_abs

  %r_max = call float @llvm.nvvm.fmax.ftz.f32(float %x, float %y)
  call void @__mover_prove_nonneg(float %r_max)
  call void @__mover_prove_positive(float %r_max)
  %d_max = fdiv float 0.000000e+00, %r_max

  %r_min = call float @llvm.nvvm.fmin.ftz.f32(float %x, float %y)
  call void @__mover_prove_nonneg(float %r_min)
  call void @__mover_prove_positive(float %r_min)

  %r_fma = call float @llvm.nvvm.fma.rn.ftz.f32(float 0.000000e+00, float 0.000000e+00, float %x)
  call void @__mover_prove_positive(float %r_fma)
  %d_fma = fdiv float 0.000000e+00, %r_fma
  %sq_fma = call float @llvm.sqrt.f32(float %r_fma)

  %s1 = fadd float %d_abs, %d_max
  %s2 = fadd float %s1, %d_fma
  %s3 = fadd float %s2, %sq_fma
  ret float %s3
}
declare float @llvm.sqrt.f32(float)
"""
    mod = parse_llvm_ir(ir)
    fn = mod.functions["ftz_variants_test"]
    res = _analyze_fp(fn)
    assert len(res.obligations) == 7
    # fabs.ftz, fmax.ftz, fmin.ftz: prove_nonneg -> PROVEN, prove_positive -> FAILED.
    for idx in (0, 2, 4):
        assert res.obligations[idx].status == "PROVEN", res.obligations[idx]
        assert res.obligations[idx + 1].status == "FAILED", res.obligations[idx + 1]
    # fma.rn.ftz(0.0, 0.0, pos_x): prove_positive -> FAILED (and retains nonneg+no_nan
    # so sqrt(%r_fma) gets `nnan`, while `fdiv 0.0, %r_fma` must NOT get `nnan`).
    assert res.obligations[6].status == "FAILED", res.obligations[6]

    # Downstream `fdiv float 0.0, %r_*` must NOT receive `nnan` because 0.0 / 0.0 is NaN.
    ir_lines = ir.splitlines()
    fdiv_lines = {
        i + 1 for i, line in enumerate(ir_lines) if "fdiv float 0.000000e+00, %r_" in line
    }
    assert len(fdiv_lines) == 3
    for line_no in fdiv_lines:
        assert "nnan" not in res.fp_fast_math_flags.get(line_no, ()), (
            f"Unsound nnan emitted on fdiv line {line_no}: {ir_lines[line_no - 1]}"
        )
    sqrt_lines = [
        i + 1 for i, line in enumerate(ir_lines) if "@llvm.sqrt.f32(float %r_fma)" in line
    ]
    assert len(sqrt_lines) == 1
    assert "nnan" in res.fp_fast_math_flags.get(sqrt_lines[0], ())


def test_bitcast_packed_int_load_pins_snap_ty_after_store_invalidation() -> None:
    ir = """
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(<8 x bfloat>)
declare void @__mover_prove_isfinite__half_8(<8 x half>)

define void @packed_pin_after_store(ptr %p, i128 %garbage) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %ld1 = load i128, ptr %p, align 16
  %v_bf = bitcast i128 %ld1 to <8 x bfloat>
  call void @__mover_prove_isfinite(<8 x bfloat> %v_bf)
  store i128 %garbage, ptr %p, align 16
  %v_hf = bitcast i128 %ld1 to <8 x half>
  call void @__mover_prove_isfinite__half_8(<8 x half> %v_hf)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    res = _analyze_fp(mod.functions["packed_pin_after_store"])
    assert len(res.obligations) == 2
    assert res.obligations[0].status == "PROVEN"
    assert res.obligations[1].status == "FAILED"


# ---------------------------------------------------------------------------
# 11. Iteration 3 Soundness Regression Tests (Sibling Pinning & Non-Stdlib Axiom Gate)
# ---------------------------------------------------------------------------


def test_bitcast_sibling_packed_int_loads_pin_across_all_patterns() -> None:
    ir = """
declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite__bf16_8(<8 x bfloat>)
declare void @__mover_prove_isfinite__bf16_1(bfloat)
declare void @__mover_prove_isfinite__f16_8(<8 x half>)

define void @two_loads_before_store(ptr %p, i128 %garbage) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %ld1 = load i128, ptr %p, align 16
  %ld2 = load i128, ptr %p, align 16
  %v_bf = bitcast i128 %ld1 to <8 x bfloat>
  call void @__mover_prove_isfinite__bf16_8(<8 x bfloat> %v_bf)
  store i128 %garbage, ptr %p, align 16
  %v_hf = bitcast i128 %ld2 to <8 x half>
  call void @__mover_prove_isfinite__f16_8(<8 x half> %v_hf)
  ret void
}

define void @int_to_int_alias_before_store(ptr %p, i128 %garbage) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %ld1 = load i128, ptr %p, align 16
  %ld2 = bitcast i128 %ld1 to <2 x i64>
  %v_bf = bitcast i128 %ld1 to <8 x bfloat>
  call void @__mover_prove_isfinite__bf16_8(<8 x bfloat> %v_bf)
  store i128 %garbage, ptr %p, align 16
  %v_hf = bitcast <2 x i64> %ld2 to <8 x half>
  call void @__mover_prove_isfinite__f16_8(<8 x half> %v_hf)
  ret void
}

define void @packed_load_plus_direct_bfloat_load_before_store(ptr %p, i128 %garbage) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %ld1 = load i128, ptr %p, align 16
  %x_bf = load bfloat, ptr %p, align 2
  call void @__mover_prove_isfinite__bf16_1(bfloat %x_bf)
  store i128 %garbage, ptr %p, align 16
  %v_hf = bitcast i128 %ld1 to <8 x half>
  call void @__mover_prove_isfinite__f16_8(<8 x half> %v_hf)
  ret void
}

define void @two_loads_store_before_both_bitcasts(ptr %p, i128 %garbage) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %ld1 = load i128, ptr %p, align 16
  %ld2 = load i128, ptr %p, align 16
  store i128 %garbage, ptr %p, align 16
  %v_bf = bitcast i128 %ld1 to <8 x bfloat>
  call void @__mover_prove_isfinite__bf16_8(<8 x bfloat> %v_bf)
  %v_hf = bitcast i128 %ld2 to <8 x half>
  call void @__mover_prove_isfinite__f16_8(<8 x half> %v_hf)
  ret void
}

define void @two_loads_same_format_after_store_still_proven(ptr %p, i128 %garbage) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %ld1 = load i128, ptr %p, align 16
  %ld2 = load i128, ptr %p, align 16
  store i128 %garbage, ptr %p, align 16
  %v_bf1 = bitcast i128 %ld1 to <8 x bfloat>
  call void @__mover_prove_isfinite__bf16_8(<8 x bfloat> %v_bf1)
  %v_bf2 = bitcast i128 %ld2 to <8 x bfloat>
  call void @__mover_prove_isfinite__bf16_8(<8 x bfloat> %v_bf2)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    for fname in (
        "two_loads_before_store",
        "int_to_int_alias_before_store",
        "packed_load_plus_direct_bfloat_load_before_store",
        "two_loads_store_before_both_bitcasts",
    ):
        res = _analyze_fp(mod.functions[fname])
        assert len(res.obligations) == 2, f"{fname}: {res.obligations}"
        assert res.obligations[0].status == "PROVEN", f"{fname}: {res.obligations}"
        assert res.obligations[1].status == "FAILED", f"{fname}: {res.obligations}"

    res_same = _analyze_fp(mod.functions["two_loads_same_format_after_store_still_proven"])
    assert len(res_same.obligations) == 2
    assert res_same.obligations[0].status == "PROVEN"
    assert res_same.obligations[1].status == "PROVEN"


def test_non_stdlib_nonuser_helper_with_axiom_does_not_leak_dataflow() -> None:
    ir = """
declare void @__mover_axiom_hex_74657374(i1)
declare void @__mover_prove(i1)

define i64 @other_entry_axiom_branch(i64 %x) !dbg !3 {
entry:
  %c = icmp eq i64 %x, 5
  call void @__mover_axiom_hex_74657374(i1 %c)
  br i1 %c, label %t, label %f
t:
  ret i64 1
f:
  ret i64 2
}

define i64 @other_nonentry_axiom_branch(i64 %x, i1 %flag) !dbg !3 {
entry:
  br i1 %flag, label %mid, label %early
early:
  ret i64 1
mid:
  %c = icmp eq i64 %x, 5
  call void @__mover_axiom_hex_74657374(i1 %c)
  br i1 %c, label %t, label %f
t:
  ret i64 1
f:
  ret i64 2
}

define { i64, ptr } @other_struct_axiom_branch(i64 %x, ptr %p) !dbg !3 {
entry:
  %c = icmp eq i64 %x, 5
  call void @__mover_axiom_hex_74657374(i1 %c)
  br i1 %c, label %t, label %f
t:
  %s1 = insertvalue { i64, ptr } poison, i64 1, 0
  %s2 = insertvalue { i64, ptr } %s1, ptr %p, 1
  ret { i64, ptr } %s2
f:
  %s3 = insertvalue { i64, ptr } poison, i64 2, 0
  %s4 = insertvalue { i64, ptr } %s3, ptr %p, 1
  ret { i64, ptr } %s4
}

define void @user_caller(i64 %x, i1 %flag, ptr %p) !dbg !4 {
entry:
  %r1 = call i64 @other_entry_axiom_branch(i64 %x)
  %ok1 = icmp eq i64 %r1, 1
  call void @__mover_prove(i1 %ok1)

  %r2 = call i64 @other_nonentry_axiom_branch(i64 %x, i1 %flag)
  %ok2 = icmp eq i64 %r2, 1
  call void @__mover_prove(i1 %ok2)

  %s = call { i64, ptr } @other_struct_axiom_branch(i64 %x, ptr %p)
  %r3 = extractvalue { i64, ptr } %s, 0
  %ok3 = icmp eq i64 %r3, 1
  call void @__mover_prove(i1 %ok3)
  ret void
}

!0 = !DIFile(filename: "other_lib.mojo", directory: "/repo")
!1 = !DIFile(filename: "user.mojo", directory: "/repo")
!3 = distinct !DISubprogram(name: "other_helper", file: !0, line: 1)
!4 = distinct !DISubprogram(name: "user_caller", file: !1, line: 1)
"""
    mod = parse_llvm_ir(ir, target_source="/repo/user.mojo")
    assert mod.functions["user_caller"].is_user_defined is True
    assert mod.functions["other_entry_axiom_branch"].is_user_defined is False
    report = verify_module(mod)
    assert len(report.obligations) == 3
    for ob in report.obligations:
        assert ob.status == "FAILED", f"Expected FAILED for axiom-bearing non-user helper: {ob}"
