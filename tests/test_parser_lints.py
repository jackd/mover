"""Unit tests for LLVM IR parser hardening (`llvm_parser.py`) and purity lints (`lints.py`)."""

from __future__ import annotations

from mover.lints import analyze_pure_fn_assumes, is_pure_value_function
from mover.llvm_parser import _consume_llvm_type, parse_llvm_ir, parse_llvm_type
from mover.prover import verify_module
from mover.vir import (
    PTR_TYPE,
    CallInst,
    CastInst,
    CondBrTerm,
    GepInst,
    ICmpInst,
    IntrinsicInst,
    PhiInst,
    SelectInst,
    UnknownInst,
    VIRType,
)


def test_parse_all_seven_cast_ops_and_verify_module_compat() -> None:
    ir = """\
source_filename = "casts.mojo"

define dso_local i64 @cast_gallery(i32 %a, i64 %b, ptr %p, ptr addrspace(3) %smem) {
entry:
  %z1 = zext i32 %a to i64
  %z2 = zext nneg i32 %a to i64
  %s1 = sext i32 %a to i64
  %t1 = trunc nuw nsw i64 %b to i32
  %p2i = ptrtoint ptr %p to i64
  %i2p = inttoptr i64 %b to ptr
  %asc = addrspacecast ptr addrspace(3) %smem to ptr addrspace(1)
  %bc = bitcast ptr addrspace(1) %asc to ptr
  %ok = icmp sge i64 %z2, 0
  call void @__mover_prove(i1 %ok)
  ret i64 %p2i
}

declare void @__mover_prove(i1)
"""
    mod = parse_llvm_ir(ir)
    fn = mod.functions["cast_gallery"]
    casts = [inst for inst in fn.blocks[0].instructions if isinstance(inst, CastInst)]
    assert [c.op for c in casts] == [
        "zext",
        "zext",
        "sext",
        "trunc",
        "ptrtoint",
        "inttoptr",
        "addrspacecast",
        "bitcast",
    ]
    assert all(c.ir_line > 0 for c in casts)

    asc = casts[6]
    assert asc.src_ty == VIRType(kind="ptr", raw="ptr addrspace(3)")
    assert asc.dst_ty == VIRType(kind="ptr", raw="ptr addrspace(1)")
    assert asc.val.var == "%smem"

    p2i = casts[4]
    assert p2i.src_ty == PTR_TYPE
    assert p2i.dst_ty.kind == "int" and p2i.dst_ty.bits == 64
    assert p2i.val.var == "%p"

    # Prover runs cleanly across all 7 cast ops without crashing.
    rep = verify_module(mod)
    assert rep.ok
    assert rep.proven_count == 1


def test_consume_ptr_addrspace_across_types_params_and_instructions() -> None:
    assert parse_llvm_type("ptr") == PTR_TYPE
    assert parse_llvm_type("ptr addrspace(1)") == VIRType(kind="ptr", raw="ptr addrspace(1)")
    ty, rest = _consume_llvm_type("ptr addrspace(3) %smem, i64 %n")
    assert ty == VIRType(kind="ptr", raw="ptr addrspace(3)")
    assert rest == "%smem, i64 %n"

    struct_ty = parse_llvm_type("{ ptr addrspace(1), i64 }")
    assert struct_ty.kind == "struct"
    assert struct_ty.fields[0] == VIRType(kind="ptr", raw="ptr addrspace(1)")
    assert struct_ty.fields[1].kind == "int"

    ir = (
        'source_filename = "addrspace.mojo"\n\n'
        "define ptx_kernel ptr addrspace(1) @addrspace_ops("
        "ptr addrspace(1) align 16 %g, ptr addrspace(3) %s, i64 %idx, i1 %flag) {\n"
        "entry:\n"
        "  br label %body\n"
        "body:\n"
        "  %phi_p = phi ptr addrspace(3) [ %s, %entry ]\n"
        "  %gep = getelementptr inbounds float, ptr addrspace(1) %g, i64 %idx\n"
        "  %cmp = icmp ne ptr addrspace(1) %gep, null\n"
        "  %sel = select i1 %cmp, ptr addrspace(1) %gep, ptr addrspace(1) %g\n"
        "  %ld = load volatile ptr addrspace(4), ptr addrspace(3) %phi_p, align 8\n"
        "  ret ptr addrspace(1) %sel\n"
        "}\n"
    )
    mod = parse_llvm_ir(ir)
    fn = mod.functions["addrspace_ops"]
    assert fn.ret_ty == VIRType(kind="ptr", raw="ptr addrspace(1)")
    assert fn.params[0].name == "%g"
    assert fn.params[0].ty == VIRType(kind="ptr", raw="ptr addrspace(1)")
    assert fn.params[1].name == "%s"
    assert fn.params[1].ty == VIRType(kind="ptr", raw="ptr addrspace(3)")

    body_insts = fn.blocks[1].instructions
    phi = body_insts[0]
    assert isinstance(phi, PhiInst)
    assert phi.ty == VIRType(kind="ptr", raw="ptr addrspace(3)")
    assert phi.incoming[0][0].var == "%s"

    gep = body_insts[1]
    assert isinstance(gep, GepInst)
    assert gep.base.var == "%g"
    assert gep.base.ty == VIRType(kind="ptr", raw="ptr addrspace(1)")
    assert gep.elem_bytes == 4

    cmp_inst = body_insts[2]
    assert isinstance(cmp_inst, ICmpInst)
    assert cmp_inst.ty == VIRType(kind="ptr", raw="ptr addrspace(1)")
    assert cmp_inst.lhs.var == "%gep"

    sel = body_insts[3]
    assert isinstance(sel, SelectInst)
    assert sel.ty == VIRType(kind="ptr", raw="ptr addrspace(1)")
    assert sel.true_val.var == "%gep"

    ld = body_insts[4]
    assert isinstance(ld, UnknownInst)
    assert ld.ty == VIRType(kind="ptr", raw="ptr addrspace(4)")


def test_parse_calls_with_fast_math_flags_and_llvm22_attributes() -> None:
    ir = (
        'source_filename = "calls_llvm22.mojo"\n\n'
        "define dso_local noundef range(i64 0, 16) i64 @attr_heavy("
        "ptr addrspace(1) noalias noundef nonnull align 16 captures(none) "
        "nocreateundeforpoison writable dead_on_unwind dereferenceable_or_null(64) %p, "
        "i64 noundef nneg range(i64 0, -9223372036854775808) %x) "
        "local_unnamed_addr #0 memory(none) {\n"
        "entry:\n"
        "  %f1 = call contract float @fma_helper(float %0, float %1)\n"
        "  %f2 = tail call fast nnan ninf nsz arcp contract afn reassoc "
        "fastcc float @fast_math_fn(float noundef %f1) #1 nounwind willreturn\n"
        "  %r1 = call coldcc noundef nocreateundeforpoison nneg range(i64 0, 16) "
        "i64 @llvm22_callee(ptr addrspace(1) nocreateundeforpoison writable "
        "dead_on_unwind dereferenceable_or_null(64) captures(address: is_null) %p, "
        "i64 nneg range(i64 0, 1024) %x) nounwind memory(read) "
        '[ "align"(ptr addrspace(1) %p, i64 16) ]\n'
        "  %v1 = call i32 (ptr, ...) @printf("
        "ptr noundef nonnull dereferenceable(1) %p, i64 noundef %r1) #2\n"
        "  %mx = call noundef range(i64 0, 1024) i64 @llvm.umax.i64("
        "i64 nneg %x, i64 4) nounwind willreturn memory(none)\n"
        "  ret i64 %mx\n"
        "}\n"
    )
    mod = parse_llvm_ir(ir)
    assert "attr_heavy" in mod.functions
    fn = mod.functions["attr_heavy"]
    assert [p.name for p in fn.params] == ["%p", "%x"]
    assert fn.params[0].ty == VIRType(kind="ptr", raw="ptr addrspace(1)")

    insts = fn.blocks[0].instructions
    assert len(insts) == 5
    assert not any(isinstance(i, UnknownInst) for i in insts)

    c0, c1, c2, c3, c4 = insts
    assert isinstance(c0, CallInst) and c0.callee == "fma_helper"
    assert isinstance(c1, CallInst) and c1.callee == "fast_math_fn"
    assert c1.args[0].var == "%f1"
    assert isinstance(c2, CallInst) and c2.callee == "llvm22_callee"
    assert [a.var for a in c2.args] == ["%p", "%x"]
    assert isinstance(c3, CallInst) and c3.callee == "printf"
    assert [a.var for a in c3.args] == ["%p", "%r1"]
    assert isinstance(c4, IntrinsicInst) and c4.name == "umax"


def test_is_pure_value_function_rejects_unparsed_calls_and_invokes() -> None:
    ir = """\
source_filename = "purity.mojo"

define dso_local i64 @genuinely_pure_with_call_ssa_names(i64 %x) {
entry:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  %call = add i64 %x, 1
  %my_call_2 = fadd float 1.0, 2.0
  ret i64 %call
}

define dso_local i64 @impure_indirect_value_call(ptr %fn_ptr, i64 %x) {
entry:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  %r = call i64 %fn_ptr(i64 %x)
  ret i64 %r
}

define dso_local i64 @impure_indirect_void_call(ptr %fn_ptr, i64 %x) {
entry:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  call void %fn_ptr(i64 %x)
  ret i64 %x
}

define dso_local i64 @impure_invoke_value(i64 %x) personality ptr @__gxx_personality_v0 {
entry:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  %r = invoke i64 @may_throw(i64 %x) to label %cont unwind label %lpad
cont:
  ret i64 %r
lpad:
  unreachable
}

define dso_local i64 @impure_invoke_void(i64 %x) personality ptr @__gxx_personality_v0 {
entry:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  invoke void @may_throw_void(i64 %x) to label %cont unwind label %lpad
cont:
  ret i64 %x
lpad:
  unreachable
}

define dso_local i64 @impure_fastmath_call(i64 %x, float %y) {
entry:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  %f = call contract float @external_side_effect(float %y)
  ret i64 %x
}
"""
    mod = parse_llvm_ir(ir)

    pure_fn = mod.functions["genuinely_pure_with_call_ssa_names"]
    assert is_pure_value_function(pure_fn) is True
    assert len(analyze_pure_fn_assumes(pure_fn)) == 1

    for impure_name in (
        "impure_indirect_value_call",
        "impure_indirect_void_call",
        "impure_invoke_value",
        "impure_invoke_void",
        "impure_fastmath_call",
    ):
        fn = mod.functions[impure_name]
        assert is_pure_value_function(fn) is False, f"{impure_name} must NOT be classified pure!"
        assert analyze_pure_fn_assumes(fn) == []


def test_is_pure_value_function_rejects_atomicrmw_cmpxchg_callbr_and_volatile_loads() -> None:
    ir = """\
source_filename = "stealth_impure.mojo"

define dso_local i64 @atomic_inc(ptr %p) {
entry:
  %old = atomicrmw add ptr %p, i64 1 seq_cst, align 8
  ret i64 %old
}

define dso_local i64 @quoted_atomic_inc(ptr %p) {
entry:
  %"old.val" = atomicrmw add ptr %p, i64 1 seq_cst, align 8
  ret i64 %"old.val"
}

define dso_local i64 @cas_fn(ptr %p, i64 %x) {
entry:
  %pair = cmpxchg ptr %p, i64 0, i64 %x acq_rel monotonic, align 8
  %old = extractvalue { i64, i1 } %pair, 0
  ret i64 %old
}

define dso_local i64 @asm_callbr(i64 %x) {
entry:
  callbr void asm sideeffect "", ""() to label %ft []
ft:
  ret i64 %x
}

define dso_local i64 @value_callbr(i64 %x) {
entry:
  %r = callbr i64 asm sideeffect "", "=r"() to label %ft []
ft:
  ret i64 %r
}

define dso_local i64 @volatile_load_fn(ptr %p) {
entry:
  %v = load volatile i64, ptr %p, align 8
  ret i64 %v
}

define dso_local i64 @atomic_load_fn(ptr %p) {
entry:
  %v = load atomic i64, ptr %p acquire, align 8
  ret i64 %v
}

define dso_local i64 @va_arg_fn(ptr %ap) {
entry:
  %v = va_arg ptr %ap, i64
  ret i64 %v
}
"""
    mod = parse_llvm_ir(ir)
    assert len(mod.functions) == 8
    for name, fn in mod.functions.items():
        assert is_pure_value_function(fn) is False, f"{name} falsely classified pure!"
        assert analyze_pure_fn_assumes(fn) == []


def test_parse_llvm22_initializes_and_allocsize_attributes() -> None:
    ir = (
        'source_filename = "init_attrs.mojo"\n\n'
        "define dso_local ptr @init_caller("
        "ptr writable initializes((0, 64)) %fmt, "
        "ptr writable initializes((0, 8), (16, 24)) %buf, "
        "i64 %n, i64 %m) {\n"
        "entry:\n"
        "  call void @init_callee("
        "ptr writable initializes((0, 64)) %fmt, "
        "ptr noundef writable initializes((0, 8), (16, 24)) %buf)\n"
        "  %mem = call noalias allocsize(0, 1) ptr @alloc_helper(i64 %n, i64 %m)\n"
        "  ret ptr %mem\n"
        "}\n"
    )
    mod = parse_llvm_ir(ir)
    fn = mod.functions["init_caller"]
    assert [p.name for p in fn.params] == ["%fmt", "%buf", "%n", "%m"]

    c0, c1 = fn.blocks[0].instructions
    assert isinstance(c0, CallInst) and c0.callee == "init_callee"
    assert [a.var for a in c0.args] == ["%fmt", "%buf"]
    assert isinstance(c1, CallInst) and c1.callee == "alloc_helper"
    assert [a.var for a in c1.args] == ["%n", "%m"]


def test_parse_multiple_trailing_metadata_attachments_and_define_headers() -> None:
    ir = """\
source_filename = "multi_md.mojo"

define dso_local i64 @md_fn(ptr %p, i64 %x) !dbg !4 !prof !6 { ; header comment !dbg !999
entry:
  %p2i_a = ptrtoint ptr %p to i64, !noundef !{}
  %p2i_b = ptrtoint ptr %p to i64, !annotation !7, !dbg !5
  %p2i_c = ptrtoint ptr %p to i64, !dbg !5, !annotation !7 ; inline comment !dbg !999
  %cond = icmp sgt i64 %x, 0, !annotation !7, !dbg !5, !prof !8
  br i1 %cond, label %t, label %f, !prof !6, !dbg !5
t:
  ret i64 %p2i_b, !dbg !5, !annotation !7
f:
  ret i64 %p2i_c, !annotation !7
}

define dso_local i64 @md_fn_inline_prof(i64 %x) !prof !{!"function_entry_count", i64 100} !dbg !9 {
entry:
  ret i64 %x
}

!1 = !DIFile(filename: "multi_md.mojo", directory: "/workspace")
!4 = distinct !DISubprogram(name: "md_fn_pretty", file: !1, line: 10)
!5 = !DILocation(line: 14, column: 7, scope: !4)
!9 = distinct !DISubprogram(name: "md_inline_pretty", file: !1, line: 30)
"""
    mod = parse_llvm_ir(ir, target_source="/workspace/multi_md.mojo")
    fn = mod.functions["md_fn"]
    assert fn.is_user_defined is True
    assert fn.display_name == "md_fn_pretty"
    assert fn.loc is not None and fn.loc.line == 10

    fn2 = mod.functions["md_fn_inline_prof"]
    assert fn2.is_user_defined is True
    assert fn2.display_name == "md_inline_pretty"
    assert fn2.loc is not None and fn2.loc.line == 30

    entry_blk = fn.blocks[0]
    assert len(entry_blk.instructions) == 4
    c_a, c_b, c_c, cmp_inst = entry_blk.instructions
    for cast_inst in (c_a, c_b, c_c):
        assert isinstance(cast_inst, CastInst)
        assert cast_inst.op == "ptrtoint"
        assert cast_inst.dst_ty.kind == "int" and cast_inst.dst_ty.bits == 64
        assert cast_inst.val.var == "%p"
    assert c_a.loc is None
    assert c_b.loc is not None and c_b.loc.line == 14 and c_b.loc.column == 7
    assert c_c.loc is not None and c_c.loc.line == 14 and c_c.loc.column == 7

    assert isinstance(cmp_inst, ICmpInst)
    assert cmp_inst.pred == "sgt"
    assert cmp_inst.lhs.var == "%x" and cmp_inst.rhs.const_int == 0
    assert cmp_inst.loc is not None and cmp_inst.loc.line == 14

    term = entry_blk.terminator
    assert isinstance(term, CondBrTerm)
    assert term.cond.var == "%cond"
    assert term.true_target == "t" and term.false_target == "f"
    assert term.loc is not None and term.loc.line == 14


def test_parse_quoted_parameter_names_align_with_body_operands() -> None:
    ir = """\
source_filename = "quoted_params.mojo"

define dso_local i64 @quoted_fn(i64 noundef %"arg.0", ptr align 16 %"buf,1") {
entry:
  %req_lo = icmp sgt i64 %"arg.0", 10
  %req_hi = icmp sle i64 %"arg.0", 1000
  %req = and i1 %req_lo, %req_hi
  call void @__mover_requires(i1 %req)
  %"sum.0" = add i64 %"arg.0", 5
  %goal = icmp sgt i64 %"sum.0", 15
  call void @__mover_prove(i1 %goal)
  ret i64 %"sum.0"
}

declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
"""
    mod = parse_llvm_ir(ir)
    fn = mod.functions["quoted_fn"]
    assert [p.name for p in fn.params] == ['%"arg.0"', '%"buf,1"']
    rep = verify_module(mod)
    assert rep.ok
    assert rep.proven_count == 1
