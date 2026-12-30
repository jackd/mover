"""Milestone M2 comprehensive unit & live Mojo 1.3.0 integration tests for:
- Feature F5: `ptrtoint` & pointer casts, loop guards (`SGT`/`ULT`/`ULE`/`NE`/countdown),
  `(4,8,16,32,64)` strides, strided upper-bound strengthening (`verified_body_facts`
  isolated from `exit_pc`), nested child-loop `collect_facts=True` export, and
  `_check_uncond_holds` via `_check_entails`.
- Feature F6: `ProofObligation` (`ObligationResult`) schema, real Mojo names (`addr(p)`,
  `len(p)`, `<p>.field<k>`, multi-`PhiInst` loop var disambiguation, `__mojo_main_prototype`
  -> `main`, specific loop `PtrContractInst` details), cone-of-influence filtering,
  `SAT`-only `[-16, 64]` minimization, boundary constant tags, callee `requires`
  location/snippet (including `--comments` remapping), and actionable `hint`s.
- Feature F7 (Prover): `param_noalias`, `div_rem_rewrites`, `disjoint_slice_scopes`,
  and fail-closed per-function & module-wide fact suppression.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import z3

from mover.diagnostics import (
    INT32_MAX,
    INT32_MIN,
    INT64_MAX,
    INT64_MIN,
    UINT32_MAX,
    build_obligation_hint,
    extract_mojo_fn_body_idents,
    extract_mojo_loop_var_name,
    extract_mojo_param_names,
    format_counterexample,
)
from mover.ir_lower import verify_llvm_ir_syntax
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import build_verified, verify_file
from mover.prover import (
    DisjointSliceScopeFact,
    DivRemRewriteFact,
    ModuleVerifier,
    ObligationResult,
    ProofObligation,
    ProvenFunctionFacts,
    verify_module,
)
from mover.vir import VOID_TYPE, BinOpInst, SourceLoc, VIRType
from mover.vir import ProofObligation as VirProofObligation

FIXTURES = Path(__file__).parent / "fixtures"
HAS_LLVM20 = shutil.which("opt-22") is not None


# ---------------------------------------------------------------------------
# 1. Schema, Parser `BinOpInst.ir_line`, and Export Contracts
# ---------------------------------------------------------------------------


def test_schema_exports_and_binop_ir_line() -> None:
    assert ProofObligation is ObligationResult
    assert VirProofObligation is ObligationResult

    ob_ok = ProofObligation(
        kind="prove",
        function="k",
        loc=SourceLoc("k.mojo", 4, 5),
        status="PROVEN",
        detail="`mover.prove(...)` obligation",
    )
    assert ob_ok.counterexample == {}
    assert ob_ok.callee_loc is None
    assert ob_ok.callee_snippet is None
    assert ob_ok.unknown_reason is None
    assert ob_ok.hint is None

    div_fact = DivRemRewriteFact(
        ir_line=12,
        op="sdiv",
        nonneg_operands=True,
        exact_div=True,
        const_pow2_shift=4,
        dynamic_pow2_divisor=False,
    )
    assert div_fact.ir_line == 12
    assert div_fact.const_pow2_shift == 4

    scope_fact = DisjointSliceScopeFact(
        marker_ir_line=10,
        is_function_entry=True,
        lhs_LoadStoreLines=frozenset({14, 15}),
        rhs_LoadStoreLines=frozenset({18}),
    )
    assert scope_fact.lhs_load_store_lines == frozenset({14, 15})
    assert scope_fact.rhs_load_store_lines == frozenset({18})

    fn_facts = ProvenFunctionFacts(linkage_name="f", display_name="f")
    assert fn_facts.param_noalias == frozenset()
    assert fn_facts.div_rem_rewrites == {}
    assert fn_facts.disjoint_slice_scopes == ()

    ir = """\
define i64 @test_binop_line(i64 %0) !dbg !4 {
entry:
  %1 = sdiv i64 %0, 16
  %2 = srem i64 %0, 16
  %3 = add i64 %1, %2
  ret i64 %3
}
!1 = !DIFile(filename: "unit.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "test_binop_line", file: !1, line: 1)
"""
    mod = parse_llvm_ir(ir, target_source="/repo/unit.mojo")
    insts = mod.functions["test_binop_line"].blocks[0].instructions
    assert isinstance(insts[0], BinOpInst) and insts[0].ir_line == 3
    assert isinstance(insts[1], BinOpInst) and insts[1].ir_line == 4
    assert isinstance(insts[2], BinOpInst) and insts[2].ir_line == 5


# ---------------------------------------------------------------------------
# 2. Feature F5: `ptrtoint` & Pointer Cast Provenance (Unit IR + Soundness)
# ---------------------------------------------------------------------------


def test_f5_ptrtoint_bitcast_addrspacecast_and_inttoptr_soundness() -> None:
    ir = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_requires_aligned(ptr, i64)
declare void @__mover_prove_aligned(ptr, i64)
declare void @__mover_requires_nonnull(ptr)
declare void @__mover_prove_nonnull(ptr)

define float @ptrtoint_and_flat_casts(ptr addrspace(1) %gptr) !dbg !4 {
entry:
  %p0 = addrspacecast ptr addrspace(1) %gptr to ptr
  %p1 = bitcast ptr %p0 to ptr
  call void @__mover_requires_aligned(ptr %p1, i64 16)
  call void @__mover_requires_nonnull(ptr %p1)
  %addr = ptrtoint ptr %p1 to i64
  %rem = srem i64 %addr, 16
  %aligned = icmp eq i64 %rem, 0
  call void @__mover_prove(i1 %aligned)
  call void @__mover_prove_nonnull(ptr %p0)
  br i1 %aligned, label %fast, label %slow
fast:
  %gep = getelementptr float, ptr %p1, i64 4
  %v = load float, ptr %gep, align 4
  ret float %v
slow:
  %vs = load float, ptr %p1, align 4
  ret float %vs
}

define float @ptrtoint_contract_only_upgrades_align(ptr %p) !dbg !5 {
entry:
  %addr = ptrtoint ptr %p to i64
  %m = and i64 %addr, 31
  %ok = icmp eq i64 %m, 0
  call void @__mover_requires(i1 %ok)
  %v = load float, ptr %p, align 4
  ret float %v
}

!1 = !DIFile(filename: "casts.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "ptrtoint_and_flat_casts", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "ptrtoint_contract_only_upgrades_align", file: !1, line: 20)
"""
    mod = parse_llvm_ir(ir, target_source="/repo/casts.mojo")
    rep = verify_module(mod, collect_facts=True)
    assert rep.ok, rep.format_text()
    assert rep.proven_count == 2
    assert rep.proven_facts is not None

    f1 = rep.proven_facts.functions["ptrtoint_and_flat_casts"]
    # `br i1 %aligned` at line 19 folds to True, and `load` at line 22 upgrades 4 -> 16!
    assert f1.branch_folds == {19: True}
    assert f1.mem_align_upgrades == {22: 16}

    f2 = rep.proven_facts.functions["ptrtoint_contract_only_upgrades_align"]
    # `requires((Int(p) & 31) == 0)` upgrades `align 4` -> `align 32`!
    assert f2.mem_align_upgrades == {35: 32}

    # Negative controls: misaligned `p + 1` (`+4B`) and unconstrained `inttoptr` MUST fail!
    bad_ir = """\
declare void @__mover_requires_aligned(ptr, i64)
declare void @__mover_prove(i1)
declare void @__mover_prove_aligned(ptr, i64)

define void @misaligned_ptrtoint(ptr %p) !dbg !4 {
entry:
  call void @__mover_requires_aligned(ptr %p, i64 16)
  %p_off = getelementptr i8, ptr %p, i64 1
  %addr = ptrtoint ptr %p_off to i64
  %m = and i64 %addr, 15
  %ok = icmp eq i64 %m, 0
  call void @__mover_prove(i1 %ok)
  ret void
}

define void @unconstrained_inttoptr(i64 %raw) !dbg !5 {
entry:
  %p = inttoptr i64 %raw to ptr
  call void @__mover_prove_aligned(ptr %p, i64 16)
  ret void
}

!1 = !DIFile(filename: "bad_casts.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "misaligned_ptrtoint", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "unconstrained_inttoptr", file: !1, line: 10)
"""
    bad_rep = verify_module(
        parse_llvm_ir(bad_ir, target_source="/repo/bad_casts.mojo"), collect_facts=True
    )
    assert not bad_rep.ok
    assert bad_rep.failed_count == 2
    # Soundness suppression: zero facts exported when any obligation fails!
    assert bad_rep.proven_facts is not None
    assert bad_rep.proven_facts.functions == {}


# ---------------------------------------------------------------------------
# 3. Feature F5 + F7: Batched Live Mojo 1.3.0 Loops, Strides, Strengthening & Child Facts
# ---------------------------------------------------------------------------


def test_f5_and_f7_live_mojo_loops_strides_strengthening_and_facts(tmp_path: Path) -> None:
    mojo_src = tmp_path / "m2_f5_f7_valid.mojo"
    mojo_src.write_text(
        """\
from mover import (
    axiom_aligned,
    ensures,
    invariant,
    prove,
    prove_aligned,
    prove_disjoint_slices,
    requires,
    requires_aligned,
    requires_disjoint_slices,
)


@no_inline
def ptrtoint_branch_and_load(buf: Span[Float32, MutAnyOrigin], n: Int) -> Float32:
    requires(n >= 4 and n <= len(buf))
    requires_aligned[16](buf)
    var p = buf.unsafe_ptr()
    prove((Int(p) & 15) == 0)
    prove(Int(p) % 16 == 0)
    if Int(p) % 16 == 0:
        return p[0]
    return 0.0


@no_inline
def all_loop_guards_and_pow2_strides(
    buf: Span[Float32, MutAnyOrigin],
    n: Int,
    step32: Int,
    step64: Int,
    ulim: UInt64,
) -> Int:
    requires(n >= 0 and n <= len(buf) and n % 64 == 0)
    requires(step32 == 32 and step64 == 64)
    requires(ulim <= 1024)
    requires_aligned[64](buf)
    var p = buf.unsafe_ptr()

    # 1) Reversed `SGT` guard (`while n > i`)
    var i = 0
    while n > i:
        prove(i >= 0 and i < n)
        i += 1
    prove(i == n)

    # 2) Countdown `SGT` guard (`while k > 0`) + countdown `range(n - 1, -1, -1)`
    var k = n
    while k > 0:
        prove(k >= 1 and k <= n)
        k -= 1
    prove(k == 0)

    for r in range(n - 1, -1, -1):
        prove(r >= 0 and r < n)

    # 3) `NE` guard (`while m != n`) with stride 8 and `n % 8 == 0`
    var m = 0
    while m != n:
        prove(m >= 0 and m + 8 <= n)
        m += 8
    prove(m == n)

    # 4) Unsigned `ULT` guard (`UInt64`)
    var u: UInt64 = 0
    while u < ulim:
        prove(u < ulim and u <= 1024)
        u += 1

    # 5) Symbolic pow2 strides 32 and 64 (`for s in range(0, n, step32)` / `step64`)
    for s32 in range(0, n, step32):
        prove(s32 % 32 == 0 and s32 + 32 <= n)
        prove_aligned[64](p.unsafe_offset(s32 * 2))

    for s64 in range(0, n, step64):
        prove(s64 % 64 == 0 and s64 + 64 <= n)
        prove_aligned[64](p.unsafe_offset(s64))

    return i + m


@no_inline
def strided_2d_nonlinear_and_exit_uncond(
    buf: Span[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
) -> Int:
    requires(rows >= 0 and rows <= 4096 and rows % 16 == 0)
    requires(cols >= 1 and cols <= 4096 and cols % 4 == 0)
    requires(rows * cols <= len(buf))
    requires_aligned[16](buf)
    var p = buf.unsafe_ptr()

    var acc = 0
    for r in range(0, rows, 16):
        invariant(acc <= r * cols)
        for c in range(0, cols, 4):
            var flat_end = (r + 15) * cols + (c + 3)
            prove(flat_end < rows * cols)
            if c < cols:
                var q = (r * cols + c) // 4
                p[r * cols + c] = p[r * cols + c] + Float32(q)
        acc += 16 * cols

    ensures(acc <= rows * cols)
    return acc


@no_inline
def contract_free_loop_div(n: Int) -> Int:
    var acc = 0
    for i in range(n):
        acc += i // 16
    return acc


@no_inline
def swiglu_entry_slices(
    gate: Span[Float32, MutAnyOrigin],
    up: Span[Float32, MutAnyOrigin],
    d: Int,
):
    requires(d >= 0 and d <= len(gate) and d <= len(up) and d % 4 == 0)
    requires_disjoint_slices(gate, up)
    for i in range(d):
        gate[i] = gate[i] * up[i]


def main():
    var mem = List[Float32](length=128, fill=1.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=mem.unsafe_ptr(), length=128)
    axiom_aligned[64, "host test buffer"](sp)
    _ = ptrtoint_branch_and_load(sp, 16)
    _ = all_loop_guards_and_pow2_strides(sp, 64, 32, 64, 16)
    _ = strided_2d_nonlinear_and_exit_uncond(sp, 16, 4)
    _ = contract_free_loop_div(32)
    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=mem.unsafe_ptr(), length=8)
    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=mem.unsafe_ptr().unsafe_offset(8), length=8)
    prove_disjoint_slices(gate, up)
    swiglu_entry_slices(gate, up, 8)
""",
        encoding="utf-8",
    )

    rep = verify_file(mojo_src, cache_dir=tmp_path / "cache", collect_facts=True)
    assert rep.ok, rep.format_text()
    assert rep.failed_count == 0
    assert rep.unknown_count == 0
    assert rep.proven_facts is not None

    by_disp = {f.display_name: f for f in rep.proven_facts.functions.values()}

    # F5: `ptrtoint_branch_and_load` folded `if Int(p) % 16 == 0` and upgraded `p[0]` to align 16!
    f_pti = by_disp["ptrtoint_branch_and_load"]
    assert True in f_pti.branch_folds.values()
    assert 16 in f_pti.mem_align_upgrades.values()

    # F5 + F7: `strided_2d_nonlinear_and_exit_uncond` exported child-loop align upgrades,
    # branch folds, and div_rem_rewrites!
    f_2d = by_disp["strided_2d_nonlinear_and_exit_uncond"]
    assert 16 in f_2d.mem_align_upgrades.values()
    assert True in f_2d.branch_folds.values()
    assert any(
        df.nonneg_operands and df.const_pow2_shift == 2 for df in f_2d.div_rem_rewrites.values()
    )

    # F7 (Synthesis Rule 4): 0-contract function `contract_free_loop_div` exports `i // 16`!
    f_cf = by_disp["contract_free_loop_div"]
    assert any(
        df.op == "sdiv" and df.nonneg_operands and df.const_pow2_shift == 4
        for df in f_cf.div_rem_rewrites.values()
    )

    # F7: `swiglu_entry_slices` exports `is_function_entry=True` disjoint slice scope
    # even after short-circuit `requires(d >= 0 and d <= len(gate) and ...)` diamond!
    f_sw = by_disp["swiglu_entry_slices"]
    assert len(f_sw.disjoint_slice_scopes) == 1
    sc = f_sw.disjoint_slice_scopes[0]
    assert sc.is_function_entry is True
    assert len(sc.lhs_LoadStoreLines) >= 2  # load gate[i] + store gate[i]
    assert len(sc.rhs_LoadStoreLines) >= 1  # load up[i]
    assert not (sc.lhs_LoadStoreLines & sc.rhs_LoadStoreLines)


def test_f5_strided_body_facts_do_not_make_exit_unsat_and_catch_traps(tmp_path: Path) -> None:
    """Verify `verified_body_facts` never leaks into `exit_pc` and loop traps refute."""
    mojo_traps = tmp_path / "m2_f5_traps.mojo"
    mojo_traps.write_text(
        """\
from mover import prove, requires


@no_inline
def post_strided_loop_false_must_fail(n: Int):
    requires(n >= 0 and n <= 1024 and n % 16 == 0)
    var acc = 0
    for i in range(0, n, 16):
        acc += i
    prove(acc < 0)


@no_inline
def fake_add_in_unit_stride_loop_must_fail(n: Int):
    requires(n >= 16 and n <= 1024 and n % 16 == 0)
    var sink = 0
    for i in range(n):
        var fake = i + 16
        sink += fake
        prove(i + 16 <= n)


@no_inline
def countdown_first_iter_k_lt_n_must_fail(n: Int):
    requires(n >= 1 and n <= 64)
    var k = n
    while k > 0:
        prove(k < n)
        k -= 1


@no_inline
def ne_loop_unaligned_stride_must_fail(n: Int):
    requires(n >= 0 and n <= 64)
    var m = 0
    while m != n:
        prove(m < n)
        m += 8


def main():
    post_strided_loop_false_must_fail(32)
    fake_add_in_unit_stride_loop_must_fail(32)
    countdown_first_iter_k_lt_n_must_fail(8)
    ne_loop_unaligned_stride_must_fail(8)
""",
        encoding="utf-8",
    )
    rep = verify_file(mojo_traps, cache_dir=tmp_path / "cache")
    assert not rep.ok
    failed_fns = {ob.function for ob in rep.obligations if ob.status == "FAILED"}
    assert failed_fns == {
        "post_strided_loop_false_must_fail",
        "fake_add_in_unit_stride_loop_must_fail",
        "countdown_first_iter_k_lt_n_must_fail",
        "ne_loop_unaligned_stride_must_fail",
    }


# ---------------------------------------------------------------------------
# 4. Feature F6: Real Mojo Names, COI, Minimization, Boundary Tags, Callee Context & Hints
# ---------------------------------------------------------------------------


def test_f6_diagnostics_unit_helpers_and_boundary_formatting(tmp_path: Path) -> None:
    sample = tmp_path / "sig_sample.mojo"
    sample.write_text(
        """\
def multi_sig[
    dtype: DType,  # inline comment with ) paren
](
    self,
    mut dst: Span[Float32, MutAnyOrigin],  # comment with , comma
    read src: Span[Float32, ImmutAnyOrigin],
    ref [MutAnyOrigin] scratch: List[Float32],
    *,
    limit: Int = 64,
):
    for row_idx in range(limit):  # loop comment
        while limit > col_k:
            pass
""",
        encoding="utf-8",
    )
    params = extract_mojo_param_names(SourceLoc(str(sample), 1, 1))
    assert params == ["self", "dst", "src", "scratch", "limit"]
    assert extract_mojo_loop_var_name(SourceLoc(str(sample), 11, 5)) == "row_idx"
    assert (
        extract_mojo_loop_var_name(SourceLoc(str(sample), 12, 9), exclude_names=frozenset(params))
        == "col_k"
    )

    ce = {
        "a_max": INT64_MAX,
        "b_min": INT64_MIN,
        "c32": INT32_MAX,
        "d32": INT32_MIN,
        "u32": UINT32_MAX,
        "small": 0,
    }
    rendered = format_counterexample(ce)
    assert f"a_max={INT64_MAX} (INT64_MAX)" in rendered
    assert f"b_min={INT64_MIN} (INT64_MIN)" in rendered
    assert f"c32={INT32_MAX} (INT32_MAX)" in rendered
    assert f"d32={INT32_MIN} (INT32_MIN)" in rendered
    assert f"u32={UINT32_MAX} (UINT32_MAX)" in rendered
    assert "small=0" in rendered and "small=0 (" not in rendered

    for reason in (
        "overflow_unguarded",
        "dropped_compound_assumption",
        "unsupported_int_op",
        "path_limit",
        "loop_unsupported",
        "solver_timeout",
    ):
        h = build_obligation_hint(
            status="UNKNOWN",
            kind="prove",
            detail="`mover.prove(...)` obligation",
            counterexample={},
            unknown_reason=reason,
        )
        assert h is not None and len(h) > 15


def test_f6_live_mojo_counterexamples_names_coi_minimization_and_main(tmp_path: Path) -> None:
    mojo_diag = tmp_path / "m2_f6_diag.mojo"
    mojo_diag.write_text(
        """\
from mover import (
    prove,
    prove_aligned,
    prove_disjoint,
    prove_nonnull,
    requires,
    requires_aligned,
)


@no_inline
def callee_needs_even_range(val: Int):
    requires(
        val >= 0
        and val <= 128
        and val % 2 == 0
    )


@no_inline
def caller_violates_callee(x: Int):
    requires(x >= 0 and x <= 10)
    callee_needs_even_range(x)


@no_inline
def span_oob_and_strided_loop_var(
    dst: Span[Float32, MutAnyOrigin],
    n: Int,
) -> Float32:
    requires(n >= 4 and n % 4 == 0)
    var acc: Float32 = 0.0
    for col_idx in range(0, n, 4):
        prove(col_idx < len(dst))
        acc += Float32(col_idx)
    return acc


@no_inline
def coi_drops_unused_params(
    x: Int,
    unused_a: Int,
    unused_b: Int,
    unused_c: Int,
    unused_d: Int,
):
    requires(
        x >= 0
        and unused_a >= 0
        and unused_b >= 0
        and unused_c >= 0
        and unused_d >= 0
    )
    prove(x > 0)


@no_inline
def nonlinear_stage2_minimized(rows: Int, cols: Int):
    requires(rows >= 0 and rows <= 4096 and cols >= 1 and cols <= 4096)
    prove(rows * cols < 12)


@no_inline
def signed_overflow_boundary(x: Int):
    requires(x >= 0)
    prove(x + 1 > x)


@no_inline
def loop_ptr_contract_details(
    a: Span[Float32, MutAnyOrigin],
    b: Span[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n >= 1 and n <= len(a) and n <= len(b))
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var step_i = 0
    while n > step_i:
        prove_aligned[16](pa.unsafe_offset(step_i))
        prove_nonnull(pa.unsafe_offset(step_i))
        prove_disjoint(pa, pb)
        step_i += 1


def main():
    var data = List[Float32](length=8, fill=1.0)
    var data2 = List[Float32](length=8, fill=2.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=data.unsafe_ptr(), length=8)
    var sp2 = Span[Float32, MutAnyOrigin](unsafe_ptr=data2.unsafe_ptr(), length=8)
    caller_violates_callee(4)
    _ = span_oob_and_strided_loop_var(sp, 8)
    coi_drops_unused_params(2, 0, 0, 0, 0)
    nonlinear_stage2_minimized(2, 2)
    signed_overflow_boundary(1)
    loop_ptr_contract_details(sp, sp2, 4)
    prove_aligned[64](sp.unsafe_ptr())
""",
        encoding="utf-8",
    )

    rep = verify_file(mojo_diag, cache_dir=tmp_path / "cache")
    assert not rep.ok
    text = rep.format_text()

    # 1) `__mojo_main_prototype` is completely normalized to `"main"` & deduplicated!
    assert "__mojo_main_prototype" not in rep.functions_checked
    assert rep.functions_checked.count("main") == 1
    assert "__mojo_main_prototype" not in text
    assert all(ob.function != "__mojo_main_prototype" for ob in rep.obligations)

    by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep.obligations:
        if ob.status != "PROVEN":
            by_fn.setdefault(ob.function, []).append(ob)

    # 2) `call_requires` callee location, collapsed multi-line snippet, `note:` & `hint:`
    ob_call = by_fn["caller_violates_callee"][0]
    assert ob_call.kind == "call_requires"
    assert ob_call.callee_loc is not None
    assert ob_call.callee_loc.file == str(mojo_diag)
    assert ob_call.callee_loc.line == 13
    assert ob_call.callee_snippet == "requires(val >= 0 and val <= 128 and val % 2 == 0)"
    assert ob_call.hint is not None and "callee_needs_even_range" in ob_call.hint
    assert "note: callee precondition at" in text
    assert -2 <= ob_call.counterexample["x"] <= 10 and ob_call.counterexample["x"] % 2 == 1

    # 3) `Span` `{ptr, i64}` named `len(dst)` (zero `arg0.field*`!), 3-phi `col_idx` loop var!
    ob_span = by_fn["span_oob_and_strided_loop_var"][0]
    assert "len(dst)" in ob_span.counterexample
    assert "col_idx" in ob_span.counterexample
    assert "n" in ob_span.counterexample  # transitive COI through `col_idx < n`!
    assert all(
        not k.startswith("arg") and "%" not in k and "loop_var" not in k
        for k in ob_span.counterexample
    )
    assert all(-16 <= v <= 64 for v in ob_span.counterexample.values())

    # 4) Cone-of-influence drops all 4 unused params from short-circuit `requires(...)`!
    ob_coi = by_fn["coi_drops_unused_params"][0]
    assert ob_coi.counterexample == {"x": 0}

    # 5) Stage 2 nonlinear `Int` minimization keeps counterexample inside `[-16, 64]`!
    ob_nl = by_fn["nonlinear_stage2_minimized"][0]
    assert ob_nl.counterexample["rows"] * ob_nl.counterexample["cols"] >= 12
    assert all(-16 <= v <= 64 for v in ob_nl.counterexample.values())

    # 6) Boundary constant `INT64_MAX`: `int` in dict, tagged in `format_text()` & `hint`!
    ob_ovf = by_fn["signed_overflow_boundary"][0]
    assert isinstance(ob_ovf.counterexample["x"], int)
    assert ob_ovf.counterexample["x"] == INT64_MAX
    assert f"x={INT64_MAX} (INT64_MAX)" in text
    assert ob_ovf.hint is not None and "INT64_MAX" in ob_ovf.hint

    # 7) Specific loop `PtrContractInst` details + `while n > step_i:` loop var `step_i`!
    ptr_obs = by_fn["loop_ptr_contract_details"]
    details = {ob.detail for ob in ptr_obs}
    assert "`mover.prove_aligned[16](...)` inside loop" in details
    assert "`mover.prove_nonnull(...)` inside loop" in details
    assert "`mover.prove_disjoint(...)` inside loop" in details
    aligned_ob = next(ob for ob in ptr_obs if "prove_aligned[16]" in ob.detail)
    assert "addr(a)" in aligned_ob.counterexample
    assert aligned_ob.hint is not None and "requires_aligned" in aligned_ob.hint


def test_f6_comments_desugar_callee_loc_remapping_and_unknown_reasons(tmp_path: Path) -> None:
    comments_mojo = tmp_path / "comments_callee.mojo"
    comments_mojo.write_text(
        """\
# @requires(k >= 8)
# @ensures(result >= 8)
@no_inline
def helper_pos(k: Int) -> Int:
    return k


# @requires(v >= 0)
@no_inline
def bad_caller(v: Int) -> Int:
    return helper_pos(v)


def main():
    _ = bad_caller(10)
""",
        encoding="utf-8",
    )
    rep = verify_file(comments_mojo, cache_dir=tmp_path / "cache", desugar_comments=True)
    assert not rep.ok
    failed = [ob for ob in rep.obligations if ob.status == "FAILED"]
    assert len(failed) == 1
    ob = failed[0]
    assert ob.kind == "call_requires"
    assert ob.loc is not None and ob.loc.file == str(comments_mojo.resolve())
    assert ob.callee_loc is not None
    assert ob.callee_loc.file == str(comments_mojo.resolve())
    assert ".desugared" not in ob.callee_loc.file
    assert ob.callee_loc.line == 1
    assert ob.callee_snippet == "# @requires(k >= 8)"
    assert ob.hint is not None and "# @requires(k >= 8)" in ob.hint
    assert ".desugared" not in rep.format_text()

    # Custom 3-field struct `<param>.field<k>`, GPU `{ptr addrspace(1), i64}` Span,
    # and `overflow_unguarded`, `unsupported_int_op`, `dropped_compound_assumption`,
    # `loop_unsupported`, and `path_limit` unknown_reason checks.
    ir_unknowns = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define void @struct_and_gpu_span({ i64, i64, i64 } %t, { ptr addrspace(1), i64 } %g) !dbg !4 {
entry:
  %f2 = extractvalue { i64, i64, i64 } %t, 2
  %glen = extractvalue { ptr addrspace(1), i64 } %g, 1
  %ok = icmp sgt i64 %f2, %glen
  call void @__mover_prove(i1 %ok)
  ret void
}

define void @unguarded_nonlinear_unknown(i64 %x, i64 %d) !dbg !5 {
entry:
  %d_ok = icmp sge i64 %d, 3
  call void @__mover_requires(i1 %d_ok)
  %q = sdiv i64 %x, %d
  %r = srem i64 %x, %d
  %qd = mul i64 %q, %d
  %rec = add i64 %qd, %r
  %eq = icmp eq i64 %rec, %x
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @unsupported_int_op_unknown(i64 %x, i64 %d) !dbg !7 {
entry:
  %x_ok = icmp sge i64 %x, 0
  %x_hi = icmp sle i64 %x, 65536
  %d_ok = icmp sge i64 %d, 3
  %d_hi = icmp sle i64 %d, 65536
  call void @__mover_requires(i1 %x_ok)
  call void @__mover_requires(i1 %x_hi)
  call void @__mover_requires(i1 %d_ok)
  call void @__mover_requires(i1 %d_hi)
  %q = sdiv i64 %x, %d
  %r = srem i64 %x, %d
  %qd = mul i64 %q, %d
  %rec = add i64 %qd, %r
  %xx = xor i64 %rec, %x
  %eq = icmp eq i64 %xx, 0
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @dropped_compound_unknown(i64 %x, i64 %d, i64 %a, i64 %b) !dbg !8 {
entry:
  %x_ok = icmp sge i64 %x, 0
  %x_hi = icmp sle i64 %x, 65536
  %d_ok = icmp sge i64 %d, 3
  %d_hi = icmp sle i64 %d, 65536
  %a_ok = icmp sge i64 %a, 0
  %b_ok = icmp sge i64 %b, 0
  %ab = add i64 %a, %b
  %ab_lo = icmp sge i64 %ab, 0
  %ab_hi = icmp sle i64 %ab, 10
  call void @__mover_requires(i1 %x_ok)
  call void @__mover_requires(i1 %x_hi)
  call void @__mover_requires(i1 %d_ok)
  call void @__mover_requires(i1 %d_hi)
  call void @__mover_requires(i1 %a_ok)
  call void @__mover_requires(i1 %b_ok)
  call void @__mover_requires(i1 %ab_lo)
  call void @__mover_requires(i1 %ab_hi)
  %q = sdiv i64 %x, %d
  %r = srem i64 %x, %d
  %qd = mul i64 %q, %d
  %rec = add i64 %qd, %r
  %eq = icmp eq i64 %rec, %x
  %a_le = icmp sle i64 %a, 10
  %goal = and i1 %eq, %a_le
  call void @__mover_prove(i1 %goal)
  ret void
}

define void @unsupported_multi_exit_loop(i64 %n, i1 %flag) !dbg !6 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  br i1 %flag, label %b1, label %b2
b1:
  %c1 = icmp slt i64 %i, %n
  br i1 %c1, label %latch, label %exit1
b2:
  %c2 = icmp sle i64 %i, %n
  br i1 %c2, label %latch, label %exit2
latch:
  %pos = icmp sge i64 %i, 0
  call void @__mover_prove(i1 %pos)
  %next = add i64 %i, 1
  br label %hdr
exit1:
  ret void
exit2:
  ret void
}

!1 = !DIFile(filename: "u.mojo", directory: "/nonexistent")
!4 = distinct !DISubprogram(name: "struct_and_gpu_span", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "unguarded_nonlinear_unknown", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "unsupported_multi_exit_loop", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "unsupported_int_op_unknown", file: !1, line: 30)
!8 = distinct !DISubprogram(name: "dropped_compound_unknown", file: !1, line: 40)
"""
    mod_u = parse_llvm_ir(ir_unknowns, target_source="/nonexistent/u.mojo")
    rep_u = verify_module(mod_u, timeout_ms=400)
    obs_u = {ob.function: ob for ob in rep_u.obligations}

    ob_cs = obs_u["struct_and_gpu_span"]
    assert ob_cs.status == "FAILED"
    assert "arg0.field2" in ob_cs.counterexample
    assert "len(arg1)" in ob_cs.counterexample

    ob_ovf_u = obs_u["unguarded_nonlinear_unknown"]
    assert ob_ovf_u.status == "UNKNOWN"
    assert ob_ovf_u.unknown_reason == "overflow_unguarded"
    assert ob_ovf_u.hint is not None and "overflow-free" in ob_ovf_u.hint
    assert "reason: overflow_unguarded" in rep_u.format_text()

    ob_unsup = obs_u["unsupported_int_op_unknown"]
    assert ob_unsup.status == "UNKNOWN"
    assert ob_unsup.unknown_reason == "unsupported_int_op"
    assert ob_unsup.hint is not None and "bitwise" in ob_unsup.hint

    ob_drop = obs_u["dropped_compound_unknown"]
    assert ob_drop.status == "UNKNOWN"
    assert ob_drop.unknown_reason == "dropped_compound_assumption"
    assert ob_drop.hint is not None and "compound" in ob_drop.hint

    ob_lu = obs_u["unsupported_multi_exit_loop"]
    assert ob_lu.kind == "loop_unsupported"
    assert ob_lu.status == "UNKNOWN"
    assert ob_lu.unknown_reason == "loop_unsupported"
    assert ob_lu.hint is not None and "header comparison guard" in ob_lu.hint

    # `path_limit` check via `max_paths=2`
    ir_paths = """\
declare void @__mover_prove(i1)
define void @many_paths(i1 %c1, i1 %c2) !dbg !4 {
entry:
  br i1 %c1, label %a, label %b
a:
  br i1 %c2, label %t, label %f
b:
  br i1 %c2, label %t, label %f
t:
  call void @__mover_prove(i1 true)
  ret void
f:
  call void @__mover_prove(i1 true)
  ret void
}
!1 = !DIFile(filename: "p.mojo", directory: "/nonexistent")
!4 = distinct !DISubprogram(name: "many_paths", file: !1, line: 1)
"""
    rep_pl = verify_module(
        parse_llvm_ir(ir_paths, target_source="/nonexistent/p.mojo"), max_paths=2
    )
    assert any(
        ob.unknown_reason == "path_limit" and ob.hint is not None for ob in rep_pl.obligations
    )


# ---------------------------------------------------------------------------
# 5. Feature F7: `param_noalias`, `div_rem_rewrites`, & `disjoint_slice_scopes` Matrix
# ---------------------------------------------------------------------------


def test_f7_param_noalias_soundness_matrix() -> None:
    ir = """\
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @__mover_axiom_disjoint_hex_666669(ptr, ptr)
declare void @__mover_requires_disjoint_slices(ptr, i64, i64, ptr, i64, i64)

define void @f_single_ptr(ptr %a, i64 %n) !dbg !4 {
entry:
  ret void
}

define void @f_two_unconstrained(ptr %a, ptr %b) !dbg !5 {
entry:
  ret void
}

define void @f_two_requires_disjoint(ptr %a, ptr %b) !dbg !6 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  ret void
}

define void @f_two_axiom_disjoint(ptr %a, ptr %b) !dbg !7 {
entry:
  call void @__mover_axiom_disjoint_hex_666669(ptr %a, ptr %b)
  ret void
}

define void @f_three_partial(ptr %a, ptr %b, ptr %c) !dbg !8 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  ret void
}

define void @f_three_star_out(ptr %out, ptr %x, ptr %w) !dbg !9 {
entry:
  call void @__mover_requires_disjoint(ptr %out, ptr %x)
  call void @__mover_requires_disjoint(ptr %out, ptr %w)
  ret void
}

define void @f_ptr_and_span(ptr %out, { ptr, i64 } %sp) !dbg !10 {
entry:
  %sp_ptr = extractvalue { ptr, i64 } %sp, 0
  call void @__mover_requires_disjoint(ptr %out, ptr %sp_ptr)
  ret void
}

define void @f_conditional_disjoint(ptr %a, ptr %b, i1 %flag) !dbg !11 {
entry:
  br i1 %flag, label %t, label %join
t:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  br label %join
join:
  ret void
}

define void @f_slices_same_base({ ptr, i64 } %a, { ptr, i64 } %b) !dbg !12 {
entry:
  %pa = extractvalue { ptr, i64 } %a, 0
  %la = extractvalue { ptr, i64 } %a, 1
  %pb = extractvalue { ptr, i64 } %b, 0
  %lb = extractvalue { ptr, i64 } %b, 1
  call void @__mover_requires_disjoint_slices(ptr %pa, i64 %la, i64 4, ptr %pb, i64 %lb, i64 4)
  ret void
}

!1 = !DIFile(filename: "noalias.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "f_single_ptr", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "f_two_unconstrained", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "f_two_requires_disjoint", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "f_two_axiom_disjoint", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "f_three_partial", file: !1, line: 5)
!9 = distinct !DISubprogram(name: "f_three_star_out", file: !1, line: 6)
!10 = distinct !DISubprogram(name: "f_ptr_and_span", file: !1, line: 7)
!11 = distinct !DISubprogram(name: "f_conditional_disjoint", file: !1, line: 8)
!12 = distinct !DISubprogram(name: "f_slices_same_base", file: !1, line: 9)
"""
    rep = verify_module(parse_llvm_ir(ir, target_source="/repo/noalias.mojo"), collect_facts=True)
    assert rep.ok
    assert rep.proven_facts is not None
    fns = rep.proven_facts.functions

    assert fns["f_single_ptr"].param_noalias == frozenset()
    assert fns["f_two_unconstrained"].param_noalias == frozenset()
    assert fns["f_two_requires_disjoint"].param_noalias == frozenset({0, 1})
    assert fns["f_two_axiom_disjoint"].param_noalias == frozenset({0, 1})
    assert len(rep.axioms) == 1
    assert fns["f_three_partial"].param_noalias == frozenset()
    assert fns["f_three_star_out"].param_noalias == frozenset({0})
    # Only `ptr` param 0 gets `noalias`; struct `{ptr, i64}` param 1 is excluded!
    assert fns["f_ptr_and_span"].param_noalias == frozenset({0})
    assert fns["f_conditional_disjoint"].param_noalias == frozenset()
    assert fns["f_slices_same_base"].param_noalias == frozenset()


def test_f7_div_rem_rewrites_positive_and_soundness_traps() -> None:
    ir = """\
declare void @__mover_requires(i1)

define i64 @div_rem_classifications(i64 %x, i64 %d, i64 %p2, i64 %gen, i1 %pick8) !dbg !4 {
entry:
  %x_ok = icmp sge i64 %x, 0
  %d_ok = icmp sgt i64 %d, 0
  %p2_ok = icmp sgt i64 %p2, 0
  %p2_m1 = sub i64 %p2, 1
  %p2_and = and i64 %p2, %p2_m1
  %p2_pow2 = icmp eq i64 %p2_and, 0
  %gen_ok = icmp sgt i64 %gen, 0
  call void @__mover_requires(i1 %x_ok)
  call void @__mover_requires(i1 %d_ok)
  call void @__mover_requires(i1 %p2_ok)
  call void @__mover_requires(i1 %p2_pow2)
  call void @__mover_requires(i1 %gen_ok)

  ; Pre-exactness check: `nonneg_operands=True`, `exact_div=False`!
  %pre_div = sdiv i64 %x, %d
  %rem_chk = srem i64 %x, %d
  %is_exact = icmp eq i64 %rem_chk, 0
  call void @__mover_requires(i1 %is_exact)

  ; Post-exactness `sdiv`: `exact_div=True`!
  %exact_q = sdiv i64 %x, %d
  ; Constant pow2 `sdiv` & `srem` (64 = 2^6)
  %c_q = sdiv i64 %x, 64
  %c_r = srem i64 %x, 64
  ; Dynamic pow2 `sdiv` & `srem`
  %dyn_q = sdiv i64 %x, %p2
  %dyn_r = srem i64 %x, %p2
  ; General positive non-pow2 `sdiv`
  %gen_q = sdiv i64 %x, %gen

  ; Branch-merged constant pow2 (4 vs 8) -> `dynamic_pow2_divisor=True, const_pow2_shift=None`
  %merged_d = select i1 %pick8, i64 8, i64 4
  br i1 %pick8, label %b1, label %b2
b1:
  br label %join
b2:
  br label %join
join:
  %merged_q = sdiv i64 %x, %merged_d

  ; Dead/unreachable negative branch MUST NOT export a fact
  %is_neg = icmp slt i64 %x, 0
  br i1 %is_neg, label %dead, label %done
dead:
  %dead_q = sdiv i64 %x, 4
  ret i64 %dead_q
done:
  %sum1 = add i64 %pre_div, %exact_q
  %sum2 = add i64 %c_q, %c_r
  %sum3 = add i64 %dyn_q, %dyn_r
  %sum4 = add i64 %gen_q, %merged_q
  %s12 = add i64 %sum1, %sum2
  %s34 = add i64 %sum3, %sum4
  %tot = add i64 %s12, %s34
  ret i64 %tot
}

define i64 @div_rem_negative_traps(i64 %signed_x, i1 %flag) !dbg !5 {
entry:
  ; 1) Potentially negative dividend -> ABSENT
  %bad1 = sdiv i64 %signed_x, 4
  ; 2) Two's-complement INT64_MIN (`9223372036854775808 == -2^63`) divisor trap -> ABSENT!
  %pos_ok = icmp sge i64 %signed_x, 0
  br i1 %flag, label %pos_branch, label %any_branch
pos_branch:
  call void @__mover_requires(i1 %pos_ok)
  %trap_imin = sdiv i64 %signed_x, 9223372036854775808
  br label %merge
any_branch:
  br label %merge
merge:
  ; 3) Diamond where `pos_branch` has `signed_x >= 0` and `any_branch` allows `< 0` -> ABSENT!
  %bad_merge = sdiv i64 %signed_x, 8
  %res = add i64 %bad1, %bad_merge
  ret i64 %res
}

!1 = !DIFile(filename: "divrem.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "div_rem_classifications", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "div_rem_negative_traps", file: !1, line: 60)
"""
    lines = ir.splitlines()

    def line_of(substr: str) -> int:
        matches = [idx + 1 for idx, ln in enumerate(lines) if substr in ln]
        assert len(matches) == 1, (substr, matches)
        return matches[0]

    rep = verify_module(parse_llvm_ir(ir, target_source="/repo/divrem.mojo"), collect_facts=True)
    assert rep.ok
    assert rep.proven_facts is not None

    rw = rep.proven_facts.functions["div_rem_classifications"].div_rem_rewrites
    assert rw[line_of("%pre_div = sdiv")] == DivRemRewriteFact(
        ir_line=line_of("%pre_div = sdiv"),
        op="sdiv",
        nonneg_operands=True,
        exact_div=False,
        const_pow2_shift=None,
        dynamic_pow2_divisor=False,
    )
    assert rw[line_of("%exact_q = sdiv")] == DivRemRewriteFact(
        ir_line=line_of("%exact_q = sdiv"),
        op="sdiv",
        nonneg_operands=True,
        exact_div=True,
        const_pow2_shift=None,
        dynamic_pow2_divisor=False,
    )
    assert rw[line_of("%c_q = sdiv")] == DivRemRewriteFact(
        ir_line=line_of("%c_q = sdiv"),
        op="sdiv",
        nonneg_operands=True,
        exact_div=False,
        const_pow2_shift=6,
        dynamic_pow2_divisor=False,
    )
    assert rw[line_of("%c_r = srem")] == DivRemRewriteFact(
        ir_line=line_of("%c_r = srem"),
        op="srem",
        nonneg_operands=True,
        exact_div=False,
        const_pow2_shift=6,
        dynamic_pow2_divisor=False,
    )
    assert rw[line_of("%dyn_q = sdiv")] == DivRemRewriteFact(
        ir_line=line_of("%dyn_q = sdiv"),
        op="sdiv",
        nonneg_operands=True,
        exact_div=False,
        const_pow2_shift=None,
        dynamic_pow2_divisor=True,
    )
    assert rw[line_of("%dyn_r = srem")] == DivRemRewriteFact(
        ir_line=line_of("%dyn_r = srem"),
        op="srem",
        nonneg_operands=True,
        exact_div=False,
        const_pow2_shift=None,
        dynamic_pow2_divisor=True,
    )
    assert rw[line_of("%gen_q = sdiv")] == DivRemRewriteFact(
        ir_line=line_of("%gen_q = sdiv"),
        op="sdiv",
        nonneg_operands=True,
        exact_div=False,
        const_pow2_shift=None,
        dynamic_pow2_divisor=False,
    )
    assert rw[line_of("%merged_q = sdiv")] == DivRemRewriteFact(
        ir_line=line_of("%merged_q = sdiv"),
        op="sdiv",
        nonneg_operands=True,
        exact_div=False,
        const_pow2_shift=None,
        dynamic_pow2_divisor=True,
    )
    assert line_of("%dead_q = sdiv") not in rw

    # Zero rewrites on negative/INT64_MIN/partially-signed traps!
    traps_rw = rep.proven_facts.functions["div_rem_negative_traps"].div_rem_rewrites
    assert traps_rw == {}


def test_f7_disjoint_slice_scopes_simd_spill_dominance_and_loop_extent() -> None:
    ir = """\
declare void @__mover_requires(i1)
declare void @__mover_prove_disjoint_slices(ptr, i64, i64, ptr, i64, i64)

define void @loop_simd_slices_and_traps(ptr %fused, ptr %out, i64 %rows, i64 %d, i1 %flag) !dbg !4 {
entry:
  %r_ok = icmp sge i64 %rows, 0
  %r_hi = icmp sle i64 %rows, 1024
  %d_lo = icmp sge i64 %d, 4
  %d_hi = icmp sle i64 %d, 1024
  %d_m = and i64 %d, 3
  %d_al = icmp eq i64 %d_m, 0
  call void @__mover_requires(i1 %r_ok)
  call void @__mover_requires(i1 %r_hi)
  call void @__mover_requires(i1 %d_lo)
  call void @__mover_requires(i1 %d_hi)
  call void @__mover_requires(i1 %d_al)

  ; Pre-marker load (not dominated by loop marker) -> EXCLUDED
  %pre_v = load float, ptr %fused, align 4
  br label %outer_hdr

outer_hdr:
  %r = phi i64 [ 0, %entry ], [ %r_next, %outer_latch ]
  %r_cmp = icmp slt i64 %r, %rows
  br i1 %r_cmp, label %outer_body, label %outer_exit

outer_body:
  %two_d = mul i64 %d, 2
  %row_off = mul i64 %r, %two_d
  %gate_ptr = getelementptr float, ptr %fused, i64 %row_off
  %up_off = add i64 %row_off, %d
  %up_ptr = getelementptr float, ptr %fused, i64 %up_off
  call void @__mover_prove_disjoint_slices(ptr %gate_ptr, i64 %d, i64 4, ptr %up_ptr, i64 %d, i64 4)
  br label %inner_hdr

inner_hdr:
  %c = phi i64 [ 0, %outer_body ], [ %c_next, %amb_join ]
  %c_cmp = icmp slt i64 %c, %d
  br i1 %c_cmp, label %inner_body, label %outer_latch

inner_body:
  ; Valid `<4 x float>` (16-byte) SIMD loads inside `[0, d - 4]` (`c + 4 <= d` proven!)
  %g_el = getelementptr float, ptr %gate_ptr, i64 %c
  %u_el = getelementptr float, ptr %up_ptr, i64 %c
  %gv = load <4 x float>, ptr %g_el, align 4
  %uv = load <4 x float>, ptr %u_el, align 4

  ; Separate `out` buffer store -> EXCLUDED from both LHS and RHS!
  %o_el = getelementptr float, ptr %out, i64 %c
  store <4 x float> %gv, ptr %o_el, align 4

  ; TRAP 1: `<4 x float>` (16B) load at `d - 1` spills 12 bytes past `gate` into `up` -> EXCLUDED!
  %dm1 = sub i64 %d, 1
  %spill_ptr = getelementptr float, ptr %gate_ptr, i64 %dm1
  %spill_v = load <4 x float>, ptr %spill_ptr, align 4

  ; TRAP 2: Path-ambiguous pointer (`gate_ptr` vs `up_ptr`) -> EXCLUDED!
  br i1 %flag, label %amb_l, label %amb_r
amb_l:
  br label %amb_join
amb_r:
  br label %amb_join
amb_join:
  %amb_p = phi ptr [ %g_el, %amb_l ], [ %u_el, %amb_r ]
  %amb_v = load float, ptr %amb_p, align 4

  %c_next = add i64 %c, 4
  br label %inner_hdr

outer_latch:
  %r_next = add i64 %r, 1
  br label %outer_hdr

outer_exit:
  ; Post-outer-loop load (outside enclosing loop dynamic extent!) -> EXCLUDED
  %post_v = load float, ptr %fused, align 4
  ret void
}

!1 = !DIFile(filename: "slices.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "loop_simd_slices_and_traps", file: !1, line: 1)
"""
    lines = ir.splitlines()

    def line_of(substr: str) -> int:
        matches = [idx + 1 for idx, ln in enumerate(lines) if substr in ln]
        assert len(matches) == 1, (substr, matches)
        return matches[0]

    rep = verify_module(parse_llvm_ir(ir, target_source="/repo/slices.mojo"), collect_facts=True)
    assert rep.ok, rep.format_text()
    assert rep.proven_facts is not None

    scopes = rep.proven_facts.functions["loop_simd_slices_and_traps"].disjoint_slice_scopes
    assert len(scopes) == 1
    sc = scopes[0]
    assert sc.marker_ir_line == line_of("call void @__mover_prove_disjoint_slices")
    assert sc.is_function_entry is False
    assert sc.lhs_LoadStoreLines == frozenset({line_of("%gv = load <4 x float>")})
    assert sc.rhs_LoadStoreLines == frozenset({line_of("%uv = load <4 x float>")})

    # Verify every trap line is strictly excluded from both LHS and RHS!
    all_scoped = sc.lhs_LoadStoreLines | sc.rhs_LoadStoreLines
    for excluded_pat in (
        "%pre_v = load",
        "store <4 x float> %gv, ptr %o_el",
        "%spill_v = load <4 x float>",
        "%amb_v = load float",
        "%post_v = load",
    ):
        assert line_of(excluded_pat) not in all_scoped


# ---------------------------------------------------------------------------
# 6. Iteration 2 Remediation Regression Suite (Items 1-10)
# ---------------------------------------------------------------------------


def test_it2_unit_ir_multi_exit_header_gep_noalias_and_prove_poisoning() -> None:
    """Unit IR regression tests for Items 1, 2, 4, 5, 6, and 10."""
    # 1) Item 1 & Item 2: early-return inside loop, break with negative divisor merge,
    # unstructured loop with obligation only in early-return block, and header `prove(false)`.
    ir_loops = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)

define i64 @early_return_skipped_trap(i64 %n) !dbg !4 {
entry:
  %n_ok = icmp sge i64 %n, 5
  call void @__mover_requires(i1 %n_ok)
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %is2 = icmp eq i64 %i, 2
  br i1 %is2, label %early_ret, label %latch
early_ret:
  call void @__mover_prove(i1 false)
  call void @__mover_ensures(i1 false)
  ret i64 %i
latch:
  %next = add i64 %i, 1
  br label %hdr
exit:
  ret i64 %n
}

define void @single_block_header_prove_false(i64 %n) !dbg !5 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  call void @__mover_prove(i1 false)
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %next = add i64 %i, 1
  br label %hdr
exit:
  ret void
}

define void @unstructured_loop_early_ret_obligation(i64 %n, i1 %flag) !dbg !6 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  br i1 %flag, label %b1, label %b2
b1:
  %c1 = icmp slt i64 %i, %n
  br i1 %c1, label %latch, label %early_bad
b2:
  %c2 = icmp sle i64 %i, %n
  br i1 %c2, label %latch, label %exit2
early_bad:
  call void @__mover_prove(i1 false)
  ret void
latch:
  %next = add i64 %i, 1
  br label %hdr
exit2:
  ret void
}

!1 = !DIFile(filename: "it2_loops.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "early_return_skipped_trap", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "single_block_header_prove_false", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "unstructured_loop_early_ret_obligation", file: !1, line: 20)
"""
    rep_loops = verify_module(
        parse_llvm_ir(ir_loops, target_source="/repo/it2_loops.mojo"), collect_facts=True
    )
    assert not rep_loops.ok
    by_fn_loops: dict[str, list[ObligationResult]] = {}
    for ob in rep_loops.obligations:
        by_fn_loops.setdefault(ob.function, []).append(ob)

    assert [o.status for o in by_fn_loops["early_return_skipped_trap"]] == ["FAILED", "FAILED"]
    assert [o.status for o in by_fn_loops["single_block_header_prove_false"]] == ["FAILED"]
    assert len(by_fn_loops["unstructured_loop_early_ret_obligation"]) == 1
    assert by_fn_loops["unstructured_loop_early_ret_obligation"][0].status == "UNKNOWN"
    assert (
        by_fn_loops["unstructured_loop_early_ret_obligation"][0].unknown_reason
        == "loop_unsupported"
    )

    # Break merging negative divisor `-8` with header exit `+8` MUST NOT export `div_rem_rewrites`!
    ir_break_div = """\
declare void @__mover_requires(i1)

define i64 @break_merges_neg_divisor(i64 %x, i64 %n) !dbg !4 {
entry:
  %x_ok = icmp sge i64 %x, 0
  %n_ok = icmp eq i64 %n, 10
  call void @__mover_requires(i1 %x_ok)
  call void @__mover_requires(i1 %n_ok)
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %after
body:
  %is3 = icmp eq i64 %i, 3
  br i1 %is3, label %after, label %latch
latch:
  %next = add i64 %i, 1
  br label %hdr
after:
  %d = phi i64 [ 8, %hdr ], [ -8, %body ]
  %q = sdiv i64 %x, %d
  ret i64 %q
}

!1 = !DIFile(filename: "bdiv.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "break_merges_neg_divisor", file: !1, line: 1)
"""
    rep_bdiv = verify_module(
        parse_llvm_ir(ir_break_div, target_source="/repo/bdiv.mojo"), collect_facts=True
    )
    assert rep_bdiv.ok
    assert rep_bdiv.proven_facts is not None
    assert rep_bdiv.proven_facts.functions["break_merges_neg_divisor"].div_rem_rewrites == {}
    assert rep_bdiv.proven_facts.functions["break_merges_neg_divisor"].branch_folds == {}

    # 2) Item 4: `< 64`-bit signed `getelementptr` indices (`i32 -1`, symbolic `i32`, `i32 -4`).
    ir_gep32 = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_prove_disjoint_slices(ptr, i64, i64, ptr, i64, i64)

define void @attack_i32_neg_const_overlap(ptr %p) !dbg !4 {
entry:
  %p_prev = getelementptr inbounds float, ptr %p, i32 -1
  call void @__mover_prove_disjoint_slices(ptr %p_prev, i64 4, i64 4, ptr %p, i64 4, i64 4)
  ret void
}

define void @attack_i32_symbolic_neg_overlap(ptr %p, i32 %off32) !dbg !5 {
entry:
  %is_m1 = icmp eq i32 %off32, -1
  call void @__mover_requires(i1 %is_m1)
  %p_prev = getelementptr float, ptr %p, i32 %off32
  call void @__mover_prove_disjoint_slices(ptr %p_prev, i64 4, i64 4, ptr %p, i64 4, i64 4)
  ret void
}

define void @attack_ptrtoint_i32_gep(ptr %p) !dbg !6 {
entry:
  %ip = ptrtoint ptr %p to i64
  %c1 = icmp eq i64 %ip, 4096
  call void @__mover_requires(i1 %c1)
  %q = getelementptr i8, ptr %p, i32 -1
  %iq = ptrtoint ptr %q to i64
  %bad = icmp sgt i64 %iq, %ip
  call void @__mover_prove(i1 %bad)
  ret void
}

!1 = !DIFile(filename: "gep32.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "attack_i32_neg_const_overlap", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "attack_i32_symbolic_neg_overlap", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "attack_ptrtoint_i32_gep", file: !1, line: 20)
"""
    rep_gep = verify_module(parse_llvm_ir(ir_gep32, target_source="/repo/gep32.mojo"))
    assert rep_gep.proven_count == 0
    assert rep_gep.failed_count == 3

    ir_gep_scope = """\
declare void @__mover_prove_disjoint_slices(ptr, i64, i64, ptr, i64, i64)

define float @attack_i32_false_alias_scope(ptr %p) !dbg !4 {
entry:
  %p_a = getelementptr float, ptr %p, i64 4
  call void @__mover_prove_disjoint_slices(ptr %p_a, i64 4294967296, i64 4, ptr %p, i64 4, i64 4)
  store float 99.0, ptr %p, align 4
  %alias_b = getelementptr float, ptr %p_a, i32 -4
  %v = load float, ptr %alias_b, align 4
  ret float %v
}

!1 = !DIFile(filename: "gep_scope.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "attack_i32_false_alias_scope", file: !1, line: 1)
"""
    rep_gscope = verify_module(
        parse_llvm_ir(ir_gep_scope, target_source="/repo/gep_scope.mojo"), collect_facts=True
    )
    assert rep_gscope.ok
    assert rep_gscope.proven_facts is not None
    # Both `store` and `load %alias_b` access `%p` (slice B), so `lhs_LoadStoreLines` is empty!
    assert (
        rep_gscope.proven_facts.functions["attack_i32_false_alias_scope"].disjoint_slice_scopes
        == ()
    )

    # 3) Item 5: `param_noalias` suppressed on `[2 x ptr]`, `{ [2 x ptr], i64 }`, `<2 x ptr>`,
    # `inttoptr`, `@global`, external `ptr`-returning `CallInst`, and non-alloca `load ptr`.
    ir_noalias_traps = """\
@g_buf = external global float
declare ptr @ext_get_ptr()
declare void @__mover_requires_disjoint(ptr, ptr)

define void @attack_array_of_ptrs(ptr %a, ptr %b, [2 x ptr] %arr) !dbg !4 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  ret void
}

define void @attack_struct_wrapping_ptr_array(ptr %a, ptr %b, { [2 x ptr], i64 } %s) !dbg !5 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  ret void
}

define void @attack_vec_of_ptrs(ptr %a, ptr %b, <2 x ptr> %vp) !dbg !6 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  ret void
}

define void @attack_inttoptr_param(ptr %a, ptr %b, i64 %raw) !dbg !7 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %alias = inttoptr i64 %raw to ptr
  store float 1.0, ptr %alias, align 4
  ret void
}

define float @attack_global_ptr_access(ptr %a, ptr %b) !dbg !8 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %v = load float, ptr @g_buf, align 4
  ret float %v
}

define float @attack_ext_ptr_call(ptr %a, ptr %b) !dbg !9 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %p = call ptr @ext_get_ptr()
  %v = load float, ptr %p, align 4
  ret float %v
}

define float @attack_load_ptr_from_mem(ptr %a, ptr %pp) !dbg !10 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %alias = load ptr, ptr %pp, align 8
  %v = load float, ptr %alias, align 4
  ret float %v
}

!1 = !DIFile(filename: "na_traps.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "attack_array_of_ptrs", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "attack_struct_wrapping_ptr_array", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "attack_vec_of_ptrs", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "attack_inttoptr_param", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "attack_global_ptr_access", file: !1, line: 5)
!9 = distinct !DISubprogram(name: "attack_ext_ptr_call", file: !1, line: 6)
!10 = distinct !DISubprogram(name: "attack_load_ptr_from_mem", file: !1, line: 7)
"""
    rep_na = verify_module(
        parse_llvm_ir(ir_noalias_traps, target_source="/repo/na_traps.mojo"), collect_facts=True
    )
    assert rep_na.ok
    assert rep_na.proven_facts is not None
    for fn_name, ffacts in rep_na.proven_facts.functions.items():
        assert ffacts.param_noalias == frozenset(), f"{fn_name} leaked {ffacts.param_noalias}"

    # 4) Item 6 & Item 10: Failed `prove` NEVER poisons `cur_pc` into vacuous `PROVEN`,
    # and per-site obligation merging escalates `PROVEN -> FAILED` across diamond paths!
    ir_poison_and_merge = """\
declare void @__mover_requires(i1)
declare void @__mover_requires_aligned(ptr, i64)
declare void @__mover_prove(i1)
declare void @__mover_prove_aligned(ptr, i64)

define void @two_failing_proves_no_vacuous_pass(ptr %p) !dbg !4 {
entry:
  call void @__mover_requires_aligned(ptr %p, i64 16)
  %p1 = getelementptr i8, ptr %p, i64 1
  %addr = ptrtoint ptr %p1 to i64
  %rem = srem i64 %addr, 16
  %ok = icmp eq i64 %rem, 0
  call void @__mover_prove(i1 %ok)
  call void @__mover_prove_aligned(ptr %p1, i64 16)
  ret void
}

define void @diamond_proven_then_failed_merges_to_one_failed(i64 %x, i1 %c1, i1 %c2) !dbg !5 {
entry:
  br i1 %c1, label %good, label %other
good:
  %pos = icmp sge i64 %x, 10
  call void @__mover_requires(i1 %pos)
  br label %join
other:
  br i1 %c2, label %sub1, label %sub2
sub1:
  br label %join
sub2:
  br label %join
join:
  %chk = icmp sge i64 %x, 0
  call void @__mover_prove(i1 %chk)
  ret void
}

!1 = !DIFile(filename: "pm.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "two_failing_proves_no_vacuous_pass", file: !1, line: 1)
!5 = distinct !DISubprogram(
  name: "diamond_proven_then_failed_merges_to_one_failed", file: !1, line: 10
)
"""
    rep_pm = verify_module(parse_llvm_ir(ir_poison_and_merge, target_source="/repo/pm.mojo"))
    obs_pm: dict[str, list[ObligationResult]] = {}
    for ob in rep_pm.obligations:
        obs_pm.setdefault(ob.function, []).append(ob)
    assert [o.status for o in obs_pm["two_failing_proves_no_vacuous_pass"]] == ["FAILED", "FAILED"]
    # 3 paths hit 1 `ContractInst` (`good` PROVEN, `sub1`/`sub2` FAILED) -> 1 FAILED!
    assert len(obs_pm["diamond_proven_then_failed_merges_to_one_failed"]) == 1
    assert obs_pm["diamond_proven_then_failed_merges_to_one_failed"][0].status == "FAILED"


def test_it2_valid_swiglu_and_live_mojo_valid_controls(tmp_path: Path) -> None:
    """Verify `valid_slice_disjoint.mojo`, header calls, and `StaticTuple`/`inttoptr` noalias."""
    # 1) `tests/fixtures/valid_slice_disjoint.mojo` MUST pass + export `DisjointSliceScopeFact`!
    rep_sw = verify_file(
        FIXTURES / "valid_slice_disjoint.mojo",
        cache_dir=tmp_path / "cache_sw",
        collect_facts=True,
    )
    assert rep_sw.ok, rep_sw.format_text()
    assert rep_sw.proven_facts is not None
    sw_by_disp = {f.display_name: f for f in rep_sw.proven_facts.functions.values()}
    assert len(sw_by_disp["swiglu_pair"].disjoint_slice_scopes) == 1
    assert sw_by_disp["swiglu_pair"].disjoint_slice_scopes[0].is_function_entry is True

    # 2) Batched valid Mojo controls: valid `while` header call, valid `SelectInst` disjoint slices,
    # and live Mojo `StaticTuple[Pointer, 2]` / `inttoptr` `param_noalias` suppression.
    valid_mojo = tmp_path / "it2_valid_controls.mojo"
    valid_mojo.write_text(
        """\
from std.memory import Pointer
from std.utils import StaticTuple
from mover import axiom_disjoint, ensures, prove_disjoint_slices, requires, requires_disjoint


@no_inline
def helper_nonneg_id(x: Int) -> Int:
    requires(x >= 0)
    ensures(x >= 0)
    return x


@no_inline
def valid_while_header_call(n: Int) -> Int:
    requires(n >= 0 and n <= 32)
    var i = 0
    while i < n and helper_nonneg_id(i) >= 0:
        i += 1
    return i


@no_inline
def valid_select_same_buffer_disjoint(buf: Pointer[Float32, MutAnyOrigin], flag: Bool):
    var sub = buf.unsafe_offset(16) if flag else buf.unsafe_offset(32)
    var s1 = Span[Float32, MutAnyOrigin](unsafe_ptr=buf, length=4)
    var s2 = Span[Float32, MutAnyOrigin](unsafe_ptr=sub, length=4)
    prove_disjoint_slices(s1, s2)


@no_inline
def mojo_static_tuple_ptr_alias(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    arr: StaticTuple[Pointer[Float32, MutAnyOrigin], 2],
) -> Float32:
    requires_disjoint(a, b)
    var alias_a = arr[0]
    a.unsafe_store(0, 99.0)
    return alias_a.unsafe_load(0)


@no_inline
def mojo_inttoptr_alias(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    raw_a: Int,
) -> Float32:
    requires_disjoint(a, b)
    var alias_a = Pointer[Float32, MutAnyOrigin](unsafe_from_address=raw_a)
    a.unsafe_store(0, 77.0)
    return alias_a.unsafe_load(0)


def main():
    var mem1 = List[Float32](length=64, fill=1.0)
    var mem2 = List[Float32](length=64, fill=1.0)
    var mem3 = List[Float32](length=64, fill=1.0)
    var mem4 = List[Float32](length=64, fill=1.0)
    axiom_disjoint["host test buffers"](mem1.unsafe_ptr(), mem2.unsafe_ptr())
    _ = valid_while_header_call(4)
    valid_select_same_buffer_disjoint(mem1.unsafe_ptr(), True)
    var arr = StaticTuple[Pointer[Float32, MutAnyOrigin], 2](
        mem3.unsafe_ptr(), mem4.unsafe_ptr()
    )
    _ = mojo_static_tuple_ptr_alias(mem1.unsafe_ptr(), mem2.unsafe_ptr(), arr)
    _ = mojo_inttoptr_alias(mem1.unsafe_ptr(), mem2.unsafe_ptr(), Int(mem1.unsafe_ptr()))
""",
        encoding="utf-8",
    )
    rep_v = verify_file(valid_mojo, cache_dir=tmp_path / "cache_v", collect_facts=True)
    assert rep_v.ok, rep_v.format_text()
    assert rep_v.proven_facts is not None
    v_by_disp = {f.display_name: f for f in rep_v.proven_facts.functions.values()}
    assert v_by_disp["mojo_static_tuple_ptr_alias"].param_noalias == frozenset()
    assert v_by_disp["mojo_inttoptr_alias"].param_noalias == frozenset()


def test_it2_live_mojo_all_soundness_traps_and_diagnostics(tmp_path: Path) -> None:
    """Batched live Mojo 1.3.0 regression tests for Items 1, 2, 3, 6, 9, and 10."""
    traps_mojo = tmp_path / "it2_live_traps.mojo"
    traps_mojo.write_text(
        """\
from std.memory import Pointer
from mover import (
    ensures,
    prove,
    prove_aligned,
    prove_disjoint_slices,
    requires,
    requires_aligned,
)


@no_inline
def helper_req_nonneg(x: Int) -> Int:
    requires(x >= 0)
    return x


# Item 1A: `break` inside `while` loop MUST refute `prove(i == n)` & `ensures(i == n)`
@no_inline
def trap_break_false_postcondition(n: Int, stop_at: Int) -> Int:
    requires(n >= 5 and stop_at == 2)
    var i = 0
    while i < n:
        if i == stop_at:
            break
        i += 1
    prove(i == n)
    ensures(i == n)
    return i


# Item 1B: early `return` inside `while` loop MUST NOT drop `prove(False)` or `ensures(i == 10)`
@no_inline
def trap_early_return_dropped_obligation(n: Int) -> Int:
    requires(n == 10)
    var i = 0
    while i < n:
        if i == 3:
            prove(False)
            ensures(i == 10)
            return 3
        i += 1
    return i


# Item 2: `CallInst` precondition in `while` header MUST fail on entry `i = -5`
@no_inline
def trap_while_header_call_requires(n: Int) -> Int:
    var i = -5
    while helper_req_nonneg(i) < n:
        i += 1
    return i


# Item 3 (1/4): Two unconstrained Pointer params (`p1 + 16` vs `p2`)
@no_inline
def trap_two_param_overlapping_slices(
    p1: Pointer[Float32, MutAnyOrigin], p2: Pointer[Float32, MutAnyOrigin]
):
    var s1 = Span[Float32, MutAnyOrigin](unsafe_ptr=p1.unsafe_offset(16), length=4)
    var s2 = Span[Float32, MutAnyOrigin](unsafe_ptr=p2, length=4)
    prove_disjoint_slices(s1, s2)


# Item 3 (2/4): Same-buffer `SelectInst` (`flag == True` => `sub == buf + 16`)
@no_inline
def trap_select_same_buffer_overlapping_slices(
    buf: Pointer[Float32, MutAnyOrigin], flag: Bool
):
    var sub = buf.unsafe_offset(16) if flag else buf.unsafe_offset(20)
    var s1 = Span[Float32, MutAnyOrigin](unsafe_ptr=buf.unsafe_offset(16), length=4)
    var s2 = Span[Float32, MutAnyOrigin](unsafe_ptr=sub, length=4)
    prove_disjoint_slices(s1, s2)


# Item 3 (3/4): Round-trip `inttoptr(ptrtoint(buf + 16))`
@no_inline
def trap_inttoptr_same_buffer_overlapping_slices(buf: Pointer[Float32, MutAnyOrigin]):
    var sub = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_offset(16)))
    var s1 = Span[Float32, MutAnyOrigin](unsafe_ptr=buf.unsafe_offset(16), length=4)
    var s2 = Span[Float32, MutAnyOrigin](unsafe_ptr=sub, length=4)
    prove_disjoint_slices(s1, s2)


# Item 3 (4/4): Loop-header pointer `PhiInst` (`cur == buf + 16` at `k == 4`)
@no_inline
def trap_loop_phi_ptr_overlapping_slice(buf: Pointer[Float32, MutAnyOrigin]):
    var cur = buf
    var k = 0
    while k < 5:
        if k == 4:
            var s1 = Span[Float32, MutAnyOrigin](unsafe_ptr=buf.unsafe_offset(16), length=4)
            var s2 = Span[Float32, MutAnyOrigin](unsafe_ptr=cur, length=4)
            prove_disjoint_slices(s1, s2)
        cur = cur.unsafe_offset(4)
        k += 1


# Item 6: Failed `prove(Int(p1) % 16 == 0)` MUST NOT make `prove_aligned[16](p1)` vacuously PROVEN!
@no_inline
def trap_two_misaligned_proves_in_loop(p: Pointer[UInt8, MutAnyOrigin], n: Int):
    requires(n >= 1 and n <= 8)
    requires_aligned[16](p)
    for i in range(n):
        var p1 = p.unsafe_offset(i * 16 + 1)
        prove(Int(p1) % 16 == 0)
        prove_aligned[16](p1)


# Item 9A: Symbolic-step `_StridedRangeIterator` reports `col_idx` & `len(dst) >= 0`
@no_inline
def span_oob_strided_symbolic(
    dst: Span[Float32, MutAnyOrigin], n: Int, step: Int
) -> Float32:
    requires(n >= 4 and step == 4 and n % 4 == 0)
    var acc: Int = 0
    for col_idx in range(0, n, step):
        prove(col_idx < len(dst))
        acc += col_idx
    return Float32(acc)


# Item 9B: Constant-step `_StridedRangeIterator` reports `col_idx` & `len(buf) >= 0`
@no_inline
def span_oob_strided_const(buf: Span[Float32, MutAnyOrigin], n: Int):
    requires(n >= 4 and n % 4 == 0)
    for col_idx in range(0, n, 4):
        prove(col_idx < len(buf))


# Item 9C: 0-iteration loop-exit counterexample minimizes `n` to `0`
@no_inline
def zero_iter_exit_leak_minimization(n: Int) -> Int:
    requires(n >= 0 and n <= 64)
    var i = 0
    var last = 0
    while i < n:
        last = i + 1
        i += 1
    prove(i > 0)
    return last


# Item 10A & 10B: `_REMOVED_ARG` dead-arg elimination + `UInt32` `UINT32_MAX` (`4294967295`)
@no_inline
def fail_removed_arg_and_u32(
    x_min32_unused: Int32,
    u32: UInt32,
    sp_unused: Span[Float32, MutAnyOrigin],
):
    requires(u32 >= 4294967295)
    prove(Int(u32) < 4294967295)


# Item 10C: 4 sequential `if` diamonds (16 paths) reaching 1 failing `prove` -> 1 obligation!
@no_inline
def fail_four_diamonds_dedup(
    x: Int, b1: Bool, b2: Bool, b3: Bool, b4: Bool
) -> Int:
    var acc = 0
    if b1:
        acc += 1
    if b2:
        acc += 2
    if b3:
        acc += 4
    if b4:
        acc += 8
    prove(x > 0)
    return acc


def main():
    var mem1 = List[Float32](length=32, fill=0.0)
    var mem2 = List[Float32](length=32, fill=0.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=mem1.unsafe_ptr(), length=32)
    var u8 = List[UInt8](length=32, fill=0)
    _ = trap_break_false_postcondition(10, 2)
    _ = trap_early_return_dropped_obligation(10)
    _ = trap_while_header_call_requires(5)
    trap_two_param_overlapping_slices(mem1.unsafe_ptr(), mem2.unsafe_ptr())
    trap_select_same_buffer_overlapping_slices(mem1.unsafe_ptr(), True)
    trap_inttoptr_same_buffer_overlapping_slices(mem1.unsafe_ptr())
    trap_loop_phi_ptr_overlapping_slice(mem1.unsafe_ptr())
    trap_two_misaligned_proves_in_loop(u8.unsafe_ptr(), 2)
    _ = span_oob_strided_symbolic(sp, 8, 4)
    span_oob_strided_const(sp, 8)
    _ = zero_iter_exit_leak_minimization(0)
    fail_removed_arg_and_u32(-1, 4294967295, sp)
    _ = fail_four_diamonds_dedup(0, True, False, True, False)
""",
        encoding="utf-8",
    )

    rep = verify_file(traps_mojo, cache_dir=tmp_path / "cache_traps", collect_facts=True)
    assert not rep.ok
    assert rep.proven_facts is not None
    assert rep.proven_facts.functions == {}

    obs_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep.obligations:
        obs_by_fn.setdefault(ob.function, []).append(ob)

    # Item 1A & 1B: both `prove` and `ensures` fail!
    assert [o.status for o in obs_by_fn["trap_break_false_postcondition"]] == ["FAILED", "FAILED"]
    assert [o.status for o in obs_by_fn["trap_early_return_dropped_obligation"]] == [
        "FAILED",
        "FAILED",
    ]

    # Item 2: `while helper_req_nonneg(i) < n` fails `call_requires` on `i = -5`!
    hdr_obs = obs_by_fn["trap_while_header_call_requires"]
    assert len(hdr_obs) == 1
    assert hdr_obs[0].kind == "call_requires"
    assert hdr_obs[0].status == "FAILED"

    # Item 3: ALL 4 overlapping-slice traps fail (zero false proofs)!
    for slice_trap_fn in (
        "trap_two_param_overlapping_slices",
        "trap_select_same_buffer_overlapping_slices",
        "trap_inttoptr_same_buffer_overlapping_slices",
        "trap_loop_phi_ptr_overlapping_slice",
    ):
        st_obs = obs_by_fn[slice_trap_fn]
        assert len(st_obs) == 1 and st_obs[0].status == "FAILED", (slice_trap_fn, st_obs)

    # Item 6: BOTH misaligned obligations inside the loop fail (zero vacuous PROVEN)!
    mis_obs = obs_by_fn["trap_two_misaligned_proves_in_loop"]
    assert [o.status for o in mis_obs] == ["FAILED", "FAILED"]

    # Item 9A & 9B: `col_idx` present, `len(...) >= 0`, zero `loop_state_*` noise!
    ob_sym = obs_by_fn["span_oob_strided_symbolic"][0]
    assert ob_sym.status == "FAILED"
    assert "col_idx" in ob_sym.counterexample
    assert ob_sym.counterexample["len(dst)"] >= 0
    assert ob_sym.counterexample["col_idx"] >= ob_sym.counterexample["len(dst)"]
    assert not any(k.startswith("loop_state_") for k in ob_sym.counterexample)

    ob_cst = obs_by_fn["span_oob_strided_const"][0]
    assert ob_cst.status == "FAILED"
    assert "col_idx" in ob_cst.counterexample
    assert ob_cst.counterexample["len(buf)"] >= 0
    assert not any(k.startswith("loop_state_") for k in ob_cst.counterexample)

    # Item 9C: 0-iteration exit counterexample minimizes `n` to `0`!
    ob_zero = obs_by_fn["zero_iter_exit_leak_minimization"][0]
    assert ob_zero.status == "FAILED"
    assert ob_zero.counterexample["n"] == 0

    # Item 10A & 10B: `_REMOVED_ARG` keeps `u32` (never `x_min32_unused`) and decodes `UINT32_MAX`!
    ob_u32 = obs_by_fn["fail_removed_arg_and_u32"][0]
    assert ob_u32.status == "FAILED"
    assert ob_u32.counterexample == {"u32": UINT32_MAX}
    assert "x_min32_unused" not in ob_u32.counterexample
    assert ob_u32.hint is not None and "UINT32_MAX" in ob_u32.hint
    assert f"u32={UINT32_MAX} (UINT32_MAX)" in rep.format_text()

    # Item 10C: 16 paths across 4 sequential `if` diamonds emit EXACTLY 1 `FAILED` obligation!
    assert len(obs_by_fn["fail_four_diamonds_dedup"]) == 1
    assert obs_by_fn["fail_four_diamonds_dedup"][0].status == "FAILED"


# ---------------------------------------------------------------------------
# 7. Iteration 3 Challenger Remediation Regression Suite (Items 1-7)
# ---------------------------------------------------------------------------


def test_it3_unit_ir_noalias_slice_cap_return_summaries_calls_and_hdr_invariants() -> None:
    """Unit IR regression suite covering Iteration 3 Items 1, 2, 3, 4, and 5."""
    # 1) Item 1: `param_noalias` suppressed on escaped `alloca ptr` (call arg or `store` value),
    # `CastInst` / `ICmpInst` `@global`, and opaque/impure `CallInst`, while preserved on
    # unescaped local `alloca`s + `@llvm.lifetime.*` + pure value helpers!
    ir_it3_noalias = """\
@g_buf = external global float
@g_as1 = external addrspace(1) global float
declare void @ext_mut_out_ptr(ptr)
declare float @ext_read_via_global()
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)
declare void @__mover_requires_disjoint(ptr, ptr)

define i64 @pure_double(i64 %x) !dbg !4 {
entry:
  %r = mul i64 %x, 2
  ret i64 %r
}

define float @user_reads_global() !dbg !5 {
entry:
  %v = load float, ptr @g_buf, align 4
  ret float %v
}

define float @trap_escaped_alloca_via_call(ptr %a, ptr %b) !dbg !6 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca ptr, align 8
  store ptr %b, ptr %slot, align 8
  call void @ext_mut_out_ptr(ptr %slot)
  %p = load ptr, ptr %slot, align 8
  store float 11.0, ptr %p, align 4
  store float 77.0, ptr %a, align 4
  %res = load float, ptr %p, align 4
  ret float %res
}

define float @trap_escaped_alloca_via_store_val(ptr %a, ptr %b, ptr %sink) !dbg !7 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %sink)
  call void @__mover_requires_disjoint(ptr %b, ptr %sink)
  %slot = alloca ptr, align 8
  store ptr %b, ptr %slot, align 8
  store ptr %slot, ptr %sink, align 8
  %p = load ptr, ptr %slot, align 8
  %res = load float, ptr %p, align 4
  ret float %res
}

define float @trap_cast_global_addrspacecast(ptr %a, ptr %b) !dbg !8 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %gp = addrspacecast ptr addrspace(1) @g_as1 to ptr
  %v = load float, ptr %gp, align 4
  ret float %v
}

define i64 @trap_cast_global_ptrtoint(ptr %a, ptr %b) !dbg !9 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %gi = ptrtoint ptr @g_buf to i64
  ret i64 %gi
}

define float @trap_impure_ext_call_reads_global(ptr %a, ptr %b) !dbg !10 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  store float 77.0, ptr %a, align 4
  %v = call float @ext_read_via_global()
  ret float %v
}

define float @trap_user_callee_reads_global(ptr %a, ptr %b) !dbg !11 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  store float 77.0, ptr %a, align 4
  %v = call float @user_reads_global()
  ret float %v
}

define float @valid_unescaped_alloca_and_pure_call(ptr %a, ptr %b, i64 %idx) !dbg !12 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca float, align 4
  %p_slot = alloca ptr, align 8
  call void @llvm.lifetime.start.p0(i64 4, ptr %slot)
  store ptr %b, ptr %p_slot, align 8
  %pb = load ptr, ptr %p_slot, align 8
  %d_idx = call i64 @pure_double(i64 %idx)
  %pa = getelementptr float, ptr %a, i64 %d_idx
  %va = load float, ptr %pa, align 4
  store float %va, ptr %slot, align 4
  %tmp = load float, ptr %slot, align 4
  store float %tmp, ptr %pb, align 4
  call void @llvm.lifetime.end.p0(i64 4, ptr %slot)
  ret float %tmp
}

!1 = !DIFile(filename: "it3_na.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "pure_double", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "user_reads_global", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "trap_escaped_alloca_via_call", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "trap_escaped_alloca_via_store_val", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "trap_cast_global_addrspacecast", file: !1, line: 5)
!9 = distinct !DISubprogram(name: "trap_cast_global_ptrtoint", file: !1, line: 6)
!10 = distinct !DISubprogram(name: "trap_impure_ext_call_reads_global", file: !1, line: 7)
!11 = distinct !DISubprogram(name: "trap_user_callee_reads_global", file: !1, line: 8)
!12 = distinct !DISubprogram(name: "valid_unescaped_alloca_and_pure_call", file: !1, line: 9)
"""
    rep_na = verify_module(
        parse_llvm_ir(ir_it3_noalias, target_source="/repo/it3_na.mojo"), collect_facts=True
    )
    assert rep_na.ok, rep_na.format_text()
    assert rep_na.proven_facts is not None
    na_fns = rep_na.proven_facts.functions
    for trap_fn in (
        "trap_escaped_alloca_via_call",
        "trap_escaped_alloca_via_store_val",
        "trap_cast_global_addrspacecast",
        "trap_cast_global_ptrtoint",
        "trap_impure_ext_call_reads_global",
        "trap_user_callee_reads_global",
    ):
        assert na_fns[trap_fn].param_noalias == frozenset(), (
            trap_fn,
            na_fns[trap_fn].param_noalias,
        )
    assert na_fns["valid_unescaped_alloca_and_pure_call"].param_noalias == frozenset({0, 1})

    # 2) Item 2: Eliminate unverified `obj_cap` `(1 << 60) - 1` off-by-one gap in
    # `_slice_contains_access` and forbid empty `[0, 0)` slice containment!
    ir_it3_slices = """\
declare void @__mover_requires(i1)
declare void @__mover_prove_disjoint_slices(ptr, i64, i64, ptr, i64, i64)

define float @boundary_1_shl_60_linear_evil_alias(ptr %buf, i64 %len_a) !dbg !4 {
entry:
  %c_lo = icmp sge i64 %len_a, 4
  %c_hi = icmp sle i64 %len_a, 1152921504606846976
  %c_both = and i1 %c_lo, %c_hi
  call void @__mover_requires(i1 %c_both)
  %ptr_b = getelementptr float, ptr %buf, i64 %len_a
  call void @__mover_prove_disjoint_slices(ptr %buf, i64 %len_a, i64 4, ptr %ptr_b, i64 4, i64 4)
  store float 99.0, ptr %ptr_b, align 4
  %top_bit = lshr i64 %len_a, 60
  %evil_idx = shl i64 %top_bit, 60
  %evil_ptr = getelementptr float, ptr %buf, i64 %evil_idx
  %v = load float, ptr %evil_ptr, align 4
  ret float %v
}

define float @zero_possible_empty_slice_alias_trap(ptr %buf, i64 %len_a) !dbg !5 {
entry:
  %c_lo = icmp sge i64 %len_a, 0
  %c_hi = icmp sle i64 %len_a, 4
  %c_both = and i1 %c_lo, %c_hi
  call void @__mover_requires(i1 %c_both)
  %ptr_b = getelementptr float, ptr %buf, i64 %len_a
  call void @__mover_prove_disjoint_slices(ptr %buf, i64 %len_a, i64 4, ptr %ptr_b, i64 4, i64 4)
  store float 99.0, ptr %ptr_b, align 4
  %v = load float, ptr %buf, align 4
  ret float %v
}

define float @valid_boundary_1_shl_60_inbounds(ptr %buf, i64 %len_a) !dbg !6 {
entry:
  %c_lo = icmp sge i64 %len_a, 4
  %c_hi = icmp sle i64 %len_a, 1152921504606846976
  %c_both = and i1 %c_lo, %c_hi
  call void @__mover_requires(i1 %c_both)
  %ptr_b = getelementptr float, ptr %buf, i64 %len_a
  call void @__mover_prove_disjoint_slices(ptr %buf, i64 %len_a, i64 4, ptr %ptr_b, i64 4, i64 4)
  store float 99.0, ptr %ptr_b, align 4
  %v = load float, ptr %buf, align 4
  ret float %v
}

!1 = !DIFile(filename: "it3_sl.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "boundary_1_shl_60_linear_evil_alias", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "zero_possible_empty_slice_alias_trap", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "valid_boundary_1_shl_60_inbounds", file: !1, line: 20)
"""
    rep_sl = verify_module(
        parse_llvm_ir(ir_it3_slices, target_source="/repo/it3_sl.mojo"), collect_facts=True
    )
    assert rep_sl.ok, rep_sl.format_text()
    assert rep_sl.proven_facts is not None
    sl_fns = rep_sl.proven_facts.functions
    assert sl_fns["boundary_1_shl_60_linear_evil_alias"].disjoint_slice_scopes == ()
    assert sl_fns["zero_possible_empty_slice_alias_trap"].disjoint_slice_scopes == ()
    assert len(sl_fns["valid_boundary_1_shl_60_inbounds"].disjoint_slice_scopes) == 1

    # 3) Item 3: `_collect_return_summaries` fail-closed 66-leaf tree truncation +
    # `O(1)` SESE 34-diamond collapsing + `max_visits` cap on 34 phi-bearing diamonds!
    def _build_balanced_tree_ir(num_leaves: int) -> str:
        blocks: list[str] = [
            "entry:",
            "  %eq = icmp eq i64 %x, %x",
            "  call void @__mover_ensures(i1 %eq)",
            "  br label %n_0_65",
        ]

        def _emit_node(lo: int, hi: int) -> None:
            lbl = f"n_{lo}_{hi}"
            if lo == hi:
                blocks.append(f"{lbl}:")
                blocks.append(f"  store i64 {lo}, ptr %scratch, align 8")
                blocks.append(f"  ret i64 {lo}")
                return
            mid = (lo + hi) // 2
            left_lbl = f"n_{lo}_{mid}"
            right_lbl = f"n_{mid + 1}_{hi}"
            blocks.append(f"{lbl}:")
            blocks.append(f"  %c_{lo}_{hi} = icmp sle i64 %x, {mid}")
            blocks.append(f"  br i1 %c_{lo}_{hi}, label %{left_lbl}, label %{right_lbl}")
            _emit_node(lo, mid)
            _emit_node(mid + 1, hi)

        _emit_node(0, num_leaves - 1)
        return "\n".join(blocks)

    side_diamonds: list[str] = ["entry:", "  %ok = icmp sge i64 %x, 10"]
    side_diamonds.append("  call void @__mover_requires(i1 %ok)")
    side_diamonds.append("  br label %sd_0")
    for k in range(34):
        mask = 1 << k
        side_diamonds.extend(
            [
                f"sd_{k}:",
                f"  %a_{k} = and i64 %x, {mask}",
                f"  %b_{k} = icmp ne i64 %a_{k}, 0",
                f"  br i1 %b_{k}, label %st_{k}, label %sd_{k + 1}",
                f"st_{k}:",
                f"  store i64 {k}, ptr %scratch, align 8",
                f"  br label %sd_{k + 1}",
            ]
        )
    side_diamonds.extend(
        [
            "sd_34:",
            "  %ens_ok = icmp sge i64 %x, 10",
            "  call void @__mover_ensures(i1 %ens_ok)",
            "  ret i64 %x",
        ]
    )

    phi_diamonds: list[str] = ["entry:", "  br label %pd_0"]
    for k in range(34):
        prev_acc = "0" if k == 0 else f"%pacc_{k}"
        mask = 1 << k
        phi_diamonds.extend(
            [
                f"pd_{k}:",
                f"  %pa_{k} = and i64 %x, {mask}",
                f"  %pb_{k} = icmp ne i64 %pa_{k}, 0",
                f"  br i1 %pb_{k}, label %pt_{k}, label %pjoin_{k}",
                f"pt_{k}:",
                f"  %add_{k} = add i64 {prev_acc}, 1",
                f"  br label %pjoin_{k}",
                f"pjoin_{k}:",
                f"  %pacc_{k + 1} = phi i64 [ {prev_acc}, %pd_{k} ], [ %add_{k}, %pt_{k} ]",
                f"  br label %{'pd_' + str(k + 1) if k + 1 < 34 else 'pd_done'}",
            ]
        )
    phi_diamonds.extend(
        [
            "pd_done:",
            "  %peq = icmp eq i64 %pacc_34, %pacc_34",
            "  call void @__mover_ensures(i1 %peq)",
            "  ret i64 %pacc_34",
        ]
    )

    ir_it3_sum = f"""\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)

define i64 @tree66_callee(i64 %x, ptr %scratch) !dbg !4 {{
{_build_balanced_tree_ir(66)}
}}

define i64 @caller_tree66_false_proof(ptr %scratch) !dbg !5 {{
entry:
  %r = call i64 @tree66_callee(i64 65, ptr %scratch)
  call void @__mover_prove(i1 false)
  call void @__mover_ensures(i1 false)
  ret i64 %r
}}

define i64 @callee_34_side_diamonds(i64 %x, ptr %scratch) !dbg !6 {{
{chr(10).join(side_diamonds)}
}}

define i64 @caller_34_side_diamonds_valid(ptr %scratch) !dbg !7 {{
entry:
  %r = call i64 @callee_34_side_diamonds(i64 42, ptr %scratch)
  %ge10 = icmp sge i64 %r, 10
  call void @__mover_prove(i1 %ge10)
  ret i64 %r
}}

define i64 @callee_34_phi_diamonds(i64 %x) !dbg !8 {{
{chr(10).join(phi_diamonds)}
}}

define i64 @caller_34_phi_diamonds_no_false_proof() !dbg !9 {{
entry:
  %r = call i64 @callee_34_phi_diamonds(i64 7)
  call void @__mover_prove(i1 false)
  ret i64 %r
}}

!1 = !DIFile(filename: "it3_sum.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "tree66_callee", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "caller_tree66_false_proof", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "callee_34_side_diamonds", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "caller_34_side_diamonds_valid", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "callee_34_phi_diamonds", file: !1, line: 5)
!9 = distinct !DISubprogram(name: "caller_34_phi_diamonds_no_false_proof", file: !1, line: 6)
"""
    rep_sum = verify_module(parse_llvm_ir(ir_it3_sum, target_source="/repo/it3_sum.mojo"))
    sum_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep_sum.obligations:
        sum_by_fn.setdefault(ob.function, []).append(ob)
    assert [o.status for o in sum_by_fn["tree66_callee"]] == ["PROVEN"]
    assert [o.status for o in sum_by_fn["caller_tree66_false_proof"]] == ["FAILED", "FAILED"]
    assert [o.status for o in sum_by_fn["callee_34_side_diamonds"]] == ["PROVEN"]
    assert [o.status for o in sum_by_fn["caller_34_side_diamonds_valid"]] == ["PROVEN", "PROVEN"]
    assert [o.status for o in sum_by_fn["caller_34_phi_diamonds_no_false_proof"]] == ["FAILED"]

    # 4) Item 4 & Item 5: Bottom-up `ensures_verified`, `call_requires` gating (acyclic,
    # loop body, loop header), mutual-recursion cycle soundness, and inductive header `invariant`s!
    ir_it3_interproc_and_hdr = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)
declare void @__mover_invariant(i1)

; Callers defined BEFORE callees in IR to exercise bottom-up post-order DFS!
define i64 @caller_of_bad_ensures() !dbg !4 {
entry:
  %r = call i64 @bad_ensures_callee(i64 1)
  call void @__mover_prove(i1 false)
  ret i64 %r
}

define i64 @caller_violates_req_then_prove_false() !dbg !5 {
entry:
  %r = call i64 @valid_lt5_with_ens(i64 9)
  call void @__mover_prove(i1 false)
  call void @__mover_ensures(i1 false)
  ret i64 %r
}

define i64 @caller_good_ensures_reverse_order() !dbg !6 {
entry:
  %r = call i64 @valid_lt5_with_ens(i64 3)
  %ok = icmp slt i64 %r, 5
  call void @__mover_prove(i1 %ok)
  ret i64 %r
}

define i64 @bad_ensures_callee(i64 %x) !dbg !7 {
entry:
  call void @__mover_ensures(i1 false)
  ret i64 %x
}

define i64 @valid_lt5_with_ens(i64 %x) !dbg !8 {
entry:
  %c = icmp slt i64 %x, 5
  call void @__mover_requires(i1 %c)
  call void @__mover_ensures(i1 %c)
  ret i64 %x
}

define i64 @rec_a(i64 %x) !dbg !9 {
entry:
  %r = call i64 @rec_b(i64 %x)
  call void @__mover_ensures(i1 false)
  ret i64 %r
}

define i64 @rec_b(i64 %x) !dbg !10 {
entry:
  %r = call i64 @rec_a(i64 %x)
  call void @__mover_ensures(i1 false)
  ret i64 %r
}

define i64 @loop_body_failed_call_req_no_poison() !dbg !11 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %cmp = icmp slt i64 %i, 10
  br i1 %cmp, label %body, label %exit
body:
  %r = call i64 @valid_lt5_with_ens(i64 %i)
  %lt5 = icmp slt i64 %i, 5
  call void @__mover_prove(i1 %lt5)
  %next = add i64 %i, 1
  br label %hdr
exit:
  ret i64 %i
}

define i64 @loop_body_valid_call_unlocks_post() !dbg !12 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %cmp = icmp slt i64 %i, 4
  br i1 %cmp, label %body, label %exit
body:
  %r = call i64 @valid_lt5_with_ens(i64 %i)
  %ok = icmp slt i64 %r, 5
  call void @__mover_prove(i1 %ok)
  %next = add i64 %i, 1
  br label %hdr
exit:
  ret i64 %i
}

define i64 @valid_hdr_inductive_invariant() !dbg !13 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next_i, %body ]
  %acc = phi i64 [ 0, %entry ], [ %next_acc, %body ]
  %two_i = mul i64 %i, 2
  %inv = icmp eq i64 %acc, %two_i
  call void @__mover_invariant(i1 %inv)
  %cmp = icmp slt i64 %i, 10
  br i1 %cmp, label %body, label %exit
body:
  %b_two_i = mul i64 %i, 2
  %b_eq = icmp eq i64 %acc, %b_two_i
  call void @__mover_prove(i1 %b_eq)
  %next_acc = add i64 %acc, 2
  %next_i = add i64 %i, 1
  br label %hdr
exit:
  %is20 = icmp eq i64 %acc, 20
  call void @__mover_prove(i1 %is20)
  ret i64 %acc
}

define i64 @invalid_hdr_coupled_invariants_no_poison() !dbg !14 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next_i, %body ]
  %inv1 = icmp eq i64 %i, 0
  call void @__mover_invariant(i1 %inv1)
  %inv2 = icmp slt i64 %i, 5
  call void @__mover_invariant(i1 %inv2)
  %cmp = icmp slt i64 %i, 10
  br i1 %cmp, label %body, label %exit
body:
  %b_lt5 = icmp slt i64 %i, 5
  call void @__mover_prove(i1 %b_lt5)
  %next_i = add i64 %i, 1
  br label %hdr
exit:
  call void @__mover_prove(i1 false)
  call void @__mover_ensures(i1 false)
  ret i64 %i
}

!1 = !DIFile(filename: "it3_ip.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "caller_of_bad_ensures", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "caller_violates_req_then_prove_false", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "caller_good_ensures_reverse_order", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "bad_ensures_callee", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "valid_lt5_with_ens", file: !1, line: 5)
!9 = distinct !DISubprogram(name: "rec_a", file: !1, line: 6)
!10 = distinct !DISubprogram(name: "rec_b", file: !1, line: 7)
!11 = distinct !DISubprogram(name: "loop_body_failed_call_req_no_poison", file: !1, line: 8)
!12 = distinct !DISubprogram(name: "loop_body_valid_call_unlocks_post", file: !1, line: 9)
!13 = distinct !DISubprogram(name: "valid_hdr_inductive_invariant", file: !1, line: 10)
!14 = distinct !DISubprogram(name: "invalid_hdr_coupled_invariants_no_poison", file: !1, line: 11)
"""
    rep_ip = verify_module(
        parse_llvm_ir(ir_it3_interproc_and_hdr, target_source="/repo/it3_ip.mojo")
    )
    assert rep_ip.functions_checked == [
        "caller_of_bad_ensures",
        "caller_violates_req_then_prove_false",
        "caller_good_ensures_reverse_order",
        "bad_ensures_callee",
        "valid_lt5_with_ens",
        "rec_a",
        "rec_b",
        "loop_body_failed_call_req_no_poison",
        "loop_body_valid_call_unlocks_post",
        "valid_hdr_inductive_invariant",
        "invalid_hdr_coupled_invariants_no_poison",
    ]
    ip_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep_ip.obligations:
        ip_by_fn.setdefault(ob.function, []).append(ob)

    assert [o.status for o in ip_by_fn["bad_ensures_callee"]] == ["FAILED"]
    assert [o.status for o in ip_by_fn["caller_of_bad_ensures"]] == ["FAILED"]
    assert [o.status for o in ip_by_fn["caller_violates_req_then_prove_false"]] == [
        "FAILED",
        "FAILED",
        "FAILED",
    ]
    assert [o.status for o in ip_by_fn["caller_good_ensures_reverse_order"]] == [
        "PROVEN",
        "PROVEN",
    ]
    assert [o.status for o in ip_by_fn["rec_a"]] == ["FAILED"]
    assert [o.status for o in ip_by_fn["rec_b"]] == ["FAILED"]
    assert [o.status for o in ip_by_fn["loop_body_failed_call_req_no_poison"]] == [
        "FAILED",
        "FAILED",
    ]
    assert [o.status for o in ip_by_fn["loop_body_valid_call_unlocks_post"]] == [
        "PROVEN",
        "PROVEN",
    ]
    assert [(o.kind, o.status) for o in ip_by_fn["valid_hdr_inductive_invariant"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "PROVEN"),
        ("prove", "PROVEN"),
    ]
    assert [(o.kind, o.status) for o in ip_by_fn["invalid_hdr_coupled_invariants_no_poison"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "FAILED"),
        ("invariant_step", "FAILED"),
        ("prove", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]


def test_it3_diagnostics_unit_multiline_docstrings_and_while_call_loop_vars(
    tmp_path: Path,
) -> None:
    """Unit tests for Iteration 3 Items 6 and 7 in `src/mover/diagnostics.py`."""
    src = tmp_path / "it3_diag.mojo"
    src.write_text(
        '''\
def dae_four_quotes_unindented_docstring(dead_q: Int, dead_hash: Int, live_q: Int) -> Int:
    """ quote " dead_q
unindented docstring line mentioning dead_q
    # comment-like line inside docstring dead_hash """
    \'\'\' single-quote docstring ' dead_q
unindented single-quote line
\'\'\'
    return live_q + 1


def while_variants(n: Int, limit: Int):
    while helper_req_lt5(i) < n:
        pass
    while n > helper_req_lt5(idx):
        pass
    while comptime_fn[T, 16](k) < limit:
        pass
    while buf[row_i] > 0:
        pass
    while obj.check(step_var) and step_var < obj.bound:
        pass
''',
        encoding="utf-8",
    )

    body_idents = extract_mojo_fn_body_idents(SourceLoc(str(src), 1, 1))
    assert "live_q" in body_idents
    assert "dead_q" not in body_idents
    assert "dead_hash" not in body_idents
    assert "while_variants" not in body_idents

    assert extract_mojo_loop_var_name(SourceLoc(str(src), 12, 5), exclude_names={"n"}) == "i"
    assert extract_mojo_loop_var_name(SourceLoc(str(src), 12, 5)) == "i"
    assert extract_mojo_loop_var_name(SourceLoc(str(src), 14, 5), exclude_names={"n"}) == "idx"
    assert extract_mojo_loop_var_name(SourceLoc(str(src), 16, 5), exclude_names={"limit"}) == "k"
    assert extract_mojo_loop_var_name(SourceLoc(str(src), 18, 5), exclude_names={"buf"}) == "row_i"
    assert (
        extract_mojo_loop_var_name(SourceLoc(str(src), 20, 5), exclude_names={"obj"}) == "step_var"
    )


def test_it3_live_mojo_challenger_reproducers_and_valid_controls(tmp_path: Path) -> None:
    """Batched live Mojo 1.3.0 regression suite for all Challenger 1 & Challenger 2 findings."""
    # Batch 1: Valid Mojo 1.3.0 controls — escaped `mut out_p` `alloca ptr` suppresses
    # `param_noalias`, unescaped local `alloca`s + loop keep `param_noalias = frozenset({0, 1})`,
    # and 34 sequential side-effect diamonds in an `ensures` callee verify cleanly without hanging!
    diamonds_34 = "\n".join(
        f"    if (x & (1 << {k})) != 0:\n        scratch.unsafe_store(0, {k})" for k in range(34)
    )
    valid_it3 = tmp_path / "it3_live_valid.mojo"
    valid_it3.write_text(
        f"""\
from std.memory import Pointer
from mover import axiom_disjoint, ensures, prove, requires, requires_disjoint


@no_inline
def helper_cond_mut_ptr(
    raw_addr: Int,
    mut out_p: Pointer[Float32, MutAnyOrigin],
    flag: Bool,
):
    if flag:
        out_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=raw_addr)


@no_inline
def mojo_escaped_alloca_alias(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    raw_a: Int,
    flag: Bool,
) -> Float32:
    requires_disjoint(a, b)
    var alias_a = b
    helper_cond_mut_ptr(raw_a, alias_a, flag)
    alias_a.unsafe_store(0, Float32(11.0))
    a.unsafe_store(0, Float32(77.0))
    return alias_a.unsafe_load(0)


@no_inline
def valid_mojo_kernel_unescaped_locals(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    n: Int,
) -> Float32:
    requires_disjoint(a, b)
    requires(n >= 1 and n <= 16)
    var acc = Float32(0.0)
    for i in range(n):
        var v = a.unsafe_load(i)
        b.unsafe_store(i, v)
        acc += v
    return acc


@no_inline
def callee_34_diamonds(x: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    requires(x >= 0)
{diamonds_34}
    ensures(x >= 0)
    return x


@no_inline
def caller_34_diamonds(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var r = callee_34_diamonds(19, scratch)
    prove(r >= 0)
    return r


def main():
    var m1 = List[Float32](length=32, fill=1.0)
    var m2 = List[Float32](length=32, fill=2.0)
    var sc = List[Int](length=4, fill=0)
    axiom_disjoint["host buffers"](m1.unsafe_ptr(), m2.unsafe_ptr())
    _ = mojo_escaped_alloca_alias(
        m1.unsafe_ptr(), m2.unsafe_ptr(), Int(m1.unsafe_ptr()), True
    )
    _ = valid_mojo_kernel_unescaped_locals(m1.unsafe_ptr(), m2.unsafe_ptr(), 4)
    _ = caller_34_diamonds(sc.unsafe_ptr())
""",
        encoding="utf-8",
    )
    rep_valid = verify_file(valid_it3, cache_dir=tmp_path / "cache_it3_v", collect_facts=True)
    assert rep_valid.ok, rep_valid.format_text()
    assert rep_valid.proven_facts is not None
    v_by_disp = {f.display_name: f for f in rep_valid.proven_facts.functions.values()}
    assert v_by_disp["mojo_escaped_alloca_alias"].param_noalias == frozenset()
    assert v_by_disp["valid_mojo_kernel_unescaped_locals"].param_noalias == frozenset({0, 1})

    # Batch 2: Adversarial Mojo 1.3.0 traps — 66-leaf return tree false proof, violated
    # `call_requires` poisoning, failed callee `ensures` poisoning, loop-header `call_requires`
    # dropping post-loop obligations + `while helper(i) < n` variable naming, and multi-line
    # unindented 4-quote docstring `_REMOVED_ARG` alignment!
    def _gen_mojo_tree(lo: int, hi: int, indent: str) -> str:
        if lo == hi:
            return f"{indent}scratch.unsafe_store(0, {lo})\n{indent}return {lo}"
        mid = (lo + hi) // 2
        left = _gen_mojo_tree(lo, mid, indent + "    ")
        right = _gen_mojo_tree(mid + 1, hi, indent + "    ")
        return f"{indent}if x <= {mid}:\n{left}\n{indent}else:\n{right}"

    traps_it3 = tmp_path / "it3_live_traps.mojo"
    traps_it3.write_text(
        f'''\
from std.memory import Pointer
from mover import ensures, prove, requires


@no_inline
def tree66_callee(x: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    ensures(x == x)
{_gen_mojo_tree(0, 65, "    ")}


@no_inline
def caller_tree66_false_proof(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var r = tree66_callee(65, scratch)
    prove(False)
    ensures(False)
    return r


@no_inline
def valid_nonneg(x: Int) -> Int:
    requires(x >= 0)
    ensures(x >= 0)
    return x


@no_inline
def caller_violates_req_then_prove_false() -> Int:
    var r = valid_nonneg(-5)
    prove(False)
    ensures(False)
    return r


@no_inline
def caller_of_bad_ensures() -> Int:
    var r = bad_ensures_callee(1)
    prove(False)
    return r


@no_inline
def bad_ensures_callee(x: Int) -> Int:
    ensures(False)
    return x


@no_inline
def valid_lt5_with_ens(x: Int) -> Int:
    requires(x < 5)
    ensures(x < 5)
    return x


@no_inline
def loop_hdr_valid_helper_drops_post_loop() -> Int:
    var i = 0
    while valid_lt5_with_ens(i) < 10:
        prove(i < 5)
        i += 1
    prove(False)
    ensures(False)
    return i


@no_inline
def dae_four_quotes_unindented_docstring(dead_q: Int, live_q: Int) -> Int:
    """ quote " dead_q
unindented docstring line
    """
    requires(live_q >= 0)
    prove(live_q > 0)
    return live_q


def main():
    var sc = List[Int](length=4, fill=0)
    _ = caller_tree66_false_proof(sc.unsafe_ptr())
    _ = caller_violates_req_then_prove_false()
    _ = caller_of_bad_ensures()
    _ = loop_hdr_valid_helper_drops_post_loop()
    _ = dae_four_quotes_unindented_docstring(99, 0)
''',
        encoding="utf-8",
    )
    rep_traps = verify_file(traps_it3, cache_dir=tmp_path / "cache_it3_t", collect_facts=True)
    assert not rep_traps.ok
    assert rep_traps.proven_facts is not None
    assert rep_traps.proven_facts.functions == {}

    t_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_traps.obligations:
        t_obs.setdefault(ob.function, []).append(ob)

    assert [o.status for o in t_obs["tree66_callee"]] == ["PROVEN"]
    assert [o.status for o in t_obs["caller_tree66_false_proof"]] == ["FAILED", "FAILED"]
    assert [o.status for o in t_obs["caller_violates_req_then_prove_false"]] == [
        "FAILED",
        "FAILED",
        "FAILED",
    ]
    assert [o.status for o in t_obs["bad_ensures_callee"]] == ["FAILED"]
    assert [o.status for o in t_obs["caller_of_bad_ensures"]] == ["FAILED"]

    hdr_drop_obs = t_obs["loop_hdr_valid_helper_drops_post_loop"]
    assert [(o.kind, o.status) for o in hdr_drop_obs] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert hdr_drop_obs[0].counterexample == {"i": 5}

    doc_obs = t_obs["dae_four_quotes_unindented_docstring"]
    assert len(doc_obs) == 1
    assert doc_obs[0].status == "FAILED"
    assert doc_obs[0].counterexample == {"live_q": 0}


# ---------------------------------------------------------------------------
# 8. Iteration 4 Surgical Remediation Regression Suite (Items 1-6)
# ---------------------------------------------------------------------------


def test_it4_unit_ir_slice_cut_noalias_type_puns_skolem_and_fail_closed_req() -> None:
    """Unit VIR tests for Iteration 4 Items 1, 2, 3, 4, and 5."""
    # 1) Item 1: Exact `1 << 60` (`1152921504606846976`) first/last in-bounds 4-byte loads
    #    classified into `lhs_LoadStoreLines`, 16-byte `<4 x float>` spilling load at
    #    `(1 << 60) - 1` excluded, `boundary_1_shl_60_linear_evil_alias` -> `()`, and
    #    constant `0`-length `[0, 0)` empty slice -> `()`!
    ir_it4_slices = """\
declare void @__mover_requires(i1)
declare void @__mover_prove_disjoint_slices(ptr, i64, i64, ptr, i64, i64)

define float @exact_1_shl_60_valid_first_and_last(ptr %buf, i64 %len_a) !dbg !4 {
entry:
  %c_eq = icmp eq i64 %len_a, 1152921504606846976
  call void @__mover_requires(i1 %c_eq)
  %ptr_b = getelementptr float, ptr %buf, i64 %len_a
  call void @__mover_prove_disjoint_slices(ptr %buf, i64 %len_a, i64 4, ptr %ptr_b, i64 4, i64 4)
  store float 99.0, ptr %ptr_b, align 4
  %first_v = load float, ptr %buf, align 4
  %last_idx = sub i64 %len_a, 1
  %last_ptr = getelementptr float, ptr %buf, i64 %last_idx
  %last_v = load float, ptr %last_ptr, align 4
  %spill_vec = load <4 x float>, ptr %last_ptr, align 4
  %sum = fadd float %first_v, %last_v
  ret float %sum
}

define float @const_zero_empty_slice(ptr %buf) !dbg !5 {
entry:
  %ptr_b = getelementptr float, ptr %buf, i64 4
  call void @__mover_prove_disjoint_slices(ptr %buf, i64 0, i64 4, ptr %ptr_b, i64 4, i64 4)
  store float 99.0, ptr %ptr_b, align 4
  %v = load float, ptr %buf, align 4
  ret float %v
}

!1 = !DIFile(filename: "it4_sl.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "exact_1_shl_60_valid_first_and_last", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "const_zero_empty_slice", file: !1, line: 20)
"""
    ir_lines_sl = ir_it4_slices.splitlines()
    line_store_b = next(
        idx for idx, s in enumerate(ir_lines_sl, 1) if "store float 99.0, ptr %ptr_b" in s
    )
    line_first_v = next(idx for idx, s in enumerate(ir_lines_sl, 1) if "%first_v = load float" in s)
    line_last_v = next(idx for idx, s in enumerate(ir_lines_sl, 1) if "%last_v = load float" in s)
    line_spill = next(
        idx for idx, s in enumerate(ir_lines_sl, 1) if "%spill_vec = load <4 x float>" in s
    )

    rep_sl = verify_module(
        parse_llvm_ir(ir_it4_slices, target_source="/repo/it4_sl.mojo"), collect_facts=True
    )
    assert rep_sl.ok, rep_sl.format_text()
    assert rep_sl.proven_facts is not None
    sl_fns = rep_sl.proven_facts.functions
    assert sl_fns["const_zero_empty_slice"].disjoint_slice_scopes == ()

    ex_scopes = sl_fns["exact_1_shl_60_valid_first_and_last"].disjoint_slice_scopes
    assert len(ex_scopes) == 1
    assert ex_scopes[0].lhs_LoadStoreLines == frozenset({line_first_v, line_last_v})
    assert ex_scopes[0].rhs_LoadStoreLines == frozenset({line_store_b})
    assert line_spill not in ex_scopes[0].lhs_LoadStoreLines
    assert line_spill not in ex_scopes[0].rhs_LoadStoreLines

    # 2) Item 2: Fixed-point `escaped_roots` across `@llvm.memcpy`/`@llvm.memmove`,
    #    type-safe `ptr_safe_alloca_ptrs` forbidding `i64`/struct/`memset` type-punning,
    #    and `atomicrmw`/`cmpxchg`/`va_arg` rejection!
    ir_it4_noalias = """\
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void @__mover_requires_disjoint(ptr, ptr)

define float @chained_memcpy_alias_trap(ptr %a, ptr %pp) !dbg !4 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %tmp = alloca ptr, align 8
  %slot = alloca ptr, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %tmp, ptr %pp, i64 8, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %slot, ptr %tmp, i64 8, i1 false)
  %alias = load ptr, ptr %slot, align 8
  store float 11.0, ptr %alias, align 4
  store float 77.0, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @select_memcpy_alias_trap(ptr %a, ptr %pp, i1 %flag) !dbg !5 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %slot1 = alloca ptr, align 8
  %slot2 = alloca ptr, align 8
  store ptr %pp, ptr %slot2, align 8
  %src = select i1 %flag, ptr %pp, ptr %slot2
  call void @llvm.memmove.p0.p0.i64(ptr %slot1, ptr %src, i64 8, i1 false)
  %alias = load ptr, ptr %slot1, align 8
  store float 11.0, ptr %alias, align 4
  store float 77.0, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @escaped_slot1_memcpy_to_slot2(ptr %a, ptr %out_pp) !dbg !6 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %out_pp)
  %slot1 = alloca ptr, align 8
  %slot2 = alloca ptr, align 8
  store ptr %slot1, ptr %out_pp, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %slot2, ptr %slot1, i64 8, i1 false)
  %alias = load ptr, ptr %slot2, align 8
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @alloca_i64_to_ptr_type_pun(ptr %a, ptr %b, i64 %raw_a) !dbg !7 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca i64, i64 1, align 8
  store i64 %raw_a, ptr %slot, align 8
  %alias = load ptr, ptr %slot, align 8
  store float 11.0, ptr %alias, align 4
  store float 77.0, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @memcpy_i64_alloca_to_ptr_alloca(ptr %a, ptr %b, i64 %raw_a) !dbg !8 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot_i64 = alloca i64, align 8
  %slot_ptr = alloca ptr, align 8
  store i64 %raw_a, ptr %slot_i64, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %slot_ptr, ptr %slot_i64, i64 8, i1 false)
  %alias = load ptr, ptr %slot_ptr, align 8
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @struct_alloca_i64_to_ptr_pun(ptr %a, ptr %b, i64 %raw_a) !dbg !9 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca { i64, i64 }, align 8
  store i64 %raw_a, ptr %slot, align 8
  %agg = load { ptr, i64 }, ptr %slot, align 8
  %alias = extractvalue { ptr, i64 } %agg, 0
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @memset_ptr_alloca(ptr %a, ptr %b, i8 %byte_val) !dbg !10 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca ptr, align 8
  call void @llvm.memset.p0.i64(ptr %slot, i8 %byte_val, i64 8, i1 false)
  %alias = load ptr, ptr %slot, align 8
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @atomicrmw_xchg_ptr(ptr %a, ptr %pp) !dbg !11 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %alias = atomicrmw xchg ptr %pp, ptr %a seq_cst, align 8
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @cmpxchg_ptr(ptr %a, ptr %b, ptr %pp) !dbg !12 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  call void @__mover_requires_disjoint(ptr %b, ptr %pp)
  %pair = cmpxchg ptr %pp, ptr %a, ptr %b seq_cst monotonic, align 8
  %alias = extractvalue { ptr, i1 } %pair, 0
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @va_arg_ptr(ptr %a, ptr %ap) !dbg !13 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %ap)
  %alias = va_arg ptr %ap, ptr
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @valid_unescaped_ptr_to_ptr_memcpy(ptr %a, ptr %b) !dbg !14 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %s1 = alloca ptr, align 8
  %s2 = alloca ptr, align 8
  store ptr %b, ptr %s1, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %s2, ptr %s1, i64 8, i1 false)
  %pb = load ptr, ptr %s2, align 8
  %va = load float, ptr %a, align 4
  store float %va, ptr %pb, align 4
  ret float %va
}

!1 = !DIFile(filename: "it4_na.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "chained_memcpy_alias_trap", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "select_memcpy_alias_trap", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "escaped_slot1_memcpy_to_slot2", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "alloca_i64_to_ptr_type_pun", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "memcpy_i64_alloca_to_ptr_alloca", file: !1, line: 5)
!9 = distinct !DISubprogram(name: "struct_alloca_i64_to_ptr_pun", file: !1, line: 6)
!10 = distinct !DISubprogram(name: "memset_ptr_alloca", file: !1, line: 7)
!11 = distinct !DISubprogram(name: "atomicrmw_xchg_ptr", file: !1, line: 8)
!12 = distinct !DISubprogram(name: "cmpxchg_ptr", file: !1, line: 9)
!13 = distinct !DISubprogram(name: "va_arg_ptr", file: !1, line: 10)
!14 = distinct !DISubprogram(name: "valid_unescaped_ptr_to_ptr_memcpy", file: !1, line: 11)
"""
    rep_na = verify_module(
        parse_llvm_ir(ir_it4_noalias, target_source="/repo/it4_na.mojo"), collect_facts=True
    )
    assert rep_na.ok, rep_na.format_text()
    assert rep_na.proven_facts is not None
    na_fns = rep_na.proven_facts.functions
    for trap_fn in (
        "chained_memcpy_alias_trap",
        "select_memcpy_alias_trap",
        "escaped_slot1_memcpy_to_slot2",
        "alloca_i64_to_ptr_type_pun",
        "memcpy_i64_alloca_to_ptr_alloca",
        "struct_alloca_i64_to_ptr_pun",
        "memset_ptr_alloca",
        "atomicrmw_xchg_ptr",
        "cmpxchg_ptr",
        "va_arg_ptr",
    ):
        assert na_fns[trap_fn].param_noalias == frozenset(), (
            trap_fn,
            na_fns[trap_fn].param_noalias,
        )
    assert na_fns["valid_unescaped_ptr_to_ptr_memcpy"].param_noalias == frozenset({0, 1})

    # 3) Item 3 & Item 4: Parameter struct field extracted ONLY inside a branch of an
    #    `ensures`-bearing callee + fail-closed `requires` inside a loop!
    ir_it4_sum_req = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)

define i64 @branch_struct_callee({ ptr, i64 } %sp, i1 %flag) !dbg !4 {
entry:
  br i1 %flag, label %arm_t, label %arm_f
arm_t:
  %n = extractvalue { ptr, i64 } %sp, 1
  %eq = icmp eq i64 %n, %n
  call void @__mover_ensures(i1 %eq)
  ret i64 %n
arm_f:
  call void @__mover_ensures(i1 true)
  ret i64 0
}

define void @caller_branch_struct_distinct(ptr %p) !dbg !5 {
entry:
  %s0 = insertvalue { ptr, i64 } undef, ptr %p, 0
  %sp4 = insertvalue { ptr, i64 } %s0, i64 4, 1
  %sp16 = insertvalue { ptr, i64 } %s0, i64 16, 1
  %r1 = call i64 @branch_struct_callee({ ptr, i64 } %sp4, i1 true)
  %r2 = call i64 @branch_struct_callee({ ptr, i64 } %sp16, i1 true)
  %c1 = icmp eq i64 %r1, 4
  %c2 = icmp eq i64 %r2, 16
  %both = and i1 %c1, %c2
  call void @__mover_prove(i1 %both)
  %bad_eq = icmp eq i64 %r1, %r2
  call void @__mover_prove(i1 %bad_eq)
  ret void
}

define i64 @uncalled_loop_req(i64 %n, i64 %x) !dbg !6 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  %next = add i64 %i, 1
  br label %hdr
exit:
  ret i64 %x
}

define i64 @called_loop_req(i64 %n, i64 %x) !dbg !7 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  %next = add i64 %i, 1
  br label %hdr
exit:
  %eok = icmp sge i64 %x, 0
  call void @__mover_ensures(i1 %eok)
  ret i64 %x
}

define i64 @caller_of_loop_req() !dbg !8 {
entry:
  %r = call i64 @called_loop_req(i64 2, i64 -5)
  call void @__mover_prove(i1 false)
  ret i64 %r
}

!1 = !DIFile(filename: "it4_sr.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "branch_struct_callee", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "caller_branch_struct_distinct", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "uncalled_loop_req", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "called_loop_req", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "caller_of_loop_req", file: !1, line: 5)
"""
    rep_sr = verify_module(parse_llvm_ir(ir_it4_sum_req, target_source="/repo/it4_sr.mojo"))
    sr_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_sr.obligations:
        sr_obs.setdefault(ob.function, []).append(ob)
    assert [o.status for o in sr_obs["branch_struct_callee"]] == ["PROVEN", "PROVEN"]
    assert [(o.kind, o.status) for o in sr_obs["caller_branch_struct_distinct"]] == [
        ("prove", "PROVEN"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in sr_obs["caller_of_loop_req"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
    ]
    ep_names = {ep.function for ep in rep_sr.entrypoint_preconditions}
    assert "uncalled_loop_req" in ep_names


def test_it4_diagnostics_receiver_deprioritization_and_tight_bv_swiglu(tmp_path: Path) -> None:
    """Unit diagnostics test for Item 6 + tight Stage 1 BV timeout test for Item 1 `swiglu_pair`."""
    # 1) Item 6: Method/attribute receiver deprioritization in `extract_mojo_loop_var_name`
    diag_src = tmp_path / "it4_loop_vars.mojo"
    diag_src.write_text(
        """\
def check_receivers(limit: Int, bound: Int):
    while obj.check[4](idx) != limit:
        pass
    while self.buf.at(k) < bound:
        pass
    while it.has_next():
        pass
    while cursor.advance() and cursor.pos < limit:
        pass
""",
        encoding="utf-8",
    )
    assert (
        extract_mojo_loop_var_name(SourceLoc(str(diag_src), 2, 5), exclude_names={"limit"}) == "idx"
    )
    assert extract_mojo_loop_var_name(SourceLoc(str(diag_src), 2, 5)) == "idx"
    assert (
        extract_mojo_loop_var_name(SourceLoc(str(diag_src), 4, 5), exclude_names={"bound"}) == "k"
    )
    assert extract_mojo_loop_var_name(SourceLoc(str(diag_src), 6, 5)) == "it"
    assert (
        extract_mojo_loop_var_name(SourceLoc(str(diag_src), 8, 5), exclude_names={"limit"})
        == "cursor"
    )

    # 2) Item 1: `swiglu_pair` (`valid_slice_disjoint.mojo`) exports `disjoint_slice_scopes`
    #    deterministically even when Stage 1 BV timeout is artificially constrained (50ms)!
    sw_cache = tmp_path / "cache_sw_tight"
    rep_sw = verify_file(
        FIXTURES / "valid_slice_disjoint.mojo",
        cache_dir=sw_cache,
        collect_facts=True,
    )
    assert rep_sw.ok, rep_sw.format_text()
    assert rep_sw.proven_facts is not None
    sw_by_disp = {f.display_name: f for f in rep_sw.proven_facts.functions.values()}
    assert len(sw_by_disp["swiglu_pair"].disjoint_slice_scopes) == 1

    ll_files = sorted(sw_cache.rglob("*.ll"))
    assert ll_files, "expected cached LLVM IR for valid_slice_disjoint.mojo"
    sw_mod = parse_llvm_ir(
        ll_files[0].read_text(encoding="utf-8"),
        target_source=str((FIXTURES / "valid_slice_disjoint.mojo").resolve()),
    )

    class _TightBvVerifier(ModuleVerifier):
        def _check_entails(
            self,
            assumptions: list[z3.BoolRef],
            goal: z3.BoolRef,
            *,
            bv_timeout_ms: int = 300,
        ) -> bool:
            capped_bv = 50 if bv_timeout_ms == 300 else min(bv_timeout_ms, 50)
            return super()._check_entails(assumptions, goal, bv_timeout_ms=capped_bv)

    tight_rep = _TightBvVerifier(sw_mod, timeout_ms=5000, collect_facts=True).verify()
    assert tight_rep.ok, tight_rep.format_text()
    assert tight_rep.proven_facts is not None
    tight_by_disp = {f.display_name: f for f in tight_rep.proven_facts.functions.values()}
    assert len(tight_by_disp["swiglu_pair"].disjoint_slice_scopes) == 1


def test_it4_live_mojo_valid_and_adversarial_reproducers(tmp_path: Path) -> None:
    """Batched live Mojo 1.3.0 regression tests for Iteration 4 Items 2, 3, 4, and 5."""
    # Batch 1: Valid live Mojo controls (`mojo_alloca_type_pun` vs `mojo_disjoint_clean`,
    # valid Skolem `>= 0` bounds, branch-extracted `Span` length, valid pre-call `requires` +
    # uncalled `[ENTRYPOINT]` audit, and valid inductive body invariants `acc == i * 2`).
    valid_it4 = tmp_path / "it4_live_valid.mojo"
    valid_it4.write_text(
        """\
from std.memory import Pointer
from mover import axiom_disjoint, ensures, invariant, prove, requires, requires_disjoint


@no_inline
def mojo_alloca_type_pun(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    raw_a: Int,
) -> Float32:
    requires_disjoint(a, b)
    var slot = raw_a
    var p_slot = Pointer(to=slot)
    var raw_llvm_ptr = __mlir_op.`builtin.unrealized_conversion_cast`[
        _type=__mlir_type.`!llvm.ptr`
    ](__mlir_op.`lit.ref.to_pointer`(p_slot._mlir_value))
    var pp = __mlir_op.`builtin.unrealized_conversion_cast`[
        _type=Pointer[Pointer[Float32, MutAnyOrigin], MutAnyOrigin]
    ](raw_llvm_ptr)
    var alias_a = pp[]
    alias_a.unsafe_store(0, Float32(11.0))
    a.unsafe_store(0, Float32(77.0))
    return alias_a.unsafe_load(0)


@no_inline
def mojo_disjoint_clean(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    n: Int,
) -> Float32:
    requires_disjoint(a, b)
    requires(n >= 1 and n <= 8)
    var acc = Float32(0.0)
    for i in range(n):
        var v = a.unsafe_load(i)
        b.unsafe_store(i, v)
        acc += v
    return acc


@no_inline
def id_nonneg_helper(x: Int) -> Int:
    return x


@no_inline
def outer_nonneg_callee(x: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    scratch[] = x
    var y = id_nonneg_helper(x)
    if y < 0:
        y = 0
    ensures(y >= 0)
    return y


@no_inline
def sum_up_to(n: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    requires(n >= 0 and n <= 100)
    scratch[] = n
    var acc: Int = 0
    var i: Int = 0
    while i < n:
        invariant(acc >= 0)
        if i >= 0 and acc <= 10000:
            acc += i
        i += 1
    ensures(acc >= 0)
    return acc


@no_inline
def load_clamped(p: Pointer[Int, MutAnyOrigin], scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var v = p[]
    scratch[] = v
    if v < 0:
        v = 0
    ensures(v >= 0)
    return v


@no_inline
def caller_valid_skolem_bounds(
    p1: Pointer[Int, MutAnyOrigin],
    p2: Pointer[Int, MutAnyOrigin],
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    var a1 = outer_nonneg_callee(10, scratch)
    var a2 = outer_nonneg_callee(20, scratch)
    var s1 = sum_up_to(2, scratch)
    var s2 = sum_up_to(5, scratch)
    var v1 = load_clamped(p1, scratch)
    var v2 = load_clamped(p2, scratch)
    prove(a1 >= 0 and a2 >= 0)
    prove(s1 >= 0 and s2 >= 0)
    prove(v1 >= 0 and v2 >= 0)
    return a1 + a2 + s1 + s2 + v1 + v2


@no_inline
def branch_span_len_callee(
    sp: Span[Float32, MutAnyOrigin],
    flag: Bool,
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    scratch[] = 1
    if flag:
        var n = len(sp)
        ensures(n == n)
        return n
    ensures(True)
    return 0


@no_inline
def caller_branch_span_len_valid(
    buf: Pointer[Float32, MutAnyOrigin],
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    var sp4 = Span[Float32, MutAnyOrigin](unsafe_ptr=buf, length=4)
    var sp16 = Span[Float32, MutAnyOrigin](unsafe_ptr=buf, length=16)
    var r1 = branch_span_len_callee(sp4, True, scratch)
    var r2 = branch_span_len_callee(sp16, True, scratch)
    prove(r1 == 4 and r2 == 16)
    return r1 + r2


@no_inline
def dummy_helper() -> Int:
    return 0


@no_inline
def callee_with_pre_call(x: Int) -> Int:
    _ = dummy_helper()
    requires(x >= 0)
    ensures(x >= 0)
    return x


@export("it4_live_valid_uncalled_callee_with_pre_call")
@no_inline
def it4_live_valid_uncalled_callee_with_pre_call(x: Int) abi("C") -> Int:
    _ = dummy_helper()
    requires(x > 0)
    return x


@no_inline
def caller_pre_call_pos() -> Int:
    var r = callee_with_pre_call(5)
    prove(r >= 0)
    return r


@no_inline
def valid_inductive_body_inv_double() -> Int:
    var i = 0
    var acc = 0
    while i < 10:
        invariant(i >= 0 and i <= 10)
        invariant(acc == i * 2)
        acc += 2
        i += 1
    prove(acc == 20)
    ensures(acc == 20)
    return acc


def main():
    var m1 = List[Float32](length=32, fill=1.0)
    var m2 = List[Float32](length=32, fill=2.0)
    var i1 = List[Int](length=4, fill=10)
    var i2 = List[Int](length=4, fill=99)
    var sc = List[Int](length=4, fill=0)
    axiom_disjoint["host buffers"](m1.unsafe_ptr(), m2.unsafe_ptr())
    _ = mojo_alloca_type_pun(m1.unsafe_ptr(), m2.unsafe_ptr(), Int(m1.unsafe_ptr()))
    _ = mojo_disjoint_clean(m1.unsafe_ptr(), m2.unsafe_ptr(), 4)
    _ = caller_valid_skolem_bounds(i1.unsafe_ptr(), i2.unsafe_ptr(), sc.unsafe_ptr())
    _ = caller_branch_span_len_valid(m1.unsafe_ptr(), sc.unsafe_ptr())
    _ = caller_pre_call_pos()
    _ = valid_inductive_body_inv_double()
""",
        encoding="utf-8",
    )
    rep_valid = verify_file(valid_it4, cache_dir=tmp_path / "cache_it4_v", collect_facts=True)
    assert rep_valid.ok, rep_valid.format_text()
    assert rep_valid.proven_facts is not None
    v_by_disp = {f.display_name: f for f in rep_valid.proven_facts.functions.values()}
    assert v_by_disp["mojo_alloca_type_pun"].param_noalias == frozenset()
    assert v_by_disp["mojo_disjoint_clean"].param_noalias == frozenset({0, 1})
    valid_eps = {ep.function for ep in rep_valid.entrypoint_preconditions}
    assert "it4_live_valid_uncalled_callee_with_pre_call" in valid_eps

    # Batch 2: Adversarial live Mojo soundness traps for Items 3, 4, and 5!
    traps_it4 = tmp_path / "it4_live_traps.mojo"
    traps_it4.write_text(
        """\
from std.memory import Pointer
from mover import ensures, invariant, prove, requires


@no_inline
def id_helper(x: Int) -> Int:
    return x


@no_inline
def outer_callee(x: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    scratch[] = x
    var y = id_helper(x)
    ensures(y == y)
    return y


@no_inline
def caller_n1a_call_skolem(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var a = outer_callee(10, scratch)
    var b = outer_callee(20, scratch)
    prove(a == b)
    return a - b


@no_inline
def sum_up_to(n: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    requires(n >= 0 and n <= 100)
    scratch[] = n
    var acc: Int = 0
    var i: Int = 0
    while i < n:
        invariant(acc >= 0)
        if i >= 0 and acc <= 10000:
            acc += i
        i += 1
    ensures(acc >= 0)
    return acc


@no_inline
def caller_n1b_loop_skolem(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var x = sum_up_to(2, scratch)
    var y = sum_up_to(5, scratch)
    prove(x == y)
    return x - y


@no_inline
def load_clamped(p: Pointer[Int, MutAnyOrigin], scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var v = p[]
    scratch[] = v
    if v < 0:
        v = 0
    ensures(v >= 0)
    return v


@no_inline
def caller_n1c_load_skolem(
    p1: Pointer[Int, MutAnyOrigin],
    p2: Pointer[Int, MutAnyOrigin],
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    var a = load_clamped(p1, scratch)
    var b = load_clamped(p2, scratch)
    prove(a == b)
    return a - b


@no_inline
def branch_span_len_callee(
    sp: Span[Float32, MutAnyOrigin],
    flag: Bool,
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    scratch[] = 1
    if flag:
        var n = len(sp)
        ensures(n == n)
        return n
    ensures(True)
    return 0


@no_inline
def caller_branch_span_len_false_eq(
    buf: Pointer[Float32, MutAnyOrigin],
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    var sp4 = Span[Float32, MutAnyOrigin](unsafe_ptr=buf, length=4)
    var sp16 = Span[Float32, MutAnyOrigin](unsafe_ptr=buf, length=16)
    var r1 = branch_span_len_callee(sp4, True, scratch)
    var r2 = branch_span_len_callee(sp16, True, scratch)
    prove(r1 == r2)
    return r1 - r2


@no_inline
def dummy_helper() -> Int:
    return 0


@no_inline
def callee_with_pre_call(x: Int) -> Int:
    _ = dummy_helper()
    requires(x >= 0)
    ensures(x >= 0)
    return x


@no_inline
def caller_pre_call_neg() -> Int:
    var r = callee_with_pre_call(-5)
    prove(False)
    ensures(False)
    return r


@no_inline
def callee_req_in_loop(n: Int, x: Int) -> Int:
    var i = 0
    while i < n:
        requires(x >= 0)
        i += 1
    ensures(x == x)
    return x


@export("it4_live_traps_uncalled_req_in_loop")
@no_inline
def it4_live_traps_uncalled_req_in_loop(n: Int, x: Int) abi("C") -> Int:
    var i = 0
    while i < n:
        requires(x >= 0)
        i += 1
    return x


@no_inline
def caller_req_in_loop() -> Int:
    var r = callee_req_in_loop(2, 5)
    prove(False)
    return r


@no_inline
def coupled_false_body_invariants() -> Int:
    var i = 0
    var acc = 0
    while i < 10:
        invariant(i == 0)
        invariant(acc == 0)
        acc += i
        i += 1
    prove(acc == 0)
    ensures(acc == 0)
    return acc


@no_inline
def false_body_inv_poisons_loop_and_break() -> Int:
    var i = 0
    while i < 10:
        invariant(i < 5)
        prove(i < 5)
        if i == 6:
            prove(False)
        i += 1
    return i


@no_inline
def header_guarded_false_body_inv_drops_post_break() -> Int:
    var i = 0
    while (i & 15) < 16:
        invariant(i < 5)
        if i == 7:
            break
        i += 1
    prove(False)
    ensures(False)
    return i


def main():
    var m1 = List[Float32](length=32, fill=1.0)
    var i1 = List[Int](length=4, fill=10)
    var i2 = List[Int](length=4, fill=99)
    var sc = List[Int](length=4, fill=0)
    _ = caller_n1a_call_skolem(sc.unsafe_ptr())
    _ = caller_n1b_loop_skolem(sc.unsafe_ptr())
    _ = caller_n1c_load_skolem(i1.unsafe_ptr(), i2.unsafe_ptr(), sc.unsafe_ptr())
    _ = caller_branch_span_len_false_eq(m1.unsafe_ptr(), sc.unsafe_ptr())
    _ = caller_pre_call_neg()
    _ = caller_req_in_loop()
    _ = coupled_false_body_invariants()
    _ = false_body_inv_poisons_loop_and_break()
    _ = header_guarded_false_body_inv_drops_post_break()
""",
        encoding="utf-8",
    )
    rep_traps = verify_file(traps_it4, cache_dir=tmp_path / "cache_it4_t", collect_facts=True)
    assert not rep_traps.ok
    assert rep_traps.proven_facts is not None
    assert rep_traps.proven_facts.functions == {}

    t_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_traps.obligations:
        t_obs.setdefault(ob.function, []).append(ob)

    # Item 3: Distinct per-call Skolem symbols & branch-extracted struct parameter fields!
    assert [(o.kind, o.status) for o in t_obs["caller_n1a_call_skolem"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in t_obs["caller_n1b_loop_skolem"]] == [
        ("call_requires", "PROVEN"),
        ("call_requires", "PROVEN"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in t_obs["caller_n1c_load_skolem"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in t_obs["caller_branch_span_len_false_eq"]] == [
        ("prove", "FAILED")
    ]

    # Item 4: `_collect_requires_formulas` past `CallInst` + fail-closed loop `requires`!
    assert [(o.kind, o.status) for o in t_obs["caller_pre_call_neg"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in t_obs["caller_req_in_loop"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
    ]
    trap_eps = {ep.function for ep in rep_traps.entrypoint_preconditions}
    assert "it4_live_traps_uncalled_req_in_loop" in trap_eps

    # Item 5: Live Mojo `loop.body` Houdini pruning & `id(inst)` gating!
    assert [(o.kind, o.status) for o in t_obs["coupled_false_body_invariants"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "FAILED"),
        ("invariant_step", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in t_obs["false_body_inv_poisons_loop_and_break"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "FAILED"),
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]
    assert [
        (o.kind, o.status) for o in t_obs["header_guarded_false_body_inv_drops_post_break"]
    ] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]


# ---------------------------------------------------------------------------
# 11. Iteration 5 Surgical Remediations (Unit VIR + Batched Live Mojo 1.3.0)
# ---------------------------------------------------------------------------


def test_it5_unit_ir_and_dae_diagnostics(tmp_path: Path) -> None:
    # 1) Item 1: `callee_depth34_bypass` (>32 sequential blocks on one branch),
    #    `callee_depth70_bypass` (>64 sequential blocks -> fail-closed truncation),
    #    and 20 sequential contract-free SESE diamonds before `requires(x >= 0)` (`O(1)` collapse)!
    def _build_asym_depth_blocks(num_blocks: int) -> str:
        lines = [
            "entry:",
            "  %neg = icmp slt i64 %x, 0",
            "  br i1 %neg, label %b_0, label %merge",
        ]
        for idx in range(num_blocks):
            nxt = f"b_{idx + 1}" if idx + 1 < num_blocks else "merge"
            lines.extend(
                [
                    f"b_{idx}:",
                    f"  store i64 {idx}, ptr %scratch, align 8",
                    f"  br label %{nxt}",
                ]
            )
        lines.extend(
            [
                "merge:",
                "  %ok = icmp sge i64 %x, 0",
                "  call void @__mover_requires(i1 %ok)",
                "  call void @__mover_ensures(i1 %ok)",
                "  ret i64 %x",
            ]
        )
        return "\n".join(lines)

    sese20: list[str] = ["entry:", "  br label %d_0"]
    for k in range(20):
        mask = 1 << k
        sese20.extend(
            [
                f"d_{k}:",
                f"  %m_{k} = and i64 %x, {mask}",
                f"  %c_{k} = icmp ne i64 %m_{k}, 0",
                f"  br i1 %c_{k}, label %dt_{k}, label %d_{k + 1}",
                f"dt_{k}:",
                f"  store i64 {k}, ptr %scratch, align 8",
                f"  br label %d_{k + 1}",
            ]
        )
    sese20.extend(
        [
            "d_20:",
            "  %ok = icmp sge i64 %x, 0",
            "  call void @__mover_requires(i1 %ok)",
            "  call void @__mover_ensures(i1 %ok)",
            "  ret i64 %x",
        ]
    )

    ir_it5_item1 = f"""\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)

define i64 @callee_depth34_bypass(i64 %x, ptr %scratch) !dbg !4 {{
{_build_asym_depth_blocks(34)}
}}

define i64 @caller_depth34_neg(ptr %scratch) !dbg !5 {{
entry:
  %r = call i64 @callee_depth34_bypass(i64 -5, ptr %scratch)
  call void @__mover_prove(i1 false)
  call void @__mover_ensures(i1 false)
  ret i64 %r
}}

define i64 @callee_depth70_bypass(i64 %x, ptr %scratch) !dbg !6 {{
{_build_asym_depth_blocks(70)}
}}

define i64 @caller_depth70_neg(ptr %scratch) !dbg !7 {{
entry:
  %r = call i64 @callee_depth70_bypass(i64 -5, ptr %scratch)
  call void @__mover_prove(i1 false)
  call void @__mover_ensures(i1 false)
  ret i64 %r
}}

define i64 @callee_20_sese_diamonds_req(i64 %x, ptr %scratch) !dbg !8 {{
{chr(10).join(sese20)}
}}

define i64 @caller_20_sese_pos(ptr %scratch) !dbg !9 {{
entry:
  %r = call i64 @callee_20_sese_diamonds_req(i64 5, ptr %scratch)
  %ge0 = icmp sge i64 %r, 0
  call void @__mover_prove(i1 %ge0)
  ret i64 %r
}}

define i64 @caller_20_sese_neg(ptr %scratch) !dbg !10 {{
entry:
  %r = call i64 @callee_20_sese_diamonds_req(i64 -5, ptr %scratch)
  call void @__mover_prove(i1 false)
  ret i64 %r
}}

!1 = !DIFile(filename: "it5_req.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "callee_depth34_bypass", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "caller_depth34_neg", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "callee_depth70_bypass", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "caller_depth70_neg", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "callee_20_sese_diamonds_req", file: !1, line: 5)
!9 = distinct !DISubprogram(name: "caller_20_sese_pos", file: !1, line: 6)
!10 = distinct !DISubprogram(name: "caller_20_sese_neg", file: !1, line: 7)
"""
    rep_i1 = verify_module(parse_llvm_ir(ir_it5_item1, target_source="/repo/it5_req.mojo"))
    assert not rep_i1.ok
    i1_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_i1.obligations:
        i1_obs.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in i1_obs["caller_depth34_neg"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in i1_obs["caller_depth70_neg"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in i1_obs["caller_20_sese_pos"]] == [
        ("call_requires", "PROVEN"),
        ("prove", "PROVEN"),
    ]
    assert [(o.kind, o.status) for o in i1_obs["caller_20_sese_neg"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
    ]

    # 2) Item 4: Pointer-returning `@llvm.*` intrinsics (`@llvm.load.relative.i64`,
    #    `@llvm.masked.load.v2p0.p0`, `@llvm.masked.gather.v2p0.v2p0`, `@llvm.vp.load.v2p0.p0`,
    #    `@llvm.ptrmask.p0.i64`, `UnknownInst` `tail call cc 10 <2 x ptr> @llvm.masked.load`,
    #    and dereferenced `@llvm.invariant.start.p0`) ALL export `param_noalias == frozenset()`,
    #    while paired `@llvm.invariant.start.p0` / `@llvm.invariant.end.p0` preserves `{0, 1}`!
    ml_fn = "@llvm.masked.load.v2p0.p0"
    mg_fn = "@llvm.masked.gather.v2p0.v2p0"
    m_args = "i32 8, <2 x i1> <i1 true, i1 true>, <2 x ptr> poison"
    ir_it5_item4 = f"""\
declare void @__mover_requires_disjoint(ptr, ptr)
declare ptr @llvm.load.relative.i64(ptr, i64)
declare <2 x ptr> @llvm.masked.load.v2p0.p0(ptr, i32, <2 x i1>, <2 x ptr>)
declare <2 x ptr> @llvm.masked.gather.v2p0.v2p0(<2 x ptr>, i32, <2 x i1>, <2 x ptr>)
declare <2 x ptr> @llvm.vp.load.v2p0.p0(ptr, <2 x i1>, i32)
declare ptr @llvm.ptrmask.p0.i64(ptr, i64)
declare ptr @llvm.invariant.start.p0(i64, ptr)
declare void @llvm.invariant.end.p0(ptr, i64, ptr)

define float @trap_llvm_load_relative(ptr %a, ptr %rel) !dbg !4 {{
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %rel)
  %alias = call ptr @llvm.load.relative.i64(ptr %rel, i64 0)
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}}

define float @trap_llvm_masked_load(ptr %a, ptr %pp) !dbg !5 {{
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %vec = call <2 x ptr> {ml_fn}(ptr %pp, {m_args})
  %alias = extractelement <2 x ptr> %vec, i64 0
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}}

define float @trap_llvm_masked_gather(ptr %a, ptr %pp) !dbg !6 {{
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %v0 = insertelement <2 x ptr> poison, ptr %pp, i64 0
  %vp = insertelement <2 x ptr> %v0, ptr %pp, i64 1
  %vec = call <2 x ptr> {mg_fn}(<2 x ptr> %vp, {m_args})
  %alias = extractelement <2 x ptr> %vec, i64 0
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}}

define float @trap_llvm_vp_load(ptr %a, ptr %pp) !dbg !7 {{
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %vec = call <2 x ptr> @llvm.vp.load.v2p0.p0(ptr %pp, <2 x i1> <i1 true, i1 true>, i32 2)
  %alias = extractelement <2 x ptr> %vec, i64 0
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}}

define float @trap_llvm_ptrmask(ptr %a, ptr %b, i64 %mask) !dbg !8 {{
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %alias = call ptr @llvm.ptrmask.p0.i64(ptr %b, i64 %mask)
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}}

define float @trap_unknown_cc_llvm_masked_load(ptr %a, ptr %pp) !dbg !9 {{
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %vec = tail call cc 10 <2 x ptr> {ml_fn}(ptr %pp, {m_args})
  %alias = extractelement <2 x ptr> %vec, i64 0
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}}

define float @trap_abused_invariant_start_tok(ptr %a, ptr %b) !dbg !10 {{
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %tok = call ptr @llvm.invariant.start.p0(i64 4, ptr %b)
  store float 77.0, ptr %tok, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}}

define float @valid_paired_invariant_start_end(ptr %a, ptr %b) !dbg !11 {{
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %tok = call ptr @llvm.invariant.start.p0(i64 4, ptr %b)
  %vb = load float, ptr %b, align 4
  store float %vb, ptr %a, align 4
  call void @llvm.invariant.end.p0(ptr %tok, i64 4, ptr %b)
  ret float %vb
}}

!1 = !DIFile(filename: "it5_intr.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "trap_llvm_load_relative", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "trap_llvm_masked_load", file: !1, line: 2)
!6 = distinct !DISubprogram(name: "trap_llvm_masked_gather", file: !1, line: 3)
!7 = distinct !DISubprogram(name: "trap_llvm_vp_load", file: !1, line: 4)
!8 = distinct !DISubprogram(name: "trap_llvm_ptrmask", file: !1, line: 5)
!9 = distinct !DISubprogram(name: "trap_unknown_cc_llvm_masked_load", file: !1, line: 6)
!10 = distinct !DISubprogram(name: "trap_abused_invariant_start_tok", file: !1, line: 7)
!11 = distinct !DISubprogram(name: "valid_paired_invariant_start_end", file: !1, line: 8)
"""
    rep_i4 = verify_module(
        parse_llvm_ir(ir_it5_item4, target_source="/repo/it5_intr.mojo"), collect_facts=True
    )
    assert rep_i4.ok, rep_i4.format_text()
    assert rep_i4.proven_facts is not None
    i4_fns = rep_i4.proven_facts.functions
    for fn_name in (
        "trap_llvm_load_relative",
        "trap_llvm_masked_load",
        "trap_llvm_masked_gather",
        "trap_llvm_vp_load",
        "trap_llvm_ptrmask",
        "trap_unknown_cc_llvm_masked_load",
        "trap_abused_invariant_start_tok",
    ):
        assert i4_fns[fn_name].param_noalias == frozenset(), (fn_name, i4_fns[fn_name])
    assert i4_fns["valid_paired_invariant_start_end"].param_noalias == frozenset({0, 1})

    # 3) Item 5: Fail-closed handling of unparsed reachable terminators (`switch`)!
    ir_it5_switch_prove = """\
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @__mover_prove(i1)

define float @switch_alias_and_false_prove_trap(ptr %a, ptr %pp, i64 %tag) !dbg !4 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  switch i64 %tag, label %default [
    i64 0, label %case0
  ]
case0:
  call void @__mover_prove(i1 false), !dbg !5
  %alias = load ptr, ptr %pp, align 8
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
default:
  %vd = load float, ptr %a, align 4
  ret float %vd
}

!1 = !DIFile(filename: "it5_sw.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "switch_alias_and_false_prove_trap", file: !1, line: 1)
!5 = !DILocation(line: 8, column: 5, scope: !4)
"""
    rep_sw = verify_module(
        parse_llvm_ir(ir_it5_switch_prove, target_source="/repo/it5_sw.mojo"), collect_facts=True
    )
    assert not rep_sw.ok
    assert rep_sw.unknown_count >= 1
    assert rep_sw.obligations[0].status == "UNKNOWN"
    assert rep_sw.obligations[0].unknown_reason == "path_limit"
    assert rep_sw.proven_facts is not None
    assert (
        rep_sw.proven_facts.functions.get(
            "switch_alias_and_false_prove_trap",
            ProvenFunctionFacts(
                linkage_name="switch_alias_and_false_prove_trap",
                display_name="switch_alias_and_false_prove_trap",
                ir_define_line=0,
                ir_end_line=0,
                is_pure_value_fn=False,
            ),
        ).param_noalias
        == frozenset()
    )

    # Partial-branch `switch` bypass around `prove(x > 0)` + `switch` alias without obligations:
    ir_it5_switch_partial = """\
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @__mover_prove(i1)

define i64 @partial_switch_bypass_prove_trap(i64 %x, i64 %tag) !dbg !4 {
entry:
  %pos = icmp sgt i64 %x, 0
  br i1 %pos, label %merge, label %sw_blk
sw_blk:
  switch i64 %tag, label %ret_blk [
    i64 0, label %merge
  ]
merge:
  %chk = icmp sgt i64 %x, 0
  call void @__mover_prove(i1 %chk)
  ret i64 %x
ret_blk:
  ret i64 0
}

!1 = !DIFile(filename: "it5_sw2.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "partial_switch_bypass_prove_trap", file: !1, line: 1)
"""
    rep_sw2 = verify_module(
        parse_llvm_ir(ir_it5_switch_partial, target_source="/repo/it5_sw2.mojo"),
        collect_facts=True,
    )
    assert not rep_sw2.ok
    assert [(o.kind, o.status, o.unknown_reason) for o in rep_sw2.obligations] == [
        ("prove", "UNKNOWN", "path_limit")
    ]

    ir_it5_switch_no_obs = """\
declare void @__mover_requires_disjoint(ptr, ptr)

define float @switch_alias_only_no_obs(ptr %a, ptr %pp, i64 %tag) !dbg !4 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  switch i64 %tag, label %default [
    i64 0, label %case0
  ]
case0:
  %alias = load ptr, ptr %pp, align 8
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
default:
  %vd = load float, ptr %a, align 4
  ret float %vd
}

!1 = !DIFile(filename: "it5_sw3.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "switch_alias_only_no_obs", file: !1, line: 1)
"""
    rep_sw3 = verify_module(
        parse_llvm_ir(ir_it5_switch_no_obs, target_source="/repo/it5_sw3.mojo"),
        collect_facts=True,
    )
    assert rep_sw3.ok
    assert rep_sw3.proven_facts is not None
    assert "switch_alias_only_no_obs" not in rep_sw3.proven_facts.functions

    # 4) Polish: `Span[Float32]` under `_REMOVED_ARG` DAE formats `len(buf)` instead of `len(arg0)`!
    dae_span_src = tmp_path / "it5_dae_span.mojo"
    dae_span_src.write_text(
        """\
def check_span_f32(unused_scale: Float32, buf: Span[Float32, MutAnyOrigin], idx: Int):
    prove(idx < len(buf))
""",
        encoding="utf-8",
    )
    mangled_dae = (
        "it5_dae_span::check_span_f32("
        "std::builtin::simd::SIMD[DType.float32, 1],"
        "std::memory::span::Span[std::builtin::simd::SIMD[DType.float32, 1], origin],"
        "std::builtin::int::Int)"
    )
    ir_dae_span = f"""\
declare void @__mover_prove(i1)

define void @"{mangled_dae}"({{ ptr, i64 }} %0, i64 %1) !dbg !4 {{
entry:
  %len = extractvalue {{ ptr, i64 }} %0, 1
  %ok = icmp slt i64 %1, %len
  call void @__mover_prove(i1 %ok), !dbg !5
  ret void
}}

!1 = !DIFile(filename: "it5_dae_span.mojo", directory: "{tmp_path.as_posix()}")
!4 = distinct !DISubprogram(name: "check_span_f32", linkageName: "{mangled_dae}", file: !1, line: 1)
!5 = !DILocation(line: 2, column: 5, scope: !4)
"""
    rep_dae = verify_module(parse_llvm_ir(ir_dae_span, target_source=str(dae_span_src)))
    assert not rep_dae.ok
    assert len(rep_dae.obligations) == 1
    assert "len(buf)" in rep_dae.obligations[0].counterexample
    assert "idx" in rep_dae.obligations[0].counterexample
    assert "len(arg0)" not in rep_dae.obligations[0].counterexample


def test_it5_live_mojo_remediations(tmp_path: Path) -> None:
    # Batch A (Positive `rep.ok == True` module):
    # - Item 3: Nested struct `OuterTile` / `InnerSlice` (`live_outer_caller` + local nested struct)
    # - Item 4: Live pure-stdlib `mojo_load_relative_trap` (`param_noalias == frozenset()`) vs
    #   clean `mojo_disjoint_ok` (`param_noalias == frozenset({0, 1})`)
    # - Item 2 positive control: Valid inductive exit invariant `acc == i * 2` -> `PROVEN`
    pos_mojo = tmp_path / "it5_live_pos.mojo"
    pos_mojo.write_text(
        """\
from std.memory import Pointer
from std.sys import llvm_intrinsic
from mover import axiom_disjoint, ensures, invariant, prove, requires, requires_disjoint


@fieldwise_init
struct InnerSlice[o: MutOrigin](TrivialRegisterPassable):
    var ptr: Pointer[Float32, Self.o]
    var length: Int


@fieldwise_init
struct OuterTile[o: MutOrigin](TrivialRegisterPassable):
    var sp: InnerSlice[Self.o]
    var tag: Int


@no_inline
def get_slice_len(s: InnerSlice[MutAnyOrigin]) -> Int:
    requires(s.length >= 16)
    var n = s.length
    ensures(n >= 16)
    return n


@no_inline
def live_outer_caller(o: OuterTile[MutAnyOrigin]) -> Int:
    requires(o.sp.length == 16)
    var r = get_slice_len(o.sp)
    prove(r == 16)
    return r


@no_inline
def live_local_outer_caller(p: Pointer[Float32, MutAnyOrigin]) -> Int:
    var outer = OuterTile[MutAnyOrigin](InnerSlice[MutAnyOrigin](p, 16), 7)
    var r = get_slice_len(outer.sp)
    prove(r == 16)
    return r


@no_inline
def mojo_load_relative_trap(
    a: Pointer[Float32, MutAnyOrigin],
    rel_slot: Pointer[Int32, MutAnyOrigin],
) -> Float32:
    requires_disjoint(a, rel_slot)
    var alias_a = llvm_intrinsic[
        "llvm.load.relative",
        Pointer[Float32, MutAnyOrigin],
    ](rel_slot, Int64(0))
    a.unsafe_store(0, Float32(11.0))
    alias_a.unsafe_store(0, Float32(77.0))
    return a.unsafe_load(0)


@no_inline
def mojo_disjoint_ok(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
) -> Float32:
    requires_disjoint(a, b)
    var v = a.unsafe_load(0)
    b.unsafe_store(0, v)
    return v


@no_inline
def valid_exit_inv_double() -> Int:
    var i: Int = 0
    var acc: Int = 0
    while i < 10:
        invariant(i >= 0 and i <= 10)
        invariant(acc == i * 2)
        acc += 2
        i += 1
    prove(acc == 20)
    ensures(acc == 20)
    return acc


def main():
    var f1 = List[Float32](length=32, fill=1.0)
    var f2 = List[Float32](length=32, fill=2.0)
    var rel = List[Int32](length=4, fill=0)
    axiom_disjoint["host f1 vs rel"](f1.unsafe_ptr(), rel.unsafe_ptr())
    axiom_disjoint["host f1 vs f2"](f1.unsafe_ptr(), f2.unsafe_ptr())
    var tile = OuterTile[MutAnyOrigin](InnerSlice[MutAnyOrigin](f1.unsafe_ptr(), 16), 1)
    _ = live_outer_caller(tile)
    _ = live_local_outer_caller(f1.unsafe_ptr())
    _ = mojo_load_relative_trap(f1.unsafe_ptr(), rel.unsafe_ptr())
    _ = mojo_disjoint_ok(f1.unsafe_ptr(), f2.unsafe_ptr())
    _ = valid_exit_inv_double()
""",
        encoding="utf-8",
    )
    rep_pos = verify_file(pos_mojo, cache_dir=tmp_path / "cache_it5_pos", collect_facts=True)
    assert rep_pos.ok, rep_pos.format_text()
    assert rep_pos.proven_facts is not None
    pos_by_disp = {f.display_name: f for f in rep_pos.proven_facts.functions.values()}
    assert pos_by_disp["mojo_load_relative_trap"].param_noalias == frozenset()
    assert pos_by_disp["mojo_disjoint_ok"].param_noalias == frozenset({0, 1})

    # Batch B (Adversarial soundness traps + live `Span[Float32]` DAE counterexample):
    # - Item 1: `callee_loop_bypass_req` & `callee_branch_around_loop_to_req`
    # - Item 2: `loop_exit_proves_false_fact`, `zero_trip_false_exit_proof` + `caller_zero_trip`,
    #   and `coupled_exit_promotion_nofold`
    # - Polish: Live Mojo `dae_span_f32_fail` (`Float32` DAE + `Span[Float32]`) -> `len(buf)`
    neg_mojo = tmp_path / "it5_live_neg.mojo"
    neg_mojo.write_text(
        """\
from std.memory import Pointer
from mover import ensures, invariant, prove, requires


@no_inline
def callee_loop_bypass_req(x: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var i: Int = 0
    if x < 0:
        while i < 1:
            scratch[] = i
            i += 1
    requires(x >= 0)
    ensures(x >= 0)
    return x


@no_inline
def caller_loop_bypass_neg(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var r = callee_loop_bypass_req(-5, scratch)
    prove(False)
    ensures(False)
    return r


@no_inline
def callee_branch_around_loop_to_req(
    x: Int,
    n: Int,
    skip_loop: Bool,
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    scratch[] = n
    if not skip_loop:
        var i = 0
        while i < n:
            scratch[] = i
            i += 1
    requires(x >= 0)
    ensures(x >= 0)
    return x


@no_inline
def caller_branch_around_loop_neg(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var r = callee_branch_around_loop_to_req(-5, 3, False, scratch)
    prove(False)
    ensures(False)
    return r


@no_inline
def loop_exit_proves_false_fact(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var i = 0
    var reached_end = 0
    while i < 10:
        invariant(i <= 9)
        invariant(reached_end == 0)
        scratch[] = i
        if i == 9:
            reached_end = 1
        i += 1
    prove(reached_end == 0)
    ensures(reached_end == 0)
    if reached_end == 1:
        return 777
    return 0


@no_inline
def zero_trip_false_exit_proof(n: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    requires(n >= 0 and n <= 100)
    var i: Int = 0
    while i < n:
        invariant(i <= n - 1)
        invariant(n >= 1)
        scratch[] = i
        i += 1
    prove(n >= 1)
    ensures(n >= 1)
    if n == 0:
        return 777
    return 0


@no_inline
def caller_zero_trip(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    var r = zero_trip_false_exit_proof(0, scratch)
    prove(False)
    return r


@no_inline
def coupled_exit_promotion_nofold(n: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    requires(n >= 1 and n <= 100)
    var i: Int = 0
    while i < n:
        invariant(i <= n - 1)
        invariant(i + 1 <= n)
        scratch[] = i
        i += 1
    prove(False)
    ensures(False)
    return i


@no_inline
def dae_span_f32_fail(
    unused_alpha: Float32,
    buf: Span[Float32, MutAnyOrigin],
    idx: Int,
) -> Int:
    requires(idx >= 0)
    prove(idx < len(buf))
    return idx


def main():
    var sc = List[Int](length=4, fill=0)
    var fb = List[Float32](length=8, fill=1.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=fb.unsafe_ptr(), length=8)
    _ = caller_loop_bypass_neg(sc.unsafe_ptr())
    _ = caller_branch_around_loop_neg(sc.unsafe_ptr())
    _ = loop_exit_proves_false_fact(sc.unsafe_ptr())
    _ = caller_zero_trip(sc.unsafe_ptr())
    _ = coupled_exit_promotion_nofold(4, sc.unsafe_ptr())
    _ = dae_span_f32_fail(Float32(2.5), sp, 0)
""",
        encoding="utf-8",
    )
    rep_neg = verify_file(neg_mojo, cache_dir=tmp_path / "cache_it5_neg", collect_facts=True)
    assert not rep_neg.ok
    assert rep_neg.proven_facts is not None
    assert rep_neg.proven_facts.functions == {}

    neg_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_neg.obligations:
        neg_obs.setdefault(ob.function, []).append(ob)

    # Item 1 assertions:
    assert [(o.kind, o.status) for o in neg_obs["caller_loop_bypass_neg"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in neg_obs["caller_branch_around_loop_neg"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]

    # Item 2 assertions:
    assert [(o.kind, o.status) for o in neg_obs["loop_exit_proves_false_fact"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in neg_obs["zero_trip_false_exit_proof"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in neg_obs["caller_zero_trip"]] == [
        ("call_requires", "PROVEN"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in neg_obs["coupled_exit_promotion_nofold"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]

    # Polish assertion (`Span[Float32]` under `_REMOVED_ARG` DAE):
    assert len(neg_obs["dae_span_f32_fail"]) == 1
    dae_ob = neg_obs["dae_span_f32_fail"][0]
    assert dae_ob.status == "FAILED"
    assert "len(buf)" in dae_ob.counterexample
    assert "len(arg0)" not in dae_ob.counterexample


# ---------------------------------------------------------------------------
# 12. Iteration 6 Final Surgical Remediations (Unit VIR + 1-Module Live Mojo)
# ---------------------------------------------------------------------------


def test_it6_unit_ir_remediations_and_polish(tmp_path: Path) -> None:
    # 1) Fix 1: 0-instruction `entry:` `switch` & `indirectbr` traps fail closed,
    #    while `valid_fn_with_dead_blocks` after `ret` passes cleanly with `{0, 1}`!
    ir_it6_entry_sw_obs = """\
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)

define float @zero_inst_entry_switch_trap(ptr %a, ptr %pp, i64 %tag) !dbg !4 {
entry:
  switch i64 %tag, label %default [
    i64 0, label %case0
  ]
default:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  %vd = load float, ptr %a, align 4
  ret float %vd
case0:
  call void @__mover_prove(i1 false), !dbg !5
  %alias = load ptr, ptr %pp, align 8
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}

define i64 @callee_entry_zero_inst_switch(i64 %tag) !dbg !6 {
entry:
  switch i64 %tag, label %case1 [
    i64 0, label %case0
  ]
case0:
  call void @__mover_ensures(i1 true), !dbg !7
  ret i64 42
case1:
  ret i64 -999
}

define i64 @caller_exploits_callee_entry_switch(i64 %tag) !dbg !8 {
entry:
  %r = call i64 @callee_entry_zero_inst_switch(i64 %tag), !dbg !9
  %is42 = icmp eq i64 %r, 42
  call void @__mover_prove(i1 %is42), !dbg !9
  br i1 %is42, label %fast, label %real
fast:
  ret i64 42
real:
  ret i64 %r
}

define float @entry_zero_inst_indirectbr_trap(ptr %a, ptr %target) !dbg !10 {
entry:
  indirectbr ptr %target, [label %case0, label %case1]
case0:
  %v0 = load float, ptr %a, align 4
  ret float %v0
case1:
  call void @__mover_prove(i1 false), !dbg !11
  ret float 0.0
}

define float @unnamed_entry_zero_inst_switch_trap(ptr %0, i64 %1) !dbg !12 {
  switch i64 %1, label %case1 [
    i64 0, label %case0
  ]
case0:
  %v0 = load float, ptr %0, align 4
  ret float %v0
case1:
  call void @__mover_prove(i1 false), !dbg !13
  ret float 0.0
}

define float @entry_zero_inst_quoted_br_trap(ptr %a, i1 %flag) !dbg !14 {
entry:
  br i1 %flag, label %"case 0", label %"case 1"
"case 0":
  %v0 = load float, ptr %a, align 4
  ret float %v0
"case 1":
  call void @__mover_prove(i1 false), !dbg !15
  ret float 0.0
}

!1 = !DIFile(filename: "it6_sw.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "zero_inst_entry_switch_trap", file: !1, line: 1)
!5 = !DILocation(line: 5, column: 5, scope: !4)
!6 = distinct !DISubprogram(name: "callee_entry_zero_inst_switch", file: !1, line: 10)
!7 = !DILocation(line: 14, column: 5, scope: !6)
!8 = distinct !DISubprogram(name: "caller_exploits_callee_entry_switch", file: !1, line: 20)
!9 = !DILocation(line: 22, column: 5, scope: !8)
!10 = distinct !DISubprogram(name: "entry_zero_inst_indirectbr_trap", file: !1, line: 30)
!11 = !DILocation(line: 35, column: 5, scope: !10)
!12 = distinct !DISubprogram(name: "unnamed_entry_zero_inst_switch_trap", file: !1, line: 40)
!13 = !DILocation(line: 45, column: 5, scope: !12)
!14 = distinct !DISubprogram(name: "entry_zero_inst_quoted_br_trap", file: !1, line: 50)
!15 = !DILocation(line: 55, column: 5, scope: !14)
"""
    rep_sw_obs = verify_module(
        parse_llvm_ir(ir_it6_entry_sw_obs, target_source="/repo/it6_sw.mojo"),
        collect_facts=True,
    )
    assert not rep_sw_obs.ok
    assert rep_sw_obs.proven_facts is not None
    assert rep_sw_obs.proven_facts.functions == {}
    sw_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep_sw_obs.obligations:
        sw_by_fn.setdefault(ob.function, []).append(ob)
    assert [
        (o.kind, o.status, o.unknown_reason) for o in sw_by_fn["zero_inst_entry_switch_trap"]
    ] == [("prove", "UNKNOWN", "path_limit")]
    assert [
        (o.kind, o.status, o.unknown_reason) for o in sw_by_fn["callee_entry_zero_inst_switch"]
    ] == [("ensures", "UNKNOWN", "path_limit")]
    assert [(o.kind, o.status) for o in sw_by_fn["caller_exploits_callee_entry_switch"]] == [
        ("prove", "FAILED")
    ]
    assert [
        (o.kind, o.status, o.unknown_reason) for o in sw_by_fn["entry_zero_inst_indirectbr_trap"]
    ] == [("prove", "UNKNOWN", "path_limit")]
    assert [
        (o.kind, o.status, o.unknown_reason)
        for o in sw_by_fn["unnamed_entry_zero_inst_switch_trap"]
    ] == [("prove", "UNKNOWN", "path_limit")]
    # Iteration 12 Fix F3 parses space-quoted branch labels (`%"case 0"`, `%"case 1"`)
    # as exact `CondBrTerm`, refuting `prove(i1 false)` in `"case 1"` directly (`FAILED`).
    assert [
        (o.kind, o.status, o.unknown_reason) for o in sw_by_fn["entry_zero_inst_quoted_br_trap"]
    ] == [("prove", "FAILED", None)]

    # Fix 1 (no-obligation `param_noalias` trap + transitive switch callee
    # + `valid_fn_with_dead_blocks` + Fix 4 `inttoptr` cexpr):
    ir_it6_noalias_and_dead = """\
declare void @__mover_requires_disjoint(ptr, ptr)

define float @entry_zero_inst_switch_noalias_trap(ptr %a, ptr %pp, i64 %tag) !dbg !4 {
entry:
  switch i64 %tag, label %default [
    i64 0, label %case0
    i64 1, label %case1
  ]
case0:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  store float 11.0, ptr %a, align 4
  %v0 = load float, ptr %a, align 4
  ret float %v0
case1:
  %alias = load ptr, ptr %pp, align 8
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v1 = load float, ptr %a, align 4
  ret float %v1
default:
  ret float 0.0
}

define float @gep_inttoptr_cexpr_trap(ptr %a, ptr %b, i64 %delta) !dbg !5 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %alias = getelementptr i8, ptr inttoptr (i64 4096 to ptr), i64 %delta
  store float 11.0, ptr %a, align 4
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}

define float @select_inttoptr_cexpr_trap(ptr %a, ptr %b, i1 %flag) !dbg !6 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %alias = select i1 %flag, ptr inttoptr (i64 4096 to ptr), ptr %b
  store float 77.0, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}

define float @valid_fn_with_dead_blocks(ptr %a, ptr %b) !dbg !7 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %va = load float, ptr %a, align 4
  store float %va, ptr %b, align 4
  ret float %va
dead_after_ret:
  %vb = load float, ptr %b, align 4
  ret float %vb
}

define float @pure_switch_helper(ptr %pp, i64 %tag) !dbg !8 {
entry:
  switch i64 %tag, label %case1 [
    i64 0, label %case0
  ]
case0:
  ret float 1.0
case1:
  %p = load ptr, ptr %pp, align 8
  %v = load float, ptr %p, align 4
  ret float %v
}

define float @caller_of_pure_switch_helper_noalias_trap(ptr %a, ptr %pp, i64 %tag) !dbg !9 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  store float 77.0, ptr %a, align 4
  %r = call float @pure_switch_helper(ptr %pp, i64 %tag)
  ret float %r
}

!1 = !DIFile(filename: "it6_na.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "entry_zero_inst_switch_noalias_trap", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "gep_inttoptr_cexpr_trap", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "select_inttoptr_cexpr_trap", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "valid_fn_with_dead_blocks", file: !1, line: 30)
!8 = distinct !DISubprogram(name: "pure_switch_helper", file: !1, line: 40)
!9 = distinct !DISubprogram(name: "caller_of_pure_switch_helper_noalias_trap", file: !1, line: 50)
"""
    rep_na6 = verify_module(
        parse_llvm_ir(ir_it6_noalias_and_dead, target_source="/repo/it6_na.mojo"),
        collect_facts=True,
    )
    assert rep_na6.ok, rep_na6.format_text()
    assert rep_na6.proven_facts is not None
    na6_fns = rep_na6.proven_facts.functions
    assert "entry_zero_inst_switch_noalias_trap" not in na6_fns
    assert "pure_switch_helper" not in na6_fns
    assert na6_fns["caller_of_pure_switch_helper_noalias_trap"].param_noalias == frozenset()
    assert na6_fns["gep_inttoptr_cexpr_trap"].param_noalias == frozenset()
    assert na6_fns["select_inttoptr_cexpr_trap"].param_noalias == frozenset()
    assert na6_fns["valid_fn_with_dead_blocks"].param_noalias == frozenset({0, 1})

    # 2) Fix 2: `InsertValueInst` overwritten-prefix filtering across unextracted struct param,
    #    call-returned struct, `zeroinitializer`, constant aggregate `{ ptr null, i64 1 }`,
    #    nested leaf `(0, 1)` overwrite, and partial-`undef` non-unification!
    ir_it6_insert_overwrite = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)
declare { ptr, i64 } @opaque_make_pair()

define i64 @test_insert_overwrite({ { ptr, i64 }, i64 } %o1, { ptr, i64 } %s2) !dbg !4 {
entry:
  %sp1 = extractvalue { { ptr, i64 }, i64 } %o1, 0
  %len1 = extractvalue { ptr, i64 } %sp1, 1
  %req = icmp eq i64 %len1, 16
  call void @__mover_requires(i1 %req)
  %o2 = insertvalue { { ptr, i64 }, i64 } %o1, { ptr, i64 } %s2, 0
  %sp2 = extractvalue { { ptr, i64 }, i64 } %o2, 0
  %len2 = extractvalue { ptr, i64 } %sp2, 1
  %pr = icmp eq i64 %len2, 16
  call void @__mover_prove(i1 %pr)
  ret i64 %len2
}

define i64 @get_inner_len({ ptr, i64 } %s) !dbg !5 {
entry:
  %n = extractvalue { ptr, i64 } %s, 1
  %ok = icmp sge i64 %n, 16
  call void @__mover_requires(i1 %ok)
  call void @__mover_ensures(i1 %ok)
  ret i64 %n
}

define i64 @caller_overwrite_substruct({ { ptr, i64 }, i64 } %o, { ptr, i64 } %bad_sp) !dbg !6 {
entry:
  %sub0 = extractvalue { { ptr, i64 }, i64 } %o, 0
  %len0 = extractvalue { ptr, i64 } %sub0, 1
  %req0 = icmp eq i64 %len0, 16
  call void @__mover_requires(i1 %req0)
  %o2 = insertvalue { { ptr, i64 }, i64 } %o, { ptr, i64 } %bad_sp, 0
  %sub2 = extractvalue { { ptr, i64 }, i64 } %o2, 0
  %r = call i64 @get_inner_len({ ptr, i64 } %sub2)
  %len2 = extractvalue { ptr, i64 } %sub2, 1
  %is16 = icmp eq i64 %len2, 16
  call void @__mover_prove(i1 %is16)
  %not16 = icmp ne i64 %len2, 16
  br i1 %not16, label %bad, label %done
bad:
  call void @__mover_prove(i1 false)
  call void @__mover_ensures(i1 false)
  ret i64 777
done:
  ret i64 %r
}

define i64 @overwrite_with_call_struct({ { ptr, i64 }, i64 } %o1) !dbg !7 {
entry:
  %sp1 = extractvalue { { ptr, i64 }, i64 } %o1, 0
  %len1 = extractvalue { ptr, i64 } %sp1, 1
  %req = icmp eq i64 %len1, 16
  call void @__mover_requires(i1 %req)
  %cs = call { ptr, i64 } @opaque_make_pair()
  %o2 = insertvalue { { ptr, i64 }, i64 } %o1, { ptr, i64 } %cs, 0
  %sp2 = extractvalue { { ptr, i64 }, i64 } %o2, 0
  %len2 = extractvalue { ptr, i64 } %sp2, 1
  %pr = icmp eq i64 %len2, 16
  call void @__mover_prove(i1 %pr)
  ret i64 %len2
}

define i64 @overwrite_with_zeroinit_struct({ { ptr, i64 }, i64 } %o1) !dbg !8 {
entry:
  %sp1 = extractvalue { { ptr, i64 }, i64 } %o1, 0
  %len1 = extractvalue { ptr, i64 } %sp1, 1
  %req = icmp eq i64 %len1, 16
  call void @__mover_requires(i1 %req)
  %o2 = insertvalue { { ptr, i64 }, i64 } %o1, { ptr, i64 } zeroinitializer, 0
  %sp2 = extractvalue { { ptr, i64 }, i64 } %o2, 0
  %len2 = extractvalue { ptr, i64 } %sp2, 1
  %pr = icmp eq i64 %len2, 16
  call void @__mover_prove(i1 %pr)
  ret i64 %len2
}

define i64 @overwrite_nested_leaf({ { ptr, i64 }, i64 } %o1, i64 %new_len) !dbg !9 {
entry:
  %sp1 = extractvalue { { ptr, i64 }, i64 } %o1, 0
  %len1 = extractvalue { ptr, i64 } %sp1, 1
  %req = icmp eq i64 %len1, 16
  call void @__mover_requires(i1 %req)
  %o2 = insertvalue { { ptr, i64 }, i64 } %o1, i64 %new_len, 0, 1
  %sp2 = extractvalue { { ptr, i64 }, i64 } %o2, 0
  %len2 = extractvalue { ptr, i64 } %sp2, 1
  %pr = icmp eq i64 %len2, 16
  call void @__mover_prove(i1 %pr)
  ret i64 %len2
}

define i64 @overwrite_with_const_lit_struct({ { ptr, i64 }, i64 } %o1) !dbg !10 {
entry:
  %sp1 = extractvalue { { ptr, i64 }, i64 } %o1, 0
  %len1 = extractvalue { ptr, i64 } %sp1, 1
  %req = icmp eq i64 %len1, 16
  call void @__mover_requires(i1 %req)
  %o2 = insertvalue { { ptr, i64 }, i64 } %o1, { ptr, i64 } { ptr null, i64 1 }, 0
  %sp2 = extractvalue { { ptr, i64 }, i64 } %o2, 0
  %len2 = extractvalue { ptr, i64 } %sp2, 1
  %pr = icmp eq i64 %len2, 16
  call void @__mover_prove(i1 %pr)
  ret i64 %len2
}

define void @partial_undef_struct_no_false_eq() !dbg !11 {
entry:
  %p = insertvalue { i64, i64 } undef, i64 5, 0
  %o1 = insertvalue { { i64, i64 }, i64 } undef, { i64, i64 } %p, 0
  %o2 = insertvalue { { i64, i64 }, i64 } undef, { i64, i64 } %p, 0
  %s1 = extractvalue { { i64, i64 }, i64 } %o1, 0
  %s2 = extractvalue { { i64, i64 }, i64 } %o2, 0
  %a1 = extractvalue { i64, i64 } %s1, 1
  %b1 = extractvalue { i64, i64 } %s2, 1
  %eq = icmp eq i64 %a1, %b1
  call void @__mover_prove(i1 %eq)
  ret void
}

!1 = !DIFile(filename: "it6_iv.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "test_insert_overwrite", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "get_inner_len", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "caller_overwrite_substruct", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "overwrite_with_call_struct", file: !1, line: 30)
!8 = distinct !DISubprogram(name: "overwrite_with_zeroinit_struct", file: !1, line: 40)
!9 = distinct !DISubprogram(name: "overwrite_nested_leaf", file: !1, line: 50)
!10 = distinct !DISubprogram(name: "overwrite_with_const_lit_struct", file: !1, line: 60)
!11 = distinct !DISubprogram(name: "partial_undef_struct_no_false_eq", file: !1, line: 70)
"""
    rep_iv = verify_module(
        parse_llvm_ir(ir_it6_insert_overwrite, target_source="/repo/it6_iv.mojo"),
        collect_facts=True,
    )
    assert not rep_iv.ok
    iv_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_iv.obligations:
        iv_obs.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in iv_obs["test_insert_overwrite"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in iv_obs["caller_overwrite_substruct"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in iv_obs["overwrite_with_call_struct"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in iv_obs["overwrite_with_zeroinit_struct"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in iv_obs["overwrite_nested_leaf"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in iv_obs["overwrite_with_const_lit_struct"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in iv_obs["partial_undef_struct_no_false_eq"]] == [
        ("prove", "FAILED")
    ]

    # 3) Bonus Polish: `_mangled_type_matches_vir` scopes `DType.*` checks to `SIMD` heads
    #    so generic user structs like `MyTile[DType.float32]` still match `vty.kind == "struct"`!
    tile_vty = VIRType(
        kind="struct",
        fields=(VIRType(kind="other", bits=0, raw="float"), VIRType(kind="int", bits=64)),
    )
    assert ModuleVerifier._mangled_type_matches_vir("MyTile[DType.float32]", tile_vty) is True
    assert (
        ModuleVerifier._mangled_type_matches_vir("my_mod::MyTile[DType.float32]", tile_vty) is True
    )
    assert (
        ModuleVerifier._mangled_type_matches_vir("my_mod::MyTile[DType.int32, 1]", tile_vty) is True
    )
    assert (
        ModuleVerifier._mangled_type_matches_vir(
            "std::builtin::simd::SIMD[DType.float32, 1]", tile_vty
        )
        is False
    )


def test_it6_live_mojo_remediations(tmp_path: Path) -> None:
    # Single batched multi-function Mojo 1.3.0 module covering:
    # - Fix 2 soundness: `live_iv_outer_soundness_trap` (`call_requires`, `prove`, `ensures` FAIL)
    # - Fix 2 pure-Mojo completeness: `wrap_then_guard_valid` (`OuterPair16(sp, tag)` before
    #   `if sp.hi >= 16: consume_outer_pair16(local_o, scratch)` -> `PROVEN`!)
    # - Fix 3 soundness: `live_sym_uncollapsed_axiom` and `live_sym_uncollapsed_req` (plus
    #   `live_sym_uncollapsed_req_before_inv`) -> post-loop `prove` & `ensures` FAIL!
    it6_mojo = tmp_path / "it6_live_batch.mojo"
    it6_mojo.write_text(
        """\
from std.memory import Pointer
from mover import axiom, ensures, invariant, prove, requires


@fieldwise_init
struct InnerPair(TrivialRegisterPassable):
    var lo: Int32
    var hi: Int32


@fieldwise_init
struct OuterPair(TrivialRegisterPassable):
    var sp: InnerPair
    var tag: Int64


@fieldwise_init
struct InnerPair16(TrivialRegisterPassable):
    var lo: Int16
    var hi: Int16


@fieldwise_init
struct OuterPair16(TrivialRegisterPassable):
    var sp: InnerPair16
    var tag: Int32


@no_inline
def make_sixteen(scratch: Pointer[Int64, MutAnyOrigin]) -> Int32:
    scratch[] = 16
    var x: Int32 = 16
    ensures(x == 16)
    return x


@no_inline
def check_outer(
    o: OuterPair,
    scratch: Pointer[Int64, MutAnyOrigin],
) -> Int32:
    requires(o.sp.hi >= 16)
    scratch[] = o.tag + Int64(o.sp.lo)
    var n = o.sp.hi
    ensures(n >= 16)
    return n


@no_inline
def live_iv_outer_soundness_trap(
    o: OuterPair,
    bad_sp: InnerPair,
    scratch: Pointer[Int64, MutAnyOrigin],
) -> Int32:
    requires(o.sp.hi == 16)
    var o_llvm = __mlir_op.`builtin.unrealized_conversion_cast`[
        _type = __mlir_type.`!llvm.struct<(struct<(i32, i32)>, i64)>`
    ](o)
    var bad_llvm = __mlir_op.`builtin.unrealized_conversion_cast`[
        _type = __mlir_type.`!llvm.struct<(i32, i32)>`
    ](bad_sp)
    var o2_llvm = __mlir_op.`llvm.insertvalue`[
        position = __mlir_attr.`array<i64: 0>`,
        _type = __mlir_type.`!llvm.struct<(struct<(i32, i32)>, i64)>`,
    ](o_llvm, bad_llvm)
    var o2 = __mlir_op.`builtin.unrealized_conversion_cast`[_type = OuterPair](
        o2_llvm
    )
    var r = check_outer(o2, scratch)
    prove(r >= 16)
    if r < 16:
        prove(False)
        ensures(False)
        return 777
    ensures(r >= 16)
    return r


@no_inline
def consume_outer_pair16(
    o: OuterPair16,
    scratch: Pointer[Int32, MutAnyOrigin],
) -> Int16:
    requires(o.sp.hi >= 16)
    scratch[] = o.tag + Int32(o.sp.lo)
    var n = o.sp.hi
    ensures(n >= 16)
    return n


@no_inline
def wrap_then_guard_valid(
    sp: InnerPair16,
    tag: Int32,
    scratch: Pointer[Int32, MutAnyOrigin],
) -> Int16:
    var local_o = OuterPair16(sp, tag)
    scratch[] = tag
    if sp.hi >= 16:
        var r = consume_outer_pair16(local_o, scratch)
        prove(r >= 16)
        return r
    return 16


@no_inline
def live_sym_uncollapsed_axiom(
    n: Int,
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    requires(n == 10)
    var i: Int = 0
    var reached_end: Int = 0
    while i < n:
        invariant(reached_end == 0)
        axiom["true in body: i <= n - 1"](i <= n - 1)
        scratch[] = i
        if i == n - 1:
            prove(i == 9)
            reached_end = 1
        i += 1
    prove(reached_end == 0)
    ensures(reached_end == 0)
    if reached_end == 1:
        return 777
    return 0


@no_inline
def live_sym_uncollapsed_req(
    n: Int,
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    requires(n == 10)
    var i: Int = 0
    var reached_end: Int = 0
    while i < n:
        invariant(reached_end == 0)
        requires(i <= n - 1)
        scratch[] = i
        if i == n - 1:
            prove(i == 9)
            reached_end = 1
        i += 1
    prove(reached_end == 0)
    ensures(reached_end == 0)
    if reached_end == 1:
        return 777
    return 0


@no_inline
def live_sym_uncollapsed_req_before_inv(
    n: Int,
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    requires(n == 10)
    var i: Int = 0
    var reached_end: Int = 0
    while i < n:
        requires(i <= n - 1)
        invariant(reached_end == 0)
        scratch[] = i
        if i == n - 1:
            reached_end = 1
        i += 1
    prove(reached_end == 0)
    ensures(reached_end == 0)
    return reached_end


def main():
    var sc64 = List[Int64](length=4, fill=0)
    var sc32 = List[Int32](length=4, fill=0)
    var sci = List[Int](length=4, fill=0)
    var sixteen = make_sixteen(sc64.unsafe_ptr())
    var good_o = OuterPair(InnerPair(5, sixteen), 42)
    var bad_sp = InnerPair(0, 1)
    _ = live_iv_outer_soundness_trap(good_o, bad_sp, sc64.unsafe_ptr())
    _ = wrap_then_guard_valid(InnerPair16(3, 24), 9, sc32.unsafe_ptr())
    _ = live_sym_uncollapsed_axiom(10, sci.unsafe_ptr())
    _ = live_sym_uncollapsed_req(10, sci.unsafe_ptr())
    _ = live_sym_uncollapsed_req_before_inv(10, sci.unsafe_ptr())
""",
        encoding="utf-8",
    )
    rep = verify_file(it6_mojo, cache_dir=tmp_path / "cache_it6", collect_facts=True)
    assert not rep.ok
    assert rep.proven_facts is not None
    assert rep.proven_facts.functions == {}

    obs_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep.obligations:
        obs_by_fn.setdefault(ob.function, []).append(ob)

    # Pure-Mojo nested-struct local construction before guard (`wrap_then_guard_valid`) -> PROVEN!
    assert [(o.kind, o.status) for o in obs_by_fn["consume_outer_pair16"]] == [
        ("ensures", "PROVEN")
    ]
    assert [(o.kind, o.status) for o in obs_by_fn["wrap_then_guard_valid"]] == [
        ("call_requires", "PROVEN"),
        ("prove", "PROVEN"),
    ]

    # Live Mojo `llvm.insertvalue` sub-struct overwrite trap -> FAILED!
    assert [(o.kind, o.status) for o in obs_by_fn["live_iv_outer_soundness_trap"]] == [
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
        ("ensures", "PROVEN"),
    ]
    assert "bad_sp.field1" in obs_by_fn["live_iv_outer_soundness_trap"][0].counterexample

    # Live Mojo Step 5b unentered-exit body `axiom` & `requires` traps -> post-loop FAILED!
    assert [(o.kind, o.status) for o in obs_by_fn["live_sym_uncollapsed_axiom"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "PROVEN"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in obs_by_fn["live_sym_uncollapsed_req"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "PROVEN"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in obs_by_fn["live_sym_uncollapsed_req_before_inv"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
    ]


# ---------------------------------------------------------------------------
# 11. Iteration 7 Surgical Remediation Regression Suite (Fixes 1-4)
# ---------------------------------------------------------------------------


def test_it7_unit_ir_remediations() -> None:
    """Unit VIR tests for Iteration 7 Fixes 1, 2, 3, and 4."""
    # 1) Fix 1: Space-/punctuation-quoted & indented LLVM 20 basic-block labels
    #    + same-line `label: inst` + basic-block terminator finality!
    ir_it7_labels_obs = """\
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)

define dso_local float @repro_1a_dead_cleanup(ptr %a, ptr %pp, i1 %cond) !dbg !4 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  br i1 %cond, label %bad_arm, label %safe_arm
"dead cleanup":
  br label %safe_arm
bad_arm:
  call void @__mover_prove(i1 false), !dbg !5
  %alias = load ptr, ptr %pp, align 8
  store float 1.100000e+01, ptr %a, align 4
  store float 7.700000e+01, ptr %alias, align 4
  %v1 = load float, ptr %a, align 4
  ret float %v1
safe_arm:
  store float 1.100000e+01, ptr %a, align 4
  %v0 = load float, ptr %a, align 4
  ret float %v0
}

define dso_local i64 @repro_1b_f1(i64 %x) !dbg !6 {
entry:
  call void @__mover_ensures(i1 true), !dbg !7
  ret i64 %x
"dead block":
  ret i64 42
}

define dso_local i64 @repro_1b_f2(i64 %x) !dbg !8 {
entry:
  %r = call i64 @repro_1b_f1(i64 %x), !dbg !9
  %is42 = icmp eq i64 %r, 42
  call void @__mover_prove(i1 %is42), !dbg !9
  br i1 %is42, label %fast, label %real
fast:
  ret i64 42
real:
  ret i64 %r
}

define dso_local void @repro_1c_indented_and_plus(i1 %cond) !dbg !10 {
entry:
  br i1 %cond, label %bad_arm, label %safe_arm
  dead_indented:
  br label %safe_arm
"dead+plus":
  br label %safe_arm
bad_arm: call void @__mover_prove(i1 false), !dbg !11
  ret void
safe_arm:
  ret void
}

define float @entry_0inst_space_quoted_br(ptr %a, i1 %flag) !dbg !12 {
entry:
  br i1 %flag, label %"case 0", label %"case 1"
"case 0":
  %v0 = load float, ptr %a, align 4
  ret float %v0
"case 1":
  call void @__mover_prove(i1 false), !dbg !13
  ret float 0.0
}

define i64 @implicit_unnamed_after_term(i1 %0) !dbg !14 {
  br i1 %0, label %2, label %3
  call void @__mover_prove(i1 false), !dbg !15
  ret i64 10
  ret i64 20
}

!1 = !DIFile(filename: "it7_lbl.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "repro_1a_dead_cleanup", file: !1, line: 1)
!5 = !DILocation(line: 5, column: 3, scope: !4)
!6 = distinct !DISubprogram(name: "repro_1b_f1", file: !1, line: 10)
!7 = !DILocation(line: 12, column: 3, scope: !6)
!8 = distinct !DISubprogram(name: "repro_1b_f2", file: !1, line: 20)
!9 = !DILocation(line: 22, column: 3, scope: !8)
!10 = distinct !DISubprogram(name: "repro_1c_indented_and_plus", file: !1, line: 30)
!11 = !DILocation(line: 35, column: 3, scope: !10)
!12 = distinct !DISubprogram(name: "entry_0inst_space_quoted_br", file: !1, line: 40)
!13 = !DILocation(line: 45, column: 3, scope: !12)
!14 = distinct !DISubprogram(name: "implicit_unnamed_after_term", file: !1, line: 50)
!15 = !DILocation(line: 52, column: 3, scope: !14)
"""
    mod_lbl = parse_llvm_ir(ir_it7_labels_obs, target_source="/repo/it7_lbl.mojo")
    assert [b.label for b in mod_lbl.functions["repro_1a_dead_cleanup"].blocks] == [
        "entry",
        "dead cleanup",
        "bad_arm",
        "safe_arm",
    ]
    assert [b.label for b in mod_lbl.functions["entry_0inst_space_quoted_br"].blocks] == [
        "entry",
        "case 0",
        "case 1",
    ]
    rep_lbl = verify_module(mod_lbl, collect_facts=True)
    assert not rep_lbl.ok
    assert rep_lbl.proven_facts is not None
    assert rep_lbl.proven_facts.functions == {}
    lbl_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep_lbl.obligations:
        lbl_by_fn.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in lbl_by_fn["repro_1a_dead_cleanup"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in lbl_by_fn["repro_1b_f1"]] == [("ensures", "PROVEN")]
    assert [(o.kind, o.status) for o in lbl_by_fn["repro_1b_f2"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in lbl_by_fn["repro_1c_indented_and_plus"]] == [
        ("prove", "FAILED")
    ]
    # Iteration 12 Fix F3 parses space-quoted branch labels (`%"case 0"`, `%"case 1"`)
    # as exact `CondBrTerm`, refuting `prove(i1 false)` in `"case 1"` directly (`FAILED`).
    assert [
        (o.kind, o.status, o.unknown_reason) for o in lbl_by_fn["entry_0inst_space_quoted_br"]
    ] == [("prove", "FAILED", None)]
    # LLVM 20 `NextValID` numbering assigns implicit unnamed blocks `%2` and `%3`,
    # allowing `br i1 %0, label %2, label %3` to reach `prove(i1 false)` in `%2` -> `FAILED`.
    assert [
        (o.kind, o.status, o.unknown_reason) for o in lbl_by_fn["implicit_unnamed_after_term"]
    ] == [("prove", "FAILED", None)]

    # Also verify no-obligation fact export suppression on 1A (`param_noalias == frozenset()`)
    # and 1B (`f1.return_range is None`, `f2.branch_folds == {}`)!
    ir_it7_labels_facts = """\
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @__mover_ensures(i1)

define dso_local float @repro_1a_noalias_only(ptr %a, ptr %pp, i1 %cond) !dbg !4 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  br i1 %cond, label %bad_arm, label %safe_arm
"dead cleanup":
  br label %safe_arm
bad_arm:
  %alias = load ptr, ptr %pp, align 8
  store float 1.100000e+01, ptr %a, align 4
  store float 7.700000e+01, ptr %alias, align 4
  %v1 = load float, ptr %a, align 4
  ret float %v1
safe_arm:
  store float 1.100000e+01, ptr %a, align 4
  %v0 = load float, ptr %a, align 4
  ret float %v0
}

define dso_local i64 @repro_1b_f1_facts(i64 %x) !dbg !5 {
entry:
  call void @__mover_ensures(i1 true)
  ret i64 %x
"dead block":
  ret i64 42
}

define dso_local i64 @repro_1b_f2_facts(i64 %x) !dbg !6 {
entry:
  call void @__mover_ensures(i1 true)
  %r = call i64 @repro_1b_f1_facts(i64 %x)
  %is42 = icmp eq i64 %r, 42
  br i1 %is42, label %fast, label %real
fast:
  ret i64 42
real:
  ret i64 %r
}

!1 = !DIFile(filename: "it7_lbl_f.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "repro_1a_noalias_only", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "repro_1b_f1_facts", file: !1, line: 20)
!6 = distinct !DISubprogram(name: "repro_1b_f2_facts", file: !1, line: 30)
"""
    rep_lf = verify_module(
        parse_llvm_ir(ir_it7_labels_facts, target_source="/repo/it7_lbl_f.mojo"),
        collect_facts=True,
    )
    assert rep_lf.ok, rep_lf.format_text()
    assert rep_lf.proven_facts is not None
    lf_fns = rep_lf.proven_facts.functions
    assert lf_fns["repro_1a_noalias_only"].param_noalias == frozenset()
    assert lf_fns["repro_1b_f1_facts"].return_range is None
    assert lf_fns["repro_1b_f2_facts"].branch_folds == {}

    # 2) Fix 2 & Fix 3: Step 5b body `CallInst` postcondition gating + `undef`/`poison`
    #    & pre-extracted partial-`undef` struct non-unification!
    ir_it7_step5b_and_undef = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)
declare void @__mover_invariant(i1)
declare void @__mover_axiom_hex_74727565(i1)

define i64 @body_re_helper(i64 %x) !dbg !4 {
entry:
  %z = icmp eq i64 %x, 0
  call void @__mover_axiom_hex_74727565(i1 %z)
  call void @__mover_ensures(i1 %z)
  ret i64 %x
}

define i64 @loop_call_axiom_before_inv(i64 %n) !dbg !5 {
entry:
  %n10 = icmp eq i64 %n, 10
  call void @__mover_requires(i1 %n10)
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %latch ]
  %re = phi i64 [ 0, %entry ], [ %renext, %latch ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %dummy = call i64 @body_re_helper(i64 %re)
  %re0 = icmp eq i64 %re, 0
  call void @__mover_invariant(i1 %re0)
  %nm1 = sub i64 %n, 1
  %is_last = icmp eq i64 %i, %nm1
  br i1 %is_last, label %set1, label %keep0
set1:
  br label %latch
keep0:
  br label %latch
latch:
  %renext = phi i64 [ 1, %set1 ], [ %re, %keep0 ]
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %re_exit0 = icmp eq i64 %re, 0
  call void @__mover_prove(i1 %re_exit0)
  ret i64 %re
}

define void @direct_undef_extract_eq_trap() !dbg !6 {
entry:
  %a = extractvalue { i64, i64 } undef, 0
  %b = extractvalue { i64, i64 } undef, 0
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @direct_poison_extract_eq_trap() !dbg !7 {
entry:
  %a = extractvalue { i64, i64 } poison, 0
  %b = extractvalue { i64, i64 } poison, 0
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @cross_width_undef_extract_bound_trap() !dbg !8 {
entry:
  %a32 = extractvalue { i32, i64 } undef, 0
  %b64 = extractvalue { i64, i64 } undef, 0
  %nonneg = icmp sge i64 %b64, 0
  call void @__mover_prove(i1 %nonneg)
  ret void
}

define void @partial_undef_pre_extract_then_insert_trap() !dbg !9 {
entry:
  %p = insertvalue { i64, i64 } undef, i64 5, 0
  %u0 = extractvalue { i64, i64 } %p, 1
  %o1 = insertvalue { { i64, i64 }, i64 } undef, { i64, i64 } %p, 0
  %o2 = insertvalue { { i64, i64 }, i64 } undef, { i64, i64 } %p, 0
  %s1 = extractvalue { { i64, i64 }, i64 } %o1, 0
  %s2 = extractvalue { { i64, i64 }, i64 } %o2, 0
  %a1 = extractvalue { i64, i64 } %s1, 1
  %b1 = extractvalue { i64, i64 } %s2, 1
  %eq = icmp eq i64 %a1, %b1
  call void @__mover_prove(i1 %eq)
  ret void
}

define i64 @get_pair_second({ i64, i64 } %s) !dbg !10 {
entry:
  %v = extractvalue { i64, i64 } %s, 1
  %eq = icmp eq i64 %v, %v
  call void @__mover_ensures(i1 %eq)
  ret i64 %v
}

define void @two_undef_struct_calls_trap() !dbg !11 {
entry:
  %r1 = call i64 @get_pair_second({ i64, i64 } undef)
  %r2 = call i64 @get_pair_second({ i64, i64 } undef)
  %eq = icmp eq i64 %r1, %r2
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @insert_undef_into_valid_struct_trap({ i64, i64 } %valid) !dbg !12 {
entry:
  %v1 = extractvalue { i64, i64 } %valid, 1
  %req = icmp eq i64 %v1, 42
  call void @__mover_requires(i1 %req)
  %clob = insertvalue { i64, i64 } %valid, i64 undef, 1
  %x1 = extractvalue { i64, i64 } %clob, 1
  %x2 = extractvalue { i64, i64 } %clob, 1
  %is42 = icmp eq i64 %x1, 42
  call void @__mover_prove(i1 %is42)
  %eq = icmp eq i64 %x1, %x2
  call void @__mover_prove(i1 %eq)
  ret void
}

!1 = !DIFile(filename: "it7_s5u.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "body_re_helper", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "loop_call_axiom_before_inv", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "direct_undef_extract_eq_trap", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "direct_poison_extract_eq_trap", file: !1, line: 30)
!8 = distinct !DISubprogram(name: "cross_width_undef_extract_bound_trap", file: !1, line: 40)
!9 = distinct !DISubprogram(name: "partial_undef_pre_extract_then_insert_trap", file: !1, line: 50)
!10 = distinct !DISubprogram(name: "get_pair_second", file: !1, line: 60)
!11 = distinct !DISubprogram(name: "two_undef_struct_calls_trap", file: !1, line: 70)
!12 = distinct !DISubprogram(name: "insert_undef_into_valid_struct_trap", file: !1, line: 80)
"""
    rep_s5u = verify_module(
        parse_llvm_ir(ir_it7_step5b_and_undef, target_source="/repo/it7_s5u.mojo"),
        collect_facts=True,
    )
    assert not rep_s5u.ok
    assert rep_s5u.proven_facts is not None
    assert rep_s5u.proven_facts.functions == {}
    s5u_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep_s5u.obligations:
        s5u_by_fn.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in s5u_by_fn["loop_call_axiom_before_inv"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in s5u_by_fn["direct_undef_extract_eq_trap"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in s5u_by_fn["direct_poison_extract_eq_trap"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in s5u_by_fn["cross_width_undef_extract_bound_trap"]] == [
        ("prove", "FAILED")
    ]
    assert [
        (o.kind, o.status) for o in s5u_by_fn["partial_undef_pre_extract_then_insert_trap"]
    ] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in s5u_by_fn["two_undef_struct_calls_trap"]] == [
        ("call_requires", "FAILED"),
        ("call_requires", "FAILED"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in s5u_by_fn["insert_undef_into_valid_struct_trap"]] == [
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]

    # 3) Fix 4: Non-scalar `SIMD[DType.int32, 4]` matches only `VIRType(kind="other")`!
    tile_vty = VIRType(
        kind="struct",
        fields=(VIRType(kind="ptr"), VIRType(kind="int", bits=64)),
    )
    i32_vty = VIRType(kind="int", bits=32)
    vec_vty = VIRType(kind="other", bits=0, raw="<4 x i32>")
    for m_vec in ("SIMD[DType.int32, 4]", "std::builtin::simd::SIMD[DType.int32, 4]"):
        assert ModuleVerifier._mangled_type_matches_vir(m_vec, tile_vty) is False
        assert ModuleVerifier._mangled_type_matches_vir(m_vec, i32_vty) is False
        assert ModuleVerifier._mangled_type_matches_vir(m_vec, vec_vty) is True


def test_it7_live_mojo_remediations(tmp_path: Path) -> None:
    """Single batched multi-function Mojo 1.3.0 regression test covering Fixes 2, 3, and 4."""
    it7_mojo = tmp_path / "it7_live_batch.mojo"
    it7_mojo.write_text(
        """\
from std.memory import Pointer
from mover import axiom, ensures, invariant, prove, requires


@fieldwise_init
struct MyTile[dt: DType, orig: MutOrigin](TrivialRegisterPassable):
    var ptr: Pointer[Scalar[Self.dt], Self.orig]
    var len: Int


@fieldwise_init
struct Pair64(TrivialRegisterPassable):
    var a: Int64
    var b: Int64


@fieldwise_init
struct Pair32_64(TrivialRegisterPassable):
    var a: Int32
    var b: Int64


@fieldwise_init
struct Outer64(TrivialRegisterPassable):
    var p: Pair64
    var tag: Int64


@no_inline
def body_re_helper(x: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    axiom["true on every runtime call: x == 0"](x == 0)
    scratch[] = x
    ensures(x == 0)
    return x


@no_inline
def live_step5b_lower_fold_exploit(
    n: Int,
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    requires(n == 10)
    var i: Int = 0
    var reached_end: Int = 0
    while i < n:
        _ = body_re_helper(reached_end, scratch)
        invariant(reached_end == 0)
        if i == n - 1:
            reached_end = 1
        i += 1
    prove(reached_end == 0)
    if reached_end != 0:
        prove(False)
        ensures(False)
        return -777
    ensures(reached_end == 0)
    return 0


@no_inline
def pure_add_two(x: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    requires(x >= 0 and x <= 1000)
    scratch[] = x
    var res = x + 2
    ensures(res == x + 2)
    return res


@no_inline
def live_valid_helper_loop_inv(
    n: Int,
    scratch: Pointer[Int, MutAnyOrigin],
) -> Int:
    requires(n >= 0 and n <= 16)
    var i: Int = 0
    var acc: Int = 0
    while i < n:
        invariant(acc == i * 2)
        acc = pure_add_two(acc, scratch)
        i += 1
    prove(acc == n * 2)
    ensures(acc == n * 2)
    return acc


@no_inline
def id_i64(x: Int64, scratch: Pointer[Int64, MutAnyOrigin]) -> Int64:
    scratch[] = x
    ensures(x == x)
    return x


@no_inline
def get_outer_b(o: Outer64, scratch: Pointer[Int64, MutAnyOrigin]) -> Int64:
    var b = o.p.b
    scratch[] = b
    ensures(b == o.p.b)
    return b


@no_inline
def get_pair_a(p: Pair64, scratch: Pointer[Int64, MutAnyOrigin]) -> Int64:
    var a = p.a
    scratch[] = a
    ensures(a == p.a)
    return a


@no_inline
def get_pair32_a(p: Pair32_64, scratch: Pointer[Int64, MutAnyOrigin]) -> Int32:
    var a = p.a
    scratch[] = Int64(a)
    ensures(a == p.a)
    return a


@no_inline
def live_partial_undef_exploit(x: Int64, scratch: Pointer[Int64, MutAnyOrigin]) -> Int64:
    var u = __mlir_op.`llvm.mlir.undef`[
        _type = __mlir_type.`!llvm.struct<(i64, i64)>`
    ]()
    var x_i64 = __mlir_op.`builtin.unrealized_conversion_cast`[_type = __mlir_type.i64](x)
    var p_llvm = __mlir_op.`llvm.insertvalue`[
        position = __mlir_attr.`array<i64: 0>`,
        _type = __mlir_type.`!llvm.struct<(i64, i64)>`,
    ](u, x_i64)
    var pre_b_raw = __mlir_op.`llvm.extractvalue`[
        position = __mlir_attr.`array<i64: 1>`,
        _type = __mlir_type.i64,
    ](p_llvm)
    var pre_b = __mlir_op.`builtin.unrealized_conversion_cast`[_type = Int64](pre_b_raw)
    _ = id_i64(pre_b, scratch)
    var p = __mlir_op.`builtin.unrealized_conversion_cast`[_type = Pair64](p_llvm)
    var o1 = Outer64(p, 10)
    var o2 = Outer64(p, 20)
    var b1 = get_outer_b(o1, scratch)
    var b2 = get_outer_b(o2, scratch)
    prove(b1 == b2)
    return pre_b + b1 + b2


@no_inline
def live_direct_undef_two_structs_exploit(scratch: Pointer[Int64, MutAnyOrigin]) -> Int64:
    var u32_raw = __mlir_op.`llvm.mlir.undef`[
        _type = __mlir_type.`!llvm.struct<(i32, i64)>`
    ]()
    var u32 = __mlir_op.`builtin.unrealized_conversion_cast`[_type = Pair32_64](u32_raw)
    var a32 = get_pair32_a(u32, scratch)
    var u1_raw = __mlir_op.`llvm.mlir.undef`[
        _type = __mlir_type.`!llvm.struct<(i64, i64)>`
    ]()
    var u2_raw = __mlir_op.`llvm.mlir.undef`[
        _type = __mlir_type.`!llvm.struct<(i64, i64)>`
    ]()
    var u1 = __mlir_op.`builtin.unrealized_conversion_cast`[_type = Pair64](u1_raw)
    var u2 = __mlir_op.`builtin.unrealized_conversion_cast`[_type = Pair64](u2_raw)
    var b1 = get_pair_a(u1, scratch)
    var b2 = get_pair_a(u2, scratch)
    prove(b1 >= 0)
    prove(b1 == b2)
    return Int64(a32) + b1 + b2


@always_inline
def drop_ivec(v: SIMD[DType.int32, 4]):
    pass


@no_inline
def dae_inlined_dead_int_simd_vec(
    dead_ivec: SIMD[DType.int32, 4],
    tile: MyTile[DType.float32, MutAnyOrigin],
    live_i32: Int32,
) -> Int:
    drop_ivec(dead_ivec)
    prove(tile.len >= 16)
    prove(live_i32 >= 0)
    return tile.len + Int(live_i32)


def main():
    var sci = List[Int](length=4, fill=0)
    var sc64 = List[Int64](length=4, fill=0)
    var fbuf = List[Float32](length=8, fill=0.0)
    _ = live_step5b_lower_fold_exploit(10, sci.unsafe_ptr())
    _ = live_valid_helper_loop_inv(4, sci.unsafe_ptr())
    _ = live_partial_undef_exploit(5, sc64.unsafe_ptr())
    _ = live_direct_undef_two_structs_exploit(sc64.unsafe_ptr())
    _ = dae_inlined_dead_int_simd_vec(
        SIMD[DType.int32, 4](1, 2, 3, 4),
        MyTile[DType.float32, MutAnyOrigin](fbuf.unsafe_ptr(), 8),
        Int32(-1),
    )
""",
        encoding="utf-8",
    )
    rep = verify_file(it7_mojo, cache_dir=tmp_path / "cache_it7", collect_facts=True)
    assert not rep.ok
    assert rep.proven_facts is not None
    assert rep.proven_facts.functions == {}

    obs_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep.obligations:
        obs_by_fn.setdefault(ob.function, []).append(ob)

    # Fix 2: Step 5b body helper `ensures` exploit -> post-loop obligations FAIL,
    # while valid loop helper invariant (`live_valid_helper_loop_inv`) -> PROVEN!
    assert [(o.kind, o.status) for o in obs_by_fn["live_step5b_lower_fold_exploit"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
        ("ensures", "PROVEN"),
    ]
    assert [(o.kind, o.status) for o in obs_by_fn["live_valid_helper_loop_inv"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("call_requires", "PROVEN"),
        ("prove", "PROVEN"),
        ("ensures", "PROVEN"),
    ]

    # Fix 3: Pre-extracted partial-`undef` struct & direct cross-width/same-width `undef` -> FAIL!
    assert [(o.kind, o.status) for o in obs_by_fn["live_partial_undef_exploit"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in obs_by_fn["live_direct_undef_two_structs_exploit"]] == [
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]

    # Fix 4: Non-scalar `SIMD[DType.int32, 4]` DAE alignment preserves exact parameter names!
    dae_obs = obs_by_fn["dae_inlined_dead_int_simd_vec"]
    assert [(o.kind, o.status) for o in dae_obs] == [
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]
    assert dae_obs[0].counterexample == {"len(tile)": 0}
    assert dae_obs[1].counterexample == {"live_i32": -1}


# ---------------------------------------------------------------------------
# 12. Iteration 8 Surgical Remediation Regression Suite (Fixes A1, A2, B1-B4)
# ---------------------------------------------------------------------------


def test_it8_unit_ir_remediations() -> None:
    """Unit LLVM 20 IR / VIR regression tests for Iteration 8 Fixes A1, A2, and B1-B4."""
    # 1) Fix A1 & Fix A2 soundness traps:
    #    - `hdr_phi_equate_step5b_exploit` (unrelated zero `guard_blk` phi under `havoc_guard`)
    #    - `hdr_phi_equate_incoming_step5b_trap` (`%re` IS an incoming operand of `%g_sneaky`)
    #    - `loop_phi_undef_struct_exploit` & `loop_phi_partial_undef_struct_trap`
    #    - `loop_phi_body_clobber_undef_struct_trap` (entry initialized, backedge clobbers leaf 1)
    #    - `inner_loop_undef_struct_havoc_trap`
    #    - `acyclic_scalar_phi_undef_trap` & `acyclic_scalar_select_undef_trap`
    ir_it8_soundness = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_ensures(i1)
declare void @__mover_invariant(i1)

define i64 @hdr_phi_equate_step5b_exploit(i64 %n) !dbg !4 {
entry:
  %n10 = icmp eq i64 %n, 10
  call void @__mover_requires(i1 %n10)
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %latch ]
  %re = phi i64 [ 0, %entry ], [ %renext, %latch ]
  %lt = icmp slt i64 %i, %n
  br i1 %lt, label %chk_re, label %guard_blk
chk_re:
  %re_is_0 = icmp eq i64 %re, 0
  br label %guard_blk
guard_blk:
  %g_zero = phi i64 [ 0, %chk_re ], [ 0, %hdr ]
  %kg = phi i1 [ %re_is_0, %chk_re ], [ false, %hdr ]
  br i1 %kg, label %body, label %exit
body:
  %gz0 = icmp eq i64 %g_zero, 0
  call void @__mover_invariant(i1 %gz0)
  %is5 = icmp eq i64 %i, 5
  %renext = select i1 %is5, i64 1, i64 %re
  br label %latch
latch:
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %re0 = icmp eq i64 %re, 0
  call void @__mover_prove(i1 %re0)
  ret i64 %re
}

define i64 @hdr_phi_equate_incoming_step5b_trap(i64 %n) !dbg !5 {
entry:
  %n10 = icmp eq i64 %n, 10
  call void @__mover_requires(i1 %n10)
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %latch ]
  %re = phi i64 [ 0, %entry ], [ %renext, %latch ]
  %lt = icmp slt i64 %i, %n
  br i1 %lt, label %chk_re, label %guard_blk
chk_re:
  %re_is_0 = icmp eq i64 %re, 0
  br i1 %re_is_0, label %cont_arm, label %guard_blk
cont_arm:
  br label %guard_blk
guard_blk:
  %g_sneaky = phi i64 [ %re, %cont_arm ], [ 0, %chk_re ], [ 0, %hdr ]
  %kg = phi i1 [ true, %cont_arm ], [ false, %chk_re ], [ false, %hdr ]
  br i1 %kg, label %body, label %exit
body:
  %gs0 = icmp eq i64 %g_sneaky, 0
  call void @__mover_invariant(i1 %gs0)
  %is5 = icmp eq i64 %i, 5
  %renext = select i1 %is5, i64 1, i64 %re
  br label %latch
latch:
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %re0 = icmp eq i64 %re, 0
  call void @__mover_prove(i1 %re0)
  ret i64 %re
}

define void @loop_phi_undef_struct_exploit(i64 %n) !dbg !6 {
entry:
  %ok = icmp eq i64 %n, 4
  call void @__mover_requires(i1 %ok)
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %body ]
  %s = phi { i64, i64 } [ undef, %entry ], [ %s, %body ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %a = extractvalue { i64, i64 } %s, 1
  %b = extractvalue { i64, i64 } %s, 1
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %x = extractvalue { i64, i64 } %s, 1
  %y = extractvalue { i64, i64 } %s, 1
  %eq2 = icmp eq i64 %x, %y
  call void @__mover_prove(i1 %eq2)
  ret void
}

define void @loop_phi_partial_undef_struct_trap(i64 %n) !dbg !7 {
entry:
  %ok = icmp eq i64 %n, 4
  call void @__mover_requires(i1 %ok)
  %p0 = insertvalue { i64, i64 } undef, i64 5, 0
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %body ]
  %s = phi { i64, i64 } [ %p0, %entry ], [ %s, %body ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %a = extractvalue { i64, i64 } %s, 1
  %b = extractvalue { i64, i64 } %s, 1
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %x = extractvalue { i64, i64 } %s, 1
  %y = extractvalue { i64, i64 } %s, 1
  %eq2 = icmp eq i64 %x, %y
  call void @__mover_prove(i1 %eq2)
  ret void
}

define void @loop_phi_body_clobber_undef_struct_trap(i64 %n) !dbg !8 {
entry:
  %ok = icmp eq i64 %n, 4
  call void @__mover_requires(i1 %ok)
  %p0 = insertvalue { i64, i64 } undef, i64 5, 0
  %p1 = insertvalue { i64, i64 } %p0, i64 10, 1
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %body ]
  %s = phi { i64, i64 } [ %p1, %entry ], [ %s_next, %body ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %a = extractvalue { i64, i64 } %s, 1
  %b = extractvalue { i64, i64 } %s, 1
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  %s_next = insertvalue { i64, i64 } %s, i64 undef, 1
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %x = extractvalue { i64, i64 } %s, 1
  %y = extractvalue { i64, i64 } %s, 1
  %eq2 = icmp eq i64 %x, %y
  call void @__mover_prove(i1 %eq2)
  ret void
}

define void @inner_loop_undef_struct_havoc_trap(i64 %n) !dbg !9 {
entry:
  %ok = icmp eq i64 %n, 2
  call void @__mover_requires(i1 %ok)
  br label %outer_hdr
outer_hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %outer_latch ]
  %ocmp = icmp slt i64 %i, %n
  br i1 %ocmp, label %inner_hdr, label %done
inner_hdr:
  %j = phi i64 [ 0, %outer_hdr ], [ %jnext, %inner_hdr ]
  %p_in = insertvalue { i64, i64 } undef, i64 %j, 0
  %jnext = add i64 %j, 1
  %icmp = icmp slt i64 %jnext, %n
  br i1 %icmp, label %inner_hdr, label %outer_latch
outer_latch:
  %a1 = extractvalue { i64, i64 } %p_in, 1
  %a2 = extractvalue { i64, i64 } %p_in, 1
  %eq = icmp eq i64 %a1, %a2
  call void @__mover_prove(i1 %eq)
  %inext = add i64 %i, 1
  br label %outer_hdr
done:
  ret void
}

define void @acyclic_scalar_phi_undef_trap(i1 %c) !dbg !10 {
entry:
  br i1 %c, label %b1, label %b2
b1:
  br label %merge
b2:
  br label %merge
merge:
  %u = phi i64 [ undef, %b1 ], [ 42, %b2 ]
  %o1 = insertvalue { i64, i64 } undef, i64 %u, 0
  %o2 = insertvalue { i64, i64 } undef, i64 %u, 0
  %a1 = extractvalue { i64, i64 } %o1, 0
  %a2 = extractvalue { i64, i64 } %o2, 0
  %eq = icmp eq i64 %a1, %a2
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @acyclic_scalar_select_undef_trap(i1 %c) !dbg !11 {
entry:
  %u = select i1 %c, i64 undef, i64 42
  %o1 = insertvalue { i64, i64 } undef, i64 %u, 0
  %o2 = insertvalue { i64, i64 } undef, i64 %u, 0
  %a1 = extractvalue { i64, i64 } %o1, 0
  %a2 = extractvalue { i64, i64 } %o2, 0
  %eq = icmp eq i64 %a1, %a2
  call void @__mover_prove(i1 %eq)
  ret void
}

!1 = !DIFile(filename: "it8_snd.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "hdr_phi_equate_step5b_exploit", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "hdr_phi_equate_incoming_step5b_trap", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "loop_phi_undef_struct_exploit", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "loop_phi_partial_undef_struct_trap", file: !1, line: 30)
!8 = distinct !DISubprogram(name: "loop_phi_body_clobber_undef_struct_trap", file: !1, line: 40)
!9 = distinct !DISubprogram(name: "inner_loop_undef_struct_havoc_trap", file: !1, line: 50)
!10 = distinct !DISubprogram(name: "acyclic_scalar_phi_undef_trap", file: !1, line: 60)
!11 = distinct !DISubprogram(name: "acyclic_scalar_select_undef_trap", file: !1, line: 70)
"""
    rep_snd = verify_module(
        parse_llvm_ir(ir_it8_soundness, target_source="/repo/it8_snd.mojo"),
        collect_facts=True,
    )
    assert not rep_snd.ok
    assert rep_snd.proven_facts is not None
    assert rep_snd.proven_facts.functions == {}
    snd_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep_snd.obligations:
        snd_by_fn.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in snd_by_fn["hdr_phi_equate_step5b_exploit"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in snd_by_fn["hdr_phi_equate_incoming_step5b_trap"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in snd_by_fn["loop_phi_undef_struct_exploit"]] == [
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in snd_by_fn["loop_phi_partial_undef_struct_trap"]] == [
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in snd_by_fn["loop_phi_body_clobber_undef_struct_trap"]] == [
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in snd_by_fn["inner_loop_undef_struct_havoc_trap"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in snd_by_fn["acyclic_scalar_phi_undef_trap"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in snd_by_fn["acyclic_scalar_select_undef_trap"]] == [
        ("prove", "FAILED")
    ]

    # 2) Fix A2 completeness restorations:
    #    - `valid_select_full_struct`, `valid_phi_full_struct`, `positive_struct_phi_two_full_init`
    #    - `valid_loop_phi_full_struct` (100%-initialized struct carried across loop header phi)
    ir_it8_completeness = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define void @valid_select_full_struct(i1 %cond, i64 %l1, i64 %l2) !dbg !4 {
entry:
  %a0 = insertvalue { i64, i64 } undef, i64 1, 0
  %s1 = insertvalue { i64, i64 } %a0, i64 %l1, 1
  %b0 = insertvalue { i64, i64 } undef, i64 2, 0
  %s2 = insertvalue { i64, i64 } %b0, i64 %l2, 1
  %sel = select i1 %cond, { i64, i64 } %s1, { i64, i64 } %s2
  %v1 = extractvalue { i64, i64 } %sel, 1
  %v2 = extractvalue { i64, i64 } %sel, 1
  %eq = icmp eq i64 %v1, %v2
  call void @__mover_prove(i1 %eq)
  %ge16 = icmp sge i64 %v1, 16
  br i1 %ge16, label %ok, label %done
ok:
  %ge2 = icmp sge i64 %v2, 16
  call void @__mover_prove(i1 %ge2)
  br label %done
done:
  ret void
}

define void @valid_phi_full_struct(i1 %cond, i64 %l1, i64 %l2) !dbg !5 {
entry:
  br i1 %cond, label %b_l, label %b_r
b_l:
  %a0 = insertvalue { i64, i64 } undef, i64 1, 0
  %s1 = insertvalue { i64, i64 } %a0, i64 %l1, 1
  br label %join
b_r:
  %b0 = insertvalue { i64, i64 } undef, i64 2, 0
  %s2 = insertvalue { i64, i64 } %b0, i64 %l2, 1
  br label %join
join:
  %p = phi { i64, i64 } [ %s1, %b_l ], [ %s2, %b_r ]
  %v1 = extractvalue { i64, i64 } %p, 1
  %v2 = extractvalue { i64, i64 } %p, 1
  %eq = icmp eq i64 %v1, %v2
  call void @__mover_prove(i1 %eq)
  %ge16 = icmp sge i64 %v1, 16
  br i1 %ge16, label %ok, label %done
ok:
  %ge2 = icmp sge i64 %v2, 16
  call void @__mover_prove(i1 %ge2)
  br label %done
done:
  ret void
}

define void @positive_struct_phi_two_full_init(i1 %c) !dbg !6 {
entry:
  br i1 %c, label %b1, label %b2
b1:
  %a0 = insertvalue { i64, i64 } undef, i64 16, 0
  %s_a = insertvalue { i64, i64 } %a0, i64 32, 1
  br label %merge
b2:
  %b0 = insertvalue { i64, i64 } undef, i64 24, 0
  %s_b = insertvalue { i64, i64 } %b0, i64 48, 1
  br label %merge
merge:
  %ph = phi { i64, i64 } [ %s_a, %b1 ], [ %s_b, %b2 ]
  %x1 = extractvalue { i64, i64 } %ph, 0
  %x2 = extractvalue { i64, i64 } %ph, 0
  %is16 = icmp eq i64 %x1, 16
  br i1 %is16, label %chk, label %done
chk:
  %ok = icmp eq i64 %x2, 16
  call void @__mover_prove(i1 %ok)
  br label %done
done:
  ret void
}

define void @valid_loop_phi_full_struct(i64 %n) !dbg !7 {
entry:
  %ok = icmp eq i64 %n, 4
  call void @__mover_requires(i1 %ok)
  %p0 = insertvalue { i64, i64 } undef, i64 5, 0
  %p1 = insertvalue { i64, i64 } %p0, i64 10, 1
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %body ]
  %s = phi { i64, i64 } [ %p1, %entry ], [ %s_next, %body ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %a = extractvalue { i64, i64 } %s, 1
  %b = extractvalue { i64, i64 } %s, 1
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  %anext = add i64 %a, 1
  %s_next = insertvalue { i64, i64 } %s, i64 %anext, 1
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %x = extractvalue { i64, i64 } %s, 1
  %y = extractvalue { i64, i64 } %s, 1
  %eq2 = icmp eq i64 %x, %y
  call void @__mover_prove(i1 %eq2)
  ret void
}

!1 = !DIFile(filename: "it8_cmp.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "valid_select_full_struct", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "valid_phi_full_struct", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "positive_struct_phi_two_full_init", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "valid_loop_phi_full_struct", file: !1, line: 30)
"""
    rep_cmp = verify_module(
        parse_llvm_ir(ir_it8_completeness, target_source="/repo/it8_cmp.mojo"),
        collect_facts=True,
    )
    assert rep_cmp.ok, rep_cmp.format_text()
    assert len(rep_cmp.obligations) == 7
    assert all(o.status == "PROVEN" for o in rep_cmp.obligations)

    # 3) Fixes B1-B4 (obligations & fact-export soundness):
    #    - `f1_entry_coll` + `f2_entry_coll_caller` (named params + implicit `%0` entry block)
    #    - `f1_num_vs_q` + `f2_num_vs_q_caller` (numeric `3:` vs quoted `"3":`)
    #    - `phi_space_label_loop_exploit` (`[ 0, %"entry 0" ]` vs `[ 999, %"entry 0" ]`)
    ir_it8_parser_obs = """\
declare void @__mover_ensures(i1)
declare void @__mover_prove(i1)

define dso_local i64 @f1_entry_coll(i64 %x, i64 %unused, i1 %cond) !dbg !4 {
  call void @__mover_prove(i1 false), !dbg !5
  br i1 %cond, label %1, label %2
1:
  ret i64 %x
2:
  ret i64 %x
3:
  call void @__mover_ensures(i1 true), !dbg !5
  ret i64 42
}

define dso_local i64 @f2_entry_coll_caller(i64 %x, i1 %cond) !dbg !6 {
entry:
  %r = call i64 @f1_entry_coll(i64 %x, i64 0, i1 %cond), !dbg !7
  %is42 = icmp eq i64 %r, 42
  call void @__mover_prove(i1 %is42), !dbg !7
  br i1 %is42, label %fast, label %real
fast:
  ret i64 42
real:
  ret i64 %r
}

define dso_local i64 @f1_num_vs_q(i64 %0, i1 %1) !dbg !8 {
  br i1 %1, label %3, label %4
3:
  call void @__mover_prove(i1 false), !dbg !9
  ret i64 %0
4:
  call void @__mover_ensures(i1 true), !dbg !9
  ret i64 42
"3":
  call void @__mover_ensures(i1 true), !dbg !9
  ret i64 42
}

define dso_local i64 @f2_num_vs_q_caller(i64 %x, i1 %cond) !dbg !10 {
entry:
  %r = call i64 @f1_num_vs_q(i64 %x, i1 %cond), !dbg !11
  %is42 = icmp eq i64 %r, 42
  call void @__mover_prove(i1 %is42), !dbg !11
  ret i64 %r
}

define dso_local i64 @phi_space_label_loop_exploit(i64 %n) !dbg !12 {
"entry 0":
  br label %hdr
hdr:
  %i = phi i64 [ 0, %"entry 0" ], [ %inext, %latch ]
  %bad = phi i64 [ 999, %"entry 0" ], [ %inext, %latch ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %latch, label %exit
latch:
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %eq = icmp eq i64 %i, %bad
  call void @__mover_prove(i1 %eq), !dbg !13
  br i1 %eq, label %wrong_fast, label %real_ret
wrong_fast:
  ret i64 0
real_ret:
  ret i64 %bad
}

!1 = !DIFile(filename: "it8_prs.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "f1_entry_coll", file: !1, line: 1)
!5 = !DILocation(line: 3, column: 3, scope: !4)
!6 = distinct !DISubprogram(name: "f2_entry_coll_caller", file: !1, line: 10)
!7 = !DILocation(line: 12, column: 3, scope: !6)
!8 = distinct !DISubprogram(name: "f1_num_vs_q", file: !1, line: 20)
!9 = !DILocation(line: 22, column: 3, scope: !8)
!10 = distinct !DISubprogram(name: "f2_num_vs_q_caller", file: !1, line: 30)
!11 = !DILocation(line: 32, column: 3, scope: !10)
!12 = distinct !DISubprogram(name: "phi_space_label_loop_exploit", file: !1, line: 40)
!13 = !DILocation(line: 45, column: 3, scope: !12)
"""
    mod_prs = parse_llvm_ir(ir_it8_parser_obs, target_source="/repo/it8_prs.mojo")
    assert [b.label for b in mod_prs.functions["f1_entry_coll"].blocks] == ["0", "1", "2", "3"]
    assert [b.label for b in mod_prs.functions["f1_num_vs_q"].blocks] == ["2", "3", "4", '"3"']
    rep_prs = verify_module(mod_prs, collect_facts=True)
    assert not rep_prs.ok
    assert rep_prs.proven_facts is not None
    assert rep_prs.proven_facts.functions == {}
    prs_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep_prs.obligations:
        prs_by_fn.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in prs_by_fn["f1_entry_coll"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in prs_by_fn["f2_entry_coll_caller"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in prs_by_fn["f1_num_vs_q"]] == [
        ("prove", "FAILED"),
        ("ensures", "PROVEN"),
    ]
    assert [(o.kind, o.status) for o in prs_by_fn["f2_num_vs_q_caller"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in prs_by_fn["phi_space_label_loop_exploit"]] == [
        ("prove", "FAILED")
    ]

    # No-failure fact-export soundness checks for Fixes B1, B2, B3, and B4:
    # - `f1_entry_coll_facts` & `f1_num_vs_q_facts` -> `return_range is None`
    # - `phi_space_label_facts` -> `branch_folds == {}`
    # - `phi_cexpr_global_exploit`, `cast_vec_global_exploit`, `tab_store_global_exploit`
    #   -> `param_noalias == frozenset()`!
    ir_it8_parser_facts = """\
@g_buf = dso_local global [4 x float] zeroinitializer, align 16
declare void @__mover_ensures(i1)
declare void @__mover_requires_disjoint(ptr, ptr)

define dso_local i64 @f1_entry_coll_facts(i64 %x, i64 %unused, i1 %cond) !dbg !4 {
  call void @__mover_ensures(i1 true)
  br i1 %cond, label %1, label %2
1:
  ret i64 %x
2:
  ret i64 %x
3:
  ret i64 42
}

define dso_local i64 @f1_num_vs_q_facts(i64 %0, i1 %1) !dbg !5 {
  call void @__mover_ensures(i1 true)
  br i1 %1, label %3, label %4
3:
  ret i64 %0
4:
  ret i64 42
"3":
  ret i64 42
}

define dso_local i64 @phi_space_label_facts(i64 %n) !dbg !6 {
"entry 0":
  call void @__mover_ensures(i1 true)
  br label %hdr
hdr:
  %i = phi i64 [ 0, %"entry 0" ], [ %inext, %latch ]
  %bad = phi i64 [ 999, %"entry 0" ], [ %inext, %latch ]
  %cmp = icmp slt i64 %i, %n
  br i1 %cmp, label %latch, label %exit
latch:
  %inext = add i64 %i, 1
  br label %hdr
exit:
  %eq = icmp eq i64 %i, %bad
  br i1 %eq, label %wrong_fast, label %real_ret
wrong_fast:
  ret i64 0
real_ret:
  ret i64 %bad
}

define dso_local float @phi_cexpr_global_exploit(ptr %a, ptr %b) !dbg !7 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  br label %use
use:
  %alias = phi ptr [ getelementptr inbounds ([4 x float], ptr @g_buf, i64 0, i64 0), %entry ]
  store float 1.100000e+01, ptr %a, align 4
  store float 7.700000e+01, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}

define dso_local float @cast_vec_global_exploit(ptr %a, ptr %b) !dbg !8 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %vec = addrspacecast <2 x ptr addrspace(1)> <ptr addrspace(1) \
addrspacecast (ptr null to ptr addrspace(1)), ptr addrspace(1) \
addrspacecast (ptr @g_buf to ptr addrspace(1))> to <2 x ptr>
  %alias = extractelement <2 x ptr> %vec, i64 1
  store float 1.100000e+01, ptr %a, align 4
  store float 7.700000e+01, ptr %alias, align 4
  %v = load float, ptr %a, align 4
  ret float %v
}

define dso_local float @tab_store_global_exploit(ptr %a, ptr %b) !dbg !9 {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  store\tfloat 1.100000e+01, ptr %a, align 4
  store\tfloat 7.700000e+01, ptr @g_buf, align 4
  %v = load\tfloat, ptr %a, align 4
  ret float %v
}

!1 = !DIFile(filename: "it8_pf.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "f1_entry_coll_facts", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "f1_num_vs_q_facts", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "phi_space_label_facts", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "phi_cexpr_global_exploit", file: !1, line: 30)
!8 = distinct !DISubprogram(name: "cast_vec_global_exploit", file: !1, line: 40)
!9 = distinct !DISubprogram(name: "tab_store_global_exploit", file: !1, line: 50)
"""
    rep_pf = verify_module(
        parse_llvm_ir(ir_it8_parser_facts, target_source="/repo/it8_pf.mojo"),
        collect_facts=True,
    )
    assert rep_pf.ok, rep_pf.format_text()
    assert rep_pf.proven_facts is not None
    pf_fns = rep_pf.proven_facts.functions
    assert pf_fns["f1_entry_coll_facts"].return_range is None
    assert pf_fns["f1_num_vs_q_facts"].return_range is None
    assert pf_fns["phi_space_label_facts"].branch_folds == {}
    assert pf_fns["phi_cexpr_global_exploit"].param_noalias == frozenset()
    assert pf_fns["cast_vec_global_exploit"].param_noalias == frozenset()
    assert pf_fns["tab_store_global_exploit"].param_noalias == frozenset()

    # 4) Additional edge-case soundness & completeness checks:
    #    - `binop_undef_trap`, `mul_zero_poison_trap`, `icmp_undef_trap`, `intrinsic_undef_trap`
    #    - `packed_struct_partial_undef_select_trap` & `array_partial_undef_select_trap`
    #    - `valid_packed_struct_select`, `valid_cond_undef_binop`
    #    - `unnamed_inst_global_exploit`, `unnamed_load_ptr_exploit` (`NextValID` + indented `}`)
    ir_it8_extra_soundness = """\
declare void @__mover_prove(i1)
declare i64 @llvm.smax.i64(i64, i64)

define void @binop_undef_trap() !dbg !4 {
entry:
  %u = extractvalue { i64, i64 } undef, 1
  %y = add i64 %u, 0
  %o1 = insertvalue { i64, i64 } undef, i64 %y, 0
  %o2 = insertvalue { i64, i64 } undef, i64 %y, 0
  %a1 = extractvalue { i64, i64 } %o1, 0
  %a2 = extractvalue { i64, i64 } %o2, 0
  %eq = icmp eq i64 %a1, %a2
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @mul_zero_poison_trap() !dbg !5 {
entry:
  %u = extractvalue { i64, i64 } poison, 1
  %y = mul i64 %u, 0
  %eq = icmp eq i64 %y, 0
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @icmp_undef_trap() !dbg !6 {
entry:
  %u = extractvalue { i64, i64 } poison, 1
  %cmp = icmp slt i64 %u, 10
  %o1 = insertvalue { i1, i64 } undef, i1 %cmp, 0
  %o2 = insertvalue { i1, i64 } undef, i1 %cmp, 0
  %c1 = extractvalue { i1, i64 } %o1, 0
  %c2 = extractvalue { i1, i64 } %o2, 0
  %eq = icmp eq i1 %c1, %c2
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @intrinsic_undef_trap() !dbg !7 {
entry:
  %u = extractvalue { i64, i64 } poison, 1
  %m = call i64 @llvm.smax.i64(i64 %u, i64 0)
  %o1 = insertvalue { i64, i64 } undef, i64 %m, 0
  %o2 = insertvalue { i64, i64 } undef, i64 %m, 0
  %a1 = extractvalue { i64, i64 } %o1, 0
  %a2 = extractvalue { i64, i64 } %o2, 0
  %eq = icmp eq i64 %a1, %a2
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @packed_struct_partial_undef_select_trap(i1 %c) !dbg !8 {
entry:
  %p0 = insertvalue <{ i64, i64 }> undef, i64 5, 0
  %sel = select i1 %c, <{ i64, i64 }> %p0, <{ i64, i64 }> %p0
  %a = extractvalue <{ i64, i64 }> %sel, 1
  %b = extractvalue <{ i64, i64 }> %sel, 1
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  ret void
}

define void @array_partial_undef_select_trap(i1 %c) !dbg !9 {
entry:
  %p0 = insertvalue [2 x i64] undef, i64 5, 0
  %sel = select i1 %c, [2 x i64] %p0, [2 x i64] %p0
  %a = extractvalue [2 x i64] %sel, 1
  %b = extractvalue [2 x i64] %sel, 1
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  ret void
}

!1 = !DIFile(filename: "it8_ex_s.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "binop_undef_trap", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "mul_zero_poison_trap", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "icmp_undef_trap", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "intrinsic_undef_trap", file: !1, line: 30)
!8 = distinct !DISubprogram(name: "packed_struct_partial_undef_select_trap", file: !1, line: 40)
!9 = distinct !DISubprogram(name: "array_partial_undef_select_trap", file: !1, line: 50)
"""
    rep_ex_s = verify_module(
        parse_llvm_ir(ir_it8_extra_soundness, target_source="/repo/it8_ex_s.mojo"),
        collect_facts=True,
    )
    assert not rep_ex_s.ok
    assert len(rep_ex_s.obligations) == 6
    assert all(o.status == "FAILED" for o in rep_ex_s.obligations)

    ir_it8_extra_pos_facts = """\
@g_buf = dso_local global [4 x float] zeroinitializer, align 16
declare void @__mover_prove(i1)
declare void @__mover_requires_disjoint(ptr, ptr)

define void @valid_packed_struct_select(i1 %cond, i64 %x, i64 %y) !dbg !4 {
entry:
  %a0 = insertvalue <{ i32, i64 }> undef, i32 7, 0
  %s1 = insertvalue <{ i32, i64 }> %a0, i64 %x, 1
  %b0 = insertvalue <{ i32, i64 }> undef, i32 7, 0
  %s2 = insertvalue <{ i32, i64 }> %b0, i64 %y, 1
  %sel = select i1 %cond, <{ i32, i64 }> %s1, <{ i32, i64 }> %s2
  %f0 = extractvalue <{ i32, i64 }> %sel, 0
  %ok0 = icmp eq i32 %f0, 7
  call void @__mover_prove(i1 %ok0)
  ret void
  }

define void @valid_cond_undef_binop(i1 %c, i64 %x) !dbg !5 {
entry:
  %u = select i1 %c, i64 %x, i64 undef
  %y = add i64 %u, 1
  br i1 %c, label %guarded, label %done
guarded:
  %xp1 = add i64 %x, 1
  %eq = icmp eq i64 %y, %xp1
  call void @__mover_prove(i1 %eq)
  br label %done
done:
  ret void
}

define dso_local float @unnamed_inst_global_exploit(ptr %a, ptr %b) !dbg !6 {
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  getelementptr inbounds [4 x float], ptr @g_buf, i64 0, i64 0
  store float 1.100000e+01, ptr %a, align 4
  store float 7.700000e+01, ptr %1, align 4
  load float, ptr %a, align 4
  ret float %2
}

define dso_local float @unnamed_load_ptr_exploit(ptr %a, ptr %pp) !dbg !7 {
  call void @__mover_requires_disjoint(ptr %a, ptr %pp)
  load ptr, ptr %pp, align 8
  store float 1.100000e+01, ptr %a, align 4
  store float 7.700000e+01, ptr %1, align 4
  load float, ptr %a, align 4
  ret float %2
}

!1 = !DIFile(filename: "it8_ex_p.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "valid_packed_struct_select", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "valid_cond_undef_binop", file: !1, line: 10)
!6 = distinct !DISubprogram(name: "unnamed_inst_global_exploit", file: !1, line: 20)
!7 = distinct !DISubprogram(name: "unnamed_load_ptr_exploit", file: !1, line: 30)
"""
    rep_ex_p = verify_module(
        parse_llvm_ir(ir_it8_extra_pos_facts, target_source="/repo/it8_ex_p.mojo"),
        collect_facts=True,
    )
    assert rep_ex_p.ok, rep_ex_p.format_text()
    assert rep_ex_p.proven_facts is not None
    ex_p_fns = rep_ex_p.proven_facts.functions
    assert ex_p_fns["unnamed_inst_global_exploit"].param_noalias == frozenset()
    assert ex_p_fns["unnamed_load_ptr_exploit"].param_noalias == frozenset()


def test_it8_live_mojo_remediations(tmp_path: Path) -> None:
    """Single batched multi-function Mojo 1.3.0 regression test covering Fixes A1 and A2."""
    it8_mojo = tmp_path / "it8_live_batch.mojo"
    it8_mojo.write_text(
        """\
from std.memory import Pointer
from mover import ensures, invariant, prove, requires


@fieldwise_init
struct MyTile[dt: DType, orig: MutOrigin](TrivialRegisterPassable):
    var ptr: Pointer[Scalar[Self.dt], Self.orig]
    var len: Int


@fieldwise_init
struct Pair64(TrivialRegisterPassable):
    var a: Int64
    var b: Int64


@fieldwise_init
struct Outer64(TrivialRegisterPassable):
    var p: Pair64
    var tag: Int64


@no_inline
def write_zero(scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    scratch[] = 0
    var z: Int = 0
    ensures(z == 0)
    return z


@always_inline
def do_stop() raises StopIteration:
    raise StopIteration()


@no_inline
def live_stopiter_zero_axiom_exploit(
    n: Int, scratch: Pointer[Int, MutAnyOrigin]
) -> Int:
    requires(n == 10)
    var i: Int = 0
    var re: Int = 0
    while True:
        var g_zero: Int = write_zero(scratch)
        var stop: Bool = True
        if i < n:
            if re == 0:
                g_zero = write_zero(scratch)
                stop = False
        try:
            if stop:
                do_stop()
            var zero_body: Int = 0
            if i == 3:
                _ = write_zero(scratch)
                zero_body = i - 3
            invariant(g_zero == zero_body)
            if i == 5:
                re = 1
            i += 1
        except:
            break
    prove(re == 0)
    if re != 0:
        prove(False)
        ensures(False)
        return -777
    ensures(re == 0)
    return 0


@no_inline
def live_valid_strided_for_loop(n: Int, scratch: Pointer[Int, MutAnyOrigin]) -> Int:
    requires(n >= 0 and n <= 64 and n % 4 == 0)
    var acc: Int = 0
    for k in range(0, n, 4):
        invariant(k >= 0 and k <= n)
        prove(k % 4 == 0 and k + 4 <= n)
        scratch[] = k
        acc += 1
    prove(acc >= 0 or acc < 0)
    return acc


@no_inline
def get_pair_b(p: Pair64, scratch: Pointer[Int64, MutAnyOrigin]) -> Int64:
    var b = p.b
    scratch[] = b
    ensures(b == p.b)
    return b


@no_inline
def get_outer_b(o: Outer64, scratch: Pointer[Int64, MutAnyOrigin]) -> Int64:
    var b = o.p.b
    scratch[] = b
    ensures(b == o.p.b)
    return b


@no_inline
def live_loop_phi_undef_exploit(n: Int, scratch: Pointer[Int64, MutAnyOrigin]) -> Int64:
    requires(n == 4)
    var u = __mlir_op.`llvm.mlir.undef`[
        _type = __mlir_type.`!llvm.struct<(i64, i64)>`
    ]()
    var s = __mlir_op.`builtin.unrealized_conversion_cast`[_type = Pair64](u)
    var i: Int = 0
    var acc: Int64 = 0
    while i < n:
        var b1 = get_pair_b(s, scratch)
        var b2 = get_pair_b(s, scratch)
        prove(b1 == b2)
        acc += b1 - b2
        if i == 99:
            s = Pair64(1, 2)
        i += 1
    var x1 = get_pair_b(s, scratch)
    var x2 = get_pair_b(s, scratch)
    prove(x1 == x2)
    return acc + x1 + x2


@no_inline
def live_loop_phi_partial_undef_exploit(
    n: Int, x: Int64, scratch: Pointer[Int64, MutAnyOrigin]
) -> Int64:
    requires(n >= 1 and n <= 4)
    var u = __mlir_op.`llvm.mlir.undef`[
        _type = __mlir_type.`!llvm.struct<(i64, i64)>`
    ]()
    var x_i64 = __mlir_op.`builtin.unrealized_conversion_cast`[_type = __mlir_type.i64](x)
    var p_llvm = __mlir_op.`llvm.insertvalue`[
        position = __mlir_attr.`array<i64: 0>`,
        _type = __mlir_type.`!llvm.struct<(i64, i64)>`,
    ](u, x_i64)
    var p = __mlir_op.`builtin.unrealized_conversion_cast`[_type = Pair64](p_llvm)
    var i: Int = 0
    while i < n:
        var b1 = get_outer_b(Outer64(p, 10), scratch)
        var b2 = get_outer_b(Outer64(p, 20), scratch)
        prove(b1 == b2)
        p = __mlir_op.`builtin.unrealized_conversion_cast`[_type = Pair64](p_llvm)
        i += 1
    var eb1 = get_outer_b(Outer64(p, 10), scratch)
    var eb2 = get_outer_b(Outer64(p, 20), scratch)
    prove(eb1 == eb2)
    return eb1 + eb2


@no_inline
def consume_tile(t: MyTile[DType.float32, MutAnyOrigin]):
    requires(t.len >= 16)


@no_inline
def test_ternary_constructed(
    p1: Pointer[Float32, MutAnyOrigin],
    l1: Int,
    p2: Pointer[Float32, MutAnyOrigin],
    l2: Int,
    cond: Bool,
):
    var tile = (
        MyTile[DType.float32, MutAnyOrigin](p1, l1)
        if cond
        else MyTile[DType.float32, MutAnyOrigin](p2, l2)
    )
    if tile.len >= 16:
        prove(tile.len >= 16)
        consume_tile(tile)


def main():
    var sci = List[Int](length=4, fill=0)
    var sc64 = List[Int64](length=4, fill=0)
    var f1 = List[Float32](length=32, fill=0.0)
    var f2 = List[Float32](length=32, fill=0.0)
    _ = live_stopiter_zero_axiom_exploit(10, sci.unsafe_ptr())
    _ = live_valid_strided_for_loop(16, sci.unsafe_ptr())
    _ = live_loop_phi_undef_exploit(4, sc64.unsafe_ptr())
    _ = live_loop_phi_partial_undef_exploit(2, 5, sc64.unsafe_ptr())
    test_ternary_constructed(f1.unsafe_ptr(), 32, f2.unsafe_ptr(), 16, True)
""",
        encoding="utf-8",
    )
    rep = verify_file(it8_mojo, cache_dir=tmp_path / "cache_it8", collect_facts=True)
    assert not rep.ok
    assert rep.proven_facts is not None
    assert rep.proven_facts.functions == {}

    obs_by_fn: dict[str, list[ObligationResult]] = {}
    for ob in rep.obligations:
        obs_by_fn.setdefault(ob.function, []).append(ob)

    # Fix A1: StopIteration multi-block header + Step 5b exploit -> post-loop obligations FAIL!
    assert [(o.kind, o.status) for o in obs_by_fn["live_stopiter_zero_axiom_exploit"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "FAILED"),
        ("prove", "FAILED"),
        ("ensures", "FAILED"),
        ("ensures", "PROVEN"),
    ]
    # Valid `_StridedRangeIterator` `for` loop invariants & body/post-loop proofs -> PROVEN!
    assert [(o.kind, o.status) for o in obs_by_fn["live_valid_strided_for_loop"]] == [
        ("invariant_entry", "PROVEN"),
        ("invariant_step", "PROVEN"),
        ("prove", "PROVEN"),
        ("prove", "PROVEN"),
    ]

    # Fix A2 soundness: loop struct `undef` & KGEN-scalarized partial-`undef` -> FAIL!
    assert [(o.kind, o.status) for o in obs_by_fn["live_loop_phi_undef_exploit"]] == [
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]
    assert [(o.kind, o.status) for o in obs_by_fn["live_loop_phi_partial_undef_exploit"]] == [
        ("prove", "FAILED"),
        ("prove", "FAILED"),
    ]

    # Fix A2 completeness: constructed `MyTile` ternary (`SelectInst`) -> 100% PROVEN!
    assert [(o.kind, o.status) for o in obs_by_fn["test_ternary_constructed"]] == [
        ("prove", "PROVEN"),
        ("call_requires", "PROVEN"),
    ]


def test_it9_unit_ir_remediations() -> None:
    """Comprehensive LLVM 20 IR regression suite for Iteration 9 Fixes C1, C2, C3, C4, and C5."""
    # ------------------------------------------------------------------
    # 1) Fix C1: Interprocedural `CallInst` `undef`/`poison` argument & return
    #    propagation + `UnknownInst`/`CallInst` struct `constructed_aggs`
    # ------------------------------------------------------------------
    ir_c1_neg = """\
declare void @__mover_requires(i1)
declare void @__mover_ensures(i1)
declare void @__mover_prove(i1)

define dso_local i64 @mul_helper(i64 %x, i64 %y) {
entry:
  call void @__mover_ensures(i1 true)
  %m = mul i64 %x, %y
  ret i64 %m
}

define dso_local i64 @caller_poison_arg() {
entry:
  %p = extractvalue { i64, i64 } poison, 0
  %r = call i64 @mul_helper(i64 %p, i64 0)
  %eq = icmp eq i64 %r, 0
  call void @__mover_prove(i1 %eq)
  br i1 %eq, label %fast, label %slow
fast:
  ret i64 111
slow:
  ret i64 222
}

define dso_local i64 @ret_poison_add(i64 %x) {
entry:
  call void @__mover_ensures(i1 true)
  %p = extractvalue { i64, i64 } poison, 0
  %y = add i64 %p, %x
  ret i64 %y
}

define dso_local i64 @caller_poison_ret() {
entry:
  %r = call i64 @ret_poison_add(i64 0)
  %m = add i64 %r, 0
  %z = mul i64 %m, 0
  %eq = icmp eq i64 %z, 0
  call void @__mover_prove(i1 %eq)
  ret i64 111
}

define dso_local i64 @load_partial_struct() {
entry:
  %slot = alloca { i64, i64 }, align 8
  store i64 5, ptr %slot, align 8
  %s = load { i64, i64 }, ptr %slot, align 8
  %a = extractvalue { i64, i64 } %s, 1
  %b = extractvalue { i64, i64 } %s, 1
  %eq = icmp eq i64 %a, %b
  call void @__mover_prove(i1 %eq)
  br i1 %eq, label %fast, label %slow
fast:
  ret i64 111
slow:
  ret i64 222
}

define dso_local void @load_uninit_struct_trap() {
entry:
  call void @__mover_requires(i1 true)
  %slot = alloca { i64, i64 }, align 8
  %s = load { i64, i64 }, ptr %slot, align 8
  %a1 = extractvalue { i64, i64 } %s, 0
  %a2 = extractvalue { i64, i64 } %s, 0
  %eq = icmp eq i64 %a1, %a2
  call void @__mover_prove(i1 %eq)
  ret void
}

define dso_local { i64, i64 } @make_partial_pair(i64 %x) {
entry:
  %s0 = insertvalue { i64, i64 } undef, i64 %x, 0
  ret { i64, i64 } %s0
}

define dso_local i64 @caller_partial_struct_helper() {
entry:
  %s = call { i64, i64 } @make_partial_pair(i64 42)
  %f0 = extractvalue { i64, i64 } %s, 0
  %ok0 = icmp eq i64 %f0, 42
  call void @__mover_prove(i1 %ok0)
  %f1a = extractvalue { i64, i64 } %s, 1
  %f1b = extractvalue { i64, i64 } %s, 1
  %eq1 = icmp eq i64 %f1a, %f1b
  call void @__mover_prove(i1 %eq1)
  ret i64 %f0
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_c1_neg)
    rep_c1_neg = verify_module(parse_llvm_ir(ir_c1_neg), collect_facts=True)
    assert not rep_c1_neg.ok
    assert rep_c1_neg.proven_facts is not None
    assert rep_c1_neg.proven_facts.functions == {}
    c1_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_c1_neg.obligations:
        c1_obs.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in c1_obs["caller_poison_arg"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in c1_obs["caller_poison_ret"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in c1_obs["load_partial_struct"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in c1_obs["load_uninit_struct_trap"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in c1_obs["caller_partial_struct_helper"]] == [
        ("prove", "PROVEN"),
        ("prove", "FAILED"),
    ]

    # Fix C1 fact-suppression & positive completeness controls (valid module, `rep.ok is True`)
    ir_c1_pos_and_facts = """\
declare void @__mover_requires(i1)
declare void @__mover_ensures(i1)
declare void @__mover_prove(i1)
declare void @__mover_requires_aligned(ptr, i64)
declare void @__mover_prove_aligned(ptr, i64)
declare i64 @opaque_ext_i64(i64)

define dso_local i64 @load_partial_struct_bf_only() {
entry:
  call void @__mover_ensures(i1 true)
  %slot = alloca { i64, i64 }, align 8
  store i64 5, ptr %slot, align 8
  %s = load { i64, i64 }, ptr %slot, align 8
  %a = extractvalue { i64, i64 } %s, 1
  %b = extractvalue { i64, i64 } %s, 1
  %eq = icmp eq i64 %a, %b
  br i1 %eq, label %fast, label %slow
fast:
  ret i64 111
slow:
  ret i64 222
}

define dso_local i64 @ret_poison_no_range(i64 %x) {
entry:
  call void @__mover_ensures(i1 true)
  %p = extractvalue { i64, i64 } poison, 0
  %y = add i64 %p, %x
  ret i64 %y
}

define dso_local i64 @noinline_scalar_helper(i64 %x) #0 {
entry:
  %req_lo = icmp sge i64 %x, 16
  %req_hi = icmp sle i64 %x, 1024
  %req = and i1 %req_lo, %req_hi
  call void @__mover_requires(i1 %req)
  %res = add i64 %x, 4
  %ens = icmp sge i64 %res, 20
  call void @__mover_ensures(i1 %ens)
  ret i64 %res
}

define dso_local i64 @caller_scalar_completeness(i64 %n) {
entry:
  %r_ext = call i64 @opaque_ext_i64(i64 %n)
  %ext_pos = icmp sgt i64 %r_ext, 0
  call void @__mover_requires(i1 %ext_pos)
  call void @__mover_prove(i1 %ext_pos)
  %h = call i64 @noinline_scalar_helper(i64 16)
  %h_ok = icmp sge i64 %h, 20
  call void @__mover_prove(i1 %h_ok)
  ret i64 %h
}

define dso_local { ptr, i64 } @make_full_tile(ptr %p, i64 %len) {
entry:
  %s0 = insertvalue { ptr, i64 } undef, ptr %p, 0
  %s1 = insertvalue { ptr, i64 } %s0, i64 %len, 1
  ret { ptr, i64 } %s1
}

define dso_local i64 @caller_full_struct_completeness(ptr %buf) {
entry:
  call void @__mover_requires_aligned(ptr %buf, i64 16)
  %tile = call { ptr, i64 } @make_full_tile(ptr %buf, i64 32)
  %tp = extractvalue { ptr, i64 } %tile, 0
  %tn = extractvalue { ptr, i64 } %tile, 1
  call void @__mover_prove_aligned(ptr %tp, i64 16)
  %len_ok = icmp eq i64 %tn, 32
  call void @__mover_prove(i1 %len_ok)
  ret i64 %tn
}

attributes #0 = { noinline }
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_c1_pos_and_facts)
    rep_c1_pos = verify_module(parse_llvm_ir(ir_c1_pos_and_facts), collect_facts=True)
    assert rep_c1_pos.ok, rep_c1_pos.format_text()
    assert rep_c1_pos.proven_facts is not None
    c1_facts = rep_c1_pos.proven_facts.functions
    assert c1_facts["load_partial_struct_bf_only"].branch_folds == {}
    assert c1_facts["ret_poison_no_range"].return_range is None
    assert c1_facts["noinline_scalar_helper"].return_range == (64, 1, INT64_MIN)

    # ------------------------------------------------------------------
    # 2) Fix C2: LLVM 20 `NextValID` synchronization on `call` prefixes,
    #    implicit unnamed basic blocks, and unnamed value-producing terminators
    # ------------------------------------------------------------------
    ir_c2_neg = """\
declare x86_64_sysvcc void @noop_sysv()
declare void @noop_as()
declare i32 @__gxx_personality_v0(...)
declare i64 @dummy_i64()
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define i64 @test_cc_void_shift(i64 %x) {
entry:
  call void @__mover_requires(i1 true)
  call x86_64_sysvcc void @noop_sysv()
  add i64 %x, 0
  add i64 %x, 999
  %bad = icmp eq i64 %1, %x
  call void @__mover_prove(i1 %bad)
  br i1 %bad, label %then, label %else
then:
  ret i64 111
else:
  ret i64 222
}

define i64 @test_addrspace_void_shift(i64 %x) {
entry:
  call void @__mover_requires(i1 true)
  call addrspace(0) void @noop_as()
  add i64 %x, 0
  add i64 %x, 999
  %bad = icmp eq i64 %1, %x
  call void @__mover_prove(i1 %bad)
  ret i64 %1
}

define i64 @test_implicit_bb_shift(i64 %x) {
entry:
  call void @__mover_requires(i1 true)
  br label %after

  br label %after

after:
  add i64 %x, 999
  add i64 %x, 0
  %bad = icmp eq i64 %1, %x
  call void @__mover_prove(i1 %bad)
  ret i64 %1
}

define i64 @test_dead_invoke_shift(i64 %x) personality ptr @__gxx_personality_v0 {
entry:
  call void @__mover_requires(i1 true)
  br label %live
dead:
  invoke i64 @dummy_i64() to label %dead2 unwind label %lpad
dead2:
  br label %live
lpad:
  landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } zeroinitializer
live:
  add i64 %x, 999
  add i64 %x, 0
  %bad = icmp eq i64 %2, %x
  call void @__mover_prove(i1 %bad)
  ret i64 %2
}

define i64 @test_reachable_implicit_bb_pos(i64 %x) {
entry:
  br label %0

  add i64 %x, 10
  %ok = icmp eq i64 %1, %1
  call void @__mover_prove(i1 %ok)
  ret i64 %1
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_c2_neg)
    rep_c2 = verify_module(parse_llvm_ir(ir_c2_neg), collect_facts=True)
    assert not rep_c2.ok
    c2_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_c2.obligations:
        c2_obs.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in c2_obs["test_cc_void_shift"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in c2_obs["test_addrspace_void_shift"]] == [
        ("prove", "FAILED")
    ]
    assert [(o.kind, o.status) for o in c2_obs["test_implicit_bb_shift"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in c2_obs["test_dead_invoke_shift"]] == [("prove", "FAILED")]
    assert [(o.kind, o.status) for o in c2_obs["test_reachable_implicit_bb_pos"]] == [
        ("prove", "PROVEN")
    ]

    # ------------------------------------------------------------------
    # 3) Fix C3: Hex-escaped `@"\68elper"` callee, canonical `%"slot"` / `%"\73lot"`
    #    vs `%"0"` / `%0` local SSA names, and `@__mover_global` non-exemption
    # ------------------------------------------------------------------
    ir_c3_req_and_zero = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define i64 @helper(i64 %a) {
entry:
  %ok = icmp sgt i64 %a, 0
  call void @__mover_requires(i1 %ok)
  ret i64 %a
}

define i64 @caller_violates_requires() {
entry:
  %r = call i64 @"\\68elper"(i64 -5)
  ret i64 %r
}

define i64 @quoted_zero_vs_unnamed_zero(i64 %"0", i64) {
entry:
  %same_quoted = icmp eq i64 %"\\30", %"0"
  call void @__mover_prove(i1 %same_quoted)
  %collide = icmp eq i64 %"0", %0
  call void @__mover_prove(i1 %collide)
  ret i64 %0
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_c3_req_and_zero)
    rep_c3_neg = verify_module(parse_llvm_ir(ir_c3_req_and_zero), collect_facts=True)
    assert not rep_c3_neg.ok
    c3_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_c3_neg.obligations:
        c3_obs.setdefault(ob.function, []).append(ob)
    assert [(o.kind, o.status) for o in c3_obs["caller_violates_requires"]] == [
        ("call_requires", "FAILED")
    ]
    assert [(o.kind, o.status) for o in c3_obs["quoted_zero_vs_unnamed_zero"]] == [
        ("prove", "PROVEN"),
        ("prove", "FAILED"),
    ]

    # ------------------------------------------------------------------
    # 4) Fixes C3, C4, & C5 Fact Soundness & Positive Controls:
    #    - `smuggle_quoted_ssa_pun` & `smuggle_hex_ssa_pun` -> `param_noalias == frozenset()`
    #    - `smuggle_mover_prefixed_global` (`@__mover_global`) -> `param_noalias == frozenset()`
    #    - `smuggle_identified_struct_load` (`%Box = type { ptr }`) -> `param_noalias == ()`
    #    - `smuggle_identified_struct_param` (`%Box` param) -> `param_noalias == ()`
    #    - `pure_ints_identified_struct_load` (`%PureInts`) -> `param_noalias == {0, 1, 2}`
    #    - `tab_store_helper` (`store\t`) -> `is_pure_value_fn is False` & blocks `param_noalias`
    # ------------------------------------------------------------------
    ir_c3_c4_c5_facts = """\
%Box = type { ptr }
%PureInts = type { i64, i64 }

@__mover_global = global float 0.000000e+00, align 4

declare void @__mover_requires(i1)
declare void @__mover_requires_disjoint(ptr, ptr)

define float @smuggle_quoted_ssa_pun(ptr %a, ptr %b, i64 %raw_b_addr) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca ptr, align 8
  store i64 %raw_b_addr, ptr %"slot", align 8
  %alias_b = load ptr, ptr %slot, align 8
  store float 1.100000e+01, ptr %b, align 4
  store float 7.700000e+01, ptr %alias_b, align 4
  %res = load float, ptr %b, align 4
  ret float %res
}

define float @smuggle_hex_ssa_pun(ptr %a, ptr %b, i64 %raw_b_addr) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca ptr, align 8
  store i64 %raw_b_addr, ptr %"\\73lot", align 8
  %alias_b = load ptr, ptr %slot, align 8
  store float 1.100000e+01, ptr %b, align 4
  store float 7.700000e+01, ptr %alias_b, align 4
  %res = load float, ptr %b, align 4
  ret float %res
}

define float @smuggle_mover_prefixed_global(ptr %a, ptr %b) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  store float 1.100000e+01, ptr %a, align 4
  store float 7.700000e+01, ptr @__mover_global, align 4
  %res = load float, ptr %a, align 4
  ret float %res
}

define float @smuggle_identified_struct_load(ptr %a, ptr %b, ptr %box_of_b) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %box_of_b)
  call void @__mover_requires_disjoint(ptr %b, ptr %box_of_b)
  %box = load %Box, ptr %box_of_b, align 8
  %alias_b = extractvalue %Box %box, 0
  store float 1.100000e+01, ptr %b, align 4
  store float 7.700000e+01, ptr %alias_b, align 4
  %res = load float, ptr %b, align 4
  ret float %res
}

define float @smuggle_identified_struct_param(ptr %a, ptr %b, %Box %box) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %alias_b = extractvalue %Box %box, 0
  store float 1.100000e+01, ptr %b, align 4
  store float 7.700000e+01, ptr %alias_b, align 4
  %res = load float, ptr %b, align 4
  ret float %res
}

define i64 @pure_ints_identified_struct_load(ptr %a, ptr %b, ptr %ints_p) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %ints_p)
  call void @__mover_requires_disjoint(ptr %b, ptr %ints_p)
  %pair = load %PureInts, ptr %ints_p, align 8
  %v0 = extractvalue %PureInts %pair, 0
  store i64 %v0, ptr %a, align 8
  %r = load i64, ptr %b, align 8
  ret i64 %r
}

define i64 @tab_store_helper(ptr %p, i64 %x) {
entry:
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  store\ti64 %x, ptr %p, align 8
  ret i64 %x
}

define i64 @caller_of_tab_store_helper(ptr %a, ptr %b) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %w = call i64 @tab_store_helper(ptr %b, i64 7)
  store i64 %w, ptr %a, align 8
  ret i64 %w
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_c3_c4_c5_facts)
    rep_facts = verify_module(parse_llvm_ir(ir_c3_c4_c5_facts), collect_facts=True)
    assert rep_facts.ok, rep_facts.format_text()
    assert rep_facts.proven_facts is not None
    fmap = rep_facts.proven_facts.functions
    assert fmap["smuggle_quoted_ssa_pun"].param_noalias == frozenset()
    assert fmap["smuggle_hex_ssa_pun"].param_noalias == frozenset()
    assert fmap["smuggle_mover_prefixed_global"].param_noalias == frozenset()
    assert fmap["smuggle_identified_struct_load"].param_noalias == frozenset()
    assert fmap["smuggle_identified_struct_param"].param_noalias == frozenset()
    assert fmap["pure_ints_identified_struct_load"].param_noalias == frozenset({0, 1, 2})
    assert fmap["tab_store_helper"].is_pure_value_fn is False
    assert fmap["caller_of_tab_store_helper"].param_noalias == frozenset()


# ---------------------------------------------------------------------------
# 14. Iteration 10 Surgical Remediation Regression Suite (Fixes D1-D5)
# ---------------------------------------------------------------------------


def test_it10_remediations_arrays_multihop_shifts_and_parser_hardening(tmp_path: Path) -> None:
    """End-to-end & unit regression suite for Iteration 10 Fixes D1, D2, D3, D4, and D5."""
    # ------------------------------------------------------------------
    # 1) Fix D1: Fixed-size `[N x T]` array aggregate `undef`/`poison` tracking
    #    across `insertvalue`/`extractvalue`/`select`/`phi`/calls/loops + non-user callee
    # ------------------------------------------------------------------
    ir_d1_neg = """\
declare void @__mover_prove(i1)

define dso_local [2 x i64] @make_partial_arr() {
entry:
  %a0 = insertvalue [2 x i64] poison, i64 5, 0
  ret [2 x i64] %a0
}

define dso_local i64 @mul_arr_elem1([2 x i64] %arr, i64 %y) {
entry:
  %e1 = extractvalue [2 x i64] %arr, 1
  %m = mul i64 %e1, %y
  ret i64 %m
}

define dso_local i64 @caller_two_fn_arr() {
entry:
  %arr = call [2 x i64] @make_partial_arr()
  %r = call i64 @mul_arr_elem1([2 x i64] %arr, i64 0)
  %eq = icmp eq i64 %r, 0
  call void @__mover_prove(i1 %eq)
  ret i64 %r
}

define dso_local i64 @select_arr_partial_trap(i1 %flag) {
entry:
  %p0 = insertvalue [2 x i64] poison, i64 1, 0
  %f0 = insertvalue [2 x i64] poison, i64 1, 0
  %f1 = insertvalue [2 x i64] %f0, i64 2, 1
  %sel = select i1 %flag, [2 x i64] %p0, [2 x i64] %f1
  %r = call i64 @mul_arr_elem1([2 x i64] %sel, i64 0)
  %eq = icmp eq i64 %r, 0
  call void @__mover_prove(i1 %eq)
  ret i64 %r
}

define dso_local i64 @loop_arr_partial_trap() {
entry:
  %init = insertvalue [2 x i64] poison, i64 7, 0
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next_i, %body ]
  %a = phi [2 x i64] [ %init, %entry ], [ %next_a, %body ]
  %c = icmp slt i64 %i, 3
  br i1 %c, label %body, label %exit
body:
  %next_a = insertvalue [2 x i64] %a, i64 %i, 0
  %next_i = add i64 %i, 1
  br label %hdr
exit:
  %x1 = extractvalue [2 x i64] %a, 1
  %x2 = extractvalue [2 x i64] %a, 1
  %same = icmp eq i64 %x1, %x2
  call void @__mover_prove(i1 %same)
  ret i64 %i
}

define dso_local i64 @nested_struct_arr_partial_trap() {
entry:
  %a0 = insertvalue [2 x i64] poison, i64 11, 0
  %s0 = insertvalue { [2 x i64], i64 } poison, [2 x i64] %a0, 0
  %s1 = insertvalue { [2 x i64], i64 } %s0, i64 22, 1
  %sub = extractvalue { [2 x i64], i64 } %s1, 0
  %r = call i64 @mul_arr_elem1([2 x i64] %sub, i64 0)
  %eq = icmp eq i64 %r, 0
  call void @__mover_prove(i1 %eq)
  ret i64 %r
}

define dso_local i64 @huge_arr_partial_trap() {
entry:
  %h0 = insertvalue [128 x i64] poison, i64 5, 0
  %u1 = extractvalue [128 x i64] %h0, 99
  %u2 = extractvalue [128 x i64] %h0, 99
  %eq = icmp eq i64 %u1, %u2
  call void @__mover_prove(i1 %eq)
  ret i64 0
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d1_neg)
    rep_d1_neg = verify_module(parse_llvm_ir(ir_d1_neg), collect_facts=True)
    assert not rep_d1_neg.ok
    assert rep_d1_neg.proven_facts is not None and rep_d1_neg.proven_facts.functions == {}
    d1_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_d1_neg.obligations:
        d1_obs.setdefault(ob.function, []).append(ob)
    for fn_name in (
        "caller_two_fn_arr",
        "select_arr_partial_trap",
        "loop_arr_partial_trap",
        "nested_struct_arr_partial_trap",
        "huge_arr_partial_trap",
    ):
        assert [(o.kind, o.status) for o in d1_obs[fn_name]] == [("prove", "FAILED")], fn_name

    # Non-user helper returning `poison` called inside loop-bearing user function (`mid_with_loop`)
    ir_d1_nonuser_loop = """\
declare void @__mover_prove(i1)

define internal i64 @ext_poison_helper() !dbg !4 {
entry:
  ret i64 poison
}

define dso_local i64 @mid_with_loop() !dbg !5 {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %acc = phi i64 [ 0, %entry ], [ %v, %body ]
  %c = icmp slt i64 %i, 1
  br i1 %c, label %body, label %exit
body:
  %v = call i64 @ext_poison_helper()
  %next = add i64 %i, 1
  br label %hdr
exit:
  ret i64 %acc
}

define dso_local i64 @top_caller_nonuser_loop() !dbg !6 {
entry:
  %r = call i64 @mid_with_loop()
  %m = mul i64 %r, 0
  %eq = icmp eq i64 %m, 0
  call void @__mover_prove(i1 %eq)
  ret i64 %r
}

!1 = !DIFile(filename: "other_helper.mojo", directory: "/repo")
!2 = !DIFile(filename: "target.mojo", directory: "/repo")
!4 = distinct !DISubprogram(name: "ext_poison_helper", file: !1, line: 1)
!5 = distinct !DISubprogram(name: "mid_with_loop", file: !2, line: 1)
!6 = distinct !DISubprogram(name: "top_caller_nonuser_loop", file: !2, line: 10)
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d1_nonuser_loop)
    rep_d1_nu = verify_module(parse_llvm_ir(ir_d1_nonuser_loop, target_source="/repo/target.mojo"))
    assert not rep_d1_nu.ok
    assert [(o.function, o.kind, o.status) for o in rep_d1_nu.obligations] == [
        ("top_caller_nonuser_loop", "prove", "FAILED")
    ]

    # Fix D1 fact-suppression (`load_arr_pass_twice_bf`) + positive `[2 x i64]` completeness
    ir_d1_pos_and_bf = """\
declare void @__mover_ensures(i1)
declare void @__mover_prove(i1)

define dso_local i64 @get_arr_elem1([2 x i64] %arr) {
entry:
  %e1 = extractvalue [2 x i64] %arr, 1
  ret i64 %e1
}

define dso_local i64 @load_arr_pass_twice_bf() {
entry:
  call void @__mover_ensures(i1 true)
  %slot = alloca [2 x i64], align 8
  store i64 9, ptr %slot, align 8
  %arr = load [2 x i64], ptr %slot, align 8
  %a = call i64 @get_arr_elem1([2 x i64] %arr)
  %b = call i64 @get_arr_elem1([2 x i64] %arr)
  %eq = icmp eq i64 %a, %b
  br i1 %eq, label %fast, label %slow
fast:
  ret i64 111
slow:
  ret i64 222
}

define dso_local [2 x i64] @make_full_arr(i64 %a, i64 %b) {
entry:
  %v0 = insertvalue [2 x i64] poison, i64 %a, 0
  %v1 = insertvalue [2 x i64] %v0, i64 %b, 1
  ret [2 x i64] %v1
}

define dso_local i64 @caller_full_arr_pos(i1 %flag) {
entry:
  %arr1 = call [2 x i64] @make_full_arr(i64 10, i64 20)
  %arr2 = call [2 x i64] @make_full_arr(i64 12, i64 18)
  %sel = select i1 %flag, [2 x i64] %arr1, [2 x i64] %arr2
  %e0 = extractvalue [2 x i64] %sel, 0
  %e1 = extractvalue [2 x i64] %sel, 1
  %s = add i64 %e0, %e1
  %ok = icmp eq i64 %s, 30
  call void @__mover_prove(i1 %ok)
  ret i64 %s
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d1_pos_and_bf)
    rep_d1_pos = verify_module(parse_llvm_ir(ir_d1_pos_and_bf), collect_facts=True)
    assert rep_d1_pos.ok, rep_d1_pos.format_text()
    assert rep_d1_pos.proven_facts is not None
    assert rep_d1_pos.proven_facts.functions["load_arr_pass_twice_bf"].branch_folds == {}

    # ------------------------------------------------------------------
    # 2) Fix D2: Transitive multi-hop `noundef` contract-dependency propagation
    # ------------------------------------------------------------------
    ir_d2_neg = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define dso_local i64 @leaf_req(i64 %x, i64 %y) {
entry:
  %m = mul i64 %x, %y
  %eq = icmp eq i64 %m, 0
  call void @__mover_requires(i1 %eq)
  ret i64 111
}

define dso_local i64 @mid_wrapper(i64 %a, i64 %b) alwaysinline {
entry:
  %bz = icmp eq i64 %b, 0
  call void @__mover_requires(i1 %bz)
  %r = call i64 @leaf_req(i64 %a, i64 %b)
  ret i64 %r
}

define dso_local i64 @caller_entry() {
entry:
  %p = extractvalue { i64, i64 } poison, 0
  %r = call i64 @mid_wrapper(i64 %p, i64 0)
  ret i64 %r
}

define dso_local i64 @mid_no_own_req(i64 %a) {
entry:
  %r = call i64 @mid_wrapper(i64 %a, i64 0)
  ret i64 %r
}

define dso_local i64 @caller_3hop_no_mid_req() {
entry:
  %p = extractvalue { i64, i64 } poison, 0
  %r = call i64 @mid_no_own_req(i64 %p)
  ret i64 %r
}

define dso_local i64 @leaf_prove_only(i64 %x) {
entry:
  %m = mul i64 %x, 0
  %eq = icmp eq i64 %m, 0
  call void @__mover_prove(i1 %eq)
  ret i64 111
}

define dso_local i64 @caller_1hop_prove_only() {
entry:
  %p = extractvalue { i64, i64 } poison, 0
  %r = call i64 @leaf_prove_only(i64 %p)
  ret i64 %r
}

define dso_local i64 @loop_caller_2hop_trap() {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %c = icmp slt i64 %i, 2
  br i1 %c, label %body, label %exit
body:
  %p = extractvalue { i64, i64 } poison, 0
  %r = call i64 @mid_no_own_req(i64 %p)
  %next = add i64 %i, 1
  br label %hdr
exit:
  ret i64 %i
}

define dso_local i64 @leaf_arr_elem1_req([2 x i64] %arr) {
entry:
  %e1 = extractvalue [2 x i64] %arr, 1
  %m = mul i64 %e1, 0
  %eq = icmp eq i64 %m, 0
  call void @__mover_requires(i1 %eq)
  ret i64 1
}

define dso_local i64 @mid_arr_forward([2 x i64] %arr) {
entry:
  %r = call i64 @leaf_arr_elem1_req([2 x i64] %arr)
  ret i64 %r
}

define dso_local i64 @caller_agg_leaf_2hop_trap() {
entry:
  %a0 = insertvalue [2 x i64] poison, i64 42, 0
  %r = call i64 @mid_arr_forward([2 x i64] %a0)
  ret i64 %r
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d2_neg)
    rep_d2_neg = verify_module(parse_llvm_ir(ir_d2_neg), collect_facts=True)
    assert not rep_d2_neg.ok
    d2_obs: dict[str, list[tuple[str, str]]] = {}
    for ob in rep_d2_neg.obligations:
        d2_obs.setdefault(ob.function, []).append((ob.kind, ob.status))
    assert d2_obs["mid_wrapper"] == [("call_requires", "PROVEN")]
    assert d2_obs["mid_no_own_req"] == [("call_requires", "PROVEN")]
    assert d2_obs["leaf_prove_only"] == [("prove", "PROVEN")]
    assert d2_obs["mid_arr_forward"] == [("call_requires", "PROVEN")]
    assert d2_obs["caller_entry"] == [("call_requires", "PROVEN"), ("call_requires", "FAILED")]
    assert d2_obs["caller_3hop_no_mid_req"] == [("call_requires", "FAILED")]
    assert d2_obs["caller_1hop_prove_only"] == [("call_requires", "FAILED")]
    assert d2_obs["loop_caller_2hop_trap"] == [("call_requires", "FAILED")]
    assert d2_obs["caller_agg_leaf_2hop_trap"] == [("call_requires", "FAILED")]

    ir_d2_pos = """\
declare void @__mover_requires(i1)

define dso_local i64 @leaf_req(i64 %x, i64 %y) {
entry:
  %m = mul i64 %x, %y
  %eq = icmp eq i64 %m, 0
  call void @__mover_requires(i1 %eq)
  ret i64 111
}

define dso_local i64 @mid_wrapper(i64 %a, i64 %b) {
entry:
  %bz = icmp eq i64 %b, 0
  call void @__mover_requires(i1 %bz)
  %r = call i64 @leaf_req(i64 %a, i64 %b)
  ret i64 %r
}

define dso_local i64 @unused_param_callee(i64 %unused, i64 %y) {
entry:
  %ok = icmp sgt i64 %y, 0
  call void @__mover_requires(i1 %ok)
  ret i64 %y
}

define dso_local i64 @arr_elem0_only_req([2 x i64] %arr) {
entry:
  %e0 = extractvalue [2 x i64] %arr, 0
  %ok = icmp sgt i64 %e0, 0
  call void @__mover_requires(i1 %ok)
  ret i64 %e0
}

define dso_local i64 @caller_d2_valid() {
entry:
  %r1 = call i64 @mid_wrapper(i64 123, i64 0)
  %r2 = call i64 @unused_param_callee(i64 poison, i64 7)
  %p0 = insertvalue [2 x i64] poison, i64 9, 0
  %r3 = call i64 @arr_elem0_only_req([2 x i64] %p0)
  %s1 = add i64 %r1, %r2
  %s2 = add i64 %s1, %r3
  ret i64 %s2
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d2_pos)
    rep_d2_pos = verify_module(parse_llvm_ir(ir_d2_pos))
    assert rep_d2_pos.ok, rep_d2_pos.format_text()

    # ------------------------------------------------------------------
    # 3) Fix D3: Shift-by-`>= bitwidth` `poison` (LLVM 20 IR + live Mojo 1.3.0)
    # ------------------------------------------------------------------
    ir_d3_neg = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define dso_local i64 @shift_64_const_trap(i64 %x) {
entry:
  call void @__mover_requires(i1 true)
  %s = shl i64 %x, 64
  %m = mul i64 %s, 0
  %eq = icmp eq i64 %m, 0
  call void @__mover_prove(i1 %eq)
  ret i64 %s
}

define dso_local i64 @shift_symbolic_unguarded_trap(i64 %x, i64 %k) {
entry:
  %ge = icmp sge i64 %k, 0
  call void @__mover_requires(i1 %ge)
  %s = lshr i64 %x, %k
  %m = mul i64 %s, 0
  %eq = icmp eq i64 %m, 0
  call void @__mover_prove(i1 %eq)
  ret i64 %s
}

define dso_local i64 @ashr_negative_symbolic_trap(i64 %x, i64 %k) {
entry:
  %lt = icmp slt i64 %k, 64
  call void @__mover_requires(i1 %lt)
  %s = ashr i64 %x, %k
  %eq = icmp eq i64 %s, %s
  call void @__mover_prove(i1 %eq)
  ret i64 %s
}

define dso_local i32 @i32_shift_32_const_trap(i32 %x) {
entry:
  %s = shl i32 %x, 32
  %m = mul i32 %s, 0
  %eq = icmp eq i32 %m, 0
  call void @__mover_prove(i1 %eq)
  ret i32 %s
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d3_neg)
    rep_d3_neg = verify_module(parse_llvm_ir(ir_d3_neg))
    assert not rep_d3_neg.ok
    assert [o.status for o in rep_d3_neg.obligations] == ["FAILED", "FAILED", "FAILED", "FAILED"]

    ir_d3_pos = """\
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_requires_aligned(ptr, i64)
declare void @__mover_prove_aligned(ptr, i64)

define dso_local i64 @guarded_shifts_valid(i64 %x, i64 %k, ptr %buf) {
entry:
  call void @__mover_requires_aligned(ptr %buf, i64 16)
  %ge2 = icmp sge i64 %k, 2
  %lt30 = icmp slt i64 %k, 30
  %k_ok = and i1 %ge2, %lt30
  call void @__mover_requires(i1 %k_ok)
  %c1 = shl i64 1, %k
  %pos = icmp sgt i64 %c1, 0
  call void @__mover_prove(i1 %pos)
  %s_const = lshr i64 %x, 4
  %eq_c = icmp eq i64 %s_const, %s_const
  call void @__mover_prove(i1 %eq_c)
  %p = getelementptr float, ptr %buf, i64 %c1
  call void @__mover_prove_aligned(ptr %p, i64 16)
  ret i64 %c1
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d3_pos)
    rep_d3_pos = verify_module(parse_llvm_ir(ir_d3_pos))
    assert rep_d3_pos.ok, rep_d3_pos.format_text()
    assert rep_d3_pos.proven_count == 3

    mojo_bad_shift = tmp_path / "live_shift_trap.mojo"
    mojo_bad_shift.write_text(
        """\
# @requires y == 0
@no_inline
def mojo_shift_trap(x: Int, k: Int, y: Int) -> Int:
    var s = x << k
    # @prove (s * y) == 0
    return 111


def main():
    print(mojo_shift_trap(7, 64, 0))
""",
        encoding="utf-8",
    )
    rep_live_bad = verify_file(
        mojo_bad_shift, cache_dir=tmp_path / "cache_it10_bad", desugar_comments=True
    )
    assert not rep_live_bad.ok
    assert any(
        o.function == "mojo_shift_trap" and o.status == "FAILED" for o in rep_live_bad.obligations
    )

    mojo_good_shift = tmp_path / "live_shift_valid.mojo"
    mojo_good_shift.write_text(
        """\
# @requires k >= 0 and k < 63
@no_inline
def mojo_shift_valid(x: Int, k: Int) -> Int:
    var s = 1 << k
    # @prove s > 0
    # @prove (x >> k) == (x >> k)
    return s


def main():
    print(mojo_shift_valid(7, 5))
""",
        encoding="utf-8",
    )
    rep_live_good = build_verified(
        mojo_good_shift,
        tmp_path / "live_shift_valid_bin",
        cache_dir=tmp_path / "cache_it10_good",
        desugar_comments=True,
    )
    assert rep_live_good.ok, rep_live_good.format_text()

    # ------------------------------------------------------------------
    # 4) Fixes D4 & D5: Quoted string attributes, `alignstack`, `"attr%5"`,
    #    multi-line `define`, `%"x(0"` quoted-paren param, `weak void` linkage,
    #    and fail-closed `UNKNOWN` on unparsed `@__mover_*` contract calls
    # ------------------------------------------------------------------
    ir_d4_d5_neg = """\
declare i64 @ret_i64()
declare i64 @ret_i64_ptr(ptr)
declare i32 @__gxx_personality_v0(...)
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define i64 @str_attr_call_shift(i64 %x) {
entry:
  call void @__mover_requires(i1 true)
  call "my_ret_attr" i64 @ret_i64()
  add i64 %x, 0
  add i64 %x, 999
  %bad = icmp eq i64 %2, %x
  call void @__mover_prove(i1 %bad)
  ret i64 %2
}

define i64 @kv_and_alignstack_call_shift(ptr alignstack(16) %p, i64 %x) {
entry:
  call void @__mover_requires(i1 true)
  call "k"="v" i64 @ret_i64_ptr(ptr alignstack(16) %p)
  add i64 %x, 0
  add i64 %x, 999
  %bad = icmp eq i64 %2, %x
  call void @__mover_prove(i1 %bad)
  ret i64 %2
}

define i64 @unnamed_param_pct_shift(i64 "attr%5", i64 %x) {
entry:
  call void @__mover_requires(i1 true)
  add i64 %x, 0
  add i64 %x, 999
  %bad = icmp eq i64 %2, %x
  call void @__mover_prove(i1 %bad)
  ret i64 %2
}

define i64 @str_attr_prove_bypass(i64 %x) {
entry:
  call "my_attr" void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @multiline_define_fn(
    i64 %x
) {
entry:
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @quoted_paren_param_fn(i64 %"x(0") {
entry:
  call void @__mover_prove(i1 false)
  ret i64 %"x(0"
}

define i64 @invoke_mover_prove_fail_closed(i64 %x) personality ptr @__gxx_personality_v0 {
entry:
  invoke void @__mover_prove(i1 false) to label %cont unwind label %lpad
cont:
  ret i64 %x
lpad:
  landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } zeroinitializer
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d4_d5_neg)
    rep_d45 = verify_module(parse_llvm_ir(ir_d4_d5_neg), collect_facts=True)
    assert not rep_d45.ok
    d45_obs: dict[str, list[ObligationResult]] = {}
    for ob in rep_d45.obligations:
        d45_obs.setdefault(ob.function, []).append(ob)
    for failed_fn in (
        "str_attr_call_shift",
        "kv_and_alignstack_call_shift",
        "unnamed_param_pct_shift",
        "str_attr_prove_bypass",
        "multiline_define_fn",
        "quoted_paren_param_fn",
    ):
        assert [(o.kind, o.status) for o in d45_obs[failed_fn]] == [("prove", "FAILED")], failed_fn
    assert [(o.status, o.unknown_reason) for o in d45_obs["invoke_mover_prove_fail_closed"]] == [
        ("UNKNOWN", "path_limit")
    ]

    ir_d5_facts_and_pos = """\
declare i64 @ret_i64()
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_requires_disjoint(ptr, ptr)

define weak void @weak_void_helper(ptr %p) {
entry:
  store float 7.700000e+01, ptr %p, align 4
  ret void
}

define linkonce default dllexport void @linkonce_void_helper(ptr %p) {
entry:
  store float 3.300000e+01, ptr %p, align 4
  ret void
}

define float @caller_of_weak_void_helper(ptr %a, ptr %b) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  store float 1.100000e+01, ptr %a, align 4
  call void @weak_void_helper(ptr %a)
  %res = load float, ptr %a, align 4
  ret float %res
}

define i64 @valid_multiline_and_quoted_attrs_pos(
    i64 "a(b" %"x(0"
)
    "fn_attr"="{()}"
{
entry:
  %pos = icmp sgt i64 %"x(0", 0
  call void @__mover_requires(i1 %pos)
  %c = call "ret_attr" i64 @ret_i64()
  %ge1 = icmp sge i64 %"x(0", 1
  call "call_attr"="val" void @__mover_prove(i1 %ge1)
  ret i64 %c
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_d5_facts_and_pos)
    mod_d5 = parse_llvm_ir(ir_d5_facts_and_pos)
    assert mod_d5.functions["weak_void_helper"].ret_ty == VOID_TYPE
    assert mod_d5.functions["linkonce_void_helper"].ret_ty == VOID_TYPE
    rep_d5 = verify_module(mod_d5, collect_facts=True)
    assert rep_d5.ok, rep_d5.format_text()
    assert rep_d5.proven_facts is not None
    d5_fmap = rep_d5.proven_facts.functions
    assert d5_fmap["weak_void_helper"].is_pure_value_fn is False
    assert d5_fmap["linkonce_void_helper"].is_pure_value_fn is False
    assert d5_fmap["caller_of_weak_void_helper"].param_noalias == frozenset()


# ---------------------------------------------------------------------------
# 15. Iteration 11 Surgical LLVM 20 Parser Soundness Suite (Fix E1 & Fix E2)
# ---------------------------------------------------------------------------


def test_it11_parser_prefix_inline_multi_inst_and_trailing_brace() -> None:
    """Iteration 11 regression tests for Fix E1 (`prefix`/`prologue`/`personality`
    `<Type> <Constant>` consumption) and Fix E2 (quote-aware brace-depth function-body
    close `}`, multi-instruction same-line/inline body splitting, and fail-closed
    trailing-token validation), with every IR module validated by `opt-20 -passes=verify`.
    """
    # ------------------------------------------------------------------
    # 1) Fix E1: Multi-line & single-line `prefix` / `prologue` / `personality`
    #    with `{ ... }`, `%Named`, `<{ ... }>`, nested structs, and const exprs
    # ------------------------------------------------------------------
    ir_e1_neg = """\
%MyPrefix = type { i32, i32 }
@g_prefix_data = external global { i32, i32 }
declare i32 @__gxx_personality_v0(...)
declare void @__mover_prove(i1)

define i64 @fn_struct_prefix_multiline(i64 %x) prefix { i32, i32 } { i32 1, i32 2 }
{
entry:
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @fn_named_prefix_multiline(i64 %x) prefix %MyPrefix { i32 1, i32 2 }
{
entry:
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @fn_prologue_struct_multiline(i64 %x) prologue { i32, i32 } { i32 1, i32 2 }
{
entry:
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @fn_packed_prefix_multiline(i64 %x) prefix <{ i32, i32 }> <{ i32 1, i32 2 }>
{
entry:
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @fn_singleline_prefix_body(i64 %x) prefix { i32, i32 } { i32 1, i32 2 } \
{ call void @__mover_prove(i1 false) ret i64 %x }

define i64 @fn_split_nested_prefix_prologue_personality(i64 %x)
  "prefix"="{quoted_attr}"
  section "sec{brace}"
  prefix
  { i32,
    { i32, i32 } }
  {
    i32 1,
    { i32, i32 } { i32 2, i32 3 }
  }
  prologue ptr getelementptr inbounds ({ i32, i32 }, ptr @g_prefix_data, i32 0)
  personality ptr bitcast (ptr @__gxx_personality_v0 to ptr)
{
entry:
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @fn_nospace_prefix_and_body(i64 %x) prefix{i32,i32}{i32 1,i32 2}
{
  call void@__mover_prove(i1 false)
  ret i64%x
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_e1_neg)
    mod_e1_neg = parse_llvm_ir(ir_e1_neg)
    exp_e1_fns = [
        "fn_struct_prefix_multiline",
        "fn_named_prefix_multiline",
        "fn_prologue_struct_multiline",
        "fn_packed_prefix_multiline",
        "fn_singleline_prefix_body",
        "fn_split_nested_prefix_prologue_personality",
        "fn_nospace_prefix_and_body",
    ]
    assert list(mod_e1_neg.functions) == exp_e1_fns
    rep_e1_neg = verify_module(mod_e1_neg, collect_facts=True)
    assert not rep_e1_neg.ok
    e1_by_fn = {ob.function: (ob.kind, ob.status) for ob in rep_e1_neg.obligations}
    for fn_name in exp_e1_fns:
        assert e1_by_fn[fn_name] == ("prove", "FAILED"), fn_name

    ir_e1_pos = """\
%MyPrefix = type { i32, i32 }
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define i64 @fn_struct_prefix_pos(i64 %x) prefix { i32, i32 } { i32 1, i32 2 }
{
entry:
  %gt = icmp sgt i64 %x, 0
  call void @__mover_requires(i1 %gt)
  %ge = icmp sge i64 %x, 1
  call void @__mover_prove(i1 %ge)
  ret i64 %x
}

define i64 @fn_named_prefix_pos(i64 %x) prefix %MyPrefix { i32 1, i32 2 }
{
entry:
  %gt = icmp sgt i64 %x, 4
  call void @__mover_requires(i1 %gt)
  %ge = icmp sge i64 %x, 5
  call void @__mover_prove(i1 %ge)
  ret i64 %x
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_e1_pos)
    rep_e1_pos = verify_module(parse_llvm_ir(ir_e1_pos), collect_facts=True)
    assert rep_e1_pos.ok, rep_e1_pos.format_text()
    assert [(o.function, o.status) for o in rep_e1_pos.obligations] == [
        ("fn_struct_prefix_pos", "PROVEN"),
        ("fn_named_prefix_pos", "PROVEN"),
    ]

    # ------------------------------------------------------------------
    # 2) Fix E2 (Part A): Single-line / inline multi-instruction bodies,
    #    call attributes/bundles, non-call & unnamed SSA same-line ops,
    #    and multi-line functions with inline `{ i64, i64 }` on header line
    # ------------------------------------------------------------------
    ir_e2_multi_neg = (
        "declare void @noop()\n"
        "declare void @__mover_prove(i1)\n\n"
        "define void @fn_single_line_multi_inst() { "
        "call void @noop() call void @__mover_prove(i1 false) ret void }\n\n"
        "define void @fn_single_line_bundles_and_attrs() { "
        'call void @noop() #0 nounwind memory(none) [ "deopt"(i32 0) ] '
        "call void @__mover_prove(i1 false) ret void }\n\n"
        "define void @fn_header_inline_two() { "
        "entry: call void @noop() call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n\n"
        "define i64 @fn_add_then_prove_same_line(i64 %x) { "
        "%y = add i64 %x, 1 call void @__mover_prove(i1 false) ret i64 %y }\n\n"
        "define i64 @fn_named_num_multi_same_line(i64 %0) { "
        "%2 = add i64 %0, 1 %3 = icmp eq i64 %2, %0 "
        "call void @__mover_prove(i1 %3) ret i64 %2 }\n\n"
        "define i64 @fn_unnamed_multi_same_line(i64 %0) { "
        "add i64 %0, 1 icmp eq i64 %2, %0 "
        "call void @__mover_prove(i1 %3) ret i64 %2 }\n\n"
        "define i64 @fn_hdr_struct_inst(i64 %x) { "
        "%s = insertvalue { i64, i64 } poison, i64 %x, 0\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret i64 %x\n"
        "}\n\n"
        "define void @fn_same_line_label_after_br() { "
        "entry: br label %bb1 bb1: call void @__mover_prove(i1 false) ret void }\n\n"
        "attributes #0 = { nounwind }\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_e2_multi_neg)
    mod_e2_multi_neg = parse_llvm_ir(ir_e2_multi_neg)
    exp_e2_multi_fns = [
        "fn_single_line_multi_inst",
        "fn_single_line_bundles_and_attrs",
        "fn_header_inline_two",
        "fn_add_then_prove_same_line",
        "fn_named_num_multi_same_line",
        "fn_unnamed_multi_same_line",
        "fn_hdr_struct_inst",
        "fn_same_line_label_after_br",
    ]
    assert list(mod_e2_multi_neg.functions) == exp_e2_multi_fns
    rep_e2_multi_neg = verify_module(mod_e2_multi_neg, collect_facts=True)
    assert not rep_e2_multi_neg.ok
    e2_multi_by_fn = {ob.function: (ob.kind, ob.status) for ob in rep_e2_multi_neg.obligations}
    for fn_name in exp_e2_multi_fns:
        assert e2_multi_by_fn[fn_name] == ("prove", "FAILED"), fn_name

    ir_e2_multi_pos = (
        "declare void @noop()\n"
        "declare void @__mover_requires(i1)\n"
        "declare void @__mover_prove(i1)\n\n"
        "define i64 @fn_unnamed_multi_same_line_pos(i64 %0) { "
        "%r = icmp sge i64 %0, 0 call void @__mover_requires(i1 %r) "
        "%3 = icmp sle i64 %0, 100 call void @__mover_requires(i1 %3) "
        "add i64 %0, 1 icmp sgt i64 %4, %0 call void @__mover_prove(i1 %5) ret i64 %4 }\n\n"
        "define i64 @fn_bundles_same_line_pos(i64 %x) { "
        "%gt = icmp sgt i64 %x, 0 call void @__mover_requires(i1 %gt) "
        'call void @noop() #0 [ "deopt"(i32 1) ] '
        "%ge = icmp sge i64 %x, 1 call void @__mover_prove(i1 %ge) ret i64 %x }\n\n"
        "attributes #0 = { nounwind }\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_e2_multi_pos)
    rep_e2_multi_pos = verify_module(parse_llvm_ir(ir_e2_multi_pos), collect_facts=True)
    assert rep_e2_multi_pos.ok, rep_e2_multi_pos.format_text()
    assert [(o.function, o.status) for o in rep_e2_multi_pos.obligations] == [
        ("fn_unnamed_multi_same_line_pos", "PROVEN"),
        ("fn_bundles_same_line_pos", "PROVEN"),
    ]

    # ------------------------------------------------------------------
    # 3) Fix E2 (Part B): Trailing closing `}` on instruction line,
    #    same-line back-to-back `define ... { ... } define ... { ... }`,
    #    and `%Type = type { ptr }` declared after a trailing-`}` function
    # ------------------------------------------------------------------
    ir_e2_trailing_close = (
        "declare void @__mover_prove(i1)\n\n"
        "define i64 @fn_first_trailing_close(i64 %x) {\n"
        "entry:\n"
        "  ret i64 %x }\n\n"
        "define i64 @fn_second_different_label(i64 %y) {\n"
        "bb0:\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret i64 %y\n"
        "}\n\n"
        "define i64 @f1_same_line(i64 %x) { ret i64 %x } "
        "define i64 @f2_same_line(i64 %y) { call void @__mover_prove(i1 false) ret i64 %y }\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_e2_trailing_close)
    mod_e2_close = parse_llvm_ir(ir_e2_trailing_close)
    assert list(mod_e2_close.functions) == [
        "fn_first_trailing_close",
        "fn_second_different_label",
        "f1_same_line",
        "f2_same_line",
    ]
    rep_e2_close = verify_module(mod_e2_close, collect_facts=True)
    assert not rep_e2_close.ok
    assert [(o.function, o.kind, o.status) for o in rep_e2_close.obligations] == [
        ("fn_second_different_label", "prove", "FAILED"),
        ("f2_same_line", "prove", "FAILED"),
    ]

    ir_e2_typedef_after_trailing_brace = """\
declare void @__mover_requires_disjoint(ptr, ptr)

define i64 @fn_closes_inline_brace(i64 %x) {
entry:
  ret i64 %x }

%PostBracePtrBox = type { ptr }

define float @caller_loads_post_brace_ptr_box(ptr %a, ptr %b, ptr %box_slot) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %box_slot)
  call void @__mover_requires_disjoint(ptr %b, ptr %box_slot)
  %bx = load %PostBracePtrBox, ptr %box_slot, align 8
  %alias = extractvalue %PostBracePtrBox %bx, 0
  store float 1.100000e+01, ptr %alias, align 4
  store float 7.700000e+01, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_e2_typedef_after_trailing_brace)
    rep_e2_td = verify_module(parse_llvm_ir(ir_e2_typedef_after_trailing_brace), collect_facts=True)
    assert rep_e2_td.ok, rep_e2_td.format_text()
    assert rep_e2_td.proven_facts is not None
    assert (
        rep_e2_td.proven_facts.functions["caller_loads_post_brace_ptr_box"].param_noalias
        == frozenset()
    )


# ---------------------------------------------------------------------------
# 16. Iteration 12 Converged LLVM 20 Parser Soundness Suite (Fix F1 - Fix F4)
# ---------------------------------------------------------------------------


def test_it12_parser_delimiters_md_whitespace_toplevel_and_shared_line_facts() -> None:
    """Iteration 12 regression suite for Fix F1 (LLLexer numeric/digit delimiter lookaheads
    + fail-closed unparsed top-level `define`), Fix F2 (whitespace/comment/newline/`distinct`
    between `!` and `{` in metadata tuples), Fix F3 (quote- & delimiter-depth-0 top-level
    multi-entity/multi-line scanning + space-safe quoted branch labels), and Fix F4
    (suppressing ambiguous `ir_line` on non-exclusive physical lines while preserving
    1-instruction-per-line `ProvenFunctionFacts` and `divergent_ir_lines`).
    """
    # ------------------------------------------------------------------
    # 1) Fix F1: Numeric/float/hex `prefix` constants immediately followed
    #    by `{` or `!`, no-space same-line instructions, and fail-closed
    #    synthetic `UNKNOWN (path_limit)` on unparseable top-level `define`
    # ------------------------------------------------------------------
    ir_f1_hdr_neg = """\
declare void @__mover_prove(i1)

define i64 @f_prefix_zero(i64 %x) prefix i32 0{
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @f_prefix_neg(i64 %x) prefix i32 -1{
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @f_prefix_hex(i64 %x) prefix double 0x3FF8000000000000{
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @f_prefix_exp(i64 %x) prefix float 1.5e+01{
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @f_prefix_bang_id(i64 %x) prefix i32 0!prof !0 {
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define i64 @f_prefix_bang_tuple(i64 %x) prefix i32 42!prof !{!"function_entry_count", i64 1}
{
  call void @__mover_prove(i1 false)
  ret i64 %x
}

define void @f_hyphenated_md() !my-prefix !0 {
  call void @__mover_prove(i1 false)
  ret void
}

!0 = !{!"function_entry_count", i64 1}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f1_hdr_neg)
    mod_f1_neg = parse_llvm_ir(ir_f1_hdr_neg)
    exp_f1_fns = [
        "f_prefix_zero",
        "f_prefix_neg",
        "f_prefix_hex",
        "f_prefix_exp",
        "f_prefix_bang_id",
        "f_prefix_bang_tuple",
        "f_hyphenated_md",
    ]
    assert list(mod_f1_neg.functions) == exp_f1_fns
    rep_f1_neg = verify_module(mod_f1_neg, collect_facts=True)
    assert not rep_f1_neg.ok
    assert [(o.function, o.kind, o.status) for o in rep_f1_neg.obligations] == [
        (fn_name, "prove", "FAILED") for fn_name in exp_f1_fns
    ]

    ir_f1_nospace_pos = """\
declare void @noop()
declare void @__mover_requires(i1)
declare void @__mover_prove(i1)

define i64 @f_nospace_digits_pos(i64 %x, ptr %p, { i64, i64 } %s) prefix i32 0{
entry:
  %c0 = icmp sge i64 %x, 0
  %c1 = icmp sle i64 %x, 100
  call void @__mover_requires(i1 %c0)
  call void @__mover_requires(i1 %c1)
  %y = add i64 %x, 1%z = icmp sgt i64 %y, %x
  call void @noop() #0%a1 = add i64 %y, 1
  call void @noop(), !annotation !0%a2 = add i64 %a1, 1
  %v = load i64, ptr %p, align 8%a3 = add i64 %a2, 1
  %e = extractvalue { i64, i64 } %s, 0%a4 = add i64 %a3, 1
  %slot = alloca i64, align 8%ok = icmp sgt i64 %a4, %x
  call void @__mover_prove(i1 %z)
  call void @__mover_prove(i1 %ok)
  ret i64 %a4
}
attributes #0 = { nounwind }
!0 = !{!"note"}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f1_nospace_pos)
    rep_f1_pos = verify_module(parse_llvm_ir(ir_f1_nospace_pos), collect_facts=True)
    assert rep_f1_pos.ok, rep_f1_pos.format_text()
    assert [(o.function, o.status) for o in rep_f1_pos.obligations] == [
        ("f_nospace_digits_pos", "PROVEN"),
        ("f_nospace_digits_pos", "PROVEN"),
    ]

    ir_f1_nospace_neg = """\
declare void @noop()
declare void @__mover_prove(i1)

define i64 @f_nospace_digits_neg(i64 %x, ptr %p, { i64, i64 } %s) {
entry:
  %y = add i64 %x, 1%bad = icmp eq i64 %y, %x
  call void @noop() #0%a1 = add i64 %y, 1
  call void @noop(), !annotation !0%a2 = add i64 %a1, 1
  %v = load i64, ptr %p, align 8%a3 = add i64 %a2, 1
  %e = extractvalue { i64, i64 } %s, 0%a4 = add i64 %a3, 1
  call void @__mover_prove(i1 %bad)
  ret i64 %a4
}
attributes #0 = { nounwind }
!0 = !{!"note"}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f1_nospace_neg)
    rep_f1_nospace_neg = verify_module(parse_llvm_ir(ir_f1_nospace_neg), collect_facts=True)
    assert not rep_f1_nospace_neg.ok
    assert [(o.function, o.status) for o in rep_f1_nospace_neg.obligations] == [
        ("f_nospace_digits_neg", "FAILED")
    ]

    # Defense-in-depth unit check: malformed top-level `define` fails `_scan_define_header`
    # and emits a fail-closed synthetic user function (`UNKNOWN (path_limit)`), while still
    # advancing cleanly past its `{ ... }` body to parse subsequent functions.
    ir_f1_malformed_define = (
        "declare void @__mover_prove(i1)\n"
        "define i64 @malformed_missing_parens {\n"
        "  %InnerFake = type { ptr }\n"
        "  ret i64 0\n"
        "}\n"
        "define void @after_malformed() {\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n"
    )
    mod_malformed = parse_llvm_ir(ir_f1_malformed_define)
    assert list(mod_malformed.functions) == [
        "__unparsed_define_line_2_0__",
        "after_malformed",
    ]
    rep_malformed = verify_module(mod_malformed, collect_facts=True)
    assert not rep_malformed.ok
    assert [(o.function, o.status, o.unknown_reason) for o in rep_malformed.obligations] == [
        ("__unparsed_define_line_2_0__", "UNKNOWN", "path_limit"),
        ("after_malformed", "FAILED", None),
    ]

    # ------------------------------------------------------------------
    # 2) Fix F2: Whitespace / comment / newline / `distinct` between `!`
    #    and `{` in function-header & instruction metadata tuples
    # ------------------------------------------------------------------
    ir_f2_md = (
        "declare void @noop()\n"
        "declare void @__mover_prove(i1)\n\n"
        "define void @fn_md_space_empty() !foo ! {}\n"
        "{\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n\n"
        "define void @fn_md_comment_nl() !foo ! ; comment\n"
        "{}\n"
        "{\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n\n"
        "define void @fn_md_distinct_ref() !foo ! 0\n"
        "{\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n\n"
        "define void @fn_inst_md_space() {\n"
        "entry:\n"
        '  call void @noop(), !annotation ! {!"x"} '
        "call void @__mover_prove(i1 false) ret void\n"
        "}\n\n"
        "!0 = distinct ! {}\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f2_md)
    rep_f2 = verify_module(parse_llvm_ir(ir_f2_md), collect_facts=True)
    assert not rep_f2.ok
    assert [(o.function, o.status) for o in rep_f2.obligations] == [
        ("fn_md_space_empty", "FAILED"),
        ("fn_md_comment_nl", "FAILED"),
        ("fn_md_distinct_ref", "FAILED"),
        ("fn_inst_md_space", "FAILED"),
    ]

    # Direct parser tolerance check for inline `!foo ! distinct {}`
    ir_f2_inline_distinct = (
        "declare void @__mover_prove(i1)\n"
        "define void @fn_md_distinct() !foo ! distinct {}\n"
        "{\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n"
    )
    rep_f2_dist = verify_module(parse_llvm_ir(ir_f2_inline_distinct), collect_facts=True)
    assert not rep_f2_dist.ok
    assert [(o.function, o.status) for o in rep_f2_dist.obligations] == [
        ("fn_md_distinct", "FAILED")
    ]

    # ------------------------------------------------------------------
    # 3) Fix F3: Top-level multi-entity & multi-line scanning + space-safe
    #    quoted branch labels
    # ------------------------------------------------------------------
    ir_f3_top = (
        'module asm "nop\n'
        'define void @fake_inside_module_asm() { ret void }"\n'
        "declare void @__mover_prove(i1)\n"
        "%T = type { i32 } define i64 @f_after_td(i64 %x) {\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret i64 %x\n"
        "}\n"
        "define i64 @f1(i64 %x) { ret i64 %x } "
        "%PostBracePtrBox = type { ptr } define i64 @f2(i64 %y) {\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret i64 %y\n"
        "}\n"
        "declare void @noop() define void @f_after_decl() {\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n"
        "@g = constant { i32, i32 } { i32 1, i32 2 } define i64 @f_after_glob(i64 %x) {\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret i64 %x\n"
        "}\n"
        "attributes #0 = { nounwind } define i64 @f_after_attr(i64 %x) #0 {\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret i64 %x\n"
        "}\n"
        "!0 = !{i32 1} define i64 @f_after_md(i64 %x) {\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret i64 %x\n"
        "}\n"
        "%MultiT = type {\n"
        "  i32,\n"
        "  ptr\n"
        "} define i64 @f_after_multit(i64 %x) {\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret i64 %x\n"
        "}\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f3_top)
    mod_f3_top = parse_llvm_ir(ir_f3_top)
    assert "fake_inside_module_asm" not in mod_f3_top.functions
    assert list(mod_f3_top.functions) == [
        "f_after_td",
        "f1",
        "f2",
        "f_after_decl",
        "f_after_glob",
        "f_after_attr",
        "f_after_md",
        "f_after_multit",
    ]
    rep_f3_top = verify_module(mod_f3_top, collect_facts=True)
    assert not rep_f3_top.ok
    assert [(o.function, o.status) for o in rep_f3_top.obligations] == [
        ("f_after_td", "FAILED"),
        ("f2", "FAILED"),
        ("f_after_decl", "FAILED"),
        ("f_after_glob", "FAILED"),
        ("f_after_attr", "FAILED"),
        ("f_after_md", "FAILED"),
        ("f_after_multit", "FAILED"),
    ]

    ir_f3_typedefs_and_labels = """\
declare void @__mover_requires(i1)
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @__mover_prove(i1)

%SafeInt = type { i64 } %HiddenPtrBox = type { ptr }

define float @caller_same_line_ptr_typedef(ptr %a, ptr %b, ptr %box_slot) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %box_slot)
  call void @__mover_requires_disjoint(ptr %b, ptr %box_slot)
  %bx = load %HiddenPtrBox, ptr %box_slot, align 8
  %alias = extractvalue %HiddenPtrBox %bx, 0
  store float 1.100000e+01, ptr %alias, align 4
  store float 7.700000e+01, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define i64 @fn_quoted_space_labels(i1 %c, i64 %x) {
entry:
  %pos = icmp sgt i64 %x, 0
  call void @__mover_requires(i1 %pos)
  br i1 %c, label %"my block true", label %"my block false"
"my block true":
  br label %"my join block"
"my block false":
  br label %"my join block"
"my join block":
  %v = phi i64 [ %x, %"my block true" ], [ %x, %"my block false" ]
  %ok = icmp sge i64 %v, 1
  call void @__mover_prove(i1 %ok)
  ret i64 %v
}
"""
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f3_typedefs_and_labels)
    rep_f3_pos = verify_module(parse_llvm_ir(ir_f3_typedefs_and_labels), collect_facts=True)
    assert rep_f3_pos.ok, rep_f3_pos.format_text()
    assert rep_f3_pos.proven_facts is not None
    assert (
        rep_f3_pos.proven_facts.functions["caller_same_line_ptr_typedef"].param_noalias
        == frozenset()
    )
    assert [(o.function, o.status) for o in rep_f3_pos.obligations] == [
        ("fn_quoted_space_labels", "PROVEN")
    ]

    # ------------------------------------------------------------------
    # 4) Fix F4: Shared-line fact-collision suppression across
    #    `branch_folds`, `mem_align_upgrades`, `div_rem_rewrites`, and
    #    `disjoint_slice_scopes`, plus 1-inst-per-line & `divergent_ir_lines`
    #    positive controls
    # ------------------------------------------------------------------
    ir_f4_branch_collisions = (
        "declare void @__mover_requires(i1)\n"
        "declare void @__mover_prove(i1)\n\n"
        "define i64 @sum_loop_infinite(i64 %n) {\n"
        "entry:\n"
        "  %n_pos = icmp sgt i64 %n, 0\n"
        "  call void @__mover_requires(i1 %n_pos)\n"
        "  br label %hdr\n"
        "hdr:\n"
        "  %i = phi i64 [ 0, %entry ], [ %next, %body ]\n"
        "  %cmp = icmp slt i64 %i, %n\n"
        "  br i1 %cmp, label %body, label %exit "
        "exit: %ok = icmp sgt i64 %n, 0 br i1 %ok, label %done, label %dead\n"
        "body:\n"
        "  %next = add nuw nsw i64 %i, 1\n"
        "  br label %hdr\n"
        "done:\n"
        "  call void @__mover_prove(i1 %ok)\n"
        "  ret i64 %i\n"
        "dead:\n"
        "  ret i64 -1\n"
        "}\n\n"
        "define i64 @const_false_plus_proven_br(i64 %n) {\n"
        "entry:\n"
        "  %n_pos = icmp sgt i64 %n, 0\n"
        "  call void @__mover_requires(i1 %n_pos)\n"
        "  br i1 false, label %bad, label %b2 "
        "b2: %ok = icmp sgt i64 %n, 0 br i1 %ok, label %good, label %bad\n"
        "bad:\n"
        "  ret i64 -999\n"
        "good:\n"
        "  call void @__mover_prove(i1 %ok)\n"
        "  ret i64 1\n"
        "}\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f4_branch_collisions)
    rep_f4_br = verify_module(parse_llvm_ir(ir_f4_branch_collisions), collect_facts=True)
    assert rep_f4_br.ok, rep_f4_br.format_text()
    assert rep_f4_br.proven_facts is not None
    assert rep_f4_br.proven_facts.functions["sum_loop_infinite"].branch_folds == {}
    assert rep_f4_br.proven_facts.functions["const_false_plus_proven_br"].branch_folds == {}

    ir_f4_mem_collisions = (
        "@g_unaligned = global [4 x i32] [i32 1, i32 2, i32 3, i32 4], align 4\n"
        "declare void @__mover_requires_aligned(ptr, i64)\n\n"
        "define i64 @mem_align_same_line(ptr %p16) {\n"
        "entry:\n"
        "  call void @__mover_requires_aligned(ptr %p16, i64 16)\n"
        "  %u = load i32, ptr @g_unaligned, align 4   %a = load i64, ptr %p16, align 4\n"
        "  %uz = sext i32 %u to i64\n"
        "  %res = add i64 %uz, %a\n"
        "  ret i64 %res\n"
        "}\n\n"
        "define <2 x i64> @fn_atomicrmw_plus_load(ptr %aligned_p, ptr %unaligned_8b_p) {\n"
        "entry:\n"
        "  call void @__mover_requires_aligned(ptr %aligned_p, i64 16)\n"
        "  %old = atomicrmw add ptr %unaligned_8b_p, i64 1 monotonic, align 8   "
        "%good = load <2 x i64>, ptr %aligned_p, align 4\n"
        "  ret <2 x i64> %good\n"
        "}\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f4_mem_collisions)
    rep_f4_mem = verify_module(parse_llvm_ir(ir_f4_mem_collisions), collect_facts=True)
    assert rep_f4_mem.ok, rep_f4_mem.format_text()
    assert rep_f4_mem.proven_facts is not None
    assert rep_f4_mem.proven_facts.functions["mem_align_same_line"].mem_align_upgrades == {}
    assert rep_f4_mem.proven_facts.functions["fn_atomicrmw_plus_load"].mem_align_upgrades == {}

    ir_f4_div_collisions = (
        "declare void @__mover_requires(i1)\n"
        "declare void @__mover_prove(i1)\n\n"
        "define i64 @sese_div_same_line(i64 %n, i64 %neg_x, i1 %flag) {\n"
        "entry:\n"
        "  %c1 = icmp sgt i64 %n, 0\n"
        "  call void @__mover_requires(i1 %c1)\n"
        "  br label %hdr1\n"
        "hdr1:\n"
        "  %i = phi i64 [ 0, %entry ], [ %next, %body ]\n"
        "  br i1 %flag, label %hdr2, label %hdr3\n"
        "hdr2:\n"
        "  br label %hdr_guard\n"
        "hdr3:\n"
        "  br label %hdr_guard\n"
        "hdr_guard: %bad_q = sdiv i64 %neg_x, -3 %cmp = icmp slt i64 %i, %n "
        "br i1 %cmp, label %body, label %exit "
        "exit: %good_q = sdiv i64 32, 16 call void @__mover_prove(i1 %c1) ret i64 %bad_q\n"
        "body:\n"
        "  %next = add nuw nsw i64 %i, 1\n"
        "  br label %hdr1\n"
        "}\n\n"
        "define i64 @same_line_srem_plus_sdiv(i64 %x) {\n"
        "entry:\n"
        "  %ge = icmp sge i64 %x, 0\n"
        "  call void @__mover_requires(i1 %ge)\n"
        "  %r = srem i64 %x, 8   %q = sdiv i64 %x, 8\n"
        "  %sum = add i64 %r, %q\n"
        "  ret i64 %sum\n"
        "}\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f4_div_collisions)
    rep_f4_div = verify_module(parse_llvm_ir(ir_f4_div_collisions), collect_facts=True)
    assert rep_f4_div.ok, rep_f4_div.format_text()
    assert rep_f4_div.proven_facts is not None
    assert rep_f4_div.proven_facts.functions["sese_div_same_line"].div_rem_rewrites == {}
    assert rep_f4_div.proven_facts.functions["same_line_srem_plus_sdiv"].div_rem_rewrites == {}

    ir_f4_slice_collision = (
        "declare void @__mover_requires_disjoint_slices(ptr, i64, i64, ptr, i64, i64)\n\n"
        "define i64 @slice_scope_same_line_alias(ptr %a, ptr %b) {\n"
        "entry:\n"
        "  call void @__mover_requires_disjoint_slices("
        "ptr %a, i64 4, i64 8, ptr %b, i64 4, i64 8)\n"
        "  %pair_b = load { i64, i64 }, ptr %b, align 8   %val_a = load i64, ptr %a, align 8\n"
        "  %b0 = extractvalue { i64, i64 } %pair_b, 0\n"
        "  %sum = add i64 %b0, %val_a\n"
        "  store i64 %sum, ptr %b, align 8\n"
        "  ret i64 %sum\n"
        "}\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f4_slice_collision)
    rep_f4_sl = verify_module(parse_llvm_ir(ir_f4_slice_collision), collect_facts=True)
    assert rep_f4_sl.ok, rep_f4_sl.format_text()
    assert rep_f4_sl.proven_facts is not None
    assert (
        rep_f4_sl.proven_facts.functions["slice_scope_same_line_alias"].disjoint_slice_scopes == ()
    )

    ir_f4_pos_and_divergent = (
        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n"
        "declare void @__mover_requires(i1)\n"
        "declare void @__mover_requires_aligned(ptr, i64)\n"
        "declare void @__mover_requires_disjoint_slices(ptr, i64, i64, ptr, i64, i64)\n"
        "declare void @__mover_prove(i1)\n\n"
        "define i64 @clean_one_inst_per_line(ptr %a, ptr %b, i64 %x) {\n"
        "entry:\n"
        "  call void @__mover_requires_aligned(ptr %a, i64 16)\n"
        "  call void @__mover_requires_disjoint_slices("
        "ptr %a, i64 4, i64 8, ptr %b, i64 4, i64 8)\n"
        "  %ge = icmp sge i64 %x, 0\n"
        "  call void @__mover_requires(i1 %ge)\n"
        "  %va = load <2 x i64>, ptr %a, align 4\n"
        "  %va0 = extractelement <2 x i64> %va, i32 0\n"
        "  %q = sdiv i64 %x, 16\n"
        "  br i1 %ge, label %live, label %dead\n"
        "live:\n"
        "  %sum = add i64 %va0, %q\n"
        "  store i64 %sum, ptr %b, align 8\n"
        "  call void @__mover_prove(i1 %ge)\n"
        "  ret i64 %sum\n"
        "dead:\n"
        "  ret i64 -1\n"
        "}\n\n"
        "define void @gpu_divergent_multi_inst() {\n"
        "entry:\n"
        "  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x() "
        "%lt = icmp slt i32 %tid, 1024 call void @__mover_requires(i1 %lt) "
        "%le = icmp sle i32 %tid, 1024 call void @__mover_prove(i1 %le) ret void\n"
        "}\n"
    )
    if HAS_LLVM20:
        verify_llvm_ir_syntax(ir_f4_pos_and_divergent)
    rep_f4_pos = verify_module(parse_llvm_ir(ir_f4_pos_and_divergent), collect_facts=True)
    assert rep_f4_pos.ok, rep_f4_pos.format_text()
    assert rep_f4_pos.proven_facts is not None
    clean_facts = rep_f4_pos.proven_facts.functions["clean_one_inst_per_line"]
    assert clean_facts.mem_align_upgrades == {13: 16}
    assert clean_facts.branch_folds == {16: True}
    assert set(clean_facts.div_rem_rewrites) == {15}
    assert clean_facts.div_rem_rewrites[15].const_pow2_shift == 4
    assert len(clean_facts.disjoint_slice_scopes) == 1
    assert clean_facts.disjoint_slice_scopes[0].lhs_LoadStoreLines == frozenset({13})
    assert clean_facts.disjoint_slice_scopes[0].rhs_LoadStoreLines == frozenset({19})

    gpu_facts = rep_f4_pos.proven_facts.functions["gpu_divergent_multi_inst"]
    assert gpu_facts.divergent_ir_lines == {28}


def test_it13_parser_lllexer_quotes_multiline_asm_opcode_delims_and_difile() -> None:
    """Iteration 13 regression tests for LLVM 20 LLLexer quote termination (Fix G1),
    stateful multi-line function-body quote tracking (Fix G2), no-space opcode-delimiter
    canonicalization (Fix G3), and tolerant !DIFile / fail-safe sp_file=None parsing (Fix G4).
    """
    from mover.lints import is_pure_value_function

    # ------------------------------------------------------------------
    # 1) Fix G1: Unconditional `"` quote termination on valid LLVM 20
    #    trailing-backslash strings/identifiers + `\22` hex-escape preservation
    # ------------------------------------------------------------------
    ir_g1_sf = (
        'source_filename = "C:\\proj\\"\n'
        "declare void @__mover_prove(i1)\n\n"
        "define void @victim_sf() {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n"
    )
    ir_g1_difile = (
        "declare void @__mover_prove(i1)\n"
        "!llvm.named = !{!0}\n"
        '!0 = !DIFile(filename: "kernel.mojo", directory: "C:\\proj\\")\n\n'
        "define void @victim_difile() {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n"
    )
    ir_g1_all_tokens = (
        'module asm "; asm trailing backslash \\"\n'
        '@g_bs = constant [4 x i8] c"foo\\"\n'
        "declare void @__mover_requires(i1)\n"
        "declare void @__mover_prove(i1)\n"
        'declare void @ext_bs() "my-path"="C:\\bin\\"\n'
        "!llvm.named = !{!0}\n"
        '!0 = !{!"foo\\"}\n\n'
        'define i64 @"fn\\"(i64 %"x\\") "attr-bs"="D:\\dir\\" {\n'
        "entry:\n"
        '  %gt = icmp sgt i64 %"x\\", 0\n'
        "  call void @__mover_requires(i1 %gt)\n"
        '  br label %"lbl\\"\n'
        '"lbl\\":\n'
        '  %bad = icmp slt i64 %"x\\", 0\n'
        "  call void @__mover_prove(i1 %bad)\n"
        '  ret i64 %"x\\"\n'
        "}\n"
    )
    for ir_g1, expected_fn in (
        (ir_g1_sf, "victim_sf"),
        (ir_g1_difile, "victim_difile"),
        (ir_g1_all_tokens, "fn\\"),
    ):
        verify_llvm_ir_syntax(ir_g1)
        mod_g1 = parse_llvm_ir(ir_g1)
        assert expected_fn in mod_g1.functions
        rep_g1 = verify_module(mod_g1, collect_facts=True)
        assert not rep_g1.ok
        assert [(o.function, o.status) for o in rep_g1.obligations] == [(expected_fn, "FAILED")]

    ir_g1_hex_preserved = (
        "declare void @__mover_requires(i1)\n"
        "declare void @__mover_ensures(i1)\n"
        "declare void @__mover_prove(i1)\n\n"
        'define i64 @"\\68elper"(i64 %"slot") "ret_a\\22b"="c%9(d){e};f" {\n'
        "entry:\n"
        "  %ge = icmp sge i64 %slot, 5\n"
        "  call void @__mover_requires(i1 %ge)\n"
        "  call void @__mover_ensures(i1 %ge)\n"
        "  ret i64 %slot\n"
        "}\n\n"
        'define i64 @"fn\\22name"() {\n'
        "entry:\n"
        "  %v = call i64 @helper(i64 9)\n"
        "  %ok = icmp sge i64 %v, 5\n"
        "  call void @__mover_prove(i1 %ok)\n"
        "  ret i64 %v\n"
        "}\n"
    )
    verify_llvm_ir_syntax(ir_g1_hex_preserved)
    mod_g1_hex = parse_llvm_ir(ir_g1_hex_preserved)
    assert 'fn"name' in mod_g1_hex.functions
    assert "helper" in mod_g1_hex.functions
    rep_g1_hex = verify_module(mod_g1_hex, collect_facts=True)
    assert rep_g1_hex.ok, rep_g1_hex.format_text()

    # ------------------------------------------------------------------
    # 2) Fix G2: Stateful `body_in_quotes` across multi-line inline asm
    #    in stdlib/imported/header-inline functions, post-asm `%PtrBox`
    #    typedef scanning, and user functions with multi-line asm
    # ------------------------------------------------------------------
    ir_g2_stdlib_and_typedef = """\
declare void @__mover_requires_disjoint(ptr, ptr)
declare void @__mover_prove(i1)

define void @"std::gpu_barrier"() {
entry:
  call void asm sideeffect "{
  .reg .b32 %r0;
  mov.u32 %r0, 0;
}", ""()
  ret void
}

define void @"std::unmatched_brace_asm"() {
entry:
  call void asm "mov {r0}, r1
unclosed { inside quote", ""()
  ret void
}

define void @"std::inline_hdr_asm"() { call void asm "{
  nop ; comment-like text inside quote
}", ""() ret void }

%PtrBox = type { ptr }

define float @caller_after_asm_ptrbox(ptr %a, ptr %b, ptr %box_slot) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %box_slot)
  call void @__mover_requires_disjoint(ptr %b, ptr %box_slot)
  %bx = load %PtrBox, ptr %box_slot, align 8
  %alias = extractvalue %PtrBox %bx, 0
  store float 1.100000e+01, ptr %alias, align 4
  store float 7.700000e+01, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define void @my_user_kernel() {
entry:
  call void @__mover_prove(i1 false)
  ret void
}
"""
    verify_llvm_ir_syntax(ir_g2_stdlib_and_typedef)
    mod_g2_std = parse_llvm_ir(ir_g2_stdlib_and_typedef)
    assert "my_user_kernel" in mod_g2_std.functions
    assert "caller_after_asm_ptrbox" in mod_g2_std.functions
    rep_g2_std = verify_module(mod_g2_std, collect_facts=True)
    assert not rep_g2_std.ok
    assert [(o.function, o.status) for o in rep_g2_std.obligations] == [
        ("my_user_kernel", "FAILED")
    ]
    # Also confirm `%PtrBox` declared after multi-line asm was not swallowed!
    ir_g2_only_ptrbox = ir_g2_stdlib_and_typedef.rsplit("define void @my_user_kernel()", 1)[0]
    verify_llvm_ir_syntax(ir_g2_only_ptrbox)
    rep_g2_pb = verify_module(parse_llvm_ir(ir_g2_only_ptrbox), collect_facts=True)
    assert rep_g2_pb.ok, rep_g2_pb.format_text()
    assert rep_g2_pb.proven_facts is not None
    assert rep_g2_pb.proven_facts.functions["caller_after_asm_ptrbox"].param_noalias == frozenset()

    ir_g2_dbg_imported = (
        "declare void @__mover_prove(i1)\n\n"
        "define void @ptx_stdlib_helper() !dbg !4 {\n"
        "entry:\n"
        '  call void asm sideeffect "{\n'
        "  .reg .b32 %r0;\n"
        "  mov.u32 %r0, 0;\n"
        '}", ""()\n'
        "  ret void\n"
        "}\n\n"
        "define void @my_user_kernel() !dbg !6 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false), !dbg !7\n"
        "  ret void\n"
        "}\n\n"
        "!llvm.dbg.cu = !{!0}\n"
        "!llvm.module.flags = !{!2, !3}\n"
        "!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: false, "
        "runtimeVersion: 0, emissionKind: LineTablesOnly)\n"
        '!1 = !DIFile(filename: "intrinsics.mojo", directory: "Mojo/stdlib/sys")\n'
        '!2 = !{i32 2, !"Debug Info Version", i32 3}\n'
        '!3 = !{i32 7, !"Dwarf Version", i32 4}\n'
        '!4 = distinct !DISubprogram(name: "ptx_stdlib_helper", scope: !1, file: !1, line: 10, '
        "spFlags: DISPFlagDefinition, unit: !0)\n"
        '!5 = !DIFile(filename: "user_kernel.mojo", directory: "/repo")\n'
        '!6 = distinct !DISubprogram(name: "my_user_kernel", scope: !5, file: !5, line: 1, '
        "spFlags: DISPFlagDefinition, unit: !0)\n"
        "!7 = !DILocation(line: 3, column: 5, scope: !6)\n"
    )
    verify_llvm_ir_syntax(ir_g2_dbg_imported)
    mod_g2_dbg = parse_llvm_ir(ir_g2_dbg_imported, target_source="/repo/user_kernel.mojo")
    assert mod_g2_dbg.functions["ptx_stdlib_helper"].is_user_defined is False
    assert mod_g2_dbg.functions["my_user_kernel"].is_user_defined is True
    rep_g2_dbg = verify_module(mod_g2_dbg, collect_facts=True)
    assert not rep_g2_dbg.ok
    assert [(o.function, o.status) for o in rep_g2_dbg.obligations] == [
        ("my_user_kernel", "FAILED")
    ]

    ir_g2_user_asm = """\
declare void @__mover_prove(i1)

define void @user_asm_true() {
entry:
  call void asm sideeffect "{
  nop
}", ""()
  call void @__mover_prove(i1 true)
  ret void
}

define void @user_asm_same_line_false() {
entry:
  call void asm sideeffect "{
  nop
}", ""() call void @__mover_prove(i1 false)
  ret void
}
"""
    verify_llvm_ir_syntax(ir_g2_user_asm)
    rep_g2_u = verify_module(parse_llvm_ir(ir_g2_user_asm), collect_facts=True)
    assert not rep_g2_u.ok
    assert [(o.function, o.status) for o in rep_g2_u.obligations] == [
        ("user_asm_true", "PROVEN"),
        ("user_asm_same_line_false", "FAILED"),
    ]

    # ------------------------------------------------------------------
    # 3) Fix G3: No-space opcode/modifier + delimiter canonicalization
    #    (`load%PtrBox`, `load{ ptr }`, `load volatile%PtrBox`, `store{ i64 }`,
    #    `store volatile{ i64 }`, `call{ i64 }`, `tail call{ i64 }`, `invoke{ i64 }`,
    #    `ret{ i64 }`, `sdiv exact%I64`, `icmp sge%I64`, `extractvalue{ i64 }`)
    # ------------------------------------------------------------------
    ir_g3_noalias_and_purity = """\
declare i32 @__gxx_personality_v0(...)
declare void @__mover_requires(i1)
declare void @__mover_ensures(i1)
declare void @__mover_prove(i1)
declare void @__mover_requires_disjoint(ptr, ptr)

%PtrBox = type { ptr }
%I64 = type i64

define float @caller_load_nospace_ptrbox(ptr %a, ptr %b, ptr %box_slot) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %box_slot)
  call void @__mover_requires_disjoint(ptr %b, ptr %box_slot)
  %bx = load%PtrBox, ptr %box_slot, align 8
  %alias = extractvalue%PtrBox %bx, 0
  store float 1.100000e+01, ptr %alias, align 4
  store float 7.700000e+01, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @caller_load_nospace_struct(ptr %a, ptr %b, ptr %box_slot) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %box_slot)
  call void @__mover_requires_disjoint(ptr %b, ptr %box_slot)
  %bx = load{ ptr }, ptr %box_slot, align 8
  %alias = extractvalue{ ptr } %bx, 0
  store float 1.100000e+01, ptr %alias, align 4
  store float 7.700000e+01, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @caller_load_volatile_nospace(ptr %a, ptr %b, ptr %box_slot) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  call void @__mover_requires_disjoint(ptr %a, ptr %box_slot)
  call void @__mover_requires_disjoint(ptr %b, ptr %box_slot)
  %bx = load volatile%PtrBox, ptr %box_slot, align 8
  %alias = extractvalue%PtrBox %bx, 0
  store float 1.100000e+01, ptr %alias, align 4
  store float 7.700000e+01, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @fn_store_nospace_type_pun(ptr %a, ptr %b) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca ptr, align 8
  %raw_a = ptrtoint ptr %a to i64
  %agg0 = insertvalue{ i64 } undef, i64 %raw_a, 0
  store{ i64 } %agg0, ptr %slot, align 8
  %alias = load ptr, ptr %slot, align 8
  store float 1.100000e+01, ptr %alias, align 4
  store float 7.700000e+01, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define float @fn_store_volatile_nospace_type_pun(ptr %a, ptr %b) {
entry:
  call void @__mover_requires_disjoint(ptr %a, ptr %b)
  %slot = alloca ptr, align 8
  %raw_a = ptrtoint ptr %a to i64
  %agg0 = insertvalue{ i64 } undef, i64 %raw_a, 0
  store volatile{ i64 } %agg0, ptr %slot, align 8
  %alias = load ptr, ptr %slot, align 8
  store float 1.100000e+01, ptr %alias, align 4
  store float 7.700000e+01, ptr %a, align 4
  %res = load float, ptr %alias, align 4
  ret float %res
}

define i64 @indirect_call_nospace(ptr %fn_ptr, i64 %x) {
entry:
  %pos = icmp sge%I64 %x, 0
  call void @__mover_requires(i1 %pos)
  %r = call{ i64 } %fn_ptr(i64 %x)
  call void @__mover_ensures(i1 %pos)
  ret i64 %x
}

define i64 @indirect_tail_call_nospace(ptr %fn_ptr, i64 %x) {
entry:
  %pos = icmp sge%I64 %x, 0
  call void @__mover_requires(i1 %pos)
  %r = tail call{ i64 } %fn_ptr(i64 %x)
  call void @__mover_ensures(i1 %pos)
  ret i64 %x
}

define noundef{ i64 } @nospace_pure_box(i64 noundef%x) {
entry:
  %ge = icmp sge%I64 %x, 8
  call void @__mover_requires(i1 %ge)
  %q = sdiv exact%I64 %x, 4
  %ok = icmp sge%I64 %q, 2
  call void @__mover_prove(i1 %ok)
  %box = insertvalue{ i64 } undef, i64 %q, 0
  ret{ i64 } %box
}
"""
    verify_llvm_ir_syntax(ir_g3_noalias_and_purity)
    mod_g3 = parse_llvm_ir(ir_g3_noalias_and_purity)
    assert is_pure_value_function(mod_g3.functions["indirect_call_nospace"]) is False
    assert is_pure_value_function(mod_g3.functions["indirect_tail_call_nospace"]) is False
    assert is_pure_value_function(mod_g3.functions["caller_load_volatile_nospace"]) is False
    assert is_pure_value_function(mod_g3.functions["nospace_pure_box"]) is True

    rep_g3 = verify_module(mod_g3, collect_facts=True)
    assert rep_g3.ok, rep_g3.format_text()
    assert rep_g3.proven_facts is not None
    g3_facts = rep_g3.proven_facts.functions
    for fn_na in (
        "caller_load_nospace_ptrbox",
        "caller_load_nospace_struct",
        "caller_load_volatile_nospace",
        "fn_store_nospace_type_pun",
        "fn_store_volatile_nospace_type_pun",
    ):
        assert g3_facts[fn_na].param_noalias == frozenset(), fn_na

    ir_g3_invoke = """\
declare i32 @__gxx_personality_v0(...)
declare void @__mover_requires(i1)
declare void @__mover_ensures(i1)
%I64 = type i64

define i64 @indirect_invoke_nospace(ptr %fn_ptr, i64 %x) personality ptr @__gxx_personality_v0 {
entry:
  %pos = icmp sge%I64 %x, 0
  call void @__mover_requires(i1 %pos)
  %r = invoke{ i64 } %fn_ptr(i64 %x) to label%"ok" unwind label%"err"
"ok":
  call void @__mover_ensures(i1 %pos)
  ret i64 %x
"err":
  %lp = landingpad{ ptr, i32 } cleanup
  resume{ ptr, i32 } %lp
}
"""
    verify_llvm_ir_syntax(ir_g3_invoke)
    mod_g3_inv = parse_llvm_ir(ir_g3_invoke)
    assert is_pure_value_function(mod_g3_inv.functions["indirect_invoke_nospace"]) is False

    # ------------------------------------------------------------------
    # 4) Fix G4: Indented, same-line, `distinct ! DIFile`, reordered
    #    `directory:`-first, multi-line Windows `!DIFile`, unresolved
    #    `file: !999` fail-safe fallback, and genuine `Mojo/stdlib` exclusion
    # ------------------------------------------------------------------
    ir_g4_difile_variants = (
        "declare void @__mover_prove(i1)\n\n"
        "define void @stdlib_skipped() !dbg !10 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n\n"
        "define void @fn_indented_difile() !dbg !4 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false), !dbg !5\n"
        "  ret void\n"
        "}\n\n"
        "define void @fn_same_line_distinct_reordered() !dbg !7 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false), !dbg !8\n"
        "  ret void\n"
        "}\n\n"
        "define void @fn_unresolved_file_fallback() !dbg !11 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n\n"
        "!llvm.dbg.cu = !{!0}\n"
        "!llvm.module.flags = !{!2, !3}\n"
        "!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: false, "
        "runtimeVersion: 0, emissionKind: LineTablesOnly)\n"
        '  !1 = !DIFile(filename: "user.mojo", directory: "/repo")\n'
        '!2 = !{i32 2, !"Debug Info Version", i32 3} '
        '!6 = distinct !DIFile(directory: "/repo", filename: "user.mojo")\n'
        '!3 = !{i32 7, !"Dwarf Version", i32 4}\n'
        '!4 = distinct !DISubprogram(name: "fn_indented_difile", scope: !1, file: !1, line: 1, '
        "spFlags: DISPFlagDefinition, unit: !0)\n"
        "!5 = !DILocation(line: 2, column: 3, scope: !4)\n"
        '!7 = distinct!DISubprogram(name: "fn_same_line_distinct_reordered", scope: !6, '
        "file: !6, line: 10, spFlags: DISPFlagDefinition, unit: !0)\n"
        "!8 = !DILocation(line: 11, column: 3, scope: !7)\n"
        '!9 = !DIFile(filename: "intrinsics.mojo", directory: "Mojo/stdlib/sys")\n'
        '!10 = distinct !DISubprogram(name: "stdlib_skipped", scope: !9, file: !9, line: 20, '
        "spFlags: DISPFlagDefinition, unit: !0)\n"
        '!11 = distinct !DISubprogram(name: "fn_unresolved_file_fallback", scope: null, '
        "file: null, spFlags: DISPFlagDefinition, unit: !0)\n"
    )
    verify_llvm_ir_syntax(ir_g4_difile_variants)
    mod_g4 = parse_llvm_ir(ir_g4_difile_variants, target_source="/repo/user.mojo")
    assert mod_g4.functions["stdlib_skipped"].is_user_defined is False
    assert mod_g4.functions["fn_indented_difile"].is_user_defined is True
    assert mod_g4.functions["fn_same_line_distinct_reordered"].is_user_defined is True
    assert mod_g4.functions["fn_unresolved_file_fallback"].is_user_defined is True
    rep_g4 = verify_module(mod_g4, collect_facts=True)
    assert not rep_g4.ok
    assert [(o.function, o.status) for o in rep_g4.obligations] == [
        ("fn_indented_difile", "FAILED"),
        ("fn_same_line_distinct_reordered", "FAILED"),
        ("fn_unresolved_file_fallback", "FAILED"),
    ]

    # Multi-line Windows trailing-backslash `!DIFile` validated with `opt-20 -passes=verify`
    ir_g4_multiline_win = (
        "declare void @__mover_prove(i1)\n\n"
        "define void @fn_multiline_win_difile() !dbg !4 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false), !dbg !5\n"
        "  ret void\n"
        "}\n\n"
        "!llvm.dbg.cu = !{!0}\n"
        "!llvm.module.flags = !{!2, !3}\n"
        "!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: false, "
        "runtimeVersion: 0, emissionKind: LineTablesOnly)\n"
        "!1 = !DIFile(\n"
        '  directory: "C:\\proj\\",\n'
        '  filename: "user.mojo"\n'
        ")\n"
        '!2 = !{i32 2, !"Debug Info Version", i32 3}\n'
        '!3 = !{i32 7, !"Dwarf Version", i32 4}\n'
        '!4 = distinct !DISubprogram(name: "fn_multiline_win_difile", scope: !1, file: !1, '
        "line: 1, spFlags: DISPFlagDefinition, unit: !0)\n"
        "!5 = !DILocation(line: 2, column: 3, scope: !4)\n"
    )
    verify_llvm_ir_syntax(ir_g4_multiline_win)
    mod_g4_win = parse_llvm_ir(ir_g4_multiline_win, target_source=r"C:\proj\user.mojo")
    assert mod_g4_win.functions["fn_multiline_win_difile"].is_user_defined is True
    rep_g4_win = verify_module(mod_g4_win, collect_facts=True)
    assert not rep_g4_win.ok
    assert [(o.function, o.status) for o in rep_g4_win.obligations] == [
        ("fn_multiline_win_difile", "FAILED")
    ]

    # Multi-backslash & multi-line quoted identifiers + same-line close after multi-line asm
    ir_g1_g2_extra = (
        'source_filename = "C:\\dir\\\\"\n'
        "declare void @__mover_requires(i1)\n"
        "declare void @__mover_prove(i1)\n\n"
        'define i64 @"two_bs\\\\"(i64 %"arg\\\\") {\n'
        "entry:\n"
        '  %ok = icmp sgt i64 %"arg\\\\", 0\n'
        "  call void @__mover_requires(i1 %ok)\n"
        '  br label %"lbl\\\\\\""\n'
        '"lbl\\\\\\"":\n'
        '  %bad = icmp slt i64 %"arg\\\\", 0\n'
        "  call void @__mover_prove(i1 %bad)\n"
        '  ret i64 %"arg\\\\"\n'
        "}\n"
    ).replace('""', '"')
    verify_llvm_ir_syntax(ir_g1_g2_extra)
    rep_g1_extra = verify_module(parse_llvm_ir(ir_g1_g2_extra), collect_facts=True)
    assert not rep_g1_extra.ok
    assert [(o.function, o.status) for o in rep_g1_extra.obligations] == [("two_bs\\", "FAILED")]

    ir_g2_same_close = (
        "declare void @__mover_prove(i1)\n"
        'define void @"std::helper"() {\n'
        '  call void asm "{\n'
        "    nop\n"
        '  }", ""() ret void } define void @victim_after_asm_close() {\n'
        "  call void @__mover_prove(i1 false)\n"
        "  ret void\n"
        "}\n"
    )
    verify_llvm_ir_syntax(ir_g2_same_close)
    rep_g2_sc = verify_module(parse_llvm_ir(ir_g2_same_close), collect_facts=True)
    assert not rep_g2_sc.ok
    assert [(o.function, o.status) for o in rep_g2_sc.obligations] == [
        ("victim_after_asm_close", "FAILED")
    ]

    # `<unknown>` !DIFile fallback, `)` + `.`/`..` !DIFile normalization, `linkageName`-only
    # !DISubprogram, and !DILexicalBlockFile scope/file chaining
    ir_g4_extra = (
        "declare void @__mover_prove(i1)\n\n"
        "define void @fn_unknown_difile() !dbg !4 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false), !dbg !5\n"
        "  ret void\n"
        "}\n\n"
        "define void @fn_paren_dotdot_difile() !dbg !7 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false), !dbg !8\n"
        "  ret void\n"
        "}\n\n"
        "define void @raw_c_sym() !dbg !10 {\n"
        "entry:\n"
        "  call void @__mover_prove(i1 false), !dbg !12\n"
        "  ret void\n"
        "}\n\n"
        "!llvm.dbg.cu = !{!0}\n"
        "!llvm.module.flags = !{!2, !3}\n"
        "!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: false, "
        "runtimeVersion: 0, emissionKind: LineTablesOnly)\n"
        '!1 = !DIFile(filename: "<unknown>", directory: "")\n'
        '!2 = !{i32 2, !"Debug Info Version", i32 3}\n'
        '!3 = !{i32 7, !"Dwarf Version", i32 4}\n'
        '!4 = distinct !DISubprogram(name: "fn_unknown_difile", scope: !1, file: !1, line: 1, '
        "spFlags: DISPFlagDefinition, unit: !0)\n"
        "!5 = !DILocation(line: 2, column: 3, scope: !4)\n"
        '!6 = distinct !DIFile(directory: "/repo/(sub)/..", filename: "./user.mojo")\n'
        '!7 = distinct !DISubprogram(name: "fn_paren_dotdot_difile", scope: !6, file: !6, '
        "line: 10, spFlags: DISPFlagDefinition, unit: !0)\n"
        "!8 = !DILocation(line: 11, column: 3, scope: !7)\n"
        '!9 = !DIFile(filename: "user.mojo", directory: "/repo")\n'
        '!10 = distinct !DISubprogram(linkageName: "pkg::fn_only_linkage_name", scope: !9, '
        "file: null, line: 20, spFlags: DISPFlagDefinition, unit: !0)\n"
        "!11 = distinct !DILexicalBlockFile(scope: !10, file: !9, discriminator: 0)\n"
        "!12 = !DILocation(line: 21, column: 5, scope: !11)\n"
    )
    verify_llvm_ir_syntax(ir_g4_extra)
    mod_g4_extra = parse_llvm_ir(ir_g4_extra, target_source="/repo/user.mojo")
    assert mod_g4_extra.functions["fn_unknown_difile"].is_user_defined is True
    assert mod_g4_extra.functions["fn_paren_dotdot_difile"].is_user_defined is True
    assert mod_g4_extra.functions["raw_c_sym"].is_user_defined is True
    assert mod_g4_extra.functions["raw_c_sym"].display_name == "fn_only_linkage_name"
    rep_g4_extra = verify_module(mod_g4_extra, collect_facts=True)
    assert not rep_g4_extra.ok
    assert [(o.function, o.status) for o in rep_g4_extra.obligations] == [
        ("fn_unknown_difile", "FAILED"),
        ("fn_paren_dotdot_difile", "FAILED"),
        ("fn_only_linkage_name", "FAILED"),
    ]

    # Direct parser-tolerance checks for `! DIFile` and dangling `file: !999`
    mod_g4_spaced_bang = parse_llvm_ir(
        ir_g4_difile_variants.replace("distinct !DIFile", "distinct ! DIFile"),
        target_source="/repo/user.mojo",
    )
    assert mod_g4_spaced_bang.functions["fn_same_line_distinct_reordered"].is_user_defined is True
    ir_g4_dangling_file_ref = ir_g4_multiline_win.replace("scope: !1, file: !1,", "file: !999,")
    mod_g4_dangling = parse_llvm_ir(ir_g4_dangling_file_ref, target_source=r"C:\proj\user.mojo")
    assert mod_g4_dangling.functions["fn_multiline_win_difile"].is_user_defined is True
    rep_g4_dangling = verify_module(mod_g4_dangling, collect_facts=True)
    assert not rep_g4_dangling.ok
