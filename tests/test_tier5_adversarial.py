"""Tier 5 white-box adversarial soundness and contract regression tests.

Covers confirmed white-box soundness boundaries across:
  - Phase 2A IR lowering (`ir_lower.py`): zero-guard `select` validation and
    proven-nonzero gating for `sdiv + mul + sub -> and` floor-mod lowering.
  - Pipeline & CLI (`pipeline.py`, `cli.py`): `UNPARSED_COMMENT_CONTRACTS`
    preservation under `--deny-warnings`, and GPU binary `--emit exe` JSON error
    envelopes.
  - Prover (`prover.py`): failed callee `ensures` non-propagation & empty facts,
    self/mutual recursion non-circularity, partial 3-pointer `param_noalias`,
    path-intersected `div_rem_rewrites`, `INT64_MIN // -1` soundness, and
    zero-length `disjoint_slice_scopes` suppression.
  - Desugar (`desugar.py`): nested `def` isolation and `.result` attribute
    preservation in `# @ensures`.
  - Hybrid SMT (`smt_hybrid.py`): exact `unknown_reason` tags on unguarded
    unsigned ops, zero-reachable symbolic division, sign-bit shifts, and
    non-pow2 bitmasks.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import z3

from mover.cli import main as cli_main
from mover.desugar import desugar_mojo_source
from mover.ir_lower import lower_llvm_ir, verify_llvm_ir_syntax
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import lower_verified, verify_file
from mover.prover import verify_module
from mover.smt_hybrid import try_prove_bv_via_guarded_int_detailed

HAS_LLVM20 = shutil.which("opt-22") is not None and shutil.which("llc-22") is not None


# ---------------------------------------------------------------------------
# 1-5: Lowering, Pipeline & CLI Adversarial Tests (Challenger 1)
# ---------------------------------------------------------------------------


def test_t5_ir_lower_unrelated_select_not_rewritten_to_and() -> None:
    """An arbitrary `select i1 %flag_lt_0, i64 1, i64 %d` is NOT a zero-guard."""
    ir = """\
source_filename = "t5_unrelated_select.mojo"

define dso_local i64 @unrelated_select_mod(i64 %x, i64 %d, i64 %flag) {
  %c1 = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %c1)
  %c2 = icmp eq i64 %d, 8
  call void @__mover_requires(i1 %c2)
  %cond = icmp slt i64 %flag, 0
  %d_sel = select i1 %cond, i64 1, i64 %d
  %q = sdiv i64 %x, %d_sel
  %p = mul i64 %q, %d
  %r = sub i64 %x, %p
  ret i64 %r
}

declare void @__mover_requires(i1)
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None
    ff = report.proven_facts.functions["unrelated_select_mod"]
    assert len(ff.div_rem_rewrites) == 1
    fact = next(iter(ff.div_rem_rewrites.values()))
    assert fact.select_divisor_nonzero is False

    res = lower_llvm_ir(ir, report.proven_facts)
    assert res.stats.div_rem_rewrites_applied == 1
    assert "lshr i64 %x" in res.ir_text
    assert "%r = sub i64 %x, %p" in res.ir_text
    assert "and i64 %x" not in res.ir_text
    assert "@llvm.assume" not in res.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res.ir_text)


def test_t5_ir_lower_zero_reachable_select_guard_not_rewritten_to_and() -> None:
    """A zero-guard `select` where `d == 0` is reachable must NOT rewrite `sub` to `and`."""
    ir = """\
source_filename = "t5_zero_reachable_select.mojo"

define dso_local i64 @zero_reachable_mod(i64 %x, i64 %d) {
  %c1 = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %c1)
  %is0 = icmp eq i64 %d, 0
  %is8 = icmp eq i64 %d, 8
  %ok_d = or i1 %is0, %is8
  call void @__mover_requires(i1 %ok_d)
  %d_sel = select i1 %is0, i64 1, i64 %d
  %q = sdiv i64 %x, %d_sel
  %p = mul i64 %q, %d
  %r = sub i64 %x, %p
  ret i64 %r
}

declare void @__mover_requires(i1)
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None
    ff = report.proven_facts.functions["zero_reachable_mod"]
    assert len(ff.div_rem_rewrites) == 1
    fact = next(iter(ff.div_rem_rewrites.values()))
    assert fact.select_divisor_nonzero is False

    res = lower_llvm_ir(ir, report.proven_facts)
    assert res.stats.div_rem_rewrites_applied == 1
    assert "lshr i64 %x" in res.ir_text
    assert "%r = sub i64 %x, %p" in res.ir_text
    assert "and i64 %x" not in res.ir_text
    assert "@llvm.assume" not in res.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res.ir_text)


def test_t5_ir_lower_proven_nonzero_select_guard_rewrites_to_and() -> None:
    """When `d != 0` and `d` is pow2 are proven on all paths, floor-mod rewrites to `and`."""
    ir = """\
source_filename = "t5_proven_nonzero_select.mojo"

define dso_local i64 @proven_nonzero_mod(i64 %x, i64 %d) {
  %c1 = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %c1)
  %c2 = icmp sgt i64 %d, 0
  call void @__mover_requires(i1 %c2)
  %dm1 = add i64 %d, -1
  %and_d = and i64 %d, %dm1
  %c3 = icmp eq i64 %and_d, 0
  call void @__mover_requires(i1 %c3)
  %is0 = icmp eq i64 %d, 0
  %d_sel = select i1 %is0, i64 1, i64 %d
  %q = sdiv i64 %x, %d_sel
  %p = mul i64 %q, %d
  %r = sub i64 %x, %p
  ret i64 %r
}

declare void @__mover_requires(i1)
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None
    ff = report.proven_facts.functions["proven_nonzero_mod"]
    assert len(ff.div_rem_rewrites) == 1
    fact = next(iter(ff.div_rem_rewrites.values()))
    assert fact.dynamic_pow2_divisor is True
    assert fact.select_divisor_nonzero is True

    res = lower_llvm_ir(ir, report.proven_facts)
    assert res.stats.div_rem_rewrites_applied == 1
    assert "= add i64 %d_sel, -1" in res.ir_text
    assert "%r = and i64 %x, %_mv_mask_" in res.ir_text
    assert "%r = sub i64 %x, %p" not in res.ir_text
    assert "@llvm.assume" not in res.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res.ir_text)


def test_t5_pipeline_lower_denies_unparsed_comments_under_deny_warnings(tmp_path: Path) -> None:
    """`UNPARSED_COMMENT_CONTRACTS` must NOT be suppressed in `lower_verified`."""
    src = tmp_path / "forgotten_comments.mojo"
    src.write_text(
        "@export('f')\n"
        "@no_inline\n"
        "def f(x: Int) -> Int:\n"
        "    # @requires(x >= 0)\n"
        "    return x // 2\n"
        "\n"
        "def main():\n"
        "    print(f(8))\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.ll"
    res = lower_verified(
        src,
        output=out,
        emit="llvm",
        desugar_comments=False,
        deny_warnings=True,
    )
    assert any(w.kind == "UNPARSED_COMMENT_CONTRACTS" for w in res.verification.warnings)
    assert res.output_paths == []
    assert not out.exists()


def test_t5_cli_lower_gpu_binary_emit_json_error_envelope(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`mover lower --target-accelerator sm_80 --emit exe --json` returns rc=2 + JSON envelope."""
    src = tmp_path / "gpu_stub.mojo"
    src.write_text("def main():\n    pass\n", encoding="utf-8")
    out = tmp_path / "gpu_out"
    rc = cli_main(
        [
            "lower",
            str(src),
            "-o",
            str(out),
            "--target-accelerator",
            "sm_80",
            "--emit",
            "exe",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["passed"] is False
    assert payload["error"]["type"] == "ValueError"
    assert payload["error"]["message"]
    assert not out.exists()


# ---------------------------------------------------------------------------
# 6-13: Prover, Desugar & Hybrid-SMT Adversarial Tests (Challenger 2)
# ---------------------------------------------------------------------------


def test_t5_failed_callee_ensures_not_assumed_by_caller_and_no_facts(tmp_path: Path) -> None:
    """A callee's failed `ensures` must never be assumed by callers, and facts stay empty."""
    src = tmp_path / "failed_callee.mojo"
    src.write_text(
        "from mover import ensures, prove, requires\n"
        "\n"
        "@no_inline\n"
        "def buggy_callee(x: Int) -> Int:\n"
        "    requires(x >= 0)\n"
        "    var r = x - 1\n"
        "    ensures(r >= 0)\n"
        "    return r\n"
        "\n"
        "@export('caller')\n"
        "@no_inline\n"
        'def caller(x: Int) abi("C") -> Int:\n'
        "    requires(x >= 0)\n"
        "    var y = buggy_callee(x)\n"
        "    prove(y >= 0)\n"
        "    return y\n"
        "\n"
        "def main():\n"
        "    pass\n",
        encoding="utf-8",
    )
    report = verify_file(src, collect_facts=True)
    assert not report.ok
    callee_ens = [
        o for o in report.obligations if "buggy_callee" in o.function and o.kind == "ensures"
    ]
    caller_req = [
        o for o in report.obligations if "caller" in o.function and o.kind == "call_requires"
    ]
    caller_prv = [o for o in report.obligations if "caller" in o.function and o.kind == "prove"]
    assert callee_ens and all(o.status == "FAILED" for o in callee_ens)
    assert caller_req and all(o.status == "PROVEN" for o in caller_req)
    assert caller_prv and all(o.status == "FAILED" for o in caller_prv)
    assert report.proven_facts is not None
    assert report.proven_facts.functions == {}


def test_t5_self_and_mutual_recursion_never_circularly_prove_ensures(tmp_path: Path) -> None:
    """Self-recursion and mutual recursion must never circularly prove false `ensures`."""
    src = tmp_path / "recursion_soundness.mojo"
    src.write_text(
        "from mover import ensures, requires\n"
        "\n"
        "@export('circular_rec')\n"
        "@no_inline\n"
        'def circular_rec(n: Int) abi("C") -> Int:\n'
        "    requires(n >= 0)\n"
        "    if n == 0:\n"
        "        var base = 1\n"
        "        ensures(base >= 0)\n"
        "        return base\n"
        "    var r = circular_rec(n - 1) - 1\n"
        "    ensures(r >= 0)\n"
        "    return r\n"
        "\n"
        "@export('ping')\n"
        "@no_inline\n"
        'def ping(n: Int) abi("C") -> Int:\n'
        "    requires(n >= 0)\n"
        "    if n == 0:\n"
        "        var base = 1\n"
        "        ensures(base >= 0)\n"
        "        return base\n"
        "    var r = pong(n - 1) - 1\n"
        "    ensures(r >= 0)\n"
        "    return r\n"
        "\n"
        "@export('pong')\n"
        "@no_inline\n"
        'def pong(n: Int) abi("C") -> Int:\n'
        "    requires(n >= 0)\n"
        "    if n == 0:\n"
        "        var base = 1\n"
        "        ensures(base >= 0)\n"
        "        return base\n"
        "    var r = ping(n - 1) - 1\n"
        "    ensures(r >= 0)\n"
        "    return r\n"
        "\n"
        "def main():\n"
        "    pass\n",
        encoding="utf-8",
    )
    report = verify_file(src)
    assert not report.ok
    for fn_name in ("circular_rec", "ping", "pong"):
        fn_obs = [o for o in report.obligations if fn_name in o.function]
        reqs = [o for o in fn_obs if o.kind == "call_requires"]
        ens = [o for o in fn_obs if o.kind == "ensures"]
        assert reqs and all(o.status == "PROVEN" for o in reqs)
        assert any(o.status == "PROVEN" for o in ens)
        assert any(o.status == "FAILED" for o in ens)


def test_t5_partial_3ptr_disjointness_exports_only_mutually_disjoint_noalias(
    tmp_path: Path,
) -> None:
    """With disjoint(a,b) and disjoint(a,c) but NOT (b,c), only param 0 gets `noalias`."""
    src = tmp_path / "partial_noalias.mojo"
    src.write_text(
        "from mover import requires_disjoint\n"
        "\n"
        "@export('partial_noalias')\n"
        "@no_inline\n"
        "def partial_noalias(\n"
        "    a: Pointer[Float32, MutAnyOrigin],\n"
        "    b: Pointer[Float32, MutAnyOrigin],\n"
        "    c: Pointer[Float32, MutAnyOrigin],\n"
        ') abi("C"):\n'
        "    requires_disjoint(a, b)\n"
        "    requires_disjoint(a, c)\n"
        "    a[] = b[] + c[]\n"
        "\n"
        "def main():\n"
        "    pass\n",
        encoding="utf-8",
    )
    report = verify_file(src, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None
    ff = report.proven_facts.functions["partial_noalias"]
    assert ff.param_noalias == frozenset({0})


def test_t5_div_rem_path_intersection_rejects_negative_branch_and_negative_loop_start(
    tmp_path: Path,
) -> None:
    """Mixed-sign branches and negative-start loops must export empty `div_rem_rewrites`."""
    src = tmp_path / "div_rem_neg_paths.mojo"
    src.write_text(
        "from mover import requires\n"
        "\n"
        "@export('branch_div')\n"
        "@no_inline\n"
        'def branch_div(x: Int, flag: Bool) abi("C") -> Int:\n'
        "    requires(x >= 0)\n"
        "    var v = x if flag else -x\n"
        "    return v // 8\n"
        "\n"
        "@export('loop_neg_div')\n"
        "@no_inline\n"
        'def loop_neg_div(n: Int) abi("C") -> Int:\n'
        "    requires(n >= 0 and n <= 100)\n"
        "    var acc = 0\n"
        "    var i = -4\n"
        "    while i < n:\n"
        "        acc += i // 4\n"
        "        i += 4\n"
        "    return acc\n"
        "\n"
        "def main():\n"
        "    pass\n",
        encoding="utf-8",
    )
    report = verify_file(src, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None
    assert report.proven_facts.functions["branch_div"].div_rem_rewrites == {}
    assert report.proven_facts.functions["loop_neg_div"].div_rem_rewrites == {}


def test_t5_int64_min_div_neg_one_never_falsely_proves(tmp_path: Path) -> None:
    """`a < 0 and b < 0 => a // b >= 0` is false at `a = INT64_MIN, b = -1`."""
    src = tmp_path / "intmin_div.mojo"
    src.write_text(
        "from mover import prove, requires\n"
        "\n"
        "@export('intmin_div')\n"
        "@no_inline\n"
        'def intmin_div(a: Int, b: Int) abi("C") -> Int:\n'
        "    requires(b != 0)\n"
        "    var q = a // b\n"
        "    if a < 0 and b < 0:\n"
        "        prove(q >= 0)\n"
        "    return q\n"
        "\n"
        "def main():\n"
        "    pass\n",
        encoding="utf-8",
    )
    report = verify_file(src)
    assert not report.ok
    prvs = [o for o in report.obligations if "intmin_div" in o.function and o.kind == "prove"]
    assert prvs
    for ob in prvs:
        assert ob.status in ("FAILED", "UNKNOWN")
        if ob.status == "UNKNOWN":
            assert ob.unknown_reason == "overflow_unguarded"
            assert ob.hint


def test_t5_zero_length_disjoint_slice_suppresses_alias_scope_fact(tmp_path: Path) -> None:
    """Zero-length disjoint slices must NOT emit `DisjointSliceScopeFact` metadata."""
    src = tmp_path / "zero_slice.mojo"
    src.write_text(
        "from mover import requires, requires_disjoint_slices\n"
        "\n"
        "@export('zero_slice')\n"
        "@no_inline\n"
        'def zero_slice(buf: Span[Float32, MutAnyOrigin], n: Int) abi("C") -> Float32:\n'
        "    requires(n >= 8)\n"
        "    var a = Span[Float32, MutAnyOrigin](unsafe_ptr=buf.unsafe_ptr(), length=0)\n"
        "    var b = Span[Float32, MutAnyOrigin](\n"
        "        unsafe_ptr=buf.unsafe_ptr().unsafe_offset(4), length=4\n"
        "    )\n"
        "    requires_disjoint_slices(a, b)\n"
        "    b.unsafe_ptr()[0] = 1.0\n"
        "    return b.unsafe_ptr()[0]\n"
        "\n"
        "def main():\n"
        "    pass\n",
        encoding="utf-8",
    )
    report = verify_file(src, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None
    ff = report.proven_facts.functions["zero_slice"]
    assert ff.disjoint_slice_scopes == ()


def test_t5_desugar_ensures_isolates_nested_def_and_preserves_attr_result() -> None:
    """`# @ensures` must leave nested `def` returns untouched and preserve `obj.result`."""
    src = (
        "# @ensures result >= 0 and obj.result >= 0\n"
        "def outer(x: Int) -> Int:\n"
        "    def inner(y: Int) -> Int:\n"
        "        return y - 10\n"
        "    if x > 0:\n"
        "        return x\n"
        "    return inner(x) + 10\n"
    )
    res = desugar_mojo_source(src, "nested_ensures.mojo")
    text = res.source
    assert "        return y - 10\n" in text
    assert text.count("ensures(__mover_result >= 0 and obj.result >= 0)") == 2
    assert "obj.__mover_result" not in text


def test_t5_smt_hybrid_unguarded_unsigned_div_shift_mask_unknown_reasons() -> None:
    """Verify exact `(status, unknown_reason)` for unguarded unsigned/div/shift/mask goals."""
    x = z3.BitVec("x", 64)
    y = z3.BitVec("y", 64)
    z = z3.BitVec("z", 64)
    z0 = z3.BitVecVal(0, 64)
    z10 = z3.BitVecVal(10, 64)

    # 1. Unguarded unsigned comparison `ULT(x * y, z)` (z not proven >= 0).
    st1, rsn1 = try_prove_bv_via_guarded_int_detailed(
        [x >= z0, x <= z10, y >= z0, y <= z10],
        z3.ULT(x * y, z),
    )
    assert (st1, rsn1) == ("UNKNOWN", "overflow_unguarded")

    # 2. Symbolic division where divisor y can be 0 (`y >= 0`, not `y >= 1`).
    st2, rsn2 = try_prove_bv_via_guarded_int_detailed(
        [x >= z0, y >= z0],
        (x / y) >= z0,
    )
    assert (st2, rsn2) == ("UNKNOWN", "overflow_unguarded")

    # 3. Sign-bit left shift `x << 63` (unsupported in guarded Int translation).
    st3, rsn3 = try_prove_bv_via_guarded_int_detailed(
        [x >= z0, x <= z10],
        (x << z3.BitVecVal(63, 64)) >= z0,
    )
    assert (st3, rsn3) == ("UNKNOWN", "unsupported_int_op")

    # 4. Non-pow2-minus-1 bitmask `x & 6` (unsupported in guarded Int translation).
    st4, rsn4 = try_prove_bv_via_guarded_int_detailed(
        [x >= z0],
        (x & z3.BitVecVal(6, 64)) >= z0,
    )
    assert (st4, rsn4) == ("UNKNOWN", "unsupported_int_op")


# ---------------------------------------------------------------------------
# Phase 4 Lowering, Float Analysis & Shared-Memory Prover Adversarial Tests
# ---------------------------------------------------------------------------


def test_t5_fp_conditional_disjoint_does_not_leak_across_branches() -> None:
    """An `axiom_disjoint` in `then` must NOT prevent aliasing-store invalidation in `else`."""
    ir = """\
source_filename = "t5_fp_cond_disjoint.mojo"

define float @cond_disjoint_fp(ptr %a, ptr %b, i1 %flag) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %a)
  br i1 %flag, label %then, label %else

then:
  call void @__mover_axiom_disjoint_hex_74657374(ptr %a, ptr %b)
  ret float 1.000000e+00

else:
  store float 0x7FF8000000000000, ptr %b, align 4
  %v = load float, ptr %a, align 4
  call void @__mover_prove_isfinite(float %v)
  %r = fadd float %v, 1.000000e+00
  ret float %r
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_axiom_disjoint_hex_74657374(ptr, ptr)
declare void @__mover_prove_isfinite(float)
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod, collect_facts=True)
    assert not report.ok
    prvs = [o for o in report.obligations if "cond_disjoint_fp" in o.function and o.kind == "prove"]
    assert len(prvs) == 1
    assert prvs[0].status == "FAILED"
    assert report.proven_facts is not None
    assert report.proven_facts.functions == {}


def test_t5_fp_mixed_width_store_type_punning_invalidates_ptr_env() -> None:
    """Mixed-width FP store type-punning (`store double` into `float*`) invalidates `ptr_env`."""
    # Case A: `store double` (finite) into possibly-aliasing `%b`, then `load float` from `%a`.
    ir_store_then_load = """\
source_filename = "t5_fp_type_pun_a.mojo"

define float @pun_store_double_load_float(ptr %a, ptr %b) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %a)
  store double 0x7FEFFFFFFFFFFFFF, ptr %b, align 8
  %v = load float, ptr %a, align 4
  call void @__mover_prove_isfinite(float %v)
  %r = fadd float %v, 1.000000e+00
  ret float %r
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(float)
"""
    rep_a = verify_module(parse_llvm_ir(ir_store_then_load), collect_facts=True)
    assert not rep_a.ok
    prvs_a = [o for o in rep_a.obligations if o.kind == "prove"]
    assert len(prvs_a) == 1
    assert prvs_a[0].status == "FAILED"
    assert rep_a.proven_facts is not None
    assert rep_a.proven_facts.functions == {}

    # Case B: `load float` first, then `store double` into possibly-aliasing `%b`.
    ir_load_then_store = """\
source_filename = "t5_fp_type_pun_b.mojo"

define float @pun_load_float_store_double(ptr %a, ptr %b) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %a)
  %v0 = load float, ptr %a, align 4
  store double 0x7FEFFFFFFFFFFFFF, ptr %b, align 8
  %v1 = load float, ptr %a, align 4
  call void @__mover_prove_isfinite(float %v1)
  %r = fadd float %v0, %v1
  ret float %r
}

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(float)
"""
    rep_b = verify_module(parse_llvm_ir(ir_load_then_store), collect_facts=True)
    assert not rep_b.ok
    prvs_b = [o for o in rep_b.obligations if o.kind == "prove"]
    assert len(prvs_b) == 1
    assert prvs_b[0].status == "FAILED"
    assert rep_b.proven_facts is not None
    assert rep_b.proven_facts.functions == {}


def test_t5_addrspace3_external_dynamic_smem_globals_not_falsely_disjoint() -> None:
    """Two `external addrspace(3) global` dynamic smem arrays alias offset 0 in NVPTX."""
    ir_as1 = """\
source_filename = "t5_dyn_smem_vs_as1.mojo"
target triple = "nvptx64-nvidia-cuda"

@dyn_smem_a = external addrspace(3) global [0 x float], align 16

define void @dyn_smem_vs_global_as1(ptr addrspace(1) %g) {
entry:
  call void @__mover_prove_disjoint(ptr addrspace(3) @dyn_smem_a, ptr addrspace(1) %g)
  ret void
}

declare void @__mover_prove_disjoint(ptr addrspace(3), ptr addrspace(1))
"""
    ir_same = """\
source_filename = "t5_dyn_smem_alias.mojo"
target triple = "nvptx64-nvidia-cuda"

@dyn_smem_a = external addrspace(3) global [0 x float], align 16
@dyn_smem_b = external addrspace(3) global [0 x float], align 16

define void @dyn_smem_vs_dyn_smem() {
entry:
  call void @__mover_prove_disjoint(ptr addrspace(3) @dyn_smem_a, ptr addrspace(3) @dyn_smem_b)
  ret void
}

declare void @__mover_prove_disjoint(ptr addrspace(3), ptr addrspace(3))
"""
    rep_same = verify_module(parse_llvm_ir(ir_same), collect_facts=True)
    assert not rep_same.ok
    assert len(rep_same.obligations) == 1
    assert rep_same.obligations[0].status == "FAILED"

    rep_as1 = verify_module(parse_llvm_ir(ir_as1), collect_facts=True)
    assert rep_as1.ok
    assert len(rep_as1.obligations) == 1
    assert rep_as1.obligations[0].status == "PROVEN"


def test_t5_addrspace3_two_params_not_disjoint_and_window_align_capped_at_4096() -> None:
    """Two `ptr addrspace(3)` params may alias; generic cast alignment caps at 4096 bytes."""
    ir = """\
source_filename = "t5_as3_align_cap.mojo"
target triple = "nvptx64-nvidia-cuda"

@smem_8k = internal addrspace(3) global [2048 x float] undef, align 8192

define void @as3_two_params(ptr addrspace(3) %s1, ptr addrspace(3) %s2) {
entry:
  call void @__mover_prove_disjoint(ptr addrspace(3) %s1, ptr addrspace(3) %s2)
  ret void
}

define void @as3_window_align_cap() {
entry:
  %gen = addrspacecast ptr addrspace(3) @smem_8k to ptr
  call void @__mover_prove_aligned(ptr %gen, i64 4096)
  call void @__mover_prove_aligned(ptr %gen, i64 8192)
  ret void
}

declare void @__mover_prove_disjoint(ptr addrspace(3), ptr addrspace(3))
declare void @__mover_prove_aligned(ptr, i64)
"""
    report = verify_module(parse_llvm_ir(ir), collect_facts=True)
    assert not report.ok
    disj_obs = [o for o in report.obligations if "as3_two_params" in o.function]
    assert len(disj_obs) == 1
    assert disj_obs[0].status == "FAILED"
    align_obs = [o for o in report.obligations if "as3_window_align_cap" in o.function]
    assert len(align_obs) == 2
    assert align_obs[0].status == "PROVEN"
    assert align_obs[1].status == "FAILED"


def test_t5_fp_loop_carried_phi_and_aliasing_store_invalidation() -> None:
    """A backedge aliasing NaN store must invalidate `ptr_env` across loop iterations."""
    ir = """\
source_filename = "t5_loop_fp_phi.mojo"

define float @loop_fp_invalidation(ptr %buf, i64 %n) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %buf)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi float [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %gep = getelementptr inbounds float, ptr %buf, i64 %i
  %v = load float, ptr %gep, align 4
  %acc.next = fadd float %acc, %v
  %bad = fdiv float 0.000000e+00, 0.000000e+00
  store float %bad, ptr %gep, align 4
  %i.next = add i64 %i, 1
  %cond = icmp slt i64 %i.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret float %acc.next
}

declare void @__mover_requires_isfinite_ptr(ptr)
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None
    ff = report.proven_facts.functions["loop_fp_invalidation"]
    assert ff.fp_fast_math_flags == {}
    assert len(ff.loop_backedge_lines) == 1

    res = lower_llvm_ir(ir, report.proven_facts, loop_unroll="disable")
    assert res.stats.fp_fast_math_added == 0
    assert res.stats.loop_unroll_hints_added == 1
    assert "llvm.loop.unroll.disable" in res.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res.ir_text)


def test_t5_fp_fsub_pos_no_nan_and_select_mixed_top_never_emit_fmf() -> None:
    """`fsub(POS_NO_NAN, POS_NO_NAN)` (+Inf - +Inf = NaN) and `select(finite, TOP)` emit no FMF."""
    ir = """\
source_filename = "t5_fsub_select_fmf.mojo"

define float @fsub_pos_inf_and_select_top(float %x, float %y, float %unk, i1 %cond) {
entry:
  %cx = fcmp ogt float %x, 0.000000e+00
  call void @__mover_requires(i1 %cx)
  %cy = fcmp ogt float %y, 0.000000e+00
  call void @__mover_requires(i1 %cy)
  %diff = fsub float %x, %y
  %sel = select i1 %cond, float 1.000000e+00, float %unk
  %out = fadd float %diff, %sel
  ret float %out
}

declare void @__mover_requires(i1)
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None
    ff = report.proven_facts.functions["fsub_pos_inf_and_select_top"]
    assert ff.fp_fast_math_flags == {}

    res = lower_llvm_ir(ir, report.proven_facts)
    assert res.stats.fp_fast_math_added == 0
    assert "nnan" not in res.ir_text
    assert "ninf" not in res.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res.ir_text)


def test_t5_ir_lower_gpu_mcpu_isolation_with_loop_unroll_duplicate_guard() -> None:
    """Host `--mcpu` must never overwrite GPU target attrs, and `!llvm.loop` is never duplicated."""
    ir = """\
source_filename = "t5_gpu_mcpu_unroll.mojo"
target triple = "nvptx64-nvidia-cuda"

define void @gpu_two_loops(i64 %n) #0 {
entry:
  br label %loop1

loop1:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop1 ]
  %i.next = add i64 %i, 1
  %c1 = icmp slt i64 %i.next, %n
  br i1 %c1, label %loop1, label %loop2, !llvm.loop !0

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j.next, %loop2 ]
  %j.next = add i64 %j, 1
  %c2 = icmp slt i64 %j.next, %n
  br i1 %c2, label %loop2, label %exit

exit:
  ret void
}

attributes #0 = { "target-cpu"="sm_80" "target-features"="+ptx80,+sm_80" }
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.count", i32 2}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod, collect_facts=True)
    assert report.ok
    assert report.proven_facts is not None

    res = lower_llvm_ir(ir, report.proven_facts, mcpu="x86-64-v3", loop_unroll="disable")
    assert '"target-cpu"="sm_80"' in res.ir_text
    assert '"target-features"="+ptx80,+sm_80"' in res.ir_text
    assert "x86-64-v3" not in res.ir_text
    assert res.stats.loop_unroll_hints_added == 1
    assert "llvm.loop.unroll.disable" in res.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res.ir_text)


# ---------------------------------------------------------------------------
# Phase 4 Adversarial Tests: `mover suggest`, CLI Flags & MAX GPU Kernels
# ---------------------------------------------------------------------------


def test_t5_suggest_fp_existing_contracts_prove_vs_stronger_requires() -> None:
    """`prove_isfinite` must NOT suppress `requires_isfinite`; `positive`/`nonneg` MUST."""
    from mover.suggest import suggest_contracts_for_module

    # Case A: failing `prove_isfinite(x)` is an obligation, NOT an existing precondition.
    ir_prove = """\
source_filename = "t5_suggest_fp_prove.mojo"
declare void @__mover_prove_isfinite(float)

define i1 @f_prove(float %x) {
entry:
  call void @__mover_prove_isfinite(float %x)
  %c = fcmp ogt float %x, 0.0
  ret i1 %c
}
"""
    mod_a = parse_llvm_ir(ir_prove, target_source="t5_suggest_fp_prove.mojo")
    rep_a = verify_module(mod_a, collect_facts=True)
    assert not rep_a.ok
    srep_a = suggest_contracts_for_module(
        mod_a, source_file="t5_suggest_fp_prove.mojo", report=rep_a
    )
    contracts_a = {s.contract_mojo for s in srep_a.suggestions if s.category == "float_math"}
    assert "requires_isfinite(x)" in contracts_a

    # Case B: `requires_positive(eps)` and `requires_nonneg(bias)` strictly imply `isfinite`.
    ir_stronger = """\
source_filename = "t5_suggest_fp_stronger.mojo"
declare void @__mover_requires_positive(float)
declare void @__mover_requires_nonneg(float)

define i1 @f_stronger(float %eps, float %bias, float %y) {
entry:
  call void @__mover_requires_positive(float %eps)
  call void @__mover_requires_nonneg(float %bias)
  %c1 = fcmp ogt float %eps, %y
  %c2 = fcmp ogt float %bias, %y
  %r = and i1 %c1, %c2
  ret i1 %r
}
"""
    mod_b = parse_llvm_ir(ir_stronger, target_source="t5_suggest_fp_stronger.mojo")
    rep_b = verify_module(mod_b, collect_facts=True)
    assert rep_b.ok
    srep_b = suggest_contracts_for_module(
        mod_b, source_file="t5_suggest_fp_stronger.mojo", report=rep_b
    )
    contracts_b = {s.contract_mojo for s in srep_b.suggestions if s.category == "float_math"}
    assert "requires_isfinite(eps)" not in contracts_b
    assert "requires_isfinite(bias)" not in contracts_b
    assert "requires_isfinite(y)" in contracts_b


def test_t5_suggest_aliasing_skips_noalias_other_param_and_ignores_prove_disjoint() -> None:
    """Detector 4 skips `o_idx in param_noalias` and ignores `prove_disjoint`."""
    from mover.prover import ProvenFunctionFacts, ProvenModuleFacts, VerificationReport
    from mover.suggest import suggest_contracts_for_module
    from mover.vir import (
        PTR_TYPE,
        VOID_TYPE,
        BasicBlock,
        Operand,
        Param,
        PtrContractInst,
        RetTerm,
        UnknownInst,
        VIRFunction,
        VIRModule,
        VIRType,
    )

    f32_ty = VIRType(kind="float", bits=32, raw="float")
    fn = VIRFunction(
        name="@alias_asym",
        display_name="alias_asym",
        params=[
            Param(name="%a", ty=PTR_TYPE),
            Param(name="%b", ty=PTR_TYPE),
            Param(name="%c", ty=PTR_TYPE),
        ],
        ret_ty=VOID_TYPE,
        is_user_defined=True,
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    # Failed `prove_disjoint(b, c)` must NOT suppress `requires_disjoint(b, c)`
                    PtrContractInst(
                        kind="prove_disjoint",
                        ptr_a=Operand(var="%b", ty=PTR_TYPE),
                        ptr_b=Operand(var="%c", ty=PTR_TYPE),
                        ir_line=10,
                    ),
                    UnknownInst(
                        dest="%v",
                        ty=f32_ty,
                        raw="  %v = load float, ptr %a, align 4",
                        ir_line=11,
                    ),
                    UnknownInst(
                        dest=None,
                        ty=VOID_TYPE,
                        raw="  store float %v, ptr %b, align 4",
                        ir_line=12,
                    ),
                ],
                terminator=RetTerm(),
            )
        ],
    )
    mod = VIRModule(source_file="t5_alias_asym.mojo", functions={"@alias_asym": fn})
    proven = ProvenModuleFacts(
        functions={
            "@alias_asym": ProvenFunctionFacts(
                linkage_name="@alias_asym",
                display_name="alias_asym",
                param_noalias=frozenset({0}),  # `a` is already proven noalias wrt `b` and `c`
            )
        }
    )
    rep = VerificationReport(source_file="t5_alias_asym.mojo", proven_facts=proven)
    srep = suggest_contracts_for_module(mod, source_file="t5_alias_asym.mojo", report=rep)
    alias_contracts = {s.contract_mojo for s in srep.suggestions if s.category == "aliasing"}
    assert "requires_disjoint(b, a)" not in alias_contracts
    assert "requires_disjoint(b, c)" in alias_contracts


def test_t5_suggest_strict_read_only_and_zero_axioms_on_phase4_moe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`mover suggest` on stripped Phase 4 MoE emits zero axioms and zero side-effect files."""
    import importlib.util
    import os
    import re

    if importlib.util.find_spec("max") is None:
        pytest.skip("Modular `max` package not installed")

    moe_orig = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "max_kernels"
        / "max_gpu_moe_routing.mojo"
    )
    stripped_dir = tmp_path / "src_dir"
    stripped_dir.mkdir()
    stripped = stripped_dir / "moe_stripped.mojo"
    stripped_body = (
        "\n".join(
            ln
            for ln in moe_orig.read_text(encoding="utf-8").splitlines()
            if not re.match(r"^\s*#\s*@", ln)
        )
        + "\n"
    )
    stripped.write_text(stripped_body, encoding="utf-8")
    before_stat = os.stat(stripped)

    clean_cwd = tmp_path / "clean_cwd"
    clean_cwd.mkdir()
    monkeypatch.chdir(clean_cwd)

    rc = cli_main(["suggest", str(stripped), "--target-accelerator", "sm_80", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["functions_scanned"] >= 1
    assert len(payload["suggestions"]) >= 4
    for s in payload["suggestions"]:
        assert "axiom" not in s["contract_mojo"].lower()
        assert "axiom" not in s["contract_comment"].lower()
        assert s["contract_mojo"].startswith("requires")

    # Strict read-only checks: source untouched, zero files/caches created in src_dir or CWD.
    assert os.stat(stripped).st_mtime_ns == before_stat.st_mtime_ns
    assert stripped.read_text(encoding="utf-8") == stripped_body
    assert list(stripped_dir.iterdir()) == [stripped]
    assert list(clean_cwd.iterdir()) == []


def test_t5_cli_lower_and_diff_fail_closed_on_invalid_mcpu_and_loop_unroll(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invalid `--mcpu`/`--loop-unroll` fail closed with rc=2, ValueError JSON, and no output."""
    src = tmp_path / "stub.mojo"
    src.write_text("def main():\n    pass\n", encoding="utf-8")
    out_ll = tmp_path / "should_not_exist.ll"

    invalid_cases = [
        ["lower", str(src), "-o", str(out_ll), "--mcpu=", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--mcpu=help", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--mcpu=-O3", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--mcpu=native;rm", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--mcpu=totally_fake_cpu_999", "--json"],
        ["diff", str(src), "--lower", "--mcpu=totally_fake_cpu_999", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--loop-unroll=", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--loop-unroll=0", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--loop-unroll=-2", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--loop-unroll=1.5", "--json"],
        ["lower", str(src), "-o", str(out_ll), "--loop-unroll=all", "--json"],
        ["diff", str(src), "--loop-unroll=0", "--json"],
    ]
    for argv in invalid_cases:
        rc = cli_main(argv)
        payload = json.loads(capsys.readouterr().out)
        assert rc == 2, f"Expected rc=2 for {argv}, got {rc}"
        assert payload["ok"] is False
        assert payload["passed"] is False
        assert payload["error"]["type"] == "ValueError"
        assert not out_ll.exists()


def test_t5_phase4_max_gpu_kernels_sound_facts_and_forbid_axioms_gate(tmp_path: Path) -> None:
    """Phase 4 MAX GPU kernels keep sound `noalias`/`fmf` and honor `--forbid-axioms`."""
    import importlib.util

    if importlib.util.find_spec("max") is None:
        pytest.skip("Modular `max` package not installed")

    max_dir = Path(__file__).resolve().parents[1] / "benchmarks" / "max_kernels"

    # 1. Quantized MatMul: `out_ptr` is NOT declared disjoint from weight buffers
    #    -> empty `param_noalias`, and no `requires_isfinite` -> empty `fp_fast_math_flags`.
    q_rep = verify_file(
        max_dir / "max_gpu_quant_matmul.mojo",
        desugar_comments=True,
        target_accelerator="sm_80",
        collect_facts=True,
        cache_dir=tmp_path / "cache_q",
    )
    assert q_rep.ok, q_rep.format_text()
    assert q_rep.proven_facts is not None
    for ff in q_rep.proven_facts.functions.values():
        if ff.display_name in ("main", "__mojo_main_prototype"):
            continue
        assert ff.param_noalias == frozenset(), f"Unsound noalias on {ff.display_name}"
        assert ff.fp_fast_math_flags == {}, f"Unsound FMF without isfinite on {ff.display_name}"

    # 2. MoE Routing: contains router `# @axiom(...)` -> `--forbid-axioms` refuses to emit PTX.
    moe_out = tmp_path / "moe_forbidden.ptx"
    moe_low = lower_verified(
        max_dir / "max_gpu_moe_routing.mojo",
        moe_out,
        emit="asm",
        desugar_comments=True,
        target_accelerator="sm_80",
        forbid_axioms=True,
        cache_dir=tmp_path / "cache_m",
    )
    assert moe_low.verification.ok
    assert not moe_low.verification.passes_policy(forbid_axioms=True)
    assert moe_low.output_paths == []
    assert not moe_out.exists()
