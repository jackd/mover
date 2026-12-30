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
from mover.multiversion import multiversion_file
from mover.pipeline import lower_verified, verify_file
from mover.prover import verify_module
from mover.smt_hybrid import try_prove_bv_via_guarded_int_detailed
from mover.tune import TuneVariantMetrics, rank_tune_variants, tune_file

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


# ---------------------------------------------------------------------------
# Phase 5 (F19-F28) White-Box Adversarial Regression & Coverage-Gap Suite
# ---------------------------------------------------------------------------


def test_t5_f19_bug_a1_2d_tid_x_div32_without_aligned_bdimx_fails() -> None:
    """BUG-A1: In 2D/3D CTAs without `bdim.x % 32 == 0`, `tid.x // 32` is NOT warp-uniform."""
    ir_2d_unaligned = """\
source_filename = "t5_f19_2d_tx_div32.mojo"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare void @llvm.nvvm.bar.warp.sync(i32)

define ptx_kernel void @k2d_warp_div_tx_div32() {
entry:
  %tx = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ty = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %w = udiv i32 %tx, 32
  %c = icmp eq i32 %w, 0
  br i1 %c, label %then, label %done

then:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  br label %done

done:
  ret void
}
"""
    rep_2d = verify_module(parse_llvm_ir(ir_2d_unaligned))
    assert not rep_2d.ok
    div_obs = [o for o in rep_2d.obligations if o.kind == "divergent_barrier"]
    assert len(div_obs) == 1
    assert div_obs[0].status == "FAILED"
    assert "DIVERGENT_BARRIER" in div_obs[0].detail

    # 1D kernel (no Y/Z sregs) still sanitizes `tid.x // 32` as warp-uniform.
    ir_1d = """\
source_filename = "t5_f19_1d_tx_div32.mojo"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.bar.warp.sync(i32)

define ptx_kernel void @k1d_warp_uniform_tx_div32() {
entry:
  %tx = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %w = udiv i32 %tx, 32
  %c = icmp eq i32 %w, 0
  br i1 %c, label %then, label %done

then:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  br label %done

done:
  ret void
}
"""
    rep_1d = verify_module(parse_llvm_ir(ir_1d))
    assert rep_1d.ok
    assert not [o for o in rep_1d.obligations if o.kind == "divergent_barrier"]

    # 2D kernel WITH unconditional `requires(bdim.x % 32 == 0)` is warp-uniform.
    ir_2d_aligned = """\
source_filename = "t5_f19_2d_tx_div32_aligned.mojo"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare void @llvm.nvvm.bar.warp.sync(i32)
declare void @__mover_requires(i1)

define ptx_kernel void @k2d_warp_uniform_aligned() {
entry:
  %bx = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %rem = urem i32 %bx, 32
  %aligned = icmp eq i32 %rem, 0
  call void @__mover_requires(i1 %aligned)
  %tx = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ty = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %w = udiv i32 %tx, 32
  %c = icmp eq i32 %w, 0
  br i1 %c, label %then, label %done

then:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  br label %done

done:
  ret void
}
"""
    rep_aligned = verify_module(parse_llvm_ir(ir_2d_aligned))
    assert rep_aligned.ok
    assert not [o for o in rep_aligned.obligations if o.kind == "divergent_barrier"]


def test_t5_f19_bug_a2_cond_req_bdimx_does_not_leak_to_sibling_branch() -> None:
    """BUG-A2: Conditional `requires(bdim.x % 32 == 0)` must NOT leak into sibling branches."""
    ir = """\
source_filename = "t5_f19_cond_req_bdimx.mojo"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare void @llvm.nvvm.bar.warp.sync(i32)
declare void @__mover_requires(i1)

define ptx_kernel void @k2d_cond_req_bdimx(i1 %mode) {
entry:
  %ty = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %bx = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br i1 %mode, label %mode_true, label %mode_false

mode_true:
  %rem = urem i32 %bx, 32
  %aligned = icmp eq i32 %rem, 0
  call void @__mover_requires(i1 %aligned)
  br label %exit

mode_false:
  %cy = icmp eq i32 %ty, 0
  br i1 %cy, label %sync_blk, label %exit

sync_blk:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  br label %exit

exit:
  ret void
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    assert not rep.ok
    div_obs = [o for o in rep.obligations if o.kind == "divergent_barrier"]
    assert len(div_obs) == 1
    assert div_obs[0].status == "FAILED"
    assert "DIVERGENT_BARRIER" in div_obs[0].detail


def test_t5_f19_gap_a4_divergent_loop_barrier_vs_post_loop_reconvergence() -> None:
    """Gap A4: Barrier inside divergent loop fails; uniform barrier after reconvergence passes."""
    ir_div_loop = """\
source_filename = "t5_f19_div_loop.mojo"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)

define ptx_kernel void @div_loop_barrier() {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %i.next, %body ]
  %cond = icmp slt i32 %i, %tid
  br i1 %cond, label %body, label %exit

body:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %i.next = add i32 %i, 1
  br label %header

exit:
  ret void
}
"""
    rep_div = verify_module(parse_llvm_ir(ir_div_loop))
    assert not rep_div.ok
    div_obs = [o for o in rep_div.obligations if o.kind == "divergent_barrier"]
    assert len(div_obs) == 1
    assert div_obs[0].status == "FAILED"

    ir_reconverged = """\
source_filename = "t5_f19_post_loop_uniform.mojo"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)

define ptx_kernel void @uniform_barrier_after_div_loop(i1 %uflag) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %i.next, %body ]
  %cond = icmp slt i32 %i, %tid
  br i1 %cond, label %body, label %after

body:
  %i.next = add i32 %i, 1
  br label %header

after:
  br i1 %uflag, label %sync_blk, label %done

sync_blk:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  br label %done

done:
  ret void
}
"""
    rep_ok = verify_module(parse_llvm_ir(ir_reconverged))
    assert rep_ok.ok
    assert not [o for o in rep_ok.obligations if o.kind == "divergent_barrier"]


def test_t5_f20_gap_a5_multibank_8b_16b_broadcast_and_unaligned_smem() -> None:
    """Gap A5: 8B/16B multi-bank transactions, broadcast, and unaligned `addrspace(3)` base."""
    ir = """\
source_filename = "t5_f20_multibank.mojo"
target triple = "nvptx64-nvidia-cuda"

@smem = internal addrspace(3) global [1024 x i8] undef, align 128

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove_bank_conflict_free_as3(ptr addrspace(3), i64, i64, i64)

define ptx_kernel void @ok_8b_stride8() {
entry:
  %t32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %t32 to i64
  %off = mul i64 %t, 8
  %p = getelementptr i8, ptr addrspace(3) @smem, i64 %off
  call void @__mover_prove_bank_conflict_free_as3(ptr addrspace(3) %p, i64 8, i64 32, i64 32)
  ret void
}

define ptx_kernel void @bad_8b_stride16() {
entry:
  %t32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %t32 to i64
  %off = mul i64 %t, 16
  %p = getelementptr i8, ptr addrspace(3) @smem, i64 %off
  call void @__mover_prove_bank_conflict_free_as3(ptr addrspace(3) %p, i64 8, i64 32, i64 32)
  ret void
}

define ptx_kernel void @ok_16b_stride16() {
entry:
  %t32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %t32 to i64
  %off = mul i64 %t, 16
  %p = getelementptr i8, ptr addrspace(3) @smem, i64 %off
  call void @__mover_prove_bank_conflict_free_as3(ptr addrspace(3) %p, i64 16, i64 32, i64 32)
  ret void
}

define ptx_kernel void @bad_16b_wrap4() {
entry:
  %t32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %t32 to i64
  %m = and i64 %t, 3
  %off = mul i64 %m, 16
  %p = getelementptr i8, ptr addrspace(3) @smem, i64 %off
  call void @__mover_prove_bank_conflict_free_as3(ptr addrspace(3) %p, i64 16, i64 32, i64 32)
  ret void
}

define ptx_kernel void @broadcast_conservative_fail() {
entry:
  %t32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %p = getelementptr i8, ptr addrspace(3) @smem, i64 0
  call void @__mover_prove_bank_conflict_free_as3(ptr addrspace(3) %p, i64 4, i64 32, i64 32)
  ret void
}

define ptx_kernel void @unaligned_smem_param(ptr addrspace(3) %base) {
entry:
  %t32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %t = zext i32 %t32 to i64
  %off = mul i64 %t, 4
  %p = getelementptr i8, ptr addrspace(3) %base, i64 %off
  call void @__mover_prove_bank_conflict_free_as3(ptr addrspace(3) %p, i64 4, i64 32, i64 32)
  ret void
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    by_fn = {o.function: o for o in rep.obligations}

    assert by_fn["ok_8b_stride8"].status == "PROVEN"
    assert by_fn["ok_16b_stride16"].status == "PROVEN"

    b8 = by_fn["bad_8b_stride16"]
    assert b8.status == "FAILED"
    assert {"tid1", "tid2", "bank"} <= set(b8.counterexample)
    assert b8.counterexample["tid2"] - b8.counterexample["tid1"] == 8

    b16 = by_fn["bad_16b_wrap4"]
    assert b16.status == "FAILED"
    assert {"tid1", "tid2", "bank"} <= set(b16.counterexample)
    assert b16.counterexample["tid1"] < b16.counterexample["tid2"]

    assert by_fn["broadcast_conservative_fail"].status == "FAILED"
    assert by_fn["unaligned_smem_param"].status == "FAILED"


def test_t5_f21_gap_a6_ping_pong_smem_disjoint_slice_boundaries() -> None:
    """Gap A6: Ping-pong `addrspace(3)` disjoint-slice 1B overlap, adjacency, negative, overflow."""
    disj_sig = "ptr addrspace(3), i64, i64, ptr addrspace(3), i64, i64"
    ir = (
        'source_filename = "t5_f21_ping_pong_bounds.mojo"\n'
        'target triple = "nvptx64-nvidia-cuda"\n\n'
        "@smem = internal addrspace(3) global [256 x i8] undef, align 128\n\n"
        f"declare void @__mover_prove_disjoint_slices_as3({disj_sig})\n\n"
        "define ptx_kernel void @overlap_1byte() {\n"
        "entry:\n"
        "  %a = getelementptr i8, ptr addrspace(3) @smem, i64 0\n"
        "  %b = getelementptr i8, ptr addrspace(3) @smem, i64 63\n"
        "  call void @__mover_prove_disjoint_slices_as3("
        "ptr addrspace(3) %a, i64 16, i64 4, ptr addrspace(3) %b, i64 16, i64 4)\n"
        "  ret void\n"
        "}\n\n"
        "define ptx_kernel void @exact_adjacent() {\n"
        "entry:\n"
        "  %a = getelementptr i8, ptr addrspace(3) @smem, i64 0\n"
        "  %b = getelementptr i8, ptr addrspace(3) @smem, i64 64\n"
        "  call void @__mover_prove_disjoint_slices_as3("
        "ptr addrspace(3) %a, i64 16, i64 4, ptr addrspace(3) %b, i64 16, i64 4)\n"
        "  ret void\n"
        "}\n\n"
        "define ptx_kernel void @negative_len() {\n"
        "entry:\n"
        "  %a = getelementptr i8, ptr addrspace(3) @smem, i64 0\n"
        "  %b = getelementptr i8, ptr addrspace(3) @smem, i64 64\n"
        "  call void @__mover_prove_disjoint_slices_as3("
        "ptr addrspace(3) %a, i64 -1, i64 4, ptr addrspace(3) %b, i64 16, i64 4)\n"
        "  ret void\n"
        "}\n\n"
        "define ptx_kernel void @overflow_len() {\n"
        "entry:\n"
        "  %a = getelementptr i8, ptr addrspace(3) @smem, i64 0\n"
        "  %b = getelementptr i8, ptr addrspace(3) @smem, i64 64\n"
        "  call void @__mover_prove_disjoint_slices_as3("
        "ptr addrspace(3) %a, i64 2305843009213693952, i64 4, "
        "ptr addrspace(3) %b, i64 16, i64 4)\n"
        "  ret void\n"
        "}\n"
    )
    rep = verify_module(parse_llvm_ir(ir))
    by_fn = {o.function: o for o in rep.obligations}
    assert by_fn["overlap_1byte"].status == "FAILED"
    assert by_fn["exact_adjacent"].status == "PROVEN"
    assert by_fn["negative_len"].status == "FAILED"
    assert by_fn["overflow_len"].status == "FAILED"


def test_t5_f22_bug_a3_missing_fp_arg_at_gpu_launch_fails_closed() -> None:
    """BUG-A3: Missing/out-of-range FP arg at GPU launch or call site must fail closed."""
    dim_ty = "{ { { i64, i64, i64 } } }"
    grid_val = f"{dim_ty} {{ {{ {{ i64, i64, i64 }} {{ i64 1, i64 1, i64 1 }} }} }}"
    blk_val = f"{dim_ty} {{ {{ {{ i64, i64, i64 }} {{ i64 32, i64 1, i64 1 }} }} }}"
    ir = (
        'source_filename = "t5_f22_launch_missing_fp_arg.mojo"\n\n'
        '@.str.k = private unnamed_addr constant [8 x i8] c"k_fp_rq\\00", align 1\n\n'
        "declare void @__mover_requires_isfinite__float32_1(float)\n"
        'declare void @"max::gpu::host::_enqueue_packed_checked"'
        f"(ptr, ptr, ptr, ptr, ptr, ptr, i64, {dim_ty}, {dim_ty})\n\n"
        "define ptx_kernel void @k_fp_rq(ptr %buf, float %eps) {\n"
        "entry:\n"
        "  call void @__mover_requires_isfinite__float32_1(float %eps)\n"
        "  ret void\n"
        "}\n\n"
        "define void @host_launch_too_few_args(ptr %ctx, ptr %fn_h, ptr %arr) {\n"
        "entry:\n"
        '  call void @"max::gpu::host::_enqueue_packed_checked"('
        "ptr %ctx, ptr %fn_h, ptr null, ptr @.str.k, ptr %arr, ptr null, i64 1, "
        f"{grid_val}, {blk_val})\n"
        "  ret void\n"
        "}\n"
    )
    rep = verify_module(parse_llvm_ir(ir))
    assert not rep.ok
    failed_fp_reqs = [
        o
        for o in rep.obligations
        if o.kind == "call_requires"
        and o.status == "FAILED"
        and "k_fp_rq" in o.detail
        and "isfinite" in o.detail
    ]
    assert len(failed_fp_reqs) == 1
    assert failed_fp_reqs[0].hint
    assert len(failed_fp_reqs[0].candidate_preconditions) >= 1
    for cand in failed_fp_reqs[0].candidate_preconditions:
        assert "axiom" not in cand.contract_mojo.lower()
        assert "axiom" not in cand.contract_comment.lower()


def test_t5_f22_gap_a7_non_kernel_function_gets_no_gpu_sreg_bounds() -> None:
    """Gap A7: Plain non-kernel functions must NOT receive automatic GPU ISA sreg bounds."""
    ir = """\
source_filename = "t5_f22_non_kernel.mojo"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove(i1)

define void @non_kernel_no_sreg_bounds() {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c = icmp sge i32 %tid, 0
  call void @__mover_prove(i1 %c)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    assert mod.functions["non_kernel_no_sreg_bounds"].is_gpu_kernel is False
    rep = verify_module(mod)
    assert not rep.ok
    prvs = [o for o in rep.obligations if o.kind == "prove"]
    assert len(prvs) == 1
    assert prvs[0].status == "FAILED"
    assert prvs[0].counterexample


def test_t5_f23_gap_a8_unsound_multiversion_guards_fail() -> None:
    """Gap A8: Insufficient alignment guard (`& 7`) or unguarded second pointer must FAIL."""
    ir = """\
source_filename = "t5_f23_bad_guards.mojo"

declare void @__mover_prove_aligned(ptr, i64)

define void @weak_guard_8_for_16(ptr %p) {
entry:
  %addr = ptrtoint ptr %p to i64
  %m = and i64 %addr, 7
  %ok = icmp eq i64 %m, 0
  br i1 %ok, label %fast, label %slow

fast:
  call void @__mover_prove_aligned(ptr %p, i64 16)
  ret void

slow:
  ret void
}

define void @two_ptr_guard_only_first(ptr %p, ptr %q) {
entry:
  %addr = ptrtoint ptr %p to i64
  %m = and i64 %addr, 15
  %ok = icmp eq i64 %m, 0
  br i1 %ok, label %fast, label %slow

fast:
  call void @__mover_prove_aligned(ptr %p, i64 16)
  call void @__mover_prove_aligned(ptr %q, i64 16)
  ret void

slow:
  ret void
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    assert not rep.ok
    weak_obs = [o for o in rep.obligations if o.function == "weak_guard_8_for_16"]
    assert len(weak_obs) == 1
    assert weak_obs[0].status == "FAILED"

    two_obs = [o for o in rep.obligations if o.function == "two_ptr_guard_only_first"]
    assert len(two_obs) == 2
    assert two_obs[0].status == "PROVEN"
    assert two_obs[1].status == "FAILED"


def test_t5_f24_gap_a9_reachable_unreachable_straight_line_and_loop() -> None:
    """Gap A9: Reachable `verified_unreachable()` fails in straight-line and inside loops."""
    ir = """\
source_filename = "t5_f24_reachable_unreach.mojo"

declare void @__mover_unreachable()

define void @straight_line_unreach() {
entry:
  call void @__mover_unreachable()
  ret void
}

define void @loop_reachable_unreach(i64 %n) {
entry:
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %c = icmp slt i64 %i, %n
  br i1 %c, label %body, label %exit

body:
  %hit = icmp eq i64 %i, 2
  br i1 %hit, label %trap, label %latch

trap:
  call void @__mover_unreachable()
  br label %latch

latch:
  %i.next = add i64 %i, 1
  br label %header

exit:
  ret void
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    assert not rep.ok
    s_obs = [o for o in rep.obligations if o.function == "straight_line_unreach"]
    assert len(s_obs) == 1
    assert s_obs[0].status == "FAILED"

    l_obs = [o for o in rep.obligations if o.function == "loop_reachable_unreach"]
    assert len(l_obs) == 1
    assert l_obs[0].status == "FAILED"
    assert l_obs[0].counterexample


def test_t5_f25_gap_a10_cross_domain_interproc_soundness_matrix() -> None:
    """Gap A10: Cross-domain Z3/FP interprocedural summary gating matrix."""
    ir = """\
source_filename = "t5_f25_cross_domain.mojo"

declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_requires_aligned(ptr, i64)
declare void @__mover_ensures_aligned(ptr, i64)
declare void @__mover_prove_aligned(ptr, i64)
declare void @__mover_ensures_disjoint(ptr, ptr)
declare void @__mover_prove_disjoint(ptr, ptr)
declare void @__mover_prove_isfinite(float)
declare void @__mover_ensures_isfinite(float)
declare void @__mover_requires_positive(float)
declare void @__mover_ensures_positive(float)
declare void @__mover_prove_positive(float)

; 1. Callee fails unrelated Z3 prove -> ensures_aligned must NOT propagate.
define ptr @callee_bad_z3(ptr %p, i64 %x) {
entry:
  call void @__mover_requires_aligned(ptr %p, i64 16)
  %bad = icmp sgt i64 %x, 0
  call void @__mover_prove(i1 %bad)
  call void @__mover_ensures_aligned(ptr %p, i64 16)
  ret ptr %p
}

define void @caller_bad_z3(ptr %p, i64 %x) {
entry:
  call void @__mover_requires_aligned(ptr %p, i64 16)
  %r = call ptr @callee_bad_z3(ptr %p, i64 %x)
  call void @__mover_prove_aligned(ptr %r, i64 16)
  ret void
}

; 2. Callee fails unrelated FP prove_isfinite -> ensures_aligned must NOT propagate.
define ptr @callee_bad_fp(ptr %p, float %u) {
entry:
  call void @__mover_requires_aligned(ptr %p, i64 16)
  call void @__mover_prove_isfinite(float %u)
  call void @__mover_ensures_aligned(ptr %p, i64 16)
  ret ptr %p
}

define void @caller_bad_fp(ptr %p, float %u) {
entry:
  call void @__mover_requires_aligned(ptr %p, i64 16)
  %r = call ptr @callee_bad_fp(ptr %p, float %u)
  call void @__mover_prove_aligned(ptr %r, i64 16)
  ret void
}

; 3. Callee fails ensures_disjoint -> caller prove_disjoint must FAIL.
define ptr @callee_bad_disjoint(ptr %a, ptr %b) {
entry:
  call void @__mover_ensures_disjoint(ptr %a, ptr %b)
  ret ptr %a
}

define void @caller_bad_disjoint(ptr %a, ptr %b) {
entry:
  %r = call ptr @callee_bad_disjoint(ptr %a, ptr %b)
  call void @__mover_prove_disjoint(ptr %r, ptr %b)
  ret void
}

; 4. Callee has Z3 requires(n > 0) + FP ensures_isfinite(1.0); caller violates n > 0.
define float @callee_z3_req_fp_ens(i64 %n) {
entry:
  %c = icmp sgt i64 %n, 0
  call void @__mover_requires(i1 %c)
  call void @__mover_ensures_isfinite(float 1.000000e+00)
  ret float 1.000000e+00
}

define void @caller_violates_z3_req() {
entry:
  %v = call float @callee_z3_req_fp_ens(i64 0)
  call void @__mover_prove_isfinite(float %v)
  ret void
}

; 5. Caller passes -0.0 to requires_positive + ensures_positive.
define float @callee_pos(float %x) {
entry:
  call void @__mover_requires_positive(float %x)
  call void @__mover_ensures_positive(float %x)
  ret float %x
}

define void @caller_neg_zero() {
entry:
  %v = call float @callee_pos(float -0.000000e+00)
  call void @__mover_prove_positive(float %v)
  ret void
}

; 6. requires(x > 0.0) allows +Inf -> ensures_positive(x) (requires finite) MUST FAIL.
define float @inf_allows_gt_zero(float %x) {
entry:
  %c = fcmp ogt float %x, 0.000000e+00
  call void @__mover_requires(i1 %c)
  call void @__mover_ensures_positive(float %x)
  ret float %x
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    assert not rep.ok

    def _obs(fn: str, kind: str) -> list[str]:
        return [o.status for o in rep.obligations if o.function == fn and o.kind == kind]

    assert _obs("caller_bad_z3", "prove") == ["FAILED"]
    assert _obs("caller_bad_fp", "prove") == ["FAILED"]
    assert _obs("caller_bad_disjoint", "prove") == ["FAILED"]
    assert _obs("caller_violates_z3_req", "call_requires") == ["FAILED"]
    assert _obs("caller_violates_z3_req", "prove") == ["FAILED"]
    assert _obs("caller_neg_zero", "call_requires") == ["FAILED"]
    assert _obs("caller_neg_zero", "prove") == ["FAILED"]
    assert _obs("inf_allows_gt_zero", "ensures") == ["FAILED"]


def test_t5_f26_bug_b1_shared_callee_not_dropped_on_cache_hit(tmp_path: Path) -> None:
    """BUG-B1: Shared callee called by `caller_a` and `caller_b` must replay on cache hit."""
    from mover.cache import VerificationCache

    ir_run1 = """\
source_filename = "t5_f26_shared_callee.mojo"

declare void @__mover_requires(i1)

define void @callee_c(i64 %x) {
entry:
  %c = icmp sgt i64 %x, 0
  call void @__mover_requires(i1 %c)
  ret void
}

define void @caller_a() {
entry:
  call void @callee_c(i64 1)
  ret void
}

define void @caller_b() {
entry:
  call void @callee_c(i64 2)
  ret void
}
"""
    ir_run2 = """\
source_filename = "t5_f26_shared_callee.mojo"

declare void @__mover_requires(i1)

define void @callee_c(i64 %x) {
entry:
  %c = icmp sgt i64 %x, 0
  call void @__mover_requires(i1 %c)
  ret void
}

define void @caller_a() {
entry:
  ret void
}

define void @caller_b() {
entry:
  call void @callee_c(i64 2)
  ret void
}
"""
    cache = VerificationCache(tmp_path / "z3_cache")
    rep1 = verify_module(parse_llvm_ir(ir_run1), cache=cache)
    assert rep1.ok
    assert rep1.entrypoint_preconditions == []
    assert rep1.passes_policy(forbid_axioms=True)

    rep2 = verify_module(parse_llvm_ir(ir_run2), cache=cache)
    assert rep2.ok
    assert rep2.cache_stats.hits >= 2  # callee_c + caller_b hit cache
    assert rep2.entrypoint_preconditions == []
    assert rep2.passes_policy(forbid_axioms=True)


def test_t5_f26_bug_b2_corrupt_cache_non_bool_and_invariant_violations_fail_closed(
    tmp_path: Path,
) -> None:
    """BUG-B2: Non-bool `ensures_verified`, `PROVEN`+candidates, or axiom candidates fail closed."""
    from mover.cache import VerificationCache, decode_cached_function_result

    ir = """\
source_filename = "t5_f26_corrupt_bool.mojo"

declare void @__mover_ensures(i1)

define i64 @bad_callee(i64 %x) {
entry:
  %c = icmp sgt i64 %x, 0
  call void @__mover_ensures(i1 %c)
  ret i64 %x
}
"""
    cache_dir = tmp_path / "z3_cache"
    cache = VerificationCache(cache_dir)
    rep1 = verify_module(parse_llvm_ir(ir), cache=cache)
    assert not rep1.ok
    assert rep1.cache_stats.misses == 1

    cache_files = list(cache_dir.rglob("*.json"))
    assert len(cache_files) == 1
    payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert payload["ensures_verified"] is False

    # 1. Corrupt `"ensures_verified": "false"` (truthy string!) -> MUST miss & self-heal.
    corrupt_bool = dict(payload)
    corrupt_bool["ensures_verified"] = "false"
    cache_files[0].write_text(json.dumps(corrupt_bool), encoding="utf-8")

    rep2 = verify_module(parse_llvm_ir(ir), cache=cache)
    assert not rep2.ok
    assert rep2.cache_stats.hits == 0
    assert rep2.cache_stats.misses == 1
    healed = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert healed["ensures_verified"] is False

    # 2. Direct decode check: `status == "PROVEN"` with non-empty `candidate_preconditions`.
    corrupt_proven = json.loads(json.dumps(payload))
    corrupt_proven["obligations"][0]["status"] = "PROVEN"
    assert (
        decode_cached_function_result(
            corrupt_proven, fn_loc=None, base_ir=1, callee_locs={}, file_bases={}
        )
        is None
    )

    # 3. Direct decode check: cached candidate containing `"axiom"`.
    corrupt_axiom = json.loads(json.dumps(payload))
    corrupt_axiom["obligations"][0]["candidate_preconditions"] = [
        {
            "contract_mojo": "axiom(x > 0)",
            "contract_comment": '# @axiom("bad") x > 0',
            "category": "bounds",
            "confidence": "high",
            "rationale": "injected",
        }
    ]
    assert (
        decode_cached_function_result(
            corrupt_axiom, fn_loc=None, base_ir=1, callee_locs={}, file_bases={}
        )
        is None
    )


def test_t5_f26_bug_b3_multi_callee_loc_remaps_to_enclosing_callee(tmp_path: Path) -> None:
    """BUG-B3: Multi-callee `callee_loc` anchors to enclosing callee and remaps when shifted."""
    from mover.cache import VerificationCache

    def _make_ir(helper_b_line: int, req_line: int) -> str:
        return f"""\
source_filename = "multi_callee.mojo"

declare void @__mover_requires(i1)

define void @helper_a() !dbg !10 {{
entry:
  ret void, !dbg !11
}}

define void @helper_b(i64 %x) !dbg !20 {{
entry:
  %c = icmp sgt i64 %x, 0, !dbg !21
  call void @__mover_requires(i1 %c), !dbg !21
  ret void, !dbg !22
}}

define void @caller() !dbg !30 {{
entry:
  call void @helper_a(), !dbg !31
  call void @helper_b(i64 0), !dbg !32
  ret void, !dbg !33
}}

!llvm.dbg.cu = !{{!0}}
!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1)
!1 = !DIFile(filename: "multi_callee.mojo", directory: "/tmp")
!10 = distinct !DISubprogram(name: "helper_a", file: !1, line: 10, unit: !0)
!11 = !DILocation(line: 11, column: 3, scope: !10)
!20 = distinct !DISubprogram(name: "helper_b", file: !1, line: {helper_b_line}, unit: !0)
!21 = !DILocation(line: {req_line}, column: 5, scope: !20)
!22 = !DILocation(line: {req_line + 1}, column: 3, scope: !20)
!30 = distinct !DISubprogram(name: "caller", file: !1, line: 100, unit: !0)
!31 = !DILocation(line: 101, column: 3, scope: !30)
!32 = !DILocation(line: 102, column: 3, scope: !30)
!33 = !DILocation(line: 103, column: 3, scope: !30)
"""

    cache = VerificationCache(tmp_path / "z3_cache")
    rep1 = verify_module(parse_llvm_ir(_make_ir(50, 52)), cache=cache)
    assert not rep1.ok
    req1 = [o for o in rep1.obligations if o.function == "caller" and o.kind == "call_requires"]
    assert len(req1) == 1
    assert req1[0].callee_loc is not None
    assert req1[0].callee_loc.line == 52

    # Shift helper_b down by 5 lines (50 -> 55, requires 52 -> 57); helper_a stays at line 10.
    rep2 = verify_module(parse_llvm_ir(_make_ir(55, 57)), cache=cache)
    assert not rep2.ok
    assert rep2.cache_stats.hits == 3
    req2 = [o for o in rep2.obligations if o.function == "caller" and o.kind == "call_requires"]
    assert len(req2) == 1
    assert req2[0].callee_loc is not None
    assert req2[0].callee_loc.line == 57


def test_t5_f26_gap_b1_cache_invalidation_options_gpu_smem_and_2hop_callee(
    tmp_path: Path,
) -> None:
    """Gap B1: Cache invalidates on options, `is_gpu_kernel`, `global_aligns`, and 2-hop callee."""
    from mover.cache import VerificationCache

    cache = VerificationCache(tmp_path / "z3_cache")

    # 1. Prover options (`timeout_ms`, `max_paths`) and `is_gpu_kernel` invalidation.
    ir_opt = """\
source_filename = "t5_f26_opts.mojo"
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove(i1)

define void @f_opt() {
entry:
  %t = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c = icmp sge i32 %t, 0
  call void @__mover_prove(i1 %c)
  ret void
}
"""
    r_base = verify_module(parse_llvm_ir(ir_opt), timeout_ms=5000, max_paths=128, cache=cache)
    assert r_base.cache_stats.misses == 1
    assert not r_base.ok

    r_to = verify_module(parse_llvm_ir(ir_opt), timeout_ms=1000, max_paths=128, cache=cache)
    assert r_to.cache_stats.misses == 1

    r_mp = verify_module(parse_llvm_ir(ir_opt), timeout_ms=5000, max_paths=64, cache=cache)
    assert r_mp.cache_stats.misses == 1

    mod_gpu = parse_llvm_ir(ir_opt)
    mod_gpu.functions["f_opt"].is_gpu_kernel = True
    r_gpu = verify_module(mod_gpu, timeout_ms=5000, max_paths=128, cache=cache)
    assert r_gpu.cache_stats.misses == 1
    assert r_gpu.ok

    # 2. `global_aligns` (`@smem` align 16 -> 4) invalidates cache and flips PROVEN -> FAILED.
    def _smem_ir(align: int) -> str:
        return f"""\
source_filename = "t5_f26_smem.mojo"
target triple = "nvptx64-nvidia-cuda"

@smem = internal addrspace(3) global [64 x float] undef, align {align}
declare void @__mover_prove_aligned_as3(ptr addrspace(3), i64)

define ptx_kernel void @k_smem() {{
entry:
  call void @__mover_prove_aligned_as3(ptr addrspace(3) @smem, i64 16)
  ret void
}}
"""

    r_s16 = verify_module(parse_llvm_ir(_smem_ir(16)), cache=cache)
    assert r_s16.ok
    assert r_s16.cache_stats.misses == 1

    r_s4 = verify_module(parse_llvm_ir(_smem_ir(4)), cache=cache)
    assert not r_s4.ok
    assert r_s4.cache_stats.misses == 1

    # 3. 2-hop transitive callee invalidation (`caller -> mid -> leaf`).
    def _two_hop_ir(leaf_ok: bool) -> str:
        leaf_ret = "1" if leaf_ok else "-1"
        return f"""\
source_filename = "t5_f26_2hop.mojo"

declare void @__mover_ensures(i1)
declare void @__mover_prove(i1)

define i64 @leaf() {{
entry:
  %c = icmp sgt i64 {leaf_ret}, 0
  call void @__mover_ensures(i1 %c)
  ret i64 {leaf_ret}
}}

define i64 @mid() {{
entry:
  %v = call i64 @leaf()
  %c = icmp sgt i64 %v, 0
  call void @__mover_ensures(i1 %c)
  ret i64 %v
}}

define void @top_caller() {{
entry:
  %v = call i64 @mid()
  %c = icmp sgt i64 %v, 0
  call void @__mover_prove(i1 %c)
  ret void
}}
"""

    r_2h_ok = verify_module(parse_llvm_ir(_two_hop_ir(True)), cache=cache)
    assert r_2h_ok.ok

    r_2h_bad = verify_module(parse_llvm_ir(_two_hop_ir(False)), cache=cache)
    assert not r_2h_bad.ok
    assert r_2h_bad.cache_stats.hits == 0
    top_obs = [o for o in r_2h_bad.obligations if o.function == "top_caller"]
    assert len(top_obs) == 1
    assert top_obs[0].status == "FAILED"


def test_t5_f27_gap_b2_candidate_preconditions_axiom_sanitization_and_edge_cases() -> None:
    """Gap B2: Adversarial axiom injection, malformed counterexamples, and JSON schema."""
    from mover.cli import _report_to_dict
    from mover.diagnostics import build_candidate_preconditions

    # 1. Adversarial `"axiom"` injection across callee_snippet, source_snippet, and fp_var_name.
    cands_adv = build_candidate_preconditions(
        status="FAILED",
        kind="call_requires",
        detail="call to k: requires_isfinite failed",
        counterexample={"": 0, "123bad": -1, "addr()": 4, "len()": 0},
        callee_name="k",
        callee_snippet='axiom(x > 0) # @axiom("r") x > 0',
        source_snippet='axiom(x > 0) # @axiom("r") x > 0',
        fp_req_kind="isfinite",
        fp_var_name="axiom_x",
    )
    assert isinstance(cands_adv, tuple)
    for c in cands_adv:
        assert "axiom" not in c.contract_mojo.lower()
        assert "axiom" not in c.contract_comment.lower()

    # 2. Malformed counterexample keys with `source_snippet=None` never crash or emit axioms.
    cands_mal = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="alignment check failed",
        counterexample={"": 0, "123bad": -1, "addr()": 4, "len()": 0},
        source_snippet=None,
    )
    assert isinstance(cands_mal, tuple)
    for c in cands_mal:
        assert "axiom" not in c.contract_mojo.lower()
        assert "axiom" not in c.contract_comment.lower()

    # 3. `status="PROVEN"` always returns empty tuple.
    assert (
        build_candidate_preconditions(
            status="PROVEN",
            kind="prove",
            detail="proven",
            counterexample={"x": -1},
            source_snippet="prove(x >= 0)",
        )
        == ()
    )

    # 4. `divergent_barrier` failure serializes `"candidate_preconditions": []` in JSON.
    ir_bar = """\
source_filename = "t5_f27_div_bar.mojo"
target triple = "nvptx64-nvidia-cuda"
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)
define ptx_kernel void @k_div() {
entry:
  %t = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c = icmp eq i32 %t, 0
  br i1 %c, label %then, label %done
then:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  br label %done
done:
  ret void
}
"""
    rep = verify_module(parse_llvm_ir(ir_bar))
    payload = _report_to_dict(rep)
    div_obs = [o for o in payload["obligations"] if o["kind"] == "divergent_barrier"]
    assert len(div_obs) == 1
    assert div_obs[0]["candidate_preconditions"] == []


def test_t5_f28_gap_b3_audit_excluded_only_invalid_top_and_policy_matrix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Gap B3: `mover audit` excluded-only dir, `--top -1`, and policy exit-code matrix."""
    # 1. Directory containing ONLY excluded paths fails closed (`rc == 1`, `files_scanned == 0`).
    excl_dir = tmp_path / "excluded_only"
    for rel in (
        ".git/a.mojo",
        ".venv/b.mojo",
        "tmp/c.mojo",
        ".mover-cache/d.mojo",
        "x.desugared.mojo",
    ):
        p = excl_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("def main():\n    pass\n", encoding="utf-8")

    before_tree = sorted(str(p.relative_to(excl_dir)) for p in excl_dir.rglob("*"))
    ext_cache = tmp_path / "ext_cache"
    rc_excl = cli_main(["audit", str(excl_dir), "--cache-dir", str(ext_cache), "--json"])
    payload_excl = json.loads(capsys.readouterr().out)
    assert rc_excl == 1
    assert payload_excl["ok"] is False
    assert payload_excl["files_scanned"] == 0
    assert sorted(str(p.relative_to(excl_dir)) for p in excl_dir.rglob("*")) == before_tree

    # 2. Invalid `--top -1 --json` returns `rc == 2` with ValueError JSON envelope.
    rc_top = cli_main(["audit", str(excl_dir), "--top", "-1", "--json"])
    payload_top = json.loads(capsys.readouterr().out)
    assert rc_top == 2
    assert payload_top["ok"] is False
    assert payload_top["error"]["type"] == "ValueError"

    # 3. Policy exit-code matrix on a real `# @requires` file (read-only target dir).
    proj_dir = tmp_path / "policy_proj"
    proj_dir.mkdir()
    src = proj_dir / "comment_req.mojo"
    src.write_text(
        "@export('f')\n"
        "@no_inline\n"
        'def f(x: Int) abi("C") -> Int:\n'
        "    # @requires(x >= 0)\n"
        "    # @prove(x >= 0)\n"
        "    return x\n"
        "\n"
        "def main():\n"
        "    pass\n",
        encoding="utf-8",
    )
    before_proj = sorted(str(p.relative_to(proj_dir)) for p in proj_dir.rglob("*"))

    # `--forbid-axioms` fails (rc=1) because `f` is an entrypoint with a `requires` precondition.
    rc_forbid = cli_main(
        [
            "audit",
            str(proj_dir),
            "--comments",
            "--forbid-axioms",
            "--no-suggest",
            "--cache-dir",
            str(ext_cache),
            "--json",
        ]
    )
    p_forbid = json.loads(capsys.readouterr().out)
    assert rc_forbid == 1
    assert p_forbid["ok"] is False
    assert p_forbid["entrypoint_preconditions_total"] >= 1

    # `--no-auto-comments --deny-warnings` fails (rc=1) due to `UNPARSED_COMMENT_CONTRACTS`.
    rc_warn = cli_main(
        [
            "audit",
            str(proj_dir),
            "--no-auto-comments",
            "--deny-warnings",
            "--no-suggest",
            "--cache-dir",
            str(ext_cache),
            "--json",
        ]
    )
    p_warn = json.loads(capsys.readouterr().out)
    assert rc_warn == 1
    assert p_warn["ok"] is False
    assert p_warn["warnings_total"] >= 1

    # `--comments` (without `--forbid-axioms`) passes cleanly (rc=0).
    rc_ok = cli_main(
        [
            "audit",
            str(proj_dir),
            "--comments",
            "--no-suggest",
            "--cache-dir",
            str(ext_cache),
            "--json",
        ]
    )
    p_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert p_ok["ok"] is True
    assert p_ok["files_passed"] == 1
    assert sorted(str(p.relative_to(proj_dir)) for p in proj_dir.rglob("*")) == before_proj


# ===========================================================================
# Phase 6 & 7 White-Box Adversarial Hardening (F29-F37)
# ===========================================================================


def test_t5_race_free_mid_loop_barrier_double_buf_missing_trailing_barrier() -> None:
    """Bug 1 (Phase 7.3): Double-buffered loop with mid-loop barrier and NO trailing barrier
    has a cross-iteration WAR/RAW race across the backedge and MUST fail `prove_race_free()`.
    """
    ir = """\
source_filename = "t5_double_buf_race.mojo"
target triple = "nvptx64-nvidia-cuda"

@smem = internal addrspace(3) global [64 x float] undef, align 16

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare void @llvm.nvvm.barrier0()
declare void @__mover_requires(i1)
declare void @__mover_prove_race_free()

define ptx_kernel void @double_buf_missing_trailing_barrier() {
entry:
  %tid32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ntid32 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %c_ntid = icmp eq i32 %ntid32, 32
  call void @__mover_requires(i1 %c_ntid)
  %c_tid_lo = icmp sge i32 %tid32, 0
  call void @__mover_requires(i1 %c_tid_lo)
  %c_tid_hi = icmp slt i32 %tid32, 32
  call void @__mover_requires(i1 %c_tid_hi)
  %tid = sext i32 %tid32 to i64
  %peer = xor i64 %tid, 1
  br label %loop.hdr

loop.hdr:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop.body ]
  %cond = icmp slt i64 %i, 4
  br i1 %cond, label %loop.body, label %exit

loop.body:
  %buf_w = and i64 %i, 1
  %base_w = shl i64 %buf_w, 5
  %idx_w = add i64 %base_w, %tid
  %p_w = getelementptr float, ptr addrspace(3) @smem, i64 %idx_w
  store float 1.0, ptr addrspace(3) %p_w, align 4
  call void @llvm.nvvm.barrier0()
  %i.plus1 = add i64 %i, 1
  %buf_r = and i64 %i.plus1, 1
  %base_r = shl i64 %buf_r, 5
  %idx_r = add i64 %base_r, %peer
  %p_r = getelementptr float, ptr addrspace(3) @smem, i64 %idx_r
  %val = load float, ptr addrspace(3) %p_r, align 4
  %i.next = add i64 %i, 1
  br label %loop.hdr

exit:
  call void @__mover_prove_race_free()
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok, f"Expected cross-iteration double-buf race to FAIL, got: {report}"
    rf_obs = [
        ob
        for ob in report.obligations
        if "SHARED_MEM_RACE" in ob.detail or "prove_race_free" in ob.detail
    ]
    assert rf_obs, report.obligations
    assert rf_obs[0].status == "FAILED", rf_obs[0]
    assert "SHARED_MEM_RACE" in rf_obs[0].detail, rf_obs[0]
    assert rf_obs[0].counterexample is not None, rf_obs[0]


def test_t5_race_free_smem_memset_and_memcpy_fail_closed() -> None:
    """Bug 2 (Phase 7.3): Shared-memory writes via `llvm.memset.p3` or `llvm.memcpy.p3`
    followed by an unbarriered concurrent read MUST fail closed (never `PROVEN`).
    """
    memset_ir = """\
source_filename = "t5_smem_memset.mojo"
target triple = "nvptx64-nvidia-cuda"

@smem = internal addrspace(3) global [32 x float] undef, align 16

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare void @llvm.memset.p3.i64(ptr addrspace(3), i8, i64, i1)
declare void @__mover_requires(i1)
declare void @__mover_prove_race_free()

define ptx_kernel void @smem_memset_race() {
entry:
  %tid32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ntid32 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %c_ntid = icmp eq i32 %ntid32, 32
  call void @__mover_requires(i1 %c_ntid)
  %c_lo = icmp sge i32 %tid32, 0
  call void @__mover_requires(i1 %c_lo)
  %c_hi = icmp slt i32 %tid32, 32
  call void @__mover_requires(i1 %c_hi)
  %tid = sext i32 %tid32 to i64
  %peer = xor i64 %tid, 1
  %p_w = getelementptr float, ptr addrspace(3) @smem, i64 %tid
  call void @llvm.memset.p3.i64(ptr addrspace(3) %p_w, i8 0, i64 4, i1 false)
  %p_r = getelementptr float, ptr addrspace(3) @smem, i64 %peer
  %v = load float, ptr addrspace(3) %p_r, align 4
  call void @__mover_prove_race_free()
  ret void
}
"""
    memcpy_ir = """\
source_filename = "t5_smem_memcpy.mojo"
target triple = "nvptx64-nvidia-cuda"

@smem = internal addrspace(3) global [32 x float] undef, align 16

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare void @llvm.memcpy.p3.p1.i64(ptr addrspace(3), ptr addrspace(1), i64, i1)
declare void @__mover_requires(i1)
declare void @__mover_prove_race_free()

define ptx_kernel void @smem_memcpy_race(ptr addrspace(1) %src) {
entry:
  %tid32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ntid32 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %c_ntid = icmp eq i32 %ntid32, 32
  call void @__mover_requires(i1 %c_ntid)
  %c_lo = icmp sge i32 %tid32, 0
  call void @__mover_requires(i1 %c_lo)
  %c_hi = icmp slt i32 %tid32, 32
  call void @__mover_requires(i1 %c_hi)
  %tid = sext i32 %tid32 to i64
  %peer = xor i64 %tid, 1
  %p_w = getelementptr float, ptr addrspace(3) @smem, i64 %tid
  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) %p_w, ptr addrspace(1) %src, i64 4, i1 false)
  %p_r = getelementptr float, ptr addrspace(3) @smem, i64 %peer
  %v = load float, ptr addrspace(3) %p_r, align 4
  call void @__mover_prove_race_free()
  ret void
}
"""
    for label, ir_text in (("memset", memset_ir), ("memcpy", memcpy_ir)):
        report = verify_module(parse_llvm_ir(ir_text))
        assert not report.ok, f"Expected {label} smem write to fail closed, got: {report}"
        rf_obs = [ob for ob in report.obligations if "prove_race_free" in ob.detail]
        assert rf_obs, (label, report.obligations)
        assert rf_obs[0].status in ("FAILED", "UNKNOWN"), (label, rf_obs[0])
        assert rf_obs[0].status != "PROVEN", (label, rf_obs[0])


def test_t5_race_free_unparsed_switch_terminator_fails_closed() -> None:
    """Bug 3 (Phase 7.3): Unparsed reachable `switch` terminator hiding an unbarriered
    shared-memory store MUST cause `prove_race_free()` to return `UNKNOWN` (never `PROVEN`).
    """
    ir = """\
source_filename = "t5_switch_race.mojo"
target triple = "nvptx64-nvidia-cuda"

@smem = internal addrspace(3) global [32 x float] undef, align 16

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare void @__mover_requires(i1)
declare void @__mover_prove_race_free()

define ptx_kernel void @switch_hidden_race(i32 %mode) {
entry:
  %tid32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ntid32 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %c_ntid = icmp eq i32 %ntid32, 32
  call void @__mover_requires(i1 %c_ntid)
  switch i32 %mode, label %exit [
    i32 1, label %racy
  ]

racy:
  store float 1.0, ptr addrspace(3) @smem, align 4
  br label %exit

exit:
  call void @__mover_prove_race_free()
  ret void
}
"""
    report = verify_module(parse_llvm_ir(ir))
    assert not report.ok, f"Expected unparsed switch terminator to fail closed, got: {report}"
    rf_obs = [ob for ob in report.obligations if "prove_race_free" in ob.detail]
    assert rf_obs, report.obligations
    assert rf_obs[0].status == "UNKNOWN", rf_obs[0]
    assert rf_obs[0].unknown_reason == "incomplete_cfg_or_paths", rf_obs[0]


def test_t5_fp_packed_load_type_pun_after_invalidating_float_store() -> None:
    """Bug 4 (Phase 6B): A packed `load i128` before an invalidating `store float` MUST
    be pinned to `float` and rejected when bitcast to `<8 x bfloat>`.
    """
    ir = """\
source_filename = "t5_packed_load_pun.mojo"

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(bfloat)

define void @packed_type_pun_after_invalidating_store(ptr %p, float %maybe_nan) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %bits = load i128, ptr %p, align 16
  store float %maybe_nan, ptr %p, align 4
  %bfvec = bitcast i128 %bits to <8 x bfloat>
  %bf0 = extractelement <8 x bfloat> %bfvec, i32 0
  call void @__mover_prove_isfinite(bfloat %bf0)
  ret void
}
"""
    report = verify_module(parse_llvm_ir(ir))
    assert not report.ok, f"Expected cross-width packed load type-pun to FAIL, got: {report}"
    fp_obs = [ob for ob in report.obligations if ob.kind == "prove"]
    assert fp_obs, report.obligations
    assert fp_obs[0].status == "FAILED", fp_obs[0]


def test_t5_mma_negative_lane_and_tma_overflow_rejected() -> None:
    """Phase 7.5 sharpest Z3 boundaries:
    (a) `prove_mma_fragment_layout` rejects missing `lane_id >= 0` precondition.
    (b) `prove_tma_swizzle_box` rejects unbounded `box_cols` whose byte-width can overflow `i64`.
    """
    mma_ir = """\
source_filename = "t5_mma_neg_lane.mojo"

declare void @__mover_requires(i1)
declare void @__mover_prove_mma_fragment_layout__m16n8k16_bf16__A(i64, i64, i64, i64)

define void @mma_missing_nonneg_lane(i64 %lane_id, i64 %reg_idx) {
entry:
  %c_lane_hi = icmp slt i64 %lane_id, 32
  call void @__mover_requires(i1 %c_lane_hi)
  %c_reg_lo = icmp sge i64 %reg_idx, 0
  call void @__mover_requires(i1 %c_reg_lo)
  %c_reg_hi = icmp slt i64 %reg_idx, 4
  call void @__mover_requires(i1 %c_reg_hi)
  %grp = ashr i64 %lane_id, 2
  %r_bit = and i64 %reg_idx, 1
  %r_off = shl i64 %r_bit, 3
  %row = add i64 %grp, %r_off
  %lane_mod = and i64 %lane_id, 3
  %c_lo = shl i64 %lane_mod, 1
  %r_hi = lshr i64 %reg_idx, 1
  %c_hi = shl i64 %r_hi, 3
  %col = or i64 %c_lo, %c_hi
  call void @__mover_prove_mma_fragment_layout__m16n8k16_bf16__A(\
i64 %lane_id, i64 %reg_idx, i64 %row, i64 %col)
  ret void
}
"""
    tma_ir = """\
source_filename = "t5_tma_overflow.mojo"

declare void @__mover_requires(i1)
declare void @__mover_requires_aligned(ptr, i64)
declare void @__mover_prove_tma_swizzle_box(ptr, i64, i64, i64, i64)

define void @tma_unbounded_box_cols_overflow(ptr %p, i64 %box_cols) {
entry:
  call void @__mover_requires_aligned(ptr %p, i64 128)
  %c_pos = icmp sgt i64 %box_cols, 0
  call void @__mover_requires(i1 %c_pos)
  %rem = srem i64 %box_cols, 64
  %c_mod = icmp eq i64 %rem, 0
  call void @__mover_requires(i1 %c_mod)
  call void @__mover_prove_tma_swizzle_box(ptr %p, i64 128, i64 16, i64 %box_cols, i64 2)
  ret void
}
"""
    mma_rep = verify_module(parse_llvm_ir(mma_ir))
    assert not mma_rep.ok, f"Expected negative lane_id to FAIL MMA proof, got: {mma_rep}"
    assert any(ob.status == "FAILED" for ob in mma_rep.obligations), mma_rep.obligations

    tma_rep = verify_module(parse_llvm_ir(tma_ir))
    assert not tma_rep.ok, f"Expected i64 overflow box_cols to FAIL TMA proof, got: {tma_rep}"
    assert any(ob.status == "FAILED" for ob in tma_rep.obligations), tma_rep.obligations


def test_tier5_multiversion_rejects_bf16_8b_row_stride_alignment16_upgrade(
    tmp_path: Path,
) -> None:
    """Phase 7.2: Z3 alignment probe must account for `bfloat16` (2B) element width and
    reject `alignment=1 -> alignment=16` when `cols % 4 == 0` gives only 8B row stride.
    """
    src = tmp_path / "bf16_8b_stride.mojo"
    src.write_text(
        """\
from std.memory import Pointer
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext


def bf16_vec8_8b_stride(
    out_ptr: Pointer[Scalar[DType.bfloat16], MutAnyOrigin],
    in_ptr: Pointer[Scalar[DType.bfloat16], MutAnyOrigin],
    cols_arg: Int64,
):
    var row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var cols = Int(cols_arg)
    var q = cols // 4
    if tid * 8 + 8 <= cols and q >= 0:
        var off = row * cols + tid * 8
        var v = in_ptr.unsafe_load[width=8, alignment=1](off)
        out_ptr.unsafe_store[width=8, alignment=1](off, v)


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.bfloat16](64)
        var d_in = ctx.enqueue_create_buffer[DType.bfloat16](64)
        ctx.enqueue_function[bf16_vec8_8b_stride](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(12),
            grid_dim=2,
            block_dim=4,
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    report = multiversion_file(src, target_accelerator="sm_80", dry_run=True)
    assert report.ok is True, report
    assert report.functions, report
    assert report.functions[0].alignment_upgrades == 0, report.functions[0]
    assert report.source is not None
    assert "alignment=16" not in report.source, report.source
    assert "alignment=1" in report.source


def test_tier5_multiversion_rejects_mixed_aligned_and_misaligned_vec4_sites(
    tmp_path: Path,
) -> None:
    """Phase 7.2: All-or-nothing Z3 probe must reject `alignment=16` upgrades when one
    access is 16B-aligned (`row*cols + tid*4`) and another is 4B-misaligned (`+1`).
    """
    src = tmp_path / "mixed_align_vec4.mojo"
    src.write_text(
        """\
from std.memory import Pointer
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext


def mixed_align_vec4(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    cols_arg: Int64,
):
    var row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var cols = Int(cols_arg)
    var n_vecs = cols // 4
    if tid < n_vecs and tid * 4 + 5 <= cols:
        var off1 = row * cols + tid * 4
        var off2 = row * cols + tid * 4 + 1
        var v = in_ptr.unsafe_load[width=4, alignment=1](off1)
        out_ptr.unsafe_store[width=4, alignment=1](off2, v)


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](64)
        var d_in = ctx.enqueue_create_buffer[DType.float32](64)
        ctx.enqueue_function[mixed_align_vec4](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(16),
            grid_dim=2,
            block_dim=4,
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    report = multiversion_file(src, target_accelerator="sm_80", dry_run=True)
    assert report.ok is True, report
    assert report.functions, report
    assert report.functions[0].alignment_upgrades == 0, report.functions[0]
    assert report.source is not None
    assert "alignment=16" not in report.source, report.source


def test_tier5_multiversion_fails_closed_and_writes_no_output_on_existing_axiom(
    tmp_path: Path,
) -> None:
    """Phase 7.2: Strict `--forbid-axioms --deny-warnings` gate must fail closed and write
    no output file when the input kernel already contains a pure-Mojo `axiom`.
    """
    src = tmp_path / "kern_with_axiom.mojo"
    src.write_text(
        """\
from std.memory import Pointer
from max.gpu import thread_idx
from max.gpu.host import DeviceContext
from mover import axiom


def kern_with_axiom(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var n = Int(n_arg)
    axiom["unproven trust"](n > 0)
    var q = n // 4
    if tid < q:
        out_ptr.unsafe_store(tid, Float32(q))


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[kern_with_axiom](
            d_out.unsafe_ptr(),
            Int64(16),
            grid_dim=1,
            block_dim=4,
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    out_path = tmp_path / "should_not_exist.mojo"
    report = multiversion_file(
        src,
        output=out_path,
        target_accelerator="sm_80",
        dry_run=False,
    )
    assert report.ok is False, report
    assert report.output is None, report
    assert not out_path.exists(), f"Fail-closed multiversion must not write {out_path}"
    assert report.failure_reason is not None and "--forbid-axioms" in report.failure_reason, report


def test_tier5_tune_fails_closed_on_forbid_axioms_and_unparsed_comment_warnings(
    tmp_path: Path,
) -> None:
    """Phase 7.4: `tune_file` must fail closed before compiling any variant (`variants == []`,
    `verify_passes == 1`) under both `forbid_axioms=True` and `deny_warnings=True`.
    """
    src = tmp_path / "k_policy.mojo"
    src.write_text(
        """\
from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def k_policy(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, bid, bdim, gdim)
    var n = Int(n_arg)
    if tid < n:
        out_ptr.unsafe_store(tid, Float32(tid))


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[k_policy](
            d_out.unsafe_ptr(),
            Int64(32),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    rep_axioms = tune_file(
        src,
        target_accelerator="sm_80",
        desugar_comments=True,
        forbid_axioms=True,
    )
    assert rep_axioms.ok is False, rep_axioms
    assert rep_axioms.recommended is None
    assert rep_axioms.variants == []
    assert rep_axioms.pareto_frontier == []
    assert rep_axioms.verify_passes == 1

    rep_warns = tune_file(
        src,
        target_accelerator="sm_80",
        desugar_comments=False,
        deny_warnings=True,
    )
    assert rep_warns.ok is False, rep_warns
    assert rep_warns.recommended is None
    assert rep_warns.variants == []
    assert rep_warns.pareto_frontier == []
    assert rep_warns.verify_passes == 1
    assert rep_warns.verification is not None
    assert any(w.kind == "UNPARSED_COMMENT_CONTRACTS" for w in rep_warns.verification.warnings), (
        rep_warns.verification.warnings
    )


def test_tier5_tune_advisory_mode_and_missing_arch_cli_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Phase 7.4: Missing `--target-accelerator` exits with code 2 and JSON ValueError,
    and `rank_tune_variants` enforces deterministic tie-breaking + local-memory penalty.
    """
    src = tmp_path / "dummy_gpu.mojo"
    src.write_text("def main():\n    pass\n", encoding="utf-8")
    rc = cli_main(["tune", str(src), "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]["type"] == "ValueError"

    # Offline PTX fallback ranking (`regs=None, occupancy_pct=None`):
    # v_a and v_b have identical objective tuples -> preserve deterministic input order.
    # v_local has fewer ptx_insns but local_mem_insns > 0 -> ranked strictly worse.
    # v_tradeoff has fewer ptx_insns and 0 local_mem_insns but higher div_insns -> non-dominated.
    v_a = TuneVariantMetrics(
        name="lower_auto",
        strategy="lower",
        loop_unroll="auto",
        ptx_insns=100,
        b8_mem_insns=0,
        div_insns=0,
        local_mem_insns=0,
        regs=None,
        occupancy_pct=None,
    )
    v_b = TuneVariantMetrics(
        name="lower_unroll_2",
        strategy="lower",
        loop_unroll="2",
        ptx_insns=100,
        b8_mem_insns=0,
        div_insns=0,
        local_mem_insns=0,
        regs=None,
        occupancy_pct=None,
    )
    v_local = TuneVariantMetrics(
        name="lower_unroll_4",
        strategy="lower",
        loop_unroll="4",
        ptx_insns=50,
        b8_mem_insns=0,
        div_insns=0,
        local_mem_insns=2,
        regs=None,
        occupancy_pct=None,
    )
    v_tradeoff = TuneVariantMetrics(
        name="native_assume",
        strategy="native_assume",
        loop_unroll=None,
        ptx_insns=80,
        b8_mem_insns=0,
        div_insns=1,
        local_mem_insns=0,
        regs=None,
        occupancy_pct=None,
    )
    ranked, frontier, recommended = rank_tune_variants([v_a, v_b, v_local, v_tradeoff])
    assert recommended == "lower_auto"
    assert ranked[0].name == "lower_auto"
    assert ranked[1].name == "lower_unroll_2"
    assert ranked[-1].name == "lower_unroll_4"
    assert "lower_auto" in frontier
    assert "native_assume" in frontier


def test_t5_race_free_struct_wrapped_smem_helper_and_global_helper_fail_closed(
    tmp_path: Path,
) -> None:
    """F34 soundness: non-inlined helpers taking struct-wrapped `addrspace(3)` pointers or
    writing directly to a module-level `addrspace(3)` global must fail closed (`UNKNOWN`),
    never returning a false `PROVEN` verdict.
    """
    # (a) Real Mojo 1.3.0 sm_80 kernel passing a struct wrapping Pointer[..., AddressSpace.shared]
    # to a @no_inline helper before an unbarriered cross-thread read.
    src = tmp_path / "racy_struct_smem_helper.mojo"
    src.write_text(
        """\
from std.memory import Pointer, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu import thread_idx
from max.gpu.host import DeviceContext


struct SmemView[origin: MutOrigin]:
    var ptr: Pointer[Float32, Self.origin, address_space = AddressSpace.shared]
    var n: Int

    def __init__(
        out self,
        ptr: Pointer[Float32, Self.origin, address_space = AddressSpace.shared],
        n: Int,
    ):
        self.ptr = ptr
        self.n = n


@no_inline
def helper_write[origin: MutOrigin](view: SmemView[origin], tid: Int):
    view.ptr[unsafe_offset=tid] = Float32(1.0)


def racy_struct_smem_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var smem = stack_allocation[32, Float32, address_space = AddressSpace.shared]()
    var view = SmemView(smem, 32)
    helper_write(view, tid)
    var v = smem[unsafe_offset = tid ^ 1]
    out_ptr[unsafe_offset=tid] = v
    # @prove_race_free()


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[racy_struct_smem_kernel](
            d_out.unsafe_ptr(),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    rep_mojo = verify_file(
        src,
        target_accelerator="sm_80",
        desugar_comments=True,
        use_cache=False,
    )
    assert not rep_mojo.ok, rep_mojo.format_text()
    rf_obs_mojo = [o for o in rep_mojo.obligations if "prove_race_free" in o.detail]
    assert len(rf_obs_mojo) == 1, rep_mojo.obligations
    assert rf_obs_mojo[0].status == "UNKNOWN"
    assert rf_obs_mojo[0].unknown_reason == "unsupported_smem_op"

    # (b) LLVM IR helper writing directly to a module-level addrspace(3) global.
    ir_global_helper = """\
source_filename = "t5_race_free_global_helper.mojo"

@g_smem = internal addrspace(3) global [32 x float] zeroinitializer, align 16

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove_race_free()

define internal void @helper_write_global_smem(i32 %tid) {
entry:
  %p = getelementptr inbounds float, ptr addrspace(3) @g_smem, i32 %tid
  store float 1.000000e+00, ptr addrspace(3) %p, align 4
  ret void
}

define ptx_kernel void @kernel_calls_global_smem_helper(ptr %out) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  call void @helper_write_global_smem(i32 %tid)
  %other = xor i32 %tid, 1
  %q = getelementptr inbounds float, ptr addrspace(3) @g_smem, i32 %other
  %v = load float, ptr addrspace(3) %q, align 4
  %op = getelementptr inbounds float, ptr %out, i32 %tid
  store float %v, ptr %op, align 4
  call void @__mover_prove_race_free()
  ret void
}
"""
    rep_ir = verify_module(parse_llvm_ir(ir_global_helper))
    assert not rep_ir.ok, rep_ir.format_text()
    rf_obs_ir = [o for o in rep_ir.obligations if "prove_race_free" in o.detail]
    assert len(rf_obs_ir) == 1, rep_ir.obligations
    assert rf_obs_ir[0].status == "UNKNOWN"
    assert rf_obs_ir[0].unknown_reason == "unsupported_smem_op"


def test_t5_fp_packed_store_top_vector_blocks_cross_type_bitcast() -> None:
    """F30 soundness: `store i128` of a `TOP` (unproven) `<4 x float>` packed vector must still
    pin prior `load i128` snapshots to `float` so a later `bitcast i128 -> <8 x bfloat>` cannot
    falsely inherit `isfinite`.
    """
    ir = """\
source_filename = "t5_fp_packed_store_top_vec.mojo"

declare void @__mover_requires_isfinite_ptr(ptr)
declare void @__mover_prove_isfinite(bfloat)

define void @packed_top_store_pun(ptr %p, <4 x float> %maybe_nan_vec) {
entry:
  call void @__mover_requires_isfinite_ptr(ptr %p)
  %bits = load i128, ptr %p, align 16
  %f128 = bitcast <4 x float> %maybe_nan_vec to i128
  store i128 %f128, ptr %p, align 16
  %bfvec = bitcast i128 %bits to <8 x bfloat>
  %bf0 = extractelement <8 x bfloat> %bfvec, i32 0
  call void @__mover_prove_isfinite(bfloat %bf0)
  ret void
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    assert not rep.ok, rep.format_text()
    prvs = [o for o in rep.obligations if o.kind == "prove"]
    assert len(prvs) == 1
    assert prvs[0].status == "FAILED"


def test_t5_fp_interproc_nonparam_requires_fails_closed(tmp_path: Path) -> None:
    """Soundness: `@no_inline` callee with `requires_positive(x + 0.0)` must NOT drop
    the precondition at call sites or allow `caller(NaN)` to verify as `PROVEN`.
    """
    src = tmp_path / "fp_nonparam_req.mojo"
    src.write_text(
        """from mover import ensures_positive, prove_positive, requires_positive

@no_inline
def callee(x: Float32) -> Float32:
    var y = x + Float32(0.0)
    requires_positive(y)
    ensures_positive(y)
    return y

def caller(z: Float32) -> Float32:
    var r = callee(z)
    prove_positive(r)
    return r

def main():
    var nan_val = Float32(0.0) / Float32(0.0)
    print(caller(nan_val))
""",
        encoding="utf-8",
    )
    rep = verify_file(src, cache_dir=tmp_path / "cache", use_cache=False)
    assert not rep.ok, rep.format_text()
    failed_kinds = {o.kind for o in rep.obligations if o.status == "FAILED"}
    assert "call_requires" in failed_kinds
    assert "prove" in failed_kinds


def test_t5_fp_interproc_struct_field_and_post_mutation_requires() -> None:
    """Soundness: struct field >= 1 pointer FP requires checks caller field root, while
    post-mutation pointer `requires_positive(p)` fails closed at call sites and uncalled
    non-param FP `requires` surfaces in `entrypoint_preconditions`.
    """
    ir = """\
source_filename = "t5_fp_struct_and_mut.mojo"

%Pair = type { i64, ptr }

declare void @__mover_requires_isfinite_ptr__float32_1(ptr)
declare void @__mover_requires_positive_ptr__float32_1(ptr)
declare void @__mover_ensures_isfinite__float32_1(float)
declare void @__mover_ensures_positive_ptr__float32_1(ptr)
declare void @__mover_prove_isfinite__float32_1(float)
declare void @__mover_prove_positive_ptr__float32_1(ptr)

define float @load_pair(%Pair %s) {
entry:
  %p = extractvalue %Pair %s, 1
  call void @__mover_requires_isfinite_ptr__float32_1(ptr %p)
  %v = load float, ptr %p, align 4
  call void @__mover_ensures_isfinite__float32_1(float %v)
  ret float %v
}

define float @good_pair_caller(ptr %good) {
entry:
  call void @__mover_requires_isfinite_ptr__float32_1(ptr %good)
  %s0 = insertvalue %Pair undef, i64 1, 0
  %s1 = insertvalue %Pair %s0, ptr %good, 1
  %r = call float @load_pair(%Pair %s1)
  call void @__mover_prove_isfinite__float32_1(float %r)
  ret float %r
}

define float @bad_pair_caller(ptr %unverified) {
entry:
  %s0 = insertvalue %Pair undef, i64 1, 0
  %s1 = insertvalue %Pair %s0, ptr %unverified, 1
  %r = call float @load_pair(%Pair %s1)
  call void @__mover_prove_isfinite__float32_1(float %r)
  ret float %r
}

define void @post_mut_callee(ptr %p, float %unk) {
entry:
  store float %unk, ptr %p, align 4
  call void @__mover_requires_positive_ptr__float32_1(ptr %p)
  call void @__mover_ensures_positive_ptr__float32_1(ptr %p)
  ret void
}

define void @post_mut_caller(ptr %pos_p, float %unk) {
entry:
  call void @__mover_requires_positive_ptr__float32_1(ptr %pos_p)
  call void @post_mut_callee(ptr %pos_p, float %unk)
  call void @__mover_prove_positive_ptr__float32_1(ptr %pos_p)
  ret void
}

define float @uncalled_derived_req(float %x) {
entry:
  %y = fadd float %x, 0.0
  call void @__mover_requires_positive_ptr__float32_1(ptr null)
  ret float %y
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    good_obs = [o for o in rep.obligations if o.function == "good_pair_caller"]
    assert good_obs and all(o.status == "PROVEN" for o in good_obs), good_obs

    bad_obs = [o for o in rep.obligations if o.function == "bad_pair_caller"]
    assert any(o.kind == "call_requires" and o.status == "FAILED" for o in bad_obs), bad_obs
    assert any(o.kind == "prove" and o.status == "FAILED" for o in bad_obs), bad_obs

    mut_obs = [o for o in rep.obligations if o.function == "post_mut_caller"]
    assert any(o.kind == "call_requires" and o.status == "FAILED" for o in mut_obs), mut_obs
    assert any(o.kind == "prove" and o.status == "FAILED" for o in mut_obs), mut_obs

    ep_fns = {ep.function for ep in rep.entrypoint_preconditions}
    assert "uncalled_derived_req" in ep_fns


def test_t5_fp_pointer_dtype_pinning_blocks_f32_to_f16_bitcast_and_int_ptr(
    tmp_path: Path,
) -> None:
    """Soundness: `requires_positive` on a `Float32` pointer pins `ptr_ty = 'float'`
    immediately so a first load as packed `i32` + `bitcast -> <2 x half>` (or `half`)
    cannot reinterpret `Float32` bits (`0x047FFF01 > 0`) as positive `Float16` (`0xFF01 = NaN`),
    and Mojo rejects `requires_isfinite` on `Int32` scalars/pointers at compile time.
    """
    ir = """\
source_filename = "t5_fp_ptr_f32_to_f16_pun.mojo"

declare void @__mover_requires_positive_ptr__float32_1(ptr)
declare void @__mover_prove_positive__float16_1(half)

define half @pun_f32_ptr_as_f16(ptr %p) {
entry:
  call void @__mover_requires_positive_ptr__float32_1(ptr %p)
  %bits = load i32, ptr %p, align 4
  %hvec = bitcast i32 %bits to <2 x half>
  %h0 = extractelement <2 x half> %hvec, i32 0
  call void @__mover_prove_positive__float16_1(half %h0)
  ret half %h0
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    assert not rep.ok, rep.format_text()
    assert len(rep.obligations) == 1
    assert rep.obligations[0].status == "FAILED"

    bad_mojo = tmp_path / "bad_int_fp.mojo"
    bad_mojo.write_text(
        """from std.memory import Pointer
from mover import requires_isfinite

def bad(p: Pointer[Int32, MutAnyOrigin]):
    requires_isfinite(p)

def main():
    var x = Int32(7)
    bad(Pointer(to=x))
""",
        encoding="utf-8",
    )
    from mover.pipeline import MojoCompileError

    with pytest.raises(MojoCompileError, match="floating-point"):
        verify_file(bad_mojo, cache_dir=tmp_path / "c_int", use_cache=False)


def test_t5_gpu_divergence_alloca_store_load_and_quoted_ssa() -> None:
    """Soundness: thread-divergent state stored into a stack `alloca` (or carried in a
    quoted/`$` SSA register) must propagate taint across `load` so divergent `barrier0()`
    and PTX 6.0+ `barrier.cta.sync` trigger `[ERROR: DIVERGENT_BARRIER]` and cannot split
    `prove_race_free()` phases.
    """
    ir = """\
target triple = "nvptx64-nvidia-cuda"
@smem = internal addrspace(3) global [64 x i32] zeroinitializer, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier0()
declare void @__mover_prove_race_free()

define ptx_kernel void @alloca_divergent_barrier() {
entry:
  call void @__mover_prove_race_free()
  %flag = alloca i1, align 1
  store i1 false, ptr %flag, align 1
  %"tid$raw" = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %is0 = icmp eq i32 %"tid$raw", 0
  br i1 %is0, label %then, label %merge

then:
  store i1 true, ptr %flag, align 1
  br label %merge

merge:
  %tid_z = zext i32 %"tid$raw" to i64
  %wptr = getelementptr i32, ptr addrspace(3) @smem, i64 %tid_z
  store i32 %"tid$raw", ptr addrspace(3) %wptr, align 4
  %"cond$q" = load i1, ptr %flag, align 1
  br i1 %"cond$q", label %bar_blk, label %after_bar

bar_blk:
  call void @llvm.nvvm.barrier0()
  call void asm sideeffect "barrier.cta.sync 0;", ""()
  br label %after_bar

after_bar:
  %nbr = add i32 %"tid$raw", 1
  %nbr_masked = and i32 %nbr, 31
  %nbr_z = zext i32 %nbr_masked to i64
  %rptr = getelementptr i32, ptr addrspace(3) @smem, i64 %nbr_z
  %val = load i32, ptr addrspace(3) %rptr, align 4
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    rep = verify_module(mod)
    assert not rep.ok, rep.format_text()
    div_bar_obs = [o for o in rep.obligations if o.kind == "divergent_barrier"]
    assert len(div_bar_obs) == 2, div_bar_obs
    assert all(o.status == "FAILED" for o in div_bar_obs)
    rf_obs = [
        o for o in rep.obligations if "prove_race_free" in o.detail or "SHARED_MEM_RACE" in o.detail
    ]
    assert len(rf_obs) == 1
    assert rf_obs[0].status == "FAILED"


def test_t5_gpu_partial_and_arrive_barriers_do_not_split_race_free_phases() -> None:
    """Soundness: non-blocking `barrier.cta.arrive` and partial-thread-count `bar.sync 1, 128;`
    must NOT be treated as full-CTA phase separators in `prove_race_free()`.
    """
    for bad_bar_call in (
        'call void asm sideeffect "bar.sync 1, 128;", ""()',
        'call void asm sideeffect "barrier.cta.arrive 0, 128;", ""()',
        "call void @llvm.nvvm.barrier.cta.sync.aligned.count(i32 0, i32 128)",
    ):
        ir = f"""\
target triple = "nvptx64-nvidia-cuda"
@smem = internal addrspace(3) global [64 x i32] zeroinitializer, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier.cta.sync.aligned.count(i32, i32)
declare void @__mover_prove_race_free()

define ptx_kernel void @partial_bar_race() {{
entry:
  call void @__mover_prove_race_free()
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %tid_m = and i32 %tid, 31
  %wptr = getelementptr i32, ptr addrspace(3) @smem, i32 %tid_m
  store i32 %tid, ptr addrspace(3) %wptr, align 4
  {bad_bar_call}
  %nbr = add i32 %tid, 1
  %nbr_m = and i32 %nbr, 31
  %rptr = getelementptr i32, ptr addrspace(3) @smem, i32 %nbr_m
  %v = load i32, ptr addrspace(3) %rptr, align 4
  ret void
}}
"""
        rep = verify_module(parse_llvm_ir(ir))
        assert not rep.ok, f"Expected race failure for {bad_bar_call}:\n{rep.format_text()}"


def test_t5_nvptx_datalayout_32bit_addrspace3_ptr_gep_stride() -> None:
    """Soundness: under NVPTX `p3:32:32` datalayout, `ptr addrspace(3)` is 4 bytes (not 8 bytes),
    so multi-index GEPs over structs/arrays of `ptr addrspace(3)` must step by 4 bytes per field
    (failing `prove_aligned[8]` at index 1 while passing `prove_aligned[4]`).
    """
    ir = """\
target datalayout = "e-p:64:64:64-p3:32:32-p5:32:32-i64:64"
target triple = "nvptx64-nvidia-cuda"

%SmemPtrPair = type { ptr addrspace(3), ptr addrspace(3) }

declare void @__mover_requires_aligned(ptr, i64)
declare void @__mover_prove_aligned(ptr, i64)

define void @check_short_smem_ptr_gep(ptr %table) {
entry:
  call void @__mover_requires_aligned(ptr %table, i64 16)
  %f1 = getelementptr inbounds %SmemPtrPair, ptr %table, i64 0, i32 1
  call void @__mover_prove_aligned(ptr %f1, i64 4)
  call void @__mover_prove_aligned(ptr %f1, i64 8)
  ret void
}
"""
    rep = verify_module(parse_llvm_ir(ir))
    assert len(rep.obligations) == 2, rep.obligations
    assert rep.obligations[0].status == "PROVEN"
    assert rep.obligations[1].status == "FAILED"


# ---------------------------------------------------------------------------
# Phase 8 Tier-5 White-Box Adversarial Tests (Challengers 1 & 2)
# ---------------------------------------------------------------------------


def test_t5_host_mv_assigned_triple_quoted_string_not_spoofed_or_corrupted() -> None:
    """Bug 1 (Phase 8.1): Variable-assigned triple-quoted strings containing
    `ctx.enqueue_function[vec_k](...)` must never be spoofed as launch sites,
    must never be rewritten, and must never invert quote state for later sites.
    """
    from mover.multiversion import synthesize_multiversion_source

    # (a) No real launch site: only an assigned triple-quoted string example.
    src_a = '''\
from std.memory import Pointer
from max.gpu import thread_idx
from max.gpu.host import DeviceContext


def vec_k(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var n = Int(n_arg)
    if tid * 4 + 4 <= n:
        var v = in_ptr.unsafe_load[width=4, alignment=1](tid * 4)
        out_ptr.unsafe_store[width=4, alignment=1](tid * 4, v)


def main() raises:
    var doc = """
    ctx.enqueue_function[vec_k](
        d_out.unsafe_ptr(),
        d_in.unsafe_ptr(),
        Int64(64),
        grid_dim=1,
        block_dim=16,
    )
    """
    _ = doc
'''
    out_a, infos_a = synthesize_multiversion_source(src_a, dispatch="host")
    assert infos_a == []
    assert out_a == src_a

    # (b) Real launch sites BEFORE and AFTER an assigned triple-quoted string.
    src_b = '''\
from std.memory import Pointer
from max.gpu import thread_idx
from max.gpu.host import DeviceContext


def vec_k(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var n = Int(n_arg)
    if tid * 4 + 4 <= n:
        var v = in_ptr.unsafe_load[width=4, alignment=1](tid * 4)
        out_ptr.unsafe_store[width=4, alignment=1](tid * 4, v)


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](64)
        var d_in = ctx.enqueue_create_buffer[DType.float32](64)
        ctx.enqueue_function[vec_k](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(64),
            grid_dim=1,
            block_dim=16,
        )
        var example = """
        ctx.enqueue_function[vec_k](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(64),
            grid_dim=1,
            block_dim=16,
        )
        """
        _ = example
        ctx.enqueue_function[vec_k](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(32),
            grid_dim=1,
            block_dim=8,
        )
        ctx.synchronize()
'''
    out_b, infos_b = synthesize_multiversion_source(src_b, dispatch="host")
    assert len(infos_b) == 1
    assert infos_b[0].name == "vec_k"
    # Extract the `var example = """..."""` literal and confirm it is untouched.
    marker = 'var example = """'
    start = out_b.index(marker) + len(marker)
    end = out_b.index('"""', start)
    literal_body = out_b[start:end]
    assert "ctx.enqueue_function[vec_k](" in literal_body
    assert "__mv_dispatch_vec_k" not in literal_body
    # Both real launch sites outside the string literal must be rewritten.
    main_body = out_b.split("def main() raises:", 1)[1]
    assert main_body.count("__mv_dispatch_vec_k(") == 2


def test_t5_host_mv_non_standalone_second_launch_fails_closed() -> None:
    """Bug 2 (Phase 8.1): If a file has one standalone launch and one non-standalone launch
    (or trailing statement), host dispatch must fail closed and preserve `def vec_k(`.
    """
    from mover.multiversion import synthesize_multiversion_source

    for second_launch in (
        "        if True: ctx.enqueue_function[vec_k]("
        "d_out.unsafe_ptr(), d_in.unsafe_ptr(), Int64(32), grid_dim=1, block_dim=8)",
        "        ctx.enqueue_function[vec_k]("
        "d_out.unsafe_ptr(), d_in.unsafe_ptr(), Int64(32), grid_dim=1, block_dim=8); "
        "ctx.synchronize()",
    ):
        src = f"""\
from std.memory import Pointer
from max.gpu import thread_idx
from max.gpu.host import DeviceContext


def vec_k(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var n = Int(n_arg)
    if tid * 4 + 4 <= n:
        var v = in_ptr.unsafe_load[width=4, alignment=1](tid * 4)
        out_ptr.unsafe_store[width=4, alignment=1](tid * 4, v)


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](64)
        var d_in = ctx.enqueue_create_buffer[DType.float32](64)
        ctx.enqueue_function[vec_k](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(64),
            grid_dim=1,
            block_dim=16,
        )
{second_launch}
"""
        out, infos = synthesize_multiversion_source(src, dispatch="host")
        assert infos == [], f"Expected fail-closed on non-standalone launch, got {infos}"
        assert "def vec_k(" in out
        assert "def vec_k_aligned(" not in out


def test_t5_host_mv_commented_mover_import_does_not_suppress_real_import() -> None:
    """Bug 3 (Phase 8.1): A `#` comment mentioning `from mover import requires, requires_aligned`
    must not suppress inserting a real top-level `from mover import ...` line.
    """
    from mover.multiversion import synthesize_multiversion_source

    src = """\
# Note: from mover import requires, requires_aligned
from std.memory import Pointer
from max.gpu import thread_idx
from max.gpu.host import DeviceContext


def vec_k(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var n = Int(n_arg)
    if tid * 4 + 4 <= n:
        var v = in_ptr.unsafe_load[width=4, alignment=1](tid * 4)
        out_ptr.unsafe_store[width=4, alignment=1](tid * 4, v)


def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](64)
        var d_in = ctx.enqueue_create_buffer[DType.float32](64)
        ctx.enqueue_function[vec_k](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(64),
            grid_dim=1,
            block_dim=16,
        )
"""
    out, infos = synthesize_multiversion_source(src, dispatch="host")
    assert len(infos) == 1
    real_imports = [
        ln.strip()
        for ln in out.splitlines()
        if ln.strip().startswith("from mover import ") and not ln.lstrip().startswith("#")
    ]
    assert real_imports, f"Expected real `from mover import ...` line, got:\n{out}"
    assert "requires_aligned" in real_imports[0]


def test_t5_host_mv_mixed_arity_multi_kernel_once_eval_and_fallback_purity() -> None:
    """Phase 8.1 invariants: multi-kernel mixed 1D/2D arity emits distinct helpers,
    evaluates side-effecting call expressions once per launch site, and keeps
    fallback kernels pure (zero contracts / zero `alignment=16`).
    """
    from mover.multiversion import synthesize_multiversion_source

    src = """\
from std.memory import Pointer
from max.gpu import thread_idx
from max.gpu.host import DeviceContext


def kernel_a(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var n = Int(n_arg)
    if tid * 4 + 4 <= n:
        var v = in_ptr.unsafe_load[width=4, alignment=1](tid * 4)
        out_ptr.unsafe_store[width=4, alignment=1](tid * 4, v)


def kernel_b(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var tid = Int(thread_idx.x)
    var n = Int(n_arg)
    if tid * 4 + 4 <= n:
        var v = in_ptr.unsafe_load[width=4, alignment=1](tid * 4)
        out_ptr.unsafe_store[width=4, alignment=1](tid * 4, v)


def main() raises:
    with DeviceContext() as ctx:
        ctx.enqueue_function[kernel_a](
            next_ptr(d_out),
            next_ptr(d_in),
            next_n(),
            grid_dim=compute_g(),
            block_dim=compute_b(),
        )
        ctx.enqueue_function[kernel_a](
            next_ptr(d_out2),
            next_ptr(d_in2),
            next_n2(),
            grid_dim=(compute_gx(), 2),
            block_dim=(compute_bx(), 1),
        )
        ctx.enqueue_function[kernel_b](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(64),
            grid_dim=1,
            block_dim=16,
        )
"""
    out, infos = synthesize_multiversion_source(src, dispatch="host")
    assert [i.name for i in infos] == ["kernel_a", "kernel_b"]
    assert "def __mv_dispatch_kernel_a(" in out
    assert "def __mv_dispatch_kernel_a_1(" in out
    assert "def __mv_dispatch_kernel_b(" in out

    main_body = out.split("def main() raises:", 1)[1]
    for expr in (
        "next_ptr(d_out)",
        "next_ptr(d_in)",
        "next_n()",
        "compute_g()",
        "compute_b()",
        "next_ptr(d_out2)",
        "next_ptr(d_in2)",
        "next_n2()",
        "compute_gx()",
        "compute_bx()",
    ):
        assert main_body.count(expr) == 1, f"{expr} evaluated != 1 time in main:\n{main_body}"

    for fb in ("kernel_a_fallback", "kernel_b_fallback"):
        fb_section = out.split(f"def {fb}(", 1)[1].split("\ndef ", 1)[0]
        assert "requires" not in fb_section
        assert "prove" not in fb_section
        assert "alignment=16" not in fb_section


def test_t5_phase8_cli_multiversion_host_fail_closed_no_write_and_dir_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Phase 8 CLI fail-closed: (a) `--dispatch host` with no launch site returns exit 1
    and writes no output file; (b) directory source returns exit 2 with JSON error envelope.
    """
    no_launch = tmp_path / "cpu_only.mojo"
    no_launch.write_text(
        "def add_one(x: Int64) -> Int64:\n    return x + 1\n",
        encoding="utf-8",
    )
    out_mojo = tmp_path / "out.mojo"

    rc1 = cli_main(
        [
            "multiversion",
            str(no_launch),
            "--dispatch",
            "host",
            "-o",
            str(out_mojo),
            "--json",
        ]
    )
    captured1 = capsys.readouterr()
    assert rc1 == 1
    assert not out_mojo.exists()
    payload1 = json.loads(captured1.out)
    assert payload1["ok"] is False
    assert payload1["dispatch"] == "host"
    assert payload1["failure_reason"]

    rc2 = cli_main(["multiversion", str(tmp_path), "--dispatch", "host", "--json"])
    captured2 = capsys.readouterr()
    assert rc2 == 2
    payload2 = json.loads(captured2.out)
    assert payload2["ok"] is False
    assert payload2["passed"] is False
    assert payload2["error"]["type"] == "IsADirectoryError"


def test_t5_ptx_scanner_comment_lexer_and_directive_spoofing() -> None:
    """BUG-1 & BUG-2 (Phase 8.3): Single-pass PTX comment lexer must not let `/*` inside
    a `//` comment swallow real instructions or `.entry`, inline `/*...*/` must separate
    tokens, and `.file` debug directives must not spoof `_PTX_ENTRY_RE`.
    """
    from mover.ptx_scanner import (
        count_ptx_instructions,
        extract_ptx_entry_name,
        split_ptx_entries,
    )

    ptx = """\
.version 8.0
.target sm_80
.address_size 64
.file 1 "/tmp/weird/.entry spoofed_kernel(abc)/k.mojo"
// path: /foo/bar/* should NOT start a block comment
.visible .entry real_kernel(
    .param .u64 p
)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;
    div.s64 %rd1, %rd2, %rd3;
    @%p0/*inline*/div.s64 %rd1, %rd2, %rd3;
    ld.global.b8 %r1, [%rd1];
    ld.local.b32 %r2, [%rd2];
    bar.sync 0;
    ret;
}
// closing */
"""
    m = count_ptx_instructions(ptx)
    assert m.div_s64 == 2, m
    assert m.b8_loads == 1, m
    assert m.local_mem_insns == 1, m
    assert m.barriers == 1, m
    assert extract_ptx_entry_name(ptx, "fallback") == "real_kernel"
    entries = split_ptx_entries(ptx, "fallback")
    assert [name for name, _ in entries] == ["real_kernel"]


def test_t5_tune_collect_ptx_metrics_ignores_block_comments_and_bool_latency(
    tmp_path: Path,
) -> None:
    """BUG-3 & BUG-5 (Phase 8.2): `_collect_ptx_metrics` must strip `/* ... */` block
    comments before counting `local_mem_insns` and `ptx_reg_decls`, and `rank_tune_variants`
    must reject `bool` `latency_us=True` in empirical mode.
    """
    import mover.tune as tune_mod

    ptx = """\
.version 8.0
.target sm_80
/*
    ld.local.b32 %r1, [%rd1];
    st.local.b64 [%rd1], %rd2;
    .reg .b32 %r<999>;
*/
.visible .entry clean_kernel(.param .u64 p) {
    .reg .b32 %r<4>;
    ret;
}
"""
    metrics = tune_mod._collect_ptx_metrics(
        name="lower_auto",
        strategy="lower",
        loop_unroll="auto",
        ptx_texts=[ptx],
        target_accelerator="sm_80",
        work_dir=tmp_path,
        ptxas_bin=None,
    )
    assert metrics.local_mem_insns == 0
    assert metrics.ptx_reg_decls == 4

    bool_var = TuneVariantMetrics(
        name="bool_lat",
        strategy="lower",
        loop_unroll="auto",
        latency_us=True,  # type: ignore[arg-type]
        bench_ok=True,
    )
    real_var = TuneVariantMetrics(
        name="real_lat",
        strategy="native_assume",
        loop_unroll=None,
        latency_us=10.0,
        bench_ok=True,
    )
    assert bool_var.to_dict()["latency_us"] is None
    ranked, frontier, recommended = rank_tune_variants([bool_var, real_var], empirical=True)
    assert recommended == "real_lat"
    assert frontier == ["real_lat"]
    by_name = {v.name: v for v in ranked}
    assert by_name["bool_lat"].rank == 0
    assert by_name["bool_lat"].pareto_optimal is False
    assert by_name["real_lat"].rank == 1
    assert by_name["real_lat"].pareto_optimal is True


def test_t5_ptxas_verbose_rejects_negative_and_malformed_counts() -> None:
    """BUG-4 (Phase 8.2 & 8.3): Negative `ptxas --verbose` register/spill/stack numbers
    and garbage inputs must never be parsed as positive counts.
    """
    from mover.ptx_scanner import parse_ptxas_verbose as scanner_parse_ptxas
    from mover.tune import parse_ptxas_verbose as tune_parse_ptxas

    bad_inputs = [
        (
            "ptxas info : -16 bytes stack frame, -24 bytes spill stores, -32 bytes spill loads\n"
            "ptxas info : Used -64 registers\n"
        ),
        "",
        "totally malformed ptxas output without metrics",
    ]
    for sample in bad_inputs:
        assert scanner_parse_ptxas(sample) == (None, 0, 0)
        assert tune_parse_ptxas(sample) == (None, 0, 0)


def test_t5_tune_verify_before_bench_blocks_cmd_and_emit_on_failed_proof_and_bad_bench_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Phase 8.2 Tier-5 fail-closed matrix:
    (a) Failed proof / forbidden axiom / denied warning NEVER invoke `--bench-cmd`
        and NEVER create `--emit-variants-dir`.
    (b) `--bench` alone raises `ValueError` and CLI `--bench --json` exits 2 with valid JSON.
    (c) All-disqualified parity returns `ok=False, recommended=None, pareto_frontier=[]`
        and serializes with `allow_nan=False`.
    """
    import sys
    from types import SimpleNamespace
    from typing import Any

    import mover.tune as tune_mod
    from mover.divergence import DivergenceWarning
    from mover.prover import (
        AxiomRecord,
        ObligationResult,
        ProvenModuleFacts,
        VerificationReport,
    )

    synthetic_ptx = """\
.version 8.0
.target sm_80
.visible .entry synth_k(.param .u64 p) {
    .reg .b32 %r<8>;
    ret;
}
"""

    def _patch_pipeline(*, ok: bool, with_axiom: bool = False, with_warning: bool = False) -> None:
        def _fake_emit_ll(compile_src: Path, *, cache_dir: Path, **_kw: Any) -> Path:
            ll = cache_dir / "fake_verify.ll"
            ll.write_text("; fake llvm ir\n", encoding="utf-8")
            return ll

        def _fake_verify(*_a: Any, **_kw: Any) -> VerificationReport:
            report = VerificationReport(
                source_file="synth.mojo",
                proven_facts=ProvenModuleFacts() if ok else None,
            )
            report.obligations.append(
                ObligationResult(
                    function="synth_k",
                    kind="prove",
                    loc=None,
                    status="PROVEN" if ok else "FAILED",
                    detail="t5_check",
                )
            )
            if with_axiom:
                report.axioms.append(AxiomRecord(function="synth_k", loc=None, reason="t5_axiom"))
            if with_warning:
                report.warnings.append(
                    DivergenceWarning(
                        function="synth_k",
                        loc=None,
                        kind="comment",
                        reason="t5_warning",
                    )
                )
            return report

        monkeypatch.setattr(tune_mod, "_prepare_source", lambda src, **_kw: (src, None))
        monkeypatch.setattr(tune_mod, "emit_verify_llvm", _fake_emit_ll)
        monkeypatch.setattr(tune_mod, "_sidecar_ll_paths", lambda _ll: [])
        monkeypatch.setattr(
            tune_mod, "parse_llvm_ir", lambda _ir, target_source=None: SimpleNamespace()
        )
        monkeypatch.setattr(tune_mod, "verify_module", _fake_verify)
        monkeypatch.setattr(tune_mod, "_append_unparsed_comment_warnings", lambda _r, _s: None)
        monkeypatch.setattr(
            tune_mod, "_compile_native_assume_ptx", lambda *a, **kw: [synthetic_ptx]
        )
        monkeypatch.setattr(
            tune_mod, "lower_llvm_ir", lambda ir, *a, **kw: SimpleNamespace(ir_text=ir)
        )
        monkeypatch.setattr(tune_mod, "verify_llvm_ir_syntax", lambda _ir: None)
        monkeypatch.setattr(tune_mod, "optimize_llvm_ir", lambda ir, *a, **kw: ir)
        monkeypatch.setattr(tune_mod, "compile_llvm_ir_to_asm", lambda *a, **kw: synthetic_ptx)
        monkeypatch.setattr(tune_mod.shutil, "which", lambda _name, *_a, **_kw: None)

    src = tmp_path / "t5_tune.mojo"
    src.write_text("def synth_k():\n    pass\n", encoding="utf-8")

    # (a) Failed proof / axiom / warning must block `--bench-cmd` and `--emit-variants-dir`.
    for idx, (ok, with_axiom, with_warning, forbid_axioms, deny_warnings) in enumerate(
        [
            (False, False, False, False, False),
            (True, True, False, True, False),
            (True, False, True, False, True),
        ]
    ):
        _patch_pipeline(ok=ok, with_axiom=with_axiom, with_warning=with_warning)
        sentinel = tmp_path / f"sentinel_{idx}.txt"
        emit_dir = tmp_path / f"emit_{idx}"
        bench_cmd = (
            f"{sys.executable} -c "
            f"\"from pathlib import Path; Path({str(sentinel)!r}).write_text('RAN')\""
        )
        rep = tune_file(
            src,
            target_accelerator="sm_80",
            variants=["native_assume", "lower_auto"],
            forbid_axioms=forbid_axioms,
            deny_warnings=deny_warnings,
            bench=True,
            bench_cmd=bench_cmd,
            emit_variants_dir=emit_dir,
        )
        assert rep.ok is False
        assert not sentinel.exists(), f"bench_cmd ran despite failed gate #{idx}"
        assert not emit_dir.exists(), f"emit_variants_dir created despite failed gate #{idx}"

    # (b) `--bench` alone raises ValueError and CLI returns exit 2 with valid JSON envelope.
    _patch_pipeline(ok=True)
    for cuda_present in (False, True):
        monkeypatch.setattr(tune_mod, "_probe_local_cuda_harness", lambda _p=cuda_present: _p)
        with pytest.raises(ValueError):
            tune_file(
                src,
                target_accelerator="sm_80",
                variants=["native_assume", "lower_auto"],
                bench=True,
            )
    rc = cli_main(
        [
            "tune",
            str(src),
            "--target-accelerator",
            "sm_80",
            "--variants",
            "native_assume,lower_auto",
            "--bench",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    err_payload = json.loads(captured.out)
    assert err_payload["ok"] is False
    assert err_payload["error"]["type"] == "ValueError"

    # (c) All-disqualified parity returns ok=False, recommended=None, pareto_frontier=[]
    #     and serializes cleanly with allow_nan=False.
    bad_parity_path = tmp_path / "bad_parity.json"
    bad_parity_path.write_text(
        json.dumps(
            {
                "native_assume": {"latency_us": 12.0, "max_abs_diff": 0.5},
                "lower_auto": {"latency_us": 10.0, "max_abs_diff": -0.01},
            }
        ),
        encoding="utf-8",
    )
    rep_bad = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        bench=True,
        bench_results=bad_parity_path,
        max_abs_diff_tol=1e-4,
    )
    assert rep_bad.ok is False
    assert rep_bad.recommended is None
    assert rep_bad.pareto_frontier == []
    serialized = json.dumps(rep_bad.to_dict(), allow_nan=False)
    assert json.loads(serialized)["recommended"] is None


def test_t5_audit_ptx_fail_closed_exact_500kb_boundary_and_15key_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Phase 8.3 Tier-5 fail-closed matrix:
    - `mover audit <file> --ptx --json` without `--target-accelerator` exits 2 with JSON error.
    - Exact `MAX_SIDECAR_IR_BYTES` (500,000 B) sidecar is parsed; `500,001 B` sidecar is skipped.
    - `ptx_scan=False` preserves exact 15 top-level JSON keys and leaves the audited repo read-only.
    """
    from typing import Any

    import mover.audit as audit_mod
    from mover.audit import MAX_SIDECAR_IR_BYTES, audit_directory

    expected_15_keys = {
        "root",
        "ok",
        "files_scanned",
        "files_passed",
        "files_failed",
        "files_errored",
        "functions_checked",
        "obligations",
        "axioms_total",
        "entrypoint_preconditions_total",
        "warnings_total",
        "cache",
        "files",
        "axioms_by_file",
        "top_suggestions",
    }

    repo = tmp_path / "audited_repo"
    repo.mkdir()
    src = repo / "tiny.mojo"
    src.write_text("def id_fn(x: Int64) -> Int64:\n    return x\n", encoding="utf-8")

    # 1. CLI `--ptx` without `--target-accelerator` fails closed with exit 2 + JSON envelope.
    rc = cli_main(["audit", str(src), "--ptx", "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    err_payload = json.loads(captured.out)
    assert err_payload["ok"] is False
    assert err_payload["error"]["type"] == "ValueError"

    # 2. Exact 500,000 B vs 500,001 B sidecar boundary + 15-key compat + read-only repo.
    before_entries = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))

    def _fake_emit_ll(compile_src: Path, *, cache_dir: Path, **_kw: Any) -> Path:
        ll_path = cache_dir / "tiny.ll"
        ll_path.write_text(
            'source_filename = "tiny.mojo"\ndefine i64 @id_fn(i64 %x) {\n  ret i64 %x\n}\n',
            encoding="utf-8",
        )
        exact_sidecar = cache_dir / "tiny_nvptx64_exact.ll"
        exact_prefix = 'source_filename = "exact.mojo"\n; '
        exact_body = exact_prefix + ("a" * (MAX_SIDECAR_IR_BYTES - len(exact_prefix)))
        assert len(exact_body.encode("utf-8")) == MAX_SIDECAR_IR_BYTES
        exact_sidecar.write_text(exact_body, encoding="utf-8")

        over_sidecar = cache_dir / "tiny_nvptx64_over.ll"
        over_prefix = 'source_filename = "over.mojo"\n; '
        over_body = over_prefix + ("b" * (MAX_SIDECAR_IR_BYTES + 1 - len(over_prefix)))
        assert len(over_body.encode("utf-8")) == MAX_SIDECAR_IR_BYTES + 1
        over_sidecar.write_text(over_body, encoding="utf-8")
        return ll_path

    monkeypatch.setattr(audit_mod, "emit_verify_llvm", _fake_emit_ll)

    rep = audit_directory(
        repo,
        include_imports=True,
        ptx_scan=False,
        include_suggest=False,
        use_cache=False,
    )
    assert rep.ok is True
    assert len(rep.skipped_oversized_sidecars) == 1
    assert rep.skipped_oversized_sidecars[0]["sidecar"] == "tiny_nvptx64_over.ll"
    assert rep.skipped_oversized_sidecars[0]["bytes"] == MAX_SIDECAR_IR_BYTES + 1
    assert set(rep.to_dict().keys()) == expected_15_keys
    after_entries = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))
    assert after_entries == before_entries
