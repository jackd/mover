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

HAS_LLVM20 = shutil.which("opt-20") is not None and shutil.which("llc-20") is not None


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
