"""Unit and integration tests for F27: Actionable Missing-Precondition Synthesis."""

from __future__ import annotations

from pathlib import Path

from mover.cli import _report_to_dict
from mover.diagnostics import (
    INT32_MAX,
    INT32_MIN,
    INT64_MAX,
    INT64_MIN,
    UINT32_MAX,
    build_candidate_preconditions,
)
from mover.pipeline import verify_file

ALLOWED_CONFIDENCES = {"high", "medium", "low"}


def _assert_no_axiom(cands) -> None:
    for c in cands:
        assert "axiom" not in c.contract_mojo.lower(), f"Forbidden axiom in {c.contract_mojo!r}"
        assert "axiom" not in c.contract_comment.lower(), (
            f"Forbidden axiom in {c.contract_comment!r}"
        )
        assert c.confidence in ALLOWED_CONFIDENCES
        assert c.contract_mojo.strip()
        assert c.contract_comment.strip()
        assert c.rationale.strip()


def test_proven_always_empty() -> None:
    for kind in ("prove", "ensures", "call_requires", "invariant_entry", "invariant_step"):
        cands = build_candidate_preconditions(
            status="PROVEN",
            kind=kind,
            detail="prove(...) proven",
            counterexample={"n": -1},
            fp_req_kind="isfinite",
            fp_var_name="x",
        )
        assert cands == ()


def test_overflow_boundaries_and_unguarded_unknown() -> None:
    for val, expected_substr in [
        (INT64_MAX, "n <= 65536"),
        (INT32_MAX, "n <= 65536"),
        (UINT32_MAX, "n <= 65536"),
        (INT64_MIN, "n >= 0"),
        (INT32_MIN, "n >= 0"),
    ]:
        cands = build_candidate_preconditions(
            status="FAILED",
            kind="prove",
            detail="prove failed",
            counterexample={"n": val},
        )
        _assert_no_axiom(cands)
        assert any(c.category == "overflow" and expected_substr in c.contract_mojo for c in cands)

    unk_cands = build_candidate_preconditions(
        status="UNKNOWN",
        kind="prove",
        detail="nonlinear overflow",
        counterexample={},
        unknown_reason="overflow_unguarded",
        source_snippet="prove(rows * stride >= 0)",
    )
    _assert_no_axiom(unk_cands)
    assert any(c.category == "overflow" and "rows" in c.contract_mojo for c in unk_cands)


def test_alignment_nonnull_disjointness_categories() -> None:
    c_align = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="`prove_aligned[16]` pointer obligation",
        counterexample={"addr(buf)": 4},
    )
    _assert_no_axiom(c_align)
    assert any(
        c.category == "alignment"
        and c.contract_mojo == "requires_aligned[16](buf)"
        and c.contract_comment == "# @requires_aligned[16](buf)"
        for c in c_align
    )

    c_align_snip = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="`prove_aligned[32]` pointer obligation",
        counterexample={},
        source_snippet="prove_aligned[32](out_ptr)",
    )
    _assert_no_axiom(c_align_snip)
    assert any(
        c.category == "alignment" and c.contract_mojo == "requires_aligned[32](out_ptr)"
        for c in c_align_snip
    )

    c_nn = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="`prove_nonnull` pointer obligation",
        counterexample={"addr(p)": 0},
    )
    _assert_no_axiom(c_nn)
    assert any(c.category == "nonnull" and c.contract_mojo == "requires_nonnull(p)" for c in c_nn)

    # Disjointness often has empty counterexample; must parse from source_snippet.
    c_disj = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="`prove_disjoint` pointer obligation",
        counterexample={},
        source_snippet="prove_disjoint(dst, src)",
    )
    _assert_no_axiom(c_disj)
    assert any(
        c.category == "disjointness" and c.contract_mojo == "requires_disjoint(dst, src)"
        for c in c_disj
    )

    c_slices = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="`prove_disjoint_slices` pointer obligation",
        counterexample={},
        source_snippet="prove_disjoint_slices(s1, s2)",
    )
    _assert_no_axiom(c_slices)
    assert any(
        c.category == "disjointness" and c.contract_mojo == "requires_disjoint_slices(s1, s2)"
        for c in c_slices
    )


def test_div_mod_bounds_float_callee_bank_loop() -> None:
    c_div = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="prove(n > 0)",
        counterexample={"d": 0},
        source_snippet="var q = x // d",
    )
    _assert_no_axiom(c_div)
    assert any(c.category == "div_mod" and c.contract_mojo == "requires(d > 0)" for c in c_div)

    c_len = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="prove(idx >= 0 and idx < len(buf))",
        counterexample={"idx": 0, "len(buf)": 0},
    )
    _assert_no_axiom(c_len)
    assert any(
        c.category == "bounds" and c.contract_mojo == "requires(idx < len(buf))" for c in c_len
    )

    c_neg = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="prove(n >= 0)",
        counterexample={"n": -1},
    )
    _assert_no_axiom(c_neg)
    assert any(c.category == "bounds" and c.contract_mojo == "requires(n >= 0)" for c in c_neg)

    for req_k in ("isfinite", "positive", "nonneg"):
        c_fp = build_candidate_preconditions(
            status="FAILED",
            kind="prove",
            detail=f"prove_{req_k}(%0) failed",
            counterexample={},
            fp_req_kind=req_k,
            fp_var_name="x",
        )
        _assert_no_axiom(c_fp)
        assert any(
            c.category == "float"
            and c.contract_mojo == f"requires_{req_k}(x)"
            and c.contract_comment == f"# @requires_{req_k}(x)"
            and c.confidence == "high"
            for c in c_fp
        )

    c_callee = build_candidate_preconditions(
        status="FAILED",
        kind="call_requires",
        detail="call to `helper` satisfies `requires`",
        counterexample={"n": 0},
        callee_name="helper",
        callee_snippet="requires(n > 0)",
    )
    _assert_no_axiom(c_callee)
    assert any(
        c.category == "callee_precondition" and c.contract_mojo == "requires(n > 0)"
        for c in c_callee
    )

    c_bank = build_candidate_preconditions(
        status="FAILED",
        kind="prove",
        detail="`prove_bank_conflict_free[4]` shared-memory bank-conflict check",
        counterexample={"tid1": 0, "tid2": 1, "bank": 0},
    )
    _assert_no_axiom(c_bank)
    assert any(c.category == "bank_conflict" for c in c_bank)

    c_loop = build_candidate_preconditions(
        status="FAILED",
        kind="invariant_step",
        detail="loop invariant step",
        counterexample={"i": -1},
    )
    _assert_no_axiom(c_loop)
    assert any(c.category == "loop" for c in c_loop)


def test_real_mojo_scalar_pointer_float_and_comments_roundtrip(tmp_path: Path) -> None:
    mojo_src = tmp_path / "f27_pure.mojo"
    mojo_src.write_text(
        """from mover import (
    prove,
    prove_aligned,
    prove_disjoint,
    prove_isfinite,
    prove_nonnull,
    prove_positive,
    requires,
)

@export
def ok_fn(n: Int) -> Int:
    requires(n >= 0)
    prove(n >= 0)
    return n

@export
def fail_scalar(n: Int) -> Int:
    prove(n >= 0)
    return n

@export
def fail_ptr(p: Pointer[Float32, MutAnyOrigin], q: Pointer[Float32, MutAnyOrigin]):
    prove_aligned[16](p)
    prove_nonnull(p)
    prove_disjoint(p, q)

@export
def fail_fp(x: Float32, eps: Float32) -> Float32:
    prove_isfinite(x)
    prove_positive(eps)
    return x + eps
""",
        encoding="utf-8",
    )
    report = verify_file(mojo_src, cache_dir=tmp_path / "cache", use_cache=False)
    payload = _report_to_dict(report)

    ok_obs = [ob for ob in payload["obligations"] if ob["function"] == "ok_fn"]
    assert ok_obs and all(ob["status"] == "PROVEN" for ob in ok_obs)
    assert all(ob["candidate_preconditions"] == [] for ob in ok_obs)

    failed_obs = [ob for ob in payload["obligations"] if ob["status"] == "FAILED"]
    assert len(failed_obs) >= 6
    categories_seen: set[str] = set()
    for ob in failed_obs:
        assert ob["hint"], f"Missing hint on failed obligation {ob}"
        cands = ob["candidate_preconditions"]
        assert len(cands) >= 1, f"Missing candidate_preconditions on {ob}"
        for c in cands:
            assert set(c.keys()) == {
                "contract_mojo",
                "contract_comment",
                "category",
                "confidence",
                "rationale",
            }
            assert c["confidence"] in ALLOWED_CONFIDENCES
            assert "axiom" not in c["contract_mojo"].lower()
            assert "axiom" not in c["contract_comment"].lower()
            categories_seen.add(c["category"])

    assert {"bounds", "alignment", "nonnull", "disjointness", "float"} <= categories_seen

    # Now test `--comments` preservation through `_remap_report_locs` AND closed-loop repair!
    comment_src = tmp_path / "f27_comment_fp.mojo"
    comment_src.write_text(
        """@export
def scale_finite(x: Float32) -> Float32:
    # @prove_isfinite(x)
    return x * Float32(2.0)
""",
        encoding="utf-8",
    )
    c_report = verify_file(
        comment_src, cache_dir=tmp_path / "cache", desugar_comments=True, use_cache=False
    )
    assert not c_report.ok
    c_payload = _report_to_dict(c_report)
    fp_failed = [ob for ob in c_payload["obligations"] if ob["status"] == "FAILED"]
    assert len(fp_failed) == 1
    assert fp_failed[0]["hint"] is not None
    cands = fp_failed[0]["candidate_preconditions"]
    assert len(cands) >= 1
    assert cands[0]["category"] == "float"
    assert cands[0]["contract_comment"] == "# @requires_isfinite(x)"

    # Inject synthesized contract_comment into source and re-verify -> PASS!
    comment_src.write_text(
        f"""@export
def scale_finite(x: Float32) -> Float32:
    {cands[0]["contract_comment"]}
    # @prove_isfinite(x)
    return x * Float32(2.0)
""",
        encoding="utf-8",
    )
    repaired = verify_file(
        comment_src, cache_dir=tmp_path / "cache", desugar_comments=True, use_cache=False
    )
    assert repaired.ok
    repaired_payload = _report_to_dict(repaired)
    assert all(ob["candidate_preconditions"] == [] for ob in repaired_payload["obligations"])
