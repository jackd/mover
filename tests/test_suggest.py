"""Unit and real-Mojo integration tests for `mover suggest` (F14)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from mover.cli import main as cli_main
from mover.pipeline import suggest_file
from mover.prover import (
    DivRemRewriteFact,
    ProvenFunctionFacts,
    ProvenModuleFacts,
    VerificationReport,
)
from mover.suggest import suggest_contracts_for_module
from mover.vir import (
    I1_TYPE,
    I64_TYPE,
    PTR_TYPE,
    VOID_TYPE,
    BasicBlock,
    BinOpInst,
    BrTerm,
    CondBrTerm,
    FCmpInst,
    FPBinOpInst,
    GepInst,
    ICmpInst,
    IntrinsicInst,
    Operand,
    Param,
    PhiInst,
    PtrContractInst,
    RetTerm,
    SourceLoc,
    UnknownInst,
    VIRFunction,
    VIRModule,
    VIRType,
)

F32_TYPE = VIRType(kind="float", bits=32, raw="float")
V4F32_TYPE = VIRType(kind="float", bits=32, vec_lanes=4, raw="<4 x float>")
SPAN_TYPE = VIRType(kind="struct", bits=0, fields=(PTR_TYPE, I64_TYPE), raw="{ ptr, i64 }")

REQUIRED_TOP_KEYS = {
    "source_file",
    "functions_scanned",
    "already_proven_summary",
    "suggestions",
}
REQUIRED_SUGGESTION_KEYS = {
    "category",
    "impact",
    "function",
    "ir_line",
    "line",
    "contract_comment",
    "contract_mojo",
    "reason",
    "expected_unlock",
    "trust_note",
}
VALID_CATEGORIES = {"alignment", "div_rem", "loop_bounds", "aliasing", "float_math"}


def _make_empty_report(facts: ProvenModuleFacts | None = None) -> VerificationReport:
    return VerificationReport(
        source_file="synthetic.mojo",
        proven_facts=facts if facts is not None else ProvenModuleFacts(),
    )


def _assert_no_axioms(suggestions: list) -> None:
    for s in suggestions:
        assert "axiom" not in s.contract_mojo.lower(), (
            f"Forbidden axiom proposal: {s.contract_mojo}"
        )
        assert "axiom" not in s.contract_comment.lower(), (
            f"Forbidden axiom proposal: {s.contract_comment}"
        )
        assert s.trust_note, "Every suggestion must include a trust_note"


# ---------------------------------------------------------------------------
# Unit tests for all 5 detectors, deduplication, and ProvenFunctionFacts filter
# ---------------------------------------------------------------------------


def test_detector_alignment_and_dedup_and_proven_filter() -> None:
    loc = SourceLoc(file="synthetic.mojo", line=10, column=5)
    fn = VIRFunction(
        name="@vec_copy",
        display_name="vec_copy",
        params=[Param("%out_ptr", PTR_TYPE), Param("%in_ptr", PTR_TYPE)],
        ret_ty=VOID_TYPE,
        is_user_defined=True,
        loc=SourceLoc(file="synthetic.mojo", line=1, column=1),
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    UnknownInst(
                        dest="%v0",
                        ty=V4F32_TYPE,
                        raw="%v0 = load <4 x float>, ptr %in_ptr, align 1",
                        loc=loc,
                        ir_line=10,
                    ),
                    GepInst(
                        dest="%in1",
                        base=Operand(var="%in_ptr", ty=PTR_TYPE),
                        elem_bytes=4,
                        index=Operand(const_int=4, ty=I64_TYPE),
                    ),
                    UnknownInst(
                        dest="%v1",
                        ty=V4F32_TYPE,
                        raw="%v1 = load <4 x float>, ptr %in1, align 1",
                        loc=loc,
                        ir_line=12,
                    ),
                    UnknownInst(
                        dest=None,
                        ty=VOID_TYPE,
                        raw="store <4 x float> %v0, ptr %out_ptr, align 1",
                        loc=loc,
                        ir_line=14,
                    ),
                ],
                terminator=RetTerm(),
            )
        ],
    )
    mod = VIRModule(source_file="synthetic.mojo", functions={"@vec_copy": fn})
    report = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report()
    )
    _assert_no_axioms(report.suggestions)

    align_suggs = [s for s in report.suggestions if s.category == "alignment"]
    assert len(align_suggs) == 2
    by_contract = {s.contract_mojo: s for s in align_suggs}
    assert "requires_aligned[16](in_ptr)" in by_contract
    assert "requires_aligned[16](out_ptr)" in by_contract
    # Deduplication cites site count for the 2 loads from in_ptr
    assert "2 load/store site(s)" in by_contract["requires_aligned[16](in_ptr)"].reason

    # Once ProvenFunctionFacts marks all three lines as upgraded, alignment suggestions disappear
    proven = ProvenModuleFacts(
        functions={
            "@vec_copy": ProvenFunctionFacts(
                linkage_name="@vec_copy",
                display_name="vec_copy",
                mem_align_upgrades={10: 16, 12: 16, 14: 16},
                param_align={0: 16, 1: 16},
            )
        }
    )
    report2 = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report(proven)
    )
    assert [s for s in report2.suggestions if s.category == "alignment"] == []
    assert report2.already_proven_summary["mem_align_upgrades"] == 3


def test_detector_div_rem_const_pow2_and_dynamic() -> None:
    fn = VIRFunction(
        name="@div_kernel",
        display_name="div_kernel",
        params=[Param("%n", I64_TYPE), Param("%d", I64_TYPE)],
        ret_ty=I64_TYPE,
        is_user_defined=True,
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    BinOpInst(
                        dest="%q1",
                        op="sdiv",
                        ty=I64_TYPE,
                        lhs=Operand(var="%n", ty=I64_TYPE),
                        rhs=Operand(const_int=4, ty=I64_TYPE),
                        ir_line=20,
                    ),
                    BinOpInst(
                        dest="%r2",
                        op="srem",
                        ty=I64_TYPE,
                        lhs=Operand(var="%n", ty=I64_TYPE),
                        rhs=Operand(var="%d", ty=I64_TYPE),
                        ir_line=21,
                    ),
                ],
                terminator=RetTerm(val=Operand(var="%r2", ty=I64_TYPE)),
            )
        ],
    )
    mod = VIRModule(source_file="synthetic.mojo", functions={"@div_kernel": fn})
    report = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report()
    )
    _assert_no_axioms(report.suggestions)

    div_suggs = [s for s in report.suggestions if s.category == "div_rem"]
    contracts = {s.contract_mojo for s in div_suggs}
    assert "requires(n >= 0)" in contracts
    assert "requires(d > 0 and (d & (d - 1)) == 0)" in contracts

    # Filter out when already proven
    proven = ProvenModuleFacts(
        functions={
            "@div_kernel": ProvenFunctionFacts(
                linkage_name="@div_kernel",
                display_name="div_kernel",
                div_rem_rewrites={
                    20: DivRemRewriteFact(
                        ir_line=20, op="sdiv", nonneg_operands=True, const_pow2_shift=2
                    ),
                    21: DivRemRewriteFact(
                        ir_line=21, op="srem", nonneg_operands=True, dynamic_pow2_divisor=True
                    ),
                },
            )
        }
    )
    report2 = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report(proven)
    )
    assert [s for s in report2.suggestions if s.category == "div_rem"] == []
    assert report2.already_proven_summary["div_rem_rewrites"] == 2


def test_detector_loop_bounds_inner_guard() -> None:
    fn = VIRFunction(
        name="@loop_kernel",
        display_name="loop_kernel",
        params=[Param("%num_cols", I64_TYPE)],
        ret_ty=VOID_TYPE,
        is_user_defined=True,
        blocks=[
            BasicBlock(
                label="entry", instructions=[], terminator=BrTerm(target="header", ir_line=5)
            ),
            BasicBlock(
                label="header",
                instructions=[
                    PhiInst(
                        dest="%i",
                        ty=I64_TYPE,
                        incoming=(
                            (Operand(const_int=0, ty=I64_TYPE), "entry"),
                            (Operand(var="%i_next", ty=I64_TYPE), "latch"),
                        ),
                    ),
                    ICmpInst(
                        dest="%hdr_cmp",
                        pred="slt",
                        ty=I64_TYPE,
                        lhs=Operand(var="%i", ty=I64_TYPE),
                        rhs=Operand(const_int=16, ty=I64_TYPE),
                    ),
                ],
                terminator=CondBrTerm(
                    cond=Operand(var="%hdr_cmp", ty=I1_TYPE),
                    true_target="body",
                    false_target="exit",
                    ir_line=10,
                ),
            ),
            BasicBlock(
                label="body",
                instructions=[
                    BinOpInst(
                        dest="%off",
                        op="mul",
                        ty=I64_TYPE,
                        lhs=Operand(var="%i", ty=I64_TYPE),
                        rhs=Operand(const_int=4, ty=I64_TYPE),
                        ir_line=15,
                    ),
                    ICmpInst(
                        dest="%guard",
                        pred="slt",
                        ty=I64_TYPE,
                        lhs=Operand(var="%off", ty=I64_TYPE),
                        rhs=Operand(var="%num_cols", ty=I64_TYPE),
                    ),
                ],
                terminator=CondBrTerm(
                    cond=Operand(var="%guard", ty=I1_TYPE),
                    true_target="then",
                    false_target="latch",
                    ir_line=16,
                ),
            ),
            BasicBlock(
                label="then", instructions=[], terminator=BrTerm(target="latch", ir_line=18)
            ),
            BasicBlock(
                label="latch",
                instructions=[
                    BinOpInst(
                        dest="%i_next",
                        op="add",
                        ty=I64_TYPE,
                        lhs=Operand(var="%i", ty=I64_TYPE),
                        rhs=Operand(const_int=1, ty=I64_TYPE),
                        ir_line=20,
                    )
                ],
                terminator=BrTerm(target="header", ir_line=21),
            ),
            BasicBlock(label="exit", instructions=[], terminator=RetTerm()),
        ],
    )
    mod = VIRModule(source_file="synthetic.mojo", functions={"@loop_kernel": fn})
    report = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report()
    )
    _assert_no_axioms(report.suggestions)

    lb_suggs = [s for s in report.suggestions if s.category == "loop_bounds"]
    assert len(lb_suggs) == 1
    assert lb_suggs[0].ir_line == 16
    assert "num_cols % 4 == 0" in lb_suggs[0].contract_mojo

    # Filter out when branch_folds covers ir_line=16
    proven = ProvenModuleFacts(
        functions={
            "@loop_kernel": ProvenFunctionFacts(
                linkage_name="@loop_kernel",
                display_name="loop_kernel",
                branch_folds={16: True},
            )
        }
    )
    report2 = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report(proven)
    )
    assert [s for s in report2.suggestions if s.category == "loop_bounds"] == []
    assert report2.already_proven_summary["branch_folds"] == 1


def test_detector_aliasing_and_noalias_filter() -> None:
    fn = VIRFunction(
        name="@saxpy",
        display_name="saxpy",
        params=[Param("%out_ptr", PTR_TYPE), Param("%in_ptr", PTR_TYPE)],
        ret_ty=VOID_TYPE,
        is_user_defined=True,
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    UnknownInst(
                        dest="%v",
                        ty=F32_TYPE,
                        raw="%v = load float, ptr %in_ptr, align 4",
                        ir_line=30,
                    ),
                    UnknownInst(
                        dest=None,
                        ty=VOID_TYPE,
                        raw="store float %v, ptr %out_ptr, align 4",
                        ir_line=31,
                    ),
                ],
                terminator=RetTerm(),
            )
        ],
    )
    mod = VIRModule(source_file="synthetic.mojo", functions={"@saxpy": fn})
    report = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report()
    )
    _assert_no_axioms(report.suggestions)

    alias_suggs = [s for s in report.suggestions if s.category == "aliasing"]
    assert len(alias_suggs) == 1
    assert alias_suggs[0].contract_mojo == "requires_disjoint(out_ptr, in_ptr)"
    assert "requires_disjoint_slices" in alias_suggs[0].trust_note

    proven = ProvenModuleFacts(
        functions={
            "@saxpy": ProvenFunctionFacts(
                linkage_name="@saxpy",
                display_name="saxpy",
                param_noalias=frozenset({0}),
            )
        }
    )
    report2 = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report(proven)
    )
    assert [s for s in report2.suggestions if s.category == "aliasing"] == []
    assert report2.already_proven_summary["param_noalias"] == 1


def test_detector_float_math_and_fmf_filter() -> None:
    fn = VIRFunction(
        name="@norm_fp",
        display_name="norm_fp",
        params=[Param("%in_ptr", PTR_TYPE), Param("%eps", F32_TYPE)],
        ret_ty=F32_TYPE,
        is_user_defined=True,
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    UnknownInst(
                        dest="%x",
                        ty=F32_TYPE,
                        raw="%x = load float, ptr %in_ptr, align 4",
                        ir_line=40,
                    ),
                    IntrinsicInst(
                        dest="%m",
                        name="fp_maxnum",
                        ty=F32_TYPE,
                        args=(
                            Operand(var="%x", ty=F32_TYPE),
                            Operand(const_float=0.0, ty=F32_TYPE),
                        ),
                        ir_line=41,
                    ),
                    FPBinOpInst(
                        dest="%sum",
                        op="fadd",
                        ty=F32_TYPE,
                        lhs=Operand(var="%m", ty=F32_TYPE),
                        rhs=Operand(var="%eps", ty=F32_TYPE),
                        ir_line=42,
                    ),
                    IntrinsicInst(
                        dest="%rsq",
                        name="fp_rsqrt",
                        ty=F32_TYPE,
                        args=(Operand(var="%sum", ty=F32_TYPE),),
                        ir_line=43,
                    ),
                    FPBinOpInst(
                        dest="%q",
                        op="fdiv",
                        ty=F32_TYPE,
                        lhs=Operand(const_float=1.0, ty=F32_TYPE),
                        rhs=Operand(var="%eps", ty=F32_TYPE),
                        ir_line=44,
                    ),
                    FCmpInst(
                        dest="%gt",
                        pred="ogt",
                        ty=F32_TYPE,
                        lhs=Operand(var="%x", ty=F32_TYPE),
                        rhs=Operand(const_float=0.0, ty=F32_TYPE),
                        ir_line=45,
                    ),
                ],
                terminator=RetTerm(val=Operand(var="%rsq", ty=F32_TYPE)),
            )
        ],
    )
    mod = VIRModule(source_file="synthetic.mojo", functions={"@norm_fp": fn})
    report = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report()
    )
    _assert_no_axioms(report.suggestions)

    fp_suggs = [s for s in report.suggestions if s.category == "float_math"]
    contracts = {s.contract_mojo for s in fp_suggs}
    assert "requires_positive(eps)" in contracts
    assert "requires_isfinite(in_ptr)" in contracts

    # Schema & formatting checks
    payload = report.to_dict()
    assert set(payload.keys()) == REQUIRED_TOP_KEYS
    for item in payload["suggestions"]:
        assert set(item.keys()) == REQUIRED_SUGGESTION_KEYS
        assert item["category"] in VALID_CATEGORIES
    text_comments = report.format_text(style="comments")
    text_mojo = report.format_text(style="mojo")
    assert "# @requires_positive(eps)" in text_comments
    assert "Propose : requires_positive(eps)" in text_mojo

    # Filter out once proven
    proven = ProvenModuleFacts(
        functions={
            "@norm_fp": ProvenFunctionFacts(
                linkage_name="@norm_fp",
                display_name="norm_fp",
                fp_fast_math_flags={
                    41: ("nnan", "ninf"),
                    43: ("nnan", "ninf"),
                    44: ("nnan",),
                    45: ("nnan", "ninf"),
                },
            )
        }
    )
    report2 = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report(proven)
    )
    assert [s for s in report2.suggestions if s.category == "float_math"] == []
    assert report2.already_proven_summary["fp_fast_math_flags"] == 4


# ---------------------------------------------------------------------------
# Real-Mojo integration & CLI tests
# ---------------------------------------------------------------------------


def test_cli_suggest_real_mojo_unannotated_and_annotated_drop(tmp_path: Path, capsys) -> None:
    unannotated = tmp_path / "unannotated_kernel.mojo"
    source_body = """from std.memory import Pointer
from layout import Coord, TileTensor, row_major


@export
def scale_div_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int,
    eps: Float32,
):
    var inp = TileTensor(in_ptr, row_major(Coord(n)))
    var out = TileTensor(out_ptr, row_major(Coord(n)))
    var blocks = n // 4
    var inv_eps = Float32(1.0) / eps
    for b in range(blocks):
        var off = b * 4
        if off < n:
            var v = inp.load[width=4, alignment=1]((off,))
            out.store[width=4, alignment=1]((off,), v * inv_eps)


def main():
    pass
"""
    unannotated.write_text(source_body, encoding="utf-8")
    orig_stat = os.stat(unannotated)

    # 1. JSON mode on unannotated kernel
    rc = cli_main(["suggest", str(unannotated), "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert set(payload.keys()) == REQUIRED_TOP_KEYS
    assert isinstance(payload["functions_scanned"], int)
    assert payload["functions_scanned"] >= 1
    assert len(payload["suggestions"]) >= 3

    cats = {s["category"] for s in payload["suggestions"]}
    assert "alignment" in cats
    assert "div_rem" in cats
    assert "aliasing" in cats
    assert "float_math" in cats

    for s in payload["suggestions"]:
        assert set(s.keys()) == REQUIRED_SUGGESTION_KEYS
        assert s["category"] in VALID_CATEGORIES
        assert s["contract_comment"].startswith("# @requires")
        assert s["contract_mojo"].startswith("requires")
        assert "axiom" not in s["contract_mojo"].lower()
        assert "axiom" not in s["contract_comment"].lower()
        assert s["line"] is None or isinstance(s["line"], int)

    # Strict read-only check: mtime and content unchanged
    after_stat = os.stat(unannotated)
    assert after_stat.st_mtime_ns == orig_stat.st_mtime_ns
    assert unannotated.read_text(encoding="utf-8") == source_body

    # 2. Human-readable `--style comments` vs `--style mojo`
    rc_c = cli_main(["suggest", str(unannotated), "--style", "comments"])
    assert rc_c == 0
    txt_c = capsys.readouterr().out
    assert "# @requires" in txt_c

    rc_m = cli_main(["suggest", str(unannotated), "--style", "mojo"])
    assert rc_m == 0
    txt_m = capsys.readouterr().out
    assert "Propose : requires" in txt_m
    assert "# @requires" not in txt_m

    # 3. Annotated version drops the satisfied suggestions
    annotated = tmp_path / "annotated_kernel.mojo"
    annotated.write_text(
        """from std.memory import Pointer
from layout import Coord, TileTensor, row_major


@export
def scale_div_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int,
    eps: Float32,
):
    # @requires(n > 0 and n <= 65536 and n % 4 == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](in_ptr)
    # @requires_disjoint(out_ptr, in_ptr)
    # @requires_positive(eps)
    # @requires_isfinite(in_ptr)
    var inp = TileTensor(in_ptr, row_major(Coord(n)))
    var out = TileTensor(out_ptr, row_major(Coord(n)))
    var blocks = n // 4
    var inv_eps = Float32(1.0) / eps
    for b in range(blocks):
        var off = b * 4
        if off < n:
            var v = inp.load[width=4, alignment=1]((off,))
            out.store[width=4, alignment=1]((off,), v * inv_eps)


def main():
    pass
""",
        encoding="utf-8",
    )
    rc_ann = cli_main(["suggest", str(annotated), "--comments", "--json"])
    assert rc_ann == 0
    ann_payload = json.loads(capsys.readouterr().out)
    assert len(ann_payload["suggestions"]) < len(payload["suggestions"])
    ann_contracts = {s["contract_mojo"] for s in ann_payload["suggestions"]}
    assert "requires_aligned[16](out_ptr)" not in ann_contracts
    assert "requires_aligned[16](in_ptr)" not in ann_contracts
    assert "requires_disjoint(out_ptr, in_ptr)" not in ann_contracts
    assert "requires(n >= 0)" not in ann_contracts
    assert ann_payload["already_proven_summary"]["mem_align_upgrades"] >= 2
    assert ann_payload["already_proven_summary"]["div_rem_rewrites"] >= 1


def test_cli_suggest_on_stripped_max_gpu_softmax(tmp_path: Path, capsys) -> None:
    """Roadmap Exit Criterion: detect missing contracts on an unannotated MAX GPU kernel."""
    repo_root = Path(__file__).resolve().parents[1]
    orig_max = repo_root / "benchmarks" / "max_kernels" / "max_gpu_softmax.mojo"
    assert orig_max.is_file()

    # Strip all `# @...` comment contracts into a temporary copy
    stripped_lines = [
        line
        for line in orig_max.read_text(encoding="utf-8").splitlines()
        if not re.match(r"^\s*#\s*@", line)
    ]
    stripped = tmp_path / "max_gpu_softmax_unannotated.mojo"
    stripped.write_text("\n".join(stripped_lines) + "\n", encoding="utf-8")

    rc = cli_main(["suggest", str(stripped), "--target-accelerator", "sm_80", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload["functions_scanned"], int)
    assert payload["functions_scanned"] >= 1
    assert any(s["function"] == "max_softmax_gpu_block" for s in payload["suggestions"])
    cats = {s["category"] for s in payload["suggestions"]}
    assert "alignment" in cats
    assert "div_rem" in cats
    assert "aliasing" in cats
    assert "float_math" in cats
    for s in payload["suggestions"]:
        assert "axiom" not in s["contract_mojo"].lower()


def test_cli_suggest_errors_return_rc2_with_json_envelope(tmp_path: Path, capsys) -> None:
    missing = tmp_path / "does_not_exist.mojo"
    rc_missing = cli_main(["suggest", str(missing), "--json"])
    assert rc_missing == 2
    err_missing = json.loads(capsys.readouterr().out)
    assert err_missing["ok"] is False
    assert err_missing["passed"] is False
    assert err_missing["error"]["type"] == "FileNotFoundError"

    broken = tmp_path / "broken_syntax.mojo"
    broken.write_text("def broken(:\n    pass\n", encoding="utf-8")
    rc_broken = cli_main(["suggest", str(broken), "--json"])
    assert rc_broken == 2
    err_broken = json.loads(capsys.readouterr().out)
    assert err_broken["ok"] is False
    assert err_broken["error"]["type"] == "MojoCompileError"


def test_suggest_skips_already_declared_disjoint_pairs_unit() -> None:
    """Detector 4 skips `(w_idx, o_idx)` pairs already declared via `requires_disjoint`."""
    fn = VIRFunction(
        name="@gather_3ptr",
        display_name="gather_3ptr",
        params=[
            Param(name="%out_ptr", ty=PTR_TYPE),
            Param(name="%table_ptr", ty=PTR_TYPE),
            Param(name="%idx_ptr", ty=PTR_TYPE),
        ],
        ret_ty=VOID_TYPE,
        is_user_defined=True,
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    PtrContractInst(
                        kind="requires_disjoint",
                        ptr_a=Operand(var="%out_ptr", ty=PTR_TYPE),
                        ptr_b=Operand(var="%table_ptr", ty=PTR_TYPE),
                        ir_line=10,
                    ),
                    UnknownInst(
                        dest="%v",
                        ty=F32_TYPE,
                        raw="  %v = load float, ptr %table_ptr, align 4",
                        ir_line=11,
                    ),
                    UnknownInst(
                        dest=None,
                        ty=VOID_TYPE,
                        raw="  store float %v, ptr %out_ptr, align 4",
                        ir_line=12,
                    ),
                ],
                terminator=RetTerm(),
            )
        ],
    )
    mod = VIRModule(source_file="synthetic.mojo", functions={"@gather_3ptr": fn})
    # Empty ProvenModuleFacts (simulating GPU smem / 3-ptr where param_noalias is empty)
    report = suggest_contracts_for_module(
        mod, source_file="synthetic.mojo", report=_make_empty_report()
    )
    _assert_no_axioms(report.suggestions)
    alias_contracts = {s.contract_mojo for s in report.suggestions if s.category == "aliasing"}
    assert "requires_disjoint(out_ptr, table_ptr)" not in alias_contracts
    assert "requires_disjoint(out_ptr, idx_ptr)" in alias_contracts


def test_suggest_file_consecutive_comments_runs_preserve_param_names(tmp_path: Path) -> None:
    """Regression test: Run 2+ of `suggest_file(..., desugar_comments=True)` keeps real names."""
    src = tmp_path / "repro_comments_cache.mojo"
    src.write_text(
        """# @requires(a > 0)
@export
def repro_fn(a: Int, n: Int) -> Int:
    return a + (n // 4)


def main():
    pass
""",
        encoding="utf-8",
    )

    rep1 = suggest_file(src, desugar_comments=True)
    rep2 = suggest_file(src, desugar_comments=True)

    suggs1 = [
        (s.function, s.contract_comment, s.loc.line if s.loc else None) for s in rep1.suggestions
    ]
    suggs2 = [
        (s.function, s.contract_comment, s.loc.line if s.loc else None) for s in rep2.suggestions
    ]
    assert suggs1 == suggs2
    assert any(c == "# @requires(n >= 0)" for _, c, _ in suggs1)
    for _, c, _ in suggs2:
        assert "arg0" not in c
        assert "arg1" not in c


def test_suggest_file_annotated_max_gpu_kernels_skip_existing_disjoint() -> None:
    """Regression test: annotated MAX GPU kernels do not re-suggest existing disjoint pairs."""
    repo_root = Path(__file__).resolve().parents[1]

    softmax_src = repo_root / "benchmarks" / "max_kernels" / "max_gpu_softmax.mojo"
    softmax_rep = suggest_file(softmax_src, desugar_comments=True, target_accelerator="sm_80")
    softmax_alias = {s.contract_mojo for s in softmax_rep.suggestions if s.category == "aliasing"}
    assert "requires_disjoint(out_ptr, in_ptr)" not in softmax_alias

    rmsnorm_src = repo_root / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm.mojo"
    rmsnorm_rep = suggest_file(rmsnorm_src, desugar_comments=True, target_accelerator="sm_80")
    rmsnorm_alias = {s.contract_mojo for s in rmsnorm_rep.suggestions if s.category == "aliasing"}
    assert "requires_disjoint(out_ptr, in_ptr)" not in rmsnorm_alias
    assert "requires_disjoint(out_ptr, gamma_ptr)" not in rmsnorm_alias
