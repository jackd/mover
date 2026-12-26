"""Unit and CLI integration tests for 3-way `mover diff --lower`, asm/PTX metrics, and `--json`."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mover.cli import main as cli_main
from mover.diff import (
    CodegenDiffReport,
    FunctionDiffRow,
    parse_asm_functions,
    parse_ptx_functions,
)
from mover.ir_lower import LoweringStats
from mover.prover import VerificationReport

FIXTURES = Path(__file__).parent / "fixtures"
HAS_LLVM20 = shutil.which("opt-20") is not None and shutil.which("llc-20") is not None


def test_parse_asm_elf_hash_comments_local_labels_and_calls() -> None:
    elf_asm = """\
\t.text
kernel_pitfall4_copy:                   # @kernel_pitfall4_copy
.Lkernel_pitfall4_copy$local:
kernel_pitfall4_copy$local:
\tpushq\t%rax
\tcallq\tmemcpy@PLT
\tpopq\t%rax
\tretq
.Lfunc_end0:
\t.size\tkernel_pitfall4_copy, .Lfunc_end0-kernel_pitfall4_copy
"""
    parsed = parse_asm_functions(elf_asm)
    assert "kernel_pitfall4_copy" in parsed
    m = parsed["kernel_pitfall4_copy"]
    assert m.insns == 4
    assert m.call_insns == 1
    assert m.div_insns == 0
    assert m.branch_insns == 0


def test_parse_ptx_counts_calls_v4_mem_byte_mem_and_predicated_branches() -> None:
    ptx = """\
.visible .entry vec_kernel(.param .u64 p0)
{
\t.reg .pred %p<2>;
\t.reg .b32 %r<4>;
\tsetp.ge.s64 %p1, %r0, %r1;
\t@%p1 bra $L__BB0_2;
\t@!%p1 ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%r0];
\tst.global.v4.f32 [%r1], {%r0, %r1, %r2, %r3};
\tld.global.u8 %r0, [%r1];
\tst.global.b8 [%r1], %r0;
\tcall.uni helper_fn, (%r0);
$L__BB0_2:
\tret;
}
"""
    parsed = parse_ptx_functions(ptx)
    assert "vec_kernel" in parsed
    m = parsed["vec_kernel"]
    assert m.insns == 8
    assert m.branch_insns == 1  # predicated ld.global.v4 MUST NOT be counted as a branch
    assert m.call_insns == 1
    assert m.v4_mem_insns == 2
    assert m.byte_mem_insns == 2


def test_codegen_diff_report_3way_markdown_formatting() -> None:
    rep = CodegenDiffReport(
        verification=VerificationReport(source_file="test.mojo", functions_checked=["k"]),
        rows=[
            FunctionDiffRow(
                display_name="k",
                base_insns=20,
                verified_insns=14,
                base_divs=1,
                verified_divs=0,
                base_branches=2,
                verified_branches=1,
                base_calls=1,
                verified_calls=1,
                base_v4_mem=0,
                verified_v4_mem=0,
                base_byte_mem=4,
                verified_byte_mem=4,
                lower_insns=8,
                lower_divs=0,
                lower_branches=0,
                lower_calls=0,
                lower_v4_mem=2,
                lower_byte_mem=0,
            )
        ],
        lower_stats=LoweringStats(functions_lowered=1, div_rem_rewrites_applied=1),
    )
    md = rep.format_markdown()
    assert "Off -> Assume -> Lower" in md
    assert "Calls" in md
    assert "v4 Mem" in md
    assert "Byte Mem" in md
    assert "20 -> 14 -> 8" in md
    assert "1 -> 1 -> 0" in md


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_cli_diff_lower_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    src = FIXTURES / "valid_phase0_kernels.mojo"

    rc_txt = cli_main(["diff", str(src), "--lower"])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "Off -> Assume -> Lower" in out_txt
    assert "kernel_runtime_pow2_div" in out_txt

    rc_json = cli_main(["diff", str(src), "--lower", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert "lower_stats" in payload
    assert payload["lower_stats"]["functions_lowered"] >= 1
    assert "div_rem_rewrites_applied" in payload["lower_stats"]
    assert "noalias_params_added" in payload["lower_stats"]
    assert "alias_scopes_added" in payload["lower_stats"]

    rows = {r["function"]: r for r in payload["codegen_diff"]}
    assert "kernel_vec_affine" in rows
    row = rows["kernel_vec_affine"]
    for key in (
        "insns_off",
        "insns_verified",
        "insns_lower",
        "div_insns_off",
        "div_insns_verified",
        "div_insns_lower",
        "branch_insns_off",
        "branch_insns_verified",
        "branch_insns_lower",
        "call_insns_off",
        "call_insns_verified",
        "call_insns_lower",
        "v4_mem_insns_off",
        "v4_mem_insns_verified",
        "v4_mem_insns_lower",
        "byte_mem_insns_off",
        "byte_mem_insns_verified",
        "byte_mem_insns_lower",
    ):
        assert key in row


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_cli_lower_emit_obj_json_schema(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_obj = tmp_path / "interproc.o"
    rc = cli_main(
        [
            "lower",
            str(FIXTURES / "valid_interproc.mojo"),
            "-o",
            str(out_obj),
            "--emit",
            "obj",
            "--json",
        ]
    )
    assert rc == 0
    assert out_obj.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["emit"] == "object"
    assert payload["output"] == str(out_obj)
    assert "stats" in payload
    assert "lowering" in payload
    expected_stat_keys = {
        "functions_lowered",
        "param_ranges_added",
        "return_ranges_added",
        "param_aligns_added",
        "param_nonnulls_added",
        "mem_aligns_upgraded",
        "branches_folded",
        "pure_fn_assumes_stripped",
        "divergent_assumes_suppressed",
        "uniform_assumes_emitted",
        "operand_bundles_emitted",
        "div_rem_rewrites_applied",
        "noalias_params_added",
        "alias_scopes_added",
        "loop_unroll_hints_added",
        "fp_fast_math_added",
    }
    assert set(payload["stats"].keys()) == expected_stat_keys


def test_cli_verify_json_enriched_obligation_fields(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["verify", str(FIXTURES / "valid_interproc.mojo"), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["obligations"]
    for ob in payload["obligations"]:
        assert isinstance(ob["loc"], dict)
        assert {"file", "line", "column"} <= set(ob["loc"].keys())
        assert isinstance(ob["snippet"], str) and ob["snippet"].strip()
        assert "callee_requires_location" in ob
        assert "callee_snippet" in ob
        assert "unknown_reason" in ob
        assert "hint" in ob
        assert ob["unknown_reason"] is None
        assert ob["hint"] is None


@pytest.mark.parametrize(
    "subcmd_args",
    [
        ["verify", "does_not_exist_12345.mojo", "--json"],
        ["build", "does_not_exist_12345.mojo", "-o", "out_missing.exe", "--json"],
        ["diff", "does_not_exist_12345.mojo", "--json"],
        ["lower", "does_not_exist_12345.mojo", "-o", "out_missing.ll", "--json"],
    ],
)
def test_cli_exit2_json_error_envelope_all_subcommands(
    subcmd_args: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_main(subcmd_args)
    assert rc == 2
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["passed"] is False
    assert isinstance(payload["error"], dict)
    assert payload["error"]["type"] == "FileNotFoundError"
    assert "message" in payload["error"] and payload["error"]["message"]


def test_parse_ptx_functions_excludes_fp_div_from_integer_div_count() -> None:
    ptx = """\
.visible .entry rms_kernel()
{
    .reg .f32 %f<4>;
    .reg .b64 %rd<4>;
    div.rn.f32 %f1, %f2, %f3;
    div.approx.f32 %f1, %f2, %f3;
    div.s64 %rd1, %rd2, %rd3;
    ret;
}
"""
    metrics = parse_ptx_functions(ptx)["rms_kernel"]
    assert metrics.div_insns == 1


@pytest.mark.parametrize(
    "cli_args",
    [
        [
            "lower",
            str(FIXTURES / "valid_interproc.mojo"),
            "-o",
            "out_bad_mcpu.ll",
            "--mcpu",
            "not_a_real_cpu_xyz",
            "--json",
        ],
        [
            "lower",
            str(FIXTURES / "valid_interproc.mojo"),
            "-o",
            "out_empty_mcpu.ll",
            "--mcpu",
            "",
            "--json",
        ],
        [
            "diff",
            str(FIXTURES / "valid_interproc.mojo"),
            "--lower",
            "--mcpu",
            "not_a_real_cpu_xyz",
            "--json",
        ],
        [
            "lower",
            str(FIXTURES / "valid_interproc.mojo"),
            "-o",
            "out_bad_unroll0.ll",
            "--loop-unroll",
            "0",
            "--json",
        ],
        [
            "lower",
            str(FIXTURES / "valid_interproc.mojo"),
            "-o",
            "out_bad_unroll_neg.ll",
            "--loop-unroll",
            "-1",
            "--json",
        ],
        [
            "lower",
            str(FIXTURES / "valid_interproc.mojo"),
            "-o",
            "out_bad_unroll_abc.ll",
            "--loop-unroll",
            "abc",
            "--json",
        ],
        [
            "diff",
            str(FIXTURES / "valid_interproc.mojo"),
            "--lower",
            "--loop-unroll",
            "1.5",
            "--json",
        ],
    ],
)
def test_cli_invalid_mcpu_and_loop_unroll_fail_closed_exit2(
    cli_args: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_main(cli_args)
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["passed"] is False
    assert isinstance(payload["error"], dict)
    assert payload["error"]["message"]


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_cli_lower_mcpu_generic_and_loop_unroll_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_ll = tmp_path / "loop_generic.ll"
    rc = cli_main(
        [
            "lower",
            str(FIXTURES / "valid_loop_ensures.mojo"),
            "-o",
            str(out_ll),
            "--emit",
            "llvm",
            "--mcpu",
            "generic",
            "--loop-unroll",
            "disable",
        ]
    )
    assert rc == 0
    assert out_ll.exists()
    out_text = capsys.readouterr().out
    assert "Loop unroll hints:" in out_text
    ir_text = out_ll.read_text(encoding="utf-8")
    assert '"target-cpu"="skylake-avx512"' not in ir_text
