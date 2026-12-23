"""Tests for `mover diff` assembly parser and end-to-end verified codegen diff."""

from __future__ import annotations

from pathlib import Path

from mover.diff import diff_verified, parse_asm_functions

FIXTURES = Path(__file__).parent / "fixtures"

SAMPLE_ASM = """
\t.section\t__TEXT,__text,regular,pure_instructions
"_mod::fast_div(::SIMD[DType.int, 1])":
\tsdiv\tx0, x0, x1
\tcbz\tx0, LBB0_1
LBB0_1:
\tret
.subsections_via_symbols
"""


def test_parse_asm_functions_counts_insns_divs_and_branches() -> None:
    parsed = parse_asm_functions(SAMPLE_ASM)
    assert "fast_div" in parsed
    m = parsed["fast_div"]
    assert m.insns == 3
    assert m.div_insns == 1
    assert m.branch_insns == 1


def test_parse_asm_handles_parameterized_mojo_symbols() -> None:
    asm = """
"_mod::swiglu_fused_kernel[origin=$builtin::origin::Origin[True]](::Int)":
\tadd\tx0, x0, #1
\tret
"""
    parsed = parse_asm_functions(asm)
    assert "swiglu_fused_kernel" in parsed
    assert parsed["swiglu_fused_kernel"].insns == 2


def test_mover_diff_reports_real_instruction_reduction_on_phase0(tmp_path: Path) -> None:
    diff_rep = diff_verified(FIXTURES / "valid_phase0_kernels.mojo", cache_dir=tmp_path)
    assert diff_rep.verification.ok, diff_rep.format_markdown()
    by_name = {r.display_name: r for r in diff_rep.rows}
    assert "kernel_runtime_pow2_div" in by_name
    pow2 = by_name["kernel_runtime_pow2_div"]
    assert pow2.base_divs >= 1
    assert pow2.verified_divs == 0
    assert pow2.verified_insns < pow2.base_insns

    assert "kernel_vec_affine" in by_name
    vec = by_name["kernel_vec_affine"]
    assert vec.verified_insns < vec.base_insns
