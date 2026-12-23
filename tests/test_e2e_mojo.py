"""End-to-end Mojo -> LLVM IR -> Z3 verification and verified-build tests.

Note: These tests invoke `mojo build` to compile fixtures in `tests/fixtures/`.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from mover.cli import main as cli_main
from mover.pipeline import build_verified, default_mojo_include_dir, find_mojo_binary, verify_file

FIXTURES = Path(__file__).parent / "fixtures"


def test_valid_interproc_verifies_and_audits_axiom(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "valid_interproc.mojo", cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert report.proven_count >= 4
    assert report.failed_count == 0
    assert len(report.axioms) == 1
    assert report.axioms[0].reason == "external tensor shape is non-negative"
    assert report.entrypoint_preconditions == []


def test_valid_loop_span_verifies_explicit_and_auto_invariants(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "valid_loop_span.mojo", cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert report.failed_count == 0
    assert report.axioms == []
    assert report.entrypoint_preconditions == []


def test_bug_missing_guard_fails_with_zero_counterexample(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "bug_missing_guard.mojo", cache_dir=tmp_path)
    assert not report.ok
    failures = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert len(failures) == 1
    assert failures[0].kind == "call_requires"
    assert failures[0].counterexample.get("n") == 0
    assert "return needs_positive(n)" in report.format_text()


def test_bug_signed_overflow_fails_with_int64_max(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "bug_signed_overflow.mojo", cache_dir=tmp_path)
    assert not report.ok
    failures = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert len(failures) == 1
    assert failures[0].counterexample.get("x") == (1 << 63) - 1


def test_bug_off_by_one_loop_fails(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "bug_off_by_one_loop.mojo", cache_dir=tmp_path)
    assert not report.ok
    assert report.failed_count >= 1


def test_bug_bad_ensures_fails_at_zero(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "bug_bad_ensures.mojo", cache_dir=tmp_path)
    assert not report.ok
    failures = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert len(failures) == 1
    assert failures[0].kind == "ensures"
    assert failures[0].counterexample.get("x") == 0


def test_verified_build_refuses_buggy_program(tmp_path: Path) -> None:
    out_exe = tmp_path / "should_not_exist"
    report = build_verified(FIXTURES / "bug_missing_guard.mojo", out_exe, cache_dir=tmp_path)
    assert not report.ok
    assert not out_exe.exists()


def test_phase0_kernels_verify_and_emit_optimized_asm(tmp_path: Path) -> None:
    src = FIXTURES / "valid_phase0_kernels.mojo"
    out_asm = tmp_path / "phase0_verified.s"
    report = build_verified(src, out_asm, emit="asm", opt_level=3, cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert len(report.axioms) == 1
    assert "power of two" in report.axioms[0].reason
    assert out_asm.exists()

    asm_text = out_asm.read_text(encoding="utf-8")
    # Extract kernel_runtime_pow2_div function body from emitted assembly and confirm no `sdiv`!
    marker = "kernel_runtime_pow2_div"
    assert marker in asm_text
    start = asm_text.index(f'"_valid_phase0_kernels::{marker}')
    end = asm_text.index("\tret", start) + 4
    pow2_asm = asm_text[start:end]
    assert "sdiv" not in pow2_asm
    assert "lsr" in pow2_asm

    # Also verify verified executable builds and runs cleanly!
    out_exe = tmp_path / "phase0_verified"
    exe_report = build_verified(src, out_exe, emit="exe", opt_level=3, cache_dir=tmp_path)
    assert exe_report.ok
    proc = subprocess.run([str(out_exe)], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "4 5.0"


def test_debug_assert_mode_builds_and_runs(tmp_path: Path) -> None:
    mojo = find_mojo_binary()
    out_exe = tmp_path / "debug_assert_bin"
    cmd = [
        str(mojo),
        "build",
        "-I",
        str(default_mojo_include_dir()),
        "-D",
        "MOVER_MODE=debug_assert",
        str(FIXTURES / "valid_interproc.mojo"),
        "-o",
        str(out_exe),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    proc = subprocess.run([str(out_exe)], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "4 8"


def test_cli_verify_exit_codes(tmp_path: Path) -> None:
    assert cli_main(["verify", str(FIXTURES / "valid_interproc.mojo"), "--json"]) == 0
    assert cli_main(["verify", str(FIXTURES / "bug_missing_guard.mojo")]) == 1


def test_nested_2d_and_strided_loops_verify(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "valid_nested_and_strided.mojo", cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert report.proven_count >= 4
    assert report.axioms == []
    assert report.entrypoint_preconditions == []


def test_bug_nested_2d_oob_caught(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "bug_nested_2d_oob.mojo", cache_dir=tmp_path)
    assert not report.ok
    assert report.failed_count >= 1
    assert "prove(off >= 0 and off < len(buf))" in report.format_text()


def test_pointer_alignment_and_disjointness_verify_and_emit_bundles(tmp_path: Path) -> None:
    src = FIXTURES / "valid_pointer_contracts.mojo"
    out_ll = tmp_path / "ptr_verified.ll"
    report = build_verified(src, out_ll, emit="llvm", opt_level=3, cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert report.failed_count == 0
    assert len(report.axioms) == 3  # 2 align sites + 1 disjoint site
    assert report.entrypoint_preconditions == []

    # Verify native LLVM operand bundles (`align` and `separate_storage`) were emitted!
    ir_text = out_ll.read_text(encoding="utf-8")
    assert '"align"(' in ir_text
    assert '"separate_storage"(' in ir_text


def test_bug_bad_alignment_caught(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "bug_bad_alignment.mojo", cache_dir=tmp_path)
    assert not report.ok
    assert report.failed_count >= 1


def test_bug_self_aliasing_call_caught(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "bug_aliasing_call.mojo", cache_dir=tmp_path)
    assert not report.ok
    failures = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert len(failures) == 1
    assert failures[0].kind == "call_requires"
    assert "needs_disjoint(buf, buf)" in report.format_text()


def test_nn_kernel_suite_verifies_end_to_end(tmp_path: Path) -> None:
    suite_src = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "nn_kernels" / "nn_kernels.mojo"
    )
    report = verify_file(suite_src, cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert report.proven_count >= 13
    assert report.failed_count == 0
    assert report.unknown_count == 0
    assert report.entrypoint_preconditions == []
    assert len(report.axioms) == 9


def test_comment_desugaring_compiles_stock_and_verifies_end_to_end(tmp_path: Path) -> None:
    valid_src = FIXTURES / "comment_contracts_valid.mojo"

    # 1) Stock `mojo` compiles the file completely unmodified with NO `-I mojo`!
    mojo = find_mojo_binary()
    stock_exe = tmp_path / "stock_comment_bin"
    subprocess.run([str(mojo), "build", str(valid_src), "-o", str(stock_exe)], check=True)
    proc = subprocess.run([str(stock_exe)], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "7"

    # 2) `mover verify --comments` verifies contracts & audits the `# @axiom`!
    report = verify_file(valid_src, cache_dir=tmp_path, desugar_comments=True)
    assert report.ok, report.format_text()
    assert report.proven_count >= 3
    assert len(report.axioms) == 1
    assert report.axioms[0].reason == "caller guarantees non-negative input"
    assert report.axioms[0].loc is not None
    assert report.axioms[0].loc.file == str(valid_src.resolve())

    # 3) `mover build --comments --emit asm` eliminates floor-div adjustment (`lsr`)!
    asm_out = tmp_path / "comment_verified.s"
    b_rep = build_verified(
        valid_src, asm_out, emit="asm", opt_level=3, cache_dir=tmp_path, desugar_comments=True
    )
    assert b_rep.ok
    asm_text = asm_out.read_text(encoding="utf-8")
    start = asm_text.index("div4_commented")
    end = asm_text.index("\tret", start) + 4
    assert "lsr" in asm_text[start:end]

    # 4) Buggy commented file fails with exact original filename and line!
    bug_src = FIXTURES / "comment_contracts_bug.mojo"
    bug_rep = verify_file(bug_src, cache_dir=tmp_path, desugar_comments=True)
    assert not bug_rep.ok
    failures = [ob for ob in bug_rep.obligations if ob.status == "FAILED"]
    assert len(failures) == 1
    assert failures[0].loc is not None
    assert failures[0].loc.file == str(bug_src.resolve())
    assert failures[0].loc.line == 14
    assert failures[0].counterexample.get("n") == 0


def test_subslice_disjointness_proves_zero_axioms_and_catches_overlap(tmp_path: Path) -> None:
    valid_rep = verify_file(FIXTURES / "valid_slice_disjoint.mojo", cache_dir=tmp_path)
    assert valid_rep.ok, valid_rep.format_text()
    assert valid_rep.proven_count >= 3
    assert valid_rep.axioms == []
    assert valid_rep.entrypoint_preconditions == []

    bug_rep = verify_file(FIXTURES / "bug_overlapping_slices.mojo", cache_dir=tmp_path)
    assert not bug_rep.ok
    assert bug_rep.failed_count == 1
    assert "prove_disjoint_slices(gate, up)" in bug_rep.format_text()


def test_tile_view_swiglu_and_4loop_mha_qk_verify_end_to_end(tmp_path: Path) -> None:
    src = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "nn_kernels"
        / "tile_attention_swiglu.mojo"
    )
    report = verify_file(src, cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert report.proven_count >= 9
    assert report.failed_count == 0
    assert report.unknown_count == 0
    assert report.entrypoint_preconditions == []
    assert len(report.axioms) == 3


def test_loop_function_ensures_exports_interprocedurally_with_zero_axioms(tmp_path: Path) -> None:
    report = verify_file(FIXTURES / "valid_loop_ensures.mojo", cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert report.proven_count >= 5
    assert report.axioms == []
    assert report.entrypoint_preconditions == []


def test_loop_body_only_invariant_not_leaked_after_loop_exit(tmp_path: Path) -> None:
    # Soundness check: `invariant(i < n)` holds inside the loop body, NOT at exit!
    bad_src = tmp_path / "bad_exit_inv.mojo"
    bad_src.write_text(
        "from mover import invariant, prove, requires\n"
        "@no_inline\n"
        "def f(n: Int) -> Int:\n"
        "    requires(n >= 0)\n"
        "    var last = 0\n"
        "    for i in range(n):\n"
        "        invariant(i < n)\n"
        "        last = i\n"
        "    prove(last < n)\n"
        "    return last\n"
        "def main():\n"
        "    print(f(0))\n",
        encoding="utf-8",
    )
    report = verify_file(bad_src, cache_dir=tmp_path)
    assert not report.ok
    assert report.failed_count >= 1
