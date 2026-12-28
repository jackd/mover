"""Tier 2 Opaque-Box E2E Tests: Boundary, Negative, Soundness & Error-Envelope Cases (`97` tests).

Validates fail-closed error handling (exit code `2` + valid `--json` error envelopes),
unproven-hint refusal (exit code `1` + zero artifact creation), hybrid-SMT 64-bit
wrapping/division traps, loop/pointer off-by-one soundness rejections, counterexample
boundary tags & cone-of-influence filtering, conservative lowering controls, float
`nnan`/`ninf` soundness traps, read-only `mover suggest` invariants, upstream MAX
mutation controls, and Phase 5 GPU deadlock/bank-conflict/TMA/Host->GPU/multi-version/
intrinsics/interproc/cache/candidate/audit soundness traps.
Zero modules from `mover` or `src/mover/*` are imported.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

from e2e.conftest import (
    FIXTURES_DIR,
    REPO_ROOT,
    CachedArtifactFn,
    CachedMoverFn,
    RunMoverFn,
    assert_audit_json_schema,
    assert_candidate_preconditions_schema,
    assert_exit1_verification_or_policy,
    assert_exit2_json_error,
    build_isolated_env,
    extract_llvm_fn,
    find_max_kernel_file,
    find_ptx_artifact,
    get_lower_stats,
    has_warning,
    max_kernel_gpu_args,
    run_native_binary,
)

INT64_MAX: int = (1 << 63) - 1
INT64_MIN: int = -(1 << 63)


# ===========================================================================
# Feature F1: Toolchain & Hygiene Negative/Boundary Cases (5)
# ===========================================================================


def test_t2_f1_01_missing_source_file_exits_2_with_filenotfound_json(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F1-01: Missing `.mojo` file exits `2` with `FileNotFoundError` JSON envelope."""
    res = run_mover("verify", tmp_path / "does_not_exist.mojo", "--json")
    assert_exit2_json_error(res, "FileNotFoundError")


def test_t2_f1_02_symlink_python_with_empty_path_verify_succeeds_lower_fails_closed(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F1-02: With `PATH=""`, symlinked venv `verify` succeeds while `lower` fails closed
    (`opt-20` missing).
    """
    ext_venv = tmp_path / "ext_venv"
    os.symlink(Path(sys.prefix), ext_venv)
    symlink_python = ext_venv / "bin" / "python"
    src = FIXTURES_DIR / "t1_f8_emit_targets.mojo"

    v_res = run_mover(
        "verify",
        src,
        "--json",
        python_exe=symlink_python,
        env_overrides={"PATH": ""},
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    assert v_res.json().get("ok") is True

    no_opt_out = tmp_path / "no_opt.ll"
    l_res = run_mover(
        "lower",
        src,
        "--emit",
        "llvm",
        "-o",
        no_opt_out,
        "--json",
        python_exe=symlink_python,
        env_overrides={"PATH": ""},
    )
    data = assert_exit2_json_error(l_res)
    msg = data["error"]["message"].lower()
    assert any(tok in msg for tok in ("opt-22", "opt-20", "llvm")), data
    assert not no_opt_out.exists()


def test_t2_f1_03_invalid_mojo_syntax_exits_2_mojo_compile_error(
    run_mover: RunMoverFn,
) -> None:
    """T2-F1-03: Invalid Mojo syntax exits `2` with clean `mover error:` diagnostic (no
    traceback).
    """
    res = run_mover("verify", FIXTURES_DIR / "t2_bad_syntax.mojo")
    assert res.returncode == 2
    assert res.stderr.lstrip().startswith("mover error:"), res.stderr
    assert "Traceback (most recent call last)" not in res.stderr


def test_t2_f1_04_unknown_cli_subcommand_rejected(run_mover: RunMoverFn) -> None:
    """T2-F1-04: Unknown subcommand exits `2` with argparse invalid-choice error."""
    res = run_mover("nonexistent-subcommand")
    assert res.returncode == 2
    assert "invalid choice" in res.stderr.lower() or "usage:" in res.stderr.lower()


def test_t2_f1_05_git_status_excludes_teamwork_and_cache_dirs() -> None:
    """T2-F1-05: `git status --porcelain` never tracks teamwork state, `.mover-cache`,
    `tmp/`, or `TEST_*.md`.
    """
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(REPO_ROOT),
        env=build_isolated_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    forbidden = (".agents/teamwork", ".mover-cache", "tmp/", "TEST_INFRA.md", "TEST_READY.md")
    for line in proc.stdout.splitlines():
        for token in forbidden:
            assert token not in line, f"Forbidden path {token!r} appeared in git status: {line!r}"


# ===========================================================================
# Feature F2: `--comments` Fail-Closed Validation & Unparsed Warnings (6)
# ===========================================================================


def test_t2_f2_01_malformed_unclosed_requires_comment_fails_closed_exit_2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F2-01: Unclosed `# @requires(x > 0` fails closed (`rc == 2`, `ValueError` with
    `<file>:4`).
    """
    bad = tmp_path / "malformed_unclosed.mojo"
    bad.write_text(
        "def f(x: Int) -> Int:\n"
        "    var y = x\n"
        "    # ordinary comment\n"
        "    # @requires(x > 0\n"
        "    return y\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("verify", bad, "--comments", "--json")
    data = assert_exit2_json_error(res, "ValueError")
    assert "malformed_unclosed.mojo:4" in data["error"]["message"], data


def test_t2_f2_02_malformed_requires_aligned_missing_bracket_fails_closed(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F2-02: `# @requires_aligned(p)` missing `[align]` fails closed (`rc == 2`, `<file>:5`)."""
    bad = tmp_path / "malformed_align.mojo"
    bad.write_text(
        "from std.memory import Pointer\n"
        "\n"
        "def f(p: Pointer[Float32, MutAnyOrigin]):\n"
        "    # normal note\n"
        "    # @requires_aligned(p)\n"
        "    p.unsafe_store(0, Float32(1.0))\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("verify", bad, "--comments", "--json")
    data = assert_exit2_json_error(res, "ValueError")
    assert "malformed_align.mojo:5" in data["error"]["message"], data


def test_t2_f2_03_unrecognized_bogus_directive_comment_fails_closed(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F2-03: Unrecognized `# @bogus_directive(x > 0)` fails closed (`rc == 2`, `<file>:3`)."""
    bad = tmp_path / "bogus_dir.mojo"
    bad.write_text(
        "def f(x: Int) -> Int:\n"
        "    # regular comment\n"
        "    # @bogus_directive(x > 0)\n"
        "    return x\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("verify", bad, "--comments", "--json")
    data = assert_exit2_json_error(res, "ValueError")
    assert "bogus_dir.mojo:3" in data["error"]["message"], data


def test_t2_f2_04_forgotten_comments_flag_emits_unparsed_comment_contracts_warning(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F2-04: Omitting `--comments` on an annotated file emits `UNPARSED_COMMENT_CONTRACTS`."""
    src = FIXTURES_DIR / "t1_f2_comments.mojo"
    human_res = cached_mover("verify", src)
    json_res = cached_mover("verify", src, "--json")
    assert "[WARN: UNPARSED_COMMENT_CONTRACTS]" in human_res.stdout, human_res.stdout
    assert has_warning(json_res.json(), "UNPARSED_COMMENT_CONTRACTS"), json_res.json()


def test_t2_f2_05_forgotten_comments_flag_fails_under_deny_warnings(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F2-05: Omitting `--comments` under `--deny-warnings` exits `1` with policy violation."""
    res = cached_mover("verify", FIXTURES_DIR / "t1_f2_comments.mojo", "--deny-warnings", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data.get("policy_violations"), data
    assert has_warning(data, "UNPARSED_COMMENT_CONTRACTS"), data


def test_t2_f2_06_remapped_comment_diagnostic_preserves_original_line_and_nonzero_column(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F2-06: Failed `--comments` obligation remaps original `.mojo` file, line, and
    `column > 0`.
    """
    src = FIXTURES_DIR / "t2_f2_col_bug.mojo"
    expected_line = next(
        idx
        for idx, ln in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1)
        if "# @prove(x > 10)" in ln
    )
    json_res = cached_mover("verify", src, "--comments", "--json")
    human_res = cached_mover("verify", src, "--comments")
    assert_exit1_verification_or_policy(json_res)

    obs = [
        ob
        for ob in json_res.obligations_for("fn_indented_comment_prove_bug")
        if ob["status"] == "FAILED"
    ]
    assert obs
    loc = obs[0].get("loc")
    assert isinstance(loc, dict), obs[0]
    assert str(loc["file"]).endswith("t2_f2_col_bug.mojo")
    assert ".desugared" not in str(loc["file"])
    assert int(loc["line"]) == expected_line, loc
    assert int(loc["column"]) > 0, loc
    assert "^" in human_res.stdout


# ===========================================================================
# Feature F3: Parser & Purity-Lint Soundness Traps (5)
# ===========================================================================


def test_t2_f3_01_impure_helper_calling_extern_not_treated_as_pure(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F3-01: Extern-calling helper is NOT flagged `PURE_FN_ASSUME` or lowered as
    `memory(none)` / DCE'd.
    """
    src = FIXTURES_DIR / "t2_f7_lowering_controls.mojo"
    v_res = cached_mover("verify", src, "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    pure_warns = [
        w
        for w in v_res.json().get("warnings", [])
        if (w.get("code") == "PURE_FN_ASSUME" or w.get("kind") == "PURE_FN_ASSUME")
        and "impure_extern_callee" in str(w.get("function", ""))
    ]
    assert not pure_warns, pure_warns

    l_res, ll_path = cached_artifact(
        "lower",
        src,
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ir_text = ll_path.read_text(encoding="utf-8")
    impure_hdr, _ = extract_llvm_fn(ir_text, "impure_extern_callee")
    assert "memory(none)" not in impure_hdr and "readnone" not in impure_hdr, impure_hdr
    attr_match = re.search(r"#(\d+)", impure_hdr)
    if attr_match:
        grp = f"attributes #{attr_match.group(1)} ="
        for ln in ir_text.splitlines():
            if ln.startswith(grp):
                assert "memory(none)" not in ln and "readnone" not in ln, ln

    _, caller_body = extract_llvm_fn(ir_text, "caller_keeps_impure_call")
    assert "impure_extern_callee" in "\n".join(caller_body.splitlines()[1:]), caller_body


def test_t2_f3_02_pure_noinline_helper_triggers_pure_fn_assume_on_phase1_deny_warnings(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F3-02: Pure `@no_inline` helper emits `PURE_FN_ASSUME` and fails Phase 1
    `--deny-warnings`.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f3_purity_cast_traps.mojo",
        "--deny-warnings",
        "--json",
    )
    data = assert_exit1_verification_or_policy(res)
    assert has_warning(data, "PURE_FN_ASSUME"), data


def test_t2_f3_03_unconstrained_inttoptr_opaque_pointer_fails_alignment_and_nonnull(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F3-03: Pointer reconstructed via unconstrained `inttoptr` fails `prove_aligned` &
    `prove_nonnull`.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f3_purity_cast_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_opaque_ptr_unaligned")
    assert len(obs) >= 2, obs
    assert any(
        (ob["kind"] == "prove_aligned" or "prove_aligned" in str(ob.get("detail", "")))
        and ob["status"] == "FAILED"
        for ob in obs
    ), obs
    assert any(
        (ob["kind"] == "prove_nonnull" or "prove_nonnull" in str(ob.get("detail", "")))
        and ob["status"] == "FAILED"
        for ob in obs
    ), obs


def test_t2_f3_04_unconstrained_float_to_int_cast_not_falsely_proven_nonneg(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F3-04: Unconstrained float-to-int `fptosi` cast fails `prove(k >= 0)`."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f3_purity_cast_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_float_to_int_unguarded")
    assert obs and all(ob["status"] == "FAILED" for ob in obs), obs


def test_t2_f3_05_gpu_divergent_prove_blocks_mover_build_under_deny_warnings(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F3-05: Divergent GPU `prove(tid >= 0)` emits `DIVERGENT_ASSUME` and blocks `mover
    build --deny-warnings`.
    """
    blocked_out = tmp_path / "blocked.s"
    res = run_mover(
        "build",
        FIXTURES_DIR / "t2_f3_gpu_divergent_warn.mojo",
        "--target-accelerator",
        "sm_80",
        "--emit",
        "asm",
        "--deny-warnings",
        "-o",
        blocked_out,
        "--json",
    )
    data = assert_exit1_verification_or_policy(res)
    assert has_warning(data, "DIVERGENT_ASSUME"), data
    assert not blocked_out.exists()


# ===========================================================================
# Feature F4: Hybrid-SMT Wrapping, Div-by-Zero & Negative-Dividend Traps (5)
# ===========================================================================


def test_t2_f4_01_signed_overflow_x_plus_1_gt_x_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F4-01: Unguarded `x + 1 > x` fails at 64-bit signed overflow boundary `INT64_MAX`."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f4_smt_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_signed_overflow_plus1")
    assert obs and obs[0]["status"] == "FAILED", obs
    assert int(obs[0]["counterexample"]["x"]) == INT64_MAX


def test_t2_f4_02_negative_int_cast_to_uint64_ult_trap_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F4-02: `x == -1` cast to `UInt64(x) < 100` (`ult`) is rejected by sign-guarded
    hybrid SMT.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f4_smt_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_neg_to_uint64_wrap")
    assert obs and obs[0]["status"] == "FAILED", obs
    x_cx = int(obs[0]["counterexample"]["x"])
    assert x_cx in (-1, (1 << 64) - 1), obs[0]


def test_t2_f4_03_unguarded_rhs_zero_division_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F4-03: Symbolic division with `d >= 0` (missing `d >= 1`) is rejected."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f4_smt_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_div_by_zero_unguarded")
    assert obs and all(ob["status"] in ("FAILED", "UNKNOWN") for ob in obs), obs


def test_t2_f4_04_negative_dividend_sdiv_srem_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F4-04: Possible negative dividend `x >= -16` fails `prove(x // d >= 0)` with `x < 0`."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f4_smt_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_neg_dividend_floor_div")
    assert obs and obs[0]["status"] == "FAILED", obs
    assert int(obs[0]["counterexample"]["x"]) < 0, obs[0]


def test_t2_f4_05_unguarded_nonlinear_mul_overflow_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F4-05: Unbounded nonlinear product `b * BLOCK > 0` is rejected (`FAILED` or
    `overflow_unguarded`).
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f4_smt_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_nonlinear_mul_overflow")
    assert obs
    for ob in obs:
        assert ob["status"] != "PROVEN", ob
        if ob["status"] == "UNKNOWN":
            assert ob.get("unknown_reason") == "overflow_unguarded", ob


# ===========================================================================
# Feature F5: Pointer Misalignment & Strided/Nested Loop OOB Rejections (5)
# ===========================================================================


def test_t2_f5_01_16byte_misalignment_by_1_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F5-01: 1-byte offset from 16B-aligned pointer fails both `Int(p1) % 16 == 0` &
    `prove_aligned[16]`.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f5_loop_ptr_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_misaligned_by_1_elem")
    assert len(obs) >= 2, obs
    assert all(ob["status"] == "FAILED" for ob in obs), obs
    assert any(
        ob["kind"] == "prove_aligned" or "prove_aligned" in str(ob.get("detail", "")) for ob in obs
    ), obs


def test_t2_f5_02_off_by_one_strided_access_when_n_not_divisible_by_8_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F5-02: Stride-8 loop without `n % 8 == 0` fails `prove(i + 8 <= n)`."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f5_loop_ptr_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_stride8_non_multiple_n")
    assert obs and obs[0]["status"] == "FAILED", obs
    assert int(obs[0]["counterexample"]["n"]) % 8 != 0, obs[0]


def test_t2_f5_03_countdown_loop_entry_oob_at_n_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F5-03: Countdown loop starting at `i = n` fails `prove(i < n)` on entry iteration."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f5_loop_ptr_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_countdown_entry_oob")
    assert obs and any(ob["status"] == "FAILED" for ob in obs), obs


def test_t2_f5_04_loop_body_guard_not_leaked_after_loop_exit(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F5-04: Loop body guard does NOT leak past loop exit (`n == 0` fails `prove(last < n)`)."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f5_loop_ptr_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_loop_exit_leak_trap")
    assert obs and obs[0]["status"] == "FAILED", obs
    assert int(obs[0]["counterexample"]["n"]) == 0, obs[0]


def test_t2_f5_05_nested_2d_loop_missing_stride_bound_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F5-05: Nested 2D loop missing `stride <= cols` fails `prove(r * stride + c < rows *
    cols)`.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f5_loop_ptr_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_nested_2d_stride_oob")
    assert obs and any(ob["status"] == "FAILED" for ob in obs), obs


# ===========================================================================
# Feature F6: Counterexample Boundary Tags & Noise Filtering (5)
# ===========================================================================


def test_t2_f6_01_int64_min_overflow_counterexample_tagged(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F6-01: Negation overflow `prove(-x > 0)` for `x < 0` reports `-2^63` and tags
    `INT64_MIN`.
    """
    json_res = cached_mover("verify", FIXTURES_DIR / "t2_f6_cx_boundaries.mojo", "--json")
    human_res = cached_mover("verify", FIXTURES_DIR / "t2_f6_cx_boundaries.mojo")
    assert_exit1_verification_or_policy(json_res)

    obs = json_res.obligations_for("fn_int64_min_negation")
    assert obs and obs[0]["status"] == "FAILED", obs
    assert int(obs[0]["counterexample"]["x"]) == INT64_MIN
    assert "INT64_MIN" in human_res.stdout


def test_t2_f6_02_exact_zero_and_one_boundary_counterexamples(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F6-02: Boundary failures `n >= 0 => n > 0` and `n >= 1 => n > 1` report exact `0`
    and `1`.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f6_cx_boundaries.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    z_obs = res.obligations_for("fn_boundary_zero")
    o_obs = res.obligations_for("fn_boundary_one")
    assert z_obs and z_obs[0]["status"] == "FAILED"
    assert o_obs and o_obs[0]["status"] == "FAILED"
    assert int(z_obs[0]["counterexample"]["n"]) == 0
    assert int(o_obs[0]["counterexample"]["n"]) == 1


def test_t2_f6_03_cone_of_influence_filters_irrelevant_parameters(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F6-03: Cone-of-influence filtering keeps `used_a` and omits 4 irrelevant parameters."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f6_cx_boundaries.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_coi_five_params")
    assert obs and obs[0]["status"] == "FAILED", obs
    cx = obs[0]["counterexample"]
    assert "used_a" in cx, cx
    for irrelevant in ("unused_b", "unused_c", "unused_d", "unused_e"):
        assert irrelevant not in cx, f"Expected COI filter to drop {irrelevant!r}, got {cx!r}"


def test_t2_f6_04_loop_ptr_contract_preserves_detail_and_loop_var(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F6-04: Failed loop `prove_aligned[16]` preserves alignment detail and loop var
    `step_i`.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f6_cx_boundaries.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = [ob for ob in res.obligations_for("fn_loop_ptr_align_fail") if ob["status"] == "FAILED"]
    assert obs
    detail = str(obs[0].get("detail", "")).lower()
    assert "16" in detail or "align" in detail, obs[0]
    assert "step_i" in obs[0]["counterexample"], obs[0]


def test_t2_f6_05_proven_neighbor_function_has_no_counterexample_or_hint_leakage(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F6-05: Proven neighbor function in a failing module has empty counterexample and
    null hint.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f6_cx_boundaries.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_clean_proven_neighbor")
    assert obs
    for ob in obs:
        assert ob["status"] == "PROVEN", ob
        assert not ob.get("counterexample"), ob
        assert ob.get("callee_requires_location") is None, ob
        assert ob.get("hint") is None, ob


# ===========================================================================
# Feature F7: Lowering Soundness Controls & Overlapping Sub-Slices (6)
# ===========================================================================


def test_t2_f7_01_negative_possible_dividend_sdiv_not_rewritten_to_udiv(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F7-01: Signed division with unconstrained-sign dividend `x` retains `sdiv` (no `udiv`)."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t2_f7_lowering_controls.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    _, body = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_neg_possible_sdiv")
    assert re.search(r"\bsdiv\b", body), body
    assert not re.search(r"\budiv\b", body), body


def test_t2_f7_02_non_exact_nonneg_sdiv_lowered_to_udiv_without_exact_flag(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F7-02: Non-negative `x // d` without `x % d == 0` lowers to `udiv` WITHOUT `udiv
    exact`.
    """
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t2_f7_lowering_controls.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    _, body = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_non_exact_udiv")
    assert re.search(r"\budiv\s+i(?:32|64)\b", body), body
    assert "udiv exact" not in body, body


def test_t2_f7_03_non_pow2_divisor_not_lowered_to_cttz_shift(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F7-03: Non-power-of-two divisor `d >= 3` lowers to `udiv` without `@llvm.cttz` shift."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t2_f7_lowering_controls.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    _, body = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_non_pow2_udiv")
    assert re.search(r"\budiv\s+i(?:32|64)\b", body), body
    assert "@llvm.cttz" not in body, body


def test_t2_f7_04_unconstrained_pointer_params_do_not_get_noalias(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F7-04: Pointer parameters without `requires_disjoint` never receive `noalias`."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t2_f7_lowering_controls.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    stats = get_lower_stats(res.json())
    assert stats["noalias_params_added"] == 0, stats
    hdr, _ = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_aliasing_allowed_ptrs")
    assert "noalias" not in hdr, hdr


def test_t2_f7_05_partially_overlapping_slices_0_16_and_15_31_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F7-05: Overlapping sub-slices `[0, 16)` and `[15, 31)` fail `prove_disjoint_slices`."""
    res = cached_mover("verify", FIXTURES_DIR / "t2_f7_slice_overlap_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_overlap_0_16_and_15_31")
    assert obs and any(ob["status"] == "FAILED" for ob in obs), obs


def test_t2_f7_06_symbolic_1_element_slice_overlap_rejected_empty_slice_proven(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F7-06: Symbolic `[0, d)` & `[d-1, 2d-1)` overlap fails while empty `[0, 0)` slice
    proves.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f7_slice_overlap_traps.mojo", "--json")
    assert_exit1_verification_or_policy(res)
    sym_obs = res.obligations_for("fn_symbolic_overlap_d_minus_1")
    empty_obs = res.obligations_for("fn_empty_slice_vacuous")
    assert sym_obs and any(ob["status"] == "FAILED" for ob in sym_obs), sym_obs
    assert empty_obs and all(ob["status"] == "PROVEN" for ob in empty_obs), empty_obs


# ===========================================================================
# Feature F8: `mover lower --emit` Refusal & Error Boundaries (5)
# ===========================================================================


def test_t2_f8_01_lower_emit_exe_refuses_artifact_on_failed_obligation(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F8-01: `mover lower --emit exe` exits `1` and writes NO binary when an obligation
    fails.
    """
    refused = tmp_path / "refused_exe"
    res = run_mover(
        "lower",
        FIXTURES_DIR / "t2_f7_slice_overlap_traps.mojo",
        "--emit",
        "exe",
        "-o",
        refused,
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    assert not refused.exists()


def test_t2_f8_02_lower_emit_shared_lib_refuses_artifact_on_unknown_obligation(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F8-02: `mover lower --emit shared-lib` exits `1` and writes NO `.so` on `UNKNOWN`."""
    refused = tmp_path / "refused.so"
    res = run_mover(
        "lower",
        FIXTURES_DIR / "t1_f4_unknown_schema.mojo",
        "--timeout-ms",
        "1",
        "--emit",
        "shared-lib",
        "-o",
        refused,
        "--json",
    )
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["unknown"] >= 1
    assert not refused.exists()


def test_t2_f8_03_lower_emit_object_refuses_artifact_on_forbid_axioms_violation(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F8-03: `mover lower --forbid-axioms --emit object` exits `1` and writes NO `.o`
    when axioms exist.
    """
    refused = tmp_path / "refused.o"
    res = run_mover(
        "lower",
        FIXTURES_DIR / "t1_f2_comments.mojo",
        "--comments",
        "--forbid-axioms",
        "--emit",
        "object",
        "-o",
        refused,
        "--json",
    )
    data = assert_exit1_verification_or_policy(res)
    assert any("forbid-axioms" in v for v in data.get("policy_violations", [])), data
    assert not refused.exists()


def test_t2_f8_04_lower_invalid_target_accelerator_fails_closed_exit_2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F8-04: Invalid `--target-accelerator` exits `2` with JSON error envelope and no output."""
    bad_out = tmp_path / "bad_arch.ptx"
    res = run_mover(
        "lower",
        FIXTURES_DIR / "t1_f3_gpu_addrspace.mojo",
        "--target-accelerator",
        "invalid_gpu_999",
        "--emit",
        "asm",
        "-o",
        bad_out,
        "--json",
    )
    assert_exit2_json_error(res)
    assert not bad_out.exists()


def test_t2_f8_05_lower_invalid_emit_choice_rejected_exit_2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F8-05: Invalid `--emit bogus_target` is rejected with exit code `2` and no output."""
    nope = tmp_path / "nope"
    res = run_mover(
        "lower",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        "--emit",
        "bogus_target",
        "-o",
        nope,
    )
    assert res.returncode == 2
    assert not nope.exists()


# ===========================================================================
# Feature F9: Exit-Code-2 `--json` Envelopes & `diff --lower` Refusals (6)
# ===========================================================================


def test_t2_f9_01_verify_json_error_envelope_on_missing_file_exit_2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F9-01: `mover verify --json` on missing file emits structured JSON `FileNotFoundError`."""
    res = run_mover("verify", tmp_path / "no_such_kernel.mojo", "--json")
    data = assert_exit2_json_error(res, "FileNotFoundError")
    assert "no_such_kernel.mojo" in data["error"]["message"]


def test_t2_f9_02_build_json_error_envelope_on_compile_error_exit_2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F9-02: `mover build --json` on syntax error emits structured JSON `MojoCompileError`."""
    no_bin = tmp_path / "no_bin"
    res = run_mover("build", FIXTURES_DIR / "t2_bad_syntax.mojo", "-o", no_bin, "--json")
    assert_exit2_json_error(res, "MojoCompileError")
    assert not no_bin.exists()


def test_t2_f9_03_diff_json_error_envelope_on_desugar_value_error_exit_2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F9-03: `mover diff --lower --comments --json` on bad directive emits JSON `ValueError`."""
    bad = tmp_path / "bad_comment_diff.mojo"
    bad.write_text(
        "def f(x: Int) -> Int:\n    # @bogus_directive(x > 0)\n    return x\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("diff", bad, "--lower", "--comments", "--json")
    data = assert_exit2_json_error(res, "ValueError")
    assert "bad_comment_diff.mojo:2" in data["error"]["message"], data


def test_t2_f9_04_lower_json_error_envelope_on_desugar_value_error_exit_2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F9-04: `mover lower --comments --json` on malformed directive emits JSON `ValueError`."""
    bad = tmp_path / "bad_comment_lower.mojo"
    bad.write_text(
        "def f(x: Int) -> Int:\n    # @requires(x > 0\n    return x\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    no_out = tmp_path / "no_out.ll"
    res = run_mover("lower", bad, "--comments", "-o", no_out, "--json")
    data = assert_exit2_json_error(res, "ValueError")
    assert "bad_comment_lower.mojo:2" in data["error"]["message"], data
    assert not no_out.exists()


def test_t2_f9_05_diff_lower_aborts_on_failed_proof_exit_1(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F9-05: `mover diff --lower --json` exits `1` with empty `codegen_diff` when a proof
    fails.
    """
    res = cached_mover(
        "diff",
        FIXTURES_DIR / "t2_f7_slice_overlap_traps.mojo",
        "--lower",
        "--json",
    )
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["failed"] >= 1
    assert data.get("codegen_diff") == []


def test_t2_f9_06_diff_lower_forbid_axioms_exits_1_with_policy_violation(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F9-06: `mover diff --comments --lower --forbid-axioms --json` exits `1` when axioms
    exist.
    """
    res = cached_mover(
        "diff",
        FIXTURES_DIR / "t1_f2_comments.mojo",
        "--comments",
        "--lower",
        "--forbid-axioms",
        "--json",
    )
    data = assert_exit1_verification_or_policy(res)
    assert data.get("policy_violations"), data


# ===========================================================================
# Feature F10: Upstream MAX Soundness Controls & Policy Boundaries (6)
# ===========================================================================


def test_t2_f10_01_max_cpu_kernels_rejected_under_forbid_axioms(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F10-01: `max_cpu_kernels.mojo` fails `--forbid-axioms` because allocator/vocab
    axioms are audited.
    """
    max_cpu = REPO_ROOT / "benchmarks" / "max_kernels" / "max_cpu_kernels.mojo"
    res = cached_mover("verify", max_cpu, "--comments", "--forbid-axioms", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data.get("axioms"), data
    assert data.get("policy_violations"), data


def test_t2_f10_02_max_cpu_kernels_without_comments_fails_deny_warnings(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F10-02: Running `mover verify --deny-warnings` on `max_cpu_kernels.mojo` without
    `--comments` fails.
    """
    max_cpu = REPO_ROOT / "benchmarks" / "max_kernels" / "max_cpu_kernels.mojo"
    res = cached_mover("verify", max_cpu, "--deny-warnings", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert has_warning(data, "UNPARSED_COMMENT_CONTRACTS"), data


def test_t2_f10_03_mutated_max_gpu_rmsnorm_weakened_col_multiple_keeps_bounds_check(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F10-03: Removing `num_cols % (block_size * simd_width) == 0` preserves PTX bounds
    check (`branches_folded == 0`).
    """
    orig = (REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm.mojo").read_text(
        encoding="utf-8"
    )
    target = " and num_cols % (block_size * simd_width) == 0"
    assert target in orig
    mutated = tmp_path / "weak_rmsnorm.mojo"
    mutated.write_text(
        orig.replace(target, "", 1)
        + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )

    out_base = tmp_path / "weak.ptx"
    res = run_mover(
        "lower",
        mutated,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--emit",
        "asm",
        "-o",
        out_base,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    stats = get_lower_stats(res.json())
    assert stats["branches_folded"] == 0, stats
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert "setp" in ptx_text


def test_t2_f10_04_mutated_max_gather_without_vocab_axiom_fails_proof(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F10-04: Replacing `max_gather_checked_cpu` vocabulary `# @axiom` with `# @prove`
    fails proof.
    """
    orig = (REPO_ROOT / "benchmarks" / "max_kernels" / "max_cpu_kernels.mojo").read_text(
        encoding="utf-8"
    )
    mutated_text, count = re.subn(
        r"#\s*@axiom\([^\n]*\)\s*raw\s*>=\s*0\s+and\s+raw\s*<\s*vocab_size",
        "# @prove(raw >= 0 and raw < vocab_size)",
        orig,
        count=1,
    )
    assert count == 1, "Could not locate vocabulary # @axiom in max_cpu_kernels.mojo"
    mutated = tmp_path / "untrusted_gather.mojo"
    mutated.write_text(
        mutated_text + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )

    res = run_mover("verify", mutated, "--comments", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["failed"] >= 1


def _split_balanced_call_args(text: str, open_paren_idx: int) -> tuple[int, list[str]]:
    """Parse balanced `(arg0, arg1, ...)` starting at `open_paren_idx` (`'('`)."""
    assert text[open_paren_idx] == "("
    paren_depth = 0
    bracket_depth = 0
    in_quote: str | None = None
    escaped = False
    commas: list[int] = []
    for pos in range(open_paren_idx, len(text)):
        ch = text[pos]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
            if paren_depth == 0:
                bounds = [open_paren_idx, *commas, pos]
                args: list[str] = []
                for i in range(len(bounds) - 1):
                    raw_seg = text[bounds[i] + 1 : bounds[i + 1]]
                    cleaned = [re.sub(r"^\s*#\s?", "", ln).strip() for ln in raw_seg.splitlines()]
                    joined = " ".join(ln for ln in cleaned if ln)
                    if joined:
                        args.append(joined)
                return pos, args
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "," and paren_depth == 1 and bracket_depth == 0:
            commas.append(pos)
    raise AssertionError("Unbalanced parentheses in disjoint_slices directive")


def _alias_first_disjoint_slices_call(
    segment: str,
    directive_pat: re.Pattern[str],
) -> tuple[str, int]:
    """Rewrite `(A, B) -> (A, A)` or `(P1, L1, P2, L2) -> (P1, L1, P1, L1)` on first match."""
    m = directive_pat.search(segment)
    if m is None:
        return segment, 0
    open_idx = m.end() - 1
    close_idx, args = _split_balanced_call_args(segment, open_idx)
    if len(args) == 2:
        new_inner = f"{args[0]}, {args[0]}"
    elif len(args) == 4:
        new_inner = f"{args[0]}, {args[1]}, {args[0]}, {args[1]}"
    else:
        raise AssertionError(
            f"Expected 2 or 4 arguments in disjoint_slices directive, got {len(args)}: {args!r}"
        )
    return segment[: open_idx + 1] + new_inner + segment[close_idx:], 1


def _mutate_max_swiglu_disjoint_slices_to_overlap(orig: str) -> tuple[str, int]:
    """Alias the second sub-slice to the first in `max_swiglu_fused` (or its caller)."""
    fn_match = re.search(r"^\s*(?:def|fn)\s+max_swiglu_fused\b", orig, re.MULTILINE)
    assert fn_match is not None, "Expected def/fn max_swiglu_fused in discovered MAX kernel file"
    fn_start = fn_match.start()
    next_top = re.search(
        r"^(?:@\w|(?:def|fn|struct)\s+\w)",
        orig[fn_match.end() :],
        re.MULTILINE,
    )
    fn_end = fn_match.end() + next_top.start() if next_top is not None else len(orig)

    prove_pats = (
        re.compile(r"#\s*@prove_disjoint_slices\s*\("),
        re.compile(r"\bprove_disjoint_slices\s*\("),
    )
    req_pats = (
        re.compile(r"#\s*@requires_disjoint_slices\s*\("),
        re.compile(r"\brequires_disjoint_slices\s*\("),
    )

    fn_body = orig[fn_start:fn_end]
    for pat in prove_pats:
        mutated_fn, count = _alias_first_disjoint_slices_call(fn_body, pat)
        if count >= 1:
            return orig[:fn_start] + mutated_fn + orig[fn_end:], count

    for pat in prove_pats:
        mutated_all, count = _alias_first_disjoint_slices_call(orig, pat)
        if count >= 1:
            return mutated_all, count

    for pat in req_pats:
        mutated_fn, count = _alias_first_disjoint_slices_call(fn_body, pat)
        if count >= 1:
            return orig[:fn_start] + mutated_fn + orig[fn_end:], count

    for pat in req_pats:
        mutated_all, count = _alias_first_disjoint_slices_call(orig, pat)
        if count >= 1:
            return mutated_all, count

    return orig, 0


def test_t2_f10_05_mutated_max_swiglu_overlapping_split_fails_verification(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F10-05: Mutating `max_swiglu_fused` `disjoint_slices` so the second slice aliases
    the first fails disjointness verification (`rc == 1`).
    """
    kfile = find_max_kernel_file("max_swiglu_fused")
    orig = kfile.read_text(encoding="utf-8")
    gpu_args = max_kernel_gpu_args(kfile)

    mutated_text, count = _mutate_max_swiglu_disjoint_slices_to_overlap(orig)
    assert count >= 1, (
        f"Expected at least 1 prove_disjoint_slices / requires_disjoint_slices directive in {kfile}"
    )
    mutated = tmp_path / "buggy_max_swiglu.mojo"
    mutated.write_text(
        mutated_text + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )

    res = run_mover("verify", mutated, "--comments", *gpu_args, "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["failed"] >= 1


def test_t2_f10_06_mover_usage_skill_documents_soundness_guardrails_and_valid_links() -> None:
    """T2-F10-06: `SKILL.md` documents soundness guardrails, exit codes 0/1/2, and valid repo
    links.
    """
    skill_path = REPO_ROOT / ".agents" / "skills" / "mover-usage" / "SKILL.md"
    assert skill_path.exists(), f"Missing {skill_path}"
    text = skill_path.read_text(encoding="utf-8")
    lower_text = text.lower()

    assert "axiom" in lower_text and ("trust" in lower_text or "unproven" in lower_text)
    for code in ("0", "1", "2"):
        assert re.search(rf"\b{code}\b", text), f"Expected exit code {code} documented in SKILL.md"

    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    prose = re.sub(r"`[^`]+`", "", prose)
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", prose):
        raw_target = match.group(1).strip().split("#", 1)[0].strip()
        if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "file://")):
            continue
        cand_rel_skill = (skill_path.parent / raw_target).resolve()
        cand_rel_root = (REPO_ROOT / raw_target).resolve()
        assert cand_rel_skill.exists() or cand_rel_root.exists(), (
            f"Broken relative markdown link {raw_target!r} in {skill_path}"
        )


# ===========================================================================
# Feature F11: Host CPU `--mcpu` Negative/Boundary Cases (2)
# ===========================================================================


def test_t2_f11_01_invalid_mcpu_fails_closed(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F11-01: Invalid `--mcpu` on `mover lower` fails closed with `rc == 2` and creates no
    output file.
    """
    out_asm = tmp_path / "bad_mcpu.s"
    res = run_mover(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        "--mcpu",
        "definitely_invalid_cpu_target_999",
        "--emit",
        "asm",
        "-o",
        out_asm,
        "--json",
    )
    assert res.returncode == 2, f"Expected rc=2, got {res.returncode}\n{res.stdout}\n{res.stderr}"
    assert not out_asm.exists(), "Invalid --mcpu must not create an output artifact"
    if res.stdout.strip():
        assert_exit2_json_error(res)


def test_t2_f11_02_diff_invalid_mcpu_fails_closed(
    run_mover: RunMoverFn,
) -> None:
    """T2-F11-02: Invalid `--mcpu` on `mover diff --lower` fails closed with `rc == 2`."""
    res = run_mover(
        "diff",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        "--lower",
        "--mcpu",
        "definitely_invalid_cpu_target_999",
        "--json",
    )
    assert res.returncode == 2, f"Expected rc=2, got {res.returncode}\n{res.stdout}\n{res.stderr}"
    if res.stdout.strip():
        assert_exit2_json_error(res)


# ===========================================================================
# Feature F12: GPU `!llvm.loop.unroll.*` Negative/Boundary Cases (3)
# ===========================================================================


def test_t2_f12_01_invalid_loop_unroll_zero_fails_closed(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F12-01: `--loop-unroll 0` fails closed with `rc == 2` and emits no file."""
    out_ll = tmp_path / "bad_unroll_0.ll"
    res = run_mover(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        "--loop-unroll",
        "0",
        "--emit",
        "llvm",
        "-o",
        out_ll,
        "--json",
    )
    assert res.returncode == 2, f"Expected rc=2, got {res.returncode}\n{res.stdout}\n{res.stderr}"
    assert not out_ll.exists()


def test_t2_f12_02_invalid_loop_unroll_string_fails_closed(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F12-02: `--loop-unroll bogus` fails closed with `rc == 2` and emits no file."""
    out_ll = tmp_path / "bad_unroll_bogus.ll"
    res = run_mover(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        "--loop-unroll",
        "bogus",
        "--emit",
        "llvm",
        "-o",
        out_ll,
        "--json",
    )
    assert res.returncode == 2, f"Expected rc=2, got {res.returncode}\n{res.stdout}\n{res.stderr}"
    assert not out_ll.exists()


def test_t2_f12_03_loop_unroll_auto_adds_zero_unroll_hints(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F12-03: `--loop-unroll auto` adds zero `!llvm.loop.unroll.*` hints."""
    res, out_ll = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("-O", "0", "--loop-unroll", "auto", "--json"),
        suffix="_unroll_auto.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    stats = get_lower_stats(res.json())
    assert stats.get("loop_unroll_hints_added") == 0, stats
    ir_text = out_ll.read_text(encoding="utf-8")
    assert "llvm.loop.unroll.disable" not in ir_text
    assert "llvm.loop.unroll.count" not in ir_text


# ===========================================================================
# Feature F13: Sound Float Preconditions & `nnan`/`ninf` Soundness Traps (4)
# ===========================================================================


def test_t2_f13_01_missing_isfinite_emits_no_nnan_ninf(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F13-01: Unconstrained float ops (missing `requires_isfinite`) MUST NOT receive `nnan`
    or `ninf`.
    """
    res, out_ll = cached_artifact(
        "lower",
        FIXTURES_DIR / "t2_f13_float_soundness_traps.mojo",
        emit="llvm",
        extra_args=("--comments", "--json"),
        suffix="_f13_traps.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    ir_text = out_ll.read_text(encoding="utf-8")
    _, body = extract_llvm_fn(ir_text, "fn_unconstrained_fp_ops")
    fp_lines = [
        ln for ln in body.splitlines() if re.search(r"\b(?:fadd|fmul|fdiv|fcmp|fneg)\b", ln)
    ]
    assert fp_lines, f"Expected FP instructions in fn_unconstrained_fp_ops:\n{body}"
    assert not re.search(r"\bnnan\b", body), f"Unsound nnan on unconstrained FP ops:\n{body}"
    assert not re.search(r"\bninf\b", body), f"Unsound ninf on unconstrained FP ops:\n{body}"


def test_t2_f13_02_fadd_fmul_fdiv_never_emit_ninf(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F13-02: `fadd`, `fmul`, and `fdiv` on merely-finite inputs can overflow to `+-inf`,
    so they MUST NOT receive `ninf`.
    """
    res, out_ll = cached_artifact(
        "lower",
        FIXTURES_DIR / "t2_f13_float_soundness_traps.mojo",
        emit="llvm",
        extra_args=("--comments", "--json"),
        suffix="_f13_traps.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    ir_text = out_ll.read_text(encoding="utf-8")
    _, body = extract_llvm_fn(ir_text, "fn_finite_overflowing_fp_ops")
    fp_arith_lines = [ln for ln in body.splitlines() if re.search(r"\b(?:fadd|fmul|fdiv)\b", ln)]
    assert fp_arith_lines, f"Expected fadd/fmul/fdiv in fn_finite_overflowing_fp_ops:\n{body}"
    for ln in fp_arith_lines:
        assert not re.search(r"\bninf\b", ln), f"Unsound ninf on overflowing FP instruction: {ln}"


def test_t2_f13_03_nonneg_does_not_prove_positive(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F13-03: `requires_nonneg(x)` allows `x == 0.0` and MUST fail `prove_positive(x)`."""
    src = tmp_path / "nonneg_not_positive.mojo"
    src.write_text(
        "from std.memory import Pointer\n\n"
        "@no_inline\n"
        "def fn_nonneg_trap(out_p: Pointer[Float32, MutAnyOrigin], x: Float32) -> Float32:\n"
        "    # @requires_nonneg(x)\n"
        "    # @prove_positive(x)\n"
        "    out_p.unsafe_store(0, x)\n"
        "    return x\n\n"
        "def main():\n"
        "    var buf = List[Float32](length=2, fill=Float32(0.0))\n"
        "    _ = fn_nonneg_trap(buf.unsafe_ptr(), Float32(0.0))\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("verify", src, "--comments", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["failed"] >= 1, data


def test_t2_f13_04_gt_zero_without_isfinite_does_not_prove_isfinite(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F13-04: `# @requires(eps > 0.0)` alone allows `+inf` and MUST fail
    `prove_isfinite(eps)`.
    """
    src = tmp_path / "gt_zero_not_isfinite.mojo"
    src.write_text(
        "from std.memory import Pointer\n\n"
        "@no_inline\n"
        "def fn_gt_zero_trap(out_p: Pointer[Float32, MutAnyOrigin], eps: Float32) -> Float32:\n"
        "    # @requires(eps > 0.0)\n"
        "    # @prove_isfinite(eps)\n"
        "    out_p.unsafe_store(0, eps)\n"
        "    return eps\n\n"
        "def main():\n"
        "    var buf = List[Float32](length=2, fill=Float32(0.0))\n"
        "    _ = fn_gt_zero_trap(buf.unsafe_ptr(), Float32(1.0))\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("verify", src, "--comments", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["failed"] >= 1, data


# ===========================================================================
# Feature F14: Contract Discovery Assistant (`mover suggest`) Negative Cases (3)
# ===========================================================================


def test_t2_f14_01_suggest_is_strictly_read_only(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F14-01: `mover suggest` never modifies the target `.mojo` file (SHA-256 unchanged)."""
    orig_bytes = (FIXTURES_DIR / "t1_f14_suggest_unannotated.mojo").read_bytes()
    target = tmp_path / "readonly_suggest_target.mojo"
    target.write_bytes(orig_bytes)
    sha_before = hashlib.sha256(target.read_bytes()).hexdigest()

    res = run_mover("suggest", target, "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    sha_after = hashlib.sha256(target.read_bytes()).hexdigest()
    assert sha_after == sha_before, "mover suggest mutated the source file!"


def test_t2_f14_02_suggest_never_proposes_axiom(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F14-02: `mover suggest` never proposes `axiom` in any comment or Mojo contract."""
    res = cached_mover(
        "suggest",
        FIXTURES_DIR / "t1_f14_suggest_unannotated.mojo",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    for item in data.get("suggestions", []):
        assert "axiom" not in str(item.get("contract_comment", "")).lower(), item
        assert "axiom" not in str(item.get("contract_mojo", "")).lower(), item


def test_t2_f14_03_suggest_invalid_syntax_exits_2(
    run_mover: RunMoverFn,
) -> None:
    """T2-F14-03: `mover suggest` on invalid Mojo syntax exits `2` with valid JSON error."""
    res = run_mover("suggest", FIXTURES_DIR / "t2_bad_syntax.mojo", "--json")
    assert_exit2_json_error(res, "MojoCompileError")


# ===========================================================================
# Feature F15: Quantized MatMul & MoE Routing Mutation Controls (2)
# ===========================================================================


def _strip_comment_directives(src_text: str, prefix_pattern: str) -> tuple[str, int]:
    """Remove matching `# @...` comment contract lines and return `(new_text, removed_count)`."""
    pat = re.compile(prefix_pattern)
    kept: list[str] = []
    removed = 0
    for line in src_text.splitlines():
        if pat.match(line):
            removed += 1
        else:
            kept.append(line)
    return "\n".join(kept) + "\n", removed


def test_t2_f15_01_quant_matmul_mutated_contract_fails(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F15-01: Stripping `# @requires` / `# @axiom` contracts from
    `max_gpu_quant_matmul.mojo` fails verification (`rc == 1`).
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_quant_matmul.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    orig = kfile.read_text(encoding="utf-8")
    mutated_text, removed = _strip_comment_directives(
        orig, r"^\s*#\s*@(?:requires(?:_\w+)?|axiom(?:_\w+)?)\b"
    )
    assert removed >= 1, f"Expected at least 1 # @requires / # @axiom directive in {kfile}"

    mutated = tmp_path / "buggy_quant_matmul.mojo"
    mutated.write_text(
        mutated_text + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("verify", mutated, "--comments", "--target-accelerator", "sm_80", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["failed"] >= 1 or data["summary"]["unknown"] >= 1, data


def test_t2_f15_02_moe_routing_without_router_axiom_fails(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F15-02: Removing `# @axiom` router bounds from `max_gpu_moe_routing.mojo` fails
    verification (`rc == 1`).
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_moe_routing.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    orig = kfile.read_text(encoding="utf-8")
    mutated_text, removed = _strip_comment_directives(orig, r"^\s*#\s*@axiom(?:_\w+)?\b")
    assert removed >= 1, f"Expected at least 1 # @axiom directive in {kfile}"

    mutated = tmp_path / "buggy_moe_routing.mojo"
    mutated.write_text(
        mutated_text + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("verify", mutated, "--comments", "--target-accelerator", "sm_80", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["failed"] >= 1 or data["summary"]["unknown"] >= 1, data


# ===========================================================================
# Feature F16: FlashAttention Negative & Mutation Controls (2)
# ===========================================================================


def test_t2_f16_01_flash_attention_without_comments_warns_and_blocks(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F16-01: Running `mover verify` on `max_gpu_flash_attention.mojo` without `--comments`
    emits `UNPARSED_COMMENT_CONTRACTS` and fails `--deny-warnings` (`rc == 1`).
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    res = cached_mover(
        "verify",
        kfile,
        "--target-accelerator",
        "sm_80",
        "--deny-warnings",
        "--json",
    )
    data = assert_exit1_verification_or_policy(res)
    assert has_warning(data, "UNPARSED_COMMENT_CONTRACTS"), data


def test_t2_f16_02_flash_attention_mutated_proof_fails(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F16-02: Stripping `# @requires` / `# @axiom` contracts from
    `max_gpu_flash_attention.mojo` fails verification (`rc == 1`).
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    orig = kfile.read_text(encoding="utf-8")
    mutated_text, removed = _strip_comment_directives(
        orig, r"^\s*#\s*@(?:requires(?:_\w+)?|axiom(?:_\w+)?)\b"
    )
    assert removed >= 1, f"Expected at least 1 # @requires / # @axiom directive in {kfile}"

    mutated = tmp_path / "buggy_flash_attention.mojo"
    mutated.write_text(
        mutated_text + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    res = run_mover("verify", mutated, "--comments", "--target-accelerator", "sm_80", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["failed"] >= 1 or data["summary"]["unknown"] >= 1, data


# ===========================================================================
# Feature F19: Divergent-Barrier Deadlock Negative & Soundness Cases (4)
# ===========================================================================


def test_t2_f19_01_divergent_if_and_early_return_barriers_fail_verify(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F19-01: `barrier()` inside a divergent `if` and after a divergent early `return`
    fail `mover verify` with exit code `1` and `kind == "divergent_barrier"`.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f19_divergent_barriers.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    for fn_name in ("barrier_in_div_if", "barrier_after_early_return"):
        obs = res.obligations_for(fn_name)
        assert any(
            ob.get("kind") == "divergent_barrier"
            and ob.get("status") == "FAILED"
            and "DIVERGENT_BARRIER" in str(ob.get("detail", ""))
            for ob in obs
        ), f"Expected FAILED divergent_barrier for {fn_name}, got {obs}"


def test_t2_f19_02_divergent_loop_and_phi_flag_barriers_fail_verify(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F19-02: `barrier()` inside a divergent loop and behind a control-to-data `PhiInst`
    flag fail `mover verify` with `kind == "divergent_barrier"`.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f19_divergent_barriers.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    for fn_name in ("barrier_in_div_loop", "barrier_after_phi_flag"):
        obs = res.obligations_for(fn_name)
        assert any(
            ob.get("kind") == "divergent_barrier"
            and ob.get("status") == "FAILED"
            and "DIVERGENT_BARRIER" in str(ob.get("detail", ""))
            for ob in obs
        ), f"Expected FAILED divergent_barrier for {fn_name}, got {obs}"


def test_t2_f19_03_divergent_barrier_blocks_build_lower_and_diff(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F19-03: Divergent barrier fails closed (`rc == 1`, zero artifact created) across
    `build`, `lower`, and `diff`.
    """
    src = FIXTURES_DIR / "t2_f19_divergent_barrier_comments.mojo"
    out_build = tmp_path / "blocked_build.ll"
    out_lower = tmp_path / "blocked_lower.ptx"

    r_build = run_mover(
        "build",
        src,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--emit",
        "llvm",
        "-o",
        out_build,
        "--json",
    )
    assert_exit1_verification_or_policy(r_build)
    assert not out_build.exists()

    r_lower = run_mover(
        "lower",
        src,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--emit",
        "asm",
        "-o",
        out_lower,
        "--json",
    )
    assert_exit1_verification_or_policy(r_lower)
    assert not out_lower.exists()

    r_diff = run_mover(
        "diff",
        src,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(r_diff)


def test_t2_f19_04_divergent_barrier_comments_remaps_exact_source_line(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F19-04: Under `--comments`, a divergent barrier failure remaps `loc.file` and
    `loc.line` back to the original `.mojo` source file (not `.desugared.mojo`).
    """
    src = FIXTURES_DIR / "t2_f19_divergent_barrier_comments.mojo"
    barrier_line = next(
        idx
        for idx, ln in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1)
        if ln.strip() == "barrier()"
    )
    res = cached_mover(
        "verify",
        src,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    obs = [
        ob
        for ob in res.obligations_for("comments_divergent_barrier_kernel")
        if ob.get("kind") == "divergent_barrier" and ob.get("status") == "FAILED"
    ]
    assert obs, res.json()
    loc = obs[0]["loc"]
    assert str(loc["file"]).endswith("t2_f19_divergent_barrier_comments.mojo"), loc
    assert ".desugared." not in str(loc["file"]), loc
    assert loc["line"] == barrier_line, (loc, barrier_line)


# ===========================================================================
# Feature F20: Shared-Memory Bank-Conflict Negative & Counterexample Cases (2)
# ===========================================================================


def test_t2_f20_01_stride2_4b_bank_conflict_counterexample(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F20-01: Stride-2 4B shared-memory access fails `prove_bank_conflict_free` with
    explicit `{"tid1", "tid2", "bank"}` counterexample (`0 <= tid1 < tid2 < 32`).
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f20_bank_conflict_traps.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    failed = [ob for ob in res.obligations_for("smem_stride2_trap") if ob.get("status") == "FAILED"]
    assert failed, res.json()
    cx = failed[0].get("counterexample")
    assert isinstance(cx, dict), failed[0]
    for key in ("tid1", "tid2", "bank"):
        assert isinstance(cx.get(key), int), cx
    assert 0 <= cx["tid1"] < cx["tid2"] < 32, cx
    assert 0 <= cx["bank"] < 32, cx


def test_t2_f20_02_xor_swizzle_tid3_16b_bank_conflict_same_txn_group(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F20-02: Colliding FlashAttention XOR swizzle (`tid & 3`) for 16B `v4` fails with
    `tid1 < tid2` in the same 8-thread transaction group (`tid1 // 8 == tid2 // 8`).
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f20_bank_conflict_traps.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    failed = [
        ob
        for ob in res.obligations_for("smem_xor_swizzle_bad_tid3")
        if ob.get("status") == "FAILED"
    ]
    assert failed, res.json()
    cx = failed[0].get("counterexample")
    assert isinstance(cx, dict), failed[0]
    for key in ("tid1", "tid2", "bank"):
        assert isinstance(cx.get(key), int), cx
    assert 0 <= cx["tid1"] < cx["tid2"] < 32, cx
    assert cx["tid1"] // 8 == cx["tid2"] // 8, cx
    assert 0 <= cx["bank"] < 32, cx


# ===========================================================================
# Feature F21: Hopper/Blackwell TMA & Ping-Pong Negative Cases (2)
# ===========================================================================


def test_t2_f21_01_overlapping_pingpong_stages_rejected_sm90a(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F21-01: Overlapping ping-pong shared-memory stages (`[0..512)` vs `[256..768)`)
    fail `prove_disjoint_slices` on `sm_90a`.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f21_hopper_tma_traps.mojo",
        "--target-accelerator",
        "sm_90a",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    failed = [
        ob for ob in res.obligations_for("pingpong_overlap_trap") if ob.get("status") == "FAILED"
    ]
    assert failed, res.json()


def test_t2_f21_02_broken_128b_tma_alignment_rejected_sm90a(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F21-02: Shared-memory pointer offset by 16B fails `prove_aligned[128]` on `sm_90a`."""
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f21_hopper_tma_traps.mojo",
        "--target-accelerator",
        "sm_90a",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    failed = [ob for ob in res.obligations_for("tma_align128_trap") if ob.get("status") == "FAILED"]
    assert failed, res.json()


# ===========================================================================
# Feature F22: Host->GPU Launch Contract Negative Cases (3)
# ===========================================================================


def test_t2_f22_01_host_gpu_mismatched_block_dim_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F22-01: Launching a kernel with `block_dim=128` when kernel `requires(bdim == 256)`
    fails `call_requires` verification (`rc == 1`).
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f22_host_gpu_traps.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("launch_bad_block_dim")
    assert any(ob.get("kind") == "call_requires" and ob.get("status") == "FAILED" for ob in obs), (
        obs
    )


def test_t2_f22_02_host_gpu_aliased_buffers_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F22-02: Passing the same `DeviceBuffer` twice to a kernel with `requires_disjoint`
    fails `call_requires` verification (`rc == 1`).
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f22_host_gpu_traps.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("launch_aliased_buffers")
    assert any(ob.get("kind") == "call_requires" and ob.get("status") == "FAILED" for ob in obs), (
        obs
    )


def test_t2_f22_03_host_gpu_violated_scalar_contract_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F22-03: Launching a kernel with `cols=1020` when kernel `requires(cols % 1024 == 0)`
    fails `call_requires` verification (`rc == 1`).
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f22_host_gpu_traps.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("launch_bad_cols")
    assert any(ob.get("kind") == "call_requires" and ob.get("status") == "FAILED" for ob in obs), (
        obs
    )


# ===========================================================================
# Feature F23: Multi-Versioning Soundness & Fallback Cases (2)
# ===========================================================================


def test_t2_f23_01_multiversion_weak_align8_guard_rejected(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F23-01: Weakened `Int(out_ptr) % 8 == 0` guard fails 16B `verified_store[4, 16]`
    with a non-empty counterexample.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f23_multiversion_weak_guard.mojo",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    failed = [
        ob for ob in res.obligations_for("scale_2d_weak_guard") if ob.get("status") == "FAILED"
    ]
    assert failed, res.json()
    assert failed[0].get("counterexample"), failed[0]


def test_t2_f23_02_multiversion_unaligned_runtime_fallback_no_sigsegv(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T2-F23-02: Lowered multi-versioned binary executes unaligned `+4B` and odd-`cols`
    fallback paths safely without SIGSEGV or corrupted output.
    """
    r_low, exe_low = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f23_multiversion_cpu.mojo",
        emit="exe",
        extra_args=("--forbid-axioms", "--json"),
        suffix="_f23_mv_exe",
    )
    assert r_low.returncode == 0, f"{r_low.stdout}\n{r_low.stderr}"
    proc = run_native_binary(exe_low)
    assert proc.returncode == 0, proc.stderr
    parts = proc.stdout.strip().split()
    assert parts == ["MV_OK", "272", "304", "165"], proc.stdout


# ===========================================================================
# Feature F24: Verified Intrinsics Negative & Boundary Cases (3)
# ===========================================================================


def test_t2_f24_01_oob_verified_inbounds_load_fails_with_counterexample(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F24-01: Off-by-one OOB `verified_inbounds_load(src, n)` fails with counterexample."""
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f24_intrinsics_traps.mojo",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    failed = [ob for ob in res.obligations_for("fn_oob_span_load") if ob.get("status") == "FAILED"]
    assert failed, res.json()
    assert failed[0].get("counterexample"), failed[0]


def test_t2_f24_02_reachable_verified_unreachable_fails_with_witness(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F24-02: Reachable `verified_unreachable()` (`if x == 5`) fails with a witness."""
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f24_intrinsics_traps.mojo",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    failed = [
        ob for ob in res.obligations_for("fn_reachable_unreachable") if ob.get("status") == "FAILED"
    ]
    assert failed, res.json()
    cx = failed[0].get("counterexample")
    assert isinstance(cx, dict) and cx, failed[0]
    assert 5 in cx.values(), cx


def test_t2_f24_03_divergent_verified_unreachable_never_warns_divergent_assume(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F24-03: Dead `verified_unreachable()` under a divergent branch verifies cleanly
    under `--deny-warnings` and never triggers `DIVERGENT_ASSUME`.
    """
    src = tmp_path / "div_unreach_clean.mojo"
    src.write_text(
        "from mover import mark_divergent, verified_unreachable\n\n"
        "@no_inline\n"
        "def fn_div_unreach(lane: Int, n: Int) -> Int:\n"
        "    mark_divergent(lane)\n"
        "    if lane >= 0 and lane < n:\n"
        "        if lane >= n:\n"
        "            verified_unreachable()\n"
        "            return -1\n"
        "        return lane\n"
        "    return 0\n\n"
        "def main():\n"
        "    _ = fn_div_unreach(0, 32)\n",
        encoding="utf-8",
    )
    res = run_mover("verify", src, "--deny-warnings", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert not has_warning(data, "DIVERGENT_ASSUME"), data


# ===========================================================================
# Feature F25: Interprocedural Soundness Traps (3)
# ===========================================================================


def test_t2_f25_01_unproven_callee_ensures_aligned_not_trusted_in_caller(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F25-01: Unproven callee `ensures_aligned[16]` fails in callee AND is NOT trusted
    in the caller (`caller_bad_align` must also FAIL).
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f25_interproc_soundness.mojo",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    assert any(ob.get("status") == "FAILED" for ob in res.obligations_for("bad_aligned_callee")), (
        res.json()
    )
    assert any(ob.get("status") == "FAILED" for ob in res.obligations_for("caller_bad_align")), (
        res.json()
    )


def test_t2_f25_02_unproven_callee_ensures_isfinite_not_trusted_in_caller(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F25-02: Unproven callee `ensures_isfinite` fails in callee AND is NOT trusted
    in the caller (`caller_bad_finite` must also FAIL).
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f25_interproc_soundness.mojo",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    assert any(ob.get("status") == "FAILED" for ob in res.obligations_for("bad_finite_callee")), (
        res.json()
    )
    assert any(ob.get("status") == "FAILED" for ob in res.obligations_for("caller_bad_finite")), (
        res.json()
    )


def test_t2_f25_03_unproven_callee_ensures_positive_not_trusted_in_caller(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F25-03: Unproven callee `ensures_positive` fails in callee AND is NOT trusted
    in the caller (`caller_bad_positive` must also FAIL).
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t2_f25_interproc_soundness.mojo",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    assert any(ob.get("status") == "FAILED" for ob in res.obligations_for("bad_positive_callee")), (
        res.json()
    )
    assert any(ob.get("status") == "FAILED" for ob in res.obligations_for("caller_bad_positive")), (
        res.json()
    )


# ===========================================================================
# Feature F26: Incremental Z3 Cache Soundness & Recovery Cases (3)
# ===========================================================================


def test_t2_f26_01_no_cache_disables_hits_and_disk_writes(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F26-01: `--no-cache` disables cache hits and writes zero files to `z3_cache`."""
    src = FIXTURES_DIR / "t1_f8_emit_targets.mojo"
    cdir = tmp_path / "disabled_cache"
    for _ in range(2):
        res = run_mover("verify", src, "--no-cache", "--cache-dir", cdir, "--json")
        assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
        data = res.json()
        assert data["cache"]["enabled"] is False, data
        assert data["cache"]["hits"] == 0, data
    assert not list((cdir / "z3_cache").rglob("*.json")) if (cdir / "z3_cache").exists() else True


def test_t2_f26_02_callee_edit_invalidates_caller_cache_soundness(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F26-02: Mutating a `@no_inline` callee so its `ensures` breaks invalidates the
    textually unchanged caller's cache entry (no stale PROVEN hit on caller).
    """
    cdir = tmp_path / "invalidation_cache"
    src = tmp_path / "caller_callee_f26.mojo"
    good_code = (
        "from mover import ensures, prove, requires\n\n"
        "@no_inline\n"
        "def callee_inc(x: Int) -> Int:\n"
        "    requires(x >= 0 and x <= 100)\n"
        "    var res = x + 1\n"
        "    ensures(res >= 1)\n"
        "    return res\n\n"
        "@no_inline\n"
        "def caller_uses_inc(x: Int) -> Int:\n"
        "    requires(x >= 0 and x <= 100)\n"
        "    var y = callee_inc(x)\n"
        "    prove(y >= 1)\n"
        "    return y\n\n"
        "def main():\n"
        "    _ = caller_uses_inc(5)\n"
    )
    src.write_text(good_code, encoding="utf-8")

    r1 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert r1.returncode == 0, f"{r1.stdout}\n{r1.stderr}"
    assert r1.json().get("ok") is True

    # Mutate ONLY callee_inc body so ensures(res >= 1) fails at x == 0
    bad_code = good_code.replace("var res = x + 1", "var res = x")
    src.write_text(bad_code, encoding="utf-8")

    r2 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    d2 = assert_exit1_verification_or_policy(r2)
    assert d2["cache"]["misses"] >= 2, d2
    assert any(ob.get("status") == "FAILED" for ob in r2.obligations_for("callee_inc")), d2
    assert any(ob.get("status") == "FAILED" for ob in r2.obligations_for("caller_uses_inc")), d2


def test_t2_f26_03_corrupt_cache_json_recovers_cleanly(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F26-03: Corrupting all on-disk Z3 cache JSON files recovers cleanly (`rc == 0`,
    re-computes as misses, and self-heals for subsequent warm hits).
    """
    src = FIXTURES_DIR / "t1_f8_emit_targets.mojo"
    cdir = tmp_path / "corrupt_cache"

    r1 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert r1.returncode == 0, f"{r1.stdout}\n{r1.stderr}"

    cache_files = list((cdir / "z3_cache" / "v1").rglob("*.json"))
    assert cache_files, f"Expected cache files in {cdir}"
    for cf in cache_files:
        cf.write_text("{corrupted json!!!", encoding="utf-8")

    r2 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert r2.returncode == 0, f"{r2.stdout}\n{r2.stderr}"
    d2 = r2.json()
    assert d2.get("ok") is True
    assert d2["cache"]["misses"] >= 1, d2
    assert d2["cache"]["hits"] == 0, d2

    r3 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert r3.returncode == 0, f"{r3.stdout}\n{r3.stderr}"
    d3 = r3.json()
    assert d3["cache"]["hits"] >= 1, d3
    assert d3["cache"]["misses"] == 0, d3


# ===========================================================================
# Feature F27: Candidate Preconditions Soundness & Float Hints (2)
# ===========================================================================


def test_t2_f27_01_candidate_preconditions_never_emit_axiom(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F27-01: Neither `contract_mojo` nor `contract_comment` in any
    `candidate_preconditions` entry ever emits `axiom` across failure fixtures.
    """
    for fixture in (
        "t1_f27_candidate_preconditions.mojo",
        "t1_f6_counterexamples.mojo",
    ):
        res = cached_mover("verify", FIXTURES_DIR / fixture, "--json")
        assert res.returncode == 1, f"{fixture}: {res.stdout}\n{res.stderr}"
        for ob in res.json().get("obligations", []):
            assert_candidate_preconditions_schema(ob)


def test_t2_f27_02_float_failures_populate_both_hint_and_candidates(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F27-02: Float contract failures (`prove_isfinite`, `prove_positive`) populate
    both a non-empty `hint` and structured `requires_isfinite` / `requires_positive`
    `candidate_preconditions`.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f27_candidate_preconditions.mojo",
        "--json",
    )
    assert_exit1_verification_or_policy(res)
    failed = [
        ob for ob in res.obligations_for("fn_fail_float_contracts") if ob.get("status") == "FAILED"
    ]
    assert len(failed) >= 2, failed
    all_contracts: list[str] = []
    for ob in failed:
        assert isinstance(ob.get("hint"), str) and ob["hint"].strip(), ob
        cands = assert_candidate_preconditions_schema(ob, require_nonempty=True)
        all_contracts.extend(c["contract_mojo"] for c in cands)
    joined = " ".join(all_contracts)
    assert "requires_isfinite" in joined and "requires_positive" in joined, all_contracts


# ===========================================================================
# Feature F28: `mover audit` Isolation, Policy & Error-Envelope Cases (3)
# ===========================================================================


def test_t2_f28_01_audit_compile_error_isolation(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F28-01: A broken `.mojo` file inside a repo does not prevent `mover audit` from
    verifying sibling valid files (`files_passed == 2`, `files_errored == 1`, `rc == 1`).
    """
    repo = tmp_path / "isolation_repo"
    repo.mkdir()
    cdir = tmp_path / "isolation_cache"
    for name in ("good1.mojo", "good2.mojo"):
        (repo / name).write_text(
            "@no_inline\n"
            "def ok_fn(x: Int) -> Int:\n"
            "    # @requires(x >= 0 and x <= 10)\n"
            "    # @prove(x >= 0)\n"
            "    return x\n\n"
            "def main():\n"
            "    _ = ok_fn(1)\n",
            encoding="utf-8",
        )
    (repo / "broken.mojo").write_text("def broken(:\n", encoding="utf-8")

    res = run_mover("audit", repo, "--cache-dir", cdir, "--json")
    assert res.returncode == 1, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert_audit_json_schema(data)
    assert data["ok"] is False
    assert data["files_scanned"] == 3
    assert data["files_passed"] == 2
    assert data["files_errored"] == 1
    by_name = {Path(str(f["path"])).name: f for f in data["files"]}
    assert by_name["good1.mojo"]["status"] == "passed"
    assert by_name["good2.mojo"]["status"] == "passed"
    assert by_name["broken.mojo"]["status"] == "error"
    assert by_name["broken.mojo"].get("error"), by_name["broken.mojo"]


def test_t2_f28_02_audit_forbid_axioms_and_no_auto_comments_deny_warnings(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F28-02: `mover audit` enforces `--forbid-axioms` (with `axioms_by_file`) and
    `--no-auto-comments --deny-warnings` (`rc == 1`).
    """
    repo = tmp_path / "policy_repo"
    repo.mkdir()
    cdir = tmp_path / "policy_cache"
    (repo / "with_axiom.mojo").write_text(
        "from mover import axiom, prove\n\n"
        "@no_inline\n"
        "def ax_fn(n: Int) -> Int:\n"
        '    axiom["boundary"](n > 0)\n'
        "    prove(n > 0)\n"
        "    return n\n\n"
        "def main():\n"
        "    _ = ax_fn(1)\n",
        encoding="utf-8",
    )
    (repo / "with_comments.mojo").write_text(
        "@no_inline\n"
        "def cm_fn(n: Int) -> Int:\n"
        "    # @requires(n > 0 and n <= 10)\n"
        "    # @prove(n > 0)\n"
        "    return n\n\n"
        "def main():\n"
        "    _ = cm_fn(1)\n",
        encoding="utf-8",
    )

    r_ax = run_mover("audit", repo, "--forbid-axioms", "--cache-dir", cdir, "--json")
    assert r_ax.returncode == 1, f"{r_ax.stdout}\n{r_ax.stderr}"
    d_ax = r_ax.json()
    assert_audit_json_schema(d_ax)
    assert d_ax["ok"] is False
    assert d_ax["axioms_total"] >= 1, d_ax
    assert any("with_axiom.mojo" in k for k in d_ax["axioms_by_file"]), d_ax["axioms_by_file"]

    r_warn = run_mover(
        "audit", repo, "--no-auto-comments", "--deny-warnings", "--cache-dir", cdir, "--json"
    )
    assert r_warn.returncode == 1, f"{r_warn.stdout}\n{r_warn.stderr}"
    d_warn = r_warn.json()
    assert_audit_json_schema(d_warn)
    assert d_warn["ok"] is False
    assert d_warn["warnings_total"] >= 1, d_warn


def test_t2_f28_03_audit_missing_path_exits_2_json_error(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F28-03: `mover audit <nonexistent> --json` exits `2` with valid JSON error envelope."""
    res = run_mover("audit", tmp_path / "missing_repo_dir", "--json")
    assert_exit2_json_error(res)
