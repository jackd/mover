"""Tier 1 Opaque-Box E2E Tests: Happy-Path Equivalence Classes (`100` tests across `F1`-`F28`).

Every test invokes `mover` strictly as an opaque-box CLI user or downstream AI agent
via subprocess commands (`verify`, `build`, `diff`, `lower`, `suggest`, `audit`), inspecting
exit codes, stdout/stderr, `--json` payloads, emitted `.ll` / `.s` / `.ptx` / `.o` / `.so` /
native executable artifacts, `ctypes.CDLL` calls, `git` metadata, and documentation.
Zero modules from `mover` or `src/mover/*` are imported.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from e2e.conftest import (
    FIXTURES_DIR,
    REPO_ROOT,
    CachedArtifactFn,
    CachedMoverFn,
    RunMoverFn,
    assert_audit_json_schema,
    assert_candidate_preconditions_schema,
    assert_zero_axiom_max_swiglu_report,
    build_isolated_env,
    extract_asm_fn,
    extract_llvm_fn,
    find_max_kernel_file,
    find_ptx_artifact,
    get_lower_stats,
    has_warning,
    max_kernel_gpu_args,
    read_elf_e_type,
    run_mojo_build,
    run_native_binary,
)

INT64_MAX: int = (1 << 63) - 1
ALLOWED_UNKNOWN_REASONS: frozenset[str] = frozenset(
    {
        "overflow_unguarded",
        "unsupported_int_op",
        "dropped_compound_assumption",
        "solver_timeout",
    }
)


# ===========================================================================
# Feature F1: Turnkey Toolchain, Symlink-Safe Path Discovery & Git Hygiene (5)
# ===========================================================================


def test_t1_f1_01_cli_help_and_subcommands(cached_mover: CachedMoverFn) -> None:
    """T1-F1-01: Top-level and all 4 subcommand `--help` screens advertise Phase 2A flags."""
    top = cached_mover("--help", use_console_script=True)
    assert top.returncode == 0, top.stderr
    for sub in ("verify", "build", "diff", "lower"):
        assert sub in top.stdout

    sub_helps = {sub: cached_mover(sub, "--help") for sub in ("verify", "build", "diff", "lower")}
    for sub, res in sub_helps.items():
        assert res.returncode == 0, f"{sub} --help failed: {res.stderr}"
        for common_flag in (
            "--comments",
            "--forbid-axioms",
            "--deny-warnings",
            "--target-accelerator",
            "--json",
        ):
            assert common_flag in res.stdout, f"Missing {common_flag} in `mover {sub} --help`"

    assert "--lower" in sub_helps["diff"].stdout
    lower_help = sub_helps["lower"].stdout
    for emit_choice in ("llvm", "asm", "object", "obj", "shared-lib", "exe"):
        assert emit_choice in lower_help, f"Missing --emit choice {emit_choice!r} in lower --help"


def test_t1_f1_02_symlinked_venv_python_discovers_mojo(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F1-02: External symlinked venv Python discovers `mojo` with `.venv/bin` off `PATH`."""
    ext_venv = tmp_path / "ext_venv"
    os.symlink(Path(sys.prefix), ext_venv)
    symlink_python = ext_venv / "bin" / "python"

    res = run_mover(
        "verify",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        "--json",
        python_exe=symlink_python,
        env_overrides={"PATH": "/usr/bin:/bin"},
    )
    assert res.returncode == 0, f"Symlink discovery failed:\n{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0
    assert data["summary"]["unknown"] == 0


def test_t1_f1_03_llvm20_toolchain_invocation_via_mover_lower(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F1-03: `mover lower --emit asm` invokes `opt-20` + `llc-20` end-to-end."""
    res, asm_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        emit="asm",
        extra_args=("--json",),
        suffix=".s",
    )
    assert res.returncode == 0, f"mover lower --emit asm failed:\n{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    assert asm_path.exists() and asm_path.stat().st_size > 0


def test_t1_f1_04_pyproject_declares_max_and_prek_for_consumers(
    e2e_session_dir: Path,
) -> None:
    """T1-F1-04: `pyproject.toml` declares `max` & `prek` and `prek --version` runs cleanly."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [str(d).lower() for d in pyproject.get("project", {}).get("dependencies", [])]
    dev_deps = [
        str(d).lower()
        for group in pyproject.get("dependency-groups", {}).values()
        if isinstance(group, list)
        for d in group
    ]
    opt_deps = [
        str(d).lower()
        for group in pyproject.get("project", {}).get("optional-dependencies", {}).values()
        if isinstance(group, list)
        for d in group
    ]
    all_declared = [*deps, *dev_deps, *opt_deps]
    assert any(re.match(r"^max($|[^a-z0-9_-])", d) for d in all_declared), (
        f"Expected `max` in pyproject.toml dependencies, got {all_declared!r}"
    )
    assert any(re.match(r"^prek($|[^a-z0-9_-])", d) for d in all_declared), (
        f"Expected `prek` in pyproject.toml dependency groups, got {all_declared!r}"
    )

    prek_bin = Path(sys.prefix) / "bin" / "prek"
    proc = subprocess.run(
        [str(prek_bin), "--version"],
        cwd=str(e2e_session_dir),
        env=build_isolated_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "prek" in proc.stdout.lower()


def test_t1_f1_05_repo_local_git_identity_and_teamwork_ignore_hygiene() -> None:
    """T1-F1-05: Repo-local git identity is configured and teamwork/E2E spec files are ignored."""
    env = build_isolated_env()
    name_proc = subprocess.run(
        ["git", "config", "--local", "user.name"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    email_proc = subprocess.run(
        ["git", "config", "--local", "user.email"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert name_proc.returncode == 0
    assert email_proc.returncode == 0
    assert name_proc.stdout.strip() == "Dominic Jack"
    assert email_proc.stdout.strip() == "thedomjack@gmail.com"

    for ignored_target in (
        ".agents/teamwork/ORIGINAL_REQUEST.md",
        "TEST_INFRA.md",
        "TEST_READY.md",
    ):
        ig_proc = subprocess.run(
            ["git", "check-ignore", "-q", ignored_target],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ig_proc.returncode == 0, (
            f"Expected {ignored_target!r} to be excluded from git tracking"
        )


# ===========================================================================
# Feature F2: Complete & Fail-Closed `--comments` Desugaring (7)
# ===========================================================================


def test_t1_f2_01_comments_scalar_requires_ensures_prove_invariant(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F2-01: `--comments` desugars scalar `requires`, `ensures`, `prove`, and `invariant`."""
    res = cached_mover("verify", FIXTURES_DIR / "t1_f2_comments.mojo", "--comments", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True

    obs = res.obligations_for("fn_scalar_loop_comments")
    kinds = {ob["kind"] for ob in obs}
    assert "invariant_entry" in kinds or "invariant_init" in kinds, kinds
    assert {"invariant_step", "prove", "ensures"}.issubset(kinds), kinds
    for ob in obs:
        assert ob["status"] == "PROVEN"
        loc_str = str(ob.get("location", ""))
        assert ".desugared" not in loc_str
        assert "t1_f2_comments.mojo" in loc_str
        if isinstance(ob.get("loc"), dict):
            assert str(ob["loc"]["file"]).endswith("t1_f2_comments.mojo")


def test_t1_f2_02_comments_requires_aligned_and_prove_aligned(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F2-02: `--comments` desugars `# @requires_aligned[16]` and `# @prove_aligned[16]`."""
    res = cached_mover("verify", FIXTURES_DIR / "t1_f2_comments.mojo", "--comments", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_aligned_comments")
    assert obs, "Expected alignment obligations for fn_aligned_comments"
    assert any(
        (ob["kind"] == "prove_aligned" or "prove_aligned" in str(ob.get("detail", "")))
        and ob["status"] == "PROVEN"
        for ob in obs
    ), obs


def test_t1_f2_03_comments_requires_prove_axiom_nonnull(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F2-03: `--comments` desugars `# @requires_nonnull`, `# @prove_nonnull`, `#
    @axiom_nonnull`.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t1_f2_comments.mojo", "--comments", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    obs = res.obligations_for("fn_nonnull_comments")
    assert any(
        (ob["kind"] == "prove_nonnull" or "prove_nonnull" in str(ob.get("detail", "")))
        and ob["status"] == "PROVEN"
        for ob in obs
    ), obs
    assert any(
        ob["kind"] in ("call_requires_nonnull", "call_requires") and ob["status"] == "PROVEN"
        for ob in data["obligations"]
    )
    reasons = {ax.get("reason") for ax in data.get("axioms", [])}
    assert "host buffer nonnull" in reasons, reasons


def test_t1_f2_04_comments_requires_prove_axiom_disjoint(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F2-04: `--comments` desugars `# @requires_disjoint`, `# @prove_disjoint`, `#
    @axiom_disjoint`.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t1_f2_comments.mojo", "--comments", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    obs = res.obligations_for("fn_disjoint_comments")
    assert any(
        (ob["kind"] == "prove_disjoint" or "prove_disjoint" in str(ob.get("detail", "")))
        and ob["status"] == "PROVEN"
        for ob in obs
    ), obs
    reasons = {ax.get("reason") for ax in data.get("axioms", [])}
    assert "distinct allocations" in reasons, reasons


def test_t1_f2_05_comments_requires_and_prove_disjoint_slices(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F2-05: `--comments` desugars `# @requires_disjoint_slices` & `#
    @prove_disjoint_slices`.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t1_f2_comments.mojo", "--comments", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_disjoint_slices_comments")
    assert any(
        (
            ob["kind"] == "prove_disjoint_slices"
            or "prove_disjoint_slices" in str(ob.get("detail", ""))
        )
        and ob["status"] == "PROVEN"
        for ob in obs
    ), obs
    assert any(
        ob["kind"] in ("call_requires_disjoint_slices", "call_requires")
        and ob["status"] == "PROVEN"
        for ob in obs
    ), obs


def test_t1_f2_06_comments_mark_divergent_gpu_launch_bounds_and_dual_axiom_syntax(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F2-06: `--comments` accepts `# @mark_divergent`, `# @gpu_launch_bounds`, and both
    `# @axiom` forms.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t1_f2_comments.mojo", "--comments", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    reasons = {str(ax.get("reason", "")) for ax in data.get("axioms", [])}
    assert "bracket_syntax_reason" in reasons, reasons
    assert "paren_syntax_reason" in reasons, reasons
    assert any("GPU hardware guarantees" in r for r in reasons), reasons

    obs = res.obligations_for("fn_gpu_and_dual_axioms_comments")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f2_07_commented_standard_mojo_decorators_and_stock_mojo_build(
    cached_mover: CachedMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F2-07: Commented standard Mojo decorators pass `--comments`, and stock `mojo build`
    succeeds.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t1_f2_comments.mojo", "--comments", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_commented_mojo_decorators")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs

    stock_exe = tmp_path / "stock_f2_exe"
    build_proc = run_mojo_build(FIXTURES_DIR / "t1_f2_comments.mojo", "-o", stock_exe)
    assert build_proc.returncode == 0, build_proc.stderr
    run_proc = run_native_binary(stock_exe)
    assert run_proc.returncode == 0, run_proc.stderr
    assert run_proc.stdout.strip() == "T1_F2_COMMENTS_OK 78"


# ===========================================================================
# Feature F3: LLVM IR Parser & Purity-Lint Soundness Hardening (5)
# ===========================================================================


def test_t1_f3_01_ptrtoint_and_pointer_casts_parse_and_lower(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F3-01: `ptrtoint` and pointer offset casts parse into VIR and verify/lower cleanly."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f3_parser_purity.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    obs = res.obligations_for("fn_ptrtoint_arith")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs
    assert ll_path.exists()


def test_t1_f3_02_gpu_addrspace_pointers_sm80_verify_and_lower(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F3-02: NVPTX `sm_80` shared/global `ptr addrspace(N)` & `addrspacecast` verify and
    emit PTX.
    """
    res, out_base = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f3_gpu_addrspace.mojo",
        emit="asm",
        extra_args=("--target-accelerator", "sm_80", "--json"),
        suffix=".ptx",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0
    ptx_file = find_ptx_artifact(out_base)
    ptx_text = ptx_file.read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "gpu_addrspace" in ptx_text


def test_t1_f3_03_float_fast_math_calls_alongside_integer_contracts(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F3-03: Float `rsqrt` / FMA fast-math call sites parse cleanly beside integer loop
    contracts.
    """
    res, _ = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f3_parser_purity.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_fast_math_and_int_contract")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f3_04_llvm22_call_and_param_attributes_parsed_and_opt20_verified(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F3-04: Mojo 1.3.0 LLVM 22 call/param attrs parse and lower cleanly through `opt-22`."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f3_parser_purity.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_llvm22_span_list_attrs")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs
    ir_text = ll_path.read_text(encoding="utf-8")
    assert "define " in ir_text
    assert "__mover_" not in ir_text


def test_t1_f3_05_pure_value_helper_verified_and_lowered_memory_none(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F3-05: Pure `@no_inline` helper lowers with `memory(none)`, `lshr`, `0` assumes,
    and caller DCE.
    """
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f3_parser_purity.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    stats = get_lower_stats(res.json())
    assert stats["pure_fn_assumes_stripped"] >= 1

    ir_text = ll_path.read_text(encoding="utf-8")
    pure_hdr, pure_body = extract_llvm_fn(ir_text, "pure_scale_div8")
    assert "@llvm.assume" not in pure_body
    assert re.search(r"\blshr\s+i(?:32|64)\b.*,\s*3\b", pure_body), pure_body

    # Verify `memory(none)` directly on header or referenced `#<attr_group>`
    attr_match = re.search(r"#(\d+)", pure_hdr)
    has_mem_none = "memory(none)" in pure_hdr or "readnone" in pure_hdr
    if not has_mem_none and attr_match:
        grp = f"attributes #{attr_match.group(1)} ="
        has_mem_none = any(
            ln.startswith(grp) and ("memory(none)" in ln or "readnone" in ln)
            for ln in ir_text.splitlines()
        )
    assert has_mem_none, f"Expected memory(none) on pure_scale_div8: {pure_hdr}"

    _, caller_body = extract_llvm_fn(ir_text, "caller_dead_and_loop_pure")
    assert "pure_scale_div8" not in "\n".join(caller_body.splitlines()[1:]), caller_body


# ===========================================================================
# Feature F4: Hybrid-SMT Unsigned/Division Completeness & UNKNOWN Reasons (6)
# ===========================================================================


def test_t1_f4_01_hybrid_smt_unsigned_comparisons_ult_ule_ugt_uge(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F4-01: Sign-guarded `UInt64` `ult`/`ule`/`ugt`/`uge` + nonlinear index verify `PROVEN`."""
    res = cached_mover("verify", FIXTURES_DIR / "t1_f4_hybrid_smt.mojo", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    obs = res.obligations_for("fn_uint64_cmp_nonlinear")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f4_02_hybrid_smt_symbolic_positive_sdiv_srem(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F4-02: Symbolic positive signed `sdiv` (`//`) and `srem` (`%`) verify Euclidean
    identity.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t1_f4_hybrid_smt.mojo", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_sym_sdiv_srem")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f4_03_hybrid_smt_symbolic_positive_udiv_urem(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F4-03: Symbolic positive unsigned `UInt64` `udiv` and `urem` verify Euclidean identity."""
    res = cached_mover("verify", FIXTURES_DIR / "t1_f4_hybrid_smt.mojo", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_sym_udiv_urem")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f4_04_hybrid_smt_nonlinear_tile_b_times_block_plus_tid(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F4-04: Nonlinear tile coordinate `b * BLOCK + tid < G * BLOCK` verifies `PROVEN`."""
    res = cached_mover("verify", FIXTURES_DIR / "t1_f4_hybrid_smt.mojo", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_nonlinear_tile_bounds")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f4_05_proven_obligations_expose_null_unknown_reason_field(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F4-05: Every `PROVEN` obligation includes `"unknown_reason": None` in `--json`."""
    res = cached_mover("verify", FIXTURES_DIR / "t1_f4_hybrid_smt.mojo", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obligations = res.json()["obligations"]
    assert obligations
    for ob in obligations:
        assert "unknown_reason" in ob, f"Missing 'unknown_reason' key in obligation: {ob}"
        if ob["status"] == "PROVEN":
            assert ob["unknown_reason"] is None, ob


def test_t1_f4_06_unknown_obligation_populates_structured_unknown_reason(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F4-06: `UNKNOWN` obligations report structured `"unknown_reason"` enum values."""
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f4_unknown_schema.mojo",
        "--timeout-ms",
        "1",
        "--json",
    )
    assert res.returncode == 1, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data["summary"]["unknown"] >= 1
    unknown_obs = [ob for ob in data["obligations"] if ob["status"] == "UNKNOWN"]
    assert unknown_obs
    for ob in unknown_obs:
        assert ob.get("unknown_reason") in ALLOWED_UNKNOWN_REASONS, ob


# ===========================================================================
# Feature F5: `ptrtoint` & Strided/Nested Loop Prover Strengthening (6)
# ===========================================================================


def test_t1_f5_01_ptrtoint_mod16_proven_from_requires_aligned(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F5-01: `Int(ptr) % 16 == 0` (`ptrtoint`) is proven and folds runtime alignment branch."""
    res, _ = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_ptrtoint_align16_fold")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs
    stats = get_lower_stats(res.json())
    assert stats["branches_folded"] >= 1


def test_t1_f5_02_countdown_sgt_loop_inductively_verified(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F5-02: Countdown `while i > 0` (`SGT` guard) loop proves `1 <= i < n`."""
    res, _ = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_countdown_sgt_loop")
    assert obs and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f5_03_ult_and_ne_loop_guards_verified(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F5-03: `while i != n` (`NE`) and `UInt64` `while u < u_lim` (`ULT`) loop guards verify."""
    res, _ = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_ult_and_ne_loops")
    assert len(obs) >= 2 and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f5_04_pow2_strides_4_8_16_32_64_prove_ivar_plus_stride_le_limit(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F5-04: Power-of-two strides `(4, 8, 16, 32, 64)` auto-prove `i + S <= n` with 0
    `@invariant`.
    """
    res, _ = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("fn_pow2_strides_4_8_16_32_64")
    assert len(obs) >= 5 and all(ob["status"] == "PROVEN" for ob in obs), obs


def test_t1_f5_05_nested_child_loop_exports_lowering_facts(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F5-05: Nested child loop (`collect_facts=True`) exports `align 16` upgrades &
    branch folds.
    """
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    stats = get_lower_stats(res.json())
    assert stats["mem_aligns_upgraded"] >= 2, stats
    assert stats["branches_folded"] >= 2, stats

    _, nested_body = extract_llvm_fn(
        ll_path.read_text(encoding="utf-8"), "fn_nested_child_fact_export"
    )
    assert "align 16" in nested_body


def test_t1_f5_06_unconditional_invariant_entailment_and_exit_ensures(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F5-06: Unconditional loop invariant entailment proves exit `ensures` and caller
    `prove`.
    """
    res, _ = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    loop_obs = res.obligations_for("fn_uncond_invariant_entail")
    kinds = {ob["kind"] for ob in loop_obs}
    assert "invariant_entry" in kinds or "invariant_init" in kinds, kinds
    assert {"invariant_step", "ensures"}.issubset(kinds), kinds
    assert all(ob["status"] == "PROVEN" for ob in loop_obs), loop_obs

    caller_obs = res.obligations_for("caller_entailed_ensures")
    assert caller_obs and all(ob["status"] == "PROVEN" for ob in caller_obs), caller_obs


# ===========================================================================
# Feature F6: Human- & Agent-Readable Counterexamples and Failure Context (5)
# ===========================================================================


def test_t1_f6_01_slice_struct_counterexample_renders_addr_len_no_arg_field(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F6-01: `{ptr, i64}` Span counterexample renders `addr(buf)`/`len(buf)` with zero
    `argN.fieldM`.
    """
    json_res = cached_mover("verify", FIXTURES_DIR / "t1_f6_counterexamples.mojo", "--json")
    human_res = cached_mover("verify", FIXTURES_DIR / "t1_f6_counterexamples.mojo")
    assert json_res.returncode == 1
    assert human_res.returncode == 1

    obs = [ob for ob in json_res.obligations_for("fn_cx_span_struct") if ob["status"] == "FAILED"]
    assert obs
    all_keys = {k for ob in obs for k in ob.get("counterexample", {})}
    assert any("len(buf)" in k for k in all_keys) and any("addr(buf)" in k for k in all_keys), (
        all_keys
    )
    assert not any(re.search(r"arg\d+\.field\d+", k) for k in all_keys), all_keys
    assert "arg0.field0" not in human_res.stdout
    assert "arg0.field1" not in human_res.stdout


def test_t1_f6_02_loop_counterexample_resolves_mojo_loop_var_name(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F6-02: Loop obligation counterexample resolves Mojo loop variable `col_idx` (no
    `%`/`phi`).
    """
    res = cached_mover("verify", FIXTURES_DIR / "t1_f6_counterexamples.mojo", "--json")
    assert res.returncode == 1
    obs = [ob for ob in res.obligations_for("fn_cx_loop_var_name") if ob["status"] == "FAILED"]
    assert obs
    cx = obs[0]["counterexample"]
    assert "col_idx" in cx, cx
    assert "n" in cx, cx
    assert not any(k.startswith("%") or "phi" in k.lower() for k in cx), cx


def test_t1_f6_03_counterexample_minimized_to_small_value_window(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F6-03: Failed arithmetic counterexamples are minimized into `[-16, 64]` when
    satisfiable.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t1_f6_counterexamples.mojo", "--json")
    assert res.returncode == 1
    obs = [ob for ob in res.obligations_for("fn_cx_minimized_small") if ob["status"] == "FAILED"]
    assert obs
    cx = obs[0]["counterexample"]
    x_val = int(cx["x"])
    y_val = int(cx["y"])
    assert x_val + y_val >= 10
    assert -16 <= x_val <= 64, cx
    assert -16 <= y_val <= 64, cx


def test_t1_f6_04_overflow_counterexample_tags_int64_max_boundary(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F6-04: Signed overflow counterexample at `2^63 - 1` tags `INT64_MAX` in human
    diagnostics.
    """
    json_res = cached_mover("verify", FIXTURES_DIR / "t1_f6_counterexamples.mojo", "--json")
    human_res = cached_mover("verify", FIXTURES_DIR / "t1_f6_counterexamples.mojo")
    assert json_res.returncode == 1
    obs = [
        ob
        for ob in json_res.obligations_for("fn_cx_int64_max_overflow")
        if ob["status"] == "FAILED"
    ]
    assert obs
    assert int(obs[0]["counterexample"]["x"]) == INT64_MAX
    assert "INT64_MAX" in human_res.stdout


def test_t1_f6_05_interproc_call_requires_reports_callee_location_and_hint(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F6-05: Failed `call_requires` reports `callee_requires_location` and actionable `hint`."""
    src = FIXTURES_DIR / "t1_f6_counterexamples.mojo"
    expected_callee_line = next(
        idx
        for idx, ln in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1)
        if "requires(k >= 16 and k <= 1024 and k % 16 == 0)" in ln
    )
    assert expected_callee_line == 46

    json_res = cached_mover("verify", src, "--json")
    human_res = cached_mover("verify", src)
    assert json_res.returncode == 1

    obs = [
        ob
        for ob in json_res.obligations_for("caller_violates_req")
        if ob["kind"] == "call_requires" and ob["status"] == "FAILED"
    ]
    assert obs
    ob = obs[0]
    callee_loc = ob.get("callee_requires_location")
    assert callee_loc is not None, ob
    if isinstance(callee_loc, dict):
        assert str(callee_loc.get("file", "")).endswith("t1_f6_counterexamples.mojo")
        assert int(callee_loc.get("line", 0)) == expected_callee_line
    else:
        assert f"t1_f6_counterexamples.mojo:{expected_callee_line}" in str(callee_loc)

    hint = ob.get("hint")
    assert isinstance(hint, str) and len(hint.strip()) > 0, ob
    assert hint.strip() in human_res.stdout or "hint" in human_res.stdout.lower()


# ===========================================================================
# Feature F7: Phase 2A Per-Instruction Div/Rem, Aliasing & Pitfall 4 Fix (6)
# ===========================================================================


def test_t1_f7_01_lower_nonneg_sdiv_srem_to_udiv_exact_urem_zero_assume(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F7-01: Non-negative `sdiv`/`srem` lower to `udiv`, `udiv exact`, and `urem` with 0
    assumes.
    """
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    stats = get_lower_stats(res.json())
    assert stats["div_rem_rewrites_applied"] >= 3, stats

    _, body = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_sdiv_srem_nonneg_and_exact")
    assert "udiv exact" in body, body
    assert re.search(r"\budiv\s+i(?:32|64)\b", body), body
    assert re.search(r"\burem\s+i(?:32|64)\b", body), body
    assert not re.search(r"\bsdiv\b", body), body
    assert not re.search(r"\bsrem\b", body), body
    assert "@llvm.assume" not in body, body


def test_t1_f7_02_lower_const_pow2_sdiv_srem_to_shift_and_mask(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F7-02: Non-negative constant pow2 `// 16` and `% 16` lower to `lshr 4` and `and 15`."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    _, body = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_const_pow2_div_rem16")
    assert re.search(r"\blshr\s+i(?:32|64)\b.*,\s*4\b", body), body
    assert re.search(r"\band\s+i(?:32|64)\b.*,\s*15\b", body), body
    assert not re.search(r"\b(?:sdiv|udiv|srem|urem)\b", body), body
    assert "@llvm.assume" not in body, body


def test_t1_f7_03_lower_dynamic_pow2_divisor_to_cttz_lshr_and_zero_assume(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F7-03: Dynamic pow2 `x // d` and `y % d` lower to `@llvm.cttz.i64` + `lshr` + `and`
    (0 `idiv`).
    """
    res_ll, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    res_asm, asm_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        emit="asm",
        extra_args=("--json",),
        suffix=".s",
    )
    assert res_ll.returncode == 0, f"{res_ll.stdout}\n{res_ll.stderr}"
    assert res_asm.returncode == 0, f"{res_asm.stdout}\n{res_asm.stderr}"

    _, ir_body = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_dyn_pow2_div_rem")
    assert "@llvm.cttz.i64" in ir_body or "@llvm.cttz" in ir_body, ir_body
    assert re.search(r"\blshr\b", ir_body), ir_body
    assert re.search(r"\band\b", ir_body), ir_body
    assert not re.search(r"\b(?:sdiv|udiv|srem|urem)\b", ir_body), ir_body
    assert "@llvm.assume" not in ir_body, ir_body

    asm_body = extract_asm_fn(asm_path.read_text(encoding="utf-8"), "fn_dyn_pow2_div_rem")
    assert not re.search(r"^\s*(?:idiv|div)[qlwb]?\b", asm_body, re.MULTILINE), asm_body


def test_t1_f7_04_lower_requires_disjoint_to_noalias_param_attrs(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F7-04: `requires_disjoint(dst, src)` lowers to `noalias` pointer parameter attributes."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    stats = get_lower_stats(res.json())
    assert stats["noalias_params_added"] >= 2, stats

    hdr, _ = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_disjoint_noalias_params")
    assert hdr.count("noalias") >= 2, hdr


def test_t1_f7_05_lower_disjoint_slices_to_alias_scope_and_noalias_metadata(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F7-05: `requires_disjoint_slices` lowers to `!alias.scope` & `!noalias` metadata."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    stats = get_lower_stats(res.json())
    assert stats["alias_scopes_added"] >= 1, stats

    _, body = extract_llvm_fn(ll_path.read_text(encoding="utf-8"), "fn_disjoint_slices_alias_scope")
    assert "!alias.scope" in body, body
    assert "!noalias" in body, body


def test_t1_f7_06_lower_no_builtin_memcpy_eliminates_pitfall4_plt_call(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F7-06: `"no-builtin-memcpy"` prevents `memcpy@PLT` and suppressed
    `DIVERGENT_ASSUME` passes `--deny-warnings`.
    """
    res_ll, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        emit="llvm",
        extra_args=("--deny-warnings", "--json"),
        suffix="_dw.ll",
    )
    res_asm, asm_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f7_lowering.mojo",
        emit="asm",
        extra_args=("--deny-warnings", "--json"),
        suffix="_dw.s",
    )
    assert res_ll.returncode == 0, f"{res_ll.stdout}\n{res_ll.stderr}"
    assert res_asm.returncode == 0, f"{res_asm.stdout}\n{res_asm.stderr}"

    ir_text = ll_path.read_text(encoding="utf-8")
    assert '"no-builtin-memcpy"' in ir_text

    copy_asm = extract_asm_fn(asm_path.read_text(encoding="utf-8"), "fn_pitfall4_no_builtin_memcpy")
    copy_body = "\n".join(copy_asm.splitlines()[1:])
    assert "memcpy" not in copy_body, copy_asm


# ===========================================================================
# Feature F8: Phase 2A Native Executable & Object Compilation (`--emit`) (5)
# ===========================================================================


def test_t1_f8_01_lower_emit_llvm(cached_artifact: CachedArtifactFn) -> None:
    """T1-F8-01: `mover lower --emit llvm` produces verified `.ll` defining `@mover_c_affine`."""
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    ir_text = ll_path.read_text(encoding="utf-8")
    assert "@mover_c_affine(" in ir_text
    assert "__mover_" not in ir_text


def test_t1_f8_02_lower_emit_asm(cached_artifact: CachedArtifactFn) -> None:
    """T1-F8-02: `mover lower --emit asm` emits host assembly for `mover_c_affine` with 0 `idiv`."""
    res, asm_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        emit="asm",
        extra_args=("--json",),
        suffix=".s",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    asm_body = extract_asm_fn(asm_path.read_text(encoding="utf-8"), "mover_c_affine")
    assert "ret" in asm_body
    assert not re.search(r"^\s*(?:idiv|div)[qlwb]?\b", asm_body, re.MULTILINE), asm_body


def test_t1_f8_03_lower_emit_object_and_obj_elf_relocatable(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F8-03: `--emit object` and `--emit obj` both emit valid `ET_REL` ELF `.o` files."""
    res_object, obj1 = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        emit="object",
        extra_args=("--json",),
        suffix="_object.o",
    )
    res_obj, obj2 = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        emit="obj",
        extra_args=("--json",),
        suffix="_obj.o",
    )
    assert res_object.returncode == 0, f"{res_object.stdout}\n{res_object.stderr}"
    assert res_obj.returncode == 0, f"{res_obj.stdout}\n{res_obj.stderr}"

    for obj_path in (obj1, obj2):
        assert read_elf_e_type(obj_path) == 1  # ET_REL
        nm = subprocess.run(
            ["nm", "--defined-only", str(obj_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert nm.returncode == 0, nm.stderr
        assert "mover_c_affine" in nm.stdout


def test_t1_f8_04_lower_emit_shared_lib_loadable_via_python_ctypes(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F8-04: `--emit shared-lib` emits an `ET_DYN` `.so` callable live via Python
    `ctypes.CDLL`.
    """
    res, so_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        emit="shared-lib",
        extra_args=("--json",),
        suffix=".so",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert read_elf_e_type(so_path) == 3  # ET_DYN

    lib = ctypes.CDLL(str(so_path))
    fn = lib.mover_c_affine
    fn.argtypes = [ctypes.c_int64, ctypes.c_int64]
    fn.restype = ctypes.c_int64
    assert int(fn(100, 8)) == 40
    assert int(fn(-5, 8)) == 0


def test_t1_f8_05_lower_emit_exe_runs_natively_with_expected_stdout(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F8-05: `--emit exe` links a runnable native ELF executable producing `MOVER_EXE_OK 42`."""
    res, exe_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f8_emit_targets.mojo",
        emit="exe",
        extra_args=("--json",),
        suffix="_exe",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert read_elf_e_type(exe_path) in (2, 3)  # ET_EXEC or PIE ET_DYN
    proc = run_native_binary(exe_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "MOVER_EXE_OK 42"


# ===========================================================================
# Feature F9: 3-Way `mover diff --lower` Workbench & Bulletproof `--json` (5)
# ===========================================================================


def test_t1_f9_01_diff_lower_human_three_way_table(cached_mover: CachedMoverFn) -> None:
    """T1-F9-01: Human `mover diff --lower` renders a 3-way `Off` / `Assume` / `Lower` table."""
    res = cached_mover("diff", FIXTURES_DIR / "t1_f9_diff_workbench.mojo", "--lower")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    out = res.stdout
    out_low = out.lower()
    assert (
        "off" in out_low and ("assume" in out_low or "verified" in out_low) and "lower" in out_low
    ), f"Expected 3-way Off / Assume(or Verified) / Lower headers in diff output:\n{out}"
    for token in ("kernel_pitfall4_copy", "kernel_dyn_pow2_index"):
        assert token in out, f"Expected {token!r} in 3-way diff output:\n{out}"


def test_t1_f9_02_diff_lower_json_three_way_fields_and_lower_stats(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F9-02: `mover diff --lower --json` exposes `*_off`/`*_verified`/`*_lower` &
    `lower_stats`.
    """
    res = cached_mover("diff", FIXTURES_DIR / "t1_f9_diff_workbench.mojo", "--lower", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert isinstance(data.get("lower_stats"), dict), data

    required_row_keys = (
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
    )
    copy_row = res.diff_row_for("kernel_pitfall4_copy")
    div_row = res.diff_row_for("kernel_dyn_pow2_index")
    for row in (copy_row, div_row):
        for k in required_row_keys:
            assert k in row, f"Missing {k!r} in diff --lower row: {row}"

    assert div_row["div_insns_lower"] == 0
    assert div_row["div_insns_lower"] < div_row["div_insns_off"]
    assert copy_row["call_insns_verified"] >= 1, copy_row
    assert copy_row["call_insns_lower"] == 0, copy_row


def test_t1_f9_03_diff_lower_gpu_sm80_json_v4_and_byte_mem_metrics(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F9-03: GPU `sm_80` `mover diff --lower --json` exposes `v4_mem_insns_*` &
    `byte_mem_insns_*`.
    """
    res = cached_mover(
        "diff",
        FIXTURES_DIR / "t1_f9_gpu_diff.mojo",
        "--lower",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    row = res.diff_row_for("gpu_vec4_and_div_kernel")
    for k in (
        "v4_mem_insns_off",
        "v4_mem_insns_verified",
        "v4_mem_insns_lower",
        "byte_mem_insns_off",
        "byte_mem_insns_verified",
        "byte_mem_insns_lower",
    ):
        assert k in row, f"Missing {k!r} in GPU diff --lower row: {row}"
    assert row["v4_mem_insns_lower"] > row["v4_mem_insns_off"], row
    assert row["byte_mem_insns_lower"] <= row["byte_mem_insns_off"], row


def test_t1_f9_04_two_way_diff_json_backwards_compatibility(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F9-04: 2-way `mover diff --json` exposes `*_off` and `*_verified` metrics cleanly."""
    res = cached_mover("diff", FIXTURES_DIR / "t1_f9_diff_workbench.mojo", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    row = res.diff_row_for("kernel_dyn_pow2_index")
    for k in (
        "insns_off",
        "insns_verified",
        "div_insns_off",
        "div_insns_verified",
        "branch_insns_off",
        "branch_insns_verified",
        "call_insns_off",
        "call_insns_verified",
    ):
        assert k in row, f"Missing 2-way key {k!r} in diff row: {row}"


def test_t1_f9_05_enriched_obligation_json_schema_across_all_four_subcommands(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F9-05: `verify`, `build`, `diff`, `lower` `--json` include `ok` and enriched
    obligation fields.
    """
    src = FIXTURES_DIR / "t1_f9_diff_workbench.mojo"
    r_verify = cached_mover("verify", src, "--json")
    r_diff = cached_mover("diff", src, "--json")
    r_build, _ = cached_artifact("build", src, emit="exe", extra_args=("--json",), suffix="_b")
    r_lower, _ = cached_artifact("lower", src, emit="llvm", extra_args=("--json",), suffix=".ll")

    for label, res in (
        ("verify", r_verify),
        ("build", r_build),
        ("diff", r_diff),
        ("lower", r_lower),
    ):
        assert res.returncode == 0, f"{label} failed:\n{res.stdout}\n{res.stderr}"
        payload: dict[str, Any] = res.json()
        assert payload.get("ok") is True, f"{label} missing ok=True: {payload}"
        obligations = payload.get("obligations", [])
        assert obligations, f"{label} returned empty obligations"
        for ob in obligations:
            assert isinstance(ob.get("loc"), dict), f"{label} obligation missing loc dict: {ob}"
            assert set(ob["loc"].keys()) >= {"file", "line", "column"}, ob["loc"]
            assert isinstance(ob.get("snippet"), str) and ob["snippet"].strip(), ob
            for extra_key in ("callee_requires_location", "unknown_reason", "hint"):
                assert extra_key in ob, f"{label} obligation missing {extra_key!r}: {ob}"


# ===========================================================================
# Feature F10: Expanded Upstream MAX Kernels, 3-Way Benchmarks & Skill (6)
# ===========================================================================


def test_t1_f10_01_upstream_max_rmsnorm_cpu_and_gpu_verify_comments_json(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F10-01: Upstream MAX `max_rms_norm_cpu` and `max_rms_norm_gpu_block` verify with 0
    warnings.
    """
    cpu_file = find_max_kernel_file("max_rms_norm_cpu")
    gpu_file = find_max_kernel_file("max_rms_norm_gpu_block")

    r_cpu = cached_mover("verify", cpu_file, "--comments", "--json")
    r_gpu = cached_mover(
        "verify",
        gpu_file,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    for res in (r_cpu, r_gpu):
        assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
        data = res.json()
        assert data.get("ok") is True
        assert data["summary"]["failed"] == 0
        assert data["summary"]["unknown"] == 0
        assert data["warnings"] == []


def test_t1_f10_02_upstream_max_softmax_and_rope_gpu_verify_and_lower_sm80(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F10-02: Upstream MAX `max_softmax_gpu_block` & `max_rope_gpu` verify & lower to
    `v4` PTX.
    """
    for fn_name in ("max_softmax_gpu_block", "max_rope_gpu"):
        kfile = find_max_kernel_file(fn_name)
        v_res = cached_mover(
            "verify",
            kfile,
            "--comments",
            "--target-accelerator",
            "sm_80",
            "--json",
        )
        assert v_res.returncode == 0, f"{fn_name} verify failed:\n{v_res.stdout}\n{v_res.stderr}"
        v_data = v_res.json()
        assert v_data.get("ok") is True
        assert v_data["summary"]["failed"] == 0
        assert v_data["summary"]["unknown"] == 0
        assert any(fn_name in fn for fn in v_data.get("functions_checked", []))

        l_res, out_base = cached_artifact(
            "lower",
            kfile,
            emit="asm",
            extra_args=("--comments", "--target-accelerator", "sm_80", "--json"),
            suffix=f"_{fn_name}.ptx",
        )
        assert l_res.returncode == 0, f"{fn_name} lower failed:\n{l_res.stdout}\n{l_res.stderr}"
        ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
        assert "ld.global.v4" in ptx_text, f"Expected ld.global.v4 in lowered PTX for {fn_name}"


def test_t1_f10_03_upstream_max_gather_gpu_verifies_and_audits_vocab_axiom(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F10-03: Upstream MAX `max_gather_gpu` verifies on `sm_80` and audits vocabulary
    range axiom.
    """
    kfile = find_max_kernel_file("max_gather_gpu")
    res = cached_mover(
        "verify",
        kfile,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0
    assert data["summary"]["unknown"] == 0
    assert any("max_gather_gpu" in fn for fn in data.get("functions_checked", []))
    gather_axioms = [
        ax
        for ax in data.get("axioms", [])
        if "vocab" in str(ax.get("reason", "")).lower()
        or "token" in str(ax.get("reason", "")).lower()
    ]
    assert gather_axioms, f"Expected audited vocab/token axiom for max_gather_gpu: {data['axioms']}"


def test_t1_f10_04_upstream_max_swiglu_fused_zero_axiom_passes_forbid_axioms(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F10-04: Zero-axiom `TileTensor` `max_swiglu_fused` verifies with zero kernel axioms
    and proven `disjoint_slices` (plus `--forbid-axioms` on standalone module).
    """
    kfile = find_max_kernel_file("max_swiglu_fused")
    gpu_args = max_kernel_gpu_args(kfile)
    base_res = cached_mover(
        "verify",
        kfile,
        "--comments",
        "--deny-warnings",
        *gpu_args,
        "--json",
    )
    assert base_res.returncode == 0, f"{base_res.stdout}\n{base_res.stderr}"
    base_data = base_res.json()
    is_standalone = assert_zero_axiom_max_swiglu_report(base_data)
    assert base_data["policy_violations"] == []
    assert base_data["summary"]["proven"] >= 1

    if is_standalone:
        res = cached_mover(
            "verify",
            kfile,
            "--comments",
            "--forbid-axioms",
            "--deny-warnings",
            *gpu_args,
            "--json",
        )
        assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
        data = res.json()
        assert data.get("ok") is True
        assert data["axioms"] == []
        assert data["entrypoint_preconditions"] == []
        assert data["policy_violations"] == []
        assert data["summary"]["proven"] >= 1


def test_t1_f10_05_benchmark_runners_and_offline_ptx_only_mode(
    e2e_session_dir: Path,
) -> None:
    """T1-F10-05: `benchmarks/run_all.py --help` and 3-way MAX GPU runner `--ptx-only`
    succeed offline.
    """
    env = build_isolated_env()
    help_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "run_all.py"), "--help"],
        cwd=str(e2e_session_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr

    candidate_runners = [
        *sorted((REPO_ROOT / "benchmarks" / "max_kernels").glob("*.py")),
        *sorted((REPO_ROOT / "benchmarks" / "gpu_kernels").glob("*.py")),
    ]
    max_gpu_runners = [
        p
        for p in candidate_runners
        if "--ptx-only" in p.read_text(encoding="utf-8")
        and (
            "load_function" in p.read_text(encoding="utf-8")
            or "DeviceExternalFunction" in p.read_text(encoding="utf-8")
        )
    ]
    assert max_gpu_runners, (
        "Expected batched 3-way MAX GPU runner using DeviceContext.load_function / "
        "DeviceExternalFunction with --ptx-only support in benchmarks/"
    )

    ptx_proc = subprocess.run(
        [sys.executable, str(max_gpu_runners[0]), "--ptx-only"],
        cwd=str(e2e_session_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=300.0,
        check=False,
    )
    assert ptx_proc.returncode == 0, f"{ptx_proc.stdout}\n{ptx_proc.stderr}"


def test_t1_f10_06_mover_usage_skill_adr0007_note08_and_progress_docs() -> None:
    """T1-F10-06: `mover-usage` skill, ADR-0007, Research Note 08, `PROGRESS.md`, and
    `README.md` exist.
    """
    skill_path = REPO_ROOT / ".agents" / "skills" / "mover-usage" / "SKILL.md"
    assert skill_path.exists(), f"Missing {skill_path}"
    skill_text = skill_path.read_text(encoding="utf-8")
    assert skill_text.startswith("---\n"), "SKILL.md must begin with YAML frontmatter"
    assert "name: mover-usage" in skill_text
    assert "description:" in skill_text
    for expected_doc_item in (
        "mover verify",
        "mover diff --lower",
        "mover lower",
        "--emit exe",
        "--comments",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    ):
        assert expected_doc_item in skill_text, f"SKILL.md missing {expected_doc_item!r}"

    adrs = sorted((REPO_ROOT / "docs" / "decisions").glob("ADR-0007-*.md"))
    notes = sorted((REPO_ROOT / "docs" / "research").glob("08-*.md"))
    assert adrs and adrs[0].stat().st_size > 100, "Missing docs/decisions/ADR-0007-*.md"
    assert notes and notes[0].stat().st_size > 100, "Missing docs/research/08-*.md"

    progress_text = (REPO_ROOT / "docs" / "PROGRESS.md").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--emit exe" in readme_text or "diff --lower" in readme_text
    assert "mover-usage" in progress_text or "08-" in progress_text


# ===========================================================================
# Feature F11: Host CPU `--mcpu` Lowering (3)
# ===========================================================================


def test_t1_f11_01_lower_mcpu_native_and_generic_asm(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F11-01: `mover lower --mcpu native` and `--mcpu generic` emit valid host assembly."""
    src = FIXTURES_DIR / "t1_f7_lowering.mojo"
    for mcpu in ("native", "generic"):
        res, out_asm = cached_artifact(
            "lower",
            src,
            emit="asm",
            extra_args=("--mcpu", mcpu, "--json"),
            suffix=f"_mcpu_{mcpu}.s",
        )
        assert res.returncode == 0, f"--mcpu {mcpu} failed:\n{res.stdout}\n{res.stderr}"
        assert res.json().get("ok") is True
        asm_text = out_asm.read_text(encoding="utf-8")
        assert len(asm_text.strip()) > 100
        body = extract_asm_fn(asm_text, "fn_dyn_pow2_div_rem")
        assert not re.search(r"^\s*(?:idiv|div)[qlwb]?\b", body, re.MULTILINE), body


def test_t1_f11_02_lower_mcpu_native_exe_parity(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F11-02: `mover lower --mcpu native --emit exe` matches `--mcpu generic` output."""
    src = FIXTURES_DIR / "t1_f8_emit_targets.mojo"
    r_nat, exe_nat = cached_artifact(
        "lower",
        src,
        emit="exe",
        extra_args=("--mcpu", "native", "--json"),
        suffix="_mcpu_native_exe",
    )
    r_gen, exe_gen = cached_artifact(
        "lower",
        src,
        emit="exe",
        extra_args=("--mcpu", "generic", "--json"),
        suffix="_mcpu_generic_exe",
    )
    assert r_nat.returncode == 0, f"{r_nat.stdout}\n{r_nat.stderr}"
    assert r_gen.returncode == 0, f"{r_gen.stdout}\n{r_gen.stderr}"
    assert r_nat.json().get("ok") is True
    assert r_gen.json().get("ok") is True

    out_nat = run_native_binary(exe_nat)
    out_gen = run_native_binary(exe_gen)
    assert out_nat.returncode == 0, out_nat.stderr
    assert out_gen.returncode == 0, out_gen.stderr
    assert out_nat.stdout.strip() == "MOVER_EXE_OK 42"
    assert out_nat.stdout == out_gen.stdout


def test_t1_f11_03_diff_lower_mcpu_flag(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F11-03: `mover diff --lower --mcpu {native,generic} --json` forwards `--mcpu` cleanly."""
    src = FIXTURES_DIR / "t1_f7_lowering.mojo"
    for mcpu in ("native", "generic"):
        res = cached_mover("diff", src, "--lower", "--mcpu", mcpu, "--json")
        assert res.returncode == 0, f"diff --mcpu {mcpu} failed:\n{res.stdout}\n{res.stderr}"
        data = res.json()
        assert data.get("ok") is True
        assert data.get("codegen_diff"), data
        stats = get_lower_stats(data)
        assert isinstance(stats, dict)


# ===========================================================================
# Feature F12: GPU `!llvm.loop.unroll.*` Control (3)
# ===========================================================================


def test_t1_f12_01_lower_loop_unroll_disable_emits_metadata(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F12-01: `mover lower --loop-unroll disable --emit llvm` injects
    `!llvm.loop.unroll.disable` and reports `loop_unroll_hints_added >= 1`.
    """
    res, out_ll = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("-O", "0", "--loop-unroll", "disable", "--json"),
        suffix="_unroll_disable.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    stats = get_lower_stats(data)
    assert isinstance(stats.get("loop_unroll_hints_added"), int), stats
    assert stats["loop_unroll_hints_added"] >= 1, stats

    ir_text = out_ll.read_text(encoding="utf-8")
    assert "llvm.loop.unroll.disable" in ir_text


def test_t1_f12_02_lower_loop_unroll_count_emits_metadata(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F12-02: `mover lower --loop-unroll 2 --emit llvm` injects `!llvm.loop.unroll.count`
    with factor `2` and reports `loop_unroll_hints_added >= 1`.
    """
    res, out_ll = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo",
        emit="llvm",
        extra_args=("-O", "0", "--loop-unroll", "2", "--json"),
        suffix="_unroll_2.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    stats = get_lower_stats(data)
    assert isinstance(stats.get("loop_unroll_hints_added"), int), stats
    assert stats["loop_unroll_hints_added"] >= 1, stats

    ir_text = out_ll.read_text(encoding="utf-8")
    assert "llvm.loop.unroll.count" in ir_text
    assert re.search(r'"llvm\.loop\.unroll\.count",\s*i32\s+2\b', ir_text), ir_text


def test_t1_f12_03_diff_lower_loop_unroll_gpu_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F12-03: `mover diff --lower --loop-unroll disable --target-accelerator sm_80 --json`
    succeeds offline and reports `loop_unroll_hints_added >= 1`.
    """
    res = cached_mover(
        "diff",
        FIXTURES_DIR / "t1_f9_gpu_diff.mojo",
        "--lower",
        "--loop-unroll",
        "disable",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    stats = get_lower_stats(data)
    assert isinstance(stats.get("loop_unroll_hints_added"), int), stats
    assert stats["loop_unroll_hints_added"] >= 1, stats
    row = res.diff_row_for("gpu_vec4_and_div_kernel")
    assert row["v4_mem_insns_lower"] > 0, row


# ===========================================================================
# Feature F13: Sound Float Preconditions & Per-Instruction `nnan`/`ninf` (3)
# ===========================================================================


def test_t1_f13_01_verify_float_preconditions_comments(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F13-01: `--comments` float preconditions (`requires_isfinite`, `requires_positive`,
    `requires_nonneg`, `# @requires(eps > 0.0)`) verify cleanly.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f13_float_fast_math.mojo",
        "--comments",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    assert data["summary"]["proven"] >= 5, data
    checked = [str(fn) for fn in data.get("functions_checked", [])]
    assert any("fn_fp_preconditions_basic" in fn for fn in checked), checked
    assert any("fn_fp_natural_gt_zero_and_isfinite" in fn for fn in checked), checked


def test_t1_f13_02_lower_float_fast_math_emits_nnan_and_stats(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F13-02: `mover lower --comments --emit llvm` injects `nnan` on proven-finite FP ops
    and reports `fp_fast_math_added >= 1`.
    """
    res, out_ll = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f13_float_fast_math.mojo",
        emit="llvm",
        extra_args=("--comments", "--json"),
        suffix="_f13_fp.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    stats = get_lower_stats(data)
    assert isinstance(stats.get("fp_fast_math_added"), int), stats
    assert stats["fp_fast_math_added"] >= 1, stats

    ir_text = out_ll.read_text(encoding="utf-8")
    _, body = extract_llvm_fn(ir_text, "fn_fp_preconditions_basic")
    assert re.search(r"\bnnan\b", body), body


def test_t1_f13_03_lower_float_non_overflowing_emits_nnan_ninf(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F13-03: Non-overflowing FP ops (`fcmp`/`fneg`/`select`) on proven-finite inputs
    receive both `nnan` and `ninf`.
    """
    res, out_ll = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f13_float_fast_math.mojo",
        emit="llvm",
        extra_args=("--comments", "--json"),
        suffix="_f13_fp.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    ir_text = out_ll.read_text(encoding="utf-8")
    _, body = extract_llvm_fn(ir_text, "fn_fp_non_overflowing_ops")
    assert re.search(r"\bnnan\b", body), body
    assert re.search(r"\bninf\b", body), body


# ===========================================================================
# Feature F14: Contract Discovery Assistant (`mover suggest`) (3)
# ===========================================================================

ALLOWED_SUGGEST_CATEGORIES: frozenset[str] = frozenset(
    {"alignment", "div_rem", "loop_bounds", "aliasing", "float_math"}
)


def test_t1_f14_01_suggest_json_schema_and_categories(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F14-01: `mover suggest --json` emits the required schema and valid categories."""
    res = cached_mover(
        "suggest",
        FIXTURES_DIR / "t1_f14_suggest_unannotated.mojo",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    for top_key in (
        "source_file",
        "functions_scanned",
        "already_proven_summary",
        "suggestions",
    ):
        assert top_key in data, f"Missing top-level key {top_key!r}: {sorted(data.keys())}"
    assert isinstance(data["functions_scanned"], int) and data["functions_scanned"] >= 3, data
    suggestions = data["suggestions"]
    assert isinstance(suggestions, list) and len(suggestions) >= 1, data

    required_item_keys = (
        "category",
        "function",
        "ir_line",
        "line",
        "contract_comment",
        "contract_mojo",
        "reason",
        "expected_unlock",
        "trust_note",
    )
    for item in suggestions:
        assert isinstance(item, dict), item
        for key in required_item_keys:
            assert key in item, f"Suggestion missing key {key!r}: {item}"
        assert item["category"] in ALLOWED_SUGGEST_CATEGORIES, item
        assert isinstance(item["contract_comment"], str) and item["contract_comment"].strip(), item
        assert isinstance(item["contract_mojo"], str) and item["contract_mojo"].strip(), item


def test_t1_f14_02_suggest_styles_comments_and_mojo(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F14-02: `mover suggest --style comments` and `--style mojo` format human output."""
    src = FIXTURES_DIR / "t1_f14_suggest_unannotated.mojo"
    r_com = cached_mover("suggest", src, "--style", "comments")
    r_mojo = cached_mover("suggest", src, "--style", "mojo")
    assert r_com.returncode == 0, f"{r_com.stdout}\n{r_com.stderr}"
    assert r_mojo.returncode == 0, f"{r_mojo.stdout}\n{r_mojo.stderr}"
    assert "# @" in r_com.stdout, r_com.stdout
    assert "requires" in r_mojo.stdout, r_mojo.stdout
    assert r_com.stdout != r_mojo.stdout


def test_t1_f14_03_suggest_target_accelerator_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F14-03: `mover suggest --target-accelerator sm_80 --json` runs offline on GPU IR."""
    res = cached_mover(
        "suggest",
        FIXTURES_DIR / "t1_f9_gpu_diff.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    for top_key in (
        "source_file",
        "functions_scanned",
        "already_proven_summary",
        "suggestions",
    ):
        assert top_key in data, data
    assert data["functions_scanned"] >= 1, data
    assert isinstance(data["suggestions"], list), data


# ===========================================================================
# Feature F15: Quantized MatMul (`int4`/`int8`/`fp8`) & MoE Routing Kernels (3)
# ===========================================================================


def test_t1_f15_01_max_gpu_quant_matmul_verify_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F15-01: `benchmarks/max_kernels/max_gpu_quant_matmul.mojo` verifies offline on `sm_80`."""
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_quant_matmul.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    res = cached_mover(
        "verify",
        kfile,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    assert data["summary"]["proven"] >= 1, data


def test_t1_f15_02_max_gpu_quant_matmul_lower_ptx_sm80(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F15-02: `max_gpu_quant_matmul.mojo` lowers to clean `sm_80` PTX with zero `div.s64`."""
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_quant_matmul.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    res, out_base = cached_artifact(
        "lower",
        kfile,
        emit="asm",
        extra_args=("--comments", "--target-accelerator", "sm_80", "--json"),
        suffix="_quant_matmul.ptx",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "div.s64" not in ptx_text and "rem.s64" not in ptx_text


def test_t1_f15_03_max_gpu_moe_routing_verify_and_lower_sm80(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F15-03: `benchmarks/max_kernels/max_gpu_moe_routing.mojo` verifies with audited
    router axioms and lowers to `sm_80` PTX.
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_moe_routing.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    v_res = cached_mover(
        "verify",
        kfile,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True
    assert v_data["summary"]["failed"] == 0, v_data
    assert v_data["summary"]["unknown"] == 0, v_data
    assert v_data.get("axioms"), f"Expected audited router axiom in {kfile}: {v_data}"

    l_res, out_base = cached_artifact(
        "lower",
        kfile,
        emit="asm",
        extra_args=("--comments", "--target-accelerator", "sm_80", "--json"),
        suffix="_moe_routing.ptx",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    assert l_res.json().get("ok") is True
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text


# ===========================================================================
# Feature F16: FlashAttention / Fused Attention + `addrspace(3)` smem (3)
# ===========================================================================


def test_t1_f16_01_max_gpu_flash_attention_verify_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F16-01: `benchmarks/max_kernels/max_gpu_flash_attention.mojo` verifies offline on
    `sm_80`.
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    res = cached_mover(
        "verify",
        kfile,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    assert data["summary"]["proven"] >= 1, data


def test_t1_f16_02_max_gpu_flash_attention_lower_ptx_sm80(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F16-02: `max_gpu_flash_attention.mojo` lowers offline to `sm_80` PTX."""
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    res, out_base = cached_artifact(
        "lower",
        kfile,
        emit="asm",
        extra_args=("--comments", "--target-accelerator", "sm_80", "--json"),
        suffix="_flash_attn.ptx",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text


def test_t1_f16_03_max_gpu_flash_attention_diff_lower_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F16-03: `mover diff --lower --comments --target-accelerator sm_80 --json` succeeds on
    `max_gpu_flash_attention.mojo`.
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    res = cached_mover(
        "diff",
        kfile,
        "--comments",
        "--lower",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data.get("codegen_diff"), data
    stats = get_lower_stats(data)
    assert isinstance(stats, dict)


# ===========================================================================
# Feature F19: Divergent-Barrier Deadlock Detection (2)
# ===========================================================================


def test_t1_f19_01_uniform_barrier_and_syncwarp_verified_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F19-01: Uniform `barrier()` and `syncwarp()` inside a uniform branch and loop
    verify cleanly on `sm_80` with zero `divergent_barrier` failures.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f19_uniform_barriers.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    assert not any(ob.get("kind") == "divergent_barrier" for ob in data.get("obligations", [])), (
        data
    )


def test_t1_f19_02_flash_attention_uniform_barriers_clean(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F19-02: Upstream `max_gpu_flash_attention.mojo` barriers verify cleanly on `sm_80`
    with zero `divergent_barrier` failures.
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    assert kfile.exists(), f"Missing {kfile}"
    res = cached_mover(
        "verify",
        kfile,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert not any(ob.get("kind") == "divergent_barrier" for ob in data.get("obligations", [])), (
        data
    )


# ===========================================================================
# Feature F20: Shared-Memory Bank-Conflict Verification (3)
# ===========================================================================


def test_t1_f20_01_linear_padded_and_xor_swizzle_bank_conflict_free(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F20-01: Pure-Mojo `prove_bank_conflict_free` proves linear stride-1, padded
    stride-33, and XOR-swizzled (`tid & 7`) 16B `v4` shared-memory accesses conflict-free.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f20_bank_conflict_free.mojo",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    assert data["summary"]["proven"] >= 3, data


def test_t1_f20_02_bank_conflict_free_comments_desugaring_and_ptx(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F20-02: `# @prove_bank_conflict_free` and `# @prove_bank_conflict_free[16]`
    desugar, verify, and lower to clean `sm_80` PTX with zero `__mover_` symbols.
    """
    src = FIXTURES_DIR / "t1_f20_bank_conflict_comments.mojo"
    v_res = cached_mover(
        "verify",
        src,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True
    assert v_data["summary"]["proven"] >= 2, v_data

    l_res, out_base = cached_artifact(
        "lower",
        src,
        emit="asm",
        extra_args=("--comments", "--target-accelerator", "sm_80", "--json"),
        suffix="_f20_comments.ptx",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "__mover_prove_bank_conflict_free" not in ptx_text


def test_t1_f20_03_flash_attention_swizzle_verified(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F20-03: `max_gpu_flash_attention.mojo` verifies its XOR-swizzled shared-memory
    layout cleanly on `sm_80`.
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    assert kfile.exists(), f"Missing {kfile}"
    res = cached_mover(
        "verify",
        kfile,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["proven"] >= 2, data


# ===========================================================================
# Feature F21: Hopper/Blackwell (`sm_90a`/`sm_100`) Async-Copy & TMA Invariants (2)
# ===========================================================================


def test_t1_f21_01_hopper_sm90a_tma_align_and_pingpong_verified_and_lowered(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F21-01: Hopper `sm_90a` proves 128B TMA alignment, 16B `cp.async.cg` alignment
    across `AddressSpace.global`/`AddressSpace.shared`, and ping-pong disjoint slices.
    """
    src = FIXTURES_DIR / "t1_f21_hopper_tma_pingpong.mojo"
    v_res = cached_mover("verify", src, "--target-accelerator", "sm_90a", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True
    assert v_data["summary"]["failed"] == 0, v_data
    assert v_data["summary"]["proven"] >= 4, v_data

    l_res, out_base = cached_artifact(
        "lower",
        src,
        emit="asm",
        extra_args=("--target-accelerator", "sm_90a", "--json"),
        suffix="_f21_sm90a.ptx",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".target sm_90a" in ptx_text
    assert "__mover_" not in ptx_text


def test_t1_f21_02_blackwell_sm100_tma_align_and_pingpong_verified_and_lowered(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F21-02: Blackwell `sm_100` verifies and lowers the TMA + ping-pong kernel cleanly."""
    src = FIXTURES_DIR / "t1_f21_hopper_tma_pingpong.mojo"
    v_res = cached_mover("verify", src, "--target-accelerator", "sm_100", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    assert v_res.json().get("ok") is True

    l_res, out_base = cached_artifact(
        "lower",
        src,
        emit="asm",
        extra_args=("--target-accelerator", "sm_100", "--json"),
        suffix="_f21_sm100.ptx",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".target sm_100" in ptx_text
    assert "__mover_" not in ptx_text


# ===========================================================================
# Feature F22: End-to-End Host->GPU Launch Contract Checking (2)
# ===========================================================================


def test_t1_f22_01_host_gpu_launch_zero_axiom_verified_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F22-01: Host `DeviceContext` launching a GPU kernel verifies with 0 axioms,
    0 entrypoint preconditions, 0 warnings, and proven `call_requires` obligations.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f22_host_gpu_zero_axiom.mojo",
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["axioms"] == [], data
    assert data["entrypoint_preconditions"] == [], data
    assert data["warnings"] == [], data
    assert any(
        ob.get("kind") == "call_requires" and ob.get("status") == "PROVEN"
        for ob in data.get("obligations", [])
    ), data


def test_t1_f22_02_host_gpu_launch_lower_ptx_clean(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F22-02: Zero-axiom Host->GPU kernel lowers to clean `sm_80` PTX under
    `--forbid-axioms --deny-warnings`.
    """
    res, out_base = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f22_host_gpu_zero_axiom.mojo",
        emit="asm",
        extra_args=(
            "--target-accelerator",
            "sm_80",
            "--forbid-axioms",
            "--deny-warnings",
            "--json",
        ),
        suffix="_f22_zero_axiom.ptx",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "__mover_" not in ptx_text


# ===========================================================================
# Feature F23: Verified Runtime Fast-Path Multi-Versioning (3)
# ===========================================================================


def test_t1_f23_01_multiversion_cpu_zero_axiom_verified(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F23-01: Single-source CPU multi-versioned kernel verifies with 0 axioms,
    0 entrypoint preconditions, and 0 warnings.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f23_multiversion_cpu.mojo",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["axioms"] == [], data
    assert data["entrypoint_preconditions"] == [], data
    assert data["warnings"] == [], data
    assert data["summary"]["proven"] >= 3, data


def test_t1_f23_02_multiversion_gpu_zero_axiom_verified_and_ptx(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F23-02: Single-source GPU multi-versioned kernel verifies on `sm_80` with 0 axioms
    and lowers to valid PTX.
    """
    src = FIXTURES_DIR / "t1_f23_multiversion_gpu.mojo"
    v_res = cached_mover(
        "verify",
        src,
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True
    assert v_data["axioms"] == [], v_data
    assert v_data["entrypoint_preconditions"] == [], v_data

    l_res, out_base = cached_artifact(
        "lower",
        src,
        emit="asm",
        extra_args=("--target-accelerator", "sm_80", "--forbid-axioms", "--json"),
        suffix="_f23_gpu.ptx",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    assert ".entry" in find_ptx_artifact(out_base).read_text(encoding="utf-8")


def test_t1_f23_03_multiversion_cpu_exe_parity_fast_unaligned_and_odd(
    cached_artifact: CachedArtifactFn,
    tmp_path: Path,
) -> None:
    """T1-F23-03: Multi-versioned CPU `--emit exe` matches stock `mojo build` across
    aligned fast path, unaligned pointer fallback, and odd `cols` fallback.
    """
    src = FIXTURES_DIR / "t1_f23_multiversion_cpu.mojo"
    r_low, exe_low = cached_artifact(
        "lower",
        src,
        emit="exe",
        extra_args=("--forbid-axioms", "--json"),
        suffix="_f23_mv_exe",
    )
    assert r_low.returncode == 0, f"{r_low.stdout}\n{r_low.stderr}"
    assert r_low.json().get("ok") is True

    stock_exe = tmp_path / "f23_stock_exe"
    build = run_mojo_build("-O3", "-I", str(REPO_ROOT / "mojo"), src, "-o", stock_exe)
    assert build.returncode == 0, build.stderr

    out_low = run_native_binary(exe_low)
    out_stk = run_native_binary(stock_exe)
    assert out_low.returncode == 0, out_low.stderr
    assert out_stk.returncode == 0, out_stk.stderr
    assert out_low.stdout.strip() == "MV_OK 272 304 165"
    assert out_low.stdout == out_stk.stdout


# ===========================================================================
# Feature F24: Verified Mojo-Level Intrinsics (3)
# ===========================================================================


def test_t1_f24_01_verified_inbounds_and_unreachable_cpu(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F24-01: `verified_inbounds_load`/`store` (`Span` & `(Pointer, len, idx)`) and
    dead `verified_unreachable()` verify with 0 axioms and 0 warnings.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f24_verified_intrinsics.mojo",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    assert data["summary"]["proven"] >= 5, data
    unreach_obs = res.obligations_for("fn_ptr_len_inbounds_and_unreachable")
    assert any(ob.get("status") == "PROVEN" for ob in unreach_obs), unreach_obs


def test_t1_f24_02_verified_inbounds_gpu_shared_and_divergent_unreachable(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F24-02: GPU `AddressSpace.shared` `verified_inbounds_*` and divergent
    `verified_unreachable()` verify cleanly on `sm_80` without `DIVERGENT_ASSUME`.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f24_gpu_shared_inbounds.mojo",
        "--target-accelerator",
        "sm_80",
        "--deny-warnings",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["proven"] >= 5, data
    assert not has_warning(data, "DIVERGENT_ASSUME"), data


def test_t1_f24_03_verified_intrinsics_assume_zero_checks_and_exe_parity(
    cached_artifact: CachedArtifactFn,
    tmp_path: Path,
) -> None:
    """T1-F24-03: `verified_inbounds_*` + `verified_unreachable()` lower to native exe
    with exact parity and emit zero bounds-check traps in `MOVER_MODE=assume` `-O3` asm.
    """
    src = FIXTURES_DIR / "t1_f24_verified_intrinsics.mojo"
    r_low, exe_low = cached_artifact(
        "lower",
        src,
        emit="exe",
        extra_args=("--forbid-axioms", "--json"),
        suffix="_f24_exe",
    )
    assert r_low.returncode == 0, f"{r_low.stdout}\n{r_low.stderr}"
    out_low = run_native_binary(exe_low)
    assert out_low.returncode == 0, out_low.stderr
    assert out_low.stdout.strip() == "F24_OK 48 6 4 6"

    assume_asm = tmp_path / "f24_assume.s"
    b_asm = run_mojo_build(
        "-O3",
        "-I",
        str(REPO_ROOT / "mojo"),
        "-D",
        "MOVER_MODE=assume",
        "--emit",
        "asm",
        src,
        "-o",
        assume_asm,
    )
    assert b_asm.returncode == 0, b_asm.stderr
    asm_text = assume_asm.read_text(encoding="utf-8")
    for fn_name in ("fn_span_inbounds_copy", "fn_ptr_len_inbounds_and_unreachable"):
        body = extract_asm_fn(asm_text, fn_name)
        assert not re.search(r"\b(?:abort|panic|ud2)\b", body, re.IGNORECASE), body

    off_exe = tmp_path / "f24_off_exe"
    b_off = run_mojo_build(
        "-O3", "-I", str(REPO_ROOT / "mojo"), "-D", "MOVER_MODE=off", src, "-o", off_exe
    )
    assert b_off.returncode == 0, b_off.stderr
    out_off = run_native_binary(off_exe)
    assert out_off.returncode == 0, out_off.stderr
    assert out_low.stdout == out_off.stdout


# ===========================================================================
# Feature F25: Interprocedural Pointer & Float Summaries (3)
# ===========================================================================


def test_t1_f25_01_interproc_pointer_and_float_summaries_mojo(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F25-01: Pure-Mojo `ensures_aligned`, `ensures_disjoint`, `ensures_positive`,
    `ensures_nonneg`, and `ensures_isfinite` propagate across `@no_inline` helpers.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f25_interproc_mojo.mojo",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    caller_obs = res.obligations_for("fn_caller_uses_summaries")
    assert len(caller_obs) >= 5, caller_obs
    assert all(ob.get("status") == "PROVEN" for ob in caller_obs), caller_obs


def test_t1_f25_02_interproc_float_summary_unlocks_caller_nnan(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F25-02: Interprocedural float summaries unlock `nnan` fast-math lowering in
    the `@no_inline` caller (`fp_fast_math_added >= 1`).
    """
    res, out_ll = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f25_interproc_mojo.mojo",
        emit="llvm",
        extra_args=("-O", "0", "--json"),
        suffix="_f25_interproc.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    stats = get_lower_stats(data)
    assert stats.get("fp_fast_math_added", 0) >= 1, stats
    _, caller_ir = extract_llvm_fn(out_ll.read_text(encoding="utf-8"), "fn_caller_uses_summaries")
    assert "nnan" in caller_ir, caller_ir


def test_t1_f25_03_interproc_summaries_comments_signature_and_body(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F25-03: `--comments` signature-level `result` and body-level `ensures_*`
    directives verify across `@no_inline` boundaries.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f25_interproc_comments.mojo",
        "--comments",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    caller_obs = res.obligations_for("fn_comments_caller")
    assert len(caller_obs) >= 3, caller_obs
    assert all(ob.get("status") == "PROVEN" for ob in caller_obs), caller_obs


# ===========================================================================
# Feature F26: Function-Level Incremental Z3 Cache (3)
# ===========================================================================


def test_t1_f26_01_z3_cache_cold_miss_then_warm_hit(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F26-01: First `mover verify --cache-dir` populates `z3_cache/v1/` with misses;
    second identical run hits the cache with identical verification results.
    """
    src = FIXTURES_DIR / "t1_f8_emit_targets.mojo"
    cdir = tmp_path / "z3cache"

    r1 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert r1.returncode == 0, f"{r1.stdout}\n{r1.stderr}"
    d1 = r1.json()
    assert d1.get("ok") is True
    assert d1["cache"]["enabled"] is True, d1
    assert d1["cache"]["misses"] >= 1, d1
    assert d1["cache"]["hits"] == 0, d1
    cache_files = list((cdir / "z3_cache" / "v1").rglob("*.json"))
    assert len(cache_files) >= 1, f"Expected cache files under {cdir / 'z3_cache' / 'v1'}"

    r2 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert r2.returncode == 0, f"{r2.stdout}\n{r2.stderr}"
    d2 = r2.json()
    assert d2.get("ok") is True
    assert d2["cache"]["enabled"] is True, d2
    assert d2["cache"]["hits"] >= 1, d2
    assert d2["cache"]["misses"] == 0, d2
    assert d2["summary"] == d1["summary"]
    assert d2["obligations"] == d1["obligations"]


def test_t1_f26_02_z3_cache_line_shift_hit_with_exact_remapping(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F26-02: Prepending 5 comment lines still hits the Z3 cache (`hits >= 1`,
    `misses == 0`) while remapping every obligation's `loc["line"]` by `+5`.
    """
    cdir = tmp_path / "z3cache_shift"
    shifted = tmp_path / "shifted_f26.mojo"
    orig_text = (FIXTURES_DIR / "t1_f8_emit_targets.mojo").read_text(encoding="utf-8")
    shifted.write_text(orig_text, encoding="utf-8")

    r1 = run_mover("verify", shifted, "--cache-dir", cdir, "--json")
    assert r1.returncode == 0, f"{r1.stdout}\n{r1.stderr}"
    d1 = r1.json()
    lines_before = [ob["loc"]["line"] for ob in d1["obligations"]]
    assert lines_before, d1

    pad = "".join(f"# line pad {i}\n" for i in range(1, 6))
    shifted.write_text(pad + orig_text, encoding="utf-8")

    r2 = run_mover("verify", shifted, "--cache-dir", cdir, "--json")
    assert r2.returncode == 0, f"{r2.stdout}\n{r2.stderr}"
    d2 = r2.json()
    assert d2["cache"]["hits"] >= 1, d2
    assert d2["cache"]["misses"] == 0, d2
    lines_after = [ob["loc"]["line"] for ob in d2["obligations"]]
    assert lines_after == [ln + 5 for ln in lines_before], (lines_before, lines_after)


def test_t1_f26_03_z3_cache_flags_supported_across_build_diff_lower(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F26-03: `--cache-dir` is accepted across `build`, `diff`, and `lower` and emits
    the additive `"cache"` stats object in `--json`.
    """
    src = FIXTURES_DIR / "t1_f8_emit_targets.mojo"
    cdir = tmp_path / "shared_z3cache"

    r_build = run_mover(
        "build", src, "--emit", "llvm", "-o", tmp_path / "b.ll", "--cache-dir", cdir, "--json"
    )
    r_diff = run_mover("diff", src, "--cache-dir", cdir, "--json")
    r_lower = run_mover(
        "lower", src, "--emit", "llvm", "-o", tmp_path / "l.ll", "--cache-dir", cdir, "--json"
    )
    for name, res in (("build", r_build), ("diff", r_diff), ("lower", r_lower)):
        assert res.returncode == 0, f"{name} failed:\n{res.stdout}\n{res.stderr}"
        data = res.json()
        assert data.get("ok") is True, data
        cache = data.get("cache")
        assert isinstance(cache, dict), f"{name} missing cache field: {data}"
        assert cache.get("enabled") is True, cache
        assert isinstance(cache.get("hits"), int) and isinstance(cache.get("misses"), int), cache


# ===========================================================================
# Feature F27: Actionable Candidate Preconditions in `--json` (2)
# ===========================================================================


def test_t1_f27_01_candidate_preconditions_schema_and_empty_on_proven(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F27-01: Every obligation carries `"candidate_preconditions"` and all `PROVEN`
    obligations have an empty list `[]`.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f27_candidate_preconditions.mojo",
        "--json",
    )
    assert res.returncode == 1, f"Expected rc=1 on mixed fixture:\n{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("obligations"), data
    for ob in data["obligations"]:
        cands = assert_candidate_preconditions_schema(ob)
        if ob.get("status") == "PROVEN":
            assert cands == [], f"PROVEN obligation must have empty candidates: {ob}"
    proven_obs = res.obligations_for("fn_proven_control")
    assert proven_obs and all(ob["status"] == "PROVEN" for ob in proven_obs), proven_obs


def test_t1_f27_02_candidate_preconditions_populated_across_scalar_ptr_float(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F27-02: Scalar, pointer (alignment/nonnull/disjointness), and float failures
    each emit valid non-empty `candidate_preconditions`.
    """
    res = cached_mover(
        "verify",
        FIXTURES_DIR / "t1_f27_candidate_preconditions.mojo",
        "--json",
    )
    assert res.returncode == 1, f"{res.stdout}\n{res.stderr}"
    for fn_name in (
        "fn_fail_scalar_nonneg",
        "fn_fail_ptr_align_nonnull_disjoint",
        "fn_fail_float_contracts",
    ):
        obs = [ob for ob in res.obligations_for(fn_name) if ob.get("status") == "FAILED"]
        assert obs, f"Expected FAILED obligations for {fn_name}"
        for ob in obs:
            assert_candidate_preconditions_schema(ob, require_nonempty=True)

    ptr_cats = {
        c["category"]
        for ob in res.obligations_for("fn_fail_ptr_align_nonnull_disjoint")
        for c in ob.get("candidate_preconditions", [])
    }
    assert {"alignment", "nonnull", "disjointness"} <= ptr_cats, ptr_cats


# ===========================================================================
# Feature F28: Repo-Wide `mover audit` (3)
# ===========================================================================


def test_t1_f28_01_audit_mixed_mojo_and_comments_json_schema_and_cache(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F28-01: `mover audit <repo> --json` auto-handles mixed pure-Mojo and `# @...`
    files, emits the complete audit JSON schema, and warms the Z3 cache across runs.
    """
    repo = tmp_path / "audit_repo"
    repo.mkdir()
    cdir = tmp_path / "audit_cache"

    (repo / "clean_mojo.mojo").write_text(
        "from mover import prove, requires\n\n"
        "@no_inline\n"
        "def m_add_pos(x: Int) -> Int:\n"
        "    requires(x >= 0 and x <= 100)\n"
        "    prove(x + 1 > 0)\n"
        "    return x + 1\n\n"
        "def main():\n"
        "    _ = m_add_pos(5)\n",
        encoding="utf-8",
    )
    (repo / "clean_comments.mojo").write_text(
        "@no_inline\n"
        "def c_add_pos(x: Int) -> Int:\n"
        "    # @requires(x >= 0 and x <= 100)\n"
        "    # @prove(x + 1 > 0)\n"
        "    return x + 1\n\n"
        "def main():\n"
        "    _ = c_add_pos(5)\n",
        encoding="utf-8",
    )

    r1 = run_mover("audit", repo, "--cache-dir", cdir, "--json")
    assert r1.returncode == 0, f"{r1.stdout}\n{r1.stderr}"
    d1 = r1.json()
    assert_audit_json_schema(d1)
    assert d1["ok"] is True
    assert d1["files_scanned"] == 2
    assert d1["files_passed"] == 2
    assert d1["files_failed"] == 0
    assert d1["files_errored"] == 0
    assert d1["axioms_total"] == 0

    r2 = run_mover("audit", repo, "--cache-dir", cdir, "--json")
    assert r2.returncode == 0, f"{r2.stdout}\n{r2.stderr}"
    d2 = r2.json()
    assert d2["cache"]["hits"] >= 1, d2
    assert d2["cache"]["misses"] == 0, d2


def test_t1_f28_02_audit_top_no_suggest_and_human_output(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F28-02: `mover audit` respects `--top 1`, `--no-suggest`, and renders a
    readable human-format summary without `--json`.
    """
    repo = tmp_path / "audit_suggest_repo"
    repo.mkdir()
    cdir = tmp_path / "audit_suggest_cache"
    (repo / "unannotated.mojo").write_text(
        (FIXTURES_DIR / "t1_f14_suggest_unannotated.mojo").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    r_top = run_mover("audit", repo, "--top", "1", "--cache-dir", cdir, "--json")
    assert r_top.returncode == 0, f"{r_top.stdout}\n{r_top.stderr}"
    d_top = r_top.json()
    assert_audit_json_schema(d_top)
    assert len(d_top["top_suggestions"]) <= 1, d_top

    r_nosug = run_mover("audit", repo, "--no-suggest", "--cache-dir", cdir, "--json")
    assert r_nosug.returncode == 0, f"{r_nosug.stdout}\n{r_nosug.stderr}"
    assert r_nosug.json()["top_suggestions"] == []

    r_human = run_mover("audit", repo, "--cache-dir", cdir)
    assert r_human.returncode == 0, f"{r_human.stdout}\n{r_human.stderr}"
    assert len(r_human.stdout.strip()) > 0


def test_t1_f28_03_audit_read_only_and_skip_dirs(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F28-03: `mover audit` is strictly read-only on target repo and skips `.git`,
    `.mover-cache`, `tmp`, and `*.desugared.mojo`.
    """
    repo = tmp_path / "readonly_audit_repo"
    repo.mkdir()
    (repo / "valid.mojo").write_text(
        "@no_inline\n"
        "def ok_fn(x: Int) -> Int:\n"
        "    # @requires(x >= 0 and x <= 10)\n"
        "    # @prove(x >= 0)\n"
        "    return x\n\n"
        "def main():\n"
        "    _ = ok_fn(1)\n",
        encoding="utf-8",
    )
    for skip_dir in (".git", ".mover-cache", "tmp"):
        d = repo / skip_dir
        d.mkdir()
        (d / "broken_skip.mojo").write_text("def broken(:\n", encoding="utf-8")
    (repo / "ignored.desugared.mojo").write_text("def broken(:\n", encoding="utf-8")

    def _snapshot(root: Path) -> dict[str, str]:
        return {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before = _snapshot(repo)
    res = run_mover("audit", repo, "--no-cache", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert_audit_json_schema(data)
    assert data["files_scanned"] == 1, data
    assert data["files_passed"] == 1, data
    assert data["files_errored"] == 0, data
    after = _snapshot(repo)
    assert after == before, "mover audit modified files inside target repository!"
