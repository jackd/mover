"""Tier 2 Opaque-Box Boundary & Negative E2E Tests for Phase 8 (`8.1`..`8.3`, 18 tests).

STRICT OPAQUE-BOX INVARIANT:
Zero imports from `mover` or `src/mover/*`. Every test interacts exclusively via
subprocess CLI invocations, exit codes, `--json` payloads, and emitted files.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from e2e.conftest import (
    PHASE6_7_FIXTURES_DIR,
    PHASE8_FIXTURES_DIR,
    CachedMoverFn,
    RunMoverFn,
    assert_audit_ptx_json_schema,
    assert_exit2_json_error,
    assert_tune_empirical_json_schema,
)


def _snapshot_tree_sha256(root: Path) -> dict[str, str]:
    """Return a relative-path -> SHA-256 digest map of all files under `root`."""
    snap: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            snap[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


# ===========================================================================
# Feature 8.1: Host-Side Multi-Versioning Boundaries & Fail-Closed Traps (6)
# ===========================================================================


def test_t2_p8_1_01_host_dispatch_missing_launch_site_fails_closed(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.1-01: GPU kernel with NO `enqueue_function` launch site + `--dispatch host`
    fails closed (non-zero exit, `ok is False`, non-empty failure reason/error, `-o` NOT created).
    """
    src = PHASE8_FIXTURES_DIR / "p8_gpu_no_launch_site.mojo"
    out_mojo = tmp_path / "should_not_exist.mojo"
    res = run_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "-o",
        out_mojo,
        "--json",
    )
    assert res.returncode != 0, f"Expected fail-closed exit, got 0:\n{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is False, data
    reason = data.get("failure_reason") or (
        data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else ""
    )
    assert isinstance(reason, str) and reason.strip(), data
    assert not out_mojo.exists(), f"-o file must NOT be created on failure: {out_mojo}"


def test_t2_p8_1_02_host_dispatch_cpu_only_fails_closed(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.1-02: CPU-only kernel + `--dispatch host -o <out>` fails closed and does
    NOT create `-o`.
    """
    src = PHASE8_FIXTURES_DIR / "p8_cpu_only.mojo"
    out_mojo = tmp_path / "cpu_host_should_not_exist.mojo"
    res = run_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "-o",
        out_mojo,
        "--json",
    )
    assert res.returncode != 0, f"Expected fail-closed exit, got 0:\n{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is False, data
    assert not out_mojo.exists(), f"-o file must NOT be created on CPU-only failure: {out_mojo}"


def test_t2_p8_1_03_invalid_dispatch_choice_exit2_no_traceback(
    run_mover: RunMoverFn,
) -> None:
    """T2-P8.1-03: Invalid `--dispatch bogus` fails with exit `2` (argparse error,
    no Python `Traceback`).
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    res = run_mover("multiversion", src, "--dispatch", "bogus", "--dry-run")
    assert res.returncode == 2, f"Expected exit 2, got {res.returncode}:\n{res.stderr}"
    assert "Traceback" not in res.stderr, res.stderr


def test_t2_p8_1_04_host_dispatch_nonexistent_file_exit2_json_error(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.1-04: `--dispatch host` on nonexistent `.mojo` file returns exit `2`
    with structured JSON error envelope.
    """
    missing = tmp_path / "does_not_exist.mojo"
    res = run_mover("multiversion", missing, "--dispatch", "host", "--dry-run", "--json")
    assert_exit2_json_error(res, expected_types="FileNotFoundError")


def test_t2_p8_1_05_host_dispatch_read_only_input_sha256(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.1-05: `--dispatch host` leaves the input source file untouched
    (identical SHA-256 before and after).
    """
    copied = tmp_path / "input_kernel.mojo"
    shutil.copy2(PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo", copied)
    before = hashlib.sha256(copied.read_bytes()).hexdigest()

    out_mojo = tmp_path / "out_kernel.mojo"
    res = run_mover(
        "multiversion",
        copied,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "-o",
        out_mojo,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    after = hashlib.sha256(copied.read_bytes()).hexdigest()
    assert after == before, "Input source file was mutated by mover multiversion --dispatch host"


def test_t2_p8_1_06_host_dispatch_dry_run_creates_zero_files(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.1-06: `--dispatch host --dry-run` creates zero files in a clean
    working directory.
    """
    work_dir = tmp_path / "clean_cwd"
    work_dir.mkdir()
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    res = run_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "--dry-run",
        "--cache-dir",
        tmp_path / "cache",
        "--json",
        cwd=work_dir,
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert list(work_dir.iterdir()) == [], (
        f"Unexpected files created in cwd: {list(work_dir.iterdir())}"
    )


# ===========================================================================
# Feature 8.2: Empirical `mover tune` Boundaries & Fail-Closed Traps (6)
# ===========================================================================


def test_t2_p8_2_01_tune_bench_alone_without_harness_fails_closed_exit2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.2-01: `--bench` alone (no `--bench-cmd`, no `--bench-results`, no
    local CUDA harness) fails closed with exit `2` and `ValueError` JSON envelope.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench",
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert_exit2_json_error(res, expected_types="ValueError")


def test_t2_p8_2_02_tune_bench_results_invalid_latency_fails_closed_exit2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.2-02: `--bench-results` with non-positive (`0.0` / `-2.0`) or `NaN`
    `latency_us` fails closed with exit `2` and `ValueError` JSON envelope.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    bad_json = PHASE8_FIXTURES_DIR / "bench_results_invalid_latency.json"
    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench-results",
        bad_json,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert_exit2_json_error(res, expected_types="ValueError")

    nan_json = tmp_path / "nan_latency.json"
    nan_json.write_text('{"native_assume": {"latency_us": "NaN"}}', encoding="utf-8")
    res_nan = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench-results",
        nan_json,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert_exit2_json_error(res_nan, expected_types="ValueError")


def test_t2_p8_2_03_tune_bench_results_missing_or_malformed_json_exit2(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.2-03: `--bench-results` pointing to a nonexistent or malformed JSON
    file fails closed with exit `2` and a JSON error envelope.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    missing_json = tmp_path / "missing_bench.json"
    res_missing = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench-results",
        missing_json,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert_exit2_json_error(res_missing, expected_types=("FileNotFoundError", "ValueError"))

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not valid json", encoding="utf-8")
    res_bad = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench-results",
        malformed,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert_exit2_json_error(res_bad, expected_types=("ValueError", "JSONDecodeError"))


def test_t2_p8_2_04_tune_partial_parity_failure_disqualifies_and_tol_overrides(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.2-04: Partial parity failure (`max_abs_diff = 0.05`) disqualifies
    the fastest variant under default `--max-abs-diff-tol 0.0`, selecting the
    slower passing variant; passing `--max-abs-diff-tol 0.1` lets it win.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    mock_fail = PHASE8_FIXTURES_DIR / "mock_bench_parity_fail.py"
    cmd = f"{sys.executable} {mock_fail} --mode partial"
    cdir = tmp_path / "cache"

    res_strict = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto,lower_unroll_2",
        "--bench-cmd",
        cmd,
        "--cache-dir",
        cdir,
        "--json",
    )
    assert res_strict.returncode == 0, f"{res_strict.stdout}\n{res_strict.stderr}"
    d_strict = res_strict.json()
    v_strict = assert_tune_empirical_json_schema(d_strict)
    by_name_strict = {str(v["name"]): v for v in v_strict}
    assert by_name_strict["lower_unroll_2"]["bench_ok"] is False, by_name_strict
    assert d_strict.get("recommended") == "lower_auto", d_strict

    res_relaxed = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto,lower_unroll_2",
        "--bench-cmd",
        cmd,
        "--max-abs-diff-tol",
        "0.1",
        "--cache-dir",
        cdir,
        "--json",
    )
    assert res_relaxed.returncode == 0, f"{res_relaxed.stdout}\n{res_relaxed.stderr}"
    d_relaxed = res_relaxed.json()
    v_relaxed = assert_tune_empirical_json_schema(d_relaxed)
    by_name_relaxed = {str(v["name"]): v for v in v_relaxed}
    assert by_name_relaxed["lower_unroll_2"]["bench_ok"] is True, by_name_relaxed
    assert d_relaxed.get("recommended") == "lower_unroll_2", d_relaxed


def test_t2_p8_2_05_tune_all_variants_fail_parity_exit1_no_recommended(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.2-05: When all variants fail parity (`--mode all`), exit is `1`,
    `ok is False`, `recommended is None`, and every variant has `bench_ok is False`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    mock_fail = PHASE8_FIXTURES_DIR / "mock_bench_parity_fail.py"
    cmd = f"{sys.executable} {mock_fail} --mode all"
    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench-cmd",
        cmd,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert res.returncode == 1, (
        f"Expected exit 1, got {res.returncode}:\n{res.stdout}\n{res.stderr}"
    )
    data = res.json()
    assert data.get("ok") is False, data
    assert data.get("recommended") is None, data
    variants = data.get("variants")
    assert isinstance(variants, list) and len(variants) == 2, data
    assert all(v.get("bench_ok") is False for v in variants), variants


def test_t2_p8_2_06_tune_unverified_kernel_skips_emit_and_bench_cmd(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.2-06: An unverified kernel (`p8_tune_unverified_gpu.mojo`) fails Z3
    with exit `1`, `ok is False`, `variants == []`, creates NO `manifest.json`,
    and NEVER executes `--bench-cmd` (proven via `MOVER_MOCK_SENTINEL`).
    """
    src = PHASE8_FIXTURES_DIR / "p8_tune_unverified_gpu.mojo"
    out_dir = tmp_path / "never_emitted"
    sentinel = tmp_path / "bench_ran.sentinel"
    mock_ok = PHASE8_FIXTURES_DIR / "mock_bench_ok.py"
    cmd = f"{sys.executable} {mock_ok}"

    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--emit-variants-dir",
        out_dir,
        "--bench-cmd",
        cmd,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
        env_overrides={"MOVER_MOCK_SENTINEL": str(sentinel)},
    )
    assert res.returncode == 1, (
        f"Expected exit 1, got {res.returncode}:\n{res.stdout}\n{res.stderr}"
    )
    data = res.json()
    assert data.get("ok") is False, data
    assert data.get("variants") == [], data
    assert not (out_dir / "manifest.json").exists(), "manifest.json must NOT be written on Z3 fail"
    assert not sentinel.exists(), "--bench-cmd MUST NOT execute when Z3 verification fails!"


# ===========================================================================
# Feature 8.3: `mover audit` PTX & Imports Boundaries & Read-Only Traps (6)
# ===========================================================================


def test_t2_p8_3_01_audit_ptx_without_target_accelerator_fails_closed_exit2(
    run_mover: RunMoverFn,
) -> None:
    """T2-P8.3-01: `mover audit --ptx` WITHOUT `--target-accelerator` fails
    closed with exit `2` and `ValueError` JSON error envelope.
    """
    src = PHASE8_FIXTURES_DIR / "p8_gpu_host_dispatch.mojo"
    res = run_mover("audit", src, "--ptx", "--json")
    assert_exit2_json_error(res, expected_types="ValueError")


def test_t2_p8_3_02_audit_invalid_format_choice_exit2_no_traceback(
    run_mover: RunMoverFn,
) -> None:
    """T2-P8.3-02: Invalid `--format bogus` fails with exit `2` (no Python `Traceback`)."""
    src = PHASE8_FIXTURES_DIR / "p8_cpu_only.mojo"
    res = run_mover("audit", src, "--format", "bogus")
    assert res.returncode == 2, f"Expected exit 2, got {res.returncode}:\n{res.stderr}"
    assert "Traceback" not in res.stderr, res.stderr


def test_t2_p8_3_03_audit_filter_module_nonexistent_pattern_zero_matches(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-P8.3-03: `--filter-module __nonexistent_module_xyz__` yields 0 matching
    functions/opportunities cleanly without crashing.
    """
    importer = PHASE8_FIXTURES_DIR / "p8_audit_importer.mojo"
    res = cached_mover(
        "audit",
        importer,
        "--include-imports",
        "--filter-module",
        "__nonexistent_module_xyz__",
        "-I",
        PHASE8_FIXTURES_DIR,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("functions_checked") == 0, data


def test_t2_p8_3_04_audit_ptx_on_cpu_only_fixture_graceful_empty(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-P8.3-04: `--ptx` on a CPU-only fixture handles zero GPU sidecars
    gracefully (`ptx_opportunities == []`, valid JSON schema).
    """
    src = PHASE8_FIXTURES_DIR / "p8_cpu_only.mojo"
    res = cached_mover(
        "audit",
        src,
        "--ptx",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    _, opps = assert_audit_ptx_json_schema(data)
    assert opps == [], f"Expected empty ptx_opportunities for CPU-only fixture: {opps}"


def test_t2_p8_3_05_audit_ptx_read_only_repo_tree_sha256_unchanged(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-P8.3-05: Read-only repo guarantee: `mover audit <copied_dir> --ptx
    --target-accelerator sm_80 --include-imports --json` creates ZERO new files
    and mutates ZERO bytes inside `<copied_dir>`.
    """
    repo_copy = tmp_path / "audited_repo"
    repo_copy.mkdir()
    for fname in (
        "p8_gpu_host_dispatch.mojo",
        "p8_audit_imported_helper.mojo",
        "p8_audit_importer.mojo",
    ):
        shutil.copy2(PHASE8_FIXTURES_DIR / fname, repo_copy / fname)

    before = _snapshot_tree_sha256(repo_copy)
    res = run_mover(
        "audit",
        repo_copy,
        "--ptx",
        "--target-accelerator",
        "sm_80",
        "--include-imports",
        "-I",
        repo_copy,
        "--cache-dir",
        tmp_path / "external_cache",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert_audit_ptx_json_schema(res.json())
    after = _snapshot_tree_sha256(repo_copy)
    assert after == before, f"Audited directory was mutated! before={before} after={after}"


def test_t2_p8_3_06_audit_repeatable_filter_module_unions_patterns(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-P8.3-06: Repeatable `--filter-module pat1 --filter-module pat2` unions
    both filter patterns properly.
    """
    importer = PHASE8_FIXTURES_DIR / "p8_audit_importer.mojo"
    res = cached_mover(
        "audit",
        importer,
        "--include-imports",
        "--filter-module",
        "p8_helper_div_scale",
        "--filter-module",
        "p8_local_entry",
        "-I",
        PHASE8_FIXTURES_DIR,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data["functions_checked"] >= 2, data
    serialized = json.dumps(data)
    assert "p8_helper_div_scale" in serialized, data
    assert "p8_local_entry" in serialized, data
