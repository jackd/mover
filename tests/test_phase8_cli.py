"""Unit and subprocess CLI tests for Phase 8 CLI integration (Feature F12).

Covers:
- 8.1: `mover multiversion --dispatch {device,host}`
- 8.2: `mover tune --bench/--bench-cmd/--bench-results/--emit-variants-dir/--max-abs-diff-tol`
- 8.3: `mover audit --ptx / --include-imports / --filter-module / --format / --output-md`
- Strict RFC 8259 JSON (`allow_nan=False`) and fail-closed exit-2 JSON error envelopes (`OSError`).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import mover.cli as cli_mod
from mover.audit import AuditFileResult, AuditReport
from mover.cli import _build_parser, _json_dumps
from mover.cli import main as cli_main
from mover.multiversion import FunctionMultiVersionInfo, MultiVersionReport
from mover.prover import VerificationReport
from mover.ptx_scanner import PTXKernelOpportunity, PTXMetrics
from mover.tune import TuneReport, TuneVariantMetrics

REPO_ROOT = Path(__file__).resolve().parent.parent
F36_FIXTURE = (
    REPO_ROOT / "tests" / "e2e" / "fixtures" / "phase6_7" / "t1_f36_dynamic_unannotated.mojo"
)
F37_FIXTURE = REPO_ROOT / "tests" / "e2e" / "fixtures" / "phase6_7" / "t1_f37_gpu_tune_kernel.mojo"

EXPECTED_AUDIT_TOP_KEYS = {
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


def _run_cli_subprocess(args: list[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mover.cli", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _assert_exit2_json_error(
    stdout: str,
    returncode: int,
    *,
    expected_types: tuple[str, ...] = ("ValueError",),
) -> dict[str, Any]:
    assert returncode == 2, f"Expected exit 2, got {returncode}. stdout={stdout!r}"
    data = json.loads(stdout)
    assert data["ok"] is False
    assert data["passed"] is False
    assert isinstance(data["error"], dict)
    assert data["error"]["type"] in expected_types
    assert isinstance(data["error"]["message"], str) and data["error"]["message"]
    return data


# ---------------------------------------------------------------------------
# 1. Argparse defaults & validation
# ---------------------------------------------------------------------------


def test_parser_multiversion_dispatch_defaults_and_validation() -> None:
    parser = _build_parser()

    ns_default = parser.parse_args(["multiversion", "kernel.mojo"])
    assert ns_default.dispatch == "device"

    ns_host = parser.parse_args(["multiversion", "kernel.mojo", "--dispatch", "host"])
    assert ns_host.dispatch == "host"

    ns_device = parser.parse_args(["multiversion", "kernel.mojo", "--dispatch=device"])
    assert ns_device.dispatch == "device"

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["multiversion", "kernel.mojo", "--dispatch", "bogus"])
    assert exc_info.value.code == 2


def test_parser_tune_phase8_defaults_and_flags(tmp_path: Path) -> None:
    parser = _build_parser()

    ns_default = parser.parse_args(["tune", "kernel.mojo", "--target-accelerator", "sm_80"])
    assert ns_default.bench is False
    assert ns_default.bench_cmd is None
    assert ns_default.bench_results is None
    assert ns_default.emit_variants_dir is None
    assert ns_default.max_abs_diff_tol == 0.0

    results_json = tmp_path / "timings.json"
    out_dir = tmp_path / "variants"
    ns_all = parser.parse_args(
        [
            "tune",
            "kernel.mojo",
            "--target-accelerator",
            "sm_80",
            "--bench",
            "--bench-cmd",
            "python bench.py {manifest}",
            "--bench-results",
            str(results_json),
            "--emit-variants-dir",
            str(out_dir),
            "--max-abs-diff-tol",
            "1e-4",
        ]
    )
    assert ns_all.bench is True
    assert ns_all.bench_cmd == "python bench.py {manifest}"
    assert ns_all.bench_results == results_json
    assert ns_all.emit_variants_dir == out_dir
    assert ns_all.max_abs_diff_tol == pytest.approx(1e-4)


def test_parser_audit_phase8_defaults_repeatable_filter_and_validation(tmp_path: Path) -> None:
    parser = _build_parser()

    ns_default = parser.parse_args(["audit", str(tmp_path)])
    assert ns_default.ptx is False
    assert ns_default.include_imports is False
    assert ns_default.filter_modules == []
    assert ns_default.output_format == "text"
    assert ns_default.output_md is None

    md_path = tmp_path / "audit.md"
    ns_all = parser.parse_args(
        [
            "audit",
            str(tmp_path),
            "--ptx",
            "--target-accelerator",
            "sm_80",
            "--include-imports",
            "--filter-module",
            "rmsnorm",
            "--filter-module",
            "softmax",
            "--format",
            "markdown",
            "--output-md",
            str(md_path),
        ]
    )
    assert ns_all.ptx is True
    assert ns_all.include_imports is True
    assert ns_all.filter_modules == ["rmsnorm", "softmax"]
    assert ns_all.output_format == "markdown"
    assert ns_all.output_md == md_path

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["audit", str(tmp_path), "--format", "html"])
    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# 2. Strict RFC 8259 JSON (`allow_nan=False`)
# ---------------------------------------------------------------------------


def test_json_dumps_rejects_nan_and_infinity() -> None:
    assert json.loads(_json_dumps({"ok": True, "val": 1.25})) == {"ok": True, "val": 1.25}
    with pytest.raises(ValueError):
        _json_dumps({"bad": float("nan")})
    with pytest.raises(ValueError):
        _json_dumps({"bad": float("inf")})
    with pytest.raises(ValueError):
        _json_dumps({"bad": float("-inf")})


# ---------------------------------------------------------------------------
# 3. `mover multiversion --dispatch` (unit + subprocess)
# ---------------------------------------------------------------------------


def test_cli_multiversion_forwards_dispatch_and_emits_host_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    def fake_multiversion_file(source: Path, **kwargs: Any) -> MultiVersionReport:
        captured["source"] = source
        captured.update(kwargs)
        return MultiVersionReport(
            ok=True,
            source_file=str(source),
            output=str(tmp_path / "out.mojo"),
            dry_run=False,
            guard="cols % 4 == 0",
            dispatch=kwargs["dispatch"],
            functions=[
                FunctionMultiVersionInfo(
                    name="vec_kernel",
                    guard="cols % 4 == 0",
                    fast_path_contracts=["requires_aligned[16](in_ptr)"],
                    alignment_upgrades=3,
                    aligned_name="vec_kernel_aligned",
                    fallback_name="vec_kernel_fallback",
                )
            ],
            source="# synthesized",
            verification=VerificationReport(
                source_file=str(tmp_path / "out.mojo"),
                functions_checked=["vec_kernel_aligned", "vec_kernel_fallback", "main"],
            ),
        )

    monkeypatch.setattr(cli_mod, "multiversion_file", fake_multiversion_file)
    src = tmp_path / "k.mojo"
    out = tmp_path / "out.mojo"
    rc = cli_main(
        [
            "multiversion",
            str(src),
            "--dispatch",
            "host",
            "--target-accelerator",
            "sm_80",
            "-o",
            str(out),
            "--json",
        ]
    )
    assert rc == 0
    assert captured["dispatch"] == "host"
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True
    assert data["dispatch"] == "host"
    assert data["functions"][0]["aligned_name"] == "vec_kernel_aligned"
    assert data["functions"][0]["fallback_name"] == "vec_kernel_fallback"


def test_cli_multiversion_failure_exits_1_with_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def fake_mv(source: Path, **kwargs: Any) -> MultiVersionReport:
        return MultiVersionReport(
            ok=False,
            source_file=str(source),
            output=None,
            dry_run=False,
            guard="",
            functions=[],
            source="",
            verification=None,
            dispatch=kwargs["dispatch"],
            failure_reason="No host enqueue_function[vec_kernel] launch site found.",
        )

    monkeypatch.setattr(cli_mod, "multiversion_file", fake_mv)
    rc = cli_main(["multiversion", str(tmp_path / "k.mojo"), "--dispatch", "host", "--json"])
    assert rc == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False
    assert data["dispatch"] == "host"
    assert "enqueue_function" in data["failure_reason"]


def test_subprocess_multiversion_invalid_dispatch_and_missing_file(tmp_path: Path) -> None:
    res_bad = _run_cli_subprocess(["multiversion", str(tmp_path / "x.mojo"), "--dispatch", "bogus"])
    assert res_bad.returncode == 2
    assert "Traceback" not in res_bad.stderr

    missing = tmp_path / "does_not_exist.mojo"
    res_missing = _run_cli_subprocess(
        ["multiversion", str(missing), "--dispatch", "host", "--json"]
    )
    _assert_exit2_json_error(
        res_missing.stdout,
        res_missing.returncode,
        expected_types=("FileNotFoundError",),
    )


def test_subprocess_multiversion_host_dispatch_real_fixture(tmp_path: Path) -> None:
    out_file = tmp_path / "host_mv.mojo"
    dry_file = tmp_path / "should_not_exist.mojo"

    res_dry = _run_cli_subprocess(
        [
            "multiversion",
            str(F36_FIXTURE),
            "--dispatch",
            "host",
            "--target-accelerator",
            "sm_80",
            "-o",
            str(dry_file),
            "--dry-run",
            "--json",
        ]
    )
    assert res_dry.returncode == 0, f"stderr={res_dry.stderr}\nstdout={res_dry.stdout}"
    data_dry = json.loads(res_dry.stdout)
    assert data_dry["ok"] is True
    assert data_dry["dispatch"] == "host"
    assert data_dry["dry_run"] is True
    assert not dry_file.exists()

    res_write = _run_cli_subprocess(
        [
            "multiversion",
            str(F36_FIXTURE),
            "--dispatch",
            "host",
            "--target-accelerator",
            "sm_80",
            "-o",
            str(out_file),
            "--json",
        ]
    )
    assert res_write.returncode == 0, f"stderr={res_write.stderr}\nstdout={res_write.stdout}"
    data_write = json.loads(res_write.stdout)
    assert data_write["ok"] is True
    assert data_write["dispatch"] == "host"
    assert data_write["dry_run"] is False
    assert data_write["output"] == str(out_file)
    assert out_file.is_file()
    assert data_write["functions"][0]["aligned_name"].endswith("_aligned")
    assert data_write["functions"][0]["fallback_name"].endswith("_fallback")


# ---------------------------------------------------------------------------
# 4. `mover tune` Phase 8.2 flags (unit + subprocess)
# ---------------------------------------------------------------------------


def test_cli_tune_forwards_all_phase8_flags_and_emits_bench_fields(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    def fake_tune_file(source: Path, **kwargs: Any) -> TuneReport:
        captured["source"] = source
        captured.update(kwargs)
        return TuneReport(
            source_file=str(source),
            target_accelerator="sm_80",
            verification=VerificationReport(source_file=str(source), functions_checked=["k"]),
            variants=[
                TuneVariantMetrics(
                    name="native_assume",
                    strategy="native_assume",
                    loop_unroll=None,
                    ptx_insns=100,
                    v4_mem_insns=4,
                    b8_mem_insns=0,
                    div_insns=0,
                    local_mem_insns=0,
                    latency_us=12.5,
                    max_abs_diff=0.0,
                    bench_ok=True,
                    speedup_vs_native=1.0,
                ),
                TuneVariantMetrics(
                    name="lower_auto",
                    strategy="lower_auto",
                    loop_unroll="auto",
                    ptx_insns=85,
                    v4_mem_insns=8,
                    b8_mem_insns=0,
                    div_insns=0,
                    local_mem_insns=0,
                    latency_us=8.0,
                    max_abs_diff=0.0,
                    bench_ok=True,
                    speedup_vs_native=1.5625,
                ),
            ],
            pareto_frontier=["lower_auto"],
            recommended="lower_auto",
            ptxas_available=False,
            verify_passes=1,
            selection_mode="empirical",
            bench_backend="results_json",
            bench_metadata={"gpu_name": "Mock-GPU-A100", "trials": 50},
            ok=True,
        )

    monkeypatch.setattr(cli_mod, "tune_file", fake_tune_file)
    src = tmp_path / "k.mojo"
    bench_results = tmp_path / "results.json"
    emit_dir = tmp_path / "staged"

    rc = cli_main(
        [
            "tune",
            str(src),
            "--target-accelerator",
            "sm_80",
            "--bench",
            "--bench-cmd",
            "python bench.py {manifest}",
            "--bench-results",
            str(bench_results),
            "--emit-variants-dir",
            str(emit_dir),
            "--max-abs-diff-tol",
            "1e-5",
            "--json",
        ]
    )
    assert rc == 0
    assert captured["bench"] is True
    assert captured["bench_cmd"] == "python bench.py {manifest}"
    assert captured["bench_results"] == bench_results
    assert captured["emit_variants_dir"] == emit_dir
    assert captured["max_abs_diff_tol"] == pytest.approx(1e-5)

    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True
    assert data["selection_mode"] == "empirical"
    assert data["bench_backend"] == "results_json"
    assert data["bench_metadata"] == {"gpu_name": "Mock-GPU-A100", "trials": 50}
    assert data["recommended"] == "lower_auto"
    assert data["variants"][1]["latency_us"] == 8.0
    assert data["variants"][1]["bench_ok"] is True
    assert data["variants"][1]["speedup_vs_native"] == pytest.approx(1.5625)


def test_cli_tune_all_variants_fail_parity_exits_1_with_full_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def fake_tune_file(source: Path, **kwargs: Any) -> TuneReport:
        return TuneReport(
            source_file=str(source),
            target_accelerator="sm_80",
            verification=VerificationReport(source_file=str(source), functions_checked=["k"]),
            variants=[
                TuneVariantMetrics(
                    name="native_assume",
                    strategy="native_assume",
                    loop_unroll=None,
                    ptx_insns=100,
                    v4_mem_insns=4,
                    b8_mem_insns=0,
                    div_insns=0,
                    local_mem_insns=0,
                    latency_us=10.0,
                    max_abs_diff=0.5,
                    bench_ok=False,
                    speedup_vs_native=None,
                )
            ],
            pareto_frontier=[],
            recommended=None,
            ptxas_available=False,
            verify_passes=1,
            selection_mode="empirical",
            bench_backend="results_json",
            bench_metadata={"gpu_name": "Mock-GPU"},
            ok=False,
        )

    monkeypatch.setattr(cli_mod, "tune_file", fake_tune_file)
    rc = cli_main(["tune", str(tmp_path / "k.mojo"), "--target-accelerator", "sm_80", "--json"])
    assert rc == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False
    assert data["recommended"] is None
    assert data["bench_backend"] == "results_json"
    assert data["bench_metadata"] == {"gpu_name": "Mock-GPU"}
    assert data["variants"][0]["bench_ok"] is False


def test_subprocess_tune_fail_closed_errors(tmp_path: Path) -> None:
    # --bench without --bench-cmd / --bench-results and no local CUDA harness -> exit 2
    res_no_harness = _run_cli_subprocess(
        [
            "tune",
            str(F37_FIXTURE),
            "--target-accelerator",
            "sm_80",
            "--variants",
            "native_assume",
            "--bench",
            "--json",
        ]
    )
    _assert_exit2_json_error(
        res_no_harness.stdout,
        res_no_harness.returncode,
        expected_types=("ValueError",),
    )

    # Invalid negative --max-abs-diff-tol -> exit 2
    res_neg_tol = _run_cli_subprocess(
        [
            "tune",
            str(F37_FIXTURE),
            "--target-accelerator",
            "sm_80",
            "--variants",
            "native_assume",
            "--max-abs-diff-tol",
            "-0.5",
            "--json",
        ]
    )
    _assert_exit2_json_error(
        res_neg_tol.stdout,
        res_neg_tol.returncode,
        expected_types=("ValueError",),
    )

    # NaN --max-abs-diff-tol -> exit 2
    res_nan_tol = _run_cli_subprocess(
        [
            "tune",
            str(F37_FIXTURE),
            "--target-accelerator",
            "sm_80",
            "--variants",
            "native_assume",
            "--max-abs-diff-tol",
            "nan",
            "--json",
        ]
    )
    _assert_exit2_json_error(
        res_nan_tol.stdout,
        res_nan_tol.returncode,
        expected_types=("ValueError",),
    )


def test_subprocess_tune_real_bench_results_and_emit_variants_dir(tmp_path: Path) -> None:
    results_path = tmp_path / "timings.json"
    results_path.write_text(
        json.dumps(
            {
                "gpu_name": "Mock-GPU-L4",
                "variants": {
                    "native_assume": {"latency_us": 20.0, "max_abs_diff": 0.0},
                    "lower_auto": {"latency_us": 10.0, "max_abs_diff": 0.0},
                },
            }
        ),
        encoding="utf-8",
    )
    emit_dir = tmp_path / "emitted_variants"
    res = _run_cli_subprocess(
        [
            "tune",
            str(F37_FIXTURE),
            "--target-accelerator",
            "sm_80",
            "--variants",
            "native_assume,lower_auto",
            "--bench-results",
            str(results_path),
            "--emit-variants-dir",
            str(emit_dir),
            "--json",
        ]
    )
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["selection_mode"] == "empirical"
    assert data["bench_backend"] == "results_json"
    assert data["bench_metadata"]["gpu_name"] == "Mock-GPU-L4"
    assert data["recommended"] == "lower_auto"
    assert (emit_dir / "manifest.json").is_file()


# ---------------------------------------------------------------------------
# 5. `mover audit` Phase 8.3 flags (unit + subprocess)
# ---------------------------------------------------------------------------


def _make_stub_audit_report(root: Path, *, ok: bool = True, ptx_scan: bool = False) -> AuditReport:
    opps: list[PTXKernelOpportunity] = []
    if ptx_scan:
        opps.append(
            PTXKernelOpportunity(
                kernel_name="demo_kernel",
                source_file="kernel.mojo",
                ptx_filename="kernel_sm_80.ptx",
                ptx_bytes=2048,
                metrics=PTXMetrics(
                    total_ptx_insns=120,
                    b8_loads=4,
                    b8_stores=2,
                    v4_loads=0,
                    v4_stores=0,
                    div_s64=1,
                    div_rem_total=1,
                    nan_guards=0,
                    local_mem_insns=0,
                    smem_ops=0,
                    barriers=0,
                ),
                opportunity_score=42.0,
                rationale="byte loads/stores and div/rem present",
            )
        )
    return AuditReport(
        root=str(root),
        files=[
            AuditFileResult(
                path="kernel.mojo",
                status="passed" if ok else "failed",
                comments_desugared=False,
                functions_checked=1,
                proven=1 if ok else 0,
                failed=0 if ok else 1,
                unknown=0,
                ptx_opportunities=opps,
                ptx_kernels_scanned=len(opps),
            )
        ],
        top_limit=10,
        ptx_scan=ptx_scan,
        target_accelerator="sm_80" if ptx_scan else None,
    )


def test_cli_audit_forwards_phase8_flags_and_handles_output_md_and_format(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    def fake_audit_directory(path: Path, **kwargs: Any) -> AuditReport:
        captured["path"] = path
        captured.update(kwargs)
        return _make_stub_audit_report(path, ok=True, ptx_scan=kwargs["ptx_scan"])

    monkeypatch.setattr(cli_mod, "audit_directory", fake_audit_directory)

    # --json + --output-md (nested dir) + repeatable --filter-module + --ptx + --include-imports
    nested_md = tmp_path / "nested" / "sub" / "report.md"
    rc = cli_main(
        [
            "audit",
            str(tmp_path),
            "--ptx",
            "--target-accelerator",
            "sm_80",
            "--include-imports",
            "--filter-module",
            "rmsnorm",
            "--filter-module",
            "softmax",
            "--output-md",
            str(nested_md),
            "--json",
        ]
    )
    assert rc == 0
    assert captured["ptx_scan"] is True
    assert captured["include_imports"] is True
    assert captured["filter_modules"] == ["rmsnorm", "softmax"]

    out = capsys.readouterr().out
    data = json.loads(out)
    assert "ptx_summary" in data
    assert "ptx_opportunities" in data
    assert nested_md.is_file()
    md_text = nested_md.read_text(encoding="utf-8")
    assert md_text.endswith("\n")
    assert "demo_kernel" in md_text

    # --format markdown prints Markdown to stdout and writes no file without --output-md
    rc_md = cli_main(["audit", str(tmp_path), "--format", "markdown"])
    assert rc_md == 0
    assert captured["filter_modules"] is None
    md_stdout = capsys.readouterr().out
    assert "# mover audit Report" in md_stdout


def test_cli_audit_output_md_written_on_exit_1_and_rejected_when_dir(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def fake_audit_fail(path: Path, **kwargs: Any) -> AuditReport:
        return _make_stub_audit_report(path, ok=False, ptx_scan=False)

    monkeypatch.setattr(cli_mod, "audit_directory", fake_audit_fail)

    out_md = tmp_path / "fail_report.md"
    rc = cli_main(["audit", str(tmp_path), "--output-md", str(out_md), "--json"])
    assert rc == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False
    assert out_md.is_file()

    # --output-md pointing to an existing directory -> exit 2 with JSON error envelope
    dir_target = tmp_path / "existing_dir"
    dir_target.mkdir()
    rc_dir = cli_main(["audit", str(tmp_path), "--output-md", str(dir_target), "--json"])
    _assert_exit2_json_error(capsys.readouterr().out, rc_dir, expected_types=("ValueError",))


def test_cli_oserror_fails_closed_with_exit_2_json_envelope(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def fake_audit_perm_error(path: Path, **kwargs: Any) -> AuditReport:
        raise PermissionError("simulated unwritable path")

    monkeypatch.setattr(cli_mod, "audit_directory", fake_audit_perm_error)
    rc = cli_main(["audit", str(tmp_path), "--json"])
    _assert_exit2_json_error(capsys.readouterr().out, rc, expected_types=("PermissionError",))


def test_subprocess_audit_ptx_errors_backward_compat_and_real_ptx(tmp_path: Path) -> None:
    # 1. Invalid --format -> exit 2, no Traceback
    res_bad_fmt = _run_cli_subprocess(["audit", str(tmp_path), "--format", "bogus"])
    assert res_bad_fmt.returncode == 2
    assert "Traceback" not in res_bad_fmt.stderr

    # 2. --ptx without --target-accelerator -> exit 2, strict JSON error, --output-md NOT created
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "clean.mojo").write_text(
        """from mover import prove, requires

@export
def clean_fn(n: Int) -> Int:
    requires(n >= 0 and n <= 100)
    prove(n + 1 > 0)
    return n + 1
""",
        encoding="utf-8",
    )
    never_md = tmp_path / "never_created" / "report.md"
    res_no_arch = _run_cli_subprocess(
        ["audit", str(repo), "--ptx", "--output-md", str(never_md), "--json"]
    )
    _assert_exit2_json_error(
        res_no_arch.stdout,
        res_no_arch.returncode,
        expected_types=("ValueError",),
    )
    assert not never_md.exists()

    # 3. Default `mover audit --json` preserves exact 15 keys and writes zero files inside repo
    before_files = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))
    res_default = _run_cli_subprocess(
        ["audit", str(repo), "--cache-dir", str(tmp_path / "cache"), "--json"]
    )
    assert res_default.returncode == 0, f"stderr={res_default.stderr}\nstdout={res_default.stdout}"
    data_default = json.loads(res_default.stdout)
    assert set(data_default.keys()) == EXPECTED_AUDIT_TOP_KEYS
    after_files = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))
    assert after_files == before_files

    # 4. Real `mover audit --ptx --target-accelerator sm_80 --json --output-md`
    real_md = tmp_path / "out_dir" / "ptx_audit.md"
    res_ptx = _run_cli_subprocess(
        [
            "audit",
            str(F37_FIXTURE),
            "--ptx",
            "--target-accelerator",
            "sm_80",
            "--no-suggest",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-md",
            str(real_md),
            "--json",
        ]
    )
    assert res_ptx.returncode == 0, f"stderr={res_ptx.stderr}\nstdout={res_ptx.stdout}"
    data_ptx = json.loads(res_ptx.stdout)
    assert "ptx_summary" in data_ptx
    assert "ptx_opportunities" in data_ptx
    assert real_md.is_file()
    assert "# mover audit Report" in real_md.read_text(encoding="utf-8")
