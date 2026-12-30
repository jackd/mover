"""Tier 3 Opaque-Box Cross-Feature Combination E2E Tests for Phase 8 (`T3-C28`..`T3-C32`, 5 tests).

STRICT OPAQUE-BOX INVARIANT:
Zero imports from `mover` or `src/mover/*`. Every test exercises pairwise and
multi-feature combinations strictly via public CLI commands and emitted artifacts.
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
    RunMoverFn,
    assert_audit_ptx_json_schema,
    assert_multiversion_host_json_schema,
    assert_tune_empirical_json_schema,
    find_ptx_artifact,
)


def _snapshot_tree_sha256(root: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            snap[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


def test_t3_c28_host_multiversion_verify_and_lower_ptx(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C28 (`8.1 x verify x lower`): `mover multiversion --dispatch host -o <out.mojo>`
    -> `mover verify --forbid-axioms --deny-warnings <out.mojo>` -> `mover lower --emit asm`
    produces clean PTX containing both `<K>_aligned` and `<K>_fallback` entries.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    out_mojo = tmp_path / "c28_host_mv.mojo"
    cdir = tmp_path / "cache"

    m_res = run_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "-o",
        out_mojo,
        "--cache-dir",
        cdir,
        "--json",
    )
    assert m_res.returncode == 0, f"{m_res.stdout}\n{m_res.stderr}"
    assert_multiversion_host_json_schema(m_res.json(), expected_kernel="dynamic_scale_kernel")

    v_res = run_mover(
        "verify",
        out_mojo,
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--cache-dir",
        cdir,
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True, v_data
    assert v_data.get("axioms") == [], v_data
    assert v_data.get("warnings") == [], v_data

    ptx_base = tmp_path / "c28_out.ptx"
    l_res = run_mover(
        "lower",
        out_mojo,
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--emit",
        "asm",
        "-o",
        ptx_base,
        "--cache-dir",
        cdir,
        "--json",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_files = sorted(tmp_path.glob("c28_out*.ptx"))
    if not ptx_files:
        ptx_files = [find_ptx_artifact(ptx_base)]
    combined_ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
    assert combined_ptx.count(".visible .entry ") >= 2, combined_ptx[:1000]
    assert "dynamic_scale_kerne" in combined_ptx, combined_ptx[:1000]
    assert ".param .u64 .ptr .align 16" in combined_ptx, combined_ptx[:1000]
    assert "__mover_" not in combined_ptx


def test_t3_c29_host_multiversion_then_empirical_tune(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C29 (`8.1 x 8.2`): `mover multiversion --dispatch host -o <out.mojo>`
    -> `mover tune <out.mojo> --target-accelerator sm_80 --variants native_assume,lower_auto
    --bench-results <json>` succeeds with `selection_mode == "empirical"` and `verify_passes == 1`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    out_mojo = tmp_path / "c29_host_mv.mojo"
    cdir = tmp_path / "cache"

    m_res = run_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "-o",
        out_mojo,
        "--cache-dir",
        cdir,
        "--json",
    )
    assert m_res.returncode == 0, f"{m_res.stdout}\n{m_res.stderr}"
    assert_multiversion_host_json_schema(m_res.json(), expected_kernel="dynamic_scale_kernel")

    t_res = run_mover(
        "tune",
        out_mojo,
        "--target-accelerator",
        "sm_80",
        "--variants",
        "native_assume,lower_auto",
        "--bench-results",
        PHASE8_FIXTURES_DIR / "bench_results_valid.json",
        "--cache-dir",
        cdir,
        "--json",
    )
    assert t_res.returncode == 0, f"{t_res.stdout}\n{t_res.stderr}"
    t_data = t_res.json()
    assert_tune_empirical_json_schema(t_data)
    assert t_data.get("recommended") == "lower_auto", t_data


def test_t3_c30_host_multiversion_then_audit_ptx(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C30 (`8.1 x 8.3`): `mover multiversion --dispatch host -o <out.mojo>`
    -> `mover audit <out.mojo> --ptx --target-accelerator sm_80 --json` scans both
    `<K>_aligned` and `<K>_fallback` PTX opportunities cleanly.
    """
    src = PHASE8_FIXTURES_DIR / "p8_gpu_host_dispatch.mojo"
    out_mojo = tmp_path / "c30_host_mv.mojo"
    cdir = tmp_path / "cache"

    m_res = run_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "-o",
        out_mojo,
        "--cache-dir",
        cdir,
        "--json",
    )
    assert m_res.returncode == 0, f"{m_res.stdout}\n{m_res.stderr}"
    assert_multiversion_host_json_schema(m_res.json(), expected_kernel="p8_vec_scale_kernel")

    a_res = run_mover(
        "audit",
        out_mojo,
        "--ptx",
        "--target-accelerator",
        "sm_80",
        "--cache-dir",
        cdir,
        "--json",
    )
    assert a_res.returncode == 0, f"{a_res.stdout}\n{a_res.stderr}"
    a_data = a_res.json()
    _, opps = assert_audit_ptx_json_schema(a_data)
    assert len(opps) >= 2, f"Expected >= 2 PTX opportunities (aligned + fallback): {opps}"
    kernel_names = {str(o["kernel_name"]) for o in opps}
    assert len(kernel_names) >= 2, f"Expected >= 2 distinct PTX entry symbols: {opps}"
    assert all("p8_vec_scale_kernel" in name for name in kernel_names), kernel_names
    v4_counts = [int(o["ptx_metrics"]["v4_loads"]) for o in opps]
    b8_counts = [int(o["ptx_metrics"]["b8_loads"]) for o in opps]
    assert any(v > 0 for v in v4_counts), f"Expected aligned variant with v4 loads: {opps}"
    assert any(b > 0 for b in b8_counts), f"Expected fallback variant with b8 loads: {opps}"


def test_t3_c31_tune_full_empirical_staging_pipeline(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C31 (`8.2 full pipeline`): `mover tune` combining `--emit-variants-dir`,
    `--bench-cmd`, `--max-abs-diff-tol`, and 3 `--variants` verifies staged `.ptx`
    files, `manifest.json`, empirical ranking, `ptxas` hydration, and parity gate.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    out_dir = tmp_path / "c31_variants"
    mock_ok = PHASE8_FIXTURES_DIR / "mock_bench_ok.py"
    cmd = f"{sys.executable} {mock_ok}"

    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto,lower_unroll_2",
        "--emit-variants-dir",
        out_dir,
        "--bench-cmd",
        cmd,
        "--max-abs-diff-tol",
        "0.0",
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    variants = assert_tune_empirical_json_schema(data)
    assert len(variants) == 3, variants
    assert data.get("recommended") == "lower_unroll_2", data

    by_name = {str(v["name"]): v for v in variants}
    assert by_name["lower_unroll_2"]["bench_ok"] is True
    assert by_name["lower_unroll_2"]["regs"] == 26
    assert isinstance(by_name["lower_unroll_2"]["occupancy_pct"], int | float)
    assert abs(float(by_name["lower_unroll_2"]["speedup_vs_native"]) - 2.0) < 1e-3

    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file(), out_dir
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["variants"]) == 3, manifest
    for var in manifest["variants"]:
        for ptx_str in var["ptx_paths"]:
            ptx_p = Path(str(ptx_str))
            assert ptx_p.is_file() and ptx_p.stat().st_size > 0, ptx_p


def test_t3_c32_audit_full_ptx_imports_filter_markdown_pipeline(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C32 (`8.3 full pipeline`): `mover audit` combining `--ptx --include-imports
    --filter-module <pat> --format markdown --output-md <tmp>/matrix.md
    --target-accelerator sm_80` verifies stdout Markdown, written `--output-md`,
    and zero mutations inside the audited directory.
    """
    repo_copy = tmp_path / "c32_repo"
    repo_copy.mkdir()
    for fname in (
        "p8_gpu_host_dispatch.mojo",
        "p8_audit_imported_helper.mojo",
        "p8_audit_importer.mojo",
    ):
        shutil.copy2(PHASE8_FIXTURES_DIR / fname, repo_copy / fname)

    before = _snapshot_tree_sha256(repo_copy)
    md_out = tmp_path / "matrix.md"
    res = run_mover(
        "audit",
        repo_copy,
        "--ptx",
        "--include-imports",
        "--filter-module",
        "p8_vec_scale",
        "--format",
        "markdown",
        "--output-md",
        md_out,
        "--target-accelerator",
        "sm_80",
        "-I",
        repo_copy,
        "--cache-dir",
        tmp_path / "external_cache",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert "#" in res.stdout and "|" in res.stdout, res.stdout
    assert md_out.is_file() and md_out.stat().st_size > 0, md_out
    md_text = md_out.read_text(encoding="utf-8")
    assert "#" in md_text and "|" in md_text, md_text
    assert "p8_vec_scale" in md_text, md_text

    after = _snapshot_tree_sha256(repo_copy)
    assert after == before, f"Audited directory was mutated! before={before} after={after}"
