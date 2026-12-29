"""Tier 4 Opaque-Box Real-World Workflow E2E Tests for Phase 8 (`T4-W15`..`T4-W17`, 3 tests).

STRICT OPAQUE-BOX INVARIANT:
Zero imports from `mover` or `src/mover/*`. Each test simulates an end-to-end
MAX neural-network kernel workflow strictly via public CLIs and file artifacts.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from e2e.conftest import (
    PHASE8_FIXTURES_DIR,
    REPO_ROOT,
    RunMoverFn,
    assert_audit_ptx_json_schema,
    assert_multiversion_host_json_schema,
    assert_tune_empirical_json_schema,
)


def _strip_mover_comment_directives(source: str) -> str:
    """Remove `# @...` mover contract comments to simulate an unannotated upstream kernel."""
    return (
        "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("# @"))
        + "\n"
    )


def _snapshot_tree_sha256(root: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            snap[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


def test_t4_w15_max_gpu_rmsnorm_host_multiversion_verify_and_audit_ptx(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W15: Real-world `benchmarks/max_kernels/max_gpu_rmsnorm.mojo` (unannotated copy)
    undergoes host-side multi-versioning (`mover multiversion --dispatch host`) ->
    strict zero-axiom `mover verify --forbid-axioms --deny-warnings` ->
    `mover audit --ptx --target-accelerator sm_80 --json`.
    """
    orig = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm.mojo"
    assert orig.is_file(), f"Missing benchmark kernel: {orig}"

    unannotated = tmp_path / "rmsnorm_unannotated.mojo"
    unannotated.write_text(
        _strip_mover_comment_directives(orig.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    out_mojo = tmp_path / "rmsnorm_host_mv.mojo"
    cdir = tmp_path / "cache"

    m_res = run_mover(
        "multiversion",
        unannotated,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "-o",
        out_mojo,
        "--cache-dir",
        cdir,
        "--json",
        timeout=240.0,
    )
    assert m_res.returncode == 0, f"{m_res.stdout}\n{m_res.stderr}"
    assert_multiversion_host_json_schema(m_res.json(), expected_kernel="max_rms_norm_gpu_block")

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
        timeout=240.0,
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True, v_data
    assert v_data.get("axioms") == [], v_data
    assert v_data.get("entrypoint_preconditions") == [], v_data
    assert v_data.get("warnings") == [], v_data

    a_res = run_mover(
        "audit",
        out_mojo,
        "--ptx",
        "--target-accelerator",
        "sm_80",
        "--cache-dir",
        cdir,
        "--json",
        timeout=240.0,
    )
    assert a_res.returncode == 0, f"{a_res.stdout}\n{a_res.stderr}"
    _, opps = assert_audit_ptx_json_schema(a_res.json())
    assert len(opps) >= 2, f"Expected >= 2 PTX opportunities for host-split RMSNorm: {opps}"


def test_t4_w16_verbatim_max_rope_audit_ptx_include_imports_read_only(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W16: Phase 6A verbatim MAX harness reproduction on
    `benchmarks/upstream_max_audit/05_rope.mojo` via `mover audit --ptx
    --include-imports --filter-module rope --target-accelerator sm_80
    --output-md <tmp>/rope_audit.md --json` verifies non-empty PTX opportunities
    from imported `nn.rope` / `nn.head_rms_norm_rope` and written Markdown matrix,
    with zero mutations to `benchmarks/upstream_max_audit/`.
    """
    audit_dir = REPO_ROOT / "benchmarks" / "upstream_max_audit"
    rope_harness = audit_dir / "05_rope.mojo"
    assert rope_harness.is_file(), f"Missing verbatim MAX harness: {rope_harness}"

    before = _snapshot_tree_sha256(audit_dir)
    md_out = tmp_path / "rope_audit.md"
    res = run_mover(
        "audit",
        rope_harness,
        "--ptx",
        "--include-imports",
        "--filter-module",
        "rope",
        "--target-accelerator",
        "sm_80",
        "--output-md",
        md_out,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
        timeout=300.0,
    )
    assert res.returncode in (0, 1), f"Unexpected tool error:\n{res.stdout}\n{res.stderr}"
    data = res.json()
    _, opps = assert_audit_ptx_json_schema(data)
    assert len(opps) >= 1, f"Expected >= 1 imported rope PTX opportunity: {data}"
    serialized = json.dumps(opps).lower()
    assert "rope" in serialized, opps

    assert md_out.is_file() and md_out.stat().st_size > 0, md_out
    md_text = md_out.read_text(encoding="utf-8")
    assert "#" in md_text and "|" in md_text, md_text

    after = _snapshot_tree_sha256(audit_dir)
    assert after == before, "benchmarks/upstream_max_audit/ was mutated by mover audit!"


def test_t4_w17_max_gpu_rmsnorm_batched_empirical_tune_workflow(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W17: Batched multi-variant `mover tune --variants native_assume,lower_auto,lower_unroll_2
    --emit-variants-dir <dir> --bench-cmd "<python> mock_bench_ok.py" --target-accelerator sm_80
    --comments --json` on `benchmarks/max_kernels/max_gpu_rmsnorm.mojo`, verifying staging,
    manifest validation, `ptxas` hydration, empirical winner selection, and `verify_passes == 1`.
    """
    rmsnorm = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm.mojo"
    assert rmsnorm.is_file(), f"Missing benchmark kernel: {rmsnorm}"

    out_dir = tmp_path / "w17_rmsnorm_variants"
    mock_ok = PHASE8_FIXTURES_DIR / "mock_bench_ok.py"
    cmd = f"{sys.executable} {mock_ok}"

    res = run_mover(
        "tune",
        rmsnorm,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto,lower_unroll_2",
        "--emit-variants-dir",
        out_dir,
        "--bench-cmd",
        cmd,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
        timeout=300.0,
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    variants = assert_tune_empirical_json_schema(data)
    assert len(variants) == 3, variants
    assert data.get("recommended") == "lower_unroll_2", data
    assert data.get("verify_passes") == 1, data

    by_name = {str(v["name"]): v for v in variants}
    winner = by_name["lower_unroll_2"]
    assert winner["bench_ok"] is True, winner
    assert winner["regs"] == 26, winner
    assert isinstance(winner["occupancy_pct"], int | float) and winner["occupancy_pct"] > 0.0
    assert abs(float(winner["speedup_vs_native"]) - 2.0) < 1e-3, winner

    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file(), out_dir
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["variants"]) == 3, manifest
    for var in manifest["variants"]:
        assert var["ptx_paths"], var
        for ptx_str in var["ptx_paths"]:
            ptx_p = Path(str(ptx_str))
            assert ptx_p.is_file() and ptx_p.stat().st_size > 0, ptx_p
