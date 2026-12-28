"""Automated tests for Phase 6A Verbatim Production MAX Audit & PTX Scanner."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = REPO_ROOT / "benchmarks" / "upstream_max_audit"
SCANNER_PATH = AUDIT_DIR / "scan_opportunities.py"
MATRIX_MD_PATH = AUDIT_DIR / "OPPORTUNITY_MATRIX.md"


def _load_scanner_module() -> Any:
    spec = importlib.util.spec_from_file_location("scan_opportunities", SCANNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scan_opportunities"] = mod
    spec.loader.exec_module(mod)
    return mod


SCANNER = _load_scanner_module()


# ---------------------------------------------------------------------------
# Unit tests: PTX instruction counter
# ---------------------------------------------------------------------------


def test_ptx_counter_excludes_param_and_vector_from_b8() -> None:
    sample_ptx = """
    .version 8.0
    .target sm_80
    .visible .entry sample_kernel(
        .param .u64 param_0,
        .param .u8 param_flag
    )
    {
        /* block comment: div.s64 %rd0, %rd1, %rd2; */
        // line comment: ld.global.b8 %r0, [%rd0];
        ld.param.b8 %r1, [param_flag];
        ld.param.u8 %r2, [param_flag];
        st.param.b8 [param_flag], %r1;
        ld.global.b8 %r3, [%rd1];
        ld.u8 %r4, [%rd2];
        st.global.s8 [%rd3], %r4;
        ld.global.v4.b8 {%r5, %r6, %r7, %r8}, [%rd4];
        st.global.v2.b8 [%rd5], {%r5, %r6};
        ld.v4.b8 {%r17, %r18, %r19, %r20}, [%rd9];
        st.v2.b8 [%rd10], {%r17, %r18};
        ld.global.v4.b16 {%r9, %r10, %r11, %r12}, [%rd6];
        ld.global.nc.v4.b32 {%r13, %r14, %r15, %r16}, [%rd7];
        st.global.v4.b32 [%rd8], {%r13, %r14, %r15, %r16};
        ret;
    }
    """
    m = SCANNER.count_ptx_instructions(sample_ptx)
    assert m.b8_loads == 2  # ld.global.b8 + ld.u8 (NOT ld.param.b8/u8, NOT global/generic v4.b8)
    assert m.b8_stores == 1  # st.global.s8 (NOT st.param.b8, NOT global/generic v2.b8)
    assert m.v4_loads == 4  # global.v4.b8 + generic v4.b8 + v4.b16 + nc.v4.b32
    assert m.v4_stores == 1  # st.global.v4.b32
    assert m.div_rem_total == 0
    assert m.total_ptx_insns == 14


def test_ptx_counter_div_rem_predicated_nan_branches_barriers_smem() -> None:
    sample_ptx = """
    .visible .entry math_kernel()
    {
    $L__BB0_1:
        div.s64 %rd1, %rd2, %rd3;
        @%p1 rem.s64 %rd4, %rd2, %rd3;
        div.u64 %rd5, %rd2, %rd3;
        rem.u64 %rd6, %rd2, %rd3;
        div.s32 %r1, %r2, %r3;
        rem.s32 %r4, %r2, %r3;
        div.u32 %r5, %r2, %r3;
        rem.u32 %r6, %r2, %r3;
        setp.equ.f32 %p2, %f1, %f2;
        setp.nan.f32 %p3, %f1, %f2;
        setp.nan.ftz.f32 %p4, %f1, %f2;
        setp.num.bf16 %p5, %h3, %h4;
        testp.finite.f32 %p6, %f1;
        max.NaN.f32 %f4, %f1, %f2;
        setp.lt.s32 %p7, %r1, %r2;
        selp.b64 %rd7, -1, 0, %p7;
        selp.b32 %r10, 16, 0, %p7;
        selp.f32 %f3, 0fF1800000, %f1, %p7;
        @!%p3 selp.b64 %rd8, %rd1, %rd2, %p3;
        @%p7 bra $L__BB0_2;
        bra.uni $L__BB0_3;
        bar.sync 0;
        barrier.sync 1;
        ld.shared.b32 %r7, [%r8];
        st.shared.b32 [%r8], %r7;
        atom.shared.add.u32 %r9, [%r8], 1;
    $L__BB0_2:
    $L__BB0_3:
        ret;
    }
    """
    m = SCANNER.count_ptx_instructions(sample_ptx)
    assert m.div_s64 == 1
    assert m.rem_s64 == 1
    assert m.div_u64 == 1
    assert m.rem_u64 == 1
    assert m.div_s32 == 1
    assert m.rem_s32 == 1
    assert m.div_u32 == 1
    assert m.rem_u32 == 1
    assert m.div_rem_total == 8
    # Only genuine NaN/inf guards (equ.f32, nan.f32, nan.ftz.f32, num.bf16, testp.finite.f32,
    # max.NaN.f32); general/integer selp.b64, selp.b32, and non-NaN selp.f32 are NOT counted.
    assert m.nan_guards == 6
    assert m.branches == 2  # bra + bra.uni
    assert m.barriers == 2  # bar.sync + barrier.sync
    assert m.smem_ops == 3  # ld.shared + st.shared + atom.shared
    assert m.total_ptx_insns == 27


def test_ptx_counter_excludes_general_selp_from_nan_guards() -> None:
    sample_ptx = """
    .visible .entry select_only_kernel()
    {
        setp.lt.s64 %p1, %rd1, %rd2;
        selp.b64 %rd3, -1, 0, %p1;
        selp.b32 %r1, 16, 0, %p1;
        selp.f32 %f1, 0fF1800000, %f2, %p1;
        ret;
    }
    """
    m = SCANNER.count_ptx_instructions(sample_ptx)
    assert m.nan_guards == 0
    assert m.total_ptx_insns == 5


# ---------------------------------------------------------------------------
# Harness structure & verbatim MAX import verification
# ---------------------------------------------------------------------------


def test_five_verbatim_max_harnesses_exist_and_import_max_packages() -> None:
    expected_imports = {
        "01_kv_cache_flash_attention.mojo": (
            "from kv_cache.types import",
            "from nn.attention.gpu.mha import flash_attention",
            "from nn.kv_cache_gather import kv_cache_gather_rows_ragged",
        ),
        "02_moe_routing_gather.mojo": (
            "from nn.moe import moe_create_indices, moe_finalize",
            "from nn.topk_per_row import topk_per_row_gpu",
            "from nn.gather_scatter import gather",
        ),
        "03_quant_dequant_matmul.mojo": (
            "from quantization.qmatmul_gpu import matmul_gpu_qint4",
            "from linalg.fp8_quantization import quantize_static_scaled_fp8",
            "from linalg.mxfp4_dequant import dequant_mxfp4",
        ),
        "04_rmsnorm_softmax.mojo": (
            "from nn.normalization import rms_norm_gpu",
            "from nn.softmax import _softmax_gpu",
        ),
        "05_rope.mojo": (
            "from nn.rope import rope_ragged",
            "from nn.head_rms_norm_rope import QkArgs, qk_norm_rope_store",
        ),
    }

    for filename, required_snippets in expected_imports.items():
        path = AUDIT_DIR / filename
        assert path.is_file(), f"Missing harness: {path}"
        text = path.read_text(encoding="utf-8")
        for snippet in required_snippets:
            assert snippet in text, f"{filename} missing verbatim MAX import: {snippet}"


# ---------------------------------------------------------------------------
# End-to-end scanner test (module-scoped fixture avoids redundant compiles)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scanner_cli_result() -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    proc = subprocess.run(
        [
            sys.executable,
            str(SCANNER_PATH),
            "--arch",
            "sm_80",
            "--json",
            "--no-write-md",
            "--max-suggest-kernels-per-family",
            "3",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Scanner failed (rc={proc.returncode}): {proc.stderr}"
    payload = json.loads(proc.stdout)
    return proc, payload


def test_scanner_cli_json_schema_and_all_five_families(
    scanner_cli_result: tuple[subprocess.CompletedProcess[str], dict[str, Any]],
) -> None:
    _proc, report = scanner_cli_result
    assert report["arch"] == "sm_80"
    assert len(report["families"]) == 5

    for fam in report["families"]:
        assert fam["nvptx_ll_count"] > 0, f"{fam['family_id']} emitted 0 .nvptx.ll"
        assert fam["nvptx_triple_verified_count"] == fam["nvptx_ll_count"], (
            f"{fam['family_id']} had non-nvptx64 sidecars"
        )
        assert fam["ptx_kernel_count"] > 0, f"{fam['family_id']} emitted 0 .ptx"
        assert fam["ptx_totals"]["total_ptx_insns"] > 0, (
            f"{fam['family_id']} counted 0 PTX instructions"
        )

    assert report["totals"]["nvptx_ll_count"] >= 50
    assert report["totals"]["ptx_kernel_count"] >= 50
    assert report["totals"]["total_ptx_insns"] > 10000


def test_scanner_ranks_top_opportunities_and_records_friction(
    scanner_cli_result: tuple[subprocess.CompletedProcess[str], dict[str, Any]],
) -> None:
    _proc, report = scanner_cli_result

    top_opps = report["top_opportunities"]
    assert len(top_opps) >= 3
    for idx, opp in enumerate(top_opps, start=1):
        assert opp["rank"] == idx
        assert opp["opportunity_score"] > 0
        assert opp["kernel_name"]
        assert opp["family_id"]
        assert opp["rationale"]
        assert opp["ptx_metrics"]["total_ptx_insns"] > 0

    friction = report["ir_prover_friction"]
    assert isinstance(friction, list)
    assert len(friction) > 0, "Expected real IR/prover/opt-22 friction to be recorded"


def test_opportunity_matrix_markdown_exists_and_is_complete() -> None:
    assert MATRIX_MD_PATH.is_file(), f"Missing {MATRIX_MD_PATH}"
    text = MATRIX_MD_PATH.read_text(encoding="utf-8")
    assert len(text) > 500
    for spec in SCANNER.FAMILY_SPECS:
        assert spec.family_name in text, f"Missing family in matrix: {spec.family_name}"
        assert spec.harness_filename in text, f"Missing harness in matrix: {spec.harness_filename}"
    assert "Top Ranked Phase 6C Optimization" in text
    assert "Friction Recorded for Phase 6B" in text


# ---------------------------------------------------------------------------
# Phase 6C offline tests (patched kernels, runner, Colab bundle, Research Note 11)
# ---------------------------------------------------------------------------

PATCHED_DIR = AUDIT_DIR / "patched"
PHASE6C_RUNNER_PATH = AUDIT_DIR / "run_phase6c_gpu_bench.py"
PHASE6C_GPU_RESULTS_PATH = AUDIT_DIR / "phase6c_gpu_results.json"
RESEARCH_NOTE_11_PATH = REPO_ROOT / "docs" / "research" / "11-phase6-verbatim-max-audit.md"

_EXPECTED_PATCHED_KERNELS: tuple[tuple[str, int], ...] = (
    ("01_rope_ragged_patched.mojo", 0),
    ("02_kv_cache_gather_patched.mojo", 0),
    ("03_scaled_fp8_quant_patched.mojo", 1),
    ("04_softmax_split_partial_patched.mojo", 1),
    ("05_topk_bitonic_patched.mojo", 1),
)


def test_phase6c_patched_kernels_exist_and_verify_cleanly() -> None:
    for filename, expected_axioms in _EXPECTED_PATCHED_KERNELS:
        path = PATCHED_DIR / filename
        assert path.is_file(), f"Missing Phase 6C patched kernel: {path}"
        cmd = [
            sys.executable,
            "-m",
            "mover.cli",
            "verify",
            str(path),
            "--comments",
            "--target-accelerator",
            "sm_75",
            "--deny-warnings",
            "--json",
        ]
        if expected_axioms == 0:
            cmd.append("--forbid-axioms")
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"mover verify failed for {filename} (rc={proc.returncode}):\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
        payload = json.loads(proc.stdout)
        assert payload["ok"] is True
        assert payload["summary"]["proven"] > 0
        assert payload["summary"]["failed"] == 0
        assert payload["summary"]["unknown"] == 0
        assert len(payload["warnings"]) == 0
        assert len(payload["axioms"]) == expected_axioms


def test_phase6c_runner_ptx_only_json_shows_real_diffs() -> None:
    assert PHASE6C_RUNNER_PATH.is_file(), f"Missing {PHASE6C_RUNNER_PATH}"
    proc = subprocess.run(
        [
            sys.executable,
            str(PHASE6C_RUNNER_PATH),
            "--ptx-only",
            "--arch",
            "sm_75",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"run_phase6c_gpu_bench.py --ptx-only failed (rc={proc.returncode}): {proc.stderr}"
    )
    payload = json.loads(proc.stdout)
    assert payload["sm_arch"] == "sm_75"
    assert payload["ptx_only"] is True
    kernels = payload["kernels"]
    assert len(kernels) == 5

    for k in kernels:
        assert k["obligations_proven"] > 0
        assert k["obligations_failed"] == 0
        assert k["obligations_unknown"] == 0
        assert k["warnings"] == 0
        improved = (
            k["b8_lower"] < k["b8_off"]
            or k["v4_lower"] > k["v4_off"]
            or k["divs_lower"] < k["divs_off"]
            or k["insns_lower"] < k["insns_off"]
            or k["insns_assume"] < k["insns_off"]
        )
        assert improved, f"Expected real PTX improvement for {k['name']}, got {k}"


def test_phase6c_runner_prepare_colab_bundle_offline(tmp_path: Path) -> None:
    import ast
    import base64
    import py_compile
    import zlib

    bundle_dir = tmp_path / "phase6c_bundle"
    proc = subprocess.run(
        [
            sys.executable,
            str(PHASE6C_RUNNER_PATH),
            "--prepare-colab-bundle",
            str(bundle_dir),
            "--arch",
            "sm_75",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"--prepare-colab-bundle failed (rc={proc.returncode}): {proc.stderr}"
    )
    script_path = bundle_dir / "colab_phase6c_bench.py"
    assert script_path.is_file(), f"Missing generated Colab script: {script_path}"
    py_compile.compile(str(script_path), doraise=True)

    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    payload_b64: str | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PAYLOAD_B64":
                    val = ast.literal_eval(node.value)
                    assert isinstance(val, str)
                    payload_b64 = val
    assert payload_b64 is not None, "PAYLOAD_B64 not found in generated Colab script"

    bundle = json.loads(zlib.decompress(base64.b64decode(payload_b64)).decode("utf-8"))
    assert bundle["sm_arch"] == "sm_75"
    assert len(bundle["kernels"]) == 5
    for kname, kinfo in bundle["kernels"].items():
        for tag in ("off", "assume", "lower_auto"):
            assert tag in kinfo["variants"], f"{kname} missing variant {tag}"
            ptx = kinfo["variants"][tag]["ptx"]
            sym = kinfo["variants"][tag]["symbol"]
            assert ".entry" in ptx and sym in ptx, f"Invalid PTX for {kname}/{tag}"


def test_research_note_11_exists_and_is_complete() -> None:
    assert RESEARCH_NOTE_11_PATH.is_file(), f"Missing {RESEARCH_NOTE_11_PATH}"
    assert PHASE6C_GPU_RESULTS_PATH.is_file(), f"Missing {PHASE6C_GPU_RESULTS_PATH}"

    gpu_data = json.loads(PHASE6C_GPU_RESULTS_PATH.read_text(encoding="utf-8"))
    assert gpu_data["gpu"]
    assert len(gpu_data["kernels"]) == 5

    text = RESEARCH_NOTE_11_PATH.read_text(encoding="utf-8")
    assert len(text) > 1500
    for snippet in (
        "Phase 6A",
        "Phase 6B",
        "Phase 6C",
        "nn/rope.mojo",
        "nn/kv_cache_gather.mojo",
        "linalg/fp8_quantization.mojo",
        "nn/softmax.mojo",
        "nn/topk_per_row.mojo",
        "ptxas",
        "Median Latency",
        "Max Abs Diff",
        str(gpu_data["gpu"]),
    ):
        assert snippet in text, f"Research Note 11 missing expected section/fact: {snippet}"

    for kname, kinfo in gpu_data["kernels"].items():
        assert kinfo["function"] in text, f"Research Note 11 missing kernel {kname}"
        for tag in ("off", "assume", "lower_auto"):
            lat_str = f"{kinfo['variants'][tag]['median_us']:.3f}"
            assert lat_str in text, (
                f"Research Note 11 missing verbatim latency {lat_str} for {kname}/{tag}"
            )
