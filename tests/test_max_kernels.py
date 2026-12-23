"""Phase 3 tests for real upstream MAX kernels (`benchmarks/max_kernels/`).

Covers:
  - Comment desugaring for `# @gpu_launch_bounds(...)` and `# @prove_aligned[A](ptr)`.
  - Zero-dependency (`--comments`) verification and Axiom & Trust Boundary Audit
    of 4 real upstream MAX CPU kernels (`max_rms_norm_cpu`, `max_softmax_step3_cpu`,
    `max_rope_apply_cpu`, `max_gather_checked_cpu`) using `layout.TileTensor`.
  - Phase 2A `mover lower --comments` automatic `alignment=1 -> align 16` upgrades
    and direct branch folding on both CPU x86_64 and GPU NVPTX `sm_80` (`max_rms_norm_gpu_block`).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mover.desugar import desugar_mojo_source
from mover.pipeline import lower_verified, verify_file

ROOT = Path(__file__).resolve().parents[1]
MAX_BENCH = ROOT / "benchmarks" / "max_kernels"
HAS_LLVM20 = shutil.which("opt-20") is not None and shutil.which("llc-20") is not None


def test_desugar_gpu_launch_bounds_and_prove_aligned() -> None:
    src = (
        "def k(p: Pointer[Float32, MutAnyOrigin], tid: Int, bid: Int, bdim: Int, gdim: Int):\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @prove_aligned[16](p)\n"
        "    pass\n"
    )
    res = desugar_mojo_source(src)
    assert res.directive_count == 2
    assert "gpu_launch_bounds(tid, bid, bdim, gdim)" in res.source
    assert "prove_aligned[16](p)" in res.source
    assert "gpu_launch_bounds" in res.source.splitlines()[0]
    assert "prove_aligned" in res.source.splitlines()[0]


def test_phase3_max_cpu_kernels_verify_and_axiom_audit(tmp_path: Path) -> None:
    cpu_src = MAX_BENCH / "max_cpu_kernels.mojo"
    report = verify_file(
        cpu_src,
        desugar_comments=True,
        cache_dir=tmp_path / "cache",
    )
    assert report.ok, report.format_text()
    assert report.failed_count == 0
    assert report.unknown_count == 0
    assert report.proven_count >= 35
    assert len(report.warnings) == 0

    # Soundness check: all trusted boundary assumptions must be explicitly audited.
    reasons = {ax.reason for ax in report.axioms}
    assert "Tokenizer/embedding graph enforces 0 <= token_id < vocab_size" in reasons
    assert "MAX host tensor allocator guarantees 16B alignment" in reasons
    assert "Separate List allocations" in reasons

    # Strict CI policy `--forbid-axioms` must reject files containing axioms.
    violations = report.policy_violations(forbid_axioms=True)
    assert violations
    assert any("forbid-axioms" in v for v in violations)


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_phase3_max_cpu_kernels_phase2a_lower(tmp_path: Path) -> None:
    cpu_src = MAX_BENCH / "max_cpu_kernels.mojo"
    out_ll = tmp_path / "max_cpu_lowered.ll"
    report = lower_verified(
        cpu_src,
        out_ll,
        emit="llvm",
        opt_level=3,
        desugar_comments=True,
        cache_dir=tmp_path / "cache",
    )
    assert report.verification.ok, report.verification.format_text()
    assert report.stats.mem_aligns_upgraded >= 15
    assert report.stats.branches_folded >= 2

    ir_text = out_ll.read_text(encoding="utf-8")
    assert "__mover_" not in ir_text
    assert "align 16" in ir_text


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_phase3_max_gpu_rmsnorm_phase2a_lower_sm80(tmp_path: Path) -> None:
    gpu_src = MAX_BENCH / "max_gpu_rmsnorm.mojo"
    out_ptx = tmp_path / "max_gpu_rmsnorm_p2.ptx"
    report = lower_verified(
        gpu_src,
        out_ptx,
        emit="asm",
        opt_level=3,
        desugar_comments=True,
        target_accelerator="sm_80",
        cache_dir=tmp_path / "cache",
    )
    assert report.verification.ok, report.verification.format_text()
    assert len(report.verification.warnings) == 0

    st = report.stats
    assert st.param_ranges_added == 2
    assert st.param_aligns_added == 3
    # All 4 upstream `alignment=1` TileTensor vector loads/stores upgraded to align 16
    assert st.mem_aligns_upgraded == 4
    # Both inner-loop `if offset < num_cols:` bounds guards folded directly in IR
    assert st.branches_folded == 2

    ptx = out_ptx.read_text(encoding="utf-8")
    assert ptx.count("ld.global.v4.f32") >= 4
    assert ptx.count("st.global.v4.f32") >= 2
    assert ptx.count("ld.global.f32") == 0
    assert ptx.count("st.global.f32") == 0
    assert ptx.count("ld.global.b8") == 0
    assert ptx.count("st.global.b8") == 0
    int_divs = [
        ln.strip()
        for ln in ptx.splitlines()
        if ln.strip().startswith(("div.s", "div.u", "rem.s", "rem.u"))
    ]
    assert int_divs == []
