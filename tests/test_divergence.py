"""Tests for GPU launch-coordinate bounds and static warp-divergence assume lint."""

from __future__ import annotations

from pathlib import Path

from mover.divergence import analyze_divergent_assumes
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import verify_file

FIXTURES = Path(__file__).parent / "fixtures"

NVPTX_SAMPLE_IR = r"""
source_filename = "gpu_kern.mojo"

define void @nvptx_kern(i64 %n) {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %tid64 = zext i32 %tid to i64
  %uniform_ok = icmp sge i64 %n, 0
  call void @__mover_requires(i1 %uniform_ok)
  %in_bounds = icmp slt i64 %tid64, %n
  br i1 %in_bounds, label %then, label %done
then:
  %div_check = icmp sge i64 %tid64, 0
  call void @__mover_prove(i1 %div_check)
  br label %done
done:
  ret void
}
"""


def test_nvptx_intrinsic_triggers_divergent_assume_warning_only_on_divergent_site() -> None:
    mod = parse_llvm_ir(NVPTX_SAMPLE_IR)
    fn = mod.functions["nvptx_kern"]
    warnings = analyze_divergent_assumes(fn)
    # Uniform `requires(n >= 0)` must NOT warn; divergent `prove(tid >= 0)` MUST warn!
    assert len(warnings) == 1
    assert warnings[0].kind == "prove"
    assert "warp-divergent" in warnings[0].reason


def test_gpu_kernel_model_verifies_launch_bounds_and_warns_on_divergent_prove(
    tmp_path: Path,
) -> None:
    report = verify_file(FIXTURES / "gpu_kernel_model.mojo", cache_dir=tmp_path)
    assert report.ok, report.format_text()
    assert report.proven_count >= 1
    assert len(report.axioms) == 1
    assert "GPU hardware guarantees" in report.axioms[0].reason
    assert len(report.warnings) == 1
    assert report.warnings[0].kind == "prove"
    assert "DIVERGENT_ASSUME" in report.format_text()
