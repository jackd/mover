"""Unit and end-to-end tests for Phase 2A verified LLVM IR lowering (`src/mover/ir_lower.py`).

Tests all three empirically isolated compiler gaps from ADR-0006:
  1. Pure `@no_inline` helper `memory(none)` preservation + caller DCE & LICM.
  2. Automatic per-instruction `align 4 -> align 16` promotion -> NVPTX `ld/st.global.v4.b32`
     without manual `prove_aligned[16]` annotations.
  3. Direct constant branch folding on proven inner-loop bounds checks without
     divergent `@llvm.assume` calls, plus negative soundness controls.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from mover.cli import main as cli_main
from mover.ir_lower import (
    downgrade_llvm_ir_for_opt20,
    lower_llvm_ir,
    optimize_llvm_ir,
    verify_llvm_ir_syntax,
)
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import lower_verified
from mover.prover import verify_module

FIXTURES = Path(__file__).parent / "fixtures"
HAS_LLVM20 = shutil.which("opt-20") is not None and shutil.which("llc-20") is not None


def test_downgrade_llvm_ir_for_opt20() -> None:
    raw = (
        "define void @f(ptr captures(none) nocreateundeforpoison %p) {\n"
        "  call void @llvm.lifetime.start.p0(ptr %p)\n"
        "  call void @llvm.lifetime.end.p0(ptr %p)\n"
        "  ret void\n"
        "}\n"
        "declare void @llvm.lifetime.start.p0(ptr nocapture)\n"
        "declare void @llvm.lifetime.end.p0(ptr nocapture)\n"
    )
    out = downgrade_llvm_ir_for_opt20(raw)
    assert "nocreateundeforpoison" not in out
    assert "captures(none)" not in out
    assert "nocapture" in out
    assert "call void @llvm.lifetime.start.p0(i64 -1, ptr %p)" in out
    assert "call void @llvm.lifetime.end.p0(i64 -1, ptr %p)" in out
    assert "declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)" in out
    if HAS_LLVM20:
        verify_llvm_ir_syntax(out)


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_lower_unit_pure_helper_and_divergent_suppression() -> None:
    ir = """\
source_filename = "unit.mojo"

define dso_local i64 @pure_half(i64 noundef %0) #0 {
  %2 = icmp sge i64 %0, 0
  call void @__mover_requires(i1 %2)
  %3 = sdiv i64 %0, 2
  ret i64 %3
}

define dso_local void @gpu_div_kernel(ptr %0, i64 %1) {
  call void @__mover_requires_aligned(ptr %0, i64 16)
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %4 = zext i32 %3 to i64
  %5 = icmp sge i64 %4, 0
  call void @__mover_prove(i1 %5)
  %6 = load <4 x float>, ptr %0, align 4
  store <4 x float> %6, ptr %0, align 4
  ret void
}

declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_requires_aligned(ptr, i64)
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()

attributes #0 = { noinline }
"""
    mod = parse_llvm_ir(ir)
    rep = verify_module(mod, collect_facts=True)
    assert rep.ok
    assert rep.proven_facts is not None

    lowered = lower_llvm_ir(ir, rep.proven_facts)
    verify_llvm_ir_syntax(lowered.ir_text)
    assert lowered.stats.pure_fn_assumes_stripped == 1
    assert lowered.stats.divergent_assumes_suppressed == 1
    assert lowered.stats.param_ranges_added == 1
    assert lowered.stats.param_aligns_added == 1
    assert lowered.stats.mem_aligns_upgraded == 2
    assert "__mover_" not in lowered.ir_text

    opt_ir = optimize_llvm_ir(lowered.ir_text, opt_level=3)
    m_pure = re.search(
        r"(; Function Attrs:[^\n]*\n)?define[^\n]*@pure_half\([^\n]*\{.*?\n\}", opt_ir, re.S
    )
    assert m_pure is not None
    assert "memory(none)" in m_pure.group(0)
    assert "@llvm.assume" not in m_pure.group(0)
    assert "lshr i64 %0, 1" in m_pure.group(0)


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_e2e_phase2_pure_helper_preserves_memory_none_dce_licm(tmp_path: Path) -> None:
    out_ll = tmp_path / "pure_helper.ll"
    report = lower_verified(
        FIXTURES / "phase2_pure_helper.mojo",
        out_ll,
        emit="llvm",
        opt_level=3,
        cache_dir=tmp_path / "cache",
    )
    assert report.verification.ok
    assert report.stats.pure_fn_assumes_stripped >= 2
    assert report.stats.param_ranges_added >= 3
    assert report.stats.return_ranges_added >= 1
    assert out_ll.exists()

    opt_ir = out_ll.read_text(encoding="utf-8")

    # 1) pure_div4 retains memory(none), zero @llvm.assume, and compiles x // 4 -> lshr 2!
    m_div4 = re.search(
        r"; Function Attrs:[^\n]*\ndefine[^\n]*@pure_div4\([^\n]*\{.*?\n\}", opt_ir, re.S
    )
    assert m_div4 is not None
    div4_ir = m_div4.group(0)
    assert "memory(none)" in div4_ir
    assert "@llvm.assume" not in div4_ir
    assert "lshr i64 %0, 2" in div4_ir
    assert "sdiv" not in div4_ir

    # 2) caller_dce eliminates the dead call to @pure_div4 completely!
    m_dce = re.search(
        r"; Function Attrs:[^\n]*\ndefine[^\n]*@caller_dce\([^\n]*\{.*?\n\}", opt_ir, re.S
    )
    assert m_dce is not None
    dce_ir = m_dce.group(0)
    assert "memory(none)" in dce_ir
    assert "@pure_div4" not in dce_ir

    # 3) caller_licm hoists @pure_div4 out of the loop and collapses the sum to `mul`!
    m_licm = re.search(
        r"; Function Attrs:[^\n]*\ndefine[^\n]*@caller_licm\([^\n]*\{.*?\n\}", opt_ir, re.S
    )
    assert m_licm is not None
    licm_ir = m_licm.group(0)
    assert "memory(none)" in licm_ir
    assert "mul i64" in licm_ir
    assert "br label %.lr.ph" not in licm_ir


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_e2e_phase2_gpu_auto_align16_and_branch_fold(tmp_path: Path) -> None:
    out_ptx = tmp_path / "gpu_lowered.ptx"
    report = lower_verified(
        FIXTURES / "phase2_gpu_kernels.mojo",
        out_ptx,
        emit="asm",
        opt_level=3,
        target_accelerator="sm_80",
        cache_dir=tmp_path / "cache",
    )
    assert report.verification.ok
    assert not report.verification.warnings
    assert report.stats.mem_aligns_upgraded == 2
    assert report.stats.branches_folded == 1
    assert len(report.output_paths) == 3

    by_slug = {p.name: p.read_text(encoding="utf-8") for p in report.output_paths}
    align_ptx = next(v for k, v in by_slug.items() if "gpu_auto_ali" in k)
    bounds_ptx = next(v for k, v in by_slug.items() if "gpu_auto_bou" in k)
    unproven_ptx = next(v for k, v in by_slug.items() if "gpu_unproven" in k)

    # Gap 2: Automatic 128-bit vector load/store WITHOUT any manual `prove_aligned[16]`!
    assert "ld.global.v4." in align_ptx
    assert "st.global.v4." in align_ptx
    assert "ld.global.f32" not in align_ptx
    assert "st.global.f32" not in align_ptx

    # Gap 3: Direct bounds-check elimination WITHOUT any `prove(...)` or divergent `@llvm.assume`!
    assert not re.search(r"ld\.param\.[^\n]*_param_5", bounds_ptx)  # `cap_arg` is never loaded!
    assert "setp.ge.s64" not in bounds_ptx

    # Soundness negative control: unproven bounds check MUST remain intact!
    assert re.search(r"ld\.param\.[^\n]*_param_5", unproven_ptx)
    assert "setp.lt.s64" in unproven_ptx
    assert "setp.ge.s64" in unproven_ptx


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_e2e_lower_refuses_failed_verification(tmp_path: Path) -> None:
    out_ll = tmp_path / "should_not_exist.ll"
    rc = cli_main(["lower", str(FIXTURES / "bug_missing_guard.mojo"), "-o", str(out_ll)])
    assert rc == 1
    assert not out_ll.exists()
