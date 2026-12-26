"""Tests for real upstream MAX CPU and GPU kernels (`benchmarks/max_kernels/`).

Covers:
  - Comment desugaring for `# @gpu_launch_bounds(...)` and `# @prove_aligned[A](ptr)`.
  - Zero-dependency (`--comments`) verification and Axiom & Trust Boundary Audit
    of 4 real upstream MAX CPU kernels (`max_rms_norm_cpu`, `max_softmax_step3_cpu`,
    `max_rope_apply_cpu`, `max_gather_checked_cpu`) using `layout.TileTensor`.
  - Zero-axiom standalone CPU `max_swiglu_fused` (`--forbid-axioms --deny-warnings`,
    `# @prove_disjoint_slices(gate, up)`, and `--emit exe` native execution).
  - Phase 2A `mover lower --comments` automatic `alignment=1 -> align 16` upgrades,
    direct branch folding, and div/rem rewrites on CPU x86_64 and all 4 GPU NVPTX `sm_80`
    kernels (`max_rms_norm_gpu_block`, `max_softmax_gpu_block`, `max_rope_gpu`, `max_gather_gpu`).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from mover.desugar import desugar_mojo_source
from mover.pipeline import lower_verified, verify_file

ROOT = Path(__file__).resolve().parents[1]
MAX_BENCH = ROOT / "benchmarks" / "max_kernels"
HAS_MAX = importlib.util.find_spec("max") is not None
HAS_LLVM20 = shutil.which("opt-22") is not None and shutil.which("llc-22") is not None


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


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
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


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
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
    assert report.stats.div_rem_rewrites_applied >= 10

    ir_text = out_ll.read_text(encoding="utf-8")
    assert "__mover_" not in ir_text
    assert "align 16" in ir_text


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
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
    assert len(re.findall(r"\bld\.global(?:\.nc)?\.v4\.(?:b32|f32)\b", ptx)) >= 4
    assert len(re.findall(r"\bst\.global\.v4\.(?:b32|f32)\b", ptx)) >= 2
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


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_max_swiglu_fused_zero_axiom_verify_and_lower_exe(tmp_path: Path) -> None:
    src = MAX_BENCH / "max_swiglu_fused.mojo"
    report = verify_file(
        src,
        desugar_comments=True,
        cache_dir=tmp_path / "cache",
    )
    assert report.ok, report.format_text()
    assert report.failed_count == 0
    assert report.unknown_count == 0
    assert report.proven_count >= 1
    assert report.axioms == []
    assert report.entrypoint_preconditions == []
    assert report.warnings == []
    assert report.policy_violations(forbid_axioms=True, deny_warnings=True) == []
    assert any(
        ob.status == "PROVEN" and "disjoint_slices" in (ob.detail or ob.kind)
        for ob in report.obligations
    )

    # Lower to a native executable (with TRIALS = 1 for fast test execution) and run it.
    fast_src = tmp_path / "max_swiglu_fast.mojo"
    fast_src.write_text(
        src.read_text(encoding="utf-8").replace("comptime TRIALS = 9", "comptime TRIALS = 1"),
        encoding="utf-8",
    )
    exe_path = tmp_path / "max_swiglu_lower"
    low = lower_verified(
        fast_src,
        exe_path,
        emit="exe",
        opt_level=3,
        desugar_comments=True,
        forbid_axioms=True,
        deny_warnings=True,
        cache_dir=tmp_path / "cache",
    )
    assert low.verification.ok, low.verification.format_text()
    assert exe_path.exists()
    proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=True)
    assert proc.stdout.strip().startswith("max_swiglu_fused ")


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_max_gpu_softmax_verify_and_lower_sm80(tmp_path: Path) -> None:
    gpu_src = MAX_BENCH / "max_gpu_softmax.mojo"
    out_ptx = tmp_path / "max_gpu_softmax.ptx"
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
    assert report.stats.mem_aligns_upgraded >= 4
    assert report.stats.branches_folded >= 3

    ptx = out_ptx.read_text(encoding="utf-8")
    assert "ld.global.v4" in ptx
    assert "st.global.v4" in ptx
    assert ptx.count("ld.global.b8") == 0


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_max_gpu_rope_verify_and_lower_sm80(tmp_path: Path) -> None:
    gpu_src = MAX_BENCH / "max_gpu_rope.mojo"
    out_ptx = tmp_path / "max_gpu_rope.ptx"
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
    assert report.stats.mem_aligns_upgraded >= 3
    assert report.stats.branches_folded >= 1

    ptx = out_ptx.read_text(encoding="utf-8")
    assert "ld.global.v4" in ptx
    assert "st.global.v4" in ptx
    assert ptx.count("ld.global.b8") == 0


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_max_gpu_gather_verify_audits_vocab_axiom_and_lower_sm80(tmp_path: Path) -> None:
    gpu_src = MAX_BENCH / "max_gpu_gather.mojo"
    out_ptx = tmp_path / "max_gpu_gather.ptx"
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
    assert any(
        "vocab" in ax.reason.lower() or "token" in ax.reason.lower()
        for ax in report.verification.axioms
    )
    assert report.stats.mem_aligns_upgraded >= 2
    assert report.stats.branches_folded >= 2

    ptx = out_ptx.read_text(encoding="utf-8")
    assert "ld.global.v4" in ptx
    assert "st.global.v4" in ptx
    assert ptx.count("ld.global.b8") == 0


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_phase4_max_gpu_quant_matmul_verify_and_lower_sm80(tmp_path: Path) -> None:
    gpu_src = MAX_BENCH / "max_gpu_quant_matmul.mojo"
    out_ptx = tmp_path / "max_gpu_quant_matmul.ptx"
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
    assert report.verification.proven_count >= 9
    assert report.stats.div_rem_rewrites_applied >= 3
    assert report.stats.mem_aligns_upgraded >= 3

    ptx = out_ptx.read_text(encoding="utf-8")
    assert ".entry" in ptx
    assert "div.s64" not in ptx
    assert "rem.s64" not in ptx
    assert re.search(r"\bld\.global(?:\.nc)?\.v4\.(?:b32|f32)\b", ptx) is not None


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_phase4_max_gpu_moe_routing_verify_audits_axiom_and_lower_sm80(tmp_path: Path) -> None:
    gpu_src = MAX_BENCH / "max_gpu_moe_routing.mojo"
    out_ptx = tmp_path / "max_gpu_moe_routing.ptx"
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
    assert any("expert" in ax.reason.lower() for ax in report.verification.axioms)
    assert report.stats.mem_aligns_upgraded >= 3
    assert report.stats.branches_folded >= 2

    ptx = out_ptx.read_text(encoding="utf-8")
    assert ".entry" in ptx
    assert "ld.global.v4" in ptx
    assert "st.global.v4" in ptx
    assert ptx.count("ld.global.b8") == 0


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_phase4_max_gpu_flash_attention_verify_and_lower_sm80(tmp_path: Path) -> None:
    gpu_src = MAX_BENCH / "max_gpu_flash_attention.mojo"
    out_ptx = tmp_path / "max_gpu_flash_attention.ptx"
    report = lower_verified(
        gpu_src,
        out_ptx,
        emit="asm",
        opt_level=3,
        desugar_comments=True,
        target_accelerator="sm_80",
        loop_unroll="disable",
        cache_dir=tmp_path / "cache",
    )
    assert report.verification.ok, report.verification.format_text()
    assert len(report.verification.warnings) == 0
    assert report.verification.proven_count >= 7
    assert report.stats.loop_unroll_hints_added >= 1
    assert report.stats.mem_aligns_upgraded >= 4

    ptx = out_ptx.read_text(encoding="utf-8")
    assert ".entry" in ptx
    assert "ld.shared.v4" in ptx or "st.shared.v4" in ptx


def test_addrspace3_alignment_and_offset_preserved_across_generic_cast() -> None:
    """Sound `ptr addrspace(3)` window-base model preserves alignment and fails when unaligned."""
    from mover.llvm_parser import parse_llvm_ir
    from mover.prover import verify_module

    aligned_ir = """
@smem_tile = internal addrspace(3) global [256 x float] undef, align 16

declare void @__mover_prove_aligned(ptr, i64)

define void @smem_swizzle_ok(i64 %row) {
entry:
  %swz = xor i64 %row, 3
  %elem = shl i64 %swz, 2
  %p3 = getelementptr inbounds float, ptr addrspace(3) @smem_tile, i64 %elem
  %p0 = addrspacecast ptr addrspace(3) %p3 to ptr
  call void @__mover_prove_aligned(ptr %p0, i64 16)
  ret void
}
"""
    mod_ok = parse_llvm_ir(aligned_ir, target_source="smem_ok.mojo")
    rep_ok = verify_module(mod_ok)
    assert rep_ok.ok, rep_ok.format_text()
    assert rep_ok.proven_count == 1
    assert rep_ok.failed_count == 0

    unaligned_ir = """
@smem_tile = internal addrspace(3) global [256 x float] undef, align 16

declare void @__mover_prove_aligned(ptr, i64)

define void @smem_swizzle_bad(i64 %row) {
entry:
  %elem = add i64 %row, 1
  %p3 = getelementptr inbounds float, ptr addrspace(3) @smem_tile, i64 %elem
  %p0 = addrspacecast ptr addrspace(3) %p3 to ptr
  call void @__mover_prove_aligned(ptr %p0, i64 16)
  ret void
}
"""
    mod_bad = parse_llvm_ir(unaligned_ir, target_source="smem_bad.mojo")
    rep_bad = verify_module(mod_bad)
    assert not rep_bad.ok
    assert rep_bad.failed_count == 1


def test_addrspace3_strictly_disjoint_from_addrspace1() -> None:
    """`ptr addrspace(3)` and `ptr addrspace(1)` are strictly disjoint and never equated."""
    from mover.llvm_parser import parse_llvm_ir
    from mover.prover import verify_module

    disjoint_ir = """
@smem_buf = internal addrspace(3) global [64 x float] undef, align 16

declare void @__mover_prove_disjoint(ptr, ptr)

define void @check_disjoint(ptr addrspace(1) %gmem, ptr addrspace(3) %smem_arg) {
entry:
  %g0 = addrspacecast ptr addrspace(1) %gmem to ptr
  %s0 = addrspacecast ptr addrspace(3) %smem_arg to ptr
  %sg = addrspacecast ptr addrspace(3) @smem_buf to ptr
  call void @__mover_prove_disjoint(ptr %g0, ptr %s0)
  call void @__mover_prove_disjoint(ptr %g0, ptr %sg)
  ret void
}
"""
    mod_dis = parse_llvm_ir(disjoint_ir, target_source="smem_disjoint.mojo")
    rep_dis = verify_module(mod_dis)
    assert rep_dis.ok, rep_dis.format_text()
    assert rep_dis.proven_count == 2
    assert rep_dis.failed_count == 0

    # Soundness check: cross-space `addrspacecast ptr addrspace(3) -> ptr addrspace(1)` must NOT
    # propagate alignment or equate addresses across disjoint hardware address spaces.
    cross_ir = """
@smem_buf = internal addrspace(3) global [64 x float] undef, align 16

declare void @__mover_prove_aligned(ptr, i64)

define void @check_cross_space_unsound_cast() {
entry:
  %bad_g = addrspacecast ptr addrspace(3) @smem_buf to ptr addrspace(1)
  %bad_0 = addrspacecast ptr addrspace(1) %bad_g to ptr
  call void @__mover_prove_aligned(ptr %bad_0, i64 16)
  ret void
}
"""
    mod_cross = parse_llvm_ir(cross_ir, target_source="smem_cross.mojo")
    rep_cross = verify_module(mod_cross)
    assert not rep_cross.ok
    assert rep_cross.failed_count == 1


def test_addrspace3_shared_global_not_disjoint_from_generic_ptr() -> None:
    """Soundness: generic `ptr` (addrspace 0) helper param may alias `addrspace(3)` `@smem`."""
    from mover.llvm_parser import parse_llvm_ir
    from mover.prover import verify_module

    ir = """
@smem = internal addrspace(3) global [64 x float] undef, align 16

declare void @__mover_prove_disjoint(ptr, ptr)

define void @helper(ptr %p) {
entry:
  %s = addrspacecast ptr addrspace(3) @smem to ptr
  call void @__mover_prove_disjoint(ptr %p, ptr %s)
  ret void
}
"""
    mod = parse_llvm_ir(ir, target_source="helper.mojo")
    rep = verify_module(mod)
    assert not rep.ok
    assert rep.failed_count == 1
