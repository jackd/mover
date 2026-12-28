"""Unit, negative-trap, and 3-kernel kill-switch tests for `prove_race_free` (F34)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from mover.desugar import desugar_mojo_source
from mover.divergence import extract_barrier_phases
from mover.ir_lower import lower_llvm_ir
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import verify_file
from mover.prover import ModuleVerifier, ProvenModuleFacts, verify_module

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_desugar_prove_race_free_with_and_without_parens() -> None:
    src = """def k():
    # @prove_race_free
    # @prove_race_free()
    pass
"""
    res = desugar_mojo_source(src)
    assert res.directive_count == 2
    assert res.source.count("prove_race_free()") == 2


def test_ir_lower_strips_prove_race_free_with_zero_assume() -> None:
    ir = """define void @k() {
entry:
  call void @__mover_prove_race_free()
  ret void
}
declare void @__mover_prove_race_free()
"""
    lowered = lower_llvm_ir(ir, ProvenModuleFacts()).ir_text
    assert "@__mover_prove_race_free" not in lowered
    assert "@llvm.assume" not in lowered


def test_extract_barrier_phases_loop_with_and_without_trailing_barrier() -> None:
    ir_with_trailing = (
        "@smem = internal addrspace(3) global [64 x float] zeroinitializer, align 16\n"
        """define ptx_kernel void @loop_ok(i32 %n) {
entry:
  br label %header
header:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %cmp = icmp slt i32 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %p1 = getelementptr inbounds float, ptr addrspace(3) @smem, i32 %tid
  store float 1.0, ptr addrspace(3) %p1, align 4
  call void @llvm.nvvm.barrier0()
  %v = load float, ptr addrspace(3) %p1, align 4
  call void @llvm.nvvm.barrier0()
  %next = add i32 %i, 1
  br label %header
exit:
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier0()
"""
    )
    mod_ok = parse_llvm_ir(ir_with_trailing)
    fn_ok = mod_ok.functions["loop_ok"]
    phases_ok = extract_barrier_phases(fn_ok)
    body_ok = fn_ok.block_map()["body"]
    st_idx = next(
        i for i, inst in enumerate(body_ok.instructions) if "store " in getattr(inst, "raw", "")
    )
    ld_idx = next(
        i for i, inst in enumerate(body_ok.instructions) if "load " in getattr(inst, "raw", "")
    )
    assert phases_ok[("body", st_idx)] != phases_ok[("body", ld_idx)]

    ir_no_trailing = ir_with_trailing.replace(
        "  %v = load float, ptr addrspace(3) %p1, align 4\n  call void @llvm.nvvm.barrier0()",
        "  %v = load float, ptr addrspace(3) %p1, align 4",
    )
    mod_bad = parse_llvm_ir(ir_no_trailing)
    fn_bad = mod_bad.functions["loop_ok"]
    phases_bad = extract_barrier_phases(fn_bad)
    body_bad = fn_bad.block_map()["body"]
    st_idx2 = next(
        i for i, inst in enumerate(body_bad.instructions) if "store " in getattr(inst, "raw", "")
    )
    ld_idx2 = next(
        i for i, inst in enumerate(body_bad.instructions) if "load " in getattr(inst, "raw", "")
    )
    assert phases_bad[("body", st_idx2)] == phases_bad[("body", ld_idx2)]


def test_prover_waw_same_location_race_detected() -> None:
    """Two threads writing smem[0] in the same phase is a WAW race."""
    ir = """@smem = internal addrspace(3) global [64 x float] zeroinitializer, align 16
define ptx_kernel void @waw_race() {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  store float 1.0, ptr addrspace(3) @smem, align 4
  call void @__mover_prove_race_free()
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove_race_free()
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok
    failed = [o for o in report.obligations if o.status == "FAILED"]
    assert len(failed) == 1
    assert "SHARED_MEM_RACE" in failed[0].detail
    ce = failed[0].counterexample
    assert {"tid1", "tid2", "offset"} <= set(ce.keys())
    assert ce["tid1"] != ce["tid2"]
    assert ce["offset"] == 0


def test_prover_guarded_if_diamond_waw_race_detected() -> None:
    """Regression (Fix 1): `if tid < 2: smem[0] = 1.0` must NOT be diamond-collapsed."""
    ir = """@smem = internal addrspace(3) global [64 x float] zeroinitializer, align 16
define ptx_kernel void @guarded_waw_race() {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %cond = icmp ult i32 %tid, 2
  br i1 %cond, label %then, label %join
then:
  store float 1.0, ptr addrspace(3) @smem, align 4
  br label %join
join:
  call void @__mover_prove_race_free()
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove_race_free()
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok, "Expected FAILED [ERROR: SHARED_MEM_RACE] for guarded WAW race"
    failed = [o for o in report.obligations if o.status == "FAILED"]
    assert len(failed) == 1
    assert "SHARED_MEM_RACE" in failed[0].detail
    ce = failed[0].counterexample
    assert ce["tid1"] != ce["tid2"]
    assert ce["tid1"] < 2 and ce["tid2"] < 2
    assert ce["offset"] == 0


def test_prover_cross_branch_if_else_raw_race_detected() -> None:
    """Regression (Fix 1): `if tid < 16: smem[tid]=... else: out=smem[tid-16]` is a RAW race."""
    ir = """@smem = internal addrspace(3) global [64 x float] zeroinitializer, align 16
define ptx_kernel void @cross_branch_raw(ptr %out) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %cond = icmp ult i32 %tid, 16
  br i1 %cond, label %then, label %else
then:
  %p_w = getelementptr inbounds float, ptr addrspace(3) @smem, i32 %tid
  store float 1.0, ptr addrspace(3) %p_w, align 4
  br label %join
else:
  %sub = sub i32 %tid, 16
  %p_r = getelementptr inbounds float, ptr addrspace(3) @smem, i32 %sub
  %v = load float, ptr addrspace(3) %p_r, align 4
  %p_o = getelementptr inbounds float, ptr %out, i32 %tid
  store float %v, ptr %p_o, align 4
  br label %join
join:
  call void @__mover_prove_race_free()
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove_race_free()
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok, "Expected FAILED [ERROR: SHARED_MEM_RACE] for cross-branch RAW race"
    failed = [o for o in report.obligations if o.status == "FAILED"]
    assert len(failed) == 1
    assert "SHARED_MEM_RACE" in failed[0].detail
    assert failed[0].counterexample["tid1"] != failed[0].counterexample["tid2"]


def test_prover_disjoint_guarded_writes_proven_non_vacuously() -> None:
    """Regression (Fix 1): `if tid == 0: smem[0]=1; if tid == 1: smem[1]=2` is PROVEN with W>0."""
    ir = """@smem = internal addrspace(3) global [64 x float] zeroinitializer, align 16
define ptx_kernel void @disjoint_guarded_writes() {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c0 = icmp eq i32 %tid, 0
  br i1 %c0, label %w0, label %after0
w0:
  store float 1.0, ptr addrspace(3) @smem, align 4
  br label %after0
after0:
  %c1 = icmp eq i32 %tid, 1
  br i1 %c1, label %w1, label %after1
w1:
  %p1 = getelementptr inbounds float, ptr addrspace(3) @smem, i32 1
  store float 2.0, ptr addrspace(3) %p1, align 4
  br label %after1
after1:
  call void @__mover_prove_race_free()
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove_race_free()
"""
    mod = parse_llvm_ir(ir)
    verifier = ModuleVerifier(mod)
    report = verifier.verify()
    assert report.ok, report.format_text()
    assert any("prove_race_free" in o.detail and o.status == "PROVEN" for o in report.obligations)
    writes = sum(1 for acc in verifier._fn_smem_accesses if acc.rw == "W")
    assert writes >= 2, f"Expected non-vacuous writes >= 2, got {writes}"


def test_prover_barrierless_loop_iv_indexed_waw_race_detected() -> None:
    """Regression (Fix 2): barrierless `for i in range(n): smem[tid + i] = 1.0` is a WAW race."""
    ir = """@smem = internal addrspace(3) global [256 x float] zeroinitializer, align 16
define ptx_kernel void @barrierless_loop_race(i32 %n) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %header
header:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %cmp = icmp slt i32 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %idx = add i32 %tid, %i
  %p = getelementptr inbounds float, ptr addrspace(3) @smem, i32 %idx
  store float 1.0, ptr addrspace(3) %p, align 4
  %next = add i32 %i, 1
  br label %header
exit:
  call void @__mover_prove_race_free()
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @__mover_prove_race_free()
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok, "Expected FAILED [ERROR: SHARED_MEM_RACE] for barrierless loop IV race"
    failed = [o for o in report.obligations if o.status == "FAILED"]
    assert len(failed) == 1
    assert "SHARED_MEM_RACE" in failed[0].detail
    assert failed[0].counterexample["tid1"] != failed[0].counterexample["tid2"]


def test_prover_synchronized_loop_iv_indexed_write_remains_proven() -> None:
    """Regression (Fix 2): `for i in range(n): smem[tid + i] = 1.0; barrier()` stays PROVEN."""
    ir = """@smem = internal addrspace(3) global [256 x float] zeroinitializer, align 16
define ptx_kernel void @synced_loop_ok(i32 %n) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %header
header:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %cmp = icmp slt i32 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %idx = add i32 %tid, %i
  %p = getelementptr inbounds float, ptr addrspace(3) @smem, i32 %idx
  store float 1.0, ptr addrspace(3) %p, align 4
  call void @llvm.nvvm.barrier0()
  %next = add i32 %i, 1
  br label %header
exit:
  call void @__mover_prove_race_free()
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier0()
declare void @__mover_prove_race_free()
"""
    mod = parse_llvm_ir(ir)
    verifier = ModuleVerifier(mod)
    report = verifier.verify()
    assert report.ok, report.format_text()
    assert any("prove_race_free" in o.detail and o.status == "PROVEN" for o in report.obligations)
    writes = sum(1 for acc in verifier._fn_smem_accesses if acc.rw == "W")
    assert writes >= 1


def test_kill_switch_flash_attention_positive_and_missing_barrier_negatives(
    tmp_path: Path,
) -> None:
    """Kill-switch 1/3: FlashAttention positive + line-130-removed + line-170-removed negatives."""
    src_text = (REPO_ROOT / "benchmarks/max_kernels/max_gpu_flash_attention.mojo").read_text()

    # Inject `# @prove_race_free()` right before the end of the kernel.
    marker_anchor = "    var inv_l = Float32(1.0) / l_i"
    assert marker_anchor in src_text
    pos_text = src_text.replace(
        marker_anchor,
        "    # @prove_race_free()\n" + marker_anchor,
        1,
    )
    pos_file = tmp_path / "flash_attn_race_free_pos.mojo"
    pos_file.write_text(pos_text)

    pos_rep = verify_file(
        pos_file,
        desugar_comments=True,
        target_accelerator="sm_80",
        use_cache=False,
    )
    assert pos_rep.ok, pos_rep.format_text()
    assert any("prove_race_free" in o.detail and o.status == "PROVEN" for o in pos_rep.obligations)

    # Negative 1: remove first barrier() (line 130) -> intra-iteration RAW race.
    assert "        barrier()\n\n        # Verify shared-memory tile bounds" in pos_text
    neg1_text = pos_text.replace(
        "        barrier()\n\n        # Verify shared-memory tile bounds",
        "        # REMOVED BARRIER 1\n\n        # Verify shared-memory tile bounds",
        1,
    )
    neg1_file = tmp_path / "flash_attn_missing_bar1.mojo"
    neg1_file.write_text(neg1_text)
    neg1_rep = verify_file(
        neg1_file,
        desugar_comments=True,
        target_accelerator="sm_80",
        use_cache=False,
    )
    assert not neg1_rep.ok, "Expected RAW race when first barrier() is removed"
    race1 = [
        o for o in neg1_rep.obligations if "SHARED_MEM_RACE" in o.detail and o.status == "FAILED"
    ]
    assert race1, neg1_rep.format_text()
    assert race1[0].counterexample["tid1"] != race1[0].counterexample["tid2"]

    # Negative 2: remove trailing loop barrier() (line 170) -> cross-iteration WAR race.
    assert "        barrier()\n\n    # @prove_race_free()" in pos_text
    neg2_text = pos_text.replace(
        "        barrier()\n\n    # @prove_race_free()",
        "        # REMOVED BARRIER 2\n\n    # @prove_race_free()",
        1,
    )
    neg2_file = tmp_path / "flash_attn_missing_bar2.mojo"
    neg2_file.write_text(neg2_text)
    neg2_rep = verify_file(
        neg2_file,
        desugar_comments=True,
        target_accelerator="sm_80",
        use_cache=False,
    )
    assert not neg2_rep.ok, "Expected cross-iteration WAR race when trailing barrier() is removed"
    race2 = [
        o for o in neg2_rep.obligations if "SHARED_MEM_RACE" in o.detail and o.status == "FAILED"
    ]
    assert race2, neg2_rep.format_text()
    assert race2[0].counterexample["tid1"] != race2[0].counterexample["tid2"]


def test_kill_switch_rmsnorm_and_softmax_block_reductions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kill-switch 2/3 & 3/3: RMSNorm (`block.sum`) and Softmax (`block.max`/`block.sum`).

    Verifies non-vacuously (`writes > 0` actually observed and checked by Z3) and
    within the `< 5 s/kernel` Z3 kill-switch budget.
    """
    orig_prove = ModuleVerifier._prove_race_free
    observed: dict[str, float | int] = {"writes": 0, "accesses": 0, "z3_sec": 0.0}

    def _wrapped_prove(
        self: ModuleVerifier,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        t0 = time.perf_counter()
        res = orig_prove(self, *args, **kwargs)
        observed["z3_sec"] = time.perf_counter() - t0
        inst_phases = kwargs["inst_phases"]
        assert isinstance(inst_phases, dict)
        in_phase = [a for a in self._fn_smem_accesses if id(a.inst) in inst_phases]
        observed["accesses"] = len(in_phase)
        observed["writes"] = sum(1 for a in in_phase if a.rw == "W")
        return res

    monkeypatch.setattr(ModuleVerifier, "_prove_race_free", _wrapped_prove)

    for name, req_anchor, rf_anchor in (
        (
            "max_gpu_rmsnorm.mojo",
            "    # @requires(bdim == block_size)",
            "    var norm_factor = rsqrt(",
        ),
        (
            "max_gpu_softmax.mojo",
            "    # @requires(bdim == block_size)",
            "    var inv_sum = Float32(1.0) / row_sum",
        ),
    ):
        src_text = (REPO_ROOT / "benchmarks/max_kernels" / name).read_text()
        assert req_anchor in src_text and rf_anchor in src_text
        mod_text = src_text.replace(
            req_anchor,
            req_anchor + "\n    # @requires(Int(block_dim.y) == 1 and Int(block_dim.z) == 1)",
            1,
        ).replace(rf_anchor, "    # @prove_race_free()\n" + rf_anchor, 1)
        out_file = tmp_path / f"rf_{name}"
        out_file.write_text(mod_text)

        observed["writes"] = 0
        observed["accesses"] = 0
        observed["z3_sec"] = 0.0
        rep = verify_file(
            out_file,
            desugar_comments=True,
            target_accelerator="sm_80",
            use_cache=False,
        )

        assert rep.ok, f"{name} failed prove_race_free:\n{rep.format_text()}"
        assert any("prove_race_free" in o.detail and o.status == "PROVEN" for o in rep.obligations)
        assert int(observed["writes"]) > 0, (
            f"{name} proved vacuously with writes=0 (accesses={observed['accesses']})"
        )
        assert float(observed["z3_sec"]) < 5.0, (
            f"{name} exceeded 5s Z3 kill-switch: {observed['z3_sec']:.2f}s"
        )
