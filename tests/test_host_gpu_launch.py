"""Phase 5 M3 (F22): End-to-End Host->GPU Launch Contract Verification tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import lower_verified, verify_file
from mover.prover import verify_module

REPO_ROOT = Path(__file__).resolve().parent.parent
MOJO_INC = REPO_ROOT / "mojo"
HOST_LAUNCH_KERNEL = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm_host_launch.mojo"
CPU_SPMD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "gpu_kernel_model.mojo"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["uv", "run", "mover", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_max_gpu_rmsnorm_host_launch_zero_axioms_zero_entrypoints() -> None:
    """F22 flagship: end-to-end MAX GPU RMSNorm passes with 0 axioms, 0 entrypoints, 0 warnings."""
    proc = _run_cli(
        "verify",
        str(HOST_LAUNCH_KERNEL),
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["summary"]["failed"] == 0
    assert data["summary"]["unknown"] == 0
    assert data["summary"]["proven"] >= 9
    assert data["axioms"] == []
    assert data["entrypoint_preconditions"] == []
    assert data["warnings"] == []
    assert data["policy_violations"] == []

    kinds = {ob["kind"] for ob in data["obligations"]}
    assert "call_requires" in kinds
    assert all(ob["status"] == "PROVEN" for ob in data["obligations"])


def test_max_gpu_rmsnorm_host_launch_lowers_ptx_cleanly(tmp_path: Path) -> None:
    """F22 + Phase 2A: zero-axiom host->GPU RMSNorm folds bounds guards & upgrades align 16."""
    out_ptx = tmp_path / "rmsnorm_host_launch.ptx"
    res = lower_verified(
        HOST_LAUNCH_KERNEL,
        output=out_ptx,
        emit="asm",
        desugar_comments=True,
        target_accelerator="sm_80",
        forbid_axioms=True,
        deny_warnings=True,
    )
    assert res.verification.ok
    assert res.verification.axioms == []
    assert res.verification.entrypoint_preconditions == []
    assert res.verification.warnings == []
    assert res.stats.branches_folded >= 2
    assert res.stats.mem_aligns_upgraded >= 4
    assert out_ptx.exists()


def test_host_gpu_launch_2d_3d_dynamic_dims(tmp_path: Path) -> None:
    """F22: 2D/3D dynamic grid_dim and block_dim launch contracts verify with 0 axioms."""
    src = tmp_path / "launch_2d_3d.mojo"
    src.write_text(
        """from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def kernel_2d(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    rows: Int64,
    cols: Int64,
    scale: Float32,
):
    # @requires(rows > 0 and rows <= 4096 and cols > 0 and cols <= 4096)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](in_ptr)
    # @requires_disjoint(out_ptr, in_ptr)
    # @requires_positive(scale)
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var bx = Int(block_dim.x)
    var by = Int(block_dim.y)
    var gx = Int(grid_dim.x)
    var gy = Int(grid_dim.y)
    var rx = Int(block_idx.x)
    var ry = Int(block_idx.y)
    # @requires(bx == 16 and by == 8)
    # @requires(gx == Int(rows) and gy == 2)
    # @prove(bx * by == 128)
    # @prove(rx >= 0 and rx < Int(rows) and ry >= 0 and ry < 2)
    var idx = rx * Int(cols) + tx
    if idx < Int(rows * cols):
        out_ptr[idx] = in_ptr[idx] * scale


@no_inline
def launch_dynamic(rows: Int64, cols: Int64) raises:
    # @requires(rows > 0 and rows <= 4096 and cols > 0 and cols <= 4096)
    with DeviceContext() as ctx:
        var n = Int(rows * cols)
        var d_in = ctx.enqueue_create_buffer[DType.float32](n)
        var d_out = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[kernel_2d](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            rows,
            cols,
            Float32(2.0),
            grid_dim=(Int(rows), 2, 1),
            block_dim=(16, 8, 1),
        )
        ctx.synchronize()


def main() raises:
    launch_dynamic(64, 128)
"""
    )
    report = verify_file(
        src,
        desugar_comments=True,
        target_accelerator="sm_80",
    )
    assert report.ok, f"obligations: {report.obligations}"
    assert report.axioms == []
    assert not any(ep.function == "kernel_2d" for ep in report.entrypoint_preconditions)
    assert report.warnings == []
    assert any(ob.kind == "call_requires" and ob.status == "PROVEN" for ob in report.obligations)


def _make_mutated_rmsnorm(tmp_path: Path, name: str, old: str, new: str) -> Path:
    text = HOST_LAUNCH_KERNEL.read_text()
    assert old in text, f"pattern not found: {old!r}"
    out = tmp_path / f"{name}.mojo"
    out.write_text(text.replace(old, new, 1))
    return out


def test_host_gpu_launch_negative_wrong_block_dim(tmp_path: Path) -> None:
    """Negative: wrong block_dim=128 violates `# @requires(bdim == block_size)`."""
    bad = _make_mutated_rmsnorm(tmp_path, "bad_bdim", "block_dim=256,", "block_dim=128,")
    report = verify_file(bad, desugar_comments=True, target_accelerator="sm_80")
    assert not report.ok
    failed = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert failed
    assert any(
        ob.kind == "call_requires" and ob.counterexample.get("block_dim.x") == 128 for ob in failed
    ), f"expected block_dim.x=128 counterexample, got: {failed}"


def test_host_gpu_launch_negative_odd_cols(tmp_path: Path) -> None:
    """Negative: odd cols=4095 violates `num_cols % (block_size * simd_width) == 0`."""
    bad = _make_mutated_rmsnorm(
        tmp_path, "bad_cols", "var cols: Int64 = 4096", "var cols: Int64 = 4095"
    )
    report = verify_file(bad, desugar_comments=True, target_accelerator="sm_80")
    assert not report.ok
    failed = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert failed
    assert any(
        ob.kind == "call_requires" and ob.counterexample.get("num_cols_arg") == 4095
        for ob in failed
    ), f"expected num_cols_arg=4095 counterexample, got: {failed}"


def test_host_gpu_launch_negative_aliased_buffers(tmp_path: Path) -> None:
    """Negative: passing d_out for both out_ptr and in_ptr violates requires_disjoint."""
    bad = _make_mutated_rmsnorm(
        tmp_path,
        "bad_alias",
        "        ctx.enqueue_function[max_rms_norm_gpu_block](\n"
        "            d_out.unsafe_ptr(),\n"
        "            d_in.unsafe_ptr(),",
        "        var p_alias = d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()\n"
        "        ctx.enqueue_function[max_rms_norm_gpu_block](\n"
        "            p_alias,\n"
        "            p_alias,",
    )
    report = verify_file(bad, desugar_comments=True, target_accelerator="sm_80")
    assert not report.ok
    failed = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert any(
        ob.kind == "call_requires" and "requires_disjoint" in (ob.callee_snippet or "")
        for ob in failed
    ), f"expected requires_disjoint failure, got: {failed}"


def test_host_gpu_launch_negative_misaligned_buffer_offset(tmp_path: Path) -> None:
    """Negative: passing d_out.unsafe_ptr() + 1 violates requires_aligned[16](out_ptr)."""
    bad = _make_mutated_rmsnorm(
        tmp_path,
        "bad_align",
        "d_out.unsafe_ptr(),\n            d_in.unsafe_ptr(),",
        "d_out.unsafe_ptr() + 1,\n            d_in.unsafe_ptr(),",
    )
    report = verify_file(bad, desugar_comments=True, target_accelerator="sm_80")
    assert not report.ok
    failed = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert any(
        ob.kind == "call_requires" and "requires_aligned[16](out_ptr)" in (ob.callee_snippet or "")
        for ob in failed
    ), f"expected requires_aligned failure, got: {failed}"


def test_host_gpu_launch_negative_invalid_float_eps(tmp_path: Path) -> None:
    """Negative: passing eps = Float32(-1.0) violates `# @requires_positive(eps)`."""
    bad = _make_mutated_rmsnorm(tmp_path, "bad_eps", "Float32(1e-5),", "Float32(-1.0),")
    report = verify_file(bad, desugar_comments=True, target_accelerator="sm_80")
    assert not report.ok
    failed = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert any(ob.kind == "call_requires" and "requires_positive" in ob.detail for ob in failed), (
        f"expected requires_positive failure, got: {failed}"
    )


def test_host_gpu_launch_negative_hw_block_dim_overflow(tmp_path: Path) -> None:
    """Negative: block_dim=2048 (> 1024) fails hardware launch-dim bounds check."""
    bad = _make_mutated_rmsnorm(tmp_path, "bad_hw_bdim", "block_dim=256,", "block_dim=2048,")
    report = verify_file(bad, desugar_comments=True, target_accelerator="sm_80")
    assert not report.ok
    failed = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert any(
        ob.kind == "call_requires"
        and "hardware grid/block dim bounds" in ob.detail
        and ob.counterexample.get("block_dim.x") == 2048
        for ob in failed
    ), f"expected hw block_dim.x=2048 failure, got: {failed}"


def test_host_gpu_launch_negative_hw_block_dim_zero(tmp_path: Path) -> None:
    """Negative: block_dim=0 (< 1) fails hardware launch-dim bounds check."""
    bad = _make_mutated_rmsnorm(tmp_path, "bad_hw_zero", "block_dim=256,", "block_dim=0,")
    report = verify_file(bad, desugar_comments=True, target_accelerator="sm_80")
    assert not report.ok
    failed = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert any(
        ob.kind == "call_requires"
        and "hardware grid/block dim bounds" in ob.detail
        and ob.counterexample.get("block_dim.x") == 0
        for ob in failed
    ), f"expected hw block_dim.x=0 failure, got: {failed}"


def test_cpu_spmd_gpu_launch_bounds_preserved() -> None:
    """Preservation: existing CPU-simulated SPMD fixture still verifies identically."""
    report = verify_file(CPU_SPMD_FIXTURE, include_dirs=[MOJO_INC])
    assert report.ok
    assert len(report.axioms) >= 1
    assert any("GPU hardware guarantees" in ax.reason for ax in report.axioms)


def test_soundness_half_diamond_phi_havoc_on_collapse() -> None:
    """Regression (Finding 1): half-diamond PhiInst at join must be havoced, not bound to entry."""
    ir = """\
declare void @__mover_prove(i1)
declare void @some_runtime_print()

define void @main(i1 %cond) {
entry:
  br i1 %cond, label %then, label %join
then:
  call void @some_runtime_print()
  br label %join
join:
  %x = phi i64 [ 16, %entry ], [ 0, %then ]
  %ok = icmp eq i64 %x, 16
  call void @__mover_prove(i1 %ok)
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok
    assert any(ob.status == "FAILED" for ob in report.obligations)


def test_soundness_collapsed_diamond_local_slot_store_invalidated() -> None:
    """Regression (Finding 2a): store to slot inside collapsed diamond must invalidate slot."""
    ir = """\
declare void @__mover_prove(i1)
declare void @some_runtime_print()

define void @main(i1 %cond, ptr %p16) {
entry:
  %slot = alloca ptr, align 8
  %a = ptrtoint ptr %p16 to i64
  %rem = and i64 %a, 15
  %is16 = icmp eq i64 %rem, 0
  br i1 %is16, label %aligned, label %done
aligned:
  store ptr %p16, ptr %slot
  br i1 %cond, label %then, label %join
then:
  call void @some_runtime_print()
  %bad = getelementptr i8, ptr %p16, i64 1
  store ptr %bad, ptr %slot
  br label %join
join:
  %loaded = load ptr, ptr %slot
  %la = ptrtoint ptr %loaded to i64
  %lrem = and i64 %la, 15
  %ok = icmp eq i64 %lrem, 0
  call void @__mover_prove(i1 %ok)
  br label %done
done:
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok
    assert any(ob.status == "FAILED" for ob in report.obligations)


def test_soundness_collapsed_diamond_gep_slot_store_invalidated() -> None:
    """Regression (Finding 2a-gep): store via GEP derived inside collapsed diamond clears slot."""
    ir = """\
declare void @__mover_prove(i1)
declare void @some_runtime_print()

define void @main(i1 %cond, ptr %p16) {
entry:
  %slot = alloca ptr, align 8
  %a = ptrtoint ptr %p16 to i64
  %rem = and i64 %a, 15
  %is16 = icmp eq i64 %rem, 0
  br i1 %is16, label %aligned, label %done
aligned:
  store ptr %p16, ptr %slot
  br i1 %cond, label %then, label %join
then:
  call void @some_runtime_print()
  %alias = getelementptr i8, ptr %slot, i64 0
  %bad = getelementptr i8, ptr %p16, i64 1
  store ptr %bad, ptr %alias
  br label %join
join:
  %loaded = load ptr, ptr %slot
  %la = ptrtoint ptr %loaded to i64
  %lrem = and i64 %la, 15
  %ok = icmp eq i64 %lrem, 0
  call void @__mover_prove(i1 %ok)
  br label %done
done:
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok
    assert any(ob.status == "FAILED" for ob in report.obligations)


def test_soundness_llvm_memcpy_memset_invalidates_local_slot_stores() -> None:
    """Regression (Finding 2b): llvm.memset / llvm.memcpy writing to a slot invalidates it."""
    ir_memset = """\
declare void @__mover_prove(i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

define void @main(ptr %p16) {
entry:
  %slot = alloca ptr, align 8
  %a = ptrtoint ptr %p16 to i64
  %rem = and i64 %a, 15
  %is16 = icmp eq i64 %rem, 0
  br i1 %is16, label %aligned, label %done
aligned:
  store ptr %p16, ptr %slot
  call void @llvm.memset.p0.i64(ptr %slot, i8 1, i64 8, i1 false)
  %loaded = load ptr, ptr %slot
  %la = ptrtoint ptr %loaded to i64
  %lrem = and i64 %la, 15
  %ok = icmp eq i64 %lrem, 0
  call void @__mover_prove(i1 %ok)
  br label %done
done:
  ret void
}
"""
    rep_memset = verify_module(parse_llvm_ir(ir_memset))
    assert not rep_memset.ok
    assert any(ob.status == "FAILED" for ob in rep_memset.obligations)

    ir_memcpy = """\
declare void @__mover_prove(i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

define void @main(ptr %p16, ptr %src) {
entry:
  %slot = alloca ptr, align 8
  %a = ptrtoint ptr %p16 to i64
  %rem = and i64 %a, 15
  %is16 = icmp eq i64 %rem, 0
  br i1 %is16, label %aligned, label %done
aligned:
  store ptr %p16, ptr %slot
  %alias = getelementptr i8, ptr %slot, i64 0
  call void @llvm.memcpy.p0.p0.i64(ptr %alias, ptr %src, i64 8, i1 false)
  %loaded = load ptr, ptr %slot
  %la = ptrtoint ptr %loaded to i64
  %lrem = and i64 %la, 15
  %ok = icmp eq i64 %lrem, 0
  call void @__mover_prove(i1 %ok)
  br label %done
done:
  ret void
}
"""
    rep_memcpy = verify_module(parse_llvm_ir(ir_memcpy))
    assert not rep_memcpy.ok
    assert any(ob.status == "FAILED" for ob in rep_memcpy.obligations)


def test_soundness_summarized_helper_invalidates_local_slot_stores() -> None:
    """Regression (Finding 2c): summarized user helper taking ptr arg invalidates slot store."""
    ir = """\
declare void @__mover_prove(i1)

define void @clobber_slot(ptr %dst, ptr %val) {
entry:
  store ptr %val, ptr %dst
  ret void
}

define void @main(ptr %p16, ptr %unaligned) {
entry:
  %slot = alloca ptr, align 8
  %a = ptrtoint ptr %p16 to i64
  %rem = and i64 %a, 15
  %is16 = icmp eq i64 %rem, 0
  br i1 %is16, label %aligned, label %done
aligned:
  store ptr %p16, ptr %slot
  call void @clobber_slot(ptr %slot, ptr %unaligned)
  %loaded = load ptr, ptr %slot
  %la = ptrtoint ptr %loaded to i64
  %lrem = and i64 %la, 15
  %ok = icmp eq i64 %lrem, 0
  call void @__mover_prove(i1 %ok)
  br label %done
done:
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok
    assert any(ob.status == "FAILED" for ob in report.obligations)


def test_soundness_straightline_stack_allocation_aliased_store_mojo(tmp_path: Path) -> None:
    """Regression: real Mojo stack_allocation arr[0]=p16; arr[idx]=unaligned must FAIL."""
    src = tmp_path / "stack_arr_clobber.mojo"
    src.write_text(
        """from std.memory import Pointer, stack_allocation
from mover import prove_aligned


@no_inline
def stack_arr_clobber(
    p16: Pointer[Float32, MutAnyOrigin],
    unaligned: Pointer[Float32, MutAnyOrigin],
    idx: Int,
):
    if Int(p16) % 16 == 0 and idx == 0:
        var arr = stack_allocation[2, Pointer[Float32, MutAnyOrigin]]()
        arr[0] = p16
        arr[idx] = unaligned
        prove_aligned[16](arr[0])


def main():
    var buf = List[Float32](length=16, fill=1.0)
    var p = buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    stack_arr_clobber(p, p.unsafe_offset(1), 0)
""",
        encoding="utf-8",
    )
    report = verify_file(src, include_dirs=[MOJO_INC])
    assert not report.ok
    assert any(ob.status == "FAILED" for ob in report.obligations)


def test_soundness_straightline_aliased_store_ir() -> None:
    """Regression: straight-line bitcast/addrspacecast/gep0/atomic stores invalidate aliases."""
    cases = [
        (
            "bitcast",
            """\
  %slot = alloca ptr, align 8
  store ptr %p16, ptr %slot, align 8
  %alias = bitcast ptr %slot to ptr
  store ptr %unaligned, ptr %alias, align 8
  %loaded = load ptr, ptr %slot, align 8""",
        ),
        (
            "addrspacecast_as0",
            """\
  %slot = alloca ptr, align 8
  store ptr %p16, ptr %slot, align 8
  %alias = addrspacecast ptr %slot to ptr addrspace(0)
  store ptr %unaligned, ptr %alias, align 8
  %loaded = load ptr, ptr %slot, align 8""",
        ),
        (
            "addrspacecast_as5",
            """\
  %slot = alloca ptr, align 8
  store ptr %p16, ptr %slot, align 8
  %alias = addrspacecast ptr %slot to ptr addrspace(5)
  store ptr %unaligned, ptr addrspace(5) %alias, align 8
  %loaded = load ptr, ptr %slot, align 8""",
        ),
        (
            "gep0_i8",
            """\
  %slot = alloca ptr, align 8
  store ptr %p16, ptr %slot, align 8
  %alias = getelementptr i8, ptr %slot, i64 0
  store ptr %unaligned, ptr %alias, align 8
  %loaded = load ptr, ptr %slot, align 8""",
        ),
        (
            "gep0_0_array",
            """\
  %slot = alloca [2 x ptr], align 8
  store ptr %p16, ptr %slot, align 8
  %alias = getelementptr inbounds [2 x ptr], ptr %slot, i64 0, i64 0
  store ptr %unaligned, ptr %alias, align 8
  %loaded = load ptr, ptr %slot, align 8""",
        ),
        (
            "atomic_store",
            """\
  %slot = alloca ptr, align 8
  store ptr %p16, ptr %slot, align 8
  store atomic ptr %unaligned, ptr %slot seq_cst, align 8
  %loaded = load ptr, ptr %slot, align 8""",
        ),
        (
            "atomicrmw",
            """\
  %slot = alloca ptr, align 8
  store ptr %p16, ptr %slot, align 8
  %old = atomicrmw xchg ptr %slot, i64 1 seq_cst, align 8
  %loaded = load ptr, ptr %slot, align 8""",
        ),
    ]
    for name, body in cases:
        ir = f"""\
declare void @__mover_prove(i1)

define void @main(ptr %p16, ptr %unaligned) {{
entry:
  %a = ptrtoint ptr %p16 to i64
  %rem = and i64 %a, 15
  %is16 = icmp eq i64 %rem, 0
  br i1 %is16, label %aligned, label %done
aligned:
{body}
  %la = ptrtoint ptr %loaded to i64
  %lrem = and i64 %la, 15
  %ok = icmp eq i64 %lrem, 0
  call void @__mover_prove(i1 %ok)
  br label %done
done:
  ret void
}}
"""
        report = verify_module(parse_llvm_ir(ir))
        assert not report.ok, f"{name} produced false PROVEN!"
        assert any(ob.status == "FAILED" for ob in report.obligations), f"{name} did not FAIL"

    # Positive control: distinct constant element [1] does not clobber [0].
    ir_disjoint = """\
declare void @__mover_prove(i1)

define void @main(ptr %p16, ptr %unaligned) {
entry:
  %arr = alloca [2 x ptr], align 8
  %a = ptrtoint ptr %p16 to i64
  %rem = and i64 %a, 15
  %is16 = icmp eq i64 %rem, 0
  br i1 %is16, label %aligned, label %done
aligned:
  %e0 = getelementptr inbounds [2 x ptr], ptr %arr, i64 0, i64 0
  %e1 = getelementptr inbounds [2 x ptr], ptr %arr, i64 0, i64 1
  store ptr %p16, ptr %e0, align 8
  store ptr %unaligned, ptr %e1, align 8
  %loaded = load ptr, ptr %e0, align 8
  %la = ptrtoint ptr %loaded to i64
  %lrem = and i64 %la, 15
  %ok = icmp eq i64 %lrem, 0
  call void @__mover_prove(i1 %ok)
  br label %done
done:
  ret void
}
"""
    rep_disjoint = verify_module(parse_llvm_ir(ir_disjoint))
    assert rep_disjoint.ok
    assert all(ob.status == "PROVEN" for ob in rep_disjoint.obligations)
