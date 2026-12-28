"""Tests for Phase 5 M1: Static GPU Correctness & Performance Proofs (F19, F20, F21).

Covers:
  - F19: Divergent-barrier deadlock detection (`[ERROR: DIVERGENT_BARRIER]`), coupled
    `div_vars` <-> `div_blocks` fixed-point, inline PTX barriers, CLI exit code 1,
    `--json`, `--comments` line remapping, and zero false positives on existing GPU kernels.
  - F20: Shared-memory bank-conflict verification (`prove_bank_conflict_free`), positive
    XOR-swizzled (`tid & 7`) & padded layouts, negative colliding layouts (`tid * 32`,
    `tid & 3`) with explicit `(tid1, tid2, bank)` counterexamples, missing-`tid` fail-closed
    `UNKNOWN`, and FlashAttention benchmark verification.
  - F21: Hopper/Blackwell (`sm_90a` / `sm_100`) async-copy 16B & TMA 128B alignment on
    `addrspace(1)` / `addrspace(3)`, 2-stage ping-pong `addrspace(3)` `prove_disjoint_slices`
    (positive + negative), and `mover lower` (`opt-22`) on address-space markers.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from mover.cli import main as cli_main
from mover.desugar import desugar_mojo_source
from mover.divergence import analyze_divergent_barriers
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import lower_verified, verify_file
from mover.prover import verify_module

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_MAX = importlib.util.find_spec("max") is not None


# ---------------------------------------------------------------------------
# F19: Divergent-Barrier Deadlock Detection
# ---------------------------------------------------------------------------


def test_f19_inline_ptx_and_divergent_phi_ir_detection() -> None:
    """Coupled div_vars <-> div_blocks fixed-point catches control-to-data Phi and inline PTX."""
    ir = """
source_filename = "div_phi_ptx.mojo"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)

define dso_local ptx_kernel void @div_phi_barrier(ptr %out) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c1 = icmp eq i32 %tid, 0
  br i1 %c1, label %then1, label %else1

then1:
  br label %join1

else1:
  br label %join1

join1:
  %flag = phi i32 [ 1, %then1 ], [ 0, %else1 ]
  %c2 = icmp eq i32 %flag, 1
  br i1 %c2, label %bad_bar, label %exit

bad_bar:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  br label %exit

exit:
  ret void
}

define dso_local ptx_kernel void @div_inline_ptx_barrier(ptr %out) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c = icmp slt i32 %tid, 16
  br i1 %c, label %then, label %exit

then:
  call void asm sideeffect "bar.sync 0;", ""()
  br label %exit

exit:
  ret void
}

define dso_local ptx_kernel void @uniform_barrier(i32 %n) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c = icmp sgt i32 %n, 0
  br i1 %c, label %then, label %exit

then:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  br label %exit

exit:
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    assert len(analyze_divergent_barriers(mod.functions["div_phi_barrier"])) == 1
    assert len(analyze_divergent_barriers(mod.functions["div_inline_ptx_barrier"])) == 1
    assert len(analyze_divergent_barriers(mod.functions["uniform_barrier"])) == 0

    report = verify_module(mod)
    assert not report.ok
    bar_obs = [ob for ob in report.obligations if ob.kind == "divergent_barrier"]
    assert len(bar_obs) == 2
    assert all(ob.status == "FAILED" for ob in bar_obs)
    assert all("[ERROR: DIVERGENT_BARRIER]" in ob.detail for ob in bar_obs)
    assert "DIVERGENT_BARRIER" in report.format_text()


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
def test_f19_uniform_barrier_and_syncwarp_pass(tmp_path: Path) -> None:
    """Uniform barrier() and syncwarp() pass with zero divergent_barrier errors."""
    src = tmp_path / "uniform_bar.mojo"
    src.write_text(
        """from std.memory import Pointer
from max.gpu import barrier, syncwarp, thread_idx, block_idx, block_dim, grid_dim
from max.gpu.host import DeviceContext
from mover import gpu_launch_bounds, prove

def uniform_bar_kernel(out_ptr: Pointer[Float32, MutAnyOrigin], n: Int64):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    if n > 0:
        barrier()
        syncwarp()
    prove(tid >= 0)
    out_ptr[tid] = Float32(tid)

def main() raises:
    with DeviceContext() as ctx:
        var buf = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[uniform_bar_kernel](
            buf.unsafe_ptr(), Int64(32), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    report = verify_file(src, target_accelerator="sm_80")
    assert report.ok, report.format_text()
    assert not any(ob.kind == "divergent_barrier" for ob in report.obligations)


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
@pytest.mark.parametrize(
    "case_name,body",
    [
        (
            "div_if",
            """    if tid < 16:
        barrier()
""",
        ),
        (
            "early_return",
            """    if tid == 0:
        return
    barrier()
""",
        ),
        (
            "div_phi",
            """    var flag = 0
    if tid == 0:
        flag = 1
    if flag == 1:
        barrier()
""",
        ),
        (
            "div_loop",
            """    var i = 0
    while i < tid:
        barrier()
        i += 1
""",
        ),
    ],
)
def test_f19_divergent_barriers_fail_on_nvptx(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case_name: str, body: str
) -> None:
    """Divergent if / early-return / phi / loop barriers fail with [ERROR: DIVERGENT_BARRIER]."""
    src = tmp_path / f"{case_name}.mojo"
    src.write_text(
        f"""from std.memory import Pointer
from max.gpu import barrier, thread_idx
from max.gpu.host import DeviceContext

def bad_{case_name}_kernel(out_ptr: Pointer[Float32, MutAnyOrigin], n: Int64):
    # @requires(n > 0)
    var tid = Int(thread_idx.x)
{body}    out_ptr[tid] = Float32(tid)

def main() raises:
    with DeviceContext() as ctx:
        var buf = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[bad_{case_name}_kernel](
            buf.unsafe_ptr(), Int64(32), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    rc = cli_main(["verify", "--comments", "--target-accelerator", "sm_80", "--json", str(src)])
    assert rc == 1
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["ok"] is False
    bar_obs = [ob for ob in payload["obligations"] if ob["kind"] == "divergent_barrier"]
    assert len(bar_obs) >= 1
    assert bar_obs[0]["status"] == "FAILED"
    assert "[ERROR: DIVERGENT_BARRIER]" in bar_obs[0]["detail"]
    # Verify `--comments` remaps the location back to the original `.mojo` `barrier()` line.
    src_lines = src.read_text(encoding="utf-8").splitlines()
    expected_bar_line = next(i + 1 for i, ln in enumerate(src_lines) if "barrier()" in ln)
    assert bar_obs[0]["loc"] is not None
    assert bar_obs[0]["loc"]["file"] == str(src)
    assert bar_obs[0]["loc"]["line"] == expected_bar_line


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
def test_f19_zero_false_positives_on_existing_gpu_kernels() -> None:
    """Existing verified GPU kernels must have zero false-positive divergent_barrier errors."""
    flash_attn = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    report = verify_file(flash_attn, target_accelerator="sm_80", desugar_comments=True)
    assert report.ok, report.format_text()
    assert not any(ob.kind == "divergent_barrier" for ob in report.obligations)
    assert any("prove_bank_conflict_free" in ob.detail for ob in report.obligations)


# ---------------------------------------------------------------------------
# F20: Shared-Memory Bank-Conflict Verification (`prove_bank_conflict_free`)
# ---------------------------------------------------------------------------


def test_f20_desugar_prove_bank_conflict_free() -> None:
    """Desugar supports 0, 1, 2, or 3 comptime parameters for `# @prove_bank_conflict_free`."""
    src = """def k():
    # @prove_bank_conflict_free(p0)
    # @prove_bank_conflict_free[16](p1)
    # @prove_bank_conflict_free[16, 32, 32](p2)
    pass
"""
    res = desugar_mojo_source(src, "bcf.mojo")
    assert "prove_bank_conflict_free(p0)" in res.source
    assert "prove_bank_conflict_free[16](p1)" in res.source
    assert "prove_bank_conflict_free[16, 32, 32](p2)" in res.source


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
def test_f20_bank_conflict_free_positive_swizzled_and_padded(tmp_path: Path) -> None:
    """XOR-swizzled 16B (`tid & 7`) and padded 4B (`tid * 33`) shared memory prove conflict-free."""
    src = tmp_path / "bcf_pos.mojo"
    src.write_text(
        """from std.memory import Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from mover import gpu_launch_bounds, prove_bank_conflict_free, requires

def bcf_pos_kernel(out_ptr: Pointer[Float32, MutAnyOrigin], c: Int64):
    requires(c >= 0 and c < 16)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem_swz = stack_allocation[
        2048, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var swz_idx = tid * 64 + (Int(c) ^ (tid & 7)) * 4
    prove_bank_conflict_free[16](smem_swz.unsafe_offset(swz_idx))

    var smem_pad = stack_allocation[
        32 * 33, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    var pad_idx = tid * 33
    prove_bank_conflict_free(smem_pad.unsafe_offset(pad_idx))

    out_ptr[tid] = smem_swz[swz_idx] + smem_pad[pad_idx]

def main() raises:
    with DeviceContext() as ctx:
        var buf = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[bcf_pos_kernel](
            buf.unsafe_ptr(), Int64(0), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    report = verify_file(src, target_accelerator="sm_80")
    assert report.ok, report.format_text()
    bcf_obs = [ob for ob in report.obligations if "prove_bank_conflict_free" in ob.detail]
    assert len(bcf_obs) == 2
    assert all(ob.status == "PROVEN" for ob in bcf_obs)
    assert not any(w.code == "DIVERGENT_ASSUME" for w in report.warnings)


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
def test_f20_bank_conflict_negative_unswizzled_and_tid_and_3(tmp_path: Path) -> None:
    """Unswizzled stride-32 and `tid & 3` swizzle fail with (tid1, tid2, bank) counterexamples."""
    src = tmp_path / "bcf_neg.mojo"
    src.write_text(
        """from std.memory import Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from mover import gpu_launch_bounds, prove_bank_conflict_free, requires

def bcf_neg_kernel(out_ptr: Pointer[Float32, MutAnyOrigin], c: Int64):
    requires(c >= 0 and c < 16)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem_bad = stack_allocation[
        1024, Float32, alignment=16, address_space=AddressSpace.shared
    ]()
    prove_bank_conflict_free(smem_bad.unsafe_offset(tid * 32))

    var smem_fa = stack_allocation[2048, Float32, alignment=16, address_space=AddressSpace.shared]()
    var bad_swz_idx = tid * 64 + (Int(c) ^ (tid & 3)) * 4
    prove_bank_conflict_free[16](smem_fa.unsafe_offset(bad_swz_idx))

    out_ptr[tid] = smem_bad[tid * 32] + smem_fa[bad_swz_idx]

def main() raises:
    with DeviceContext() as ctx:
        var buf = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[bcf_neg_kernel](
            buf.unsafe_ptr(), Int64(0), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    report = verify_file(src, target_accelerator="sm_80")
    assert not report.ok
    bcf_obs = [ob for ob in report.obligations if "prove_bank_conflict_free" in ob.detail]
    assert len(bcf_obs) == 2
    for ob in bcf_obs:
        assert ob.status == "FAILED"
        assert "tid1" in ob.counterexample
        assert "tid2" in ob.counterexample
        assert "bank" in ob.counterexample
        assert ob.counterexample["tid1"] < ob.counterexample["tid2"]
        assert 0 <= ob.counterexample["bank"] < 32


def test_f20_bank_conflict_missing_tid_fails_closed_unknown(tmp_path: Path) -> None:
    """Without thread_idx or mark_divergent, prove_bank_conflict_free fails closed as UNKNOWN."""
    src = tmp_path / "bcf_no_tid.mojo"
    src.write_text(
        """from std.memory import Pointer, stack_allocation
from mover import prove_bank_conflict_free

@no_inline
def no_tid_fn(p: Pointer[Float32, MutAnyOrigin], idx: Int):
    prove_bank_conflict_free(p.unsafe_offset(idx))

def main():
    var buf = stack_allocation[16, Float32]()
    no_tid_fn(buf, 0)
""",
        encoding="utf-8",
    )
    report = verify_file(src)
    assert not report.ok
    bcf_obs = [ob for ob in report.obligations if "prove_bank_conflict_free" in ob.detail]
    assert len(bcf_obs) == 1
    assert bcf_obs[0].status == "UNKNOWN"
    assert bcf_obs[0].unknown_reason == "missing_thread_id"


# ---------------------------------------------------------------------------
# F21: Hopper/Blackwell (`sm_90a` / `sm_100`) Async-Copy & TMA Invariants
# ---------------------------------------------------------------------------


def test_f21_desugar_4arg_disjoint_slices() -> None:
    """Desugar accepts both 2-arg (Span) and 4-arg (Pointer, len) disjoint_slices."""
    src = """def k():
    # @requires_disjoint_slices(s1, s2)
    # @prove_disjoint_slices(p1, n1, p2, n2)
    pass
"""
    res = desugar_mojo_source(src, "slices.mojo")
    assert "requires_disjoint_slices(s1, s2)" in res.source
    assert "prove_disjoint_slices(p1, n1, p2, n2)" in res.source


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
@pytest.mark.parametrize("arch", ["sm_90a", "sm_100"])
def test_f21_hopper_blackwell_async_copy_tma_and_ping_pong_positive(
    tmp_path: Path, arch: str
) -> None:
    """Verify 16B cp.async, 128B TMA addrspace(3) alignment, and 2-stage ping-pong disjointness."""
    src = tmp_path / f"hopper_tma_{arch}.mojo"
    src.write_text(
        """from std.memory import Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace, async_copy, async_copy_commit_group, async_copy_wait_all
from mover import (
    gpu_launch_bounds,
    prove_aligned,
    prove_disjoint_slices,
    requires,
    requires_aligned,
)

def hopper_ping_pong_kernel(
    g_src: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.global],
    out_ptr: Pointer[Float32, MutAnyOrigin],
    num_stages: Int64,
):
    comptime STAGE_ELEMS = 128  # 512 bytes (multiple of 128B TMA alignment)
    requires(num_stages >= 2 and num_stages <= 64)
    requires_aligned[16](g_src)

    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[
        2 * STAGE_ELEMS, Float32, alignment=128, address_space=AddressSpace.shared
    ]()

    for k in range(Int(num_stages)):
        var stage = k & 1
        var next_stage = (k + 1) & 1
        var s_cur = smem.unsafe_offset(stage * STAGE_ELEMS)
        var s_nxt = smem.unsafe_offset(next_stage * STAGE_ELEMS)

        # 128B TMA alignment on both shared-memory stages + pairwise stage non-overlap.
        prove_aligned[128](s_cur)
        prove_aligned[128](s_nxt)
        prove_disjoint_slices(s_cur, STAGE_ELEMS, s_nxt, STAGE_ELEMS)

        # 16B cp.async.cg alignment on per-thread global/shared vector pointers.
        var g_off = g_src.unsafe_offset(tid * 4)
        var s_off = s_cur.unsafe_offset(tid * 4)
        prove_aligned[16](g_off)
        prove_aligned[16](s_off)
        async_copy[size=16](g_off, s_off)
        async_copy_commit_group()
        async_copy_wait_all()
        barrier()

    out_ptr[tid] = smem[tid]

def main() raises:
    with DeviceContext() as ctx:
        var d_in = ctx.enqueue_create_buffer[DType.float32](128)
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[hopper_ping_pong_kernel](
            Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.global](
                unsafe_from_address=Int(d_in.unsafe_ptr())
            ),
            d_out.unsafe_ptr(),
            Int64(4),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    report = verify_file(src, target_accelerator=arch)
    assert report.ok, report.format_text()
    assert report.proven_count >= 5
    assert not any(ob.kind == "divergent_barrier" for ob in report.obligations)


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
def test_f21_ping_pong_overlapping_stage_fails_and_lower_succeeds(tmp_path: Path) -> None:
    """Overlapping ping-pong stage fails; positive addrspace(1)/(3) kernel lowers cleanly."""
    bad_src = tmp_path / "ping_pong_overlap.mojo"
    bad_src.write_text(
        """from std.memory import Pointer, stack_allocation
from max.gpu import thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from mover import prove_disjoint_slices

def bad_ping_pong(out_ptr: Pointer[Float32, MutAnyOrigin]):
    comptime STAGE_ELEMS = 128
    var smem = stack_allocation[
        2 * STAGE_ELEMS, Float32, alignment=128, address_space=AddressSpace.shared
    ]()
    var s0 = smem.unsafe_offset(0)
    var s1 = smem.unsafe_offset(STAGE_ELEMS // 2)  # Overlaps s0!
    prove_disjoint_slices(s0, STAGE_ELEMS, s1, STAGE_ELEMS)
    var tid = Int(thread_idx.x)
    out_ptr[tid] = smem[tid]

def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[bad_ping_pong](d_out.unsafe_ptr(), grid_dim=1, block_dim=32)
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    bad_report = verify_file(bad_src, target_accelerator="sm_90a")
    assert not bad_report.ok
    assert any(
        "prove_disjoint_slices" in ob.detail and ob.status == "FAILED"
        for ob in bad_report.obligations
    )

    # Verify `mover lower` (`lower_verified`) handles addrspace(1)/(3) markers cleanly with opt-22.
    good_src = tmp_path / "good_as_lower.mojo"
    good_src.write_text(
        """from std.memory import Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from mover import (
    gpu_launch_bounds,
    prove_aligned,
    prove_bank_conflict_free,
    prove_disjoint_slices,
    requires,
    requires_aligned,
)

def good_as_kernel(
    g_src: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.global],
    out_ptr: Pointer[Float32, MutAnyOrigin],
):
    requires_aligned[16](g_src)
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem = stack_allocation[256, Float32, alignment=128, address_space=AddressSpace.shared]()
    var s0 = smem.unsafe_offset(0)
    var s1 = smem.unsafe_offset(128)
    prove_aligned[128](s0)
    prove_disjoint_slices(s0, 128, s1, 128)
    prove_bank_conflict_free(smem.unsafe_offset(tid))
    out_ptr[tid] = g_src[tid] + smem[tid]

def main() raises:
    with DeviceContext() as ctx:
        var d_in = ctx.enqueue_create_buffer[DType.float32](32)
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[good_as_kernel](
            Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.global](
                unsafe_from_address=Int(d_in.unsafe_ptr())
            ),
            d_out.unsafe_ptr(),
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    out_ll = tmp_path / "good_as_lower.ll"
    lower_res = lower_verified(
        good_src,
        output=out_ll,
        emit="llvm",
        target_accelerator="sm_90a",
    )
    assert lower_res.verification.ok, lower_res.verification.format_text()
    assert lower_res.output_paths
    for out_path in lower_res.output_paths:
        assert out_path.exists()
        lowered_text = out_path.read_text(encoding="utf-8")
        assert "__mover_prove_bank_conflict_free" not in lowered_text
        assert "__mover_prove_disjoint_slices" not in lowered_text
        assert "__mover_requires_aligned" not in lowered_text


# ---------------------------------------------------------------------------
# Iteration 2 Regression Tests (Fixes 1-5)
# ---------------------------------------------------------------------------


def test_f19_warp_sanitizer_rejects_divergent_mul_and_negative_sdiv() -> None:
    """Fix 1: `(tid * 33) udiv 32`, `tid.x + tid.y * 32`, and `(tid - 32) sdiv 32` are caught."""
    ir = """
source_filename = "warp_san_neg.mojo"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare void @llvm.nvvm.bar.warp.sync(i32)

define dso_local ptx_kernel void @case_33_tid() {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %m = mul i32 %tid, 32
  %v = add i32 %tid, %m
  %q = udiv i32 %v, 32
  %c = icmp eq i32 %q, 0
  br i1 %c, label %then, label %exit
then:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  br label %exit
exit:
  ret void
}

define dso_local ptx_kernel void @case_2d_tid() {
entry:
  %tx = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ty = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %m = mul i32 %ty, 32
  %v = add i32 %tx, %m
  %q = udiv i32 %v, 32
  %c = icmp eq i32 %q, 0
  br i1 %c, label %then, label %exit
then:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  br label %exit
exit:
  ret void
}

define dso_local ptx_kernel void @case_neg_sdiv() {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %v = add i32 %tid, -32
  %q = sdiv i32 %v, 32
  %c = icmp eq i32 %q, -1
  br i1 %c, label %then, label %exit
then:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  br label %exit
exit:
  ret void
}

define dso_local ptx_kernel void @case_uniform_offset_udiv(i32 %u) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %m = mul i32 %u, 32
  %v = add i32 %tid, %m
  %q = udiv i32 %v, 32
  %c = icmp eq i32 %q, 0
  br i1 %c, label %then, label %exit
then:
  call void @llvm.nvvm.bar.warp.sync(i32 -1)
  br label %exit
exit:
  ret void
}
"""
    mod = parse_llvm_ir(ir)
    assert len(analyze_divergent_barriers(mod.functions["case_33_tid"])) == 1
    assert len(analyze_divergent_barriers(mod.functions["case_2d_tid"])) == 1
    assert len(analyze_divergent_barriers(mod.functions["case_neg_sdiv"])) == 1
    # Genuine CTA-uniform multiple of 32 + tid.x with udiv 32 remains warp-uniform (0 errors).
    assert len(analyze_divergent_barriers(mod.functions["case_uniform_offset_udiv"])) == 0


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
def test_f19_divergent_load_and_noinline_helper_caught(tmp_path: Path) -> None:
    """Fixes 2 & 3: load from divergent pointer and @no_inline helper(tid) are caught."""
    load_src = tmp_path / "div_load_bar.mojo"
    load_src.write_text(
        """from std.memory import Pointer
from max.gpu import barrier, thread_idx
from max.gpu.host import DeviceContext

def div_load_kernel(
    in_ptr: Pointer[Float32, MutAnyOrigin], out_ptr: Pointer[Float32, MutAnyOrigin]
):
    var tid = Int(thread_idx.x)
    var x = in_ptr[tid]
    if x > 0.0:
        barrier()
    out_ptr[tid] = x

def main() raises:
    with DeviceContext() as ctx:
        var d_in = ctx.enqueue_create_buffer[DType.float32](32)
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[div_load_kernel](
            d_in.unsafe_ptr(), d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    load_report = verify_file(load_src, target_accelerator="sm_80")
    assert not load_report.ok
    assert any(
        ob.kind == "divergent_barrier" and ob.status == "FAILED" for ob in load_report.obligations
    )

    helper_src = tmp_path / "div_helper_bar.mojo"
    helper_src.write_text(
        """from std.memory import Pointer
from max.gpu import barrier, thread_idx
from max.gpu.host import DeviceContext

@no_inline
def is_active_helper(t: Int) -> Bool:
    return t < 16

def div_helper_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    if is_active_helper(tid):
        barrier()
    out_ptr[tid] = Float32(tid)

def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](32)
        ctx.enqueue_function[div_helper_kernel](d_out.unsafe_ptr(), grid_dim=1, block_dim=32)
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    helper_report = verify_file(helper_src, target_accelerator="sm_80")
    assert not helper_report.ok
    assert any(
        ob.kind == "divergent_barrier" and ob.status == "FAILED" for ob in helper_report.obligations
    )


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
def test_f19_warp_uniform_floordiv_syncwarp_passes_and_divergent_variants_fail(
    tmp_path: Path,
) -> None:
    """Fix 4: `(tid // 32) == 0: syncwarp()` passes; divergent variants fail."""
    pos_src = tmp_path / "floordiv_syncwarp_pos.mojo"
    pos_src.write_text(
        """from std.memory import Pointer
from max.gpu import syncwarp, thread_idx
from max.gpu.host import DeviceContext

def warp_uniform_floordiv_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    if (tid // 32) == 0:
        syncwarp()
    if (tid // 64) == 0:
        syncwarp()
    out_ptr[tid] = Float32(tid)

def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](64)
        ctx.enqueue_function[warp_uniform_floordiv_kernel](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=64
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    pos_report = verify_file(pos_src, target_accelerator="sm_80")
    assert pos_report.ok, pos_report.format_text()
    assert not any(ob.kind == "divergent_barrier" for ob in pos_report.obligations)

    neg_src = tmp_path / "floordiv_syncwarp_neg.mojo"
    neg_src.write_text(
        """from std.memory import Pointer
from max.gpu import barrier, syncwarp, thread_idx
from max.gpu.host import DeviceContext

def bad_div16_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    if (tid // 16) == 0:
        syncwarp()
    if ((tid + 1) // 32) == 0:
        syncwarp()
    if (tid // 32) == 0:
        barrier()
    out_ptr[tid] = Float32(tid)

def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.float32](64)
        ctx.enqueue_function[bad_div16_kernel](d_out.unsafe_ptr(), grid_dim=1, block_dim=64)
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    neg_report = verify_file(neg_src, target_accelerator="sm_80")
    assert not neg_report.ok
    bar_obs = [ob for ob in neg_report.obligations if ob.kind == "divergent_barrier"]
    assert len(bar_obs) == 3
    assert all(ob.status == "FAILED" for ob in bar_obs)


@pytest.mark.skipif(not HAS_MAX, reason="max GPU stdlib not installed")
def test_f20_sub_4byte_unaligned_float16_bank_conflicts_caught(tmp_path: Path) -> None:
    """Fix 5: sub-4B unaligned Float16 accesses straddling bank boundaries return FAILED."""
    src = tmp_path / "bcf_unaligned_f16.mojo"
    src.write_text(
        """from std.memory import Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from mover import gpu_launch_bounds, prove_bank_conflict_free, requires

def bcf_unaligned_f16_kernel(out_ptr: Pointer[Float16, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)

    var smem16 = stack_allocation[512, Float16, alignment=16, address_space=AddressSpace.shared]()
    prove_bank_conflict_free[16](smem16.unsafe_offset(1 + tid * 8))
    prove_bank_conflict_free[4](smem16.unsafe_offset(1 + tid * 2))

    var smem2 = stack_allocation[128, Float16, alignment=2, address_space=AddressSpace.shared]()
    prove_bank_conflict_free[4](smem2.unsafe_offset(tid * 2))

    out_ptr[tid] = smem16[1 + tid * 8] + smem2[tid * 2]

def main() raises:
    with DeviceContext() as ctx:
        var buf = ctx.enqueue_create_buffer[DType.float16](32)
        ctx.enqueue_function[bcf_unaligned_f16_kernel](
            buf.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
""",
        encoding="utf-8",
    )
    report = verify_file(src, target_accelerator="sm_80")
    assert not report.ok
    bcf_obs = [ob for ob in report.obligations if "prove_bank_conflict_free" in ob.detail]
    assert len(bcf_obs) == 3
    for ob in bcf_obs:
        assert ob.status == "FAILED", f"Expected FAILED for {ob.detail}, got {ob.status}"
        assert "tid1" in ob.counterexample
        assert "tid2" in ob.counterexample
        assert "bank" in ob.counterexample
        assert ob.counterexample["tid1"] < ob.counterexample["tid2"]
        assert 0 <= ob.counterexample["bank"] < 32
