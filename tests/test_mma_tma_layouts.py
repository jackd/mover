"""Unit and sm_80/sm_90a tests for `prove_mma_fragment_layout` & `prove_tma_swizzle_box` (F35)."""

from __future__ import annotations

from pathlib import Path

from mover.desugar import desugar_mojo_source
from mover.ir_lower import lower_llvm_ir
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import lower_verified, verify_file
from mover.prover import ProvenModuleFacts, verify_module


def test_desugar_mma_and_tma_directives() -> None:
    src = """def k():
    # @prove_mma_fragment_layout["m16n8k16_bf16", "C"](lane_id, 0, row, col)
    # @prove_tma_swizzle_box[128](smem, 16, 64, 2)
    # @prove_tma_swizzle_box(smem, 16, 64, 2)
    pass
"""
    res = desugar_mojo_source(src)
    assert res.directive_count == 3
    assert 'prove_mma_fragment_layout["m16n8k16_bf16", "C"](lane_id, 0, row, col)' in res.source
    assert "prove_tma_swizzle_box[128](smem, 16, 64, 2)" in res.source
    assert "prove_tma_swizzle_box(smem, 16, 64, 2)" in res.source


def test_ir_lower_strips_f35_markers_with_zero_assume() -> None:
    ir = (
        "define void @k(ptr addrspace(3) %p, i64 %lane, i64 %reg, i64 %row, i64 %col) {\n"
        "entry:\n"
        "  call void @__mover_prove_mma_fragment_layout__m16n8k16_bf16__C("
        "i64 %lane, i64 %reg, i64 %row, i64 %col)\n"
        "  call void @__mover_prove_tma_swizzle_box_as3("
        "ptr addrspace(3) %p, i64 128, i64 16, i64 64, i64 2)\n"
        "  ret void\n"
        "}\n"
        "declare void @__mover_prove_mma_fragment_layout__m16n8k16_bf16__C(i64, i64, i64, i64)\n"
        "declare void @__mover_prove_tma_swizzle_box_as3(ptr addrspace(3), i64, i64, i64, i64)\n"
    )
    lowered = lower_llvm_ir(ir, ProvenModuleFacts()).ir_text
    assert "@__mover_" not in lowered
    assert "@llvm.assume" not in lowered


def test_prover_mma_unsupported_shape_fails_closed() -> None:
    ir = (
        "define void @bad_shape(i64 %lane, i64 %reg, i64 %row, i64 %col) {\n"
        "entry:\n"
        "  call void @__mover_prove_mma_fragment_layout__m99n99k99_fp99__A("
        "i64 %lane, i64 %reg, i64 %row, i64 %col)\n"
        "  ret void\n"
        "}\n"
        "declare void @__mover_prove_mma_fragment_layout__m99n99k99_fp99__A(i64, i64, i64, i64)\n"
    )
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok
    failed = [o for o in report.obligations if o.status == "FAILED"]
    assert len(failed) == 1
    assert "unsupported MMA shape" in failed[0].detail


def test_prover_tma_invalid_swizzle_bytes_fails_closed() -> None:
    ir = """define void @bad_tma(ptr addrspace(3) %p) {
entry:
  call void @__mover_prove_tma_swizzle_box_as3(ptr addrspace(3) %p, i64 48, i64 16, i64 64, i64 2)
  ret void
}
declare void @__mover_prove_tma_swizzle_box_as3(ptr addrspace(3), i64, i64, i64, i64)
"""
    mod = parse_llvm_ir(ir)
    report = verify_module(mod)
    assert not report.ok
    failed = [o for o in report.obligations if o.status == "FAILED"]
    assert len(failed) == 1


def test_mojo_sm80_mma_and_tma_positive_and_zero_assume(tmp_path: Path) -> None:
    src = tmp_path / "mma_tma_ok.mojo"
    src.write_text(
        """from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import (
    gpu_launch_bounds,
    prove_mma_fragment_layout,
    prove_tma_swizzle_box,
    requires,
)

def mma_tma_kernel(out_ptr: Pointer[Int64, MutAnyOrigin], r_a: Int64, r_b: Int64):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var ra = Int(r_a)
    var rb = Int(r_b)
    requires(ra >= 0 and ra < 8)
    requires(rb >= 0 and rb < 2)

    var lane_id = tid & 31
    var group_id = lane_id >> 2
    var tid_in_group = lane_id & 3

    var a_row = group_id + ((ra >> 1) & 1) * 8
    var a_col = (ra >> 2) * 8 + tid_in_group * 2 + (ra & 1)
    prove_mma_fragment_layout["m16n8k16_bf16", "A"](lane_id, ra, a_row, a_col)

    var b8_row = tid_in_group * 2 + (rb & 1)
    var b8_col = group_id
    prove_mma_fragment_layout["m16n8k8_f16", "B"](lane_id, rb, b8_row, b8_col)

    var smem = stack_allocation[
        1024, BFloat16, alignment=128, address_space=AddressSpace.shared
    ]()
    prove_tma_swizzle_box[128](smem, 16, 64, 2)
    out_ptr[tid] = Int64(a_row + a_col + b8_row + b8_col)

def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.int64](32)
        ctx.enqueue_function[mma_tma_kernel](
            d_out.unsafe_ptr(), Int64(0), Int64(0), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
"""
    )
    report = verify_file(src, target_accelerator="sm_80", use_cache=False)
    assert report.ok, report.format_text()
    assert len([o for o in report.obligations if o.status == "PROVEN"]) >= 3

    out_ll = tmp_path / "mma_tma_ok.ll"
    lower_rep = lower_verified(
        src,
        out_ll,
        emit="llvm",
        target_accelerator="sm_80",
        use_cache=False,
    )
    assert lower_rep.verification.ok
    ll_text = out_ll.read_text()
    assert "__mover_prove_mma_fragment_layout" not in ll_text
    assert "__mover_prove_tma_swizzle_box" not in ll_text


def test_mojo_sm90a_mma_transposed_bug_witness(tmp_path: Path) -> None:
    src = tmp_path / "mma_transposed_bug.mojo"
    src.write_text(
        """from std.memory import Pointer
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import gpu_launch_bounds, prove_mma_fragment_layout, requires

def mma_transposed_bug(out_ptr: Pointer[Int64, MutAnyOrigin]):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32)
    var lane_id = tid & 31
    var group_id = lane_id >> 2
    var tid_in_group = lane_id & 3
    # Transposed B operand: swapped row and col!
    var bad_row = group_id
    var bad_col = tid_in_group * 2
    prove_mma_fragment_layout["m16n8k16_bf16", "B"](lane_id, 0, bad_row, bad_col)
    out_ptr[tid] = Int64(bad_row + bad_col)

def main() raises:
    with DeviceContext() as ctx:
        var d_out = ctx.enqueue_create_buffer[DType.int64](32)
        ctx.enqueue_function[mma_transposed_bug](
            d_out.unsafe_ptr(), grid_dim=1, block_dim=32
        )
        ctx.synchronize()
"""
    )
    report = verify_file(src, target_accelerator="sm_90a", use_cache=False)
    assert not report.ok
    failed = [o for o in report.obligations if o.status == "FAILED"]
    assert len(failed) == 1
    ce = failed[0].counterexample
    assert {"lane_id", "reg_idx", "got_row", "got_col", "expected_row", "expected_col"} <= set(
        ce.keys()
    )
    assert (ce["got_row"], ce["got_col"]) != (ce["expected_row"], ce["expected_col"])
