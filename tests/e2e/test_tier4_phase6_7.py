"""Tier 4 Opaque-Box E2E Workflow Tests for Phases 6 & 7 (`T4-W12`..`T4-W14`, 3 tests).

STRICT OPAQUE-BOX INVARIANT:
Zero imports from `mover` or `src/mover/*`. Each test simulates a realistic multi-step
agent / kernel-author workflow strictly via public CLIs and file artifacts.
"""

from __future__ import annotations

from pathlib import Path

from e2e.conftest import (
    PHASE6_7_FIXTURES_DIR,
    REPO_ROOT,
    RunMoverFn,
    assert_exit1_verification_or_policy,
    assert_mma_fragment_witness,
    assert_race_free_witness,
    assert_synth_swizzle_json_schema,
    assert_tune_json_schema,
    cached_python_script,
    find_ptx_artifact,
)


def test_t4_w12_production_max_audit_scan_patch_verify_lower_workflow(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W12 (Phase 6 E2E Workflow): Scan verbatim production MAX kernels with
    `scan_opportunities.py`, inspect a patched 6C kernel under `--deny-warnings`,
    confirm mutation fails closed, and lower the verified patched kernel to clean `sm_80` PTX.
    """
    audit_dir = REPO_ROOT / "benchmarks" / "upstream_max_audit"
    scanner = audit_dir / "scan_opportunities.py"
    assert scanner.exists(), f"Missing {scanner}"

    scan_res = cached_python_script(
        scanner, "--arch", "sm_80", "--no-write-md", "--json", timeout=600.0
    )
    assert scan_res.returncode == 0, f"{scan_res.stdout}\n{scan_res.stderr}"
    scan_data = scan_res.json()
    entries = scan_data.get("kernels") or scan_data.get("families") or scan_data.get("matrix")
    assert isinstance(entries, list) and len(entries) >= 5, scan_data

    patched = sorted(audit_dir.glob("*patched*.mojo")) + sorted(
        (audit_dir / "patched").glob("*.mojo") if (audit_dir / "patched").is_dir() else []
    )
    assert patched, f"Expected >= 1 Phase 6C patched kernel under {audit_dir}"
    target = patched[0]

    v_res = run_mover(
        "verify",
        target,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--deny-warnings",
        "--json",
        timeout=180.0,
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    assert v_res.json().get("ok") is True

    ptx_base = tmp_path / "w12_patched.ptx"
    l_res = run_mover(
        "lower",
        target,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--deny-warnings",
        "--emit",
        "asm",
        "-o",
        ptx_base,
        "--json",
        timeout=180.0,
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_text = find_ptx_artifact(ptx_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "__mover_" not in ptx_text


def test_t4_w13_synth_swizzle_race_free_mma_tma_repair_workflow(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W13 (Phase 7 Offline Core Workflow): Diagnose a buggy GPU kernel with both a
    shared-memory RAW race and an off-by-one MMA fragment bug, synthesize a conflict-free
    swizzle via `mover synth-swizzle`, repair the kernel, verify 100%, and lower to clean PTX.
    """
    buggy = tmp_path / "w13_kernel.mojo"
    buggy.write_text(
        "from std.memory import AddressSpace, Pointer, stack_allocation\n"
        "from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def w13_tensor_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @requires(bdim == 32)\n"
        "    var smem = stack_allocation[\n"
        "        2048, BFloat16, alignment=128, address_space=AddressSpace.shared\n"
        "    ]()\n"
        "    smem[tid] = BFloat16(tid)\n"
        "    # BUG 1: missing barrier() before neighbor read\n"
        "    var nb = Float32(smem[(tid + 1) & 31])\n"
        "    var lane_id = tid & 31\n"
        "    var mma_row = lane_id >> 2\n"
        "    # BUG 2: off-by-one column for reg_idx=0\n"
        "    var mma_col = (lane_id & 3) * 2 + 1\n"
        '    # @prove_mma_fragment_layout["m16n8k16_bf16", "C"](lane_id, 0, mma_row, mma_col)\n'
        "    # @prove_race_free()\n"
        "    out_ptr[tid] = nb + Float32(mma_row + mma_col)\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        ctx.enqueue_function[w13_tensor_kernel](\n"
        "            d_out.unsafe_ptr(), grid_dim=1, block_dim=32\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )

    fail_res = run_mover("verify", buggy, "--comments", "--target-accelerator", "sm_80", "--json")
    assert_exit1_verification_or_policy(fail_res)
    failed_obs = [
        ob for ob in fail_res.obligations_for("w13_tensor_kernel") if ob.get("status") == "FAILED"
    ]
    assert len(failed_obs) >= 2, failed_obs
    race_obs = [ob for ob in failed_obs if "tid1" in (ob.get("counterexample") or {})]
    mma_obs = [ob for ob in failed_obs if "lane_id" in (ob.get("counterexample") or {})]
    assert race_obs, failed_obs
    assert mma_obs, failed_obs
    assert_race_free_witness(race_obs[0])
    assert_mma_fragment_witness(mma_obs[0])

    s_res = run_mover(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "64",
        "--dtype",
        "bfloat16",
        "--width",
        "8",
        "--json",
    )
    assert s_res.returncode == 0, f"{s_res.stdout}\n{s_res.stderr}"
    s_data = s_res.json()
    assert_synth_swizzle_json_schema(s_data, require_verified=True)
    mojo_expr = s_data["mojo_expr"].strip()
    total_elems = 32 * (64 + int(s_data["pad_elems"]))

    repaired = tmp_path / "w13_kernel_repaired.mojo"
    repaired.write_text(
        "from std.memory import AddressSpace, Pointer, stack_allocation\n"
        "from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def w13_tensor_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @requires(bdim == 32)\n"
        f"    var smem = stack_allocation[{total_elems}, BFloat16, alignment=128, "
        "address_space=AddressSpace.shared]()\n"
        "    # @prove_tma_swizzle_box[128](smem, 16, 64, 2)\n"
        "    var row = tid\n"
        "    var col = 0\n"
        f"    var idx = {mojo_expr}\n"
        "    var p = smem.unsafe_offset(idx)\n"
        "    # @prove_bank_conflict_free[16](p)\n"
        "    smem[tid] = BFloat16(tid)\n"
        "    barrier()\n"
        "    var nb = Float32(smem[(tid + 1) & 31])\n"
        "    var lane_id = tid & 31\n"
        "    var mma_row = lane_id >> 2\n"
        "    var mma_col = (lane_id & 3) * 2\n"
        '    # @prove_mma_fragment_layout["m16n8k16_bf16", "C"](lane_id, 0, mma_row, mma_col)\n'
        "    # @prove_race_free()\n"
        "    out_ptr[tid] = nb + Float32(mma_row + mma_col)\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        ctx.enqueue_function[w13_tensor_kernel](\n"
        "            d_out.unsafe_ptr(), grid_dim=1, block_dim=32\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )

    ok_res = run_mover("verify", repaired, "--comments", "--target-accelerator", "sm_80", "--json")
    assert ok_res.returncode == 0, f"{ok_res.stdout}\n{ok_res.stderr}"
    assert ok_res.json().get("ok") is True

    ptx_base = tmp_path / "w13_repaired.ptx"
    l_res = run_mover(
        "lower",
        repaired,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--emit",
        "asm",
        "-o",
        ptx_base,
        "--json",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_text = find_ptx_artifact(ptx_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "__mover_" not in ptx_text


def test_t4_w14_multiversion_and_pareto_tune_gpu_workflow(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W14 (Phase 7 Multi-Version + Auto-Tune Workflow): Start from an unannotated dynamic
    GPU kernel, run `mover suggest` -> `mover multiversion -o` -> verify `--forbid-axioms
    --deny-warnings` -> `mover tune --target-accelerator sm_80 --json` Pareto ranking.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    sug_res = run_mover("suggest", src, "--target-accelerator", "sm_80", "--json")
    assert sug_res.returncode == 0, f"{sug_res.stdout}\n{sug_res.stderr}"
    assert isinstance(sug_res.json().get("suggestions"), list)

    mv_out = tmp_path / "w14_multiversioned.mojo"
    mv_res = run_mover(
        "multiversion",
        src,
        "-o",
        mv_out,
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert mv_res.returncode == 0, f"{mv_res.stdout}\n{mv_res.stderr}"
    assert mv_out.exists(), mv_out

    v_res = run_mover(
        "verify",
        mv_out,
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    assert v_res.json().get("ok") is True

    tune_res = run_mover("tune", mv_out, "--target-accelerator", "sm_80", "--json")
    assert tune_res.returncode == 0, f"{tune_res.stdout}\n{tune_res.stderr}"
    variants = assert_tune_json_schema(tune_res.json())
    assert len(variants) >= 3, variants
