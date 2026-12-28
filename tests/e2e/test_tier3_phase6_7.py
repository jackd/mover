"""Tier 3 Opaque-Box E2E Combination Tests for Phases 6 & 7 (`T3-C24`..`T3-C27`, 4 tests).

STRICT OPAQUE-BOX INVARIANT:
Zero imports from `mover` or `src/mover/*`. Every test exercises multi-feature
interactions strictly through the public `mover` CLI and subprocess execution.
"""

from __future__ import annotations

from pathlib import Path

from e2e.conftest import (
    PHASE6_7_FIXTURES_DIR,
    REPO_ROOT,
    CachedMoverFn,
    RunMoverFn,
    assert_audit_json_schema,
    assert_synth_swizzle_json_schema,
    assert_tune_json_schema,
    find_ptx_artifact,
    get_lower_stats,
)


def test_t3_c24_phase6_bf16_i128_descriptor_and_audit_combo(
    cached_mover: CachedMoverFn,
    run_mover: RunMoverFn,
    e2e_session_dir: Path,
    tmp_path: Path,
) -> None:
    """T3-C24 (`F29 x F30 x F31 x F32`): Combined BF16/FP16 finiteness + 128B alignment
    lowering + repo-wide `mover audit` across Phase 6 fixtures and production MAX audit dir.
    """
    bf16_src = PHASE6_7_FIXTURES_DIR / "t1_f30_bf16_fp16_fast_math.mojo"
    ll_out = tmp_path / "c24_bf16.ll"
    l_res = run_mover(
        "lower",
        bf16_src,
        "--target-accelerator",
        "sm_80",
        "--emit",
        "llvm",
        "-o",
        ll_out,
        "--json",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    stats = get_lower_stats(l_res.json())
    assert int(stats.get("fp_fast_math_added", 0)) >= 1, stats

    desc_src = PHASE6_7_FIXTURES_DIR / "t1_f31_i128_and_descriptor.mojo"
    desc_ll = tmp_path / "c24_desc.ll"
    d_res = run_mover("lower", desc_src, "--comments", "--emit", "llvm", "-o", desc_ll, "--json")
    assert d_res.returncode == 0, f"{d_res.stdout}\n{d_res.stderr}"
    d_stats = get_lower_stats(d_res.json())
    assert int(d_stats.get("mem_aligns_upgraded", 0)) >= 1, d_stats

    audit_dir = REPO_ROOT / "benchmarks" / "upstream_max_audit"
    assert audit_dir.is_dir(), f"Missing {audit_dir}"
    a_res = cached_mover(
        "audit",
        audit_dir,
        "--target-accelerator",
        "sm_80",
        "--cache-dir",
        e2e_session_dir / "f29_audit_cache",
        "--json",
        timeout=600.0,
    )
    assert a_res.returncode in (0, 1), f"{a_res.stdout}\n{a_res.stderr}"
    assert_audit_json_schema(a_res.json())


def test_t3_c25_synth_swizzle_with_race_free_and_mma_tma_sm80(
    cached_mover: CachedMoverFn,
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C25 (`F33 x F34 x F35`): Synthesize a bank-conflict-free swizzle via
    `mover synth-swizzle`, embed it in a GPU kernel with `prove_race_free()`,
    `prove_mma_fragment_layout`, and `prove_tma_swizzle_box`, verify & lower on `sm_80`.
    """
    s_res = cached_mover(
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
    stride = 64 + int(s_data["pad_elems"])
    total_elems = 32 * stride

    src = tmp_path / "c25_swizzle_race_mma_tma.mojo"
    src.write_text(
        "from std.memory import AddressSpace, Pointer, stack_allocation\n"
        "from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def c25_combined_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):\n"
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
        "    var lane_id = tid & 31\n"
        "    var mma_row = lane_id >> 2\n"
        "    var mma_col = (lane_id & 3) * 2\n"
        '    # @prove_mma_fragment_layout["m16n8k16_bf16", "C"](lane_id, 0, mma_row, mma_col)\n'
        "    # @prove_race_free()\n"
        "    out_ptr[tid] = Float32(smem[31 - tid]) + Float32(mma_row + mma_col)\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        ctx.enqueue_function[c25_combined_kernel](\n"
        "            d_out.unsafe_ptr(), grid_dim=1, block_dim=32\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )

    v_res = run_mover("verify", src, "--comments", "--target-accelerator", "sm_80", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    assert v_res.json().get("ok") is True

    ptx_base = tmp_path / "c25_out.ptx"
    l_res = run_mover(
        "lower",
        src,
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


def test_t3_c26_race_free_mma_tma_kernel_tuned_sm80(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C26 (`F34 x F35 x F37`): A race-free + TMA-verified GPU loop kernel is certified
    and Pareto-ranked by `mover tune --target-accelerator sm_80 --comments --json`.
    """
    src = tmp_path / "c26_race_tma_tune.mojo"
    src.write_text(
        "from std.memory import AddressSpace, Pointer, stack_allocation\n"
        "from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def c26_tuned_smem_kernel(out_ptr: Pointer[Float32, MutAnyOrigin], iters_arg: Int64):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @requires(bdim == 32)\n"
        "    var n = Int(iters_arg)\n"
        "    # @requires(n >= 1 and n <= 8)\n"
        "    var smem = stack_allocation[\n"
        "        1024, BFloat16, alignment=128, address_space=AddressSpace.shared\n"
        "    ]()\n"
        "    # @prove_tma_swizzle_box[128](smem, 16, 64, 2)\n"
        "    var acc = Float32(0.0)\n"
        "    for k in range(n):\n"
        "        smem[tid] = BFloat16(tid + k)\n"
        "        barrier()\n"
        "        acc += Float32(smem[31 - tid])\n"
        "        barrier()\n"
        "    # @prove_race_free()\n"
        "    out_ptr[tid] = acc\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        ctx.enqueue_function[c26_tuned_smem_kernel](\n"
        "            d_out.unsafe_ptr(), Int64(4), grid_dim=1, block_dim=32\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )

    t_res = run_mover("tune", src, "--target-accelerator", "sm_80", "--comments", "--json")
    assert t_res.returncode == 0, f"{t_res.stdout}\n{t_res.stderr}"
    variants = assert_tune_json_schema(t_res.json())
    assert len(variants) >= 3, variants


def test_t3_c27_multiversion_output_fed_into_mover_tune_sm80(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C27 (`F36 x F37`): `mover multiversion` synthesizes a verified fast-path kernel
    which is then Pareto-tuned by `mover tune --target-accelerator sm_80 --json`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    mv_out = tmp_path / "c27_multiversioned.mojo"
    m_res = run_mover(
        "multiversion",
        src,
        "-o",
        mv_out,
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert m_res.returncode == 0, f"{m_res.stdout}\n{m_res.stderr}"
    assert mv_out.exists(), mv_out

    t_res = run_mover("tune", mv_out, "--target-accelerator", "sm_80", "--json")
    assert t_res.returncode == 0, f"{t_res.stdout}\n{t_res.stderr}"
    variants = assert_tune_json_schema(t_res.json())
    assert len(variants) >= 3, variants
