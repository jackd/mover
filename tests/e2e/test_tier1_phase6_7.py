"""Tier 1 Opaque-Box E2E Tests for Phases 6 & 7 (`F29`-`F37`, 23 tests).

STRICT OPAQUE-BOX INVARIANT:
Zero imports from `mover` or `src/mover/*`. Every test interacts exclusively via
subprocess CLI invocations, exit codes, `--json` payloads, and emitted IR/PTX/docs.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from e2e.conftest import (
    PHASE6_7_FIXTURES_DIR,
    REPO_ROOT,
    CachedArtifactFn,
    CachedMoverFn,
    RunMoverFn,
    assert_audit_json_schema,
    assert_synth_swizzle_json_schema,
    assert_tune_json_schema,
    cached_python_script,
    extract_llvm_fn,
    find_ptx_artifact,
    get_lower_stats,
)

# ===========================================================================
# Feature F29: Verbatim Production MAX Audit & PTX Opportunity Scanner (2)
# ===========================================================================


def test_t1_f29_01_ptx_opportunity_scanner_json_five_families(
    tmp_path: Path,
) -> None:
    """T1-F29-01: `benchmarks/upstream_max_audit/scan_opportunities.py --arch sm_80 --json`
    covers >= 5 verbatim MAX kernel families with required PTX metric keys.
    """
    _ = tmp_path
    scanner = REPO_ROOT / "benchmarks" / "upstream_max_audit" / "scan_opportunities.py"
    assert scanner.exists(), f"Missing Phase 6A PTX opportunity scanner: {scanner}"
    res = cached_python_script(scanner, "--arch", "sm_80", "--no-write-md", "--json", timeout=600.0)
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()

    entries = data.get("kernels") or data.get("families") or data.get("matrix")
    assert isinstance(entries, list) and len(entries) >= 5, (
        f"Expected >= 5 verbatim MAX kernel families in scanner JSON: {data}"
    )
    required_ptx_keys = {
        "div_s64",
        "rem_s64",
        "b8_loads",
        "v4_loads",
        "nan_guards",
        "branches",
        "barriers",
        "smem_ops",
    }
    for entry in entries:
        assert isinstance(entry, dict), entry
        metrics = entry.get("ptx_metrics") or entry.get("ptx_totals") or entry
        missing = required_ptx_keys - set(metrics.keys())
        assert not missing, f"Scanner entry missing PTX metric keys {sorted(missing)}: {entry}"
        for k in required_ptx_keys:
            assert isinstance(metrics[k], int) and metrics[k] >= 0, (k, metrics[k])


def test_t1_f29_02_audit_and_suggest_on_upstream_max_audit(
    cached_mover: CachedMoverFn,
    run_mover: RunMoverFn,
    e2e_session_dir: Path,
) -> None:
    """T1-F29-02: `mover audit` and `mover suggest` operate cleanly on verbatim MAX harnesses
    under `benchmarks/upstream_max_audit/`.
    """
    audit_dir = REPO_ROOT / "benchmarks" / "upstream_max_audit"
    assert audit_dir.is_dir(), f"Missing {audit_dir}"
    mojo_files = sorted(audit_dir.glob("*.mojo"))
    assert len(mojo_files) >= 5, f"Expected >= 5 verbatim MAX harnesses, found {mojo_files}"

    cdir = e2e_session_dir / "f29_audit_cache"
    a_res = cached_mover(
        "audit",
        audit_dir,
        "--target-accelerator",
        "sm_80",
        "--cache-dir",
        cdir,
        "--json",
        timeout=600.0,
    )
    assert a_res.returncode in (0, 1), f"Unexpected tool error: {a_res.stdout}\n{a_res.stderr}"
    a_data = a_res.json()
    assert_audit_json_schema(a_data)
    assert a_data["files_scanned"] >= 5, a_data

    s_res = run_mover(
        "suggest",
        mojo_files[0],
        "--target-accelerator",
        "sm_80",
        "--json",
        timeout=180.0,
    )
    assert s_res.returncode == 0, f"{s_res.stdout}\n{s_res.stderr}"
    s_data = s_res.json()
    assert isinstance(s_data.get("suggestions"), list), s_data


# ===========================================================================
# Feature F30: Production BF16/FP16 Float Analysis & Lowering (3)
# ===========================================================================


def test_t1_f30_01_bf16_fp16_address_space_isfinite_verified(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F30-01: BF16/FP16 `requires_isfinite` with `address_space=AddressSpace.global`/
    `shared` verifies cleanly on `sm_80` with zero failures.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f30_bf16_fp16_fast_math.mojo"
    res = cached_mover("verify", src, "--target-accelerator", "sm_80", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True, data
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    assert data["summary"]["proven"] >= 3, data


def test_t1_f30_02_bf16_fp16_lower_emits_nnan_and_fast_math_stats(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F30-02: `mover lower --emit llvm` on BF16/FP16 verified kernels emits `nnan`
    fast-math flags and reports `fp_fast_math_added >= 1`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f30_bf16_fp16_fast_math.mojo"
    res, out_ll = cached_artifact(
        "lower",
        src,
        emit="llvm",
        extra_args=("--target-accelerator", "sm_80", "--json"),
        suffix="_f30_sm80.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True, data
    stats = get_lower_stats(data)
    assert int(stats.get("fp_fast_math_added", 0)) >= 1, stats
    ir_text = out_ll.read_text(encoding="utf-8")
    _, fn_ir = extract_llvm_fn(ir_text, "bf16_global_shared_fast_math_kernel")
    assert "nnan" in fn_ir, f"Expected nnan fast-math flag in lowered BF16 IR:\n{fn_ir[:800]}"


def test_t1_f30_03_packed_i128_bitcast_load_preserves_finiteness(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F30-03: Packed 128-bit (`8 x float16` / `i128` bitcast) load preserves finiteness
    proven from `requires_isfinite(in_ptr)` and lowers cleanly to `sm_80` PTX.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f30_bf16_fp16_fast_math.mojo"
    v_res = cached_mover("verify", src, "--target-accelerator", "sm_80", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    fp16_obs = v_res.obligations_for("fp16_packed_i128_load_kernel")
    assert fp16_obs and all(ob.get("status") == "PROVEN" for ob in fp16_obs), fp16_obs

    l_res, out_base = cached_artifact(
        "lower",
        src,
        emit="asm",
        extra_args=("--target-accelerator", "sm_80", "--json"),
        suffix="_f30_sm80.ptx",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "__mover_" not in ptx_text


# ===========================================================================
# Feature F31: Multi-Level LayoutTensor, i128 Align & Stdlib Summaries (2)
# ===========================================================================


def test_t1_f31_01_i128_128b_align_upgrades_and_implicit_align(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F31-01: 128B-aligned `i128`/vector load & store verify cleanly and `mover lower
    --emit llvm` upgrades alignment (including loads/stores without pre-existing align token).
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f31_i128_and_descriptor.mojo"
    v_res = cached_mover("verify", src, "--comments", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    obs = v_res.obligations_for("fn_i128_aligned_load_store")
    assert obs and all(ob.get("status") == "PROVEN" for ob in obs), obs

    l_res, out_ll = cached_artifact(
        "lower",
        src,
        emit="llvm",
        extra_args=("--comments", "--json"),
        suffix="_f31.ll",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    stats = get_lower_stats(l_res.json())
    assert int(stats.get("mem_aligns_upgraded", 0)) >= 1, stats
    ir_text = out_ll.read_text(encoding="utf-8")
    _, fn_ir = extract_llvm_fn(ir_text, "fn_i128_aligned_load_store")
    assert re.search(r"align\s+(?:16|32|64|128)\b", fn_ir), fn_ir


def test_t1_f31_02_nested_descriptor_gep_and_pure_helper_summary(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F31-02: Nested struct descriptor GEP + tiny pure pointer helper verify cleanly
    via multi-level `extractvalue` and selective pure wrapper summaries.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f31_i128_and_descriptor.mojo"
    v_res = cached_mover("verify", src, "--comments", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    obs = v_res.obligations_for("fn_nested_descriptor_pure_helper")
    assert obs and all(ob.get("status") == "PROVEN" for ob in obs), obs


# ===========================================================================
# Feature F32: Verified Minimal-Diff Production MAX Patches (2)
# ===========================================================================


def test_t1_f32_01_patched_production_max_kernels_verify_and_lower_sm80(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F32-01: Patched production MAX kernels under `benchmarks/upstream_max_audit/`
    verify 100% under `--deny-warnings` and lower cleanly to `sm_80` PTX.
    """
    audit_dir = REPO_ROOT / "benchmarks" / "upstream_max_audit"
    assert audit_dir.is_dir(), f"Missing {audit_dir}"
    patched = sorted(audit_dir.glob("*patched*.mojo")) + sorted(
        (audit_dir / "patched").glob("*.mojo") if (audit_dir / "patched").is_dir() else []
    )
    assert len(patched) >= 3, (
        f"Expected >= 3 verified minimal-diff Phase 6C patched kernels under {audit_dir}, "
        f"found {patched}"
    )

    for kfile in patched[:3]:
        v_res = run_mover(
            "verify",
            kfile,
            "--comments",
            "--target-accelerator",
            "sm_80",
            "--deny-warnings",
            "--json",
            timeout=180.0,
        )
        assert v_res.returncode == 0, f"{kfile.name}: {v_res.stdout}\n{v_res.stderr}"
        v_data = v_res.json()
        assert v_data.get("ok") is True, v_data
        assert v_data["summary"]["failed"] == 0, v_data
        assert v_data["summary"]["unknown"] == 0, v_data
        assert v_data.get("warnings", []) == [], v_data

    out_base = tmp_path / "f32_patched.ptx"
    l_res = run_mover(
        "lower",
        patched[0],
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--deny-warnings",
        "--emit",
        "asm",
        "-o",
        out_base,
        "--json",
        timeout=180.0,
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "__mover_" not in ptx_text


def test_t1_f32_02_research_note_11_opportunity_matrix_and_gpu_table() -> None:
    """T1-F32-02: Research Note 11 exists with the Production Opportunity Matrix and
    live batched Colab GPU benchmark table.
    """
    note = REPO_ROOT / "docs" / "research" / "11-phase6-verbatim-max-audit.md"
    assert note.exists(), f"Missing Research Note 11: {note}"
    text = note.read_text(encoding="utf-8")
    assert "Opportunity Matrix" in text or "opportunity matrix" in text.lower(), note
    assert "GPU" in text and ("ms" in text or "us" in text or "speedup" in text.lower()), note
    assert "|" in text and "---" in text, "Expected markdown tables in Research Note 11"


# ===========================================================================
# Feature F33: Moonshot 7.1 — `mover synth-swizzle` (3)
# ===========================================================================


def test_t1_f33_01_synth_swizzle_bf16_32x64_z3_verified_under_10s(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F33-01: `mover synth-swizzle --rows 32 --cols 64 --dtype bfloat16 --width 8 --json`
    returns `z3_verified=True` with valid schema in under 10s.
    """
    res = cached_mover(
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
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.elapsed_s < 10.0, f"Expected < 10s synthesis, took {res.elapsed_s:.2f}s"
    data = res.json()
    assert_synth_swizzle_json_schema(data, require_verified=True)
    assert float(data["elapsed_ms"]) < 10_000.0, data


def test_t1_f33_02_synth_swizzle_dtypes_and_row_col_access(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F33-02: `mover synth-swizzle` supports `float32`, `float8`/`int8`, non-power-of-2
    column counts, and `--access row_col` with Z3-verified layouts.
    """
    cases = [
        ("--rows", "32", "--cols", "32", "--dtype", "float32", "--width", "1", "--access", "col"),
        ("--rows", "32", "--cols", "48", "--dtype", "float32", "--width", "4", "--access", "row"),
        ("--rows", "32", "--cols", "64", "--dtype", "int8", "--width", "16", "--access", "row_col"),
    ]
    for args in cases:
        res = cached_mover("synth-swizzle", *args, "--json")
        assert res.returncode == 0, f"args={args}: {res.stdout}\n{res.stderr}"
        data = res.json()
        assert_synth_swizzle_json_schema(data, require_verified=True)


def test_t1_f33_03_synth_swizzle_emitted_formula_verifies_sm80(
    cached_mover: CachedMoverFn,
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F33-03: The Mojo swizzle expression emitted by `mover synth-swizzle` embeds into a
    GPU kernel and passes `mover verify --comments --target-accelerator sm_80`.
    """
    s_res = cached_mover(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "64",
        "--dtype",
        "float32",
        "--width",
        "4",
        "--json",
    )
    assert s_res.returncode == 0, f"{s_res.stdout}\n{s_res.stderr}"
    s_data = s_res.json()
    assert_synth_swizzle_json_schema(s_data, require_verified=True)
    mojo_expr = s_data["mojo_expr"].strip()
    pad_elems = int(s_data["pad_elems"])
    stride = 64 + pad_elems
    total_elems = 32 * stride

    kernel_src = tmp_path / "f33_synthesized_swizzle.mojo"
    kernel_src.write_text(
        "from std.memory import AddressSpace, Pointer, stack_allocation\n"
        "from max.gpu import block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def synthesized_swizzle_kernel(out_ptr: Pointer[Float32, MutAnyOrigin]):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @requires(bdim == 32)\n"
        "    var row = tid\n"
        "    var col = 0\n"
        f"    var smem = stack_allocation[{total_elems}, Float32, alignment=16, "
        "address_space=AddressSpace.shared]()\n"
        f"    var idx = {mojo_expr}\n"
        "    var p = smem.unsafe_offset(idx)\n"
        "    # @prove_bank_conflict_free[16](p)\n"
        "    out_ptr[tid] = p.unsafe_load(0)\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        ctx.enqueue_function[synthesized_swizzle_kernel](\n"
        "            d_out.unsafe_ptr(), grid_dim=1, block_dim=32\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )

    v_res = run_mover(
        "verify",
        kernel_src,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True, v_data
    assert v_data["summary"]["proven"] >= 1, v_data


# ===========================================================================
# Feature F34: Moonshot 7.3 — Static GPU Shared-Memory Data-Race Verification (3)
# ===========================================================================


def test_t1_f34_01_race_free_disjoint_and_barrier_raw_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F34-01: Disjoint per-thread smem writes + barrier-separated RAW verify cleanly
    via `prove_race_free()` on `sm_80`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f34_race_free_smem.mojo"
    res = cached_mover("verify", src, "--target-accelerator", "sm_80", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True, data
    obs = res.obligations_for("smem_disjoint_and_raw_ok")
    assert obs and all(ob.get("status") == "PROVEN" for ob in obs), obs


def test_t1_f34_02_race_free_loop_with_trailing_barrier_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F34-02: Shared-memory loop with trailing `barrier()` verifies race-free on `sm_80`."""
    src = PHASE6_7_FIXTURES_DIR / "t1_f34_race_free_smem.mojo"
    res = cached_mover("verify", src, "--target-accelerator", "sm_80", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("smem_loop_trailing_barrier_ok")
    assert obs and all(ob.get("status") == "PROVEN" for ob in obs), obs


def test_t1_f34_03_race_free_comments_zero_assume_and_clean_ptx(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F34-03: `# @prove_race_free()` (`--comments`) verifies cleanly, emits zero
    `@llvm.assume` calls in LLVM IR, and zero `__mover_` symbols in `sm_80` PTX.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f34_race_free_comments.mojo"
    v_res = cached_mover("verify", src, "--comments", "--target-accelerator", "sm_80", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    assert v_res.json().get("ok") is True

    ll_res, out_ll = cached_artifact(
        "lower",
        src,
        emit="llvm",
        extra_args=("--comments", "--target-accelerator", "sm_80", "--json"),
        suffix="_f34_comments.ll",
    )
    assert ll_res.returncode == 0, f"{ll_res.stdout}\n{ll_res.stderr}"
    ir_text = out_ll.read_text(encoding="utf-8")
    _, fn_ir = extract_llvm_fn(ir_text, "comments_race_free_kernel")
    assert "@llvm.assume" not in fn_ir, f"prove_race_free must be verify-only:\n{fn_ir}"

    ptx_res, out_base = cached_artifact(
        "lower",
        src,
        emit="asm",
        extra_args=("--comments", "--target-accelerator", "sm_80", "--json"),
        suffix="_f34_comments.ptx",
    )
    assert ptx_res.returncode == 0, f"{ptx_res.stdout}\n{ptx_res.stderr}"
    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert ".entry" in ptx_text
    assert "__mover_" not in ptx_text


# ===========================================================================
# Feature F35: Moonshot 7.5 — MMA Fragment Layout & TMA Swizzle-Box Proofs (3)
# ===========================================================================


def test_t1_f35_01_mma_m16n8k16_bf16_operands_abcd_verified(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F35-01: Exact PTX ISA `m16n8k16_bf16` operands `"A"`, `"B"`, `"C"`, `"D"`
    verify cleanly in Z3 QF_BV on `sm_80`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f35_mma_tma_layouts.mojo"
    res = cached_mover("verify", src, "--target-accelerator", "sm_80", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("mma_m16n8k16_bf16_ok")
    assert len(obs) >= 4 and all(ob.get("status") == "PROVEN" for ob in obs), obs


def test_t1_f35_02_mma_f16_shapes_verified(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F35-02: `m16n8k8_f16` and `m16n8k16_f16` MMA fragment layouts verify cleanly."""
    src = PHASE6_7_FIXTURES_DIR / "t1_f35_mma_tma_layouts.mojo"
    res = cached_mover("verify", src, "--target-accelerator", "sm_80", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    obs = res.obligations_for("mma_f16_shapes_ok")
    assert len(obs) >= 3 and all(ob.get("status") == "PROVEN" for ob in obs), obs


def test_t1_f35_03_tma_swizzle_box_128_64_32_verified_zero_assume(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
) -> None:
    """T1-F35-03: `prove_tma_swizzle_box[128]`/`[64]`/`[32]` verify cleanly and emit zero
    `@llvm.assume` calls in lowered LLVM IR.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f35_mma_tma_layouts.mojo"
    v_res = cached_mover("verify", src, "--target-accelerator", "sm_80", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    obs = v_res.obligations_for("tma_swizzle_boxes_ok")
    assert len(obs) >= 3 and all(ob.get("status") == "PROVEN" for ob in obs), obs

    l_res, out_ll = cached_artifact(
        "lower",
        src,
        emit="llvm",
        extra_args=("--target-accelerator", "sm_80", "--json"),
        suffix="_f35_sm80.ll",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ir_text = out_ll.read_text(encoding="utf-8")
    _, fn_ir = extract_llvm_fn(ir_text, "tma_swizzle_boxes_ok")
    assert "@llvm.assume" not in fn_ir, f"prove_tma_swizzle_box must be verify-only:\n{fn_ir}"


# ===========================================================================
# Feature F36: Moonshot 7.2 — Proof-Guided Auto Multi-Versioning (2)
# ===========================================================================


def test_t1_f36_01_multiversion_dry_run_json_schema(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F36-01: `mover multiversion <file> --target-accelerator sm_80 --dry-run --json`
    synthesizes a uniform runtime guard and returns valid structured JSON.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    res = cached_mover(
        "multiversion",
        src,
        "--target-accelerator",
        "sm_80",
        "--dry-run",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True, data
    assert "guard" in data or "functions" in data or "source" in data, data


def test_t1_f36_02_multiversion_output_verifies_forbid_axioms_deny_warnings(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F36-02: `mover multiversion <file> -o <out>` emits a Mojo file that passes
    `mover verify --forbid-axioms --deny-warnings --target-accelerator sm_80`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    out_mojo = tmp_path / "f36_multiversioned.mojo"
    m_res = run_mover(
        "multiversion",
        src,
        "-o",
        out_mojo,
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert m_res.returncode == 0, f"{m_res.stdout}\n{m_res.stderr}"
    assert out_mojo.exists() and out_mojo.stat().st_size > 0, out_mojo

    v_res = run_mover(
        "verify",
        out_mojo,
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True, v_data
    assert v_data["axioms"] == [], v_data
    assert v_data["warnings"] == [], v_data


# ===========================================================================
# Feature F37: Moonshot 7.4 — Proof-Guided GPU Auto-Tuner `mover tune` (3)
# ===========================================================================


def test_t1_f37_01_tune_sm80_single_verify_and_pareto_ranking(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-F37-01: `mover tune <file> --target-accelerator sm_80 --comments --json`
    certifies via a single verification pass and evaluates `native_assume` plus
    `lower --loop-unroll {auto,disable,2,4}` with Pareto ranking.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    res = cached_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    variants = assert_tune_json_schema(data)
    names = {str(v["name"]) for v in variants}
    assert len(names) >= 3, f"Expected >= 3 evaluated tuning variants, got {names}"
    assert any("native" in n or "assume" in n for n in names), names
    assert any("unroll" in n or "lower" in n for n in names), names


def test_t1_f37_02_tune_offline_ptx_fallback_without_ptxas(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-F37-02: `mover tune` degrades gracefully to offline PTX metrics when `ptxas` is
    absent from `PATH` (no crash, valid Pareto JSON).
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    # Build a PATH that includes the venv bin and standard system dirs except any dir with ptxas
    venv_bin = str(Path(sys.prefix) / "bin")
    filtered_parts: list[str] = [venv_bin]
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if not p or p == venv_bin:
            continue
        if (Path(p) / "ptxas").exists():
            continue
        filtered_parts.append(p)
    no_ptxas_path = os.pathsep.join(filtered_parts)

    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--json",
        cwd=tmp_path,
        env_overrides={"PATH": no_ptxas_path},
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert_tune_json_schema(data)


def test_t1_f37_03_phase7_research_note_adr0009_and_skill_updated() -> None:
    """T1-F37-03: Research Note 12, ADR-0009, and `.agents/skills/mover-usage/SKILL.md`
    document Phase 7 moonshots, empirical kill-switches, and new CLI subcommands.
    """
    note12 = REPO_ROOT / "docs" / "research" / "12-phase7-moonshots-and-killswitches.md"
    adr9 = REPO_ROOT / "docs" / "decisions" / "ADR-0009-phase6-7-production-and-moonshots.md"
    skill = REPO_ROOT / ".agents" / "skills" / "mover-usage" / "SKILL.md"
    for doc in (note12, adr9, skill):
        assert doc.exists(), f"Missing Phase 7 documentation deliverable: {doc}"

    note_text = note12.read_text(encoding="utf-8")
    assert "kill-switch" in note_text.lower() or "kill switch" in note_text.lower(), note12
    assert "synth-swizzle" in note_text or "synth_swizzle" in note_text, note12
    assert "mover tune" in note_text or "tune" in note_text.lower(), note12

    skill_text = skill.read_text(encoding="utf-8")
    assert "synth-swizzle" in skill_text, skill
    assert "mover tune" in skill_text or "tune" in skill_text, skill
