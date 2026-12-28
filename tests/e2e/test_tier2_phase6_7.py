"""Tier 2 Opaque-Box E2E Boundary/Negative Tests for Phases 6 & 7 (`F29`-`F37`, 19 tests).

STRICT OPAQUE-BOX INVARIANT:
Zero imports from `mover` or `src/mover/*`. Every test interacts exclusively via
subprocess CLI invocations, exit codes, `--json` payloads, and emitted IR/PTX artifacts.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from e2e.conftest import (
    PHASE6_7_FIXTURES_DIR,
    REPO_ROOT,
    CachedMoverFn,
    RunMoverFn,
    assert_exit1_verification_or_policy,
    assert_exit2_json_error,
    assert_mma_fragment_witness,
    assert_race_free_witness,
    cached_python_script,
    extract_llvm_fn,
    run_python_script,
)

# ===========================================================================
# Feature F29: Verbatim Production MAX Audit & Scanner Boundaries (2)
# ===========================================================================


def test_t2_f29_01_scanner_invalid_arch_fails_closed() -> None:
    """T2-F29-01: `scan_opportunities.py` rejects an invalid `--arch` cleanly with non-zero exit."""
    scanner = REPO_ROOT / "benchmarks" / "upstream_max_audit" / "scan_opportunities.py"
    assert scanner.exists(), f"Missing {scanner}"
    res = run_python_script(scanner, "--arch", "sm_999_invalid", "--json")
    assert res.returncode != 0, f"Expected non-zero exit for invalid --arch: {res.stdout}"


def test_t2_f29_02_scanner_strictly_read_only_on_repo() -> None:
    """T2-F29-02: `scan_opportunities.py --arch sm_80 --json` does not mutate any `.mojo`
    harness files under `benchmarks/upstream_max_audit/`.
    """
    audit_dir = REPO_ROOT / "benchmarks" / "upstream_max_audit"
    scanner = audit_dir / "scan_opportunities.py"
    assert scanner.exists(), f"Missing {scanner}"
    mojo_files = sorted(audit_dir.glob("*.mojo"))
    assert mojo_files, f"No .mojo harnesses under {audit_dir}"
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in mojo_files}
    res = cached_python_script(scanner, "--arch", "sm_80", "--no-write-md", "--json", timeout=600.0)
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in mojo_files}
    assert before == after, "scan_opportunities.py mutated .mojo harness files!"


# ===========================================================================
# Feature F30: BF16/FP16 Float Analysis & Lowering Soundness Traps (2)
# ===========================================================================


def test_t2_f30_01_bf16_missing_isfinite_fails_and_no_nnan(
    cached_mover: CachedMoverFn,
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F30-01: Unannotated BF16 `prove_isfinite(x)` fails verification (`rc == 1`) and
    `mover lower` fails closed without emitting an artifact.
    """
    src = PHASE6_7_FIXTURES_DIR / "t2_f30_bf16_fp16_traps.mojo"
    v_res = cached_mover("verify", src, "--comments", "--json")
    assert_exit1_verification_or_policy(v_res)
    obs = v_res.obligations_for("bf16_unannotated_fail")
    assert any(ob.get("status") == "FAILED" for ob in obs), obs

    out_ll = tmp_path / "f30_fail.ll"
    l_res = run_mover("lower", src, "--comments", "--emit", "llvm", "-o", out_ll, "--json")
    assert_exit1_verification_or_policy(l_res)
    assert not out_ll.exists(), f"Failed lower must not emit {out_ll}"


def test_t2_f30_02_bf16_fp16_fadd_fmul_never_emit_ninf(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F30-02: Soundness invariant — BF16/FP16 `fadd`/`fmul` on finite operands can
    overflow to infinity and MUST NEVER emit `ninf` in lowered LLVM IR.
    """
    src = tmp_path / "f30_no_ninf.mojo"
    src.write_text(
        "from std.memory import Pointer\n\n"
        '@export("bf16_add_mul_only")\n'
        "@no_inline\n"
        "def bf16_add_mul_only(\n"
        "    out_p: Pointer[BFloat16, MutAnyOrigin],\n"
        "    a: BFloat16,\n"
        "    b: BFloat16,\n"
        ') abi("C") -> BFloat16:\n'
        "    # @requires_isfinite(a)\n"
        "    # @requires_isfinite(b)\n"
        "    var s = a + b\n"
        "    var p = a * b\n"
        "    out_p.unsafe_store(0, s + p)\n"
        "    return s + p\n\n"
        "def main():\n"
        "    var buf = List[BFloat16](length=4, fill=BFloat16(1.0))\n"
        "    _ = bf16_add_mul_only(buf.unsafe_ptr(), BFloat16(1.0), BFloat16(2.0))\n",
        encoding="utf-8",
    )
    out_ll = tmp_path / "f30_no_ninf.ll"
    l_res = run_mover("lower", src, "--comments", "--emit", "llvm", "-o", out_ll, "--json")
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ir_text = out_ll.read_text(encoding="utf-8")
    _, fn_ir = extract_llvm_fn(ir_text, "bf16_add_mul_only")
    assert not re.search(r"\b(?:fadd|fmul)\b[^\n]*\bninf\b", fn_ir), (
        f"Soundness violation: BF16 fadd/fmul must NEVER emit ninf:\n{fn_ir}"
    )


# ===========================================================================
# Feature F31: i128 Alignment & Impure Helper Summary Traps (2)
# ===========================================================================


def test_t2_f31_01_unaligned_16b_offset_rejected_by_prove_aligned_128(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F31-01: A 16B-aligned pointer shifted by +16 bytes is rejected by `prove_aligned[128]`."""
    src = PHASE6_7_FIXTURES_DIR / "t2_f31_i128_and_impure_traps.mojo"
    res = cached_mover("verify", src, "--comments", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_unaligned_16b_offset_fail")
    assert any(ob.get("status") == "FAILED" for ob in obs), obs


def test_t2_f31_02_impure_looping_helper_fails_closed(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F31-02: An impure/looping helper returning a shifted pointer is NOT unsafely
    summarized; caller's `prove_aligned[16]` fails closed (`FAILED` or `UNKNOWN`).
    """
    src = PHASE6_7_FIXTURES_DIR / "t2_f31_i128_and_impure_traps.mojo"
    res = cached_mover("verify", src, "--comments", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("fn_impure_helper_summary_fail")
    assert any(ob.get("status") in ("FAILED", "UNKNOWN") for ob in obs), obs


# ===========================================================================
# Feature F32: Verified Minimal-Diff Production MAX Patch Soundness (1)
# ===========================================================================


def test_t2_f32_01_mutated_patched_max_kernel_fails_verification(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F32-01: Stripping `# @requires*` preconditions from a patched Phase 6C MAX kernel
    while leaving its `# @prove_*` / `verified_*` obligations causes `mover verify` to fail
    (`rc == 1`).
    """
    audit_dir = REPO_ROOT / "benchmarks" / "upstream_max_audit"
    patched = sorted(audit_dir.glob("*patched*.mojo")) + sorted(
        (audit_dir / "patched").glob("*.mojo") if (audit_dir / "patched").is_dir() else []
    )
    assert patched, f"Expected >= 1 patched Phase 6C kernel under {audit_dir}"
    orig_text = patched[0].read_text(encoding="utf-8")
    has_prove = bool(re.search(r"#\s*@prove\b|#\s*@prove_|verified_", orig_text))
    mutated_lines: list[str] = []
    injected_prove = False
    for line in orig_text.splitlines():
        if re.search(r"#\s*@requires\b|#\s*@requires_|requires_aligned|requires_isfinite", line):
            if not has_prove and not injected_prove and "# @requires_aligned" in line:
                mutated_lines.append(line.replace("# @requires_aligned", "# @prove_aligned", 1))
                injected_prove = True
            continue
        mutated_lines.append(line)
    mutated_text = "\n".join(mutated_lines) + "\n"
    assert mutated_text != orig_text, f"Expected preconditions to strip in {patched[0]}"

    mutated = tmp_path / f"mutated_{patched[0].name}"
    mutated.write_text(mutated_text, encoding="utf-8")
    res = run_mover(
        "verify",
        mutated,
        "--comments",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert_exit1_verification_or_policy(res)


# ===========================================================================
# Feature F33: `mover synth-swizzle` Boundary & Error Envelopes (2)
# ===========================================================================


def test_t2_f33_01_synth_swizzle_impossible_or_zero_width_fails_closed(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F33-01: Invalid `--width 0` or impossible bounds fail closed with exit code `1` or `2`."""
    res = cached_mover(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "64",
        "--dtype",
        "bfloat16",
        "--width",
        "0",
        "--json",
    )
    assert res.returncode in (1, 2), f"Expected exit 1 or 2, got {res.returncode}: {res.stdout}"
    if res.returncode == 2:
        assert_exit2_json_error(res)
    else:
        data = res.json()
        assert data.get("z3_verified") is False or data.get("ok") is False, data


def test_t2_f33_02_synth_swizzle_invalid_dtype_exits_2_json_error(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F33-02: Invalid `--dtype` exits `2` (never crashes with traceback)."""
    res = cached_mover(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "64",
        "--dtype",
        "bogus_fp99",
        "--width",
        "4",
        "--json",
    )
    assert res.returncode == 2, f"Expected exit 2, got {res.returncode}: {res.stdout}\n{res.stderr}"
    assert "Traceback" not in res.stderr, res.stderr


# ===========================================================================
# Feature F34: `prove_race_free` Negative & Fail-Closed Traps (3)
# ===========================================================================


def test_t2_f34_01_same_phase_smem_race_fails_with_witness(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F34-01: Same-phase shared-memory RAW race fails with `SHARED_MEM_RACE` and
    `{"tid1", "tid2", "offset"}` witness.
    """
    src = PHASE6_7_FIXTURES_DIR / "t2_f34_race_traps.mojo"
    res = cached_mover("verify", src, "--comments", "--target-accelerator", "sm_80", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("smem_same_phase_raw_race")
    failed = [ob for ob in obs if ob.get("status") == "FAILED"]
    assert failed, obs
    assert_race_free_witness(failed[0])


def test_t2_f34_02_missing_loop_trailing_barrier_catches_race(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F34-02: Loop missing its trailing `barrier()` triggers a cross-iteration
    `SHARED_MEM_RACE` failure with `{"tid1", "tid2", "offset"}` witness.
    """
    src = PHASE6_7_FIXTURES_DIR / "t2_f34_race_traps.mojo"
    res = cached_mover("verify", src, "--comments", "--target-accelerator", "sm_80", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("smem_loop_missing_trailing_barrier_race")
    failed = [ob for ob in obs if ob.get("status") == "FAILED"]
    assert failed, obs
    assert_race_free_witness(failed[0])


def test_t2_f34_03_race_fails_closed_build_and_lower_no_artifact(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F34-03: Both `mover build` and `mover lower` fail closed (`rc == 1`) on a racing
    kernel and MUST NOT emit `-o` artifacts.
    """
    src = PHASE6_7_FIXTURES_DIR / "t2_f34_race_traps.mojo"
    for subcmd in ("build", "lower"):
        out_ptx = tmp_path / f"f34_{subcmd}_blocked.ptx"
        res = run_mover(
            subcmd,
            src,
            "--comments",
            "--target-accelerator",
            "sm_80",
            "--emit",
            "asm",
            "-o",
            out_ptx,
            "--json",
        )
        assert_exit1_verification_or_policy(res)
        assert not out_ptx.exists(), f"Blocked {subcmd} must not create {out_ptx}"


# ===========================================================================
# Feature F35: MMA Fragment Layout & TMA Swizzle-Box Negative Traps (3)
# ===========================================================================


def test_t2_f35_01_mma_off_by_one_fails_with_exact_witness(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F35-01: Off-by-one MMA coordinate bug fails `prove_mma_fragment_layout` with exact
    `{"lane_id", "reg_idx", "got_row", "got_col", "expected_row", "expected_col"}` witness.
    """
    src = PHASE6_7_FIXTURES_DIR / "t2_f35_mma_tma_traps.mojo"
    res = cached_mover("verify", src, "--comments", "--target-accelerator", "sm_80", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("mma_off_by_one_bug")
    failed = [ob for ob in obs if ob.get("status") == "FAILED"]
    assert failed, obs
    cx = assert_mma_fragment_witness(failed[0])
    assert cx["got_col"] == cx["expected_col"] + 1, cx


def test_t2_f35_02_tma_misaligned_base_and_bad_box_width_fail(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F35-02: Misaligned TMA shared-memory base (+16B vs 128B) and non-multiple box-row
    byte width (34B vs 64B) both fail `prove_tma_swizzle_box`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t2_f35_mma_tma_traps.mojo"
    res = cached_mover("verify", src, "--comments", "--target-accelerator", "sm_80", "--json")
    assert_exit1_verification_or_policy(res)
    obs = res.obligations_for("tma_misaligned_base_and_width_bug")
    failed = [ob for ob in obs if ob.get("status") == "FAILED"]
    assert len(failed) >= 2, f"Expected both TMA violations to fail, got: {obs}"


def test_t2_f35_03_tma_invalid_swizzle_bytes_rejected(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F35-03: Invalid `swizzle_bytes` (not in `{32, 64, 128}`) is rejected cleanly
    (`rc` 1 or 2).
    """
    src = tmp_path / "f35_bad_swizzle_bytes.mojo"
    src.write_text(
        "from std.memory import AddressSpace, Pointer, stack_allocation\n"
        "from max.gpu import block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def bad_tma_swizzle_param(out_ptr: Pointer[Float32, MutAnyOrigin]):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @requires(bdim == 32)\n"
        "    var smem = stack_allocation[\n"
        "        256, BFloat16, alignment=128, address_space=AddressSpace.shared\n"
        "    ]()\n"
        "    # @prove_tma_swizzle_box[48](smem, 16, 24, 2)\n"
        "    out_ptr[tid] = Float32(smem[tid])\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        ctx.enqueue_function[bad_tma_swizzle_param](\n"
        "            d_out.unsafe_ptr(), grid_dim=1, block_dim=32\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )
    res = run_mover("verify", src, "--comments", "--target-accelerator", "sm_80", "--json")
    assert res.returncode in (1, 2), f"Expected failure for swizzle_bytes=48: {res.stdout}"
    assert "Traceback" not in res.stderr, res.stderr


# ===========================================================================
# Feature F36: `mover multiversion` Read-Only & Error Envelope Traps (2)
# ===========================================================================


def test_t2_f36_01_multiversion_read_only_on_input_file(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F36-01: `mover multiversion <file> --dry-run --json` never modifies the input file."""
    src_orig = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    work_copy = tmp_path / "f36_readonly_copy.mojo"
    work_copy.write_text(src_orig.read_text(encoding="utf-8"), encoding="utf-8")
    before = hashlib.sha256(work_copy.read_bytes()).hexdigest()

    res = run_mover(
        "multiversion",
        work_copy,
        "--target-accelerator",
        "sm_80",
        "--dry-run",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    after = hashlib.sha256(work_copy.read_bytes()).hexdigest()
    assert before == after, "mover multiversion --dry-run mutated input file!"


def test_t2_f36_02_multiversion_missing_file_exits_2_json_error(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F36-02: `mover multiversion` on a missing file exits `2` with structured JSON error."""
    missing = tmp_path / "does_not_exist_f36.mojo"
    res = run_mover("multiversion", missing, "--dry-run", "--json")
    assert_exit2_json_error(res, expected_types="FileNotFoundError")


# ===========================================================================
# Feature F37: `mover tune` Fail-Closed & Error Envelope Traps (2)
# ===========================================================================


def test_t2_f37_01_tune_fails_closed_on_failing_proof(
    cached_mover: CachedMoverFn,
) -> None:
    """T2-F37-01: `mover tune` fails closed (`rc == 1`) on a failing proof without emitting
    an unsafe variant recommendation.
    """
    src = PHASE6_7_FIXTURES_DIR / "t2_f34_race_traps.mojo"
    res = cached_mover("tune", src, "--target-accelerator", "sm_80", "--comments", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert not data.get("recommended"), f"Failing tune must not emit recommendation: {data}"


def test_t2_f37_02_tune_missing_file_or_bad_arch_exits_2_json_error(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T2-F37-02: `mover tune` on a missing file exits `2` with structured JSON error."""
    missing = tmp_path / "does_not_exist_f37.mojo"
    res = run_mover("tune", missing, "--target-accelerator", "sm_80", "--json")
    assert_exit2_json_error(res, expected_types="FileNotFoundError")
