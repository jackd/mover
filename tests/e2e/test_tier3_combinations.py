"""Tier 3 Opaque-Box E2E Tests: Pairwise & 3-Way Cross-Feature Combinations (`23` tests).

Tests realistic multi-feature interactions (`F1`-`F28`) across symlinked toolchains,
`--comments` desugaring, `ptrtoint` + strided/nested loops, hybrid SMT, explainable
counterexamples, per-instruction div/rem & aliasing lowering, native `.so`/`exe`
emission, 3-way `mover diff --lower`, `--mcpu`, `--loop-unroll`, sound float fast-math,
`mover suggest`, upstream MAX CPU/GPU kernels, Host->GPU zero-axiom launch + uniform
barriers + bank-conflict-free smem, multi-versioning + `verified_inbounds_*`,
interprocedural summaries + incremental Z3 cache, and `mover audit` + `candidate_preconditions`.
Zero modules from `mover` or `src/mover/*` are imported.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import sys
from pathlib import Path

from e2e.conftest import (
    FIXTURES_DIR,
    REPO_ROOT,
    CachedArtifactFn,
    CachedMoverFn,
    RunMoverFn,
    assert_audit_json_schema,
    assert_candidate_preconditions_schema,
    assert_exit1_verification_or_policy,
    assert_zero_axiom_max_swiglu_report,
    extract_asm_fn,
    extract_llvm_fn,
    find_max_kernel_file,
    find_ptx_artifact,
    get_lower_stats,
    has_warning,
    max_kernel_gpu_args,
    read_elf_e_type,
    run_mojo_build,
    run_native_binary,
)


def _parse_max_cpu_checksums(stdout: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in stdout.strip().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0].startswith("max_"):
            out[parts[0]] = float(parts[2])
    return out


def test_t3_c01_symlink_venv_comments_lower_emit_exe(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C01 (`F1 x F2 x F8`): Symlinked venv `mover lower --comments --emit exe` matches
    stock `mojo build`.
    """
    ext_venv = tmp_path / "ext_venv"
    os.symlink(Path(sys.prefix), ext_venv)
    symlink_python = ext_venv / "bin" / "python"

    src = FIXTURES_DIR / "t1_f2_comments.mojo"
    lower_exe = tmp_path / "c01_lower_exe"
    stock_exe = tmp_path / "c01_stock_exe"

    res = run_mover(
        "lower",
        src,
        "--comments",
        "--emit",
        "exe",
        "-o",
        lower_exe,
        "--json",
        python_exe=symlink_python,
        env_overrides={"PATH": "/usr/bin:/bin"},
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True

    stock_build = run_mojo_build("-O3", src, "-o", stock_exe)
    assert stock_build.returncode == 0, stock_build.stderr

    lower_run = run_native_binary(lower_exe)
    stock_run = run_native_binary(stock_exe)
    assert lower_run.returncode == 0, lower_run.stderr
    assert stock_run.returncode == 0, stock_run.stderr
    assert lower_run.stdout == stock_run.stdout
    assert lower_run.stdout.strip() == "T1_F2_COMMENTS_OK 78"


def test_t3_c02_comments_ptrtoint_strided_loop_and_div_lowering(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C02 (`F2 x F5 x F7`): `--comments --forbid-axioms` folds `Int(p) % 16 == 0`,
    upgrades align 16, & shifts div.
    """
    combo = tmp_path / "c02_combo.mojo"
    combo.write_text(
        "from std.memory import Pointer\n"
        "\n"
        "@no_inline\n"
        "def _c02_aligned_stride16(\n"
        "    p: Pointer[Float32, MutAnyOrigin],\n"
        "    sink: Pointer[Int64, MutAnyOrigin],\n"
        "    n: Int,\n"
        "):\n"
        "    # @requires(n >= 0 and n <= 65536 and n % 16 == 0)\n"
        "    # @requires_aligned[16](p)\n"
        "    if Int(p) % 16 == 0:\n"
        "        var i = 0\n"
        "        while i < n:\n"
        "            # @prove(i >= 0 and i + 16 <= n)\n"
        "            var v = p.unsafe_load[width=4, alignment=1](i)\n"
        "            p.unsafe_store[alignment=1](i, v * Float32(2.0))\n"
        "            var q = i // 16\n"
        "            var r = i % 16\n"
        "            sink.unsafe_store(0, Int64(q + r))\n"
        "            i += 16\n"
        "\n"
        "@no_inline\n"
        "def run_c02(\n"
        "    p: Pointer[Float32, MutAnyOrigin],\n"
        "    sink: Pointer[Int64, MutAnyOrigin],\n"
        "    n: Int,\n"
        "):\n"
        "    if n < 0 or n > 65536 or n % 16 != 0:\n"
        "        return\n"
        "    if Int(p) % 16 == 0:\n"
        "        _c02_aligned_stride16(p, sink, n)\n"
        "\n"
        "def main():\n"
        "    var a = List[Float32](length=64, fill=Float32(1.0))\n"
        "    var s = List[Int64](length=4, fill=Int64(0))\n"
        "    run_c02(a.unsafe_ptr(), s.unsafe_ptr(), 64)\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    out_ll = tmp_path / "c02.ll"
    res = run_mover(
        "lower",
        combo,
        "--comments",
        "--forbid-axioms",
        "--emit",
        "llvm",
        "-o",
        out_ll,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    stats = get_lower_stats(data)
    assert stats["branches_folded"] >= 1, stats
    assert stats["mem_aligns_upgraded"] >= 1, stats
    assert stats["div_rem_rewrites_applied"] >= 1, stats

    _, body = extract_llvm_fn(out_ll.read_text(encoding="utf-8"), "_c02_aligned_stride16")
    assert "@llvm.assume" not in body, body


def test_t3_c03_comments_span_counterexample_callee_loc_and_json_columns(
    cached_mover: CachedMoverFn,
) -> None:
    """T3-C03 (`F2 x F6 x F9`): `--comments` Span `call_requires` failure remaps callee loc,
    `len(s)`, & `column > 0`.
    """
    src = FIXTURES_DIR / "t2_f2_col_bug.mojo"
    callee_req_line = next(
        idx
        for idx, ln in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1)
        if "# @requires(len(s) >= 16)" in ln
    )
    res = cached_mover("verify", src, "--comments", "--json")
    assert_exit1_verification_or_policy(res)

    obs = [
        ob
        for ob in res.obligations_for("caller_bad_span_comment")
        if ob["kind"] == "call_requires" and ob["status"] == "FAILED"
    ]
    assert obs
    ob = obs[0]
    loc = ob.get("loc")
    assert isinstance(loc, dict), ob
    assert str(loc["file"]).endswith("t2_f2_col_bug.mojo")
    assert ".desugared" not in str(loc["file"])
    assert int(loc["column"]) > 0, loc

    callee_loc = ob.get("callee_requires_location")
    assert callee_loc is not None, ob
    if isinstance(callee_loc, dict):
        assert str(callee_loc.get("file", "")).endswith("t2_f2_col_bug.mojo")
        assert ".desugared" not in str(callee_loc.get("file", ""))
        assert int(callee_loc.get("line", 0)) == callee_req_line
    else:
        assert ".desugared" not in str(callee_loc)
        assert f"t2_f2_col_bug.mojo:{callee_req_line}" in str(callee_loc)

    cx = ob["counterexample"]
    assert any("len(s)" in k for k in cx), cx
    assert not any(re.search(r"arg\d+\.field\d+", k) for k in cx), cx
    assert isinstance(ob.get("hint"), str) and ob["hint"].strip(), ob


def test_t3_c04_pure_helper_hybrid_smt_uint64_div_lower_dce(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T3-C04 (`F3 x F4 x F7`): Pure `UInt64` division helper lowers with `memory(none)`, `0`
    assumes, and caller DCE.
    """
    res, ll_path = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f4_hybrid_smt.mojo",
        emit="llvm",
        extra_args=("--json",),
        suffix=".ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True

    ir_text = ll_path.read_text(encoding="utf-8")
    pure_hdr, pure_body = extract_llvm_fn(ir_text, "pure_u64_div_helper")
    assert "@llvm.assume" not in pure_body
    assert "lshr" in pure_body

    attr_match = re.search(r"#(\d+)", pure_hdr)
    has_mem_none = "memory(none)" in pure_hdr or "readnone" in pure_hdr
    if not has_mem_none and attr_match:
        grp = f"attributes #{attr_match.group(1)} ="
        has_mem_none = any(
            ln.startswith(grp) and ("memory(none)" in ln or "readnone" in ln)
            for ln in ir_text.splitlines()
        )
    assert has_mem_none, pure_hdr

    _, caller_body = extract_llvm_fn(ir_text, "caller_pure_u64")
    assert "pure_u64_div_helper" not in "\n".join(caller_body.splitlines()[1:]), caller_body


def test_t3_c05_gpu_sm80_addrspace_nested_stride_lower_deny_warnings(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T3-C05 (`F3 x F5 x F8`): `sm_80` shared-mem GPU kernel passes `lower --deny-warnings`
    & emits `ld/st.global.v4`.
    """
    res, out_base = cached_artifact(
        "lower",
        FIXTURES_DIR / "t1_f3_gpu_addrspace.mojo",
        emit="asm",
        extra_args=("--target-accelerator", "sm_80", "--deny-warnings", "--json"),
        suffix="_dw.ptx",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data.get("warnings") == []

    ptx_text = find_ptx_artifact(out_base).read_text(encoding="utf-8")
    assert "ld.global.v4" in ptx_text
    assert "st.global.v4" in ptx_text


def test_t3_c06_nonlinear_strided_tile_oob_minimized_loop_counterexample(
    cached_mover: CachedMoverFn,
) -> None:
    """T3-C06 (`F4 x F5 x F6`): Nonlinear strided tile tail OOB fails with resolved `step_k`
    loop counterexample.
    """
    res = cached_mover("verify", FIXTURES_DIR / "t2_f5_loop_ptr_traps.mojo", "--json")
    data = assert_exit1_verification_or_policy(res)
    assert data["summary"]["unknown"] == 0

    obs = res.obligations_for("fn_nonlinear_tile_tail_oob")
    assert obs and obs[0]["status"] == "FAILED", obs
    cx = obs[0]["counterexample"]
    assert "step_k" in cx, cx
    assert not any(k.startswith("%") or "phi" in k.lower() for k in cx), cx
    assert int(cx["b"]) * int(cx["block_sz"]) + int(cx["step_k"]) + 8 > int(cx["total_n"]), cx


def test_t3_c07_comments_zero_axiom_disjoint_slices_shared_lib_ctypes(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C07 (`F2 x F7 x F8`): Zero-axiom `--comments` C-ABI sub-slice `.so` lowers
    `!alias.scope` & runs via `ctypes`.
    """
    src = tmp_path / "c07_c_swiglu.mojo"
    src.write_text(
        "from std.memory import Pointer\n"
        "\n"
        "@no_inline\n"
        "def _c07_slice_worker(\n"
        "    gate: Span[Float32, MutAnyOrigin],\n"
        "    up: Span[Float32, MutAnyOrigin],\n"
        "    d: Int,\n"
        "):\n"
        "    # @requires(d > 0 and d <= len(gate) and d <= len(up) and (d & (d - 1)) == 0)\n"
        "    # @requires_disjoint_slices(gate, up)\n"
        "    for i in range(d):\n"
        "        # @invariant(i >= 0 and i <= d)\n"
        "        # @prove(i >= 0 and i < len(gate) and i < len(up))\n"
        "        var blk = i // d\n"
        "        gate[i] = gate[i] * up[i] + Float32(blk)\n"
        "\n"
        '@export("c_split_mul")\n'
        "@no_inline\n"
        'def c_split_mul(ptr: Pointer[Float32, MutAnyOrigin], d: Int64) abi("C"):\n'
        "    var di = Int(d)\n"
        "    if di <= 0 or di > 4096 or (di & (di - 1)) != 0:\n"
        "        return\n"
        "    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=ptr, length=di)\n"
        "    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=ptr.unsafe_offset(di), length=di)\n"
        "    # @prove_disjoint_slices(gate, up)\n"
        "    _c07_slice_worker(gate, up, di)\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    so_path = tmp_path / "libc07.so"
    res = run_mover(
        "lower",
        src,
        "--comments",
        "--forbid-axioms",
        "--deny-warnings",
        "--emit",
        "shared-lib",
        "-o",
        so_path,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data["axioms"] == []
    assert "c_split_mul" in data.get("functions_checked", []), data.get("functions_checked")
    stats = get_lower_stats(data)
    assert stats["alias_scopes_added"] >= 1, stats
    assert read_elf_e_type(so_path) == 3

    lib = ctypes.CDLL(str(so_path))
    fn = lib.c_split_mul
    fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    fn.restype = None

    arr_ty = ctypes.c_float * 16
    buf = arr_ty(*(float(i + 1) for i in range(16)))
    fn(buf, 8)
    for i in range(8):
        expected = float(i + 1) * float(i + 9)
        assert math.isclose(float(buf[i]), expected, rel_tol=1e-6), (i, buf[i], expected)


def test_t3_c08_pitfall4_three_way_diff_and_emit_exe_equivalence(
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
    tmp_path: Path,
) -> None:
    """T3-C08 (`F7 x F8 x F9`): Pitfall 4 copy kernel has `call_insns_lower == 0` and
    bit-exact `--emit exe` output.
    """
    src = FIXTURES_DIR / "t1_f9_diff_workbench.mojo"
    diff_res = cached_mover("diff", src, "--lower", "--json")
    assert diff_res.returncode == 0, f"{diff_res.stdout}\n{diff_res.stderr}"
    row = diff_res.diff_row_for("kernel_pitfall4_copy")
    assert row["call_insns_verified"] >= 1, row
    assert row["call_insns_lower"] == 0, row

    lower_res, lower_exe = cached_artifact(
        "lower",
        src,
        emit="exe",
        extra_args=("--json",),
        suffix="_exe",
    )
    assert lower_res.returncode == 0, f"{lower_res.stdout}\n{lower_res.stderr}"

    off_exe = tmp_path / "c08_off_exe"
    off_build = run_mojo_build(
        "-O3",
        "-I",
        REPO_ROOT / "mojo",
        "-D",
        "MOVER_MODE=off",
        src,
        "-o",
        off_exe,
    )
    assert off_build.returncode == 0, off_build.stderr

    r_low = run_native_binary(lower_exe)
    r_off = run_native_binary(off_exe)
    assert r_low.returncode == 0 and r_off.returncode == 0
    assert r_low.stdout == r_off.stdout


def test_t3_c09_unparsed_comments_warning_blocks_diff_lower_until_comments_enabled(
    cached_mover: CachedMoverFn,
) -> None:
    """T3-C09 (`F2 x F3 x F9`): `mover diff --lower --deny-warnings` blocks forgotten
    `--comments` then passes with `--comments`.
    """
    src = FIXTURES_DIR / "t1_f2_comments.mojo"
    r_blocked = cached_mover("diff", src, "--lower", "--deny-warnings", "--json")
    d_blocked = assert_exit1_verification_or_policy(r_blocked)
    assert has_warning(d_blocked, "UNPARSED_COMMENT_CONTRACTS"), d_blocked

    r_ok = cached_mover("diff", src, "--comments", "--lower", "--deny-warnings", "--json")
    assert r_ok.returncode == 0, f"{r_ok.stdout}\n{r_ok.stderr}"
    d_ok = r_ok.json()
    assert d_ok.get("ok") is True
    assert d_ok.get("codegen_diff")
    assert isinstance(d_ok.get("lower_stats"), dict)


def test_t3_c10_dyn_pow2_and_exact_div_emit_exe_edge_inputs_and_zero_idiv(
    cached_artifact: CachedArtifactFn,
    tmp_path: Path,
) -> None:
    """T3-C10 (`F4 x F7 x F8`): Dynamic pow2 & exact div `--emit exe` matches
    `MOVER_MODE=off` across edge inputs with 0 `idiv`.
    """
    src = FIXTURES_DIR / "t1_f7_lowering.mojo"
    l_exe_res, lower_exe = cached_artifact(
        "lower", src, emit="exe", extra_args=("--json",), suffix="_exe"
    )
    b_exe_res, assume_exe = cached_artifact(
        "build", src, emit="exe", extra_args=("--json",), suffix="_b_exe"
    )
    l_asm_res, lower_asm = cached_artifact(
        "lower", src, emit="asm", extra_args=("--json",), suffix=".s"
    )
    assert l_exe_res.returncode == 0, f"{l_exe_res.stdout}\n{l_exe_res.stderr}"
    assert b_exe_res.returncode == 0, f"{b_exe_res.stdout}\n{b_exe_res.stderr}"
    assert l_asm_res.returncode == 0, f"{l_asm_res.stdout}\n{l_asm_res.stderr}"

    off_exe = tmp_path / "c10_off_exe"
    off_build = run_mojo_build(
        "-O3",
        "-I",
        REPO_ROOT / "mojo",
        "-D",
        "MOVER_MODE=off",
        src,
        "-o",
        off_exe,
    )
    assert off_build.returncode == 0, off_build.stderr

    out_low = run_native_binary(lower_exe)
    out_ass = run_native_binary(assume_exe)
    out_off = run_native_binary(off_exe)
    assert out_low.returncode == 0 and out_ass.returncode == 0 and out_off.returncode == 0
    assert out_low.stdout == out_off.stdout
    assert out_ass.stdout == out_off.stdout

    asm_body = extract_asm_fn(lower_asm.read_text(encoding="utf-8"), "fn_dyn_pow2_div_rem")
    assert not re.search(r"^\s*(?:idiv|div)[qlwb]?\b", asm_body, re.MULTILINE), asm_body


def test_t3_c11_nested_loop_noalias_and_align16_three_way_diff(
    cached_mover: CachedMoverFn,
) -> None:
    """T3-C11 (`F5 x F7 x F9`): Nested loop 3-way `diff --lower` upgrades inner `align 16` &
    folds bounds.
    """
    res = cached_mover("diff", FIXTURES_DIR / "t1_f5_loops_ptrtoint.mojo", "--lower", "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    lower_stats = data.get("lower_stats", {})
    assert lower_stats.get("mem_aligns_upgraded", 0) >= 2, lower_stats
    assert lower_stats.get("branches_folded", 0) >= 2, lower_stats

    row = res.diff_row_for("fn_nested_child_fact_export")
    assert (
        row["branch_insns_lower"] < row["branch_insns_off"]
        or row["insns_lower"] <= row["insns_off"]
    ), row
    assert row["branch_insns_lower"] <= row["branch_insns_off"], row


def test_t3_c12_upstream_max_gpu_rmsnorm_three_way_ptx_diff(
    cached_mover: CachedMoverFn,
) -> None:
    """T3-C12 (`F2 x F9 x F10`): Upstream MAX `max_rms_norm_gpu_block` 3-way `sm_80` PTX diff
    shows `v4 >= 6`, `byte == 0`, `div == 0`.
    """
    gpu_src = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm.mojo"
    res = cached_mover(
        "diff",
        gpu_src,
        "--comments",
        "--lower",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert res.json().get("ok") is True
    row = res.diff_row_for("max_rms_norm_gpu_block")
    assert row["v4_mem_insns_lower"] >= 6, row
    assert row["v4_mem_insns_lower"] > row["v4_mem_insns_off"], row
    assert row["byte_mem_insns_lower"] == 0, row
    assert row["byte_mem_insns_lower"] < row["byte_mem_insns_off"], row
    assert row["div_insns_lower"] == 0, row


def test_t3_c13_upstream_max_cpu_kernels_lower_emit_exe_checksum_parity(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C13 (`F7 x F8 x F10`): Upstream MAX CPU suite compiled via `mover lower --comments
    --emit exe` matches stock `mojo build -O3`.
    """
    orig = (REPO_ROOT / "benchmarks" / "max_kernels" / "max_cpu_kernels.mojo").read_text(
        encoding="utf-8"
    )
    fast_src = tmp_path / "fast_max_cpu.mojo"
    fast_src.write_text(
        orig.replace("comptime TRIALS = 9", "comptime TRIALS = 1")
        + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )

    lower_exe = tmp_path / "max_cpu_lower_exe"
    off_exe = tmp_path / "max_cpu_off_exe"

    l_res = run_mover("lower", fast_src, "--comments", "--emit", "exe", "-o", lower_exe, "--json")
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"

    off_build = run_mojo_build("-O3", fast_src, "-o", off_exe)
    assert off_build.returncode == 0, off_build.stderr

    r_low = run_native_binary(lower_exe, timeout=120.0)
    r_off = run_native_binary(off_exe, timeout=120.0)
    assert r_low.returncode == 0, r_low.stderr
    assert r_off.returncode == 0, r_off.stderr

    chk_low = _parse_max_cpu_checksums(r_low.stdout)
    chk_off = _parse_max_cpu_checksums(r_off.stdout)
    for kname in (
        "max_rms_norm_cpu",
        "max_softmax_step3_cpu",
        "max_rope_apply_cpu",
        "max_gather_checked_cpu",
    ):
        assert kname in chk_low and kname in chk_off, (chk_low, chk_off)
        assert math.isclose(chk_low[kname], chk_off[kname], rel_tol=1e-5, abs_tol=1e-5), (
            kname,
            chk_low[kname],
            chk_off[kname],
        )


def test_t3_c14_skill_recipe_cli_execution_on_zero_axiom_max_swiglu(
    cached_mover: CachedMoverFn,
) -> None:
    """T3-C14 (`F1 x F9 x F10`): `mover-usage` skill recipe runs cleanly on zero-axiom
    `max_swiglu_fused`.
    """
    skill_path = REPO_ROOT / ".agents" / "skills" / "mover-usage" / "SKILL.md"
    assert skill_path.exists(), f"Missing {skill_path}"
    skill_text = skill_path.read_text(encoding="utf-8")

    kfile = find_max_kernel_file("max_swiglu_fused")
    gpu_args = max_kernel_gpu_args(kfile)
    v_res = cached_mover(
        "verify",
        kfile,
        "--comments",
        "--deny-warnings",
        *gpu_args,
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    is_standalone = assert_zero_axiom_max_swiglu_report(v_res.json())
    policy_args = ("--forbid-axioms", "--deny-warnings") if is_standalone else ("--deny-warnings",)

    res = cached_mover(
        "diff",
        kfile,
        "--comments",
        "--lower",
        *policy_args,
        *gpu_args,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    if is_standalone:
        assert data["axioms"] == []
    else:
        assert [
            ax for ax in data.get("axioms", []) if "max_swiglu_fused" in str(ax.get("function", ""))
        ] == []
    assert data["warnings"] == []
    assert isinstance(data.get("lower_stats"), dict)
    for key in (
        "ok",
        "summary",
        "obligations",
        "axioms",
        "warnings",
        "codegen_diff",
        "lower_stats",
    ):
        assert key in data, f"Missing expected top-level key {key!r}"
    assert "forbid-axioms" in skill_text


def test_t3_c15_suggest_then_annotate_drops_suggestions(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C15 (`F2 x F13 x F14`): Adding `--comments` contracts proposed by `mover suggest`
    strictly reduces remaining suggestions.
    """
    raw_src = tmp_path / "c15_raw.mojo"
    raw_src.write_text(
        "from std.memory import Pointer\n\n"
        "@no_inline\n"
        "def c15_scale_kernel(\n"
        "    a: Pointer[Float32, MutAnyOrigin],\n"
        "    out_p: Pointer[Float32, MutAnyOrigin],\n"
        "    n: Int,\n"
        "    scale: Float32,\n"
        ") -> Int:\n"
        "    for i in range(n):\n"
        "        out_p.unsafe_store(i, a.unsafe_load(i) * scale + Float32(0.5))\n"
        "    return n\n\n"
        "def main():\n"
        "    var a = List[Float32](length=16, fill=Float32(2.0))\n"
        "    var o = List[Float32](length=16, fill=Float32(0.0))\n"
        "    _ = c15_scale_kernel(a.unsafe_ptr(), o.unsafe_ptr(), 16, Float32(0.5))\n"
        f'\n# cache_nonce: {tmp_path}_raw\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}_raw"\n',
        encoding="utf-8",
    )

    ann_src = tmp_path / "c15_annotated.mojo"
    ann_src.write_text(
        "from std.memory import Pointer\n\n"
        "@no_inline\n"
        "def c15_scale_kernel(\n"
        "    a: Pointer[Float32, MutAnyOrigin],\n"
        "    out_p: Pointer[Float32, MutAnyOrigin],\n"
        "    n: Int,\n"
        "    scale: Float32,\n"
        ") -> Int:\n"
        "    # @requires(n >= 4 and n <= 1024 and n % 4 == 0)\n"
        "    # @requires_aligned[16](a)\n"
        "    # @requires_aligned[16](out_p)\n"
        "    # @requires_disjoint(a, out_p)\n"
        "    # @requires_isfinite(a)\n"
        "    # @requires_positive(scale)\n"
        "    for i in range(n):\n"
        "        # @invariant(i >= 0 and i <= n)\n"
        "        out_p.unsafe_store(i, a.unsafe_load(i) * scale + Float32(0.5))\n"
        "    return n\n\n"
        "def main():\n"
        "    var a = List[Float32](length=16, fill=Float32(2.0))\n"
        "    var o = List[Float32](length=16, fill=Float32(0.0))\n"
        "    var pa = a.unsafe_ptr()\n"
        "    var po = o.unsafe_ptr()\n"
        '    # @axiom_aligned[16, "host aligned"](pa)\n'
        '    # @axiom_aligned[16, "host aligned"](po)\n'
        '    # @axiom_disjoint["distinct host buffers"](pa, po)\n'
        '    # @axiom_isfinite["host finite"](pa)\n'
        "    _ = c15_scale_kernel(pa, po, 16, Float32(0.5))\n"
        f'\n# cache_nonce: {tmp_path}_ann\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}_ann"\n',
        encoding="utf-8",
    )

    r_raw = run_mover("suggest", raw_src, "--json")
    assert r_raw.returncode == 0, f"{r_raw.stdout}\n{r_raw.stderr}"
    raw_suggestions = r_raw.json()["suggestions"]
    assert len(raw_suggestions) >= 1, r_raw.json()

    r_ann = run_mover("suggest", ann_src, "--comments", "--json")
    assert r_ann.returncode == 0, f"{r_ann.stdout}\n{r_ann.stderr}"
    ann_suggestions = r_ann.json()["suggestions"]
    assert len(ann_suggestions) < len(raw_suggestions), (
        f"Expected fewer suggestions after annotating: raw={len(raw_suggestions)}, "
        f"annotated={len(ann_suggestions)}"
    )


def test_t3_c16_comments_float_fast_math_and_mcpu_lower(
    cached_artifact: CachedArtifactFn,
    tmp_path: Path,
) -> None:
    """T3-C16 (`F2 x F11 x F13`): `--comments` float fast-math lowered with `--mcpu native
    --emit exe` matches stock `mojo build -O3` output.
    """
    src = FIXTURES_DIR / "t1_f13_float_fast_math.mojo"
    res, lower_exe = cached_artifact(
        "lower",
        src,
        emit="exe",
        extra_args=("--comments", "--mcpu", "native", "--json"),
        suffix="_c16_fp_native_exe",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    stats = get_lower_stats(data)
    assert stats.get("fp_fast_math_added", 0) >= 1, stats

    stock_exe = tmp_path / "c16_stock_exe"
    build = run_mojo_build("-O3", src, "-o", stock_exe)
    assert build.returncode == 0, build.stderr

    out_low = run_native_binary(lower_exe)
    out_stk = run_native_binary(stock_exe)
    assert out_low.returncode == 0, out_low.stderr
    assert out_stk.returncode == 0, out_stk.stderr
    assert out_low.stdout.startswith("T1_F13_OK"), out_low.stdout
    assert out_low.stdout == out_stk.stdout


def test_t3_c17_gpu_unroll_disable_on_quant_matmul_sm80(
    cached_artifact: CachedArtifactFn,
) -> None:
    """T3-C17 (`F2 x F12 x F15`): `max_gpu_quant_matmul.mojo` lowered with `--loop-unroll
    disable --target-accelerator sm_80 --emit llvm` emits `!llvm.loop.unroll.disable`.
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_quant_matmul.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    res, out_ll = cached_artifact(
        "lower",
        kfile,
        emit="llvm",
        extra_args=(
            "-O",
            "0",
            "--comments",
            "--target-accelerator",
            "sm_80",
            "--loop-unroll",
            "disable",
            "--json",
        ),
        suffix="_c17_quant_unroll_disable.ll",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    stats = get_lower_stats(data)
    assert stats.get("loop_unroll_hints_added", 0) >= 1, stats
    assert "llvm.loop.unroll.disable" in out_ll.read_text(encoding="utf-8")


def test_t3_c18_gpu_diff_lower_unroll_on_flash_attention_sm80(
    cached_mover: CachedMoverFn,
) -> None:
    """T3-C18 (`F9 x F12 x F16`): `mover diff --lower --loop-unroll disable` on
    `max_gpu_flash_attention.mojo` (`sm_80`) succeeds and reports unroll hints.
    """
    kfile = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_flash_attention.mojo"
    assert kfile.exists(), f"Missing Phase 4 kernel {kfile}"
    res = cached_mover(
        "diff",
        kfile,
        "--comments",
        "--lower",
        "--loop-unroll",
        "disable",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data.get("ok") is True
    assert data.get("codegen_diff"), data
    stats = get_lower_stats(data)
    assert stats.get("loop_unroll_hints_added", 0) >= 1, stats


def test_t3_c19_host_gpu_zero_axiom_with_uniform_barrier_and_bank_conflict_free(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C19 (`F19 x F20 x F22`): Zero-axiom Host->GPU `DeviceContext` launch of a
    shared-memory kernel combining uniform `barrier()` and `prove_bank_conflict_free`
    verifies under `--forbid-axioms --deny-warnings` and lowers cleanly to `sm_80` PTX.
    """
    src = tmp_path / "c19_host_gpu_smem.mojo"
    src.write_text(
        "from std.memory import AddressSpace, Pointer, stack_allocation\n"
        "from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n"
        "from mover import (\n"
        "    prove_bank_conflict_free,\n"
        "    requires,\n"
        "    requires_aligned,\n"
        "    requires_disjoint,\n"
        "    verified_inbounds_load,\n"
        "    verified_inbounds_store,\n"
        ")\n\n"
        "def c19_smem_kernel(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "):\n"
        "    requires_aligned[16](out_ptr)\n"
        "    requires_aligned[16](in_ptr)\n"
        "    requires_disjoint(out_ptr, in_ptr)\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    requires(bdim == 32 and gdim == 1)\n"
        "    var smem = stack_allocation[\n"
        "        64, Float32, alignment=16, address_space=AddressSpace.shared\n"
        "    ]()\n"
        "    prove_bank_conflict_free(smem.unsafe_offset(tid))\n"
        "    verified_inbounds_store(smem, 64, tid, in_ptr[tid])\n"
        "    barrier()\n"
        "    out_ptr[tid] = verified_inbounds_load(smem, 64, 31 - tid)\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        ctx.enqueue_function[c19_smem_kernel](\n"
        "            d_out.unsafe_ptr(),\n"
        "            d_in.unsafe_ptr(),\n"
        "            grid_dim=1,\n"
        "            block_dim=32,\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )

    v_res = run_mover(
        "verify",
        src,
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True
    assert v_data["axioms"] == [], v_data
    assert v_data["entrypoint_preconditions"] == [], v_data
    assert v_data["warnings"] == [], v_data

    ptx_base = tmp_path / "c19_out.ptx"
    l_res = run_mover(
        "lower",
        src,
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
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


def test_t3_c20_multiversion_inbounds_lower_and_exe_parity(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C20 (`F23 x F24 x F8`): Multi-versioned kernel combining runtime alignment guard,
    `verified_inbounds_load`/`store`, and `mover lower --emit exe` achieves bit-exact
    parity against stock `mojo build -O3`.
    """
    src = tmp_path / "c20_mv_inbounds.mojo"
    src.write_text(
        "from std.memory import Pointer, stack_allocation\n"
        "from mover import (\n"
        "    verified_div_pow2,\n"
        "    verified_inbounds_load,\n"
        "    verified_inbounds_store,\n"
        "    verified_load,\n"
        "    verified_store,\n"
        ")\n\n"
        "@no_inline\n"
        "def c20_mv_copy(\n"
        "    dst: Pointer[Float32, MutAnyOrigin],\n"
        "    src: Pointer[Float32, MutAnyOrigin],\n"
        "    n: Int,\n"
        "):\n"
        "    if n <= 0 or n > 1024:\n"
        "        return\n"
        "    if Int(dst) % 16 == 0 and Int(src) % 16 == 0 and n % 4 == 0:\n"
        "        var vecs = verified_div_pow2[4](n)\n"
        "        for v in range(vecs):\n"
        "            var off = v * 4\n"
        "            var x = verified_load[4, 16](src, off)\n"
        "            verified_store[4, 16](dst, off, x + Float32(1.0))\n"
        "    else:\n"
        "        for i in range(n):\n"
        "            var x = verified_inbounds_load(src, n, i)\n"
        "            verified_inbounds_store(dst, n, i, x + Float32(1.0))\n\n"
        "def main():\n"
        "    var a = stack_allocation[16, Float32, alignment=16]()\n"
        "    var b = stack_allocation[16, Float32, alignment=16]()\n"
        "    for i in range(16):\n"
        "        a[i] = Float32(i)\n"
        "        b[i] = Float32(0.0)\n"
        "    c20_mv_copy(b, a, 12)\n"
        "    var s1 = Int(b[0] + b[11])\n"
        "    c20_mv_copy(b.unsafe_offset(1), a.unsafe_offset(1), 7)\n"
        "    var s2 = Int(b[1] + b[7])\n"
        '    print("C20_OK", s1, s2)\n',
        encoding="utf-8",
    )

    lower_exe = tmp_path / "c20_lower_exe"
    l_res = run_mover(
        "lower",
        src,
        "--forbid-axioms",
        "--deny-warnings",
        "--emit",
        "exe",
        "-o",
        lower_exe,
        "--json",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    assert l_res.json().get("ok") is True

    stock_exe = tmp_path / "c20_stock_exe"
    b_stk = run_mojo_build("-O3", "-I", str(REPO_ROOT / "mojo"), src, "-o", stock_exe)
    assert b_stk.returncode == 0, b_stk.stderr

    out_low = run_native_binary(lower_exe)
    out_stk = run_native_binary(stock_exe)
    assert out_low.returncode == 0, out_low.stderr
    assert out_stk.returncode == 0, out_stk.stderr
    assert out_low.stdout.strip() == "C20_OK 13 10"
    assert out_low.stdout == out_stk.stdout


def test_t3_c21_verified_intrinsics_failure_candidate_precondition_repair_and_cache(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C21 (`F24 x F26 x F27`): Unguarded `verified_inbounds_load` emits non-axiom
    `candidate_preconditions`; after repair, Z3 cache hits across a 3-line comment shift
    with exact `+3` line remapping.
    """
    cdir = tmp_path / "c21_cache"
    src = tmp_path / "c21_inbounds.mojo"
    buggy = (
        '"""c21 verified_inbounds_load fixture."""\n\n'
        "from mover import requires, verified_inbounds_load\n\n"
        "@no_inline\n"
        "def c21_get(s: Span[Float32, MutAnyOrigin], idx: Int) -> Float32:\n"
        "    return verified_inbounds_load(s, idx)\n\n"
        "def main():\n"
        "    var xs = List[Float32](length=8, fill=Float32(1.0))\n"
        "    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=xs.unsafe_ptr(), length=8)\n"
        "    _ = c21_get(sp, 2)\n"
    )
    src.write_text(buggy, encoding="utf-8")

    r_fail = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert_exit1_verification_or_policy(r_fail)
    failed = [ob for ob in r_fail.obligations_for("c21_get") if ob.get("status") == "FAILED"]
    assert failed, r_fail.json()
    assert_candidate_preconditions_schema(failed[0], require_nonempty=True)

    fixed = buggy.replace(
        "    return verified_inbounds_load(s, idx)\n",
        "    requires(idx >= 0 and idx < len(s))\n    return verified_inbounds_load(s, idx)\n",
    )
    src.write_text(fixed, encoding="utf-8")

    r_ok1 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert r_ok1.returncode == 0, f"{r_ok1.stdout}\n{r_ok1.stderr}"
    d_ok1 = r_ok1.json()
    assert d_ok1["cache"]["misses"] >= 1, d_ok1
    lines1 = [ob["loc"]["line"] for ob in d_ok1["obligations"]]

    src.write_text("# shift 1\n# shift 2\n# shift 3\n" + fixed, encoding="utf-8")
    r_ok2 = run_mover("verify", src, "--cache-dir", cdir, "--json")
    assert r_ok2.returncode == 0, f"{r_ok2.stdout}\n{r_ok2.stderr}"
    d_ok2 = r_ok2.json()
    assert d_ok2["cache"]["hits"] >= 1, d_ok2
    assert d_ok2["cache"]["misses"] == 0, d_ok2
    lines2 = [ob["loc"]["line"] for ob in d_ok2["obligations"]]
    assert lines2 == [ln + 3 for ln in lines1], (lines1, lines2)


def test_t3_c22_interproc_float_summary_lower_nnan_preserved_on_cache_hit(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C22 (`F25 x F13 x F26`): `mover lower --emit llvm` on interprocedural float
    summaries emits `nnan` on cold miss AND replays identical `fp_fast_math_added >= 1`
    on warm Z3 cache hit.
    """
    src = FIXTURES_DIR / "t1_f25_interproc_mojo.mojo"
    cdir = tmp_path / "c22_cache"
    out1 = tmp_path / "c22_cold.ll"
    out2 = tmp_path / "c22_warm.ll"

    r1 = run_mover(
        "lower", src, "-O", "0", "--emit", "llvm", "-o", out1, "--cache-dir", cdir, "--json"
    )
    assert r1.returncode == 0, f"{r1.stdout}\n{r1.stderr}"
    d1 = r1.json()
    assert d1["cache"]["misses"] >= 1, d1
    assert get_lower_stats(d1).get("fp_fast_math_added", 0) >= 1, d1

    r2 = run_mover(
        "lower", src, "-O", "0", "--emit", "llvm", "-o", out2, "--cache-dir", cdir, "--json"
    )
    assert r2.returncode == 0, f"{r2.stdout}\n{r2.stderr}"
    d2 = r2.json()
    assert d2["cache"]["hits"] >= 1, d2
    assert d2["cache"]["misses"] == 0, d2
    assert get_lower_stats(d2).get("fp_fast_math_added", 0) >= 1, d2
    _, ir2 = extract_llvm_fn(out2.read_text(encoding="utf-8"), "fn_caller_uses_summaries")
    assert "nnan" in ir2, ir2


def test_t3_c23_audit_mixed_comments_and_candidate_preconditions_policy(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T3-C23 (`F25 x F27 x F28`): `mover audit` over a mixed pure-Mojo + `--comments`
    interprocedural repo passes `--forbid-axioms --deny-warnings`, while a failing sibling
    exposes `candidate_preconditions` via `mover verify --comments --json`.
    """
    repo = tmp_path / "c23_repo"
    repo.mkdir()
    cdir = tmp_path / "c23_cache"

    (repo / "pure_interproc.mojo").write_text(
        "from mover import ensures_nonneg, prove_nonneg, requires_isfinite\n\n"
        "@no_inline\n"
        "def m_nonneg(x: Float32) -> Float32:\n"
        "    requires_isfinite(x)\n"
        "    var y = abs(x)\n"
        "    ensures_nonneg(y)\n"
        "    return y\n\n"
        "@no_inline\n"
        "def m_caller(x: Float32) -> Float32:\n"
        "    requires_isfinite(x)\n"
        "    var y = m_nonneg(x)\n"
        "    prove_nonneg(y)\n"
        "    return y\n\n"
        "def main():\n"
        "    _ = m_caller(Float32(2.0))\n",
        encoding="utf-8",
    )
    (repo / "comments_interproc.mojo").write_text(
        "# @requires_isfinite(x)\n"
        "# @ensures_nonneg(result)\n"
        "@no_inline\n"
        "def c_nonneg(x: Float32) -> Float32:\n"
        "    return abs(x)\n\n"
        "@no_inline\n"
        "def c_caller(x: Float32) -> Float32:\n"
        "    # @requires_isfinite(x)\n"
        "    var y = c_nonneg(x)\n"
        "    # @prove_nonneg(y)\n"
        "    return y\n\n"
        "def main():\n"
        "    _ = c_caller(Float32(2.0))\n",
        encoding="utf-8",
    )

    r_aud = run_mover(
        "audit",
        repo,
        "--forbid-axioms",
        "--deny-warnings",
        "--cache-dir",
        cdir,
        "--json",
    )
    assert r_aud.returncode == 0, f"{r_aud.stdout}\n{r_aud.stderr}"
    d_aud = r_aud.json()
    assert_audit_json_schema(d_aud)
    assert d_aud["ok"] is True
    assert d_aud["files_passed"] == 2
    assert d_aud["axioms_total"] == 0
    assert d_aud["entrypoint_preconditions_total"] == 0
    assert d_aud["warnings_total"] == 0

    broken = repo / "needs_req.mojo"
    broken.write_text(
        "@no_inline\n"
        "def c_missing_req(x: Float32) -> Float32:\n"
        "    # @prove_isfinite(x)\n"
        "    return x\n\n"
        "def main():\n"
        "    _ = c_missing_req(Float32(1.0))\n",
        encoding="utf-8",
    )
    r_aud2 = run_mover("audit", repo, "--cache-dir", cdir, "--json")
    assert r_aud2.returncode == 1, f"{r_aud2.stdout}\n{r_aud2.stderr}"
    assert r_aud2.json()["files_failed"] == 1

    r_ver = run_mover("verify", broken, "--comments", "--cache-dir", cdir, "--json")
    assert_exit1_verification_or_policy(r_ver)
    failed = [ob for ob in r_ver.obligations_for("c_missing_req") if ob.get("status") == "FAILED"]
    assert failed, r_ver.json()
    assert_candidate_preconditions_schema(failed[0], require_nonempty=True)
