"""Tier 4 Opaque-Box E2E Tests: Multi-Step Realistic Agent & Kernel-Author Workflows (`6` tests).

Simulates complete end-to-end user and AI-agent lifecycles across diagnosis, repair,
`--forbid-axioms` / `--deny-warnings` policy gates, 3-way `mover diff --lower`,
native `.o` / `.so` (`ctypes.CDLL`) / `--emit exe` execution, offline `sm_80` GPU
verification & PTX vectorization, zero-import `--comments` fork maintenance,
upstream MAX `max_swiglu_fused` deployment, and `.agents/skills/mover-usage/SKILL.md`.
Zero modules from `mover` or `src/mover/*` are imported.
"""

from __future__ import annotations

import ctypes
import math
import re
from pathlib import Path
from typing import Any

from e2e.conftest import (
    FIXTURES_DIR,
    REPO_ROOT,
    CachedArtifactFn,
    CachedMoverFn,
    RunMoverFn,
    assert_exit1_verification_or_policy,
    assert_exit2_json_error,
    assert_zero_axiom_max_swiglu_report,
    find_max_kernel_file,
    find_ptx_artifact,
    get_lower_stats,
    has_warning,
    max_kernel_gpu_args,
    read_elf_e_type,
    run_mojo_build,
    run_native_binary,
)


def _alloc_aligned_float_buffer(
    values: list[float],
    align: int = 16,
) -> tuple[Any, Any]:
    """Allocate a 16-byte aligned `ctypes` float array (keeping backing buffer alive)."""
    n = len(values)
    raw = ctypes.create_string_buffer(n * ctypes.sizeof(ctypes.c_float) + align)
    base_addr = ctypes.addressof(raw)
    aligned_addr = (base_addr + (align - 1)) & ~(align - 1)
    arr_type = ctypes.c_float * n
    arr = arr_type.from_address(aligned_addr)
    for idx, val in enumerate(values):
        arr[idx] = float(val)
    return raw, arr


def _assert_numerical_output_parity(stdout_a: str, stdout_b: str) -> None:
    """Assert numerical parity between two benchmark/kernel stdout streams (ignoring ns timers)."""
    lines_a = [ln.strip() for ln in stdout_a.strip().splitlines() if ln.strip()]
    lines_b = [ln.strip() for ln in stdout_b.strip().splitlines() if ln.strip()]
    assert lines_a and len(lines_a) == len(lines_b), (stdout_a, stdout_b)

    if stdout_a == stdout_b:
        return

    for la, lb in zip(lines_a, lines_b, strict=True):
        pa = la.split()
        pb = lb.split()
        # Standard 3-column benchmark output: `<kernel_name> <median_ns> <checksum>`
        if len(pa) == 3 and len(pb) == 3 and pa[0] == pb[0]:
            assert math.isclose(float(pa[2]), float(pb[2]), rel_tol=1e-5, abs_tol=1e-5), (la, lb)
            continue
        assert la == lb, (stdout_a, stdout_b)


def test_t4_w01_agent_diagnose_repair_axiom_audit_diff_and_exe_equivalence_workflow(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W01: 5-step closed-loop agent diagnose -> axiom audit rejection -> sound repair ->
    3-way diff -> `--emit exe`.
    """
    kern_body = (
        "@no_inline\n"
        "def strided_div_kernel(\n"
        "    gate: Span[Float32, MutAnyOrigin],\n"
        "    up: Span[Float32, MutAnyOrigin],\n"
        "    n: Int,\n"
        "    d: Int,\n"
        ") -> Int:\n"
        "    requires(\n"
        "        n >= 0\n"
        "        and n <= 4096\n"
        "        and n % 8 == 0\n"
        "        and n <= len(gate)\n"
        "        and n <= len(up)\n"
        "        and d > 0\n"
        "        and d <= 1024\n"
        "        and (d & (d - 1)) == 0\n"
        "    )\n"
        "    requires_disjoint_slices(gate, up)\n"
        "    var acc = 0\n"
        "    var i = 0\n"
        "    while i < n:\n"
        "        prove(i >= 0 and i + 8 <= n)\n"
        "        var q = i // d\n"
        "        var r = i % d\n"
        "        gate[i] = gate[i] * up[i] + Float32(q + r)\n"
        "        acc += q + r\n"
        "        i += 8\n"
        "    return acc\n"
    )

    # Step 1: Buggy v1 caller omits `n % 8 == 0` and `d > 0 and (d & (d - 1)) == 0`
    kern_path = tmp_path / "agent_kern.mojo"
    kern_path.write_text(
        "from mover import (\n"
        "    axiom, prove, prove_disjoint_slices, requires, requires_disjoint_slices\n"
        ")\n\n" + kern_body + "\n"
        "@no_inline\n"
        "def caller_run(buf: Span[Float32, MutAnyOrigin], n: Int, d: Int) -> Int:\n"
        "    if n < 0 or n > 64 or 2 * n > len(buf) or d < 0 or d > 64:\n"
        "        return 0\n"
        "    var p = buf.unsafe_ptr()\n"
        "    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=n)\n"
        "    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=p.unsafe_offset(n), length=n)\n"
        "    prove_disjoint_slices(gate, up)\n"
        "    return strided_div_kernel(gate, up, n, d)\n\n"
        "def main():\n"
        "    var b = List[Float32](length=32, fill=Float32(2.0))\n"
        "    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=b.unsafe_ptr(), length=32)\n"
        "    print('W01_OUT', caller_run(sp, 16, 8), Int(b[8]))\n"
        f'\n# cache_nonce: {tmp_path}:v1\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}:v1"\n',
        encoding="utf-8",
    )
    r_v1 = run_mover("verify", kern_path, "--json")
    assert_exit1_verification_or_policy(r_v1)
    failed_calls = [
        ob
        for ob in r_v1.obligations_for("caller_run")
        if ob["kind"] == "call_requires" and ob["status"] == "FAILED"
    ]
    assert failed_calls
    cx1 = failed_calls[0]["counterexample"]
    assert cx1
    for k in ("n", "d"):
        if k in cx1:
            assert -16 <= int(cx1[k]) <= 64, cx1
    assert failed_calls[0].get("callee_requires_location") is not None
    assert isinstance(failed_calls[0].get("hint"), str) and failed_calls[0]["hint"].strip()

    # Step 2: Unsound v2 shortcut using `axiom` is caught by `--forbid-axioms`
    kern_path.write_text(
        "from mover import (\n"
        "    axiom, prove, prove_disjoint_slices, requires, requires_disjoint_slices\n"
        ")\n\n" + kern_body + "\n"
        "@no_inline\n"
        "def caller_run(buf: Span[Float32, MutAnyOrigin], n: Int, d: Int) -> Int:\n"
        "    if n < 0 or n > 64 or 2 * n > len(buf) or d < 0 or d > 64:\n"
        "        return 0\n"
        '    axiom["shortcut"](n % 8 == 0 and d > 0 and (d & (d - 1)) == 0)\n'
        "    var p = buf.unsafe_ptr()\n"
        "    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=n)\n"
        "    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=p.unsafe_offset(n), length=n)\n"
        "    prove_disjoint_slices(gate, up)\n"
        "    return strided_div_kernel(gate, up, n, d)\n\n"
        "def main():\n"
        "    var b = List[Float32](length=32, fill=Float32(2.0))\n"
        "    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=b.unsafe_ptr(), length=32)\n"
        "    print('W01_OUT', caller_run(sp, 16, 8), Int(b[8]))\n"
        f'\n# cache_nonce: {tmp_path}:v2\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}:v2"\n',
        encoding="utf-8",
    )
    r_v2 = run_mover("verify", kern_path, "--forbid-axioms", "--json")
    d_v2 = assert_exit1_verification_or_policy(r_v2)
    assert d_v2.get("policy_violations"), d_v2

    # Step 3: Genuine v3 runtime guard repair with zero axioms passes `--forbid-axioms
    # --deny-warnings`
    kern_path.write_text(
        "from mover import prove, prove_disjoint_slices, requires, requires_disjoint_slices\n\n"
        + kern_body
        + "\n"
        "@no_inline\n"
        "def caller_run(buf: Span[Float32, MutAnyOrigin], n: Int, d: Int) -> Int:\n"
        "    if (\n"
        "        n < 0\n"
        "        or n > 4096\n"
        "        or n % 8 != 0\n"
        "        or 2 * n > len(buf)\n"
        "        or d <= 0\n"
        "        or d > 1024\n"
        "        or (d & (d - 1)) != 0\n"
        "    ):\n"
        "        return 0\n"
        "    var p = buf.unsafe_ptr()\n"
        "    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=n)\n"
        "    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=p.unsafe_offset(n), length=n)\n"
        "    prove_disjoint_slices(gate, up)\n"
        "    return strided_div_kernel(gate, up, n, d)\n\n"
        "def main():\n"
        "    var b = List[Float32](length=32, fill=Float32(2.0))\n"
        "    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=b.unsafe_ptr(), length=32)\n"
        "    print('W01_OUT', caller_run(sp, 16, 8), Int(b[8]))\n"
        f'\n# cache_nonce: {tmp_path}:v3\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}:v3"\n',
        encoding="utf-8",
    )
    r_v3 = run_mover("verify", kern_path, "--forbid-axioms", "--deny-warnings", "--json")
    assert r_v3.returncode == 0, f"{r_v3.stdout}\n{r_v3.stderr}"
    d_v3 = r_v3.json()
    assert d_v3.get("ok") is True
    assert d_v3["axioms"] == []
    assert d_v3["warnings"] == []

    # Step 4: 3-way `mover diff --lower --forbid-axioms --json`
    r_diff = run_mover("diff", kern_path, "--lower", "--forbid-axioms", "--json")
    assert r_diff.returncode == 0, f"{r_diff.stdout}\n{r_diff.stderr}"
    k_row = r_diff.diff_row_for("strided_div_kernel")
    assert k_row["div_insns_lower"] == 0, k_row
    assert k_row["call_insns_lower"] == 0, k_row
    assert k_row["insns_lower"] <= k_row["insns_off"], k_row

    # Step 5: Native `--emit exe` runtime equivalence vs `MOVER_MODE=off`
    lower_exe = tmp_path / "w01_lower_exe"
    off_exe = tmp_path / "w01_off_exe"
    r_low = run_mover(
        "lower",
        kern_path,
        "--forbid-axioms",
        "--deny-warnings",
        "--emit",
        "exe",
        "-o",
        lower_exe,
        "--json",
    )
    assert r_low.returncode == 0, f"{r_low.stdout}\n{r_low.stderr}"
    off_build = run_mojo_build(
        "-O3",
        "-I",
        REPO_ROOT / "mojo",
        "-D",
        "MOVER_MODE=off",
        kern_path,
        "-o",
        off_exe,
    )
    assert off_build.returncode == 0, off_build.stderr

    out_low = run_native_binary(lower_exe)
    out_off = run_native_binary(off_exe)
    assert out_low.returncode == 0 and out_off.returncode == 0
    assert out_low.stdout == out_off.stdout
    assert out_low.stdout.strip() == "W01_OUT 1 5"


def test_t4_w02_shared_lib_so_ctypes_host_call_workflow(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W02: Multi-export C-ABI Mojo library verified, lowered to `.o` & `.so`, and invoked
    via `ctypes.CDLL`.
    """
    c_src = tmp_path / "c_kernels.mojo"
    c_src.write_text(
        "from std.memory import Pointer\n"
        "from mover import (\n"
        "    invariant,\n"
        "    prove,\n"
        "    prove_disjoint_slices,\n"
        "    requires,\n"
        "    requires_aligned,\n"
        "    requires_disjoint,\n"
        "    requires_disjoint_slices,\n"
        ")\n\n"
        '@export("c_strided_axpy_div")\n'
        "@no_inline\n"
        "def c_strided_axpy_div(\n"
        "    dst: Pointer[Float32, MutAnyOrigin],\n"
        "    src: Pointer[Float32, MutAnyOrigin],\n"
        "    n_arg: Int64,\n"
        "    d_arg: Int64,\n"
        ') abi("C") -> Int64:\n'
        "    var n = Int(n_arg)\n"
        "    var d = Int(d_arg)\n"
        "    requires(\n"
        "        n >= 0\n"
        "        and n <= 4096\n"
        "        and n % 4 == 0\n"
        "        and d > 0\n"
        "        and d <= 1024\n"
        "        and (d & (d - 1)) == 0\n"
        "    )\n"
        "    requires_aligned[16](dst)\n"
        "    requires_aligned[16](src)\n"
        "    requires_disjoint(dst, src)\n"
        "    var i = 0\n"
        "    var tag = 0\n"
        "    while i < n:\n"
        "        var q = i // d\n"
        "        var r = i % d\n"
        "        var v = src.unsafe_load[width=4](i)\n"
        "        dst.unsafe_store(i, v * Float32(2.0) + Float32(q))\n"
        "        tag += q + r\n"
        "        i += 4\n"
        "    return Int64(tag)\n\n"
        "@no_inline\n"
        "def _swiglu_slice_inner(\n"
        "    gate: Span[Float32, MutAnyOrigin],\n"
        "    up: Span[Float32, MutAnyOrigin],\n"
        "    d: Int,\n"
        "):\n"
        "    requires(d >= 0 and d <= len(gate) and d <= len(up))\n"
        "    requires_disjoint_slices(gate, up)\n"
        "    for i in range(d):\n"
        "        invariant(i >= 0 and i <= d)\n"
        "        prove(i >= 0 and i < len(gate) and i < len(up))\n"
        "        gate[i] = gate[i] * up[i] + Float32(1.0)\n\n"
        '@export("c_fused_swiglu_step")\n'
        "@no_inline\n"
        "def c_fused_swiglu_step(\n"
        "    ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    d_arg: Int64,\n"
        ') abi("C") -> Int64:\n'
        "    var d = Int(d_arg)\n"
        "    if d < 0 or d > 4096:\n"
        "        return Int64(-1)\n"
        "    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=ptr, length=d)\n"
        "    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=ptr.unsafe_offset(d), length=d)\n"
        "    prove_disjoint_slices(gate, up)\n"
        "    _swiglu_slice_inner(gate, up, d)\n"
        "    return Int64(d)\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )

    v_res = run_mover("verify", c_src, "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True
    assert v_data["axioms"] == []
    assert "c_strided_axpy_div" in v_data["functions_checked"], v_data["functions_checked"]
    assert "c_fused_swiglu_step" in v_data["functions_checked"], v_data["functions_checked"]
    assert len(v_data["entrypoint_preconditions"]) == 1, v_data["entrypoint_preconditions"]
    assert v_data["entrypoint_preconditions"][0]["function"] == "c_strided_axpy_div"

    obj_path = tmp_path / "c_kernels.o"
    o_res = run_mover("lower", c_src, "--emit", "obj", "-o", obj_path, "--json")
    assert o_res.returncode == 0, f"{o_res.stdout}\n{o_res.stderr}"
    assert read_elf_e_type(obj_path) == 1

    so_path = tmp_path / "libc_kernels.so"
    s_res = run_mover("lower", c_src, "--emit", "shared-lib", "-o", so_path, "--json")
    assert s_res.returncode == 0, f"{s_res.stdout}\n{s_res.stderr}"
    assert read_elf_e_type(so_path) == 3
    stats = get_lower_stats(s_res.json())
    assert stats["noalias_params_added"] >= 2, stats
    assert stats["alias_scopes_added"] >= 1, stats
    assert stats["div_rem_rewrites_applied"] >= 1, stats

    lib = ctypes.CDLL(str(so_path))
    axpy = lib.c_strided_axpy_div
    axpy.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    axpy.restype = ctypes.c_int64

    swiglu = lib.c_fused_swiglu_step
    swiglu.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    swiglu.restype = ctypes.c_int64

    _keep_dst, dst_buf = _alloc_aligned_float_buffer([0.0] * 16)
    _keep_src, src_buf = _alloc_aligned_float_buffer([float(i + 1) for i in range(16)])
    tag = int(axpy(dst_buf, src_buf, 16, 8))
    ref_tag = sum((i // 8) + (i % 8) for i in range(0, 16, 4))
    assert tag == ref_tag
    for i in range(16):
        q = (i // 4 * 4) // 8
        assert math.isclose(float(dst_buf[i]), float(i + 1) * 2.0 + float(q), rel_tol=1e-6)

    _keep_fused, fused_buf = _alloc_aligned_float_buffer([float(i + 1) for i in range(16)])
    ret_d = int(swiglu(fused_buf, 8))
    assert ret_d == 8
    for i in range(8):
        assert math.isclose(float(fused_buf[i]), float(i + 1) * float(i + 9) + 1.0, rel_tol=1e-6)


def test_t4_w03_gpu_sm80_ptx_vectorization_and_divergent_sdiv_rewrite_workflow(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W03: Offline `sm_80` GPU kernel lifecycle (`verify` warns -> `build
    --deny-warnings` blocks -> `lower` & `diff --lower` pass).
    """
    gpu_src = tmp_path / "gpu_tile_div.mojo"
    gpu_src.write_text(
        "from std.math import ceildiv\n"
        "from std.memory import Pointer\n"
        "from layout import Coord, TileTensor, row_major\n"
        "from max.gpu import block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n"
        "from mover import (\n"
        "    gpu_launch_bounds, prove, requires, requires_aligned, requires_disjoint\n"
        ")\n\n"
        "def gpu_tile_div_kernel(\n"
        "    dst_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    src_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    rows_arg: Int64,\n"
        "    cols_arg: Int64,\n"
        "):\n"
        "    comptime simd_width = 4\n"
        "    comptime block_size = 256\n"
        "    var rows = Int(rows_arg)\n"
        "    var cols = Int(cols_arg)\n"
        "    requires(\n"
        "        rows > 0\n"
        "        and rows <= 65536\n"
        "        and cols > 0\n"
        "        and cols <= 65536\n"
        "        and cols % (block_size * simd_width) == 0\n"
        "    )\n"
        "    requires_aligned[16](dst_ptr)\n"
        "    requires_aligned[16](src_ptr)\n"
        "    requires_disjoint(dst_ptr, src_ptr)\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var row = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    gpu_launch_bounds(tid, row, bdim, gdim)\n"
        "    requires(bdim == block_size)\n"
        "    prove(tid < bdim)\n"
        "    var warp_id = tid // 16\n"
        "    var lane_id = tid % 16\n"
        "    var bias = Float32(warp_id + lane_id) * Float32(0.0)\n"
        "    var inp = TileTensor(src_ptr, row_major(Coord(rows, cols)))\n"
        "    var out = TileTensor(dst_ptr, row_major(Coord(rows, cols)))\n"
        "    var iters = ceildiv(cols // simd_width, bdim)\n"
        "    if row < rows:\n"
        "        for step in range(iters):\n"
        "            var offset = step * bdim * simd_width + tid * simd_width\n"
        "            if offset < cols:\n"
        "                var v = inp.load[width=simd_width, alignment=1]((row, offset))\n"
        "                out.store[width=simd_width, alignment=1]((row, offset), v + bias)\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var rows: Int64 = 8\n"
        "        var cols: Int64 = 1024\n"
        "        var n = Int(rows * cols)\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](n)\n"
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](n)\n"
        "        ctx.enqueue_function[gpu_tile_div_kernel](\n"
        "            d_out.unsafe_ptr(), d_in.unsafe_ptr(), rows, cols,\n"
        "            grid_dim=Int(rows), block_dim=256,\n"
        "        )\n"
        "        ctx.synchronize()\n"
        f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )

    # Step 2: `verify` succeeds and surfaces `DIVERGENT_ASSUME`
    v_res = run_mover("verify", gpu_src, "--target-accelerator", "sm_80", "--json")
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True
    assert has_warning(v_data, "DIVERGENT_ASSUME"), v_data

    # Step 3: Phase 1 `build --deny-warnings` blocks divergent `@llvm.assume`
    p1_blocked = tmp_path / "p1_blocked.s"
    b_res = run_mover(
        "build",
        gpu_src,
        "--target-accelerator",
        "sm_80",
        "--deny-warnings",
        "--emit",
        "asm",
        "-o",
        p1_blocked,
        "--json",
    )
    assert_exit1_verification_or_policy(b_res)
    assert not p1_blocked.exists()

    # Step 4: Phase 2A `lower --deny-warnings` & `diff --lower` pass with `v4` & `0` signed div/rem
    p2_out = tmp_path / "p2_clean.ptx"
    l_res = run_mover(
        "lower",
        gpu_src,
        "--target-accelerator",
        "sm_80",
        "--deny-warnings",
        "--emit",
        "asm",
        "-o",
        p2_out,
        "--json",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    ptx_text = find_ptx_artifact(p2_out).read_text(encoding="utf-8")
    assert "ld.global.v4" in ptx_text
    assert "st.global.v4" in ptx_text
    assert "div.s64" not in ptx_text and "rem.s64" not in ptx_text

    d_res = run_mover("diff", gpu_src, "--lower", "--target-accelerator", "sm_80", "--json")
    assert d_res.returncode == 0, f"{d_res.stdout}\n{d_res.stderr}"
    row = d_res.diff_row_for("gpu_tile_div_kernel")
    assert row["v4_mem_insns_lower"] > row["v4_mem_insns_off"], row


def test_t4_w04_comment_only_zero_import_kernel_lifecycle(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W04: Zero-import `--comments` fork lifecycle (stock `mojo build` -> forgotten flag
    -> typo fail-closed -> `--emit exe`).
    """
    fork_src = tmp_path / "fork_kernel.mojo"
    fork_text = (
        "from std.memory import Pointer\n\n"
        "# @always_inline\n"
        "# @ensures(result >= 0)\n"
        "@no_inline\n"
        "def fork_swiglu_worker(\n"
        "    base_p: Pointer[Float32, MutAnyOrigin],\n"
        "    gate: Span[Float32, MutAnyOrigin],\n"
        "    up: Span[Float32, MutAnyOrigin],\n"
        "    d: Int,\n"
        ") -> Int:\n"
        "    # @requires(d >= 0 and d <= 4096 and d % 4 == 0)\n"
        "    # @requires(d <= len(gate) and d <= len(up))\n"
        "    # @requires_aligned[16](base_p)\n"
        "    # @requires_disjoint_slices(gate, up)\n"
        "    for i in range(d):\n"
        "        # @invariant(i >= 0 and i <= d)\n"
        "        gate[i] = gate[i] * up[i] + Float32(1.0)\n"
        "    return d\n\n"
        "@no_inline\n"
        "def run_fork(buf: Span[Float32, MutAnyOrigin], d: Int) -> Int:\n"
        "    if d < 0 or d > 4096 or d % 4 != 0 or 2 * d > len(buf):\n"
        "        return 0\n"
        "    var p = buf.unsafe_ptr()\n"
        "    if Int(p) % 16 != 0:\n"
        "        return 0\n"
        "    var gate = Span[Float32, MutAnyOrigin](unsafe_ptr=p, length=d)\n"
        "    var up = Span[Float32, MutAnyOrigin](unsafe_ptr=p.unsafe_offset(d), length=d)\n"
        "    # @prove_disjoint_slices(gate, up)\n"
        "    return fork_swiglu_worker(p, gate, up, d)\n\n"
        "def main():\n"
        "    var b = List[Float32](length=32, fill=Float32(3.0))\n"
        "    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=b.unsafe_ptr(), length=32)\n"
        "    var r = run_fork(sp, 8)\n"
        "    print('W04_FORK_OK', r, Int(b[0]), Int(b[8]))\n"
    )
    fork_src.write_text(
        fork_text + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )

    # Step 1: Stock `mojo build -O3` with zero `-I` flags
    stock_bin = tmp_path / "stock_bin"
    stock_build = run_mojo_build("-O3", fork_src, "-o", stock_bin)
    assert stock_build.returncode == 0, stock_build.stderr
    stock_run = run_native_binary(stock_bin)
    assert stock_run.returncode == 0, stock_run.stderr

    # Step 2: Forgotten `--comments` fails `--deny-warnings`
    r_forgot = run_mover("verify", fork_src, "--deny-warnings", "--json")
    d_forgot = assert_exit1_verification_or_policy(r_forgot)
    assert has_warning(d_forgot, "UNPARSED_COMMENT_CONTRACTS"), d_forgot

    # Step 3: Directive typo `# @requires_disjoint_slice(` fails closed (`rc == 2`)
    fork_typo = tmp_path / "fork_typo.mojo"
    typo_text = fork_text.replace(
        "# @requires_disjoint_slices(gate, up)",
        "# @requires_disjoint_slice(gate, up)",
    )
    typo_line = next(
        idx
        for idx, ln in enumerate(typo_text.splitlines(), start=1)
        if "# @requires_disjoint_slice(" in ln
    )
    fork_typo.write_text(
        typo_text + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
        encoding="utf-8",
    )
    r_typo = run_mover("verify", fork_typo, "--comments", "--json")
    d_typo = assert_exit2_json_error(r_typo, "ValueError")
    assert f"fork_typo.mojo:{typo_line}" in d_typo["error"]["message"], d_typo

    # Step 4: Full strict `mover lower --comments --forbid-axioms --deny-warnings --emit exe`
    lower_bin = tmp_path / "lowered_bin"
    r_low = run_mover(
        "lower",
        fork_src,
        "--comments",
        "--forbid-axioms",
        "--deny-warnings",
        "--emit",
        "exe",
        "-o",
        lower_bin,
        "--json",
    )
    assert r_low.returncode == 0, f"{r_low.stdout}\n{r_low.stderr}"
    assert r_low.json().get("ok") is True
    low_run = run_native_binary(lower_bin)
    assert low_run.returncode == 0, low_run.stderr
    assert low_run.stdout == stock_run.stdout


def test_t4_w05_upstream_max_zero_axiom_kernel_verify_diff_and_lower_exe_pipeline(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T4-W05: Upstream MAX zero-axiom `max_swiglu_fused` verify, 3-way diff, and `--emit
    exe` parity.
    """
    kfile = find_max_kernel_file("max_swiglu_fused")
    gpu_args = max_kernel_gpu_args(kfile)

    # Step 1: Zero-axiom verification (plus whole-file `--forbid-axioms` on standalone module)
    v_base = run_mover(
        "verify",
        kfile,
        "--comments",
        "--deny-warnings",
        *gpu_args,
        "--json",
    )
    assert v_base.returncode == 0, f"{v_base.stdout}\n{v_base.stderr}"
    is_standalone = assert_zero_axiom_max_swiglu_report(v_base.json())
    policy_args = ("--forbid-axioms", "--deny-warnings") if is_standalone else ("--deny-warnings",)

    if is_standalone:
        v_res = run_mover(
            "verify",
            kfile,
            "--comments",
            "--forbid-axioms",
            "--deny-warnings",
            *gpu_args,
            "--json",
        )
        assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
        v_data = v_res.json()
        assert v_data.get("ok") is True
        assert v_data["axioms"] == []
        assert v_data["entrypoint_preconditions"] == []
        assert v_data["warnings"] == []

    # Step 2: 3-way codegen diff
    d_res = run_mover(
        "diff",
        kfile,
        "--comments",
        "--lower",
        *policy_args,
        *gpu_args,
        "--json",
    )
    assert d_res.returncode == 0, f"{d_res.stdout}\n{d_res.stderr}"
    d_data = d_res.json()
    assert d_data.get("ok") is True
    assert d_data.get("codegen_diff")
    assert isinstance(d_data.get("lower_stats"), dict)

    # Step 3: Native `--emit exe` vs stock `mojo build -O3`
    raw_text = kfile.read_text(encoding="utf-8")
    run_src = kfile
    if "comptime TRIALS =" in raw_text:
        run_src = tmp_path / "fast_max_swiglu.mojo"
        run_src.write_text(
            re.sub(r"comptime\s+TRIALS\s*=\s*\d+", "comptime TRIALS = 1", raw_text)
            + f'\n# cache_nonce: {tmp_path}\ncomptime _MOVER_CACHE_NONCE = "{tmp_path}"\n',
            encoding="utf-8",
        )

    lower_exe = tmp_path / "max_swiglu_lower"
    stock_exe = tmp_path / "max_swiglu_stock"
    l_res = run_mover(
        "lower",
        run_src,
        "--comments",
        *policy_args,
        "--emit",
        "exe",
        "-o",
        lower_exe,
        "--json",
    )
    assert l_res.returncode == 0, f"{l_res.stdout}\n{l_res.stderr}"
    s_build = run_mojo_build("-O3", run_src, "-o", stock_exe)
    assert s_build.returncode == 0, s_build.stderr

    r_low = run_native_binary(lower_exe, timeout=120.0)
    r_stk = run_native_binary(stock_exe, timeout=120.0)
    assert r_low.returncode == 0, r_low.stderr
    assert r_stk.returncode == 0, r_stk.stderr
    _assert_numerical_output_parity(r_low.stdout, r_stk.stdout)


def test_t4_w06_mover_usage_skill_cli_recipe_end_to_end_validation(
    run_mover: RunMoverFn,
    cached_mover: CachedMoverFn,
    cached_artifact: CachedArtifactFn,
    tmp_path: Path,
) -> None:
    """T4-W06: End-to-end execution of `.agents/skills/mover-usage/SKILL.md` across exit
    codes 2, 1, and 0.
    """
    # Step 1: Parse SKILL.md frontmatter and documented contract
    skill_path = REPO_ROOT / ".agents" / "skills" / "mover-usage" / "SKILL.md"
    assert skill_path.exists(), f"Missing {skill_path}"
    skill_text = skill_path.read_text(encoding="utf-8")
    assert skill_text.startswith("---\n")
    frontmatter_end = skill_text.find("\n---\n", 4)
    assert frontmatter_end > 4, "Missing closing YAML frontmatter delimiter in SKILL.md"
    frontmatter = skill_text[4:frontmatter_end]
    assert "name: mover-usage" in frontmatter
    assert "description:" in frontmatter

    # Step 2: Exit-code-2 JSON error envelope
    r_err = run_mover("verify", tmp_path / "missing_from_skill.mojo", "--json")
    assert_exit2_json_error(r_err, "FileNotFoundError")

    # Step 3: Exit-code-1 agent diagnostic fields
    r_fail = cached_mover("verify", FIXTURES_DIR / "t1_f6_counterexamples.mojo", "--json")
    d_fail = assert_exit1_verification_or_policy(r_fail)
    assert d_fail["obligations"]
    for ob in d_fail["obligations"]:
        for field in (
            "loc",
            "snippet",
            "counterexample",
            "callee_requires_location",
            "unknown_reason",
            "hint",
        ):
            assert field in ob, f"Obligation missing {field!r} promised to agents: {ob}"

    # Step 4: Full green recipe (`verify --json` -> `diff --lower --json` -> `lower --emit exe
    # --json`)
    green_src = FIXTURES_DIR / "t1_f8_emit_targets.mojo"
    r_ver = cached_mover("verify", green_src, "--json")
    r_dif = cached_mover("diff", green_src, "--lower", "--json")
    r_exe, exe_path = cached_artifact(
        "lower",
        green_src,
        emit="exe",
        extra_args=("--json",),
        suffix="_w06_exe",
    )
    assert r_ver.returncode == 0 and r_ver.json().get("ok") is True
    assert r_dif.returncode == 0 and r_dif.json().get("ok") is True
    assert r_exe.returncode == 0 and r_exe.json().get("ok") is True

    proc = run_native_binary(exe_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "MOVER_EXE_OK 42"
