"""Tests for verified Mojo-level intrinsics (`verified_load`, `verified_store`,
`verified_div_pow2`, `verified_mod_pow2`) and GPU sidecar shared-memory merging.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

from mover.pipeline import find_mojo_binary, lower_verified, verify_file

HAS_MAX = importlib.util.find_spec("max") is not None


def test_verified_intrinsics_cpu_positive_and_negative(tmp_path: Path) -> None:
    """Z3 proves valid alignment & non-negativity and rejects misaligned / negative sites."""
    good_src = """\
from std.memory import Pointer, stack_allocation
from mover import (
    requires,
    requires_aligned,
    verified_div_pow2,
    verified_load,
    verified_mod_pow2,
    verified_store,
)

@no_inline
def verified_vec_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int,
) -> Int:
    requires(n > 0 and n <= 1024 and n % 4 == 0)
    requires_aligned[16](out_ptr)
    requires_aligned[16](in_ptr)
    var acc: Int = 0
    for j in range(n // 4):
        var off = j * 4
        var v = verified_load[4, 16](in_ptr, off)
        verified_store[4, 16](out_ptr, off, v)
        acc += verified_div_pow2[64](off) + verified_mod_pow2[64](off)
    return acc

def main():
    var a = stack_allocation[16, Float32, alignment=16]()
    var b = stack_allocation[16, Float32, alignment=16]()
    requires_aligned[16](a)
    requires_aligned[16](b)
    _ = verified_vec_kernel(a, b, 16)
"""
    good_path = tmp_path / "good.mojo"
    good_path.write_text(good_src, encoding="utf-8")
    good_rep = verify_file(good_path)
    assert good_rep.ok, f"Expected valid intrinsics to verify, got: {good_rep.obligations}"
    assert good_rep.proven_count >= 4

    # Negative control 1: misaligned offset `off + 1` must be rejected by Z3.
    bad_align = tmp_path / "bad_align.mojo"
    bad_align.write_text(
        good_src.replace(
            "verified_load[4, 16](in_ptr, off)", "verified_load[4, 16](in_ptr, off + 1)"
        ),
        encoding="utf-8",
    )
    bad_align_rep = verify_file(bad_align)
    assert not bad_align_rep.ok
    assert bad_align_rep.failed_count >= 1

    # Negative control 2: unguarded signed `x` in `verified_div_pow2` / `verified_mod_pow2`.
    bad_div = tmp_path / "bad_div.mojo"
    bad_div.write_text(
        """\
from mover import verified_div_pow2, verified_mod_pow2

@no_inline
def unguarded(x: Int) -> Int:
    return verified_div_pow2[64](x) + verified_mod_pow2[64](x)

def main():
    _ = unguarded(-3)
""",
        encoding="utf-8",
    )
    bad_div_rep = verify_file(bad_div)
    assert not bad_div_rep.ok
    assert bad_div_rep.failed_count >= 2


@pytest.mark.skipif(not HAS_MAX, reason="requires max GPU package")
def test_verified_intrinsics_gpu_shared_mem_verify_and_native_ptx(tmp_path: Path) -> None:
    """Verify generic + `AddressSpace.shared` intrinsics on GPU and check native `mojo -O3` PTX."""
    gpu_src = """\
from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import (
    gpu_launch_bounds,
    requires,
    requires_aligned,
    verified_div_pow2,
    verified_load,
    verified_mod_pow2,
    verified_store,
)

def gpu_verified_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
):
    var n = Int(n_arg)
    requires(n > 0 and n <= 4096 and n % 64 == 0)
    requires_aligned[16](out_ptr)
    requires_aligned[16](in_ptr)

    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32 and gdim >= 1 and gdim <= 1024)

    var smem = stack_allocation[128, Float32, alignment=16, address_space=AddressSpace.shared]()
    var off = tid * 4
    var grp = verified_div_pow2[64](off)
    var rem = verified_mod_pow2[64](off)
    var v = verified_load[4, 16](in_ptr, off)
    verified_store[4, 16](smem, off, v)
    barrier()
    var s = verified_load[4, 16](smem, off)
    verified_store[4, 16](out_ptr, off, s + Float32(grp + rem))

def main() raises:
    with DeviceContext() as ctx:
        var out_buf = ctx.enqueue_create_buffer[DType.float32](128)
        var in_buf = ctx.enqueue_create_buffer[DType.float32](128)
        ctx.enqueue_function[gpu_verified_kernel](
            out_buf.unsafe_ptr(),
            in_buf.unsafe_ptr(),
            Int64(128),
            grid_dim=1,
            block_dim=32,
        )
"""
    gpu_path = tmp_path / "gpu_verified.mojo"
    gpu_path.write_text(gpu_src, encoding="utf-8")

    # 1. Z3 verification must prove all 6 kernel obligations (2 div/mod + 2 global + 2 shared-mem)
    #    plus host->GPU `call_requires` obligations from `main()`.
    rep = verify_file(gpu_path, target_accelerator="sm_75")
    assert rep.ok, f"Expected GPU verified intrinsics to pass, got: {rep.obligations}"
    assert sum(1 for ob in rep.obligations if ob.kind == "prove" and ob.status == "PROVEN") == 6
    assert rep.proven_count >= 6

    # 2. Native `mojo build -O3 --emit asm` must eliminate all `.b8` ops and emit `v4` in `assume`.
    mojo_bin = str(find_mojo_binary())
    repo_mojo = str(Path(__file__).resolve().parents[1] / "mojo")
    ptx_by_mode: dict[str, str] = {}
    for mode in ("off", "assume"):
        out_s = tmp_path / f"out_{mode}.s"
        proc = subprocess.run(
            [
                mojo_bin,
                "build",
                "-O3",
                "--emit",
                "asm",
                "--target-accelerator",
                "sm_75",
                "-I",
                repo_mojo,
                "-D",
                f"MOVER_MODE={mode}",
                str(gpu_path),
                "-o",
                str(out_s),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        ptx_files = list(tmp_path.glob(f"out_{mode}_*.ptx"))
        assert len(ptx_files) == 1
        ptx_by_mode[mode] = ptx_files[0].read_text(encoding="utf-8")

    off_b8 = len(
        re.findall(r"(?:ld|st)\.(?:global|shared)(?:\.nc)?\.(?:u8|b8)\b", ptx_by_mode["off"])
    )
    assume_b8 = len(
        re.findall(r"(?:ld|st)\.(?:global|shared)(?:\.nc)?\.(?:u8|b8)\b", ptx_by_mode["assume"])
    )
    assume_v4 = len(
        re.findall(r"(?:ld|st)\.(?:global|shared)(?:\.nc)?\.v4\.", ptx_by_mode["assume"])
    )
    assume_divs = len(re.findall(r"\b(?:div|rem)\.(?:s|u)(?:32|64)\b", ptx_by_mode["assume"]))
    assert off_b8 > 0
    assert assume_b8 == 0
    assert assume_v4 >= 4
    assert assume_divs == 0


def test_verified_inbounds_span_and_ptr_cpu_positive_negative_and_asm(tmp_path: Path) -> None:
    """Verify Span scalar/SIMD and (Pointer, length, idx) inbounds intrinsics + assume asm."""
    good_src = """\
from std.memory import Pointer, stack_allocation
from mover import (
    requires,
    requires_aligned,
    verified_inbounds_load,
    verified_inbounds_store,
)

@no_inline
def span_scalar_copy(
    dst: Span[Int, MutAnyOrigin],
    src: Span[Int, MutAnyOrigin],
    idx: Int,
):
    requires(idx >= 0 and idx < len(dst) and idx < len(src))
    var v = verified_inbounds_load(src, idx)
    verified_inbounds_store(dst, idx, v)

@no_inline
def span_simd_copy(
    dst: Span[Float32, MutAnyOrigin],
    src: Span[Float32, MutAnyOrigin],
    idx: Int,
):
    requires(
        idx >= 0
        and len(dst) >= 4
        and len(src) >= 4
        and idx <= len(dst) - 4
        and idx <= len(src) - 4
        and idx % 4 == 0
    )
    requires_aligned[16](dst)
    requires_aligned[16](src)
    var v = verified_inbounds_load[4, 16](src, idx)
    verified_inbounds_store[4, 16](dst, idx, v)

@no_inline
def ptr_len_copy(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
    idx: Int,
):
    requires(idx >= 0 and n >= 4 and idx <= n - 4 and idx % 4 == 0)
    requires_aligned[16](dst)
    requires_aligned[16](src)
    var v = verified_inbounds_load[4, 16](src, n, idx)
    verified_inbounds_store[4, 16](dst, n, idx, v)

def main():
    var a = stack_allocation[8, Int]()
    var b = stack_allocation[8, Int]()
    span_scalar_copy(
        Span[Int, MutAnyOrigin](unsafe_ptr=a, length=8),
        Span[Int, MutAnyOrigin](unsafe_ptr=b, length=8),
        0,
    )
    var fa = stack_allocation[8, Float32, alignment=16]()
    var fb = stack_allocation[8, Float32, alignment=16]()
    requires_aligned[16](fa)
    requires_aligned[16](fb)
    span_simd_copy(
        Span[Float32, MutAnyOrigin](unsafe_ptr=fa, length=8),
        Span[Float32, MutAnyOrigin](unsafe_ptr=fb, length=8),
        0,
    )
    ptr_len_copy(fa, fb, 8, 0)
"""
    good_path = tmp_path / "inbounds_good.mojo"
    good_path.write_text(good_src, encoding="utf-8")
    good_rep = verify_file(good_path)
    assert good_rep.ok, f"Expected inbounds intrinsics to verify, got: {good_rep.obligations}"
    assert good_rep.proven_count >= 10

    # Negative 1: OOB negative index
    bad_neg = tmp_path / "inbounds_bad_neg.mojo"
    bad_neg.write_text(
        good_src.replace(
            "requires(idx >= 0 and idx < len(dst) and idx < len(src))",
            "requires(idx < len(dst) and idx < len(src))",
        ),
        encoding="utf-8",
    )
    rep_neg = verify_file(bad_neg)
    assert not rep_neg.ok and rep_neg.failed_count >= 1

    # Negative 2: OOB idx + width > length
    bad_hi = tmp_path / "inbounds_bad_hi.mojo"
    bad_hi.write_text(
        good_src.replace(
            "requires(idx >= 0 and n >= 4 and idx <= n - 4 and idx % 4 == 0)",
            "requires(idx >= 0 and idx < n and idx % 4 == 0)",
        ),
        encoding="utf-8",
    )
    rep_hi = verify_file(bad_hi)
    assert not rep_hi.ok and rep_hi.failed_count >= 1

    # Negative 3: misaligned SIMD load
    bad_align = tmp_path / "inbounds_bad_align.mojo"
    bad_align.write_text(
        good_src.replace(
            "requires(idx >= 0 and n >= 4 and idx <= n - 4 and idx % 4 == 0)",
            "requires(idx >= 0 and n >= 4 and idx <= n - 4)",
        ),
        encoding="utf-8",
    )
    rep_align = verify_file(bad_align)
    assert not rep_align.ok and rep_align.failed_count >= 1

    # Native `mojo build -O3 -D MOVER_MODE=assume --emit asm` must eliminate bounds-check aborts.
    mojo_bin = str(find_mojo_binary())
    repo_mojo = str(Path(__file__).resolve().parents[1] / "mojo")
    asm_by_mode: dict[str, str] = {}
    for mode in ("off", "assume"):
        out_s = tmp_path / f"inbounds_{mode}.s"
        proc = subprocess.run(
            [
                mojo_bin,
                "build",
                "-O3",
                "--emit",
                "asm",
                "-I",
                repo_mojo,
                "-D",
                f"MOVER_MODE={mode}",
                str(good_path),
                "-o",
                str(out_s),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        asm_by_mode[mode] = out_s.read_text(encoding="utf-8")

    assert "mover.verified_inbounds_load out of bounds" in asm_by_mode["off"]
    assert "mover.verified_inbounds_load out of bounds" not in asm_by_mode["assume"]
    assert "mover.verified_inbounds_store out of bounds" not in asm_by_mode["assume"]


def test_verified_unreachable_dead_reachable_loop_and_lower(tmp_path: Path) -> None:
    """Dead `verified_unreachable()` proves PROVEN with 0 warnings; reachable fails with CEX."""
    dead_src = """\
from mover import requires, verified_unreachable

@no_inline
def checked_index(idx: Int, n: Int) -> Int:
    requires(idx >= 0 and idx < n)
    if idx < 0 or idx >= n:
        verified_unreachable()
    return idx

@no_inline
def loop_dead_branch(n: Int) -> Int:
    requires(n >= 0 and n <= 16)
    var s: Int = 0
    for i in range(n):
        if i < 0:
            verified_unreachable()
        s += i
    return s

@no_inline
def pure_unreach_only(x: Int) -> Int:
    if x < 0:
        return 0
    if x < 0:
        verified_unreachable()
    return x

def main():
    _ = checked_index(1, 4)
    _ = loop_dead_branch(4)
    _ = pure_unreach_only(3)
"""
    dead_path = tmp_path / "unreach_dead.mojo"
    dead_path.write_text(dead_src, encoding="utf-8")
    dead_rep = verify_file(dead_path)
    assert dead_rep.ok, f"Expected dead verified_unreachable to pass, got: {dead_rep.obligations}"
    assert dead_rep.proven_count >= 3
    assert any(
        "unreachable branch proved dead" in ob.detail and ob.status == "PROVEN"
        for ob in dead_rep.obligations
    )
    assert not any(
        w.kind == "unreachable" or w.function == "pure_unreach_only" for w in dead_rep.warnings
    ), f"Unexpected warning on verified_unreachable: {dead_rep.warnings}"

    # Lowering must strip `__mover_unreachable` cleanly.
    out_ll = tmp_path / "unreach_dead.ll"
    lower_res = lower_verified(dead_path, out_ll, emit="llvm")
    assert lower_res.verification.ok
    ll_text = out_ll.read_text(encoding="utf-8")
    assert "__mover_unreachable" not in ll_text

    # Negative 1: reachable branch fails with concrete counterexample + hint.
    reach_src = """\
from mover import requires, verified_unreachable

@no_inline
def bad_checked(idx: Int, n: Int) -> Int:
    requires(n > 0)
    if idx < 0:
        verified_unreachable()
    return idx

def main():
    _ = bad_checked(0, 4)
"""
    reach_path = tmp_path / "unreach_reach.mojo"
    reach_path.write_text(reach_src, encoding="utf-8")
    reach_rep = verify_file(reach_path)
    assert not reach_rep.ok
    failed_obs = [ob for ob in reach_rep.obligations if ob.status == "FAILED"]
    assert len(failed_obs) >= 1
    assert "verified_unreachable" in failed_obs[0].detail
    assert failed_obs[0].counterexample, "Expected concrete counterexample for reachable branch"
    assert failed_obs[0].hint is not None and "verified_unreachable" in failed_obs[0].hint

    # Negative 2: reachable branch inside a loop fails.
    loop_reach_src = """\
from mover import requires, verified_unreachable

@no_inline
def bad_loop(n: Int) -> Int:
    requires(n > 0 and n <= 16)
    var s: Int = 0
    for i in range(n):
        if i == 0:
            verified_unreachable()
        s += i
    return s

def main():
    _ = bad_loop(4)
"""
    loop_reach_path = tmp_path / "unreach_loop_reach.mojo"
    loop_reach_path.write_text(loop_reach_src, encoding="utf-8")
    loop_reach_rep = verify_file(loop_reach_path)
    assert not loop_reach_rep.ok
    assert loop_reach_rep.failed_count >= 1


@pytest.mark.skipif(not HAS_MAX, reason="requires max GPU package")
def test_verified_inbounds_and_unreachable_gpu_sm80(tmp_path: Path) -> None:
    """GPU sm_80: shared inbounds + divergent verified_unreachable -> 0 warnings, 0 assume traps."""
    gpu_src = """\
from std.memory import AddressSpace, Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import (
    gpu_launch_bounds,
    requires,
    requires_aligned,
    verified_inbounds_load,
    verified_inbounds_store,
    verified_unreachable,
)

def gpu_inbounds_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, ImmAnyOrigin],
    n_arg: Int64,
):
    var n = Int(n_arg)
    requires(n == 128)
    requires_aligned[16](out_ptr)
    requires_aligned[16](in_ptr)

    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(bdim == 32 and gdim == 1)

    if tid >= 32:
        verified_unreachable()

    var smem = stack_allocation[128, Float32, alignment=16, address_space=AddressSpace.shared]()
    var off = tid * 4
    var v = verified_inbounds_load[4, 16](in_ptr, n, off)
    verified_inbounds_store[4, 16](smem, 128, off, v)
    barrier()
    var s = verified_inbounds_load[4, 16](smem, 128, off)
    verified_inbounds_store[4, 16](out_ptr, n, off, s)

def main() raises:
    with DeviceContext() as ctx:
        var out_buf = ctx.enqueue_create_buffer[DType.float32](128)
        var in_buf = ctx.enqueue_create_buffer[DType.float32](128)
        ctx.enqueue_function[gpu_inbounds_kernel](
            out_buf.unsafe_ptr(),
            in_buf.unsafe_ptr(),
            Int64(128),
            grid_dim=1,
            block_dim=32,
        )
"""
    gpu_path = tmp_path / "gpu_inbounds_sm80.mojo"
    gpu_path.write_text(gpu_src, encoding="utf-8")

    rep = verify_file(gpu_path, target_accelerator="sm_80")
    assert rep.ok, f"Expected sm_80 kernel to verify, got: {rep.obligations}"
    assert rep.proven_count >= 9
    assert not any(
        "DIVERGENT_ASSUME" in w.reason or w.kind == "unreachable" for w in rep.warnings
    ), f"Unexpected divergent warning on verified_unreachable: {rep.warnings}"

    mojo_bin = str(find_mojo_binary())
    repo_mojo = str(Path(__file__).resolve().parents[1] / "mojo")
    ptx_by_mode: dict[str, str] = {}
    for mode in ("off", "assume"):
        out_s = tmp_path / f"sm80_{mode}.s"
        proc = subprocess.run(
            [
                mojo_bin,
                "build",
                "-O3",
                "--emit",
                "asm",
                "--target-accelerator",
                "sm_80",
                "-I",
                repo_mojo,
                "-D",
                f"MOVER_MODE={mode}",
                str(gpu_path),
                "-o",
                str(out_s),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        ptx_files = list(tmp_path.glob(f"sm80_{mode}_*.ptx"))
        assert len(ptx_files) == 1
        ptx_by_mode[mode] = ptx_files[0].read_text(encoding="utf-8")

    assert "trap;" in ptx_by_mode["off"]
    assert "trap;" not in ptx_by_mode["assume"]


def test_verified_inbounds_int64_overflow_rejected(tmp_path: Path) -> None:
    """Signed 64-bit overflow in `idx + width` must NOT produce false PROVEN."""
    span_overflow_src = """\
from std.memory import stack_allocation
from mover import requires, verified_inbounds_load

@no_inline
def f_overflow(src: Span[Float32, MutAnyOrigin], idx: Int) -> SIMD[DType.float32, 4]:
    requires(len(src) == 8 and idx == 9223372036854775807)
    return verified_inbounds_load[4](src, idx)

def main():
    var buf = stack_allocation[8, Float32]()
    _ = f_overflow(Span[Float32, MutAnyOrigin](unsafe_ptr=buf, length=8), 9223372036854775807)
"""
    span_path = tmp_path / "span_overflow.mojo"
    span_path.write_text(span_overflow_src, encoding="utf-8")
    span_rep = verify_file(span_path)
    assert not span_rep.ok, (
        f"Expected INT64_MAX Span SIMD load to fail, got: {span_rep.obligations}"
    )
    assert span_rep.failed_count >= 1
    assert any(
        ob.function == "f_overflow" and ob.status == "FAILED" for ob in span_rep.obligations
    ), f"Expected failure inside f_overflow, got: {span_rep.obligations}"

    ptr_neg_len_src = """\
from std.memory import Pointer, stack_allocation
from mover import requires, verified_inbounds_load, verified_inbounds_store

@no_inline
def f_neg_len(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
    idx: Int,
):
    requires(n == -1 and idx == 9223372036854775807)
    var v = verified_inbounds_load[4](src, n, idx)
    verified_inbounds_store[4](dst, n, idx, v)

def main():
    var a = stack_allocation[8, Float32]()
    var b = stack_allocation[8, Float32]()
    f_neg_len(a, b, -1, 9223372036854775807)
"""
    ptr_path = tmp_path / "ptr_neg_len.mojo"
    ptr_path.write_text(ptr_neg_len_src, encoding="utf-8")
    ptr_rep = verify_file(ptr_path)
    assert not ptr_rep.ok, (
        f"Expected INT64_MAX with n == -1 Pointer load/store to fail, got: {ptr_rep.obligations}"
    )
    assert ptr_rep.failed_count >= 2
    neg_len_fails = [
        ob for ob in ptr_rep.obligations if ob.function == "f_neg_len" and ob.status == "FAILED"
    ]
    assert len(neg_len_fails) >= 2, (
        f"Expected >=2 failures inside f_neg_len, got: {ptr_rep.obligations}"
    )
