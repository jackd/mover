"""Tests for verified Mojo-level intrinsics (`verified_load`, `verified_store`,
`verified_div_pow2`, `verified_mod_pow2`) and GPU sidecar shared-memory merging.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

from mover.pipeline import find_mojo_binary, verify_file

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

    # 1. Z3 verification must prove all 6 obligations (2 div/mod + 2 global + 2 shared-mem).
    rep = verify_file(gpu_path, target_accelerator="sm_75")
    assert rep.ok, f"Expected GPU verified intrinsics to pass, got: {rep.obligations}"
    assert rep.proven_count == 6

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
