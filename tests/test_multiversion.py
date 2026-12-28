"""Phase 5 M3 (F23): Verified Runtime Fast-Path Multi-Versioning tests."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from mover.pipeline import lower_verified, verify_file

REPO_ROOT = Path(__file__).resolve().parent.parent
MOJO_INC = REPO_ROOT / "mojo"

_MV_1D_SOURCE = """from std.memory import Pointer
from mover import (
    verified_div_pow2,
    verified_inbounds_load,
    verified_inbounds_store,
    verified_load,
    verified_store,
)


@no_inline
def scale_mv_mod(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    cols: Int,
    alpha: Float32,
):
    if cols > 0 and cols % 4 == 0 and Int(out_ptr) % 16 == 0 and Int(in_ptr) % 16 == 0:
        var n_vec = verified_div_pow2[4](cols)
        for i in range(n_vec):
            var idx = i * 4
            var v = verified_inbounds_load[4, 16](in_ptr, cols, idx)
            verified_inbounds_store[4, 16](out_ptr, cols, idx, v * alpha)
    else:
        for i in range(cols):
            var v = in_ptr.unsafe_load[width=1, alignment=1](i)
            out_ptr.unsafe_store[width=1, alignment=1](i, v * alpha)


@no_inline
def scale_mv_mask(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    cols: Int,
    alpha: Float32,
):
    if cols > 0 and (cols & 3) == 0 and (Int(out_ptr) & 15) == 0 and (Int(in_ptr) & 15) == 0:
        var n_vec = verified_div_pow2[4](cols)
        for i in range(n_vec):
            var idx = i * 4
            var v = verified_load[4, 16](in_ptr, idx)
            verified_store[4, 16](out_ptr, idx, v * alpha)
    else:
        for i in range(cols):
            var v = in_ptr.unsafe_load[width=1, alignment=1](i)
            out_ptr.unsafe_store[width=1, alignment=1](i, v * alpha)


def main():
    var buf_in = List[Float32](length=32, fill=0.0)
    var buf_out = List[Float32](length=32, fill=0.0)
    var base_in = buf_in.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var base_out = buf_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var off_in = ((16 - (Int(base_in) % 16)) % 16) // 4
    var off_out = ((16 - (Int(base_out) % 16)) % 16) // 4
    var a_in = base_in.unsafe_offset(off_in)
    var a_out = base_out.unsafe_offset(off_out)
    for i in range(16):
        a_in[i] = Float32(i + 1)
        a_out[i] = Float32(0.0)

    # 1) 16B-aligned, multiple-of-4 fast path
    scale_mv_mod(a_out, a_in, 8, Float32(2.0))
    var s1 = Float32(0.0)
    for i in range(8):
        s1 += a_out[i]

    # 2) 4B-misaligned (ptr + 1), odd-length (cols = 5) fallback path
    scale_mv_mod(a_out.unsafe_offset(1), a_in.unsafe_offset(1), 5, Float32(3.0))
    var s2 = Float32(0.0)
    for i in range(5):
        s2 += a_out.unsafe_offset(1)[i]

    # 3) Bitmask (&) guard fast path
    scale_mv_mask(a_out, a_in, 8, Float32(2.0))
    var s3 = Float32(0.0)
    for i in range(8):
        s3 += a_out[i]

    # 4) Bitmask (&) guard fallback path
    scale_mv_mask(a_out.unsafe_offset(1), a_in.unsafe_offset(1), 5, Float32(3.0))
    var s4 = Float32(0.0)
    for i in range(5):
        s4 += a_out.unsafe_offset(1)[i]

    print(s1, s2, s3, s4)
"""


def test_multiversion_1d_mod_and_mask_zero_axioms(tmp_path: Path) -> None:
    """F23: 1D `%` and `&` runtime-guarded fast paths verify with 0 axioms & 0 entrypoints."""
    src = tmp_path / "mv_1d.mojo"
    src.write_text(_MV_1D_SOURCE)

    report = verify_file(
        src,
        include_dirs=[MOJO_INC],
    )
    assert report.ok, f"obligations: {report.obligations}"
    assert report.axioms == []
    assert report.entrypoint_preconditions == []
    assert report.warnings == []
    assert sum(1 for ob in report.obligations if ob.status == "PROVEN") >= 8


def test_multiversion_2d_symbolic_stride_zero_axioms(tmp_path: Path) -> None:
    """F23: 2D symbolic-stride runtime-guarded kernel verifies with 0 axioms & 0 entrypoints."""
    src = tmp_path / "mv_2d.mojo"
    src.write_text(
        """from std.memory import Pointer
from mover import verified_div_pow2, verified_inbounds_load, verified_inbounds_store


@no_inline
def scale_2d_mv(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
    alpha: Float32,
):
    if (
        rows > 0
        and rows <= 1024
        and cols > 0
        and cols <= 4096
        and cols % 4 == 0
        and Int(out_ptr) % 16 == 0
        and Int(in_ptr) % 16 == 0
    ):
        var n_vec = verified_div_pow2[4](cols)
        for r in range(rows):
            var row_off = r * cols
            for i in range(n_vec):
                var idx = row_off + i * 4
                var v = verified_inbounds_load[4, 16](in_ptr, rows * cols, idx)
                verified_inbounds_store[4, 16](out_ptr, rows * cols, idx, v * alpha)
    else:
        for r in range(rows):
            for c in range(cols):
                var idx = r * cols + c
                var v = in_ptr.unsafe_load[width=1, alignment=1](idx)
                out_ptr.unsafe_store[width=1, alignment=1](idx, v * alpha)


def main():
    var buf_in = List[Float32](length=32, fill=1.0)
    var buf_out = List[Float32](length=32, fill=0.0)
    scale_2d_mv(
        buf_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        buf_in.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        2,
        16,
        Float32(2.0),
    )
"""
    )
    report = verify_file(
        src,
        include_dirs=[MOJO_INC],
    )
    assert report.ok, f"obligations: {report.obligations}"
    assert report.axioms == []
    assert report.entrypoint_preconditions == []
    assert report.warnings == []
    assert sum(1 for ob in report.obligations if ob.status == "PROVEN") >= 5


def test_multiversion_negative_insufficient_alignment_guard(tmp_path: Path) -> None:
    """Negative: `Int(out_ptr) % 8 == 0` fails `verified_store[4, 16]` with counterexample."""
    src = tmp_path / "mv_bad_align.mojo"
    src.write_text(
        """from std.memory import Pointer
from mover import verified_load, verified_store


@no_inline
def bad_mv(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    cols: Int,
):
    if cols > 0 and cols % 4 == 0 and Int(out_ptr) % 8 == 0 and Int(in_ptr) % 16 == 0:
        var v = verified_load[4, 16](in_ptr, 0)
        verified_store[4, 16](out_ptr, 0, v)
    else:
        for i in range(cols):
            out_ptr[i] = in_ptr[i]


def main():
    var buf_in = List[Float32](length=16, fill=1.0)
    var buf_out = List[Float32](length=16, fill=0.0)
    bad_mv(
        buf_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        buf_in.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        8,
    )
"""
    )
    report = verify_file(src, include_dirs=[MOJO_INC])
    assert not report.ok
    failed = [ob for ob in report.obligations if ob.status == "FAILED"]
    assert failed
    assert any(ob.counterexample for ob in failed), f"expected concrete counterexample: {failed}"


def test_multiversion_lowering_preserves_guard_and_upgrades_fast_path(tmp_path: Path) -> None:
    """F23 lowering: preserves guard (0 folded, 0 param align), upgrades fast-path align 16."""
    src = tmp_path / "mv_lower.mojo"
    src.write_text(_MV_1D_SOURCE)
    out_ll = tmp_path / "mv_lower.ll"

    res = lower_verified(
        src,
        output=out_ll,
        emit="llvm",
        include_dirs=[MOJO_INC],
        forbid_axioms=True,
        deny_warnings=True,
    )
    assert res.verification.ok
    assert res.verification.axioms == []
    assert res.verification.entrypoint_preconditions == []
    assert res.stats.param_aligns_added == 0
    assert res.stats.branches_folded == 0
    assert res.stats.mem_aligns_upgraded >= 4

    ll_text = out_ll.read_text()
    assert re.search(r"load\s+<4 x float>.*align 16", ll_text)
    assert re.search(r"store\s+<4 x float>.*align 16", ll_text)
    assert re.search(r"load\s+float.*align 1\b", ll_text)
    assert re.search(r"store\s+float.*align 1\b", ll_text)


def test_multiversion_native_execution_parity(tmp_path: Path) -> None:
    """F23 runtime parity: MOVER_MODE=assume and mover lower --emit exe match on all inputs."""
    src = tmp_path / "mv_exec.mojo"
    src.write_text(_MV_1D_SOURCE)

    assume_exe = tmp_path / "mv_assume"
    build_assume = subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "build",
            "-O3",
            "-I",
            str(MOJO_INC),
            "-D",
            "MOVER_MODE=assume",
            str(src),
            "-o",
            str(assume_exe),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_assume.returncode == 0, build_assume.stderr

    lower_exe = tmp_path / "mv_lower_exe"
    res = lower_verified(
        src,
        output=lower_exe,
        emit="exe",
        include_dirs=[MOJO_INC],
        forbid_axioms=True,
        deny_warnings=True,
    )
    assert res.verification.ok
    assert lower_exe.exists()

    run_assume = subprocess.run([str(assume_exe)], capture_output=True, text=True, check=False)
    run_lower = subprocess.run([str(lower_exe)], capture_output=True, text=True, check=False)
    assert run_assume.returncode == 0, run_assume.stderr
    assert run_lower.returncode == 0, run_lower.stderr

    # Aligned fast path: sum(1..8) * 2 = 36 * 2 = 72.0
    # Misaligned odd fallback (ptr+1, cols=5): sum(2..6) * 3 = 20 * 3 = 60.0
    expected = "72.0 60.0 72.0 60.0"
    assert run_assume.stdout.strip() == expected
    assert run_lower.stdout.strip() == expected


def test_multiversion_gpu_sm80_zero_axioms(tmp_path: Path) -> None:
    """F23 on GPU (sm_80): warp-uniform runtime-guarded kernel verifies with 0 axioms/warnings."""
    src = tmp_path / "mv_gpu.mojo"
    src.write_text(
        """from std.memory import Pointer
from max.gpu import block_dim, thread_idx
from max.gpu.host import DeviceContext
from mover import prove_aligned, verified_div_pow2


def gpu_scale_mv(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    cols_arg: Int64,
):
    var cols = Int(cols_arg)
    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    if (
        cols > 0
        and cols <= 4096
        and bdim == 32
        and cols % (32 * 4) == 0
        and Int(out_ptr) % 16 == 0
        and Int(in_ptr) % 16 == 0
    ):
        prove_aligned[16](out_ptr)
        prove_aligned[16](in_ptr)
        var iters = verified_div_pow2[128](cols)
        for x in range(iters):
            var idx = x * 128 + tid * 4
            var v = in_ptr.unsafe_load[width=4, alignment=1](idx)
            out_ptr.unsafe_store[width=4, alignment=1](idx, v * Float32(2.0))
    else:
        if tid < cols:
            var v = in_ptr.unsafe_load[width=1, alignment=1](tid)
            out_ptr.unsafe_store[width=1, alignment=1](tid, v * Float32(2.0))


def main() raises:
    with DeviceContext() as ctx:
        var cols: Int64 = 256
        var d_in = ctx.enqueue_create_buffer[DType.float32](Int(cols))
        var d_out = ctx.enqueue_create_buffer[DType.float32](Int(cols))
        ctx.enqueue_function[gpu_scale_mv](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            cols,
            grid_dim=1,
            block_dim=32,
        )
        ctx.synchronize()
"""
    )
    report = verify_file(
        src,
        include_dirs=[MOJO_INC],
        target_accelerator="sm_80",
    )
    assert report.ok, f"obligations: {report.obligations}"
    assert report.axioms == []
    assert report.entrypoint_preconditions == []
    assert report.warnings == []
