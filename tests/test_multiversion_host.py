"""Unit & integration tests for 8.1 Host-Side Kernel Multi-Versioning (`dispatch="host"`)."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from mover.multiversion import (
    FunctionMultiVersionInfo,
    MultiVersionReport,
    multiversion_file,
    synthesize_multiversion_source,
)
from mover.pipeline import verify_file

REPO_ROOT = Path(__file__).resolve().parent.parent
F36_FIXTURE = (
    REPO_ROOT / "tests" / "e2e" / "fixtures" / "phase6_7" / "t1_f36_dynamic_unannotated.mojo"
)
RMSNORM_BENCH = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm.mojo"
SOFTMAX_BENCH = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_softmax.mojo"
ROPE_BENCH = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_rope.mojo"


# ---------------------------------------------------------------------------
# Pure synthesis unit tests (fast, no Mojo compiler)
# ---------------------------------------------------------------------------


def test_host_dispatch_invalid_value_raises(tmp_path: Path) -> None:
    """Invalid `dispatch` raises ValueError in both synthesis and file APIs."""
    with pytest.raises(ValueError, match="Invalid dispatch mode"):
        synthesize_multiversion_source("def main():\n    pass\n", dispatch=cast(Any, "auto"))

    dummy = tmp_path / "dummy.mojo"
    dummy.write_text("def main():\n    pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid dispatch mode"):
        multiversion_file(dummy, dispatch=cast(Any, "bogus"), dry_run=True)


def test_host_dispatch_multiline_comments_tuple_dims_and_once_eval() -> None:
    """Multi-line enqueue_function with comments, tuple dims, and once-evaluated args."""
    src = (
        "from std.memory import Pointer\n"
        "from max.gpu import block_dim, block_idx, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def vec_kernel(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    cols_arg: Int64,\n"
        "):\n"
        "    comptime simd_width = 4\n"
        "    comptime block_size = 256\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var row = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var cols = Int(cols_arg)\n"
        "    var iters = ceildiv(cols // simd_width, bdim)\n"
        "    if tid < iters:\n"
        "        var off = row * cols + tid * simd_width\n"
        "        var v = in_ptr.unsafe_load[width=simd_width, alignment=1](off)\n"
        "        out_ptr.unsafe_store[width=simd_width, alignment=1](off, v)\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](1024)\n"
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](1024)\n"
        "        ctx.enqueue_function[vec_kernel](\n"
        "            d_out.unsafe_ptr(),  # output ptr (comment with parens)\n"
        "            d_in.unsafe_ptr(),   # input ptr\n"
        "            Int64(1024),\n"
        "            grid_dim=(4, 2),     # 2D grid\n"
        "            block_dim=(256, 1, 1),  # 3D block\n"
        "            shared_mem_bytes=0,\n"
        "        )\n"
    )
    out_src, infos = synthesize_multiversion_source(src, dispatch="host")
    assert len(infos) == 1
    info = infos[0]
    assert info.name == "vec_kernel"
    assert info.aligned_name == "vec_kernel_aligned"
    assert info.fallback_name == "vec_kernel_fallback"
    assert info.alignment_upgrades == 2

    # Host guard substitutes comptime ints, Int(...) casts, and tuple __mv_bx for bdim.
    assert "Int(out_ptr) % 16 == 0" in info.guard
    assert "Int(in_ptr) % 16 == 0" in info.guard
    assert "Int(cols_arg) % (256 * 4) == 0" in info.guard
    assert "__mv_bx == 256" in info.guard
    assert "block_size" not in info.guard
    assert "simd_width" not in info.guard

    # Split kernel definitions emitted with pure-Mojo contracts and no # @ directives.
    assert "def vec_kernel_aligned(" in out_src
    assert "def vec_kernel_fallback(" in out_src
    assert "@no_inline\ndef __mv_dispatch_vec_kernel(" in out_src
    assert "requires_aligned[16](out_ptr)" in out_src
    assert "requires_aligned[16](in_ptr)" in out_src
    assert "grid_dim=(__mv_gx, __mv_gy)," in out_src
    assert "block_dim=(__mv_bx, __mv_by, __mv_bz)," in out_src
    assert "shared_mem_bytes=__mv_kw_shared_mem_bytes," in out_src
    assert "# @" not in out_src

    # Fallback kernel has 0 contracts (no block.sum/block.max) and keeps alignment=1.
    fallback_section = out_src.split("def vec_kernel_fallback(")[1].split("@no_inline")[0]
    assert "requires" not in fallback_section
    assert "alignment=16" not in fallback_section
    assert "alignment=1" in fallback_section

    # Call-site expressions evaluated once at the __mv_dispatch_vec_kernel call.
    main_section = out_src.split("def main() raises:")[1]
    assert main_section.count("d_out.unsafe_ptr()") == 1
    assert main_section.count("d_in.unsafe_ptr()") == 1
    assert "__mv_dispatch_vec_kernel(" in main_section
    assert "enqueue_function[vec_kernel]" not in main_section


def test_host_dispatch_single_line_and_host_wrapper_untouched() -> None:
    """Single-line launch inside a host wrapper is rewritten; wrapper & helper are not split."""
    src = (
        "from mover import requires\n"
        "from std.memory import Pointer\n"
        "from max.gpu import block_dim, block_idx, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def device_helper(x: Float32) -> Float32:\n"
        "    return x * Float32(2.0)\n\n"
        "def scale_k(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    n_arg: Int64,\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var n = Int(n_arg)\n"
        "    var idx = bid * bdim + tid\n"
        "    if idx < n:\n"
        "        out_ptr.unsafe_store(idx, device_helper(in_ptr.unsafe_load(idx)))\n\n"
        "def launch_wrapper(\n"
        "    ctx: DeviceContext,\n"
        "    o: Pointer[Float32, MutAnyOrigin],\n"
        "    i: Pointer[Float32, MutAnyOrigin],\n"
        "    n: Int64,\n"
        ") raises:\n"
        "    ctx.enqueue_function[scale_k](o, i, n, grid_dim=4, block_dim=32)\n"
    )
    out_src, infos = synthesize_multiversion_source(src, dispatch="host")
    assert [i.name for i in infos] == ["scale_k"]
    assert "def device_helper(" in out_src
    assert "def device_helper_aligned" not in out_src
    assert "def launch_wrapper(" in out_src
    assert "def launch_wrapper_aligned" not in out_src
    assert "__mv_dispatch_scale_k(" in out_src.split("def launch_wrapper(")[1]
    # Per-symbol import filtering: `requires` already imported, only `requires_aligned` added.
    assert "from mover import requires_aligned\n" in out_src
    assert out_src.count("from mover import requires\n") == 1


def test_host_dispatch_fail_closed_edge_cases() -> None:
    """No launch site, CPU-only, name collision, arg mismatch, and missing block_dim fail closed."""
    # 1. No enqueue_function site (kernel-only)
    kernel_only = (
        "from std.memory import Pointer\n"
        "def k(p: Pointer[Float32, MutAnyOrigin], n: Int64):\n"
        "    var m = Int(n)\n"
        "    if m > 0:\n"
        "        p.unsafe_store(0, Float32(1.0))\n"
    )
    _, infos = synthesize_multiversion_source(kernel_only, dispatch="host")
    assert infos == []

    # 2. CPU-only file
    cpu_only = (
        "def add(a: Int, b: Int) -> Int:\n    return a + b\n\ndef main():\n    _ = add(1, 2)\n"
    )
    _, infos = synthesize_multiversion_source(cpu_only, dispatch="host")
    assert infos == []

    # 3. Name collision (`k_aligned` already defined)
    collision = (
        "from std.memory import Pointer\n"
        "from max.gpu.host import DeviceContext\n"
        "def k(p: Pointer[Float32, MutAnyOrigin], n: Int64):\n"
        "    if Int(n) > 0:\n"
        "        p.unsafe_store(0, Float32(1.0))\n"
        "def k_aligned():\n"
        "    pass\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d = ctx.enqueue_create_buffer[DType.float32](16)\n"
        "        ctx.enqueue_function[k](d.unsafe_ptr(), Int64(16), grid_dim=1, block_dim=16)\n"
    )
    _, infos = synthesize_multiversion_source(collision, dispatch="host")
    assert infos == []

    # 4. Arg-count mismatch
    arg_mismatch = (
        "from std.memory import Pointer\n"
        "from max.gpu.host import DeviceContext\n"
        "def k(p: Pointer[Float32, MutAnyOrigin], n: Int64):\n"
        "    if Int(n) > 0:\n"
        "        p.unsafe_store(0, Float32(1.0))\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d = ctx.enqueue_create_buffer[DType.float32](16)\n"
        "        ctx.enqueue_function[k](d.unsafe_ptr(), grid_dim=1, block_dim=16)\n"
    )
    _, infos = synthesize_multiversion_source(arg_mismatch, dispatch="host")
    assert infos == []

    # 5. Missing block_dim
    missing_bdim = (
        "from std.memory import Pointer\n"
        "from max.gpu.host import DeviceContext\n"
        "def k(p: Pointer[Float32, MutAnyOrigin], n: Int64):\n"
        "    if Int(n) > 0:\n"
        "        p.unsafe_store(0, Float32(1.0))\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d = ctx.enqueue_create_buffer[DType.float32](16)\n"
        "        ctx.enqueue_function[k](d.unsafe_ptr(), Int64(16), grid_dim=1)\n"
    )
    _, infos = synthesize_multiversion_source(missing_bdim, dispatch="host")
    assert infos == []


def test_report_schema_backward_compat_and_host_fields() -> None:
    """`MultiVersionReport.to_dict()` and `format_text()` expose `dispatch` & split names."""
    dev_fn = FunctionMultiVersionInfo(name="k", guard="Int(p) % 16 == 0")
    assert dev_fn.aligned_name is None
    assert dev_fn.fallback_name is None
    dev_rep = MultiVersionReport(
        ok=True,
        source_file="a.mojo",
        output=None,
        dry_run=True,
        guard="Int(p) % 16 == 0",
        functions=[dev_fn],
        source="",
        verification=None,
    )
    assert dev_rep.dispatch == "device"
    dev_dict = dev_rep.to_dict()
    assert dev_dict["dispatch"] == "device"
    assert dev_dict["functions"][0]["aligned_name"] is None
    assert dev_dict["functions"][0]["fallback_name"] is None
    assert "Dispatch      : device" in dev_rep.format_text()

    host_fn = FunctionMultiVersionInfo(
        name="k",
        guard="Int(p) % 16 == 0",
        aligned_name="k_aligned",
        fallback_name="k_fallback",
        alignment_upgrades=2,
    )
    host_rep = MultiVersionReport(
        ok=True,
        source_file="a.mojo",
        output=None,
        dry_run=True,
        guard="Int(p) % 16 == 0",
        functions=[host_fn],
        source="",
        verification=None,
        dispatch="host",
    )
    host_dict = host_rep.to_dict()
    assert host_dict["dispatch"] == "host"
    assert host_dict["functions"][0]["aligned_name"] == "k_aligned"
    assert host_dict["functions"][0]["fallback_name"] == "k_fallback"
    host_text = host_rep.format_text()
    assert "Dispatch      : host" in host_text
    assert "`k` -> `k_aligned` / `k_fallback`" in host_text


# ---------------------------------------------------------------------------
# End-to-end Z3 + Mojo integration tests (target_accelerator="sm_80")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixture_path", "expected_kernel", "min_upgrades", "has_block_reduction"),
    [
        (RMSNORM_BENCH, "max_rms_norm_gpu_block", 3, True),
        (SOFTMAX_BENCH, "max_softmax_gpu_block", 4, True),
        (ROPE_BENCH, "max_rope_gpu", 3, False),
        (F36_FIXTURE, "dynamic_scale_kernel", 0, False),
    ],
)
def test_host_multiversion_all_four_target_kernels(
    tmp_path: Path,
    fixture_path: Path,
    expected_kernel: str,
    min_upgrades: int,
    has_block_reduction: bool,
) -> None:
    """All 4 target kernels verify strictly (0 axioms, 0 warnings) with `dispatch="host"`."""
    # Strip `# @...` comments to test unannotated synthesis end-to-end.
    raw_lines = [
        ln
        for ln in fixture_path.read_text(encoding="utf-8").splitlines()
        if not re.match(r"^\s*#\s*@", ln)
    ]
    unannotated = tmp_path / f"{fixture_path.stem}_unannotated.mojo"
    unannotated.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    out_mojo = tmp_path / f"{fixture_path.stem}_host_mv.mojo"

    report = multiversion_file(
        unannotated,
        output=out_mojo,
        target_accelerator="sm_80",
        dry_run=False,
        dispatch="host",
    )
    assert report.ok is True, report.failure_reason
    assert report.dispatch == "host"
    assert out_mojo.exists()
    assert len(report.functions) == 1

    fn_info = report.functions[0]
    assert fn_info.name == expected_kernel
    assert fn_info.aligned_name == f"{expected_kernel}_aligned"
    assert fn_info.fallback_name == f"{expected_kernel}_fallback"
    assert fn_info.alignment_upgrades >= min_upgrades

    assert report.verification is not None
    assert report.verification.axioms == []
    assert report.verification.entrypoint_preconditions == []
    assert report.verification.warnings == []

    # Verify fallback contract policy: 0 contracts when no block reduction.
    out_text = out_mojo.read_text(encoding="utf-8")
    assert not any(re.match(r"^\s*#\s*@", ln) for ln in out_text.splitlines())
    fallback_sec = out_text.split(f"def {expected_kernel}_fallback(")[1].split("@no_inline")[0]
    assert "alignment=16" not in fallback_sec
    if has_block_reduction:
        assert "requires(bdim == block_size)" in fallback_sec
    else:
        assert "requires" not in fallback_sec

    # Re-verify written output file directly with strict pure-Mojo policy.
    v_rep = verify_file(
        out_mojo,
        target_accelerator="sm_80",
        desugar_comments=False,
    )
    assert v_rep.passes_policy(forbid_axioms=True, deny_warnings=True), v_rep.format_text(
        forbid_axioms=True, deny_warnings=True
    )


def test_host_multiversion_odd_constant_shape_and_dynamic_wrapper(tmp_path: Path) -> None:
    """Host dispatch verifies with 0 axioms for both odd constant (cols=4095) and dynamic shapes."""
    # 1. Odd constant shape (cols = 4095) on unannotated RMSNorm
    raw_lines = [
        ln
        for ln in RMSNORM_BENCH.read_text(encoding="utf-8").splitlines()
        if not re.match(r"^\s*#\s*@", ln)
    ]
    odd_src = "\n".join(raw_lines).replace("var cols: Int64 = 4096", "var cols: Int64 = 4095")
    odd_path = tmp_path / "rmsnorm_odd_4095.mojo"
    odd_path.write_text(odd_src + "\n", encoding="utf-8")

    odd_report = multiversion_file(
        odd_path,
        target_accelerator="sm_80",
        dry_run=True,
        dispatch="host",
    )
    assert odd_report.ok is True, odd_report.failure_reason
    assert odd_report.verification is not None
    assert odd_report.verification.axioms == []
    assert odd_report.verification.entrypoint_preconditions == []
    assert odd_report.verification.warnings == []

    # 2. Dynamic shape host launch wrapper
    dyn_src = (
        "from std.memory import Pointer\n"
        "from max.gpu import block_dim, block_idx, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def scale_dyn(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    n_arg: Int64,\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var n = Int(n_arg)\n"
        "    var idx = bid * bdim + tid\n"
        "    if idx < n:\n"
        "        out_ptr.unsafe_store(idx, in_ptr.unsafe_load(idx) * Float32(2.0))\n\n"
        "def launch_dynamic(rows: Int64, n: Int64) raises:\n"
        "    if rows >= 1 and rows <= 1024 and n >= 1 and n <= 65536:\n"
        "        with DeviceContext() as ctx:\n"
        "            var d_out = ctx.enqueue_create_buffer[DType.float32](Int(n))\n"
        "            var d_in = ctx.enqueue_create_buffer[DType.float32](Int(n))\n"
        "            ctx.enqueue_function[scale_dyn](\n"
        "                d_out.unsafe_ptr(),\n"
        "                d_in.unsafe_ptr(),\n"
        "                n,\n"
        "                grid_dim=Int(rows),\n"
        "                block_dim=32,\n"
        "            )\n"
        "            ctx.synchronize()\n\n"
        "def main() raises:\n"
        "    launch_dynamic(Int64(4), Int64(128))\n"
    )
    dyn_path = tmp_path / "dynamic_host_launch.mojo"
    dyn_path.write_text(dyn_src, encoding="utf-8")

    dyn_report = multiversion_file(
        dyn_path,
        target_accelerator="sm_80",
        dry_run=True,
        dispatch="host",
    )
    assert dyn_report.ok is True, dyn_report.failure_reason
    assert dyn_report.verification is not None
    assert dyn_report.verification.axioms == []
    assert dyn_report.verification.entrypoint_preconditions == []
    assert dyn_report.verification.warnings == []


def test_host_multiversion_negative_probe_rejects_unsound_alignment(tmp_path: Path) -> None:
    """Negative Z3 probe rejects unsound alignment=16 on odd-cols strided vec4 in host mode."""
    src = (
        "from std.memory import Pointer\n"
        "from max.gpu import block_idx, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def strided_vec4_odd_cols(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    num_cols_arg: Int64,\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var num_cols = Int(num_cols_arg)\n"
        "    var c = tid * 4\n"
        "    if c + 4 <= num_cols:\n"
        "        var off = bid * num_cols + c\n"
        "        var v = in_ptr.unsafe_load[width=4, alignment=1](off)\n"
        "        out_ptr.unsafe_store[width=4, alignment=1](off, v)\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](64)\n"
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](64)\n"
        "        ctx.enqueue_function[strided_vec4_odd_cols](\n"
        "            d_out.unsafe_ptr(),\n"
        "            d_in.unsafe_ptr(),\n"
        "            Int64(5),\n"
        "            grid_dim=4,\n"
        "            block_dim=4,\n"
        "        )\n"
        "        ctx.synchronize()\n"
    )
    src_path = tmp_path / "strided_odd_cols_host.mojo"
    src_path.write_text(src, encoding="utf-8")

    report = multiversion_file(
        src_path,
        target_accelerator="sm_80",
        dry_run=True,
        dispatch="host",
    )
    assert report.ok is True, report.failure_reason
    assert report.dispatch == "host"
    assert len(report.functions) == 1
    assert report.functions[0].alignment_upgrades == 0
    assert "alignment=16" not in report.source
    assert "alignment=1" in report.source
    assert report.verification is not None
    assert report.verification.axioms == []
    assert report.verification.entrypoint_preconditions == []
    assert report.verification.warnings == []


def test_host_multiversion_fail_closed_no_launch_site_writes_nothing(tmp_path: Path) -> None:
    """`multiversion_file(..., dispatch='host')` fails closed without writing output."""
    cpu_src = tmp_path / "cpu_only.mojo"
    cpu_src.write_text(
        "def add_one(x: Int) -> Int:\n    return x + 1\n\ndef main():\n    _ = add_one(41)\n",
        encoding="utf-8",
    )
    before_sha = hashlib.sha256(cpu_src.read_bytes()).hexdigest()
    out_path = tmp_path / "should_not_be_created.mojo"

    report = multiversion_file(
        cpu_src,
        output=out_path,
        dry_run=False,
        dispatch="host",
    )
    assert report.ok is False
    assert report.dispatch == "host"
    assert report.output is None
    assert report.failure_reason
    assert "enqueue_function" in report.failure_reason
    assert not out_path.exists()
    assert hashlib.sha256(cpu_src.read_bytes()).hexdigest() == before_sha


def test_host_multiversion_ptx_emits_two_entries(tmp_path: Path) -> None:
    """Synthesized host-dispatch kernel compiles to PTX with 2 `.visible .entry` symbols."""
    raw_lines = [
        ln
        for ln in ROPE_BENCH.read_text(encoding="utf-8").splitlines()
        if not re.match(r"^\s*#\s*@", ln)
    ]
    unannotated = tmp_path / "rope_unannotated.mojo"
    unannotated.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    out_mojo = tmp_path / "rope_host_mv.mojo"

    report = multiversion_file(
        unannotated,
        output=out_mojo,
        target_accelerator="sm_80",
        dry_run=False,
        dispatch="host",
    )
    assert report.ok is True, report.failure_reason
    assert out_mojo.exists()

    mojo_bin = shutil.which("mojo") or str(REPO_ROOT / ".venv" / "bin" / "mojo")
    ptx_dir = tmp_path / "ptx_out"
    ptx_dir.mkdir()
    asm_out = ptx_dir / "rope_host_mv.s"
    proc = subprocess.run(
        [
            str(mojo_bin),
            "build",
            "--emit",
            "asm",
            "-O3",
            "--target-accelerator",
            "sm_80",
            "-I",
            str(REPO_ROOT / "mojo"),
            str(out_mojo),
            "-o",
            str(asm_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Mojo emits GPU PTX into sidecar `.ptx` / `.s` files or the output path.
    ptx_texts: list[str] = []
    for p in sorted(ptx_dir.glob("*")):
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="ignore")
            if ".visible .entry" in text:
                ptx_texts.append(text)
    combined_ptx = "\n".join(ptx_texts)
    entries = re.findall(r"^\.visible \.entry\s+([^\s(]+)", combined_ptx, re.MULTILINE)
    assert len(entries) == 2, f"Expected 2 PTX .entry symbols, got {entries}"
