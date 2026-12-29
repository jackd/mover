"""Unit & integration tests for F36 (`mover multiversion` / `src/mover/multiversion.py`)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from mover.cli import main as cli_main
from mover.multiversion import multiversion_file, synthesize_multiversion_source
from mover.pipeline import verify_file
from mover.suggest import ContractSuggestion

REPO_ROOT = Path(__file__).resolve().parent.parent
F36_FIXTURE = (
    REPO_ROOT / "tests" / "e2e" / "fixtures" / "phase6_7" / "t1_f36_dynamic_unannotated.mojo"
)
RMSNORM_BENCH = REPO_ROOT / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm.mojo"


def test_synthesize_filters_thread_varying_and_emits_pure_mojo() -> None:
    """Thread-varying suggestions are filtered out; emitted output is pure Mojo with no `# @`."""
    src = (
        "from std.memory import Pointer\n"
        "from max.gpu import block_dim, block_idx, thread_idx\n\n"
        "def scale_kern(\n"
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
        "        var v = in_ptr.unsafe_load[width=1, alignment=1](idx)\n"
        "        out_ptr.unsafe_store[width=1, alignment=1](idx, v)\n"
    )
    bogus_divergent = ContractSuggestion(
        category="div_rem",
        function="scale_kern",
        loc=None,
        fn_loc=None,
        ir_line=1,
        snippet=None,
        contract_comment="# @requires(tid % 4 == 0)",
        contract_mojo="requires(tid % 4 == 0)",
        reason="divergent test",
        expected_unlock="none",
        trust_note="test",
    )
    uniform_div = ContractSuggestion(
        category="div_rem",
        function="scale_kern",
        loc=None,
        fn_loc=None,
        ir_line=2,
        snippet=None,
        contract_comment="# @requires(n_arg % 4 == 0)",
        contract_mojo="requires(n_arg % 4 == 0)",
        reason="uniform div test",
        expected_unlock="shift",
        trust_note="test",
    )

    out_src, infos = synthesize_multiversion_source(src, [bogus_divergent, uniform_div])
    assert len(infos) == 1
    info = infos[0]
    assert info.name == "scale_kern"
    assert "tid" not in info.guard
    assert "Int(out_ptr) % 16 == 0" in info.guard
    assert "Int(in_ptr) % 16 == 0" in info.guard
    assert "n % 4 == 0" in info.guard
    assert "from mover import prove, prove_aligned" in out_src
    assert "# @" not in out_src
    assert "else:" in out_src
    # Scalar width=1 at arbitrary `idx = bid * bdim + tid` MUST NOT be upgraded to alignment=16.
    assert info.alignment_upgrades == 0
    assert "alignment=16" not in out_src
    assert "alignment=1" in out_src


def test_synthesize_remaps_llvm_args_and_filters_out_of_scope_idents() -> None:
    """LLVM `arg<N>` tokens remap to Mojo locals; out-of-range and undeclared names are dropped."""
    src = (
        "from std.memory import Pointer\n"
        "from max.gpu import block_dim, block_idx, thread_idx\n\n"
        "def scale_kern(\n"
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
        "        var v = in_ptr.unsafe_load[width=1, alignment=1](idx)\n"
        "        out_ptr.unsafe_store[width=1, alignment=1](idx, v)\n"
    )
    suggestions = [
        ContractSuggestion(
            category="div_rem",
            function="scale_kern",
            loc=None,
            fn_loc=None,
            ir_line=1,
            snippet=None,
            contract_comment="# @requires(arg2 >= 0)",
            contract_mojo="requires(arg2 >= 0)",
            reason="llvm positional arg2",
            expected_unlock="shift",
            trust_note="test",
        ),
        ContractSuggestion(
            category="div_rem",
            function="scale_kern",
            loc=None,
            fn_loc=None,
            ir_line=2,
            snippet=None,
            contract_comment="# @requires(arg9 >= 0)",
            contract_mojo="requires(arg9 >= 0)",
            reason="out-of-range llvm arg",
            expected_unlock="none",
            trust_note="test",
        ),
        ContractSuggestion(
            category="loop_bounds",
            function="scale_kern",
            loc=None,
            fn_loc=None,
            ir_line=3,
            snippet=None,
            contract_comment="# @requires(undeclared_ssa > 0)",
            contract_mojo="requires(undeclared_ssa > 0)",
            reason="undeclared identifier",
            expected_unlock="none",
            trust_note="test",
        ),
    ]

    out_src, infos = synthesize_multiversion_source(src, suggestions)
    assert len(infos) == 1
    info = infos[0]
    assert "n >= 0" in info.guard
    assert "arg2" not in info.guard
    assert "arg2" not in out_src
    assert "arg9" not in info.guard
    assert "arg9" not in out_src
    assert "undeclared_ssa" not in info.guard
    assert "undeclared_ssa" not in out_src


def test_multiversion_file_dry_run_is_read_only_and_zero_axioms(tmp_path: Path) -> None:
    """`multiversion_file(..., dry_run=True)` never mutates input and verifies with 0 axioms."""
    work_src = tmp_path / "dyn_ro.mojo"
    work_src.write_text(F36_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    before_sha = hashlib.sha256(work_src.read_bytes()).hexdigest()

    report = multiversion_file(
        work_src,
        output=tmp_path / "should_not_exist.mojo",
        target_accelerator="sm_80",
        dry_run=True,
        cache_dir=tmp_path / "cache",
    )
    after_sha = hashlib.sha256(work_src.read_bytes()).hexdigest()
    assert before_sha == after_sha
    assert not (tmp_path / "should_not_exist.mojo").exists()
    assert report.ok is True, report.failure_reason
    assert report.dry_run is True
    assert report.output is None
    assert report.guard
    assert report.verification is not None
    assert report.verification.axioms == []
    assert report.verification.entrypoint_preconditions == []
    assert report.verification.warnings == []


def test_multiversion_file_writes_pure_mojo_output_verifying_strictly(tmp_path: Path) -> None:
    """Written multi-versioned file passes `verify_file(..., desugar_comments=False)` strictly."""
    out_mojo = tmp_path / "mv_out.mojo"
    report = multiversion_file(
        F36_FIXTURE,
        output=out_mojo,
        target_accelerator="sm_80",
        dry_run=False,
        cache_dir=tmp_path / "cache",
    )
    assert report.ok is True, report.failure_reason
    assert out_mojo.exists()
    text = out_mojo.read_text(encoding="utf-8")
    assert "# @" not in text
    assert "prove_aligned[16]" in text

    v_rep = verify_file(
        out_mojo,
        target_accelerator="sm_80",
        desugar_comments=False,
        cache_dir=tmp_path / "cache",
    )
    assert v_rep.passes_policy(forbid_axioms=True, deny_warnings=True), v_rep.format_text(
        forbid_axioms=True, deny_warnings=True
    )
    assert v_rep.axioms == []
    assert v_rep.warnings == []


def test_multiversion_missing_file_raises_and_cli_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing input file raises `FileNotFoundError` and CLI returns exit 2 JSON error."""
    missing = tmp_path / "nonexistent.mojo"
    with pytest.raises(FileNotFoundError):
        multiversion_file(missing, dry_run=True)

    rc = cli_main(["multiversion", str(missing), "--dry-run", "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]["type"] == "FileNotFoundError"


def test_multiversion_unannotated_rmsnorm_upgrades_vector_alignment(tmp_path: Path) -> None:
    """Unannotated dynamic-shape RMSNorm gets uniform guard + alignment=16 fast path."""
    raw_lines = [
        ln
        for ln in RMSNORM_BENCH.read_text(encoding="utf-8").splitlines()
        if not re.match(r"^\s*#\s*@", ln)
    ]
    unannotated = tmp_path / "rmsnorm_unannotated.mojo"
    unannotated.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    report = multiversion_file(
        unannotated,
        target_accelerator="sm_80",
        dry_run=True,
        cache_dir=tmp_path / "cache",
    )
    assert report.ok is True, report.failure_reason
    assert len(report.functions) == 1
    fn_info = report.functions[0]
    assert fn_info.alignment_upgrades >= 3
    assert "num_cols % (block_size * simd_width) == 0" in fn_info.guard
    assert "requires(bdim == block_size)" in report.source
    assert report.verification is not None
    assert report.verification.axioms == []
    assert report.verification.warnings == []


def test_multiversion_rejects_unsound_width4_alignment_when_cols_unguarded(
    tmp_path: Path,
) -> None:
    """Row-strided width=4 with unguarded `num_cols` (e.g. `num_cols = 5`) keeps alignment=1."""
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
    src_path = tmp_path / "strided_odd_cols.mojo"
    src_path.write_text(src, encoding="utf-8")

    # Probe mode emits explicit per-access prove_aligned[16](ptr + (off)) obligations.
    probe_src, probe_infos = synthesize_multiversion_source(
        src,
        upgrade_alignment=True,
        emit_access_alignment_proofs=True,
    )
    assert probe_infos[0].alignment_upgrades == 2
    assert "prove_aligned[16](in_ptr + (off))" in probe_src
    assert "prove_aligned[16](out_ptr + (off))" in probe_src

    # Z3 rejects the unguarded alignment=16 probe (num_cols=5 counterexample) and
    # multiversion_file soundly falls back to alignment=1.
    report = multiversion_file(
        src_path,
        target_accelerator="sm_80",
        dry_run=True,
        cache_dir=tmp_path / "cache",
    )
    assert report.ok is True, report.failure_reason
    assert len(report.functions) == 1
    assert report.functions[0].alignment_upgrades == 0
    assert "alignment=16" not in report.source
    assert "alignment=1" in report.source
    assert report.verification is not None
    assert report.verification.axioms == []
    assert report.verification.warnings == []


def test_multiversion_proves_and_upgrades_aligned_vec4_kernel(tmp_path: Path) -> None:
    """Guarded `cols % 4 == 0` with 4-element-strided `off = row * cols + c` upgrades soundly."""
    src = (
        "from std.memory import Pointer\n"
        "from max.gpu import block_idx, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def strided_vec4_aligned(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    cols_arg: Int64,\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var row = Int(block_idx.x)\n"
        "    var cols = Int(cols_arg)\n"
        "    var num_vecs = cols // 4\n"
        "    if tid < num_vecs:\n"
        "        var c = tid * 4\n"
        "        var off = row * cols + c\n"
        "        var v = in_ptr.unsafe_load[width=4, alignment=1](off)\n"
        "        out_ptr.unsafe_store[width=4, alignment=1](off, v * Float32(2.0))\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](128)\n"
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](128)\n"
        "        ctx.enqueue_function[strided_vec4_aligned](\n"
        "            d_out.unsafe_ptr(),\n"
        "            d_in.unsafe_ptr(),\n"
        "            Int64(32),\n"
        "            grid_dim=4,\n"
        "            block_dim=8,\n"
        "        )\n"
        "        ctx.synchronize()\n"
    )
    src_path = tmp_path / "strided_aligned.mojo"
    src_path.write_text(src, encoding="utf-8")
    out_mojo = tmp_path / "strided_aligned_mv.mojo"

    report = multiversion_file(
        src_path,
        output=out_mojo,
        target_accelerator="sm_80",
        dry_run=False,
        cache_dir=tmp_path / "cache",
    )
    assert report.ok is True, report.failure_reason
    assert out_mojo.exists()
    assert len(report.functions) == 1
    assert report.functions[0].alignment_upgrades == 2
    assert "cols % 4 == 0" in report.guard
    assert "prove_aligned[16](in_ptr)" in report.source
    assert "prove_aligned[16](out_ptr)" in report.source
    assert "alignment=16" in report.source
    assert "alignment=1" in report.source  # fallback else-branch preserved

    v_rep = verify_file(
        out_mojo,
        target_accelerator="sm_80",
        desugar_comments=False,
        cache_dir=tmp_path / "cache",
    )
    assert v_rep.passes_policy(forbid_axioms=True, deny_warnings=True), v_rep.format_text(
        forbid_axioms=True, deny_warnings=True
    )
    assert v_rep.axioms == []
    assert v_rep.warnings == []


def test_synthesize_handles_multiline_imports_idx_coords_and_substring_fn_names() -> None:
    """Multiline `from ... import (...)`, `Coord(Idx(...))`, and `rope` vs `rope_ragged`."""
    src = (
        "from std.memory import (\n"
        "    Pointer,\n"
        ")\n"
        "from layout import (\n"
        "    Coord,\n"
        "    Idx,\n"
        "    TileTensor,\n"
        "    row_major,\n"
        ")\n"
        "from max.gpu import block_idx, thread_idx\n\n"
        "def rope(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    rows_arg: Int64,\n"
        "    cols_arg: Int64,\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var row = Int(block_idx.x)\n"
        "    var rows = Int(rows_arg)\n"
        "    var cols = Int(cols_arg)\n"
        "    var tt = TileTensor(out_ptr, row_major(Coord(Idx(rows), Idx(cols))))\n"
        "    var c = tid * 4\n"
        "    if row < rows and c + 4 <= cols:\n"
        "        tt.store[width=4, alignment=1]("
        "Coord(Idx(row), Idx(c)), SIMD[DType.float32, 4](1.0))\n"
    )
    leaked_sug = ContractSuggestion(
        category="div_rem",
        function="rope_ragged",
        loc=None,
        fn_loc=None,
        ir_line=1,
        snippet=None,
        contract_comment="# @requires(cols_arg % 32 == 0)",
        contract_mojo="requires(cols_arg % 32 == 0)",
        reason="belongs to rope_ragged, must NOT leak into rope",
        expected_unlock="shift",
        trust_note="test",
    )
    exact_ns_sug = ContractSuggestion(
        category="div_rem",
        function="nn::rope[DType.float32]",
        loc=None,
        fn_loc=None,
        ir_line=2,
        snippet=None,
        contract_comment="# @requires(cols_arg % 4 == 0)",
        contract_mojo="requires(cols_arg % 4 == 0)",
        reason="exact ::rope match",
        expected_unlock="shift",
        trust_note="test",
    )

    probe_src, infos = synthesize_multiversion_source(
        src,
        [leaked_sug, exact_ns_sug],
        upgrade_alignment=True,
        emit_access_alignment_proofs=True,
    )
    assert len(infos) == 1
    info = infos[0]
    # 1) `from mover import ...` inserted cleanly outside multiline `from ... import (...)` blocks.
    mover_imp_idx = next(
        i for i, ln in enumerate(probe_src.splitlines()) if ln.startswith("from mover import ")
    )
    close_layout_idx = next(i for i, ln in enumerate(probe_src.splitlines()) if "row_major," in ln)
    assert mover_imp_idx > close_layout_idx
    # 2) `rope_ragged` suggestion did NOT leak into `rope`, while `nn::rope[...]` matched.
    assert "cols % 32 == 0" not in info.guard
    assert "cols % 4 == 0" in info.guard
    # 3) `Coord(Idx(rows), Idx(cols))` unwrapped to pure `Int` offset expression without `Idx(`.
    assert info.alignment_upgrades == 1
    assert "prove_aligned[16](out_ptr + ((row) * (cols) + (c)))" in probe_src


def test_multiversion_file_resolves_sibling_local_imports(tmp_path: Path) -> None:
    """`multiversion_file` succeeds when input `.mojo` imports a sibling local helper module."""
    helper = tmp_path / "mv_local_helper.mojo"
    helper.write_text(
        "@always_inline\ndef mul_two(v: SIMD[DType.float32, 4]) -> SIMD[DType.float32, 4]:\n"
        "    return v * Float32(2.0)\n",
        encoding="utf-8",
    )
    kern = tmp_path / "mv_with_sibling.mojo"
    kern.write_text(
        "from std.memory import Pointer\n"
        "from max.gpu import block_idx, thread_idx\n"
        "from max.gpu.host import DeviceContext\n"
        "from mv_local_helper import mul_two\n\n"
        "def strided_sibling_vec4(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    cols_arg: Int64,\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var row = Int(block_idx.x)\n"
        "    var cols = Int(cols_arg)\n"
        "    var num_vecs = cols // 4\n"
        "    if tid < num_vecs:\n"
        "        var c = tid * 4\n"
        "        var off = row * cols + c\n"
        "        var v = in_ptr.unsafe_load[width=4, alignment=1](off)\n"
        "        out_ptr.unsafe_store[width=4, alignment=1](off, mul_two(v))\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](128)\n"
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](128)\n"
        "        ctx.enqueue_function[strided_sibling_vec4](\n"
        "            d_out.unsafe_ptr(),\n"
        "            d_in.unsafe_ptr(),\n"
        "            Int64(32),\n"
        "            grid_dim=4,\n"
        "            block_dim=8,\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )
    report = multiversion_file(
        kern,
        target_accelerator="sm_80",
        dry_run=True,
        cache_dir=tmp_path / "cache",
    )
    assert report.ok is True, report.failure_reason
    assert len(report.functions) == 1
    assert report.functions[0].alignment_upgrades == 2
