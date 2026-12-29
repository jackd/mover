"""Unit & integration tests for F37 (`mover tune` / `src/mover/tune.py`)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mover.cli import main as cli_main
from mover.tune import (
    DEFAULT_TUNE_VARIANTS,
    TuneVariantMetrics,
    estimate_sm_occupancy_pct,
    parse_ptxas_verbose,
    rank_tune_variants,
    tune_file,
    validate_tune_variants,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
F37_FIXTURE = REPO_ROOT / "tests" / "e2e" / "fixtures" / "phase6_7" / "t1_f37_gpu_tune_kernel.mojo"
F34_RACE_TRAP = REPO_ROOT / "tests" / "e2e" / "fixtures" / "phase6_7" / "t2_f34_race_traps.mojo"
HAS_LLVM22 = shutil.which("opt-22") is not None and shutil.which("llc-22") is not None


def test_validate_tune_variants_and_ptxas_parsing() -> None:
    """Variant validation and `ptxas --verbose` regex parsing handle valid and invalid inputs."""
    assert validate_tune_variants(None) == list(DEFAULT_TUNE_VARIANTS)
    assert validate_tune_variants("native_assume,lower_auto,native_assume") == [
        "native_assume",
        "lower_auto",
    ]
    with pytest.raises(ValueError, match="Invalid tune variant"):
        validate_tune_variants("native_assume,bogus_variant")
    with pytest.raises(ValueError, match="At least one tune variant"):
        validate_tune_variants("")

    sample_stderr = (
        "ptxas info    : Compiling entry function 'max_flash_attention_causal_gpu' for 'sm_75'\n"
        "ptxas info    : Function properties for max_flash_attention_causal_gpu\n"
        "    64 bytes stack frame, 16 bytes spill stores, 32 bytes spill loads\n"
        "ptxas info    : Used 48 registers, 16384 bytes smem\n"
    )
    regs, spill_bytes, stack_bytes = parse_ptxas_verbose(sample_stderr)
    assert regs == 48
    assert spill_bytes == 48
    assert stack_bytes == 64
    assert 0.0 < estimate_sm_occupancy_pct(48, "sm_75") <= 100.0
    assert estimate_sm_occupancy_pct(32, "sm_80") == 100.0


def test_pareto_ranking_penalizes_spills_and_local_mem_over_regs() -> None:
    """FlashAttention regression check: 0-local-mem variant beats lower-reg `.local` variant."""
    native = TuneVariantMetrics(
        name="native_assume",
        strategy="native_assume",
        loop_unroll=None,
        ptx_insns=600,
        v4_mem_insns=16,
        b8_mem_insns=0,
        div_insns=0,
        local_mem_insns=0,
        regs=163,
        spill_bytes=0,
        stack_bytes=0,
        occupancy_pct=18.75,
    )
    lower_local = TuneVariantMetrics(
        name="lower_auto",
        strategy="lower",
        loop_unroll="auto",
        ptx_insns=520,
        v4_mem_insns=16,
        b8_mem_insns=0,
        div_insns=0,
        local_mem_insns=24,
        regs=80,
        spill_bytes=0,
        stack_bytes=256,
        occupancy_pct=37.5,
    )
    lower_spill = TuneVariantMetrics(
        name="lower_unroll_4",
        strategy="lower",
        loop_unroll="4",
        ptx_insns=450,
        v4_mem_insns=16,
        b8_mem_insns=0,
        div_insns=0,
        local_mem_insns=24,
        regs=96,
        spill_bytes=64,
        stack_bytes=256,
        occupancy_pct=31.25,
    )

    ranked, frontier, recommended = rank_tune_variants([lower_spill, lower_local, native])
    assert recommended == "native_assume"
    assert ranked[0].name == "native_assume"
    assert ranked[0].rank == 1
    assert ranked[0].pareto_optimal is True
    assert "native_assume" in frontier
    assert "lower_auto" in frontier  # higher occupancy & fewer insns -> non-dominated
    assert "lower_unroll_4" in frontier  # fewest insns -> non-dominated


def test_pareto_ranking_offline_ptx_fallback_without_ptxas() -> None:
    """When `ptxas` is absent (`regs=None, occupancy_pct=None`), PTX metrics rank cleanly."""
    v1 = TuneVariantMetrics(
        name="native_assume",
        strategy="native_assume",
        loop_unroll=None,
        ptx_insns=120,
        b8_mem_insns=4,
        div_insns=2,
        local_mem_insns=0,
    )
    v2 = TuneVariantMetrics(
        name="lower_auto",
        strategy="lower",
        loop_unroll="auto",
        ptx_insns=90,
        b8_mem_insns=0,
        div_insns=0,
        local_mem_insns=0,
    )
    ranked, frontier, recommended = rank_tune_variants([v1, v2])
    assert recommended == "lower_auto"
    assert frontier == ["lower_auto"]
    assert ranked[0].pareto_optimal is True
    assert ranked[1].pareto_optimal is False


@pytest.mark.skipif(not HAS_LLVM22, reason="requires opt-22 and llc-22")
def test_tune_file_single_verify_and_all_default_variants(tmp_path: Path) -> None:
    """`tune_file` runs Z3 verification exactly once and evaluates all 5 variants on `sm_80`."""
    src = tmp_path / "sound_tune_kernel.mojo"
    src.write_text(
        "from std.memory import Pointer\n"
        "from max.gpu import block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def sound_scale_loop_kernel(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    cols_arg: Int64,\n"
        "    scale: Float32,\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @requires(bdim == 32)\n"
        "    var cols = Int(cols_arg)\n"
        "    # @requires(cols >= 32 and cols <= 1024 and cols % 32 == 0)\n"
        "    # @requires_aligned[16](out_ptr)\n"
        "    # @requires_aligned[16](in_ptr)\n"
        "    # @requires_disjoint(out_ptr, in_ptr)\n"
        "    # @requires_isfinite(scale)\n"
        "    var base = bid * cols\n"
        "    var iters = cols // 32\n"
        "    for k in range(iters):\n"
        "        # @invariant(k >= 0 and k <= iters)\n"
        "        var idx = base + k * 32 + tid\n"
        "        var x = in_ptr.unsafe_load(idx)\n"
        "        out_ptr.unsafe_store(idx, x * scale + Float32(0.25))\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](256)\n"
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](256)\n"
        "        ctx.enqueue_function[sound_scale_loop_kernel](\n"
        "            d_out.unsafe_ptr(),\n"
        "            d_in.unsafe_ptr(),\n"
        "            Int64(128),\n"
        "            Float32(0.5),\n"
        "            grid_dim=2,\n"
        "            block_dim=32,\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )
    report = tune_file(
        src,
        target_accelerator="sm_80",
        desugar_comments=True,
        cache_dir=tmp_path / "cache",
    )
    assert report.ok is True, report.verification.format_text()
    assert report.verify_passes == 1
    assert len(report.variants) == 5
    assert report.recommended is not None
    assert report.recommended in report.pareto_frontier
    names = {v.name for v in report.variants}
    assert names == set(DEFAULT_TUNE_VARIANTS)
    assert all(v.ptx_insns > 0 for v in report.variants)


def test_tune_file_lower_only_suppresses_divergent_assume_and_resolves_sibling_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`tune_file` with lower-only variants suppresses resolved `DIVERGENT_ASSUME` under
    `deny_warnings=True` and resolves sibling local `.mojo` imports under `--comments`.
    """
    import mover.tune as tune_mod

    if not HAS_LLVM22:
        monkeypatch.setattr(tune_mod, "verify_llvm_ir_syntax", lambda _ir: None)
        monkeypatch.setattr(tune_mod, "optimize_llvm_ir", lambda ir_text, **_kw: ir_text)
        monkeypatch.setattr(
            tune_mod,
            "compile_llvm_ir_to_asm",
            lambda _ir, **_kw: (
                ".visible .entry kern() {\n"
                "\tld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd1];\n"
                "\tret;\n}\n"
            ),
        )

    (tmp_path / "tune_sib.mojo").write_text(
        "@always_inline\ndef bias_val() -> Float32:\n    return Float32(0.25)\n",
        encoding="utf-8",
    )
    src = tmp_path / "tune_div_warn.mojo"
    src.write_text(
        "from std.memory import Pointer\n"
        "from max.gpu import block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n"
        "from tune_sib import bias_val\n\n"
        "def div_warn_kernel(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @requires(bdim == 32)\n"
        "    # @prove(tid < 32)\n"
        "    out_ptr.unsafe_store(tid, bias_val())\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](32)\n"
        "        ctx.enqueue_function[div_warn_kernel](\n"
        "            d_out.unsafe_ptr(),\n"
        "            grid_dim=1,\n"
        "            block_dim=32,\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )
    rep_lower = tune_file(
        src,
        target_accelerator="sm_80",
        variants="lower_auto",
        desugar_comments=True,
        deny_warnings=True,
        cache_dir=tmp_path / "cache_lower",
    )
    assert rep_lower.ok is True, rep_lower.verification.format_text()
    assert rep_lower.verify_passes == 1
    assert not rep_lower.verification.warnings

    # When `native_assume` IS included, `DIVERGENT_ASSUME` remains active under `deny_warnings`.
    rep_native = tune_file(
        src,
        target_accelerator="sm_80",
        variants="native_assume",
        desugar_comments=True,
        deny_warnings=True,
        cache_dir=tmp_path / "cache_native",
    )
    assert rep_native.ok is False
    assert any(w.code == "DIVERGENT_ASSUME" for w in rep_native.verification.warnings)


def test_tune_fails_closed_on_failing_proof(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Failing proof exits 1 with `ok=False`, `recommended=None`, and empty `variants`."""
    rc = cli_main(
        [
            "tune",
            str(F34_RACE_TRAP),
            "--target-accelerator",
            "sm_80",
            "--comments",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--json",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["recommended"] is None
    assert payload["variants"] == []
    assert payload["pareto_frontier"] == []
    assert payload["verify_passes"] == 1


def test_tune_missing_file_and_bad_arch_exit_2_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing file and invalid `--target-accelerator` return exit 2 with structured JSON error."""
    missing = tmp_path / "missing_tune.mojo"
    rc1 = cli_main(["tune", str(missing), "--target-accelerator", "sm_80", "--json"])
    assert rc1 == 2
    p1 = json.loads(capsys.readouterr().out)
    assert p1["ok"] is False
    assert p1["error"]["type"] == "FileNotFoundError"

    rc2 = cli_main(["tune", str(F37_FIXTURE), "--target-accelerator", "invalid_arch", "--json"])
    assert rc2 == 2
    p2 = json.loads(capsys.readouterr().out)
    assert p2["ok"] is False
    assert p2["error"]["type"] == "ValueError"
