"""Unit & integration tests for F37 (`mover tune` / `src/mover/tune.py`)."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import mover.tune as tune_mod
from mover.cli import main as cli_main
from mover.divergence import DivergenceWarning
from mover.prover import (
    AxiomRecord,
    ObligationResult,
    ProvenModuleFacts,
    VerificationReport,
)
from mover.tune import (
    DEFAULT_TUNE_VARIANTS,
    TuneReport,
    TuneVariantMetrics,
    estimate_sm_occupancy_pct,
    extract_ptx_entry_symbols,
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


# ---------------------------------------------------------------------------
# Phase 8.2 (F5-F8) Empirical Benchmarking & Staging Tests
# ---------------------------------------------------------------------------

_SYNTHETIC_PTX = """\
.version 8.0
.target sm_80
.visible .entry fake_kernel_main(.param .u64 p0)
{
    .reg .b32 %r<8>;
    ld.global.v4.f32 {%r1, %r2, %r3, %r4}, [%r0];
    ret;
}
.weak .entry fake_kernel_weak(.param .u64 p0)
{
    ret;
}
.entry fake_kernel_bare(.param .u64 p0)
{
    ret;
}
"""


def _make_verification_report(
    *,
    ok: bool = True,
    with_axiom: bool = False,
    with_warning: bool = False,
) -> VerificationReport:
    report = VerificationReport(source_file="/tmp/k.mojo", proven_facts=ProvenModuleFacts())
    if ok:
        report.obligations.append(
            ObligationResult(
                function="fake_kernel_main",
                kind="prove",
                loc=None,
                status="PROVEN",
                detail="proved",
            )
        )
    else:
        report.obligations.append(
            ObligationResult(
                function="fake_kernel_main",
                kind="prove",
                loc=None,
                status="FAILED",
                detail="counterexample found",
            )
        )
    if with_axiom:
        report.axioms.append(
            AxiomRecord(
                function="fake_kernel_main",
                loc=None,
                reason="trusted host axiom",
            )
        )
    if with_warning:
        report.warnings.append(
            DivergenceWarning(
                function="fake_kernel_main",
                loc=None,
                kind="comment",
                reason="unparsed comment contract",
            )
        )
    return report


def _patch_fast_tune_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ok: bool = True,
    with_axiom: bool = False,
    with_warning: bool = False,
    ptx_text: str = _SYNTHETIC_PTX,
    ptxas_available: bool = False,
) -> None:
    """Monkeypatch expensive Mojo/LLVM/Z3 stages for instant deterministic F6-F8 tests."""

    def _fake_prepare(src: Path, *, desugar_comments: bool, cache_dir: Path) -> tuple[Path, Any]:
        return src, None

    def _fake_emit_ll(
        compile_src: Path,
        *,
        cache_dir: Path,
        include_dirs: list[Path] | None = None,
        mojo_bin: Path | None = None,
        target_accelerator: str | None = None,
        import_root_dir: Path | None = None,
    ) -> Path:
        ll = cache_dir / "fake_verify.ll"
        ll.write_text("; fake llvm ir\n", encoding="utf-8")
        return ll

    def _fake_verify(*args: Any, **kwargs: Any) -> VerificationReport:
        return _make_verification_report(ok=ok, with_axiom=with_axiom, with_warning=with_warning)

    orig_which = shutil.which

    def _fake_which(name: str, *args: Any, **kwargs: Any) -> str | None:
        if name == "ptxas":
            return "/usr/bin/ptxas" if ptxas_available else None
        return orig_which(name, *args, **kwargs)

    monkeypatch.setattr(tune_mod, "_prepare_source", _fake_prepare)
    monkeypatch.setattr(tune_mod, "emit_verify_llvm", _fake_emit_ll)
    monkeypatch.setattr(tune_mod, "_sidecar_ll_paths", lambda _ll: [])
    monkeypatch.setattr(
        tune_mod, "parse_llvm_ir", lambda _ir, target_source=None: SimpleNamespace()
    )
    monkeypatch.setattr(tune_mod, "verify_module", _fake_verify)
    monkeypatch.setattr(tune_mod, "_append_unparsed_comment_warnings", lambda _r, _s: None)
    monkeypatch.setattr(tune_mod, "_compile_native_assume_ptx", lambda *a, **kw: [ptx_text])
    monkeypatch.setattr(tune_mod, "lower_llvm_ir", lambda ir, *a, **kw: SimpleNamespace(ir_text=ir))
    monkeypatch.setattr(tune_mod, "verify_llvm_ir_syntax", lambda _ir: None)
    monkeypatch.setattr(tune_mod, "optimize_llvm_ir", lambda ir, *a, **kw: ir)
    monkeypatch.setattr(tune_mod, "compile_llvm_ir_to_asm", lambda *a, **kw: ptx_text)
    monkeypatch.setattr(tune_mod.shutil, "which", _fake_which)


# --- Group A: F5 Data Model Defaults, Serialization & format_text() ---


def test_tune_data_model_defaults_and_backward_compat() -> None:
    """F5 additive fields default cleanly and preserve legacy serialization & advisory output."""
    v = TuneVariantMetrics(name="native_assume", strategy="native_assume", loop_unroll=None)
    assert v.latency_us is None
    assert v.max_abs_diff is None
    assert v.bench_ok is None
    assert v.speedup_vs_native is None

    vd = v.to_dict()
    legacy_keys = {
        "name",
        "strategy",
        "loop_unroll",
        "ptx_insns",
        "v4_mem_insns",
        "b8_mem_insns",
        "div_insns",
        "branch_insns",
        "call_insns",
        "local_mem_insns",
        "ptx_reg_decls",
        "regs",
        "spill_bytes",
        "stack_bytes",
        "occupancy_pct",
        "pareto_optimal",
        "rank",
    }
    new_keys = {"latency_us", "max_abs_diff", "bench_ok", "speedup_vs_native"}
    assert legacy_keys.issubset(vd.keys())
    assert new_keys.issubset(vd.keys())
    assert all(vd[k] is None for k in new_keys)

    # Non-finite max_abs_diff is sanitized to None so JSON stays RFC 8259 compliant.
    v_nan = TuneVariantMetrics(
        name="lower_auto",
        strategy="lower",
        loop_unroll="auto",
        latency_us=12.345678,
        max_abs_diff=float("nan"),
        bench_ok=False,
        speedup_vs_native=1.234567,
    )
    vd_nan = v_nan.to_dict()
    assert vd_nan["latency_us"] == 12.3457
    assert vd_nan["max_abs_diff"] is None
    assert vd_nan["speedup_vs_native"] == 1.2346
    json.dumps(vd_nan, allow_nan=False)

    rep = TuneReport(
        ok=True,
        source_file="/tmp/k.mojo",
        target_accelerator="sm_80",
        ptxas_available=False,
        verify_passes=1,
        verification=_make_verification_report(ok=True),
        recommended="native_assume",
        pareto_frontier=["native_assume"],
        variants=[TuneVariantMetrics("native_assume", "native_assume", None, rank=1)],
    )
    assert rep.selection_mode == "advisory"
    assert rep.bench_backend is None
    assert rep.bench_metadata is None
    rd = rep.to_dict()
    assert rd["selection_mode"] == "advisory"
    assert rd["bench_backend"] is None
    assert rd["bench_metadata"] is None
    assert rd["recommended"] == "native_assume"

    txt = rep.format_text()
    assert "mode=advisory" in txt
    assert "Latency(μs)" not in txt
    assert "MaxDiff" not in txt


def test_tune_report_format_text_empirical_mode() -> None:
    """Empirical `format_text()` displays timing/parity columns, FAIL status, and parity abort."""
    v_ok = TuneVariantMetrics(
        name="lower_auto",
        strategy="lower",
        loop_unroll="auto",
        ptx_insns=90,
        regs=48,
        occupancy_pct=62.5,
        latency_us=42.5,
        max_abs_diff=0.0,
        bench_ok=True,
        speedup_vs_native=1.5,
        pareto_optimal=True,
        rank=1,
    )
    v_fail = TuneVariantMetrics(
        name="lower_unroll_4",
        strategy="lower",
        loop_unroll="4",
        ptx_insns=80,
        latency_us=30.0,
        max_abs_diff=0.05,
        bench_ok=False,
        speedup_vs_native=None,
        pareto_optimal=False,
        rank=0,
    )
    rep = TuneReport(
        ok=True,
        source_file="/tmp/k.mojo",
        target_accelerator="sm_89",
        ptxas_available=True,
        verify_passes=1,
        verification=_make_verification_report(ok=True),
        recommended="lower_auto",
        pareto_frontier=["lower_auto"],
        variants=[v_ok, v_fail],
        selection_mode="empirical",
        bench_backend="results_json",
        bench_metadata={"gpu_name": "NVIDIA L4"},
    )
    txt = rep.format_text()
    assert "mode=empirical" in txt
    assert "Latency(μs)" in txt
    assert "Speedup" in txt
    assert "MaxDiff" in txt
    assert "Status" in txt
    assert "42.50" in txt
    assert "1.50x" in txt
    assert "| OK |" in txt
    assert "| FAIL |" in txt
    assert "Recommended: lower_auto" in txt

    # All-disqualified empirical report shows parity failure message (not unverified abort).
    rep_all_fail = TuneReport(
        ok=False,
        source_file="/tmp/k.mojo",
        target_accelerator="sm_89",
        ptxas_available=False,
        verify_passes=1,
        verification=_make_verification_report(ok=True),
        recommended=None,
        pareto_frontier=[],
        variants=[v_fail],
        selection_mode="empirical",
        bench_backend="results_json",
    )
    txt_fail = rep_all_fail.format_text()
    assert "mode=empirical" in txt_fail
    assert "numerical parity gate" in txt_fail
    assert "unverified kernel" not in txt_fail

    # Unverified kernel preserves exact abort message even if selection_mode were empirical.
    rep_unverified = TuneReport(
        ok=False,
        source_file="/tmp/k.mojo",
        target_accelerator="sm_89",
        ptxas_available=False,
        verify_passes=1,
        verification=_make_verification_report(ok=False),
        recommended=None,
        pareto_frontier=[],
        variants=[],
    )
    assert (
        "Tuning aborted: refusing to recommend variants for unverified kernel."
        in rep_unverified.format_text()
    )


# --- Group B: F5 & F8 Empirical Ranking ---


def test_rank_tune_variants_empirical_ordering_and_tiebreaking() -> None:
    """Empirical ranking orders by `(latency_us, spill_bytes, local_mem + stack, ptx_insns)`."""
    # Variant A is faster empirically despite worse static PTX/spill metrics.
    v_fast = TuneVariantMetrics(
        name="lower_unroll_4",
        strategy="lower",
        loop_unroll="4",
        ptx_insns=600,
        spill_bytes=32,
        local_mem_insns=4,
        latency_us=25.0,
        bench_ok=True,
    )
    v_slow_clean = TuneVariantMetrics(
        name="native_assume",
        strategy="native_assume",
        loop_unroll=None,
        ptx_insns=200,
        spill_bytes=0,
        local_mem_insns=0,
        latency_us=40.0,
        bench_ok=True,
    )
    # Advisory mode picks clean static variant; empirical mode picks faster latency_us.
    _, _, adv_rec = rank_tune_variants([v_fast, v_slow_clean], empirical=False)
    assert adv_rec == "native_assume"

    emp_ranked, emp_frontier, emp_rec = rank_tune_variants([v_slow_clean, v_fast], empirical=True)
    assert emp_rec == "lower_unroll_4"
    assert emp_ranked[0].name == "lower_unroll_4"
    assert emp_ranked[0].rank == 1
    assert emp_ranked[0].pareto_optimal is True
    assert "lower_unroll_4" in emp_frontier
    assert "native_assume" in emp_frontier  # slower but fewer spills/insns -> Pareto non-dominated

    # Tie-breaking at identical latency_us: spill -> local+stack -> ptx_insns -> input order.
    t_spill = TuneVariantMetrics(
        "lower_unroll_4", "lower", "4", spill_bytes=16, ptx_insns=90, latency_us=10.0, bench_ok=True
    )
    t_local = TuneVariantMetrics(
        "lower_unroll_2",
        "lower",
        "2",
        spill_bytes=0,
        local_mem_insns=2,
        stack_bytes=8,
        ptx_insns=90,
        latency_us=10.0,
        bench_ok=True,
    )
    t_insns = TuneVariantMetrics(
        "lower_auto", "lower", "auto", spill_bytes=0, ptx_insns=100, latency_us=10.0, bench_ok=True
    )
    t_best_1 = TuneVariantMetrics(
        "native_assume",
        "native_assume",
        None,
        spill_bytes=0,
        ptx_insns=80,
        latency_us=10.0,
        bench_ok=True,
    )
    t_best_2 = TuneVariantMetrics(
        "lower_unroll_disable",
        "lower",
        "disable",
        spill_bytes=0,
        ptx_insns=80,
        latency_us=10.0,
        bench_ok=True,
    )
    tied_ranked, tied_frontier, tied_rec = rank_tune_variants(
        [t_spill, t_local, t_insns, t_best_1, t_best_2], empirical=True
    )
    assert [v.name for v in tied_ranked] == [
        "native_assume",
        "lower_unroll_disable",
        "lower_auto",
        "lower_unroll_2",
        "lower_unroll_4",
    ]
    assert tied_rec == "native_assume"
    assert tied_frontier == ["native_assume", "lower_unroll_disable"]


def test_rank_tune_variants_empirical_disqualifies_bench_ok_false() -> None:
    """Disqualified variant (`bench_ok=False`) gets rank=0, never recommended, never dominates."""
    v_bad = TuneVariantMetrics(
        name="lower_unroll_4",
        strategy="lower",
        loop_unroll="4",
        ptx_insns=50,
        latency_us=5.0,
        max_abs_diff=1.0,
        bench_ok=False,
    )
    v_good = TuneVariantMetrics(
        name="lower_auto",
        strategy="lower",
        loop_unroll="auto",
        ptx_insns=120,
        latency_us=20.0,
        max_abs_diff=0.0,
        bench_ok=True,
    )
    ranked, frontier, rec = rank_tune_variants([v_bad, v_good], empirical=True)
    assert rec == "lower_auto"
    assert frontier == ["lower_auto"]
    by_name = {v.name: v for v in ranked}
    assert by_name["lower_auto"].rank == 1
    assert by_name["lower_auto"].pareto_optimal is True
    assert by_name["lower_unroll_4"].rank == 0
    assert by_name["lower_unroll_4"].pareto_optimal is False


def test_rank_tune_variants_empirical_all_disqualified() -> None:
    """When all variants fail parity, empirical ranking returns `(ranked, [], None)`."""
    v1 = TuneVariantMetrics("native_assume", "native_assume", None, latency_us=10.0, bench_ok=False)
    v2 = TuneVariantMetrics("lower_auto", "lower", "auto", latency_us=8.0, bench_ok=False)
    ranked, frontier, rec = rank_tune_variants([v1, v2], empirical=True)
    assert rec is None
    assert frontier == []
    assert len(ranked) == 2
    assert all(v.rank == 0 and v.pareto_optimal is False for v in ranked)


# --- Group C: F6 --bench-results Ingestion, Schemas, Hydration & Fail-Closed ---


def test_tune_bench_results_flat_schema_and_speedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flat `--bench-results` JSON elevates to empirical mode and computes `speedup_vs_native`."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    res_json = tmp_path / "results.json"
    res_json.write_text(
        json.dumps(
            {
                "native_assume": {"latency_us": 100.0},
                "lower_auto": {"latency_us": 50.0, "max_abs_diff": 0.0},
            }
        ),
        encoding="utf-8",
    )

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        bench_results=res_json,
    )
    assert rep.ok is True
    assert rep.selection_mode == "empirical"
    assert rep.bench_backend == "results_json"
    assert rep.bench_metadata is None
    assert rep.recommended == "lower_auto"
    by_name = {v.name: v for v in rep.variants}
    assert by_name["lower_auto"].speedup_vs_native == pytest.approx(2.0)
    assert by_name["native_assume"].speedup_vs_native == pytest.approx(1.0)
    assert by_name["lower_auto"].bench_ok is True
    assert by_name["native_assume"].bench_ok is True


def test_tune_bench_results_missing_native_assume_speedup_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `native_assume` is not in `variants`, `speedup_vs_native` is cleanly `None`."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    res_json = tmp_path / "results.json"
    res_json.write_text(
        json.dumps(
            {
                "lower_auto": {"latency_us": 60.0},
                "lower_unroll_2": {"latency_us": 30.0},
            }
        ),
        encoding="utf-8",
    )
    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["lower_auto", "lower_unroll_2"],
        bench_results=res_json,
    )
    assert rep.ok is True
    assert rep.recommended == "lower_unroll_2"
    assert all(v.speedup_vs_native is None for v in rep.variants)


def test_tune_bench_results_envelope_schema_and_ptxas_hydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Envelope JSON hydrates `regs`/`spill_bytes`/`stack_bytes`, `occupancy_pct`, and metadata."""
    _patch_fast_tune_pipeline(monkeypatch, ptxas_available=False)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    res_json = tmp_path / "envelope.json"
    res_json.write_text(
        json.dumps(
            {
                "gpu_name": "NVIDIA L4",
                "gpu_sm_arch": "sm_89",
                "variants": {
                    "native_assume": {
                        "latency_us": 80.0,
                        "regs": 64,
                        "spill_bytes": 0,
                        "stack_bytes": 0,
                    },
                    "lower_auto": {
                        "latency_us": 40.0,
                        "regs": 48,
                        "spill_bytes": 16,
                        "stack_bytes": 32,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    rep = tune_file(
        src,
        target_accelerator="sm_89",
        variants=["native_assume", "lower_auto"],
        bench_results=res_json,
    )
    assert rep.ok is True
    assert rep.selection_mode == "empirical"
    assert rep.bench_backend == "results_json"
    assert rep.ptxas_available is True
    assert rep.bench_metadata == {"gpu_name": "NVIDIA L4", "gpu_sm_arch": "sm_89"}
    by_name = {v.name: v for v in rep.variants}
    assert by_name["native_assume"].regs == 64
    assert by_name["native_assume"].occupancy_pct == estimate_sm_occupancy_pct(64, "sm_89")
    assert by_name["lower_auto"].regs == 48
    assert by_name["lower_auto"].spill_bytes == 16
    assert by_name["lower_auto"].stack_bytes == 32
    assert by_name["lower_auto"].occupancy_pct == estimate_sm_occupancy_pct(48, "sm_89")


@pytest.mark.parametrize(
    "raw_payload",
    [
        # Missing variant
        '{"native_assume": {"latency_us": 10.0}}',
        # Missing latency_us
        '{"native_assume": {"latency_us": 10.0}, "lower_auto": {}}',
        # Zero latency
        '{"native_assume": {"latency_us": 10.0}, "lower_auto": {"latency_us": 0.0}}',
        # Negative latency
        '{"native_assume": {"latency_us": 10.0}, "lower_auto": {"latency_us": -5.0}}',
        # NaN latency
        '{"native_assume": {"latency_us": 10.0}, "lower_auto": {"latency_us": NaN}}',
        # Infinity latency
        '{"native_assume": {"latency_us": 10.0}, "lower_auto": {"latency_us": Infinity}}',
        # Boolean latency (True/False)
        '{"native_assume": {"latency_us": 10.0}, "lower_auto": {"latency_us": true}}',
        '{"native_assume": {"latency_us": 10.0}, "lower_auto": {"latency_us": false}}',
        # String latency
        '{"native_assume": {"latency_us": 10.0}, "lower_auto": {"latency_us": "12.5"}}',
        # Invalid regs (bool / negative)
        '{"native_assume": {"latency_us": 10.0, "regs": true}, "lower_auto": {"latency_us": 5.0}}',
        '{"native_assume": {"latency_us": 10.0, "regs": -1}, "lower_auto": {"latency_us": 5.0}}',
        # Invalid max_abs_diff type (bool / string)
        (
            '{"native_assume": {"latency_us": 10.0}, '
            '"lower_auto": {"latency_us": 5.0, "max_abs_diff": true}}'
        ),
        (
            '{"native_assume": {"latency_us": 10.0}, '
            '"lower_auto": {"latency_us": 5.0, "max_abs_diff": "0.0"}}'
        ),
        # Malformed JSON
        "{not valid json",
        # Non-object top level
        "[1, 2, 3]",
        # Non-object variants field
        '{"variants": []}',
    ],
)
def test_tune_bench_results_fail_closed_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_payload: str
) -> None:
    """All malformed or invalid `--bench-results` payloads fail closed with `ValueError`."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    res_json = tmp_path / "bad.json"
    res_json.write_text(raw_payload, encoding="utf-8")

    with pytest.raises(ValueError):
        tune_file(
            src,
            target_accelerator="sm_80",
            variants=["native_assume", "lower_auto"],
            bench_results=res_json,
        )


def test_tune_bench_results_missing_file_and_mutual_exclusivity(tmp_path: Path) -> None:
    """Missing `--bench-results` raises `FileNotFoundError`; cmd+results raises `ValueError`."""
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        tune_file(src, target_accelerator="sm_80", bench_results=tmp_path / "nope.json")

    res_json = tmp_path / "res.json"
    res_json.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot specify both"):
        tune_file(src, target_accelerator="sm_80", bench_cmd="echo {}", bench_results=res_json)


# --- Group D: F7 --emit-variants-dir & --bench-cmd Staging Hook ---


def test_tune_emit_variants_dir_writes_ptx_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--emit-variants-dir` exports per-variant PTX and `manifest.json` matching § 8.2 schema."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    stage_dir = tmp_path / "staged"

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        emit_variants_dir=stage_dir,
    )
    assert rep.ok is True
    assert rep.selection_mode == "advisory"
    manifest_path = stage_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_file"] == str(src.resolve())
    assert manifest["target_accelerator"] == "sm_80"
    assert len(manifest["variants"]) == 2
    for entry in manifest["variants"]:
        assert set(entry.keys()) == {
            "name",
            "strategy",
            "loop_unroll",
            "ptx_paths",
            "cubin_paths",
            "entry_symbols",
        }
        assert len(entry["ptx_paths"]) == 1
        assert Path(entry["ptx_paths"][0]).is_file()
        assert entry["entry_symbols"] == [
            "fake_kernel_main",
            "fake_kernel_weak",
            "fake_kernel_bare",
        ]

    # Verify deduplication in first-seen order directly.
    assert extract_ptx_entry_symbols([_SYNTHETIC_PTX, _SYNTHETIC_PTX]) == [
        "fake_kernel_main",
        "fake_kernel_weak",
        "fake_kernel_bare",
    ]


@pytest.mark.parametrize(
    ("ok", "with_axiom", "with_warning", "forbid_axioms", "deny_warnings"),
    [
        (False, False, False, False, False),
        (True, True, False, True, False),
        (True, False, True, False, True),
    ],
)
def test_tune_emit_variants_dir_not_written_on_unverified_or_policy_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ok: bool,
    with_axiom: bool,
    with_warning: bool,
    forbid_axioms: bool,
    deny_warnings: bool,
) -> None:
    """`emit_variants_dir` is NOT created when Z3 verification or policy fails."""
    _patch_fast_tune_pipeline(monkeypatch, ok=ok, with_axiom=with_axiom, with_warning=with_warning)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    stage_dir = tmp_path / "must_not_exist"

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        forbid_axioms=forbid_axioms,
        deny_warnings=deny_warnings,
        emit_variants_dir=stage_dir,
    )
    assert rep.ok is False
    assert rep.verify_passes == 1
    assert rep.variants == []
    assert not stage_dir.exists()


def test_tune_bench_cmd_env_var_and_stdout_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--bench-cmd` receives `MOVER_TUNE_MANIFEST` and ingests stdout timing JSON."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")

    harness = tmp_path / "bench_stdout.py"
    harness.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "m = json.loads(Path(os.environ['MOVER_TUNE_MANIFEST']).read_text())\n"
        "assert len(m['variants']) == 2\n"
        "for v in m['variants']:\n"
        "    assert Path(v['ptx_paths'][0]).is_file()\n"
        "print(json.dumps({\n"
        "    'gpu_name': 'FakeGPU',\n"
        "    'variants': {\n"
        "        'native_assume': {'latency_us': 90.0, 'max_abs_diff': 0.0},\n"
        "        'lower_auto': {'latency_us': 45.0, 'max_abs_diff': 0.0},\n"
        "    },\n"
        "}))\n",
        encoding="utf-8",
    )

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        bench_cmd=f"{sys.executable} {harness}",
    )
    assert rep.ok is True
    assert rep.selection_mode == "empirical"
    assert rep.bench_backend == "bench_cmd"
    assert rep.bench_metadata == {"gpu_name": "FakeGPU"}
    assert rep.recommended == "lower_auto"
    by_name = {v.name: v for v in rep.variants}
    assert by_name["lower_auto"].speedup_vs_native == pytest.approx(2.0)


def test_tune_bench_cmd_manifest_placeholder_and_results_file_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--bench-cmd` expands `{manifest}` and reads `MOVER_TUNE_RESULTS` when stdout is empty."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")

    harness = tmp_path / "bench_file.py"
    harness.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "m = json.loads(Path(sys.argv[1]).read_text())\n"
        "assert m['target_accelerator'] == 'sm_80'\n"
        "out = Path(os.environ['MOVER_TUNE_RESULTS'])\n"
        "out.write_text(json.dumps({\n"
        "    'native_assume': {'latency_us': 50.0},\n"
        "    'lower_auto': {'latency_us': 25.0},\n"
        "}))\n",
        encoding="utf-8",
    )

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        bench_cmd=f"{sys.executable} {harness} {{manifest}}",
    )
    assert rep.ok is True
    assert rep.selection_mode == "empirical"
    assert rep.bench_backend == "bench_cmd"
    assert rep.recommended == "lower_auto"


def test_tune_bench_cmd_fail_closed_exit_code_and_bad_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--bench-cmd` fails closed on non-zero exit, empty output, bad JSON, or missing variants."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")

    # Non-zero exit code
    with pytest.raises(ValueError, match="exit code 3"):
        tune_file(
            src,
            target_accelerator="sm_80",
            variants=["native_assume", "lower_auto"],
            bench_cmd=f"{sys.executable} -c 'import sys; sys.exit(3)'",
        )

    # Empty output
    with pytest.raises(ValueError, match="produced no timing JSON"):
        tune_file(
            src,
            target_accelerator="sm_80",
            variants=["native_assume", "lower_auto"],
            bench_cmd=f"{sys.executable} -c 'pass'",
        )

    # Malformed JSON
    with pytest.raises(ValueError, match="Invalid benchmark results JSON"):
        tune_file(
            src,
            target_accelerator="sm_80",
            variants=["native_assume", "lower_auto"],
            bench_cmd=f"{sys.executable} -c 'print(\"not-json\")'",
        )

    # Incomplete variants
    incomplete_script = tmp_path / "incomplete.py"
    incomplete_script.write_text(
        'import json; print(json.dumps({"native_assume": {"latency_us": 10.0}}))\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing benchmark timing entry"):
        tune_file(
            src,
            target_accelerator="sm_80",
            variants=["native_assume", "lower_auto"],
            bench_cmd=f"{sys.executable} {incomplete_script}",
        )


def test_tune_verify_before_bench_never_invokes_bench_cmd_on_failed_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify-before-bench invariant: `bench_cmd` is NEVER invoked on failed proof or policy."""
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    sentinel = tmp_path / "bench_was_invoked.txt"
    cmd = f"{sys.executable} -c \"from pathlib import Path; Path('{sentinel}').write_text('ran')\""

    # Case 1: Z3 verification fails
    _patch_fast_tune_pipeline(monkeypatch, ok=False)
    rep1 = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        bench_cmd=cmd,
    )
    assert rep1.ok is False
    assert rep1.verify_passes == 1
    assert rep1.variants == []
    assert not sentinel.exists()

    # Case 2: forbid_axioms policy fails
    _patch_fast_tune_pipeline(monkeypatch, ok=True, with_axiom=True)
    rep2 = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        forbid_axioms=True,
        bench_cmd=cmd,
    )
    assert rep2.ok is False
    assert rep2.verify_passes == 1
    assert rep2.variants == []
    assert not sentinel.exists()


# --- Group E: F8 Parity Gate, --bench Auto-Probe, & Lightweight Real Integration ---


def test_tune_parity_gate_disqualifies_bad_variant_and_picks_next_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parity gate disqualifies variant with `max_abs_diff > tol` and picks next fastest valid."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    res_json = tmp_path / "parity.json"
    res_json.write_text(
        json.dumps(
            {
                "lower_unroll_4": {"latency_us": 10.0, "max_abs_diff": 1e-3},
                "lower_auto": {"latency_us": 20.0, "max_abs_diff": 0.0},
                "native_assume": {"latency_us": 30.0, "max_abs_diff": 0.0},
            }
        ),
        encoding="utf-8",
    )

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto", "lower_unroll_4"],
        bench_results=res_json,
    )
    assert rep.ok is True
    assert rep.recommended == "lower_auto"
    assert "lower_unroll_4" not in rep.pareto_frontier
    by_name = {v.name: v for v in rep.variants}
    assert by_name["lower_unroll_4"].bench_ok is False
    assert by_name["lower_unroll_4"].rank == 0
    assert by_name["lower_unroll_4"].pareto_optimal is False
    assert by_name["lower_unroll_4"].speedup_vs_native is None
    assert by_name["lower_auto"].bench_ok is True
    assert by_name["lower_auto"].speedup_vs_native == pytest.approx(1.5)


def test_tune_parity_gate_disqualifies_nan_inf_and_negative_max_abs_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`NaN`, `Infinity`, and negative `max_abs_diff` are disqualified and JSON stays RFC 8259."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    res_json = tmp_path / "nan_diff.json"
    res_json.write_text(
        '{"native_assume": {"latency_us": 30.0, "max_abs_diff": 0.0}, '
        '"lower_auto": {"latency_us": 10.0, "max_abs_diff": NaN}, '
        '"lower_unroll_2": {"latency_us": 12.0, "max_abs_diff": Infinity}, '
        '"lower_unroll_4": {"latency_us": 15.0, "max_abs_diff": -0.01}}',
        encoding="utf-8",
    )

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto", "lower_unroll_2", "lower_unroll_4"],
        bench_results=res_json,
    )
    assert rep.ok is True
    assert rep.recommended == "native_assume"
    by_name = {v.name: v for v in rep.variants}
    assert by_name["lower_auto"].bench_ok is False
    assert by_name["lower_unroll_2"].bench_ok is False
    assert by_name["lower_unroll_4"].bench_ok is False
    assert by_name["native_assume"].bench_ok is True
    # Strict RFC 8259 JSON serialization must succeed without NaN/Infinity tokens.
    json.dumps(rep.to_dict(), allow_nan=False)


def test_tune_parity_gate_all_variants_fail_returns_ok_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When all variants fail parity, `tune_file` returns `ok=False`, `recommended=None`."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    res_json = tmp_path / "all_fail.json"
    res_json.write_text(
        json.dumps(
            {
                "native_assume": {"latency_us": 30.0, "max_abs_diff": 1e-2},
                "lower_auto": {"latency_us": 20.0, "max_abs_diff": 1e-2},
            }
        ),
        encoding="utf-8",
    )

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        bench_results=res_json,
    )
    assert rep.ok is False
    assert rep.selection_mode == "empirical"
    assert rep.recommended is None
    assert rep.pareto_frontier == []
    assert all(v.bench_ok is False and v.rank == 0 for v in rep.variants)


def test_tune_parity_gate_custom_tolerance_and_invalid_tol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom `max_abs_diff_tol` admits small diffs; invalid tolerances raise `ValueError`."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    res_json = tmp_path / "small_diff.json"
    res_json.write_text(
        json.dumps(
            {
                "lower_unroll_4": {"latency_us": 10.0, "max_abs_diff": 1e-5},
                "lower_auto": {"latency_us": 20.0, "max_abs_diff": 0.0},
            }
        ),
        encoding="utf-8",
    )

    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["lower_unroll_4", "lower_auto"],
        bench_results=res_json,
        max_abs_diff_tol=1e-4,
    )
    assert rep.ok is True
    assert rep.recommended == "lower_unroll_4"
    assert all(v.bench_ok is True for v in rep.variants)

    for bad_tol in (-1e-6, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="max-abs-diff-tol"):
            tune_file(
                src,
                target_accelerator="sm_80",
                variants=["lower_auto"],
                max_abs_diff_tol=bad_tol,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("cuda_present", [False, True])
def test_tune_bench_flag_without_harness_fails_closed_never_advisory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda_present: bool
) -> None:
    """`bench=True` without `--bench-cmd`/`--bench-results` raises `ValueError` (never advisory)."""
    monkeypatch.setattr(tune_mod, "_probe_local_cuda_harness", lambda: cuda_present)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empirical --bench requires"):
        tune_file(src, target_accelerator="sm_80", bench=True)


def test_tune_real_e2e_emit_variants_and_bench_results(tmp_path: Path) -> None:
    """Lightweight real `mojo build` 2-variant integration: emit PTX + manifest + empirical rank."""
    src = tmp_path / "real_emp_kernel.mojo"
    src.write_text(
        "from std.memory import Pointer\n"
        "from max.gpu import block_dim, block_idx, grid_dim, thread_idx\n"
        "from max.gpu.host import DeviceContext\n\n"
        "def emp_scale_kernel(\n"
        "    out_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    in_ptr: Pointer[Float32, MutAnyOrigin],\n"
        "    cols_arg: Int64,\n"
        "):\n"
        "    var tid = Int(thread_idx.x)\n"
        "    var bid = Int(block_idx.x)\n"
        "    var bdim = Int(block_dim.x)\n"
        "    var gdim = Int(grid_dim.x)\n"
        "    # @gpu_launch_bounds(tid, bid, bdim, gdim)\n"
        "    # @requires(bdim == 32)\n"
        "    var cols = Int(cols_arg)\n"
        "    # @requires(cols >= 32 and cols <= 512 and cols % 32 == 0)\n"
        "    # @requires_aligned[16](out_ptr)\n"
        "    # @requires_aligned[16](in_ptr)\n"
        "    # @requires_disjoint(out_ptr, in_ptr)\n"
        "    var idx = bid * cols + tid\n"
        "    out_ptr.unsafe_store(idx, in_ptr.unsafe_load(idx) * Float32(2.0))\n\n"
        "def main() raises:\n"
        "    with DeviceContext() as ctx:\n"
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](64)\n"
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](64)\n"
        "        ctx.enqueue_function[emp_scale_kernel](\n"
        "            d_out.unsafe_ptr(),\n"
        "            d_in.unsafe_ptr(),\n"
        "            Int64(32),\n"
        "            grid_dim=2,\n"
        "            block_dim=32,\n"
        "        )\n"
        "        ctx.synchronize()\n",
        encoding="utf-8",
    )
    res_json = tmp_path / "real_bench.json"
    res_json.write_text(
        json.dumps(
            {
                "gpu_name": "Test-L4",
                "variants": {
                    "native_assume": {"latency_us": 25.0, "max_abs_diff": 0.0},
                    "lower_auto": {"latency_us": 12.5, "max_abs_diff": 0.0},
                },
            }
        ),
        encoding="utf-8",
    )
    stage_dir = tmp_path / "real_stage"
    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        desugar_comments=True,
        cache_dir=tmp_path / "cache",
        emit_variants_dir=stage_dir,
        bench_results=res_json,
    )
    assert rep.ok is True, rep.verification.format_text()
    assert rep.verify_passes == 1
    assert rep.selection_mode == "empirical"
    assert rep.bench_backend == "results_json"
    assert rep.recommended == "lower_auto"
    assert "mode=empirical" in rep.format_text()

    manifest = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["variants"]) == 2
    for v_entry in manifest["variants"]:
        assert v_entry["ptx_paths"]
        assert all(Path(p).is_file() for p in v_entry["ptx_paths"])
        assert v_entry["entry_symbols"], f"No entry symbols for {v_entry['name']}: {v_entry}"
        assert any("real_emp_kernel" in sym for sym in v_entry["entry_symbols"]), (
            f"Expected real_emp_kernel in {v_entry['entry_symbols']} for {v_entry['name']}"
        )


# --- Group F: Adversarial Challenger Regression Tests ---


@pytest.mark.parametrize("bad_latency", [math.nan, math.inf, -math.inf, 0.0, -0.0, -5.0, None])
def test_rank_tune_variants_empirical_disqualifies_nonfinite_and_nonpositive_latency(
    bad_latency: float | None,
) -> None:
    """Direct `rank_tune_variants(..., empirical=True)` disqualifies NaN/±Inf/<=0/None latency."""
    bad = TuneVariantMetrics(
        "bad_first",
        "lower",
        "auto",
        ptx_insns=1,
        latency_us=bad_latency,
        bench_ok=True,
    )
    good = TuneVariantMetrics(
        "good_second",
        "lower",
        "auto",
        ptx_insns=100,
        latency_us=20.0,
        bench_ok=True,
    )
    ranked, frontier, rec = rank_tune_variants([bad, good], empirical=True)
    assert rec == "good_second"
    assert frontier == ["good_second"]
    by_name = {v.name: v for v in ranked}
    assert by_name["good_second"].rank == 1
    assert by_name["good_second"].pareto_optimal is True
    assert by_name["bad_first"].rank == 0
    assert by_name["bad_first"].pareto_optimal is False

    # All-invalid case must return no recommendation and empty frontier.
    all_bad_ranked, all_bad_frontier, all_bad_rec = rank_tune_variants([bad], empirical=True)
    assert all_bad_rec is None
    assert all_bad_frontier == []
    assert len(all_bad_ranked) == 1
    assert all_bad_ranked[0].rank == 0
    assert all_bad_ranked[0].pareto_optimal is False


def test_tune_report_to_dict_sanitizes_nonfinite_bench_metadata_rfc8259() -> None:
    """`TuneReport.to_dict()` recursively replaces non-finite floats in `bench_metadata`."""
    raw = (
        '{"gpu_name": "T4", "flag": true, "count": 4, "finite": 1.5, '
        '"temp_c": NaN, "nested": {"x": Infinity, "y": [-Infinity, 2.5, null]}, '
        '"variants": {"native_assume": {"latency_us": 10.0}}}'
    )
    _, meta = tune_mod._parse_bench_results_payload(raw)
    assert meta is not None
    meta["tuple_vals"] = (math.nan, 3.0, math.inf)

    report = TuneReport(
        ok=True,
        source_file="dummy.mojo",
        target_accelerator="sm_80",
        ptxas_available=False,
        verify_passes=1,
        verification=VerificationReport(source_file="dummy.mojo"),
        recommended="native_assume",
        pareto_frontier=["native_assume"],
        variants=[
            TuneVariantMetrics(
                "native_assume", "native_assume", None, latency_us=10.0, bench_ok=True
            )
        ],
        selection_mode="empirical",
        bench_backend="results_json",
        bench_metadata=meta,
    )
    payload = report.to_dict()
    serialized = json.dumps(payload, allow_nan=False)
    decoded = json.loads(serialized)
    bm = decoded["bench_metadata"]
    assert bm["gpu_name"] == "T4"
    assert bm["flag"] is True
    assert bm["count"] == 4
    assert bm["finite"] == 1.5
    assert bm["temp_c"] is None
    assert bm["nested"] == {"x": None, "y": [None, 2.5, None]}
    assert bm["tuple_vals"] == [None, 3.0, None]


@pytest.mark.parametrize("bad_occ", [math.nan, math.inf, -math.inf])
def test_tune_variant_metrics_to_dict_sanitizes_nonfinite_occupancy_pct(bad_occ: float) -> None:
    """`TuneVariantMetrics.to_dict()` emits `None` for non-finite `occupancy_pct` (RFC 8259)."""
    v = TuneVariantMetrics("native_assume", "native_assume", None, occupancy_pct=bad_occ)
    d = v.to_dict()
    assert d["occupancy_pct"] is None
    json.dumps(d, allow_nan=False)


def test_tune_huge_json_int_overflow_handled_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Huge RFC 8259 integers (`10**400`) never raise uncaught `OverflowError`."""
    _patch_fast_tune_pipeline(monkeypatch)
    src = tmp_path / "k.mojo"
    src.write_text("def main(): pass\n", encoding="utf-8")

    # 1. Huge integer `max_abs_diff_tol` raises ValueError (not OverflowError).
    with pytest.raises(ValueError, match="max-abs-diff-tol"):
        tune_file(
            src,
            target_accelerator="sm_80",
            variants=["native_assume"],
            max_abs_diff_tol=10**400,  # type: ignore[arg-type]
        )

    # 2. Huge integer `latency_us` raises ValueError (not OverflowError).
    huge_lat_json = tmp_path / "huge_lat.json"
    huge_lat_json.write_text(
        f'{{"native_assume": {{"latency_us": {10**400}}}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="latency_us"):
        tune_file(
            src,
            target_accelerator="sm_80",
            variants=["native_assume"],
            bench_results=huge_lat_json,
        )

    # 3. Huge integer `max_abs_diff` disqualifies variant cleanly and serializes RFC 8259 JSON.
    huge_diff_json = tmp_path / "huge_diff.json"
    huge_diff_json.write_text(
        f'{{"native_assume": {{"latency_us": 20.0, "max_abs_diff": 0.0}}, '
        f'"lower_auto": {{"latency_us": 10.0, "max_abs_diff": {10**400}}}}}',
        encoding="utf-8",
    )
    rep = tune_file(
        src,
        target_accelerator="sm_80",
        variants=["native_assume", "lower_auto"],
        bench_results=huge_diff_json,
    )
    assert rep.ok is True
    assert rep.recommended == "native_assume"
    by_name = {v.name: v for v in rep.variants}
    assert by_name["lower_auto"].bench_ok is False
    assert by_name["lower_auto"].rank == 0
    assert by_name["lower_auto"].pareto_optimal is False
    serialized = json.dumps(rep.to_dict(), allow_nan=False)
    decoded = json.loads(serialized)
    dec_by_name = {v["name"]: v for v in decoded["variants"]}
    assert dec_by_name["lower_auto"]["max_abs_diff"] is None


def test_extract_ptx_entry_symbols_trailing_dollar_dot_and_block_comments() -> None:
    """PTX symbol extractor preserves trailing `$`/`.` and ignores `/* ... */` block comments."""
    ptx = (
        "/*\n"
        ".visible .entry fake_in_block_comment(\n"
        ")\n"
        "*/\n"
        "// .visible .entry fake_in_line_comment(\n"
        ".visible .entry trailing_dollar$(\n"
        ")\n"
        ".weak .entry trailing_dot.(\n"
        ")\n"
        "/* inline comment */ .entry after_inline_comment$1(\n"
        ")\n"
        "{\n"
        "    ret;\n"
        "}\n"
    )
    assert extract_ptx_entry_symbols([ptx]) == [
        "trailing_dollar$",
        "trailing_dot.",
        "after_inline_comment$1",
    ]


def test_extract_ptx_entry_symbols_comment_edge_cases() -> None:
    """PTX comment stripping handles `// /*`, multi-line after code, and token-adjacent comments."""
    # 1. `// /*` line comment followed by `.visible .entry real_k(` and a later `/* ... */`.
    ptx_line_with_slash_star = (
        "// /* this is a line comment containing slash-star\n"
        ".visible .entry real_k(\n"
        ")\n"
        "/* later real block comment */\n"
    )
    assert extract_ptx_entry_symbols([ptx_line_with_slash_star]) == ["real_k"]

    # 1b. `// /*` followed by `.visible .entry real_k2(` and a later `// */`.
    ptx_line_with_slash_star_2 = (
        "// /* line comment\n.visible .entry real_k2(\n)\n// */ closing line comment\n"
    )
    assert extract_ptx_entry_symbols([ptx_line_with_slash_star_2]) == ["real_k2"]

    # 2. Multi-line block comment after code preserving newline before `.visible .entry k3(`.
    ptx_multiline_after_code = "ret; /* comment\n */ .visible .entry k3(\n)\n"
    assert extract_ptx_entry_symbols([ptx_multiline_after_code]) == ["k3"]

    # 3. Token-adjacent inline block comment preserving token separation.
    ptx_token_adjacent = ".visible/*comment*/.entry k2(\n)\n"
    assert extract_ptx_entry_symbols([ptx_token_adjacent]) == ["k2"]

    # 4. Block comment containing `//` does not hide following `.entry`.
    ptx_block_with_slashes = "/* // */\n.visible .entry after_slash_in_block(\n)\n"
    assert extract_ptx_entry_symbols([ptx_block_with_slashes]) == ["after_slash_in_block"]
