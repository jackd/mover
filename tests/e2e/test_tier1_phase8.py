"""Tier 1 Opaque-Box E2E Tests for Phase 8 (`8.1`..`8.3`, 18 tests).

STRICT OPAQUE-BOX INVARIANT:
Zero imports from `mover` or `src/mover/*`. Every test interacts exclusively via
subprocess CLI invocations, exit codes, `--json` payloads, and emitted files.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from e2e.conftest import (
    EXPECTED_AUDIT_TOP_KEYS,
    PHASE6_7_FIXTURES_DIR,
    PHASE8_FIXTURES_DIR,
    CachedMoverFn,
    RunMoverFn,
    assert_audit_ptx_json_schema,
    assert_multiversion_host_json_schema,
    assert_tune_empirical_json_schema,
    assert_tune_json_schema,
)


def _extract_def_block(source: str, fn_name: str) -> str:
    """Return the source block of `def <fn_name>(...):` up to the next top-level `def `."""
    match = re.search(rf"^def\s+{re.escape(fn_name)}\b", source, flags=re.MULTILINE)
    assert match is not None, f"Could not find `def {fn_name}` in synthesized source:\n{source}"
    start = match.start()
    next_def = re.search(r"^def\s+\w+", source[match.end() :], flags=re.MULTILINE)
    end = match.end() + next_def.start() if next_def is not None else len(source)
    return source[start:end]


# ===========================================================================
# Feature 8.1: Host-Side Kernel Multi-Versioning (`mover multiversion --dispatch=host`) (6)
# ===========================================================================


def test_t1_p8_1_01_host_dispatch_dry_run_json_schema(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.1-01: `mover multiversion --dispatch host --dry-run --json` emits
    `<K>_aligned` + `<K>_fallback`, reports `dispatch == "host"`, and rewrites
    the host `enqueue_function` guard.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    res = cached_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "--dry-run",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert_multiversion_host_json_schema(data, expected_kernel="dynamic_scale_kernel")
    assert data.get("dry_run") is True, data
    synth = data.get("source")
    assert isinstance(synth, str) and synth.strip(), data
    assert "def dynamic_scale_kernel_aligned" in synth, synth
    assert "def dynamic_scale_kernel_fallback" in synth, synth
    assert "enqueue_function[dynamic_scale_kernel_aligned]" in synth, synth
    assert "enqueue_function[dynamic_scale_kernel_fallback]" in synth, synth


def test_t1_p8_1_02_host_dispatch_output_file_pure_mojo_and_clean_fallback(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-P8.1-02: `-o <out.mojo>` writes a valid Mojo file whose `<K>_aligned`
    uses pure-Mojo contracts (`requires_aligned` / `requires`) and whose
    `<K>_fallback` has zero contract directives.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    out_mojo = tmp_path / "host_mv_scale.mojo"
    res = run_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "-o",
        out_mojo,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert_multiversion_host_json_schema(res.json(), expected_kernel="dynamic_scale_kernel")
    assert out_mojo.is_file() and out_mojo.stat().st_size > 0, out_mojo

    text = out_mojo.read_text(encoding="utf-8")
    aligned_blk = _extract_def_block(text, "dynamic_scale_kernel_aligned")
    fallback_blk = _extract_def_block(text, "dynamic_scale_kernel_fallback")

    assert "requires_aligned" in aligned_blk or "requires(" in aligned_blk, aligned_blk
    assert "# @" not in fallback_blk, f"Fallback must have zero comment directives:\n{fallback_blk}"
    assert "requires_aligned" not in fallback_blk, fallback_blk
    assert "requires(" not in fallback_blk, fallback_blk


def test_t1_p8_1_03_host_dispatch_output_verifies_zero_axiom_deny_warnings(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-P8.1-03: Emitted `-o <out.mojo>` passes strict `mover verify --forbid-axioms
    --deny-warnings --target-accelerator sm_80 --json` with 0 axioms, 0 entrypoint
    preconditions, and 0 warnings.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    out_mojo = tmp_path / "host_mv_verified.mojo"
    m_res = run_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "-o",
        out_mojo,
        "--json",
    )
    assert m_res.returncode == 0, f"{m_res.stdout}\n{m_res.stderr}"

    v_res = run_mover(
        "verify",
        out_mojo,
        "--target-accelerator",
        "sm_80",
        "--forbid-axioms",
        "--deny-warnings",
        "--json",
    )
    assert v_res.returncode == 0, f"{v_res.stdout}\n{v_res.stderr}"
    v_data = v_res.json()
    assert v_data.get("ok") is True, v_data
    assert v_data.get("axioms") == [], v_data
    assert v_data.get("entrypoint_preconditions") == [], v_data
    assert v_data.get("warnings") == [], v_data


def test_t1_p8_1_04_host_guard_hoisting_multiline_tuple_block_dim(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.1-04: Host guard hoisting handles multi-line / tuple `block_dim=(256, 1)`
    launch sites with `if ...: ctx.enqueue_function[<K>_aligned](...) else:
    ctx.enqueue_function[<K>_fallback](...)` structure.
    """
    src = PHASE8_FIXTURES_DIR / "p8_gpu_host_dispatch.mojo"
    res = cached_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "--dry-run",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert_multiversion_host_json_schema(data, expected_kernel="p8_vec_scale_kernel")

    synth = str(data.get("source", ""))
    main_blk = _extract_def_block(synth, "main")
    if "__mv_dispatch_p8_vec_scale_kernel" in main_blk:
        dispatch_blk = _extract_def_block(synth, "__mv_dispatch_p8_vec_scale_kernel")
    else:
        dispatch_blk = main_blk
    assert "if " in dispatch_blk and "else:" in dispatch_blk, dispatch_blk
    assert "enqueue_function[p8_vec_scale_kernel_aligned]" in dispatch_blk, dispatch_blk
    assert "enqueue_function[p8_vec_scale_kernel_fallback]" in dispatch_blk, dispatch_blk
    assert "block_dim" in dispatch_blk, dispatch_blk


def test_t1_p8_1_05_default_and_explicit_device_dispatch_backward_compatible(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.1-05: Default `--dispatch` (omitted) and explicit `--dispatch device`
    remain 100% backward-compatible with `dispatch == "device"`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    res_default = cached_mover(
        "multiversion",
        src,
        "--target-accelerator",
        "sm_80",
        "--dry-run",
        "--json",
    )
    assert res_default.returncode == 0, f"{res_default.stdout}\n{res_default.stderr}"
    d_default = res_default.json()
    assert d_default.get("ok") is True, d_default
    assert d_default.get("dispatch") == "device", d_default

    res_explicit = cached_mover(
        "multiversion",
        src,
        "--dispatch",
        "device",
        "--target-accelerator",
        "sm_80",
        "--dry-run",
        "--json",
    )
    assert res_explicit.returncode == 0, f"{res_explicit.stdout}\n{res_explicit.stderr}"
    d_explicit = res_explicit.json()
    assert d_explicit.get("ok") is True, d_explicit
    assert d_explicit.get("dispatch") == "device", d_explicit
    assert d_explicit.get("source") == d_default.get("source")


def test_t1_p8_1_06_host_dispatch_human_readable_text_output(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.1-06: Human-readable text output (without `--json`) reports host
    dispatch mode and `<K>_aligned` / `<K>_fallback` cleanly with exit `0`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f36_dynamic_unannotated.mojo"
    res = cached_mover(
        "multiversion",
        src,
        "--dispatch",
        "host",
        "--target-accelerator",
        "sm_80",
        "--dry-run",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    out = res.stdout
    assert "host" in out.lower(), out
    assert "dynamic_scale_kernel_aligned" in out, out
    assert "dynamic_scale_kernel_fallback" in out, out


# ===========================================================================
# Feature 8.2: Live Empirical Micro-Benchmarking (`mover tune --bench*`) (6)
# ===========================================================================


def test_t1_p8_2_01_tune_bench_results_flat_empirical_ranking(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-P8.2-01: `--bench-results <valid_flat.json>` elevates `selection_mode`
    to `"empirical"`, keeps `verify_passes == 1`, ranks by `latency_us`, and
    computes `speedup_vs_native`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    bench_json = PHASE8_FIXTURES_DIR / "bench_results_valid.json"
    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench-results",
        bench_json,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    variants = assert_tune_empirical_json_schema(data)
    assert data.get("recommended") == "lower_auto", data

    by_name = {str(v["name"]): v for v in variants}
    assert by_name["lower_auto"]["bench_ok"] is True, by_name
    assert by_name["native_assume"]["bench_ok"] is True, by_name
    assert by_name["lower_auto"]["latency_us"] == 20.0, by_name
    assert by_name["native_assume"]["latency_us"] == 40.0, by_name
    speedup = by_name["lower_auto"]["speedup_vs_native"]
    assert isinstance(speedup, int | float) and abs(float(speedup) - 2.0) < 1e-3, by_name


def test_t1_p8_2_02_tune_bench_results_wrapped_ptxas_hydration_and_metadata(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-P8.2-02: Wrapped `--bench-results` JSON (`{"variants": ..., "gpu_name": ...}`)
    hydrates `bench_metadata`, `regs`, `spill_bytes`, `stack_bytes`, and non-null
    `occupancy_pct`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    wrapped_json = PHASE8_FIXTURES_DIR / "bench_results_wrapped.json"
    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench-results",
        wrapped_json,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    variants = assert_tune_empirical_json_schema(data)

    meta = data.get("bench_metadata")
    assert isinstance(meta, dict) and meta.get("gpu_name") == "Mock-GPU-A100", data

    by_name = {str(v["name"]): v for v in variants}
    lower = by_name["lower_auto"]
    assert lower.get("regs") == 28, lower
    assert lower.get("spill_bytes") == 0, lower
    assert lower.get("stack_bytes") == 0, lower
    occ = lower.get("occupancy_pct")
    assert isinstance(occ, int | float) and occ > 0.0, lower


def test_t1_p8_2_03_tune_emit_variants_dir_manifest_and_ptx_files(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-P8.2-03: `--emit-variants-dir <dir>` exports `manifest.json` matching
    Contract 8.2 schema and writes existing, non-empty `.ptx` files on disk.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    out_dir = tmp_path / "variants_out"
    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--emit-variants-dir",
        out_dir,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert_tune_json_schema(res.json())

    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file(), f"Missing manifest.json in {out_dir}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert isinstance(manifest.get("source_file"), str) and manifest["source_file"], manifest
    assert manifest.get("target_accelerator") == "sm_80", manifest
    m_variants = manifest.get("variants")
    assert isinstance(m_variants, list) and len(m_variants) == 2, manifest
    for var in m_variants:
        for key in ("name", "strategy", "loop_unroll", "ptx_paths", "cubin_paths", "entry_symbols"):
            assert key in var, f"Manifest variant missing {key!r}: {var}"
        assert isinstance(var["ptx_paths"], list) and len(var["ptx_paths"]) >= 1, var
        for ptx_str in var["ptx_paths"]:
            ptx_p = Path(str(ptx_str))
            assert ptx_p.is_file() and ptx_p.stat().st_size > 0, ptx_p


def test_t1_p8_2_04_tune_bench_cmd_env_manifest_empirical_ranking(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-P8.2-04: `--bench-cmd "<python> mock_bench_ok.py"` executes via
    `MOVER_TUNE_MANIFEST`, validates manifest inside mock script, ranks
    `lower_unroll_2` fastest, and computes `speedup_vs_native == 2.0`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    mock_script = PHASE8_FIXTURES_DIR / "mock_bench_ok.py"
    cmd = f"{sys.executable} {mock_script}"
    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_unroll_2",
        "--bench-cmd",
        cmd,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    variants = assert_tune_empirical_json_schema(data)
    assert data.get("recommended") == "lower_unroll_2", data
    by_name = {str(v["name"]): v for v in variants}
    speedup = by_name["lower_unroll_2"]["speedup_vs_native"]
    assert isinstance(speedup, int | float) and abs(float(speedup) - 2.0) < 1e-3, by_name


def test_t1_p8_2_05_tune_bench_cmd_placeholder_substitution(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-P8.2-05: `--bench-cmd "<python> mock_bench_ok.py {manifest}"` works
    with `{manifest}` placeholder substitution.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    mock_script = PHASE8_FIXTURES_DIR / "mock_bench_ok.py"
    cmd = f"{sys.executable} {mock_script} {{manifest}}"
    res = run_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--bench-cmd",
        cmd,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert_tune_empirical_json_schema(data)
    assert data.get("recommended") == "lower_auto", data


def test_t1_p8_2_06_tune_default_advisory_mode_preserved(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.2-06: Default `mover tune` without `--bench`/`--bench-cmd`/`--bench-results`
    preserves `selection_mode == "advisory"` and `verify_passes == 1`.
    """
    src = PHASE6_7_FIXTURES_DIR / "t1_f37_gpu_tune_kernel.mojo"
    res = cached_mover(
        "tune",
        src,
        "--target-accelerator",
        "sm_80",
        "--comments",
        "--variants",
        "native_assume,lower_auto",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert_tune_json_schema(data)
    assert data.get("selection_mode") == "advisory", data
    assert data.get("verify_passes") == 1, data


# ===========================================================================
# Feature 8.3: `mover audit` PTX Scanner & `--include-imports` (6)
# ===========================================================================


def test_t1_p8_3_01_audit_default_json_exact_15_keys_backward_compatible(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.3-01: Default `mover audit <file> --json` (NO `--ptx`) returns the
    EXACT 15 `EXPECTED_AUDIT_TOP_KEYS` (`ptx_summary` and `ptx_opportunities` absent).
    """
    src = PHASE8_FIXTURES_DIR / "p8_cpu_only.mojo"
    res = cached_mover("audit", src, "--json")
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert set(data.keys()) == EXPECTED_AUDIT_TOP_KEYS, (
        f"Default audit --json keys drifted: extra={set(data.keys()) - EXPECTED_AUDIT_TOP_KEYS}, "
        f"missing={EXPECTED_AUDIT_TOP_KEYS - set(data.keys())}"
    )
    assert "ptx_summary" not in data
    assert "ptx_opportunities" not in data


def test_t1_p8_3_02_audit_ptx_sm80_json_schema_and_sorted_opportunities(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.3-02: `mover audit <gpu_file> --ptx --target-accelerator sm_80 --json`
    returns `EXPECTED_AUDIT_TOP_KEYS | {"ptx_summary", "ptx_opportunities"}` with
    non-empty opportunities, `total_ptx_insns > 0`, and descending `opportunity_score`.
    """
    src = PHASE8_FIXTURES_DIR / "p8_gpu_host_dispatch.mojo"
    res = cached_mover(
        "audit",
        src,
        "--ptx",
        "--target-accelerator",
        "sm_80",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert set(data.keys()) == EXPECTED_AUDIT_TOP_KEYS | {"ptx_summary", "ptx_opportunities"}, (
        sorted(data.keys())
    )
    _, opps = assert_audit_ptx_json_schema(data)
    assert len(opps) >= 1, f"Expected >= 1 PTX opportunity on GPU fixture: {data}"
    scores = [float(o["opportunity_score"]) for o in opps]
    assert scores == sorted(scores, reverse=True), f"Opportunities not sorted descending: {scores}"
    raw_metrics = opps[0].get("ptx_metrics") or opps[0].get("metrics")
    first_metrics: dict[str, object] = raw_metrics if isinstance(raw_metrics, dict) else opps[0]
    total_insns = first_metrics.get("total_ptx_insns")
    assert isinstance(total_insns, int) and total_insns > 0, opps[0]


def test_t1_p8_3_03_audit_include_imports_discovers_imported_module(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.3-03: `mover audit <importer> --include-imports -I <dir> --json`
    discovers functions from the imported module `p8_audit_imported_helper.mojo`.
    """
    importer = PHASE8_FIXTURES_DIR / "p8_audit_importer.mojo"
    res_no_imp = cached_mover("audit", importer, "-I", PHASE8_FIXTURES_DIR, "--json")
    assert res_no_imp.returncode == 0, f"{res_no_imp.stdout}\n{res_no_imp.stderr}"
    d_no_imp = res_no_imp.json()

    res_imp = cached_mover(
        "audit",
        importer,
        "--include-imports",
        "-I",
        PHASE8_FIXTURES_DIR,
        "--json",
    )
    assert res_imp.returncode == 0, f"{res_imp.stdout}\n{res_imp.stderr}"
    d_imp = res_imp.json()

    assert d_imp["functions_checked"] > d_no_imp["functions_checked"], (d_no_imp, d_imp)
    serialized = json.dumps(d_imp)
    assert "p8_helper_div_scale" in serialized, (
        f"Expected imported symbol 'p8_helper_div_scale' in audit --include-imports output:\n"
        f"{serialized[:1200]}"
    )


def test_t1_p8_3_04_audit_filter_module_narrows_results(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.3-04: `mover audit <importer> --include-imports --filter-module <pat> -I <dir> --json`
    filters functions/opportunities to matching module/symbol names.
    """
    importer = PHASE8_FIXTURES_DIR / "p8_audit_importer.mojo"
    res = cached_mover(
        "audit",
        importer,
        "--include-imports",
        "--filter-module",
        "p8_helper_div_scale",
        "-I",
        PHASE8_FIXTURES_DIR,
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert data["functions_checked"] >= 1, data
    serialized = json.dumps(data)
    assert "p8_helper_div_scale" in serialized, data
    assert "p8_local_entry" not in serialized, (
        f"Unmatched function 'p8_local_entry' should be filtered out:\n{serialized[:1200]}"
    )


def test_t1_p8_3_05_audit_format_markdown_stdout(
    cached_mover: CachedMoverFn,
) -> None:
    """T1-P8.3-05: `mover audit <gpu_file> --ptx --target-accelerator sm_80 --format markdown`
    prints a valid Markdown opportunity matrix (`#` headings and `|` table rows) to stdout.
    """
    src = PHASE8_FIXTURES_DIR / "p8_gpu_host_dispatch.mojo"
    res = cached_mover(
        "audit",
        src,
        "--ptx",
        "--target-accelerator",
        "sm_80",
        "--format",
        "markdown",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    out = res.stdout
    assert "#" in out, f"Expected Markdown heading in stdout:\n{out}"
    assert "|" in out, f"Expected Markdown table rows in stdout:\n{out}"


def test_t1_p8_3_06_audit_output_md_writes_file_while_json_stdout_clean(
    run_mover: RunMoverFn,
    tmp_path: Path,
) -> None:
    """T1-P8.3-06: `mover audit <gpu_file> --ptx --target-accelerator sm_80
    --output-md <tmp>/report.md --json` writes Markdown report to disk while
    stdout remains valid JSON.
    """
    src = PHASE8_FIXTURES_DIR / "p8_gpu_host_dispatch.mojo"
    md_path = tmp_path / "report.md"
    res = run_mover(
        "audit",
        src,
        "--ptx",
        "--target-accelerator",
        "sm_80",
        "--output-md",
        md_path,
        "--cache-dir",
        tmp_path / "cache",
        "--json",
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    data = res.json()
    assert_audit_ptx_json_schema(data)
    assert md_path.is_file() and md_path.stat().st_size > 0, md_path
    md_text = md_path.read_text(encoding="utf-8")
    assert "#" in md_text and "|" in md_text, md_text
