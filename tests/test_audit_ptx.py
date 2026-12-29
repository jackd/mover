"""Unit and integration tests for Phase 8.3: PTX Opportunity Scanner & `mover audit`."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mover.audit import (
    MAX_SIDECAR_IR_BYTES,
    AuditFileResult,
    AuditReport,
    audit_directory,
    audit_file,
)
from mover.ptx_scanner import (
    PTXKernelOpportunity,
    PTXMetrics,
    build_opportunity_rationale,
    compute_opportunity_score,
    count_ptx_instructions,
    extract_ptx_entry_name,
    parse_ptxas_verbose,
    parse_ptxas_verbose_by_entry,
    scan_ptx_texts,
    split_ptx_entries,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_AUDIT_TOP_KEYS = {
    "root",
    "ok",
    "files_scanned",
    "files_passed",
    "files_failed",
    "files_errored",
    "functions_checked",
    "obligations",
    "axioms_total",
    "entrypoint_preconditions_total",
    "warnings_total",
    "cache",
    "files",
    "axioms_by_file",
    "top_suggestions",
}


# ---------------------------------------------------------------------------
# Unit tests: mover.ptx_scanner
# ---------------------------------------------------------------------------


def test_count_ptx_instructions_accuracy_and_local_mem() -> None:
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64

    /* block comment must be ignored:
       div.s64 %rd1, %rd2, %rd3;
       ld.global.b8 %r1, [%rd1];
       ld.local.b32 %r2, [%rd1];
    */
    .visible .entry sample_kernel(
        .param .u64 ptr
    )
    {
        // line comment ignored: rem.s64 %rd1, %rd2, %rd3; st.local.b64 [%rd1], %rd2;
        .reg .b32 %r<8>;
        .reg .b64 %rd<8>;
        .reg .pred %p<4>;
    $L__BB0_1:
        ld.param.b8 %r1, [ptr];
        ld.param.u8 %r2, [ptr+1];
        st.param.b8 [ptr+2], %r1;
        ld.global.v4.b8 {%r1, %r2, %r3, %r4}, [%rd1];
        ld.v4.b8 {%r1, %r2, %r3, %r4}, [%rd2];
        st.global.v2.b8 [%rd1], {%r1, %r2};
        st.v2.b8 [%rd2], {%r1, %r2};
        ld.global.b8 %r1, [%rd1];
        st.global.u8 [%rd1], %r1;
        div.s64 %rd3, %rd1, %rd2;
        @%p1 rem.s64 %rd4, %rd1, %rd2;
        div.u32 %r3, %r1, %r2;
        selp.b64 %rd5, %rd1, %rd2, %p1;
        selp.f32 %r4, %r1, %r2, %p1;
        setp.lt.s32 %p2, %r1, %r2;
        setp.equ.f32 %p2, %r1, %r2;
        setp.nan.f32 %p2, %r1, %r2;
        setp.nan.ftz.f32 %p2, %r1, %r2;
        setp.num.bf16 %p2, %r1, %r2;
        testp.finite.f32 %p2, %r1;
        max.NaN.f32 %r3, %r1, %r2;
        ld.shared.f32 %r5, [%r1];
        st.shared.f32 [%r1], %r5;
        bar.sync 0;
        ld.local.b32 %r6, [%rd1];
        @!%p1 st.local.v2.b32 [%rd1+8], {%r6, %r7};
        @%p2 bra $L__BB0_1;
        ret;
    }
    """
    m = count_ptx_instructions(ptx)
    assert m.div_s64 == 1
    assert m.rem_s64 == 1
    assert m.div_u32 == 1
    assert m.div_rem_total == 3
    assert m.b8_loads == 1
    assert m.b8_stores == 1
    assert m.v4_loads == 2
    assert m.v4_stores == 0
    assert m.nan_guards == 6
    assert m.smem_ops == 2
    assert m.barriers == 1
    assert m.local_mem_insns == 2
    assert m.branches == 1
    assert m.total_ptx_insns == 28


def test_extract_and_split_ptx_entries() -> None:
    single = """
    // .entry fake_commented_name(
    /* .entry block_commented_name( */
    .visible .entry real_kernel(.param .u64 p) {
        ret;
    }
    """
    assert extract_ptx_entry_name(single, "fallback") == "real_kernel"
    assert extract_ptx_entry_name("ret;\n", "fallback") == "fallback"

    multi = """
    .version 8.0
    .visible .entry kernel_alpha(.param .u64 p)
    {
        div.s64 %rd1, %rd2, %rd3;
        ret;
    }
    .visible .entry kernel_beta(.param .u64 p)
    {
        ld.global.b8 %r1, [%rd1];
        ld.global.b8 %r2, [%rd2];
        ret;
    }
    """
    entries = split_ptx_entries(multi, fallback_name="unused")
    assert [name for name, _ in entries] == ["kernel_alpha", "kernel_beta"]
    assert count_ptx_instructions(entries[0][1]).div_s64 == 1
    assert count_ptx_instructions(entries[0][1]).b8_loads == 0
    assert count_ptx_instructions(entries[1][1]).b8_loads == 2
    assert count_ptx_instructions(entries[1][1]).div_s64 == 0


def test_compute_opportunity_score_tags_and_rationale() -> None:
    m = PTXMetrics(
        div_s64=2,
        rem_s64=1,
        div_rem_total=3,
        b8_loads=4,
        b8_stores=2,
        nan_guards=4,
        smem_ops=10,
        barriers=2,
        local_mem_insns=3,
        regs=96,
        spill_bytes=32,
        total_ptx_insns=50,
    )
    score, tags = compute_opportunity_score(
        m,
        suggestions=[{"impact": "high"}, {"impact": "medium"}],
    )
    # 2*12 + 1*12 + 6*5 + 4*2 + 10*0.1 + 2*1.5 + 3*3.0 + 32*0.5 + 15 + 8 = 126.0
    assert score == 126.0
    assert "div_rem_s64" in tags
    assert "b8_mem_widening" in tags
    assert "nan_guard_fast_math" in tags
    assert "smem_bank_or_race" in tags
    assert "ptx_spills" in tags
    assert "mover_suggest_high" in tags

    rationale = build_opportunity_rationale(m, suggest_count=2)
    assert "div.s64" in rationale
    assert "b8" in rationale
    assert "32B register spills (96 regs)" in rationale
    assert "2 direct `mover suggest`" in rationale


def test_parse_ptxas_verbose_and_scan_ptx_texts_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_stderr = (
        "ptxas info    : Compiling entry function 'k_heavy' for 'sm_80'\n"
        "ptxas info    : Function properties for k_heavy\n"
        "    16 bytes stack frame, 24 bytes spill stores, 32 bytes spill loads\n"
        "ptxas info    : Used 72 registers, 360 bytes cmem[0]\n"
        "ptxas info    : Compiling entry function 'k_light' for 'sm_80'\n"
        "ptxas info    : Used 24 registers, 352 bytes cmem[0]\n"
    )
    regs, spill, stack = parse_ptxas_verbose(sample_stderr)
    assert regs == 72
    assert spill == 56
    assert stack == 16

    per_entry = parse_ptxas_verbose_by_entry(sample_stderr)
    assert per_entry["k_heavy"] == (72, 56, 16)
    assert per_entry["k_light"] == (24, 0, 0)

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr=sample_stderr)

    monkeypatch.setattr("mover.ptx_scanner.subprocess.run", _fake_run)

    ptx_multi = """
    .visible .entry k_light(.param .u64 p) {
        ret;
    }
    .visible .entry k_heavy(.param .u64 p) {
        div.s64 %rd1, %rd2, %rd3;
        ld.local.b32 %r1, [%rd1];
        ret;
    }
    """
    opps = scan_ptx_texts(
        [("sample_gpu.ptx", ptx_multi)],
        source_file="sample.mojo",
        target_accelerator="sm_80",
        run_ptxas=True,
        ptxas_bin="/fake/ptxas",
    )
    assert len(opps) == 2
    assert opps[0].rank == 1
    assert opps[0].kernel_name == "k_heavy"
    assert opps[0].metrics.regs == 72
    assert opps[0].metrics.spill_bytes == 56
    assert opps[0].metrics.stack_bytes == 16
    assert "ptx_spills" in opps[0].opportunity_tags
    assert opps[1].rank == 2
    assert opps[1].kernel_name == "k_light"
    assert opps[1].metrics.regs == 24
    assert opps[1].metrics.spill_bytes == 0

    # Graceful fallback when ptxas is unavailable
    monkeypatch.setattr("mover.ptx_scanner.shutil.which", lambda _name: None)
    opps_no_ptxas = scan_ptx_texts(
        [("sample_gpu.ptx", ptx_multi)],
        source_file="sample.mojo",
        target_accelerator="sm_80",
        run_ptxas=True,
    )
    assert opps_no_ptxas[0].metrics.regs is None
    assert opps_no_ptxas[0].metrics.spill_bytes == 0


# ---------------------------------------------------------------------------
# Unit tests: mover.audit Phase 8.3 features
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_arch", [None, "", "   ", "native", "gfx942", "--inject"])
def test_ptx_scan_rejects_invalid_target_accelerator(tmp_path: Path, bad_arch: str | None) -> None:
    src = tmp_path / "ok.mojo"
    src.write_text("@export\ndef f(x: Int) -> Int:\n    return x\n", encoding="utf-8")

    with pytest.raises(ValueError):
        audit_file(src, ptx_scan=True, target_accelerator=bad_arch)

    with pytest.raises(ValueError):
        audit_directory(tmp_path, ptx_scan=True, target_accelerator=bad_arch)


def test_audit_report_global_ptx_ranking_non_mutating_and_markdown() -> None:
    opp_a = PTXKernelOpportunity(
        kernel_name="kern_a",
        source_file="a.mojo",
        ptx_filename="a_kern.ptx",
        ptx_bytes=120,
        metrics=PTXMetrics(b8_loads=10, total_ptx_insns=20),
        opportunity_score=50.0,
        opportunity_tags=["b8_mem_widening"],
        rank=1,
    )
    opp_b = PTXKernelOpportunity(
        kernel_name="kern_b",
        source_file="b.mojo",
        ptx_filename="b_kern.ptx",
        ptx_bytes=200,
        metrics=PTXMetrics(
            div_s64=10,
            div_rem_total=10,
            total_ptx_insns=30,
            regs=64,
            spill_bytes=16,
        ),
        opportunity_score=128.0,
        opportunity_tags=["div_rem_s64", "ptx_spills"],
        rank=1,
    )
    report = AuditReport(
        root="/tmp/demo",
        files=[
            AuditFileResult(
                path="a.mojo",
                status="passed",
                comments_desugared=False,
                ptx_opportunities=[opp_a],
                ptx_kernels_scanned=1,
            ),
            AuditFileResult(
                path="b.mojo",
                status="passed",
                comments_desugared=False,
                ptx_opportunities=[opp_b],
                ptx_kernels_scanned=1,
            ),
        ],
        ptx_scan=True,
        target_accelerator="sm_80",
        include_imports=True,
        filter_modules=["kern_*"],
        ptxas_available=True,
    )
    ranked = report.ptx_opportunities
    assert [(o.rank, o.kernel_name, o.source_file) for o in ranked] == [
        (1, "kern_b", "b.mojo"),
        (2, "kern_a", "a.mojo"),
    ]
    # Original per-file dataclass instances were not mutated
    assert opp_a.rank == 1
    assert opp_b.rank == 1

    md = report.format_markdown()
    assert "# mover audit Report" in md
    assert "## Per-File Verification Summary" in md
    assert "## PTX Opportunity Matrix" in md
    assert "`kern_b`" in md
    assert "`kern_a`" in md
    assert "Include imports" in md
    assert "`kern_*`" in md

    txt = report.format_text()
    assert "PTX opportunity scan (sm_80, ptxas available):" in txt
    assert "#1 [128.0] b.mojo :: kern_b" in txt


def test_include_imports_500kb_sidecar_cap_and_ptx_unbounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo_cap"
    repo.mkdir()
    src = repo / "tiny.mojo"
    src.write_text(
        """@export
def host_fn(x: Int) -> Int:
    return x + 1
""",
        encoding="utf-8",
    )

    from mover.audit import emit_verify_llvm as real_emit_verify_llvm

    def _emit_with_oversized_sidecar(
        compile_src: Path,
        *,
        cache_dir: Path,
        include_dirs: list[Path] | None = None,
        mojo_bin: Path | None = None,
        target_accelerator: str | None = None,
        import_root_dir: Path | None = None,
    ) -> Path:
        ll_path = real_emit_verify_llvm(
            compile_src,
            cache_dir=cache_dir,
            include_dirs=include_dirs,
            mojo_bin=mojo_bin,
            target_accelerator=target_accelerator,
            import_root_dir=import_root_dir,
        )
        big_sidecar = ll_path.parent / f"{ll_path.stem}_nvptx64_huge.ll"
        big_sidecar.write_text("; " + ("x" * (MAX_SIDECAR_IR_BYTES + 1024)), encoding="utf-8")
        return ll_path

    fake_ptx = """
    .visible .entry huge_gpu_kernel(.param .u64 p) {
        ld.global.b8 %r1, [%rd1];
        ld.global.b8 %r2, [%rd2];
        ret;
    }
    """

    monkeypatch.setattr("mover.audit.emit_verify_llvm", _emit_with_oversized_sidecar)
    monkeypatch.setattr(
        "mover.audit._emit_and_collect_ptx",
        lambda *_a, **_kw: [("tiny_huge_gpu_kernel.ptx", fake_ptx)],
    )

    # 1. With ptx_scan=False: top-level JSON keys must stay exact 15 EXPECTED_AUDIT_TOP_KEYS,
    #    while oversized sidecar is surfaced inside files[0].
    rep_no_ptx = audit_directory(
        repo,
        include_imports=True,
        ptx_scan=False,
        include_suggest=False,
        use_cache=False,
    )
    assert rep_no_ptx.ok is True
    d_no_ptx = rep_no_ptx.to_dict()
    assert set(d_no_ptx.keys()) == EXPECTED_AUDIT_TOP_KEYS
    assert len(rep_no_ptx.skipped_oversized_sidecars) == 1
    assert "skipped_oversized_sidecars" in d_no_ptx["files"][0]
    assert "Skipped oversized sidecar IR" in rep_no_ptx.format_text()
    assert "## Skipped Oversized Sidecar IR" in rep_no_ptx.format_markdown()

    # 2. With ptx_scan=True: oversized .ll is still skipped from Z3, AND 100% of .ptx is scanned.
    rep_ptx = audit_directory(
        repo,
        target_accelerator="sm_80",
        include_imports=True,
        ptx_scan=True,
        include_suggest=False,
        use_cache=False,
    )
    assert rep_ptx.ok is True
    d_ptx = rep_ptx.to_dict()
    assert set(d_ptx.keys()) == EXPECTED_AUDIT_TOP_KEYS | {"ptx_summary", "ptx_opportunities"}
    assert d_ptx["ptx_summary"]["kernels_scanned"] == 1
    assert d_ptx["ptx_summary"]["b8_mem_total"] == 2
    assert d_ptx["ptx_summary"]["skipped_oversized_sidecars_total"] == 1
    assert d_ptx["ptx_opportunities"][0]["kernel_name"] == "huge_gpu_kernel"


def test_filter_module_on_vir_functions_and_read_only(tmp_path: Path) -> None:
    repo = tmp_path / "repo_filter"
    repo.mkdir()
    (repo / "funcs.mojo").write_text(
        """from mover import prove, requires

@export
def alpha_kernel(n: Int) -> Int:
    requires(n >= 0)
    prove(n >= 0)
    return n

@export
def beta_kernel(n: Int) -> Int:
    requires(n >= 1)
    prove(n >= 1)
    return n
""",
        encoding="utf-8",
    )
    before_snapshot = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))

    rep_alpha = audit_directory(
        repo,
        filter_modules=["alpha*"],
        include_suggest=False,
        use_cache=False,
    )
    assert rep_alpha.ok is True
    assert rep_alpha.functions_checked == 1

    rep_none = audit_directory(
        repo,
        filter_modules=["does_not_match_anything"],
        include_suggest=False,
        use_cache=False,
    )
    assert rep_none.ok is True
    assert rep_none.functions_checked == 0

    after_snapshot = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))
    assert after_snapshot == before_snapshot


# ---------------------------------------------------------------------------
# Integration test: Phase 6A verbatim MAX 05_rope.mojo reproduction
# ---------------------------------------------------------------------------


def test_audit_ptx_reproduces_phase6a_05_rope_on_sm80() -> None:
    rope_path = REPO_ROOT / "benchmarks" / "upstream_max_audit" / "05_rope.mojo"
    assert rope_path.is_file()

    report = audit_directory(
        rope_path,
        target_accelerator="sm_80",
        ptx_scan=True,
        include_imports=True,
        include_suggest=False,
        use_cache=False,
    )
    assert report.ok is True
    assert report.files_scanned == 1

    data = report.to_dict()
    assert set(data.keys()) == EXPECTED_AUDIT_TOP_KEYS | {"ptx_summary", "ptx_opportunities"}
    summary = data["ptx_summary"]
    assert summary["kernels_scanned"] == 5
    assert summary["b8_mem_total"] == 768
    assert summary["v4_mem_total"] == 2
    assert summary["total_ptx_insns"] >= 3500

    top_opp = data["ptx_opportunities"][0]
    assert top_opp["rank"] == 1
    assert "rope_r3_w8_b256" in top_opp["kernel_name"]
    assert "b8_mem_widening" in top_opp["opportunity_tags"]
    assert top_opp["opportunity_score"] > 900.0

    md = report.format_markdown()
    assert "## PTX Opportunity Matrix" in md
    assert "rope_r3_w8_b256" in md

    # Filtered scan: only qk_norm_rope_store* should remain
    filtered = audit_directory(
        rope_path,
        target_accelerator="sm_80",
        ptx_scan=True,
        include_imports=True,
        filter_modules=["qk_norm*"],
        include_suggest=False,
        use_cache=False,
    )
    assert filtered.ok is True
    f_data = filtered.to_dict()
    assert f_data["ptx_summary"]["kernels_scanned"] == 1
    assert "qk_norm_rope_store" in f_data["ptx_opportunities"][0]["kernel_name"]
