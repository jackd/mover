"""Unit and end-to-end tests for Phase 2A verified LLVM IR lowering (`src/mover/ir_lower.py`).

Tests all three empirically isolated compiler gaps from ADR-0006:
  1. Pure `@no_inline` helper `memory(none)` preservation + caller DCE & LICM.
  2. Automatic per-instruction `align 4 -> align 16` promotion -> NVPTX `ld/st.global.v4.b32`
     without manual `prove_aligned[16]` annotations.
  3. Direct constant branch folding on proven inner-loop bounds checks without
     divergent `@llvm.assume` calls, plus negative soundness controls.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from mover.cli import main as cli_main
from mover.ir_lower import (
    downgrade_llvm_ir_for_opt20,
    lower_llvm_ir,
    optimize_llvm_ir,
    verify_llvm_ir_syntax,
)
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import lower_verified
from mover.prover import (
    DisjointSliceScopeFact,
    DivRemRewriteFact,
    ProvenFunctionFacts,
    ProvenModuleFacts,
    verify_module,
)

FIXTURES = Path(__file__).parent / "fixtures"
HAS_MAX = importlib.util.find_spec("max") is not None
HAS_LLVM20 = shutil.which("opt-20") is not None and shutil.which("llc-20") is not None
HAS_CLANG = any(shutil.which(c) is not None for c in ("clang", "clang-20", "cc"))


def test_downgrade_llvm_ir_for_opt20() -> None:
    raw = (
        "define void @f(ptr captures(none) nocreateundeforpoison %p) {\n"
        "  call void @llvm.lifetime.start.p0(ptr %p)\n"
        "  call void @llvm.lifetime.end.p0(ptr %p)\n"
        "  ret void\n"
        "}\n"
        "declare void @llvm.lifetime.start.p0(ptr nocapture)\n"
        "declare void @llvm.lifetime.end.p0(ptr nocapture)\n"
    )
    out = downgrade_llvm_ir_for_opt20(raw)
    assert "nocreateundeforpoison" not in out
    assert "captures(none)" not in out
    assert "nocapture" in out
    assert "call void @llvm.lifetime.start.p0(i64 -1, ptr %p)" in out
    assert "call void @llvm.lifetime.end.p0(i64 -1, ptr %p)" in out
    assert "declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)" in out
    if HAS_LLVM20:
        verify_llvm_ir_syntax(out)


def test_lower_unit_pure_helper_and_divergent_suppression() -> None:
    ir = """\
source_filename = "unit.mojo"

define dso_local i64 @pure_half(i64 noundef %0) #0 {
  %2 = icmp sge i64 %0, 0
  call void @__mover_requires(i1 %2)
  %3 = sdiv i64 %0, 2
  ret i64 %3
}

define dso_local void @gpu_div_kernel(ptr %0, i64 %1) {
  call void @__mover_requires_aligned(ptr %0, i64 16)
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %4 = zext i32 %3 to i64
  %5 = icmp sge i64 %4, 0
  call void @__mover_prove(i1 %5)
  %6 = load <4 x float>, ptr %0, align 4
  store <4 x float> %6, ptr %0, align 4
  ret void
}

declare void @__mover_requires(i1)
declare void @__mover_prove(i1)
declare void @__mover_requires_aligned(ptr, i64)
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()

attributes #0 = { noinline }
"""
    mod = parse_llvm_ir(ir)
    rep = verify_module(mod, collect_facts=True)
    assert rep.ok
    assert rep.proven_facts is not None

    lowered = lower_llvm_ir(ir, rep.proven_facts)
    assert lowered.stats.pure_fn_assumes_stripped == 1
    assert lowered.stats.divergent_assumes_suppressed == 1
    assert lowered.stats.param_ranges_added == 1
    assert lowered.stats.param_aligns_added == 1
    assert lowered.stats.mem_aligns_upgraded == 2
    assert "__mover_" not in lowered.ir_text

    if HAS_LLVM20:
        verify_llvm_ir_syntax(lowered.ir_text)
        opt_ir = optimize_llvm_ir(lowered.ir_text, opt_level=3)
        m_pure = re.search(
            r"(; Function Attrs:[^\n]*\n)?define[^\n]*@pure_half\([^\n]*\{.*?\n\}",
            opt_ir,
            re.S,
        )
        assert m_pure is not None
        assert "memory(none)" in m_pure.group(0)
        assert "@llvm.assume" not in m_pure.group(0)
        assert "lshr i64 %0, 1" in m_pure.group(0)


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_e2e_phase2_pure_helper_preserves_memory_none_dce_licm(tmp_path: Path) -> None:
    out_ll = tmp_path / "pure_helper.ll"
    report = lower_verified(
        FIXTURES / "phase2_pure_helper.mojo",
        out_ll,
        emit="llvm",
        opt_level=3,
        cache_dir=tmp_path / "cache",
    )
    assert report.verification.ok
    assert report.stats.pure_fn_assumes_stripped >= 2
    assert report.stats.param_ranges_added >= 3
    assert report.stats.return_ranges_added >= 1
    assert out_ll.exists()

    opt_ir = out_ll.read_text(encoding="utf-8")

    # 1) pure_div4 retains memory(none), zero @llvm.assume, and compiles x // 4 -> lshr 2!
    m_div4 = re.search(
        r"; Function Attrs:[^\n]*\ndefine[^\n]*@pure_div4\([^\n]*\{.*?\n\}", opt_ir, re.S
    )
    assert m_div4 is not None
    div4_ir = m_div4.group(0)
    assert "memory(none)" in div4_ir
    assert "@llvm.assume" not in div4_ir
    assert "lshr i64 %0, 2" in div4_ir
    assert "sdiv" not in div4_ir

    # 2) caller_dce eliminates the dead call to @pure_div4 completely!
    m_dce = re.search(
        r"; Function Attrs:[^\n]*\ndefine[^\n]*@caller_dce\([^\n]*\{.*?\n\}", opt_ir, re.S
    )
    assert m_dce is not None
    dce_ir = m_dce.group(0)
    assert "memory(none)" in dce_ir
    assert "@pure_div4" not in dce_ir

    # 3) caller_licm hoists @pure_div4 out of the loop and collapses the sum to `mul`!
    m_licm = re.search(
        r"; Function Attrs:[^\n]*\ndefine[^\n]*@caller_licm\([^\n]*\{.*?\n\}", opt_ir, re.S
    )
    assert m_licm is not None
    licm_ir = m_licm.group(0)
    assert "memory(none)" in licm_ir
    assert "mul i64" in licm_ir
    assert "br label %.lr.ph" not in licm_ir


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_e2e_phase2_gpu_auto_align16_and_branch_fold(tmp_path: Path) -> None:
    out_ptx = tmp_path / "gpu_lowered.ptx"
    report = lower_verified(
        FIXTURES / "phase2_gpu_kernels.mojo",
        out_ptx,
        emit="asm",
        opt_level=3,
        target_accelerator="sm_80",
        cache_dir=tmp_path / "cache",
    )
    assert report.verification.ok
    assert not report.verification.warnings
    assert report.stats.mem_aligns_upgraded == 2
    assert report.stats.branches_folded == 1
    assert len(report.output_paths) == 3

    by_slug = {p.name: p.read_text(encoding="utf-8") for p in report.output_paths}
    align_ptx = next(v for k, v in by_slug.items() if "gpu_auto_ali" in k)
    bounds_ptx = next(v for k, v in by_slug.items() if "gpu_auto_bou" in k)
    unproven_ptx = next(v for k, v in by_slug.items() if "gpu_unproven" in k)

    # Gap 2: Automatic 128-bit vector load/store WITHOUT any manual `prove_aligned[16]`!
    assert "ld.global.v4." in align_ptx
    assert "st.global.v4." in align_ptx
    assert "ld.global.f32" not in align_ptx
    assert "st.global.f32" not in align_ptx

    # Gap 3: Direct bounds-check elimination WITHOUT any `prove(...)` or divergent `@llvm.assume`!
    assert not re.search(r"ld\.param\.[^\n]*_param_5", bounds_ptx)  # `cap_arg` is never loaded!
    assert "setp.ge.s64" not in bounds_ptx

    # Soundness negative control: unproven bounds check MUST remain intact!
    assert re.search(r"ld\.param\.[^\n]*_param_5", unproven_ptx)
    assert "setp.lt.s64" in unproven_ptx
    assert "setp.ge.s64" in unproven_ptx


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_e2e_lower_refuses_failed_verification(tmp_path: Path) -> None:
    out_ll = tmp_path / "should_not_exist.ll"
    rc = cli_main(["lower", str(FIXTURES / "bug_missing_guard.mojo"), "-o", str(out_ll)])
    assert rc == 1
    assert not out_ll.exists()


def test_lower_unit_div_rem_rewrites_all_forms() -> None:
    ir = """\
source_filename = "divrem.mojo"

define dso_local i64 @div_rem_all(i64 noundef %x, i64 noundef %d, i64 noundef %k) {
  %c_div = sdiv i64 %x, 8
  %c_rem = srem i64 %x, 8
  %dyn_div = sdiv i64 %x, %d
  %dyn_rem = srem i64 %x, %d
  %gen_div = sdiv i64 %x, %k
  %gen_rem = srem i64 %x, %k
  %s1 = add i64 %c_div, %c_rem
  %s2 = add i64 %dyn_div, %dyn_rem
  %s3 = add i64 %gen_div, %gen_rem
  %s4 = add i64 %s1, %s2
  %res = add i64 %s4, %s3
  ret i64 %res
}
"""
    facts = ProvenModuleFacts(
        functions={
            "div_rem_all": ProvenFunctionFacts(
                linkage_name="div_rem_all",
                display_name="div_rem_all",
                is_pure_value_fn=True,
                div_rem_rewrites={
                    4: DivRemRewriteFact(
                        ir_line=4, op="sdiv", nonneg_operands=True, const_pow2_shift=3
                    ),
                    5: DivRemRewriteFact(
                        ir_line=5, op="srem", nonneg_operands=True, const_pow2_shift=3
                    ),
                    6: DivRemRewriteFact(
                        ir_line=6, op="sdiv", nonneg_operands=True, dynamic_pow2_divisor=True
                    ),
                    7: DivRemRewriteFact(
                        ir_line=7, op="srem", nonneg_operands=True, dynamic_pow2_divisor=True
                    ),
                    8: DivRemRewriteFact(
                        ir_line=8, op="sdiv", nonneg_operands=True, exact_div=True
                    ),
                    9: DivRemRewriteFact(ir_line=9, op="srem", nonneg_operands=True),
                },
            )
        }
    )
    lowered = lower_llvm_ir(ir, facts)
    assert lowered.stats.div_rem_rewrites_applied == 6
    assert "@llvm.assume" not in lowered.ir_text
    assert "%c_div = lshr i64 %x, 3" in lowered.ir_text
    assert "%c_rem = and i64 %x, 7" in lowered.ir_text
    assert "call i64 @llvm.cttz.i64(i64 %d, i1 true)" in lowered.ir_text
    assert "declare i64 @llvm.cttz.i64(i64, i1 immarg)" in lowered.ir_text
    assert "%dyn_div = lshr i64 %x, %_mv_cttz_" in lowered.ir_text
    assert "add i64 %d, -1" in lowered.ir_text
    assert "%dyn_rem = and i64 %x, %_mv_mask_" in lowered.ir_text
    assert "%gen_div = udiv exact i64 %x, %k" in lowered.ir_text
    assert "%gen_rem = urem i64 %x, %k" in lowered.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(lowered.ir_text)


def test_lower_unit_noalias_disjoint_scopes_and_align_combined() -> None:
    ir = """\
source_filename = "alias.mojo"

define dso_local void @copy_disjoint(ptr %dst, ptr %src) #0 {
  %v = load <4 x float>, ptr %src, align 4
  store <4 x float> %v, ptr %dst, align 4
  ret void
}

define dso_local void @untouched_stdlib(ptr %p) #0 {
  ret void
}

attributes #0 = { noinline }
"""
    facts = ProvenModuleFacts(
        functions={
            "copy_disjoint": ProvenFunctionFacts(
                linkage_name="copy_disjoint",
                display_name="copy_disjoint",
                param_noalias=frozenset({0, 1}),
                mem_align_upgrades={4: 16, 5: 16},
                disjoint_slice_scopes=(
                    DisjointSliceScopeFact(
                        marker_ir_line=3,
                        is_function_entry=True,
                        lhs_LoadStoreLines=frozenset({4}),
                        rhs_LoadStoreLines=frozenset({5}),
                    ),
                ),
            )
        }
    )
    lowered = lower_llvm_ir(ir, facts)
    assert lowered.stats.noalias_params_added == 2
    assert lowered.stats.mem_aligns_upgraded == 2
    assert lowered.stats.alias_scopes_added == 1

    # Both `align 16` AND `!alias.scope`/`!noalias` must appear on the SAME load/store lines.
    load_line = next(ln for ln in lowered.ir_text.splitlines() if "%v = load" in ln)
    store_line = next(ln for ln in lowered.ir_text.splitlines() if "store <4 x float>" in ln)
    assert "align 16" in load_line
    assert "!alias.scope !" in load_line
    assert "!noalias !" in load_line
    assert "align 16" in store_line
    assert "!alias.scope !" in store_line
    assert "!noalias !" in store_line

    # Param `noalias` attached to both pointer parameters.
    def_copy = next(ln for ln in lowered.ir_text.splitlines() if "@copy_disjoint(" in ln)
    assert def_copy.count("noalias") == 2

    # Pitfall 4 `"no-builtin-memcpy"` cloned to `#1` without mutating `#0` for `@untouched_stdlib`.
    assert "#1" in def_copy
    def_stdlib = next(ln for ln in lowered.ir_text.splitlines() if "@untouched_stdlib(" in ln)
    assert "#0" in def_stdlib
    assert "attributes #0 = { noinline }" in lowered.ir_text
    assert 'attributes #1 = { noinline "no-builtin-memcpy" }' in lowered.ir_text

    if HAS_LLVM20:
        verify_llvm_ir_syntax(lowered.ir_text)


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-20 and llc-20")
def test_e2e_lower_divergent_assume_filtered_under_deny_warnings(tmp_path: Path) -> None:
    out_ll = tmp_path / "gpu_kernel_model.ll"
    rep = lower_verified(
        FIXTURES / "gpu_kernel_model.mojo",
        out_ll,
        emit="llvm",
        deny_warnings=True,
        cache_dir=tmp_path / "cache",
    )
    assert rep.verification.ok
    assert not rep.verification.warnings
    assert rep.stats.divergent_assumes_suppressed >= 1
    assert out_ll.exists()


@pytest.mark.skipif(not HAS_LLVM20 or not HAS_CLANG, reason="requires opt-20, llc-20, and clang")
def test_e2e_lower_emit_object_shared_lib_and_exe(tmp_path: Path) -> None:
    src = FIXTURES / "valid_interproc.mojo"
    cache = tmp_path / "cache"

    # 1) --emit object and --emit obj alias
    obj1 = tmp_path / "out.o"
    rep_obj = lower_verified(src, obj1, emit="object", opt_level=2, cache_dir=cache)
    assert rep_obj.verification.ok
    assert rep_obj.output_paths == [obj1]
    assert obj1.read_bytes()[:4] == b"\x7fELF"

    obj2 = tmp_path / "out_alias.o"
    rep_alias = lower_verified(src, obj2, emit="obj", opt_level=2, cache_dir=cache)
    assert rep_alias.verification.ok
    assert obj2.read_bytes()[:4] == b"\x7fELF"

    # 2) --emit shared-lib
    so_path = tmp_path / "libout.so"
    rep_so = lower_verified(src, so_path, emit="shared-lib", opt_level=2, cache_dir=cache)
    assert rep_so.verification.ok
    assert rep_so.output_paths == [so_path]
    assert so_path.read_bytes()[:4] == b"\x7fELF"

    # 3) --emit exe and actually execute it!
    exe_path = tmp_path / "out_bin"
    rep_exe = lower_verified(src, exe_path, emit="exe", opt_level=3, cache_dir=cache)
    assert rep_exe.verification.ok
    assert rep_exe.output_paths == [exe_path]
    assert exe_path.read_bytes()[:4] == b"\x7fELF"
    run_proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
    assert run_proc.returncode == 0
    assert run_proc.stdout.strip() != ""

    # 4) Fail-closed: failed verification refuses to create exe
    bad_exe = tmp_path / "bad_bin"
    rep_bad = lower_verified(
        FIXTURES / "bug_missing_guard.mojo",
        bad_exe,
        emit="exe",
        cache_dir=cache,
    )
    assert not rep_bad.verification.ok
    assert rep_bad.output_paths == []
    assert not bad_exe.exists()

    # 5) GPU target rejects binary emit modes with ValueError
    with pytest.raises(ValueError, match="GPU target"):
        lower_verified(
            src,
            tmp_path / "gpu_bad.exe",
            emit="exe",
            target_accelerator="sm_80",
            cache_dir=cache,
        )


def test_lower_unit_mojo_floor_mod_pow2_and_redundant_param_assume_elision() -> None:
    """Verify Mojo's `sdiv+mul+sub` floor-mod lowers to `and` and redundant param assumes drop."""
    ir = """\
source_filename = "floor_mod.mojo"

define dso_local i64 @mod_pow2(ptr %0, i64 %1, i64 %2) {
  call void @__mover_requires_aligned(ptr %0, i64 16)
  %4 = icmp eq i64 %2, 0
  %5 = select i1 %4, i64 1, i64 %2
  %6 = sdiv i64 %1, %5
  %7 = mul i64 %6, %2
  %8 = sub i64 %1, %7
  store i64 %8, ptr %0, align 8
  ret i64 %8
}

declare void @__mover_requires_aligned(ptr, i64)
"""
    facts = ProvenModuleFacts(
        functions={
            "mod_pow2": ProvenFunctionFacts(
                linkage_name="mod_pow2",
                display_name="mod_pow2",
                param_align={0: 16},
                div_rem_rewrites={
                    7: DivRemRewriteFact(
                        ir_line=7,
                        op="sdiv",
                        nonneg_operands=True,
                        dynamic_pow2_divisor=True,
                        select_divisor_nonzero=True,
                    ),
                },
            )
        }
    )
    lowered = lower_llvm_ir(ir, facts)
    assert "__mover_" not in lowered.ir_text
    assert "@llvm.assume" not in lowered.ir_text
    assert "ptr align 16 %0" in lowered.ir_text
    assert "%_mv_mask_" in lowered.ir_text
    assert "add i64 %5, -1" in lowered.ir_text
    assert "%8 = and i64 %1, %_mv_mask_" in lowered.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(lowered.ir_text)


def test_downgrade_llvm22_nvvm_cta_barrier() -> None:
    """Downgrade LLVM 22 NVVM CTA barrier intrinsic to LLVM 20 @llvm.nvvm.barrier.sync."""
    ir = """\
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @cta_sync_kernel() {
entry:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  ret void
}

declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)
"""
    downgraded = downgrade_llvm_ir_for_opt20(ir)
    assert "@llvm.nvvm.barrier.cta.sync.aligned.all" not in downgraded
    assert "call void @llvm.nvvm.barrier.sync(i32 0)" in downgraded
    assert "declare void @llvm.nvvm.barrier.sync(i32)" in downgraded
    if HAS_LLVM20:
        verify_llvm_ir_syntax(downgraded)
