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
    IRLoweringError,
    compile_llvm_ir_to_asm,
    lower_llvm_ir,
    normalize_llvm_ir_for_opt22,
    optimize_llvm_ir,
    validate_host_mcpu,
    validate_loop_unroll,
    validate_mcpu,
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
from mover.vir import BrTerm

FIXTURES = Path(__file__).parent / "fixtures"
MAX_KERNELS = Path(__file__).resolve().parents[1] / "benchmarks" / "max_kernels"
HAS_MAX = importlib.util.find_spec("max") is not None
HAS_LLVM20 = shutil.which("opt-22") is not None and shutil.which("llc-22") is not None
HAS_CLANG = any(shutil.which(c) is not None for c in ("clang-22", "clang", "cc"))


def test_normalize_llvm_ir_for_opt22() -> None:
    raw = (
        "define void @f(ptr captures(none) %p) #0 {\n"
        "  %a = alloca float, align 4\n"
        "  call void @llvm.lifetime.start.p0(ptr %a)\n"
        "  store float f0xFF7FFFFF, ptr %p, align 4\n"
        "  store float +qnan, ptr %a, align 4\n"
        "  call void @llvm.lifetime.end.p0(ptr %a)\n"
        "  ret void\n"
        "}\n"
        "declare void @llvm.lifetime.start.p0(ptr captures(none))\n"
        "declare void @llvm.lifetime.end.p0(ptr captures(none))\n"
        "attributes #0 = { nocreateundeforpoison }\n"
    )
    out = normalize_llvm_ir_for_opt22(raw)
    assert "nocreateundeforpoison" in out
    assert "captures(none)" in out
    assert "f0xFF7FFFFF" not in out
    assert "+qnan" not in out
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
    assert "ld.global.v4." in align_ptx or "ld.global.nc.v4." in align_ptx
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


def test_llvm22_nvvm_cta_barrier_native() -> None:
    """Native LLVM 22 @llvm.nvvm.barrier.cta.sync.aligned.all passes opt-22 directly."""
    ir = """\
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @cta_sync_kernel() {
entry:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  ret void
}

declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)
"""
    normalized = normalize_llvm_ir_for_opt22(ir)
    assert "call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)" in normalized
    if HAS_LLVM20:
        verify_llvm_ir_syntax(normalized)


def test_mcpu_override_strips_host_target_attrs_and_isolates_gpu() -> None:
    """Explicit host `--mcpu` override strips pinned target attrs; GPU modules are never touched."""
    host_ir = (
        'target triple = "x86_64-unknown-linux-gnu"\n\n'
        "define dso_local i64 @add_one(i64 %x) #0 {\n"
        "  %r = add i64 %x, 1\n"
        "  ret i64 %r\n"
        "}\n\n"
        'attributes #0 = { nounwind "target-cpu"="skylake-avx512" '
        '"target-features"="+avx512f,+avx2" "tune-cpu"="skylake-avx512" }\n'
    )
    host_facts = ProvenModuleFacts(
        functions={"add_one": ProvenFunctionFacts(linkage_name="add_one", display_name="add_one")}
    )

    # Default mcpu="native" keeps existing host target attributes intact.
    res_native = lower_llvm_ir(host_ir, host_facts, mcpu="native")
    assert '"target-cpu"="skylake-avx512"' in res_native.ir_text
    assert '"target-features"="+avx512f,+avx2"' in res_native.ir_text

    # Explicit mcpu="generic" rewrites target-cpu and strips target-features/tune-cpu.
    res_generic = lower_llvm_ir(host_ir, host_facts, mcpu="generic")
    assert '"target-cpu"="generic"' in res_generic.ir_text
    assert '"target-cpu"="skylake-avx512"' not in res_generic.ir_text
    assert '"target-features"' not in res_generic.ir_text
    assert '"tune-cpu"' not in res_generic.ir_text
    assert "nounwind" in res_generic.ir_text
    assert '"no-builtin-memcpy"' in res_generic.ir_text

    if HAS_LLVM20:
        verify_llvm_ir_syntax(res_generic.ir_text)
        opt_ir = optimize_llvm_ir(res_generic.ir_text, opt_level=3, mcpu="generic")
        asm_text = compile_llvm_ir_to_asm(opt_ir, opt_level=3, mcpu="generic")
        assert "add_one" in asm_text

    # GPU NVPTX module MUST preserve its sm_80 target attributes and ignore host mcpu.
    gpu_ir = (
        'target triple = "nvptx64-nvidia-cuda"\n\n'
        "define ptx_kernel void @gpu_noop(ptr %p) #0 {\n"
        "entry:\n"
        "  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n"
        "  ret void\n"
        "}\n\n"
        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n"
        'attributes #0 = { convergent norecurse "target-cpu"="sm_80" '
        '"target-features"="+ptx81,+sm_80" "tune-cpu"="sm_80" }\n'
    )
    gpu_facts = ProvenModuleFacts(
        functions={
            "gpu_noop": ProvenFunctionFacts(linkage_name="gpu_noop", display_name="gpu_noop")
        }
    )
    res_gpu = lower_llvm_ir(gpu_ir, gpu_facts, mcpu="generic")
    assert '"target-cpu"="sm_80"' in res_gpu.ir_text
    assert '"target-features"="+ptx81,+sm_80"' in res_gpu.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res_gpu.ir_text)
        opt_gpu = optimize_llvm_ir(res_gpu.ir_text, opt_level=3, mcpu="native")
        ptx = compile_llvm_ir_to_asm(
            opt_gpu, opt_level=3, target_accelerator="sm_80", mcpu="native"
        )
        assert ".visible .entry gpu_noop" in ptx


def test_mcpu_validation_rejects_invalid_values() -> None:
    """Invalid `--mcpu` values fail closed (syntax errors, flag injection, unrecognized CPU)."""
    for bad in ("", "   ", "-mcpu=evil", "bad cpu", "help", "HELP"):
        with pytest.raises(ValueError):
            validate_mcpu(bad)

    if HAS_LLVM20:
        with pytest.raises(ValueError, match="Unrecognized host CPU"):
            validate_host_mcpu("not_a_real_cpu_xyz")
        ir = 'target triple = "x86_64-unknown-linux-gnu"\ndefine i32 @f() { ret i32 0 }\n'
        with pytest.raises(IRLoweringError):
            optimize_llvm_ir(ir, opt_level=3, mcpu="not_a_real_cpu_xyz")
        with pytest.raises(IRLoweringError):
            compile_llvm_ir_to_asm(ir, opt_level=3, mcpu="not_a_real_cpu_xyz")


def test_br_term_ir_line_and_loop_backedge_facts() -> None:
    """`BrTerm.ir_line` is populated by parser and exported in `loop_backedge_lines`."""
    ir = """\
source_filename = "loop_test.mojo"

define dso_local i64 @sum_loop(i64 %n) !dbg !4 {
entry:
  br label %header
header:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %cond = icmp slt i64 %i, %n
  br i1 %cond, label %latch, label %exit
latch:
  %next = add nsw i64 %i, 1
  br label %header
exit:
  ret i64 %i
}

!llvm.dbg.cu = !{!0}
!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1)
!1 = !DIFile(filename: "loop_test.mojo", directory: "/tmp")
!4 = distinct !DISubprogram(name: "sum_loop", file: !1, line: 1)
"""
    mod = parse_llvm_ir(ir, target_source="/tmp/loop_test.mojo")
    fn = mod.functions["sum_loop"]
    latch_blk = fn.block_map()["latch"]
    assert isinstance(latch_blk.terminator, BrTerm)
    assert latch_blk.terminator.ir_line == 12

    report = verify_module(mod, collect_facts=True)
    assert report.proven_facts is not None
    fn_facts = report.proven_facts.functions["sum_loop"]
    assert 12 in fn_facts.loop_backedge_lines


def test_loop_unroll_metadata_disable_count_and_duplicate_guard() -> None:
    """`!llvm.loop.unroll.{disable,count}` emission, comment preservation, and duplicate guard."""
    for bad in ("", "0", "-1", "abc", "1.5", "+2", " 2 "):
        with pytest.raises(ValueError, match="Invalid --loop-unroll"):
            validate_loop_unroll(bad)

    ir = """\
source_filename = "unroll_unit.mojo"

define dso_local i64 @loop_two(i64 %n) {
entry:
  br label %hdr1
hdr1:
  %i = phi i64 [ 0, %entry ], [ %ni, %hdr1 ]
  %ni = add i64 %i, 1
  %c1 = icmp slt i64 %ni, %n
  br i1 %c1, label %hdr1, label %hdr2 ; backedge comment
hdr2:
  %j = phi i64 [ 0, %hdr1 ], [ %nj, %hdr2 ]
  %nj = add i64 %j, 1
  %c2 = icmp slt i64 %nj, %n
  br i1 %c2, label %hdr2, label %exit, !llvm.loop !9
exit:
  ret i64 %nj
}

!9 = distinct !{!9, !10}
!10 = !{!"llvm.loop.unroll.disable"}
"""
    facts = ProvenModuleFacts(
        functions={
            "loop_two": ProvenFunctionFacts(
                linkage_name="loop_two",
                display_name="loop_two",
                loop_backedge_lines={10, 15},
            )
        }
    )

    # auto -> no metadata emitted
    res_auto = lower_llvm_ir(ir, facts, loop_unroll="auto")
    assert res_auto.stats.loop_unroll_hints_added == 0

    # disable -> emitted on line 10 (keeping trailing comment), skipped on line 15 (guard)
    res_dis = lower_llvm_ir(ir, facts, loop_unroll="disable")
    assert res_dis.stats.loop_unroll_hints_added == 1
    assert ", !llvm.loop !11 ; backedge comment" in res_dis.ir_text
    assert "!11 = distinct !{!11, !12}" in res_dis.ir_text
    assert '!12 = !{!"llvm.loop.unroll.disable"}' in res_dis.ir_text
    # Line 15 kept its single !llvm.loop !9 without duplication.
    assert "label %exit, !llvm.loop !9\n" in res_dis.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res_dis.ir_text)

    # count -> emitted with i32 4
    res_cnt = lower_llvm_ir(ir, facts, loop_unroll="4")
    assert res_cnt.stats.loop_unroll_hints_added == 1
    assert '!12 = !{!"llvm.loop.unroll.count", i32 4}' in res_cnt.ir_text
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res_cnt.ir_text)


@pytest.mark.skipif(not (HAS_MAX and HAS_LLVM20), reason="requires max and llvm-20")
@pytest.mark.parametrize("kernel_name", ["max_gpu_softmax.mojo", "max_gpu_rmsnorm.mojo"])
def test_e2e_gpu_loop_unroll_sm80_ptx(
    tmp_path: Path,
    kernel_name: str,
) -> None:
    """Offline `sm_80` PTX lowering with `--loop-unroll disable|2` on real MAX GPU kernels."""
    cache = tmp_path / "cache"
    for unroll_mode in ("disable", "2"):
        out_ptx = tmp_path / f"{Path(kernel_name).stem}_{unroll_mode}.ptx"
        rep = lower_verified(
            MAX_KERNELS / kernel_name,
            out_ptx,
            emit="asm",
            desugar_comments=True,
            target_accelerator="sm_80",
            loop_unroll=unroll_mode,
            cache_dir=cache,
        )
        assert rep.verification.ok
        assert rep.stats.loop_unroll_hints_added >= 1
        assert out_ptx.exists()
        ptx_text = out_ptx.read_text(encoding="utf-8")
        assert ".visible .entry" in ptx_text


def test_lower_fp_fast_math_flags_preserves_existing_and_strips_markers() -> None:
    """F13 lowering attaches `nnan`/`ninf` per-line, preserves `contract`, skips `fast`,
    strips `__mover_*_{isfinite,positive,nonneg}` with 0 `@llvm.assume`, and passes opt-20.
    """
    ir = """\
define float @fp_fmf_lower(float %x, float %y) {
entry:
  call void @__mover_requires_isfinite(float %x)
  call void @__mover_axiom_positive_hex_706f73(float %y)
  %a = fadd contract float %x, %y
  %b = fneg float %x
  %c = fcmp ogt float %x, %y
  %s = select i1 %c, float %b, float %y
  %m = call float @llvm.maxnum.f32(float %x, float %y)
  %already_fast = fadd fast float %x, %y
  %already_nnan = fmul nnan contract float %x, %y
  ret float %m
}

declare void @__mover_requires_isfinite(float)
declare void @__mover_axiom_positive_hex_706f73(float)
declare float @llvm.maxnum.f32(float, float)
"""
    facts = ProvenModuleFacts(
        functions={
            "fp_fmf_lower": ProvenFunctionFacts(
                linkage_name="fp_fmf_lower",
                display_name="fp_fmf_lower",
                ir_define_line=1,
                fp_fast_math_flags={
                    5: ("nnan",),
                    6: ("nnan", "ninf"),
                    7: ("nnan", "ninf"),
                    8: ("nnan", "ninf"),
                    9: ("nnan", "ninf"),
                    10: ("nnan",),
                    11: ("nnan",),
                },
            )
        }
    )
    res = lower_llvm_ir(ir, facts)
    assert "@__mover_" not in res.ir_text
    assert "@llvm.assume" not in res.ir_text
    assert "%a = fadd nnan contract float %x, %y" in res.ir_text
    assert "%b = fneg nnan ninf float %x" in res.ir_text
    assert "%c = fcmp nnan ninf ogt float %x, %y" in res.ir_text
    assert "%s = select nnan ninf i1 %c, float %b, float %y" in res.ir_text
    assert "%m = call nnan ninf float @llvm.maxnum.f32(float %x, float %y)" in res.ir_text
    # `fast` already present -> untouched; `nnan` already present -> no duplicate.
    assert "%already_fast = fadd fast float %x, %y" in res.ir_text
    assert "%already_nnan = fmul nnan contract float %x, %y" in res.ir_text
    assert res.stats.fp_fast_math_added == 5
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res.ir_text)


def test_lower_strips_mangled_simd_fp_markers() -> None:
    """Mangled `__<dtype>_<width>` float markers and declares are stripped with 0 `@llvm.assume`."""
    ir = """\
define float @mixed_fp_markers(float %x, double %y, <4 x float> %v) {
entry:
  call void @__mover_requires_isfinite__float32_1(float %x)
  call void @__mover_requires_positive__float64_1(double %y)
  call void @__mover_axiom_isfinite_hex_6f6b__float32_4(<4 x float> %v)
  %n = fneg float %x
  call void @__mover_prove_isfinite__float32_1(float %n)
  ret float %n
}

declare void @__mover_requires_isfinite__float32_1(float)
declare void @__mover_requires_positive__float64_1(double)
declare void @__mover_axiom_isfinite_hex_6f6b__float32_4(<4 x float>)
declare void @__mover_prove_isfinite__float32_1(float)
"""
    facts = ProvenModuleFacts(
        functions={
            "mixed_fp_markers": ProvenFunctionFacts(
                linkage_name="mixed_fp_markers",
                display_name="mixed_fp_markers",
                ir_define_line=1,
                fp_fast_math_flags={6: ("nnan", "ninf")},
            )
        }
    )
    res = lower_llvm_ir(ir, facts)
    assert "@__mover_" not in res.ir_text
    assert "@llvm.assume" not in res.ir_text
    assert "%n = fneg nnan ninf float %x" in res.ir_text
    assert res.stats.fp_fast_math_added == 1
    if HAS_LLVM20:
        verify_llvm_ir_syntax(res.ir_text)


@pytest.mark.skipif(not HAS_LLVM20, reason="requires opt-22 and llc-22")
def test_nvptx_short_ptr_enabled_for_32bit_local_datalayout() -> None:
    """When NVPTX datalayout declares p5:32:32, llc-22 emits 32-bit local pointers (%r)."""
    ir = """\
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-i64:64-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @local_arr_kernel(ptr %out, i32 %idx) {
entry:
  %buf = alloca [16 x float], align 16
  %p0 = getelementptr inbounds [16 x float], ptr %buf, i32 0, i32 %idx
  store float 1.500000e+00, ptr %p0, align 4
  %v = load float, ptr %p0, align 4
  store float %v, ptr %out, align 4
  ret void
}
"""
    ptx = compile_llvm_ir_to_asm(ir, opt_level=3, target_accelerator="sm_75", mcpu=None)
    assert "mov.b32 \t%SPL" in ptx or ".local .align" in ptx
    assert not re.search(r"\.local\..*\[%rd", ptx), f"unexpected 64-bit .local ptr:\n{ptx}"


def test_compile_llvm_ir_to_asm_dispatches_amdgcn_for_gfx_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`compile_llvm_ir_to_asm` uses `-march=amdgcn` (no `-nvptx-short-ptr`) for `gfx*` targets."""
    import mover.ir_lower as ir_lower_mod

    captured_cmds: list[list[str]] = []

    def fake_find_tool(name: str) -> Path:
        return Path(f"/usr/bin/{name}-22")

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="\t.amdgcn_target\n", stderr="")

    monkeypatch.setattr(ir_lower_mod, "find_llvm_tool", fake_find_tool)
    monkeypatch.setattr(ir_lower_mod.subprocess, "run", fake_run)

    sample_ir = (
        'target datalayout = "e-p3:32:32-p5:32:32-i64:64"\n'
        "define amdgpu_kernel void @k() { ret void }\n"
    )
    asm_gfx = compile_llvm_ir_to_asm(sample_ir, opt_level=3, target_accelerator="gfx942", mcpu=None)
    assert ".amdgcn_target" in asm_gfx
    assert len(captured_cmds) == 1
    assert "-march=amdgcn" in captured_cmds[0]
    assert "-mcpu=gfx942" in captured_cmds[0]
    assert "-march=nvptx64" not in captured_cmds[0]
    assert "-nvptx-short-ptr" not in captured_cmds[0]

    compile_llvm_ir_to_asm(sample_ir, opt_level=3, target_accelerator="sm_80", mcpu=None)
    assert "-march=nvptx64" in captured_cmds[1]
    assert "-mcpu=sm_80" in captured_cmds[1]
    assert "-nvptx-short-ptr" in captured_cmds[1]


def test_lower_verified_suppresses_pure_fn_assume_under_deny_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`lower_verified(..., deny_warnings=True)` suppresses resolved `PURE_FN_ASSUME` warnings
    for pure functions stripped by `ir_lower.py`, while still blocking `UNPARSED_COMMENT_CONTRACTS`.
    """
    import mover.pipeline as pipeline_mod

    if not HAS_LLVM20:
        monkeypatch.setattr(pipeline_mod, "verify_llvm_ir_syntax", lambda _ir: None)
        monkeypatch.setattr(
            pipeline_mod,
            "optimize_llvm_ir",
            lambda ir_text, **_kw: ir_text,
        )

    out_ll = tmp_path / "pure_helper_strict.ll"
    rep = lower_verified(
        FIXTURES / "phase2_pure_helper.mojo",
        out_ll,
        emit="llvm",
        deny_warnings=True,
        cache_dir=tmp_path / "cache",
    )
    assert rep.verification.ok
    assert not any(w.code == "PURE_FN_ASSUME" for w in rep.verification.warnings)
    assert rep.verification.passes_policy(forbid_axioms=True, deny_warnings=True)
    assert rep.stats.pure_fn_assumes_stripped >= 2
    assert out_ll.exists()

    # Unresolved warning (`UNPARSED_COMMENT_CONTRACTS` without `--comments`) MUST still fail closed!
    comment_src = tmp_path / "unparsed_comment.mojo"
    comment_src.write_text(
        "# @requires(x > 0)\ndef f(x: Int) -> Int:\n    return x\n\ndef main():\n    _ = f(1)\n",
        encoding="utf-8",
    )
    bad_ll = tmp_path / "should_not_emit.ll"
    rep_unparsed = lower_verified(
        comment_src,
        bad_ll,
        emit="llvm",
        desugar_comments=False,
        deny_warnings=True,
        cache_dir=tmp_path / "cache2",
    )
    assert any(w.code == "UNPARSED_COMMENT_CONTRACTS" for w in rep_unparsed.verification.warnings)
    assert not rep_unparsed.verification.passes_policy(forbid_axioms=False, deny_warnings=True)
    assert not bad_ll.exists()
