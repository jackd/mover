"""Tests for NVPTX/GPU verification, PTX-safe axioms, PTX diffing, and ZeroExt hybrid SMT."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import z3

from mover.diff import diff_verified, parse_ptx_functions
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import verify_file
from mover.smt_hybrid import try_prove_bv_via_guarded_int

REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_BENCH_DIR = REPO_ROOT / "benchmarks" / "gpu_kernels"
HAS_MAX = importlib.util.find_spec("max") is not None


def test_parse_llvm_ir_decodes_ptx_safe_hex_axioms_and_ptx_kernel() -> None:
    reason = "GPU hardware guarantees 0 <= thread_idx < block_dim <= 1024"
    hex_sym = "__mover_axiom_hex_" + reason.encode("utf-8").hex()
    ir = f"""
source_filename = "gpu_sample.mojo"

define dso_local ptx_kernel void @gpu_sample_k(ptr %0, i64 %1) {{
entry:
  %c = icmp sge i64 %1, 0
  call void @{hex_sym}(i1 %c)
  ret void
}}
"""
    mod = parse_llvm_ir(ir)
    assert "gpu_sample_k" in mod.functions
    fn = mod.functions["gpu_sample_k"]
    assert fn.is_user_defined
    axioms = [inst for inst in fn.blocks[0].instructions if getattr(inst, "kind", None) == "axiom"]
    assert len(axioms) == 1
    assert getattr(axioms[0], "reason", None) == reason


def test_parse_ptx_functions_counts_insns_divs_and_branches() -> None:
    sample_ptx = """
.version 8.1
.target sm_80
.address_size 64

.visible .entry sample_gpu_kernel(
\t.param .u64 p0
)
{
\t.reg .pred %p<2>;
\t.reg .b64 %rd<4>;
\tld.param.b64 %rd1, [p0];
\tdiv.s64 %rd2, %rd1, 64;
\tsetp.eq.b64 %p1, %rd2, 0;
\t@%p1 bra $L__BB0_2;
\tadd.s64 %rd3, %rd2, 1;
$L__BB0_2:
\tret;
}
"""
    parsed = parse_ptx_functions(sample_ptx)
    assert "sample_gpu_kernel" in parsed
    m = parsed["sample_gpu_kernel"]
    assert m.insns == 6
    assert m.div_insns == 1
    assert m.branch_insns == 1


def test_smt_hybrid_supports_sound_zero_ext_gpu_indices() -> None:
    bid32 = z3.BitVec("ctaid_x", 32)
    r = z3.ZeroExt(32, bid32)
    rows = z3.BitVec("rows", 64)
    cols = z3.BitVec("cols", 64)
    stride = z3.BitVec("stride", 64)
    cap = z3.BitVec("cap", 64)

    assumptions = [
        rows >= 0,
        rows <= 65536,
        cols >= 0,
        cols <= stride,
        stride <= 65536,
        rows * stride <= cap,
        cap <= 1_000_000_000_000,
        r < rows,
    ]
    named: dict[str, z3.ExprRef | z3.BoolRef] = {
        "rows": rows,
        "cols": cols,
        "stride": stride,
        "cap": cap,
    }
    goal = z3.And(r * stride >= 0, r * stride + cols <= cap)
    status, _ = try_prove_bv_via_guarded_int(assumptions, goal, named)
    assert status == "PROVEN"

    # Soundness check: without `r < rows`, `ZeroExt(32, bid32)` can be 2^32 - 1
    # so `r * stride + cols <= cap` MUST NOT be proved!
    bad_assumptions = [a for a in assumptions if not a.eq(r < rows)]
    bad_status, _ = try_prove_bv_via_guarded_int(bad_assumptions, goal, named)
    assert bad_status != "PROVEN"


@pytest.mark.skipif(not HAS_MAX, reason="Modular `max` package not installed")
def test_gpu_benchmarks_verify_and_diff_ptx_without_warnings(tmp_path: Path) -> None:
    p0_rep = verify_file(
        GPU_BENCH_DIR / "gpu_phase0_hints.mojo",
        cache_dir=tmp_path,
        target_accelerator="sm_80",
    )
    assert p0_rep.passes_policy(deny_warnings=True), p0_rep.format_text(deny_warnings=True)
    assert sum(1 for ob in p0_rep.obligations if ob.kind == "prove" and ob.status == "PROVEN") == 7
    assert p0_rep.proven_count >= 7
    assert p0_rep.warnings == []

    nn_diff = diff_verified(
        GPU_BENCH_DIR / "gpu_nn_kernels.mojo",
        cache_dir=tmp_path,
        target_accelerator="sm_80",
    )
    assert nn_diff.verification.passes_policy(deny_warnings=True), nn_diff.format_markdown()
    assert (
        sum(
            1
            for ob in nn_diff.verification.obligations
            if ob.kind == "prove" and ob.status == "PROVEN"
        )
        == 17
    )
    assert nn_diff.verification.proven_count >= 17
    assert nn_diff.verification.warnings == []
    by_name = {r.display_name: r for r in nn_diff.rows}
    for k in (
        "gpu_rmsnorm_kernel",
        "gpu_softmax_kernel",
        "gpu_rope_kernel",
        "gpu_matmul_kernel",
        "gpu_swiglu_kernel",
        "gpu_mha_qk_kernel",
    ):
        assert k in by_name
        assert by_name[k].verified_insns < by_name[k].base_insns
