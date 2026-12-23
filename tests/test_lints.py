"""Tests for compiler-hint hazard lints (`PURE_FN_ASSUME`) and strict CI policies."""

from __future__ import annotations

from pathlib import Path

from mover.cli import main as cli_main
from mover.lints import analyze_pure_fn_assumes
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import build_verified
from mover.prover import (
    AxiomRecord,
    EntrypointPrecondition,
    VerificationReport,
)

FIXTURES = Path(__file__).parent / "fixtures"

PURE_VS_IMPURE_IR = r"""
source_filename = "purity_sample.mojo"

define i64 @pure_div4(i64 %x) {
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  %q = sdiv i64 %x, 4
  ret i64 %q
}

define void @void_kernel(ptr %p, i64 %x) {
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  store i64 %x, ptr %p
  ret void
}

define i64 @impure_writer(ptr %p, i64 %x) {
  %ok = icmp sge i64 %x, 0
  call void @__mover_requires(i1 %ok)
  store i64 %x, ptr %p
  ret i64 %x
}
"""


def test_pure_fn_assume_warns_only_on_pure_value_returning_functions() -> None:
    mod = parse_llvm_ir(PURE_VS_IMPURE_IR)
    for fn in mod.functions.values():
        fn.is_user_defined = True

    pure_warns = analyze_pure_fn_assumes(mod.functions["pure_div4"])
    assert len(pure_warns) == 1
    assert pure_warns[0].code == "PURE_FN_ASSUME"
    assert "memory(none)" in pure_warns[0].reason

    assert analyze_pure_fn_assumes(mod.functions["void_kernel"]) == []
    assert analyze_pure_fn_assumes(mod.functions["impure_writer"]) == []


def test_strict_policy_helpers_catch_axioms_entrypoints_and_warnings() -> None:
    rep = VerificationReport(
        source_file="sample.mojo",
        axioms=[AxiomRecord(function="f", loc=None, reason="trusted")],
        entrypoint_preconditions=[EntrypointPrecondition(function="g", loc=None, requires_count=1)],
    )
    assert rep.ok
    assert rep.passes_policy()
    assert not rep.passes_policy(forbid_axioms=True)
    violations = rep.policy_violations(forbid_axioms=True)
    assert len(violations) == 2


def test_cli_strict_flags_on_zero_axiom_vs_axiom_fixtures(tmp_path: Path) -> None:
    # Zero-axiom void kernel passes BOTH --forbid-axioms and --deny-warnings!
    assert (
        cli_main(
            [
                "verify",
                str(FIXTURES / "valid_slice_disjoint.mojo"),
                "--forbid-axioms",
                "--deny-warnings",
            ]
        )
        == 0
    )

    # File with an explicit axiom fails --forbid-axioms and refuses to build!
    assert cli_main(["verify", str(FIXTURES / "valid_interproc.mojo"), "--forbid-axioms"]) == 1
    out_exe = tmp_path / "blocked_exe"
    rep = build_verified(
        FIXTURES / "valid_interproc.mojo",
        out_exe,
        cache_dir=tmp_path,
        forbid_axioms=True,
    )
    assert rep.ok
    assert not rep.passes_policy(forbid_axioms=True)
    assert not out_exe.exists()

    # Pure non-inlined helper triggers PURE_FN_ASSUME and fails --deny-warnings!
    assert cli_main(["verify", str(FIXTURES / "valid_interproc.mojo"), "--deny-warnings"]) == 1
