"""Command-line interface for `mover verify` and `mover build`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mover.audit import AuditReport, CommentsMode, audit_directory
from mover.diagnostics import read_source_line
from mover.diff import CodegenDiffReport, diff_verified
from mover.ir_lower import IRLoweringError, LoweringStats
from mover.multiversion import MultiVersionReport, multiversion_file
from mover.pipeline import (
    LowerReport,
    MojoCompileError,
    build_verified,
    lower_verified,
    suggest_file,
    verify_file,
)
from mover.prover import VerificationReport
from mover.suggest import SuggestReport
from mover.synth_swizzle import DTYPE_BYTES, synthesize_swizzle
from mover.tune import DEFAULT_TUNE_VARIANTS, TuneReport, tune_file


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, indent=2, allow_nan=False)


def _lowering_stats_to_dict(st: LoweringStats) -> dict[str, int]:
    return {
        "functions_lowered": st.functions_lowered,
        "param_ranges_added": st.param_ranges_added,
        "return_ranges_added": st.return_ranges_added,
        "param_aligns_added": st.param_aligns_added,
        "param_nonnulls_added": st.param_nonnulls_added,
        "mem_aligns_upgraded": st.mem_aligns_upgraded,
        "branches_folded": st.branches_folded,
        "pure_fn_assumes_stripped": st.pure_fn_assumes_stripped,
        "divergent_assumes_suppressed": st.divergent_assumes_suppressed,
        "uniform_assumes_emitted": st.uniform_assumes_emitted,
        "operand_bundles_emitted": st.operand_bundles_emitted,
        "div_rem_rewrites_applied": st.div_rem_rewrites_applied,
        "noalias_params_added": st.noalias_params_added,
        "alias_scopes_added": st.alias_scopes_added,
        "loop_unroll_hints_added": st.loop_unroll_hints_added,
        "fp_fast_math_added": st.fp_fast_math_added,
    }


def _report_to_dict(
    report: VerificationReport,
    *,
    forbid_axioms: bool = False,
    deny_warnings: bool = False,
) -> dict[str, Any]:
    violations = report.policy_violations(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings)
    return {
        "source_file": report.source_file,
        "ok": report.passes_policy(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings),
        "functions_checked": report.functions_checked,
        "summary": {
            "proven": report.proven_count,
            "failed": report.failed_count,
            "unknown": report.unknown_count,
        },
        "obligations": [
            {
                "kind": ob.kind,
                "function": ob.function,
                "location": ob.loc.format() if ob.loc else None,
                "loc": (
                    {"file": ob.loc.file, "line": ob.loc.line, "column": ob.loc.column}
                    if ob.loc is not None
                    else None
                ),
                "snippet": read_source_line(ob.loc),
                "status": ob.status,
                "detail": ob.detail,
                "counterexample": ob.counterexample,
                "callee_requires_location": (
                    {
                        "file": ob.callee_loc.file,
                        "line": ob.callee_loc.line,
                        "column": ob.callee_loc.column,
                    }
                    if ob.callee_loc is not None
                    else None
                ),
                "callee_snippet": ob.callee_snippet,
                "unknown_reason": ob.unknown_reason,
                "hint": ob.hint,
                "candidate_preconditions": [
                    {
                        "contract_mojo": c.contract_mojo,
                        "contract_comment": c.contract_comment,
                        "category": c.category,
                        "confidence": c.confidence,
                        "rationale": c.rationale,
                    }
                    for c in ob.candidate_preconditions
                ],
            }
            for ob in report.obligations
        ],
        "axioms": [
            {
                "function": ax.function,
                "location": ax.loc.format() if ax.loc else None,
                "reason": ax.reason,
            }
            for ax in report.axioms
        ],
        "entrypoint_preconditions": [
            {
                "function": ep.function,
                "location": ep.loc.format() if ep.loc else None,
                "requires_count": ep.requires_count,
            }
            for ep in report.entrypoint_preconditions
        ],
        "warnings": [
            {
                "code": w.code,
                "function": w.function,
                "location": w.loc.format() if w.loc else None,
                "kind": w.kind,
                "reason": w.reason,
            }
            for w in report.warnings
        ],
        "policy_violations": violations,
        "cache": report.cache_stats.to_dict(),
    }


def _add_cache_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the function-level incremental Z3 verification cache.",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for mover cache artifacts and Z3 cache (default: .mover-cache).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mover",
        description="Mojo Verifier: prove runtime contracts and emit sound compiler hints.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Verify runtime contracts in a Mojo file.")
    p_verify.add_argument("source", type=Path, help="Path to the .mojo source file.")
    p_verify.add_argument(
        "-I", "--include", dest="includes", type=Path, action="append", default=[]
    )
    p_verify.add_argument("--timeout-ms", type=int, default=5000)
    p_verify.add_argument(
        "--comments",
        action="store_true",
        help="Desugar `# @requires` / `# @ensures` / `# @axiom` comment contracts first.",
    )
    p_verify.add_argument(
        "--forbid-axioms",
        action="store_true",
        help="Fail verification if any trusted axiom or uncalled entrypoint precondition exists.",
    )
    p_verify.add_argument(
        "--deny-warnings",
        action="store_true",
        help="Fail verification if any compiler-hint hazard warning is emitted.",
    )
    p_verify.add_argument(
        "--target-accelerator",
        default=None,
        help="Target GPU/accelerator architecture (e.g. sm_80, sm_89, sm_90, gfx942).",
    )
    _add_cache_args(p_verify)
    p_verify.add_argument("--json", dest="as_json", action="store_true")

    p_build = sub.add_parser(
        "build",
        help="Verify contracts first, then compile with sound compiler hints (MOVER_MODE=assume).",
    )
    p_build.add_argument("source", type=Path, help="Path to the .mojo source file.")
    p_build.add_argument("-o", "--output", type=Path, required=True, help="Output artifact path.")
    p_build.add_argument("--emit", default="exe", help="Mojo --emit target (exe, asm, llvm, ...).")
    p_build.add_argument("-O", "--opt-level", type=int, default=3)
    p_build.add_argument("-I", "--include", dest="includes", type=Path, action="append", default=[])
    p_build.add_argument("--timeout-ms", type=int, default=5000)
    p_build.add_argument(
        "--comments",
        action="store_true",
        help="Desugar `# @requires` / `# @ensures` / `# @axiom` comment contracts first.",
    )
    p_build.add_argument(
        "--forbid-axioms",
        action="store_true",
        help="Refuse to build if any trusted axiom or uncalled entrypoint precondition exists.",
    )
    p_build.add_argument(
        "--deny-warnings",
        action="store_true",
        help="Refuse to build if any compiler-hint hazard warning is emitted.",
    )
    p_build.add_argument(
        "--target-accelerator",
        default=None,
        help="Target GPU/accelerator architecture (e.g. sm_80, sm_89, sm_90, gfx942).",
    )
    _add_cache_args(p_build)
    p_build.add_argument("--json", dest="as_json", action="store_true")

    p_diff = sub.add_parser(
        "diff",
        help="Verify contracts, then diff emitted assembly between MOVER_MODE=off and assume.",
    )
    p_diff.add_argument("source", type=Path, help="Path to the .mojo source file.")
    p_diff.add_argument("-O", "--opt-level", type=int, default=3)
    p_diff.add_argument("-I", "--include", dest="includes", type=Path, action="append", default=[])
    p_diff.add_argument("--timeout-ms", type=int, default=5000)
    p_diff.add_argument(
        "--comments",
        action="store_true",
        help="Desugar `# @requires` / `# @ensures` / `# @axiom` comment contracts first.",
    )
    p_diff.add_argument(
        "--forbid-axioms",
        action="store_true",
        help="Fail diff if any trusted axiom or uncalled entrypoint precondition exists.",
    )
    p_diff.add_argument(
        "--deny-warnings",
        action="store_true",
        help="Fail diff if any compiler-hint hazard warning is emitted.",
    )
    p_diff.add_argument(
        "--target-accelerator",
        default=None,
        help="Target GPU/accelerator architecture (e.g. sm_80, sm_89, sm_90, gfx942).",
    )
    p_diff.add_argument(
        "--lower",
        action="store_true",
        help="Include Phase 2A verified IR lowering in a 3-way Off -> Assume -> Lower diff.",
    )
    p_diff.add_argument(
        "--mcpu",
        default="native",
        help="Host target CPU for LLVM lowering/codegen (default: native; e.g. generic).",
    )
    p_diff.add_argument(
        "--loop-unroll",
        default="auto",
        help=(
            "LLVM loop unroll control for natural loops: auto, disable, or positive integer "
            "(e.g. 2, 4)."
        ),
    )
    _add_cache_args(p_diff)
    p_diff.add_argument("--json", dest="as_json", action="store_true")

    p_lower = sub.add_parser(
        "lower",
        help=(
            "Verify contracts, apply Phase 2A Z3-proven LLVM IR lowering, "
            "and emit native artifacts."
        ),
    )
    p_lower.add_argument("source", type=Path, help="Path to the .mojo source file.")
    p_lower.add_argument("-o", "--output", type=Path, required=True, help="Output artifact path.")
    p_lower.add_argument(
        "--emit",
        choices=("llvm", "asm", "object", "obj", "shared-lib", "exe"),
        default="llvm",
        help="Emit target: llvm, asm, object/obj, shared-lib, or exe.",
    )
    p_lower.add_argument("-O", "--opt-level", type=int, default=3)
    p_lower.add_argument("-I", "--include", dest="includes", type=Path, action="append", default=[])
    p_lower.add_argument("--timeout-ms", type=int, default=5000)
    p_lower.add_argument(
        "--comments",
        action="store_true",
        help="Desugar `# @requires` / `# @ensures` / `# @axiom` comment contracts first.",
    )
    p_lower.add_argument(
        "--forbid-axioms",
        action="store_true",
        help="Refuse to lower if any trusted axiom or uncalled entrypoint precondition exists.",
    )
    p_lower.add_argument(
        "--deny-warnings",
        action="store_true",
        help="Refuse to lower if any compiler-hint hazard warning is emitted.",
    )
    p_lower.add_argument(
        "--target-accelerator",
        default=None,
        help="Target GPU/accelerator architecture for NVPTX lowering (e.g. sm_75, sm_80, sm_90).",
    )
    p_lower.add_argument(
        "--mcpu",
        default="native",
        help="Host target CPU for LLVM lowering/codegen (default: native; e.g. generic).",
    )
    p_lower.add_argument(
        "--loop-unroll",
        default="auto",
        help=(
            "LLVM loop unroll control for natural loops: auto, disable, or positive integer "
            "(e.g. 2, 4)."
        ),
    )
    _add_cache_args(p_lower)
    p_lower.add_argument("--json", dest="as_json", action="store_true")

    p_suggest = sub.add_parser(
        "suggest",
        help="Read-only analysis proposing minimal contracts to unlock missed optimizations.",
    )
    p_suggest.add_argument("source", type=Path, help="Path to the .mojo source file.")
    p_suggest.add_argument(
        "-I", "--include", dest="includes", type=Path, action="append", default=[]
    )
    p_suggest.add_argument("--timeout-ms", type=int, default=5000)
    p_suggest.add_argument(
        "--comments",
        action="store_true",
        help="Desugar existing `# @...` comment contracts before scanning.",
    )
    p_suggest.add_argument(
        "--target-accelerator",
        default=None,
        help="Target GPU/accelerator architecture (e.g. sm_80, sm_89, sm_90, gfx942).",
    )
    p_suggest.add_argument(
        "--style",
        choices=("comments", "mojo"),
        default="comments",
        help="Output contract syntax style: comments (# @...) or mojo (default: comments).",
    )
    p_suggest.add_argument("--json", dest="as_json", action="store_true")

    p_audit = sub.add_parser(
        "audit",
        help="Read-only repo-wide verification, axiom audit, and top contract suggestions.",
    )
    p_audit.add_argument("path", type=Path, help="Path to a directory or .mojo file to audit.")
    p_audit.add_argument("-I", "--include", dest="includes", type=Path, action="append", default=[])
    p_audit.add_argument("--timeout-ms", type=int, default=5000)
    p_audit.add_argument(
        "--target-accelerator",
        default=None,
        help="Target GPU/accelerator architecture (e.g. sm_80, sm_90a, sm_100).",
    )
    comments_grp = p_audit.add_mutually_exclusive_group()
    comments_grp.add_argument(
        "--comments",
        action="store_true",
        help="Force `# @...` comment desugaring on all files.",
    )
    comments_grp.add_argument(
        "--no-auto-comments",
        action="store_true",
        help="Disable auto-detection of `# @...` comments.",
    )
    p_audit.add_argument(
        "--forbid-axioms",
        action="store_true",
        help="Fail audit if any file has trusted axioms or uncalled entrypoint preconditions.",
    )
    p_audit.add_argument(
        "--deny-warnings",
        action="store_true",
        help="Fail audit if any file emits compiler-hint hazard warnings.",
    )
    p_audit.add_argument(
        "--top",
        type=int,
        default=10,
        help="Maximum top contract suggestions to report (default: 10).",
    )
    p_audit.add_argument(
        "--no-suggest",
        action="store_true",
        help="Skip contract discovery suggestions.",
    )
    p_audit.add_argument(
        "--ptx",
        action="store_true",
        help=(
            "Compile GPU PTX sidecars and report PTX optimization opportunities "
            "(requires --target-accelerator)."
        ),
    )
    p_audit.add_argument(
        "--include-imports",
        action="store_true",
        help="Also audit imported module functions (with 500 KB sidecar IR safety cap).",
    )
    p_audit.add_argument(
        "--filter-module",
        dest="filter_modules",
        action="append",
        default=[],
        help=(
            "Filter audited VIR functions and PTX opportunities by module/symbol "
            "pattern (repeatable)."
        ),
    )
    p_audit.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "markdown"),
        default="text",
        help=(
            "Human-readable output format when --json is not set: text or markdown (default: text)."
        ),
    )
    p_audit.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Write the Markdown audit report to this file path.",
    )
    _add_cache_args(p_audit)
    p_audit.add_argument("--json", dest="as_json", action="store_true")

    p_swizzle = sub.add_parser(
        "synth-swizzle",
        help="Synthesize and Z3-verify a bank-conflict-free shared-memory swizzle/padding layout.",
    )
    p_swizzle.add_argument("--rows", type=int, required=True, help="Tile rows (positive int).")
    p_swizzle.add_argument("--cols", type=int, required=True, help="Tile columns (positive int).")
    p_swizzle.add_argument(
        "--dtype",
        choices=tuple(sorted(DTYPE_BYTES.keys())),
        required=True,
        help="Element dtype.",
    )
    p_swizzle.add_argument(
        "--width", type=int, required=True, help="Vector width in elements (positive int)."
    )
    p_swizzle.add_argument(
        "--access",
        choices=("row", "col", "row_col"),
        default="row_col",
        help="Memory access pattern to verify (default: row_col).",
    )
    p_swizzle.add_argument(
        "--num-banks", type=int, default=32, help="Shared-memory bank count (default: 32)."
    )
    p_swizzle.add_argument(
        "--warp-size", type=int, default=32, help="Warp/wavefront size (default: 32)."
    )
    p_swizzle.add_argument(
        "--align-bytes",
        type=int,
        default=16,
        help="Required alignment in bytes (default: 16).",
    )
    p_swizzle.add_argument("--timeout-ms", type=int, default=2000)
    p_swizzle.add_argument("--json", dest="as_json", action="store_true")

    p_mv = sub.add_parser(
        "multiversion",
        help="Synthesize a pure-Mojo runtime-guarded fast-path multi-versioned kernel.",
    )
    p_mv.add_argument("source", type=Path, help="Path to the .mojo source file.")
    p_mv.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path for the synthesized multi-versioned .mojo file.",
    )
    p_mv.add_argument(
        "--target-accelerator",
        default=None,
        help="Target GPU/accelerator architecture (e.g. sm_80, sm_89, sm_90, gfx942).",
    )
    p_mv.add_argument(
        "--comments",
        action="store_true",
        help="Desugar `# @...` comment contracts during initial suggestion pass.",
    )
    p_mv.add_argument("-I", "--include", dest="includes", type=Path, action="append", default=[])
    p_mv.add_argument("--timeout-ms", type=int, default=5000)
    p_mv.add_argument(
        "--dispatch",
        choices=("device", "host"),
        default="device",
        help=(
            "Multi-version dispatch mode: 'device' (in-kernel if/else, default) or "
            "'host' (split <kernel>_aligned/<kernel>_fallback with hoisted host enqueue guard)."
        ),
    )
    p_mv.add_argument(
        "--dry-run",
        action="store_true",
        help="Synthesize and verify without writing `-o` output file.",
    )
    _add_cache_args(p_mv)
    p_mv.add_argument("--json", dest="as_json", action="store_true")

    p_tune = sub.add_parser(
        "tune",
        help="Single-verify multi-variant Pareto GPU auto-tuner.",
    )
    p_tune.add_argument("source", type=Path, help="Path to the .mojo source file.")
    p_tune.add_argument(
        "--target-accelerator",
        default=None,
        help="Target GPU/accelerator architecture (e.g. sm_75, sm_80, sm_89, gfx942).",
    )
    p_tune.add_argument(
        "--comments",
        action="store_true",
        help="Desugar `# @...` comment contracts first.",
    )
    p_tune.add_argument(
        "--variants",
        default=None,
        help=(
            "Comma-separated subset of variants to evaluate "
            f"(default: {','.join(DEFAULT_TUNE_VARIANTS)})."
        ),
    )
    p_tune.add_argument("-O", "--opt-level", type=int, choices=[0, 1, 2, 3], default=3)
    p_tune.add_argument("-I", "--include", dest="includes", type=Path, action="append", default=[])
    p_tune.add_argument("--timeout-ms", type=int, default=5000)
    p_tune.add_argument(
        "--forbid-axioms",
        action="store_true",
        help="Fail tuning if any trusted axiom or uncalled entrypoint precondition exists.",
    )
    p_tune.add_argument(
        "--deny-warnings",
        action="store_true",
        help="Fail tuning if any compiler-hint hazard warning is emitted.",
    )
    p_tune.add_argument(
        "--bench",
        action="store_true",
        help=(
            "Enable empirical GPU micro-benchmarking (requires --bench-cmd, "
            "--bench-results, or a local CUDA benchmark harness)."
        ),
    )
    p_tune.add_argument(
        "--bench-cmd",
        type=str,
        default=None,
        help=(
            "External benchmark command to run against staged variants "
            "(receives MOVER_TUNE_MANIFEST env var and optional {manifest} placeholder)."
        ),
    )
    p_tune.add_argument(
        "--bench-results",
        type=Path,
        default=None,
        help="Path to pre-measured empirical variant timing JSON file.",
    )
    p_tune.add_argument(
        "--emit-variants-dir",
        type=Path,
        default=None,
        help="Directory to export verified variant PTX/cubin artifacts and manifest.json.",
    )
    p_tune.add_argument(
        "--max-abs-diff-tol",
        type=float,
        default=0.0,
        help="Maximum allowed abs diff vs reference for empirical parity gate (default: 0.0).",
    )
    _add_cache_args(p_tune)
    p_tune.add_argument("--json", dest="as_json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "verify":
            report = verify_file(
                args.source,
                cache_dir=args.cache_dir,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                desugar_comments=args.comments,
                target_accelerator=args.target_accelerator,
                use_cache=not args.no_cache,
            )
        elif args.command == "diff":
            diff_report: CodegenDiffReport = diff_verified(
                args.source,
                opt_level=args.opt_level,
                cache_dir=args.cache_dir,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                desugar_comments=args.comments,
                target_accelerator=args.target_accelerator,
                include_lower=args.lower,
                forbid_axioms=args.forbid_axioms,
                deny_warnings=args.deny_warnings,
                mcpu=args.mcpu,
                loop_unroll=args.loop_unroll,
                use_cache=not args.no_cache,
            )
            passed = diff_report.verification.passes_policy(
                forbid_axioms=args.forbid_axioms,
                deny_warnings=args.deny_warnings,
            )
            if args.as_json:
                payload = _report_to_dict(
                    diff_report.verification,
                    forbid_axioms=args.forbid_axioms,
                    deny_warnings=args.deny_warnings,
                )
                diff_rows: list[dict[str, Any]] = []
                for r in diff_report.rows:
                    row_dict: dict[str, Any] = {
                        "function": r.display_name,
                        "insns_off": r.base_insns,
                        "insns_verified": r.verified_insns,
                        "div_insns_off": r.base_divs,
                        "div_insns_verified": r.verified_divs,
                        "branch_insns_off": r.base_branches,
                        "branch_insns_verified": r.verified_branches,
                        "call_insns_off": r.base_calls,
                        "call_insns_verified": r.verified_calls,
                        "v4_mem_insns_off": r.base_v4_mem,
                        "v4_mem_insns_verified": r.verified_v4_mem,
                        "byte_mem_insns_off": r.base_byte_mem,
                        "byte_mem_insns_verified": r.verified_byte_mem,
                        "delta_pct": round(r.insn_delta_pct, 2),
                        "base_insns": r.base_insns,
                        "verified_insns": r.verified_insns,
                        "base_divs": r.base_divs,
                        "verified_divs": r.verified_divs,
                        "base_branches": r.base_branches,
                        "verified_branches": r.verified_branches,
                    }
                    if r.lower_insns is not None:
                        row_dict.update(
                            {
                                "insns_lower": r.lower_insns,
                                "div_insns_lower": r.lower_divs,
                                "branch_insns_lower": r.lower_branches,
                                "call_insns_lower": r.lower_calls,
                                "v4_mem_insns_lower": r.lower_v4_mem,
                                "byte_mem_insns_lower": r.lower_byte_mem,
                            }
                        )
                    diff_rows.append(row_dict)
                payload["codegen_diff"] = diff_rows
                if diff_report.lower_stats is not None:
                    payload["lower_stats"] = _lowering_stats_to_dict(diff_report.lower_stats)
                print(_json_dumps(payload))
            else:
                print(diff_report.format_markdown())
                for v in diff_report.verification.policy_violations(
                    forbid_axioms=args.forbid_axioms,
                    deny_warnings=args.deny_warnings,
                ):
                    print(f"  [POLICY] {v}")
            return 0 if passed else 1
        elif args.command == "lower":
            lower_report: LowerReport = lower_verified(
                args.source,
                args.output,
                emit=args.emit,
                opt_level=args.opt_level,
                cache_dir=args.cache_dir,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                desugar_comments=args.comments,
                forbid_axioms=args.forbid_axioms,
                deny_warnings=args.deny_warnings,
                target_accelerator=args.target_accelerator,
                mcpu=args.mcpu,
                loop_unroll=args.loop_unroll,
                use_cache=not args.no_cache,
            )
            passed = lower_report.verification.passes_policy(
                forbid_axioms=args.forbid_axioms,
                deny_warnings=args.deny_warnings,
            )
            st = lower_report.stats
            emit_mode = "object" if args.emit == "obj" else args.emit
            stats_dict = _lowering_stats_to_dict(st)
            if args.as_json:
                payload = _report_to_dict(
                    lower_report.verification,
                    forbid_axioms=args.forbid_axioms,
                    deny_warnings=args.deny_warnings,
                )
                payload["emit"] = emit_mode
                payload["output"] = str(args.output) if lower_report.output_paths else None
                payload["stats"] = stats_dict
                payload["lowering"] = {
                    **stats_dict,
                    "outputs": [str(p) for p in lower_report.output_paths],
                }
                print(_json_dumps(payload))
            else:
                print(
                    lower_report.verification.format_text(
                        forbid_axioms=args.forbid_axioms,
                        deny_warnings=args.deny_warnings,
                    )
                )
                if passed:
                    print(
                        "\nPhase 2A Verified IR Lowering Summary:\n"
                        f"  Functions lowered: {st.functions_lowered} | "
                        f"Param/ret ranges: {st.param_ranges_added}/{st.return_ranges_added} | "
                        f"Param align/nonnull/noalias: "
                        f"{st.param_aligns_added}/{st.param_nonnulls_added}/{st.noalias_params_added}\n"
                        f"  Mem align upgrades: {st.mem_aligns_upgraded} | "
                        f"Branches folded: {st.branches_folded} | "
                        f"Div/rem rewrites: {st.div_rem_rewrites_applied} | "
                        f"Alias scopes: {st.alias_scopes_added}\n"
                        f"  Pure assumes stripped: {st.pure_fn_assumes_stripped} | "
                        f"Divergent suppressed: {st.divergent_assumes_suppressed} | "
                        f"Loop unroll hints: {st.loop_unroll_hints_added} | "
                        f"FP fast-math flags: {st.fp_fast_math_added}\n"
                        f"  Outputs: {', '.join(str(p) for p in lower_report.output_paths)}"
                    )
                else:
                    print(
                        "\nLowering aborted: refusing to rewrite IR due to policy/proof failure.",
                        file=sys.stderr,
                    )
            return 0 if passed else 1
        elif args.command == "suggest":
            suggest_report: SuggestReport = suggest_file(
                args.source,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                target_accelerator=args.target_accelerator,
                desugar_comments=args.comments,
            )
            if args.as_json:
                print(_json_dumps(suggest_report.to_dict()))
            else:
                print(suggest_report.format_text(style=args.style))
            return 0
        elif args.command == "audit":
            if args.top < 0:
                raise ValueError("--top must be >= 0")
            comments_mode: CommentsMode = (
                "on" if args.comments else ("off" if args.no_auto_comments else "auto")
            )
            audit_report: AuditReport = audit_directory(
                args.path,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                target_accelerator=args.target_accelerator,
                comments_mode=comments_mode,
                forbid_axioms=args.forbid_axioms,
                deny_warnings=args.deny_warnings,
                top=args.top,
                include_suggest=not args.no_suggest,
                use_cache=not args.no_cache,
                cache_dir=args.cache_dir,
                ptx_scan=args.ptx,
                include_imports=args.include_imports,
                filter_modules=args.filter_modules or None,
            )
            if args.output_md is not None:
                if args.output_md.exists() and args.output_md.is_dir():
                    raise ValueError(f"--output-md path is a directory: {args.output_md}")
                args.output_md.parent.mkdir(parents=True, exist_ok=True)
                args.output_md.write_text(
                    audit_report.format_markdown() + "\n",
                    encoding="utf-8",
                )
            if args.as_json:
                print(_json_dumps(audit_report.to_dict()))
            elif args.output_format == "markdown":
                print(audit_report.format_markdown())
            else:
                print(audit_report.format_text())
            return 0 if audit_report.ok else 1
        elif args.command == "synth-swizzle":
            swz_result = synthesize_swizzle(
                rows=args.rows,
                cols=args.cols,
                dtype=args.dtype,
                width=args.width,
                access=args.access,
                num_banks=args.num_banks,
                warp_size=args.warp_size,
                align_bytes=args.align_bytes,
                timeout_ms=args.timeout_ms,
            )
            if args.as_json:
                print(_json_dumps(swz_result.to_dict()))
            else:
                print(swz_result.format_text())
            return 0 if swz_result.ok else 1
        elif args.command == "multiversion":
            mv_report: MultiVersionReport = multiversion_file(
                args.source,
                output=args.output,
                target_accelerator=args.target_accelerator,
                desugar_comments=args.comments,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                dry_run=args.dry_run,
                use_cache=not args.no_cache,
                cache_dir=args.cache_dir,
                dispatch=args.dispatch,
            )
            if args.as_json:
                v_dict = (
                    _report_to_dict(
                        mv_report.verification,
                        forbid_axioms=True,
                        deny_warnings=True,
                    )
                    if mv_report.verification is not None
                    else None
                )
                print(_json_dumps(mv_report.to_dict(verification_dict=v_dict)))
            else:
                print(mv_report.format_text())
            return 0 if mv_report.ok else 1
        elif args.command == "tune":
            tune_report: TuneReport = tune_file(
                args.source,
                target_accelerator=args.target_accelerator,
                variants=args.variants,
                opt_level=args.opt_level,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                desugar_comments=args.comments,
                forbid_axioms=args.forbid_axioms,
                deny_warnings=args.deny_warnings,
                use_cache=not args.no_cache,
                cache_dir=args.cache_dir,
                bench=args.bench,
                bench_cmd=args.bench_cmd,
                bench_results=args.bench_results,
                emit_variants_dir=args.emit_variants_dir,
                max_abs_diff_tol=args.max_abs_diff_tol,
            )
            if args.as_json:
                payload = _report_to_dict(
                    tune_report.verification,
                    forbid_axioms=args.forbid_axioms,
                    deny_warnings=args.deny_warnings,
                )
                payload.update(tune_report.to_dict())
                print(_json_dumps(payload))
            else:
                print(
                    tune_report.format_text(
                        forbid_axioms=args.forbid_axioms,
                        deny_warnings=args.deny_warnings,
                    )
                )
            return 0 if tune_report.ok else 1
        else:
            report = build_verified(
                args.source,
                args.output,
                emit=args.emit,
                opt_level=args.opt_level,
                cache_dir=args.cache_dir,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                desugar_comments=args.comments,
                forbid_axioms=args.forbid_axioms,
                deny_warnings=args.deny_warnings,
                target_accelerator=args.target_accelerator,
                use_cache=not args.no_cache,
            )
    except (OSError, MojoCompileError, IRLoweringError, ValueError) as exc:
        if getattr(args, "as_json", False):
            print(
                _json_dumps(
                    {
                        "ok": False,
                        "passed": False,
                        "error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        },
                    }
                )
            )
        else:
            print(f"mover error: {exc}", file=sys.stderr)
        return 2

    passed = report.passes_policy(
        forbid_axioms=args.forbid_axioms,
        deny_warnings=args.deny_warnings,
    )
    if args.as_json:
        print(
            _json_dumps(
                _report_to_dict(
                    report,
                    forbid_axioms=args.forbid_axioms,
                    deny_warnings=args.deny_warnings,
                )
            )
        )
    else:
        print(
            report.format_text(
                forbid_axioms=args.forbid_axioms,
                deny_warnings=args.deny_warnings,
            )
        )
        if args.command == "build" and passed:
            print(f"\nVerified build succeeded -> {args.output}")
        elif args.command == "build" and not passed:
            print(
                "\nBuild aborted: refusing to emit compiler hints due to policy/proof failure.",
                file=sys.stderr,
            )

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
