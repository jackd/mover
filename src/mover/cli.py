"""Command-line interface for `mover verify` and `mover build`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mover.diff import CodegenDiffReport, diff_verified
from mover.pipeline import MojoCompileError, build_verified, verify_file
from mover.prover import VerificationReport


def _report_to_dict(report: VerificationReport) -> dict[str, Any]:
    return {
        "source_file": report.source_file,
        "ok": report.ok,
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
                "status": ob.status,
                "detail": ob.detail,
                "counterexample": ob.counterexample,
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
                "function": w.function,
                "location": w.loc.format() if w.loc else None,
                "kind": w.kind,
                "reason": w.reason,
            }
            for w in report.warnings
        ],
    }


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
    p_diff.add_argument("--json", dest="as_json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "verify":
            report = verify_file(
                args.source,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                desugar_comments=args.comments,
            )
        elif args.command == "diff":
            diff_report: CodegenDiffReport = diff_verified(
                args.source,
                opt_level=args.opt_level,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                desugar_comments=args.comments,
            )
            if args.as_json:
                payload = _report_to_dict(diff_report.verification)
                payload["codegen_diff"] = [
                    {
                        "function": r.display_name,
                        "base_insns": r.base_insns,
                        "verified_insns": r.verified_insns,
                        "delta_pct": round(r.insn_delta_pct, 2),
                        "base_divs": r.base_divs,
                        "verified_divs": r.verified_divs,
                        "base_branches": r.base_branches,
                        "verified_branches": r.verified_branches,
                    }
                    for r in diff_report.rows
                ]
                print(json.dumps(payload, indent=2))
            else:
                print(diff_report.format_markdown())
            return 0 if diff_report.verification.ok else 1
        else:
            report = build_verified(
                args.source,
                args.output,
                emit=args.emit,
                opt_level=args.opt_level,
                include_dirs=args.includes,
                timeout_ms=args.timeout_ms,
                desugar_comments=args.comments,
            )
    except (FileNotFoundError, MojoCompileError) as exc:
        print(f"mover error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(_report_to_dict(report), indent=2))
    else:
        print(report.format_text())
        if args.command == "build" and report.ok:
            print(f"\nVerified build succeeded -> {args.output}")
        elif args.command == "build" and not report.ok:
            print("\nBuild aborted: refusing to emit unverified compiler hints.", file=sys.stderr)

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
