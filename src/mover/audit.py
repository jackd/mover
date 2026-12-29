"""Repo-wide read-only verification, axiom audit, and top contract suggestions (Phase 5 F28).

`mover audit <path>` discovers all `.mojo` files under `<path>` (skipping VCS,
virtualenvs, build/cache directories, and `*.desugared.mojo` artifacts), compiles
each file once into an isolated temporary directory, runs Z3 verification (sharing
the incremental Z3 cache across files) and contract discovery in a single pass,
and aggregates an actionable human- and agent-readable report without ever writing
into the target repository.
"""

from __future__ import annotations

import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mover.cache import VerificationCache
from mover.desugar import find_unparsed_comment_directives
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import (
    MojoCompileError,
    _append_unparsed_comment_warnings,
    _merge_sidecar_vir,
    _prepare_source,
    _remap_vir_module_locs,
    _sidecar_ll_paths,
    _with_orig_source_include,
    emit_verify_llvm,
)
from mover.prover import verify_module
from mover.suggest import suggest_contracts_for_module

__all__ = [
    "AuditFileResult",
    "AuditReport",
    "AuditSuggestionItem",
    "CommentsMode",
    "audit_directory",
    "audit_file",
    "discover_mojo_files",
]

CommentsMode = Literal["auto", "on", "off"]

_AUDIT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        ".mover-cache",
        "tmp",
        "out",
        ".agents",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "__pycache__",
        ".pixi",
        ".magic",
        "external",
        "node_modules",
        "build",
        "dist",
    }
)

_IMPACT_RANK: dict[str, int] = {"high": 0, "medium": 1, "low": 2}
_CATEGORY_RANK: dict[str, int] = {
    "alignment": 0,
    "div_rem": 1,
    "loop_bounds": 2,
    "aliasing": 3,
    "float_math": 4,
}


def discover_mojo_files(root: Path) -> list[Path]:
    """Deterministically discover `.mojo` files under `root` without mutating disk."""
    root_abs = root.resolve()
    if not root_abs.exists():
        raise FileNotFoundError(f"Audit target path not found: {root_abs}")
    if root_abs.is_file():
        if root_abs.suffix == ".mojo" and not root_abs.name.endswith(".desugared.mojo"):
            return [root_abs]
        return []

    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_abs):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _AUDIT_SKIP_DIRS and not d.startswith("bazel-")
        )
        for fname in sorted(filenames):
            if fname.endswith(".mojo") and not fname.endswith(".desugared.mojo"):
                found.append(Path(dirpath) / fname)

    found.sort(key=lambda p: p.relative_to(root_abs).as_posix())
    return found


@dataclass(frozen=True)
class AuditSuggestionItem:
    """Single ranked contract discovery suggestion attributed to a file."""

    file: str
    category: str
    impact: str
    function: str
    line: int | None
    ir_line: int
    contract_comment: str
    contract_mojo: str
    reason: str
    expected_unlock: str
    trust_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "category": self.category,
            "impact": self.impact,
            "function": self.function,
            "line": self.line,
            "ir_line": self.ir_line,
            "contract_comment": self.contract_comment,
            "contract_mojo": self.contract_mojo,
            "reason": self.reason,
            "expected_unlock": self.expected_unlock,
            "trust_note": self.trust_note,
        }


@dataclass
class AuditFileResult:
    """Per-file verification, axiom, and suggestion summary."""

    path: str
    status: Literal["passed", "failed", "error"]
    comments_desugared: bool
    functions_checked: int = 0
    proven: int = 0
    failed: int = 0
    unknown: int = 0
    axioms: list[dict[str, Any]] = field(default_factory=list)
    entrypoint_preconditions: int = 0
    warnings: int = 0
    policy_violations: list[str] = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    error: dict[str, str] | None = None
    suggestions: list[AuditSuggestionItem] = field(default_factory=list)


@dataclass
class AuditReport:
    """Aggregated repo-wide audit report."""

    root: str
    files: list[AuditFileResult] = field(default_factory=list)
    top_limit: int = 10
    cache_enabled: bool = True
    cache_hits: int = 0
    cache_misses: int = 0

    @property
    def files_scanned(self) -> int:
        return len(self.files)

    @property
    def files_passed(self) -> int:
        return sum(1 for f in self.files if f.status == "passed")

    @property
    def files_failed(self) -> int:
        return sum(1 for f in self.files if f.status == "failed")

    @property
    def files_errored(self) -> int:
        return sum(1 for f in self.files if f.status == "error")

    @property
    def ok(self) -> bool:
        return self.files_scanned > 0 and self.files_failed == 0 and self.files_errored == 0

    @property
    def functions_checked(self) -> int:
        return sum(f.functions_checked for f in self.files)

    @property
    def axioms_total(self) -> int:
        return sum(len(f.axioms) for f in self.files)

    @property
    def entrypoint_preconditions_total(self) -> int:
        return sum(f.entrypoint_preconditions for f in self.files)

    @property
    def warnings_total(self) -> int:
        return sum(f.warnings for f in self.files)

    @property
    def axioms_by_file(self) -> dict[str, list[dict[str, Any]]]:
        return {f.path: list(f.axioms) for f in self.files if f.axioms}

    @property
    def top_suggestions(self) -> list[AuditSuggestionItem]:
        all_sugs: list[AuditSuggestionItem] = []
        for f in self.files:
            all_sugs.extend(f.suggestions)
        all_sugs.sort(
            key=lambda s: (
                _IMPACT_RANK.get(s.impact, 9),
                _CATEGORY_RANK.get(s.category, 9),
                s.file,
                s.line if s.line is not None else 10**9,
                s.function,
                s.contract_mojo,
            )
        )
        return all_sugs[: max(0, self.top_limit)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "ok": self.ok,
            "files_scanned": self.files_scanned,
            "files_passed": self.files_passed,
            "files_failed": self.files_failed,
            "files_errored": self.files_errored,
            "functions_checked": self.functions_checked,
            "obligations": {
                "proven": sum(f.proven for f in self.files),
                "failed": sum(f.failed for f in self.files),
                "unknown": sum(f.unknown for f in self.files),
            },
            "axioms_total": self.axioms_total,
            "entrypoint_preconditions_total": self.entrypoint_preconditions_total,
            "warnings_total": self.warnings_total,
            "cache": {
                "enabled": self.cache_enabled,
                "hits": self.cache_hits,
                "misses": self.cache_misses,
            },
            "files": [
                {
                    "path": f.path,
                    "status": f.status,
                    "comments_desugared": f.comments_desugared,
                    "functions_checked": f.functions_checked,
                    "obligations": {
                        "proven": f.proven,
                        "failed": f.failed,
                        "unknown": f.unknown,
                    },
                    "axioms": len(f.axioms),
                    "entrypoint_preconditions": f.entrypoint_preconditions,
                    "warnings": f.warnings,
                    "policy_violations": list(f.policy_violations),
                    "error": f.error,
                }
                for f in self.files
            ],
            "axioms_by_file": self.axioms_by_file,
            "top_suggestions": [s.to_dict() for s in self.top_suggestions],
        }

    def format_text(self) -> str:
        lines: list[str] = [f"mover audit: {self.root}"]
        proven = sum(f.proven for f in self.files)
        failed = sum(f.failed for f in self.files)
        unknown = sum(f.unknown for f in self.files)
        lines.append(
            f"Files: {self.files_scanned} scanned ({self.files_passed} passed, "
            f"{self.files_failed} failed, {self.files_errored} errored)"
        )
        lines.append(
            f"Obligations: {proven} proven, {failed} failed, {unknown} unknown | "
            f"Axioms: {self.axioms_total} | Entrypoint preconditions: "
            f"{self.entrypoint_preconditions_total} | Warnings: {self.warnings_total}"
        )
        if self.cache_enabled:
            lines.append(f"Z3 cache: {self.cache_hits} hit(s), {self.cache_misses} miss(es)")
        else:
            lines.append("Z3 cache: disabled")

        if self.files:
            lines.append("")
            lines.append("Per-file summary:")
            for f in self.files:
                tag = f.status.upper()
                mode = "comments" if f.comments_desugared else "mojo"
                if f.error is not None:
                    lines.append(
                        f"  [{tag}] {f.path} ({mode}): {f.error['type']}: {f.error['message']}"
                    )
                else:
                    lines.append(
                        f"  [{tag}] {f.path} ({mode}): "
                        f"{f.proven} proven, {f.failed} failed, {f.unknown} unknown, "
                        f"{len(f.axioms)} axiom(s), {f.warnings} warning(s)"
                    )
                    for pv in f.policy_violations:
                        lines.append(f"      policy: {pv}")

        ax_map = self.axioms_by_file
        if ax_map:
            lines.append("")
            lines.append("Axioms by file:")
            for fpath, ax_list in ax_map.items():
                lines.append(f"  {fpath} ({len(ax_list)}):")
                for ax in ax_list:
                    loc_s = f" at {ax['location']}" if ax.get("location") else ""
                    lines.append(f"    - {ax['function']}{loc_s}: {ax['reason']}")

        sugs = self.top_suggestions
        if sugs:
            lines.append("")
            lines.append(f"Top contract suggestions (showing {len(sugs)}):")
            for s in sugs:
                loc_s = f":{s.line}" if s.line is not None else ""
                lines.append(
                    f"  [{s.impact.upper()}/{s.category}] {s.file}{loc_s} ({s.function}): "
                    f"{s.contract_comment} — {s.expected_unlock}"
                )

        verdict = "PASS" if self.ok else "FAIL"
        lines.append("")
        lines.append(f"Audit result: {verdict}")
        return "\n".join(lines)


def audit_file(
    source: Path,
    *,
    display_path: str | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    target_accelerator: str | None = None,
    comments_mode: CommentsMode = "auto",
    forbid_axioms: bool = False,
    deny_warnings: bool = False,
    include_suggest: bool = True,
    cache: VerificationCache | None = None,
    _z3_lock: threading.Lock | None = None,
) -> AuditFileResult:
    """Compile, verify, and (optionally) suggest contracts for a single `.mojo` file."""
    src_abs = source.resolve()
    rel_path = display_path if display_path is not None else src_abs.name

    desugar_comments = False
    try:
        if comments_mode == "on":
            desugar_comments = True
        elif comments_mode == "off":
            desugar_comments = False
        else:
            source_text = src_abs.read_text(encoding="utf-8")
            desugar_comments = bool(find_unparsed_comment_directives(source_text))

        with tempfile.TemporaryDirectory(prefix="mover_audit_") as tmp_str:
            tmp_dir = Path(tmp_str)
            compile_src, desugar_res = _prepare_source(
                src_abs, desugar_comments=desugar_comments, cache_dir=tmp_dir
            )
            eff_inc_dirs = _with_orig_source_include(src_abs, compile_src, include_dirs)
            ll_path = emit_verify_llvm(
                compile_src,
                cache_dir=tmp_dir,
                include_dirs=eff_inc_dirs,
                mojo_bin=mojo_bin,
                target_accelerator=target_accelerator,
                import_root_dir=src_abs.parent,
            )
            target_src_str = str(compile_src.resolve())
            ir_text = ll_path.read_text(encoding="utf-8")
            vir_module = parse_llvm_ir(ir_text, target_source=target_src_str)
            for sidecar in _sidecar_ll_paths(ll_path):
                side_mod = parse_llvm_ir(
                    sidecar.read_text(encoding="utf-8"), target_source=target_src_str
                )
                _merge_sidecar_vir(vir_module, side_mod)

            # Remap VIR locations back to `orig_source` BEFORE `verify_module` so
            # Z3 cache keys remain stable across temporary compilation directories.
            if desugar_res is not None:
                _remap_vir_module_locs(
                    vir_module,
                    orig_source=src_abs,
                    shadow_source=compile_src,
                    desugar=desugar_res,
                )

            def _run_verify_and_suggest() -> tuple[Any, list[AuditSuggestionItem]]:
                vr = verify_module(
                    vir_module,
                    timeout_ms=timeout_ms,
                    collect_facts=include_suggest,
                    cache=cache,
                )
                if desugar_res is None:
                    _append_unparsed_comment_warnings(vr, src_abs)

                sug_items: list[AuditSuggestionItem] = []
                if include_suggest:
                    sug_report = suggest_contracts_for_module(
                        vir_module,
                        source_file=str(src_abs),
                        timeout_ms=timeout_ms,
                        report=vr,
                    )
                    for s in sug_report.suggestions:
                        sug_items.append(
                            AuditSuggestionItem(
                                file=rel_path,
                                category=s.category,
                                impact=s.impact,
                                function=s.function,
                                line=s.loc.line if s.loc is not None else None,
                                ir_line=s.ir_line,
                                contract_comment=s.contract_comment,
                                contract_mojo=s.contract_mojo,
                                reason=s.reason,
                                expected_unlock=s.expected_unlock,
                                trust_note=s.trust_note,
                            )
                        )
                return vr, sug_items

            if _z3_lock is not None:
                with _z3_lock:
                    v_report, sugs = _run_verify_and_suggest()
            else:
                v_report, sugs = _run_verify_and_suggest()

        violations = v_report.policy_violations(
            forbid_axioms=forbid_axioms, deny_warnings=deny_warnings
        )
        passed = v_report.passes_policy(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings)
        axioms_list = [
            {
                "function": ax.function,
                "location": ax.loc.format() if ax.loc is not None else None,
                "reason": ax.reason,
            }
            for ax in v_report.axioms
        ]
        return AuditFileResult(
            path=rel_path,
            status="passed" if passed else "failed",
            comments_desugared=desugar_comments,
            functions_checked=len(v_report.functions_checked),
            proven=v_report.proven_count,
            failed=v_report.failed_count,
            unknown=v_report.unknown_count,
            axioms=axioms_list,
            entrypoint_preconditions=len(v_report.entrypoint_preconditions),
            warnings=len(v_report.warnings),
            policy_violations=violations,
            cache_hits=v_report.cache_stats.hits,
            cache_misses=v_report.cache_stats.misses,
            error=None,
            suggestions=sugs,
        )
    except (MojoCompileError, ValueError, FileNotFoundError, OSError) as exc:
        return AuditFileResult(
            path=rel_path,
            status="error",
            comments_desugared=desugar_comments,
            error={"type": type(exc).__name__, "message": str(exc)},
        )


def audit_directory(
    path: Path,
    *,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    target_accelerator: str | None = None,
    comments_mode: CommentsMode = "auto",
    forbid_axioms: bool = False,
    deny_warnings: bool = False,
    top: int = 10,
    include_suggest: bool = True,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> AuditReport:
    """Audit all discovered `.mojo` files under `path` (or a single `.mojo` file)."""
    if top < 0:
        raise ValueError("--top must be >= 0")

    root_abs = path.resolve()
    files = discover_mojo_files(root_abs)
    z3_cache = VerificationCache(cache_dir) if use_cache else None

    results: list[AuditFileResult] = []
    total_hits = 0
    total_misses = 0

    def _audit_one(fpath: Path, lock: threading.Lock | None) -> AuditFileResult:
        disp = fpath.relative_to(root_abs).as_posix() if root_abs.is_dir() else fpath.name
        return audit_file(
            fpath,
            display_path=disp,
            include_dirs=include_dirs,
            mojo_bin=mojo_bin,
            timeout_ms=timeout_ms,
            target_accelerator=target_accelerator,
            comments_mode=comments_mode,
            forbid_axioms=forbid_axioms,
            deny_warnings=deny_warnings,
            include_suggest=include_suggest,
            cache=z3_cache,
            _z3_lock=lock,
        )

    if len(files) > 1:
        z3_lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=min(3, len(files))) as pool:
            results = list(pool.map(lambda fp: _audit_one(fp, z3_lock), files))
    elif files:
        results = [_audit_one(files[0], None)]

    for res in results:
        total_hits += res.cache_hits
        total_misses += res.cache_misses

    return AuditReport(
        root=str(root_abs),
        files=results,
        top_limit=top,
        cache_enabled=use_cache,
        cache_hits=total_hits,
        cache_misses=total_misses,
    )
