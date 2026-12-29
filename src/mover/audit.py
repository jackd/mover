"""Repo-wide read-only verification, axiom audit, and top contract suggestions (Phase 5 F28).

`mover audit <path>` discovers all `.mojo` files under `<path>` (skipping VCS,
virtualenvs, build/cache directories, and `*.desugared.mojo` artifacts), compiles
each file once into an isolated temporary directory, runs Z3 verification (sharing
the incremental Z3 cache across files) and contract discovery in a single pass,
and aggregates an actionable human- and agent-readable report without ever writing
into the target repository.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from mover.cache import VerificationCache
from mover.desugar import find_unparsed_comment_directives
from mover.ir_lower import validate_mcpu
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import (
    MojoCompileError,
    _append_unparsed_comment_warnings,
    _merge_sidecar_vir,
    _prepare_source,
    _remap_vir_module_locs,
    _sidecar_ll_paths,
    _with_orig_source_include,
    default_mojo_include_dir,
    emit_verify_llvm,
    find_mojo_binary,
)
from mover.prover import verify_module
from mover.ptx_scanner import PTXKernelOpportunity, PTXMetrics, scan_ptx_texts
from mover.suggest import suggest_contracts_for_module

__all__ = [
    "MAX_SIDECAR_IR_BYTES",
    "AuditFileResult",
    "AuditReport",
    "AuditSuggestionItem",
    "CommentsMode",
    "audit_directory",
    "audit_file",
    "discover_mojo_files",
]

MAX_SIDECAR_IR_BYTES: int = 500_000
_NVIDIA_SM_RE = re.compile(r"^sm_\d+[a-z]?$")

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


def _validate_ptx_target_accelerator(target_accelerator: str | None) -> str:
    """Validate that `--target-accelerator` is an NVIDIA `sm_*` architecture when `--ptx` is on."""
    if not target_accelerator or not target_accelerator.strip():
        raise ValueError(
            "--target-accelerator is required when --ptx is enabled (e.g. sm_75, sm_80, sm_89)"
        )
    validate_mcpu(target_accelerator)
    if not _NVIDIA_SM_RE.fullmatch(target_accelerator):
        raise ValueError(
            f"Invalid NVIDIA --target-accelerator {target_accelerator!r} for --ptx; "
            "expected `sm_*` (e.g. sm_75, sm_80, sm_89, sm_90a)"
        )
    return target_accelerator


def _normalize_filter_modules(filter_modules: Sequence[str] | None) -> list[str]:
    if not filter_modules:
        return []
    return [p.strip() for p in filter_modules if p and p.strip()]


def _matches_module_filters(candidates: Sequence[str | None], patterns: Sequence[str]) -> bool:
    if not patterns:
        return True
    for pat in patterns:
        pat_low = pat.lower()
        for cand in candidates:
            if not cand:
                continue
            cand_low = cand.lower()
            if pat_low in cand_low or fnmatch.fnmatchcase(cand_low, pat_low):
                return True
    return False


def _emit_and_collect_ptx(
    source: Path,
    *,
    ptx_dir: Path,
    target_accelerator: str,
    include_dirs: list[Path] | None,
    mojo_bin: Path | None,
) -> list[tuple[str, str]]:
    """Compile `source` with `-O3 --emit asm --target-accelerator <arch>` and read `.ptx` files."""
    ptx_dir.mkdir(parents=True, exist_ok=True)
    resolved_mojo = find_mojo_binary(mojo_bin)
    inc_dirs = [default_mojo_include_dir(), *(include_dirs or [])]
    s_out = ptx_dir / f"{source.stem}.s"

    cmd: list[str] = [
        str(resolved_mojo),
        "build",
        "-O3",
        "--emit",
        "asm",
        "--target-accelerator",
        target_accelerator,
    ]
    for inc in inc_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(source), "-o", str(s_out)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise MojoCompileError(
            f"mojo build -O3 --emit asm failed for {source.name} (exit {proc.returncode}): {detail}"
        )

    ptx_paths = sorted(ptx_dir.glob(f"{source.stem}_*.ptx"))
    if not ptx_paths:
        ptx_paths = sorted(ptx_dir.glob("*.ptx"))

    items: list[tuple[str, str]] = []
    for ptx_path in ptx_paths:
        if ptx_path.stat().st_size == 0:
            continue
        items.append((ptx_path.name, ptx_path.read_text(encoding="utf-8", errors="ignore")))
    return items


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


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
    skipped_oversized_sidecars: list[dict[str, Any]] = field(default_factory=list)
    ptx_opportunities: list[PTXKernelOpportunity] = field(default_factory=list)
    ptx_kernels_scanned: int = 0


@dataclass
class AuditReport:
    """Aggregated repo-wide audit report."""

    root: str
    files: list[AuditFileResult] = field(default_factory=list)
    top_limit: int = 10
    cache_enabled: bool = True
    cache_hits: int = 0
    cache_misses: int = 0
    ptx_scan: bool = False
    target_accelerator: str | None = None
    include_imports: bool = False
    filter_modules: list[str] = field(default_factory=list)
    ptxas_available: bool = False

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

    @property
    def skipped_oversized_sidecars(self) -> list[dict[str, Any]]:
        skipped: list[dict[str, Any]] = []
        for f in self.files:
            skipped.extend(f.skipped_oversized_sidecars)
        return skipped

    @property
    def ptx_opportunities(self) -> list[PTXKernelOpportunity]:
        opps: list[PTXKernelOpportunity] = []
        for f in self.files:
            opps.extend(f.ptx_opportunities)
        opps.sort(
            key=lambda opp: (
                -opp.opportunity_score,
                -opp.metrics.total_ptx_insns,
                opp.source_file,
                opp.kernel_name,
            )
        )
        return [replace(opp, rank=idx) for idx, opp in enumerate(opps, start=1)]

    @property
    def ptx_summary(self) -> dict[str, Any]:
        opps = self.ptx_opportunities
        totals = PTXMetrics()
        for opp in opps:
            totals.add(opp.metrics)
        skipped = self.skipped_oversized_sidecars
        return {
            "target_accelerator": self.target_accelerator,
            "ptxas_available": self.ptxas_available,
            "kernels_scanned": len(opps),
            "total_ptx_insns": totals.total_ptx_insns,
            "div_rem_total": totals.div_rem_total,
            "div_s64": totals.div_s64,
            "rem_s64": totals.rem_s64,
            "b8_loads": totals.b8_loads,
            "b8_stores": totals.b8_stores,
            "b8_mem_total": totals.b8_loads + totals.b8_stores,
            "v4_loads": totals.v4_loads,
            "v4_stores": totals.v4_stores,
            "v4_mem_total": totals.v4_loads + totals.v4_stores,
            "nan_guards": totals.nan_guards,
            "branches": totals.branches,
            "barriers": totals.barriers,
            "smem_ops": totals.smem_ops,
            "local_mem_insns": totals.local_mem_insns,
            "spill_bytes_total": totals.spill_bytes,
            "stack_bytes_total": totals.stack_bytes,
            "skipped_oversized_sidecars_total": len(skipped),
            "skipped_oversized_sidecars": skipped,
        }

    def to_dict(self) -> dict[str, Any]:
        file_dicts: list[dict[str, Any]] = []
        for f in self.files:
            f_entry: dict[str, Any] = {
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
            if f.skipped_oversized_sidecars:
                f_entry["skipped_oversized_sidecars"] = list(f.skipped_oversized_sidecars)
            file_dicts.append(f_entry)

        payload: dict[str, Any] = {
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
            "files": file_dicts,
            "axioms_by_file": self.axioms_by_file,
            "top_suggestions": [s.to_dict() for s in self.top_suggestions],
        }
        if self.ptx_scan:
            payload["ptx_summary"] = self.ptx_summary
            payload["ptx_opportunities"] = [opp.to_dict() for opp in self.ptx_opportunities]
        return payload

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

        skipped = self.skipped_oversized_sidecars
        if skipped:
            lines.append("")
            lines.append(f"Skipped oversized sidecar IR (>{MAX_SIDECAR_IR_BYTES:,} B Z3 cap):")
            for item in skipped:
                lines.append(
                    f"  - {item['file']}: {item['sidecar']} "
                    f"({item['bytes']:,} B > {item['limit_bytes']:,} B)"
                )

        if self.ptx_scan:
            summary = self.ptx_summary
            opps = self.ptx_opportunities
            arch_label = self.target_accelerator or "unknown"
            ptxas_note = "ptxas available" if self.ptxas_available else "ptxas unavailable"
            lines.append("")
            lines.append(f"PTX opportunity scan ({arch_label}, {ptxas_note}):")
            lines.append(
                f"  Kernels: {summary['kernels_scanned']} | "
                f"PTX insns: {summary['total_ptx_insns']:,} | "
                f"div/rem: {summary['div_rem_total']} | "
                f"b8 ld/st: {summary['b8_mem_total']} | "
                f"v4 ld/st: {summary['v4_mem_total']} | "
                f"NaN guards: {summary['nan_guards']} | "
                f"local mem: {summary['local_mem_insns']} | "
                f"spills: {summary['spill_bytes_total']}B"
            )
            shown = opps[: self.top_limit] if self.top_limit > 0 else opps
            for opp in shown:
                m = opp.metrics
                reg_str = f"{m.regs} regs" if m.regs is not None else "n/a"
                tags_str = ", ".join(opp.opportunity_tags) if opp.opportunity_tags else "none"
                lines.append(
                    f"  #{opp.rank} [{opp.opportunity_score:.1f}] {opp.source_file} :: "
                    f"{opp.kernel_name} (insns={m.total_ptx_insns}, div/rem={m.div_rem_total}, "
                    f"b8={m.b8_loads + m.b8_stores}, v4={m.v4_loads + m.v4_stores}, "
                    f"nan={m.nan_guards}, local={m.local_mem_insns}, "
                    f"regs={reg_str}, spill={m.spill_bytes}B, tags=[{tags_str}])"
                )

        verdict = "PASS" if self.ok else "FAIL"
        lines.append("")
        lines.append(f"Audit result: {verdict}")
        return "\n".join(lines)

    def format_markdown(self) -> str:
        """Render a clean Markdown report suitable for `--format markdown` / `--output-md`."""
        proven = sum(f.proven for f in self.files)
        failed = sum(f.failed for f in self.files)
        unknown = sum(f.unknown for f in self.files)
        verdict = "PASS" if self.ok else "FAIL"

        lines: list[str] = [
            "# mover audit Report",
            "",
            f"- **Root**: `{self.root}`",
            f"- **Result**: **{verdict}**",
            (
                f"- **Files**: {self.files_scanned} scanned "
                f"({self.files_passed} passed, {self.files_failed} failed, "
                f"{self.files_errored} errored)"
            ),
            f"- **Obligations**: {proven} proven, {failed} failed, {unknown} unknown",
            (
                f"- **Axioms**: {self.axioms_total} | "
                f"**Entrypoint preconditions**: {self.entrypoint_preconditions_total} | "
                f"**Warnings**: {self.warnings_total}"
            ),
        ]
        if self.ptx_scan:
            ptxas_status = "available" if self.ptxas_available else "unavailable"
            lines.append(
                f"- **Target accelerator**: `{self.target_accelerator}` (`ptxas`: {ptxas_status})"
            )
        if self.include_imports:
            lines.append("- **Include imports**: enabled")
        if self.filter_modules:
            filt_str = ", ".join(f"`{pat}`" for pat in self.filter_modules)
            lines.append(f"- **Module filters**: {filt_str}")

        lines.extend(
            [
                "",
                "## Per-File Verification Summary",
                "",
                (
                    "| File | Status | Mode | Functions | Proven | Failed | "
                    "Unknown | Axioms | Warnings |"
                ),
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for f in self.files:
            mode = "comments" if f.comments_desugared else "mojo"
            lines.append(
                f"| `{_escape_md_cell(f.path)}` | {f.status.upper()} | {mode} | "
                f"{f.functions_checked} | {f.proven} | {f.failed} | {f.unknown} | "
                f"{len(f.axioms)} | {f.warnings} |"
            )

        if self.ptx_scan:
            summary = self.ptx_summary
            opps = self.ptx_opportunities
            shown = opps[: self.top_limit] if self.top_limit > 0 else opps
            lines.extend(
                [
                    "",
                    "## PTX Opportunity Matrix",
                    "",
                    (
                        f"Scanned **{summary['kernels_scanned']}** kernel(s) on "
                        f"`{self.target_accelerator}`: "
                        f"**{summary['total_ptx_insns']:,}** PTX insns, "
                        f"**{summary['div_rem_total']}** div/rem, "
                        f"**{summary['b8_mem_total']}** `b8` ld/st, "
                        f"**{summary['v4_mem_total']}** `v4` ld/st, "
                        f"**{summary['nan_guards']}** NaN guards, "
                        f"**{summary['local_mem_insns']}** `.local` mem ops, "
                        f"**{summary['spill_bytes_total']}B** spills."
                    ),
                    "",
                ]
            )
            if shown:
                lines.extend(
                    [
                        "| Rank | File | Kernel | Score | PTX Insns | div/rem (s64) | "
                        "b8 ld/st | v4 ld/st | NaN | Shared/Bar | Local | Regs / Spill(B) | Tags |",
                        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | "
                        ":---: | ---: | :---: | :--- |",
                    ]
                )
                for opp in shown:
                    m = opp.metrics
                    div_s64_total = m.div_s64 + m.rem_s64
                    b8_total = m.b8_loads + m.b8_stores
                    v4_total = m.v4_loads + m.v4_stores
                    regs_s = str(m.regs) if m.regs is not None else "n/a"
                    tags_s = ", ".join(opp.opportunity_tags) if opp.opportunity_tags else "-"
                    lines.append(
                        f"| {opp.rank} | `{_escape_md_cell(opp.source_file)}` | "
                        f"`{_escape_md_cell(opp.kernel_name)}` | {opp.opportunity_score:.1f} | "
                        f"{m.total_ptx_insns} | {m.div_rem_total} ({div_s64_total}) | "
                        f"{b8_total} | {v4_total} | {m.nan_guards} | "
                        f"{m.smem_ops}/{m.barriers} | {m.local_mem_insns} | "
                        f"{regs_s} / {m.spill_bytes} | {_escape_md_cell(tags_s)} |"
                    )
            else:
                lines.append("_No PTX kernels matched._")

        sugs = self.top_suggestions
        if sugs:
            lines.extend(
                [
                    "",
                    "## Top Contract Suggestions",
                    "",
                    "| Impact | Category | File | Function | Contract | Expected Unlock |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for s in sugs:
                loc_s = f":{s.line}" if s.line is not None else ""
                lines.append(
                    f"| {s.impact.upper()} | `{_escape_md_cell(s.category)}` | "
                    f"`{_escape_md_cell(s.file + loc_s)}` | `{_escape_md_cell(s.function)}` | "
                    f"`{_escape_md_cell(s.contract_mojo)}` | "
                    f"{_escape_md_cell(s.expected_unlock)} |"
                )

        ax_map = self.axioms_by_file
        if ax_map:
            lines.extend(["", "## Trusted Axioms", ""])
            for fpath, ax_list in ax_map.items():
                lines.append(f"- `{fpath}` ({len(ax_list)}):")
                for ax in ax_list:
                    loc_s = f" at `{ax['location']}`" if ax.get("location") else ""
                    lines.append(f"  - `{ax['function']}`{loc_s}: {ax['reason']}")

        skipped = self.skipped_oversized_sidecars
        if skipped:
            lines.extend(["", "## Skipped Oversized Sidecar IR", ""])
            lines.append(
                f"Sidecar `.ll` files exceeding the {MAX_SIDECAR_IR_BYTES:,}-byte Z3 cap "
                "were skipped from Z3 verification/suggestion (100% of `.ptx` sidecars "
                "are still scanned when `--ptx` is enabled):"
            )
            lines.append("")
            for item in skipped:
                lines.append(
                    f"- `{item['file']}`: `{item['sidecar']}` "
                    f"({item['bytes']:,} B > {item['limit_bytes']:,} B)"
                )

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
    ptx_scan: bool = False,
    include_imports: bool = False,
    filter_modules: Sequence[str] | None = None,
    _z3_lock: threading.Lock | None = None,
) -> AuditFileResult:
    """Compile, verify, and (optionally) suggest contracts and scan PTX for a `.mojo` file."""
    validated_arch: str | None = None
    if ptx_scan:
        validated_arch = _validate_ptx_target_accelerator(target_accelerator)

    norm_filters = _normalize_filter_modules(filter_modules)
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

        skipped_sidecars: list[dict[str, Any]] = []
        ptx_opps: list[PTXKernelOpportunity] = []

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
            parse_target_source: str | None = None if include_imports else target_src_str
            ir_text = ll_path.read_text(encoding="utf-8")
            vir_module = parse_llvm_ir(ir_text, target_source=parse_target_source)
            for sidecar in _sidecar_ll_paths(ll_path):
                sidecar_bytes = sidecar.stat().st_size
                if include_imports and sidecar_bytes > MAX_SIDECAR_IR_BYTES:
                    skipped_sidecars.append(
                        {
                            "file": rel_path,
                            "sidecar": sidecar.name,
                            "bytes": sidecar_bytes,
                            "limit_bytes": MAX_SIDECAR_IR_BYTES,
                        }
                    )
                    continue
                side_mod = parse_llvm_ir(
                    sidecar.read_text(encoding="utf-8", errors="ignore"),
                    target_source=parse_target_source,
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

            if norm_filters:
                for fn in vir_module.functions.values():
                    if fn.is_user_defined and not _matches_module_filters(
                        (
                            fn.name,
                            fn.display_name,
                            fn.loc.file if fn.loc is not None else None,
                        ),
                        norm_filters,
                    ):
                        fn.is_user_defined = False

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

            if ptx_scan and validated_arch is not None:
                ptx_items = _emit_and_collect_ptx(
                    src_abs,
                    ptx_dir=tmp_dir / "ptx",
                    target_accelerator=validated_arch,
                    include_dirs=include_dirs,
                    mojo_bin=mojo_bin,
                )
                sugs_by_kernel: dict[str, list[AuditSuggestionItem]] = {}
                for s in sugs:
                    sugs_by_kernel.setdefault(s.function, []).append(s)
                scanned_opps = scan_ptx_texts(
                    ptx_items,
                    source_file=rel_path,
                    target_accelerator=validated_arch,
                    suggestions_by_kernel=sugs_by_kernel or None,
                )
                if norm_filters:
                    scanned_opps = [
                        opp
                        for opp in scanned_opps
                        if _matches_module_filters(
                            (opp.kernel_name, opp.ptx_filename, opp.source_file),
                            norm_filters,
                        )
                    ]
                    scanned_opps = [
                        replace(opp, rank=idx) for idx, opp in enumerate(scanned_opps, start=1)
                    ]
                ptx_opps = scanned_opps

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
            skipped_oversized_sidecars=skipped_sidecars,
            ptx_opportunities=ptx_opps,
            ptx_kernels_scanned=len(ptx_opps),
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
    ptx_scan: bool = False,
    include_imports: bool = False,
    filter_modules: Sequence[str] | None = None,
) -> AuditReport:
    """Audit all discovered `.mojo` files under `path` (or a single `.mojo` file)."""
    if top < 0:
        raise ValueError("--top must be >= 0")

    validated_arch: str | None = target_accelerator
    if ptx_scan:
        validated_arch = _validate_ptx_target_accelerator(target_accelerator)

    norm_filters = _normalize_filter_modules(filter_modules)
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
            target_accelerator=validated_arch,
            comments_mode=comments_mode,
            forbid_axioms=forbid_axioms,
            deny_warnings=deny_warnings,
            include_suggest=include_suggest,
            cache=z3_cache,
            ptx_scan=ptx_scan,
            include_imports=include_imports,
            filter_modules=norm_filters,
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

    ptxas_avail = bool(ptx_scan and shutil.which("ptxas") is not None)

    return AuditReport(
        root=str(root_abs),
        files=results,
        top_limit=top,
        cache_enabled=use_cache,
        cache_hits=total_hits,
        cache_misses=total_misses,
        ptx_scan=ptx_scan,
        target_accelerator=validated_arch,
        include_imports=include_imports,
        filter_modules=norm_filters,
        ptxas_available=ptxas_avail,
    )
