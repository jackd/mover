"""Reusable NVIDIA PTX missed-optimization opportunity scanner (Phase 8.3).

Promotes the Phase 6A PTX instruction-counting, scoring, and rationale logic
from `benchmarks/upstream_max_audit/scan_opportunities.py` into a stdlib-only
reusable library module, extended with `.local` memory tracking and optional
`ptxas --verbose` register/spill/stack-frame extraction.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "PTXKernelOpportunity",
    "PTXMetrics",
    "build_opportunity_rationale",
    "compute_opportunity_score",
    "count_ptx_instructions",
    "extract_ptx_entry_name",
    "parse_ptxas_verbose",
    "parse_ptxas_verbose_by_entry",
    "scan_ptx_texts",
    "split_ptx_entries",
]

# ---------------------------------------------------------------------------
# PTX & ptxas regexes
# ---------------------------------------------------------------------------

_PTX_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_PREDICATE_PREFIX_RE = re.compile(r"^@!?%p\d+\s+")
_LABEL_RE = re.compile(r"^[A-Za-z0-9_.$]+:\s*$")
_MNEMONIC_START_RE = re.compile(r"^[a-z][a-z0-9_.]*\b")
_PTX_ENTRY_RE = re.compile(r"^\s*(?:\.(?:visible|weak)\s+)?\.entry\s+([A-Za-z0-9_.$]+)\s*\(")

_DIV_REM_RE = re.compile(r"^(div|rem)\.(s64|u64|s32|u32)\b")
_B8_LOAD_RE = re.compile(
    r"^ld(?!\.(?:[^\s]*\.)?param\b)(?!\.(?:[^\s]*\.)?v[24]\b)(?:\.[a-z0-9_]+)*\.(?:b8|u8|s8)\b"
)
_B8_STORE_RE = re.compile(
    r"^st(?!\.(?:[^\s]*\.)?param\b)(?!\.(?:[^\s]*\.)?v[24]\b)(?:\.[a-z0-9_]+)*\.(?:b8|u8|s8)\b"
)
_V4_LOAD_RE = re.compile(r"^ld(?:\.[a-z0-9_]+)*\.v4(?:\.[a-z0-9_]+)*\b")
_V4_STORE_RE = re.compile(r"^st(?:\.[a-z0-9_]+)*\.v4(?:\.[a-z0-9_]+)*\b")
_NAN_GUARD_SETP_RE = re.compile(
    r"^setp\.(?:nan|num|(?:eq|ne|lt|le|gt|ge)u)(?:\.ftz)?\.(?:f16|bf16|f32|f64|f16x2|bf16x2)\b"
)
_NAN_GUARD_TESTP_RE = re.compile(r"^testp\.(?:finite|infinite|number|notanumber)\.(?:f32|f64)\b")
_NAN_GUARD_MINMAX_RE = re.compile(
    r"^(?:min|max)(?:\.ftz)?\.NaN\.(?:f16|bf16|f32|f64|f16x2|bf16x2)\b"
)
_BRANCH_RE = re.compile(r"^bra(?:\.uni)?\b")
_BARRIER_RE = re.compile(r"^bar(?:rier)?\.sync\b")
_SMEM_OP_RE = re.compile(r"^(?:ld|st|atom)(?:\.[a-z0-9_]+)*\.shared(?:\.[a-z0-9_]+)*\b")
_LOCAL_MEM_RE = re.compile(r"^(?:ld|st)(?:\.[a-z0-9_]+)*\.local(?:\.[a-z0-9_]+)*\b")

_TARGET_ACCEL_RE = re.compile(r"^(?:sm_\d+[a-z]?|gfx[0-9a-z]+)$")
_PTXAS_ENTRY_RE = re.compile(r"Compiling\s+entry\s+function\s+'([^']+)'")
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_STORES_RE = re.compile(r"(?<![-\d])(\d+)\s+bytes\s+spill\s+stores")
_PTXAS_SPILL_LOADS_RE = re.compile(r"(?<![-\d])(\d+)\s+bytes\s+spill\s+loads")
_PTXAS_STACK_RE = re.compile(r"(?<![-\d])(\d+)\s+bytes\s+stack\s+frame")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PTXMetrics:
    """Missed-optimization, structural, and optional `ptxas` metrics from PTX."""

    div_s64: int = 0
    rem_s64: int = 0
    div_u64: int = 0
    rem_u64: int = 0
    div_s32: int = 0
    rem_s32: int = 0
    div_u32: int = 0
    rem_u32: int = 0
    div_rem_total: int = 0
    b8_loads: int = 0
    b8_stores: int = 0
    v4_loads: int = 0
    v4_stores: int = 0
    nan_guards: int = 0
    branches: int = 0
    barriers: int = 0
    smem_ops: int = 0
    local_mem_insns: int = 0
    total_ptx_insns: int = 0
    regs: int | None = None
    spill_bytes: int = 0
    stack_bytes: int = 0

    def add(self, other: PTXMetrics) -> None:
        """Accumulate counts from another `PTXMetrics` instance."""
        self.div_s64 += other.div_s64
        self.rem_s64 += other.rem_s64
        self.div_u64 += other.div_u64
        self.rem_u64 += other.rem_u64
        self.div_s32 += other.div_s32
        self.rem_s32 += other.rem_s32
        self.div_u32 += other.div_u32
        self.rem_u32 += other.rem_u32
        self.div_rem_total += other.div_rem_total
        self.b8_loads += other.b8_loads
        self.b8_stores += other.b8_stores
        self.v4_loads += other.v4_loads
        self.v4_stores += other.v4_stores
        self.nan_guards += other.nan_guards
        self.branches += other.branches
        self.barriers += other.barriers
        self.smem_ops += other.smem_ops
        self.local_mem_insns += other.local_mem_insns
        self.total_ptx_insns += other.total_ptx_insns
        if other.regs is not None:
            self.regs = other.regs if self.regs is None else max(self.regs, other.regs)
        self.spill_bytes += other.spill_bytes
        self.stack_bytes += other.stack_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "div_s64": self.div_s64,
            "rem_s64": self.rem_s64,
            "div_u64": self.div_u64,
            "rem_u64": self.rem_u64,
            "div_s32": self.div_s32,
            "rem_s32": self.rem_s32,
            "div_u32": self.div_u32,
            "rem_u32": self.rem_u32,
            "div_rem_total": self.div_rem_total,
            "b8_loads": self.b8_loads,
            "b8_stores": self.b8_stores,
            "v4_loads": self.v4_loads,
            "v4_stores": self.v4_stores,
            "nan_guards": self.nan_guards,
            "branches": self.branches,
            "barriers": self.barriers,
            "smem_ops": self.smem_ops,
            "local_mem_insns": self.local_mem_insns,
            "total_ptx_insns": self.total_ptx_insns,
            "regs": self.regs,
            "spill_bytes": self.spill_bytes,
            "stack_bytes": self.stack_bytes,
        }


@dataclass
class PTXKernelOpportunity:
    """Ranked PTX missed-optimization opportunity for a single GPU kernel entry."""

    kernel_name: str
    source_file: str = ""
    ptx_filename: str = ""
    ptx_bytes: int = 0
    metrics: PTXMetrics = field(default_factory=PTXMetrics)
    opportunity_score: float = 0.0
    opportunity_tags: list[str] = field(default_factory=list)
    rationale: str = ""
    suggest_count: int = 0
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "kernel_name": self.kernel_name,
            "source_file": self.source_file,
            "ptx_filename": self.ptx_filename,
            "ptx_bytes": self.ptx_bytes,
            "opportunity_score": self.opportunity_score,
            "opportunity_tags": list(self.opportunity_tags),
            "rationale": self.rationale,
            "suggest_count": self.suggest_count,
            "ptx_metrics": self.metrics.to_dict(),
        }


# ---------------------------------------------------------------------------
# PTX parsing & instruction counting
# ---------------------------------------------------------------------------


def _strip_ptx_comments(ptx_text: str) -> str:
    """Strip PTX `//` line comments and `/* ... */` block comments in one lexer pass."""
    return _PTX_COMMENT_RE.sub(lambda m: "\n" if "\n" in m.group(0) else " ", ptx_text)


def count_ptx_instructions(ptx_text: str) -> PTXMetrics:
    """Count missed-optimization and structural instruction patterns in PTX text."""
    metrics = PTXMetrics()
    cleaned = _strip_ptx_comments(ptx_text)
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(".") or line in ("{", "}", "(", ")", ");"):
            continue
        if _LABEL_RE.match(line):
            continue

        stmt = _PREDICATE_PREFIX_RE.sub("", line).strip()
        if not stmt or stmt.startswith(".") or stmt in ("{", "}", "(", ")", ");"):
            continue
        if not _MNEMONIC_START_RE.match(stmt):
            continue
        if ";" not in stmt and not stmt.startswith("bra"):
            continue

        metrics.total_ptx_insns += 1

        m_div = _DIV_REM_RE.match(stmt)
        if m_div:
            op, ty = m_div.group(1), m_div.group(2)
            if op == "div" and ty == "s64":
                metrics.div_s64 += 1
            elif op == "rem" and ty == "s64":
                metrics.rem_s64 += 1
            elif op == "div" and ty == "u64":
                metrics.div_u64 += 1
            elif op == "rem" and ty == "u64":
                metrics.rem_u64 += 1
            elif op == "div" and ty == "s32":
                metrics.div_s32 += 1
            elif op == "rem" and ty == "s32":
                metrics.rem_s32 += 1
            elif op == "div" and ty == "u32":
                metrics.div_u32 += 1
            elif op == "rem" and ty == "u32":
                metrics.rem_u32 += 1
            metrics.div_rem_total += 1

        if _B8_LOAD_RE.match(stmt):
            metrics.b8_loads += 1
        if _B8_STORE_RE.match(stmt):
            metrics.b8_stores += 1
        if _V4_LOAD_RE.match(stmt):
            metrics.v4_loads += 1
        if _V4_STORE_RE.match(stmt):
            metrics.v4_stores += 1
        if (
            _NAN_GUARD_SETP_RE.match(stmt)
            or _NAN_GUARD_TESTP_RE.match(stmt)
            or _NAN_GUARD_MINMAX_RE.match(stmt)
        ):
            metrics.nan_guards += 1
        if _BRANCH_RE.match(stmt):
            metrics.branches += 1
        if _BARRIER_RE.match(stmt):
            metrics.barriers += 1
        if _SMEM_OP_RE.match(stmt):
            metrics.smem_ops += 1
        if _LOCAL_MEM_RE.match(stmt):
            metrics.local_mem_insns += 1

    return metrics


def extract_ptx_entry_name(ptx_text: str, fallback: str) -> str:
    """Return the first `.entry <name>` symbol in a PTX text (ignoring comments)."""
    cleaned = _strip_ptx_comments(ptx_text)
    for line in cleaned.splitlines():
        match = _PTX_ENTRY_RE.search(line)
        if match:
            return match.group(1)
    return fallback


def split_ptx_entries(ptx_text: str, fallback_name: str) -> list[tuple[str, str]]:
    """Split a PTX module into `(entry_name, entry_ptx_text)` pairs.

    If zero or one `.entry` declarations exist, returns the full PTX text under
    the detected (or fallback) entry name. When multiple `.entry` functions are
    present in a single PTX file, splits by brace depth while ignoring comments.
    """
    cleaned = _strip_ptx_comments(ptx_text)
    lines = cleaned.splitlines()

    entry_hits: list[tuple[int, str]] = []
    for idx, code_part in enumerate(lines):
        match = _PTX_ENTRY_RE.search(code_part)
        if match:
            entry_hits.append((idx, match.group(1)))

    if len(entry_hits) <= 1:
        name = entry_hits[0][1] if entry_hits else fallback_name
        return [(name, ptx_text)]

    entries: list[tuple[str, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        code_part = lines[i]
        match = _PTX_ENTRY_RE.search(code_part)
        if not match:
            i += 1
            continue

        entry_name = match.group(1)
        entry_lines: list[str] = [lines[i]]
        brace_depth = code_part.count("{") - code_part.count("}")
        seen_open = code_part.count("{") > 0
        i += 1

        while i < n:
            if seen_open and brace_depth <= 0:
                break
            cur_code = lines[i]
            # If this was a forward declaration without a body and we encounter
            # another `.entry`, break without consuming the next entry line.
            if not seen_open and _PTX_ENTRY_RE.search(cur_code):
                break
            entry_lines.append(lines[i])
            if "{" in cur_code:
                seen_open = True
            brace_depth += cur_code.count("{") - cur_code.count("}")
            i += 1
            if seen_open and brace_depth <= 0:
                break

        if seen_open:
            entries.append((entry_name, "\n".join(entry_lines)))

    if not entries:
        return [(extract_ptx_entry_name(ptx_text, fallback_name), ptx_text)]
    return entries


# ---------------------------------------------------------------------------
# Scoring & rationale
# ---------------------------------------------------------------------------


def _suggestion_impact(suggestion: Any) -> str:
    if isinstance(suggestion, Mapping):
        val = suggestion.get("impact", "")
        return str(val) if val is not None else ""
    val = getattr(suggestion, "impact", "")
    return str(val) if val is not None else ""


def compute_opportunity_score(
    metrics: PTXMetrics,
    suggestions: Sequence[Any] | None = None,
) -> tuple[float, list[str]]:
    """Compute a deterministic missed-optimization score and tags for a kernel.

    When `local_mem_insns == 0` and `spill_bytes == 0`, the numeric score is
    identical to the Phase 6A formula in `scan_opportunities.py`.
    """
    score = (
        metrics.div_s64 * 12.0
        + metrics.rem_s64 * 12.0
        + (metrics.div_u64 + metrics.rem_u64) * 8.0
        + (metrics.div_s32 + metrics.rem_s32) * 6.0
        + (metrics.div_u32 + metrics.rem_u32) * 4.0
        + (metrics.b8_loads + metrics.b8_stores) * 5.0
        + metrics.nan_guards * 2.0
        + min(metrics.branches, 200) * 0.25
        + min(metrics.smem_ops, 200) * 0.1
        + metrics.barriers * 1.5
        + min(metrics.local_mem_insns, 100) * 3.0
        + min(metrics.spill_bytes, 512) * 0.5
    )

    tags: list[str] = []
    if metrics.div_s64 + metrics.rem_s64 > 0:
        tags.append("div_rem_s64")
    elif metrics.div_rem_total > 0:
        tags.append("div_rem_32_or_u64")

    if metrics.b8_loads + metrics.b8_stores > 0:
        tags.append("b8_mem_widening")

    if metrics.nan_guards >= 4:
        tags.append("nan_guard_fast_math")

    if metrics.smem_ops >= 8 and metrics.barriers >= 1:
        tags.append("smem_bank_or_race")

    if metrics.spill_bytes > 0:
        tags.append("ptx_spills")
    elif metrics.local_mem_insns > 0:
        tags.append("local_mem_spills")

    if suggestions:
        high = sum(1 for s in suggestions if _suggestion_impact(s) == "high")
        med = sum(1 for s in suggestions if _suggestion_impact(s) == "medium")
        low = sum(1 for s in suggestions if _suggestion_impact(s) == "low")
        score += high * 15.0 + med * 8.0 + low * 3.0
        if high > 0:
            tags.append("mover_suggest_high")
        elif med > 0:
            tags.append("mover_suggest_medium")

    return round(score, 2), tags


def build_opportunity_rationale(metrics: PTXMetrics, suggest_count: int = 0) -> str:
    """Build a concise plain-English rationale summarizing missed-opt signals."""
    parts: list[str] = []
    if metrics.div_s64 + metrics.rem_s64 > 0:
        parts.append(
            f"{metrics.div_s64} `div.s64` + {metrics.rem_s64} `rem.s64` "
            "(non-negative index contracts -> shift/udiv)"
        )
    elif metrics.div_rem_total > 0:
        parts.append(f"{metrics.div_rem_total} integer div/rem ops (strength-reduction candidate)")

    if metrics.b8_loads + metrics.b8_stores > 0:
        parts.append(
            f"{metrics.b8_loads} `b8` loads + {metrics.b8_stores} `b8` stores "
            "(alignment/vector-widening candidate)"
        )

    if metrics.nan_guards > 0:
        parts.append(
            f"{metrics.nan_guards} NaN/inf-guard `setp`/`testp`/`min.NaN`/`max.NaN` ops "
            "(`requires_isfinite` -> `nnan`/`ninf`)"
        )

    if metrics.smem_ops > 0 and metrics.barriers > 0:
        parts.append(
            f"{metrics.smem_ops} shared-mem ops + {metrics.barriers} barriers "
            "(bank-conflict/race-freedom surface)"
        )

    if metrics.spill_bytes > 0:
        reg_note = f" ({metrics.regs} regs)" if metrics.regs is not None else ""
        parts.append(
            f"{metrics.spill_bytes}B register spills{reg_note} (register-pressure/unroll candidate)"
        )
    elif metrics.local_mem_insns > 0:
        parts.append(f"{metrics.local_mem_insns} `.local` mem ops (potential stack/spill pressure)")

    if suggest_count > 0:
        parts.append(f"{suggest_count} direct `mover suggest` contract recommendation(s)")

    return "; ".join(parts) if parts else "High PTX instruction density"


# ---------------------------------------------------------------------------
# Optional `ptxas --verbose` extraction
# ---------------------------------------------------------------------------


def parse_ptxas_verbose(stderr_text: str) -> tuple[int | None, int, int]:
    """Parse `ptxas --verbose` output into `(max_regs, spill_bytes, stack_bytes)`."""
    regs_matches = [int(m.group(1)) for m in _PTXAS_REGS_RE.finditer(stderr_text)]
    max_regs = max(regs_matches) if regs_matches else None
    spill_stores = sum(int(m.group(1)) for m in _PTXAS_SPILL_STORES_RE.finditer(stderr_text))
    spill_loads = sum(int(m.group(1)) for m in _PTXAS_SPILL_LOADS_RE.finditer(stderr_text))
    stack_bytes = sum(int(m.group(1)) for m in _PTXAS_STACK_RE.finditer(stderr_text))
    return max_regs, spill_stores + spill_loads, stack_bytes


def parse_ptxas_verbose_by_entry(output_text: str) -> dict[str, tuple[int | None, int, int]]:
    """Parse `ptxas --verbose` output per compiled entry function name."""
    matches = list(_PTXAS_ENTRY_RE.finditer(output_text))
    if not matches:
        return {}

    per_entry: dict[str, tuple[int | None, int, int]] = {}
    for idx, match in enumerate(matches):
        entry_name = match.group(1)
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(output_text)
        section = output_text[start:end]
        per_entry[entry_name] = parse_ptxas_verbose(section)
    return per_entry


def _run_ptxas_verbose(
    ptx_text: str,
    *,
    target_accelerator: str,
    ptxas_bin: str,
) -> str | None:
    """Run `ptxas --verbose` in an isolated temp directory; return combined output or None."""
    try:
        with tempfile.TemporaryDirectory(prefix="mover_ptxas_") as tmp_str:
            tmp_dir = Path(tmp_str)
            ptx_path = tmp_dir / "kernel.ptx"
            cubin_path = tmp_dir / "kernel.cubin"
            ptx_path.write_text(ptx_text, encoding="utf-8")
            proc = subprocess.run(
                [
                    ptxas_bin,
                    "--verbose",
                    f"--gpu-name={target_accelerator}",
                    str(ptx_path),
                    "-o",
                    str(cubin_path),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if proc.returncode != 0:
                return None
            return f"{proc.stdout}\n{proc.stderr}"
    except (OSError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------------------
# High-level scanner
# ---------------------------------------------------------------------------


def scan_ptx_texts(
    ptx_items: Sequence[tuple[str, str]],
    *,
    source_file: str = "",
    target_accelerator: str | None = None,
    suggestions_by_kernel: Mapping[str, Sequence[Any]] | None = None,
    run_ptxas: bool = True,
    ptxas_bin: str | None = None,
) -> list[PTXKernelOpportunity]:
    """Scan `(ptx_filename, ptx_text)` items and return deterministically ranked opportunities."""
    resolved_ptxas: str | None = None
    if (
        run_ptxas
        and target_accelerator
        and target_accelerator.startswith("sm_")
        and _TARGET_ACCEL_RE.fullmatch(target_accelerator)
    ):
        resolved_ptxas = ptxas_bin if ptxas_bin is not None else shutil.which("ptxas")

    opportunities: list[PTXKernelOpportunity] = []
    for ptx_filename, ptx_text in ptx_items:
        fallback_name = Path(ptx_filename).stem or "kernel"
        entries = split_ptx_entries(ptx_text, fallback_name=fallback_name)

        per_entry_ptxas: dict[str, tuple[int | None, int, int]] = {}
        whole_ptxas: tuple[int | None, int, int] | None = None
        if resolved_ptxas is not None and target_accelerator and ".entry" in ptx_text:
            ptxas_out = _run_ptxas_verbose(
                ptx_text,
                target_accelerator=target_accelerator,
                ptxas_bin=resolved_ptxas,
            )
            if ptxas_out is not None:
                per_entry_ptxas = parse_ptxas_verbose_by_entry(ptxas_out)
                whole_ptxas = parse_ptxas_verbose(ptxas_out)

        for entry_name, entry_text in entries:
            metrics = count_ptx_instructions(entry_text)
            ptxas_stats = per_entry_ptxas.get(entry_name)
            if ptxas_stats is None and len(entries) == 1 and whole_ptxas is not None:
                ptxas_stats = whole_ptxas
            if ptxas_stats is not None:
                metrics.regs, metrics.spill_bytes, metrics.stack_bytes = ptxas_stats

            sugs = suggestions_by_kernel.get(entry_name) if suggestions_by_kernel else None
            suggest_count = len(sugs) if sugs else 0
            score, tags = compute_opportunity_score(metrics, sugs)
            rationale = build_opportunity_rationale(metrics, suggest_count=suggest_count)

            opportunities.append(
                PTXKernelOpportunity(
                    kernel_name=entry_name,
                    source_file=source_file,
                    ptx_filename=ptx_filename,
                    ptx_bytes=len(entry_text.encode("utf-8")),
                    metrics=metrics,
                    opportunity_score=score,
                    opportunity_tags=tags,
                    rationale=rationale,
                    suggest_count=suggest_count,
                )
            )

    opportunities.sort(
        key=lambda o: (
            -o.opportunity_score,
            -o.metrics.total_ptx_insns,
            o.source_file,
            o.kernel_name,
        )
    )
    for idx, opp in enumerate(opportunities, start=1):
        opp.rank = idx
    return opportunities
