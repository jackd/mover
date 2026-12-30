"""Closed-loop proof-guided GPU auto-tuner (`mover tune`, Phase 7.4 / F37 & Phase 8.2).

Single-verify multi-variant Pareto search:
  1. Verifies the Mojo file **exactly once** (`verify_passes == 1`) with Z3, exporting
     `ProvenModuleFacts`.
  2. Fails closed on any failing obligation or policy violation (`--forbid-axioms`,
     `--deny-warnings`) without emitting any variant recommendation or running benchmarks.
  3. Compiles each requested GPU variant without re-running Z3:
       - `native_assume`        : `mojo build -O<opt> --emit asm -D MOVER_MODE=assume`
       - `lower_auto`           : Phase 2A IR lowering (`--loop-unroll auto`)
       - `lower_unroll_disable` : Phase 2A IR lowering (`--loop-unroll disable`)
       - `lower_unroll_2`       : Phase 2A IR lowering (`--loop-unroll 2`)
       - `lower_unroll_4`       : Phase 2A IR lowering (`--loop-unroll 4`)
  4. Collects static PTX metrics (`ptx_insns`, `v4_mem_insns`, `b8_mem_insns`, `div_insns`,
     `branch_insns`, `local_mem_insns`, `ptx_reg_decls`) plus `ptxas --verbose` metrics
     (`regs`, `spill_bytes`, `stack_bytes`, `occupancy_pct`) when `ptxas` is in `PATH`.
  5. Optionally stages variant PTX/cubin artifacts (`--emit-variants-dir`) and ingests
     empirical GPU latency + numerical parity measurements (`--bench-results` or
     `--bench-cmd`), elevating `selection_mode` from `"advisory"` to `"empirical"`.
  6. Ranks variants on the Pareto frontier using static objectives in advisory mode or
     `(latency_us, spill_bytes, local_mem_insns + stack_bytes, ptx_insns)` over
     parity-passing variants in empirical mode.
"""

from __future__ import annotations

import ctypes.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from mover.cache import VerificationCache
from mover.diff import parse_ptx_functions
from mover.ir_lower import (
    compile_llvm_ir_to_asm,
    lower_llvm_ir,
    optimize_llvm_ir,
    validate_mcpu,
    verify_llvm_ir_syntax,
)
from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import (
    MojoCompileError,
    _append_unparsed_comment_warnings,
    _merge_sidecar_vir,
    _prepare_source,
    _remap_report_locs,
    _sidecar_ll_paths,
    _suppress_resolved_lowering_warnings,
    _with_orig_source_include,
    default_mojo_include_dir,
    emit_verify_llvm,
    find_mojo_binary,
)
from mover.prover import ProvenModuleFacts, VerificationReport, verify_module

__all__ = [
    "DEFAULT_TUNE_VARIANTS",
    "TuneReport",
    "TuneVariantMetrics",
    "estimate_sm_occupancy_pct",
    "extract_ptx_entry_symbols",
    "parse_ptxas_verbose",
    "rank_tune_variants",
    "tune_file",
    "validate_tune_variants",
]

DEFAULT_TUNE_VARIANTS: tuple[str, ...] = (
    "native_assume",
    "lower_auto",
    "lower_unroll_disable",
    "lower_unroll_2",
    "lower_unroll_4",
)

_VARIANT_UNROLL_MAP: dict[str, str | None] = {
    "native_assume": None,
    "lower_auto": "auto",
    "lower_unroll_disable": "disable",
    "lower_unroll_2": "2",
    "lower_unroll_4": "4",
}

_PTX_LOCAL_MEM_RE = re.compile(
    r"^\s*(?:@!?%p\d+\s+)?(?:ld|st)(?:\.[a-z0-9_]+)*\.local(?:\.[a-z0-9_]+)*\b"
)
_PTX_REG_DECL_RE = re.compile(
    r"^\s*\.reg\s+\.(?:pred|b\d+|u\d+|s\d+|f\d+)\s+%[A-Za-z0-9_$]+<(\d+)>\s*;"
)
_PTX_ENTRY_SYMBOL_RE = re.compile(
    r"^\s*(?:\.(?:visible|weak)\s+)?\.entry\s+([A-Za-z0-9_.$]+)(?![A-Za-z0-9_.$])",
    re.MULTILINE,
)
_PTX_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_STORES_RE = re.compile(r"(?<![-\d])(\d+)\s+bytes\s+spill\s+stores")
_PTXAS_SPILL_LOADS_RE = re.compile(r"(?<![-\d])(\d+)\s+bytes\s+spill\s+loads")
_PTXAS_STACK_RE = re.compile(r"(?<![-\d])(\d+)\s+bytes\s+stack\s+frame")


@dataclass(frozen=True)
class TuneVariantMetrics:
    """Static PTX, optional `ptxas`, and optional empirical metrics for a compiled GPU variant."""

    name: str
    strategy: str
    loop_unroll: str | None
    ptx_insns: int = 0
    v4_mem_insns: int = 0
    b8_mem_insns: int = 0
    div_insns: int = 0
    branch_insns: int = 0
    call_insns: int = 0
    local_mem_insns: int = 0
    ptx_reg_decls: int = 0
    regs: int | None = None
    spill_bytes: int = 0
    stack_bytes: int = 0
    occupancy_pct: float | None = None
    pareto_optimal: bool = False
    rank: int = 0
    latency_us: float | None = None
    max_abs_diff: float | None = None
    bench_ok: bool | None = None
    speedup_vs_native: float | None = None

    def objective_tuple(self) -> tuple[int, int, float, int, int, int]:
        """Minimize `(spill_bytes, local_mem_insns + stack_bytes, -occupancy, b8, div, insns)`."""
        occ = self.occupancy_pct if self.occupancy_pct is not None else 0.0
        return (
            self.spill_bytes,
            self.local_mem_insns + self.stack_bytes,
            -occ,
            self.b8_mem_insns,
            self.div_insns,
            self.ptx_insns,
        )

    def to_dict(self) -> dict[str, Any]:
        lat = (
            round(self.latency_us, 4)
            if self.latency_us is not None
            and not isinstance(self.latency_us, bool)
            and math.isfinite(self.latency_us)
            else None
        )
        diff = (
            self.max_abs_diff
            if self.max_abs_diff is not None and math.isfinite(self.max_abs_diff)
            else None
        )
        speedup = (
            round(self.speedup_vs_native, 4)
            if self.speedup_vs_native is not None and math.isfinite(self.speedup_vs_native)
            else None
        )
        return {
            "name": self.name,
            "strategy": self.strategy,
            "loop_unroll": self.loop_unroll,
            "ptx_insns": self.ptx_insns,
            "v4_mem_insns": self.v4_mem_insns,
            "b8_mem_insns": self.b8_mem_insns,
            "div_insns": self.div_insns,
            "branch_insns": self.branch_insns,
            "call_insns": self.call_insns,
            "local_mem_insns": self.local_mem_insns,
            "ptx_reg_decls": self.ptx_reg_decls,
            "regs": self.regs,
            "spill_bytes": self.spill_bytes,
            "stack_bytes": self.stack_bytes,
            "occupancy_pct": (
                round(self.occupancy_pct, 2)
                if self.occupancy_pct is not None and math.isfinite(self.occupancy_pct)
                else None
            ),
            "pareto_optimal": self.pareto_optimal,
            "rank": self.rank,
            "latency_us": lat,
            "max_abs_diff": diff,
            "bench_ok": self.bench_ok,
            "speedup_vs_native": speedup,
        }


@dataclass
class TuneReport:
    """Result of `mover tune`."""

    ok: bool
    source_file: str
    target_accelerator: str
    ptxas_available: bool
    verify_passes: int
    verification: VerificationReport
    recommended: str | None = None
    pareto_frontier: list[str] = field(default_factory=list)
    variants: list[TuneVariantMetrics] = field(default_factory=list)
    selection_mode: Literal["advisory", "empirical"] = "advisory"
    bench_backend: str | None = None
    bench_metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize tuning report fields to a JSON-compatible dictionary."""
        return {
            "ok": self.ok,
            "source_file": self.source_file,
            "target_accelerator": self.target_accelerator,
            "ptxas_available": self.ptxas_available,
            "verify_passes": self.verify_passes,
            "selection_mode": self.selection_mode,
            "bench_backend": self.bench_backend,
            "bench_metadata": (
                _sanitize_json_value(self.bench_metadata)
                if self.bench_metadata is not None
                else None
            ),
            "recommended": self.recommended,
            "pareto_frontier": list(self.pareto_frontier),
            "variants": [v.to_dict() for v in self.variants],
        }

    def format_text(
        self,
        *,
        forbid_axioms: bool = False,
        deny_warnings: bool = False,
    ) -> str:
        lines: list[str] = [
            self.verification.format_text(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings),
            "",
        ]
        if not self.verification.passes_policy(
            forbid_axioms=forbid_axioms, deny_warnings=deny_warnings
        ) or (not self.ok and self.selection_mode == "advisory"):
            lines.append("Tuning aborted: refusing to recommend variants for unverified kernel.")
            return "\n".join(lines)

        ptxas_note = "ptxas --verbose" if self.ptxas_available else "offline PTX-only (no ptxas)"
        if self.selection_mode == "empirical":
            backend_suffix = f", backend={self.bench_backend}" if self.bench_backend else ""
            lines.append(
                f"mover tune ({self.target_accelerator}, {ptxas_note}, "
                f"verify_passes={self.verify_passes}, mode={self.selection_mode}{backend_suffix}):"
            )
            lines.append(
                "| Rank | Variant | Pareto | Latency(μs) | Speedup | MaxDiff | Status | "
                "Regs | Spills(B) | Local+Stack | Occ% | v4 | b8 | Div | PTX Insns |"
            )
            lines.append(
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | "
                ":---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
            )
            for v in self.variants:
                rank_s = str(v.rank) if v.rank > 0 else "-"
                par_s = "*" if v.pareto_optimal else ""
                lat_s = (
                    "-"
                    if v.latency_us is None or not math.isfinite(v.latency_us)
                    else f"{v.latency_us:.2f}"
                )
                spd_s = (
                    "-"
                    if v.speedup_vs_native is None or not math.isfinite(v.speedup_vs_native)
                    else f"{v.speedup_vs_native:.2f}x"
                )
                if v.max_abs_diff is None:
                    diff_s = "-"
                elif not math.isfinite(v.max_abs_diff):
                    diff_s = str(v.max_abs_diff)
                else:
                    diff_s = f"{v.max_abs_diff:.3g}"
                status_s = "FAIL" if v.bench_ok is False else "OK"
                regs_s = "-" if v.regs is None else str(v.regs)
                occ_s = "-" if v.occupancy_pct is None else f"{v.occupancy_pct:.1f}%"
                lines.append(
                    f"| {rank_s} | `{v.name}` | {par_s} | {lat_s} | {spd_s} | {diff_s} | "
                    f"{status_s} | {regs_s} | {v.spill_bytes} | "
                    f"{v.local_mem_insns + v.stack_bytes} | {occ_s} | {v.v4_mem_insns} | "
                    f"{v.b8_mem_insns} | {v.div_insns} | {v.ptx_insns} |"
                )
            if not self.ok:
                lines.append(
                    "\nTuning failed: all benchmarked variants failed the numerical parity gate."
                )
            else:
                lines.append(f"\nRecommended: {self.recommended}")
                lines.append(f"Pareto frontier: {', '.join(self.pareto_frontier)}")
            return "\n".join(lines)

        lines.append(
            f"mover tune ({self.target_accelerator}, {ptxas_note}, "
            f"verify_passes={self.verify_passes}, mode={self.selection_mode}):"
        )
        lines.append(
            "| Rank | Variant | Pareto | Regs | Spills(B) | Local+Stack | Occ% | "
            "v4 | b8 | Div | PTX Insns |"
        )
        lines.append(
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: "
            "| :---: | :---: | :---: | :---: |"
        )
        for v in self.variants:
            regs_s = "-" if v.regs is None else str(v.regs)
            occ_s = "-" if v.occupancy_pct is None else f"{v.occupancy_pct:.1f}%"
            par_s = "*" if v.pareto_optimal else ""
            lines.append(
                f"| {v.rank} | `{v.name}` | {par_s} | {regs_s} | {v.spill_bytes} | "
                f"{v.local_mem_insns + v.stack_bytes} | {occ_s} | {v.v4_mem_insns} | "
                f"{v.b8_mem_insns} | {v.div_insns} | {v.ptx_insns} |"
            )
        lines.append(f"\nRecommended: {self.recommended}")
        lines.append(f"Pareto frontier: {', '.join(self.pareto_frontier)}")
        return "\n".join(lines)


def validate_tune_variants(variants: Sequence[str] | str | None) -> list[str]:
    """Validate and normalize the requested variant list."""
    if variants is None:
        return list(DEFAULT_TUNE_VARIANTS)
    if isinstance(variants, str):
        raw_items = [item.strip() for item in variants.split(",") if item.strip()]
    else:
        raw_items = [str(item).strip() for item in variants if str(item).strip()]
    if not raw_items:
        raise ValueError(
            f"At least one tune variant is required; choose from {', '.join(DEFAULT_TUNE_VARIANTS)}"
        )
    allowed = set(DEFAULT_TUNE_VARIANTS)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if item not in allowed:
            raise ValueError(
                f"Invalid tune variant {item!r}; allowed: {', '.join(DEFAULT_TUNE_VARIANTS)}"
            )
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def estimate_sm_occupancy_pct(regs: int, target_accelerator: str) -> float:
    """Estimate theoretical warp occupancy (%) from register count per thread."""
    if regs <= 0:
        return 100.0
    # Standard NVIDIA SM register file: 65,536 32-bit registers per SM, 32 threads/warp,
    # 256-register allocation granularity per warp (rounded up to multiple of 8 regs/thread).
    max_warps_per_sm = 32 if target_accelerator.startswith("sm_75") else 48
    if target_accelerator.startswith(("sm_80", "sm_90", "sm_100")):
        max_warps_per_sm = 64
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    active_warps = min(max_warps_per_sm, 65536 // max(256, regs_per_warp))
    return round((active_warps / max_warps_per_sm) * 100.0, 2)


def parse_ptxas_verbose(stderr_text: str) -> tuple[int | None, int, int]:
    """Parse `(regs, spill_bytes, stack_bytes)` from `ptxas --verbose` stderr output."""
    regs_list = [int(m.group(1)) for m in _PTXAS_REGS_RE.finditer(stderr_text)]
    regs = max(regs_list) if regs_list else None
    spill_stores = sum(int(m.group(1)) for m in _PTXAS_SPILL_STORES_RE.finditer(stderr_text))
    spill_loads = sum(int(m.group(1)) for m in _PTXAS_SPILL_LOADS_RE.finditer(stderr_text))
    stack_bytes = sum(int(m.group(1)) for m in _PTXAS_STACK_RE.finditer(stderr_text))
    return regs, spill_stores + spill_loads, stack_bytes


def _collect_ptx_metrics(
    ptx_texts: list[str],
    *,
    name: str,
    strategy: str,
    loop_unroll: str | None,
    target_accelerator: str,
    ptxas_bin: str | None,
    work_dir: Path,
) -> TuneVariantMetrics:
    """Parse PTX instruction/memory counts and optional `ptxas --verbose` metrics."""
    ptx_insns = 0
    v4_mem_insns = 0
    b8_mem_insns = 0
    div_insns = 0
    branch_insns = 0
    call_insns = 0
    local_mem_insns = 0
    ptx_reg_decls = 0

    for text in ptx_texts:
        fn_map = parse_ptx_functions(text)
        for m in fn_map.values():
            ptx_insns += m.insns
            v4_mem_insns += m.v4_mem_insns
            b8_mem_insns += m.byte_mem_insns
            div_insns += m.div_insns
            branch_insns += m.branch_insns
            call_insns += m.call_insns
        cleaned_text = _PTX_COMMENT_RE.sub(lambda m: "\n" if "\n" in m.group(0) else " ", text)
        for raw_ln in cleaned_text.splitlines():
            if _PTX_LOCAL_MEM_RE.match(raw_ln):
                local_mem_insns += 1
            m_reg = _PTX_REG_DECL_RE.match(raw_ln)
            if m_reg:
                ptx_reg_decls += int(m_reg.group(1))

    regs: int | None = None
    spill_bytes = 0
    stack_bytes = 0
    occupancy_pct: float | None = None

    if ptxas_bin and target_accelerator.startswith("sm_") and ptx_texts:
        max_regs: int | None = None
        for idx, text in enumerate(ptx_texts):
            if ".entry" not in text:
                continue
            ptx_path = work_dir / f"{name}_{idx}.ptx"
            cubin_path = work_dir / f"{name}_{idx}.cubin"
            ptx_path.write_text(text, encoding="utf-8")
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
            )
            if proc.returncode == 0:
                r, sp, st = parse_ptxas_verbose(proc.stderr + "\n" + proc.stdout)
                if r is not None:
                    max_regs = r if max_regs is None else max(max_regs, r)
                spill_bytes += sp
                stack_bytes += st
        if max_regs is not None:
            regs = max_regs
            occupancy_pct = estimate_sm_occupancy_pct(regs, target_accelerator)

    return TuneVariantMetrics(
        name=name,
        strategy=strategy,
        loop_unroll=loop_unroll,
        ptx_insns=ptx_insns,
        v4_mem_insns=v4_mem_insns,
        b8_mem_insns=b8_mem_insns,
        div_insns=div_insns,
        branch_insns=branch_insns,
        call_insns=call_insns,
        local_mem_insns=local_mem_insns,
        ptx_reg_decls=ptx_reg_decls,
        regs=regs,
        spill_bytes=spill_bytes,
        stack_bytes=stack_bytes,
        occupancy_pct=occupancy_pct,
    )


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats with `None` for strict RFC 8259 JSON."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_json_value(v) for v in obj)
    return obj


def extract_ptx_entry_symbols(ptx_texts: Sequence[str]) -> list[str]:
    """Extract deduplicated PTX `.entry` symbol names in first-seen order."""
    seen: set[str] = set()
    symbols: list[str] = []
    for text in ptx_texts:
        cleaned = _PTX_COMMENT_RE.sub(
            lambda m: "\n" if "\n" in m.group(0) else " ",
            text,
        )
        for match in _PTX_ENTRY_SYMBOL_RE.finditer(cleaned):
            sym = match.group(1)
            if sym not in seen:
                seen.add(sym)
                symbols.append(sym)
    return symbols


def _probe_local_cuda_harness() -> bool:
    """Return True iff a local NVIDIA CUDA driver/GPU appears available."""
    has_lib = (
        ctypes.util.find_library("cuda") is not None
        or Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").exists()
    )
    if not has_lib:
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    proc = subprocess.run([nvidia_smi, "-L"], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _validate_positive_finite_float(val: Any, field_name: str, variant: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"Invalid {field_name} for variant {variant!r}: expected positive finite number"
        )
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(
            f"Invalid {field_name} for variant {variant!r}: expected > 0 and finite, got {val!r}"
        ) from exc
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(
            f"Invalid {field_name} for variant {variant!r}: expected > 0 and finite, got {val!r}"
        )
    return fval


def _validate_nonneg_int(val: Any, field_name: str, variant: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(
            f"Invalid {field_name} for variant {variant!r}: expected non-negative int, got {val!r}"
        )
    return val


def _parse_bench_results_payload(
    raw_json: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Parse flat or envelope benchmark results JSON into `(variant_entries, bench_metadata)`."""
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid benchmark results JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Invalid benchmark results JSON: top-level value must be a JSON object")

    if "variants" in parsed:
        raw_variants = parsed["variants"]
        if not isinstance(raw_variants, dict):
            raise ValueError("Invalid benchmark results JSON: 'variants' must be a JSON object")
        metadata = {k: v for k, v in parsed.items() if k != "variants"} or None
        return raw_variants, metadata

    return parsed, None


def _hydrate_bench_metrics(
    evaluated: Sequence[TuneVariantMetrics],
    entries: dict[str, Any],
    *,
    target_accelerator: str,
    max_abs_diff_tol: float,
    ptxas_available: bool,
) -> tuple[list[TuneVariantMetrics], bool]:
    """Attach validated empirical timings, parity gate status, and optional `ptxas` metrics."""
    hydrated: list[TuneVariantMetrics] = []
    any_ptxas_hydrated = ptxas_available

    for v in evaluated:
        if v.name not in entries or not isinstance(entries[v.name], dict):
            raise ValueError(f"Missing benchmark timing entry for variant {v.name!r}")
        entry = entries[v.name]
        latency_us = _validate_positive_finite_float(entry.get("latency_us"), "latency_us", v.name)

        raw_diff = entry.get("max_abs_diff")
        if raw_diff is None:
            max_abs_diff: float | None = None
            bench_ok = True
        else:
            if isinstance(raw_diff, bool) or not isinstance(raw_diff, (int, float)):
                raise ValueError(
                    f"Invalid max_abs_diff for variant {v.name!r}: "
                    f"expected number, got {raw_diff!r}"
                )
            try:
                diff_val = float(raw_diff)
            except OverflowError:
                diff_val = math.inf
            max_abs_diff = diff_val
            bench_ok = math.isfinite(diff_val) and 0.0 <= diff_val <= max_abs_diff_tol

        regs = v.regs
        spill_bytes = v.spill_bytes
        stack_bytes = v.stack_bytes
        occupancy_pct = v.occupancy_pct

        if entry.get("regs") is not None:
            regs = _validate_nonneg_int(entry["regs"], "regs", v.name)
            occupancy_pct = estimate_sm_occupancy_pct(regs, target_accelerator)
            any_ptxas_hydrated = True
        if entry.get("spill_bytes") is not None:
            spill_bytes = _validate_nonneg_int(entry["spill_bytes"], "spill_bytes", v.name)
            any_ptxas_hydrated = True
        if entry.get("stack_bytes") is not None:
            stack_bytes = _validate_nonneg_int(entry["stack_bytes"], "stack_bytes", v.name)
            any_ptxas_hydrated = True

        hydrated.append(
            replace(
                v,
                regs=regs,
                spill_bytes=spill_bytes,
                stack_bytes=stack_bytes,
                occupancy_pct=occupancy_pct,
                latency_us=latency_us,
                max_abs_diff=max_abs_diff,
                bench_ok=bench_ok,
            )
        )

    native = next((v for v in hydrated if v.name == "native_assume"), None)
    native_lat = (
        native.latency_us
        if native is not None
        and native.bench_ok is not False
        and native.latency_us is not None
        and native.latency_us > 0.0
        else None
    )

    with_speedup: list[TuneVariantMetrics] = []
    for v in hydrated:
        if (
            native_lat is not None
            and v.bench_ok is not False
            and v.latency_us is not None
            and v.latency_us > 0.0
        ):
            speedup: float | None = native_lat / v.latency_us
        else:
            speedup = None
        with_speedup.append(replace(v, speedup_vs_native=speedup))

    return with_speedup, any_ptxas_hydrated


def _stage_variants_manifest(
    stage_root: Path,
    *,
    source_file: Path,
    target_accelerator: str,
    compiled_variants: Sequence[tuple[TuneVariantMetrics, list[str], Path]],
) -> Path:
    """Write per-variant PTX/cubin files and `manifest.json` into `stage_root`."""
    stage_root.mkdir(parents=True, exist_ok=True)
    manifest_variants: list[dict[str, Any]] = []

    for metrics, ptx_texts, var_dir in compiled_variants:
        v_stage_dir = stage_root / metrics.name
        v_stage_dir.mkdir(parents=True, exist_ok=True)
        ptx_paths: list[str] = []
        cubin_paths: list[str] = []

        for idx, text in enumerate(ptx_texts):
            ptx_out = v_stage_dir / f"{metrics.name}_{idx}.ptx"
            ptx_out.write_text(text, encoding="utf-8")
            ptx_paths.append(str(ptx_out.resolve()))

            src_cubin = var_dir / f"{metrics.name}_{idx}.cubin"
            if src_cubin.is_file() and src_cubin.stat().st_size > 0:
                cubin_out = v_stage_dir / f"{metrics.name}_{idx}.cubin"
                shutil.copy2(src_cubin, cubin_out)
                cubin_paths.append(str(cubin_out.resolve()))

        manifest_variants.append(
            {
                "name": metrics.name,
                "strategy": metrics.strategy,
                "loop_unroll": metrics.loop_unroll,
                "ptx_paths": ptx_paths,
                "cubin_paths": cubin_paths,
                "entry_symbols": extract_ptx_entry_symbols(ptx_texts),
            }
        )

    manifest = {
        "source_file": str(source_file),
        "target_accelerator": target_accelerator,
        "variants": manifest_variants,
    }
    manifest_path = stage_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _run_bench_cmd(bench_cmd: str, *, manifest_path: Path, work_dir: Path) -> str:
    """Execute user-provided `--bench-cmd` and return raw timing JSON text."""
    results_out = work_dir / "bench_cmd_results.json"
    cmd_str = bench_cmd.replace("{manifest}", shlex.quote(str(manifest_path)))
    env = os.environ.copy()
    env["MOVER_TUNE_MANIFEST"] = str(manifest_path)
    env["MOVER_TUNE_RESULTS"] = str(results_out)

    proc = subprocess.run(cmd_str, shell=True, capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "no output"
        raise ValueError(f"--bench-cmd failed with exit code {proc.returncode}: {detail}")

    if results_out.is_file() and results_out.stat().st_size > 0:
        return results_out.read_text(encoding="utf-8")
    if proc.stdout.strip():
        return proc.stdout.strip()
    raise ValueError("--bench-cmd produced no timing JSON on stdout or MOVER_TUNE_RESULTS")


def _dominates(a: TuneVariantMetrics, b: TuneVariantMetrics) -> bool:
    oa = a.objective_tuple()
    ob = b.objective_tuple()
    return all(x <= y for x, y in zip(oa, ob, strict=True)) and any(
        x < y for x, y in zip(oa, ob, strict=True)
    )


def _empirical_objective(v: TuneVariantMetrics) -> tuple[float, int, int, int]:
    lat = v.latency_us if v.latency_us is not None else math.inf
    return (lat, v.spill_bytes, v.local_mem_insns + v.stack_bytes, v.ptx_insns)


def _dominates_empirical(a: TuneVariantMetrics, b: TuneVariantMetrics) -> bool:
    oa = _empirical_objective(a)
    ob = _empirical_objective(b)
    return all(x <= y for x, y in zip(oa, ob, strict=True)) and any(
        x < y for x, y in zip(oa, ob, strict=True)
    )


def rank_tune_variants(
    variants: Sequence[TuneVariantMetrics],
    *,
    empirical: bool = False,
) -> tuple[list[TuneVariantMetrics], list[str], str | None]:
    """Compute Pareto optimality and deterministic ranking over evaluated variants."""
    if not variants:
        return [], [], None

    order_idx = {v.name: i for i, v in enumerate(variants)}
    if not empirical:
        is_pareto: dict[str, bool] = {}
        for v in variants:
            dominated = any(_dominates(other, v) for other in variants if other.name != v.name)
            is_pareto[v.name] = not dominated

        sorted_vars = sorted(
            variants,
            key=lambda v: (v.objective_tuple(), order_idx[v.name]),
        )
        ranked: list[TuneVariantMetrics] = []
        for idx, v in enumerate(sorted_vars, start=1):
            ranked.append(replace(v, pareto_optimal=is_pareto[v.name], rank=idx))

        pareto_frontier = [v.name for v in ranked if v.pareto_optimal]
        recommended = ranked[0].name if ranked else None
        return ranked, pareto_frontier, recommended

    def _is_valid_empirical(v: TuneVariantMetrics) -> bool:
        return (
            v.bench_ok is not False
            and v.latency_us is not None
            and not isinstance(v.latency_us, bool)
            and math.isfinite(v.latency_us)
            and v.latency_us > 0.0
        )

    valid = [v for v in variants if _is_valid_empirical(v)]
    disqualified = [v for v in variants if not _is_valid_empirical(v)]
    if not valid:
        disq_ranked = [replace(v, pareto_optimal=False, rank=0) for v in disqualified]
        return disq_ranked, [], None

    emp_pareto: dict[str, bool] = {}
    for v in valid:
        dominated = any(_dominates_empirical(other, v) for other in valid if other.name != v.name)
        emp_pareto[v.name] = not dominated

    sorted_valid = sorted(
        valid,
        key=lambda v: (_empirical_objective(v), order_idx[v.name]),
    )
    ranked_emp: list[TuneVariantMetrics] = []
    for idx, v in enumerate(sorted_valid, start=1):
        ranked_emp.append(replace(v, pareto_optimal=emp_pareto[v.name], rank=idx))
    for v in disqualified:
        ranked_emp.append(replace(v, pareto_optimal=False, rank=0))

    pareto_frontier = [v.name for v in ranked_emp if v.pareto_optimal]
    recommended = ranked_emp[0].name
    return ranked_emp, pareto_frontier, recommended


def _compile_native_assume_ptx(
    compile_src: Path,
    *,
    opt_level: int,
    target_accelerator: str,
    include_dirs: list[Path] | None,
    mojo_bin: Path | None,
    work_dir: Path,
) -> list[str]:
    """Compile `compile_src` with native `mojo build -O<opt> --emit asm -D MOVER_MODE=assume`."""
    mojo = find_mojo_binary(mojo_bin)
    inc_dirs = [default_mojo_include_dir(), *(include_dirs or [])]
    asm_out = work_dir / f"{compile_src.stem}_native_assume.s"
    cmd = [
        str(mojo),
        "build",
        f"-O{opt_level}",
        "--emit",
        "asm",
        "-D",
        "MOVER_MODE=assume",
        "--target-accelerator",
        target_accelerator,
    ]
    for inc in inc_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(compile_src), "-o", str(asm_out)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "mojo build --emit asm failed"
        raise MojoCompileError(f"mojo native_assume failed (exit {proc.returncode}):\n{msg}")

    # Collect GPU sidecar `.ptx` files emitted alongside `asm_out`.
    prefix = f"{asm_out.stem}_"
    ptx_files = sorted(
        p for p in work_dir.glob(f"{prefix}*.ptx") if p.is_file() and p.stat().st_size > 0
    )
    if not ptx_files:
        ptx_files = sorted(
            p for p in work_dir.glob("*.ptx") if p.is_file() and p.stat().st_size > 0
        )
    if ptx_files:
        return [p.read_text(encoding="utf-8") for p in ptx_files]
    if asm_out.is_file():
        return [asm_out.read_text(encoding="utf-8")]
    return []


def tune_file(
    source: Path,
    *,
    target_accelerator: str | None,
    variants: Sequence[str] | str | None = None,
    opt_level: int = 3,
    include_dirs: list[Path] | None = None,
    timeout_ms: int = 5000,
    desugar_comments: bool = False,
    forbid_axioms: bool = False,
    deny_warnings: bool = False,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    mojo_bin: Path | None = None,
    bench: bool = False,
    bench_cmd: str | None = None,
    bench_results: str | Path | None = None,
    emit_variants_dir: str | Path | None = None,
    max_abs_diff_tol: float = 0.0,
) -> TuneReport:
    """Run single-verify multi-variant Pareto GPU tuning on `source`."""
    src_abs = source.resolve()
    if not src_abs.exists():
        raise FileNotFoundError(f"Mojo source file not found: {src_abs}")
    if not target_accelerator:
        raise ValueError("--target-accelerator is required for `mover tune` (e.g. sm_80)")
    validate_mcpu(target_accelerator)
    if not re.match(r"^(?:sm_\d+[a-z]?|gfx[0-9a-z]+)$", target_accelerator):
        raise ValueError(
            f"Invalid GPU --target-accelerator {target_accelerator!r}; "
            "expected NVIDIA `sm_*` (e.g. sm_75, sm_80, sm_89) or AMD `gfx*` (e.g. gfx942)"
        )
    selected_variants = validate_tune_variants(variants)

    if isinstance(max_abs_diff_tol, bool) or not isinstance(max_abs_diff_tol, (int, float)):
        raise ValueError(
            f"Invalid --max-abs-diff-tol {max_abs_diff_tol!r}: "
            "expected a finite non-negative number"
        )
    try:
        tol = float(max_abs_diff_tol)
    except OverflowError as exc:
        raise ValueError(
            f"Invalid --max-abs-diff-tol {max_abs_diff_tol!r}: "
            "expected a finite non-negative number"
        ) from exc
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(
            f"Invalid --max-abs-diff-tol {max_abs_diff_tol!r}: "
            "expected a finite non-negative number"
        )

    if bench_cmd is not None and bench_results is not None:
        raise ValueError("Cannot specify both --bench-cmd and --bench-results")

    bench_results_path: Path | None = None
    if bench_results is not None:
        bench_results_path = Path(bench_results).resolve()
        if not bench_results_path.is_file():
            raise FileNotFoundError(f"Benchmark results file not found: {bench_results_path}")

    if bench and bench_cmd is None and bench_results_path is None:
        if not _probe_local_cuda_harness():
            raise ValueError(
                "Empirical --bench requires --bench-cmd <cmd> or --bench-results <path.json> "
                "(no local CUDA benchmarking harness available)"
            )
        raise ValueError(
            "Empirical --bench requires --bench-cmd <cmd> or --bench-results <path.json> "
            "(no generic local kernel input generator is available)"
        )

    ptxas_bin = shutil.which("ptxas") if target_accelerator.startswith("sm_") else None
    ptxas_available = ptxas_bin is not None

    with tempfile.TemporaryDirectory(prefix="mover_tune_") as tmp_dir:
        work_dir = Path(tmp_dir)
        compile_src, desugar_res = _prepare_source(
            src_abs, desugar_comments=desugar_comments, cache_dir=work_dir
        )
        eff_inc_dirs = _with_orig_source_include(src_abs, compile_src, include_dirs)
        ll_path = emit_verify_llvm(
            compile_src,
            cache_dir=work_dir,
            include_dirs=eff_inc_dirs,
            mojo_bin=mojo_bin,
            target_accelerator=target_accelerator,
            import_root_dir=src_abs.parent,
        )
        target_src_str = str(compile_src.resolve())
        sidecars = _sidecar_ll_paths(ll_path)
        host_ir = ll_path.read_text(encoding="utf-8")
        vir_module = parse_llvm_ir(host_ir, target_source=target_src_str)
        sidecar_irs: list[str] = []
        for sidecar in sidecars:
            sc_ir = sidecar.read_text(encoding="utf-8")
            sidecar_irs.append(sc_ir)
            side_mod = parse_llvm_ir(sc_ir, target_source=target_src_str)
            _merge_sidecar_vir(vir_module, side_mod)

        # Single Z3 verification pass (verify_passes == 1).
        z3_cache = VerificationCache(cache_dir) if use_cache else None
        report = verify_module(
            vir_module, timeout_ms=timeout_ms, collect_facts=True, cache=z3_cache
        )
        verify_passes = 1

        if desugar_res is not None:
            report = _remap_report_locs(
                report,
                orig_source=src_abs,
                shadow_source=compile_src,
                desugar=desugar_res,
            )
        else:
            _append_unparsed_comment_warnings(report, src_abs)

        if "native_assume" not in selected_variants:
            _suppress_resolved_lowering_warnings(report)

        # Verify-before-bench fail-closed gate: never compile, stage, or benchmark unverified code.
        if not report.passes_policy(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings):
            return TuneReport(
                ok=False,
                source_file=str(src_abs),
                target_accelerator=target_accelerator,
                ptxas_available=ptxas_available,
                verify_passes=verify_passes,
                verification=report,
                recommended=None,
                pareto_frontier=[],
                variants=[],
            )

        facts = report.proven_facts or ProvenModuleFacts()
        gpu_irs = sidecar_irs if sidecar_irs else [host_ir]
        evaluated: list[TuneVariantMetrics] = []
        compiled_variants: list[tuple[TuneVariantMetrics, list[str], Path]] = []

        for var_name in selected_variants:
            var_dir = work_dir / var_name
            var_dir.mkdir(parents=True, exist_ok=True)
            unroll_arg = _VARIANT_UNROLL_MAP[var_name]
            if var_name == "native_assume":
                ptx_texts = _compile_native_assume_ptx(
                    compile_src,
                    opt_level=opt_level,
                    target_accelerator=target_accelerator,
                    include_dirs=eff_inc_dirs,
                    mojo_bin=mojo_bin,
                    work_dir=var_dir,
                )
                metrics = _collect_ptx_metrics(
                    ptx_texts,
                    name=var_name,
                    strategy="native_assume",
                    loop_unroll=None,
                    target_accelerator=target_accelerator,
                    ptxas_bin=ptxas_bin,
                    work_dir=var_dir,
                )
            else:
                ptx_texts = []
                for raw_ir in gpu_irs:
                    lowered = lower_llvm_ir(
                        raw_ir, facts, mcpu=None, loop_unroll=unroll_arg or "auto"
                    )
                    verify_llvm_ir_syntax(lowered.ir_text)
                    opt_ir = optimize_llvm_ir(lowered.ir_text, opt_level=opt_level, mcpu=None)
                    ptx_text = compile_llvm_ir_to_asm(
                        opt_ir,
                        opt_level=opt_level,
                        target_accelerator=target_accelerator,
                        mcpu=None,
                    )
                    ptx_texts.append(ptx_text)
                metrics = _collect_ptx_metrics(
                    ptx_texts,
                    name=var_name,
                    strategy="lower",
                    loop_unroll=unroll_arg,
                    target_accelerator=target_accelerator,
                    ptxas_bin=ptxas_bin,
                    work_dir=var_dir,
                )
            evaluated.append(metrics)
            compiled_variants.append((metrics, ptx_texts, var_dir))

        manifest_path: Path | None = None
        if emit_variants_dir is not None or bench_cmd is not None:
            stage_root = (
                Path(emit_variants_dir).resolve()
                if emit_variants_dir is not None
                else work_dir / "staged_variants"
            )
            manifest_path = _stage_variants_manifest(
                stage_root,
                source_file=src_abs,
                target_accelerator=target_accelerator,
                compiled_variants=compiled_variants,
            )

        selection_mode: Literal["advisory", "empirical"] = "advisory"
        bench_backend: str | None = None
        bench_metadata: dict[str, Any] | None = None

        if bench_cmd is not None:
            assert manifest_path is not None
            raw_json = _run_bench_cmd(bench_cmd, manifest_path=manifest_path, work_dir=work_dir)
            entries, bench_metadata = _parse_bench_results_payload(raw_json)
            evaluated, ptxas_available = _hydrate_bench_metrics(
                evaluated,
                entries,
                target_accelerator=target_accelerator,
                max_abs_diff_tol=tol,
                ptxas_available=ptxas_available,
            )
            selection_mode = "empirical"
            bench_backend = "bench_cmd"
        elif bench_results_path is not None:
            raw_json = bench_results_path.read_text(encoding="utf-8")
            entries, bench_metadata = _parse_bench_results_payload(raw_json)
            evaluated, ptxas_available = _hydrate_bench_metrics(
                evaluated,
                entries,
                target_accelerator=target_accelerator,
                max_abs_diff_tol=tol,
                ptxas_available=ptxas_available,
            )
            selection_mode = "empirical"
            bench_backend = "results_json"

        is_empirical = selection_mode == "empirical"
        ranked, pareto_frontier, recommended = rank_tune_variants(evaluated, empirical=is_empirical)
        ok = (recommended is not None) if is_empirical else True
        return TuneReport(
            ok=ok,
            source_file=str(src_abs),
            target_accelerator=target_accelerator,
            ptxas_available=ptxas_available,
            verify_passes=verify_passes,
            verification=report,
            recommended=recommended,
            pareto_frontier=pareto_frontier,
            variants=ranked,
            selection_mode=selection_mode,
            bench_backend=bench_backend,
            bench_metadata=bench_metadata,
        )
