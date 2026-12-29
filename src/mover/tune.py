"""Closed-loop proof-guided GPU auto-tuner (`mover tune`, Phase 7.4 / F37).

Single-verify multi-variant Pareto search:
  1. Verifies the Mojo file **exactly once** (`verify_passes == 1`) with Z3, exporting
     `ProvenModuleFacts`.
  2. Fails closed on any failing obligation or policy violation (`--forbid-axioms`,
     `--deny-warnings`) without emitting any variant recommendation.
  3. Compiles each requested GPU variant without re-running Z3:
       - `native_assume`        : `mojo build -O<opt> --emit asm -D MOVER_MODE=assume`
       - `lower_auto`           : Phase 2A IR lowering (`--loop-unroll auto`)
       - `lower_unroll_disable` : Phase 2A IR lowering (`--loop-unroll disable`)
       - `lower_unroll_2`       : Phase 2A IR lowering (`--loop-unroll 2`)
       - `lower_unroll_4`       : Phase 2A IR lowering (`--loop-unroll 4`)
  4. Collects static PTX metrics (`ptx_insns`, `v4_mem_insns`, `b8_mem_insns`, `div_insns`,
     `branch_insns`, `local_mem_insns`, `ptx_reg_decls`) plus `ptxas --verbose` metrics
     (`regs`, `spill_bytes`, `stack_bytes`, `occupancy_pct`) when `ptxas` is in `PATH`.
  5. Ranks variants on the Pareto frontier using:
       `(spill_bytes, local_mem_insns + stack_bytes, -occupancy_pct,
         b8_mem_insns, div_insns, ptx_insns)`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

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
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_STORES_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores")
_PTXAS_SPILL_LOADS_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+loads")
_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")


@dataclass(frozen=True)
class TuneVariantMetrics:
    """Static PTX and optional `ptxas` metrics for a single compiled GPU variant."""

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
                round(self.occupancy_pct, 2) if self.occupancy_pct is not None else None
            ),
            "pareto_optimal": self.pareto_optimal,
            "rank": self.rank,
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
    selection_mode: str = "advisory"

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
        if not self.ok:
            lines.append("Tuning aborted: refusing to recommend variants for unverified kernel.")
            return "\n".join(lines)

        ptxas_note = "ptxas --verbose" if self.ptxas_available else "offline PTX-only (no ptxas)"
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
        for raw_ln in text.splitlines():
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


def _dominates(a: TuneVariantMetrics, b: TuneVariantMetrics) -> bool:
    oa = a.objective_tuple()
    ob = b.objective_tuple()
    return all(x <= y for x, y in zip(oa, ob, strict=True)) and any(
        x < y for x, y in zip(oa, ob, strict=True)
    )


def rank_tune_variants(
    variants: Sequence[TuneVariantMetrics],
) -> tuple[list[TuneVariantMetrics], list[str], str | None]:
    """Compute Pareto optimality and deterministic ranking over evaluated variants."""
    if not variants:
        return [], [], None

    order_idx = {v.name: i for i, v in enumerate(variants)}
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

        ranked, pareto_frontier, recommended = rank_tune_variants(evaluated)
        return TuneReport(
            ok=True,
            source_file=str(src_abs),
            target_accelerator=target_accelerator,
            ptxas_available=ptxas_available,
            verify_passes=verify_passes,
            verification=report,
            recommended=recommended,
            pareto_frontier=pareto_frontier,
            variants=ranked,
        )
