"""End-to-end orchestration for `mover verify` and `mover build`."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from mover.desugar import DesugarResult, desugar_mojo_source
from mover.divergence import DivergenceWarning
from mover.ir_lower import (
    IRLoweringError,
    LoweringStats,
    compile_llvm_ir_to_asm,
    lower_llvm_ir,
    optimize_llvm_ir,
    verify_llvm_ir_syntax,
)
from mover.llvm_parser import parse_llvm_ir
from mover.prover import (
    AxiomRecord,
    EntrypointPrecondition,
    ObligationResult,
    ProvenModuleFacts,
    VerificationReport,
    verify_module,
)
from mover.vir import SourceLoc

__all__ = ["IRLoweringError"]


class MojoCompileError(RuntimeError):
    """Raised when the underlying `mojo build` invocation fails."""


def find_mojo_binary(explicit: Path | None = None) -> Path:
    """Locate the `mojo` binary (preferring the active virtual environment)."""
    if explicit is not None:
        return explicit
    venv_mojo = Path(sys.executable).resolve().parent / "mojo"
    if venv_mojo.exists():
        return venv_mojo
    which_mojo = shutil.which("mojo")
    if which_mojo is not None:
        return Path(which_mojo)
    raise FileNotFoundError("Could not locate `mojo` executable in .venv or PATH")


def default_mojo_include_dir() -> Path:
    """Return the bundled `mojo/` directory containing the `mover` Mojo package."""
    # src/mover/pipeline.py -> repo_root/mojo
    candidate = Path(__file__).resolve().parents[2] / "mojo"
    if candidate.is_dir():
        return candidate
    return Path.cwd() / "mojo"


def _accel_slug(target_accelerator: str | None) -> str:
    if not target_accelerator:
        return "host"
    return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in target_accelerator)


def _sidecar_ll_paths(ll_path: Path) -> list[Path]:
    """Return sorted GPU kernel sidecar `.ll` files emitted alongside `ll_path`."""
    prefix = f"{ll_path.stem}_"
    return sorted(p for p in ll_path.parent.glob(f"{prefix}*.ll") if p != ll_path)


def emit_verify_llvm(
    source: Path,
    *,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    target_accelerator: str | None = None,
) -> Path:
    """Compile `source` with `-D MOVER_MODE=verify --emit llvm -g1` into a cache `.ll` file."""
    src_abs = source.resolve()
    if not src_abs.exists():
        raise FileNotFoundError(f"Mojo source file not found: {src_abs}")

    out_dir = cache_dir if cache_dir is not None else Path.cwd() / ".mover-cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(src_abs).encode()).hexdigest()[:12]
    accel = _accel_slug(target_accelerator)
    ll_path = out_dir / f"{src_abs.stem}_{digest}_{accel}.verify.ll"

    # Remove stale GPU kernel sidecar IR files from prior runs of this source/target.
    for old_sidecar in _sidecar_ll_paths(ll_path):
        old_sidecar.unlink(missing_ok=True)

    mojo = find_mojo_binary(mojo_bin)
    inc_dirs = [default_mojo_include_dir(), *(include_dirs or [])]

    cmd = [
        str(mojo),
        "build",
        "--emit",
        "llvm",
        "-g1",
        "-D",
        "MOVER_MODE=verify",
    ]
    if target_accelerator:
        cmd.extend(["--target-accelerator", target_accelerator])
    for inc in inc_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(src_abs), "-o", str(ll_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "mojo build failed"
        raise MojoCompileError(f"mojo --emit llvm failed (exit {proc.returncode}):\n{msg}")
    return ll_path


def _prepare_source(
    source: Path,
    *,
    desugar_comments: bool,
    cache_dir: Path | None,
) -> tuple[Path, DesugarResult | None]:
    src_abs = source.resolve()
    if not src_abs.exists():
        raise FileNotFoundError(f"Mojo source file not found: {src_abs}")
    if not desugar_comments:
        return src_abs, None

    out_dir = cache_dir if cache_dir is not None else Path.cwd() / ".mover-cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(src_abs).encode()).hexdigest()[:12]
    desugared_path = out_dir / f"{src_abs.stem}_{digest}.desugared.mojo"
    res = desugar_mojo_source(src_abs.read_text(encoding="utf-8"))
    desugared_path.write_text(res.source, encoding="utf-8")
    return desugared_path, res


def _remap_report_locs(
    report: VerificationReport,
    *,
    orig_source: Path,
    shadow_source: Path,
    desugar: DesugarResult,
) -> VerificationReport:
    orig_str = str(orig_source.resolve())
    shadow_str = str(shadow_source.resolve())

    def remap(loc: SourceLoc | None) -> SourceLoc | None:
        if loc is None:
            return None
        if loc.file == shadow_str or loc.file.endswith(shadow_source.name):
            mapped_line = desugar.line_map.get(loc.line, loc.line)
            return SourceLoc(file=orig_str, line=mapped_line, column=0)
        return loc

    return VerificationReport(
        source_file=orig_str,
        functions_checked=list(report.functions_checked),
        obligations=[
            ObligationResult(
                kind=ob.kind,
                function=ob.function,
                loc=remap(ob.loc),
                status=ob.status,
                detail=ob.detail,
                counterexample=dict(ob.counterexample),
            )
            for ob in report.obligations
        ],
        axioms=[
            AxiomRecord(function=ax.function, loc=remap(ax.loc), reason=ax.reason)
            for ax in report.axioms
        ],
        entrypoint_preconditions=[
            EntrypointPrecondition(
                function=ep.function,
                loc=remap(ep.loc),
                requires_count=ep.requires_count,
            )
            for ep in report.entrypoint_preconditions
        ],
        warnings=[
            DivergenceWarning(
                function=w.function,
                loc=remap(w.loc),
                kind=w.kind,
                reason=w.reason,
                code=w.code,
            )
            for w in report.warnings
        ],
        function_symbols=dict(report.function_symbols),
        proven_facts=report.proven_facts,
    )


def verify_file(
    source: Path,
    *,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    desugar_comments: bool = False,
    target_accelerator: str | None = None,
    collect_facts: bool = False,
) -> VerificationReport:
    """Extract unoptimized LLVM IR from `source` and verify all mover contracts with Z3."""
    compile_src, desugar_res = _prepare_source(
        source, desugar_comments=desugar_comments, cache_dir=cache_dir
    )
    ll_path = emit_verify_llvm(
        compile_src,
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        mojo_bin=mojo_bin,
        target_accelerator=target_accelerator,
    )
    target_src_str = str(compile_src.resolve())
    ir_text = ll_path.read_text(encoding="utf-8")
    vir_module = parse_llvm_ir(ir_text, target_source=target_src_str)
    for sidecar in _sidecar_ll_paths(ll_path):
        side_mod = parse_llvm_ir(sidecar.read_text(encoding="utf-8"), target_source=target_src_str)
        for fn_name, fn_obj in side_mod.functions.items():
            if fn_name not in vir_module.functions or fn_obj.is_user_defined:
                vir_module.functions[fn_name] = fn_obj
    report = verify_module(vir_module, timeout_ms=timeout_ms, collect_facts=collect_facts)
    if desugar_res is not None:
        return _remap_report_locs(
            report,
            orig_source=source,
            shadow_source=compile_src,
            desugar=desugar_res,
        )
    return report


def build_verified(
    source: Path,
    output: Path,
    *,
    emit: str = "exe",
    opt_level: int = 3,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    desugar_comments: bool = False,
    forbid_axioms: bool = False,
    deny_warnings: bool = False,
    target_accelerator: str | None = None,
) -> VerificationReport:
    """Verify `source`, and if obligations pass policy, compile with `MOVER_MODE=assume`."""
    compile_src, desugar_res = _prepare_source(
        source, desugar_comments=desugar_comments, cache_dir=cache_dir
    )
    report = verify_file(
        source,
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        mojo_bin=mojo_bin,
        timeout_ms=timeout_ms,
        desugar_comments=desugar_comments,
        target_accelerator=target_accelerator,
    )
    if not report.passes_policy(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings):
        return report

    src_abs = compile_src.resolve()
    mojo = find_mojo_binary(mojo_bin)
    inc_dirs = [default_mojo_include_dir(), *(include_dirs or [])]
    _ = desugar_res

    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(mojo),
        "build",
        f"-O{opt_level}",
        "--emit",
        emit,
        "-D",
        "MOVER_MODE=assume",
    ]
    if target_accelerator:
        cmd.extend(["--target-accelerator", target_accelerator])
    for inc in inc_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(src_abs), "-o", str(output)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "mojo build failed"
        raise MojoCompileError(f"verified mojo build failed (exit {proc.returncode}):\n{msg}")
    return report


@dataclass
class LowerReport:
    """Result of `mover lower` (Phase 2A verified LLVM IR lowering + opt/llc)."""

    verification: VerificationReport
    stats: LoweringStats
    output_paths: list[Path]


def lower_verified(
    source: Path,
    output: Path,
    *,
    emit: str = "llvm",
    opt_level: int = 3,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    desugar_comments: bool = False,
    forbid_axioms: bool = False,
    deny_warnings: bool = False,
    target_accelerator: str | None = None,
) -> LowerReport:
    """Verify `source`, apply Phase 2A Z3-proven LLVM IR lowering, and run `opt-20`/`llc-20`.

    Refuses to lower or emit any output if verification or policy fails.
    """
    if emit not in ("llvm", "asm"):
        raise ValueError(
            f"Unsupported `mover lower --emit` mode: {emit!r} (expected 'llvm' or 'asm')"
        )

    compile_src, desugar_res = _prepare_source(
        source, desugar_comments=desugar_comments, cache_dir=cache_dir
    )
    ll_path = emit_verify_llvm(
        compile_src,
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        mojo_bin=mojo_bin,
        target_accelerator=target_accelerator,
    )
    target_src_str = str(compile_src.resolve())
    sidecars = _sidecar_ll_paths(ll_path)

    # Parse host IR + GPU sidecars into a unified VIRModule for sound verification + fact export.
    host_ir = ll_path.read_text(encoding="utf-8")
    vir_module = parse_llvm_ir(host_ir, target_source=target_src_str)
    for sidecar in sidecars:
        side_mod = parse_llvm_ir(sidecar.read_text(encoding="utf-8"), target_source=target_src_str)
        for fn_name, fn_obj in side_mod.functions.items():
            if fn_name not in vir_module.functions or fn_obj.is_user_defined:
                vir_module.functions[fn_name] = fn_obj

    report = verify_module(vir_module, timeout_ms=timeout_ms, collect_facts=True)
    if desugar_res is not None:
        report = _remap_report_locs(
            report,
            orig_source=source,
            shadow_source=compile_src,
            desugar=desugar_res,
        )

    agg_stats = LoweringStats()
    if not report.passes_policy(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings):
        return LowerReport(verification=report, stats=agg_stats, output_paths=[])

    facts = report.proven_facts or ProvenModuleFacts()
    output.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def _process_one(raw_ir: str, *, accel: str | None) -> str:
        lowered = lower_llvm_ir(raw_ir, facts)
        agg_stats.merge(lowered.stats)
        verify_llvm_ir_syntax(lowered.ir_text)
        opt_ir = optimize_llvm_ir(lowered.ir_text, opt_level=opt_level)
        if emit == "asm":
            return compile_llvm_ir_to_asm(opt_ir, opt_level=opt_level, target_accelerator=accel)
        return opt_ir

    if target_accelerator and sidecars:
        if len(sidecars) == 1:
            rendered = _process_one(
                sidecars[0].read_text(encoding="utf-8"), accel=target_accelerator
            )
            output.write_text(rendered, encoding="utf-8")
            written.append(output)
        else:
            ext = ".ptx" if emit == "asm" else ".ll"
            prefix = f"{ll_path.stem}_"
            combined_parts: list[str] = []
            for sidecar in sidecars:
                slug = sidecar.stem.removeprefix(prefix).removesuffix(".nvptx")
                rendered = _process_one(
                    sidecar.read_text(encoding="utf-8"), accel=target_accelerator
                )
                out_p = output.parent / f"{output.stem}_{slug}{ext}"
                out_p.write_text(rendered, encoding="utf-8")
                written.append(out_p)
                combined_parts.append(f"// === {slug} ===\n{rendered}")
            output.write_text("\n".join(combined_parts), encoding="utf-8")
    else:
        rendered = _process_one(host_ir, accel=None)
        output.write_text(rendered, encoding="utf-8")
        written.append(output)

    return LowerReport(verification=report, stats=agg_stats, output_paths=written)
