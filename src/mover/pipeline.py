"""End-to-end orchestration for `mover verify` and `mover build`."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from mover.llvm_parser import parse_llvm_ir
from mover.prover import VerificationReport, verify_module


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


def emit_verify_llvm(
    source: Path,
    *,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
) -> Path:
    """Compile `source` with `-D MOVER_MODE=verify --emit llvm -g1` into a cache `.ll` file."""
    src_abs = source.resolve()
    if not src_abs.exists():
        raise FileNotFoundError(f"Mojo source file not found: {src_abs}")

    out_dir = cache_dir if cache_dir is not None else Path.cwd() / ".mover-cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(src_abs).encode()).hexdigest()[:12]
    ll_path = out_dir / f"{src_abs.stem}_{digest}.verify.ll"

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
    for inc in inc_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(src_abs), "-o", str(ll_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "mojo build failed"
        raise MojoCompileError(f"mojo --emit llvm failed (exit {proc.returncode}):\n{msg}")
    return ll_path


def verify_file(
    source: Path,
    *,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
) -> VerificationReport:
    """Extract unoptimized LLVM IR from `source` and verify all mover contracts with Z3."""
    ll_path = emit_verify_llvm(
        source,
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        mojo_bin=mojo_bin,
    )
    ir_text = ll_path.read_text(encoding="utf-8")
    vir_module = parse_llvm_ir(ir_text, target_source=str(source.resolve()))
    return verify_module(vir_module, timeout_ms=timeout_ms)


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
) -> VerificationReport:
    """Verify `source`, and ONLY if all obligations pass, compile with `-D MOVER_MODE=assume`."""
    report = verify_file(
        source,
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        mojo_bin=mojo_bin,
        timeout_ms=timeout_ms,
    )
    if not report.ok:
        return report

    src_abs = source.resolve()
    mojo = find_mojo_binary(mojo_bin)
    inc_dirs = [default_mojo_include_dir(), *(include_dirs or [])]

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
    for inc in inc_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(src_abs), "-o", str(output)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "mojo build failed"
        raise MojoCompileError(f"verified mojo build failed (exit {proc.returncode}):\n{msg}")
    return report
