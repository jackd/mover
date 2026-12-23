"""Assembly/codegen diff engine for `mover diff` (MOVER_MODE=off vs MOVER_MODE=assume)."""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from mover.pipeline import (
    MojoCompileError,
    _prepare_source,
    default_mojo_include_dir,
    find_mojo_binary,
    verify_file,
)
from mover.prover import VerificationReport

# Label line in ARM64/x86_64 Mach-O/ELF assembly (e.g. `"_mod::fn(...)":` or `fn:`)
_ASM_FUNC_LABEL_RE = re.compile(r'^(?:"([^"]+)"|([A-Za-z0-9_.$@]+)):\s*(?:;.*)?$')
_LOCAL_LABEL_RE = re.compile(r"^(?:LBB|Ltmp|\.L|BB|\$L)")
_DIV_INSN_RE = re.compile(r"^(?:sdiv|udiv|idiv|div\.)\b")
_BRANCH_INSN_RE = re.compile(r"^(?:b\.[a-z]+|cbz|cbnz|tbz|tbnz|j[a-z]+|bra\b|@%p)")


@dataclass(frozen=True)
class FunctionAsmMetrics:
    symbol: str
    display_name: str
    insns: int
    div_insns: int
    branch_insns: int


@dataclass(frozen=True)
class FunctionDiffRow:
    display_name: str
    base_insns: int
    verified_insns: int
    base_divs: int
    verified_divs: int
    base_branches: int
    verified_branches: int

    @property
    def insn_delta_pct(self) -> float:
        if self.base_insns == 0:
            return 0.0
        return ((self.verified_insns - self.base_insns) / self.base_insns) * 100.0


@dataclass
class CodegenDiffReport:
    verification: VerificationReport
    rows: list[FunctionDiffRow] = field(default_factory=list)

    def format_markdown(self) -> str:
        lines: list[str] = [self.verification.format_text(), ""]
        if not self.verification.ok:
            lines.append("Diff aborted: refusing to emit unverified compiler hints.")
            return "\n".join(lines)
        lines.append("Codegen Diff (MOVER_MODE=off -> MOVER_MODE=assume, -O3):")
        if not self.rows:
            lines.append("  (no matching user function symbols found in emitted assembly)")
            return "\n".join(lines)
        lines.append("| Function | Insns (Off -> Verified) | Delta | Divs | Branches |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for r in self.rows:
            delta = f"{r.insn_delta_pct:+.1f}%"
            lines.append(
                f"| `{r.display_name}` | {r.base_insns} -> {r.verified_insns} | {delta} "
                f"| {r.base_divs} -> {r.verified_divs} "
                f"| {r.base_branches} -> {r.verified_branches} |"
            )
        return "\n".join(lines)


def _short_name_from_asm_symbol(symbol: str) -> str:
    # Mojo symbols look like `_mod::func_name[param=::T](::SIMD[...])` or `mod::func_name(...)`
    s = symbol.lstrip("_")
    before_sig = re.split(r"[\[(]", s, maxsplit=1)[0]
    if "::" in before_sig:
        return before_sig.split("::")[-1]
    return before_sig


def parse_asm_functions(asm_text: str) -> dict[str, FunctionAsmMetrics]:
    """Parse per-function instruction, division, and branch counts from assembly text."""
    results: dict[str, FunctionAsmMetrics] = {}
    cur_sym: str | None = None
    insns = 0
    divs = 0
    branches = 0

    def flush() -> None:
        nonlocal cur_sym, insns, divs, branches
        if cur_sym is not None and insns > 0:
            disp = _short_name_from_asm_symbol(cur_sym)
            # Keep the entry if new or larger (in case of multiple specializations)
            if disp not in results or insns > results[disp].insns:
                results[disp] = FunctionAsmMetrics(
                    symbol=cur_sym,
                    display_name=disp,
                    insns=insns,
                    div_insns=divs,
                    branch_insns=branches,
                )
        cur_sym = None
        insns = 0
        divs = 0
        branches = 0

    for raw in asm_text.splitlines():
        s = raw.strip()
        if not s or s.startswith((";", "//", "#")):
            continue
        if s.startswith("."):
            if s.startswith((".section", ".subsections_via_symbols")):
                flush()
            continue
        m_lbl = _ASM_FUNC_LABEL_RE.match(s)
        if m_lbl:
            lbl = m_lbl.group(1) or m_lbl.group(2)
            if _LOCAL_LABEL_RE.match(lbl):
                continue
            flush()
            cur_sym = lbl
            continue
        if cur_sym is not None:
            insns += 1
            if _DIV_INSN_RE.match(s):
                divs += 1
            if _BRANCH_INSN_RE.match(s):
                branches += 1

    flush()
    return results


def _emit_asm(
    source: Path,
    out_path: Path,
    *,
    mode: str,
    opt_level: int,
    include_dirs: list[Path],
    mojo_bin: Path,
) -> str:
    cmd = [
        str(mojo_bin),
        "build",
        f"-O{opt_level}",
        "--emit",
        "asm",
        "-D",
        f"MOVER_MODE={mode}",
    ]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(source), "-o", str(out_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "mojo --emit asm failed"
        raise MojoCompileError(f"mojo --emit asm ({mode}) failed:\n{msg}")
    return out_path.read_text(encoding="utf-8")


def diff_verified(
    source: Path,
    *,
    opt_level: int = 3,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    desugar_comments: bool = False,
) -> CodegenDiffReport:
    """Verify `source`, then compare emitted `-O{opt_level}` assembly for `off` vs `assume`."""
    report = verify_file(
        source,
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        mojo_bin=mojo_bin,
        timeout_ms=timeout_ms,
        desugar_comments=desugar_comments,
    )
    if not report.ok:
        return CodegenDiffReport(verification=report, rows=[])

    compile_src, _ = _prepare_source(source, desugar_comments=desugar_comments, cache_dir=cache_dir)
    out_dir = cache_dir if cache_dir is not None else Path.cwd() / ".mover-cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:12]

    mojo = find_mojo_binary(mojo_bin)
    inc_dirs = [default_mojo_include_dir(), *(include_dirs or [])]

    base_asm = _emit_asm(
        compile_src,
        out_dir / f"{source.stem}_{digest}.off.s",
        mode="off",
        opt_level=opt_level,
        include_dirs=inc_dirs,
        mojo_bin=mojo,
    )
    ver_asm = _emit_asm(
        compile_src,
        out_dir / f"{source.stem}_{digest}.assume.s",
        mode="assume",
        opt_level=opt_level,
        include_dirs=inc_dirs,
        mojo_bin=mojo,
    )

    base_fns = parse_asm_functions(base_asm)
    ver_fns = parse_asm_functions(ver_asm)

    # Report user-checked functions (excluding Mojo's internal startup wrapper).
    rows: list[FunctionDiffRow] = []
    seen: set[str] = set()
    for name in report.functions_checked:
        if name in ("main", "__mojo_main_prototype") or name in seen:
            continue
        if name in base_fns and name in ver_fns:
            seen.add(name)
            b = base_fns[name]
            v = ver_fns[name]
            rows.append(
                FunctionDiffRow(
                    display_name=name,
                    base_insns=b.insns,
                    verified_insns=v.insns,
                    base_divs=b.div_insns,
                    verified_divs=v.div_insns,
                    base_branches=b.branch_insns,
                    verified_branches=v.branch_insns,
                )
            )
    return CodegenDiffReport(verification=report, rows=rows)
