"""Proof-guided automatic kernel multi-versioning (`mover multiversion`, Phase 7.2 / F36).

Synthesizes a minimal CTA-uniform runtime guard from `mover suggest` + Mojo signature
analysis, clones each target kernel body into:

    if <uniform_guard>:
        prove_aligned[16](...)
        prove(...)
        <fast_path_body>
    else:
        <exact_original_body>

using pure-Mojo `mover` contracts (no `# @...` comment directives), and strictly gates
emission on `verify_file(..., desugar_comments=False)` passing `--forbid-axioms` and
`--deny-warnings` (0 axioms, 0 entrypoint preconditions, 0 warnings).

Never mutates the input `.mojo` file.
"""

from __future__ import annotations

import re
import tempfile
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mover.ir_lower import validate_mcpu
from mover.pipeline import suggest_file, verify_file
from mover.prover import VerificationReport
from mover.suggest import ContractSuggestion

__all__ = [
    "FunctionMultiVersionInfo",
    "MultiVersionReport",
    "multiversion_file",
    "synthesize_multiversion_source",
]

_DEF_RE = re.compile(r"^([ \t]*)(?:def|fn)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*\(")
_PARAM_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,=\n]+)")
_INT_CAST_RE = re.compile(
    r"^\s*var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*Int\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*$"
)
_COMPTIME_INT_RE = re.compile(r"^\s*(?:comptime|alias)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\d+)\s*$")
_THREAD_IDX_VAR_RE = re.compile(
    r"^\s*var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*Int\(\s*(?:thread_idx|lane_id)\b"
)
_BLOCK_DIM_VAR_RE = re.compile(
    r"^\s*var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*Int\(\s*block_dim\.x\s*\)\s*$"
)
_PRELUDE_SAFE_VAR_RE = re.compile(
    r"^\s*var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
    r"Int\(\s*(?:[A-Za-z_][A-Za-z0-9_]*|thread_idx\.[xyz]|block_idx\.[xyz]|"
    r"block_dim\.[xyz]|grid_dim\.[xyz])\s*\)\s*$"
)
_REQUIRES_ALIGNED_RE = re.compile(
    r"requires_aligned\[\s*(\d+)\s*\]\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)"
)
_REQUIRES_EXPR_RE = re.compile(r"requires\((.+)\)")
_COMMENT_DIRECTIVE_RE = re.compile(r"^\s*#\s*@[A-Za-z_]")
_ALIGN1_RE = re.compile(r"\balignment\s*=\s*1\b")
_MEM_ACCESS_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\.(unsafe_load|unsafe_store|load|store)\s*\["
)
_WIDTH_ARG_RE = re.compile(r"\bwidth\s*=\s*([A-Za-z0-9_]+)\b")
_TILE_TENSOR_RE = re.compile(
    r"^\s*var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*TileTensor\(\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*,\s*row_major\(\s*Coord\("
)
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_CEILDIV_COL_RE = re.compile(
    r"ceildiv\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*//\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\)"
)
_FLOOR_DIV_VEC_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*//\s*([A-Za-z0-9_]+)\b")

_LLVM_ARG_RE = re.compile(r"\barg(\d+)\b")
_ENQUEUE_FN_RE = re.compile(
    r"^([ \t]*)([A-Za-z_][A-Za-z0-9_.]*)"
    r"\.enqueue_function\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]\s*\("
)
_KW_ARG_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(.+)$", re.DOTALL)
_ALLOWED_GUARD_KEYWORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "not",
        "Int",
        "Int64",
        "Int32",
        "UInt",
        "UInt64",
        "UInt32",
        "True",
        "False",
    }
)

_THREAD_VARYING_NAMES: frozenset[str] = frozenset(
    {
        "tid",
        "tid_x",
        "tid_y",
        "tid_z",
        "idx",
        "lane_id",
        "warp_id",
        "offset",
        "thread_idx",
    }
)


@dataclass(frozen=True)
class FunctionMultiVersionInfo:
    """Metadata describing the synthesized fast-path for one function."""

    name: str
    guard: str
    fast_path_contracts: list[str] = field(default_factory=list)
    alignment_upgrades: int = 0
    aligned_name: str | None = None
    fallback_name: str | None = None


@dataclass
class MultiVersionReport:
    """Result of `mover multiversion`."""

    ok: bool
    source_file: str
    output: str | None
    dry_run: bool
    guard: str
    functions: list[FunctionMultiVersionInfo]
    source: str
    verification: VerificationReport | None
    failure_reason: str | None = None
    dispatch: str = "device"

    def to_dict(self, *, verification_dict: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "source_file": self.source_file,
            "output": self.output,
            "dry_run": self.dry_run,
            "dispatch": self.dispatch,
            "guard": self.guard,
            "functions": [
                {
                    "name": f.name,
                    "guard": f.guard,
                    "fast_path_contracts": list(f.fast_path_contracts),
                    "alignment_upgrades": f.alignment_upgrades,
                    "aligned_name": f.aligned_name,
                    "fallback_name": f.fallback_name,
                }
                for f in self.functions
            ],
            "source": self.source,
            "verification": verification_dict,
            "failure_reason": self.failure_reason,
        }

    def format_text(self) -> str:
        status = "OK" if self.ok else "FAILED"
        lines = [f"mover multiversion [{status}]: {self.source_file}"]
        lines.append(f"  Dispatch      : {self.dispatch}")
        if self.guard:
            lines.append(f"  Uniform guard : {self.guard}")
        for fn in self.functions:
            if fn.aligned_name and fn.fallback_name:
                lines.append(
                    f"  Function `{fn.name}` -> `{fn.aligned_name}` / `{fn.fallback_name}`: "
                    f"guard=`{fn.guard}` "
                    f"(contracts={len(fn.fast_path_contracts)}, "
                    f"align_upgrades={fn.alignment_upgrades})"
                )
            else:
                lines.append(
                    f"  Function `{fn.name}`: guard=`{fn.guard}` "
                    f"(contracts={len(fn.fast_path_contracts)}, "
                    f"align_upgrades={fn.alignment_upgrades})"
                )
        if self.output and not self.dry_run and self.ok:
            lines.append(f"  Output        : {self.output}")
        elif self.dry_run:
            lines.append("  Mode          : dry-run (no output file written)")
        if self.failure_reason:
            lines.append(f"  Reason        : {self.failure_reason}")
        if self.verification is not None:
            lines.append("")
            lines.append(self.verification.format_text(forbid_axioms=True, deny_warnings=True))
        return "\n".join(lines)


@dataclass
class _ParsedFunction:
    name: str
    decorator_start: int
    header_start: int
    body_start: int
    body_end: int
    body_indent: str
    all_params: list[str]
    param_types: list[tuple[str, str]]
    ptr_params: list[str]
    int_params: list[str]


@dataclass
class _LaunchSite:
    kernel_name: str
    receiver: str
    indent: str
    start_line: int
    end_line: int
    pos_args: list[str]
    kw_args: list[tuple[str, str]]


@dataclass
class _KernelGuardPlan:
    fn: _ParsedFunction
    prelude: list[str]
    core_body: list[str]
    param_to_local: dict[str, str]
    comptime_ints: dict[str, int]
    bdim_var: str | None
    has_block_reduction: bool
    guarded_ptrs: dict[str, int]
    guard_clauses: list[str]
    dedup_scalar: list[str]


def _parse_param_chunk(chunk: str) -> tuple[str, str] | None:
    """Parse `name: Type [= default]` preserving commas/`=` inside `[...]`/`(...)`."""
    colon_idx = chunk.find(":")
    if colon_idx < 0:
        return None
    name = chunk[:colon_idx].strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return None
    rest = chunk[colon_idx + 1 :]
    depth = 0
    eq_idx: int | None = None
    for idx, ch in enumerate(rest):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth = max(0, depth - 1)
        elif ch == "=" and depth == 0:
            eq_idx = idx
            break
    ptype = (rest[:eq_idx] if eq_idx is not None else rest).strip()
    if not ptype:
        return None
    return name, ptype


def _split_top_level_params(sig_text: str) -> list[tuple[str, str]]:
    """Split a Mojo function parameter list respecting nested `[...]` and `(...)`."""
    params: list[tuple[str, str]] = []
    depth = 0
    buf: list[str] = []
    for ch in sig_text:
        if ch in "[(":
            depth += 1
            buf.append(ch)
        elif ch in "])":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            chunk = "".join(buf).strip()
            if chunk:
                parsed = _parse_param_chunk(chunk)
                if parsed is not None:
                    params.append(parsed)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parsed = _parse_param_chunk(tail)
        if parsed is not None:
            params.append(parsed)
    return params


def _parse_top_level_functions(lines: list[str]) -> list[_ParsedFunction]:
    """Locate top-level `def`/`fn` definitions and their body line ranges."""
    n = len(lines)
    funcs: list[_ParsedFunction] = []
    i = 0
    while i < n:
        line = lines[i]
        m = _DEF_RE.match(line)
        if not m or m.group(1) != "":
            i += 1
            continue
        fn_name = m.group(2)
        header_start = i

        # Find end of parameter list and header colon (supports multi-line signatures).
        paren_depth = 0
        sig_chars: list[str] = []
        in_params = False
        header_end = i
        j = i
        found_colon = False
        while j < n:
            cur = lines[j]
            # Strip line comment outside strings for structural scanning.
            code_part = cur.split("#", 1)[0]
            for ch in code_part:
                if not in_params:
                    if ch == "(":
                        in_params = True
                        paren_depth = 1
                    continue
                if paren_depth > 0:
                    if ch == "(":
                        paren_depth += 1
                        sig_chars.append(ch)
                    elif ch == ")":
                        paren_depth -= 1
                        if paren_depth > 0:
                            sig_chars.append(ch)
                    else:
                        sig_chars.append(ch)
                elif ch == ":":
                    header_end = j
                    found_colon = True
                    break
            if found_colon:
                break
            j += 1

        if not found_colon:
            i += 1
            continue

        body_start = header_end + 1
        body_indent = "    "
        k = body_start
        while k < n:
            raw = lines[k]
            stripped = raw.strip()
            if not stripped:
                k += 1
                continue
            lead = raw[: len(raw) - len(raw.lstrip(" \t"))]
            if not lead:
                break
            body_indent = lead
            break

        # Scan until next non-empty line at column 0.
        body_end = body_start
        k = body_start
        while k < n:
            raw = lines[k]
            stripped = raw.strip()
            if not stripped:
                k += 1
                continue
            if not raw[0].isspace():
                break
            body_end = k + 1
            k += 1

        parsed_params = _split_top_level_params("".join(sig_chars))
        all_params = [pname for pname, _ in parsed_params]
        ptr_params: list[str] = []
        int_params: list[str] = []
        for pname, ptype in parsed_params:
            if "Pointer" in ptype or "UnsafePointer" in ptype:
                ptr_params.append(pname)
            elif re.match(r"^(?:Int|Int64|Int32|UInt|UInt64|UInt32)\b", ptype):
                int_params.append(pname)

        decorator_start = header_start
        while decorator_start > 0 and lines[decorator_start - 1].startswith("@"):
            decorator_start -= 1

        funcs.append(
            _ParsedFunction(
                name=fn_name,
                decorator_start=decorator_start,
                header_start=header_start,
                body_start=body_start,
                body_end=body_end,
                body_indent=body_indent,
                all_params=all_params,
                param_types=parsed_params,
                ptr_params=ptr_params,
                int_params=int_params,
            )
        )
        i = max(body_end, header_end + 1)
    return funcs


def _split_prelude_and_body(
    fn_lines: list[str],
    body_indent: str,
) -> tuple[list[str], list[str]]:
    """Split a function body into uniform/header prelude lines and clonable core body lines."""
    prelude: list[str] = []
    idx = 0
    n = len(fn_lines)

    # Consume optional leading docstring.
    while idx < n and not fn_lines[idx].strip():
        prelude.append(fn_lines[idx])
        idx += 1
    if idx < n and fn_lines[idx].strip().startswith(('"""', "'''")):
        quote = fn_lines[idx].strip()[:3]
        prelude.append(fn_lines[idx])
        if fn_lines[idx].strip().count(quote) < 2:
            idx += 1
            while idx < n:
                prelude.append(fn_lines[idx])
                if quote in fn_lines[idx]:
                    idx += 1
                    break
                idx += 1
        else:
            idx += 1

    # Consume leading comptime/alias definitions, Int(...) casts, and GPU index bindings.
    while idx < n:
        raw = fn_lines[idx]
        stripped = raw.strip()
        if not stripped:
            prelude.append(raw)
            idx += 1
            continue
        if stripped.startswith("#"):
            # Drop `# @...` comment directives in synthesized pure-Mojo output.
            if not _COMMENT_DIRECTIVE_RE.match(raw):
                prelude.append(raw)
            idx += 1
            continue
        if not raw.startswith(body_indent):
            break
        if _COMPTIME_INT_RE.match(raw) or _PRELUDE_SAFE_VAR_RE.match(raw):
            prelude.append(raw)
            idx += 1
            continue
        break

    # Remaining lines form the clonable body (strip `# @...` comment directives if any).
    core = [ln for ln in fn_lines[idx:] if not _COMMENT_DIRECTIVE_RE.match(ln)]
    return prelude, core


def _is_uniform_expr(expr: str, thread_varying: set[str]) -> bool:
    """Return True iff `expr` does not reference any thread-varying variable."""
    idents = set(_IDENT_RE.findall(expr))
    return not (idents & thread_varying)


def _remap_llvm_args(
    expr: str,
    all_params: list[str],
    param_to_local: dict[str, str],
) -> str:
    """Remap LLVM positional `arg<N>` tokens to the corresponding Mojo parameter/local name."""

    def _repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if 0 <= idx < len(all_params):
            pname = all_params[idx]
            return param_to_local.get(pname, pname)
        return match.group(0)

    return _LLVM_ARG_RE.sub(_repl, expr)


def _expr_idents_in_scope(expr: str, in_scope: set[str]) -> bool:
    """Return True iff every identifier in `expr` is in `in_scope` or an allowed guard keyword."""
    return set(_IDENT_RE.findall(expr)) <= (in_scope | _ALLOWED_GUARD_KEYWORDS)


_FROM_MOVER_IMPORT_RE = re.compile(
    r"^\s*from\s+mover(?:\.[A-Za-z_][A-Za-z0-9_]*)?\s+import\s+(.*)$"
)


def _mask_mojo_comments_and_strings(lines: list[str]) -> list[str]:
    """Replace `#` comments and string literal contents with spaces, preserving line/col offsets."""
    if not lines:
        return []
    text = "\n".join(lines)
    n = len(text)
    out: list[str] = []
    idx = 0
    quote: str | None = None
    in_comment = False
    while idx < n:
        ch = text[idx]
        if in_comment:
            if ch == "\n":
                in_comment = False
                out.append("\n")
            else:
                out.append(" ")
            idx += 1
            continue
        if quote is not None:
            if ch == "\\" and idx + 1 < n:
                out.append(" ")
                nxt = text[idx + 1]
                out.append("\n" if nxt == "\n" else " ")
                idx += 2
                continue
            if text.startswith(quote, idx):
                out.extend(" " * len(quote))
                idx += len(quote)
                quote = None
                continue
            out.append("\n" if ch == "\n" else " ")
            idx += 1
            continue
        if ch == "#":
            in_comment = True
            out.append(" ")
            idx += 1
            continue
        if ch in ("'", '"'):
            if text.startswith(ch * 3, idx):
                quote = ch * 3
                out.extend("   ")
                idx += 3
            else:
                quote = ch
                out.append(" ")
                idx += 1
            continue
        out.append(ch)
        idx += 1
    return "".join(out).split("\n")


def _collect_imported_mover_symbols(lines: list[str]) -> set[str]:
    """Collect symbols bound by real (non-comment, non-string) `from mover import` lines."""
    masked = _mask_mojo_comments_and_strings(lines)
    imported: set[str] = set()
    n = len(masked)
    idx = 0
    while idx < n:
        m = _FROM_MOVER_IMPORT_RE.match(masked[idx])
        if not m:
            idx += 1
            continue
        rhs = m.group(1).strip()
        idx += 1
        if "(" in rhs:
            depth = rhs.count("(") - rhs.count(")")
            chunks = [rhs]
            while depth > 0 and idx < n:
                ln = masked[idx]
                depth += ln.count("(") - ln.count(")")
                chunks.append(ln)
                idx += 1
            clause = " ".join(chunks).replace("(", " ").replace(")", " ")
        else:
            chunks = [rhs]
            while chunks[-1].rstrip().endswith("\\") and idx < n:
                chunks[-1] = chunks[-1].rstrip()[:-1]
                chunks.append(masked[idx].strip())
                idx += 1
            clause = " ".join(chunks)
        for item in clause.split(","):
            part = item.strip()
            if not part:
                continue
            bound = part.split(" as ", 1)[1].strip() if " as " in part else part
            if bound and _IDENT_RE.fullmatch(bound):
                imported.add(bound)
    return imported


def _insert_mover_import(lines: list[str], symbols: list[str]) -> list[str]:
    """Insert `from mover import ...` after the module docstring and existing imports."""
    if not symbols:
        return lines
    needed = sorted(set(symbols))

    # Avoid duplicating symbols already imported by real `from mover import ...` statements.
    already_imported = _collect_imported_mover_symbols(lines)
    missing = [sym for sym in needed if sym not in already_imported]
    if not missing:
        return lines
    import_stmt = f"from mover import {', '.join(missing)}"

    insert_at = 0
    n = len(lines)
    # Skip leading blank lines and module docstring.
    while insert_at < n and not lines[insert_at].strip():
        insert_at += 1
    if insert_at < n and lines[insert_at].strip().startswith(('"""', "'''")):
        quote = lines[insert_at].strip()[:3]
        if lines[insert_at].strip().count(quote) >= 2:
            insert_at += 1
        else:
            insert_at += 1
            while insert_at < n:
                if quote in lines[insert_at]:
                    insert_at += 1
                    break
                insert_at += 1

    # Advance past top-level import lines (including multi-line `from ... import (...)`).
    last_import = insert_at
    k = insert_at
    paren_depth = 0
    while k < n:
        code_ln = lines[k].split("#", 1)[0]
        if paren_depth > 0:
            paren_depth = max(0, paren_depth + code_ln.count("(") - code_ln.count(")"))
            last_import = k + 1
            k += 1
            continue
        st = lines[k].strip()
        if not st or st.startswith("#"):
            k += 1
            continue
        if st.startswith(("from ", "import ")):
            paren_depth = max(0, code_ln.count("(") - code_ln.count(")"))
            last_import = k + 1
            k += 1
            continue
        break

    return [*lines[:last_import], import_stmt, *lines[last_import:]]


def _extract_balanced(
    text: str, start_idx: int, open_ch: str, close_ch: str
) -> tuple[str, int] | None:
    """Return `(inner_text, close_idx)` for balanced `open_ch...close_ch` at `start_idx`."""
    if start_idx >= len(text) or text[start_idx] != open_ch:
        return None
    depth = 0
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start_idx + 1 : idx], idx
    return None


def _split_top_level_csv(text: str) -> list[str]:
    """Split a comma-separated expression list respecting nested `(...)` and `[...]`."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in text:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _unwrap_idx_dim(dim_expr: str) -> str:
    """Unwrap `Idx(x)` / `Idx[N]()` in `Coord(...)` into an `Int`-typed expression."""
    s = dim_expr.strip()
    if s.startswith("Idx(") and s.endswith(")"):
        bal = _extract_balanced(s, 3, "(", ")")
        if bal is not None and bal[1] == len(s) - 1 and bal[0].strip():
            return bal[0].strip()
    if s.startswith("Idx[") and s.endswith("]()"):
        bal = _extract_balanced(s, 3, "[", "]")
        if bal is not None and bal[1] == len(s) - 3 and bal[0].strip():
            return bal[0].strip()
    return s


def _extract_balanced_code(
    text: str, start_idx: int, open_ch: str, close_ch: str
) -> tuple[str, int] | None:
    """Comment- and string-aware balanced delimiter extraction starting at `start_idx`."""
    n = len(text)
    if start_idx >= n or text[start_idx] != open_ch:
        return None
    depth = 0
    idx = start_idx
    quote: str | None = None
    in_comment = False
    while idx < n:
        ch = text[idx]
        if in_comment:
            if ch == "\n":
                in_comment = False
            idx += 1
            continue
        if quote is not None:
            if ch == "\\" and len(quote) == 1:
                idx += 2
                continue
            if text.startswith(quote, idx):
                idx += len(quote)
                quote = None
                continue
            idx += 1
            continue
        if ch == "#":
            in_comment = True
            idx += 1
            continue
        if ch in ("'", '"'):
            if text.startswith(ch * 3, idx):
                quote = ch * 3
                idx += 3
            else:
                quote = ch
                idx += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start_idx + 1 : idx], idx
        idx += 1
    return None


def _split_top_level_csv_code(text: str) -> list[str]:
    """Comment- and string-aware top-level comma splitter for Mojo argument lists."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    idx = 0
    n = len(text)
    quote: str | None = None
    in_comment = False
    while idx < n:
        ch = text[idx]
        if in_comment:
            if ch == "\n":
                in_comment = False
                buf.append("\n")
            idx += 1
            continue
        if quote is not None:
            if ch == "\\" and len(quote) == 1 and idx + 1 < n:
                buf.append(text[idx : idx + 2])
                idx += 2
                continue
            if text.startswith(quote, idx):
                buf.append(quote)
                idx += len(quote)
                quote = None
                continue
            buf.append(ch)
            idx += 1
            continue
        if ch == "#":
            in_comment = True
            idx += 1
            continue
        if ch in ("'", '"'):
            if text.startswith(ch * 3, idx):
                quote = ch * 3
                buf.append(quote)
                idx += 3
            else:
                quote = ch
                buf.append(ch)
                idx += 1
            continue
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
        idx += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_enqueue_sites(lines: list[str]) -> list[_LaunchSite]:
    """Locate standalone `<ctx>.enqueue_function[<kernel>](...)` statements."""
    full_text = "\n".join(lines)
    masked_lines = _mask_mojo_comments_and_strings(lines)
    line_offsets: list[int] = []
    off = 0
    for ln in lines:
        line_offsets.append(off)
        off += len(ln) + 1

    sites: list[_LaunchSite] = []
    n = len(lines)
    i = 0
    while i < n:
        mln = masked_lines[i]
        m = _ENQUEUE_FN_RE.match(mln)
        if not m:
            i += 1
            continue
        indent = m.group(1)
        receiver = m.group(2)
        kernel_name = m.group(3)
        paren_idx = line_offsets[i] + m.end() - 1
        extracted = _extract_balanced_code(full_text, paren_idx, "(", ")")
        if extracted is None:
            i += 1
            continue
        args_inner, close_idx = extracted
        end_line_idx = bisect_right(line_offsets, close_idx) - 1
        tail_col = close_idx - line_offsets[end_line_idx] + 1
        trailing = masked_lines[end_line_idx][tail_col:].strip()
        if trailing:
            i += 1
            continue

        chunks = _split_top_level_csv_code(args_inner)
        pos_args: list[str] = []
        kw_args: list[tuple[str, str]] = []
        seen_kw = False
        malformed = False
        for chunk in chunks:
            m_kw = _KW_ARG_RE.match(chunk)
            if m_kw:
                seen_kw = True
                kw_args.append((m_kw.group(1), m_kw.group(2).strip()))
            else:
                if seen_kw:
                    malformed = True
                    break
                pos_args.append(chunk.strip())
        if malformed:
            i = end_line_idx + 1
            continue

        sites.append(
            _LaunchSite(
                kernel_name=kernel_name,
                receiver=receiver,
                indent=indent,
                start_line=i,
                end_line=end_line_idx + 1,
                pos_args=pos_args,
                kw_args=kw_args,
            )
        )
        i = end_line_idx + 1
    return sites


def _parse_tile_tensor_binding(line: str) -> tuple[str, str, list[str]] | None:
    """Parse `var tt = TileTensor(ptr, row_major(Coord(d0, d1, ...)))`."""
    m = _TILE_TENSOR_RE.match(line)
    if not m:
        return None
    tt_name = m.group(1)
    ptr_name = m.group(2)
    coord_open = m.end() - 1
    extracted = _extract_balanced(line, coord_open, "(", ")")
    if extracted is None:
        return None
    dims_raw, _ = extracted
    dims = [_unwrap_idx_dim(d) for d in _split_top_level_csv(dims_raw)]
    if not dims:
        return None
    return tt_name, ptr_name, dims


def _row_major_offset_expr(coords: list[str], dims: list[str]) -> str | None:
    """Build a row-major linear element offset expression for `coords` with `dims`."""
    if len(coords) != len(dims) or not coords:
        return None
    norm_coords = [_unwrap_idx_dim(c) for c in coords]
    if len(norm_coords) == 1:
        return f"({norm_coords[0]})"
    expr = f"({norm_coords[0]})"
    for c_expr, d_expr in zip(norm_coords[1:], dims[1:], strict=True):
        expr = f"({expr} * ({d_expr}) + ({c_expr}))"
    return expr


def _extract_upgradable_access_addr(
    core_body: list[str],
    line_idx: int,
    guarded_ptrs: dict[str, int],
    tile_tensors: dict[str, tuple[str, list[str]]],
    comptime_ints: dict[str, int],
) -> str | None:
    """Return the effective Mojo pointer expression for a recognizable `alignment=1` access.

    Returns `None` when the line is not a recognizable load/store on a 16B-guarded
    pointer (or row-major `TileTensor` backed by one), or when `width=1` (scalar).
    """
    line = core_body[line_idx]
    if len(_ALIGN1_RE.findall(line)) != 1:
        return None
    m = _MEM_ACCESS_RE.search(line)
    if not m:
        return None
    receiver = m.group(1)
    bracket_open = m.end() - 1

    # Join up to 8 lines to support multi-line calls (e.g. `out.store[...]((\n...))`).
    window = "\n".join(core_body[line_idx : min(len(core_body), line_idx + 8)])
    bracket = _extract_balanced(window, bracket_open, "[", "]")
    if bracket is None:
        return None
    bracket_inner, bracket_close = bracket
    if not _ALIGN1_RE.search(bracket_inner):
        return None

    # Never upgrade explicit scalar `width=1` accesses to `alignment=16`.
    m_width = _WIDTH_ARG_RE.search(bracket_inner)
    if m_width:
        w_tok = m_width.group(1)
        w_val: int | None = None
        if w_tok.isdigit():
            w_val = int(w_tok)
        elif w_tok in comptime_ints:
            w_val = comptime_ints[w_tok]
        if w_val is not None and w_val < 2:
            return None

    pos = bracket_close + 1
    while pos < len(window) and window[pos].isspace():
        pos += 1
    call_args = _extract_balanced(window, pos, "(", ")")
    if call_args is None:
        return None
    args_inner, _ = call_args
    args = _split_top_level_csv(args_inner)
    if not args:
        return None
    offset_arg = args[0]

    # Case 1: direct guarded pointer access `ptr.unsafe_load/store[...](off[, val])`.
    if receiver in guarded_ptrs and guarded_ptrs[receiver] >= 16:
        return f"{receiver} + ({offset_arg})"

    # Case 2: row-major TileTensor access `tt.load/store[...]((c0, ...)[, val])`.
    if receiver in tile_tensors:
        ptr_name, dims = tile_tensors[receiver]
        if guarded_ptrs.get(ptr_name, 0) < 16:
            return None
        coord_text = offset_arg.strip()
        if coord_text.startswith("Coord(") and coord_text.endswith(")"):
            inner_coord = _extract_balanced(coord_text, 5, "(", ")")
            if inner_coord is None or inner_coord[1] != len(coord_text) - 1:
                return None
            coords = _split_top_level_csv(inner_coord[0])
        elif coord_text.startswith("(") and coord_text.endswith(")"):
            inner_tuple = _extract_balanced(coord_text, 0, "(", ")")
            if inner_tuple is None:
                return None
            if inner_tuple[1] == len(coord_text) - 1:
                coords = _split_top_level_csv(inner_tuple[0])
            else:
                coords = [coord_text]
        else:
            coords = [coord_text]
        lin_off = _row_major_offset_expr(coords, dims)
        if lin_off is None:
            return None
        return f"{ptr_name} + {lin_off}"

    return None


def _probe_proves_alignment(report: VerificationReport, *, min_proven: int) -> bool:
    """Return True iff every obligation in the alignment probe passed with 0 axioms.

    Only `DIVERGENT_ASSUME` warnings (caused by probe-only per-thread
    `prove_aligned[16](ptr + off)` calls on GPU targets) are permitted on the
    temporary probe; the final emitted kernel omits those probe-only calls and
    is gated on strict `passes_policy(forbid_axioms=True, deny_warnings=True)`.
    """
    if not report.ok or report.failed_count > 0 or report.unknown_count > 0:
        return False
    if report.proven_count < min_proven:
        return False
    non_call_proven = sum(
        1 for ob in report.obligations if ob.status == "PROVEN" and ob.kind != "call_requires"
    )
    if non_call_proven < min_proven:
        return False
    if report.axioms or report.entrypoint_preconditions:
        return False
    return all(w.code == "DIVERGENT_ASSUME" for w in report.warnings)


def _analyze_kernel_guard(
    fn: _ParsedFunction,
    fn_lines: list[str],
    sug_by_fn: dict[str, list[ContractSuggestion]],
) -> _KernelGuardPlan | None:
    """Analyze a parsed kernel function and build its uniform guard plan."""
    prelude, core_body = _split_prelude_and_body(fn_lines, fn.body_indent)
    if not core_body:
        return None

    param_to_local: dict[str, str] = {}
    comptime_ints: dict[str, int] = {}
    prelude_locals: set[str] = set()
    thread_varying = set(_THREAD_VARYING_NAMES)
    bdim_var: str | None = None
    for ln in prelude:
        m_cast = _INT_CAST_RE.match(ln)
        if m_cast:
            param_to_local[m_cast.group(2)] = m_cast.group(1)
        m_safe = _PRELUDE_SAFE_VAR_RE.match(ln)
        if m_safe:
            prelude_locals.add(m_safe.group(1))
        m_ct = _COMPTIME_INT_RE.match(ln)
        if m_ct:
            comptime_ints[m_ct.group(1)] = int(m_ct.group(2))
            prelude_locals.add(m_ct.group(1))
        m_tid = _THREAD_IDX_VAR_RE.match(ln)
        if m_tid:
            thread_varying.add(m_tid.group(1))
        m_bdim = _BLOCK_DIM_VAR_RE.match(ln)
        if m_bdim:
            bdim_var = m_bdim.group(1)
    in_scope_idents = set(fn.all_params) | set(param_to_local.values()) | prelude_locals

    # Match suggestions belonging to this function (exact short name or `::name` boundary).
    fn_sugs: list[ContractSuggestion] = []
    for s_fn, s_list in sug_by_fn.items():
        s_base = s_fn.split("[", 1)[0].split("(", 1)[0].strip()
        if s_base == fn.name or s_base.endswith(f"::{fn.name}"):
            fn_sugs.extend(s_list)

    guard_clauses: list[str] = []
    guarded_ptrs: dict[str, int] = {}
    seen_clauses: set[str] = set()

    def _add_clause(clause: str) -> None:
        c = clause.strip()
        if c and c not in seen_clauses:
            seen_clauses.add(c)
            guard_clauses.append(c)

    # 1) Alignment guards from suggestions + Pointer parameters.
    for s in fn_sugs:
        if s.category == "alignment":
            m_al = _REQUIRES_ALIGNED_RE.search(s.contract_mojo)
            if m_al:
                align_val = int(m_al.group(1))
                ptr_name = m_al.group(2)
                m_arg = _LLVM_ARG_RE.fullmatch(ptr_name)
                if m_arg:
                    arg_idx = int(m_arg.group(1))
                    if 0 <= arg_idx < len(fn.all_params):
                        ptr_name = fn.all_params[arg_idx]
                if ptr_name in fn.ptr_params and align_val >= 8:
                    guarded_ptrs[ptr_name] = max(guarded_ptrs.get(ptr_name, 0), align_val)

    for p_name in fn.ptr_params:
        guarded_ptrs.setdefault(p_name, 16)

    for p_name in fn.ptr_params:
        if p_name in guarded_ptrs:
            align_val = guarded_ptrs[p_name]
            _add_clause(f"Int({p_name}) % {align_val} == 0")

    # 2) Uniform scalar divisibility & bounds guards.
    scalar_clauses: list[str] = []
    for s in fn_sugs:
        if s.category in ("div_rem", "loop_bounds"):
            m_req = _REQUIRES_EXPR_RE.search(s.contract_mojo)
            if m_req:
                raw_expr = m_req.group(1).strip()
                # Remap LLVM `arg<N>` tokens and Int64 param names to local Int bindings.
                remapped = _remap_llvm_args(raw_expr, fn.all_params, param_to_local)
                for p_orig, p_loc in param_to_local.items():
                    remapped = re.sub(rf"\b{re.escape(p_orig)}\b", p_loc, remapped)
                if _is_uniform_expr(remapped, thread_varying) and _expr_idents_in_scope(
                    remapped, in_scope_idents
                ):
                    scalar_clauses.append(remapped)

    core_text = "\n".join(core_body)
    has_block_reduction = (
        bdim_var is not None
        and "block_size" in comptime_ints
        and ("block.sum[" in core_text or "block.max[" in core_text)
    )

    # Inspect core body for ceildiv(dim // simd_width, bdim) tile-divisibility pattern.
    ceildiv_dims: set[str] = set()
    for m_cd in _CEILDIV_COL_RE.finditer(core_text):
        dim_var, sw_var, bd_var = m_cd.group(1), m_cd.group(2), m_cd.group(3)
        if dim_var in in_scope_idents and _is_uniform_expr(dim_var, thread_varying):
            if "block_size" in comptime_ints and sw_var in comptime_ints:
                scalar_clauses.append(f"{dim_var} % (block_size * {sw_var}) == 0")
                ceildiv_dims.add(dim_var)
                if bdim_var is not None and bd_var == bdim_var and not has_block_reduction:
                    scalar_clauses.append(f"{bdim_var} == block_size")
            elif sw_var in comptime_ints:
                scalar_clauses.append(f"{dim_var} % {sw_var} == 0")
                ceildiv_dims.add(dim_var)

    # Also recognize uniform `dim // vec_width` (e.g. `cols // 4` or `cols // simd_width`)
    # on in-scope integer dimension parameters so Z3 can prove 16B row-strided alignment.
    in_scope_int_vars = {param_to_local.get(ip, ip) for ip in fn.int_params} | set(fn.int_params)
    for m_fd in _FLOOR_DIV_VEC_RE.finditer(core_text):
        dim_var, sw_tok = m_fd.group(1), m_fd.group(2)
        if dim_var in ceildiv_dims or dim_var not in in_scope_int_vars:
            continue
        if not _is_uniform_expr(dim_var, thread_varying):
            continue
        sw_val: int | None = None
        if sw_tok.isdigit():
            sw_val = int(sw_tok)
        elif sw_tok in comptime_ints:
            sw_val = comptime_ints[sw_tok]
        if sw_val is not None and 2 <= sw_val <= 16:
            scalar_clauses.append(f"{dim_var} % {sw_tok} == 0")

    # Add clean positive/bounded scalar guards for integer dimension parameters.
    for ip in fn.int_params:
        local_var = param_to_local.get(ip, ip)
        if _is_uniform_expr(local_var, thread_varying):
            scalar_clauses.append(f"{local_var} > 0 and {local_var} <= 65536")

    dedup_scalar: list[str] = []
    for sc in scalar_clauses:
        if sc not in seen_clauses:
            _add_clause(sc)
            dedup_scalar.append(sc)

    if not guard_clauses:
        return None

    return _KernelGuardPlan(
        fn=fn,
        prelude=prelude,
        core_body=core_body,
        param_to_local=param_to_local,
        comptime_ints=comptime_ints,
        bdim_var=bdim_var,
        has_block_reduction=has_block_reduction,
        guarded_ptrs=guarded_ptrs,
        guard_clauses=guard_clauses,
        dedup_scalar=dedup_scalar,
    )


def _rewrite_core_body_alignment(
    core_body: list[str],
    guarded_ptrs: dict[str, int],
    comptime_ints: dict[str, int],
    *,
    upgrade_alignment: bool,
    emit_access_alignment_proofs: bool,
    extra_indent: str,
    used_mover_syms: list[str],
) -> tuple[list[str], int]:
    """Rewrite `alignment=1` accesses in `core_body` to `alignment=16` when eligible."""
    align_upgrades = 0
    out_body: list[str] = []
    can_upgrade_align = (
        upgrade_alignment and bool(guarded_ptrs) and all(v >= 16 for v in guarded_ptrs.values())
    )
    tile_tensors: dict[str, tuple[str, list[str]]] = {}
    for line_idx, ln in enumerate(core_body):
        if not ln.strip():
            out_body.append("")
            continue
        tt_bind = _parse_tile_tensor_binding(ln)
        if tt_bind is not None:
            tt_name, ptr_name, dims = tt_bind
            if guarded_ptrs.get(ptr_name, 0) >= 16:
                tile_tensors[tt_name] = (ptr_name, dims)
        rewritten = ln
        if can_upgrade_align and _ALIGN1_RE.search(rewritten):
            addr_expr = _extract_upgradable_access_addr(
                core_body,
                line_idx,
                guarded_ptrs,
                tile_tensors,
                comptime_ints,
            )
            if addr_expr is not None:
                if emit_access_alignment_proofs:
                    line_lead = ln[: len(ln) - len(ln.lstrip(" \t"))]
                    out_body.append(f"{extra_indent}{line_lead}prove_aligned[16]({addr_expr})")
                    used_mover_syms.append("prove_aligned")
                rewritten = _ALIGN1_RE.sub("alignment=16", rewritten, count=1)
                align_upgrades += 1
        out_body.append(f"{extra_indent}{rewritten}")
    return out_body, align_upgrades


def _parse_dim_expr(expr: str) -> tuple[int, list[str]] | None:
    """Parse a scalar or 1D/2D/3D tuple `grid_dim`/`block_dim` expression."""
    cleaned = expr.strip()
    if not cleaned:
        return None
    if cleaned.startswith("(") and cleaned.endswith(")"):
        extracted = _extract_balanced_code(cleaned, 0, "(", ")")
        if extracted is not None and extracted[1] == len(cleaned) - 1:
            dims = _split_top_level_csv_code(extracted[0])
            if 1 <= len(dims) <= 3:
                return len(dims), dims
            return None
    return 1, [cleaned]


def _wrap_int_arg(expr: str) -> str:
    """Ensure a dim expression is typed as `Int` without redundant `Int(Int(...))`."""
    cleaned = expr.strip()
    if re.fullmatch(r"\d+", cleaned):
        return cleaned
    if cleaned.startswith("Int(") and cleaned.endswith(")"):
        extracted = _extract_balanced_code(cleaned, 3, "(", ")")
        if extracted is not None and extracted[1] == len(cleaned) - 1:
            return cleaned
    return f"Int({cleaned})"


def _build_host_guard(plan: _KernelGuardPlan, bdim_x_param: str) -> str | None:
    """Translate kernel-local guard clauses into host dispatch helper parameter scope."""
    subst: dict[str, str] = {}
    for p_orig, p_loc in plan.param_to_local.items():
        subst[p_loc] = f"Int({p_orig})"
    for ip in plan.fn.int_params:
        if ip not in subst:
            subst[ip] = f"Int({ip})"
    for ct_name, ct_val in plan.comptime_ints.items():
        subst[ct_name] = str(ct_val)
    if plan.bdim_var is not None:
        subst[plan.bdim_var] = bdim_x_param

    allowed = set(plan.fn.all_params) | {bdim_x_param} | _ALLOWED_GUARD_KEYWORDS
    host_clauses: list[str] = []
    for clause in plan.guard_clauses:
        translated = _IDENT_RE.sub(lambda m: subst.get(m.group(0), m.group(0)), clause)
        if not (set(_IDENT_RE.findall(translated)) <= allowed):
            return None
        host_clauses.append(translated)
    if not host_clauses:
        return None
    return " and ".join(host_clauses)


def _rename_header_lines(header_lines: list[str], old_name: str, new_name: str) -> list[str]:
    """Return a copy of `header_lines` with the function name replaced on line 0."""
    out = list(header_lines)
    out[0] = re.sub(
        rf"^((?:def|fn)\s+){re.escape(old_name)}\b",
        rf"\1{new_name}",
        out[0],
        count=1,
    )
    return out


def _synthesize_host_dispatch(
    lines: list[str],
    funcs: list[_ParsedFunction],
    sug_by_fn: dict[str, list[ContractSuggestion]],
    *,
    upgrade_alignment: bool,
    emit_access_alignment_proofs: bool,
) -> tuple[str, list[FunctionMultiVersionInfo]]:
    """Synthesize host-side kernel splitting (`<K>_aligned`/`<K>_fallback`/`__mv_dispatch_<K>`)."""
    sites = _parse_enqueue_sites(lines)
    masked_lines = _mask_mojo_comments_and_strings(lines)
    sites_by_kernel: dict[str, list[_LaunchSite]] = {}
    for site in sites:
        sites_by_kernel.setdefault(site.kernel_name, []).append(site)

    existing_names = {f.name for f in funcs}
    claimed_names: set[str] = set()
    used_mover_syms: list[str] = []
    fn_infos: list[FunctionMultiVersionInfo] = []
    edits: list[tuple[int, int, list[str]]] = []

    target_funcs = [f for f in funcs if f.name != "main" and f.name in sites_by_kernel]
    if not target_funcs:
        return "\n".join(lines) + ("\n" if lines else ""), []

    for fn in target_funcs:
        aligned_name = f"{fn.name}_aligned"
        fallback_name = f"{fn.name}_fallback"
        base_helper_name = f"__mv_dispatch_{fn.name}"
        if (
            aligned_name in existing_names
            or fallback_name in existing_names
            or base_helper_name in existing_names
            or aligned_name in claimed_names
            or fallback_name in claimed_names
            or base_helper_name in claimed_names
        ):
            continue

        plan = _analyze_kernel_guard(fn, lines[fn.body_start : fn.body_end], sug_by_fn)
        if plan is None:
            continue

        # Validate ALL launch sites for this kernel atomically before accepting any rewrite.
        kernel_sites = sites_by_kernel[fn.name]
        parsed_sites: list[
            tuple[
                _LaunchSite,
                int,
                list[str],
                int,
                list[str],
                list[tuple[str, str, bool]],
            ]
        ] = []
        valid_kernel = True
        for site in kernel_sites:
            if len(site.pos_args) != len(fn.all_params):
                valid_kernel = False
                break
            kw_map: dict[str, str] = {}
            extra_kws: list[tuple[str, str, bool]] = []
            for k, v in site.kw_args:
                if k in ("grid_dim", "block_dim"):
                    if k in kw_map:
                        valid_kernel = False
                        break
                    kw_map[k] = v
                elif k == "shared_mem_bytes":
                    extra_kws.append((k, v, True))
                else:
                    # Forward literal/constant extra kwargs verbatim; fail closed on local refs.
                    free_idents = set(_IDENT_RE.findall(v)) - _ALLOWED_GUARD_KEYWORDS
                    if free_idents:
                        valid_kernel = False
                        break
                    extra_kws.append((k, v, False))
            if not valid_kernel or "grid_dim" not in kw_map or "block_dim" not in kw_map:
                valid_kernel = False
                break
            gdim_parsed = _parse_dim_expr(kw_map["grid_dim"])
            bdim_parsed = _parse_dim_expr(kw_map["block_dim"])
            if gdim_parsed is None or bdim_parsed is None:
                valid_kernel = False
                break
            parsed_sites.append(
                (site, gdim_parsed[0], gdim_parsed[1], bdim_parsed[0], bdim_parsed[1], extra_kws)
            )
        if valid_kernel and parsed_sites:
            # Fail closed if any unrewritten non-comment, non-string reference to `fn.name`
            # remains outside the kernel definition and matched launch sites.
            covered_lines: set[int] = set(range(fn.decorator_start, fn.body_end))
            for site in kernel_sites:
                covered_lines.update(range(site.start_line, site.end_line))
            fn_name_re = re.compile(rf"\b{re.escape(fn.name)}\b")
            for ln_idx, mln in enumerate(masked_lines):
                if ln_idx in covered_lines:
                    continue
                if fn_name_re.search(mln):
                    valid_kernel = False
                    break
        if not valid_kernel or not parsed_sites:
            continue

        # Group sites by dispatch helper signature shape so scalar & tuple launches both work.
        shape_to_helper: dict[tuple[int, int, tuple[tuple[str, str, bool], ...]], str] = {}
        helper_blocks: list[list[str]] = []
        site_edits_for_fn: list[tuple[int, int, list[str]]] = []
        primary_host_guard: str | None = None
        new_helper_names: list[str] = []

        for site, g_arity, g_dims, b_arity, b_dims, extra_kws in parsed_sites:
            extra_sig = tuple((k, "" if is_param else v, is_param) for k, v, is_param in extra_kws)
            shape_key = (g_arity, b_arity, extra_sig)
            if shape_key not in shape_to_helper:
                shape_idx = len(shape_to_helper)
                hname = base_helper_name if shape_idx == 0 else f"{base_helper_name}_{shape_idx}"
                if hname in existing_names or hname in claimed_names or hname in new_helper_names:
                    valid_kernel = False
                    break
                bdim_x_param = "__mv_bdim" if b_arity == 1 else "__mv_bx"
                host_guard = _build_host_guard(plan, bdim_x_param)
                if host_guard is None:
                    valid_kernel = False
                    break
                if primary_host_guard is None:
                    primary_host_guard = host_guard

                # Build parameter list, hw launch-dim requires, and enqueue kwargs.
                h_params: list[str] = ["__mv_ctx: DeviceContext"]
                for pname, ptype in fn.param_types:
                    h_params.append(f"{pname}: {ptype}")

                hw_reqs: list[str] = []
                if g_arity == 1:
                    h_params.append("__mv_gdim: Int")
                    gdim_kw = "__mv_gdim"
                    hw_reqs.append("__mv_gdim >= 1 and __mv_gdim <= 2147483647")
                elif g_arity == 2:
                    h_params.extend(["__mv_gx: Int", "__mv_gy: Int"])
                    gdim_kw = "(__mv_gx, __mv_gy)"
                    hw_reqs.extend(
                        [
                            "__mv_gx >= 1 and __mv_gx <= 2147483647",
                            "__mv_gy >= 1 and __mv_gy <= 2147483647",
                        ]
                    )
                else:
                    h_params.extend(["__mv_gx: Int", "__mv_gy: Int", "__mv_gz: Int"])
                    gdim_kw = "(__mv_gx, __mv_gy, __mv_gz)"
                    hw_reqs.extend(
                        [
                            "__mv_gx >= 1 and __mv_gx <= 2147483647",
                            "__mv_gy >= 1 and __mv_gy <= 2147483647",
                            "__mv_gz >= 1 and __mv_gz <= 2147483647",
                        ]
                    )

                if b_arity == 1:
                    h_params.append("__mv_bdim: Int")
                    bdim_kw = "__mv_bdim"
                    if plan.has_block_reduction:
                        hw_reqs.append(f"__mv_bdim == {plan.comptime_ints['block_size']}")
                    else:
                        hw_reqs.append("__mv_bdim >= 1 and __mv_bdim <= 1024")
                elif b_arity == 2:
                    h_params.extend(["__mv_bx: Int", "__mv_by: Int"])
                    bdim_kw = "(__mv_bx, __mv_by)"
                    if plan.has_block_reduction:
                        hw_reqs.append(f"__mv_bx == {plan.comptime_ints['block_size']}")
                    else:
                        hw_reqs.append("__mv_bx >= 1 and __mv_bx <= 1024")
                    hw_reqs.append("__mv_by >= 1 and __mv_by <= 1024")
                    hw_reqs.append("__mv_bx * __mv_by <= 1024")
                else:
                    h_params.extend(["__mv_bx: Int", "__mv_by: Int", "__mv_bz: Int"])
                    bdim_kw = "(__mv_bx, __mv_by, __mv_bz)"
                    if plan.has_block_reduction:
                        hw_reqs.append(f"__mv_bx == {plan.comptime_ints['block_size']}")
                    else:
                        hw_reqs.append("__mv_bx >= 1 and __mv_bx <= 1024")
                    hw_reqs.append("__mv_by >= 1 and __mv_by <= 1024")
                    hw_reqs.append("__mv_bz >= 1 and __mv_bz <= 1024")
                    hw_reqs.append("__mv_bx * __mv_by * __mv_bz <= 1024")

                extra_forward_lines: list[str] = []
                for k, lit_v, is_param in extra_sig:
                    if is_param:
                        h_params.append(f"__mv_kw_{k}: Int")
                        extra_forward_lines.append(f"{k}=__mv_kw_{k}")
                    else:
                        extra_forward_lines.append(f"{k}={lit_v}")

                helper_lines = ["@no_inline", f"def {hname}("]
                for hp in h_params:
                    helper_lines.append(f"    {hp},")
                helper_lines.append(") raises:")
                helper_lines.append(f"    requires({' and '.join(hw_reqs)})")
                helper_lines.append(f"    if {host_guard}:")
                helper_lines.append(f"        __mv_ctx.enqueue_function[{aligned_name}](")
                for pname in fn.all_params:
                    helper_lines.append(f"            {pname},")
                helper_lines.append(f"            grid_dim={gdim_kw},")
                helper_lines.append(f"            block_dim={bdim_kw},")
                for ef in extra_forward_lines:
                    helper_lines.append(f"            {ef},")
                helper_lines.append("        )")
                helper_lines.append("    else:")
                helper_lines.append(f"        __mv_ctx.enqueue_function[{fallback_name}](")
                for pname in fn.all_params:
                    helper_lines.append(f"            {pname},")
                helper_lines.append(f"            grid_dim={gdim_kw},")
                helper_lines.append(f"            block_dim={bdim_kw},")
                for ef in extra_forward_lines:
                    helper_lines.append(f"            {ef},")
                helper_lines.append("        )")

                shape_to_helper[shape_key] = hname
                helper_blocks.append(helper_lines)
                new_helper_names.append(hname)

            hname = shape_to_helper[shape_key]
            call_args: list[str] = [site.receiver, *site.pos_args]
            call_args.extend(_wrap_int_arg(d) for d in g_dims)
            call_args.extend(_wrap_int_arg(d) for d in b_dims)
            for _k, v, is_param in extra_kws:
                if is_param:
                    call_args.append(_wrap_int_arg(v))

            call_lines = [f"{site.indent}{hname}("]
            for ca in call_args:
                call_lines.append(f"{site.indent}    {ca},")
            call_lines.append(f"{site.indent})")
            site_edits_for_fn.append((site.start_line, site.end_line, call_lines))

        if not valid_kernel or primary_host_guard is None:
            continue

        # Build `<K>_aligned` and `<K>_fallback` definitions.
        decorator_lines = list(lines[fn.decorator_start : fn.header_start])
        header_lines = list(lines[fn.header_start : fn.body_start])
        aligned_header = [
            *decorator_lines,
            *_rename_header_lines(header_lines, fn.name, aligned_name),
        ]
        fallback_header = [
            *decorator_lines,
            *_rename_header_lines(header_lines, fn.name, fallback_name),
        ]

        fast_contracts: list[str] = []
        aligned_contract_lines: list[str] = []
        for p_name in fn.ptr_params:
            if p_name in plan.guarded_ptrs:
                align_val = plan.guarded_ptrs[p_name]
                stmt = f"requires_aligned[{align_val}]({p_name})"
                fast_contracts.append(stmt)
                aligned_contract_lines.append(f"{fn.body_indent}{stmt}")
                used_mover_syms.append("requires_aligned")

        if plan.has_block_reduction and plan.bdim_var is not None:
            bdim_req = f"requires({plan.bdim_var} == block_size)"
            fast_contracts.append(bdim_req)
            aligned_contract_lines.append(f"{fn.body_indent}{bdim_req}")
            used_mover_syms.append("requires")

        if plan.dedup_scalar:
            combined_scalar = " and ".join(plan.dedup_scalar)
            scalar_req = f"requires({combined_scalar})"
            fast_contracts.append(scalar_req)
            aligned_contract_lines.append(f"{fn.body_indent}{scalar_req}")
            used_mover_syms.append("requires")

        # Host dispatch helper always uses `requires(...)` for hardware launch-dim bounds.
        used_mover_syms.append("requires")

        aligned_body, align_upgrades = _rewrite_core_body_alignment(
            plan.core_body,
            plan.guarded_ptrs,
            plan.comptime_ints,
            upgrade_alignment=upgrade_alignment,
            emit_access_alignment_proofs=emit_access_alignment_proofs,
            extra_indent="",
            used_mover_syms=used_mover_syms,
        )

        aligned_lines = [
            *aligned_header,
            *plan.prelude,
            *aligned_contract_lines,
            *aligned_body,
        ]

        fallback_contracts: list[str] = []
        if plan.has_block_reduction and plan.bdim_var is not None:
            fallback_contracts.append(f"{fn.body_indent}requires({plan.bdim_var} == block_size)")

        fallback_lines = [
            *fallback_header,
            *plan.prelude,
            *fallback_contracts,
            *plan.core_body,
        ]

        replacement_block: list[str] = [*aligned_lines, "", "", *fallback_lines]
        for hblock in helper_blocks:
            replacement_block.extend(["", "", *hblock])

        claimed_names.add(aligned_name)
        claimed_names.add(fallback_name)
        claimed_names.update(new_helper_names)
        edits.append((fn.decorator_start, fn.body_end, replacement_block))
        edits.extend(site_edits_for_fn)
        fn_infos.append(
            FunctionMultiVersionInfo(
                name=fn.name,
                guard=primary_host_guard,
                fast_path_contracts=fast_contracts,
                alignment_upgrades=align_upgrades,
                aligned_name=aligned_name,
                fallback_name=fallback_name,
            )
        )

    if not fn_infos:
        return "\n".join(lines) + ("\n" if lines else ""), []

    # Apply all non-overlapping edits bottom-to-top.
    edits.sort(key=lambda item: item[0], reverse=True)
    out_lines = list(lines)
    prev_start: int | None = None
    for start, end, repl in edits:
        if prev_start is not None and end > prev_start:
            # Defensive fail-closed guard against overlapping spans.
            return "\n".join(lines) + ("\n" if lines else ""), []
        out_lines[start:end] = repl
        prev_start = start

    out_lines = _insert_mover_import(out_lines, used_mover_syms)
    return "\n".join(out_lines) + "\n", fn_infos


def synthesize_multiversion_source(
    source_text: str,
    suggestions: list[ContractSuggestion] | None = None,
    *,
    upgrade_alignment: bool = True,
    emit_access_alignment_proofs: bool = False,
    dispatch: Literal["device", "host"] = "device",
) -> tuple[str, list[FunctionMultiVersionInfo]]:
    """Transform Mojo source into a pure-Mojo runtime-guarded multi-versioned source.

    Returns `(transformed_source, list_of_function_infos)`.
    """
    if dispatch not in ("device", "host"):
        raise ValueError(f"Invalid dispatch mode {dispatch!r}; expected 'device' or 'host'")

    lines = source_text.splitlines()
    funcs = _parse_top_level_functions(lines)
    sug_by_fn: dict[str, list[ContractSuggestion]] = {}
    for s in suggestions or []:
        sug_by_fn.setdefault(s.function, []).append(s)

    if dispatch == "host":
        return _synthesize_host_dispatch(
            lines,
            funcs,
            sug_by_fn,
            upgrade_alignment=upgrade_alignment,
            emit_access_alignment_proofs=emit_access_alignment_proofs,
        )

    target_funcs = [f for f in funcs if f.name != "main"]
    if not target_funcs:
        return source_text, []

    used_mover_syms: list[str] = []
    fn_infos: list[FunctionMultiVersionInfo] = []
    # Apply edits bottom-to-top so line indices stay valid.
    out_lines = list(lines)

    for fn in reversed(target_funcs):
        plan = _analyze_kernel_guard(fn, out_lines[fn.body_start : fn.body_end], sug_by_fn)
        if plan is None:
            continue

        fast_contracts: list[str] = []
        for p_name in fn.ptr_params:
            if p_name in plan.guarded_ptrs:
                align_val = plan.guarded_ptrs[p_name]
                fast_contracts.append(f"prove_aligned[{align_val}]({p_name})")
                used_mover_syms.append("prove_aligned")

        prelude_contracts: list[str] = []
        if plan.has_block_reduction and plan.bdim_var is not None:
            prelude_contracts.append(f"{fn.body_indent}requires({plan.bdim_var} == block_size)")
            used_mover_syms.append("requires")

        if plan.dedup_scalar:
            combined_scalar = " and ".join(plan.dedup_scalar)
            fast_contracts.append(f"prove({combined_scalar})")
            used_mover_syms.append("prove")

        guard_expr = " and ".join(plan.guard_clauses)
        indent = fn.body_indent
        inner_indent = indent + "    "

        # Build fast-path body (indented by +4 spaces) with optional alignment=1 -> 16 upgrade.
        fast_body_lines: list[str] = [f"{inner_indent}{c_stmt}" for c_stmt in fast_contracts]
        rewritten_core, align_upgrades = _rewrite_core_body_alignment(
            plan.core_body,
            plan.guarded_ptrs,
            plan.comptime_ints,
            upgrade_alignment=upgrade_alignment,
            emit_access_alignment_proofs=emit_access_alignment_proofs,
            extra_indent="    ",
            used_mover_syms=used_mover_syms,
        )
        fast_body_lines.extend(rewritten_core)

        # Build exact original fallback body (indented by +4 spaces).
        slow_body_lines: list[str] = [f"    {ln}" if ln.strip() else "" for ln in plan.core_body]

        new_fn_body = [
            *plan.prelude,
            *prelude_contracts,
            f"{indent}if {guard_expr}:",
            *fast_body_lines,
            f"{indent}else:",
            *slow_body_lines,
        ]
        out_lines[fn.body_start : fn.body_end] = new_fn_body
        fn_infos.append(
            FunctionMultiVersionInfo(
                name=fn.name,
                guard=guard_expr,
                fast_path_contracts=fast_contracts,
                alignment_upgrades=align_upgrades,
            )
        )

    fn_infos.reverse()
    out_lines = _insert_mover_import(out_lines, used_mover_syms)
    return "\n".join(out_lines) + "\n", fn_infos


def multiversion_file(
    source: Path,
    *,
    output: Path | None = None,
    target_accelerator: str | None = None,
    desugar_comments: bool = False,
    include_dirs: list[Path] | None = None,
    timeout_ms: int = 5000,
    dry_run: bool = False,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    mojo_bin: Path | None = None,
    dispatch: Literal["device", "host"] = "device",
) -> MultiVersionReport:
    """Synthesize and verify a pure-Mojo multi-versioned kernel from `source`.

    Read-only on `source`. Writes `output` only when `not dry_run` and verification
    passes `--forbid-axioms --deny-warnings` (0 axioms, 0 warnings).
    """
    if dispatch not in ("device", "host"):
        raise ValueError(f"Invalid dispatch mode {dispatch!r}; expected 'device' or 'host'")

    src_abs = source.resolve()
    if not src_abs.exists():
        raise FileNotFoundError(f"Mojo source file not found: {src_abs}")
    if target_accelerator:
        validate_mcpu(target_accelerator)
        if not re.match(r"^(?:sm_\d+[a-z]?|gfx[0-9a-z]+)$", target_accelerator):
            raise ValueError(
                f"Invalid GPU --target-accelerator {target_accelerator!r}; "
                "expected NVIDIA `sm_*` or AMD `gfx*`"
            )

    orig_text = src_abs.read_text(encoding="utf-8")

    # 1) Run read-only `suggest_file` to discover missed optimization contracts.
    sug_report = suggest_file(
        src_abs,
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        mojo_bin=mojo_bin,
        timeout_ms=timeout_ms,
        target_accelerator=target_accelerator,
        desugar_comments=desugar_comments,
    )

    # 2) Synthesize pure-Mojo multi-versioned candidate (with 1 fallback without align upgrade).
    attempts = [True, False]
    best_source = orig_text
    best_infos: list[FunctionMultiVersionInfo] = []
    best_report: VerificationReport | None = None

    probe_inc_dirs = [src_abs.parent]
    for inc in include_dirs or []:
        if inc.resolve() != src_abs.parent:
            probe_inc_dirs.append(inc)

    with tempfile.TemporaryDirectory(prefix="mover_mv_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, do_align_upgrade in enumerate(attempts):
            cand_source, fn_infos = synthesize_multiversion_source(
                orig_text,
                sug_report.suggestions,
                upgrade_alignment=do_align_upgrade,
                dispatch=dispatch,
            )
            if not fn_infos:
                reason = (
                    "Host-dispatch multi-versioning requires at least one rewritable "
                    "`enqueue_function[<kernel>](...)` host launch site."
                    if dispatch == "host"
                    else "No target kernel functions found to multi-version."
                )
                return MultiVersionReport(
                    ok=False,
                    source_file=str(src_abs),
                    output=None,
                    dry_run=dry_run,
                    guard="",
                    functions=[],
                    source=orig_text,
                    verification=None,
                    failure_reason=reason,
                    dispatch=dispatch,
                )

            total_upgrades = sum(info.alignment_upgrades for info in fn_infos)
            if do_align_upgrade and total_upgrades > 0:
                # Soundness gate: prove `prove_aligned[16](ptr + off)` in Z3 for EVERY
                # upgraded access site before permitting `alignment=16` in the fast path.
                probe_source, _ = synthesize_multiversion_source(
                    orig_text,
                    sug_report.suggestions,
                    upgrade_alignment=True,
                    emit_access_alignment_proofs=True,
                    dispatch=dispatch,
                )
                probe_path = tmp_root / f"{src_abs.stem}_mv_probe_{idx}.mojo"
                probe_path.write_text(probe_source, encoding="utf-8")
                try:
                    probe_report = verify_file(
                        probe_path,
                        cache_dir=cache_dir,
                        include_dirs=probe_inc_dirs,
                        mojo_bin=mojo_bin,
                        timeout_ms=timeout_ms,
                        desugar_comments=False,
                        target_accelerator=target_accelerator,
                        use_cache=use_cache,
                    )
                except Exception:
                    continue
                if not _probe_proves_alignment(probe_report, min_proven=total_upgrades):
                    continue

            cand_path = tmp_root / f"{src_abs.stem}_mv_{idx}.mojo"
            cand_path.write_text(cand_source, encoding="utf-8")

            v_report = verify_file(
                cand_path,
                cache_dir=cache_dir,
                include_dirs=probe_inc_dirs,
                mojo_bin=mojo_bin,
                timeout_ms=timeout_ms,
                desugar_comments=False,
                target_accelerator=target_accelerator,
                use_cache=use_cache,
            )
            best_source = cand_source
            best_infos = fn_infos
            best_report = v_report

            if v_report.passes_policy(forbid_axioms=True, deny_warnings=True):
                break
            if do_align_upgrade and total_upgrades == 0:
                # `upgrade_alignment=False` would produce identical source.
                break

    passed = best_report is not None and best_report.passes_policy(
        forbid_axioms=True, deny_warnings=True
    )
    primary_guard = best_infos[0].guard if best_infos else ""
    written_out: str | None = None
    failure_reason: str | None = None

    if passed:
        if output is not None and not dry_run:
            out_abs = output.resolve()
            out_abs.parent.mkdir(parents=True, exist_ok=True)
            out_abs.write_text(best_source, encoding="utf-8")
            written_out = str(out_abs)
    else:
        violations = (
            best_report.policy_violations(forbid_axioms=True, deny_warnings=True)
            if best_report is not None
            else ["verification did not run"]
        )
        failure_reason = (
            "Synthesized multi-versioned kernel failed strict verification "
            f"(--forbid-axioms --deny-warnings): {'; '.join(violations)}"
        )

    return MultiVersionReport(
        ok=passed,
        source_file=str(src_abs),
        output=written_out,
        dry_run=dry_run,
        guard=primary_guard,
        functions=best_infos,
        source=best_source,
        verification=best_report,
        failure_reason=failure_reason,
        dispatch=dispatch,
    )
