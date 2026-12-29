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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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

    def to_dict(self, *, verification_dict: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "source_file": self.source_file,
            "output": self.output,
            "dry_run": self.dry_run,
            "guard": self.guard,
            "functions": [
                {
                    "name": f.name,
                    "guard": f.guard,
                    "fast_path_contracts": list(f.fast_path_contracts),
                    "alignment_upgrades": f.alignment_upgrades,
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
        if self.guard:
            lines.append(f"  Uniform guard : {self.guard}")
        for fn in self.functions:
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
    header_start: int
    body_start: int
    body_end: int
    body_indent: str
    all_params: list[str]
    ptr_params: list[str]
    int_params: list[str]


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
                m = _PARAM_RE.match(chunk)
                if m:
                    params.append((m.group(1), m.group(2).strip()))
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        m = _PARAM_RE.match(tail)
        if m:
            params.append((m.group(1), m.group(2).strip()))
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

        funcs.append(
            _ParsedFunction(
                name=fn_name,
                header_start=header_start,
                body_start=body_start,
                body_end=body_end,
                body_indent=body_indent,
                all_params=all_params,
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


def _insert_mover_import(lines: list[str], symbols: list[str]) -> list[str]:
    """Insert `from mover import ...` after the module docstring and existing imports."""
    if not symbols:
        return lines
    needed = sorted(set(symbols))
    joined = ", ".join(needed)
    import_stmt = f"from mover import {joined}"

    # Avoid duplicating if already present.
    full = "\n".join(lines)
    if all(re.search(rf"\bfrom\s+mover\b[^\n]*\b{sym}\b", full) for sym in needed):
        return lines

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
    if report.axioms or report.entrypoint_preconditions:
        return False
    return all(w.code == "DIVERGENT_ASSUME" for w in report.warnings)


def synthesize_multiversion_source(
    source_text: str,
    suggestions: list[ContractSuggestion] | None = None,
    *,
    upgrade_alignment: bool = True,
    emit_access_alignment_proofs: bool = False,
) -> tuple[str, list[FunctionMultiVersionInfo]]:
    """Transform Mojo source into a pure-Mojo runtime-guarded multi-versioned source.

    Returns `(transformed_source, list_of_function_infos)`.
    """
    lines = source_text.splitlines()
    funcs = _parse_top_level_functions(lines)
    sug_by_fn: dict[str, list[ContractSuggestion]] = {}
    for s in suggestions or []:
        sug_by_fn.setdefault(s.function, []).append(s)

    target_funcs = [f for f in funcs if f.name != "main"]
    if not target_funcs:
        return source_text, []

    used_mover_syms: list[str] = []
    fn_infos: list[FunctionMultiVersionInfo] = []
    # Apply edits bottom-to-top so line indices stay valid.
    out_lines = list(lines)

    for fn in reversed(target_funcs):
        fn_lines = out_lines[fn.body_start : fn.body_end]
        prelude, core_body = _split_prelude_and_body(fn_lines, fn.body_indent)
        if not core_body:
            continue

        # Discover prelude bindings.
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
        fast_contracts: list[str] = []
        guarded_ptrs: dict[str, int] = {}
        seen_clauses: set[str] = set()

        def _add_clause(
            clause: str,
            _seen: set[str] = seen_clauses,
            _clauses: list[str] = guard_clauses,
        ) -> None:
            c = clause.strip()
            if c and c not in _seen:
                _seen.add(c)
                _clauses.append(c)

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
                fast_contracts.append(f"prove_aligned[{align_val}]({p_name})")
                used_mover_syms.append("prove_aligned")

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
        # If the kernel uses fixed-size block reductions (`block.sum`/`block.max`),
        # emit `requires(bdim == block_size)` in the prelude (proven automatically at
        # host launch sites with 0 axioms, and needed by both fast and fallback paths).
        prelude_contracts: list[str] = []
        has_block_reduction = (
            bdim_var is not None
            and "block_size" in comptime_ints
            and ("block.sum[" in core_text or "block.max[" in core_text)
        )
        if has_block_reduction and bdim_var is not None:
            prelude_contracts.append(f"{fn.body_indent}requires({bdim_var} == block_size)")
            used_mover_syms.append("requires")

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
        in_scope_int_vars = {param_to_local.get(ip, ip) for ip in fn.int_params} | set(
            fn.int_params
        )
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

        if dedup_scalar:
            combined_scalar = " and ".join(dedup_scalar)
            fast_contracts.append(f"prove({combined_scalar})")
            used_mover_syms.append("prove")

        if not guard_clauses:
            continue

        guard_expr = " and ".join(guard_clauses)
        indent = fn.body_indent
        inner_indent = indent + "    "

        # Build fast-path body (indented by +4 spaces) with optional alignment=1 -> 16 upgrade.
        align_upgrades = 0
        fast_body_lines: list[str] = []
        for c_stmt in fast_contracts:
            fast_body_lines.append(f"{inner_indent}{c_stmt}")

        can_upgrade_align = (
            upgrade_alignment and bool(guarded_ptrs) and all(v >= 16 for v in guarded_ptrs.values())
        )
        tile_tensors: dict[str, tuple[str, list[str]]] = {}
        for line_idx, ln in enumerate(core_body):
            if not ln.strip():
                fast_body_lines.append("")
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
                        fast_body_lines.append(f"    {line_lead}prove_aligned[16]({addr_expr})")
                        used_mover_syms.append("prove_aligned")
                    rewritten = _ALIGN1_RE.sub("alignment=16", rewritten, count=1)
                    align_upgrades += 1
            fast_body_lines.append(f"    {rewritten}")

        # Build exact original fallback body (indented by +4 spaces).
        slow_body_lines: list[str] = [f"    {ln}" if ln.strip() else "" for ln in core_body]

        new_fn_body = [
            *prelude,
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
) -> MultiVersionReport:
    """Synthesize and verify a pure-Mojo multi-versioned kernel from `source`.

    Read-only on `source`. Writes `output` only when `not dry_run` and verification
    passes `--forbid-axioms --deny-warnings` (0 axioms, 0 warnings).
    """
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
            )
            if not fn_infos:
                return MultiVersionReport(
                    ok=False,
                    source_file=str(src_abs),
                    output=None,
                    dry_run=dry_run,
                    guard="",
                    functions=[],
                    source=orig_text,
                    verification=None,
                    failure_reason="No target kernel functions found to multi-version.",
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
    )
