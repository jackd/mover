"""Optional structured-comment -> pure-Mojo contract desugaring adapter (ADR-0002).

Allows annotating upstream Mojo / MAX files with structured comments (`# @requires`,
`# @ensures`, `# @prove`, `# @invariant`, `# @axiom("reason")`, `# @requires_aligned`,
`# @requires_disjoint`, `# @axiom_aligned`, `# @axiom_disjoint`) with ZERO
build-dependency changes (stock Mojo ignores comments).

When `mover verify --comments` or `mover build --comments` is invoked, this tiny
adapter desugars ONLY the `# @...` comment directives into pure-Mojo `mover.*`
marker calls inside a shadow `.mojo` file in `.mover-cache/`, then delegates
100% of parsing, typechecking, `comptime` elaboration, and verification to stock
`mojo` + `mover`'s existing LLVM IR -> VIR -> Z3 pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DIRECTIVE_RE = re.compile(r"^(\s*)#\s*@([a-z_]+)(.*)$")
_DEF_RE = re.compile(r"^(\s*)(?:def|fn)\s+[A-Za-z_][A-Za-z0-9_]*")
_DECORATOR_RE = re.compile(r"^\s*@")
_RETURN_RE = re.compile(r"^(\s*)return\s+(.+)$")

_AXIOM_ARG_RE = re.compile(r'^\s*\(\s*"([^"]*)"\s*\)\s+(.+)$')
_ALIGN_ARG_RE = re.compile(r"^\s*\[\s*(\d+)\s*\]\s*\((.+)\)\s*$")
_AXIOM_ALIGN_ARG_RE = re.compile(r'^\s*\[\s*(\d+)\s*,\s*"([^"]*)"\s*\]\s*\((.+)\)\s*$')
_AXIOM_DISJOINT_ARG_RE = re.compile(r'^\s*\[\s*"([^"]*)"\s*\]\s*\((.+)\)\s*$')

_MOVER_IMPORT_LINE = (
    "from mover import axiom, axiom_aligned, axiom_disjoint, ensures, ensuring, "
    "gpu_launch_bounds, invariant, prove, prove_aligned, requires, "
    "requires_aligned, requires_disjoint"
)


@dataclass(frozen=True)
class DesugarResult:
    """Desugared Mojo source plus line mapping back to the original file."""

    source: str
    # Maps 1-based line number in desugared source -> 1-based line number in original file.
    line_map: dict[int, int]
    directive_count: int


def _rewrite_directive(kind: str, rest: str) -> str | None:
    expr = rest.strip()
    if kind in ("requires", "ensures", "prove", "invariant"):
        return f"{kind}({expr})"
    if kind == "gpu_launch_bounds":
        if expr.startswith("(") and expr.endswith(")"):
            return f"gpu_launch_bounds{expr}"
        return f"gpu_launch_bounds({expr})"
    if kind == "axiom":
        m = _AXIOM_ARG_RE.match(expr)
        if m:
            reason, cond = m.group(1), m.group(2).strip()
            return f'axiom["{reason}"]({cond})'
        return None
    if kind in ("requires_aligned", "prove_aligned"):
        m = _ALIGN_ARG_RE.match(expr)
        if m:
            return f"{kind}[{m.group(1)}]({m.group(2).strip()})"
        return None
    if kind == "axiom_aligned":
        m = _AXIOM_ALIGN_ARG_RE.match(expr)
        if m:
            return f'axiom_aligned[{m.group(1)}, "{m.group(2)}"]({m.group(3).strip()})'
        return None
    if kind == "requires_disjoint":
        if expr.startswith("(") and expr.endswith(")"):
            return f"requires_disjoint{expr}"
        return f"requires_disjoint({expr})"
    if kind == "axiom_disjoint":
        m = _AXIOM_DISJOINT_ARG_RE.match(expr)
        if m:
            return f'axiom_disjoint["{m.group(1)}"]({m.group(2).strip()})'
        return None
    return None


def _indent_width(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def desugar_mojo_source(text: str) -> DesugarResult:
    """Desugar `# @...` contract comments into pure-Mojo `mover.*` calls."""
    raw_lines = text.splitlines()
    out_lines: list[str] = []
    line_map: dict[int, int] = {}
    directive_count = 0

    def emit(code: str, orig_line: int) -> None:
        out_lines.append(code)
        line_map[len(out_lines)] = orig_line

    # Insert `from mover import ...` right after an optional module docstring.
    insert_import_at = 0
    if raw_lines and raw_lines[0].lstrip().startswith('"""'):
        first = raw_lines[0].lstrip()
        if first.count('"""') >= 2 and len(first) > 3:
            insert_import_at = 1
        else:
            for j in range(1, len(raw_lines)):
                if '"""' in raw_lines[j]:
                    insert_import_at = j + 1
                    break

    # Pending signature-level directives attached to the next `def`/`fn`:
    # (kind, rewritten_call_or_cond, orig_line_no)
    pending_pre: list[tuple[str, int]] = []
    pending_ensures: list[tuple[str, int]] = []

    # Active function context for signature-level `# @ensures` rewriting on `return`:
    active_fn_indent: int | None = None
    active_ensures: list[tuple[str, int]] = []

    i = 0
    n = len(raw_lines)
    while i < n:
        if i == insert_import_at:
            emit(_MOVER_IMPORT_LINE, max(1, i))

        line = raw_lines[i]
        orig_lineno = i + 1
        stripped = line.strip()

        # Check if we left the active function body (dedented non-blank, non-comment line).
        if (
            active_fn_indent is not None
            and stripped
            and not stripped.startswith("#")
            and _indent_width(line) <= active_fn_indent
        ):
            active_fn_indent = None
            active_ensures = []

        # 1) Directive comment?
        m_dir = _DIRECTIVE_RE.match(line)
        if m_dir:
            indent, kind, rest = m_dir.group(1), m_dir.group(2), m_dir.group(3)
            # Determine whether this directive is signature-level (precedes decorators/`def`)
            # or inline inside a function body.
            lookahead = i + 1
            while lookahead < n:
                la_s = raw_lines[lookahead].strip()
                if (
                    not la_s
                    or _DIRECTIVE_RE.match(raw_lines[lookahead])
                    or _DECORATOR_RE.match(raw_lines[lookahead])
                ):
                    lookahead += 1
                    continue
                break
            is_sig_level = (
                lookahead < n
                and _DEF_RE.match(raw_lines[lookahead]) is not None
                and _indent_width(raw_lines[lookahead]) == len(indent)
            )

            if is_sig_level:
                if kind == "ensures":
                    pending_ensures.append((rest.strip(), orig_lineno))
                    directive_count += 1
                    i += 1
                    continue
                rewritten = _rewrite_directive(kind, rest)
                if rewritten is not None:
                    pending_pre.append((rewritten, orig_lineno))
                    directive_count += 1
                    i += 1
                    continue
            else:
                rewritten = _rewrite_directive(kind, rest)
                if rewritten is not None:
                    emit(f"{indent}{rewritten}", orig_lineno)
                    directive_count += 1
                    i += 1
                    continue

        # 2) Function definition with pending signature-level directives?
        if _DEF_RE.match(line) and (pending_pre or pending_ensures):
            fn_indent = _indent_width(line)
            # Emit header lines until the closing `:` of the signature.
            while i < n:
                emit(raw_lines[i], i + 1)
                if raw_lines[i].rstrip().endswith(":"):
                    i += 1
                    break
                i += 1

            # Determine body indentation from the first non-blank line inside the body.
            body_indent = " " * (fn_indent + 4)
            for k in range(i, n):
                if raw_lines[k].strip():
                    body_indent = " " * _indent_width(raw_lines[k])
                    break

            for call_str, dir_line in pending_pre:
                emit(f"{body_indent}{call_str}", dir_line)
            pending_pre = []

            active_fn_indent = fn_indent
            active_ensures = pending_ensures
            pending_ensures = []
            continue

        # 3) `return <expr>` inside a function with signature-level `# @ensures`?
        if active_ensures:
            m_ret = _RETURN_RE.match(line)
            if m_ret:
                r_indent, ret_expr = m_ret.group(1), m_ret.group(2).strip()
                emit(f"{r_indent}var __mover_result = {ret_expr}", orig_lineno)
                for ens_expr, ens_line in active_ensures:
                    # Replace standalone `result` identifier with `__mover_result`.
                    bound = re.sub(r"\bresult\b", "__mover_result", ens_expr)
                    emit(f"{r_indent}ensures({bound})", ens_line)
                emit(f"{r_indent}return __mover_result", orig_lineno)
                i += 1
                continue

        emit(line, orig_lineno)
        i += 1

    if n == 0:
        emit(_MOVER_IMPORT_LINE, 1)

    return DesugarResult(
        source="\n".join(out_lines) + "\n",
        line_map=line_map,
        directive_count=directive_count,
    )
