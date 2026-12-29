"""Optional structured-comment -> pure-Mojo contract desugaring adapter (ADR-0002).

Allows annotating upstream Mojo / MAX files with structured comments (`# @requires`,
`# @ensures`, `# @prove`, `# @invariant`, `# @gpu_launch_bounds`, `# @mark_divergent`,
`# @axiom`, `# @*_aligned`, `# @*_nonnull`, `# @*_disjoint`, `# @*_disjoint_slices`)
with ZERO build-dependency changes (stock Mojo ignores comments).

When `mover verify --comments` (or `build`/`diff`/`lower --comments`) is invoked,
this adapter validates and desugars `# @...` comment directives into pure-Mojo
`mover.*` marker calls inside a shadow `.mojo` file in `.mover-cache/`, failing
closed with `ValueError("<source_name>:<line>: ...")` on malformed or unrecognized
directives.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

_COMMENT_AT_RE = re.compile(r"^(\s*)#\s*@([A-Za-z_][A-Za-z0-9_]*)(.*)$")
_ANON_AT_RE = re.compile(r"^\s*#\s*@")
_DEF_RE = re.compile(r"^(\s*)(?:async\s+)?(?:def|fn)\s+[A-Za-z_][A-Za-z0-9_]*")
_DECORATOR_RE = re.compile(r"^\s*@")
_STANDALONE_RETURN_RE = re.compile(r"^(\s*)return(?=$|[^A-Za-z0-9_])(.*)$")
_INLINE_BRANCH_RE = re.compile(r"^(\s*)(?:if|elif|else)(?=$|[^A-Za-z0-9_])")
_TRAILING_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")
_NON_POSTFIX_KEYWORDS = frozenset(
    {"and", "or", "not", "in", "is", "if", "else", "lambda", "return", "yield"}
)

_MOVER_DIRECTIVES = frozenset(
    {
        "requires",
        "ensures",
        "prove",
        "invariant",
        "gpu_launch_bounds",
        "mark_divergent",
        "axiom",
        "requires_aligned",
        "prove_aligned",
        "ensures_aligned",
        "axiom_aligned",
        "prove_bank_conflict_free",
        "requires_nonnull",
        "prove_nonnull",
        "axiom_nonnull",
        "requires_disjoint",
        "prove_disjoint",
        "ensures_disjoint",
        "axiom_disjoint",
        "requires_disjoint_slices",
        "prove_disjoint_slices",
        "requires_isfinite",
        "prove_isfinite",
        "ensures_isfinite",
        "axiom_isfinite",
        "requires_positive",
        "prove_positive",
        "ensures_positive",
        "axiom_positive",
        "requires_nonneg",
        "prove_nonneg",
        "ensures_nonneg",
        "axiom_nonneg",
        "prove_race_free",
        "prove_mma_fragment_layout",
        "prove_tma_swizzle_box",
    }
)

_ENSURES_DIRECTIVES = frozenset(
    {
        "ensures",
        "ensures_aligned",
        "ensures_disjoint",
        "ensures_isfinite",
        "ensures_positive",
        "ensures_nonneg",
    }
)

_SIG_LEVEL_DIRECTIVES = frozenset(
    {
        "requires",
        "requires_aligned",
        "requires_nonnull",
        "requires_disjoint",
        "requires_disjoint_slices",
        "requires_isfinite",
        "requires_positive",
        "requires_nonneg",
        "ensures",
        "ensures_aligned",
        "ensures_disjoint",
        "ensures_isfinite",
        "ensures_positive",
        "ensures_nonneg",
        "gpu_launch_bounds",
        "axiom",
        "axiom_aligned",
        "axiom_nonnull",
        "axiom_disjoint",
        "axiom_isfinite",
        "axiom_positive",
        "axiom_nonneg",
    }
)

_KNOWN_MOJO_DECORATORS = frozenset(
    {
        "always_inline",
        "no_inline",
        "parameter",
        "fieldwise_init",
        "value",
        "register_passable",
        "trivial_register_passable",
        "explicit_destroy",
        "implicitly_copyable",
        "implicit",
        "export",
        "compiler",
        "staticmethod",
        "deprecated",
        "doc_private",
        "doc_hidden",
        "noncapturing",
        "capturing",
        "closure",
        "unroll",
    }
)

# Single physical line so `res.source.splitlines()[0]` exposes all imported symbols.
_MOVER_IMPORT_LINE = (
    "from mover import axiom, axiom_aligned, axiom_disjoint, axiom_isfinite, "
    "axiom_nonneg, axiom_nonnull, axiom_positive, ensures, ensures_aligned, "
    "ensures_disjoint, ensures_isfinite, ensures_nonneg, ensures_positive, "
    "ensuring, gpu_launch_bounds, invariant, mark_divergent, prove, "
    "prove_aligned, prove_bank_conflict_free, prove_disjoint, "
    "prove_disjoint_slices, prove_isfinite, prove_mma_fragment_layout, "
    "prove_nonneg, prove_nonnull, prove_positive, prove_race_free, "
    "prove_tma_swizzle_box, requires, requires_aligned, requires_disjoint, "
    "requires_disjoint_slices, requires_isfinite, requires_nonneg, "
    "requires_nonnull, requires_positive"
)


@dataclass(frozen=True)
class DesugarResult:
    """Desugared Mojo source plus line mapping back to the original file."""

    source: str
    # Maps 1-based line number in desugared source -> 1-based line number in original file.
    line_map: dict[int, int]
    directive_count: int


def _advance_docstring_state(
    line: str,
    in_delim: str | None,
) -> tuple[bool, str | None, str | None]:
    """Track multiline triple-quoted string state across lines.

    Returns `(started_in_docstring, next_delim, post_close_tail)`.
    When `started_in_docstring` is True and the active `in_delim` closes on `line`,
    `post_close_tail` is the substring of `line` following that closing triple-quote
    delimiter; otherwise `post_close_tail` is `None`.
    """
    started_in_doc = in_delim is not None
    post_close_tail: str | None = None
    i = 0
    n = len(line)
    cur = in_delim
    while i < n:
        if cur is not None:
            if line[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if line.startswith(cur, i):
                cur = None
                i += 3
                if started_in_doc and post_close_tail is None:
                    post_close_tail = line[i:]
                continue
            i += 1
        else:
            ch = line[i]
            if ch == "#":
                break
            if line.startswith('"""', i) or line.startswith("'''", i):
                cur = line[i : i + 3]
                i += 3
                continue
            if ch in ('"', "'"):
                quote = ch
                i += 1
                while i < n:
                    if line[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if line[i] == quote:
                        i += 1
                        break
                    i += 1
                continue
            i += 1
    return started_in_doc, cur, post_close_tail


def _err(source_name: str, lineno: int, msg: str) -> ValueError:
    return ValueError(f"{source_name}:{lineno}: {msg}")


def _reject_embedded_contract_directive(
    line: str,
    lineno: int,
    source_name: str,
    context: str,
) -> None:
    """Fail closed if a contract or unrecognized `# @...` directive appears mid-construct."""
    m_dir = _COMMENT_AT_RE.match(line)
    if m_dir is not None:
        kind = m_dir.group(2)
        if kind.startswith("__") or kind in _KNOWN_MOJO_DECORATORS:
            return
        if kind not in _MOVER_DIRECTIVES:
            raise _err(
                source_name,
                lineno,
                f"unrecognized comment contract directive '@{kind}' ({context})",
            )
        raise _err(
            source_name,
            lineno,
            f"comment contract directive '@{kind}' cannot appear {context}",
        )
    if _ANON_AT_RE.match(line) is not None:
        raise _err(
            source_name,
            lineno,
            f"malformed '# @...' comment contract directive ({context})",
        )


def _check_balanced_and_normalize_brackets(
    expr: str,
    *,
    source_name: str,
    lineno: int,
    directive: str,
) -> str:
    """Verify balanced delimiters/quotes and normalize `[k=v]` & `p[]` for AST check."""
    stack: list[str] = []
    open_bracket_indices: list[int] = []
    out: list[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {")": "(", "]": "[", "}": "{"}
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in ('"', "'"):
            if expr.startswith(ch * 3, i):
                raise _err(
                    source_name,
                    lineno,
                    f"triple-quoted string not allowed in '@{directive}' directive",
                )
            quote = ch
            out.append(ch)
            i += 1
            closed = False
            while i < n:
                c2 = expr[i]
                out.append(c2)
                if c2 == "\\" and i + 1 < n:
                    out.append(expr[i + 1])
                    i += 2
                    continue
                if c2 == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise _err(
                    source_name,
                    lineno,
                    f"unterminated string literal in '@{directive}' directive",
                )
            continue

        if ch == ";":
            raise _err(
                source_name,
                lineno,
                f"unexpected ';' in '@{directive}' directive",
            )
        if ch == "#":
            raise _err(
                source_name,
                lineno,
                f"trailing '#' comment not allowed inside '@{directive}' directive",
            )
        if ch in pairs:
            if ch == "[":
                open_bracket_indices.append(len(out))
            stack.append(ch)
            out.append(ch)
            i += 1
            continue
        if ch in closers:
            if not stack or stack[-1] != closers[ch]:
                raise _err(
                    source_name,
                    lineno,
                    f"unbalanced '{ch}' in '@{directive}' directive",
                )
            stack.pop()
            if ch == "]" and open_bracket_indices:
                open_pos = open_bracket_indices.pop()
                if not "".join(out[open_pos + 1 :]).strip():
                    prefix = "".join(out[:open_pos]).rstrip()
                    is_postfix = False
                    if prefix.endswith((")", "]")):
                        is_postfix = True
                    else:
                        m_ident = _TRAILING_IDENT_RE.search(prefix)
                        if m_ident is not None and m_ident.group(0) not in _NON_POSTFIX_KEYWORDS:
                            is_postfix = True
                    if is_postfix:
                        out.append("0")
            out.append(ch)
            i += 1
            continue

        # Normalize Mojo comptime keyword parameter `[name=val]` -> `[name:val]` for `ast.parse`.
        if (
            ch == "="
            and stack
            and stack[-1] == "["
            and (i == 0 or expr[i - 1] not in "=!<>")
            and (i + 1 >= n or expr[i + 1] != "=")
        ):
            out.append(":")
            i += 1
            continue

        out.append(ch)
        i += 1

    if stack:
        raise _err(
            source_name,
            lineno,
            f"unclosed '{stack[-1]}' in '@{directive}' directive",
        )
    return "".join(out)


def _consume_balanced_group(
    text: str,
    open_ch: str,
    close_ch: str,
    *,
    source_name: str,
    lineno: int,
    directive: str,
) -> tuple[str, str]:
    """Consume a leading `open_ch ... close_ch` group, returning `(inner, rest)`."""
    if not text.startswith(open_ch):
        raise _err(
            source_name,
            lineno,
            f"expected '{open_ch}' in '@{directive}' directive",
        )
    _check_balanced_and_normalize_brackets(
        text, source_name=source_name, lineno=lineno, directive=directive
    )
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[1:i], text[i + 1 :]
        i += 1
    raise _err(source_name, lineno, f"unclosed '{open_ch}' in '@{directive}' directive")


def _unwrap_outer_parens(
    expr: str,
    *,
    source_name: str,
    lineno: int,
    directive: str,
) -> str:
    """Unwrap outer `(...)` ONLY when the opening `(` at index 0 closes at `len(expr) - 1`."""
    s = expr.strip()
    _check_balanced_and_normalize_brackets(
        s, source_name=source_name, lineno=lineno, directive=directive
    )
    while s.startswith("(") and s.endswith(")"):
        inner, rest = _consume_balanced_group(
            s, "(", ")", source_name=source_name, lineno=lineno, directive=directive
        )
        if rest:
            break
        if not inner.strip():
            raise _err(source_name, lineno, f"empty parentheses in '@{directive}' directive")
        s = inner.strip()
    return s


def _split_top_level_commas(text: str) -> list[str]:
    """Split `text` on top-level commas, preserving empty segments so trailing commas fail."""
    s = text.strip()
    if not s:
        return []
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if s[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if s[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
        i += 1
    parts.append(s[start:].strip())
    return parts


def _validate_single_expr(
    expr: str,
    *,
    source_name: str,
    lineno: int,
    directive: str,
) -> str:
    s = expr.strip()
    if not s:
        raise _err(source_name, lineno, f"missing expression in '@{directive}' directive")
    norm = _check_balanced_and_normalize_brackets(
        s, source_name=source_name, lineno=lineno, directive=directive
    )
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError as exc:
        raise _err(
            source_name,
            lineno,
            f"invalid expression syntax in '@{directive}' directive: {s!r}",
        ) from exc
    if isinstance(tree.body, ast.Tuple):
        raise _err(
            source_name,
            lineno,
            f"unexpected comma-separated tuple in '@{directive}' directive: {s!r}",
        )
    return s


def _validate_string_literal(
    expr: str,
    *,
    source_name: str,
    lineno: int,
    directive: str,
) -> str:
    """Validate a string-literal reason argument and emit a double-quoted Mojo string literal."""
    s = expr.strip()
    if len(s) < 2 or s[0] != '"' or s[-1] != '"':
        raise _err(
            source_name,
            lineno,
            f"expected double-quoted reason string literal in '@{directive}', got {s!r}",
        )
    _check_balanced_and_normalize_brackets(
        s, source_name=source_name, lineno=lineno, directive=directive
    )
    try:
        val = ast.literal_eval(s)
    except (SyntaxError, ValueError) as exc:
        raise _err(
            source_name,
            lineno,
            f"invalid reason string literal in '@{directive}': {s!r}",
        ) from exc
    if not isinstance(val, str):
        raise _err(
            source_name,
            lineno,
            f"expected string literal reason in '@{directive}', got {s!r}",
        )
    return s


def _validate_align_param(
    expr: str,
    *,
    source_name: str,
    lineno: int,
    directive: str,
) -> str:
    s = _validate_single_expr(expr, source_name=source_name, lineno=lineno, directive=directive)
    try:
        tree = ast.parse(s, mode="eval")
        val = ast.literal_eval(tree)
    except (SyntaxError, ValueError):
        return s
    if isinstance(val, bool) or not isinstance(val, int):
        raise _err(
            source_name,
            lineno,
            f"alignment parameter in '@{directive}' must be an integer, got {s!r}",
        )
    if val <= 0 or (val & (val - 1)) != 0:
        raise _err(
            source_name,
            lineno,
            f"alignment parameter in '@{directive}' must be a positive power of two, got {val}",
        )
    return s


def _parse_bracket_and_paren_call(
    rest: str,
    *,
    source_name: str,
    lineno: int,
    directive: str,
) -> tuple[str, str]:
    s = rest.strip()
    if not s.startswith("["):
        raise _err(
            source_name,
            lineno,
            f"'@{directive}' requires '[...](...)' syntax",
        )
    bracket_inner, after_bracket = _consume_balanced_group(
        s, "[", "]", source_name=source_name, lineno=lineno, directive=directive
    )
    after_bracket = after_bracket.lstrip()
    if not after_bracket.startswith("("):
        raise _err(
            source_name,
            lineno,
            f"'@{directive}' requires '(...)' argument list after '[...]'",
        )
    paren_inner, trailing = _consume_balanced_group(
        after_bracket, "(", ")", source_name=source_name, lineno=lineno, directive=directive
    )
    if trailing.strip():
        raise _err(
            source_name,
            lineno,
            f"unexpected trailing tokens {trailing.strip()!r} after '@{directive}' directive",
        )
    return bracket_inner, paren_inner


def _rewrite_directive_strict(
    kind: str,
    rest: str,
    *,
    source_name: str,
    lineno: int,
) -> tuple[str, str | None]:
    """Validate and rewrite a single `# @<kind><rest>` directive.

    Returns `(rewritten_call, ensures_unwrapped_expr_if_ensures)`.
    """
    if not rest or not rest.strip():
        if kind == "prove_race_free":
            return "prove_race_free()", None
        raise _err(source_name, lineno, f"missing arguments for '@{kind}' directive")
    if not rest[0].isspace() and rest[0] not in "([":
        raise _err(
            source_name,
            lineno,
            f"malformed syntax after '@{kind}' directive: {rest.strip()!r}",
        )

    s = rest.strip()

    if kind in (
        "requires",
        "ensures",
        "prove",
        "invariant",
        "mark_divergent",
        "requires_nonnull",
        "prove_nonnull",
        "requires_isfinite",
        "prove_isfinite",
        "ensures_isfinite",
        "requires_positive",
        "prove_positive",
        "ensures_positive",
        "requires_nonneg",
        "prove_nonneg",
        "ensures_nonneg",
    ):
        if s.startswith("["):
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' does not take '[...]' comptime parameters",
            )
        inner = _unwrap_outer_parens(s, source_name=source_name, lineno=lineno, directive=kind)
        expr = _validate_single_expr(inner, source_name=source_name, lineno=lineno, directive=kind)
        return f"{kind}({expr})", (expr if kind == "ensures" else None)

    if kind == "gpu_launch_bounds":
        if s.startswith("["):
            raise _err(
                source_name,
                lineno,
                "'@gpu_launch_bounds' does not take '[...]' comptime parameters",
            )
        inner = _unwrap_outer_parens(s, source_name=source_name, lineno=lineno, directive=kind)
        args = _split_top_level_commas(inner)
        if len(args) != 4:
            raise _err(
                source_name,
                lineno,
                f"'@gpu_launch_bounds' expects 4 arguments (tid, bid, bdim, gdim), got {len(args)}",
            )
        checked = [
            _validate_single_expr(a, source_name=source_name, lineno=lineno, directive=kind)
            for a in args
        ]
        return f"gpu_launch_bounds({', '.join(checked)})", None

    if kind in ("requires_disjoint", "prove_disjoint", "ensures_disjoint"):
        if s.startswith("["):
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' does not take '[...]' comptime parameters",
            )
        inner = _unwrap_outer_parens(s, source_name=source_name, lineno=lineno, directive=kind)
        args = _split_top_level_commas(inner)
        if len(args) != 2:
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' expects 2 arguments, got {len(args)}",
            )
        a0 = _validate_single_expr(args[0], source_name=source_name, lineno=lineno, directive=kind)
        a1 = _validate_single_expr(args[1], source_name=source_name, lineno=lineno, directive=kind)
        return f"{kind}({a0}, {a1})", None

    if kind in ("requires_disjoint_slices", "prove_disjoint_slices"):
        if s.startswith("["):
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' does not take '[...]' comptime parameters",
            )
        inner = _unwrap_outer_parens(s, source_name=source_name, lineno=lineno, directive=kind)
        args = _split_top_level_commas(inner)
        if len(args) not in (2, 4):
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' expects 2 arguments (s1, s2) or 4 arguments "
                f"(p1, len1, p2, len2), got {len(args)}",
            )
        checked = [
            _validate_single_expr(a, source_name=source_name, lineno=lineno, directive=kind)
            for a in args
        ]
        return f"{kind}({', '.join(checked)})", None

    if kind == "prove_bank_conflict_free":
        if s.startswith("["):
            b_inner, p_inner = _parse_bracket_and_paren_call(
                s, source_name=source_name, lineno=lineno, directive=kind
            )
            b_args = _split_top_level_commas(b_inner)
            if not (1 <= len(b_args) <= 3):
                raise _err(
                    source_name,
                    lineno,
                    "'@prove_bank_conflict_free' expects 1 to 3 integer parameters in '[...]', "
                    f"got {len(b_args)}",
                )
            checked_b = [
                _validate_align_param(b, source_name=source_name, lineno=lineno, directive=kind)
                for b in b_args
            ]
            p_args = _split_top_level_commas(p_inner)
            if len(p_args) != 1:
                raise _err(
                    source_name,
                    lineno,
                    f"'@prove_bank_conflict_free' expects 1 pointer argument, got {len(p_args)}",
                )
            ptr_expr = _validate_single_expr(
                p_args[0], source_name=source_name, lineno=lineno, directive=kind
            )
            return f"prove_bank_conflict_free[{', '.join(checked_b)}]({ptr_expr})", None
        p_inner = _unwrap_outer_parens(s, source_name=source_name, lineno=lineno, directive=kind)
        p_args = _split_top_level_commas(p_inner)
        if len(p_args) != 1:
            raise _err(
                source_name,
                lineno,
                f"'@prove_bank_conflict_free' expects 1 pointer argument, got {len(p_args)}",
            )
        ptr_expr = _validate_single_expr(
            p_args[0], source_name=source_name, lineno=lineno, directive=kind
        )
        return f"prove_bank_conflict_free({ptr_expr})", None

    if kind == "prove_race_free":
        s_stripped = s.strip()
        if s_stripped == "" or s_stripped == "()":
            return "prove_race_free()", None
        raise _err(
            source_name,
            lineno,
            f"'@prove_race_free' takes no arguments, got {s_stripped!r}",
        )

    if kind == "prove_mma_fragment_layout":
        b_inner, p_inner = _parse_bracket_and_paren_call(
            s, source_name=source_name, lineno=lineno, directive=kind
        )
        b_args = _split_top_level_commas(b_inner)
        if len(b_args) != 2:
            raise _err(
                source_name,
                lineno,
                "'@prove_mma_fragment_layout' expects 2 string parameters [shape, operand], "
                f"got {len(b_args)}",
            )
        checked_b = [
            _validate_single_expr(b, source_name=source_name, lineno=lineno, directive=kind)
            for b in b_args
        ]
        p_args = _split_top_level_commas(p_inner)
        if len(p_args) != 4:
            raise _err(
                source_name,
                lineno,
                "'@prove_mma_fragment_layout' expects 4 arguments (lane_id, reg_idx, row, col), "
                f"got {len(p_args)}",
            )
        checked_p = [
            _validate_single_expr(a, source_name=source_name, lineno=lineno, directive=kind)
            for a in p_args
        ]
        return (
            f"prove_mma_fragment_layout[{', '.join(checked_b)}]({', '.join(checked_p)})",
            None,
        )

    if kind == "prove_tma_swizzle_box":
        if s.startswith("["):
            b_inner, p_inner = _parse_bracket_and_paren_call(
                s, source_name=source_name, lineno=lineno, directive=kind
            )
            b_args = _split_top_level_commas(b_inner)
            if len(b_args) != 1:
                raise _err(
                    source_name,
                    lineno,
                    "'@prove_tma_swizzle_box' expects 1 integer parameter [swizzle_bytes], "
                    f"got {len(b_args)}",
                )
            swz_expr = _validate_align_param(
                b_args[0], source_name=source_name, lineno=lineno, directive=kind
            )
            p_args = _split_top_level_commas(p_inner)
            if len(p_args) != 4:
                raise _err(
                    source_name,
                    lineno,
                    "'@prove_tma_swizzle_box' expects 4 arguments "
                    f"(base_ptr, box_rows, box_cols, elem_bytes), got {len(p_args)}",
                )
            checked_p = [
                _validate_single_expr(a, source_name=source_name, lineno=lineno, directive=kind)
                for a in p_args
            ]
            return f"prove_tma_swizzle_box[{swz_expr}]({', '.join(checked_p)})", None
        p_inner = _unwrap_outer_parens(s, source_name=source_name, lineno=lineno, directive=kind)
        p_args = _split_top_level_commas(p_inner)
        if len(p_args) != 4:
            raise _err(
                source_name,
                lineno,
                "'@prove_tma_swizzle_box' expects 4 arguments "
                f"(base_ptr, box_rows, box_cols, elem_bytes), got {len(p_args)}",
            )
        checked_p = [
            _validate_single_expr(a, source_name=source_name, lineno=lineno, directive=kind)
            for a in p_args
        ]
        return f"prove_tma_swizzle_box({', '.join(checked_p)})", None

    if kind in ("requires_aligned", "prove_aligned", "ensures_aligned"):
        b_inner, p_inner = _parse_bracket_and_paren_call(
            s, source_name=source_name, lineno=lineno, directive=kind
        )
        b_args = _split_top_level_commas(b_inner)
        if len(b_args) != 1:
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' expects 1 alignment parameter in '[...]', got {len(b_args)}",
            )
        align_expr = _validate_align_param(
            b_args[0], source_name=source_name, lineno=lineno, directive=kind
        )
        p_args = _split_top_level_commas(p_inner)
        if len(p_args) != 1:
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' expects 1 pointer/buffer argument, got {len(p_args)}",
            )
        ptr_expr = _validate_single_expr(
            p_args[0], source_name=source_name, lineno=lineno, directive=kind
        )
        return f"{kind}[{align_expr}]({ptr_expr})", None

    if kind == "axiom_aligned":
        b_inner, p_inner = _parse_bracket_and_paren_call(
            s, source_name=source_name, lineno=lineno, directive=kind
        )
        b_args = _split_top_level_commas(b_inner)
        if len(b_args) != 2:
            raise _err(
                source_name,
                lineno,
                f"'@axiom_aligned' expects '[align, \"reason\"]', got {len(b_args)} parameter(s)",
            )
        align_expr = _validate_align_param(
            b_args[0], source_name=source_name, lineno=lineno, directive=kind
        )
        reason_lit = _validate_string_literal(
            b_args[1], source_name=source_name, lineno=lineno, directive=kind
        )
        p_args = _split_top_level_commas(p_inner)
        if len(p_args) != 1:
            raise _err(
                source_name,
                lineno,
                f"'@axiom_aligned' expects 1 pointer/buffer argument, got {len(p_args)}",
            )
        ptr_expr = _validate_single_expr(
            p_args[0], source_name=source_name, lineno=lineno, directive=kind
        )
        return f"axiom_aligned[{align_expr}, {reason_lit}]({ptr_expr})", None

    if kind in (
        "axiom_nonnull",
        "axiom_disjoint",
        "axiom_isfinite",
        "axiom_positive",
        "axiom_nonneg",
    ):
        b_inner, p_inner = _parse_bracket_and_paren_call(
            s, source_name=source_name, lineno=lineno, directive=kind
        )
        b_args = _split_top_level_commas(b_inner)
        if len(b_args) != 1:
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' expects '[\"reason\"]', got {len(b_args)} parameter(s)",
            )
        reason_lit = _validate_string_literal(
            b_args[0], source_name=source_name, lineno=lineno, directive=kind
        )
        p_args = _split_top_level_commas(p_inner)
        expected_arity = 2 if kind == "axiom_disjoint" else 1
        if len(p_args) != expected_arity:
            raise _err(
                source_name,
                lineno,
                f"'@{kind}' expects {expected_arity} argument(s), got {len(p_args)}",
            )
        checked_p = [
            _validate_single_expr(a, source_name=source_name, lineno=lineno, directive=kind)
            for a in p_args
        ]
        return f"{kind}[{reason_lit}]({', '.join(checked_p)})", None

    if kind == "axiom":
        if s.startswith("["):
            b_inner, p_inner = _parse_bracket_and_paren_call(
                s, source_name=source_name, lineno=lineno, directive=kind
            )
            b_args = _split_top_level_commas(b_inner)
            if len(b_args) != 1:
                raise _err(
                    source_name,
                    lineno,
                    f"'@axiom' expects '[\"reason\"]', got {len(b_args)} parameter(s)",
                )
            reason_lit = _validate_string_literal(
                b_args[0], source_name=source_name, lineno=lineno, directive=kind
            )
            p_args = _split_top_level_commas(p_inner)
            if len(p_args) != 1:
                raise _err(
                    source_name,
                    lineno,
                    f"'@axiom' expects 1 boolean condition argument, got {len(p_args)}",
                )
            cond_expr = _validate_single_expr(
                p_args[0], source_name=source_name, lineno=lineno, directive=kind
            )
            return f"axiom[{reason_lit}]({cond_expr})", None

        if s.startswith("("):
            paren_inner, after_paren = _consume_balanced_group(
                s, "(", ")", source_name=source_name, lineno=lineno, directive=kind
            )
            r_args = _split_top_level_commas(paren_inner)
            if len(r_args) != 1:
                raise _err(
                    source_name,
                    lineno,
                    "'@axiom' expects '(\"reason\") <cond>' or '[\"reason\"](<cond>)'",
                )
            reason_lit = _validate_string_literal(
                r_args[0], source_name=source_name, lineno=lineno, directive=kind
            )
            cond_raw = after_paren.strip()
            if not cond_raw:
                raise _err(
                    source_name,
                    lineno,
                    "missing boolean condition after '@axiom(\"...\")'",
                )
            cond_inner = _unwrap_outer_parens(
                cond_raw, source_name=source_name, lineno=lineno, directive=kind
            )
            cond_expr = _validate_single_expr(
                cond_inner, source_name=source_name, lineno=lineno, directive=kind
            )
            return f"axiom[{reason_lit}]({cond_expr})", None

        raise _err(
            source_name,
            lineno,
            "'@axiom' requires '[\"reason\"](<cond>)' or '(\"reason\") <cond>' syntax",
        )

    raise _err(source_name, lineno, f"unrecognized comment contract directive '@{kind}'")


def find_unparsed_comment_directives(source_text: str) -> list[tuple[int, str]]:
    """Return `(1_indexed_line, stripped_line)` for mover `# @...` directives outside docstrings."""
    found: list[tuple[int, str]] = []
    in_doc: str | None = None
    for idx, line in enumerate(source_text.splitlines(), start=1):
        started_in_doc, in_doc, _ = _advance_docstring_state(line, in_doc)
        if started_in_doc:
            continue
        m = _COMMENT_AT_RE.match(line)
        if m is not None and m.group(2) in _MOVER_DIRECTIVES:
            found.append((idx, line.strip()))
    return found


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _indent_width(line: str) -> int:
    return len(_leading_ws(line).expandtabs(4))


def _child_indent(parent_ws: str) -> str:
    if parent_ws and "\t" in parent_ws and " " not in parent_ws:
        return parent_ws + "\t"
    return parent_ws + "    "


def _strip_inline_comment(line: str) -> str:
    """Strip a trailing `# ...` comment outside string literals on a non-docstring line."""
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "#":
            return line[:i]
        if line.startswith('"""', i) or line.startswith("'''", i):
            delim = line[i : i + 3]
            i += 3
            while i < n:
                if line[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if line.startswith(delim, i):
                    i += 3
                    break
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if line[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if line[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return line


def _scan_line_delims_and_top_colon(line: str, depth: int) -> tuple[int, int | None, bool]:
    """Scan a non-docstring line for `()[]{}` depth, first top-level `:`, and trailing `\\`."""
    first_colon: int | None = None
    last_non_ws = ""
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "#":
            break
        if line.startswith('"""', i) or line.startswith("'''", i):
            delim = line[i : i + 3]
            last_non_ws = '"'
            i += 3
            while i < n:
                if line[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if line.startswith(delim, i):
                    i += 3
                    break
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            last_non_ws = quote
            i += 1
            while i < n:
                if line[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if line[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif (
            ch == ":"
            and depth == 0
            and first_colon is None
            and not (i + 1 < n and line[i + 1] == ":")
            and not (i > 0 and line[i - 1] == ":")
        ):
            first_colon = i
        if not ch.isspace():
            last_non_ws = ch
        i += 1
    return depth, first_colon, (last_non_ws == "\\")


def _contains_unquoted_keyword(line: str, keyword: str) -> bool:
    """Return True if `keyword` appears as an unquoted standalone identifier token on `line`."""
    code = _strip_inline_comment(line)
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if code.startswith('"""', i) or code.startswith("'''", i):
            delim = code[i : i + 3]
            i += 3
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if code.startswith(delim, i):
                    i += 3
                    break
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if code[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (code[i].isalnum() or code[i] == "_"):
                i += 1
            if code[start:i] == keyword:
                return True
            continue
        i += 1
    return False


def _bind_ensures_result(expr: str) -> str:
    """Replace standalone `result` (not preceded by `.`, outside strings) with `__mover_result`."""
    out: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c2 = expr[i]
                out.append(c2)
                if c2 == "\\" and i + 1 < n:
                    out.append(expr[i + 1])
                    i += 2
                    continue
                if c2 == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (expr[i].isalnum() or expr[i] == "_"):
                i += 1
            ident = expr[start:i]
            if ident == "result":
                p = start - 1
                while p >= 0 and expr[p].isspace():
                    p -= 1
                if p >= 0 and expr[p] == ".":
                    out.append(ident)
                else:
                    out.append("__mover_result")
            else:
                out.append(ident)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _consume_return_expr(
    raw_lines: list[str],
    start_idx: int,
    expr_col: int,
    source_name: str,
) -> tuple[str, list[tuple[str, int]], int]:
    """Consume a single- or multi-line `return <expr>` starting at `(start_idx, expr_col)`.

    Fails closed with `ValueError` on bare `return` (including `return  # comment`),
    unclosed delimiters/strings, or semicolon-chained statements.
    """
    start_lineno = start_idx + 1
    first_tail = raw_lines[start_idx][expr_col:]
    if not _strip_inline_comment(first_tail).strip():
        raise _err(
            source_name,
            start_lineno,
            "bare 'return' is not supported in function with '@ensures' contract",
        )

    closers = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_triple: str | None = None
    extra_lines: list[tuple[str, int]] = []
    first_line_rhs = ""

    cur_idx = start_idx
    seg = first_tail
    while True:
        cur_lineno = cur_idx + 1
        comment_at: int | None = None
        j = 0
        m = len(seg)
        while j < m:
            if in_triple is not None:
                if seg[j] == "\\" and j + 1 < m:
                    j += 2
                    continue
                if seg.startswith(in_triple, j):
                    in_triple = None
                    j += 3
                    continue
                j += 1
                continue

            ch = seg[j]
            if ch == "#":
                comment_at = j
                break
            if seg.startswith('"""', j) or seg.startswith("'''", j):
                in_triple = seg[j : j + 3]
                j += 3
                continue
            if ch in ('"', "'"):
                quote = ch
                j += 1
                closed = False
                while j < m:
                    if seg[j] == "\\" and j + 1 < m:
                        j += 2
                        continue
                    if seg[j] == quote:
                        j += 1
                        closed = True
                        break
                    j += 1
                if not closed:
                    raise _err(
                        source_name,
                        cur_lineno,
                        "unterminated string literal in 'return' expression",
                    )
                continue
            if ch in "([{":
                stack.append(ch)
                j += 1
                continue
            if ch in closers:
                if not stack or stack[-1] != closers[ch]:
                    raise _err(
                        source_name,
                        cur_lineno,
                        f"unbalanced '{ch}' in 'return' expression",
                    )
                stack.pop()
                j += 1
                continue
            if ch == ";" and not stack:
                raise _err(
                    source_name,
                    cur_lineno,
                    "semicolon after 'return' is not supported in function with '@ensures'",
                )
            j += 1

        code_part = seg[:comment_at] if comment_at is not None else seg
        ends_with_bs = in_triple is None and code_part.rstrip().endswith("\\")

        if cur_idx == start_idx:
            if in_triple is None and not stack and not ends_with_bs:
                return code_part.strip(), [], start_idx
            first_line_rhs = first_tail.lstrip()
        elif in_triple is None and not stack and not ends_with_bs:
            return first_line_rhs, extra_lines, cur_idx

        cur_idx += 1
        if cur_idx >= len(raw_lines):
            raise _err(
                source_name,
                start_lineno,
                "unclosed multiline 'return' expression in function with '@ensures' contract",
            )
        seg = raw_lines[cur_idx]
        if in_triple is None:
            _reject_embedded_contract_directive(
                seg,
                cur_idx + 1,
                source_name,
                "inside a 'return' expression",
            )
        extra_lines.append((seg, cur_idx + 1))


def _ensures_uses_result(expr: str) -> bool:
    return _bind_ensures_result(expr) != expr


def _sig_has_top_level_return_arrow(sig_text: str) -> bool:
    """Return True if `sig_text` (up to signature closing `:`) has a top-level `->` return type."""
    depth = 0
    i = 0
    n = len(sig_text)
    while i < n:
        ch = sig_text[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if sig_text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if sig_text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "#":
            while i < n and sig_text[i] != "\n":
                i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and sig_text.startswith("->", i):
            return True
        i += 1
    return False


@dataclass
class _FnScope:
    indent: int
    ensures: list[tuple[str, int]]
    body_indent: str = "    "
    has_return_type: bool = False
    return_count: int = 0
    ended_with_top_return: bool = False

    @property
    def uses_result(self) -> bool:
        return any(_ensures_uses_result(c) for c, _ in self.ensures)


def _compute_import_insertion_index(raw_lines: list[str], line_in_doc: list[bool]) -> int:
    """Compute line index for `_MOVER_IMPORT_LINE`.

    Skips leading blank lines and non-directive `#` comments ONLY when an optional
    leading module docstring (`\"\"\"...\"\"\"` or `'''...'''`) immediately follows them.
    Otherwise returns `0` so `_MOVER_IMPORT_LINE` stays on line 1.
    """
    n = len(raw_lines)
    k = 0
    while k < n:
        s = raw_lines[k].strip()
        if not s:
            k += 1
            continue
        if s.startswith("#"):
            m_at = _COMMENT_AT_RE.match(raw_lines[k])
            if m_at is not None:
                kind = m_at.group(2)
                if not kind.startswith("__") and kind not in _KNOWN_MOJO_DECORATORS:
                    break
            elif _ANON_AT_RE.match(raw_lines[k]) is not None:
                break
            k += 1
            continue
        break

    if k < n and raw_lines[k].lstrip().startswith(('"""', "'''")):
        if k + 1 >= n or not line_in_doc[k + 1]:
            return k + 1
        for j in range(k + 1, n):
            if j + 1 == n or not line_in_doc[j + 1]:
                return j + 1
    return 0


def desugar_mojo_source(
    source_text: str,
    source_name: str = "<mojo>",
) -> DesugarResult:
    """Desugar `# @...` contract comments into pure-Mojo `mover.*` calls (fail-closed)."""
    raw_lines = source_text.splitlines()
    out_lines: list[str] = []
    line_map: dict[int, int] = {}
    directive_count = 0

    def emit(code: str, orig_line: int) -> None:
        out_lines.append(code)
        line_map[len(out_lines)] = orig_line

    def insert_emitted_lines_at(pos: int, entries: list[tuple[str, int]]) -> None:
        if not entries:
            return
        shift = len(entries)
        old_len = len(out_lines)
        for idx_ln in range(old_len, pos, -1):
            line_map[idx_ln + shift] = line_map[idx_ln]
        for off, (code_s, orig_l) in enumerate(entries):
            out_lines.insert(pos + off, code_s)
            line_map[pos + 1 + off] = orig_l

    # Precompute multiline docstring membership and post-close tail for every line.
    line_in_doc: list[bool] = []
    line_post_doc_tail: list[str | None] = []
    doc_state: str | None = None
    for rl in raw_lines:
        started_in_doc, doc_state, post_tail = _advance_docstring_state(rl, doc_state)
        line_in_doc.append(started_in_doc)
        line_post_doc_tail.append(post_tail)

    insert_import_at = _compute_import_insertion_index(raw_lines, line_in_doc)

    # Pending signature-level directives attached to the next `def`/`fn`:
    pending_pre: list[tuple[str, int]] = []
    pending_ensures: list[tuple[str, int]] = []

    # Lexical function scope stack tracking `# @ensures` enforcement per function:
    fn_scopes: list[_FnScope] = []

    def pop_fn_scopes_to(cur_indent: int) -> None:
        while fn_scopes and cur_indent <= fn_scopes[-1].indent:
            finished = fn_scopes.pop()
            if not finished.ensures:
                continue
            if finished.has_return_type or finished.uses_result:
                if finished.return_count == 0:
                    ens_line = finished.ensures[0][1]
                    raise _err(
                        source_name,
                        ens_line,
                        "'@ensures' contract attached to function without a "
                        "value-returning 'return'",
                    )
            elif not finished.ended_with_top_return:
                ins_pos = len(out_lines)
                while ins_pos > 0:
                    prev_out = out_lines[ins_pos - 1]
                    prev_s = prev_out.strip()
                    if not prev_s or (
                        prev_s.startswith("#") and _indent_width(prev_out) <= finished.indent
                    ):
                        ins_pos -= 1
                        continue
                    break
                fallthrough_entries = [
                    (f"{finished.body_indent}{ens_call}", ens_ln)
                    for ens_call, ens_ln in finished.ensures
                ]
                insert_emitted_lines_at(ins_pos, fallthrough_entries)

    def emit_instrumented_return(
        r_indent: str,
        first_rhs: str,
        extra_lines: list[tuple[str, int]],
        ret_lineno: int,
        scope: _FnScope,
    ) -> None:
        last_expr_code = _strip_inline_comment(extra_lines[-1][0]) if extra_lines else first_rhs
        ret_suffix = "^" if last_expr_code.rstrip().endswith("^") else ""
        emit(f"{r_indent}var __mover_result = {first_rhs}", ret_lineno)
        for extra_raw, extra_ln in extra_lines:
            emit(extra_raw, extra_ln)
        for ens_call, ens_line in scope.ensures:
            bound = _bind_ensures_result(ens_call)
            emit(f"{r_indent}{bound}", ens_line)
        emit(f"{r_indent}return __mover_result{ret_suffix}", ret_lineno)
        scope.return_count += 1
        scope.ended_with_top_return = _indent_width(r_indent) == _indent_width(scope.body_indent)

    def process_ensures_body_line(
        cur_line: str,
        line_idx: int | None,
        orig_ln: int,
        scope: _FnScope,
    ) -> int | None:
        """Rewrite or validate `cur_line` inside a function with `scope.ensures`.

        When `line_idx` is not None (`cur_line == raw_lines[line_idx]`), returns the
        next line index `i` to continue from if handled, or `None` if `cur_line` is
        not a `return` statement. When `line_idx` is None (synthetic single-line
        `def ...: <stmt>`), always emits `cur_line` (rewritten or verbatim).
        """
        code = _strip_inline_comment(cur_line)

        m_ret = _STANDALONE_RETURN_RE.match(code)
        if m_ret is not None:
            r_indent = m_ret.group(1)
            ret_kw_end = len(r_indent) + len("return")
            src_lines = raw_lines if line_idx is not None else [cur_line]
            s_idx = line_idx if line_idx is not None else 0
            tail_code = _strip_inline_comment(src_lines[s_idx][ret_kw_end:]).strip()
            if not tail_code and not scope.uses_result and not scope.has_return_type:
                for ens_call, ens_line in scope.ensures:
                    emit(f"{r_indent}{ens_call}", ens_line)
                emit(cur_line, orig_ln)
                scope.return_count += 1
                scope.ended_with_top_return = _indent_width(r_indent) == _indent_width(
                    scope.body_indent
                )
                return (line_idx + 1) if line_idx is not None else 1
            first_rhs, extra_lines, end_idx = _consume_return_expr(
                src_lines, s_idx, ret_kw_end, source_name
            )
            emit_instrumented_return(r_indent, first_rhs, extra_lines, orig_ln, scope)
            return (end_idx + 1) if line_idx is not None else 1

        if _INLINE_BRANCH_RE.match(code) is not None:
            _, colon_idx, _ = _scan_line_delims_and_top_colon(cur_line, 0)
            if colon_idx is not None:
                after_colon_raw = cur_line[colon_idx + 1 :]
                after_colon_code = _strip_inline_comment(after_colon_raw)
                m_inl_ret = _STANDALONE_RETURN_RE.match(after_colon_code)
                if m_inl_ret is not None:
                    stmt_ws = _leading_ws(cur_line)
                    inner_indent = _child_indent(stmt_ws)
                    ret_kw_col = colon_idx + 1 + len(m_inl_ret.group(1)) + len("return")
                    src_lines = raw_lines if line_idx is not None else [cur_line]
                    s_idx = line_idx if line_idx is not None else 0
                    tail_code = _strip_inline_comment(src_lines[s_idx][ret_kw_col:]).strip()
                    if not tail_code and not scope.uses_result and not scope.has_return_type:
                        emit(cur_line[: colon_idx + 1], orig_ln)
                        for ens_call, ens_line in scope.ensures:
                            emit(f"{inner_indent}{ens_call}", ens_line)
                        emit(f"{inner_indent}return", orig_ln)
                        scope.return_count += 1
                        scope.ended_with_top_return = False
                        return (line_idx + 1) if line_idx is not None else 1
                    emit(cur_line[: colon_idx + 1], orig_ln)
                    first_rhs, extra_lines, end_idx = _consume_return_expr(
                        src_lines, s_idx, ret_kw_col, source_name
                    )
                    emit_instrumented_return(inner_indent, first_rhs, extra_lines, orig_ln, scope)
                    return (end_idx + 1) if line_idx is not None else 1

        if _contains_unquoted_keyword(cur_line, "return"):
            raise _err(
                source_name,
                orig_ln,
                "inline/compound 'return' statement is not supported in function with '@ensures'",
            )

        if code.strip() and _indent_width(cur_line) == _indent_width(scope.body_indent):
            scope.ended_with_top_return = False

        if line_idx is None:
            emit(cur_line, orig_ln)
            return 1
        return None

    stmt_delim_depth = 0
    prev_backslash = False
    after_decorator = False

    i = 0
    n = len(raw_lines)
    while i < n:
        if i == insert_import_at:
            emit(_MOVER_IMPORT_LINE, max(1, i))

        line = raw_lines[i]
        orig_lineno = i + 1
        stripped = line.strip()

        if line_in_doc[i]:
            post_tail = line_post_doc_tail[i]
            if post_tail is not None:
                if (
                    fn_scopes
                    and fn_scopes[-1].ensures
                    and _contains_unquoted_keyword(post_tail, "return")
                ):
                    raise _err(
                        source_name,
                        orig_lineno,
                        "inline 'return' after docstring is not supported with '@ensures'",
                    )
                stmt_delim_depth, _, prev_backslash = _scan_line_delims_and_top_colon(
                    post_tail, stmt_delim_depth
                )
            emit(line, orig_lineno)
            i += 1
            continue

        if stmt_delim_depth > 0 or prev_backslash:
            _reject_embedded_contract_directive(
                line,
                orig_lineno,
                source_name,
                "inside a multiline expression",
            )
            if fn_scopes and fn_scopes[-1].ensures and _contains_unquoted_keyword(line, "return"):
                raise _err(
                    source_name,
                    orig_lineno,
                    "inline/compound 'return' statement is not supported in function "
                    "with '@ensures'",
                )
            stmt_delim_depth, _, prev_backslash = _scan_line_delims_and_top_colon(
                line, stmt_delim_depth
            )
            emit(line, orig_lineno)
            i += 1
            continue

        # Check if we left any active function bodies (dedented non-blank, non-comment line).
        if fn_scopes and stripped and not stripped.startswith("#"):
            pop_fn_scopes_to(_indent_width(line))

        # 1) Directive comment?
        m_dir = _COMMENT_AT_RE.match(line)
        if m_dir is not None:
            indent, kind, rest = m_dir.group(1), m_dir.group(2), m_dir.group(3)
            if kind.startswith("__") or kind in _KNOWN_MOJO_DECORATORS:
                emit(line, orig_lineno)
                i += 1
                continue
            if kind not in _MOVER_DIRECTIVES:
                raise _err(
                    source_name,
                    orig_lineno,
                    f"unrecognized comment contract directive '@{kind}'",
                )

            cur_indent_w = _indent_width(line)
            if fn_scopes:
                pop_fn_scopes_to(cur_indent_w)

            rewritten, _ensures_expr = _rewrite_directive_strict(
                kind,
                rest,
                source_name=source_name,
                lineno=orig_lineno,
            )

            # Determine whether this directive precedes comments / `@decorator(...)` / `def` or `fn`
            # at the same indentation width.
            lookahead = i + 1
            while lookahead < n and not line_in_doc[lookahead]:
                la_line = raw_lines[lookahead]
                la_s = la_line.strip()
                if not la_s or la_s.startswith("#"):
                    lookahead += 1
                    continue
                if _DECORATOR_RE.match(la_line):
                    dec_depth, _, dec_bs = _scan_line_delims_and_top_colon(la_line, 0)
                    lookahead += 1
                    while lookahead < n and (dec_depth > 0 or dec_bs):
                        if line_in_doc[lookahead]:
                            la_tail = line_post_doc_tail[lookahead]
                            if la_tail is not None:
                                dec_depth, _, dec_bs = _scan_line_delims_and_top_colon(
                                    la_tail, dec_depth
                                )
                        else:
                            dec_depth, _, dec_bs = _scan_line_delims_and_top_colon(
                                raw_lines[lookahead], dec_depth
                            )
                        lookahead += 1
                    continue
                break
            precedes_same_indent_def = (
                lookahead < n
                and not line_in_doc[lookahead]
                and _DEF_RE.match(raw_lines[lookahead]) is not None
                and _indent_width(raw_lines[lookahead]) == cur_indent_w
            )
            is_sig_level = precedes_same_indent_def and kind in _SIG_LEVEL_DIRECTIVES

            if (
                not is_sig_level
                and kind not in _SIG_LEVEL_DIRECTIVES
                and (
                    after_decorator
                    or (not fn_scopes and cur_indent_w == 0 and precedes_same_indent_def)
                )
            ):
                raise _err(
                    source_name,
                    orig_lineno,
                    f"'@{kind}' cannot attach to a function signature; "
                    "use '@requires' or '@ensures'",
                )

            if is_sig_level:
                if kind in _ENSURES_DIRECTIVES:
                    pending_ensures.append((rewritten, orig_lineno))
                else:
                    pending_pre.append((rewritten, orig_lineno))
                directive_count += 1
                i += 1
                continue

            if (
                kind in _ENSURES_DIRECTIVES
                and not fn_scopes
                and any(
                    not line_in_doc[idx_rl] and _DEF_RE.match(rl) is not None
                    for idx_rl, rl in enumerate(raw_lines)
                )
            ):
                raise _err(
                    source_name,
                    orig_lineno,
                    "'@ensures' directive must precede a 'def' or 'fn' signature"
                    if kind == "ensures"
                    else f"'@{kind}' directive must precede a 'def'/'fn' signature "
                    "or appear inside a function body",
                )

            emit(f"{indent}{rewritten}", orig_lineno)
            directive_count += 1
            i += 1
            continue

        if _ANON_AT_RE.match(line) is not None:
            raise _err(source_name, orig_lineno, "malformed '# @...' comment contract directive")

        # 2) Function definition (`def` / `fn`)?
        if _DEF_RE.match(line):
            after_decorator = False
            fn_ws = _leading_ws(line)
            fn_indent = _indent_width(line)
            has_contracts = bool(pending_pre or pending_ensures)
            hdr_depth = 0
            hdr_bs = False
            inline_body: tuple[str, int] | None = None
            closed_sig = False
            def_lineno = orig_lineno
            sig_chunks: list[str] = []

            while i < n:
                cur_hdr = raw_lines[i]
                cur_ln = i + 1
                if line_in_doc[i]:
                    hdr_post_tail = line_post_doc_tail[i]
                    if hdr_post_tail is not None:
                        hdr_depth, colon_idx, hdr_bs = _scan_line_delims_and_top_colon(
                            hdr_post_tail, hdr_depth
                        )
                        if colon_idx is not None:
                            closed_sig = True
                            tail_offset = len(cur_hdr) - len(hdr_post_tail) + colon_idx
                            sig_chunks.append(hdr_post_tail[:colon_idx])
                            after_colon_raw = cur_hdr[tail_offset + 1 :]
                            after_colon_code = _strip_inline_comment(after_colon_raw).strip()
                            if after_colon_code and has_contracts:
                                emit(cur_hdr[: tail_offset + 1], cur_ln)
                                inline_body = (after_colon_raw.lstrip(), cur_ln)
                            else:
                                emit(cur_hdr, cur_ln)
                                if after_colon_code:
                                    inline_body = ("", cur_ln)
                            i += 1
                            break
                        sig_chunks.append(hdr_post_tail)
                    emit(cur_hdr, cur_ln)
                    i += 1
                    continue
                _reject_embedded_contract_directive(
                    cur_hdr,
                    cur_ln,
                    source_name,
                    "inside a function signature",
                )
                hdr_depth, colon_idx, hdr_bs = _scan_line_delims_and_top_colon(cur_hdr, hdr_depth)
                if colon_idx is not None:
                    closed_sig = True
                    sig_chunks.append(cur_hdr[:colon_idx])
                    after_colon_raw = cur_hdr[colon_idx + 1 :]
                    after_colon_code = _strip_inline_comment(after_colon_raw).strip()
                    if after_colon_code and has_contracts:
                        emit(cur_hdr[: colon_idx + 1], cur_ln)
                        inline_body = (after_colon_raw.lstrip(), cur_ln)
                    else:
                        emit(cur_hdr, cur_ln)
                        if after_colon_code:
                            inline_body = ("", cur_ln)
                    i += 1
                    break
                sig_chunks.append(cur_hdr)
                emit(cur_hdr, cur_ln)
                i += 1

            if not closed_sig:
                if has_contracts:
                    raise _err(
                        source_name,
                        def_lineno,
                        "unclosed function signature after comment contract",
                    )
                stmt_delim_depth = 0
                prev_backslash = False
                continue

            stmt_delim_depth = hdr_depth if inline_body is not None else 0
            prev_backslash = hdr_bs if inline_body is not None else False
            has_ret_arrow = _sig_has_top_level_return_arrow("\n".join(sig_chunks))

            if has_contracts:
                body_indent = _child_indent(fn_ws)
                if inline_body is None:
                    for k in range(i, n):
                        if line_in_doc[k]:
                            continue
                        s_k = raw_lines[k].strip()
                        if not s_k or s_k.startswith("#"):
                            continue
                        if _indent_width(raw_lines[k]) > fn_indent:
                            body_indent = _leading_ws(raw_lines[k])
                        break

                for call_str, dir_line in pending_pre:
                    emit(f"{body_indent}{call_str}", dir_line)
                pending_pre = []

                scope = _FnScope(
                    indent=fn_indent,
                    ensures=pending_ensures,
                    body_indent=body_indent,
                    has_return_type=has_ret_arrow,
                )
                pending_ensures = []
                if inline_body is not None:
                    synth_line = f"{body_indent}{inline_body[0]}"
                    if scope.ensures:
                        process_ensures_body_line(synth_line, None, inline_body[1], scope)
                        stmt_delim_depth = 0
                        prev_backslash = False
                    else:
                        emit(synth_line, inline_body[1])
                    if scope.ensures and scope.return_count == 0:
                        if scope.has_return_type or scope.uses_result:
                            raise _err(
                                source_name,
                                scope.ensures[0][1],
                                "'@ensures' contract attached to function without a "
                                "value-returning 'return'",
                            )
                        for ens_call, ens_ln in scope.ensures:
                            emit(f"{body_indent}{ens_call}", ens_ln)
                else:
                    fn_scopes.append(scope)
            elif inline_body is None:
                fn_scopes.append(
                    _FnScope(
                        indent=fn_indent,
                        ensures=[],
                        body_indent=_child_indent(fn_ws),
                        has_return_type=has_ret_arrow,
                    )
                )
            continue

        if _DECORATOR_RE.match(line):
            after_decorator = True
        elif stripped and not stripped.startswith("#"):
            after_decorator = False

        # 3) Inside a function with signature-level `# @ensures`?
        if fn_scopes and fn_scopes[-1].ensures:
            next_i = process_ensures_body_line(line, i, orig_lineno, fn_scopes[-1])
            if next_i is not None:
                stmt_delim_depth = 0
                prev_backslash = False
                i = next_i
                continue

        stmt_delim_depth, _, prev_backslash = _scan_line_delims_and_top_colon(
            line, stmt_delim_depth
        )
        emit(line, orig_lineno)
        i += 1

    if (stmt_delim_depth > 0 or prev_backslash) and any(s.ensures for s in fn_scopes):
        raise _err(
            source_name,
            max(1, n),
            "unclosed multiline expression in function with '@ensures' contract",
        )
    pop_fn_scopes_to(-1)
    if pending_ensures:
        raise _err(
            source_name,
            pending_ensures[0][1],
            "'@ensures' directive must precede a 'def' or 'fn' signature",
        )

    if n == 0 or insert_import_at >= n:
        emit(_MOVER_IMPORT_LINE, max(1, n))

    return DesugarResult(
        source="\n".join(out_lines) + "\n",
        line_map=line_map,
        directive_count=directive_count,
    )
