"""Source-level diagnostic helpers: Mojo parameter/loop names, snippets & repair hints."""

from __future__ import annotations

import re
from pathlib import Path

from mover.vir import SourceLoc

_DEF_START_RE = re.compile(r"^\s*(?:def|fn)\s+[A-Za-z_][A-Za-z0-9_]*")
_FOR_VAR_RE = re.compile(
    r"^\s*(?:@parameter\s+)?for\s+(?:(?:ref(?:\s*\[[^\]]*\])?|var|mut)\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s+in\b"
)
_WHILE_HEAD_RE = re.compile(r"^\s*while\b(.*)$")
_IDENT_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CALL_OR_INDEX_SUFFIX_RE = re.compile(r"\s*(?:\(|\[)")
_MOJO_KEYWORDS = frozenset({"not", "True", "False", "and", "or", "in", "is"})

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
UINT32_MAX = (1 << 32) - 1

BOUNDARY_CONSTANT_TAGS: dict[int, str] = {
    INT64_MAX: "INT64_MAX",
    INT64_MIN: "INT64_MIN",
    INT32_MAX: "INT32_MAX",
    INT32_MIN: "INT32_MIN",
    UINT32_MAX: "UINT32_MAX",
}


def _strip_mojo_line_comment(line: str) -> str:
    """Strip a trailing `# ...` comment outside single or double quotes."""
    quote: str | None = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        elif ch == "#":
            return line[:i]
        i += 1
    return line


def _is_ident(tok: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok)) and tok not in _MOJO_KEYWORDS


def extract_mojo_param_names(loc: SourceLoc | None) -> list[str]:
    """Best-effort extraction of Mojo function parameter names from source at `loc`."""
    if loc is None or loc.line <= 0:
        return []
    path = Path(loc.file)
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    idx = loc.line - 1
    if idx < 0 or idx >= len(lines):
        return []

    # Collect multi-line signature starting at `loc.line` up through the matching `)`.
    sig_lines: list[str] = []
    if not _DEF_START_RE.match(lines[idx]):
        return []

    paren_depth = 0
    seen_open = False
    for cur in range(idx, min(len(lines), idx + 25)):
        text = _strip_mojo_line_comment(lines[cur])
        sig_lines.append(text)
        for ch in text:
            if ch == "(":
                paren_depth += 1
                seen_open = True
            elif ch == ")":
                paren_depth -= 1
        if seen_open and paren_depth <= 0:
            break

    sig = " ".join(sig_lines)
    # Skip optional `[comptime params]` before `(`
    open_paren = -1
    bracket_depth = 0
    for pos, ch in enumerate(sig):
        if ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "(" and bracket_depth == 0:
            open_paren = pos
            break
    if open_paren < 0:
        return []

    # Find matching `)`
    depth = 0
    close_paren = -1
    for pos in range(open_paren, len(sig)):
        if sig[pos] == "(":
            depth += 1
        elif sig[pos] == ")":
            depth -= 1
            if depth == 0:
                close_paren = pos
                break
    if close_paren < 0:
        return []

    param_blob = sig[open_paren + 1 : close_paren]
    # Split top-level commas (respecting brackets like `Span[Float32, MutAnyOrigin]`)
    raw_params: list[str] = []
    bdepth = 0
    pdepth = 0
    start = 0
    for pos, ch in enumerate(param_blob):
        if ch == "[":
            bdepth += 1
        elif ch == "]":
            bdepth = max(0, bdepth - 1)
        elif ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth = max(0, pdepth - 1)
        elif ch == "," and bdepth == 0 and pdepth == 0:
            raw_params.append(param_blob[start:pos].strip())
            start = pos + 1
    tail = param_blob[start:].strip()
    if tail:
        raw_params.append(tail)

    names: list[str] = []
    for rp in raw_params:
        if rp in ("*", "/"):
            continue
        # Strip qualifiers like `mut`, `var`, `owned`, `read`, `out`, `ref [...]`
        cleaned = re.sub(
            r"^(?:mut|var|owned|read|out|deinit|borrowed|inout|ref(?:\s*\[[^\]]*\])?)\s+",
            "",
            rp,
        ).strip()
        if cleaned == "self":
            names.append("self")
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::|=|$)", cleaned)
        if m:
            names.append(m.group(1))
    return names


def _scan_mojo_code_line(line: str, in_triple: str | None = None) -> tuple[str, str | None]:
    """Blank string literal contents (including multi-line `\"\"\"`/`'''`) and `#` comments."""
    out: list[str] = []
    quote: str | None = None
    i = 0
    n = len(line)
    while i < n:
        if in_triple is not None:
            if line[i] == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
                continue
            if line[i : i + 3] == in_triple:
                in_triple = None
                out.append("   ")
                i += 3
                continue
            out.append(" ")
            i += 1
            continue

        if quote is not None:
            if line[i] == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
                continue
            if line[i] == quote:
                quote = None
            out.append(" ")
            i += 1
            continue

        if (
            line[i] in ("r", "R", "b", "B")
            and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_"))
            and i + 1 < n
            and line[i + 1] in ('"', "'")
        ):
            out.append(" ")
            i += 1
            continue

        if line[i : i + 3] in ('"""', "'''"):
            in_triple = line[i : i + 3]
            out.append("   ")
            i += 3
            continue

        ch = line[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            continue

        if ch == "#":
            break

        out.append(ch)
        i += 1

    return "".join(out), in_triple


def _blank_comptime_call_brackets(expr: str) -> str:
    r"""Blank `[...]` contents when `]` is immediately followed by `\s*\(` (`fn[T](i)`)."""
    chars = list(expr)
    n = len(chars)
    i = 0
    while i < n:
        if chars[i] == "[":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if chars[j] == "[":
                    depth += 1
                elif chars[j] == "]":
                    depth -= 1
                j += 1
            if depth == 0 and re.match(r"\s*\(", expr[j:]) is not None:
                for k in range(i + 1, j - 1):
                    chars[k] = " "
                i = j
                continue
        i += 1
    return "".join(chars)


def extract_mojo_fn_body_idents(loc: SourceLoc | None) -> frozenset[str]:
    """Return all identifier tokens referenced inside the body of the Mojo function at `loc`."""
    if loc is None or loc.line <= 0:
        return frozenset()
    path = Path(loc.file)
    if not path.is_file():
        return frozenset()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()

    idx = loc.line - 1
    if idx < 0 or idx >= len(lines) or not _DEF_START_RE.match(lines[idx]):
        return frozenset()

    def_indent = len(lines[idx]) - len(lines[idx].lstrip())
    paren_depth = 0
    bracket_depth = 0
    seen_open = False
    body_start = idx + 1
    header_tail_text = ""
    in_triple: str | None = None

    for cur in range(idx, min(len(lines), idx + 30)):
        code, in_triple = _scan_mojo_code_line(lines[cur], in_triple)
        header_ended = False
        for pos, ch in enumerate(code):
            if ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif ch == "(" and bracket_depth == 0:
                paren_depth += 1
                seen_open = True
            elif ch == ")" and bracket_depth == 0:
                paren_depth -= 1
            elif seen_open and paren_depth <= 0 and bracket_depth == 0 and ch == ":":
                header_tail_text = code[pos + 1 :].strip()
                body_start = cur + 1
                header_ended = True
                break
        if header_ended:
            break

    idents: set[str] = set()
    if header_tail_text:
        idents.update(_IDENT_TOKEN_RE.findall(header_tail_text))

    for cur in range(body_start, len(lines)):
        raw_line = lines[cur]
        if in_triple is None:
            lstripped = raw_line.lstrip()
            if not lstripped or lstripped.startswith("#"):
                continue
            cur_indent = len(raw_line) - len(lstripped)
            if cur_indent <= def_indent:
                break
        clean_code, in_triple = _scan_mojo_code_line(raw_line, in_triple)
        idents.update(_IDENT_TOKEN_RE.findall(clean_code))

    return frozenset(idents)


def extract_mojo_loop_var_name(
    loc: SourceLoc | None,
    *,
    exclude_names: set[str] | frozenset[str] = frozenset(),
) -> str | None:
    """Extract the Mojo loop induction variable name from a `for` or `while` line at `loc`."""
    if loc is None or loc.line <= 0:
        return None
    path = Path(loc.file)
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    idx = loc.line - 1
    if idx < 0 or idx >= len(lines):
        return None
    line, in_triple = _scan_mojo_code_line(lines[idx], None)
    m_for = _FOR_VAR_RE.match(line)
    if m_for:
        name = m_for.group(1)
        return name if name != "_" else None
    m_while = _WHILE_HEAD_RE.match(line)
    if m_while:
        chunks = [m_while.group(1)]
        cur = idx + 1
        while cur < min(len(lines), idx + 6):
            joined = " ".join(chunks)
            pdepth = bdepth = 0
            saw_colon = False
            for ch in joined:
                if ch == "(":
                    pdepth += 1
                elif ch == ")":
                    pdepth = max(0, pdepth - 1)
                elif ch == "[":
                    bdepth += 1
                elif ch == "]":
                    bdepth = max(0, bdepth - 1)
                elif ch == ":" and pdepth == 0 and bdepth == 0 and in_triple is None:
                    saw_colon = True
                    break
            if saw_colon:
                break
            nxt_clean, in_triple = _scan_mojo_code_line(lines[cur], in_triple)
            chunks.append(nxt_clean)
            cur += 1

        full_after_while = " ".join(chunks)
        pdepth = bdepth = 0
        cond_end = len(full_after_while)
        for pos, ch in enumerate(full_after_while):
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth = max(0, pdepth - 1)
            elif ch == "[":
                bdepth += 1
            elif ch == "]":
                bdepth = max(0, bdepth - 1)
            elif ch == ":" and pdepth == 0 and bdepth == 0:
                cond_end = pos
                break

        cond_expr = _blank_comptime_call_brackets(full_after_while[:cond_end])
        cands: list[str] = []
        receiver_cands: list[str] = []
        for m_id in _IDENT_TOKEN_RE.finditer(cond_expr):
            tok = m_id.group(0)
            if tok == "_" or not _is_ident(tok):
                continue
            if cond_expr[: m_id.start()].rstrip().endswith("."):
                continue
            tail = cond_expr[m_id.end() :]
            if _CALL_OR_INDEX_SUFFIX_RE.match(tail) is not None:
                continue
            if re.match(r"\s*\.", tail) is not None:
                if tok not in receiver_cands:
                    receiver_cands.append(tok)
                continue
            if tok not in cands:
                cands.append(tok)
        for cand in cands:
            if cand not in exclude_names:
                return cand
        for cand in receiver_cands:
            if cand not in exclude_names:
                return cand
        if cands:
            return cands[0]
        if receiver_cands:
            return receiver_cands[0]
    return None


def read_source_snippet(loc: SourceLoc | None) -> tuple[str, str] | None:
    """Return `(formatted_code_line, caret_line)` for `loc`, or `None` if unavailable."""
    if loc is None or loc.line <= 0:
        return None
    path = Path(loc.file)
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    idx = loc.line - 1
    if idx < 0 or idx >= len(lines):
        return None
    code_line = lines[idx]
    lineno_str = str(loc.line)
    prefix = f"{lineno_str} | "
    caret = f"{' ' * len(lineno_str)} | {' ' * max(0, loc.column - 1)}^" if loc.column > 0 else ""
    return f"{prefix}{code_line}", caret


def read_source_line(loc: SourceLoc | None) -> str | None:
    """Return compact single-line source text of the statement at `loc`, or `None`."""
    if loc is None or loc.line <= 0:
        return None
    path = Path(loc.file)
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    idx = loc.line - 1
    if idx < 0 or idx >= len(lines):
        return None
    first = lines[idx].strip()
    if not first:
        return None
    parts = [first]
    if not first.startswith("#"):
        depth = first.count("(") - first.count(")")
        cur = idx + 1
        while depth > 0 and cur < min(len(lines), idx + 6):
            nxt = _strip_mojo_line_comment(lines[cur]).strip()
            if nxt:
                parts.append(nxt)
                depth += nxt.count("(") - nxt.count(")")
            cur += 1
    joined = re.sub(r"\s+", " ", " ".join(parts)).replace("( ", "(").replace(" )", ")")
    return joined[:140] + "..." if len(joined) > 143 else joined


def format_counterexample_value(val: int) -> str:
    tag = BOUNDARY_CONSTANT_TAGS.get(val)
    return f"{val} ({tag})" if tag is not None else str(val)


def format_counterexample(counterexample: dict[str, int]) -> str:
    return ", ".join(
        f"{k}={format_counterexample_value(v)}" for k, v in sorted(counterexample.items())
    )


def build_obligation_hint(
    *,
    status: str,
    kind: str,
    detail: str,
    counterexample: dict[str, int],
    unknown_reason: str | None = None,
    callee_name: str | None = None,
    callee_snippet: str | None = None,
) -> str | None:
    """Build an actionable human- and agent-readable repair hint for a failed/unknown obligation."""
    if status == "PROVEN":
        return None
    if status == "UNKNOWN":
        if unknown_reason == "overflow_unguarded":
            return (
                "Nonlinear, unsigned, or division 64-bit arithmetic could not be proven "
                "overflow-free; add explicit bounds in `requires(...)` (e.g. "
                "`0 <= rows <= 65536 and 0 <= stride <= 65536` and `divisor >= 1`)."
            )
        if unknown_reason == "dropped_compound_assumption":
            return (
                "A compound `requires(...)` clause could not be promoted because its "
                "intermediate arithmetic may overflow Int64; add atomic bounds on each "
                "variable before the compound `requires(...)`."
            )
        if unknown_reason == "unsupported_int_op":
            return (
                "Obligation mixes nonlinear math with bitwise/narrow bitvector operations "
                "unsupported by the Int solver; separate bitwise alignment checks from "
                "nonlinear index bounds checks."
            )
        if unknown_reason == "path_limit":
            return (
                "Symbolic execution exceeded `max_paths`; factor branching helper logic "
                "into verified `@no_inline` functions with `requires`/`ensures`."
            )
        if unknown_reason == "loop_unsupported":
            return (
                "Rewrite the loop with a single header comparison guard (`for i in range(...)` "
                "or `while i < n:`) so inductive loop verification can analyze it."
            )
        return (
            "Z3 solver timed out; add tighter `requires(...)` parameter bounds or split "
            "complex nonlinear assertions into intermediate `prove(...)` steps."
        )

    # status == "FAILED": prioritize 64-bit and 32-bit overflow boundary constants.
    for var, val in sorted(counterexample.items()):
        if val >= INT64_MAX - 16:
            return (
                f"Counterexample hits INT64_MAX ({INT64_MAX}) on `{var}`; signed 64-bit "
                f"arithmetic can wrap around—add an explicit upper-bound `requires({var} <= ...)`."
            )
        if val <= INT64_MIN + 16:
            return (
                f"Counterexample hits INT64_MIN ({INT64_MIN}) on `{var}`; signed 64-bit "
                "negation/subtraction/division overflows at INT64_MIN—add a lower-bound "
                f"`requires({var} > INT64_MIN)` or `requires({var} >= 0)`."
            )
    for var, val in sorted(counterexample.items()):
        if val == INT32_MAX:
            return (
                f"Counterexample hits INT32_MAX ({INT32_MAX}) on `{var}`; check for 32-bit "
                f"signed overflow and add an upper-bound `requires({var} <= ...)`."
            )
        if val == INT32_MIN:
            return (
                f"Counterexample hits INT32_MIN ({INT32_MIN}) on `{var}`; check for 32-bit "
                f"signed underflow and add a lower-bound `requires({var} >= ...)`."
            )
        if val == UINT32_MAX:
            return (
                f"Counterexample hits UINT32_MAX ({UINT32_MAX}) on `{var}`; bound the 32-bit "
                f"unsigned/zero-extended value via `requires({var} < ...)`."
            )

    if kind == "call_requires":
        if callee_name and callee_snippet:
            return (
                f"Caller does not establish `{callee_name}` precondition `{callee_snippet}`; "
                "guard the call site or strengthen the caller's `requires(...)`."
            )
        if callee_name:
            return (
                f"Caller does not establish all `requires` preconditions of `{callee_name}`; "
                "guard the call site or strengthen the caller's `requires(...)`."
            )
        return "Guard the call site or strengthen caller `requires(...)` preconditions."

    if "prove_aligned" in detail:
        return (
            "Pointer alignment is not guaranteed on all paths; add `requires_aligned[A](...)` "
            "on the base buffer and ensure byte offsets/loop strides are multiples of `A`."
        )
    if "prove_nonnull" in detail:
        return (
            "Pointer may be null (`addr == 0`); add `requires_nonnull(...)` or guard against "
            "null before use."
        )
    if "prove_disjoint_slices" in detail:
        return (
            "Sub-slices can overlap; ensure lengths are non-negative and `offset_a + len_a "
            "<= offset_b` (or `offset_b + len_b <= offset_a`) without Int64 overflow."
        )
    if "prove_disjoint" in detail:
        return (
            "Pointers may alias the same allocation; add `requires_disjoint(a, b)` on "
            "distinct buffers (or `prove_disjoint_slices` for disjoint ranges of one buffer)."
        )
    if kind == "invariant_entry":
        return (
            "Loop `invariant(...)` fails before the first iteration; strengthen `requires(...)` "
            "or initialize loop state so the invariant holds on entry."
        )
    if kind == "invariant_step":
        return (
            "Loop `invariant(...)` is not preserved across an iteration; check variable "
            "updates before the backedge or strengthen the invariant."
        )
    if "inside loop" in detail:
        return (
            "Loop obligation can fail; check for an off-by-one loop bound, missing "
            "`requires(...)` guard (e.g. `n <= len(buf)` or `n % stride == 0`), or add "
            "`invariant(...)`."
        )
    if kind == "ensures":
        return (
            "Return value can violate `ensures(...)`; check boundary inputs in the "
            "counterexample or strengthen `requires(...)`."
        )
    return (
        "Assertion `prove(...)` can fail for the counterexample inputs; add a runtime guard, "
        "fix the index/arithmetic expression, or strengthen `requires(...)`."
    )
