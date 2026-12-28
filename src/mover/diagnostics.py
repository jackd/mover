"""Source-level diagnostic helpers: Mojo parameter/loop names, snippets & repair hints."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from mover.vir import CandidatePrecondition, CandidatePreconditionCategory, SourceLoc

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


def extract_mojo_param_names(loc: SourceLoc | None, fn_name: str | None = None) -> list[str]:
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
        found_idx: int | None = None
        if fn_name:
            short = fn_name.split("::")[-1].split("[", 1)[0].split("(", 1)[0].strip()
            if short:
                fn_re = re.compile(rf"^\s*(?:fn|def)\s+{re.escape(short)}\b")
                for cur in range(idx, len(lines)):
                    if fn_re.match(lines[cur]):
                        found_idx = cur
                        break
        if found_idx is None:
            return []
        idx = found_idx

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
    if "verified_unreachable" in detail:
        return (
            "`mover.verified_unreachable()` branch is reachable for the counterexample inputs; "
            "strengthen `requires(...)` or tighten the guarding condition."
        )
    return (
        "Assertion `prove(...)` can fail for the counterexample inputs; add a runtime guard, "
        "fix the index/arithmetic expression, or strengthen `requires(...)`."
    )


_ADDR_KEY_RE = re.compile(r"^addr\(([^)]+)\)$")
_LEN_KEY_RE = re.compile(r"^len\(([^)]+)\)$")
_ALIGN_DETAIL_RE = re.compile(r"(?:prove|ensures)_aligned\[(\d+)\]")
_ALIGN_SNIPPET_RE = re.compile(
    r"(?:prove|ensures)_aligned(?:\[\d+\])?\(\s*([A-Za-z_][A-Za-z0-9_]*)"
)
_NONNULL_SNIPPET_RE = re.compile(r"prove_nonnull\(\s*([A-Za-z_][A-Za-z0-9_]*)")
_DISJOINT_SNIPPET_RE = re.compile(r"(?:prove|ensures)_disjoint(?:_slices)?\(\s*([^)]+)\)")
_CALLEE_REQUIRES_RE = re.compile(r"requires(?:_[a-z_]+)?(?:\[[^\]]+\])?\([^)]+\)")
_PROVE_EXPR_RE = re.compile(r"(?:prove|ensures)\(\s*(.+?)\s*\)$")
_DIV_MOD_SNIPPET_RE = re.compile(r"(?://|%|div|mod|>\s*0)")
_SPECIAL_CE_KEYS = frozenset({"tid1", "tid2", "bank"})


def _is_scalar_ce_var(name: str) -> bool:
    if name in _SPECIAL_CE_KEYS:
        return False
    if _ADDR_KEY_RE.match(name) or _LEN_KEY_RE.match(name):
        return False
    return _is_ident(name)


def _first_snippet_ident(snippet: str | None, *, fallback: str = "n") -> str:
    if not snippet:
        return fallback
    skip = frozenset(
        {
            "prove",
            "requires",
            "ensures",
            "invariant",
            "verified_inbounds_load",
            "verified_inbounds_store",
            "verified_load",
            "verified_store",
            "verified_div_pow2",
            "verified_mod_pow2",
            "verified_unreachable",
            "Int",
            "Float32",
            "Float64",
            "len",
            "def",
            "fn",
            "var",
            "if",
            "for",
            "while",
            "return",
        }
    )
    for tok in _IDENT_TOKEN_RE.findall(snippet):
        if tok not in skip and _is_ident(tok):
            return tok
    return fallback


def build_candidate_preconditions(
    *,
    status: str,
    kind: str,
    detail: str,
    counterexample: dict[str, int],
    unknown_reason: str | None = None,
    callee_name: str | None = None,
    callee_snippet: str | None = None,
    source_snippet: str | None = None,
    fp_req_kind: str | None = None,
    fp_var_name: str | None = None,
) -> tuple[CandidatePrecondition, ...]:
    """Synthesize structured, machine-actionable missing preconditions (NEVER axioms)."""
    if status == "PROVEN":
        return ()

    candidates: list[CandidatePrecondition] = []
    seen: set[tuple[str, str]] = set()

    def _add(
        contract_mojo: str,
        contract_comment: str,
        category: CandidatePreconditionCategory,
        confidence: Literal["high", "medium", "low"],
        rationale: str,
    ) -> None:
        cm = contract_mojo.strip()
        cc = contract_comment.strip()
        if not cm or not cc or not rationale.strip():
            return
        # HARD SOUNDNESS RULE: never emit axiom suggestions.
        if "axiom" in cm.lower() or "axiom" in cc.lower():
            return
        key = (cm, category)
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            CandidatePrecondition(
                contract_mojo=cm,
                contract_comment=cc,
                category=category,
                confidence=confidence,
                rationale=rationale.strip(),
            )
        )

    # 1. Floating-point preconditions (from fp_analysis.py)
    if fp_req_kind in ("isfinite", "positive", "nonneg"):
        var = fp_var_name if (fp_var_name and _is_ident(fp_var_name)) else "x"
        conf: Literal["high", "medium", "low"] = (
            "high" if (fp_var_name and _is_ident(fp_var_name)) else "medium"
        )
        callee_ctx = f" required by `{callee_name}`" if callee_name else ""
        _add(
            f"requires_{fp_req_kind}({var})",
            f"# @requires_{fp_req_kind}({var})",
            "float",
            conf,
            f"Floating-point value `{var}` could not be proven `{fp_req_kind}`{callee_ctx}.",
        )

    # 2. Overflow / underflow boundary counterexamples or unguarded overflow UNKNOWN
    overflow_vars: set[str] = set()
    for var, val in sorted(counterexample.items()):
        if not _is_scalar_ce_var(var):
            continue
        if val >= INT64_MAX - 16 or val in (INT32_MAX, UINT32_MAX):
            overflow_vars.add(var)
            _add(
                f"requires({var} <= 65536)",
                f"# @requires({var} <= 65536)",
                "overflow",
                "medium",
                f"Counterexample hits upper overflow boundary ({format_counterexample_value(val)}) "
                f"on `{var}`; bound `{var}` to prevent wraparound.",
            )
        elif val <= INT64_MIN + 16 or val == INT32_MIN:
            overflow_vars.add(var)
            _add(
                f"requires({var} >= 0)",
                f"# @requires({var} >= 0)",
                "overflow",
                "medium",
                f"Counterexample hits lower underflow boundary "
                f"({format_counterexample_value(val)}) on `{var}`; add a lower bound on `{var}`.",
            )
    if unknown_reason == "overflow_unguarded" and not overflow_vars:
        var = _first_snippet_ident(source_snippet, fallback="n")
        _add(
            f"requires({var} >= 0 and {var} <= 65536)",
            f"# @requires({var} >= 0 and {var} <= 65536)",
            "overflow",
            "low",
            "64-bit arithmetic could not be proven overflow-free; add explicit upper/lower bounds.",
        )

    # Helper: extract addr(p) names from counterexample
    addr_ptrs: list[tuple[str, int]] = []
    for k, v in sorted(counterexample.items()):
        m_addr = _ADDR_KEY_RE.match(k)
        if m_addr:
            addr_ptrs.append((m_addr.group(1), v))

    # 3. Alignment
    if "prove_aligned" in detail or "ensures_aligned" in detail:
        m_a = _ALIGN_DETAIL_RE.search(detail)
        align = m_a.group(1) if m_a else "16"
        ptr_name: str | None = addr_ptrs[0][0] if addr_ptrs else None
        if ptr_name is None and source_snippet:
            m_s = _ALIGN_SNIPPET_RE.search(source_snippet)
            if m_s:
                ptr_name = m_s.group(1)
        p = ptr_name or "p"
        conf_a: Literal["high", "medium", "low"] = (
            "high" if (ptr_name is not None or f"addr({p})" in counterexample) else "medium"
        )
        _add(
            f"requires_aligned[{align}]({p})",
            f"# @requires_aligned[{align}]({p})",
            "alignment",
            conf_a,
            f"Pointer `{p}` could not be proven {align}-byte aligned on all paths.",
        )

    # 4. Nonnull
    if "prove_nonnull" in detail:
        null_ptr: str | None = next((p for p, v in addr_ptrs if v == 0), None)
        if null_ptr is None and addr_ptrs:
            null_ptr = addr_ptrs[0][0]
        if null_ptr is None and source_snippet:
            m_nn = _NONNULL_SNIPPET_RE.search(source_snippet)
            if m_nn:
                null_ptr = m_nn.group(1)
        p = null_ptr or "p"
        _add(
            f"requires_nonnull({p})",
            f"# @requires_nonnull({p})",
            "nonnull",
            "high" if null_ptr is not None else "medium",
            f"Pointer `{p}` may be null (`addr == 0`).",
        )

    # 5. Disjointness
    if (
        "prove_disjoint_slices" in detail
        or "prove_disjoint" in detail
        or "ensures_disjoint" in detail
    ):
        is_slices = "prove_disjoint_slices" in detail
        parsed_args: list[str] = []
        if source_snippet:
            m_d = _DISJOINT_SNIPPET_RE.search(source_snippet)
            if m_d:
                parsed_args = [a.strip() for a in m_d.group(1).split(",") if a.strip()]
        if not parsed_args and len(addr_ptrs) >= 2:
            parsed_args = [addr_ptrs[0][0], addr_ptrs[1][0]]
        if is_slices:
            args_str = ", ".join(parsed_args) if parsed_args else "a, b"
            _add(
                f"requires_disjoint_slices({args_str})",
                f"# @requires_disjoint_slices({args_str})",
                "disjointness",
                "medium",
                "Sub-slices may overlap; ensure disjoint index ranges or distinct base buffers.",
            )
        else:
            p1 = parsed_args[0] if len(parsed_args) >= 1 else "p"
            p2 = parsed_args[1] if len(parsed_args) >= 2 else "q"
            _add(
                f"requires_disjoint({p1}, {p2})",
                f"# @requires_disjoint({p1}, {p2})",
                "disjointness",
                "high" if len(parsed_args) >= 2 else "medium",
                f"Pointers `{p1}` and `{p2}` may alias the same allocation.",
            )

    # 6. Bank conflict
    if "prove_bank_conflict_free" in detail and status == "FAILED":
        t1 = counterexample.get("tid1", 0)
        t2 = counterexample.get("tid2", 1)
        bank = counterexample.get("bank", 0)
        _add(
            "requires(stride % 32 != 0)",
            "# @requires(stride % 32 != 0)",
            "bank_conflict",
            "medium",
            f"Threads tid1={t1} and tid2={t2} collide on shared-memory bank {bank}; "
            "require a non-multiple-of-32 stride, add +1 row padding, or apply XOR swizzling "
            "(e.g. `c ^ (tid & 7)`).",
        )

    # 7. Callee precondition
    if kind == "call_requires" and callee_snippet:
        m_req = _CALLEE_REQUIRES_RE.search(callee_snippet)
        if m_req:
            extracted = m_req.group(0).strip()
            c_label = f"`{callee_name}`" if callee_name else "callee"
            _add(
                extracted,
                f"# @{extracted}",
                "callee_precondition",
                "medium",
                f"Caller does not establish {c_label} precondition `{extracted}`.",
            )

    # 8. Loop obligations
    if kind in ("invariant_entry", "invariant_step", "loop_unsupported") or "inside loop" in detail:
        var = next(
            (v for v in sorted(counterexample) if _is_scalar_ce_var(v)),
            _first_snippet_ident(source_snippet, fallback="n"),
        )
        if kind == "invariant_step":
            _add(
                f"invariant({var} >= 0)",
                f"# @invariant({var} >= 0)",
                "loop",
                "low",
                "Loop invariant is not preserved across iterations; strengthen loop "
                "invariant or bounds.",
            )
        else:
            _add(
                f"requires({var} >= 0)",
                f"# @requires({var} >= 0)",
                "loop",
                "low",
                "Loop obligation requires entry bounds or an explicit loop invariant.",
            )

    # 9. Division/modulo & bounds from scalar counterexamples and len(s) keys
    len_keys: list[tuple[str, int]] = []
    for k, v in sorted(counterexample.items()):
        m_len = _LEN_KEY_RE.match(k)
        if m_len:
            len_keys.append((m_len.group(1), v))

    scalar_ce = [
        (var, val)
        for var, val in sorted(counterexample.items())
        if _is_scalar_ce_var(var) and var not in overflow_vars
    ]

    if len_keys:
        for var, val in scalar_ce:
            if val < 0:
                _add(
                    f"requires({var} >= 0)",
                    f"# @requires({var} >= 0)",
                    "bounds",
                    "high",
                    f"Index `{var}` can be negative ({val}) when indexing a buffer.",
                )
            for s_name, s_len in len_keys:
                if val >= s_len:
                    _add(
                        f"requires({var} < len({s_name}))",
                        f"# @requires({var} < len({s_name}))",
                        "bounds",
                        "high",
                        f"Counterexample has `{var}={val}` >= `len({s_name})={s_len}`.",
                    )

    # Div/mod check for zero scalar
    has_div_mod_hint = bool(
        (source_snippet and _DIV_MOD_SNIPPET_RE.search(source_snippet))
        or ("div" in detail.lower() or "mod" in detail.lower() or "srem" in detail.lower())
    )
    for var, val in scalar_ce:
        if val == 0 and has_div_mod_hint:
            _add(
                f"requires({var} > 0)",
                f"# @requires({var} > 0)",
                "div_mod",
                "high",
                f"Counterexample has `{var}=0`; require `{var} > 0` to guard division/modulo.",
            )

    # General negative scalar bounds
    for var, val in scalar_ce:
        if val < 0:
            _add(
                f"requires({var} >= 0)",
                f"# @requires({var} >= 0)",
                "bounds",
                "high",
                f"Counterexample assigns negative value `{var}={val}`.",
            )

    # General zero scalar bounds (only if nothing else emitted yet)
    if not candidates:
        for var, val in scalar_ce:
            if val == 0:
                _add(
                    f"requires({var} > 0)",
                    f"# @requires({var} > 0)",
                    "bounds",
                    "medium",
                    f"Counterexample assigns `{var}=0`; add a positivity precondition.",
                )

    # Fallback for FAILED obligations with no candidate yet
    if not candidates and status == "FAILED":
        if source_snippet:
            m_pe = _PROVE_EXPR_RE.search(source_snippet.strip())
            if m_pe:
                expr = m_pe.group(1).strip()
                if expr and "axiom" not in expr.lower():
                    _add(
                        f"requires({expr})",
                        f"# @requires({expr})",
                        "bounds",
                        "low",
                        f"Obligation `{expr}` failed; establish it via caller preconditions "
                        "or a guard.",
                    )
        if not candidates and scalar_ce:
            var, val = scalar_ce[0]
            _add(
                f"requires({var} > {val})",
                f"# @requires({var} > {val})",
                "bounds",
                "low",
                f"Obligation failed for counterexample `{var}={val}`.",
            )

    return tuple(candidates)
