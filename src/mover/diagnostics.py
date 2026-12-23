"""Source-level diagnostic helpers: Mojo parameter names & source line snippets."""

from __future__ import annotations

import re
from pathlib import Path

from mover.vir import SourceLoc

_DEF_START_RE = re.compile(r"^\s*(?:def|fn)\s+[A-Za-z_][A-Za-z0-9_]*")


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
        text = lines[cur]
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
        # Strip qualifiers like `mut`, `var`, `owned`, `read`, `out`
        cleaned = re.sub(r"^(?:mut|var|owned|read|out|deinit)\s+", "", rp).strip()
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:", cleaned)
        if m:
            names.append(m.group(1))
    return names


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
