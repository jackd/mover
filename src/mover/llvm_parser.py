"""Parser from unoptimized Mojo LLVM IR (`mojo build --emit llvm -g1`) to VIR.

Designed to be sound and conservative:
- Parses scalar integer arithmetic, bitwise ops, shifts, comparisons, selects,
  casts, `extractvalue` (e.g. `Span` lengths), common LLVM intrinsics
  (`smax`/`smin`/`umax`/`umin`/`abs`), `phi` nodes, branches, returns, user
  calls, and `__mover_*` contract marker calls.
- Any unrecognized instruction that defines an SSA register becomes an
  `UnknownInst` (which the prover models as an unconstrained symbolic value—
  never falsely proving a property).
"""

from __future__ import annotations

import posixpath
import re
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from mover.vir import (
    I1_TYPE,
    OTHER_TYPE,
    PTR_TYPE,
    VOID_TYPE,
    BasicBlock,
    BinOpInst,
    BrTerm,
    CallInst,
    CastInst,
    CondBrTerm,
    ContractInst,
    DivergentMarkInst,
    ExtractValueInst,
    FCmpInst,
    FPBinOpInst,
    FPContractInst,
    FPUnaryInst,
    GepInst,
    ICmpInst,
    InsertValueInst,
    Instruction,
    IntrinsicInst,
    Operand,
    Param,
    PhiInst,
    PtrContractInst,
    RetTerm,
    SelectInst,
    SourceLoc,
    UnknownInst,
    UnreachableTerm,
    VIRFunction,
    VIRModule,
    VIRType,
)

# ---------------------------------------------------------------------------
# Debug metadata parsing (!DIFile, !DISubprogram, !DILexicalBlock, !DILocation)
# ---------------------------------------------------------------------------

_MD_NODE_HEAD_RE = re.compile(
    r"!\s*(\d+)\s*=\s*(?:distinct\s*)?!\s*"
    r"(DIFile|DISubprogram|DILocation|DILexicalBlock|DILexicalBlockFile|"
    r"DICompileUnit|DINamespace|DIModule)\s*\("
)


@dataclass
class _DebugTables:
    files: dict[int, str]
    subprograms: dict[int, tuple[str, int, int]]  # id -> (name, file_id, line)
    lex_blocks: dict[int, tuple[int, int]]  # id -> (scope_id, file_id)
    # id -> (line, col, scope_id, inlined_at)
    locations: dict[int, tuple[int, int, int, int | None]]
    subprogram_scopes: dict[int, int] | None = None

    def resolve_scope_file(self, scope_id: int) -> str | None:
        visited: set[int] = set()
        cur: int | None = scope_id
        while cur is not None and cur >= 0 and cur not in visited:
            visited.add(cur)
            if cur in self.files:
                return self.files[cur]
            if cur in self.subprograms:
                _, file_id, _ = self.subprograms[cur]
                if file_id in self.files:
                    return self.files[file_id]
                cur = self.subprogram_scopes.get(cur) if self.subprogram_scopes else None
                continue
            if cur in self.lex_blocks:
                parent_scope, file_id = self.lex_blocks[cur]
                if file_id in self.files:
                    return self.files[file_id]
                cur = parent_scope if parent_scope >= 0 else None
            else:
                return None
        return None

    def resolve_loc(self, dbg_id: int) -> SourceLoc | None:
        """Follow `inlinedAt` chains out of mover/stdlib/max wrappers to the user call site."""
        visited: set[int] = set()
        cur: int | None = dbg_id
        fallback: SourceLoc | None = None
        while cur is not None and cur not in visited:
            visited.add(cur)
            entry = self.locations.get(cur)
            if entry is None:
                break
            line, col, scope_id, inlined_at = entry
            file_path = self.resolve_scope_file(scope_id) or "<unknown>"
            norm_fp = file_path.replace("\\", "/")
            loc = SourceLoc(file=file_path, line=line, column=col)
            if fallback is None:
                fallback = loc
            is_wrapper = (
                norm_fp.endswith(("mover/contracts.mojo", "mover/gpu.mojo"))
                or norm_fp.startswith(("max/mojo/", "stdlib/"))
                or "/max/mojo/" in norm_fp
            )
            # Prefer the outermost caller location once we leave mover/stdlib wrapper modules.
            if not is_wrapper and file_path != "<unknown>":
                if inlined_at is None:
                    return loc
                # Check if inlinedAt is still user code (e.g. `ensuring` -> user fn).
                outer_entry = self.locations.get(inlined_at)
                if outer_entry is not None:
                    outer_file = (self.resolve_scope_file(outer_entry[2]) or "").replace("\\", "/")
                    if outer_file.endswith(("mover/contracts.mojo", "mover/gpu.mojo")):
                        cur = inlined_at
                        continue
                return loc
            cur = inlined_at
        return fallback


def _scrub_nested_delims(text_unq: str) -> str:
    """Replace characters inside nested `(...)`, `[...]`, `{...}` (depth > 0) with spaces."""
    if "(" not in text_unq and "[" not in text_unq and "{" not in text_unq:
        return text_unq
    out: list[str] = []
    d = 0
    for ch in text_unq:
        if ch in "([{":
            out.append(ch if d == 0 else " ")
            d += 1
        elif ch in ")]}":
            d = max(0, d - 1)
            out.append(ch if d == 0 else " ")
        else:
            out.append(ch if d == 0 else " ")
    return "".join(out)


def _extract_di_quoted_field(body: str, body_d0: str, key: str) -> str | None:
    for m in re.finditer(rf"(?:^|[,(\s]){key}\s*:", body_d0):
        q_pos = m.end()
        while q_pos < len(body) and body[q_pos].isspace():
            q_pos += 1
        if q_pos < len(body) and body[q_pos] == '"':
            end_q = body.find('"', q_pos + 1)
            if end_q != -1:
                return _unescape_llvm_quoted(body[q_pos + 1 : end_q])
    return None


def _extract_di_ref_field(body_d0: str, key: str) -> int | None:
    m = re.search(rf"(?:^|[,(\s]){key}\s*:\s*!\s*(\d+)", body_d0)
    return int(m.group(1)) if m is not None else None


def _extract_di_int_field(body_d0: str, key: str) -> int | None:
    m = re.search(rf"(?:^|[,(\s]){key}\s*:\s*(\d+)", body_d0)
    return int(m.group(1)) if m is not None else None


def _parse_difile_path(body: str, body_d0: str) -> str | None:
    fname = _extract_di_quoted_field(body, body_d0, "filename")
    if not fname:
        return None
    directory = _extract_di_quoted_field(body, body_d0, "directory") or ""
    if directory and not (
        fname.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", fname) is not None
    ):
        sep = "" if directory.endswith(("/", "\\")) else "/"
        return f"{directory}{sep}{fname}"
    return fname


def _extract_di_file_field(
    body: str,
    body_unq: str,
    body_d0: str,
    files: dict[int, str],
    synth_box: list[int],
) -> int | None:
    ref_id = _extract_di_ref_field(body_d0, "file")
    if ref_id is not None:
        return ref_id
    m_inl = re.search(r"(?:^|[,(\s])file\s*:\s*(?:distinct\s*)?!\s*DIFile\s*\(", body_d0)
    if m_inl is None:
        return None
    open_p = m_inl.end() - 1
    pd = 0
    k = open_p
    close_p: int | None = None
    while k < len(body_unq):
        if body_unq[k] == "(":
            pd += 1
        elif body_unq[k] == ")":
            pd -= 1
            if pd == 0:
                close_p = k
                break
        k += 1
    if close_p is None:
        return None
    inl_body = body[open_p + 1 : close_p]
    inl_d0 = _scrub_nested_delims(body_unq[open_p + 1 : close_p])
    full_path = _parse_difile_path(inl_body, inl_d0)
    if full_path is None:
        return None
    synth_id = synth_box[0]
    synth_box[0] -= 1
    files[synth_id] = full_path
    return synth_id


def _parse_debug_tables(lines: list[str]) -> _DebugTables:
    files: dict[int, str] = {}
    subprograms: dict[int, tuple[str, int, int]] = {}
    subprogram_scopes: dict[int, int] = {}
    lex_blocks: dict[int, tuple[int, int]] = {}
    locations: dict[int, tuple[int, int, int, int | None]] = {}
    synth_file_id_box = [-2]

    in_q = False
    clean_lines: list[str] = []
    for raw_line in lines:
        stripped, in_q = _strip_llvm_comment_stateful(raw_line, in_q)
        clean_lines.append(stripped)
    full_clean = "\n".join(clean_lines)
    if "!" not in full_clean:
        return _DebugTables(files, subprograms, lex_blocks, locations, subprogram_scopes)

    # Scrub quoted string contents to equal-length spaces so quote-enclosed fake `!N = ...`,
    # `)`, or `field:` substrings can never spoof top-level debug metadata parsing.
    unquoted_clean = re.sub(r'"[^"]*(?:"|$)', lambda m: " " * len(m.group(0)), full_clean)
    total_len = len(unquoted_clean)
    scan_idx = 0

    for m_head in _MD_NODE_HEAD_RE.finditer(unquoted_clean):
        start_pos = m_head.start()
        if start_pos < scan_idx:
            continue

        open_paren = m_head.end() - 1
        p_depth = 0
        k = open_paren
        close_paren: int | None = None
        while k < total_len:
            ch_p = unquoted_clean[k]
            if ch_p == "(":
                p_depth += 1
            elif ch_p == ")":
                p_depth -= 1
                if p_depth == 0:
                    close_paren = k
                    break
            k += 1
        if close_paren is None:
            break

        scan_idx = close_paren + 1
        node_id = int(m_head.group(1))
        node_kind = m_head.group(2)
        body = full_clean[open_paren + 1 : close_paren]
        body_unq = unquoted_clean[open_paren + 1 : close_paren]
        body_d0 = _scrub_nested_delims(body_unq)

        if node_kind == "DIFile":
            full = _parse_difile_path(body, body_d0)
            if full is not None:
                files[node_id] = full
        elif node_kind == "DISubprogram":
            raw_linkage_di = _extract_di_quoted_field(body, body_d0, "linkageName") or ""
            name = _extract_di_quoted_field(body, body_d0, "name") or (
                _demangle_display_name(raw_linkage_di) if raw_linkage_di else ""
            )
            file_id = _extract_di_file_field(body, body_unq, body_d0, files, synth_file_id_box)
            scope_id = _extract_di_ref_field(body_d0, "scope")
            line_no = _extract_di_int_field(body_d0, "line") or 0
            subprograms[node_id] = (name, file_id if file_id is not None else -1, line_no)
            if scope_id is not None:
                subprogram_scopes[node_id] = scope_id
        elif node_kind in (
            "DILexicalBlock",
            "DILexicalBlockFile",
            "DICompileUnit",
            "DINamespace",
            "DIModule",
        ):
            scope_id = _extract_di_ref_field(body_d0, "scope")
            file_id = _extract_di_file_field(body, body_unq, body_d0, files, synth_file_id_box)
            lex_blocks[node_id] = (
                scope_id if scope_id is not None else -1,
                file_id if file_id is not None else -1,
            )
        elif node_kind == "DILocation":
            scope_id = _extract_di_ref_field(body_d0, "scope")
            if scope_id is not None:
                line_no = _extract_di_int_field(body_d0, "line") or 0
                col_no = _extract_di_int_field(body_d0, "column") or 0
                inlined_at = _extract_di_ref_field(body_d0, "inlinedAt")
                locations[node_id] = (line_no, col_no, scope_id, inlined_at)

    return _DebugTables(files, subprograms, lex_blocks, locations, subprogram_scopes)


# ---------------------------------------------------------------------------
# Type & operand parsing helpers
# ---------------------------------------------------------------------------


def _is_unescaped_quote(text: str, idx: int) -> bool:
    return 0 <= idx < len(text) and text[idx] == '"'


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split `text` by `sep`, ignoring separators inside (), [], {}, <>, or quotes."""
    parts: list[str] = []
    depth = 0
    in_quotes = False
    start = 0
    for i, ch in enumerate(text):
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append(text[start:i].strip())
                start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_top_level_to(text: str) -> tuple[str, str] | None:
    """Split `<val> to <dst_ty>` at the unique depth-0 `to` token."""
    depth = 0
    in_quotes = False
    split_range: tuple[int, int] | None = None
    n = len(text)
    for i, ch in enumerate(text):
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth -= 1
                if depth < 0:
                    return None
            elif (
                depth == 0
                and i > 0
                and (text[i - 1].isspace() or text[i - 1] in '")]}>')
                and text[i : i + 2] == "to"
                and i + 2 < n
                and (text[i + 2].isspace() or text[i + 2] in '{[<"%')
            ):
                if split_range is not None:
                    return None
                split_range = (i, i + 2)
    if in_quotes or depth != 0 or split_range is None:
        return None
    lhs = text[: split_range[0]].strip()
    rhs = text[split_range[1] :].strip()
    if not lhs or not rhs:
        return None
    return lhs, rhs


_PTR_ADDRSPACE_RE = re.compile(r"^ptr(?:\s*addrspace\(\s*(\d+)\s*\))?$")
_CONSUME_PTR_RE = re.compile(
    r"^ptr(?:\s*addrspace\(\s*(\d+)\s*\))?(?=$|[\s,()\[\]{}<>\"%@!#])(.*)$"
)

_PAREN_ATTR_PREFIX_RE = re.compile(
    r"^(?:range|captures|dereferenceable_or_null|dereferenceable|alignstack|align|nofpclass|"
    r"sret|byval|byref|inalloca|preallocated|elementtype|dead_on_return|"
    r"initializes|allocsize|allockind|vscale_range)\s*\("
)
_CALL_TRAILING_PAREN_ATTR_RE = re.compile(
    r"^(?:memory|uwtable|denormal_fp_env|allocsize|allockind|vscale_range|"
    r"alignstack|align|range|captures|dereferenceable_or_null|dereferenceable|"
    r"nofpclass|sret|byval|byref|inalloca|preallocated|elementtype|"
    r"dead_on_return|initializes)\s*\("
)
_SIMPLE_ATTR_PREFIX_RE = re.compile(
    r"^(?:(?:noext|noundef|zeroext|signext|inreg|noalias|nocapture|nonnull|readonly|writeonly|"
    r"readnone|nofree|returned|immarg|nocreateundeforpoison|nneg|writable|"
    r"dead_on_unwind|dead_on_return|swiftself|swifterror|swiftasync|allocalign|"
    r"allocptr|nest)(?=$|[\s,()\[\]{}<>\"%@!#])|undef(?=$|\s))\s*"
)
_INST_OPERAND_ATTR_PREFIX_RE = re.compile(
    r"^(?:noext|noundef|zeroext|signext|inreg|noalias|nocapture|nonnull|readonly|writeonly|"
    r"readnone|nofree|returned|immarg|nocreateundeforpoison|nneg|writable|"
    r"dead_on_unwind|dead_on_return|swiftself|swifterror|swiftasync|allocalign|"
    r"allocptr|nest)(?=$|[\s,()\[\]{}<>\"%@!#])\s*"
)
_CALL_TRAILING_KW_ATTR_RE = re.compile(
    r"^(?:alwaysinline|argmemonly|builtin|cold|convergent|"
    r"coro_destroy_only_when_complete|coro_elide_safe|"
    r"disable_sanitizer_instrumentation|fn_ret_thunk_extern|hot|"
    r"inaccessiblememonly|inaccessiblemem_or_argmemonly|inlinehint|jumptable|"
    r"minsize|mustprogress|naked|nobuiltin|nocallback|nocf_check|noduplicate|"
    r"nofree|noimplicitfloat|noinline|nomerge|nonlazybind|noprofile|norecurse|"
    r"noredzone|noreturn|nosanitize_bounds|nosanitize_coverage|nosplitcoroutine|"
    r"nosync|noundef|nounwind|null_pointer_is_valid|optdebug|optforfuzzing|"
    r"optnone|optsize|presplitcoroutine|readnone|readonly|returns_twice|"
    r"safestack|sanitize_address|sanitize_hwaddress|sanitize_memory|"
    r"sanitize_memtag|sanitize_numerical_stability|sanitize_realtime|"
    r"sanitize_realtime_blocking|sanitize_thread|sanitize_type|shadowcallstack|"
    r"skipprofile|speculatable|speculative_load_hardening|ssp|sspreq|sspstrong|"
    r"strictfp|sync|uwtable|willreturn|writeonly|zeroext|signext|inreg|noext|"
    r"noalias|nocapture|nonnull|returned|immarg|nocreateundeforpoison|nneg|"
    r"writable|dead_on_unwind|dead_on_return)(?=$|[\s,()\[\]{}<>\"%@!#])\s*"
)
_ALIGN_SPACE_ATTR_RE = re.compile(r"^(?:alignstack|align)\s+\d+(?=$|[\s,()\[\]{}<>\"%@!#])\s*")
_QUOTED_STR_ATTR_PREFIX_RE = re.compile(r'^"[^"]*"(?:\s*=\s*"[^"]*")?\s*')
_CALL_ADDRSPACE_PREFIX_RE = re.compile(r"^addrspace\(\s*\d+\s*\)(?=$|[\s,()\[\]{}<>\"%@!#])\s*")
_DEFINE_PREFIX_KW_RE = re.compile(
    r"^(?:private|internal|available_externally|linkonce_odr|weak_odr|linkonce|weak|"
    r"common|appending|extern_weak|external|dso_local|dso_preemptable|"
    r"default|hidden|protected|dllimport|dllexport|"
    r"unnamed_addr|local_unnamed_addr)(?=$|[\s,()\[\]{}<>\"%@!#])\s*"
)

_FAST_MATH_OR_CC_RE = re.compile(
    r"^(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|"
    r"fastcc|ccc|coldcc|cfguard_checkcc|webkit_jscc|anyregcc|ghccc|graalcc|"
    r"tailcc|swiftcc|swifttailcc|preserve_mostcc|preserve_allcc|preserve_nonecc|"
    r"cxx_fast_tlscc|ptx_kernel|ptx_device|spir_func|spir_kernel|intel_ocl_bicc|"
    r"x86_64_sysvcc|win64cc|x86_regcallcc|x86_stdcallcc|x86_fastcallcc|"
    r"x86_thiscallcc|x86_vectorcallcc|x86_intrcc|"
    r"arm_apcscc|arm_aapcscc|arm_aapcs_vfpcc|"
    r"aarch64_vector_pcs|aarch64_sve_vector_pcs|"
    r"aarch64_sme_preservemost_from_x[012]|"
    r"msp430_intrcc|avr_intrcc|avr_signalcc|"
    r"amdgpu_\w+|m68k_\w+|riscv_vls_cc(?:\(\s*\d+\s*\))?|riscv_\w+|"
    r"cc\s+\d+)(?=$|[\s,()\[\]{}<>\"%@!#])\s*"
)

_STD_LOCAL_IDENT_RE = re.compile(r"^[A-Za-z$._-][A-Za-z0-9$._-]*$")
_VALID_CALLEE_HEAD_RE = re.compile(
    r"^(?:@|%|asm\b|(?:null|undef|poison|inttoptr|bitcast|addrspacecast|getelementptr|select)\s*\()"
)


def _unescape_llvm_quoted(raw: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        if raw[i] == "\\" and i + 1 < n:
            if raw[i + 1] == "\\":
                out.append("\\")
                i += 2
                continue
            if (
                i + 2 < n
                and raw[i + 1] in "0123456789abcdefABCDEF"
                and raw[i + 2] in "0123456789abcdefABCDEF"
            ):
                out.append(chr(int(raw[i + 1 : i + 3], 16)))
                i += 3
                continue
        out.append(raw[i])
        i += 1
    return "".join(out)


def normalize_local_ssa_name(raw_tok: str) -> str:
    """Canonicalize LLVM local SSA / type tokens (`%slot` == `%"slot"` == `%"\\73lot"`),
    while preserving quotes on digit/special names so `%"0"` never collides with `%0`.
    """
    s = raw_tok.strip()
    if not s.startswith("%"):
        return s
    body = s[1:]
    if len(body) >= 2 and body.startswith('"') and body.endswith('"'):
        unescaped = _unescape_llvm_quoted(body[1:-1])
        if _STD_LOCAL_IDENT_RE.fullmatch(unescaped) is not None:
            return f"%{unescaped}"
        return f'%"{unescaped}"'
    if body.isdigit():
        return f"%{int(body)}"
    return s


def _make_ptr_type(addrspace: str | None) -> VIRType:
    if addrspace is None:
        return PTR_TYPE
    return VIRType(kind="ptr", raw=f"ptr addrspace({addrspace})")


def _consume_leading_parens(text: str) -> tuple[str, str] | None:
    """If `text` starts with `(`, consume balanced `(...)` (quote-aware) -> `(inner, rest)`."""
    if not text.startswith("("):
        return None
    depth = 0
    in_quotes = False
    for i, ch in enumerate(text):
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[1:i], text[i + 1 :].lstrip()
    return None


def parse_fixed_array_raw(raw: str) -> tuple[int, str] | None:
    """Parse `[N x T]` into `(N, T_str)`, or `None` if `raw` is not a fixed-size array."""
    s = raw.strip()
    if len(s) < 5 or not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    m = re.match(r"^(\d+)\s*x\s*(.+)$", inner, re.DOTALL)
    if m is None:
        return None
    elem_s = m.group(2).strip()
    if not elem_s:
        return None
    return int(m.group(1)), elem_s


def _resolve_type_aliases_in_raw(
    ty_str: str,
    type_defs: dict[str, str],
    _seen: frozenset[str] = frozenset(),
) -> str:
    s = ty_str.strip()
    if s.startswith("%"):
        norm_t = normalize_local_ssa_name(s)
        if norm_t in type_defs and norm_t not in _seen:
            rhs = type_defs[norm_t].strip()
            if rhs and rhs != "opaque":
                return _resolve_type_aliases_in_raw(rhs, type_defs, _seen | {norm_t})
        return norm_t
    arr = parse_fixed_array_raw(s)
    if arr is not None:
        cnt, elem_s = arr
        return f"[{cnt} x {_resolve_type_aliases_in_raw(elem_s, type_defs, _seen)}]"
    if s.startswith("<{") and s.endswith("}>"):
        inner = s[2:-2].strip()
        if not inner:
            return s
        fields = [
            _resolve_type_aliases_in_raw(f, type_defs, _seen) for f in _split_top_level(inner)
        ]
        return f"<{{ {', '.join(fields)} }}>"
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return s
        fields = [
            _resolve_type_aliases_in_raw(f, type_defs, _seen) for f in _split_top_level(inner)
        ]
        return f"{{ {', '.join(fields)} }}"
    return s


def parse_llvm_type(
    ty_str: str,
    type_defs: dict[str, str] | None = None,
    _seen: frozenset[str] = frozenset(),
) -> VIRType:
    s = ty_str.strip()
    if s == "void":
        return VOID_TYPE
    m_ptr = _PTR_ADDRSPACE_RE.match(s)
    if m_ptr is not None:
        return _make_ptr_type(m_ptr.group(1))
    if s.endswith("*"):
        return PTR_TYPE
    m = re.fullmatch(r"i(\d+)", s)
    if m:
        return VIRType(kind="int", bits=int(m.group(1)))
    if s in ("half", "bfloat"):
        return VIRType(kind="float", bits=16, raw=s)
    if s == "float":
        return VIRType(kind="float", bits=32, raw="float")
    if s == "double":
        return VIRType(kind="float", bits=64, raw="double")
    m_fvec = re.fullmatch(r"<\s*(\d+)\s*x\s*(half|bfloat|float|double)\s*>", s)
    if m_fvec:
        lanes = int(m_fvec.group(1))
        elem = m_fvec.group(2)
        ebits = 16 if elem in ("half", "bfloat") else (32 if elem == "float" else 64)
        return VIRType(kind="float", bits=ebits, raw=elem, vec_lanes=lanes)
    if s.startswith("%"):
        norm_t = normalize_local_ssa_name(s)
        if type_defs and norm_t in type_defs and norm_t not in _seen:
            rhs = type_defs[norm_t].strip()
            if rhs and rhs != "opaque":
                resolved = parse_llvm_type(rhs, type_defs=type_defs, _seen=_seen | {norm_t})
                if resolved.kind == "struct":
                    return VIRType(kind="struct", fields=resolved.fields, raw=norm_t)
                return resolved
        return VIRType(kind="other", bits=0, raw=norm_t)
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return VIRType(kind="struct", fields=())
        field_strs = _split_top_level(inner)
        return VIRType(
            kind="struct",
            fields=tuple(parse_llvm_type(f, type_defs=type_defs, _seen=_seen) for f in field_strs),
        )
    if s.startswith("<{") and s.endswith("}>"):
        inner = s[2:-2].strip()
        if not inner:
            return VIRType(kind="struct", fields=(), raw=s)
        field_strs = _split_top_level(inner)
        return VIRType(
            kind="struct",
            fields=tuple(parse_llvm_type(f, type_defs=type_defs, _seen=_seen) for f in field_strs),
            raw=s,
        )
    if type_defs and "%" in s and parse_fixed_array_raw(s) is not None:
        s = _resolve_type_aliases_in_raw(s, type_defs, _seen)
    return VIRType(kind="other", bits=0, raw=s) if s else OTHER_TYPE


def _consume_llvm_type(text: str, type_defs: dict[str, str] | None = None) -> tuple[VIRType, str]:
    """Consume one LLVM type from the start of `text`, returning (VIRType, rest)."""
    s = text.lstrip()
    if not s:
        return OTHER_TYPE, ""
    if s[0] in "{[<":
        close_map = {"{": "}", "[": "]", "<": ">"}
        open_ch = s[0]
        close_ch = close_map[open_ch]
        depth = 0
        in_quotes = False
        for i, ch in enumerate(s):
            if ch == '"':
                in_quotes = not in_quotes
            elif not in_quotes:
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        return parse_llvm_type(s[: i + 1], type_defs=type_defs), s[i + 1 :].lstrip()
        return OTHER_TYPE, ""
    m_ptr = _CONSUME_PTR_RE.match(s)
    if m_ptr is not None:
        return _make_ptr_type(m_ptr.group(1)), m_ptr.group(2).lstrip()
    m_qt = re.match(r'^(%"[^"]*")\s*(.*)$', s, re.DOTALL)
    if m_qt is not None:
        return parse_llvm_type(m_qt.group(1), type_defs=type_defs), m_qt.group(2)
    # Simple token type like i64, i1, float, double, void, %Box (stop before LLLexer delimiters)
    m = re.match(r"^(%[A-Za-z0-9_.$-]+|[^\s,()\[\]{}<>\"%@!#]+)\s*(.*)$", s)
    if not m:
        return OTHER_TYPE, ""
    return parse_llvm_type(m.group(1), type_defs=type_defs), m.group(2)


def _strip_param_attrs(text: str) -> str:
    """Remove LLVM parameter/return/argument attributes (including quoted `"..."`/`"k"="v"`)."""
    s = text.lstrip()
    while s:
        m_qs = _QUOTED_STR_ATTR_PREFIX_RE.match(s)
        if m_qs is not None:
            s = s[m_qs.end() :]
            continue
        m_al = _ALIGN_SPACE_ATTR_RE.match(s)
        if m_al is not None:
            s = s[m_al.end() :]
            continue
        m_pa = _PAREN_ATTR_PREFIX_RE.match(s)
        if m_pa is not None:
            consumed = _consume_leading_parens(s[m_pa.end() - 1 :])
            if consumed is not None:
                _, s = consumed
                continue
        m_kw = _SIMPLE_ATTR_PREFIX_RE.match(s)
        if m_kw is not None:
            s = s[m_kw.end() :]
            continue
        break
    return s.strip()


def _strip_call_prefixes(text: str) -> str:
    """Strip fast-math flags, calling conventions, `addrspace(N)`, and return attributes."""
    s = text.lstrip()
    while s:
        m_fm = _FAST_MATH_OR_CC_RE.match(s)
        if m_fm is not None:
            s = s[m_fm.end() :]
            continue
        m_as = _CALL_ADDRSPACE_PREFIX_RE.match(s)
        if m_as is not None:
            s = s[m_as.end() :]
            continue
        after_attrs = _strip_param_attrs(s)
        if len(after_attrs) < len(s):
            s = after_attrs
            continue
        break
    return s


def _strip_define_ret_prefixes(text: str) -> str:
    """Strip all LLVM 20 function-header prefixes before `<ResultType>` on `define`."""
    s = text.lstrip()
    while s:
        m_dp = _DEFINE_PREFIX_KW_RE.match(s)
        if m_dp is not None:
            s = s[m_dp.end() :]
            continue
        after_cp = _strip_call_prefixes(s)
        if len(after_cp) < len(s):
            s = after_cp
            continue
        break
    return s.strip()


def _parse_call_head(
    after_kw: str, type_defs: dict[str, str] | None = None
) -> tuple[VIRType, str] | None:
    """Parse `<prefixes>* <ret_ty> [(<sig>)] [addrspace(N)] <callee_rest>`."""
    call_body = _strip_call_prefixes(after_kw)
    if not call_body:
        return None
    ret_ty, rest = _consume_llvm_type(call_body, type_defs=type_defs)
    if ret_ty.kind == "other" and not ret_ty.raw:
        return None
    rest = rest.lstrip()
    if rest.startswith("("):
        sig_consumed = _consume_leading_parens(rest)
        if sig_consumed is None:
            return None
        _, rest = sig_consumed
    m_as = _CALL_ADDRSPACE_PREFIX_RE.match(rest)
    if m_as is not None:
        rest = rest[m_as.end() :]
    if _VALID_CALLEE_HEAD_RE.match(rest) is None:
        return None
    return ret_ty, rest


_FLOAT_DEC_LIT_RE = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
_FLOAT_SPLAT_RE = re.compile(r"^splat\s*\(\s*(?:half|bfloat|float|double)\s+(.+?)\s*\)$")


def _parse_float_literal(s: str) -> float | None:
    """Parse an LLVM floating-point constant literal (decimal, hex, or splat)."""
    t = s.strip()
    if not t:
        return None
    if t == "zeroinitializer":
        return 0.0
    if t in ("+inf", "inf"):
        return float("inf")
    if t == "-inf":
        return float("-inf")
    if t in ("+qnan", "-qnan", "qnan", "+snan", "-snan", "snan"):
        return float("nan")
    m_splat = _FLOAT_SPLAT_RE.match(t)
    if m_splat is not None:
        return _parse_float_literal(m_splat.group(1))
    m_hex64 = re.fullmatch(r"0x([0-9A-Fa-f]{16})", t)
    if m_hex64 is not None:
        return float(struct.unpack(">d", struct.pack(">Q", int(m_hex64.group(1), 16)))[0])
    m_f0x = re.fullmatch(r"f0x([0-9A-Fa-f]{8})", t)
    if m_f0x is not None:
        return float(struct.unpack(">f", struct.pack(">I", int(m_f0x.group(1), 16)))[0])
    m_h0x = re.fullmatch(r"0xH([0-9A-Fa-f]{4})", t)
    if m_h0x is not None:
        return float(struct.unpack(">e", struct.pack(">H", int(m_h0x.group(1), 16)))[0])
    m_r0x = re.fullmatch(r"0xR([0-9A-Fa-f]{4})", t)
    if m_r0x is not None:
        return float(struct.unpack(">f", struct.pack(">I", int(m_r0x.group(1), 16) << 16))[0])
    if _FLOAT_DEC_LIT_RE.fullmatch(t):
        try:
            return float(t)
        except ValueError:
            return None
    return None


def parse_operand(val_str: str, ty: VIRType) -> Operand:
    s = _strip_param_attrs(val_str).strip()
    if s == "true":
        return Operand(const_int=1, ty=I1_TYPE)
    if s == "false":
        return Operand(const_int=0, ty=I1_TYPE)
    if ty.kind == "float":
        if s == "zeroinitializer":
            return Operand(const_float=0.0, ty=ty)
        if not s.startswith("%"):
            fv = _parse_float_literal(s)
            if fv is not None:
                return Operand(const_float=fv, ty=ty)
    if s == "null" or s == "zeroinitializer":
        return Operand(const_int=0, ty=ty)
    if re.fullmatch(r"-?\d+", s):
        return Operand(const_int=int(s), ty=ty)
    if s.startswith("%"):
        m_var = re.match(r'^(%(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*(.*)$', s, re.DOTALL)
        if m_var is not None and not _strip_param_attrs(m_var.group(2)):
            return Operand(var=normalize_local_ssa_name(m_var.group(1)), ty=ty)
        return Operand(var=s, ty=ty)
    # Global symbol or undef/poison -> treat as symbolic opaque operand name
    return Operand(var=s, ty=ty)


_TRAILING_NUM_MD_RE = re.compile(
    r",\s*!([A-Za-z_.$][A-Za-z0-9_.$-]*)\s*(?:distinct\s*)?!\s*(\d+)\s*$"
)
_TRAILING_BRACE_MD_HEAD_RE = re.compile(
    r",\s*!([A-Za-z_.$][A-Za-z0-9_.$-]*)\s*(?:distinct\s*)?!(?:\s*distinct\b)?\s*$"
)
_TRAILING_SPEC_MD_HEAD_RE = re.compile(
    r",\s*!([A-Za-z_.$][A-Za-z0-9_.$-]*)\s*(?:distinct\s*)?!\s*([A-Za-z_.$][A-Za-z0-9_.$]*)\s*$"
)


def _strip_llvm_comment_stateful(line: str, in_quotes: bool = False) -> tuple[str, bool]:
    """Strip a trailing `; ...` LLVM IR comment given initial `in_quotes` state."""
    if ";" not in line:
        if '"' not in line:
            return (line if in_quotes else line.rstrip()), in_quotes
        in_q = in_quotes ^ ((line.count('"') & 1) == 1)
        return (line if in_q else line.rstrip()), in_q
    if not in_quotes and '"' not in line:
        return line[: line.find(";")].rstrip(), False
    in_q = in_quotes
    for i, ch in enumerate(line):
        if ch == '"':
            in_q = not in_q
        elif ch == ";" and not in_q:
            return line[:i].rstrip(), False
    return (line if in_q else line.rstrip()), in_q


def _strip_llvm_comment(line: str) -> str:
    """Strip a trailing `; ...` LLVM IR comment outside double quotes."""
    stripped, _ = _strip_llvm_comment_stateful(line, False)
    return stripped


def _is_index_outside_quotes(text: str, pos: int) -> bool:
    return (text.count('"', 0, pos) & 1) == 0


def _peel_one_trailing_md(text: str) -> tuple[str, str, str] | None:
    """Peel one trailing `, !tag [distinct] !(<id>|{...}|Name(...))` attachment."""
    s = text.rstrip()
    m_num = _TRAILING_NUM_MD_RE.search(s)
    if m_num is not None and _is_index_outside_quotes(s, m_num.start()):
        return s[: m_num.start()].rstrip(), m_num.group(1), m_num.group(2)
    if s.endswith("}"):
        in_q = False
        brace_stack: list[int] = []
        open_for_end: int | None = None
        for idx, ch in enumerate(s):
            if ch == '"':
                in_q = not in_q
            elif not in_q:
                if ch == "{":
                    brace_stack.append(idx)
                elif ch == "}":
                    if not brace_stack:
                        return None
                    popped = brace_stack.pop()
                    if idx == len(s) - 1:
                        open_for_end = popped
        if not in_q and open_for_end is not None:
            m_head = _TRAILING_BRACE_MD_HEAD_RE.search(s[:open_for_end])
            if m_head is not None and _is_index_outside_quotes(s, m_head.start()):
                return s[: m_head.start()].rstrip(), m_head.group(1), s[open_for_end:]
    if s.endswith(")"):
        in_q = False
        paren_stack: list[int] = []
        open_for_end_p: int | None = None
        for idx, ch in enumerate(s):
            if ch == '"':
                in_q = not in_q
            elif not in_q:
                if ch == "(":
                    paren_stack.append(idx)
                elif ch == ")":
                    if not paren_stack:
                        return None
                    popped_p = paren_stack.pop()
                    if idx == len(s) - 1:
                        open_for_end_p = popped_p
        if not in_q and open_for_end_p is not None:
            m_spec = _TRAILING_SPEC_MD_HEAD_RE.search(s[:open_for_end_p])
            if m_spec is not None and _is_index_outside_quotes(s, m_spec.start()):
                return (
                    s[: m_spec.start()].rstrip(),
                    m_spec.group(1),
                    f"{m_spec.group(2)}{s[open_for_end_p:]}",
                )
    return None


def _extract_dbg_id(line: str) -> tuple[str, int | None]:
    s = _strip_llvm_comment(line)
    dbg_id: int | None = None
    while True:
        peeled = _peel_one_trailing_md(s)
        if peeled is None:
            break
        s, tag, payload = peeled
        if tag == "dbg" and payload.isdigit():
            dbg_id = int(payload)
    return s, dbg_id


def _extract_callee_name(raw: str) -> str:
    s = raw.strip()
    if s.startswith("@"):
        s = s[1:]
    if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
        unescaped = _unescape_llvm_quoted(s[1:-1])
        if not unescaped or unescaped.isdigit() or unescaped.startswith('"'):
            return f'"{unescaped}"'
        return unescaped
    return s


def _demangle_display_name(linkage_name: str) -> str:
    # Mojo linkage names look like `module::func_name(::SIMD[DType.int, 1])`
    before_paren = linkage_name.split("(", 1)[0]
    if "::" in before_paren:
        return before_paren.split("::")[-1]
    return before_paren


def _parse_call_args(args_str: str, type_defs: dict[str, str] | None = None) -> list[Operand]:
    if not args_str.strip():
        return []
    operands: list[Operand] = []
    for raw_arg in _split_top_level(args_str):
        cleaned_arg = _strip_param_attrs(raw_arg)
        ty, rest = _consume_llvm_type(cleaned_arg, type_defs=type_defs)
        operands.append(parse_operand(rest, ty))
    return operands


# ---------------------------------------------------------------------------
# Instruction parsing
# ---------------------------------------------------------------------------

_BINOP_OPS = {
    "add",
    "sub",
    "mul",
    "sdiv",
    "udiv",
    "srem",
    "urem",
    "and",
    "or",
    "xor",
    "shl",
    "lshr",
    "ashr",
}

_CAST_OPS = {
    "zext",
    "sext",
    "trunc",
    "ptrtoint",
    "inttoptr",
    "addrspacecast",
    "bitcast",
}

_UNNAMED_VALUE_OPCODE_RE = re.compile(
    r"^(?:phi|add|sub|mul|sdiv|udiv|srem|urem|and|or|xor|shl|lshr|ashr|"
    r"fneg|fadd|fsub|fmul|fdiv|frem|icmp|fcmp|select|freeze|"
    r"zext|sext|trunc|ptrtoint|inttoptr|addrspacecast|bitcast|"
    r"fptrunc|fpext|fptoui|fptosi|uitofp|sitofp|"
    r"extractvalue|insertvalue|extractelement|insertelement|shufflevector|"
    r"load|alloca|getelementptr|atomicrmw|cmpxchg|va_arg|"
    r"landingpad|catchpad|cleanuppad|catchswitch)(?=$|[\s,(\[{<\"%@!#])"
)

_INTRINSIC_PREFIXES = {
    "llvm.smax.": "smax",
    "llvm.smin.": "smin",
    "llvm.umax.": "umax",
    "llvm.umin.": "umin",
    "llvm.abs.": "abs",
    "llvm.sqrt.": "fp_sqrt",
    "llvm.maxnum.": "fp_maxnum",
    "llvm.minnum.": "fp_minnum",
    "llvm.maximum.": "fp_maximum",
    "llvm.minimum.": "fp_minimum",
    "llvm.fabs.": "fp_fabs",
    "llvm.fma.": "fp_fma",
    "llvm.fmuladd.": "fp_fma",
    "llvm.exp.": "fp_exp",
    "llvm.exp2.": "fp_exp",
    "llvm.vector.reduce.fmax.": "fp_reduce_fmax",
    "llvm.vector.reduce.fmin.": "fp_reduce_fmin",
    "llvm.nvvm.rsqrt.approx.ftz.": "fp_rsqrt_ftz",
    "llvm.nvvm.rsqrt.": "fp_rsqrt",
    "llvm.nvvm.sqrt.": "fp_sqrt",
    "llvm.nvvm.fma.": "fp_fma",
    "llvm.nvvm.fmax.": "fp_maxnum",
    "llvm.nvvm.fmin.": "fp_minnum",
    "llvm.nvvm.fabs.": "fp_fabs",
    "llvm.nvvm.ex2.approx.": "fp_exp",
    "llvm.is.fpclass.": "fp_is_fpclass",
}

_FP_SIMD_SUFFIX_RE = re.compile(r"(?<=.)__(?:(?!__)[a-z0-9_])+_\d+$")
_FP_ADDRSPACE_SUFFIX_RE = re.compile(r"_as(?:[0-9]+|_other)$")

_FMF_TOKEN_RE = re.compile(
    r"^(fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)(?=$|[\s,(\[{<\"%@!#])\s*"
)


def _extract_leading_fmf(text: str) -> tuple[tuple[str, ...], str]:
    """Peel leading LLVM fast-math flags from `text`, returning `(flags, rest)`."""
    flags: list[str] = []
    cur = text.lstrip()
    while True:
        m = _FMF_TOKEN_RE.match(cur)
        if m is None:
            break
        flags.append(m.group(1))
        cur = cur[m.end() :]
    return tuple(flags), cur


_LABEL_RE = re.compile(r'^\s*(?:"([^"]*)"|([A-Za-z0-9_.$-]+)):(.*)$', re.DOTALL)
_PHI_PRED_RE = re.compile(r'^%(?:"([^"]*)"|([A-Za-z0-9_.$-]+))$')
_BR_RE = re.compile(r'^br\s+label\s*%(?:"([^"]*)"|([A-Za-z0-9_.$-]+))$')
_CBR_RE = re.compile(
    r'^br\s+i1\s*(%(?:"[^"]*"|[A-Za-z0-9_.$-]+)|[^\s,]+)\s*,\s*'
    r'label\s*%(?:"([^"]*)"|([A-Za-z0-9_.$-]+))\s*,\s*'
    r'label\s*%(?:"([^"]*)"|([A-Za-z0-9_.$-]+))$'
)

_FP_BINOP_OPS = {"fadd", "fsub", "fmul", "fdiv", "frem"}
_FP_CAST_OPS = {"fptrunc", "fpext", "fptoui", "fptosi", "uitofp", "sitofp"}
_UNARY_OPS = {"fneg", "freeze"}
_ATOMIC_ORDERING_RE = re.compile(
    r"^(?:unordered|monotonic|acquire|release|acq_rel|seq_cst|singlethread)"
    r"(?=$|[\s,()\[\]{}<>\"%@!#])"
)
_CONST_EXPR_OPCODES = (
    _BINOP_OPS
    | _FP_BINOP_OPS
    | _CAST_OPS
    | _FP_CAST_OPS
    | {
        "fneg",
        "icmp",
        "fcmp",
        "select",
        "getelementptr",
        "extractelement",
        "insertelement",
        "shufflevector",
        "extractvalue",
        "insertvalue",
        "blockaddress",
        "ptrauth",
        "splat",
    }
)
_CONST_EXPR_FLAG_RE = re.compile(
    r"^(?:inbounds|nuw|nsw|nusw|exact|disjoint|nneg|samesign|"
    r"fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)(?=$|[\s,()\[\]{}<>\"%@!#])"
)


def _consume_quoted_str(text: str, start: int = 0) -> int | None:
    """If `text[start] == '"'`, return index after closing unescaped `"`, or `None`."""
    if start >= len(text) or text[start] != '"':
        return None
    close_idx = text.find('"', start + 1)
    return (close_idx + 1) if close_idx != -1 else None


def _consume_balanced_group(
    text: str, start: int, open_ch: str, close_ch: str
) -> tuple[int | None, bool]:
    """Scan quote-aware balanced `open_ch ... close_ch` starting at `text[start]`.

    Returns `(end_idx, False)` on match, or `(None, in_quotes)` if unclosed at end of `text`.
    """
    n = len(text)
    if start >= n or text[start] != open_ch:
        return None, False
    depth = 0
    in_quotes = False
    i = start
    while i < n:
        ch = text[i]
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return i + 1, False
        i += 1
    return None, in_quotes


def _consume_llvm_type_span(text: str, start: int) -> int | Literal["NEED_MORE"] | None:
    """Consume one LLVM type span starting at `start` (skipping leading whitespace)."""
    n = len(text)
    p = start
    while p < n and text[p].isspace():
        p += 1
    if p >= n:
        return "NEED_MORE"
    ch = text[p]
    if ch in "{[<":
        close_map = {"{": "}", "[": "]", "<": ">"}
        end_p, _ = _consume_balanced_group(text, p, ch, close_map[ch])
        if end_p is None:
            return "NEED_MORE"
        p = end_p
    elif text.startswith('%"', p):
        end_q = _consume_quoted_str(text, p + 1)
        if end_q is None:
            return "NEED_MORE"
        p = end_q
    else:
        m_tok = re.match(r"^(?:%[A-Za-z0-9_.$-]+|[A-Za-z_.$][A-Za-z0-9_.$]*)", text[p:])
        if m_tok is None:
            return None
        tok = m_tok.group(0)
        p += m_tok.end()
        if tok == "target":
            q = p
            while q < n and text[q].isspace():
                q += 1
            if q >= n:
                return "NEED_MORE"
            if text[q] != "(":
                return None
            end_p, _ = _consume_balanced_group(text, q, "(", ")")
            if end_p is None:
                return "NEED_MORE"
            p = end_p
        elif tok == "ptr":
            q = p
            while q < n and text[q].isspace():
                q += 1
            if q < n:
                m_as = re.match(r"^addrspace(?=$|[\s(])", text[q:])
                if m_as is not None:
                    r = q + m_as.end()
                    while r < n and text[r].isspace():
                        r += 1
                    if r >= n:
                        return "NEED_MORE"
                    if text[r] != "(":
                        return None
                    end_p, _ = _consume_balanced_group(text, r, "(", ")")
                    if end_p is None:
                        return "NEED_MORE"
                    p = end_p
    while p < n and text[p] == "*":
        p += 1
    return p


def _consume_llvm_value_token(
    text: str, start: int, *, allow_local_ssa: bool = True
) -> int | Literal["NEED_MORE"] | None:
    """Consume one LLVM constant or SSA operand value starting at `start`."""
    n = len(text)
    p = start
    while p < n and text[p].isspace():
        p += 1
    if p >= n:
        return "NEED_MORE"
    ch = text[p]
    if ch in "{[<(":
        close_map = {"{": "}", "[": "]", "<": ">", "(": ")"}
        end_p, _ = _consume_balanced_group(text, p, ch, close_map[ch])
        if end_p is None:
            return "NEED_MORE"
        return end_p
    if text.startswith('c"', p):
        end_cq = _consume_quoted_str(text, p + 1)
        return "NEED_MORE" if end_cq is None else end_cq
    if ch == '"':
        end_sq = _consume_quoted_str(text, p)
        return "NEED_MORE" if end_sq is None else end_sq
    if ch == "!":
        q = p + 1
        while q < n and text[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        m_dist_md = re.match(r'^distinct(?=$|[\s{"!])', text[q:])
        if m_dist_md is not None:
            q += m_dist_md.end()
            while q < n and text[q].isspace():
                q += 1
            if q >= n:
                return "NEED_MORE"
        if text[q] == "{":
            end_p, _ = _consume_balanced_group(text, q, "{", "}")
            if end_p is None:
                return "NEED_MORE"
            return end_p
        if text[q] == '"':
            end_mq = _consume_quoted_str(text, q)
            return "NEED_MORE" if end_mq is None else end_mq
        if text[q].isdigit():
            m_md_num = re.match(r'^\d+(?=$|[\s,()\[\]{}<>"%@!#])', text[q:])
            if m_md_num is None:
                return None
            return q + m_md_num.end()
        m_md = re.match(r"^[A-Za-z0-9_.$-]+", text[q:])
        if m_md is None:
            return None
        r = q + m_md.end()
        if r < n and text[r] == "(":
            end_p, _ = _consume_balanced_group(text, r, "(", ")")
            if end_p is None:
                return "NEED_MORE"
            return end_p
        return r
    if ch in "%@":
        if ch == "%" and not allow_local_ssa:
            return None
        if p + 1 >= n:
            return None
        if text[p + 1] == '"':
            end_vq = _consume_quoted_str(text, p + 1)
            return "NEED_MORE" if end_vq is None else end_vq
        m_sym = re.match(r"^[@%][A-Za-z0-9_.$-]+", text[p:])
        if m_sym is None:
            return None
        return p + m_sym.end()
    m_num = re.match(
        r"^(?:[fusd]?0x[KLMHR]?[0-9a-fA-F]+|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
        r'(?=$|[\s,()\[\]{}<>"%@!#])',
        text[p:],
    )
    if m_num is not None:
        return p + m_num.end()
    m_id = re.match(r"^[A-Za-z_.$][A-Za-z0-9_.$]*", text[p:])
    if m_id is None:
        return None
    kw = m_id.group(0)
    q = p + m_id.end()
    if kw in ("true", "false", "null", "none", "undef", "poison", "zeroinitializer"):
        return q
    if kw in ("dso_local_equivalent", "no_cfi"):
        return _consume_llvm_value_token(text, q, allow_local_ssa=False)
    if kw == "distinct":
        return _consume_llvm_value_token(text, q, allow_local_ssa=allow_local_ssa)
    if kw in _CONST_EXPR_OPCODES:
        r = q
        while True:
            while r < n and text[r].isspace():
                r += 1
            if r >= n:
                return "NEED_MORE"
            m_cf = _CONST_EXPR_FLAG_RE.match(text[r:])
            if m_cf is not None:
                r += m_cf.end()
                continue
            m_ir = re.match(r"^inrange(?=$|[\s(])", text[r:])
            if m_ir is not None:
                r += m_ir.end()
                while r < n and text[r].isspace():
                    r += 1
                if r >= n:
                    return "NEED_MORE"
                if text[r] == "(":
                    end_ir, _ = _consume_balanced_group(text, r, "(", ")")
                    if end_ir is None:
                        return "NEED_MORE"
                    r = end_ir
                continue
            if kw in ("icmp", "fcmp") and text[r] != "(":
                m_pr = re.match(r"^[a-z]+(?=$|[\s(])", text[r:])
                if m_pr is not None:
                    r += m_pr.end()
                    while r < n and text[r].isspace():
                        r += 1
                    break
            break
        if r >= n:
            return "NEED_MORE"
        if text[r] != "(":
            return None
        end_p, _ = _consume_balanced_group(text, r, "(", ")")
        if end_p is None:
            return "NEED_MORE"
        return end_p
    return None


def _skip_param_attrs_at(text: str, start: int) -> int | Literal["NEED_MORE"] | None:
    """Skip zero or more parameter/return/operand attributes starting at `start`."""
    n = len(text)
    p = start
    while True:
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return p
        if text[p] == '"':
            end_q = _consume_quoted_str(text, p)
            if end_q is None:
                return "NEED_MORE"
            p = end_q
            q = p
            while q < n and text[q].isspace():
                q += 1
            if q < n and text[q] == "=":
                r = q + 1
                while r < n and text[r].isspace():
                    r += 1
                if r >= n:
                    return "NEED_MORE"
                if text[r] != '"':
                    return None
                end_v = _consume_quoted_str(text, r)
                if end_v is None:
                    return "NEED_MORE"
                p = end_v
            continue
        m_pa = _PAREN_ATTR_PREFIX_RE.match(text[p:])
        if m_pa is not None:
            open_idx = p + m_pa.end() - 1
            end_p, _ = _consume_balanced_group(text, open_idx, "(", ")")
            if end_p is None:
                return "NEED_MORE"
            p = end_p
            continue
        m_al = _ALIGN_SPACE_ATTR_RE.match(text[p:])
        if m_al is not None:
            p += m_al.end()
            continue
        if re.fullmatch(r"(?:alignstack|align)\s*", text[p:]) is not None:
            return "NEED_MORE"
        m_kw = _INST_OPERAND_ATTR_PREFIX_RE.match(text[p:])
        if m_kw is not None:
            p += m_kw.end()
            continue
        return p


def _skip_call_trailing_modifiers_at(text: str, start: int) -> int | Literal["NEED_MORE"] | None:
    """Consume zero or more legal LLVM 20 call-site trailing attributes / `#N` / `[...]` bundles."""
    n = len(text)
    p = start
    while True:
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return p
        m_ag = re.match(r'^#\d+(?=$|[\s,()\[\]{}<>"%@!#])', text[p:])
        if m_ag is not None:
            p += m_ag.end()
            continue
        if text[p] == "[":
            end_ob, _ = _consume_balanced_group(text, p, "[", "]")
            if end_ob is None:
                return "NEED_MORE"
            p = end_ob
            continue
        m_cpa = _CALL_TRAILING_PAREN_ATTR_RE.match(text[p:])
        if m_cpa is not None:
            open_idx = p + m_cpa.end() - 1
            end_p, _ = _consume_balanced_group(text, open_idx, "(", ")")
            if end_p is None:
                return "NEED_MORE"
            p = end_p
            continue
        next_p = _skip_param_attrs_at(text, p)
        if next_p == "NEED_MORE" or next_p is None:
            return next_p
        if next_p > p:
            p = next_p
            continue
        m_ckw = _CALL_TRAILING_KW_ATTR_RE.match(text[p:])
        if m_ckw is not None:
            p += m_ckw.end()
            continue
        return p


def _consume_inst_metadata_at(text: str, start: int) -> int | Literal["NEED_MORE"] | None:
    """Consume zero or more trailing `, !<tag> [distinct] ![distinct] (<id>|{...}|Name(...))`."""
    n = len(text)
    p = start
    while True:
        q = p
        while q < n and text[q].isspace():
            q += 1
        if q >= n or text[q] != ",":
            return p
        r = q + 1
        while r < n and text[r].isspace():
            r += 1
        if r >= n:
            return "NEED_MORE"
        if text[r] != "!":
            return None
        m_tag = re.match(r"^!([A-Za-z_.$][A-Za-z0-9_.$-]*)", text[r:])
        if m_tag is None:
            return "NEED_MORE" if r + 1 >= n else None
        u = r + m_tag.end()
        while u < n and text[u].isspace():
            u += 1
        if u >= n:
            return "NEED_MORE"
        m_dist = re.match(r"^distinct(?=$|[\s!])", text[u:])
        if m_dist is not None:
            u += m_dist.end()
            while u < n and text[u].isspace():
                u += 1
            if u >= n:
                return "NEED_MORE"
        if text[u] != "!":
            return None
        v = u + 1
        while v < n and text[v].isspace():
            v += 1
        if v >= n:
            return "NEED_MORE"
        m_dist2 = re.match(r"^distinct(?=$|[\s{])", text[v:])
        if m_dist2 is not None:
            v += m_dist2.end()
            while v < n and text[v].isspace():
                v += 1
            if v >= n:
                return "NEED_MORE"
        if text[v] == "{":
            end_md, _ = _consume_balanced_group(text, v, "{", "}")
            if end_md is None:
                return "NEED_MORE"
            p = end_md
            continue
        m_id = re.match(r'^\d+(?=$|[\s,()\[\]{}<>"%@!#])', text[v:])
        if m_id is not None:
            p = v + m_id.end()
            continue
        m_sp = re.match(r"^[A-Za-z_.$][A-Za-z0-9_.$]*", text[v:])
        if m_sp is not None:
            w = v + m_sp.end()
            while w < n and text[w].isspace():
                w += 1
            if w >= n:
                return "NEED_MORE"
            if text[w] == "(":
                end_sp, _ = _consume_balanced_group(text, w, "(", ")")
                if end_sp is None:
                    return "NEED_MORE"
                p = end_sp
                continue
        return None


def _consume_label_ref_at(text: str, start: int) -> int | Literal["NEED_MORE"] | None:
    """Consume `%<label>` or `%"<label>"` starting at `start` (skipping leading whitespace)."""
    n = len(text)
    p = start
    while p < n and text[p].isspace():
        p += 1
    if p >= n:
        return "NEED_MORE"
    if text[p] != "%":
        return None
    if p + 1 >= n:
        return "NEED_MORE"
    if text[p + 1] == '"':
        end_lq = _consume_quoted_str(text, p + 1)
        return "NEED_MORE" if end_lq is None else end_lq
    m_lbl = re.match(r"^%[A-Za-z0-9_.$-]+", text[p:])
    if m_lbl is None:
        return None
    return p + m_lbl.end()


def _consume_kw_label_target_at(text: str, start: int) -> int | Literal["NEED_MORE"] | None:
    """Consume `label %<target>` starting at `start`."""
    n = len(text)
    p = start
    while p < n and text[p].isspace():
        p += 1
    if p >= n:
        return "NEED_MORE"
    m_l = re.match(r"^label(?=$|[\s%\"])", text[p:])
    if m_l is None:
        return None
    return _consume_label_ref_at(text, p + m_l.end())


def _consume_comma_at(text: str, start: int) -> int | Literal["NEED_MORE"] | None:
    n = len(text)
    p = start
    while p < n and text[p].isspace():
        p += 1
    if p >= n:
        return "NEED_MORE"
    if text[p] != ",":
        return None
    return p + 1


def _consume_typed_operand_at(
    text: str, start: int, *, allow_attrs: bool = True
) -> int | Literal["NEED_MORE"] | None:
    p: int | Literal["NEED_MORE"] | None = start
    if allow_attrs:
        p = _skip_param_attrs_at(text, p)
        if p == "NEED_MORE" or p is None:
            return p
    p = _consume_llvm_type_span(text, p)
    if p == "NEED_MORE" or p is None:
        return p
    if allow_attrs:
        p = _skip_param_attrs_at(text, p)
        if p == "NEED_MORE" or p is None:
            return p
    return _consume_llvm_value_token(text, p, allow_local_ssa=True)


def _consume_optional_syncscope_and_orderings(
    text: str, start: int, *, max_orderings: int = 1, require_ordering: bool = False
) -> int | Literal["NEED_MORE"] | None:
    n = len(text)
    p = start
    while p < n and text[p].isspace():
        p += 1
    if p < n:
        m_ss = re.match(r"^syncscope(?=$|[\s(])", text[p:])
        if m_ss is not None:
            q = p + m_ss.end()
            while q < n and text[q].isspace():
                q += 1
            if q >= n:
                return "NEED_MORE"
            if text[q] != "(":
                return None
            end_ss, _ = _consume_balanced_group(text, q, "(", ")")
            if end_ss is None:
                return "NEED_MORE"
            p = end_ss
            require_ordering = True
    consumed_ord = 0
    while consumed_ord < max_orderings:
        q = p
        while q < n and text[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE" if (require_ordering and consumed_ord == 0) else p
        m_ord = _ATOMIC_ORDERING_RE.match(text[q:])
        if m_ord is None:
            if require_ordering and consumed_ord == 0:
                return None
            break
        p = q + m_ord.end()
        consumed_ord += 1
    return p


def _consume_optional_comma_align_at(text: str, start: int) -> int | Literal["NEED_MORE"] | None:
    n = len(text)
    q = start
    while q < n and text[q].isspace():
        q += 1
    if q >= n or text[q] != ",":
        return start
    r = q + 1
    while r < n and text[r].isspace():
        r += 1
    if r >= n:
        return "NEED_MORE"
    if text[r] == "!":
        return start
    m_al = re.match(r"^align(?=$|\s)", text[r:])
    if m_al is None:
        return None
    u = r + m_al.end()
    while u < n and text[u].isspace():
        u += 1
    if u >= n:
        return "NEED_MORE"
    m_num = re.match(r'^\d+(?=$|[\s,()\[\]{}<>"%@!#])', text[u:])
    if m_num is None:
        return None
    return u + m_num.end()


def _consume_call_like_after_kw(
    text: str, start: int, op: str
) -> int | Literal["NEED_MORE"] | None:
    """Consume `call`/`invoke`/`callbr` operands and trailing clauses starting after `op`."""
    n = len(text)
    p = start
    while True:
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_fm = _FAST_MATH_OR_CC_RE.match(text[p:])
        if m_fm is not None:
            p += m_fm.end()
            continue
        if text[p:] == "cc":
            return "NEED_MORE"
        m_as = re.match(r"^addrspace(?=$|[\s(])", text[p:])
        if m_as is not None:
            q = p + m_as.end()
            while q < n and text[q].isspace():
                q += 1
            if q >= n:
                return "NEED_MORE"
            if text[q] != "(":
                return None
            end_as, _ = _consume_balanced_group(text, q, "(", ")")
            if end_as is None:
                return "NEED_MORE"
            p = end_as
            continue
        next_p = _skip_param_attrs_at(text, p)
        if next_p == "NEED_MORE" or next_p is None:
            return next_p
        if next_p > p:
            p = next_p
            continue
        break

    ty_end = _consume_llvm_type_span(text, p)
    if ty_end == "NEED_MORE" or ty_end is None:
        return ty_end
    p = ty_end
    while p < n and text[p].isspace():
        p += 1
    if p >= n:
        return "NEED_MORE"
    if text[p] == "(":
        end_sig, _ = _consume_balanced_group(text, p, "(", ")")
        if end_sig is None:
            return "NEED_MORE"
        p = end_sig
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
    m_as2 = re.match(r"^addrspace(?=$|[\s(])", text[p:])
    if m_as2 is not None:
        q = p + m_as2.end()
        while q < n and text[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        if text[q] != "(":
            return None
        end_as2, _ = _consume_balanced_group(text, q, "(", ")")
        if end_as2 is None:
            return "NEED_MORE"
        p = end_as2
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"

    # Consume `<callee>`
    m_asm = re.match(r"^asm(?=$|[\s\"])", text[p:])
    if m_asm is not None:
        p += m_asm.end()
        while True:
            while p < n and text[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_af = re.match(r"^(?:sideeffect|alignstack|inteldialect|unwind)(?=$|[\s\"])", text[p:])
            if m_af is not None:
                p += m_af.end()
                continue
            break
        if text[p] != '"':
            return None
        end_q1 = _consume_quoted_str(text, p)
        if end_q1 is None:
            return "NEED_MORE"
        c_pos = _consume_comma_at(text, end_q1)
        if c_pos == "NEED_MORE" or c_pos is None:
            return c_pos
        p = c_pos
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        if text[p] != '"':
            return None
        end_q2 = _consume_quoted_str(text, p)
        if end_q2 is None:
            return "NEED_MORE"
        p = end_q2
    elif text[p] in "@%":
        if p + 1 >= n:
            return None
        if text[p + 1] == '"':
            end_q = _consume_quoted_str(text, p + 1)
            if end_q is None:
                return "NEED_MORE"
            p = end_q
        else:
            m_sym = re.match(r"^[@%][^\s(]+", text[p:])
            if m_sym is None:
                return None
            p += m_sym.end()
    else:
        cal_end = _consume_llvm_value_token(text, p, allow_local_ssa=True)
        if cal_end == "NEED_MORE" or cal_end is None:
            return cal_end
        p = cal_end

    while p < n and text[p].isspace():
        p += 1
    if p >= n:
        return "NEED_MORE"
    if text[p] != "(":
        return None
    end_args, _ = _consume_balanced_group(text, p, "(", ")")
    if end_args is None:
        return "NEED_MORE"
    p = end_args

    mod_end = _skip_call_trailing_modifiers_at(text, p)
    if mod_end == "NEED_MORE" or mod_end is None:
        return mod_end
    p = mod_end

    if op == "invoke":
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_to = re.match(r"^to(?=$|[\s,(\[{<\"%@!#])", text[p:])
        if m_to is None:
            return None
        lbl1 = _consume_kw_label_target_at(text, p + m_to.end())
        if lbl1 == "NEED_MORE" or lbl1 is None:
            return lbl1
        p = lbl1
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_unw = re.match(r"^unwind(?=$|[\s,(\[{<\"%@!#])", text[p:])
        if m_unw is None:
            return None
        lbl2 = _consume_kw_label_target_at(text, p + m_unw.end())
        if lbl2 == "NEED_MORE" or lbl2 is None:
            return lbl2
        p = lbl2
    elif op == "callbr":
        while p < n and text[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_to = re.match(r"^to(?=$|[\s,(\[{<\"%@!#])", text[p:])
        if m_to is None:
            return None
        lbl1 = _consume_kw_label_target_at(text, p + m_to.end())
        if lbl1 == "NEED_MORE" or lbl1 is None:
            return lbl1
        p = lbl1
        q = p
        while q < n and text[q].isspace():
            q += 1
        if q < n and text[q] == "[":
            end_ind, _ = _consume_balanced_group(text, q, "[", "]")
            if end_ind is None:
                return "NEED_MORE"
            p = end_ind

    return _consume_inst_metadata_at(text, p)


def _consume_leading_llvm_inst(
    text: str, type_defs: dict[str, str] | None = None
) -> tuple[str, str] | Literal["NEED_MORE"] | None:
    """Consume exactly one LLVM 20 instruction/record (+ its `, !metadata`) from `text`.

    Returns `(single_inst_text, remaining_text)`, `"NEED_MORE"` if `text` ends mid-instruction,
    or `None` if `text` does not start with a valid LLVM 20 instruction.
    """
    _ = type_defs
    s = text.lstrip()
    if not s:
        return "", ""
    n = len(s)

    if s.startswith('"') and (
        _consume_quoted_str(s, 0) is None or re.fullmatch(r'"[^"]*"\s*', s, re.DOTALL) is not None
    ):
        return "NEED_MORE"
    if s.startswith('%"') and _consume_quoted_str(s, 1) is None:
        return "NEED_MORE"

    # LLVM 20 RemoveDIs debug record (`#dbg_value(...)`, `#dbg_declare(...)`, etc.)
    m_dbgr = re.match(r"^#dbg_(?:value|declare|assign|label)(?=$|[\s(])", s)
    if m_dbgr is not None:
        p = m_dbgr.end()
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        if s[p] != "(":
            return None
        end_d, _ = _consume_balanced_group(s, p, "(", ")")
        if end_d is None:
            return "NEED_MORE"
        end_md = _consume_inst_metadata_at(s, end_d)
        if end_md == "NEED_MORE" or end_md is None:
            return end_md
        return s[:end_md].strip(), s[end_md:].lstrip()

    has_lhs = False
    p = 0
    m_lhs = re.match(r'^(%(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*=\s*', s, re.DOTALL)
    if m_lhs is not None:
        has_lhs = True
        p = m_lhs.end()
        if p >= n:
            return "NEED_MORE"
    elif s.startswith("%") and re.fullmatch(r'%(?:"[^"]*"|[A-Za-z0-9_.$-]+)\s*', s, re.DOTALL):
        return "NEED_MORE"

    m_op = re.match(r"^[A-Za-z_.$][A-Za-z0-9_.$]*", s[p:])
    if m_op is None:
        return None
    op = m_op.group(0)
    p += m_op.end()
    if p < n and not (s[p].isspace() or s[p] in ',([{<"%@!#'):
        return None

    # Function-body `uselistorder <ty> <val>, { ... }` directive
    if not has_lhs and op == "uselistorder":
        op_end = _consume_typed_operand_at(s, p, allow_attrs=False)
        if op_end == "NEED_MORE" or op_end is None:
            return op_end
        c_end = _consume_comma_at(s, op_end)
        if c_end == "NEED_MORE" or c_end is None:
            return c_end
        q = c_end
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        if s[q] != "{":
            return None
        end_b, _ = _consume_balanced_group(s, q, "{", "}")
        if end_b is None:
            return "NEED_MORE"
        return s[:end_b].strip(), s[end_b:].lstrip()

    if op in ("musttail", "tail", "notail"):
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_c2 = re.match(r"^call(?=$|[\s,(\[{<\"%@!#])", s[p:])
        if m_c2 is None:
            return None
        p += m_c2.end()
        op = "call"

    end_pos: int | Literal["NEED_MORE"] | None = None

    if op in ("call", "invoke", "callbr"):
        end_pos = _consume_call_like_after_kw(s, p, op)
    elif op == "unreachable":
        if has_lhs:
            return None
        end_pos = _consume_inst_metadata_at(s, p)
    elif op == "ret":
        if has_lhs:
            return None
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_void = re.match(r"^void(?=$|[\s,()\[\]{}<>\"%@!#])", s[p:])
        if m_void is not None:
            end_pos = _consume_inst_metadata_at(s, p + m_void.end())
        else:
            v_end = _consume_typed_operand_at(s, p, allow_attrs=True)
            if v_end == "NEED_MORE" or v_end is None:
                return v_end
            end_pos = _consume_inst_metadata_at(s, v_end)
    elif op == "br":
        if has_lhs:
            return None
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        if re.match(r"^label(?=$|[\s%\"])", s[p:]) is not None:
            t_end = _consume_kw_label_target_at(s, p)
            if t_end == "NEED_MORE" or t_end is None:
                return t_end
            end_pos = _consume_inst_metadata_at(s, t_end)
        elif re.match(r"^i1(?=$|[\s,()\[\]{}<>\"%@!#-])", s[p:]) is not None:
            cond_end = _consume_llvm_value_token(s, p + 2, allow_local_ssa=True)
            if cond_end == "NEED_MORE" or cond_end is None:
                return cond_end
            c1 = _consume_comma_at(s, cond_end)
            if c1 == "NEED_MORE" or c1 is None:
                return c1
            t1 = _consume_kw_label_target_at(s, c1)
            if t1 == "NEED_MORE" or t1 is None:
                return t1
            c2 = _consume_comma_at(s, t1)
            if c2 == "NEED_MORE" or c2 is None:
                return c2
            t2 = _consume_kw_label_target_at(s, c2)
            if t2 == "NEED_MORE" or t2 is None:
                return t2
            end_pos = _consume_inst_metadata_at(s, t2)
        else:
            return None
    elif op == "switch":
        if has_lhs:
            return None
        v_end = _consume_typed_operand_at(s, p, allow_attrs=False)
        if v_end == "NEED_MORE" or v_end is None:
            return v_end
        c1 = _consume_comma_at(s, v_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        def_end = _consume_kw_label_target_at(s, c1)
        if def_end == "NEED_MORE" or def_end is None:
            return def_end
        q = def_end
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        if s[q] != "[":
            return None
        end_tbl, _ = _consume_balanced_group(s, q, "[", "]")
        if end_tbl is None:
            return "NEED_MORE"
        end_pos = _consume_inst_metadata_at(s, end_tbl)
    elif op == "indirectbr":
        if has_lhs:
            return None
        v_end = _consume_typed_operand_at(s, p, allow_attrs=False)
        if v_end == "NEED_MORE" or v_end is None:
            return v_end
        c1 = _consume_comma_at(s, v_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        q = c1
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        if s[q] != "[":
            return None
        end_tbl, _ = _consume_balanced_group(s, q, "[", "]")
        if end_tbl is None:
            return "NEED_MORE"
        end_pos = _consume_inst_metadata_at(s, end_tbl)
    elif op == "resume":
        if has_lhs:
            return None
        v_end = _consume_typed_operand_at(s, p, allow_attrs=False)
        if v_end == "NEED_MORE" or v_end is None:
            return v_end
        end_pos = _consume_inst_metadata_at(s, v_end)
    elif op == "catchswitch":
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_w = re.match(r"^within(?=$|[\s,(\[{<\"%@!#])", s[p:])
        if m_w is None:
            return None
        tok_end = _consume_llvm_value_token(s, p + m_w.end(), allow_local_ssa=True)
        if tok_end == "NEED_MORE" or tok_end is None:
            return tok_end
        q = tok_end
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        if s[q] != "[":
            return None
        end_h, _ = _consume_balanced_group(s, q, "[", "]")
        if end_h is None:
            return "NEED_MORE"
        q = end_h
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        m_unw = re.match(r"^unwind(?=$|[\s,(\[{<\"%@!#])", s[q:])
        if m_unw is None:
            return None
        q += m_unw.end()
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        m_tc = re.match(r"^to\s+caller(?=$|[\s,])", s[q:])
        if m_tc is not None:
            end_pos = _consume_inst_metadata_at(s, q + m_tc.end())
        elif re.match(r"^to\s*$", s[q:]) is not None:
            return "NEED_MORE"
        else:
            u_end = _consume_kw_label_target_at(s, q)
            if u_end == "NEED_MORE" or u_end is None:
                return u_end
            end_pos = _consume_inst_metadata_at(s, u_end)
    elif op == "catchret":
        if has_lhs:
            return None
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_fr = re.match(r"^from(?=$|[\s,(\[{<\"%@!#])", s[p:])
        if m_fr is None:
            return None
        tok_end = _consume_llvm_value_token(s, p + m_fr.end(), allow_local_ssa=True)
        if tok_end == "NEED_MORE" or tok_end is None:
            return tok_end
        q = tok_end
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        m_to = re.match(r"^to(?=$|[\s,(\[{<\"%@!#])", s[q:])
        if m_to is None:
            return None
        u_end = _consume_kw_label_target_at(s, q + m_to.end())
        if u_end == "NEED_MORE" or u_end is None:
            return u_end
        end_pos = _consume_inst_metadata_at(s, u_end)
    elif op == "cleanupret":
        if has_lhs:
            return None
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_fr = re.match(r"^from(?=$|[\s,(\[{<\"%@!#])", s[p:])
        if m_fr is None:
            return None
        tok_end = _consume_llvm_value_token(s, p + m_fr.end(), allow_local_ssa=True)
        if tok_end == "NEED_MORE" or tok_end is None:
            return tok_end
        q = tok_end
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        m_unw = re.match(r"^unwind(?=$|[\s,(\[{<\"%@!#])", s[q:])
        if m_unw is None:
            return None
        q += m_unw.end()
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        m_tc = re.match(r"^to\s+caller(?=$|[\s,])", s[q:])
        if m_tc is not None:
            end_pos = _consume_inst_metadata_at(s, q + m_tc.end())
        elif re.match(r"^to\s*$", s[q:]) is not None:
            return "NEED_MORE"
        else:
            u_end = _consume_kw_label_target_at(s, q)
            if u_end == "NEED_MORE" or u_end is None:
                return u_end
            end_pos = _consume_inst_metadata_at(s, u_end)
    elif op == "phi":
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_fl = _CONST_EXPR_FLAG_RE.match(s[p:])
            if m_fl is not None:
                p += m_fl.end()
                continue
            break
        ty_end = _consume_llvm_type_span(s, p)
        if ty_end == "NEED_MORE" or ty_end is None:
            return ty_end
        p = ty_end
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        if s[p] != "[":
            return None
        end_arm, _ = _consume_balanced_group(s, p, "[", "]")
        if end_arm is None:
            return "NEED_MORE"
        p = end_arm
        while True:
            q = p
            while q < n and s[q].isspace():
                q += 1
            if q >= n or s[q] != ",":
                break
            r = q + 1
            while r < n and s[r].isspace():
                r += 1
            if r >= n:
                return "NEED_MORE"
            if s[r] != "[":
                break
            end_arm2, _ = _consume_balanced_group(s, r, "[", "]")
            if end_arm2 is None:
                return "NEED_MORE"
            p = end_arm2
        end_pos = _consume_inst_metadata_at(s, p)
    elif op in _BINOP_OPS or op in _FP_BINOP_OPS:
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_fl = _CONST_EXPR_FLAG_RE.match(s[p:])
            if m_fl is not None:
                p += m_fl.end()
                continue
            break
        ty_end = _consume_llvm_type_span(s, p)
        if ty_end == "NEED_MORE" or ty_end is None:
            return ty_end
        lhs_end = _consume_llvm_value_token(s, ty_end, allow_local_ssa=True)
        if lhs_end == "NEED_MORE" or lhs_end is None:
            return lhs_end
        c1 = _consume_comma_at(s, lhs_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        rhs_end = _consume_llvm_value_token(s, c1, allow_local_ssa=True)
        if rhs_end == "NEED_MORE" or rhs_end is None:
            return rhs_end
        end_pos = _consume_inst_metadata_at(s, rhs_end)
    elif op in _UNARY_OPS:
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_fl = _CONST_EXPR_FLAG_RE.match(s[p:])
            if m_fl is not None:
                p += m_fl.end()
                continue
            break
        v_end = _consume_typed_operand_at(s, p, allow_attrs=False)
        if v_end == "NEED_MORE" or v_end is None:
            return v_end
        end_pos = _consume_inst_metadata_at(s, v_end)
    elif op in ("icmp", "fcmp"):
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_fl = _CONST_EXPR_FLAG_RE.match(s[p:])
            if m_fl is not None:
                p += m_fl.end()
                continue
            break
        m_pr = re.match(r"^[a-z]+(?=$|[\s,\[{<\"%@!#])", s[p:])
        if m_pr is None:
            return None
        ty_end = _consume_llvm_type_span(s, p + m_pr.end())
        if ty_end == "NEED_MORE" or ty_end is None:
            return ty_end
        lhs_end = _consume_llvm_value_token(s, ty_end, allow_local_ssa=True)
        if lhs_end == "NEED_MORE" or lhs_end is None:
            return lhs_end
        c1 = _consume_comma_at(s, lhs_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        rhs_end = _consume_llvm_value_token(s, c1, allow_local_ssa=True)
        if rhs_end == "NEED_MORE" or rhs_end is None:
            return rhs_end
        end_pos = _consume_inst_metadata_at(s, rhs_end)
    elif op == "select":
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_fl = _CONST_EXPR_FLAG_RE.match(s[p:])
            if m_fl is not None:
                p += m_fl.end()
                continue
            break
        o1 = _consume_typed_operand_at(s, p, allow_attrs=False)
        if o1 == "NEED_MORE" or o1 is None:
            return o1
        c1 = _consume_comma_at(s, o1)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        o2 = _consume_typed_operand_at(s, c1, allow_attrs=False)
        if o2 == "NEED_MORE" or o2 is None:
            return o2
        c2 = _consume_comma_at(s, o2)
        if c2 == "NEED_MORE" or c2 is None:
            return c2
        o3 = _consume_typed_operand_at(s, c2, allow_attrs=False)
        if o3 == "NEED_MORE" or o3 is None:
            return o3
        end_pos = _consume_inst_metadata_at(s, o3)
    elif op in _CAST_OPS or op in _FP_CAST_OPS:
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_fl = _CONST_EXPR_FLAG_RE.match(s[p:])
            if m_fl is not None:
                p += m_fl.end()
                continue
            break
        src_end = _consume_typed_operand_at(s, p, allow_attrs=False)
        if src_end == "NEED_MORE" or src_end is None:
            return src_end
        q = src_end
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        m_to = re.match(r"^to(?=$|[\s,(\[{<\"%@!#])", s[q:])
        if m_to is None:
            return None
        dst_end = _consume_llvm_type_span(s, q + m_to.end())
        if dst_end == "NEED_MORE" or dst_end is None:
            return dst_end
        end_pos = _consume_inst_metadata_at(s, dst_end)
    elif op in ("extractvalue", "insertvalue"):
        agg_end = _consume_typed_operand_at(s, p, allow_attrs=False)
        if agg_end == "NEED_MORE" or agg_end is None:
            return agg_end
        cur = agg_end
        if op == "insertvalue":
            c_el = _consume_comma_at(s, cur)
            if c_el == "NEED_MORE" or c_el is None:
                return c_el
            el_end = _consume_typed_operand_at(s, c_el, allow_attrs=False)
            if el_end == "NEED_MORE" or el_end is None:
                return el_end
            cur = el_end
        num_indices = 0
        while True:
            q = cur
            while q < n and s[q].isspace():
                q += 1
            if q >= n:
                if num_indices == 0:
                    return "NEED_MORE"
                break
            if s[q] != ",":
                if num_indices == 0:
                    return None
                break
            r = q + 1
            while r < n and s[r].isspace():
                r += 1
            if r >= n:
                return "NEED_MORE"
            if s[r] == "!" and num_indices > 0:
                break
            m_idx = re.match(r'^\d+(?=$|[\s,()\[\]{}<>"%@!#])', s[r:])
            if m_idx is None:
                return None
            cur = r + m_idx.end()
            num_indices += 1
        end_pos = _consume_inst_metadata_at(s, cur)
    elif op == "extractelement":
        o1 = _consume_typed_operand_at(s, p, allow_attrs=False)
        if o1 == "NEED_MORE" or o1 is None:
            return o1
        c1 = _consume_comma_at(s, o1)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        o2 = _consume_typed_operand_at(s, c1, allow_attrs=False)
        if o2 == "NEED_MORE" or o2 is None:
            return o2
        end_pos = _consume_inst_metadata_at(s, o2)
    elif op in ("insertelement", "shufflevector"):
        o1 = _consume_typed_operand_at(s, p, allow_attrs=False)
        if o1 == "NEED_MORE" or o1 is None:
            return o1
        c1 = _consume_comma_at(s, o1)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        o2 = _consume_typed_operand_at(s, c1, allow_attrs=False)
        if o2 == "NEED_MORE" or o2 is None:
            return o2
        c2 = _consume_comma_at(s, o2)
        if c2 == "NEED_MORE" or c2 is None:
            return c2
        o3 = _consume_typed_operand_at(s, c2, allow_attrs=False)
        if o3 == "NEED_MORE" or o3 is None:
            return o3
        end_pos = _consume_inst_metadata_at(s, o3)
    elif op == "getelementptr":
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_gf = re.match(r"^(?:inbounds|nuw|nusw)(?=$|[\s,(\[{<\"%@!#])", s[p:])
            if m_gf is not None:
                p += m_gf.end()
                continue
            break
        bty_end = _consume_llvm_type_span(s, p)
        if bty_end == "NEED_MORE" or bty_end is None:
            return bty_end
        c1 = _consume_comma_at(s, bty_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        ptr_end = _consume_typed_operand_at(s, c1, allow_attrs=False)
        if ptr_end == "NEED_MORE" or ptr_end is None:
            return ptr_end
        cur = ptr_end
        while True:
            q = cur
            while q < n and s[q].isspace():
                q += 1
            if q >= n or s[q] != ",":
                break
            r = q + 1
            while r < n and s[r].isspace():
                r += 1
            if r >= n:
                return "NEED_MORE"
            if s[r] == "!":
                break
            m_ir = re.match(r"^inrange(?=$|[\s(])", s[r:])
            if m_ir is not None:
                r += m_ir.end()
                while r < n and s[r].isspace():
                    r += 1
                if r >= n:
                    return "NEED_MORE"
                if s[r] == "(":
                    end_ir, _ = _consume_balanced_group(s, r, "(", ")")
                    if end_ir is None:
                        return "NEED_MORE"
                    r = end_ir
            idx_end = _consume_typed_operand_at(s, r, allow_attrs=False)
            if idx_end == "NEED_MORE" or idx_end is None:
                return idx_end
            cur = idx_end
        end_pos = _consume_inst_metadata_at(s, cur)
    elif op == "alloca":
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_ia = re.match(r"^inalloca(?=$|[\s,\[{<\"%@!#])", s[p:])
        if m_ia is not None:
            p += m_ia.end()
        ety_end = _consume_llvm_type_span(s, p)
        if ety_end == "NEED_MORE" or ety_end is None:
            return ety_end
        cur = ety_end
        while True:
            q = cur
            while q < n and s[q].isspace():
                q += 1
            if q >= n or s[q] != ",":
                break
            r = q + 1
            while r < n and s[r].isspace():
                r += 1
            if r >= n:
                return "NEED_MORE"
            if s[r] == "!":
                break
            m_al = re.match(r"^align(?=$|\s)", s[r:])
            if m_al is not None:
                u = r + m_al.end()
                while u < n and s[u].isspace():
                    u += 1
                if u >= n:
                    return "NEED_MORE"
                m_an = re.match(r'^\d+(?=$|[\s,()\[\]{}<>"%@!#])', s[u:])
                if m_an is None:
                    return None
                cur = u + m_an.end()
                continue
            m_as = re.match(r"^addrspace(?=$|[\s(])", s[r:])
            if m_as is not None:
                u = r + m_as.end()
                while u < n and s[u].isspace():
                    u += 1
                if u >= n:
                    return "NEED_MORE"
                if s[u] != "(":
                    return None
                end_as, _ = _consume_balanced_group(s, u, "(", ")")
                if end_as is None:
                    return "NEED_MORE"
                cur = end_as
                continue
            num_end = _consume_typed_operand_at(s, r, allow_attrs=False)
            if num_end == "NEED_MORE" or num_end is None:
                return num_end
            cur = num_end
        end_pos = _consume_inst_metadata_at(s, cur)
    elif op == "load":
        is_atomic = False
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_av = re.match(r"^(atomic|volatile)(?=$|[\s,(\[{<\"%@!#])", s[p:])
            if m_av is not None:
                if m_av.group(1) == "atomic":
                    is_atomic = True
                p += m_av.end()
                continue
            break
        vty_end = _consume_llvm_type_span(s, p)
        if vty_end == "NEED_MORE" or vty_end is None:
            return vty_end
        c1 = _consume_comma_at(s, vty_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        ptr_end = _consume_typed_operand_at(s, c1, allow_attrs=True)
        if ptr_end == "NEED_MORE" or ptr_end is None:
            return ptr_end
        ord_end = _consume_optional_syncscope_and_orderings(
            s, ptr_end, max_orderings=1, require_ordering=is_atomic
        )
        if ord_end == "NEED_MORE" or ord_end is None:
            return ord_end
        al_end = _consume_optional_comma_align_at(s, ord_end)
        if al_end == "NEED_MORE" or al_end is None:
            return al_end
        end_pos = _consume_inst_metadata_at(s, al_end)
    elif op == "store":
        if has_lhs:
            return None
        is_atomic = False
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_av = re.match(r"^(atomic|volatile)(?=$|[\s,(\[{<\"%@!#])", s[p:])
            if m_av is not None:
                if m_av.group(1) == "atomic":
                    is_atomic = True
                p += m_av.end()
                continue
            break
        val_end = _consume_typed_operand_at(s, p, allow_attrs=True)
        if val_end == "NEED_MORE" or val_end is None:
            return val_end
        c1 = _consume_comma_at(s, val_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        ptr_end = _consume_typed_operand_at(s, c1, allow_attrs=True)
        if ptr_end == "NEED_MORE" or ptr_end is None:
            return ptr_end
        ord_end = _consume_optional_syncscope_and_orderings(
            s, ptr_end, max_orderings=1, require_ordering=is_atomic
        )
        if ord_end == "NEED_MORE" or ord_end is None:
            return ord_end
        al_end = _consume_optional_comma_align_at(s, ord_end)
        if al_end == "NEED_MORE" or al_end is None:
            return al_end
        end_pos = _consume_inst_metadata_at(s, al_end)
    elif op == "fence":
        if has_lhs:
            return None
        ord_end = _consume_optional_syncscope_and_orderings(
            s, p, max_orderings=1, require_ordering=True
        )
        if ord_end == "NEED_MORE" or ord_end is None:
            return ord_end
        end_pos = _consume_inst_metadata_at(s, ord_end)
    elif op == "atomicrmw":
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_vol = re.match(r"^volatile(?=$|[\s,(\[{<\"%@!#])", s[p:])
        if m_vol is not None:
            p += m_vol.end()
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
        m_aop = re.match(r"^[a-z_]+(?=$|[\s,\[{<\"%@!#])", s[p:])
        if m_aop is None:
            return None
        ptr_end = _consume_typed_operand_at(s, p + m_aop.end(), allow_attrs=True)
        if ptr_end == "NEED_MORE" or ptr_end is None:
            return ptr_end
        c1 = _consume_comma_at(s, ptr_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        val_end = _consume_typed_operand_at(s, c1, allow_attrs=True)
        if val_end == "NEED_MORE" or val_end is None:
            return val_end
        ord_end = _consume_optional_syncscope_and_orderings(
            s, val_end, max_orderings=1, require_ordering=True
        )
        if ord_end == "NEED_MORE" or ord_end is None:
            return ord_end
        al_end = _consume_optional_comma_align_at(s, ord_end)
        if al_end == "NEED_MORE" or al_end is None:
            return al_end
        end_pos = _consume_inst_metadata_at(s, al_end)
    elif op == "cmpxchg":
        while True:
            while p < n and s[p].isspace():
                p += 1
            if p >= n:
                return "NEED_MORE"
            m_wv = re.match(r"^(?:weak|volatile)(?=$|[\s,(\[{<\"%@!#])", s[p:])
            if m_wv is not None:
                p += m_wv.end()
                continue
            break
        ptr_end = _consume_typed_operand_at(s, p, allow_attrs=True)
        if ptr_end == "NEED_MORE" or ptr_end is None:
            return ptr_end
        c1 = _consume_comma_at(s, ptr_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        cmp_end = _consume_typed_operand_at(s, c1, allow_attrs=True)
        if cmp_end == "NEED_MORE" or cmp_end is None:
            return cmp_end
        c2 = _consume_comma_at(s, cmp_end)
        if c2 == "NEED_MORE" or c2 is None:
            return c2
        new_end = _consume_typed_operand_at(s, c2, allow_attrs=True)
        if new_end == "NEED_MORE" or new_end is None:
            return new_end
        ord_end = _consume_optional_syncscope_and_orderings(
            s, new_end, max_orderings=2, require_ordering=True
        )
        if ord_end == "NEED_MORE" or ord_end is None:
            return ord_end
        al_end = _consume_optional_comma_align_at(s, ord_end)
        if al_end == "NEED_MORE" or al_end is None:
            return al_end
        end_pos = _consume_inst_metadata_at(s, al_end)
    elif op == "va_arg":
        vl_end = _consume_typed_operand_at(s, p, allow_attrs=False)
        if vl_end == "NEED_MORE" or vl_end is None:
            return vl_end
        c1 = _consume_comma_at(s, vl_end)
        if c1 == "NEED_MORE" or c1 is None:
            return c1
        aty_end = _consume_llvm_type_span(s, c1)
        if aty_end == "NEED_MORE" or aty_end is None:
            return aty_end
        end_pos = _consume_inst_metadata_at(s, aty_end)
    elif op == "landingpad":
        rty_end = _consume_llvm_type_span(s, p)
        if rty_end == "NEED_MORE" or rty_end is None:
            return rty_end
        cur = rty_end
        saw_clause = False
        while True:
            q = cur
            while q < n and s[q].isspace():
                q += 1
            if q >= n:
                if not saw_clause:
                    return "NEED_MORE"
                break
            m_cl = re.match(r"^(cleanup|catch|filter)(?=$|[\s,(\[{<\"%@!#])", s[q:])
            if m_cl is None:
                if not saw_clause:
                    return None
                break
            saw_clause = True
            if m_cl.group(1) == "cleanup":
                cur = q + m_cl.end()
            else:
                ce = _consume_typed_operand_at(s, q + m_cl.end(), allow_attrs=False)
                if ce == "NEED_MORE" or ce is None:
                    return ce
                cur = ce
        end_pos = _consume_inst_metadata_at(s, cur)
    elif op in ("catchpad", "cleanuppad"):
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return "NEED_MORE"
        m_w = re.match(r"^within(?=$|[\s,(\[{<\"%@!#])", s[p:])
        if m_w is None:
            return None
        tok_end = _consume_llvm_value_token(s, p + m_w.end(), allow_local_ssa=True)
        if tok_end == "NEED_MORE" or tok_end is None:
            return tok_end
        q = tok_end
        while q < n and s[q].isspace():
            q += 1
        if q >= n:
            return "NEED_MORE"
        if s[q] != "[":
            return None
        end_b, _ = _consume_balanced_group(s, q, "[", "]")
        if end_b is None:
            return "NEED_MORE"
        end_pos = _consume_inst_metadata_at(s, end_b)
    else:
        return None

    if end_pos == "NEED_MORE" or end_pos is None:
        return end_pos
    return s[:end_pos].strip(), s[end_pos:].lstrip()


def _normalize_block_label(quoted_inner: str | None, unquoted: str | None) -> str:
    if unquoted is not None:
        return unquoted
    assert quoted_inner is not None
    unescaped = _unescape_llvm_quoted(quoted_inner)
    if unescaped.isdigit() or unescaped.startswith(("__unlabeled_", '"')):
        return f'"{unescaped}"'
    return unescaped


_UNPARSED_TERM_RAW_RE = re.compile(
    r"^(?:__mover_ambiguous_val_id__\s+)?"
    r'(?:(?:%"[^"]*"|%[A-Za-z0-9_.$-]+)\s*=\s*)?'
    r"(?:(?:musttail|tail|notail)\s+)?(?:invoke|callbr)(?=$|[\s,(\[{<\"%@!#])"
    r"|^(?:__mover_ambiguous_val_id__\s+)?"
    r'(?:(?:%"[^"]*"|%[A-Za-z0-9_.$-]+)\s*=\s*)?'
    r"(?:br|ret|unreachable|switch|indirectbr|resume|catchswitch|catchret|cleanupret)"
    r"(?=$|[\s,(\[{<\"%@!#])"
)


def _block_is_terminated(blk: BasicBlock) -> bool:
    if blk.terminator is not None:
        return True
    return bool(
        blk.instructions
        and isinstance(blk.instructions[-1], UnknownInst)
        and _UNPARSED_TERM_RAW_RE.match(blk.instructions[-1].raw.strip()) is not None
    )


def _resolve_named_llvm_type(
    ty_str: str,
    type_defs: dict[str, str] | None = None,
    _seen: frozenset[str] = frozenset(),
) -> str | None:
    """Resolve chained named LLVM type aliases (`%T`), failing closed on unknown/opaque/cycles."""
    s = ty_str.strip()
    while s.startswith("%"):
        if not type_defs or s in _seen or s not in type_defs:
            return None
        _seen = _seen | {s}
        s = type_defs[s].strip()
        if not s or s == "opaque":
            return None
    return s


def _lookup_datalayout_ptr_size_align(
    addrspace: int, type_defs: dict[str, str] | None
) -> tuple[int, int]:
    if type_defs:
        for key in (f"__dl_ptr_{addrspace}__", "__dl_ptr_0__"):
            raw_dl = type_defs.get(key)
            if raw_dl is not None:
                sz_s, al_s = raw_dl.split(":", 1)
                return int(sz_s), int(al_s)
    return (8, 8)


def _llvm_type_size_and_align(
    ty_str: str,
    type_defs: dict[str, str] | None = None,
    _seen: frozenset[str] = frozenset(),
) -> tuple[int, int] | None:
    """Return `(byte_size, abi_align)` for LLVM scalar/array/vector/struct types, or None."""
    s = ty_str.strip()
    fixed: dict[str, tuple[int, int]] = {
        "i8": (1, 1),
        "i16": (2, 2),
        "half": (2, 2),
        "bfloat": (2, 2),
        "i32": (4, 4),
        "float": (4, 4),
        "i64": (8, 8),
        "double": (8, 8),
        "i128": (16, 16),
    }
    if s in fixed:
        return fixed[s]
    m_ptr = _PTR_ADDRSPACE_RE.match(s)
    if m_ptr is not None:
        addrspace = int(m_ptr.group(1)) if m_ptr.group(1) else 0
        return _lookup_datalayout_ptr_size_align(addrspace, type_defs)
    if s.startswith("%"):
        if not type_defs or s in _seen or s not in type_defs:
            return None
        resolved = type_defs[s].strip()
        if not resolved or resolved == "opaque":
            return None
        return _llvm_type_size_and_align(resolved, type_defs=type_defs, _seen=_seen | {s})
    if s.startswith("<{") and s.endswith("}>"):
        inner_str = s[2:-2].strip()
        if not inner_str:
            return (0, 1)
        total = 0
        for f_ty in _split_top_level(inner_str):
            f_res = _llvm_type_size_and_align(f_ty, type_defs=type_defs, _seen=_seen)
            if f_res is None:
                return None
            total += f_res[0]
        return (total, 1)
    if s.startswith("{") and s.endswith("}"):
        inner_str = s[1:-1].strip()
        if not inner_str:
            return (0, 1)
        cur = 0
        max_al = 1
        for f_ty in _split_top_level(inner_str):
            f_res = _llvm_type_size_and_align(f_ty, type_defs=type_defs, _seen=_seen)
            if f_res is None:
                return None
            f_sz, f_al = f_res
            cur = (cur + f_al - 1) & ~(f_al - 1)
            cur += f_sz
            if f_al > max_al:
                max_al = f_al
        total = (cur + max_al - 1) & ~(max_al - 1)
        return (total, max_al)
    if s.startswith("[") and s.endswith("]"):
        m_arr = re.match(r"^(\d+)\s*x\s*(.+)$", s[1:-1].strip())
        if m_arr is not None:
            count = int(m_arr.group(1))
            inner = _llvm_type_size_and_align(m_arr.group(2), type_defs=type_defs, _seen=_seen)
            if inner is not None:
                return (count * inner[0], inner[1])
        return None
    if s.startswith("<") and s.endswith(">"):
        m_vec = re.match(r"^(\d+)\s*x\s*(.+)$", s[1:-1].strip())
        if m_vec is not None:
            count = int(m_vec.group(1))
            inner = _llvm_type_size_and_align(m_vec.group(2), type_defs=type_defs, _seen=_seen)
            if inner is not None:
                vec_sz = count * inner[0]
                if vec_sz > 0 and (vec_sz & (vec_sz - 1)) == 0:
                    return (vec_sz, vec_sz)
        return None
    return None


def _llvm_struct_field_offset(
    ty_str: str,
    field_idx: int,
    type_defs: dict[str, str] | None = None,
) -> tuple[int, str] | None:
    """Return `(byte_offset, field_ty_str)` for struct/packed-struct field `field_idx`."""
    if field_idx < 0:
        return None
    resolved = _resolve_named_llvm_type(ty_str, type_defs=type_defs)
    if resolved is None:
        return None
    if resolved.startswith("<{") and resolved.endswith("}>"):
        inner_str = resolved[2:-2].strip()
        if not inner_str:
            return None
        fields = _split_top_level(inner_str)
        if field_idx >= len(fields):
            return None
        cur = 0
        for i in range(field_idx):
            f_res = _llvm_type_size_and_align(fields[i], type_defs=type_defs)
            if f_res is None:
                return None
            cur += f_res[0]
        return (cur, fields[field_idx].strip())
    if resolved.startswith("{") and resolved.endswith("}"):
        inner_str = resolved[1:-1].strip()
        if not inner_str:
            return None
        fields = _split_top_level(inner_str)
        if field_idx >= len(fields):
            return None
        cur = 0
        for i in range(field_idx + 1):
            f_res = _llvm_type_size_and_align(fields[i], type_defs=type_defs)
            if f_res is None:
                return None
            f_sz, f_al = f_res
            cur = (cur + f_al - 1) & ~(f_al - 1)
            if i == field_idx:
                return (cur, fields[i].strip())
            cur += f_sz
    return None


def _llvm_type_byte_size(ty_str: str, type_defs: dict[str, str] | None = None) -> int | None:
    """Return exact byte size of common LLVM scalar/array/vector/struct types for GEP."""
    res = _llvm_type_size_and_align(ty_str, type_defs=type_defs)
    return res[0] if res is not None else None


_ADDRSPACE_HEX_RE = re.compile(r"^_as(?:[0-9]+|_other)_hex_([0-9a-fA-F]*)$")


def _extract_axiom_reason(callee: str, base: str) -> str | None:
    """Decode `<base>[_as*]_hex_<hex>` (PTX-safe) or legacy `<base>::<reason>`."""
    if not callee.startswith(base):
        return None
    rest = callee[len(base) :]
    if rest.startswith("_hex_"):
        raw_hex = rest[5:]
        try:
            return bytes.fromhex(raw_hex).decode("utf-8")
        except ValueError:
            return raw_hex
    m = _ADDRSPACE_HEX_RE.match(rest)
    if m is not None:
        raw_hex = m.group(1)
        try:
            return bytes.fromhex(raw_hex).decode("utf-8")
        except ValueError:
            return raw_hex
    if rest.startswith("::"):
        return rest[2:]
    return None


_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

_ALL_LLVM_INST_OPCODES = (
    _BINOP_OPS
    | _FP_BINOP_OPS
    | _CAST_OPS
    | _FP_CAST_OPS
    | _UNARY_OPS
    | {
        "phi",
        "icmp",
        "fcmp",
        "select",
        "extractvalue",
        "insertvalue",
        "extractelement",
        "insertelement",
        "shufflevector",
        "getelementptr",
        "alloca",
        "load",
        "store",
        "fence",
        "atomicrmw",
        "cmpxchg",
        "va_arg",
        "landingpad",
        "catchpad",
        "cleanuppad",
        "call",
        "invoke",
        "callbr",
        "ret",
        "br",
        "switch",
        "indirectbr",
        "resume",
        "catchswitch",
        "catchret",
        "cleanupret",
        "unreachable",
    }
)

_CALL_NONPAREN_PREFIX_MOD_RE = re.compile(
    r"^(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|"
    r"fastcc|ccc|coldcc|cfguard_checkcc|webkit_jscc|anyregcc|ghccc|graalcc|"
    r"tailcc|swiftcc|swifttailcc|preserve_mostcc|preserve_allcc|preserve_nonecc|"
    r"cxx_fast_tlscc|ptx_kernel|ptx_device|spir_func|spir_kernel|intel_ocl_bicc|"
    r"x86_64_sysvcc|win64cc|x86_regcallcc|x86_stdcallcc|x86_fastcallcc|"
    r"x86_thiscallcc|x86_vectorcallcc|x86_intrcc|"
    r"arm_apcscc|arm_aapcscc|arm_aapcs_vfpcc|"
    r"aarch64_vector_pcs|aarch64_sve_vector_pcs|"
    r"aarch64_sme_preservemost_from_x[012]|"
    r"msp430_intrcc|avr_intrcc|avr_signalcc|"
    r"amdgpu_\w+|m68k_\w+|(?!riscv_vls_cc\s*\()riscv_\w+|"
    r"cc\s+\d+|"
    r"noext|noundef|zeroext|signext|inreg|noalias|nocapture|nonnull|"
    r"readonly|writeonly|readnone|nofree|returned|immarg|"
    r"nocreateundeforpoison|nneg|writable|dead_on_unwind|dead_on_return|"
    r"swiftself|swifterror|swiftasync|allocalign|allocptr|nest)(?=$|[\s,\[{<\"%@!#])"
)
_ARITH_NONPAREN_MOD_RE = re.compile(
    r"^(?:nuw|nsw|nusw|exact|disjoint|nneg|samesign|"
    r"fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)(?=$|[\s,\[{<\"%@!#])"
)
_ICMP_PRED_MOD_RE = re.compile(r"^(?:eq|ne|ugt|uge|ult|ule|sgt|sge|slt|sle)(?=$|[\s,\[{<\"%@!#])")
_FCMP_PRED_MOD_RE = re.compile(
    r"^(?:false|oeq|ogt|oge|olt|ole|one|ord|ueq|ugt|uge|ult|ule|une|uno|true)"
    r"(?=$|[\s,\[{<\"%@!#])"
)
_ATOMICRMW_OP_MOD_RE = re.compile(
    r"^(?:xchg|add|sub|and|nand|or|xor|max|min|umax|umin|"
    r"fadd|fsub|fmax|fmin|uinc_wrap|udec_wrap|usub_cond|usub_sat)"
    r"(?=$|[\s,\[{<\"%@!#])"
)


def _canonicalize_llvm_quote_body(body: str) -> str:
    """Encode raw newlines (`\\0A`/`\\0D`) and lone/trailing `\\` (`\\5C`) inside a `\"...\"` body
    while preserving 100% identical LLVM 20 `LLLexer::UnescapeLexed` decoding.
    """
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "\\":
            if i + 1 < n and body[i + 1] == "\\":
                out.append("\\5C" if i + 2 == n else "\\\\")
                i += 2
                continue
            if i + 2 < n and body[i + 1] in _HEX_CHARS and body[i + 2] in _HEX_CHARS:
                out.append(body[i : i + 3])
                i += 3
                continue
            out.append("\\5C")
            i += 1
            continue
        if ch == "\n":
            out.append("\\0A")
            i += 1
            continue
        if ch == "\r":
            out.append("\\0D")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _canonicalize_inst_text(raw_text: str) -> str:
    """Strip stateful comments, flatten multi-line quotes (`\\0A`) and unquoted newlines,
    and canonicalize trailing `\\` before closing `\"` to `\\5C`.
    """
    text = raw_text
    if ";" in text:
        in_q = False
        st_lines: list[str] = []
        for raw_ln in text.split("\n"):
            st_ln, in_q = _strip_llvm_comment_stateful(raw_ln, in_q)
            st_lines.append(st_ln)
        text = "\n".join(st_lines)
    if "\n" not in text and "\r" not in text and '\\"' not in text:
        return text.strip()
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        q_open = text.find('"', pos)
        if q_open == -1:
            out.append(re.sub(r"\s*[\r\n]+\s*", " ", text[pos:]))
            break
        if q_open > pos:
            out.append(re.sub(r"\s*[\r\n]+\s*", " ", text[pos:q_open]))
        q_close = text.find('"', q_open + 1)
        if q_close == -1:
            unclosed_tail = text[q_open + 1 :].replace("\r", "\\0D").replace("\n", "\\0A")
            out.append(f'"{unclosed_tail}')
            break
        canon_body = _canonicalize_llvm_quote_body(text[q_open + 1 : q_close])
        out.append(f'"{canon_body}"')
        pos = q_close + 1
    return "".join(out).strip()


def _normalize_leading_opcode_and_modifiers(rhs: str) -> str:
    """Insert canonical ASCII space between leading instruction opcodes / non-parenthesized
    prefix flags and immediately adjacent non-identifier LLLexer delimiters `[,(\\[{<\"%@!#]`.
    """
    s = rhs.lstrip()
    if not s:
        return s
    n = len(s)
    p = 0
    tokens: list[str] = []

    m_tm = re.match(r"^(musttail|tail|notail)(?=\s)", s)
    if m_tm is not None:
        tokens.append(m_tm.group(1))
        p = m_tm.end()
        while p < n and s[p].isspace():
            p += 1
        if p >= n:
            return " ".join(tokens)

    m_op = re.match(r"^([A-Za-z_.$][A-Za-z0-9_.$]*)(?=$|[\s,(\[{<\"%@!#])", s[p:])
    if m_op is None or m_op.group(1) not in _ALL_LLVM_INST_OPCODES:
        return rhs
    op = m_op.group(1)
    tokens.append(op)
    p += m_op.end()
    while p < n and s[p].isspace():
        p += 1
    if p >= n:
        return " ".join(tokens)

    if op in ("load", "store"):
        while p < n:
            m_av = re.match(r"^(atomic|volatile)(?=$|[\s,(\[{<\"%@!#])", s[p:])
            if m_av is None:
                break
            tokens.append(m_av.group(1))
            p += m_av.end()
            while p < n and s[p].isspace():
                p += 1
    elif op in ("call", "invoke", "callbr"):
        while p < n:
            m_cm = _CALL_NONPAREN_PREFIX_MOD_RE.match(s[p:])
            if m_cm is None:
                break
            tokens.append(re.sub(r"\s+", " ", m_cm.group(0)))
            p += m_cm.end()
            while p < n and s[p].isspace():
                p += 1
    elif op == "alloca":
        m_ia = re.match(r"^inalloca(?=$|[\s,\[{<\"%@!#])", s[p:])
        if m_ia is not None:
            tokens.append("inalloca")
            p += m_ia.end()
            while p < n and s[p].isspace():
                p += 1
    elif op == "atomicrmw":
        m_vol = re.match(r"^volatile(?=$|[\s,\[{<\"%@!#])", s[p:])
        if m_vol is not None:
            tokens.append("volatile")
            p += m_vol.end()
            while p < n and s[p].isspace():
                p += 1
        if p < n:
            m_aop = _ATOMICRMW_OP_MOD_RE.match(s[p:])
            if m_aop is not None:
                tokens.append(m_aop.group(0))
                p += m_aop.end()
                while p < n and s[p].isspace():
                    p += 1
    elif op == "cmpxchg":
        while p < n:
            m_wv = re.match(r"^(weak|volatile)(?=$|[\s,\[{<\"%@!#])", s[p:])
            if m_wv is None:
                break
            tokens.append(m_wv.group(1))
            p += m_wv.end()
            while p < n and s[p].isspace():
                p += 1
    elif op == "getelementptr":
        while p < n:
            m_gf = re.match(r"^(inbounds|nuw|nusw)(?=$|[\s,\[{<\"%@!#])", s[p:])
            if m_gf is None:
                break
            tokens.append(m_gf.group(1))
            p += m_gf.end()
            while p < n and s[p].isspace():
                p += 1
    elif op in ("icmp", "fcmp"):
        while p < n:
            m_af = _ARITH_NONPAREN_MOD_RE.match(s[p:])
            if m_af is None:
                break
            tokens.append(m_af.group(0))
            p += m_af.end()
            while p < n and s[p].isspace():
                p += 1
        if p < n:
            pred_re = _ICMP_PRED_MOD_RE if op == "icmp" else _FCMP_PRED_MOD_RE
            m_pr = pred_re.match(s[p:])
            if m_pr is not None:
                tokens.append(m_pr.group(0))
                p += m_pr.end()
                while p < n and s[p].isspace():
                    p += 1
    elif op in (
        _BINOP_OPS | _FP_BINOP_OPS | _CAST_OPS | _FP_CAST_OPS | _UNARY_OPS | {"phi", "select"}
    ):
        while p < n:
            m_af = _ARITH_NONPAREN_MOD_RE.match(s[p:])
            if m_af is None:
                break
            tokens.append(m_af.group(0))
            p += m_af.end()
            while p < n and s[p].isspace():
                p += 1
    elif op == "br":
        m_lbl_kw = re.match(r"^label(?=$|[\s%\"])", s[p:])
        if m_lbl_kw is not None:
            tokens.append("label")
            p += m_lbl_kw.end()
            while p < n and s[p].isspace():
                p += 1
    elif op in ("catchswitch", "catchpad", "cleanuppad"):
        m_w = re.match(r"^within(?=$|[\s,(\[{<\"%@!#])", s[p:])
        if m_w is not None:
            tokens.append("within")
            p += m_w.end()
            while p < n and s[p].isspace():
                p += 1
    elif op in ("catchret", "cleanupret"):
        m_fr = re.match(r"^from(?=$|[\s,(\[{<\"%@!#])", s[p:])
        if m_fr is not None:
            tokens.append("from")
            p += m_fr.end()
            while p < n and s[p].isspace():
                p += 1

    head = " ".join(tokens)
    tail = s[p:]
    return f"{head} {tail}" if tail else head


def _make_ambiguous_unknown_inst(
    cleaned: str,
    *,
    loc: SourceLoc | None,
    ir_line: int,
    env_types: dict[str, VIRType],
    next_val_id: list[int] | None,
) -> UnknownInst:
    dest: str | None = None
    rhs = cleaned
    m_assign = re.match(r'^(%(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*=\s*(.*)$', cleaned, re.DOTALL)
    if m_assign is not None and m_assign.group(1) != '%""':
        dest = normalize_local_ssa_name(m_assign.group(1))
        rhs = m_assign.group(2).strip()
        if next_val_id is not None:
            m_num_dest = re.fullmatch(r"%(\d+)", dest)
            if m_num_dest is not None:
                next_val_id[0] = max(next_val_id[0], int(m_num_dest.group(1)) + 1)
    else:
        if m_assign is not None:
            rhs = m_assign.group(2).strip()
        if next_val_id is not None and _UNNAMED_VALUE_OPCODE_RE.match(rhs) is not None:
            dest = f"%{next_val_id[0]}"
            next_val_id[0] += 1
    amb_raw = f"__mover_ambiguous_val_id__ {cleaned}"
    if dest is not None:
        env_types[dest] = OTHER_TYPE
        return UnknownInst(dest=dest, ty=OTHER_TYPE, raw=amb_raw, loc=loc, ir_line=ir_line)
    return UnknownInst(dest=None, ty=VOID_TYPE, raw=amb_raw, loc=loc, ir_line=ir_line)


def _parse_instruction(
    raw_line: str,
    dbg: _DebugTables,
    env_types: dict[str, VIRType],
    ir_line: int = 0,
    next_val_id: list[int] | None = None,
    type_defs: dict[str, str] | None = None,
) -> tuple[Instruction | None, BrTerm | CondBrTerm | RetTerm | UnreachableTerm | None]:
    canon_line = _canonicalize_inst_text(raw_line)
    cleaned, dbg_id = _extract_dbg_id(canon_line)
    loc = dbg.resolve_loc(dbg_id) if dbg_id is not None else None

    if not cleaned or cleaned.startswith(";"):
        return None, None

    single_inst_chk = _consume_leading_llvm_inst(cleaned, type_defs=type_defs)
    if not isinstance(single_inst_chk, tuple) or single_inst_chk[1] != "":
        return (
            _make_ambiguous_unknown_inst(
                cleaned,
                loc=loc,
                ir_line=ir_line,
                env_types=env_types,
                next_val_id=next_val_id,
            ),
            None,
        )
    if cleaned.startswith("#dbg_") or re.match(r"^uselistorder(?=$|\s)", cleaned) is not None:
        return None, None

    # --- Assignment vs void / unnamed-value instruction (+ leading opcode spacing) ---
    dest: str | None = None
    has_any_lhs = False
    lhs_token: str | None = None
    rhs = cleaned
    m_assign = re.match(r'^(%(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*=\s*(.+)$', cleaned)
    if m_assign:
        has_any_lhs = True
        raw_lhs = m_assign.group(1)
        rhs = _normalize_leading_opcode_and_modifiers(m_assign.group(2).strip())
        if raw_lhs == '%""':
            if next_val_id is not None and _UNNAMED_VALUE_OPCODE_RE.match(rhs) is not None:
                dest = f"%{next_val_id[0]}"
                next_val_id[0] += 1
                lhs_token = dest
        else:
            lhs_token = raw_lhs
            dest = normalize_local_ssa_name(raw_lhs)
            if next_val_id is not None:
                m_num_dest = re.fullmatch(r"%(\d+)", dest)
                if m_num_dest is not None:
                    next_val_id[0] = max(next_val_id[0], int(m_num_dest.group(1)) + 1)
    else:
        rhs = _normalize_leading_opcode_and_modifiers(cleaned)
        if next_val_id is not None and _UNNAMED_VALUE_OPCODE_RE.match(rhs) is not None:
            dest = f"%{next_val_id[0]}"
            next_val_id[0] += 1

    cleaned = f"{lhs_token} = {rhs}" if lhs_token is not None else rhs

    # --- Terminators ---
    if not has_any_lhs:
        if cleaned == "unreachable":
            return None, UnreachableTerm(loc=loc)

        if re.fullmatch(r"ret\s+void", cleaned) is not None:
            return None, RetTerm(val=None, loc=loc)

        m_ret = re.match(r"^ret(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", cleaned)
        if m_ret is not None:
            ty, rest = _consume_llvm_type(m_ret.group(1), type_defs=type_defs)
            return None, RetTerm(val=parse_operand(rest, ty), loc=loc)

        m_br = _BR_RE.fullmatch(cleaned)
        if m_br is not None:
            return None, BrTerm(
                target=_normalize_block_label(m_br.group(1), m_br.group(2)),
                loc=loc,
                ir_line=ir_line,
            )

        m_cbr = _CBR_RE.fullmatch(cleaned)
        if m_cbr is not None:
            return None, CondBrTerm(
                cond=parse_operand(m_cbr.group(1), I1_TYPE),
                true_target=_normalize_block_label(m_cbr.group(2), m_cbr.group(3)),
                false_target=_normalize_block_label(m_cbr.group(4), m_cbr.group(5)),
                loc=loc,
                ir_line=ir_line,
            )

    # --- PHI ---
    m_phi = re.match(r"^phi(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if dest is not None and m_phi is not None:
        phi_body = re.sub(
            r"^(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|nuw|nsw|exact|disjoint|nneg)"
            r"(?=$|[\s,(\[{<\"%@!#])\s*)+",
            "",
            m_phi.group(1),
        )
        ty, rest = _consume_llvm_type(phi_body, type_defs=type_defs)
        rest_s = rest.strip()
        if rest_s and not rest_s.endswith(","):
            arm_strs = _split_top_level(rest_s, ",")
            incoming: list[tuple[Operand, str]] = []
            phi_ok = len(arm_strs) >= 1
            for arm in arm_strs:
                arm_s = arm.strip()
                if not (arm_s.startswith("[") and arm_s.endswith("]")):
                    phi_ok = False
                    break
                inner_s = arm_s[1:-1].strip()
                if not inner_s or inner_s.endswith(","):
                    phi_ok = False
                    break
                parts = _split_top_level(inner_s, ",")
                if len(parts) != 2:
                    phi_ok = False
                    break
                val_str, pred_raw = parts[0].strip(), parts[1].strip()
                m_pred = _PHI_PRED_RE.fullmatch(pred_raw)
                if not val_str or m_pred is None:
                    phi_ok = False
                    break
                pred_lbl = _normalize_block_label(m_pred.group(1), m_pred.group(2))
                incoming.append((parse_operand(val_str, ty), pred_lbl))
            if phi_ok:
                env_types[dest] = ty
                return PhiInst(dest=dest, ty=ty, incoming=tuple(incoming), loc=loc), None

    # --- Binary ops ---
    m_op = re.match(r"^([a-z]+)(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if dest is not None and m_op and m_op.group(1) in _BINOP_OPS:
        op = m_op.group(1)
        rest = m_op.group(2)
        # Strip poison-generating flags: nuw, nsw, exact, disjoint
        rest = re.sub(r"^(?:(?:nuw|nsw|exact|disjoint)(?=$|[\s,(\[{<\"%@!#])\s*)+", "", rest)
        ty, rest = _consume_llvm_type(rest, type_defs=type_defs)
        parts = _split_top_level(rest)
        if len(parts) == 2 and ty.kind == "int":
            env_types[dest] = ty
            return (
                BinOpInst(
                    dest=dest,
                    op=op,
                    ty=ty,
                    lhs=parse_operand(parts[0], ty),
                    rhs=parse_operand(parts[1], ty),
                    loc=loc,
                    ir_line=ir_line,
                ),
                None,
            )

    # --- Floating-point binary ops (fadd, fsub, fmul, fdiv, frem) ---
    if dest is not None and m_op and m_op.group(1) in _FP_BINOP_OPS:
        op = m_op.group(1)
        fmf, rest = _extract_leading_fmf(m_op.group(2))
        ty, rest = _consume_llvm_type(rest, type_defs=type_defs)
        parts = _split_top_level(rest)
        if len(parts) == 2 and ty.kind == "float":
            env_types[dest] = ty
            return (
                FPBinOpInst(
                    dest=dest,
                    op=op,
                    ty=ty,
                    lhs=parse_operand(parts[0], ty),
                    rhs=parse_operand(parts[1], ty),
                    fast_math_flags=fmf,
                    loc=loc,
                    ir_line=ir_line,
                ),
                None,
            )

    # --- Floating-point unary op (fneg) ---
    if dest is not None and m_op and m_op.group(1) == "fneg":
        fmf, rest = _extract_leading_fmf(m_op.group(2))
        ty, rest = _consume_llvm_type(rest, type_defs=type_defs)
        val_str = rest.strip()
        if val_str and ty.kind == "float":
            env_types[dest] = ty
            return (
                FPUnaryInst(
                    dest=dest,
                    op="fneg",
                    ty=ty,
                    val=parse_operand(val_str, ty),
                    fast_math_flags=fmf,
                    loc=loc,
                    ir_line=ir_line,
                ),
                None,
            )

    # --- ICmp ---
    m_icmp = re.match(r"^icmp\s+(?:samesign\s+)?([a-z]+)(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if dest is not None and m_icmp is not None:
        pred = m_icmp.group(1)
        ty, rest = _consume_llvm_type(m_icmp.group(2), type_defs=type_defs)
        parts = _split_top_level(rest)
        if len(parts) == 2:
            env_types[dest] = I1_TYPE
            return (
                ICmpInst(
                    dest=dest,
                    pred=pred,
                    ty=ty,
                    lhs=parse_operand(parts[0], ty),
                    rhs=parse_operand(parts[1], ty),
                    loc=loc,
                ),
                None,
            )

    # --- FCmp ---
    m_fcmp = re.match(r"^fcmp(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if dest is not None and m_fcmp is not None:
        fmf, fcmp_rest = _extract_leading_fmf(m_fcmp.group(1))
        m_pred = re.match(r"^([a-z]+)(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", fcmp_rest)
        if m_pred is not None:
            pred = m_pred.group(1)
            ty, rest = _consume_llvm_type(m_pred.group(2), type_defs=type_defs)
            parts = _split_top_level(rest)
            if len(parts) == 2 and ty.kind == "float":
                env_types[dest] = I1_TYPE
                return (
                    FCmpInst(
                        dest=dest,
                        pred=pred,
                        ty=ty,
                        lhs=parse_operand(parts[0], ty),
                        rhs=parse_operand(parts[1], ty),
                        fast_math_flags=fmf,
                        loc=loc,
                        ir_line=ir_line,
                    ),
                    None,
                )

    # --- Select ---
    m_sel = re.match(r"^select(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if dest is not None and m_sel is not None:
        sel_body = re.sub(
            r"^(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)(?=$|[\s,(\[{<\"%@!#])\s*)+",
            "",
            m_sel.group(1),
        )
        parts = _split_top_level(sel_body)
        if len(parts) == 3:
            c_ty, c_rest = _consume_llvm_type(parts[0], type_defs=type_defs)
            t_ty, t_rest = _consume_llvm_type(parts[1], type_defs=type_defs)
            f_ty, f_rest = _consume_llvm_type(parts[2], type_defs=type_defs)
            env_types[dest] = t_ty
            return (
                SelectInst(
                    dest=dest,
                    ty=t_ty,
                    cond=parse_operand(c_rest, c_ty),
                    true_val=parse_operand(t_rest, t_ty),
                    false_val=parse_operand(f_rest, f_ty),
                    loc=loc,
                    ir_line=ir_line,
                ),
                None,
            )

    # --- Casts (int/ptr/float casts: zext/sext/trunc/.../sitofp/uitofp/fpext/fptrunc) ---
    if dest is not None and m_op and m_op.group(1) in (_CAST_OPS | _FP_CAST_OPS):
        op = m_op.group(1)
        rest = re.sub(r"^(?:(?:nneg|nuw|nsw)(?=$|[\s,(\[{<\"%@!#])\s*)+", "", m_op.group(2))
        src_ty, after_src = _consume_llvm_type(rest, type_defs=type_defs)
        cast_split = _split_top_level_to(after_src)
        if cast_split is not None:
            val_rest, dst_str = cast_split
            dst_ty, dst_trailing = _consume_llvm_type(dst_str, type_defs=type_defs)
            if not dst_trailing.strip() and (dst_ty.kind != "other" or bool(dst_ty.raw)):
                env_types[dest] = dst_ty
                return (
                    CastInst(
                        dest=dest,
                        op=op,
                        src_ty=src_ty,
                        dst_ty=dst_ty,
                        val=parse_operand(val_rest, src_ty),
                        loc=loc,
                        ir_line=ir_line,
                    ),
                    None,
                )

    # --- ExtractValue (e.g. Span length extraction `{ ptr, i64 }, 1`) ---
    m_ev = re.match(r"^extractvalue(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if dest is not None and m_ev is not None:
        agg_ty, rest = _consume_llvm_type(m_ev.group(1), type_defs=type_defs)
        parts = _split_top_level(rest)
        if len(parts) >= 2 and all(p.isdigit() for p in parts[1:]):
            agg_op = parse_operand(parts[0], agg_ty)
            indices = tuple(int(p) for p in parts[1:])
            field_ty = agg_ty
            for idx in indices:
                if field_ty.kind == "struct" and idx < len(field_ty.fields):
                    field_ty = field_ty.fields[idx]
                elif field_ty.kind == "other":
                    arr_ty = parse_fixed_array_raw(field_ty.raw)
                    if arr_ty is not None and idx < arr_ty[0]:
                        field_ty = parse_llvm_type(arr_ty[1], type_defs=type_defs)
                    else:
                        field_ty = OTHER_TYPE
                        break
                else:
                    field_ty = OTHER_TYPE
                    break
            env_types[dest] = field_ty
            return (
                ExtractValueInst(dest=dest, ty=field_ty, agg=agg_op, indices=indices, loc=loc),
                None,
            )

    # --- InsertValue (e.g. constructing a Span `{ ptr, i64 }`) ---
    m_iv = re.match(r"^insertvalue(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if dest is not None and m_iv is not None:
        agg_ty, rest = _consume_llvm_type(m_iv.group(1), type_defs=type_defs)
        parts = _split_top_level(rest)
        if len(parts) >= 3 and all(p.isdigit() for p in parts[2:]):
            agg_op = parse_operand(parts[0], agg_ty)
            val_ty, val_rest = _consume_llvm_type(parts[1], type_defs=type_defs)
            val_op = parse_operand(val_rest, val_ty)
            indices = tuple(int(p) for p in parts[2:])
            env_types[dest] = agg_ty
            return (
                InsertValueInst(
                    dest=dest,
                    agg_ty=agg_ty,
                    agg=agg_op,
                    val=val_op,
                    indices=indices,
                    loc=loc,
                ),
                None,
            )

    # --- GetElementPtr (`getelementptr [inbounds|nuw|nusw] <ty>, ptr %base, i64 %idx`) ---
    m_gep = re.match(r"^getelementptr(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if dest is not None and m_gep is not None:
        gep_rest = re.sub(
            r"^(?:(?:inbounds|nuw|nusw)(?=$|[\s,(\[{<\"%@!#])\s*)+", "", m_gep.group(1).strip()
        )
        parts = _split_top_level(gep_rest)
        if len(parts) == 3:
            elem_bytes = _llvm_type_byte_size(parts[0], type_defs=type_defs)
            base_ty, base_rest = _consume_llvm_type(parts[1], type_defs=type_defs)
            idx_ty, idx_rest = _consume_llvm_type(parts[2], type_defs=type_defs)
            if elem_bytes is not None and base_ty.kind == "ptr" and idx_ty.kind == "int":
                env_types[dest] = base_ty
                return (
                    GepInst(
                        dest=dest,
                        base=parse_operand(base_rest, base_ty),
                        elem_bytes=elem_bytes,
                        index=parse_operand(idx_rest, idx_ty),
                        loc=loc,
                    ),
                    None,
                )
        elif len(parts) >= 4:
            base_ty, base_rest = _consume_llvm_type(parts[1], type_defs=type_defs)
            base_sz = _llvm_type_byte_size(parts[0], type_defs=type_defs)
            if base_ty.kind == "ptr" and base_sz is not None:
                idx_ops: list[Operand] = []
                idx_ok = True
                for raw_idx in parts[2:]:
                    i_ty, i_rest = _consume_llvm_type(raw_idx, type_defs=type_defs)
                    if i_ty.kind != "int":
                        idx_ok = False
                        break
                    idx_ops.append(parse_operand(i_rest, i_ty))
                if idx_ok and idx_ops:
                    all_const = all(op.const_int is not None for op in idx_ops)
                    prefix_const_last_dyn = (
                        not all_const
                        and idx_ops[-1].const_int is None
                        and all(op.const_int is not None for op in idx_ops[:-1])
                    )
                    if all_const or prefix_const_last_dyn:
                        walk_ops = idx_ops if all_const else idx_ops[:-1]
                        assert walk_ops[0].const_int is not None
                        byte_offset = walk_ops[0].const_int * base_sz
                        cur_ty = parts[0].strip()
                        walk_ok = True
                        for op_m in walk_ops[1:]:
                            assert op_m.const_int is not None
                            idx_val = op_m.const_int
                            resolved = _resolve_named_llvm_type(cur_ty, type_defs=type_defs)
                            if resolved is None:
                                walk_ok = False
                                break
                            if (resolved.startswith("{") and resolved.endswith("}")) or (
                                resolved.startswith("<{") and resolved.endswith("}>")
                            ):
                                f_info = _llvm_struct_field_offset(
                                    resolved, idx_val, type_defs=type_defs
                                )
                                if f_info is None:
                                    walk_ok = False
                                    break
                                f_off, cur_ty = f_info
                                byte_offset += f_off
                            elif (resolved.startswith("[") and resolved.endswith("]")) or (
                                resolved.startswith("<") and resolved.endswith(">")
                            ):
                                m_seq = re.match(r"^(\d+)\s*x\s*(.+)$", resolved[1:-1].strip())
                                if m_seq is None:
                                    walk_ok = False
                                    break
                                elem_ty = m_seq.group(2).strip()
                                elem_sz = _llvm_type_byte_size(elem_ty, type_defs=type_defs)
                                if elem_sz is None:
                                    walk_ok = False
                                    break
                                byte_offset += idx_val * elem_sz
                                cur_ty = elem_ty
                            else:
                                walk_ok = False
                                break
                        if walk_ok and all_const:
                            env_types[dest] = base_ty
                            return (
                                GepInst(
                                    dest=dest,
                                    base=parse_operand(base_rest, base_ty),
                                    elem_bytes=1,
                                    index=Operand(
                                        const_int=byte_offset,
                                        ty=VIRType(kind="int", bits=64, raw="i64"),
                                    ),
                                    loc=loc,
                                ),
                                None,
                            )
                        if walk_ok and prefix_const_last_dyn and byte_offset == 0:
                            resolved = _resolve_named_llvm_type(cur_ty, type_defs=type_defs)
                            if resolved is not None and (
                                (resolved.startswith("[") and resolved.endswith("]"))
                                or (
                                    resolved.startswith("<")
                                    and resolved.endswith(">")
                                    and not resolved.startswith("<{")
                                )
                            ):
                                m_seq = re.match(r"^(\d+)\s*x\s*(.+)$", resolved[1:-1].strip())
                                if m_seq is not None:
                                    elem_sz = _llvm_type_byte_size(
                                        m_seq.group(2).strip(), type_defs=type_defs
                                    )
                                    if elem_sz is not None:
                                        env_types[dest] = base_ty
                                        return (
                                            GepInst(
                                                dest=dest,
                                                base=parse_operand(base_rest, base_ty),
                                                elem_bytes=elem_sz,
                                                index=idx_ops[-1],
                                                loc=loc,
                                            ),
                                            None,
                                        )

    # --- Invoke / CallBr terminators (NextValID sync + fail-closed UnknownInst) ---
    m_inv_cbr = re.match(r"^(?:invoke|callbr)(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs)
    if m_inv_cbr is not None:
        inv_head = _parse_call_head(m_inv_cbr.group(1), type_defs=type_defs)
        if inv_head is None:
            amb_raw = f"__mover_ambiguous_val_id__ {cleaned}"
            if dest is None:
                return (
                    UnknownInst(
                        dest=None,
                        ty=VOID_TYPE,
                        raw=amb_raw,
                        loc=loc,
                        ir_line=ir_line,
                    ),
                    None,
                )
            env_types[dest] = OTHER_TYPE
            return UnknownInst(
                dest=dest, ty=OTHER_TYPE, raw=amb_raw, loc=loc, ir_line=ir_line
            ), None
        inv_ret_ty, _ = inv_head
        if dest is None and next_val_id is not None and inv_ret_ty.kind != "void":
            dest = f"%{next_val_id[0]}"
            next_val_id[0] += 1
            if has_any_lhs and lhs_token is None:
                cleaned = f"{dest} = {rhs}"
        if dest is not None:
            env_types[dest] = inv_ret_ty
            return UnknownInst(
                dest=dest, ty=inv_ret_ty, raw=cleaned, loc=loc, ir_line=ir_line
            ), None
        return UnknownInst(dest=None, ty=VOID_TYPE, raw=cleaned, loc=loc, ir_line=ir_line), None

    # --- Calls (mover markers, recognized LLVM intrinsics, or user calls) ---
    call_fallback_ty: VIRType | None = None
    m_call = re.match(
        r"^(?:(?:musttail|tail|notail)(?=$|[\s\"])\s*)?call(?=$|[\s,(\[{<\"%@!#])\s*(.+)$", rhs
    )
    if m_call:
        call_head = _parse_call_head(m_call.group(1), type_defs=type_defs)
        if call_head is None:
            amb_raw = f"__mover_ambiguous_val_id__ {cleaned}"
            if dest is None:
                return (
                    UnknownInst(
                        dest=None,
                        ty=VOID_TYPE,
                        raw=amb_raw,
                        loc=loc,
                        ir_line=ir_line,
                    ),
                    None,
                )
            env_types[dest] = OTHER_TYPE
            return (
                UnknownInst(
                    dest=dest,
                    ty=OTHER_TYPE,
                    raw=amb_raw,
                    loc=loc,
                    ir_line=ir_line,
                ),
                None,
            )
        else:
            ret_ty, rest = call_head
            call_fallback_ty = ret_ty
            if dest is None and next_val_id is not None and ret_ty.kind != "void":
                dest = f"%{next_val_id[0]}"
                next_val_id[0] += 1
                if has_any_lhs and lhs_token is None:
                    cleaned = f"{dest} = {rhs}"
            # Callee name is `@name` or `@"quoted name"` followed by balanced `(...)`
            m_callee_head = re.match(r'^(@(?:"[^"]*"|[^\s(]+))\s*\(', rest)
            args_consumed = (
                _consume_leading_parens(rest[m_callee_head.end() - 1 :])
                if m_callee_head is not None
                else None
            )
            if m_callee_head is not None and args_consumed is not None:
                callee = _extract_callee_name(m_callee_head.group(1))
                args_str, _trailing_call_attrs = args_consumed
                args = _parse_call_args(args_str, type_defs=type_defs)

                # 1) Mover contract markers
                if callee == "__mover_divergent" and len(args) == 1:
                    return DivergentMarkInst(val=args[0], loc=loc, ir_line=ir_line), None
                if callee == "__mover_requires" and len(args) == 1:
                    return ContractInst(
                        kind="requires", cond=args[0], loc=loc, ir_line=ir_line
                    ), None
                if callee == "__mover_ensures" and len(args) == 1:
                    return ContractInst(
                        kind="ensures", cond=args[0], loc=loc, ir_line=ir_line
                    ), None
                if callee in ("__mover_prove", "__mover_prove_noassume") and len(args) == 1:
                    return (
                        ContractInst(
                            kind="prove",
                            cond=args[0],
                            loc=loc,
                            ir_line=ir_line,
                            emits_assume=(callee == "__mover_prove"),
                        ),
                        None,
                    )
                if callee == "__mover_invariant" and len(args) == 1:
                    return (
                        ContractInst(kind="invariant", cond=args[0], loc=loc, ir_line=ir_line),
                        None,
                    )
                if callee == "__mover_unreachable" and len(args) == 0:
                    return (
                        ContractInst(
                            kind="unreachable",
                            cond=Operand(const_int=0, ty=I1_TYPE),
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                axiom_reason = _extract_axiom_reason(callee, "__mover_axiom")
                if axiom_reason is not None and len(args) == 1:
                    return (
                        ContractInst(
                            kind="axiom",
                            cond=args[0],
                            reason=axiom_reason,
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )

                # 1b) Mover pointer contract markers (aligned/nonnull/disjoint/bank_conflict_free)
                if (
                    (
                        callee == "__mover_requires_aligned"
                        or callee.startswith("__mover_requires_aligned_as")
                    )
                    and len(args) == 2
                    and args[1].const_int
                ):
                    return (
                        PtrContractInst(
                            kind="requires_aligned",
                            ptr_a=args[0],
                            align=args[1].const_int,
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                if (
                    (
                        callee == "__mover_prove_aligned"
                        or callee.startswith("__mover_prove_aligned_as")
                        or callee == "__mover_prove_aligned_noassume"
                        or callee.startswith("__mover_prove_aligned_noassume_as")
                    )
                    and len(args) == 2
                    and args[1].const_int
                ):
                    return (
                        PtrContractInst(
                            kind="prove_aligned",
                            ptr_a=args[0],
                            align=args[1].const_int,
                            loc=loc,
                            ir_line=ir_line,
                            emits_assume=not callee.startswith("__mover_prove_aligned_noassume"),
                        ),
                        None,
                    )
                if (
                    (
                        callee == "__mover_ensures_aligned"
                        or callee.startswith("__mover_ensures_aligned_as")
                    )
                    and len(args) == 2
                    and args[1].const_int
                ):
                    return (
                        PtrContractInst(
                            kind="ensures_aligned",
                            ptr_a=args[0],
                            align=args[1].const_int,
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                align_reason = _extract_axiom_reason(callee, "__mover_axiom_aligned")
                if align_reason is not None and len(args) == 2 and args[1].const_int:
                    return (
                        PtrContractInst(
                            kind="axiom_aligned",
                            ptr_a=args[0],
                            align=args[1].const_int,
                            reason=align_reason,
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                if callee == "__mover_requires_nonnull" and len(args) == 1:
                    return (
                        PtrContractInst(
                            kind="requires_nonnull", ptr_a=args[0], loc=loc, ir_line=ir_line
                        ),
                        None,
                    )
                if callee == "__mover_prove_nonnull" and len(args) == 1:
                    return (
                        PtrContractInst(
                            kind="prove_nonnull", ptr_a=args[0], loc=loc, ir_line=ir_line
                        ),
                        None,
                    )
                nonnull_reason = _extract_axiom_reason(callee, "__mover_axiom_nonnull")
                if nonnull_reason is not None and len(args) == 1:
                    return (
                        PtrContractInst(
                            kind="axiom_nonnull",
                            ptr_a=args[0],
                            reason=nonnull_reason,
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                if callee == "__mover_requires_disjoint" and len(args) == 2:
                    return (
                        PtrContractInst(
                            kind="requires_disjoint",
                            ptr_a=args[0],
                            ptr_b=args[1],
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                if callee == "__mover_prove_disjoint" and len(args) == 2:
                    return (
                        PtrContractInst(
                            kind="prove_disjoint",
                            ptr_a=args[0],
                            ptr_b=args[1],
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                if (
                    callee == "__mover_ensures_disjoint"
                    or callee.startswith("__mover_ensures_disjoint_as")
                ) and len(args) == 2:
                    return (
                        PtrContractInst(
                            kind="ensures_disjoint",
                            ptr_a=args[0],
                            ptr_b=args[1],
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                disjoint_reason = _extract_axiom_reason(callee, "__mover_axiom_disjoint")
                if disjoint_reason is not None and len(args) == 2:
                    return (
                        PtrContractInst(
                            kind="axiom_disjoint",
                            ptr_a=args[0],
                            ptr_b=args[1],
                            reason=disjoint_reason,
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                if (
                    (
                        callee == "__mover_requires_disjoint_slices"
                        or callee.startswith("__mover_requires_disjoint_slices_as")
                        or callee == "__mover_prove_disjoint_slices"
                        or callee.startswith("__mover_prove_disjoint_slices_as")
                    )
                    and len(args) == 6
                    and args[2].const_int is not None
                    and args[5].const_int is not None
                ):
                    kind_lit: Literal["requires_disjoint_slices", "prove_disjoint_slices"] = (
                        "requires_disjoint_slices"
                        if callee.startswith("__mover_requires_disjoint_slices")
                        else "prove_disjoint_slices"
                    )
                    return (
                        PtrContractInst(
                            kind=kind_lit,
                            ptr_a=args[0],
                            len_a=args[1],
                            elem_bytes_a=args[2].const_int,
                            ptr_b=args[3],
                            len_b=args[4],
                            elem_bytes_b=args[5].const_int,
                            loc=loc,
                            ir_line=ir_line,
                        ),
                        None,
                    )
                if (
                    (
                        callee == "__mover_prove_bank_conflict_free"
                        or callee.startswith("__mover_prove_bank_conflict_free_as")
                    )
                    and len(args) == 4
                    and args[1].const_int is not None
                    and args[2].const_int is not None
                    and args[3].const_int is not None
                ):
                    return (
                        PtrContractInst(
                            kind="prove_bank_conflict_free",
                            ptr_a=args[0],
                            access_bytes=args[1].const_int,
                            num_banks=args[2].const_int,
                            warp_size=args[3].const_int,
                            loc=loc,
                            ir_line=ir_line,
                            emits_assume=False,
                        ),
                        None,
                    )
                if callee == "__mover_prove_race_free" and len(args) == 0:
                    return (
                        PtrContractInst(
                            kind="prove_race_free",
                            ptr_a=Operand(const_int=0, ty=I1_TYPE),
                            loc=loc,
                            ir_line=ir_line,
                            emits_assume=False,
                        ),
                        None,
                    )
                if callee.startswith("__mover_prove_mma_fragment_layout__") and len(args) == 4:
                    suffix = callee[len("__mover_prove_mma_fragment_layout__") :]
                    parts = suffix.split("__", 1)
                    if len(parts) == 2 and parts[0] and parts[1]:
                        return (
                            PtrContractInst(
                                kind="prove_mma_fragment_layout",
                                ptr_a=args[0],
                                ptr_b=args[1],
                                len_a=args[2],
                                len_b=args[3],
                                reason=f"{parts[0]}__{parts[1]}",
                                loc=loc,
                                ir_line=ir_line,
                                emits_assume=False,
                            ),
                            None,
                        )
                if (
                    (
                        callee == "__mover_prove_tma_swizzle_box"
                        or callee.startswith("__mover_prove_tma_swizzle_box_as")
                    )
                    and len(args) == 5
                    and args[1].const_int is not None
                ):
                    return (
                        PtrContractInst(
                            kind="prove_tma_swizzle_box",
                            ptr_a=args[0],
                            align=args[1].const_int,
                            len_a=args[2],
                            len_b=args[3],
                            ptr_b=args[4],
                            loc=loc,
                            ir_line=ir_line,
                            emits_assume=False,
                        ),
                        None,
                    )

                # 1c) Mover floating-point contract markers (isfinite / positive / nonneg)
                if len(args) == 1:
                    fp_direct_map: dict[
                        str,
                        tuple[
                            Literal[
                                "requires_isfinite",
                                "prove_isfinite",
                                "ensures_isfinite",
                                "requires_positive",
                                "prove_positive",
                                "ensures_positive",
                                "requires_nonneg",
                                "prove_nonneg",
                                "ensures_nonneg",
                            ],
                            bool,
                        ],
                    ] = {
                        "__mover_requires_isfinite": ("requires_isfinite", False),
                        "__mover_requires_isfinite_ptr": ("requires_isfinite", True),
                        "__mover_prove_isfinite": ("prove_isfinite", False),
                        "__mover_prove_isfinite_ptr": ("prove_isfinite", True),
                        "__mover_ensures_isfinite": ("ensures_isfinite", False),
                        "__mover_ensures_isfinite_ptr": ("ensures_isfinite", True),
                        "__mover_requires_positive": ("requires_positive", False),
                        "__mover_requires_positive_ptr": ("requires_positive", True),
                        "__mover_prove_positive": ("prove_positive", False),
                        "__mover_prove_positive_ptr": ("prove_positive", True),
                        "__mover_ensures_positive": ("ensures_positive", False),
                        "__mover_ensures_positive_ptr": ("ensures_positive", True),
                        "__mover_requires_nonneg": ("requires_nonneg", False),
                        "__mover_requires_nonneg_ptr": ("requires_nonneg", True),
                        "__mover_prove_nonneg": ("prove_nonneg", False),
                        "__mover_prove_nonneg_ptr": ("prove_nonneg", True),
                        "__mover_ensures_nonneg": ("ensures_nonneg", False),
                        "__mover_ensures_nonneg_ptr": ("ensures_nonneg", True),
                    }
                    fp_elem_ty: str | None = None
                    if "::" not in callee:
                        m_fp_sfx = _FP_SIMD_SUFFIX_RE.search(callee)
                        if m_fp_sfx is not None:
                            raw_sfx = m_fp_sfx.group(0)
                            # `raw_sfx` has form `__<dtype>_<width>`
                            dt_name = raw_sfx[2:].rsplit("_", 1)[0]
                            fp_elem_ty = {
                                "float16": "half",
                                "bfloat16": "bfloat",
                                "float32": "float",
                                "float64": "double",
                            }.get(dt_name, f"dtype:{dt_name}")
                    fp_callee = _FP_SIMD_SUFFIX_RE.sub("", callee) if "::" not in callee else callee
                    fp_direct_callee = _FP_ADDRSPACE_SUFFIX_RE.sub("", fp_callee)
                    if fp_direct_callee in fp_direct_map:
                        fp_kind, is_ptr = fp_direct_map[fp_direct_callee]
                        return (
                            FPContractInst(
                                kind=fp_kind,
                                val=args[0],
                                is_ptr_elems=is_ptr,
                                loc=loc,
                                ir_line=ir_line,
                                ptr_elem_ty=fp_elem_ty if is_ptr else None,
                            ),
                            None,
                        )
                    fp_axiom_specs: tuple[
                        tuple[
                            str,
                            Literal["axiom_isfinite", "axiom_positive", "axiom_nonneg"],
                            bool,
                        ],
                        ...,
                    ] = (
                        ("__mover_axiom_isfinite_ptr", "axiom_isfinite", True),
                        ("__mover_axiom_isfinite", "axiom_isfinite", False),
                        ("__mover_axiom_positive_ptr", "axiom_positive", True),
                        ("__mover_axiom_positive", "axiom_positive", False),
                        ("__mover_axiom_nonneg_ptr", "axiom_nonneg", True),
                        ("__mover_axiom_nonneg", "axiom_nonneg", False),
                    )
                    for fp_prefix, fp_ax_kind, fp_is_ptr in fp_axiom_specs:
                        fp_reason = _extract_axiom_reason(fp_callee, fp_prefix)
                        if fp_reason is not None:
                            return (
                                FPContractInst(
                                    kind=fp_ax_kind,
                                    val=args[0],
                                    is_ptr_elems=fp_is_ptr,
                                    reason=fp_reason,
                                    loc=loc,
                                    ir_line=ir_line,
                                    ptr_elem_ty=fp_elem_ty if fp_is_ptr else None,
                                ),
                                None,
                            )

                # 2) Recognized LLVM scalar/FP intrinsics
                if dest is not None:
                    for prefix, intr_name in _INTRINSIC_PREFIXES.items():
                        if callee.startswith(prefix):
                            if ".ftz." in callee and intr_name in (
                                "fp_rsqrt",
                                "fp_sqrt",
                                "fp_fma",
                                "fp_fabs",
                                "fp_maxnum",
                                "fp_minnum",
                            ):
                                intr_name = f"{intr_name}_ftz"
                            env_types[dest] = ret_ty
                            return (
                                IntrinsicInst(
                                    dest=dest,
                                    name=intr_name,
                                    ty=ret_ty,
                                    args=tuple(args),
                                    loc=loc,
                                    ir_line=ir_line,
                                ),
                                None,
                            )

                # 3) General call
                if dest is not None:
                    env_types[dest] = ret_ty
                return (
                    CallInst(dest=dest, ret_ty=ret_ty, callee=callee, args=tuple(args), loc=loc),
                    None,
                )

    # --- Fallback: conservative UnknownInst ---
    if dest is not None:
        # Infer result type if possible (e.g. `load i64, ...`, `load %Box, ...`, indirect `call`)
        res_ty = call_fallback_ty if call_fallback_ty is not None else OTHER_TYPE
        m_ld_unk = re.match(r"^load\s+(.+)$", rhs)
        if m_ld_unk is not None:
            load_rest = re.sub(r"^(?:(?:atomic|volatile)\s+)+", "", m_ld_unk.group(1).lstrip())
            res_ty, _ = _consume_llvm_type(load_rest, type_defs=type_defs)
        elif (
            call_fallback_ty is None
            and re.match(r"^(?:alloca|getelementptr)(?=$|[\s,(\[{<\"%@!#])", rhs) is not None
        ):
            res_ty = PTR_TYPE
        elif call_fallback_ty is None:
            m_va = re.match(r"^va_arg\s+(.+)$", rhs)
            m_lp = re.match(r"^landingpad\s+(.+)$", rhs)
            m_cx = re.match(r"^cmpxchg\s+(.+)$", rhs)
            if m_va is not None:
                va_parts = _split_top_level(m_va.group(1))
                if len(va_parts) == 2:
                    res_ty = parse_llvm_type(va_parts[1], type_defs=type_defs)
            elif m_lp is not None:
                res_ty, _ = _consume_llvm_type(m_lp.group(1), type_defs=type_defs)
            elif m_cx is not None:
                cx_parts = _split_top_level(m_cx.group(1))
                if len(cx_parts) >= 2:
                    cmp_ty, _ = _consume_llvm_type(
                        _strip_param_attrs(cx_parts[1]), type_defs=type_defs
                    )
                    res_ty = VIRType(kind="struct", fields=(cmp_ty, I1_TYPE))
        env_types[dest] = res_ty
        return UnknownInst(dest=dest, ty=res_ty, raw=cleaned, loc=loc, ir_line=ir_line), None

    if (
        re.match(
            r"^(?:store|fence|atomicrmw|cmpxchg)(?=$|[\s,(\[{<\"%@!#])"
            r"|^(?:(?:musttail|tail|notail)\s+)?(?:call|invoke|callbr)(?=$|[\s,(\[{<\"%@!#])"
            r"|^(?:br|ret|unreachable|switch|indirectbr|resume|catchswitch|catchret|cleanupret)"
            r"(?=$|[\s,(\[{<\"%@!#])",
            rhs,
        )
        is not None
    ):
        return UnknownInst(dest=None, ty=VOID_TYPE, raw=cleaned, loc=loc, ir_line=ir_line), None

    return None, None


# ---------------------------------------------------------------------------
# Function & Module parsing
# ---------------------------------------------------------------------------

_TYPE_DEF_RE = re.compile(r'^\s*(%(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*=\s*type\s*(.+)$')
_LEADING_TYPE_DEF_HEAD_RE = re.compile(
    r'^(%(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*=\s*type(?=$|[\s,(\[{<"%@!#])',
    re.DOTALL,
)
_DEFINE_KW_RE = re.compile(r'^define(?=$|[\s,(\[{<"%@!#])\s*')
_IDENT_OR_SIGIL_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.$@%!#-"
)
_TOP_ENTITY_ABORT_RE = re.compile(
    r'^(?:define(?=$|[\s,(\[{<"%@!#])|declare(?=$|[\s,(\[{<"%@!#])|'
    r'attributes(?=$|[\s,(\[{<"%@!#])|!\d+\s*=|'
    r'(?:%(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*=\s*type(?=$|[\s,(\[{<"%@!#]))'
)

_DEFINE_RE = re.compile(
    r"^define\s+(?:(?:internal|private|available_externally|linkonce_odr|weak_odr|"
    r"linkonce|weak|common|appending|extern_weak|external|dso_local|dso_preemptable|"
    r"default|hidden|protected|dllimport|dllexport|unnamed_addr|local_unnamed_addr|"
    r"fastcc|ccc|coldcc|tailcc|swiftcc|swifttailcc|preserve_mostcc|preserve_allcc|"
    r"preserve_nonecc|ptx_kernel|ptx_device|amdgpu_kernel|amdgpu_gfx|"
    r"spir_func|spir_kernel)\s+)*"
    r'(.+?)\s+(@(?:"[^"]*"|[^\s(]+))\s*'
    r'\(((?:[^()"]|"[^"]*"|\((?:[^()"]|"[^"]*"|'
    r'\((?:[^()"]|"[^"]*"|\((?:[^()"]|"[^"]*")*\))*\))*\))*)\)'
    r'\s*(?:(?:[^{}"]|"[^"]*"|\{[^{}]*\})*?!dbg\s*!(\d+)'
    r'(?:[^{}"]|"[^"]*"|\{[^{}]*\})*|'
    r'(?:[^{}"]|"[^"]*"|\{[^{}]*\})*)\{\s*(?:;.*)?$'
)


@dataclass(frozen=True)
class _ParsedDefineHeader:
    ret_ty_str: str
    callee_raw: str
    params_str: str
    dbg_id: int | None
    header_end_idx: int
    inline_body_text: str
    closed_on_header_line: bool
    open_brace_depth: int = 0
    open_in_quotes: bool = False
    trailing_top_level_text: str = ""


def _extract_dbg_from_fn_attrs(attrs_text: str) -> int | None:
    """Extract `!dbg !<id>` from function attributes outside quoted string attributes."""
    in_quotes = False
    unquoted_chars: list[str] = []
    for idx, ch in enumerate(attrs_text):
        if _is_unescaped_quote(attrs_text, idx):
            in_quotes = not in_quotes
            unquoted_chars.append(" ")
        elif in_quotes:
            unquoted_chars.append(" ")
        else:
            unquoted_chars.append(ch)
    scrubbed = "".join(unquoted_chars)
    m_dbg = re.search(r"!dbg\s*!\s*(\d+)", scrubbed)
    return int(m_dbg.group(1)) if m_dbg is not None else None


def _try_parse_accumulated_define_header(
    header_text: str, header_end_idx: int
) -> _ParsedDefineHeader | Literal["NEED_MORE"] | None:
    m_kw = _DEFINE_KW_RE.match(header_text)
    if m_kw is None:
        return None
    n = len(header_text)
    pos = m_kw.end()

    # 1) Find top-level `@callee` / `@"callee"` outside quotes, (), [], {}, <>
    in_quotes = False
    p_depth = 0
    b_depth = 0
    c_depth = 0
    a_depth = 0
    at_pos: int | None = None
    i = pos
    while i < n:
        ch = header_text[i]
        if _is_unescaped_quote(header_text, i):
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "(":
                p_depth += 1
            elif ch == ")":
                p_depth = max(0, p_depth - 1)
            elif ch == "[":
                b_depth += 1
            elif ch == "]":
                b_depth = max(0, b_depth - 1)
            elif ch == "{":
                c_depth += 1
            elif ch == "}":
                c_depth = max(0, c_depth - 1)
            elif ch == "<" and p_depth == 0 and b_depth == 0 and c_depth == 0:
                a_depth += 1
            elif ch == ">" and p_depth == 0 and b_depth == 0 and c_depth == 0:
                a_depth = max(0, a_depth - 1)
            elif ch == "@" and p_depth == 0 and b_depth == 0 and c_depth == 0 and a_depth == 0:
                at_pos = i
                break
        i += 1

    if in_quotes:
        return "NEED_MORE"
    if at_pos is None:
        return "NEED_MORE"

    ret_ty_raw = header_text[pos:at_pos].strip()
    if not ret_ty_raw:
        return None

    # 2) Consume `@"..."` or `@<ident>`
    if at_pos + 1 >= n:
        return "NEED_MORE"
    if header_text[at_pos + 1] == '"':
        end_cal_q = _consume_quoted_str(header_text, at_pos + 1)
        if end_cal_q is None:
            return "NEED_MORE"
        callee_end = end_cal_q
    else:
        m_cal = re.match(r"^@[^\s(]+", header_text[at_pos:])
        if m_cal is None:
            return None
        callee_end = at_pos + m_cal.end()
    callee_raw = header_text[at_pos:callee_end]

    # 3) Skip whitespace/newlines to `(` and consume quote-aware `(params)`
    p_open = callee_end
    while p_open < n and header_text[p_open].isspace():
        p_open += 1
    if p_open >= n:
        return "NEED_MORE"
    if header_text[p_open] != "(":
        return None
    params_consumed = _consume_leading_parens(header_text[p_open:])
    if params_consumed is None:
        return "NEED_MORE"
    params_str, after_params = params_consumed

    # 4) Scan `after_params` quote-aware (consuming `prefix`/`prologue`/`personality`
    #    `<Type> <Const>` and `!<md>{...}`) to locate the genuine function-body opening `{`.
    in_q2 = False
    pd2 = 0
    bd2 = 0
    ad2 = 0
    k = 0
    m_len = len(after_params)
    while k < m_len:
        ch = after_params[k]
        if _is_unescaped_quote(after_params, k):
            in_q2 = not in_q2
            k += 1
            continue
        if in_q2:
            k += 1
            continue
        if ch == "(":
            pd2 += 1
            k += 1
            continue
        if ch == ")":
            pd2 = max(0, pd2 - 1)
            k += 1
            continue
        if ch == "[":
            bd2 += 1
            k += 1
            continue
        if ch == "]":
            bd2 = max(0, bd2 - 1)
            k += 1
            continue
        if ch == "<" and pd2 == 0 and bd2 == 0:
            ad2 += 1
            k += 1
            continue
        if ch == ">" and pd2 == 0 and bd2 == 0 and ad2 > 0:
            ad2 -= 1
            k += 1
            continue
        if pd2 == 0 and bd2 == 0 and ad2 == 0:
            if ch == "{":
                if re.search(r"!(?:\s*distinct\b)?\s*$", after_params[:k]) is not None:
                    end_md, _ = _consume_balanced_group(after_params, k, "{", "}")
                    if end_md is None:
                        return "NEED_MORE"
                    k = end_md
                    continue
                fn_attrs = after_params[:k]
                dbg_id = _extract_dbg_from_fn_attrs(fn_attrs)
                end_body, _ = _consume_balanced_group(after_params, k, "{", "}")
                if end_body is not None:
                    return _ParsedDefineHeader(
                        ret_ty_str=ret_ty_raw,
                        callee_raw=callee_raw,
                        params_str=params_str,
                        dbg_id=dbg_id,
                        header_end_idx=header_end_idx,
                        inline_body_text=after_params[k + 1 : end_body - 1].strip(),
                        closed_on_header_line=True,
                        open_brace_depth=0,
                        open_in_quotes=False,
                        trailing_top_level_text=after_params[end_body:].strip(),
                    )
                rem_depth = 0
                in_qb = False
                for idx_b in range(k, m_len):
                    if _is_unescaped_quote(after_params, idx_b):
                        in_qb = not in_qb
                    elif not in_qb:
                        if after_params[idx_b] == "{":
                            rem_depth += 1
                        elif after_params[idx_b] == "}":
                            rem_depth -= 1
                inline_body = (
                    after_params[k + 1 :].lstrip() if in_qb else after_params[k + 1 :].strip()
                )
                return _ParsedDefineHeader(
                    ret_ty_str=ret_ty_raw,
                    callee_raw=callee_raw,
                    params_str=params_str,
                    dbg_id=dbg_id,
                    header_end_idx=header_end_idx,
                    inline_body_text=inline_body,
                    closed_on_header_line=False,
                    open_brace_depth=max(1, rem_depth),
                    open_in_quotes=in_qb,
                    trailing_top_level_text="",
                )
            if (ch.isalpha() or ch in "_.$") and (
                k == 0 or not (after_params[k - 1].isalnum() or after_params[k - 1] in "_.$%@!#-")
            ):
                m_kw2 = re.match(r"^[A-Za-z_.$][A-Za-z0-9_.$-]*", after_params[k:])
                if m_kw2 is not None:
                    kw2 = m_kw2.group(0)
                    after_kw2 = k + m_kw2.end()
                    if kw2 in ("prefix", "prologue", "personality"):
                        ty_end = _consume_llvm_type_span(after_params, after_kw2)
                        if ty_end == "NEED_MORE" or ty_end is None:
                            return ty_end
                        cst_end = _consume_llvm_value_token(
                            after_params, ty_end, allow_local_ssa=False
                        )
                        if cst_end == "NEED_MORE" or cst_end is None:
                            return cst_end
                        k = cst_end
                        continue
                    k = after_kw2
                    continue
        k += 1

    return "NEED_MORE"


def _scan_define_header(
    lines: list[str], start_idx: int, first_line_override: str | None = None
) -> _ParsedDefineHeader | None:
    """Scan a single-line or multi-line LLVM `define` header starting at `start_idx`."""
    n = len(lines)
    if start_idx >= n:
        return None
    first_raw = first_line_override if first_line_override is not None else lines[start_idx]
    if _DEFINE_KW_RE.match(first_raw.lstrip()) is None:
        return None
    acc_parts: list[str] = []
    hdr_in_quotes = False
    max_end = min(n, start_idx + 256)
    for j in range(start_idx, max_end):
        cur_raw = first_raw if j == start_idx else lines[j]
        if (
            j > start_idx
            and not hdr_in_quotes
            and _TOP_ENTITY_ABORT_RE.match(cur_raw.lstrip()) is not None
        ):
            return None
        clean_j, hdr_in_quotes = _strip_llvm_comment_stateful(cur_raw, hdr_in_quotes)
        acc_parts.append(clean_j)
        joined = "\n".join(acc_parts).lstrip()
        res = _try_parse_accumulated_define_header(joined, j)
        if res == "NEED_MORE":
            continue
        return res
    return None


def _scan_body_line_for_fn_close(
    clean_line: str, brace_depth: int, in_quotes: bool = False
) -> tuple[int, int | None, bool]:
    """Update `(brace_depth, in_quotes)` across comment-stripped `clean_line`.

    Returns `(0, close_idx, False)` when `brace_depth` drops to `0` outside quotes,
    else `(brace_depth, None, in_quotes)`.
    """
    if '"' not in clean_line and "{" not in clean_line and "}" not in clean_line:
        return brace_depth, None, in_quotes
    depth = brace_depth
    in_q = in_quotes
    for idx, ch in enumerate(clean_line):
        if ch == '"':
            in_q = not in_q
        elif not in_q:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return 0, idx, False
    return depth, None, in_q


_TOP_DELIM_RE = re.compile(r'[()\[\]{}<>"]')


@dataclass
class _TopLevelScanState:
    in_quotes: bool = False
    p_depth: int = 0
    b_depth: int = 0
    c_depth: int = 0
    a_depth: int = 0

    def reset(self) -> None:
        self.in_quotes = False
        self.p_depth = 0
        self.b_depth = 0
        self.c_depth = 0
        self.a_depth = 0

    def is_depth_zero(self) -> bool:
        return (
            not self.in_quotes
            and self.p_depth == 0
            and self.b_depth == 0
            and self.c_depth == 0
            and self.a_depth == 0
        )

    def step_char(self, ch: str) -> None:
        if ch == '"':
            self.in_quotes = not self.in_quotes
            return
        if self.in_quotes:
            return
        if ch == "(":
            self.p_depth += 1
        elif ch == ")":
            self.p_depth = max(0, self.p_depth - 1)
        elif ch == "[":
            self.b_depth += 1
        elif ch == "]":
            self.b_depth = max(0, self.b_depth - 1)
        elif ch == "{":
            self.c_depth += 1
        elif ch == "}":
            self.c_depth = max(0, self.c_depth - 1)
        elif ch == "<" and self.p_depth == 0 and self.b_depth == 0 and self.c_depth == 0:
            self.a_depth += 1
        elif (
            ch == ">"
            and self.p_depth == 0
            and self.b_depth == 0
            and self.c_depth == 0
            and self.a_depth > 0
        ):
            self.a_depth -= 1

    def step(self, text: str, idx: int) -> None:
        self.step_char(text[idx])

    def advance_non_entity_line(self, text: str) -> None:
        for m in _TOP_DELIM_RE.finditer(text):
            self.step_char(m.group(0))


def _skip_unparsed_define_body(
    lines: list[str], start_idx: int, def_chunk: str
) -> tuple[int, int, str | None]:
    """Advance past an unparseable top-level `define` header and optional `{ ... }` body.

    Returns `(ir_end_line_1_indexed, next_line_idx, trailing_top_level_text_or_None)`.
    """
    n = len(lines)
    m_kw = _DEFINE_KW_RE.match(def_chunk.lstrip())
    first_clean, hdr_comment_in_q = _strip_llvm_comment_stateful(def_chunk.lstrip(), False)
    start_scan_offset = m_kw.end() if m_kw is not None else min(len(first_clean), 6)
    acc_before: list[str] = []
    max_hdr_end = min(n, start_idx + 256)
    in_q = False
    pd = 0
    bd = 0
    ad = 0
    md_brace_depth = 0

    for j in range(start_idx, max_hdr_end):
        cur_raw = first_clean if j == start_idx else lines[j]
        if (
            j > start_idx
            and not in_q
            and pd == 0
            and bd == 0
            and ad == 0
            and md_brace_depth == 0
            and _TOP_ENTITY_ABORT_RE.match(cur_raw.lstrip()) is not None
        ):
            return j, j, None
        if j == start_idx:
            clean_j = first_clean
        else:
            clean_j, hdr_comment_in_q = _strip_llvm_comment_stateful(cur_raw, in_q)
            _ = hdr_comment_in_q
        k = start_scan_offset if j == start_idx else 0
        while k < len(clean_j):
            ch = clean_j[k]
            if _is_unescaped_quote(clean_j, k):
                in_q = not in_q
                k += 1
                continue
            if in_q:
                k += 1
                continue
            if md_brace_depth > 0:
                if ch == "{":
                    md_brace_depth += 1
                elif ch == "}":
                    md_brace_depth -= 1
                k += 1
                continue
            if ch == "(":
                pd += 1
            elif ch == ")":
                pd = max(0, pd - 1)
            elif ch == "[":
                bd += 1
            elif ch == "]":
                bd = max(0, bd - 1)
            elif ch == "<" and pd == 0 and bd == 0:
                ad += 1
            elif ch == ">" and pd == 0 and bd == 0 and ad > 0:
                ad -= 1
            elif ch == "{" and pd == 0 and bd == 0 and ad == 0:
                prefix_so_far = "\n".join([*acc_before, clean_j[:k]])
                if re.search(r"!(?:\s*distinct\b)?\s*$", prefix_so_far) is not None:
                    end_md, _ = _consume_balanced_group(clean_j, k, "{", "}")
                    if end_md is not None:
                        k = end_md
                        continue
                    md_brace_depth = 1
                    k += 1
                    continue
                # Found body opening `{` at `clean_j[k]`; balance `{ ... }` across lines.
                brace_depth = 1
                body_in_q = False
                rem_first = clean_j[k + 1 :]
                brace_depth, close_idx, body_in_q = _scan_body_line_for_fn_close(
                    rem_first, brace_depth, body_in_q
                )
                if close_idx is not None:
                    after_c = rem_first[close_idx + 1 :].strip()
                    if after_c:
                        return j + 1, j, after_c
                    return j + 1, j + 1, None
                b_idx = j + 1
                while b_idx < n:
                    clean_b, _ = _strip_llvm_comment_stateful(lines[b_idx], body_in_q)
                    brace_depth, close_idx2, body_in_q = _scan_body_line_for_fn_close(
                        clean_b, brace_depth, body_in_q
                    )
                    if close_idx2 is not None:
                        after_c2 = clean_b[close_idx2 + 1 :].strip()
                        if after_c2:
                            return b_idx + 1, b_idx, after_c2
                        return b_idx + 1, b_idx + 1, None
                    b_idx += 1
                return n, n, None
            k += 1
        acc_before.append(clean_j)

    return start_idx + 1, start_idx + 1, None


_DATALAYOUT_DECL_RE = re.compile(r'^\s*target\s+datalayout\s*=\s*"([^"]*)"')
_DATALAYOUT_PTR_SPEC_RE = re.compile(r"^p(\d*):(\d+):(\d+)(?::\d+)*$")


def _parse_module_type_defs(lines: list[str]) -> dict[str, str]:
    """Scan module-level `%Name = type <rhs>` and `target datalayout` outside function bodies."""
    type_defs: dict[str, str] = {}
    for raw_ln in lines[:40]:
        m_dl = _DATALAYOUT_DECL_RE.match(_strip_llvm_comment(raw_ln))
        if m_dl is not None:
            for spec in m_dl.group(1).split("-"):
                m_ps = _DATALAYOUT_PTR_SPEC_RE.match(spec.strip())
                if m_ps is not None:
                    as_num = int(m_ps.group(1)) if m_ps.group(1) else 0
                    sz_bits, abi_bits = int(m_ps.group(2)), int(m_ps.group(3))
                    if sz_bits >= 8 and sz_bits % 8 == 0 and abi_bits >= 8 and abi_bits % 8 == 0:
                        type_defs[f"__dl_ptr_{as_num}__"] = f"{sz_bits // 8}:{abi_bits // 8}"
            break
    in_fn = False
    brace_depth = 0
    body_in_quotes = False
    top_state = _TopLevelScanState()
    cur_top_text: str | None = None
    i = 0
    n = len(lines)
    while i < n:
        if in_fn:
            if cur_top_text is not None:
                clean_body = cur_top_text
                cur_top_text = None
            else:
                clean_body, _ = _strip_llvm_comment_stateful(lines[i], body_in_quotes)
            brace_depth, close_idx, body_in_quotes = _scan_body_line_for_fn_close(
                clean_body, brace_depth, body_in_quotes
            )
            if close_idx is not None:
                in_fn = False
                body_in_quotes = False
                top_state.reset()
                after_close = clean_body[close_idx + 1 :].strip()
                if after_close:
                    cur_top_text = after_close
                    continue
            i += 1
            continue

        if cur_top_text is not None:
            clean_top = cur_top_text
            cur_top_text = None
        else:
            clean_top, _ = _strip_llvm_comment_stateful(lines[i], top_state.in_quotes)

        if "define" not in clean_top and "%" not in clean_top:
            top_state.advance_non_entity_line(clean_top)
            i += 1
            continue

        pos = 0
        m_len = len(clean_top)
        requeued = False
        while pos < m_len:
            if top_state.is_depth_zero() and (
                pos == 0 or clean_top[pos - 1] not in _IDENT_OR_SIGIL_CHARS
            ):
                if _DEFINE_KW_RE.match(clean_top[pos:]) is not None:
                    def_chunk = clean_top[pos:]
                    hdr = _scan_define_header(lines, i, first_line_override=def_chunk)
                    if hdr is not None:
                        top_state.reset()
                        if hdr.closed_on_header_line:
                            if hdr.trailing_top_level_text:
                                i = hdr.header_end_idx
                                cur_top_text = hdr.trailing_top_level_text
                            else:
                                i = hdr.header_end_idx + 1
                        else:
                            in_fn = True
                            brace_depth = hdr.open_brace_depth
                            body_in_quotes = hdr.open_in_quotes
                            i = hdr.header_end_idx + 1
                    else:
                        top_state.reset()
                        _, next_i, next_top = _skip_unparsed_define_body(lines, i, def_chunk)
                        i = next_i
                        cur_top_text = next_top
                    requeued = True
                    break

                if clean_top[pos] == "%":
                    td_src = clean_top[pos:]
                    td_end_i = i
                    if td_src.startswith('%"') and _consume_quoted_str(td_src, 1) is None:
                        td_in_q0 = True
                        while td_in_q0 and td_end_i + 1 < n:
                            td_end_i += 1
                            nxt_q, td_in_q0 = _strip_llvm_comment_stateful(
                                lines[td_end_i], td_in_q0
                            )
                            td_src = f"{td_src}\n{nxt_q}"
                    m_td_head = _LEADING_TYPE_DEF_HEAD_RE.match(td_src)
                    if m_td_head is not None:
                        t_name = normalize_local_ssa_name(m_td_head.group(1))
                        acc_rhs = td_src[m_td_head.end() :]
                        td_in_q = (acc_rhs.count('"') % 2) == 1
                        j = td_end_i
                        while not acc_rhs.strip() and j + 1 < n:
                            j += 1
                            nxt_td, td_in_q = _strip_llvm_comment_stateful(lines[j], td_in_q)
                            acc_rhs = f"{acc_rhs}\n{nxt_td}"
                        acc_rhs_ls = acc_rhs.lstrip()
                        m_opaque = re.match(r'^opaque(?=$|[\s,()\[\]{}<>"%@!#])', acc_rhs_ls)
                        if m_opaque is not None:
                            type_defs[t_name] = "opaque"
                            rem_after_td = acc_rhs_ls[m_opaque.end() :].strip()
                            top_state.reset()
                            if rem_after_td:
                                i = j
                                cur_top_text = rem_after_td
                            else:
                                i = j + 1
                            requeued = True
                            break

                        span_res = _consume_llvm_type_span(acc_rhs, 0)
                        while span_res == "NEED_MORE" and j + 1 < n:
                            j += 1
                            nxt_td, td_in_q = _strip_llvm_comment_stateful(lines[j], td_in_q)
                            acc_rhs = f"{acc_rhs}\n{nxt_td}"
                            span_res = _consume_llvm_type_span(acc_rhs, 0)
                        if isinstance(span_res, int):
                            exact_type_span = acc_rhs[:span_res].strip()
                            if exact_type_span:
                                type_defs[t_name] = exact_type_span
                            rem_after_td = acc_rhs[span_res:].strip()
                            top_state.reset()
                            if rem_after_td:
                                i = j
                                cur_top_text = rem_after_td
                            else:
                                i = j + 1
                            requeued = True
                            break

                        if td_end_i == i:
                            pos += m_td_head.end()
                            continue

            top_state.step(clean_top, pos)
            pos += 1

        if not requeued:
            i += 1
    return type_defs


def _extract_param_ssa_token(rest: str) -> str | None:
    """Extract parameter `%name` / `%"name"` strictly outside quoted string attributes."""
    s = _strip_param_attrs(rest)
    if not s:
        return None
    in_quotes = False
    idx = 0
    n = len(s)
    while idx < n:
        ch = s[idx]
        if _is_unescaped_quote(s, idx):
            in_quotes = not in_quotes
            idx += 1
            continue
        if (
            not in_quotes
            and ch == "%"
            and (idx == 0 or s[idx - 1].isspace() or s[idx - 1] in '")]}>*')
        ):
            m_ssa = re.match(r'^(%(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*(.*)$', s[idx:], re.DOTALL)
            if m_ssa is not None:
                return m_ssa.group(1)
        idx += 1
    return None


def _parse_params(
    params_str: str, type_defs: dict[str, str] | None = None
) -> tuple[list[Param], int]:
    if not params_str.strip():
        return [], 0
    params: list[Param] = []
    next_val_id = 0
    for raw_p in _split_top_level(params_str):
        cleaned_p = _strip_param_attrs(raw_p)
        if cleaned_p == "...":
            continue
        ty, rest = _consume_llvm_type(cleaned_p, type_defs=type_defs)
        raw_name = _extract_param_ssa_token(rest)
        if raw_name is None or raw_name == '%""':
            name = f"%{next_val_id}"
            next_val_id += 1
        else:
            norm_name = normalize_local_ssa_name(raw_name)
            m_num = re.fullmatch(r"%(\d+)", norm_name)
            if m_num is not None:
                next_val_id = max(next_val_id, int(m_num.group(1)) + 1)
            name = raw_name
        params.append(Param(name=name, ty=ty))
    return params, next_val_id


def _is_user_file(
    file_path: str | None,
    target_source: str | None,
    linkage_name: str = "",
) -> bool:
    if not file_path or file_path == "<unknown>":
        return False
    norm_fp = re.sub(r"/+", "/", file_path.replace("\\", "/"))
    if norm_fp.startswith("Mojo/stdlib/") or "/stdlib/" in norm_fp:
        return False
    if norm_fp.endswith(("mover/contracts.mojo", "mover/gpu.mojo")):
        return False
    if target_source:
        norm_ts = re.sub(r"/+", "/", target_source.replace("\\", "/"))
        if (
            file_path.endswith(target_source)
            or target_source.endswith(file_path)
            or norm_fp.endswith(norm_ts)
            or norm_ts.endswith(norm_fp)
        ):
            return True
        clean_fp = posixpath.normpath(norm_fp)
        clean_ts = posixpath.normpath(norm_ts)
        if (
            clean_fp == clean_ts
            or clean_fp.endswith(f"/{clean_ts.lstrip('/')}")
            or clean_ts.endswith(f"/{clean_fp.lstrip('/')}")
        ):
            return True
        # Handle Mojo incremental cache hits where `!DIFile` retains an older
        # directory path for the same source filename and module stem.
        target_p = Path(clean_ts)
        file_p = Path(clean_fp)
        return file_p.name == target_p.name and (
            not linkage_name
            or "::" not in linkage_name
            or linkage_name.startswith((f"{target_p.stem}::", f"{target_p.stem}_"))
        )
    return True


def parse_llvm_ir(ir_text: str, target_source: str | None = None) -> VIRModule:
    """Parse an LLVM IR text module into a `VIRModule`."""
    lines = ir_text.splitlines()
    dbg = _parse_debug_tables(lines)
    type_defs = _parse_module_type_defs(lines)

    src_file = target_source or ""
    for line in lines[:20]:
        m_sf = re.match(r'^\s*source_filename\s*=\s*"([^"]*)"', line)
        if m_sf and not src_file:
            src_file = _unescape_llvm_quoted(m_sf.group(1))
            break

    shared_globals_set: set[str] = set()
    external_shared_globals_set: set[str] = set()
    global_aligns: dict[str, int] = {}
    global_strings: dict[str, str] = {}
    for line in lines:
        if "@" not in line or "=" not in line:
            continue
        clean_g = _strip_llvm_comment(line)
        m_g = re.match(r'^\s*(@(?:"[^"]*"|[A-Za-z0-9_.$-]+))\s*=\s*(.+)$', clean_g)
        if m_g is None:
            continue
        g_name, g_rhs = m_g.group(1), m_g.group(2)
        if "addrspace" in g_rhs and re.search(
            r"\baddrspace\s*\(\s*3\s*\)\s+(?:unnamed_addr\s+|local_unnamed_addr\s+)?(?:constant|global)\b",
            g_rhs,
        ):
            shared_globals_set.add(g_name)
            g_prefix = g_rhs.split("addrspace", 1)[0]
            if re.search(r"\bexternal\b", g_prefix):
                external_shared_globals_set.add(g_name)
            m_al = re.search(r",\s*align\s+(\d+)\b", g_rhs)
            if m_al is not None:
                al_val = int(m_al.group(1))
                if al_val >= 2 and (al_val & (al_val - 1)) == 0:
                    global_aligns[g_name] = al_val
        elif 'c"' in g_rhs and "constant" in g_rhs:
            m_cstr = re.search(
                r'\bconstant\s+\[\s*\d+\s*x\s*i8\s*\]\s*c"([^"]*)"',
                g_rhs,
            )
            if m_cstr is not None:
                global_strings[g_name] = _unescape_llvm_quoted(m_cstr.group(1)).rstrip("\x00")

    module = VIRModule(
        source_file=src_file,
        global_aligns=global_aligns,
        shared_globals=frozenset(shared_globals_set),
        external_shared_globals=frozenset(external_shared_globals_set),
        global_strings=global_strings,
    )

    i = 0
    n = len(lines)
    top_state = _TopLevelScanState()
    cur_top_text: str | None = None
    while i < n:
        if cur_top_text is not None:
            clean_top = cur_top_text
            cur_top_text = None
        else:
            clean_top, _ = _strip_llvm_comment_stateful(lines[i], top_state.in_quotes)

        if "define" not in clean_top:
            top_state.advance_non_entity_line(clean_top)
            i += 1
            continue

        def_pos: int | None = None
        pos = 0
        m_len = len(clean_top)
        while pos < m_len:
            if (
                top_state.is_depth_zero()
                and (pos == 0 or clean_top[pos - 1] not in _IDENT_OR_SIGIL_CHARS)
                and _DEFINE_KW_RE.match(clean_top[pos:]) is not None
            ):
                def_pos = pos
                break
            top_state.step(clean_top, pos)
            pos += 1

        if def_pos is None:
            i += 1
            continue

        top_state.reset()
        def_chunk = clean_top[def_pos:]
        define_line = i + 1
        hdr = _scan_define_header(lines, i, first_line_override=def_chunk)
        if hdr is None:
            end_line_unparsed, next_i, next_top_unparsed = _skip_unparsed_define_body(
                lines, i, def_chunk
            )
            syn_name = f"__unparsed_define_line_{define_line}_{len(module.functions)}__"
            define_snippet = _strip_llvm_comment(def_chunk).strip() or "define"
            syn_blk = BasicBlock(
                label="entry",
                instructions=[
                    UnknownInst(
                        dest=None,
                        ty=VOID_TYPE,
                        raw=f"__mover_ambiguous_val_id__ {define_snippet}",
                        loc=None,
                        ir_line=0,
                    )
                ],
                terminator=UnreachableTerm(),
            )
            module.functions[syn_name] = VIRFunction(
                name=syn_name,
                display_name=syn_name,
                params=[],
                ret_ty=VOID_TYPE,
                blocks=[syn_blk],
                loc=None,
                is_user_defined=True,
                ir_define_line=define_line,
                ir_end_line=end_line_unparsed,
            )
            i = next_i
            if next_top_unparsed:
                cur_top_text = next_top_unparsed
            continue

        is_gpu_kernel = bool(
            re.search(r"(?:^|[\s,])(?:ptx_kernel|amdgpu_kernel)(?=$|[\s,])", hdr.ret_ty_str)
        )
        ret_ty_str = _strip_define_ret_prefixes(hdr.ret_ty_str)
        ret_ty = parse_llvm_type(ret_ty_str, type_defs=type_defs)
        linkage_name = _extract_callee_name(hdr.callee_raw)
        params, next_val_id = _parse_params(hdr.params_str, type_defs=type_defs)
        dbg_id = hdr.dbg_id

        display_name = _demangle_display_name(linkage_name)
        fn_loc: SourceLoc | None = None
        is_user = False
        if dbg_id is not None and dbg_id in dbg.subprograms:
            sp_name, sp_file_id, sp_line = dbg.subprograms[dbg_id]
            sp_file = dbg.files.get(sp_file_id)
            if not sp_file and dbg.subprogram_scopes:
                sp_scope_id = dbg.subprogram_scopes.get(dbg_id, -1)
                if sp_scope_id >= 0:
                    sp_file = dbg.resolve_scope_file(sp_scope_id)
            if sp_name:
                display_name = sp_name
            if sp_file and sp_file != "<unknown>":
                fn_loc = SourceLoc(file=sp_file, line=sp_line)
                is_user = _is_user_file(sp_file, target_source, linkage_name=linkage_name)
            else:
                is_user = not linkage_name.startswith(("std::", "KGEN_", "__mover_"))
            # Also verify `main` and Mojo's `__wrap_and_execute_main` wrapper for user `main()`.
            if linkage_name == "main" or "__wrap_and_execute_main" in linkage_name:
                is_user = True
                if "__wrap_and_execute_main" in linkage_name:
                    display_name = "main"
        elif (
            linkage_name == "main"
            or "__wrap_and_execute_main" in linkage_name
            or not linkage_name.startswith(("std::", "KGEN_", "__mover_"))
        ):
            is_user = True
            if "__wrap_and_execute_main" in linkage_name:
                display_name = "main"

        # Entry block label in LLVM unnamed-numbering is `%{next_val_id}`
        # (only unnamed / unquoted-numeric parameters consume unnamed ValID slots).
        entry_label = str(next_val_id)
        val_id_box = [next_val_id]
        blocks: list[BasicBlock] = [BasicBlock(label=entry_label)]
        entry_labeled_box = [False]
        env_types: dict[str, VIRType] = {normalize_local_ssa_name(p.name): p.ty for p in params}
        pending_inst_box: list[tuple[str, int] | None] = [None]
        line_item_counts: dict[int, int] = {}
        shared_boundary_lines: set[int] = set(range(define_line, hdr.header_end_idx + 2))

        def _record_line_item(
            start_ln: int,
            end_ln: int,
            *,
            _counts: dict[int, int] = line_item_counts,
            _shared: set[int] = shared_boundary_lines,
        ) -> None:
            if start_ln > 0:
                _counts[start_ln] = _counts.get(start_ln, 0) + 1
            if end_ln > start_ln > 0:
                for span_ln in range(start_ln, end_ln + 1):
                    _shared.add(span_ln)

        def _append_single_inst_text(
            single_inst_text: str,
            inst_ir_line: int,
            *,
            end_ir_line: int | None = None,
            _blocks: list[BasicBlock] = blocks,
            _entry_labeled: list[bool] = entry_labeled_box,
            _entry_label: str = entry_label,
            _val_id_box: list[int] = val_id_box,
            _env_types: dict[str, VIRType] = env_types,
            _rec_item: object = _record_line_item,
        ) -> None:
            _record_line_item(
                inst_ir_line, end_ir_line if end_ir_line is not None else inst_ir_line
            )
            if not _entry_labeled[0]:
                _entry_labeled[0] = True
                _val_id_box[0] = max(_val_id_box[0], int(_entry_label) + 1)
            prev_terminated = _block_is_terminated(_blocks[-1])
            saved_val_id = _val_id_box[0]
            imp_lbl: str | None = None
            if prev_terminated:
                imp_lbl = str(_val_id_box[0])
                _val_id_box[0] += 1
            inst, term = _parse_instruction(
                single_inst_text,
                dbg,
                _env_types,
                ir_line=inst_ir_line,
                next_val_id=_val_id_box,
                type_defs=type_defs,
            )
            if inst is not None or term is not None:
                if imp_lbl is not None:
                    _blocks.append(BasicBlock(label=imp_lbl))
                if inst is not None:
                    _blocks[-1].instructions.append(inst)
                if term is not None:
                    _blocks[-1].terminator = term
            elif prev_terminated:
                _val_id_box[0] = saved_val_id

        def _process_fn_body_line(
            body_line: str,
            cur_ir_line: int,
            *,
            _blocks: list[BasicBlock] = blocks,
            _entry_labeled: list[bool] = entry_labeled_box,
            _val_id_box: list[int] = val_id_box,
            _pending_box: list[tuple[str, int] | None] = pending_inst_box,
        ) -> None:
            # `body_line` is already statefully comment-stripped; do NOT re-strip statelessly.
            clean_chunk = body_line
            resuming_mid_inst = False
            if _pending_box[0] is not None:
                prev_text, prev_line = _pending_box[0]
                prev_in_quotes = (prev_text.count('"') % 2) == 1
                if prev_in_quotes:
                    rem_line = f"{prev_text}\n{clean_chunk}"
                    if (rem_line.count('"') % 2) == 1:
                        _pending_box[0] = (rem_line, prev_line)
                        return
                    _pending_box[0] = None
                    inst_line = prev_line
                    resuming_mid_inst = not prev_text.lstrip().startswith('"')
                else:
                    chunk_opens_q = (clean_chunk.count('"') % 2) == 1
                    if not chunk_opens_q and not clean_chunk.strip():
                        return
                    joined_chunk = clean_chunk.lstrip() if chunk_opens_q else clean_chunk.strip()
                    rem_line = f"{prev_text} {joined_chunk}"
                    if chunk_opens_q:
                        _pending_box[0] = (rem_line, prev_line)
                        return
                    _pending_box[0] = None
                    inst_line = prev_line
                    resuming_mid_inst = not prev_text.lstrip().startswith('"')
            else:
                rem_line = clean_chunk
                inst_line = cur_ir_line

            while True:
                if not resuming_mid_inst:
                    while True:
                        m_lbl = _LABEL_RE.match(rem_line)
                        if m_lbl is None:
                            break
                        _record_line_item(inst_line, cur_ir_line)
                        raw_quoted_lbl = m_lbl.group(1)
                        raw_unquoted_lbl = m_lbl.group(2)
                        if raw_quoted_lbl == "":
                            lbl = str(_val_id_box[0])
                            if (
                                not _entry_labeled[0]
                                and len(_blocks) == 1
                                and not _blocks[0].instructions
                                and _blocks[0].terminator is None
                            ):
                                _blocks[0].label = lbl
                                _entry_labeled[0] = True
                                _val_id_box[0] += 1
                            else:
                                _val_id_box[0] += 1
                                _blocks.append(BasicBlock(label=lbl))
                        else:
                            if raw_unquoted_lbl is not None and raw_unquoted_lbl.isdigit():
                                _val_id_box[0] = max(_val_id_box[0], int(raw_unquoted_lbl) + 1)
                            lbl = _normalize_block_label(raw_quoted_lbl, raw_unquoted_lbl)
                            if (
                                not _entry_labeled[0]
                                and len(_blocks) == 1
                                and not _blocks[0].instructions
                                and _blocks[0].terminator is None
                            ):
                                _blocks[0].label = lbl
                                _entry_labeled[0] = True
                            else:
                                _blocks.append(BasicBlock(label=lbl))
                        rem_line = m_lbl.group(3) or ""
                        inst_line = cur_ir_line
                resuming_mid_inst = False

                rem_s = rem_line.lstrip()
                if not rem_s:
                    break

                consumed = _consume_leading_llvm_inst(rem_s, type_defs=type_defs)
                if consumed == "NEED_MORE":
                    _pending_box[0] = (rem_s, inst_line)
                    break
                if consumed is None:
                    # Force fail-closed `__mover_ambiguous_val_id__` via `_parse_instruction`.
                    _append_single_inst_text(rem_s, inst_line, end_ir_line=cur_ir_line)
                    break
                single_inst, after_inst = consumed
                _append_single_inst_text(single_inst, inst_line, end_ir_line=cur_ir_line)
                rem_line = after_inst
                inst_line = cur_ir_line

        def _flush_pending_at_fn_close(
            close_ir_line: int,
            _pending_box: list[tuple[str, int] | None] = pending_inst_box,
        ) -> None:
            if _pending_box[0] is not None:
                dangling_text, dangling_line = _pending_box[0]
                _pending_box[0] = None
                _append_single_inst_text(
                    dangling_text, dangling_line, end_ir_line=max(dangling_line, close_ir_line)
                )

        if hdr.inline_body_text:
            _process_fn_body_line(hdr.inline_body_text, hdr.header_end_idx + 1)

        end_line = hdr.header_end_idx + 1
        next_top_after_fn: str | None = None
        if hdr.closed_on_header_line:
            shared_boundary_lines.add(end_line)
            _flush_pending_at_fn_close(end_line)
            if hdr.trailing_top_level_text:
                i = hdr.header_end_idx
                next_top_after_fn = hdr.trailing_top_level_text
            else:
                i = hdr.header_end_idx + 1
        else:
            i = hdr.header_end_idx + 1
            brace_depth = hdr.open_brace_depth
            body_in_quotes = hdr.open_in_quotes
            while i < n:
                end_line = i + 1
                clean_body, _ = _strip_llvm_comment_stateful(lines[i], body_in_quotes)
                brace_depth, close_idx, body_in_quotes = _scan_body_line_for_fn_close(
                    clean_body, brace_depth, body_in_quotes
                )
                if close_idx is not None:
                    shared_boundary_lines.add(end_line)
                    before_close = clean_body[:close_idx]
                    if before_close.strip() or pending_inst_box[0] is not None:
                        _process_fn_body_line(before_close, end_line)
                    _flush_pending_at_fn_close(end_line)
                    after_close = clean_body[close_idx + 1 :].strip()
                    if after_close:
                        next_top_after_fn = after_close
                    else:
                        i += 1
                    break
                _process_fn_body_line(clean_body, i + 1)
                i += 1
            else:
                _flush_pending_at_fn_close(end_line)
                if brace_depth > 0 or body_in_quotes:
                    _append_single_inst_text("__mover_unclosed_fn_body__", end_line)

        non_exclusive_lines = {
            ln for ln, cnt in line_item_counts.items() if cnt >= 2
        } | shared_boundary_lines
        if non_exclusive_lines:
            for blk in blocks:
                for idx_inst, inst in enumerate(blk.instructions):
                    if isinstance(inst, (BinOpInst, CastInst, UnknownInst)):
                        if inst.ir_line in non_exclusive_lines:
                            blk.instructions[idx_inst] = replace(inst, ir_line=0)
                    elif (
                        isinstance(inst, PtrContractInst)
                        and inst.kind in ("requires_disjoint_slices", "prove_disjoint_slices")
                        and inst.ir_line in non_exclusive_lines
                    ):
                        blk.instructions[idx_inst] = replace(inst, ir_line=0)
                if (
                    isinstance(blk.terminator, CondBrTerm)
                    and blk.terminator.ir_line in non_exclusive_lines
                ):
                    blk.terminator = replace(blk.terminator, ir_line=0)

        module.functions[linkage_name] = VIRFunction(
            name=linkage_name,
            display_name=display_name,
            params=params,
            ret_ty=ret_ty,
            blocks=blocks,
            loc=fn_loc,
            is_user_defined=is_user,
            is_gpu_kernel=is_gpu_kernel,
            ir_define_line=define_line,
            ir_end_line=end_line,
        )
        if next_top_after_fn is not None:
            cur_top_text = next_top_after_fn

    return module
