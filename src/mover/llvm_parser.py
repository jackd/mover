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

import re
from dataclasses import dataclass
from pathlib import Path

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

_DIFILE_RE = re.compile(r'^!(\d+)\s*=\s*!DIFile\(filename:\s*"([^"]*)",\s*directory:\s*"([^"]*)"')
_DISUBPROGRAM_RE = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!DISubprogram\((.+)\)\s*$")
_DILOC_RE = re.compile(r"^!(\d+)\s*=\s*!DILocation\((.+)\)\s*$")
_DILEXBLOCK_RE = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!DILexicalBlock\((.+)\)\s*$")


@dataclass
class _DebugTables:
    files: dict[int, str]
    subprograms: dict[int, tuple[str, int, int]]  # id -> (name, file_id, line)
    lex_blocks: dict[int, tuple[int, int]]  # id -> (scope_id, file_id)
    # id -> (line, col, scope_id, inlined_at)
    locations: dict[int, tuple[int, int, int, int | None]]

    def resolve_scope_file(self, scope_id: int) -> str | None:
        visited: set[int] = set()
        cur: int | None = scope_id
        while cur is not None and cur not in visited:
            visited.add(cur)
            if cur in self.subprograms:
                _, file_id, _ = self.subprograms[cur]
                return self.files.get(file_id)
            if cur in self.lex_blocks:
                parent_scope, file_id = self.lex_blocks[cur]
                if file_id in self.files:
                    return self.files[file_id]
                cur = parent_scope
            else:
                return None
        return None

    def resolve_loc(self, dbg_id: int) -> SourceLoc | None:
        """Follow `inlinedAt` chains out of `mover/contracts.mojo` to the user call site."""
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
            loc = SourceLoc(file=file_path, line=line, column=col)
            if fallback is None:
                fallback = loc
            # Prefer the outermost caller location once we leave mover's own wrapper modules.
            if (
                not file_path.endswith(("mover/contracts.mojo", "mover/gpu.mojo"))
                and file_path != "<unknown>"
            ):
                if inlined_at is None:
                    return loc
                # Check if inlinedAt is still user code (e.g. `ensuring` -> user fn).
                outer_entry = self.locations.get(inlined_at)
                if outer_entry is not None:
                    outer_file = self.resolve_scope_file(outer_entry[2]) or ""
                    if outer_file.endswith(("mover/contracts.mojo", "mover/gpu.mojo")):
                        cur = inlined_at
                        continue
                return loc
            cur = inlined_at
        return fallback


def _parse_debug_tables(lines: list[str]) -> _DebugTables:
    files: dict[int, str] = {}
    subprograms: dict[int, tuple[str, int, int]] = {}
    lex_blocks: dict[int, tuple[int, int]] = {}
    locations: dict[int, tuple[int, int, int, int | None]] = {}

    for line in lines:
        if not line.startswith("!"):
            continue
        m = _DIFILE_RE.match(line)
        if m:
            fid = int(m.group(1))
            fname, directory = m.group(2), m.group(3)
            full = f"{directory}/{fname}" if directory and not fname.startswith("/") else fname
            files[fid] = full
            continue

        m = _DISUBPROGRAM_RE.match(line)
        if m:
            sid = int(m.group(1))
            body = m.group(2)
            name_m = re.search(r'name:\s*"([^"]*)"', body)
            file_m = re.search(r"file:\s*!(\d+)", body)
            line_m = re.search(r"line:\s*(\d+)", body)
            name = name_m.group(1) if name_m else ""
            file_id = int(file_m.group(1)) if file_m else -1
            line_no = int(line_m.group(1)) if line_m else 0
            subprograms[sid] = (name, file_id, line_no)
            continue

        m = _DILEXBLOCK_RE.match(line)
        if m:
            bid = int(m.group(1))
            body = m.group(2)
            scope_m = re.search(r"scope:\s*!(\d+)", body)
            file_m = re.search(r"file:\s*!(\d+)", body)
            lex_blocks[bid] = (
                int(scope_m.group(1)) if scope_m else -1,
                int(file_m.group(1)) if file_m else -1,
            )
            continue

        m = _DILOC_RE.match(line)
        if m:
            lid = int(m.group(1))
            body = m.group(2)
            line_m = re.search(r"line:\s*(\d+)", body)
            col_m = re.search(r"column:\s*(\d+)", body)
            scope_m = re.search(r"scope:\s*!(\d+)", body)
            inlined_m = re.search(r"inlinedAt:\s*!(\d+)", body)
            if line_m and scope_m:
                locations[lid] = (
                    int(line_m.group(1)),
                    int(col_m.group(1)) if col_m else 0,
                    int(scope_m.group(1)),
                    int(inlined_m.group(1)) if inlined_m else None,
                )
    return _DebugTables(files, subprograms, lex_blocks, locations)


# ---------------------------------------------------------------------------
# Type & operand parsing helpers
# ---------------------------------------------------------------------------


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split `text` by `sep`, ignoring separators inside (), [], {}, <>, or quotes."""
    parts: list[str] = []
    depth = 0
    in_quotes = False
    start = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append(text[start:i].strip())
                start = i + 1
        i += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def parse_llvm_type(ty_str: str) -> VIRType:
    s = ty_str.strip()
    if s == "void":
        return VOID_TYPE
    if s == "ptr" or s.endswith("*"):
        return PTR_TYPE
    m = re.fullmatch(r"i(\d+)", s)
    if m:
        return VIRType(kind="int", bits=int(m.group(1)))
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return VIRType(kind="struct", fields=())
        field_strs = _split_top_level(inner)
        return VIRType(kind="struct", fields=tuple(parse_llvm_type(f) for f in field_strs))
    return OTHER_TYPE


def _consume_llvm_type(text: str) -> tuple[VIRType, str]:
    """Consume one LLVM type from the start of `text`, returning (VIRType, rest)."""
    s = text.lstrip()
    if not s:
        return OTHER_TYPE, ""
    if s[0] in "{[<":
        close_map = {"{": "}", "[": "]", "<": ">"}
        open_ch = s[0]
        close_ch = close_map[open_ch]
        depth = 0
        for i, ch in enumerate(s):
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return parse_llvm_type(s[: i + 1]), s[i + 1 :].lstrip()
        return OTHER_TYPE, ""
    # Simple token type like i64, i1, ptr, float, double, void
    m = re.match(r"(\S+)\s*(.*)", s)
    if not m:
        return OTHER_TYPE, ""
    return parse_llvm_type(m.group(1)), m.group(2)


def _strip_param_attrs(text: str) -> str:
    """Remove common LLVM parameter/argument attribute keywords before a value."""
    s = text.strip()
    attr_re = re.compile(
        r"^(?:noundef|zeroext|signext|noalias|nocapture|nonnull|readonly|writeonly|"
        r"nofree|returned|immarg|captures\([^)]*\)|align\s+\d+|dereferenceable\(\d+\))\s+"
    )
    while True:
        m = attr_re.match(s)
        if not m:
            break
        s = s[m.end() :]
    return s


def parse_operand(val_str: str, ty: VIRType) -> Operand:
    s = _strip_param_attrs(val_str).strip()
    if s == "true":
        return Operand(const_int=1, ty=I1_TYPE)
    if s == "false":
        return Operand(const_int=0, ty=I1_TYPE)
    if s == "null" or s == "zeroinitializer":
        return Operand(const_int=0, ty=ty)
    if re.fullmatch(r"-?\d+", s):
        return Operand(const_int=int(s), ty=ty)
    if s.startswith("%"):
        return Operand(var=s, ty=ty)
    # Global symbol or undef/poison -> treat as symbolic opaque operand name
    return Operand(var=s, ty=ty)


def _extract_dbg_id(line: str) -> tuple[str, int | None]:
    m = re.search(r",\s*!dbg\s*!(\d+)\s*$", line)
    if m:
        return line[: m.start()].rstrip(), int(m.group(1))
    # Strip any trailing metadata like `, !tbaa !3`
    m2 = re.search(r",\s*![A-Za-z_][A-Za-z0-9_.]*\s*!\d+.*$", line)
    if m2:
        return line[: m2.start()].rstrip(), None
    return line.rstrip(), None


def _extract_callee_name(raw: str) -> str:
    s = raw.strip()
    if s.startswith("@"):
        s = s[1:]
    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1]
    return s


def _demangle_display_name(linkage_name: str) -> str:
    # Mojo linkage names look like `module::func_name(::SIMD[DType.int, 1])`
    before_paren = linkage_name.split("(", 1)[0]
    if "::" in before_paren:
        return before_paren.split("::")[-1]
    return before_paren


def _parse_call_args(args_str: str) -> list[Operand]:
    if not args_str.strip():
        return []
    operands: list[Operand] = []
    for raw_arg in _split_top_level(args_str):
        ty, rest = _consume_llvm_type(raw_arg)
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

_CAST_OPS = {"zext", "sext", "trunc"}

_INTRINSIC_PREFIXES = {
    "llvm.smax.": "smax",
    "llvm.smin.": "smin",
    "llvm.umax.": "umax",
    "llvm.umin.": "umin",
    "llvm.abs.": "abs",
}

_LABEL_RE = re.compile(r'^([A-Za-z0-9_.$"-]+):\s*(?:;.*)?$')


def _llvm_type_byte_size(ty_str: str) -> int | None:
    """Return exact byte size of common LLVM scalar/array element types for GEP."""
    s = ty_str.strip()
    fixed = {
        "i8": 1,
        "i16": 2,
        "half": 2,
        "bfloat": 2,
        "i32": 4,
        "float": 4,
        "i64": 8,
        "double": 8,
        "ptr": 8,
    }
    if s in fixed:
        return fixed[s]
    m_arr = re.fullmatch(r"\[\s*(\d+)\s*x\s*([^\]]+)\s*\]", s)
    if m_arr:
        count = int(m_arr.group(1))
        inner = _llvm_type_byte_size(m_arr.group(2))
        if inner is not None:
            return count * inner
    m_vec = re.fullmatch(r"<\s*(\d+)\s*x\s*([^>]+)\s*>", s)
    if m_vec:
        count = int(m_vec.group(1))
        inner = _llvm_type_byte_size(m_vec.group(2))
        if inner is not None:
            return count * inner
    return None


def _extract_axiom_reason(callee: str, base: str) -> str | None:
    """Decode `<base>_hex_<hex>` (PTX-safe) or legacy `<base>::<reason>`."""
    hex_prefix = f"{base}_hex_"
    if callee.startswith(hex_prefix):
        raw_hex = callee[len(hex_prefix) :]
        try:
            return bytes.fromhex(raw_hex).decode("utf-8")
        except ValueError:
            return raw_hex
    legacy_prefix = f"{base}::"
    if callee.startswith(legacy_prefix):
        return callee[len(legacy_prefix) :]
    return None


def _parse_instruction(
    raw_line: str,
    dbg: _DebugTables,
    env_types: dict[str, VIRType],
    ir_line: int = 0,
) -> tuple[Instruction | None, BrTerm | CondBrTerm | RetTerm | UnreachableTerm | None]:
    cleaned, dbg_id = _extract_dbg_id(raw_line.strip())
    loc = dbg.resolve_loc(dbg_id) if dbg_id is not None else None

    if not cleaned or cleaned.startswith(";"):
        return None, None

    # --- Terminators ---
    if cleaned == "unreachable":
        return None, UnreachableTerm(loc=loc)

    if cleaned == "ret void":
        return None, RetTerm(val=None, loc=loc)

    if cleaned.startswith("ret "):
        ty, rest = _consume_llvm_type(cleaned[4:])
        return None, RetTerm(val=parse_operand(rest, ty), loc=loc)

    m_br = re.fullmatch(r"br\s+label\s+%(\S+)", cleaned)
    if m_br:
        return None, BrTerm(target=m_br.group(1), loc=loc)

    m_cbr = re.fullmatch(r"br\s+i1\s+(\S+),\s*label\s+%(\S+),\s*label\s+%(\S+)", cleaned)
    if m_cbr:
        return None, CondBrTerm(
            cond=parse_operand(m_cbr.group(1), I1_TYPE),
            true_target=m_cbr.group(2),
            false_target=m_cbr.group(3),
            loc=loc,
            ir_line=ir_line,
        )

    # --- Assignment vs void instruction ---
    dest: str | None = None
    rhs = cleaned
    m_assign = re.match(r"^(%[A-Za-z0-9_.$-]+)\s*=\s*(.+)$", cleaned)
    if m_assign:
        dest = m_assign.group(1)
        rhs = m_assign.group(2).strip()

    # --- PHI ---
    if dest is not None and rhs.startswith("phi "):
        ty, rest = _consume_llvm_type(rhs[4:])
        env_types[dest] = ty
        incoming: list[tuple[Operand, str]] = []
        for pair in re.findall(r"\[\s*([^,\]]+),\s*%([^\s\]]+)\s*\]", rest):
            val_str, pred_lbl = pair
            incoming.append((parse_operand(val_str, ty), pred_lbl))
        return PhiInst(dest=dest, ty=ty, incoming=tuple(incoming), loc=loc), None

    # --- Binary ops ---
    m_op = re.match(r"^([a-z]+)\s+(.+)$", rhs)
    if dest is not None and m_op and m_op.group(1) in _BINOP_OPS:
        op = m_op.group(1)
        rest = m_op.group(2)
        # Strip poison-generating flags: nuw, nsw, exact, disjoint
        rest = re.sub(r"^(?:(?:nuw|nsw|exact|disjoint)\s+)+", "", rest)
        ty, rest = _consume_llvm_type(rest)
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
                ),
                None,
            )

    # --- ICmp ---
    if dest is not None and rhs.startswith("icmp "):
        m_icmp = re.match(r"^icmp\s+([a-z]+)\s+(.+)$", rhs)
        if m_icmp:
            pred = m_icmp.group(1)
            ty, rest = _consume_llvm_type(m_icmp.group(2))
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

    # --- Select ---
    if dest is not None and rhs.startswith("select "):
        parts = _split_top_level(rhs[7:])
        if len(parts) == 3:
            c_ty, c_rest = _consume_llvm_type(parts[0])
            t_ty, t_rest = _consume_llvm_type(parts[1])
            f_ty, f_rest = _consume_llvm_type(parts[2])
            env_types[dest] = t_ty
            return (
                SelectInst(
                    dest=dest,
                    ty=t_ty,
                    cond=parse_operand(c_rest, c_ty),
                    true_val=parse_operand(t_rest, t_ty),
                    false_val=parse_operand(f_rest, f_ty),
                    loc=loc,
                ),
                None,
            )

    # --- Casts (zext / sext / trunc) ---
    if dest is not None and m_op and m_op.group(1) in _CAST_OPS:
        op = m_op.group(1)
        rest = re.sub(r"^(?:nneg\s+)+", "", m_op.group(2))
        m_cast = re.match(r"^(.+?)\s+to\s+(.+)$", rest)
        if m_cast:
            src_ty, val_rest = _consume_llvm_type(m_cast.group(1))
            dst_ty = parse_llvm_type(m_cast.group(2))
            env_types[dest] = dst_ty
            return (
                CastInst(
                    dest=dest,
                    op=op,
                    src_ty=src_ty,
                    dst_ty=dst_ty,
                    val=parse_operand(val_rest, src_ty),
                    loc=loc,
                ),
                None,
            )

    # --- ExtractValue (e.g. Span length extraction `{ ptr, i64 }, 1`) ---
    if dest is not None and rhs.startswith("extractvalue "):
        agg_ty, rest = _consume_llvm_type(rhs[len("extractvalue ") :])
        parts = _split_top_level(rest)
        if len(parts) >= 2:
            agg_op = parse_operand(parts[0], agg_ty)
            indices = tuple(int(p) for p in parts[1:] if p.isdigit())
            field_ty = agg_ty
            for idx in indices:
                if field_ty.kind == "struct" and idx < len(field_ty.fields):
                    field_ty = field_ty.fields[idx]
                else:
                    field_ty = OTHER_TYPE
                    break
            env_types[dest] = field_ty
            return (
                ExtractValueInst(dest=dest, ty=field_ty, agg=agg_op, indices=indices, loc=loc),
                None,
            )

    # --- InsertValue (e.g. constructing a Span `{ ptr, i64 }`) ---
    if dest is not None and rhs.startswith("insertvalue "):
        agg_ty, rest = _consume_llvm_type(rhs[len("insertvalue ") :])
        parts = _split_top_level(rest)
        if len(parts) >= 3:
            agg_op = parse_operand(parts[0], agg_ty)
            val_ty, val_rest = _consume_llvm_type(parts[1])
            val_op = parse_operand(val_rest, val_ty)
            indices = tuple(int(p) for p in parts[2:] if p.isdigit())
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
    if dest is not None and rhs.startswith("getelementptr "):
        gep_rest = re.sub(
            r"^(?:(?:inbounds|nuw|nusw)\s+)+", "", rhs[len("getelementptr ") :].strip()
        )
        parts = _split_top_level(gep_rest)
        if len(parts) == 3:
            elem_bytes = _llvm_type_byte_size(parts[0])
            base_ty, base_rest = _consume_llvm_type(parts[1])
            idx_ty, idx_rest = _consume_llvm_type(parts[2])
            if elem_bytes is not None and base_ty.kind == "ptr" and idx_ty.kind == "int":
                env_types[dest] = PTR_TYPE
                return (
                    GepInst(
                        dest=dest,
                        base=parse_operand(base_rest, PTR_TYPE),
                        elem_bytes=elem_bytes,
                        index=parse_operand(idx_rest, idx_ty),
                        loc=loc,
                    ),
                    None,
                )

    # --- Calls (mover markers, recognized LLVM intrinsics, or user calls) ---
    m_call = re.match(r"^(?:(?:musttail|tail|notail)\s+)?call\s+(?:fastcc\s+|ccc\s+)?(.+)$", rhs)
    if m_call:
        call_body = _strip_param_attrs(m_call.group(1))
        ret_ty, rest = _consume_llvm_type(call_body)
        # Callee name is `@name` or `@"quoted name"` followed by `(...)`
        m_callee = re.match(r'^(@(?:"[^"]*"|[^\s(]+))\s*\((.*)\)\s*(?:#\d+)?$', rest)
        if m_callee:
            callee = _extract_callee_name(m_callee.group(1))
            args = _parse_call_args(m_callee.group(2))

            # 1) Mover contract markers
            if callee == "__mover_divergent" and len(args) == 1:
                return DivergentMarkInst(val=args[0], loc=loc, ir_line=ir_line), None
            if callee == "__mover_requires" and len(args) == 1:
                return ContractInst(kind="requires", cond=args[0], loc=loc, ir_line=ir_line), None
            if callee == "__mover_ensures" and len(args) == 1:
                return ContractInst(kind="ensures", cond=args[0], loc=loc, ir_line=ir_line), None
            if callee == "__mover_prove" and len(args) == 1:
                return ContractInst(kind="prove", cond=args[0], loc=loc, ir_line=ir_line), None
            if callee == "__mover_invariant" and len(args) == 1:
                return (
                    ContractInst(kind="invariant", cond=args[0], loc=loc, ir_line=ir_line),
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

            # 1b) Mover pointer contract markers (aligned / nonnull / disjoint)
            if callee == "__mover_requires_aligned" and len(args) == 2 and args[1].const_int:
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
            if callee == "__mover_prove_aligned" and len(args) == 2 and args[1].const_int:
                return (
                    PtrContractInst(
                        kind="prove_aligned",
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
                    PtrContractInst(kind="prove_nonnull", ptr_a=args[0], loc=loc, ir_line=ir_line),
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
                callee in ("__mover_requires_disjoint_slices", "__mover_prove_disjoint_slices")
                and len(args) == 6
                and args[2].const_int is not None
                and args[5].const_int is not None
            ):
                kind_lit = (
                    "requires_disjoint_slices"
                    if callee == "__mover_requires_disjoint_slices"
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

            # 2) Recognized LLVM scalar intrinsics
            if dest is not None:
                for prefix, intr_name in _INTRINSIC_PREFIXES.items():
                    if callee.startswith(prefix):
                        env_types[dest] = ret_ty
                        return (
                            IntrinsicInst(
                                dest=dest,
                                name=intr_name,
                                ty=ret_ty,
                                args=tuple(args),
                                loc=loc,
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
        # Infer result type if possible (e.g. `load i64, ...`)
        res_ty = OTHER_TYPE
        if rhs.startswith("load "):
            res_ty, _ = _consume_llvm_type(rhs[5:])
        elif rhs.startswith(("alloca ", "getelementptr ")):
            res_ty = PTR_TYPE
        env_types[dest] = res_ty
        return UnknownInst(dest=dest, ty=res_ty, raw=cleaned, loc=loc, ir_line=ir_line), None

    if rhs.startswith(("store ", "fence ", "atomicrmw ", "cmpxchg ")):
        return UnknownInst(dest=None, ty=VOID_TYPE, raw=cleaned, loc=loc, ir_line=ir_line), None

    return None, None


# ---------------------------------------------------------------------------
# Function & Module parsing
# ---------------------------------------------------------------------------

_DEFINE_RE = re.compile(
    r"^define\s+(?:(?:internal|private|dso_local|linkonce_odr|weak_odr|external|"
    r"hidden|protected|unnamed_addr|local_unnamed_addr|fastcc|ccc|"
    r"ptx_kernel|ptx_device|amdgpu_kernel|spir_kernel)\s+)*"
    r'(.+?)\s+(@(?:"[^"]*"|[^\s(]+))\s*\((.*)\)\s*(?:[^\{]*?)(?:!dbg\s*!(\d+))?\s*\{\s*$'
)


def _parse_params(params_str: str) -> list[Param]:
    if not params_str.strip():
        return []
    params: list[Param] = []
    for idx, raw_p in enumerate(_split_top_level(params_str)):
        ty, rest = _consume_llvm_type(raw_p)
        rest = _strip_param_attrs(rest)
        m_name = re.search(r"(%[A-Za-z0-9_.$-]+)", rest)
        name = m_name.group(1) if m_name else f"%{idx}"
        params.append(Param(name=name, ty=ty))
    return params


def _is_user_file(
    file_path: str | None,
    target_source: str | None,
    linkage_name: str = "",
) -> bool:
    if not file_path or file_path == "<unknown>":
        return False
    if file_path.startswith("Mojo/stdlib/") or "/stdlib/" in file_path:
        return False
    if file_path.endswith(("mover/contracts.mojo", "mover/gpu.mojo")):
        return False
    if target_source:
        if file_path.endswith(target_source) or target_source.endswith(file_path):
            return True
        # Handle Mojo incremental cache hits where `!DIFile` retains an older
        # directory path for the same source filename and module stem.
        target_p = Path(target_source)
        file_p = Path(file_path)
        return file_p.name == target_p.name and (
            not linkage_name or linkage_name.startswith((f"{target_p.stem}::", f"{target_p.stem}_"))
        )
    return True


def parse_llvm_ir(ir_text: str, target_source: str | None = None) -> VIRModule:
    """Parse an LLVM IR text module into a `VIRModule`."""
    lines = ir_text.splitlines()
    dbg = _parse_debug_tables(lines)

    src_file = target_source or ""
    for line in lines[:20]:
        m_sf = re.match(r'^source_filename\s*=\s*"([^"]+)"', line)
        if m_sf and not src_file:
            src_file = m_sf.group(1)
            break

    module = VIRModule(source_file=src_file)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.startswith("define "):
            i += 1
            continue

        m_def = _DEFINE_RE.match(line)
        if not m_def:
            i += 1
            continue

        ret_ty_str = _strip_param_attrs(m_def.group(1))
        ret_ty = parse_llvm_type(ret_ty_str)
        linkage_name = _extract_callee_name(m_def.group(2))
        params = _parse_params(m_def.group(3))
        dbg_id = int(m_def.group(4)) if m_def.group(4) else None

        display_name = _demangle_display_name(linkage_name)
        fn_loc: SourceLoc | None = None
        is_user = False
        if dbg_id is not None and dbg_id in dbg.subprograms:
            sp_name, sp_file_id, sp_line = dbg.subprograms[dbg_id]
            sp_file = dbg.files.get(sp_file_id)
            if sp_name:
                display_name = sp_name
            if sp_file:
                fn_loc = SourceLoc(file=sp_file, line=sp_line)
            is_user = _is_user_file(sp_file, target_source, linkage_name=linkage_name)
            # Also verify `main` and Mojo's `__wrap_and_execute_main` wrapper for user `main()`.
            if linkage_name == "main" or "__wrap_and_execute_main" in linkage_name:
                is_user = True
                if "__wrap_and_execute_main" in linkage_name:
                    display_name = "main"
        elif not linkage_name.startswith(("std::", "KGEN_", "__mover_")):
            is_user = True

        # Entry block label in LLVM unnamed-numbering is `%{len(params)}`
        # (because params take %0 .. %{len(params)-1}, then entry block gets the next number).
        define_line = i + 1
        entry_label = str(len(params))
        blocks: list[BasicBlock] = [BasicBlock(label=entry_label)]
        env_types: dict[str, VIRType] = {p.name: p.ty for p in params}

        i += 1
        end_line = define_line
        while i < n:
            body_line = lines[i]
            if body_line.startswith("}"):
                end_line = i + 1
                i += 1
                break
            m_lbl = _LABEL_RE.match(body_line)
            if m_lbl:
                lbl = m_lbl.group(1).strip('"')
                if not blocks[-1].instructions and blocks[-1].terminator is None:
                    blocks[-1].label = lbl
                else:
                    blocks.append(BasicBlock(label=lbl))
            else:
                inst, term = _parse_instruction(body_line, dbg, env_types, ir_line=i + 1)
                if inst is not None:
                    blocks[-1].instructions.append(inst)
                if term is not None:
                    blocks[-1].terminator = term
            i += 1

        module.functions[linkage_name] = VIRFunction(
            name=linkage_name,
            display_name=display_name,
            params=params,
            ret_ty=ret_ty,
            blocks=blocks,
            loc=fn_loc,
            is_user_defined=is_user,
            ir_define_line=define_line,
            ir_end_line=end_line,
        )

    return module
