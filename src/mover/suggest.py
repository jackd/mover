"""Read-only contract discovery assistant (`mover suggest`).

Scans a `VIRModule` alongside Z3-proven `ProvenModuleFacts` to identify missed
optimization opportunities (under-aligned vector loads/stores, unrewritten signed
`sdiv`/`srem`, unfolded inner-loop bounds guards, potentially aliasing pointers,
and unflagged floating-point hot ops) and proposes minimal `requires*` contracts.

Strict zero-false-promises discipline:
- Read-only analysis: never edits source files or writes compiled artifacts.
- Never proposes `axiom` / `axiom_*`; only proposes `requires*` preconditions
  with explicit trust-boundary notes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from mover.diagnostics import extract_mojo_param_names, read_source_line
from mover.prover import (
    ProvenFunctionFacts,
    ProvenModuleFacts,
    VerificationReport,
    _find_natural_loops,
    _is_ptr_len_struct,
    _parse_load_store_access,
    _parse_load_store_raw,
    verify_module,
)
from mover.vir import (
    BinOpInst,
    CastInst,
    CondBrTerm,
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
    PhiInst,
    PtrContractInst,
    SelectInst,
    SourceLoc,
    UnknownInst,
    VIRFunction,
    VIRModule,
)

__all__ = [
    "ContractSuggestion",
    "SuggestReport",
    "SuggestionCategory",
    "suggest_contracts_for_module",
]

SuggestionCategory = Literal["alignment", "div_rem", "loop_bounds", "aliasing", "float_math"]
SuggestionImpact = Literal["high", "medium", "low"]

_CATEGORY_ORDER: dict[SuggestionCategory, int] = {
    "alignment": 0,
    "div_rem": 1,
    "loop_bounds": 2,
    "aliasing": 3,
    "float_math": 4,
}

_CATEGORY_IMPACT: dict[SuggestionCategory, SuggestionImpact] = {
    "alignment": "high",
    "div_rem": "high",
    "loop_bounds": "medium",
    "aliasing": "medium",
    "float_math": "low",
}

_DEFAULT_TRUST_NOTE = (
    "Entrypoint precondition: verify at all call sites or audit as a trust boundary."
)
_ALIASING_TRUST_NOTE = (
    "Entrypoint precondition: verify at all call sites or audit as a trust boundary; "
    "use requires_disjoint_slices if both pointers can reference the same allocation."
)

_FP_SQRT_INTRINSICS = frozenset({"fp_sqrt", "fp_rsqrt", "fp_rsqrt_ftz"})
_FP_REDUCE_INTRINSICS = frozenset(
    {
        "fp_maxnum",
        "fp_minnum",
        "fp_maximum",
        "fp_minimum",
        "fp_reduce_fmax",
        "fp_reduce_fmin",
    }
)
_UNKNOWN_FP_INTRINSIC_RE = re.compile(
    r"@(llvm\.sqrt\.|llvm\.nvvm\.rsqrt|llvm\.maxnum\.|llvm\.minnum\.|"
    r"llvm\.vector\.reduce\.fmax\.|llvm\.vector\.reduce\.fmin\.)"
)
_STORE_START_RE = re.compile(r"^\s*store\b")


@dataclass(frozen=True)
class ContractSuggestion:
    """A single proposed `requires*` contract for a missed optimization site."""

    category: SuggestionCategory
    function: str
    loc: SourceLoc | None
    fn_loc: SourceLoc | None
    ir_line: int
    snippet: str | None
    contract_comment: str
    contract_mojo: str
    reason: str
    expected_unlock: str
    trust_note: str

    @property
    def impact(self) -> SuggestionImpact:
        """Estimated optimization impact tier (`high`, `medium`, `low`)."""
        return _CATEGORY_IMPACT[self.category]


@dataclass
class SuggestReport:
    """Read-only contract discovery report for a Mojo module."""

    source_file: str
    functions_scanned: list[str] = field(default_factory=list)
    suggestions: list[ContractSuggestion] = field(default_factory=list)
    already_proven_summary: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to the stable `--json` schema."""
        return {
            "source_file": self.source_file,
            "functions_scanned": len(self.functions_scanned),
            "already_proven_summary": dict(self.already_proven_summary),
            "suggestions": [
                {
                    "category": s.category,
                    "impact": s.impact,
                    "function": s.function,
                    "ir_line": s.ir_line,
                    "line": (
                        s.loc.line
                        if s.loc is not None
                        else (s.fn_loc.line if s.fn_loc is not None else None)
                    ),
                    "contract_comment": s.contract_comment,
                    "contract_mojo": s.contract_mojo,
                    "reason": s.reason,
                    "expected_unlock": s.expected_unlock,
                    "trust_note": s.trust_note,
                }
                for s in self.suggestions
            ],
        }

    def format_text(self, *, style: Literal["comments", "mojo"] = "comments") -> str:
        """Render a concise human-readable report in `comments` or `mojo` style."""
        lines: list[str] = [f"mover suggest: {self.source_file}"]
        lines.append(
            f"Functions scanned ({len(self.functions_scanned)}): "
            + (", ".join(self.functions_scanned) if self.functions_scanned else "(none)")
        )
        proven_parts = [f"{k}={v}" for k, v in self.already_proven_summary.items() if v > 0]
        if proven_parts:
            lines.append("Already proven: " + ", ".join(proven_parts))

        if not self.suggestions:
            lines.append("No missing contract opportunities detected.")
            return "\n".join(lines)

        lines.append(f"Suggestions ({len(self.suggestions)}):")
        for idx, s in enumerate(self.suggestions, start=1):
            contract = s.contract_comment if style == "comments" else s.contract_mojo
            loc_str = (
                s.loc.format()
                if s.loc is not None
                else (s.fn_loc.format() if s.fn_loc is not None else f"IR:{s.ir_line}")
            )
            lines.append(f"  {idx}. [{s.category} | impact={s.impact}] {s.function} ({loc_str})")
            lines.append(f"     Propose : {contract}")
            lines.append(f"     Reason  : {s.reason}")
            lines.append(f"     Unlocks : {s.expected_unlock}")
            if s.snippet:
                lines.append(f"     Source  : {s.snippet}")
            lines.append(f"     Trust   : {s.trust_note}")
        return "\n".join(lines)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _clean_param_fallback(ssa_name: str, idx: int) -> str:
    raw = ssa_name.lstrip("%").strip('"')
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", raw):
        return raw
    return f"arg{idx}"


def _build_param_map(fn: VIRFunction) -> dict[str, tuple[int, str]]:
    """Map parameter SSA name -> `(param_index, mojo_param_name)`."""
    mojo_names = extract_mojo_param_names(fn.loc)
    param_map: dict[str, tuple[int, str]] = {}
    for idx, param in enumerate(fn.params):
        name = mojo_names[idx] if idx < len(mojo_names) else _clean_param_fallback(param.name, idx)
        param_map[param.name] = (idx, name)
    return param_map


def _build_def_map(fn: VIRFunction) -> dict[str, Instruction]:
    defs: dict[str, Instruction] = {}
    for blk in fn.blocks:
        for inst in blk.instructions:
            dest = getattr(inst, "dest", None)
            if isinstance(dest, str) and dest:
                defs[dest] = inst
    return defs


def _backtrace_params(
    op: Operand | str | None,
    param_map: dict[str, tuple[int, str]],
    def_map: dict[str, Instruction],
    *,
    trace_arith: bool = False,
    trace_loads: bool = False,
    max_depth: int = 16,
) -> list[tuple[int, str]]:
    """Trace an SSA operand backward to root `(param_idx, param_name)` pairs."""
    var = op.var if isinstance(op, Operand) else op
    if not var:
        return []

    found: list[tuple[int, str]] = []
    seen_params: set[int] = set()
    visited: set[str] = set()

    def _visit(cur: str, depth: int) -> None:
        if depth > max_depth or cur in visited:
            return
        visited.add(cur)
        if cur in param_map:
            p_idx, p_name = param_map[cur]
            if p_idx not in seen_params:
                seen_params.add(p_idx)
                found.append((p_idx, p_name))
            return

        inst = def_map.get(cur)
        if inst is None:
            return

        if isinstance(inst, GepInst):
            if inst.base.var:
                _visit(inst.base.var, depth + 1)
        elif isinstance(inst, ExtractValueInst):
            if inst.agg.var:
                _visit(inst.agg.var, depth + 1)
        elif isinstance(inst, InsertValueInst):
            if inst.val.var:
                _visit(inst.val.var, depth + 1)
            if inst.agg.var:
                _visit(inst.agg.var, depth + 1)
        elif isinstance(inst, CastInst):
            if inst.val.var:
                _visit(inst.val.var, depth + 1)
        elif isinstance(inst, PhiInst):
            for inc_op, _ in inst.incoming:
                if inc_op.var:
                    _visit(inc_op.var, depth + 1)
        elif isinstance(inst, SelectInst):
            if inst.true_val.var:
                _visit(inst.true_val.var, depth + 1)
            if inst.false_val.var:
                _visit(inst.false_val.var, depth + 1)
        elif isinstance(inst, FPUnaryInst):
            if trace_arith and inst.val.var:
                _visit(inst.val.var, depth + 1)
        elif isinstance(inst, (BinOpInst, FPBinOpInst)):
            if trace_arith:
                if inst.lhs.var:
                    _visit(inst.lhs.var, depth + 1)
                if inst.rhs.var:
                    _visit(inst.rhs.var, depth + 1)
        elif isinstance(inst, IntrinsicInst):
            if trace_arith:
                for arg in inst.args:
                    if arg.var:
                        _visit(arg.var, depth + 1)
        elif isinstance(inst, UnknownInst) and trace_loads:
            parsed = _parse_load_store_raw(inst.raw)
            if parsed is not None:
                _visit(parsed[0], depth + 1)

    _visit(var, 0)
    return found


def _extract_gep_row_stride_param(
    ptr_ssa: str,
    param_map: dict[str, tuple[int, str]],
    def_map: dict[str, Instruction],
    target_align: int,
) -> tuple[str, int] | None:
    """If `ptr_ssa` comes from a `GepInst` with `row * stride_param`, return `(param, elem_mod)`."""
    visited: set[str] = set()
    cur: str | None = ptr_ssa
    for _ in range(8):
        if not cur or cur in visited:
            return None
        visited.add(cur)
        inst = def_map.get(cur)
        if isinstance(inst, CastInst):
            cur = inst.val.var
            continue
        if isinstance(inst, GepInst):
            elem_bytes = max(1, inst.elem_bytes)
            if target_align > elem_bytes and target_align % elem_bytes == 0:
                elem_mod = target_align // elem_bytes
                # Look for `mul` in the index expression referencing an int param
                idx_inst = def_map.get(inst.index.var) if inst.index.var else None
                queue: list[Instruction] = [idx_inst] if idx_inst is not None else []
                seen_idx: set[str] = set()
                while queue:
                    node = queue.pop(0)
                    if isinstance(node, BinOpInst) and node.op == "mul":
                        for side in (node.lhs, node.rhs):
                            if side.var and side.var in param_map:
                                return param_map[side.var][1], elem_mod
                            if side.var:
                                sub = _backtrace_params(side, param_map, def_map)
                                if len(sub) == 1:
                                    return sub[0][1], elem_mod
                    elif isinstance(node, BinOpInst) and node.op in ("add", "sub"):
                        for side in (node.lhs, node.rhs):
                            if side.var and side.var not in seen_idx:
                                seen_idx.add(side.var)
                                sub_inst = def_map.get(side.var)
                                if sub_inst is not None:
                                    queue.append(sub_inst)
            cur = inst.base.var
            continue
        break
    return None


def _is_param_nonneg(fn_facts: ProvenFunctionFacts | None, param_idx: int) -> bool:
    if fn_facts is None:
        return False
    rng = fn_facts.param_ranges.get(param_idx)
    return rng is not None and rng[1] >= 0


def _extract_const_stride(
    op: Operand,
    def_map: dict[str, Instruction],
    *,
    max_depth: int = 8,
) -> int | None:
    """Find a small power-of-2 multiplicative stride (>= 2) in an index expression."""
    if not op.var:
        return None
    visited: set[str] = set()

    def _walk(cur: str, depth: int) -> int | None:
        if depth > max_depth or cur in visited:
            return None
        visited.add(cur)
        inst = def_map.get(cur)
        if inst is None:
            return None
        if isinstance(inst, BinOpInst):
            if inst.op == "mul":
                for side in (inst.lhs, inst.rhs):
                    if (
                        side.const_int is not None
                        and side.const_int >= 2
                        and _is_power_of_two(side.const_int)
                    ):
                        return side.const_int
            elif (
                inst.op == "shl"
                and inst.rhs.const_int is not None
                and 1 <= inst.rhs.const_int <= 10
            ):
                return 1 << inst.rhs.const_int
            if inst.op in ("add", "sub", "mul"):
                for side in (inst.lhs, inst.rhs):
                    if side.var:
                        res = _walk(side.var, depth + 1)
                        if res is not None:
                            return res
        elif isinstance(inst, CastInst) and inst.val.var:
            return _walk(inst.val.var, depth + 1)
        return None

    return _walk(op.var, 0)


def _depends_on_loop_phi(
    op: Operand,
    loop_headers: set[str],
    def_map: dict[str, Instruction],
    phi_block_map: dict[str, str],
    *,
    max_depth: int = 10,
) -> bool:
    """Return True if `op` transitively depends on a `PhiInst` in one of `loop_headers`."""
    if not op.var:
        return False
    visited: set[str] = set()

    def _walk(cur: str, depth: int) -> bool:
        if depth > max_depth or cur in visited:
            return False
        visited.add(cur)
        if phi_block_map.get(cur) in loop_headers:
            return True
        inst = def_map.get(cur)
        if inst is None:
            return False
        if isinstance(inst, BinOpInst):
            return bool(
                (inst.lhs.var and _walk(inst.lhs.var, depth + 1))
                or (inst.rhs.var and _walk(inst.rhs.var, depth + 1))
            )
        if isinstance(inst, CastInst):
            return bool(inst.val.var and _walk(inst.val.var, depth + 1))
        if isinstance(inst, SelectInst):
            return bool(
                (inst.true_val.var and _walk(inst.true_val.var, depth + 1))
                or (inst.false_val.var and _walk(inst.false_val.var, depth + 1))
            )
        if isinstance(inst, PhiInst):
            return any(inc.var and _walk(inc.var, depth + 1) for inc, _ in inst.incoming)
        return False

    return _walk(op.var, 0)


def _is_span_len_operand(
    op: Operand,
    fn: VIRFunction,
    param_map: dict[str, tuple[int, str]],
    def_map: dict[str, Instruction],
) -> str | None:
    """Return Span parameter name if `op` extracts field 1 (length) of a `{ptr, i64}` param."""
    if not op.var:
        return None
    inst = def_map.get(op.var)
    if isinstance(inst, CastInst) and inst.val.var:
        inst = def_map.get(inst.val.var)
    if isinstance(inst, ExtractValueInst) and inst.indices == (1,):
        agg_params = _backtrace_params(inst.agg, param_map, def_map)
        for p_idx, p_name in agg_params:
            if p_idx < len(fn.params) and _is_ptr_len_struct(fn.params[p_idx].ty):
                return p_name
    return None


def _collect_existing_fp_contracts(
    fn: VIRFunction,
    param_map: dict[str, tuple[int, str]],
    def_map: dict[str, Instruction],
) -> set[tuple[str, str]]:
    """Return `(kind_suffix, param_name)` already present via `FPContractInst`."""
    existing: set[tuple[str, str]] = set()
    for blk in fn.blocks:
        for inst in blk.instructions:
            if not isinstance(inst, FPContractInst):
                continue
            if not inst.kind.startswith(("requires_", "axiom_")):
                continue
            suffix = inst.kind.split("_", 1)[1]  # isfinite / positive / nonneg
            for _, p_name in _backtrace_params(inst.val, param_map, def_map):
                existing.add((suffix, p_name))
                if suffix in ("positive", "nonneg"):
                    existing.add(("isfinite", p_name))
    return existing


def _collect_existing_disjoint_pairs(
    fn: VIRFunction,
    param_map: dict[str, tuple[int, str]],
    def_map: dict[str, Instruction],
) -> set[tuple[int, int]]:
    """Return symmetric `(idx_a, idx_b)` pairs already declared via `*_disjoint` contracts."""
    pairs: set[tuple[int, int]] = set()
    for blk in fn.blocks:
        for inst in blk.instructions:
            if not isinstance(inst, PtrContractInst):
                continue
            if inst.kind not in ("requires_disjoint", "axiom_disjoint"):
                continue
            if inst.ptr_b is None:
                continue
            roots_a = _backtrace_params(inst.ptr_a, param_map, def_map)
            roots_b = _backtrace_params(inst.ptr_b, param_map, def_map)
            for idx_a, _ in roots_a:
                for idx_b, _ in roots_b:
                    if idx_a != idx_b:
                        pairs.add((idx_a, idx_b))
                        pairs.add((idx_b, idx_a))
    return pairs


def _should_scan_function(fn: VIRFunction, *, total_user_fns: int) -> bool:
    if not fn.is_user_defined:
        return False
    disp = fn.display_name
    if disp.startswith("__mover_") or disp.startswith("_mover_"):
        return False
    # Skip thin driver `main()` when other user functions exist, unless `main` has loops.
    return not (
        disp in ("main", "__mojo_main_prototype")
        and total_user_fns > 1
        and not _find_natural_loops(fn)
    )


def _analyze_function(
    fn: VIRFunction,
    fn_facts: ProvenFunctionFacts | None,
) -> list[ContractSuggestion]:
    """Run all 5 opportunity detectors on a single user-defined `VIRFunction`."""
    param_map = _build_param_map(fn)
    def_map = _build_def_map(fn)
    disp = "main" if fn.display_name == "__mojo_main_prototype" else fn.display_name
    raw_suggestions: list[ContractSuggestion] = []

    mem_upgraded = fn_facts.mem_align_upgrades if fn_facts is not None else {}
    param_align = fn_facts.param_align if fn_facts is not None else {}
    div_rewrites = fn_facts.div_rem_rewrites if fn_facts is not None else {}
    branch_folds = fn_facts.branch_folds if fn_facts is not None else {}
    param_noalias = fn_facts.param_noalias if fn_facts is not None else frozenset()
    disjoint_scopes = fn_facts.disjoint_slice_scopes if fn_facts is not None else ()
    fp_flags = fn_facts.fp_fast_math_flags if fn_facts is not None else {}
    existing_fp = _collect_existing_fp_contracts(fn, param_map, def_map)
    existing_disjoint_pairs = _collect_existing_disjoint_pairs(fn, param_map, def_map)

    disjoint_covered_lines: set[int] = set()
    for sc in disjoint_scopes:
        disjoint_covered_lines.update(sc.lhs_load_store_lines)
        disjoint_covered_lines.update(sc.rhs_load_store_lines)

    def _add(
        *,
        category: SuggestionCategory,
        loc: SourceLoc | None,
        ir_line: int,
        contract_mojo: str,
        reason: str,
        expected_unlock: str,
        trust_note: str = _DEFAULT_TRUST_NOTE,
    ) -> None:
        # Strict zero-false-promises guardrail: never emit axiom proposals.
        assert not contract_mojo.lstrip().startswith("axiom"), (
            f"Internal error: mover suggest must never propose axioms ({contract_mojo!r})"
        )
        raw_suggestions.append(
            ContractSuggestion(
                category=category,
                function=disp,
                loc=loc,
                fn_loc=fn.loc,
                ir_line=ir_line,
                snippet=read_source_line(loc) if loc is not None else None,
                contract_comment=f"# @{contract_mojo}",
                contract_mojo=contract_mojo,
                reason=reason,
                expected_unlock=expected_unlock,
                trust_note=trust_note,
            )
        )

    # Track written pointer parameters for Detector 4 (aliasing).
    written_ptr_params: dict[int, list[tuple[int, SourceLoc | None]]] = {}

    for blk in fn.blocks:
        for inst in blk.instructions:
            # -----------------------------------------------------------------
            # Detector 1: Under-aligned loads/stores (`alignment`)
            # & write tracking for Detector 4 (`aliasing`)
            # -----------------------------------------------------------------
            if isinstance(inst, UnknownInst):
                parsed_raw = _parse_load_store_raw(inst.raw)
                if parsed_raw is not None:
                    ptr_ssa = parsed_raw[0]
                    if _STORE_START_RE.match(inst.raw) is not None:
                        for p_idx, _ in _backtrace_params(ptr_ssa, param_map, def_map):
                            if p_idx < len(fn.params) and (
                                fn.params[p_idx].ty.kind == "ptr"
                                or _is_ptr_len_struct(fn.params[p_idx].ty)
                            ):
                                written_ptr_params.setdefault(p_idx, []).append(
                                    (inst.ir_line, inst.loc)
                                )

                    parsed_acc = _parse_load_store_access(inst.raw)
                    if parsed_acc is not None and inst.ir_line not in mem_upgraded:
                        acc_ptr, acc_bytes, acc_align = parsed_acc
                        target_align = min(acc_bytes, 16)
                        if acc_bytes >= 8 and acc_align is not None and acc_align < target_align:
                            roots = _backtrace_params(acc_ptr, param_map, def_map)
                            stride_info = _extract_gep_row_stride_param(
                                acc_ptr, param_map, def_map, target_align
                            )
                            for p_idx, p_name in roots:
                                if p_idx >= len(fn.params) or not (
                                    fn.params[p_idx].ty.kind == "ptr"
                                    or _is_ptr_len_struct(fn.params[p_idx].ty)
                                ):
                                    continue
                                if param_align.get(p_idx, 0) < target_align:
                                    _add(
                                        category="alignment",
                                        loc=inst.loc,
                                        ir_line=inst.ir_line,
                                        contract_mojo=f"requires_aligned[{target_align}]({p_name})",
                                        reason=(
                                            f"{acc_bytes}-byte load/store through `{p_name}` "
                                            f"has align {acc_align} (< {target_align})"
                                        ),
                                        expected_unlock=(
                                            f"align {acc_align} -> align {target_align} "
                                            f"({target_align * 8}-bit aligned vector memory access)"
                                        ),
                                    )
                                elif stride_info is not None:
                                    stride_param, elem_mod = stride_info
                                    _add(
                                        category="alignment",
                                        loc=inst.loc,
                                        ir_line=inst.ir_line,
                                        contract_mojo=(
                                            f"requires({stride_param} % {elem_mod} == 0)"
                                        ),
                                        reason=(
                                            f"{acc_bytes}-byte strided load/store through "
                                            f"`{p_name}` has align {acc_align} (< {target_align}) "
                                            f"due to dynamic stride `{stride_param}`"
                                        ),
                                        expected_unlock=(
                                            f"align {acc_align} -> align {target_align} "
                                            f"(aligned row stride)"
                                        ),
                                    )

                # Fallback check for unparsed FP intrinsics in UnknownInst
                elif inst.ir_line not in fp_flags:
                    m_fp = _UNKNOWN_FP_INTRINSIC_RE.search(inst.raw)
                    if m_fp is not None:
                        intr_prefix = m_fp.group(1)
                        ssa_refs = re.findall(r"%[A-Za-z0-9_.\"]+", inst.raw)
                        arg_ssas = ssa_refs[1:] if inst.dest and ssa_refs else ssa_refs
                        for ref in arg_ssas:
                            roots = _backtrace_params(
                                ref, param_map, def_map, trace_arith=True, trace_loads=True
                            )
                            for p_idx, p_name in roots:
                                if p_idx >= len(fn.params):
                                    continue
                                pty = fn.params[p_idx].ty
                                if (
                                    "rsqrt" in intr_prefix
                                    and pty.kind == "float"
                                    and ("positive", p_name) not in existing_fp
                                ):
                                    _add(
                                        category="float_math",
                                        loc=inst.loc,
                                        ir_line=inst.ir_line,
                                        contract_mojo=f"requires_positive({p_name})",
                                        reason=(f"unflagged `{intr_prefix}` depends on `{p_name}`"),
                                        expected_unlock="attach sound `nnan ninf` fast-math flags",
                                    )
                                elif (pty.kind in ("float", "ptr") or _is_ptr_len_struct(pty)) and (
                                    "isfinite",
                                    p_name,
                                ) not in existing_fp:
                                    _add(
                                        category="float_math",
                                        loc=inst.loc,
                                        ir_line=inst.ir_line,
                                        contract_mojo=f"requires_isfinite({p_name})",
                                        reason=(f"unflagged `{intr_prefix}` depends on `{p_name}`"),
                                        expected_unlock="attach sound `nnan ninf` fast-math flags",
                                    )

            # -----------------------------------------------------------------
            # Detector 2: Unrewritten signed `sdiv` / `srem` (`div_rem`)
            # -----------------------------------------------------------------
            elif (
                isinstance(inst, BinOpInst)
                and inst.op in ("sdiv", "srem")
                and inst.ir_line not in div_rewrites
            ):
                lhs_roots = _backtrace_params(inst.lhs, param_map, def_map, trace_arith=True)
                rhs_const = inst.rhs.const_int
                if rhs_const is not None and rhs_const > 0:
                    is_pow2 = _is_power_of_two(rhs_const)
                    unlock_op = (
                        ("lshr" if inst.op == "sdiv" else "and")
                        if is_pow2
                        else ("udiv" if inst.op == "sdiv" else "urem")
                    )
                    for p_idx, p_name in lhs_roots:
                        if (
                            p_idx < len(fn.params)
                            and fn.params[p_idx].ty.kind == "int"
                            and not _is_param_nonneg(fn_facts, p_idx)
                        ):
                            _add(
                                category="div_rem",
                                loc=inst.loc,
                                ir_line=inst.ir_line,
                                contract_mojo=f"requires({p_name} >= 0)",
                                reason=(
                                    f"signed `{inst.op}` by "
                                    f"{'power-of-2 ' if is_pow2 else ''}constant {rhs_const} "
                                    f"with unproven sign of `{p_name}`"
                                ),
                                expected_unlock=(
                                    f"rewrite `{inst.op}` -> `{unlock_op}` "
                                    f"(eliminating signed division overhead)"
                                ),
                            )
                elif rhs_const is None:
                    rhs_roots = _backtrace_params(inst.rhs, param_map, def_map, trace_arith=True)
                    for p_idx, p_name in lhs_roots:
                        if (
                            p_idx < len(fn.params)
                            and fn.params[p_idx].ty.kind == "int"
                            and not _is_param_nonneg(fn_facts, p_idx)
                        ):
                            _add(
                                category="div_rem",
                                loc=inst.loc,
                                ir_line=inst.ir_line,
                                contract_mojo=f"requires({p_name} >= 0)",
                                reason=(
                                    f"signed `{inst.op}` with unproven dividend sign on `{p_name}`"
                                ),
                                expected_unlock=f"enable unsigned/shift lowering of `{inst.op}`",
                            )
                    for p_idx, p_name in rhs_roots:
                        if p_idx < len(fn.params) and fn.params[p_idx].ty.kind == "int":
                            _add(
                                category="div_rem",
                                loc=inst.loc,
                                ir_line=inst.ir_line,
                                contract_mojo=(
                                    f"requires({p_name} > 0 and ({p_name} & ({p_name} - 1)) == 0)"
                                ),
                                reason=f"signed `{inst.op}` with dynamic divisor `{p_name}`",
                                expected_unlock=(
                                    f"rewrite `{inst.op}` -> shift/mask "
                                    f"(or `requires({p_name} > 0)` for unsigned lowering)"
                                ),
                            )

            # -----------------------------------------------------------------
            # Detector 5: Unflagged FP hot ops (`float_math`)
            # -----------------------------------------------------------------
            elif isinstance(inst, FPBinOpInst) and inst.op == "fdiv":
                if inst.ir_line not in fp_flags and "nnan" not in inst.fast_math_flags:
                    rhs_roots = _backtrace_params(
                        inst.rhs, param_map, def_map, trace_arith=True, trace_loads=True
                    )
                    emitted_div = False
                    for p_idx, p_name in rhs_roots:
                        if p_idx >= len(fn.params):
                            continue
                        pty = fn.params[p_idx].ty
                        if pty.kind == "float" and ("positive", p_name) not in existing_fp:
                            _add(
                                category="float_math",
                                loc=inst.loc,
                                ir_line=inst.ir_line,
                                contract_mojo=f"requires_positive({p_name})",
                                reason=f"unflagged `fdiv` divisor depends on `{p_name}`",
                                expected_unlock="attach sound `nnan` fast-math flag to `fdiv`",
                            )
                            emitted_div = True
                        elif (pty.kind == "ptr" or _is_ptr_len_struct(pty)) and (
                            "isfinite",
                            p_name,
                        ) not in existing_fp:
                            _add(
                                category="float_math",
                                loc=inst.loc,
                                ir_line=inst.ir_line,
                                contract_mojo=f"requires_isfinite({p_name})",
                                reason=f"unflagged `fdiv` divisor depends on buffer `{p_name}`",
                                expected_unlock="attach sound `nnan` fast-math flag to `fdiv`",
                            )
                            emitted_div = True
                    if not emitted_div:
                        lhs_roots = _backtrace_params(
                            inst.lhs, param_map, def_map, trace_arith=True, trace_loads=True
                        )
                        for p_idx, p_name in lhs_roots:
                            if p_idx >= len(fn.params):
                                continue
                            pty = fn.params[p_idx].ty
                            if (pty.kind in ("float", "ptr") or _is_ptr_len_struct(pty)) and (
                                "isfinite",
                                p_name,
                            ) not in existing_fp:
                                _add(
                                    category="float_math",
                                    loc=inst.loc,
                                    ir_line=inst.ir_line,
                                    contract_mojo=f"requires_isfinite({p_name})",
                                    reason=f"unflagged `fdiv` dividend depends on `{p_name}`",
                                    expected_unlock=(
                                        "attach sound `nnan` fast-math flag to `fdiv`"
                                    ),
                                )

            elif isinstance(inst, IntrinsicInst) and inst.ir_line not in fp_flags:
                if inst.name in _FP_SQRT_INTRINSICS and inst.args:
                    arg_roots = _backtrace_params(
                        inst.args[0], param_map, def_map, trace_arith=True, trace_loads=True
                    )
                    for p_idx, p_name in arg_roots:
                        if p_idx >= len(fn.params):
                            continue
                        pty = fn.params[p_idx].ty
                        if pty.kind == "float" and ("positive", p_name) not in existing_fp:
                            _add(
                                category="float_math",
                                loc=inst.loc,
                                ir_line=inst.ir_line,
                                contract_mojo=f"requires_positive({p_name})",
                                reason=f"unflagged `{inst.name}` argument depends on `{p_name}`",
                                expected_unlock=(
                                    f"attach sound `nnan ninf` fast-math flags to `{inst.name}`"
                                ),
                            )
                        elif (pty.kind == "ptr" or _is_ptr_len_struct(pty)) and (
                            "isfinite",
                            p_name,
                        ) not in existing_fp:
                            _add(
                                category="float_math",
                                loc=inst.loc,
                                ir_line=inst.ir_line,
                                contract_mojo=f"requires_isfinite({p_name})",
                                reason=(
                                    f"unflagged `{inst.name}` argument depends on buffer `{p_name}`"
                                ),
                                expected_unlock=(
                                    f"attach sound `nnan ninf` fast-math flags to `{inst.name}`"
                                ),
                            )
                elif inst.name in _FP_REDUCE_INTRINSICS:
                    for arg in inst.args:
                        arg_roots = _backtrace_params(
                            arg, param_map, def_map, trace_arith=True, trace_loads=True
                        )
                        for p_idx, p_name in arg_roots:
                            if p_idx >= len(fn.params):
                                continue
                            pty = fn.params[p_idx].ty
                            if (pty.kind in ("float", "ptr") or _is_ptr_len_struct(pty)) and (
                                "isfinite",
                                p_name,
                            ) not in existing_fp:
                                _add(
                                    category="float_math",
                                    loc=inst.loc,
                                    ir_line=inst.ir_line,
                                    contract_mojo=f"requires_isfinite({p_name})",
                                    reason=(
                                        f"unflagged `{inst.name}` operates on unproven floats "
                                        f"from `{p_name}`"
                                    ),
                                    expected_unlock=(
                                        f"attach sound `nnan ninf` fast-math flags to `{inst.name}`"
                                    ),
                                )

            elif (
                isinstance(inst, FCmpInst)
                and inst.ir_line not in fp_flags
                and "nnan" not in inst.fast_math_flags
            ):
                for side in (inst.lhs, inst.rhs):
                    side_roots = _backtrace_params(
                        side, param_map, def_map, trace_arith=True, trace_loads=True
                    )
                    for p_idx, p_name in side_roots:
                        if p_idx >= len(fn.params):
                            continue
                        pty = fn.params[p_idx].ty
                        if (pty.kind in ("float", "ptr") or _is_ptr_len_struct(pty)) and (
                            "isfinite",
                            p_name,
                        ) not in existing_fp:
                            _add(
                                category="float_math",
                                loc=inst.loc,
                                ir_line=inst.ir_line,
                                contract_mojo=f"requires_isfinite({p_name})",
                                reason=(
                                    f"unflagged `fcmp {inst.pred}` compares unproven floats "
                                    f"from `{p_name}`"
                                ),
                                expected_unlock=(
                                    "attach sound `nnan ninf` fast-math flags to `fcmp`"
                                ),
                            )

    # -------------------------------------------------------------------------
    # Detector 3: Unfolded inner-loop bounds checks (`loop_bounds`)
    # -------------------------------------------------------------------------
    loops = _find_natural_loops(fn)
    if loops:
        bmap = fn.block_map()
        phi_block_map: dict[str, str] = {}
        for blk in fn.blocks:
            for inst in blk.instructions:
                if isinstance(inst, PhiInst):
                    phi_block_map[inst.dest] = blk.label

        loop_headers = set(loops.keys())
        seen_guard_lines: set[int] = set()
        for loop in loops.values():
            for blk_lbl in sorted(loop.body):
                if blk_lbl == loop.header:
                    continue
                blk = bmap.get(blk_lbl)
                if blk is None or not isinstance(blk.terminator, CondBrTerm):
                    continue
                term = blk.terminator
                if term.ir_line in branch_folds or term.ir_line in seen_guard_lines:
                    continue
                # Skip standard bottom-tested loop-exit latch (one target is header, one exits loop)
                if blk_lbl in loop.backedge_preds and (
                    (term.true_target == loop.header and term.false_target not in loop.body)
                    or (term.false_target == loop.header and term.true_target not in loop.body)
                ):
                    continue
                if not term.cond.var:
                    continue
                cond_inst = def_map.get(term.cond.var)
                if not isinstance(cond_inst, ICmpInst):
                    continue
                if cond_inst.pred not in (
                    "slt",
                    "ult",
                    "sle",
                    "ule",
                    "sgt",
                    "ugt",
                    "sge",
                    "uge",
                ):
                    continue

                lhs_varies = _depends_on_loop_phi(
                    cond_inst.lhs, loop_headers, def_map, phi_block_map
                )
                rhs_varies = _depends_on_loop_phi(
                    cond_inst.rhs, loop_headers, def_map, phi_block_map
                )
                if lhs_varies == rhs_varies:
                    # Check if exactly one side traces directly to a param.
                    lhs_direct = _backtrace_params(cond_inst.lhs, param_map, def_map)
                    rhs_direct = _backtrace_params(cond_inst.rhs, param_map, def_map)
                    if rhs_direct and not lhs_direct:
                        idx_op, bound_op = cond_inst.lhs, cond_inst.rhs
                    elif lhs_direct and not rhs_direct:
                        idx_op, bound_op = cond_inst.rhs, cond_inst.lhs
                    else:
                        continue
                elif lhs_varies:
                    idx_op, bound_op = cond_inst.lhs, cond_inst.rhs
                else:
                    idx_op, bound_op = cond_inst.rhs, cond_inst.lhs

                seen_guard_lines.add(term.ir_line)
                span_name = _is_span_len_operand(bound_op, fn, param_map, def_map)
                stride = _extract_const_stride(idx_op, def_map)
                bound_roots = _backtrace_params(bound_op, param_map, def_map)
                idx_roots = _backtrace_params(idx_op, param_map, def_map, trace_arith=True)

                if span_name is not None:
                    # e.g. `i < len(span)` where loop bound is an int param `n`
                    int_idx_params = [
                        p_name
                        for p_idx, p_name in idx_roots
                        if p_idx < len(fn.params) and fn.params[p_idx].ty.kind == "int"
                    ]
                    if int_idx_params:
                        contract = f"requires({int_idx_params[0]} <= len({span_name}))"
                    else:
                        contract = f"requires(len({span_name}) > 0)"
                    _add(
                        category="loop_bounds",
                        loc=term.loc or cond_inst.loc,
                        ir_line=term.ir_line,
                        contract_mojo=contract,
                        reason=(
                            f"unfolded inner-loop bounds check (`icmp {cond_inst.pred}`) "
                            f"against `len({span_name})`"
                        ),
                        expected_unlock="fold inner-loop bounds check into unconditional branch",
                    )
                else:
                    for b_idx, b_name in bound_roots:
                        if b_idx >= len(fn.params) or fn.params[b_idx].ty.kind != "int":
                            continue
                        if stride is not None and stride >= 2:
                            contract = f"requires({b_name} > 0 and {b_name} % {stride} == 0)"
                            reason = (
                                f"unfolded inner-loop guard (`icmp {cond_inst.pred}`) "
                                f"against `{b_name}` with stride {stride}"
                            )
                        else:
                            other_ints = [
                                p_name
                                for p_idx, p_name in idx_roots
                                if p_idx != b_idx
                                and p_idx < len(fn.params)
                                and fn.params[p_idx].ty.kind == "int"
                            ]
                            if other_ints:
                                op_sym = (
                                    "<" if cond_inst.pred in ("slt", "ult", "sgt", "ugt") else "<="
                                )
                                contract = f"requires({other_ints[0]} {op_sym} {b_name})"
                                reason = (
                                    f"unfolded inner-loop bounds check (`icmp {cond_inst.pred}`) "
                                    f"comparing `{other_ints[0]}` and `{b_name}`"
                                )
                            else:
                                contract = f"requires({b_name} > 0 and {b_name} % 4 == 0)"
                                reason = (
                                    f"unfolded inner-loop guard (`icmp {cond_inst.pred}`) "
                                    f"against `{b_name}`"
                                )
                        _add(
                            category="loop_bounds",
                            loc=term.loc or cond_inst.loc,
                            ir_line=term.ir_line,
                            contract_mojo=contract,
                            reason=reason,
                            expected_unlock=(
                                "fold inner-loop bounds check into unconditional branch"
                            ),
                        )

    # -------------------------------------------------------------------------
    # Detector 4: Potentially aliasing pointer/Span parameters (`aliasing`)
    # -------------------------------------------------------------------------
    ptr_params: list[tuple[int, str]] = [
        (idx, param_map[p.name][1])
        for idx, p in enumerate(fn.params)
        if p.ty.kind == "ptr" or _is_ptr_len_struct(p.ty)
    ]
    if len(ptr_params) >= 2 and written_ptr_params:
        for w_idx, w_name in ptr_params:
            if w_idx not in written_ptr_params:
                continue
            if w_idx in param_noalias:
                continue
            store_sites = written_ptr_params[w_idx]
            if store_sites and all(ln in disjoint_covered_lines for ln, _ in store_sites):
                continue
            first_ir_line, first_loc = store_sites[0]
            for o_idx, o_name in ptr_params:
                if o_idx == w_idx:
                    continue
                if o_idx in param_noalias:
                    continue
                if o_idx in written_ptr_params and o_idx < w_idx:
                    continue
                if (w_idx, o_idx) in existing_disjoint_pairs:
                    continue
                _add(
                    category="aliasing",
                    loc=first_loc,
                    ir_line=first_ir_line,
                    contract_mojo=f"requires_disjoint({w_name}, {o_name})",
                    reason=(
                        f"written pointer `{w_name}` may alias parameter `{o_name}` "
                        f"({len(store_sites)} store site(s))"
                    ),
                    expected_unlock=(
                        f"emit LLVM `noalias` / alias scopes for `{w_name}` and `{o_name}` "
                        f"(unlocks vectorization and LICM)"
                    ),
                    trust_note=_ALIASING_TRUST_NOTE,
                )

    return _deduplicate_suggestions(raw_suggestions)


def _deduplicate_suggestions(
    suggestions: list[ContractSuggestion],
) -> list[ContractSuggestion]:
    """Collapse duplicate `(function, contract_mojo)` proposals, citing site counts."""
    grouped: dict[tuple[str, str], list[ContractSuggestion]] = {}
    for s in suggestions:
        grouped.setdefault((s.function, s.contract_mojo), []).append(s)

    deduped: list[ContractSuggestion] = []
    for items in grouped.values():
        items.sort(key=lambda x: (x.ir_line if x.ir_line > 0 else 10**9, x.reason))
        first = items[0]
        if len(items) > 1:
            unit = "load/store site(s)" if first.category == "alignment" else "site(s)"
            reason = f"{first.reason} ({len(items)} {unit})"
            deduped.append(
                ContractSuggestion(
                    category=first.category,
                    function=first.function,
                    loc=first.loc,
                    fn_loc=first.fn_loc,
                    ir_line=first.ir_line,
                    snippet=first.snippet,
                    contract_comment=first.contract_comment,
                    contract_mojo=first.contract_mojo,
                    reason=reason,
                    expected_unlock=first.expected_unlock,
                    trust_note=first.trust_note,
                )
            )
        else:
            deduped.append(first)

    deduped.sort(
        key=lambda s: (
            s.function,
            _CATEGORY_ORDER[s.category],
            s.ir_line,
            s.contract_mojo,
        )
    )
    return deduped


def suggest_contracts_for_module(
    vir_module: VIRModule,
    *,
    source_file: str = "",
    timeout_ms: int = 5000,
    report: VerificationReport | None = None,
) -> SuggestReport:
    """Analyze `vir_module` (after proving existing contracts) and propose missing contracts."""
    if report is None or report.proven_facts is None:
        report = verify_module(vir_module, timeout_ms=timeout_ms, collect_facts=True)

    proven_facts: ProvenModuleFacts = report.proven_facts or ProvenModuleFacts()
    user_fns = [fn for fn in vir_module.functions.values() if fn.is_user_defined]
    total_user_fns = len(user_fns)

    functions_scanned: list[str] = []
    all_suggestions: list[ContractSuggestion] = []
    summary: dict[str, int] = {
        "mem_align_upgrades": 0,
        "param_align": 0,
        "div_rem_rewrites": 0,
        "branch_folds": 0,
        "param_noalias": 0,
        "fp_fast_math_flags": 0,
    }

    for fn in user_fns:
        if not _should_scan_function(fn, total_user_fns=total_user_fns):
            continue
        disp = "main" if fn.display_name == "__mojo_main_prototype" else fn.display_name
        functions_scanned.append(disp)
        fn_facts = proven_facts.functions.get(fn.name)
        if fn_facts is not None:
            summary["mem_align_upgrades"] += len(fn_facts.mem_align_upgrades)
            summary["param_align"] += len(fn_facts.param_align)
            summary["div_rem_rewrites"] += len(fn_facts.div_rem_rewrites)
            summary["branch_folds"] += len(fn_facts.branch_folds)
            summary["param_noalias"] += len(fn_facts.param_noalias)
            summary["fp_fast_math_flags"] += len(fn_facts.fp_fast_math_flags)

        all_suggestions.extend(_analyze_function(fn, fn_facts))

    return SuggestReport(
        source_file=source_file or vir_module.source_file,
        functions_scanned=functions_scanned,
        suggestions=all_suggestions,
        already_proven_summary=summary,
    )
