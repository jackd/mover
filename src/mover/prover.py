"""Z3 bitvector verifier for mover Verification IR (VIR).

Soundness principles:
- Exact fixed-width two's-complement bitvectors (`z3.BitVec`) for all integer
  and index arithmetic (catches signed/unsigned overflow edge cases).
- Unknown / unsupported IR instructions produce fresh unconstrained symbolic
  values (conservative over-approximation: may fail to prove, never falsely proves).
- Natural loops are verified inductively (base case + havoced body + backedge
  preservation), never by unsound bounded unrolling. Any auto-inferred monotone
  loop-bound candidate is verified by Z3 before being assumed.
- Interprocedural `requires` are proved at every caller site; `ensures` are
  proved inside the callee and assumed at verified call sites.
- Every `axiom` and every uncalled entrypoint `requires` is surfaced explicitly
  in the verification report (Rattle-style Axiom Audit).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import z3

from mover.cache import (
    CacheStats,
    VerificationCache,
    compute_fn_cache_key,
    compute_fn_file_bases,
    decode_cached_function_result,
    digest_vir_function,
    encode_cached_function_result,
    serialize_fp_ensures,
    serialize_vir_function,
)
from mover.diagnostics import (
    INT64_MAX,
    build_candidate_preconditions,
    build_obligation_hint,
    extract_mojo_fn_body_idents,
    extract_mojo_loop_var_name,
    extract_mojo_param_names,
    format_counterexample,
    read_source_line,
    read_source_snippet,
)
from mover.divergence import (
    _INLINE_ASM_BARRIER_RE,
    DivergenceWarning,
    _compute_divergence_sets,
    analyze_divergent_assumes,
    analyze_divergent_barriers,
    extract_barrier_phases,
    find_divergent_contract_lines,
    is_cta_barrier_inst,
)
from mover.fp_analysis import (
    _PURE_LLVM_INTRINSIC_PREFIXES,
    FPEnsuresSummary,
    FPRequiresSummary,
    analyze_function_fp,
    extract_fn_fp_requires,
    fp_contract_role,
    is_exact_fp_state_condition,
    summarize_fn_write_params,
)
from mover.lints import analyze_pure_fn_assumes, is_pure_value_function
from mover.llvm_parser import (
    _CONSUME_PTR_RE,
    _PTR_ADDRSPACE_RE,
    _consume_leading_parens,
    _consume_llvm_type,
    _extract_callee_name,
    _split_top_level,
    _strip_call_prefixes,
    _strip_param_attrs,
    _unescape_llvm_quoted,
    normalize_local_ssa_name,
    parse_fixed_array_raw,
    parse_llvm_type,
    parse_operand,
)
from mover.smt_hybrid import (
    try_prove_bv_via_guarded_int,
    try_prove_bv_via_guarded_int_detailed,
)
from mover.vir import (
    I1_TYPE,
    I64_TYPE,
    OTHER_TYPE,
    PTR_TYPE,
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
    ObligationKind,
    ObligationResult,
    ObligationStatus,
    Operand,
    PhiInst,
    ProofObligation,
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

__all__ = [
    "AxiomRecord",
    "DisjointSliceScopeFact",
    "DivRemRewriteFact",
    "EntrypointPrecondition",
    "ModuleVerifier",
    "ObligationKind",
    "ObligationResult",
    "ObligationStatus",
    "ProofObligation",
    "ProvenFunctionFacts",
    "ProvenModuleFacts",
    "VerificationReport",
    "verify_module",
]


def _user_fn_display_name(display_name: str) -> str:
    return "main" if display_name == "__mojo_main_prototype" else display_name


@dataclass(frozen=True)
class AxiomRecord:
    function: str
    loc: SourceLoc | None
    reason: str


@dataclass(frozen=True)
class EntrypointPrecondition:
    function: str
    loc: SourceLoc | None
    requires_count: int


@dataclass(frozen=True)
class DivRemRewriteFact:
    """Z3-proven per-instruction rewrite facts for an LLVM `sdiv` or `srem` instruction."""

    ir_line: int
    op: Literal["sdiv", "srem"]
    nonneg_operands: bool
    exact_div: bool = False
    const_pow2_shift: int | None = None
    dynamic_pow2_divisor: bool = False
    select_divisor_nonzero: bool = False


@dataclass(frozen=True)
class DisjointSliceScopeFact:
    """Z3-proven non-overlapping slice scope and dominated load/store lines."""

    marker_ir_line: int
    is_function_entry: bool
    lhs_LoadStoreLines: frozenset[int] = frozenset()
    rhs_LoadStoreLines: frozenset[int] = frozenset()

    @property
    def lhs_load_store_lines(self) -> frozenset[int]:
        return self.lhs_LoadStoreLines

    @property
    def rhs_load_store_lines(self) -> frozenset[int]:
        return self.rhs_LoadStoreLines


@dataclass
class ProvenFunctionFacts:
    """Z3-proven optimization facts exported for Phase 2 verified LLVM IR lowering."""

    linkage_name: str
    display_name: str
    ir_define_line: int = 0
    ir_end_line: int = 0
    is_pure_value_fn: bool = False
    # Integer param index -> (bits, lo_inclusive, hi_exclusive) for LLVM `range(iN lo, hi)`
    param_ranges: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    # Return value LLVM `range(iN lo, hi)` when proven across all return paths
    return_range: tuple[int, int, int] | None = None
    # Pointer param index -> proven byte alignment (>= 4)
    param_align: dict[int, int] = field(default_factory=dict)
    # Pointer param indices proven non-null
    param_nonnull: set[int] = field(default_factory=set)
    # 0-based pointer param indices proven mutually disjoint from all other input pointers
    param_noalias: frozenset[int] = frozenset()
    # 1-indexed IR line of a `load`/`store` -> proven alignment upgrade (> current align)
    mem_align_upgrades: dict[int, int] = field(default_factory=dict)
    # 1-indexed IR line of a non-loop-header `CondBrTerm` -> proven constant bool
    branch_folds: dict[int, bool] = field(default_factory=dict)
    # 1-indexed IR line of an `sdiv`/`srem` -> proven rewrite classification
    div_rem_rewrites: dict[int, DivRemRewriteFact] = field(default_factory=dict)
    # Z3-proven disjoint sub-slice alias scopes and dominated memory access lines
    disjoint_slice_scopes: tuple[DisjointSliceScopeFact, ...] = ()
    # 1-indexed IR lines of warp-divergent contract markers (suppress `@llvm.assume`)
    divergent_ir_lines: set[int] = field(default_factory=set)
    # 1-indexed IR lines of natural-loop backedge terminators (`BrTerm` / `CondBrTerm`)
    loop_backedge_lines: set[int] = field(default_factory=set)
    # 1-indexed IR line of an FP op -> proven fast-math flags (`("nnan",)` / `("nnan", "ninf")`)
    fp_fast_math_flags: dict[int, tuple[str, ...]] = field(default_factory=dict)


@dataclass
class ProvenModuleFacts:
    """Collection of Z3-proven facts keyed by LLVM function linkage name."""

    functions: dict[str, ProvenFunctionFacts] = field(default_factory=dict)


@dataclass
class VerificationReport:
    source_file: str
    functions_checked: list[str] = field(default_factory=list)
    obligations: list[ObligationResult] = field(default_factory=list)
    axioms: list[AxiomRecord] = field(default_factory=list)
    entrypoint_preconditions: list[EntrypointPrecondition] = field(default_factory=list)
    warnings: list[DivergenceWarning] = field(default_factory=list)
    function_symbols: dict[str, str] = field(default_factory=dict)
    proven_facts: ProvenModuleFacts | None = None
    cache_stats: CacheStats = field(default_factory=CacheStats)

    @property
    def ok(self) -> bool:
        return all(ob.status == "PROVEN" for ob in self.obligations)

    @property
    def proven_count(self) -> int:
        return sum(1 for ob in self.obligations if ob.status == "PROVEN")

    @property
    def failed_count(self) -> int:
        return sum(1 for ob in self.obligations if ob.status == "FAILED")

    @property
    def unknown_count(self) -> int:
        return sum(1 for ob in self.obligations if ob.status == "UNKNOWN")

    def policy_violations(
        self, *, forbid_axioms: bool = False, deny_warnings: bool = False
    ) -> list[str]:
        violations: list[str] = []
        if forbid_axioms:
            if self.axioms:
                violations.append(f"--forbid-axioms: {len(self.axioms)} trusted axiom(s) present")
            if self.entrypoint_preconditions:
                violations.append(
                    f"--forbid-axioms: {len(self.entrypoint_preconditions)} unverified "
                    "entrypoint precondition(s) present"
                )
        if deny_warnings and self.warnings:
            violations.append(
                f"--deny-warnings: {len(self.warnings)} compiler-hint warning(s) emitted"
            )
        return violations

    def passes_policy(self, *, forbid_axioms: bool = False, deny_warnings: bool = False) -> bool:
        return self.ok and not self.policy_violations(
            forbid_axioms=forbid_axioms, deny_warnings=deny_warnings
        )

    def format_text(self, *, forbid_axioms: bool = False, deny_warnings: bool = False) -> str:
        lines: list[str] = []
        passed = self.passes_policy(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings)
        status_banner = "PASSED" if passed else "FAILED"
        lines.append(f"mover verify [{status_banner}] — {self.source_file}")
        lines.append(
            f"Functions checked: {len(self.functions_checked)} | "
            f"Obligations: {self.proven_count} proven, "
            f"{self.failed_count} failed, {self.unknown_count} unknown"
        )

        failures = [ob for ob in self.obligations if ob.status != "PROVEN"]
        if failures:
            lines.append("")
            lines.append("Failures / Open Obligations:")
            for ob in failures:
                loc_str = ob.loc.format() if ob.loc else "<unknown>"
                lines.append(f"  [{ob.status}] {ob.function} ({loc_str}): {ob.detail}")
                snippet = read_source_snippet(ob.loc)
                if snippet is not None:
                    code_line, caret_line = snippet
                    lines.append(f"           {code_line}")
                    if caret_line:
                        lines.append(f"           {caret_line}")
                if ob.counterexample:
                    lines.append(
                        f"           counterexample: {format_counterexample(ob.counterexample)}"
                    )
                if ob.callee_loc is not None:
                    cloc_str = ob.callee_loc.format()
                    if ob.callee_snippet:
                        lines.append(
                            f"           note: callee precondition at {cloc_str}: "
                            f"`{ob.callee_snippet}`"
                        )
                    else:
                        lines.append(f"           note: callee precondition at {cloc_str}")
                if ob.status == "UNKNOWN" and ob.unknown_reason:
                    lines.append(f"           reason: {ob.unknown_reason}")
                if ob.hint:
                    lines.append(f"           hint: {ob.hint}")

        if self.warnings:
            lines.append("")
            lines.append("Compiler-Hint Hazard Warnings:")
            for w in self.warnings:
                loc_str = w.loc.format() if w.loc else "<unknown>"
                lines.append(f"  [WARN: {w.code}] {w.function} ({loc_str}): {w.reason}")

        lines.append("")
        lines.append("Trust Boundary & Axiom Audit:")
        if not self.axioms and not self.entrypoint_preconditions:
            lines.append("  (none — all contracts are internally proved)")
        else:
            for ax in self.axioms:
                loc_str = ax.loc.format() if ax.loc else "<unknown>"
                lines.append(f'  [AXIOM] {ax.function} ({loc_str}): "{ax.reason}"')
            for ep in self.entrypoint_preconditions:
                loc_str = ep.loc.format() if ep.loc else "<unknown>"
                lines.append(
                    f"  [ENTRYPOINT] {ep.function} ({loc_str}): "
                    f"{ep.requires_count} requires clause(s) with no verified internal caller"
                )

        violations = self.policy_violations(
            forbid_axioms=forbid_axioms, deny_warnings=deny_warnings
        )
        if violations:
            lines.append("")
            lines.append("Strict Policy Violations:")
            for v in violations:
                lines.append(f"  [POLICY] {v}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Z3 expression helpers
# ---------------------------------------------------------------------------

Z3Val = z3.ExprRef | z3.BoolRef


def _as_bool(val: Z3Val) -> z3.BoolRef:
    if z3.is_bool(val):
        return cast(z3.BoolRef, val)
    if z3.is_bv(val):
        bv = cast(z3.BitVecRef, val)
        return cast(z3.BoolRef, bv != z3.BitVecVal(0, bv.size()))
    raise TypeError(f"Cannot convert Z3 value of sort {val.sort()} to Bool")


def _as_bv(val: Z3Val, bits: int) -> z3.BitVecRef:
    if z3.is_bv(val):
        bv = cast(z3.BitVecRef, val)
        if bv.size() == bits:
            return bv
        if bv.size() < bits:
            return z3.ZeroExt(bits - bv.size(), bv)
        return z3.Extract(bits - 1, 0, bv)
    if z3.is_bool(val):
        return cast(
            z3.BitVecRef,
            z3.If(cast(z3.BoolRef, val), z3.BitVecVal(1, bits), z3.BitVecVal(0, bits)),
        )
    raise TypeError(f"Cannot convert Z3 value of sort {val.sort()} to BitVec({bits})")


def _as_signed_bv(val: Z3Val, bits: int) -> z3.BitVecRef:
    if z3.is_bv(val):
        bv = cast(z3.BitVecRef, val)
        if bv.size() == bits:
            return bv
        if bv.size() < bits:
            return z3.SignExt(bits - bv.size(), bv)
        return z3.Extract(bits - 1, 0, bv)
    if z3.is_bool(val):
        return cast(
            z3.BitVecRef,
            z3.If(cast(z3.BoolRef, val), z3.BitVecVal(-1, bits), z3.BitVecVal(0, bits)),
        )
    raise TypeError(f"Cannot convert Z3 value of sort {val.sort()} to signed BitVec({bits})")


def _int_from_model(model: z3.ModelRef, sym: Z3Val, *, unsigned: bool = False) -> int | None:
    val = model.evaluate(sym, model_completion=True)
    if z3.is_bv_value(val):
        bv = cast(z3.BitVecNumRef, val)
        if unsigned and bv.size() < 64:
            return bv.as_long()
        return bv.as_signed_long()
    if z3.is_true(val):
        return 1
    if z3.is_false(val):
        return 0
    return None


class _FreshGen:
    def __init__(self, prefix: str = "s") -> None:
        self._prefix = prefix
        self._n = 0

    def bv(self, bits: int, tag: str = "v") -> z3.BitVecRef:
        self._n += 1
        return z3.BitVec(f"{self._prefix}_{tag}_{self._n}", max(1, bits))

    def bool(self, tag: str = "b") -> z3.BoolRef:
        self._n += 1
        return z3.Bool(f"{self._prefix}_{tag}_{self._n}")

    def for_type(self, ty: VIRType, tag: str = "v") -> Z3Val:
        if ty.kind == "int":
            if ty.bits == 1:
                return self.bool(tag)
            return self.bv(ty.bits, tag)
        return self.bv(64, tag)


# ---------------------------------------------------------------------------
# CFG & Dominator / Post-Dominator / Natural Loop analysis
# ---------------------------------------------------------------------------


@dataclass
class _NaturalLoop:
    header: str
    body: set[str]  # includes header
    backedge_preds: list[str]
    entry_preds: list[str]
    child_headers: set[str] = field(default_factory=set)  # direct nested inner loops


def _cfg_succs(block: BasicBlock) -> list[str]:
    t = block.terminator
    if isinstance(t, BrTerm):
        return [t.target]
    if isinstance(t, CondBrTerm):
        return [t.true_target, t.false_target]
    return []


def _compute_reachable_blocks(fn: VIRFunction) -> set[str]:
    if not fn.blocks:
        return set()
    bmap = fn.block_map()
    entry = fn.blocks[0].label
    reachable: set[str] = {entry}
    stack = [entry]
    while stack:
        cur = stack.pop()
        blk = bmap.get(cur)
        if blk is None:
            continue
        for s in _cfg_succs(blk):
            if s in bmap and s not in reachable:
                reachable.add(s)
                stack.append(s)
    return reachable


_UNPARSED_TERM_RAW_RE = re.compile(
    r"^(?:__mover_ambiguous_val_id__\s+)?"
    r'(?:(?:%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+)\s*=\s*)?'
    r"(?:(?:musttail|tail|notail)\s+)?(?:invoke|callbr)\b"
    r"|^(?:__mover_ambiguous_val_id__\s+)?"
    r'(?:(?:%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+)\s*=\s*)?'
    r"(?:br|ret|unreachable|switch|indirectbr|resume|catchswitch|catchret|cleanupret)\b"
)


_EARLY_RAW_SSA_LHS_RE = re.compile(r'^\s*(?:%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+)\s*=\s*')
_EARLY_WS_ANY_CALL_RE = re.compile(r"(?:^|\s)(?:call|invoke|callbr)\b")


def _is_unparsed_terminator_inst(inst: Instruction) -> bool:
    return (
        isinstance(inst, UnknownInst) and _UNPARSED_TERM_RAW_RE.match(inst.raw.strip()) is not None
    )


def _is_ambiguous_or_unparsed_mover_inst(inst: Instruction) -> bool:
    if isinstance(inst, UnknownInst):
        raw_s = inst.raw.strip()
        if raw_s.startswith("__mover_ambiguous_val_id__"):
            return True
        rhs = _EARLY_RAW_SSA_LHS_RE.sub("", raw_s, count=1).lstrip()
        if _EARLY_WS_ANY_CALL_RE.search(rhs) is not None and "__mover_" in _unescape_llvm_quoted(
            rhs
        ):
            return True
    elif isinstance(inst, CallInst) and inst.callee.startswith("__mover_"):
        return True
    return False


def _uncond_entry_prefix_insts(
    fn: VIRFunction, loops: dict[str, _NaturalLoop]
) -> list[Instruction]:
    if (
        not fn.blocks
        or len(fn.block_map()) != len(fn.blocks)
        or fn.blocks[0].label in loops
        or any(isinstance(i, PhiInst) for i in fn.blocks[0].instructions)
    ):
        return []
    prefix: list[Instruction] = []
    for inst in fn.blocks[0].instructions:
        if _is_unparsed_terminator_inst(inst) or _is_ambiguous_or_unparsed_mover_inst(inst):
            break
        prefix.append(inst)
    return prefix


def _fn_has_any_axiom_or_requires(fn: VIRFunction) -> bool:
    """Return True if `fn` contains any `axiom` or `requires` contract in any block."""
    for blk in fn.blocks:
        for inst in blk.instructions:
            if isinstance(inst, ContractInst) and inst.kind in ("axiom", "requires"):
                return True
            if isinstance(inst, PtrContractInst) and inst.kind.startswith(("axiom_", "requires_")):
                return True
            if isinstance(inst, FPContractInst) and fp_contract_role(inst.kind) in (
                "axiom",
                "requires",
            ):
                return True
    return False


def _has_unparsed_reachable_terminator(fn: VIRFunction, reachable: set[str] | None = None) -> bool:
    if not fn.blocks:
        return False
    bmap = fn.block_map()
    if len(bmap) != len(fn.blocks):
        return True
    if any(
        isinstance(inst, UnknownInst) and inst.raw.strip().startswith("__mover_ambiguous_val_id__")
        for b in fn.blocks
        for inst in b.instructions
    ):
        return True
    reach = reachable if reachable is not None else _compute_reachable_blocks(fn)
    for lbl in reach:
        blk = bmap.get(lbl)
        if (
            blk is None
            or blk.terminator is None
            or any(
                _is_unparsed_terminator_inst(i) or _is_ambiguous_or_unparsed_mover_inst(i)
                for i in blk.instructions
            )
        ):
            return True
        if any(s not in bmap for s in _cfg_succs(blk)):
            return True
    return any(
        pred_lbl not in bmap
        for b in fn.blocks
        for inst in b.instructions
        if isinstance(inst, PhiInst)
        for _, pred_lbl in inst.incoming
    )


def _compute_dominators(fn: VIRFunction) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    labels = [b.label for b in fn.blocks]
    preds: dict[str, list[str]] = {lbl: [] for lbl in labels}
    for b in fn.blocks:
        for s in _cfg_succs(b):
            if s in preds:
                preds[s].append(b.label)

    if not labels:
        return {}, preds

    reachable = _compute_reachable_blocks(fn)
    reach_labels = [lbl for lbl in labels if lbl in reachable]
    rpreds: dict[str, list[str]] = {
        lbl: [p for p in preds[lbl] if p in reachable] for lbl in reach_labels
    }

    entry = labels[0]
    all_reach = set(reach_labels)
    dom: dict[str, set[str]] = {
        lbl: (set(all_reach) if lbl in reachable else set()) for lbl in labels
    }
    dom[entry] = {entry}

    changed = True
    while changed:
        changed = False
        for lbl in reach_labels[1:]:
            if not rpreds[lbl]:
                new_dom = {lbl}
            else:
                inter = set.intersection(*(dom[p] for p in rpreds[lbl]))
                new_dom = inter | {lbl}
            if new_dom != dom[lbl]:
                dom[lbl] = new_dom
                changed = True
    return dom, preds


def _compute_pdom_sets(fn: VIRFunction, reachable: set[str]) -> dict[str, set[str]]:
    bmap = fn.block_map()
    nodes = [b.label for b in fn.blocks if b.label in reachable]
    node_set = set(nodes)
    if not nodes:
        return {}

    exit_sentinel = "__EXIT__"
    succs: dict[str, list[str]] = {lbl: [] for lbl in nodes}
    for lbl in nodes:
        raw_succs = _cfg_succs(bmap[lbl])
        if not raw_succs:
            succs[lbl].append(exit_sentinel)
        else:
            for s in raw_succs:
                succs[lbl].append(s if s in node_set else exit_sentinel)

    all_nodes = node_set | {exit_sentinel}
    pdom: dict[str, set[str]] = {lbl: set(all_nodes) for lbl in nodes}
    pdom[exit_sentinel] = {exit_sentinel}

    changed = True
    while changed:
        changed = False
        for lbl in reversed(nodes):
            if not succs[lbl]:
                new_p = {lbl, exit_sentinel}
            else:
                inter = set.intersection(*(pdom[s] for s in succs[lbl]))
                new_p = inter | {lbl}
            if new_p != pdom[lbl]:
                pdom[lbl] = new_p
                changed = True
    return pdom


def _compute_ipdom(
    fn: VIRFunction,
    *,
    allowed_blocks: set[str] | None = None,
    virtual_exit: str | None = None,
) -> dict[str, str]:
    """Compute immediate post-dominators (ipdom) over a function or loop body.

    If `virtual_exit` is given (e.g., `loop.header` for a loop body), edges to
    `virtual_exit` are treated as reaching the exit node.
    """
    bmap = fn.block_map()
    nodes = [b.label for b in fn.blocks if allowed_blocks is None or b.label in allowed_blocks]
    node_set = set(nodes)
    if not nodes:
        return {}

    exit_sentinel = "__EXIT__"
    succs: dict[str, list[str]] = {lbl: [] for lbl in nodes}
    for lbl in nodes:
        raw_succs = _cfg_succs(bmap[lbl])
        if not raw_succs:
            succs[lbl].append(exit_sentinel)
        else:
            for s in raw_succs:
                if virtual_exit is not None and s == virtual_exit:
                    succs[lbl].append(exit_sentinel)
                elif s in node_set:
                    succs[lbl].append(s)
                else:
                    succs[lbl].append(exit_sentinel)

    all_nodes = node_set | {exit_sentinel}
    pdom: dict[str, set[str]] = {lbl: set(all_nodes) for lbl in nodes}
    pdom[exit_sentinel] = {exit_sentinel}

    changed = True
    while changed:
        changed = False
        for lbl in reversed(nodes):
            if not succs[lbl]:
                new_p = {lbl, exit_sentinel}
            else:
                inter = set.intersection(*(pdom[s] for s in succs[lbl]))
                new_p = inter | {lbl}
            if new_p != pdom[lbl]:
                pdom[lbl] = new_p
                changed = True

    ipdom: dict[str, str] = {}
    for lbl in nodes:
        strict = pdom[lbl] - {lbl, exit_sentinel}
        if not strict:
            continue
        best = max(strict, key=lambda c: len(pdom[c]))
        ipdom[lbl] = best
    return ipdom


def _find_natural_loops(fn: VIRFunction) -> dict[str, _NaturalLoop]:
    dom, preds = _compute_dominators(fn)
    reachable = _compute_reachable_blocks(fn)
    bmap = fn.block_map()
    backedges_by_header: dict[str, list[str]] = {}
    for b in fn.blocks:
        if b.label not in reachable:
            continue
        for s in _cfg_succs(b):
            if s in dom.get(b.label, set()):
                backedges_by_header.setdefault(s, []).append(b.label)

    loops: dict[str, _NaturalLoop] = {}
    for header, bedges in backedges_by_header.items():
        body: set[str] = {header}
        worklist = list(bedges)
        while worklist:
            cur = worklist.pop()
            if cur not in body:
                body.add(cur)
                for p in preds.get(cur, []):
                    if p in reachable and p not in body and p in bmap:
                        worklist.append(p)
        entry_preds = [p for p in preds.get(header, []) if p in reachable and p not in body]
        loops[header] = _NaturalLoop(
            header=header,
            body=body,
            backedge_preds=bedges,
            entry_preds=entry_preds,
        )

    # Compute direct parent-child nesting between natural loops.
    for h_in, l_in in loops.items():
        enclosing = [
            (len(l_out.body), h_out)
            for h_out, l_out in loops.items()
            if h_out != h_in and l_in.body < l_out.body
        ]
        if enclosing:
            enclosing.sort()
            direct_parent = enclosing[0][1]
            loops[direct_parent].child_headers.add(h_in)

    return loops


# ---------------------------------------------------------------------------
# Symbolic execution engine & contract summary extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ActiveSliceScope:
    marker_ir_line: int
    base_a: z3.BitVecRef
    off_a: z3.BitVecRef
    len_a: z3.BitVecRef
    elem_bytes_a: int
    base_b: z3.BitVecRef
    off_b: z3.BitVecRef
    len_b: z3.BitVecRef
    elem_bytes_b: int


@dataclass(frozen=True)
class _CondUndefExpr:
    cond: z3.BoolRef
    true_branch: Z3Val | _CondUndefExpr | None
    false_branch: Z3Val | _CondUndefExpr | None
    ty: VIRType


@dataclass
class _SymbolicEnv:
    values: dict[str, Z3Val]
    struct_fields: dict[tuple[str, tuple[int, ...]], Z3Val]
    named_inputs: dict[str, Z3Val]  # human-friendly names for counterexamples
    ptr_bases: dict[str, z3.BitVecRef] = field(default_factory=dict)
    ptr_offsets: dict[str, z3.BitVecRef] = field(default_factory=dict)
    ptr_root_addrs: dict[str, z3.BitVecRef] = field(default_factory=dict)
    struct_ptr_bases: dict[tuple[str, tuple[int, ...]], z3.BitVecRef] = field(default_factory=dict)
    struct_ptr_offsets: dict[tuple[str, tuple[int, ...]], z3.BitVecRef] = field(
        default_factory=dict
    )
    param_display_names: dict[str, tuple[str, VIRType]] = field(default_factory=dict)
    active_slices: dict[int, _ActiveSliceScope] = field(default_factory=dict)
    unsigned_inputs: set[str] = field(default_factory=set)
    struct_origins: dict[str, tuple[str, tuple[int, ...]]] = field(default_factory=dict)
    constructed_aggs: set[str] = field(default_factory=set)
    undef_vars: set[str] = field(default_factory=set)
    cond_undef_vars: dict[str, _CondUndefExpr] = field(default_factory=dict)
    struct_cond_undef_fields: dict[tuple[str, tuple[int, ...]], _CondUndefExpr] = field(
        default_factory=dict
    )
    smem_window_base: z3.BitVecRef | None = None
    divergent_tid_vals: list[z3.BitVecRef] = field(default_factory=list)
    alloc_ptr_bases: list[z3.BitVecRef] = field(default_factory=list)
    gep_array_slots: dict[str, tuple[str, int]] = field(default_factory=dict)
    local_slot_stores: dict[str, Operand] = field(default_factory=dict)
    local_slot_store_bytes: dict[str, int | None] = field(default_factory=dict)
    slot_alloca_roots: dict[str, str] = field(default_factory=dict)
    slot_const_byte_offsets: dict[str, int] = field(default_factory=dict)

    def copy(self) -> _SymbolicEnv:
        return _SymbolicEnv(
            values=dict(self.values),
            struct_fields=dict(self.struct_fields),
            named_inputs=dict(self.named_inputs),
            ptr_bases=dict(self.ptr_bases),
            ptr_offsets=dict(self.ptr_offsets),
            ptr_root_addrs=dict(self.ptr_root_addrs),
            struct_ptr_bases=dict(self.struct_ptr_bases),
            struct_ptr_offsets=dict(self.struct_ptr_offsets),
            param_display_names=dict(self.param_display_names),
            active_slices=dict(self.active_slices),
            unsigned_inputs=set(self.unsigned_inputs),
            struct_origins=dict(self.struct_origins),
            constructed_aggs=set(self.constructed_aggs),
            undef_vars=set(self.undef_vars),
            cond_undef_vars=dict(self.cond_undef_vars),
            struct_cond_undef_fields=dict(self.struct_cond_undef_fields),
            smem_window_base=self.smem_window_base,
            divergent_tid_vals=list(self.divergent_tid_vals),
            alloc_ptr_bases=list(self.alloc_ptr_bases),
            gep_array_slots=dict(self.gep_array_slots),
            local_slot_stores=dict(self.local_slot_stores),
            local_slot_store_bytes=dict(self.local_slot_store_bytes),
            slot_alloca_roots=dict(self.slot_alloca_roots),
            slot_const_byte_offsets=dict(self.slot_const_byte_offsets),
        )


@dataclass
class _StructLeafReturnSummary:
    val: Z3Val
    ptr_base: z3.BitVecRef | None = None
    ptr_offset: z3.BitVecRef | None = None


@dataclass
class _FunctionSummary:
    fn: VIRFunction
    # Each entry is (precondition_formula_over_summary_params, loc)
    requires_formulas: list[tuple[z3.BoolRef, SourceLoc | None]]
    has_loops: bool
    return_summaries: list[tuple[z3.BoolRef, Z3Val | None, list[z3.BoolRef]]]
    summary_param_syms: list[Z3Val]
    summary_param_bases: dict[str, z3.BitVecRef]
    summary_param_offsets: dict[str, z3.BitVecRef]
    summary_struct_fields: dict[tuple[str, tuple[int, ...]], Z3Val]
    summary_struct_ptr_bases: dict[tuple[str, tuple[int, ...]], z3.BitVecRef]
    summary_struct_ptr_offsets: dict[tuple[str, tuple[int, ...]], z3.BitVecRef]
    entry_axiom_formulas: list[z3.BoolRef] = field(default_factory=list)
    ensures_verified: bool = False
    may_return_undef: bool = False
    has_unreachable: bool = False
    struct_return_summaries: list[dict[tuple[int, ...], _StructLeafReturnSummary]] = field(
        default_factory=list
    )
    contract_dep_params: set[int] = field(default_factory=set)
    contract_dep_agg_leaves: set[tuple[int, tuple[int, ...]]] = field(default_factory=set)
    fp_requires: list[FPRequiresSummary] = field(default_factory=list)
    has_internal_undef_contract: bool = False
    ptr_return_bases: list[z3.BitVecRef | None] = field(default_factory=list)
    ptr_return_offsets: list[z3.BitVecRef | None] = field(default_factory=list)
    ensures_aligns: tuple[int, ...] = ()
    fp_ensures: FPEnsuresSummary | None = None
    summary_gpu_sregs: dict[str, Z3Val] = field(default_factory=dict)


_GEP_PTR_ARRAY_SLOT_RE = re.compile(
    r"=\s*getelementptr\s+(?:inbounds\s+)?\[\s*\d+\s*x\s*ptr\s*\]\s*,\s*ptr\s+(%[^\s,]+)"
    r"\s*,\s*i\d+\s+0\s*,\s*i\d+\s+(\d+)\b"
)
_ALLOCA_PTR_ARRAY_RE = re.compile(r"=\s*alloca\s+\[\s*\d+\s*x\s*ptr\s*\]")
_STATIC_STRING_GLOBAL_RE = re.compile(r'@(?:"[^"]*"|[A-Za-z0-9_.$-]+)')
_STATIC_DIM_TRIPLE_RE = re.compile(
    r"\{\s*i64\s+(-?\d+)\s*,\s*i64\s+(-?\d+)\s*,\s*i64\s+(-?\d+)\s*\}"
)


def _is_gpu_enqueue_call(callee: str) -> bool:
    return "::_enqueue_packed" in callee


def _is_gpu_load_fn_call(callee: str) -> bool:
    return "::_load_function(" in callee or callee.endswith("::_load_function")


def _is_gpu_alloc_call(callee: str) -> bool:
    return "LegacyDeviceContext::enqueue_create_buffer" in callee


def _extract_static_string_global(op: Operand, global_strings: dict[str, str]) -> str | None:
    if not op.var:
        return None
    for m in _STATIC_STRING_GLOBAL_RE.finditer(op.var):
        val = global_strings.get(m.group(0))
        if val is not None:
            return val
    return None


def _parse_static_dim_triple(op: Operand) -> tuple[int, int, int] | None:
    if not op.var:
        return None
    s = op.var.strip()
    if s == "zeroinitializer":
        return (0, 0, 0)
    m = _STATIC_DIM_TRIPLE_RE.search(s)
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _parse_local_slot_store(raw: str) -> tuple[str, Operand] | None:
    s = raw.strip()
    if not s.startswith("store "):
        return None
    rest = s[6:].lstrip()
    if rest.startswith("volatile "):
        rest = rest[9:].lstrip()
    parts = _split_top_level(rest, ",")
    if len(parts) < 2:
        return None
    val_part = parts[0].strip()
    dst_part = parts[1].strip()
    m_dst = re.match(r"^ptr\s+(%[^\s,]+)$", dst_part)
    if m_dst is None:
        return None
    ty_consumed = _consume_llvm_type(val_part)
    if ty_consumed is None:
        return None
    val_ty, val_str = ty_consumed
    val_str = val_str.strip()
    if not val_str:
        return None
    op = parse_operand(val_str, val_ty)
    return normalize_local_ssa_name(m_dst.group(1)), op


def _parse_local_slot_load(raw: str) -> tuple[VIRType, str] | None:
    if "=" not in raw:
        return None
    rhs = raw.split("=", 1)[1].strip()
    if not rhs.startswith("load "):
        return None
    rest = rhs[5:].lstrip()
    if rest.startswith("volatile "):
        rest = rest[9:].lstrip()
    parts = _split_top_level(rest, ",")
    if len(parts) < 2:
        return None
    ty_part = parts[0].strip()
    src_part = parts[1].strip()
    m_src = re.match(r"^ptr\s+(%[^\s,]+)$", src_part)
    if m_src is None:
        return None
    ty_consumed = _consume_llvm_type(ty_part)
    if ty_consumed is None:
        return None
    load_ty, leftover = ty_consumed
    if leftover.strip():
        return None
    return load_ty, normalize_local_ssa_name(m_src.group(1))


_GEP_UNKNOWN_BASE_PTR_RE = re.compile(
    r"^getelementptr\b.*,\s*ptr(?:\s+addrspace\(\d+\))?\s+(%[^\s,]+)"
)
_GEP_ALL_ZERO_INDICES_RE = re.compile(
    r"^getelementptr\b.*,\s*ptr(?:\s+addrspace\(\d+\))?\s+(%[^\s,]+)"
    r"((?:\s*,\s*i\d+\s+0)+)(?:\s*,\s*![^\s,]+\s+![^\s,]+)*\s*$"
)
_STORE_DEST_PTR_RE = re.compile(r",\s*ptr(?:\s+addrspace\(\d+\))?\s+(%[^\s,]+)")
_ATOMIC_DEST_PTR_RE = re.compile(r"\bptr(?:\s+addrspace\(\d+\))?\s+(%[^\s,]+)")


def _type_store_byte_size(ty: VIRType) -> int | None:
    if ty.kind == "ptr":
        return 8
    if ty.kind in ("int", "float") and ty.bits > 0:
        return (ty.bits + 7) // 8
    return None


def _slots_provably_disjoint(
    dst_slot: str,
    dst_bytes: int | None,
    other_slot: str,
    other_bytes: int | None,
    env: _SymbolicEnv,
) -> bool:
    """Return True ONLY when `dst_slot` and `other_slot` are provably non-overlapping."""
    if dst_slot == other_slot:
        return False
    # (a) Distinct constant indices into the same `[N x ptr]` array GEP (<= 8B slot stores).
    gep_a = env.gep_array_slots.get(dst_slot)
    gep_b = env.gep_array_slots.get(other_slot)
    if (
        gep_a is not None
        and gep_b is not None
        and gep_a[0] == gep_b[0]
        and gep_a[1] != gep_b[1]
        and dst_bytes is not None
        and dst_bytes <= 8
        and other_bytes is not None
        and other_bytes <= 8
    ):
        return True
    # (b) Distinct known function-local `alloca` roots are always disjoint stack objects.
    root_a = env.slot_alloca_roots.get(dst_slot)
    root_b = env.slot_alloca_roots.get(other_slot)
    if root_a is not None and root_b is not None:
        if root_a != root_b:
            return True
        # (c) Same `alloca` root with provably non-overlapping constant byte ranges.
        if dst_bytes is not None and other_bytes is not None:
            off_a = env.slot_const_byte_offsets.get(dst_slot)
            off_b = env.slot_const_byte_offsets.get(other_slot)
            if off_a is not None and off_b is not None:
                return (off_a + dst_bytes <= off_b) or (off_b + other_bytes <= off_a)
            # (d) Same symbolic `ptr_base` with constant offset diff (e.g. `pad + 8` vs `pad`).
            pbase_a = env.ptr_bases.get(dst_slot)
            pbase_b = env.ptr_bases.get(other_slot)
            poff_a = env.ptr_offsets.get(dst_slot)
            poff_b = env.ptr_offsets.get(other_slot)
            if (
                pbase_a is not None
                and pbase_b is not None
                and pbase_a.get_id() == pbase_b.get_id()
                and poff_a is not None
                and poff_b is not None
            ):
                diff = z3.simplify(poff_a - poff_b)
                if z3.is_bv_value(diff):
                    delta = cast(z3.BitVecNumRef, diff).as_signed_long()
                    if (other_bytes <= delta < (1 << 60)) or (-(1 << 60) < delta <= -dst_bytes):
                        return True
        return False
    return False


def _invalidate_local_slots_for_store(
    dst_slot: str,
    dst_bytes: int | None,
    env: _SymbolicEnv,
) -> None:
    """Invalidate all `env.local_slot_stores` entries not provably disjoint from `dst_slot`."""
    if not env.local_slot_stores:
        return
    norm = normalize_local_ssa_name(dst_slot)
    for slot_k in list(env.local_slot_stores):
        other_bytes = env.local_slot_store_bytes.get(slot_k)
        if not _slots_provably_disjoint(norm, dst_bytes, slot_k, other_bytes, env):
            env.local_slot_stores.pop(slot_k, None)
            env.local_slot_store_bytes.pop(slot_k, None)


def _invalidate_local_slot_ptr(ptr_var: str, env: _SymbolicEnv) -> None:
    """Invalidate `ptr_var` and any local slots sharing its base in `env.local_slot_stores`."""
    if not env.local_slot_stores:
        return
    norm = normalize_local_ssa_name(ptr_var)
    env.local_slot_stores.pop(norm, None)
    env.local_slot_store_bytes.pop(norm, None)
    base_arr = env.gep_array_slots.get(norm)
    if base_arr is not None:
        env.local_slot_stores.pop(base_arr[0], None)
        env.local_slot_store_bytes.pop(base_arr[0], None)
    for slot_var, (arr_var, _idx) in env.gep_array_slots.items():
        if arr_var == norm:
            env.local_slot_stores.pop(slot_var, None)
            env.local_slot_store_bytes.pop(slot_var, None)
    p_root = env.slot_alloca_roots.get(norm)
    if p_root is not None:
        for slot_k in list(env.local_slot_stores):
            if env.slot_alloca_roots.get(slot_k) == p_root:
                env.local_slot_stores.pop(slot_k, None)
                env.local_slot_store_bytes.pop(slot_k, None)
    p_base = env.ptr_bases.get(ptr_var)
    if p_base is None:
        p_base = env.ptr_bases.get(norm)
    if p_base is not None:
        p_base_id = p_base.get_id()
        for slot_k in list(env.local_slot_stores):
            s_base = env.ptr_bases.get(slot_k)
            if s_base is not None and s_base.get_id() == p_base_id:
                env.local_slot_stores.pop(slot_k, None)
                env.local_slot_store_bytes.pop(slot_k, None)


def _invalidate_call_ptr_slots(inst: CallInst, env: _SymbolicEnv) -> None:
    """Invalidate local stack slots that may be modified by `inst`."""
    if not env.local_slot_stores:
        return
    if inst.callee.startswith("llvm.lifetime.start.") and len(inst.args) >= 2 and inst.args[1].var:
        _invalidate_local_slot_ptr(inst.args[1].var, env)
    elif (
        inst.callee.startswith(("llvm.memcpy.", "llvm.memmove.", "llvm.memset."))
        and len(inst.args) >= 1
        and inst.args[0].var
    ):
        _invalidate_local_slot_ptr(inst.args[0].var, env)
    elif not inst.callee.startswith("llvm.") and not _is_gpu_enqueue_call(inst.callee):
        for a_op in inst.args:
            if a_op.ty.kind == "ptr" and a_op.var:
                _invalidate_local_slot_ptr(a_op.var, env)


def _invalidate_local_slot_stores_in_diamond(
    bmap: dict[str, BasicBlock],
    branch_blk: str,
    join_blk: str,
    env: _SymbolicEnv,
) -> None:
    """Soundly invalidate `env.local_slot_stores` for any writes inside a collapsed diamond."""
    if not env.local_slot_stores or branch_blk not in bmap:
        return
    visited: set[str] = set()
    stack = [s for s in _cfg_succs(bmap[branch_blk]) if s != join_blk]
    while stack:
        cur = stack.pop()
        if cur in visited or cur not in bmap:
            continue
        visited.add(cur)
        for s in _cfg_succs(bmap[cur]):
            if s != join_blk and s not in visited:
                stack.append(s)
    if not visited:
        return

    defined_non_alloca: set[str] = set()
    defined_alloca: set[str] = set()
    for lbl in visited:
        for inst in bmap[lbl].instructions:
            dest = getattr(inst, "dest", None)
            if not isinstance(dest, str) or not dest:
                continue
            norm_d = normalize_local_ssa_name(dest)
            if isinstance(inst, UnknownInst):
                rhs = inst.raw.split("=", 1)[1].strip() if "=" in inst.raw else ""
                if rhs.startswith("alloca "):
                    defined_alloca.add(norm_d)
                    continue
            defined_non_alloca.add(norm_d)

    for lbl in visited:
        for inst in bmap[lbl].instructions:
            if not env.local_slot_stores:
                return
            if isinstance(inst, CallInst):
                if (
                    inst.callee.startswith("llvm.lifetime.start.")
                    and len(inst.args) >= 2
                    and inst.args[1].var
                ):
                    norm_a = normalize_local_ssa_name(inst.args[1].var)
                    if norm_a in defined_non_alloca:
                        env.local_slot_stores.clear()
                        return
                    if norm_a not in defined_alloca:
                        _invalidate_local_slot_ptr(inst.args[1].var, env)
                elif (
                    inst.callee.startswith(("llvm.memcpy.", "llvm.memmove.", "llvm.memset."))
                    and len(inst.args) >= 1
                    and inst.args[0].var
                ):
                    norm_a = normalize_local_ssa_name(inst.args[0].var)
                    if norm_a in defined_non_alloca:
                        env.local_slot_stores.clear()
                        return
                    if norm_a not in defined_alloca:
                        _invalidate_local_slot_ptr(inst.args[0].var, env)
                elif not inst.callee.startswith("llvm.") and not _is_gpu_enqueue_call(inst.callee):
                    for a_op in inst.args:
                        if a_op.ty.kind == "ptr" and a_op.var:
                            norm_a = normalize_local_ssa_name(a_op.var)
                            if norm_a in defined_non_alloca:
                                env.local_slot_stores.clear()
                                return
                            if norm_a not in defined_alloca:
                                _invalidate_local_slot_ptr(a_op.var, env)
            elif isinstance(inst, UnknownInst):
                s = inst.raw.strip()
                parsed_store = _parse_local_slot_store(s)
                if parsed_store is not None:
                    dst_slot, _ = parsed_store
                    if dst_slot in defined_non_alloca:
                        env.local_slot_stores.clear()
                        return
                    if dst_slot not in defined_alloca:
                        _invalidate_local_slot_ptr(dst_slot, env)
                else:
                    rhs = s.split("=", 1)[1].strip() if "=" in s else s
                    if (
                        s.startswith(("store ", "atomicrmw ", "cmpxchg "))
                        or rhs.startswith(("atomicrmw ", "cmpxchg "))
                        or (
                            "@llvm.memcpy." in rhs
                            or "@llvm.memmove." in rhs
                            or "@llvm.memset." in rhs
                        )
                        or (_RAW_CALL_RE.search(rhs) is not None and "@llvm." not in rhs)
                    ):
                        env.local_slot_stores.clear()
                        return


_MAX_EXPANDED_AGG_LEAVES = 128


def _is_tracked_agg_type(ty: VIRType) -> bool:
    return ty.kind == "struct" or parse_fixed_array_raw(ty.raw) is not None


def _descend_agg_type(ty: VIRType, indices: tuple[int, ...]) -> VIRType | None:
    cur = ty
    for idx in indices:
        if cur.kind == "struct":
            if 0 <= idx < len(cur.fields):
                cur = cur.fields[idx]
            else:
                return None
        else:
            arr = parse_fixed_array_raw(cur.raw)
            if arr is not None and 0 <= idx < arr[0]:
                cur = parse_llvm_type(arr[1])
            else:
                return None
    return cur


def _expand_agg_leaf_types(
    ty: VIRType,
    prefix: tuple[int, ...] = (),
    max_leaves: int = _MAX_EXPANDED_AGG_LEAVES,
) -> tuple[list[tuple[tuple[int, ...], VIRType]], bool]:
    """Expand scalar/ptr leaves of `struct` and `[N x T]` aggregates up to `max_leaves`."""
    out: list[tuple[tuple[int, ...], VIRType]] = []

    def _rec(cur_ty: VIRType, cur_pref: tuple[int, ...]) -> bool:
        if cur_ty.kind == "struct":
            return all(_rec(fty, (*cur_pref, idx)) for idx, fty in enumerate(cur_ty.fields))
        arr = parse_fixed_array_raw(cur_ty.raw)
        if arr is not None:
            cnt, elem_s = arr
            if cnt > max_leaves:
                return False
            if cnt == 0:
                return True
            elem_ty = parse_llvm_type(elem_s)
            return all(_rec(elem_ty, (*cur_pref, idx)) for idx in range(cnt))
        if len(out) >= max_leaves:
            return False
        out.append((cur_pref, cur_ty))
        return True

    ok = _rec(ty, prefix)
    return (out, True) if ok else ([], False)


def _is_ptr_len_struct(ty: VIRType) -> bool:
    return (
        ty.kind == "struct"
        and len(ty.fields) == 2
        and ty.fields[0].kind == "ptr"
        and ty.fields[1].kind == "int"
        and ty.fields[1].bits == 64
    )


def _format_param_struct_field_name(
    param_friendly: str,
    param_ty: VIRType,
    indices: tuple[int, ...],
) -> str:
    if _is_ptr_len_struct(param_ty) and len(indices) == 1:
        if indices[0] == 0:
            return f"addr({param_friendly})"
        if indices[0] == 1:
            return f"len({param_friendly})"
    suffix = "".join(f".field{idx}" for idx in indices)
    return f"{param_friendly}{suffix}"


def _iter_struct_leaf_types(
    ty: VIRType, prefix: tuple[int, ...] = ()
) -> list[tuple[tuple[int, ...], VIRType]]:
    leaves, ok = _expand_agg_leaf_types(ty, prefix=prefix)
    return leaves if ok else []


def _ensure_struct_leaf_materialized(
    agg_name: str,
    full_indices: tuple[int, ...],
    leaf_ty: VIRType,
    env: _SymbolicEnv,
    fresh: _FreshGen,
) -> None:
    if _is_tracked_agg_type(leaf_ty) or leaf_ty.kind == "void":
        return
    key = (agg_name, full_indices)
    if key not in env.struct_fields and key not in env.struct_cond_undef_fields:
        field_tag = f"{agg_name.lstrip('%')}_f{'_'.join(str(x) for x in full_indices)}"
        sym = fresh.for_type(leaf_ty, tag=field_tag)
        env.struct_fields[key] = sym
        param_info = env.param_display_names.get(agg_name)
        if param_info is not None:
            p_friendly, p_ty = param_info
            env.named_inputs[_format_param_struct_field_name(p_friendly, p_ty, full_indices)] = sym
    if leaf_ty.kind == "ptr":
        if key not in env.struct_ptr_bases:
            env.struct_ptr_bases[key] = fresh.bv(64, tag=f"sbase_{agg_name.lstrip('%')}")
        if key not in env.struct_ptr_offsets:
            env.struct_ptr_offsets[key] = fresh.bv(64, tag=f"soff_{agg_name.lstrip('%')}")


def _ptr_contract_label(inst: PtrContractInst) -> str:
    if inst.kind in ("prove_aligned", "ensures_aligned") and inst.align > 0:
        return f"mover.{inst.kind}[{inst.align}](...)"
    if inst.kind == "prove_bank_conflict_free":
        return f"mover.prove_bank_conflict_free[{inst.access_bytes}](...)"
    if inst.kind == "prove_tma_swizzle_box":
        return f"mover.prove_tma_swizzle_box[{inst.align}](...)"
    return f"mover.{inst.kind}(...)"


def _collect_z3_uninterpreted_consts(expr: z3.ExprRef) -> list[z3.ExprRef]:
    """Return unique uninterpreted Z3 constants appearing in `expr`."""
    found: list[z3.ExprRef] = []
    seen_ids: set[int] = set()
    visited: set[int] = set()
    stack: list[z3.ExprRef] = [expr]
    while stack:
        cur = stack.pop()
        cid = cur.get_id()
        if cid in visited:
            continue
        visited.add(cid)
        n = cur.num_args()
        if n == 0:
            if (
                z3.is_const(cur)
                and cur.decl().kind() == z3.Z3_OP_UNINTERPRETED
                and cid not in seen_ids
            ):
                seen_ids.add(cid)
                found.append(cur)
        else:
            for i in range(n):
                stack.append(cur.arg(i))
    return found


_UNDEF_OPERAND_VARS = frozenset({"", "undef", "poison"})
_UNDEF_TOKEN_RE = re.compile(r"\b(?:undef|poison)\b")


def _is_undef_var(v: str | None) -> bool:
    if v is None:
        return True
    if v.startswith(("%", "@")):
        return False
    return v in _UNDEF_OPERAND_VARS or _UNDEF_TOKEN_RE.search(v) is not None


def _is_undef_operand(op: Operand) -> bool:
    return op.const_int is None and op.const_float is None and _is_undef_var(op.var)


def _is_may_undef_operand(op: Operand, env: _SymbolicEnv) -> bool:
    return _is_undef_operand(op) or (op.var is not None and op.var in env.undef_vars)


def _has_cond_undef_operand(op: Operand, env: _SymbolicEnv) -> bool:
    return op.var is not None and op.var in env.cond_undef_vars


def _is_tainted_undef_operand(op: Operand, env: _SymbolicEnv) -> bool:
    return _is_may_undef_operand(op, env) or _has_cond_undef_operand(op, env)


def _cond_undef_defined_guard(expr: _CondUndefExpr) -> z3.BoolRef:
    t_def = (
        z3.BoolVal(False)
        if expr.true_branch is None
        else (
            _cond_undef_defined_guard(expr.true_branch)
            if isinstance(expr.true_branch, _CondUndefExpr)
            else z3.BoolVal(True)
        )
    )
    f_def = (
        z3.BoolVal(False)
        if expr.false_branch is None
        else (
            _cond_undef_defined_guard(expr.false_branch)
            if isinstance(expr.false_branch, _CondUndefExpr)
            else z3.BoolVal(True)
        )
    )
    if z3.is_true(t_def) and z3.is_false(f_def):
        return expr.cond
    if z3.is_false(t_def) and z3.is_true(f_def):
        return cast(z3.BoolRef, z3.Not(expr.cond))
    if z3.is_false(t_def) and z3.is_false(f_def):
        return z3.BoolVal(False)
    if z3.is_true(t_def) and z3.is_true(f_def):
        return z3.BoolVal(True)
    return cast(z3.BoolRef, z3.If(expr.cond, t_def, f_def))


def _clear_undef_dest(dest: str, env: _SymbolicEnv) -> None:
    env.undef_vars.discard(dest)
    env.cond_undef_vars.pop(dest, None)


def _purge_struct_dest(dest: str, env: _SymbolicEnv) -> None:
    env.struct_origins.pop(dest, None)
    env.constructed_aggs.discard(dest)
    for k in [k for k in env.struct_fields if k[0] == dest]:
        del env.struct_fields[k]
    for k in [k for k in env.struct_cond_undef_fields if k[0] == dest]:
        del env.struct_cond_undef_fields[k]
    for k in [k for k in env.struct_ptr_bases if k[0] == dest]:
        del env.struct_ptr_bases[k]
    for k in [k for k in env.struct_ptr_offsets if k[0] == dest]:
        del env.struct_ptr_offsets[k]


def _resolve_struct_leaf(
    op: Operand,
    leaf_path: tuple[int, ...],
    leaf_ty: VIRType,
    env: _SymbolicEnv,
    fresh: _FreshGen,
    *,
    entails_fn: Callable[[z3.BoolRef], bool] | None = None,
) -> tuple[Z3Val, z3.BitVecRef | None, z3.BitVecRef | None] | None:
    if (
        _is_tracked_agg_type(leaf_ty)
        or leaf_ty.kind == "void"
        or _is_tainted_undef_operand(op, env)
        or op.var is None
        or not op.var.startswith("%")
    ):
        return None
    orig_agg, orig_prefix = env.struct_origins.get(op.var, (op.var, ()))
    if orig_agg in env.undef_vars or orig_agg in env.cond_undef_vars:
        return None
    full_idx = (*orig_prefix, *leaf_path)
    if orig_agg not in env.constructed_aggs:
        _ensure_struct_leaf_materialized(orig_agg, full_idx, leaf_ty, env, fresh)
    key = (orig_agg, full_idx)
    if key in env.struct_cond_undef_fields:
        cu_expr = env.struct_cond_undef_fields[key]
        if entails_fn is not None and entails_fn(_cond_undef_defined_guard(cu_expr)):
            return (_eval_cond_undef(cu_expr, fresh), None, None)
        return None
    if key not in env.struct_fields:
        return None
    if leaf_ty.kind == "ptr":
        if key not in env.struct_ptr_bases:
            env.struct_ptr_bases[key] = fresh.bv(64, tag=f"sbase_{orig_agg.lstrip('%')}")
        if key not in env.struct_ptr_offsets:
            env.struct_ptr_offsets[key] = fresh.bv(64, tag=f"soff_{orig_agg.lstrip('%')}")
    return (
        env.struct_fields[key],
        env.struct_ptr_bases.get(key),
        env.struct_ptr_offsets.get(key),
    )


def _eval_cond_undef(expr: _CondUndefExpr, fresh: _FreshGen) -> Z3Val:
    tv = (
        fresh.for_type(expr.ty, tag="undef")
        if expr.true_branch is None
        else (
            _eval_cond_undef(expr.true_branch, fresh)
            if isinstance(expr.true_branch, _CondUndefExpr)
            else expr.true_branch
        )
    )
    fv = (
        fresh.for_type(expr.ty, tag="undef")
        if expr.false_branch is None
        else (
            _eval_cond_undef(expr.false_branch, fresh)
            if isinstance(expr.false_branch, _CondUndefExpr)
            else expr.false_branch
        )
    )
    if expr.ty.kind == "int" and expr.ty.bits == 1:
        return cast(z3.BoolRef, z3.If(expr.cond, _as_bool(tv), _as_bool(fv)))
    bits = expr.ty.bits if expr.ty.kind == "int" and expr.ty.bits > 0 else 64
    return cast(z3.BitVecRef, z3.If(expr.cond, _as_bv(tv, bits), _as_bv(fv, bits)))


def _cast_z3_scalar(op: str, src_bits: int, dst_ty: VIRType, v: Z3Val) -> Z3Val:
    dst_bits = dst_ty.bits if dst_ty.kind == "int" and dst_ty.bits > 0 else 64
    if op == "zext":
        if z3.is_bool(v):
            return cast(
                z3.BitVecRef,
                z3.If(
                    cast(z3.BoolRef, v),
                    z3.BitVecVal(1, dst_bits),
                    z3.BitVecVal(0, dst_bits),
                ),
            )
        bv = _as_bv(v, src_bits)
        return z3.ZeroExt(dst_bits - bv.size(), bv) if dst_bits > bv.size() else bv
    if op == "sext":
        if z3.is_bool(v):
            return cast(
                z3.BitVecRef,
                z3.If(
                    cast(z3.BoolRef, v),
                    z3.BitVecVal(-1, dst_bits),
                    z3.BitVecVal(0, dst_bits),
                ),
            )
        bv = _as_bv(v, src_bits)
        return z3.SignExt(dst_bits - bv.size(), bv) if dst_bits > bv.size() else bv
    bv = _as_bv(v, src_bits)
    if dst_bits == 1:
        return cast(z3.BoolRef, z3.Extract(0, 0, bv) == z3.BitVecVal(1, 1))
    return z3.Extract(dst_bits - 1, 0, bv)


def _cast_cond_undef(
    op: str, src_bits: int, dst_ty: VIRType, expr: _CondUndefExpr
) -> _CondUndefExpr:
    tb: Z3Val | _CondUndefExpr | None = (
        None
        if expr.true_branch is None
        else (
            _cast_cond_undef(op, src_bits, dst_ty, expr.true_branch)
            if isinstance(expr.true_branch, _CondUndefExpr)
            else _cast_z3_scalar(op, src_bits, dst_ty, expr.true_branch)
        )
    )
    fb: Z3Val | _CondUndefExpr | None = (
        None
        if expr.false_branch is None
        else (
            _cast_cond_undef(op, src_bits, dst_ty, expr.false_branch)
            if isinstance(expr.false_branch, _CondUndefExpr)
            else _cast_z3_scalar(op, src_bits, dst_ty, expr.false_branch)
        )
    )
    return _CondUndefExpr(cond=expr.cond, true_branch=tb, false_branch=fb, ty=dst_ty)


_MAX_COND_UNDEF_DEPTH = 6


def _cond_undef_depth(node: Z3Val | _CondUndefExpr | None) -> int:
    if not isinstance(node, _CondUndefExpr):
        return 0
    return 1 + max(_cond_undef_depth(node.true_branch), _cond_undef_depth(node.false_branch))


def _lift_unary_cond_undef(
    node: Z3Val | _CondUndefExpr | None,
    dst_ty: VIRType,
    fn: Callable[[Z3Val], Z3Val | _CondUndefExpr | None],
) -> Z3Val | _CondUndefExpr | None:
    if node is None:
        return None
    if isinstance(node, _CondUndefExpr):
        if _cond_undef_depth(node) > _MAX_COND_UNDEF_DEPTH:
            return None
        tb = _lift_unary_cond_undef(node.true_branch, dst_ty, fn)
        fb = _lift_unary_cond_undef(node.false_branch, dst_ty, fn)
        if tb is None and fb is None:
            return None
        return _CondUndefExpr(cond=node.cond, true_branch=tb, false_branch=fb, ty=dst_ty)
    return fn(node)


def _lift_binary_cond_undef(
    lhs: Z3Val | _CondUndefExpr | None,
    rhs: Z3Val | _CondUndefExpr | None,
    dst_ty: VIRType,
    fn: Callable[[Z3Val, Z3Val], Z3Val | _CondUndefExpr | None],
) -> Z3Val | _CondUndefExpr | None:
    if lhs is None or rhs is None:
        return None
    if _cond_undef_depth(lhs) + _cond_undef_depth(rhs) > _MAX_COND_UNDEF_DEPTH:
        return None
    if isinstance(lhs, _CondUndefExpr):
        tb = _lift_binary_cond_undef(lhs.true_branch, rhs, dst_ty, fn)
        fb = _lift_binary_cond_undef(lhs.false_branch, rhs, dst_ty, fn)
        if tb is None and fb is None:
            return None
        return _CondUndefExpr(cond=lhs.cond, true_branch=tb, false_branch=fb, ty=dst_ty)
    if isinstance(rhs, _CondUndefExpr):
        tb = _lift_binary_cond_undef(lhs, rhs.true_branch, dst_ty, fn)
        fb = _lift_binary_cond_undef(lhs, rhs.false_branch, dst_ty, fn)
        if tb is None and fb is None:
            return None
        return _CondUndefExpr(cond=rhs.cond, true_branch=tb, false_branch=fb, ty=dst_ty)
    return fn(lhs, rhs)


def _store_cond_or_undef_scalar(
    dest: str, res: Z3Val | _CondUndefExpr | None, env: _SymbolicEnv
) -> None:
    if res is None:
        env.values.pop(dest, None)
        env.cond_undef_vars.pop(dest, None)
        env.undef_vars.add(dest)
    elif isinstance(res, _CondUndefExpr):
        env.values.pop(dest, None)
        env.undef_vars.discard(dest)
        env.cond_undef_vars[dest] = res
    else:
        _clear_undef_dest(dest, env)
        env.values[dest] = res


def _is_const_out_of_range_shift(inst: BinOpInst) -> bool:
    if inst.op not in ("shl", "lshr", "ashr") or inst.rhs.const_int is None:
        return False
    bits = inst.ty.bits if inst.ty.bits > 0 else 64
    return (inst.rhs.const_int & ((1 << bits) - 1)) >= bits


def _inst_directly_carries_undef(inst: Instruction) -> bool:
    if isinstance(inst, ExtractValueInst):
        return _is_undef_operand(inst.agg)
    if isinstance(inst, BinOpInst):
        return (
            _is_undef_operand(inst.lhs)
            or _is_undef_operand(inst.rhs)
            or _is_const_out_of_range_shift(inst)
        )
    if isinstance(inst, ICmpInst):
        return _is_undef_operand(inst.lhs) or _is_undef_operand(inst.rhs)
    if isinstance(inst, IntrinsicInst):
        return any(_is_undef_operand(a) for a in inst.args)
    if isinstance(inst, PhiInst):
        return any(_is_undef_operand(op) for op, _ in inst.incoming)
    if isinstance(inst, SelectInst):
        return (
            _is_undef_operand(inst.cond)
            or _is_undef_operand(inst.true_val)
            or _is_undef_operand(inst.false_val)
        )
    if isinstance(inst, CastInst):
        return _is_undef_operand(inst.val)
    if isinstance(inst, GepInst):
        return _is_undef_operand(inst.base) or _is_undef_operand(inst.index)
    if isinstance(inst, CallInst):
        return any(_is_undef_operand(a) for a in inst.args)
    return False


def _propagate_havoc_undef_in_loop_body(
    body_insts: list[Instruction],
    env: _SymbolicEnv,
    get_summary: Callable[[str], _FunctionSummary | None],
    *,
    entails_shift_in_range: Callable[[Operand, int], bool] | None = None,
) -> None:
    """Propagate multi-hop scalar/ptr `undef_vars` across a havoced loop body."""
    changed = True
    while changed:
        changed = False
        for binst in body_insts:
            d_info = _inst_dest_type(binst)
            if d_info is None:
                continue
            dest, dty = d_info
            if _is_tracked_agg_type(dty) or dty.kind == "void" or dest in env.undef_vars:
                continue
            tainted = False
            if isinstance(binst, ExtractValueInst):
                if _is_tainted_undef_operand(binst.agg, env):
                    tainted = True
                elif binst.agg.var is not None and binst.agg.var.startswith("%"):
                    o_agg, o_pref = env.struct_origins.get(binst.agg.var, (binst.agg.var, ()))
                    if (
                        o_agg in env.undef_vars
                        or o_agg in env.cond_undef_vars
                        or (
                            o_agg in env.constructed_aggs
                            and (o_agg, (*o_pref, *binst.indices)) not in env.struct_fields
                            and (o_agg, (*o_pref, *binst.indices))
                            not in env.struct_cond_undef_fields
                        )
                    ):
                        tainted = True
            elif isinstance(binst, BinOpInst):
                if (
                    _is_tainted_undef_operand(binst.lhs, env)
                    or _is_tainted_undef_operand(binst.rhs, env)
                    or _is_const_out_of_range_shift(binst)
                ):
                    tainted = True
                elif binst.op in ("shl", "lshr", "ashr") and binst.rhs.const_int is None:
                    sbits = binst.ty.bits if binst.ty.bits > 0 else 64
                    if entails_shift_in_range is None or not entails_shift_in_range(
                        binst.rhs, sbits
                    ):
                        tainted = True
            elif isinstance(binst, ICmpInst):
                tainted = _is_tainted_undef_operand(binst.lhs, env) or _is_tainted_undef_operand(
                    binst.rhs, env
                )
            elif isinstance(binst, IntrinsicInst):
                tainted = any(_is_tainted_undef_operand(a, env) for a in binst.args)
            elif isinstance(binst, PhiInst):
                tainted = any(_is_tainted_undef_operand(op, env) for op, _ in binst.incoming)
            elif isinstance(binst, SelectInst):
                tainted = (
                    _is_tainted_undef_operand(binst.cond, env)
                    or _is_tainted_undef_operand(binst.true_val, env)
                    or _is_tainted_undef_operand(binst.false_val, env)
                )
            elif isinstance(binst, CastInst):
                tainted = _is_tainted_undef_operand(binst.val, env)
            elif isinstance(binst, GepInst):
                tainted = _is_tainted_undef_operand(binst.base, env) or _is_tainted_undef_operand(
                    binst.index, env
                )
            elif isinstance(binst, CallInst):
                csum = get_summary(binst.callee)
                if (csum is not None and csum.may_return_undef) or any(
                    _is_tainted_undef_operand(a, env)
                    or (a.var is not None and a.var in env.constructed_aggs)
                    for a in binst.args
                ):
                    tainted = True
            if tainted:
                env.values.pop(dest, None)
                env.cond_undef_vars.pop(dest, None)
                env.ptr_bases.pop(dest, None)
                env.ptr_offsets.pop(dest, None)
                env.ptr_root_addrs.pop(dest, None)
                env.undef_vars.add(dest)
                changed = True


_CONST_GEP_RE = re.compile(r"^getelementptr(?:\s+(?:inbounds|nuw|nusw))*\s*\((.+)\)$")
_CONST_GEP_PTR_RE = re.compile(r"^ptr(?:\s+addrspace\(\d+\))?\s+(@(?:\"[^\"]+\"|[^\s,)]+))$")
_CONST_GEP_IDX_RE = re.compile(r"^i\d+\s+(-?\d+)$")
_CONST_GEP_ELEM_BYTES = {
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


def _parse_const_gep_expr(raw: str | None) -> tuple[str, int] | None:
    """Parse canonical LLVM constant GEP `getelementptr ...(elem_ty, ptr @g, iN off)`."""
    if not raw or not raw.startswith("getelementptr"):
        return None
    m = _CONST_GEP_RE.match(raw.strip())
    if m is None:
        return None
    parts = [p.strip() for p in _split_top_level(m.group(1))]
    if len(parts) != 3:
        return None
    elem_bytes = _CONST_GEP_ELEM_BYTES.get(parts[0])
    if elem_bytes is None:
        return None
    m_ptr = _CONST_GEP_PTR_RE.match(parts[1])
    m_idx = _CONST_GEP_IDX_RE.match(parts[2])
    if m_ptr is None or m_idx is None:
        return None
    return m_ptr.group(1), int(m_idx.group(1)) * elem_bytes


def _get_ptr_base(op: Operand, env: _SymbolicEnv, fresh: _FreshGen) -> z3.BitVecRef:
    if _is_may_undef_operand(op, env):
        return fresh.bv(64, tag="base_undef")
    if op.var is not None and op.var in env.cond_undef_vars:
        if op.var in env.ptr_bases:
            def_g = _cond_undef_defined_guard(env.cond_undef_vars[op.var])
            return cast(
                z3.BitVecRef,
                z3.If(def_g, env.ptr_bases[op.var], fresh.bv(64, tag="base_undef")),
            )
        return fresh.bv(64, tag="base_undef")
    cgep = _parse_const_gep_expr(op.var)
    if cgep is not None:
        return _get_ptr_base(Operand(var=cgep[0], ty=PTR_TYPE), env, fresh)
    key = op.var or str(op)
    if key not in env.ptr_bases:
        tag_s = key.lstrip("%")
        env.ptr_bases[key] = fresh.bv(64, tag=f"base_{tag_s}")
        env.ptr_offsets.setdefault(key, fresh.bv(64, tag=f"off_{tag_s}"))
    return env.ptr_bases[key]


def _get_ptr_offset(op: Operand, env: _SymbolicEnv, fresh: _FreshGen) -> z3.BitVecRef:
    if _is_may_undef_operand(op, env):
        return fresh.bv(64, tag="off_undef")
    if op.var is not None and op.var in env.cond_undef_vars:
        if op.var in env.ptr_offsets:
            def_g = _cond_undef_defined_guard(env.cond_undef_vars[op.var])
            return cast(
                z3.BitVecRef,
                z3.If(def_g, env.ptr_offsets[op.var], fresh.bv(64, tag="off_undef")),
            )
        return fresh.bv(64, tag="off_undef")
    cgep = _parse_const_gep_expr(op.var)
    if cgep is not None:
        base_off = _get_ptr_offset(Operand(var=cgep[0], ty=PTR_TYPE), env, fresh)
        return cast(z3.BitVecRef, base_off + z3.BitVecVal(cgep[1], 64))
    key = op.var or str(op)
    _ = _get_ptr_base(op, env, fresh)
    if key not in env.ptr_offsets:
        env.ptr_offsets[key] = fresh.bv(64, tag=f"off_{key.lstrip('%')}")
    return env.ptr_offsets[key]


def _get_ptr_addr(op: Operand, env: _SymbolicEnv, fresh: _FreshGen) -> z3.BitVecRef:
    return _as_bv(_eval_operand(op, env, fresh), 64)


def _make_active_slice_scope(
    inst: PtrContractInst, env: _SymbolicEnv, fresh: _FreshGen
) -> _ActiveSliceScope:
    assert inst.ptr_b is not None and inst.len_a is not None and inst.len_b is not None
    return _ActiveSliceScope(
        marker_ir_line=inst.ir_line,
        base_a=_get_ptr_base(inst.ptr_a, env, fresh),
        off_a=_get_ptr_offset(inst.ptr_a, env, fresh),
        len_a=_as_bv(_eval_operand(inst.len_a, env, fresh), 64),
        elem_bytes_a=inst.elem_bytes_a,
        base_b=_get_ptr_base(inst.ptr_b, env, fresh),
        off_b=_get_ptr_offset(inst.ptr_b, env, fresh),
        len_b=_as_bv(_eval_operand(inst.len_b, env, fresh), 64),
        elem_bytes_b=inst.elem_bytes_b,
    )


def _ptr_contract_formula(inst: PtrContractInst, env: _SymbolicEnv, fresh: _FreshGen) -> z3.BoolRef:
    if inst.kind in ("prove_bank_conflict_free", "prove_race_free", "prove_mma_fragment_layout"):
        return cast(z3.BoolRef, z3.BoolVal(True))
    if inst.kind == "prove_tma_swizzle_box":
        if inst.align not in (32, 64, 128):
            return cast(z3.BoolRef, z3.BoolVal(False))
        assert inst.len_a is not None and inst.len_b is not None and inst.ptr_b is not None
        addr = _get_ptr_addr(inst.ptr_a, env, fresh)
        swz_mask = z3.BitVecVal(inst.align - 1, 64)
        zero64 = z3.BitVecVal(0, 64)
        b_rows = _as_bv(_eval_operand(inst.len_a, env, fresh), 64)
        b_cols = _as_bv(_eval_operand(inst.len_b, env, fresh), 64)
        b_eb = _as_bv(_eval_operand(inst.ptr_b, env, fresh), 64)
        row_bytes = b_cols * b_eb
        row_bytes_128 = z3.SignExt(64, b_cols) * z3.SignExt(64, b_eb)
        no_ovf = z3.And(
            row_bytes_128 > z3.BitVecVal(0, 128),
            row_bytes_128 <= z3.BitVecVal(INT64_MAX, 128),
        )
        return cast(
            z3.BoolRef,
            z3.And(
                (addr & swz_mask) == zero64,
                b_rows > zero64,
                b_cols > zero64,
                b_eb > zero64,
                no_ovf,
                (row_bytes & swz_mask) == zero64,
            ),
        )
    if inst.kind in ("requires_aligned", "prove_aligned", "axiom_aligned", "ensures_aligned"):
        addr = _get_ptr_addr(inst.ptr_a, env, fresh)
        mask = z3.BitVecVal(max(1, inst.align) - 1, 64)
        return cast(z3.BoolRef, (addr & mask) == z3.BitVecVal(0, 64))
    if inst.kind in ("requires_nonnull", "prove_nonnull", "axiom_nonnull"):
        addr = _get_ptr_addr(inst.ptr_a, env, fresh)
        return cast(z3.BoolRef, addr != z3.BitVecVal(0, 64))
    if inst.kind in ("requires_disjoint_slices", "prove_disjoint_slices"):
        assert inst.ptr_b is not None and inst.len_a is not None and inst.len_b is not None
        b1 = _get_ptr_base(inst.ptr_a, env, fresh)
        b2 = _get_ptr_base(inst.ptr_b, env, fresh)
        off_a = _get_ptr_offset(inst.ptr_a, env, fresh)
        off_b = _get_ptr_offset(inst.ptr_b, env, fresh)
        la = _as_bv(_eval_operand(inst.len_a, env, fresh), 64)
        lb = _as_bv(_eval_operand(inst.len_b, env, fresh), 64)
        z0 = z3.BitVecVal(0, 64)
        eb_a = max(1, inst.elem_bytes_a)
        eb_b = max(1, inst.elem_bytes_b)
        max_la = z3.BitVecVal((1 << 62) // eb_a, 64)
        max_lb = z3.BitVecVal((1 << 62) // eb_b, 64)
        valid_lens = z3.And(la >= z0, la <= max_la, lb >= z0, lb <= max_lb)
        sz_a = la * z3.BitVecVal(eb_a, 64)
        sz_b = lb * z3.BitVecVal(eb_b, 64)
        imax_bv = z3.BitVecVal(INT64_MAX, 64)
        # Relative displacement cancels any shared symbolic starting offset `soff_0`
        # (`(soff_0 + 4*d) - soff_0 == 4*d`) while forbidding 64-bit modulo wraparound!
        delta_ab = cast(z3.BitVecRef, z3.simplify(off_b - off_a))
        delta_ba = cast(z3.BitVecRef, z3.simplify(off_a - off_b))
        a_before_b = z3.And(delta_ab >= sz_a, delta_ab <= imax_bv - sz_b)
        b_before_a = z3.And(delta_ba >= sz_b, delta_ba <= imax_bv - sz_a)
        intervals_disjoint = z3.And(valid_lens, z3.Or(a_before_b, b_before_a))
        return cast(z3.BoolRef, z3.Or(b1 != b2, la == z0, lb == z0, intervals_disjoint))
    assert inst.ptr_b is not None
    b1 = _get_ptr_base(inst.ptr_a, env, fresh)
    b2 = _get_ptr_base(inst.ptr_b, env, fresh)
    return cast(z3.BoolRef, b1 != b2)


def _ptr_contract_role(kind: str) -> Literal["requires", "prove", "axiom", "ensures"]:
    if kind.startswith("requires_"):
        return "requires"
    if kind.startswith("prove_"):
        return "prove"
    if kind.startswith("ensures_"):
        return "ensures"
    return "axiom"


def _eval_operand(op: Operand, env: _SymbolicEnv, fresh: _FreshGen) -> Z3Val:
    if op.const_int is not None:
        if op.ty.kind == "int" and op.ty.bits == 1:
            return z3.BoolVal(op.const_int != 0)
        bits = op.ty.bits if op.ty.kind == "int" and op.ty.bits > 0 else 64
        return z3.BitVecVal(op.const_int, bits)
    if _is_may_undef_operand(op, env):
        return fresh.for_type(op.ty, tag="undef")
    if op.var is not None and op.var in env.cond_undef_vars:
        return _eval_cond_undef(env.cond_undef_vars[op.var], fresh)
    if op.var is not None and op.var in env.values:
        return env.values[op.var]
    cgep = _parse_const_gep_expr(op.var)
    if cgep is not None:
        base_v = _as_bv(_eval_operand(Operand(var=cgep[0], ty=PTR_TYPE), env, fresh), 64)
        return cast(z3.BitVecRef, base_v + z3.BitVecVal(cgep[1], 64))
    sym = fresh.for_type(op.ty, tag="ext")
    if op.var is not None:
        env.values[op.var] = sym
    return sym


_FLAT64_PTR_SPACES = ("", "ptr", "ptr addrspace(0)", "ptr addrspace(1)")


def _eval_pure_inst(
    inst: Instruction,
    env: _SymbolicEnv,
    fresh: _FreshGen,
) -> None:
    """Evaluate a pure scalar/struct/pointer SSA instruction into `env`."""
    if isinstance(inst, BinOpInst):
        if (
            _is_may_undef_operand(inst.lhs, env)
            or _is_may_undef_operand(inst.rhs, env)
            or _is_const_out_of_range_shift(inst)
        ):
            env.values.pop(inst.dest, None)
            env.cond_undef_vars.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
            return
        bits = inst.ty.bits if inst.ty.bits > 0 else 64
        is_sym_shift = inst.op in ("shl", "lshr", "ashr") and inst.rhs.const_int is None

        def _eval_bin_pair(lv: Z3Val, rv: Z3Val) -> Z3Val:
            if bits == 1:
                a_b = _as_bool(lv)
                b_b = _as_bool(rv)
                if inst.op == "and":
                    return cast(z3.BoolRef, z3.And(a_b, b_b))
                if inst.op == "or":
                    return cast(z3.BoolRef, z3.Or(a_b, b_b))
                if inst.op == "xor":
                    return cast(z3.BoolRef, z3.Xor(a_b, b_b))
                return _eval_bv_binop(inst.op, _as_bv(a_b, 1), _as_bv(b_b, 1), fresh)
            return _eval_bv_binop(inst.op, _as_bv(lv, bits), _as_bv(rv, bits), fresh)

        if (
            is_sym_shift
            or _has_cond_undef_operand(inst.lhs, env)
            or _has_cond_undef_operand(inst.rhs, env)
        ):
            l_node: Z3Val | _CondUndefExpr = (
                env.cond_undef_vars[inst.lhs.var]
                if (inst.lhs.var is not None and inst.lhs.var in env.cond_undef_vars)
                else _eval_operand(inst.lhs, env, fresh)
            )
            r_node: Z3Val | _CondUndefExpr = (
                env.cond_undef_vars[inst.rhs.var]
                if (inst.rhs.var is not None and inst.rhs.var in env.cond_undef_vars)
                else _eval_operand(inst.rhs, env, fresh)
            )

            def _eval_bin_or_sym_shift(lv: Z3Val, rv: Z3Val) -> Z3Val | _CondUndefExpr:
                det_val = _eval_bin_pair(lv, rv)
                if not is_sym_shift:
                    return det_val
                r_bv = _as_bv(rv, bits)
                in_range = (
                    z3.Not(_as_bool(rv)) if bits == 1 else z3.ULT(r_bv, z3.BitVecVal(bits, bits))
                )
                return _CondUndefExpr(
                    cond=cast(z3.BoolRef, in_range),
                    true_branch=det_val,
                    false_branch=None,
                    ty=inst.ty,
                )

            _store_cond_or_undef_scalar(
                inst.dest,
                _lift_binary_cond_undef(l_node, r_node, inst.ty, _eval_bin_or_sym_shift),
                env,
            )
            return

        _clear_undef_dest(inst.dest, env)
        env.values[inst.dest] = _eval_bin_pair(
            _eval_operand(inst.lhs, env, fresh),
            _eval_operand(inst.rhs, env, fresh),
        )
        return

    if isinstance(inst, ICmpInst):
        if _is_may_undef_operand(inst.lhs, env) or _is_may_undef_operand(inst.rhs, env):
            env.values.pop(inst.dest, None)
            env.cond_undef_vars.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
            return

        def _eval_icmp_pair(lv: Z3Val, rv: Z3Val) -> Z3Val:
            if inst.ty.kind == "int" and inst.ty.bits == 1:
                la = _as_bool(lv)
                rb = _as_bool(rv)
                if inst.pred == "eq":
                    return cast(z3.BoolRef, la == rb)
                if inst.pred == "ne":
                    return cast(z3.BoolRef, la != rb)
            cbits = inst.ty.bits if inst.ty.kind == "int" and inst.ty.bits > 0 else 64
            return _eval_icmp(inst.pred, _as_bv(lv, cbits), _as_bv(rv, cbits))

        if _has_cond_undef_operand(inst.lhs, env) or _has_cond_undef_operand(inst.rhs, env):
            l_node = (
                env.cond_undef_vars[inst.lhs.var]
                if (inst.lhs.var is not None and inst.lhs.var in env.cond_undef_vars)
                else _eval_operand(inst.lhs, env, fresh)
            )
            r_node = (
                env.cond_undef_vars[inst.rhs.var]
                if (inst.rhs.var is not None and inst.rhs.var in env.cond_undef_vars)
                else _eval_operand(inst.rhs, env, fresh)
            )
            _store_cond_or_undef_scalar(
                inst.dest,
                _lift_binary_cond_undef(l_node, r_node, I1_TYPE, _eval_icmp_pair),
                env,
            )
            return

        _clear_undef_dest(inst.dest, env)
        env.values[inst.dest] = _eval_icmp_pair(
            _eval_operand(inst.lhs, env, fresh),
            _eval_operand(inst.rhs, env, fresh),
        )
        return

    if isinstance(inst, SelectInst):
        c_u = _is_tainted_undef_operand(inst.cond, env)
        if _is_tracked_agg_type(inst.ty):
            cond = _as_bool(_eval_operand(inst.cond, env, fresh))
            resolved_pairs: list[
                tuple[
                    tuple[int, ...],
                    VIRType,
                    tuple[Z3Val, z3.BitVecRef | None, z3.BitVecRef | None],
                    tuple[Z3Val, z3.BitVecRef | None, z3.BitVecRef | None],
                ]
            ] = []
            leaves, is_complete = _expand_agg_leaf_types(inst.ty)
            if not c_u and is_complete:
                for leaf_path, leaf_ty in leaves:
                    if _is_tracked_agg_type(leaf_ty) or leaf_ty.kind == "void":
                        continue
                    t_res = _resolve_struct_leaf(inst.true_val, leaf_path, leaf_ty, env, fresh)
                    f_res = _resolve_struct_leaf(inst.false_val, leaf_path, leaf_ty, env, fresh)
                    if t_res is not None and f_res is not None:
                        resolved_pairs.append((leaf_path, leaf_ty, t_res, f_res))
            _purge_struct_dest(inst.dest, env)
            _clear_undef_dest(inst.dest, env)
            env.constructed_aggs.add(inst.dest)
            for leaf_path, leaf_ty, (t_v, t_b, t_o), (f_v, f_b, f_o) in resolved_pairs:
                if leaf_ty.kind == "int" and leaf_ty.bits == 1:
                    env.struct_fields[(inst.dest, leaf_path)] = z3.If(
                        cond, _as_bool(t_v), _as_bool(f_v)
                    )
                else:
                    lbits = leaf_ty.bits if leaf_ty.kind == "int" and leaf_ty.bits > 0 else 64
                    env.struct_fields[(inst.dest, leaf_path)] = z3.If(
                        cond, _as_bv(t_v, lbits), _as_bv(f_v, lbits)
                    )
                if leaf_ty.kind == "ptr":
                    tb = t_b if t_b is not None else fresh.bv(64, tag="sbase_sel")
                    fb = f_b if f_b is not None else fresh.bv(64, tag="sbase_sel")
                    to_ = t_o if t_o is not None else fresh.bv(64, tag="soff_sel")
                    fo_ = f_o if f_o is not None else fresh.bv(64, tag="soff_sel")
                    env.struct_ptr_bases[(inst.dest, leaf_path)] = cast(
                        z3.BitVecRef, z3.If(cond, tb, fb)
                    )
                    env.struct_ptr_offsets[(inst.dest, leaf_path)] = cast(
                        z3.BitVecRef, z3.If(cond, to_, fo_)
                    )
            env.values[inst.dest] = fresh.for_type(inst.ty, tag="agg_sel")
            return

        if inst.ty.kind == "ptr":
            if (
                c_u
                or _is_tainted_undef_operand(inst.true_val, env)
                or _is_tainted_undef_operand(inst.false_val, env)
            ):
                env.values.pop(inst.dest, None)
                env.ptr_bases.pop(inst.dest, None)
                env.ptr_offsets.pop(inst.dest, None)
                env.ptr_root_addrs.pop(inst.dest, None)
                env.cond_undef_vars.pop(inst.dest, None)
                env.undef_vars.add(inst.dest)
                return
            cond = _as_bool(_eval_operand(inst.cond, env, fresh))
            t_addr = _as_bv(_eval_operand(inst.true_val, env, fresh), 64)
            f_addr = _as_bv(_eval_operand(inst.false_val, env, fresh), 64)
            t_base = _get_ptr_base(inst.true_val, env, fresh)
            f_base = _get_ptr_base(inst.false_val, env, fresh)
            t_off = _get_ptr_offset(inst.true_val, env, fresh)
            f_off = _get_ptr_offset(inst.false_val, env, fresh)
            t_key = inst.true_val.var or str(inst.true_val)
            f_key = inst.false_val.var or str(inst.false_val)
            t_root = env.ptr_root_addrs.get(t_key, t_addr)
            f_root = env.ptr_root_addrs.get(f_key, f_addr)
            _clear_undef_dest(inst.dest, env)
            env.values[inst.dest] = z3.If(cond, t_addr, f_addr)
            env.ptr_bases[inst.dest] = cast(z3.BitVecRef, z3.If(cond, t_base, f_base))
            env.ptr_offsets[inst.dest] = cast(z3.BitVecRef, z3.If(cond, t_off, f_off))
            env.ptr_root_addrs[inst.dest] = cast(z3.BitVecRef, z3.If(cond, t_root, f_root))
            return

        t_may = _is_may_undef_operand(inst.true_val, env)
        f_may = _is_may_undef_operand(inst.false_val, env)
        t_cu = env.cond_undef_vars.get(inst.true_val.var) if inst.true_val.var is not None else None
        f_cu = (
            env.cond_undef_vars.get(inst.false_val.var) if inst.false_val.var is not None else None
        )
        if c_u or (t_may and f_may):
            env.values.pop(inst.dest, None)
            env.cond_undef_vars.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
            return
        if t_may or f_may or t_cu is not None or f_cu is not None:
            cond = _as_bool(_eval_operand(inst.cond, env, fresh))
            t_branch: Z3Val | _CondUndefExpr | None = (
                None
                if t_may
                else (t_cu if t_cu is not None else _eval_operand(inst.true_val, env, fresh))
            )
            f_branch: Z3Val | _CondUndefExpr | None = (
                None
                if f_may
                else (f_cu if f_cu is not None else _eval_operand(inst.false_val, env, fresh))
            )
            env.values.pop(inst.dest, None)
            env.undef_vars.discard(inst.dest)
            env.cond_undef_vars[inst.dest] = _CondUndefExpr(
                cond=cond,
                true_branch=t_branch,
                false_branch=f_branch,
                ty=inst.ty,
            )
            return

        cond = _as_bool(_eval_operand(inst.cond, env, fresh))
        tv = _eval_operand(inst.true_val, env, fresh)
        fv = _eval_operand(inst.false_val, env, fresh)
        _clear_undef_dest(inst.dest, env)
        if inst.ty.kind == "int" and inst.ty.bits == 1:
            tb = _as_bool(tv)
            fb = _as_bool(fv)
            if z3.is_false(fb):
                env.values[inst.dest] = z3.And(cond, tb)
            elif z3.is_true(tb):
                env.values[inst.dest] = z3.Or(cond, fb)
            else:
                env.values[inst.dest] = z3.If(cond, tb, fb)
        else:
            bits = inst.ty.bits if inst.ty.kind == "int" and inst.ty.bits > 0 else 64
            env.values[inst.dest] = z3.If(cond, _as_bv(tv, bits), _as_bv(fv, bits))
        return

    if isinstance(inst, CastInst):
        if _is_may_undef_operand(inst.val, env):
            env.values.pop(inst.dest, None)
            env.ptr_bases.pop(inst.dest, None)
            env.ptr_offsets.pop(inst.dest, None)
            env.ptr_root_addrs.pop(inst.dest, None)
            env.cond_undef_vars.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
            return
        if inst.val.var is not None and inst.val.var in env.cond_undef_vars:
            cu_src = env.cond_undef_vars[inst.val.var]
            if inst.dst_ty.kind != "ptr" and inst.op in ("zext", "sext", "trunc"):
                env.values.pop(inst.dest, None)
                env.undef_vars.discard(inst.dest)
                env.cond_undef_vars[inst.dest] = _cast_cond_undef(
                    inst.op, inst.src_ty.bits or 64, inst.dst_ty, cu_src
                )
            elif (
                inst.op == "ptrtoint"
                and inst.src_ty.kind == "ptr"
                and inst.dst_ty.kind == "int"
                and inst.dst_ty.bits == 64
            ):
                env.values.pop(inst.dest, None)
                env.undef_vars.discard(inst.dest)
                env.cond_undef_vars[inst.dest] = _CondUndefExpr(
                    cond=cu_src.cond,
                    true_branch=cu_src.true_branch,
                    false_branch=cu_src.false_branch,
                    ty=inst.dst_ty,
                )
            else:
                env.values.pop(inst.dest, None)
                env.ptr_bases.pop(inst.dest, None)
                env.ptr_offsets.pop(inst.dest, None)
                env.ptr_root_addrs.pop(inst.dest, None)
                env.cond_undef_vars.pop(inst.dest, None)
                env.undef_vars.add(inst.dest)
            return

        v = _eval_operand(inst.val, env, fresh)
        if inst.op in ("zext", "sext", "trunc"):
            _clear_undef_dest(inst.dest, env)
            env.values[inst.dest] = _cast_z3_scalar(inst.op, inst.src_ty.bits or 64, inst.dst_ty, v)
        elif (
            inst.op == "ptrtoint"
            and inst.src_ty.kind == "ptr"
            and inst.dst_ty.kind == "int"
            and inst.dst_ty.bits == 64
        ):
            src_addr = _get_ptr_addr(inst.val, env, fresh)
            _clear_undef_dest(inst.dest, env)
            env.values[inst.dest] = src_addr
        elif (
            inst.op == "bitcast"
            and inst.src_ty.kind == "ptr"
            and inst.dst_ty.kind == "ptr"
            and inst.src_ty.raw == inst.dst_ty.raw
        ):
            src_addr = _get_ptr_addr(inst.val, env, fresh)
            src_key = inst.val.var or str(inst.val)
            s_base = _get_ptr_base(inst.val, env, fresh)
            s_off = _get_ptr_offset(inst.val, env, fresh)
            s_root = env.ptr_root_addrs.get(src_key, src_addr)
            _clear_undef_dest(inst.dest, env)
            env.values[inst.dest] = src_addr
            env.ptr_bases[inst.dest] = s_base
            env.ptr_offsets[inst.dest] = s_off
            env.ptr_root_addrs[inst.dest] = s_root
            if inst.val.var is not None:
                src_norm = normalize_local_ssa_name(inst.val.var)
                dst_norm = normalize_local_ssa_name(inst.dest)
                if src_norm in env.slot_alloca_roots:
                    env.slot_alloca_roots[dst_norm] = env.slot_alloca_roots[src_norm]
                    if src_norm in env.slot_const_byte_offsets:
                        env.slot_const_byte_offsets[dst_norm] = env.slot_const_byte_offsets[
                            src_norm
                        ]
        elif inst.op == "addrspacecast" and inst.src_ty.kind == "ptr" and inst.dst_ty.kind == "ptr":
            src_addr = _get_ptr_addr(inst.val, env, fresh)
            src_key = inst.val.var or str(inst.val)
            s_base = _get_ptr_base(inst.val, env, fresh)
            s_off = _get_ptr_offset(inst.val, env, fresh)
            s_root = env.ptr_root_addrs.get(src_key, src_addr)
            _clear_undef_dest(inst.dest, env)
            generic_spaces = ("", "ptr", "ptr addrspace(0)")
            if inst.src_ty.raw in _FLAT64_PTR_SPACES and inst.dst_ty.raw in _FLAT64_PTR_SPACES:
                env.ptr_bases[inst.dest] = s_base
                env.ptr_offsets[inst.dest] = s_off
                env.values[inst.dest] = src_addr
                env.ptr_root_addrs[inst.dest] = s_root
            elif inst.src_ty.raw == "ptr addrspace(3)" and inst.dst_ty.raw in generic_spaces:
                win = (
                    env.smem_window_base
                    if env.smem_window_base is not None
                    else fresh.bv(64, tag="smem_win")
                )
                env.ptr_bases[inst.dest] = s_base
                env.ptr_offsets[inst.dest] = s_off
                env.values[inst.dest] = win + src_addr
                env.ptr_root_addrs[inst.dest] = win + s_root
            elif inst.src_ty.raw in generic_spaces and inst.dst_ty.raw == "ptr addrspace(3)":
                win = (
                    env.smem_window_base
                    if env.smem_window_base is not None
                    else fresh.bv(64, tag="smem_win")
                )
                env.ptr_bases[inst.dest] = s_base
                env.ptr_offsets[inst.dest] = s_off
                env.values[inst.dest] = src_addr - win
                env.ptr_root_addrs[inst.dest] = s_root - win
            elif (
                inst.src_ty.raw == "ptr addrspace(3)" and inst.dst_ty.raw == "ptr addrspace(1)"
            ) or (inst.src_ty.raw == "ptr addrspace(1)" and inst.dst_ty.raw == "ptr addrspace(3)"):
                # Disjoint hardware address spaces: never equate addresses, bases, or offsets.
                env.values[inst.dest] = fresh.for_type(inst.dst_ty, tag="cast")
                env.ptr_bases[inst.dest] = fresh.bv(64, tag="cast_base")
                env.ptr_offsets[inst.dest] = fresh.bv(64, tag="cast_off")
                env.ptr_root_addrs.pop(inst.dest, None)
            else:
                env.ptr_bases[inst.dest] = s_base
                env.ptr_offsets[inst.dest] = s_off
                env.values[inst.dest] = fresh.for_type(inst.dst_ty, tag="cast")
                env.ptr_root_addrs.pop(inst.dest, None)
            if inst.val.var is not None:
                src_norm = normalize_local_ssa_name(inst.val.var)
                dst_norm = normalize_local_ssa_name(inst.dest)
                if src_norm in env.slot_alloca_roots:
                    env.slot_alloca_roots[dst_norm] = env.slot_alloca_roots[src_norm]
                    if src_norm in env.slot_const_byte_offsets:
                        env.slot_const_byte_offsets[dst_norm] = env.slot_const_byte_offsets[
                            src_norm
                        ]
        else:
            _clear_undef_dest(inst.dest, env)
            if _is_tracked_agg_type(inst.dst_ty):
                _purge_struct_dest(inst.dest, env)
                env.constructed_aggs.add(inst.dest)
            env.values[inst.dest] = fresh.for_type(inst.dst_ty, tag="cast")
        return

    if isinstance(inst, ExtractValueInst):
        is_ssa_agg = (
            inst.agg.var is not None
            and inst.agg.var.startswith("%")
            and not _is_tainted_undef_operand(inst.agg, env)
        )
        raw_agg = inst.agg.var if is_ssa_agg and inst.agg.var is not None else str(inst.agg)
        orig_agg, orig_prefix = (
            env.struct_origins.get(raw_agg, (raw_agg, ())) if is_ssa_agg else (raw_agg, ())
        )
        if orig_agg in env.undef_vars or orig_agg in env.cond_undef_vars:
            is_ssa_agg = False
        agg_name = orig_agg
        full_indices = (*orig_prefix, *inst.indices)
        key = (agg_name, full_indices)
        is_subagg_dst = _is_tracked_agg_type(inst.ty)
        if not is_ssa_agg:
            _purge_struct_dest(inst.dest, env)
            _clear_undef_dest(inst.dest, env)
            if is_subagg_dst:
                env.constructed_aggs.add(inst.dest)
                env.values[inst.dest] = fresh.for_type(inst.ty, tag="undef_ext")
                return
            env.values.pop(inst.dest, None)
            env.ptr_bases.pop(inst.dest, None)
            env.ptr_offsets.pop(inst.dest, None)
            env.ptr_root_addrs.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
            return
        if agg_name in env.constructed_aggs:
            _purge_struct_dest(inst.dest, env)
            _clear_undef_dest(inst.dest, env)
            if is_subagg_dst:
                env.struct_origins[inst.dest] = (agg_name, full_indices)
                env.values[inst.dest] = fresh.for_type(inst.ty, tag="subagg")
                return
            if key in env.struct_cond_undef_fields:
                cu_f = env.struct_cond_undef_fields[key]
                env.values.pop(inst.dest, None)
                env.ptr_bases.pop(inst.dest, None)
                env.ptr_offsets.pop(inst.dest, None)
                env.ptr_root_addrs.pop(inst.dest, None)
                env.cond_undef_vars[inst.dest] = cu_f
                return
            if key not in env.struct_fields:
                env.values.pop(inst.dest, None)
                env.ptr_bases.pop(inst.dest, None)
                env.ptr_offsets.pop(inst.dest, None)
                env.ptr_root_addrs.pop(inst.dest, None)
                env.undef_vars.add(inst.dest)
                return
        param_info = env.param_display_names.get(agg_name)
        if is_subagg_dst:
            if not _is_tracked_agg_type(inst.agg.ty) and param_info is None:
                _purge_struct_dest(inst.dest, env)
                _clear_undef_dest(inst.dest, env)
                env.constructed_aggs.add(inst.dest)
                env.values[inst.dest] = fresh.for_type(inst.ty, tag="undef_ext")
                return
            _purge_struct_dest(inst.dest, env)
            _clear_undef_dest(inst.dest, env)
            env.struct_origins[inst.dest] = (agg_name, full_indices)
            if param_info is not None:
                p_friendly, p_ty = param_info
                env.param_display_names[inst.dest] = (
                    _format_param_struct_field_name(p_friendly, p_ty, full_indices),
                    inst.ty,
                )
            env.values[inst.dest] = fresh.for_type(inst.ty, tag="subagg")
            return
        if key not in env.struct_fields:
            if not _is_tracked_agg_type(inst.agg.ty) and param_info is None:
                _purge_struct_dest(inst.dest, env)
                _clear_undef_dest(inst.dest, env)
                env.values.pop(inst.dest, None)
                env.ptr_bases.pop(inst.dest, None)
                env.ptr_offsets.pop(inst.dest, None)
                env.ptr_root_addrs.pop(inst.dest, None)
                env.undef_vars.add(inst.dest)
                return
            field_tag = f"{agg_name.lstrip('%')}_f{'_'.join(str(x) for x in full_indices)}"
            sym = fresh.for_type(inst.ty, tag=field_tag)
            env.struct_fields[key] = sym
            if param_info is not None:
                p_friendly, p_ty = param_info
                env.named_inputs[
                    _format_param_struct_field_name(p_friendly, p_ty, full_indices)
                ] = sym
        f_val = env.struct_fields[key]
        if inst.ty.kind == "ptr":
            if key not in env.struct_ptr_bases:
                env.struct_ptr_bases[key] = fresh.bv(64, tag=f"sbase_{agg_name.lstrip('%')}")
            if key not in env.struct_ptr_offsets:
                env.struct_ptr_offsets[key] = fresh.bv(64, tag=f"soff_{agg_name.lstrip('%')}")
        s_base_val = env.struct_ptr_bases.get(key)
        s_off_val = env.struct_ptr_offsets.get(key)
        _purge_struct_dest(inst.dest, env)
        _clear_undef_dest(inst.dest, env)
        env.values[inst.dest] = f_val
        if inst.ty.kind == "ptr":
            assert s_base_val is not None and s_off_val is not None
            env.ptr_bases[inst.dest] = s_base_val
            env.ptr_offsets[inst.dest] = s_off_val
            env.ptr_root_addrs[inst.dest] = _as_bv(f_val, 64)
        return

    if isinstance(inst, InsertValueInst):
        src_agg = inst.agg.var or str(inst.agg)
        orig_src, orig_src_prefix = env.struct_origins.get(src_agg, (src_agg, ()))
        plen = len(orig_src_prefix)
        ilen = len(inst.indices)
        new_fields: dict[tuple[int, ...], Z3Val] = {}
        new_cu_fields: dict[tuple[int, ...], _CondUndefExpr] = {}
        new_bases: dict[tuple[int, ...], z3.BitVecRef] = {}
        new_offs: dict[tuple[int, ...], z3.BitVecRef] = {}

        agg_leaves, agg_complete = (
            _expand_agg_leaf_types(inst.agg.ty)
            if _is_tracked_agg_type(inst.agg.ty)
            else ([], False)
        )
        if agg_complete and _is_tracked_agg_type(inst.agg.ty):
            for leaf_path, leaf_ty in agg_leaves:
                common_l = min(len(leaf_path), ilen)
                if leaf_path[:common_l] == inst.indices[:common_l]:
                    continue
                if (
                    inst.agg.var is not None
                    and inst.agg.var.startswith("%")
                    and not _is_tainted_undef_operand(inst.agg, env)
                    and (orig_src, (*orig_src_prefix, *leaf_path)) in env.struct_cond_undef_fields
                ):
                    new_cu_fields[leaf_path] = env.struct_cond_undef_fields[
                        (orig_src, (*orig_src_prefix, *leaf_path))
                    ]
                    continue
                res = _resolve_struct_leaf(inst.agg, leaf_path, leaf_ty, env, fresh)
                if res is not None:
                    new_fields[leaf_path] = res[0]
                    if res[1] is not None:
                        new_bases[leaf_path] = res[1]
                    if res[2] is not None:
                        new_offs[leaf_path] = res[2]
        elif (
            inst.agg.var is not None
            and inst.agg.var.startswith("%")
            and not _is_tainted_undef_operand(inst.agg, env)
        ):
            for (agg_name, indices), sym in list(env.struct_fields.items()):
                if (
                    agg_name == orig_src
                    and len(indices) > plen
                    and indices[:plen] == orig_src_prefix
                ):
                    rel_idx = indices[plen:]
                    common = min(len(rel_idx), ilen)
                    if rel_idx[:common] == inst.indices[:common]:
                        continue
                    new_fields[rel_idx] = sym
            for (agg_name, indices), cu_sym in list(env.struct_cond_undef_fields.items()):
                if (
                    agg_name == orig_src
                    and len(indices) > plen
                    and indices[:plen] == orig_src_prefix
                ):
                    rel_idx = indices[plen:]
                    common = min(len(rel_idx), ilen)
                    if rel_idx[:common] == inst.indices[:common]:
                        continue
                    new_cu_fields[rel_idx] = cu_sym
            for (agg_name, indices), bsym in list(env.struct_ptr_bases.items()):
                if (
                    agg_name == orig_src
                    and len(indices) > plen
                    and indices[:plen] == orig_src_prefix
                ):
                    rel_idx = indices[plen:]
                    common = min(len(rel_idx), ilen)
                    if rel_idx[:common] == inst.indices[:common]:
                        continue
                    new_bases[rel_idx] = bsym
            for (agg_name, indices), osym in list(env.struct_ptr_offsets.items()):
                if (
                    agg_name == orig_src
                    and len(indices) > plen
                    and indices[:plen] == orig_src_prefix
                ):
                    rel_idx = indices[plen:]
                    common = min(len(rel_idx), ilen)
                    if rel_idx[:common] == inst.indices[:common]:
                        continue
                    new_offs[rel_idx] = osym

        if not _is_may_undef_operand(inst.val, env):
            if _is_tracked_agg_type(inst.val.ty):
                if not _has_cond_undef_operand(inst.val, env):
                    val_leaves, val_complete = _expand_agg_leaf_types(inst.val.ty)
                    val_raw = inst.val.var or str(inst.val)
                    orig_val, orig_val_pref = env.struct_origins.get(val_raw, (val_raw, ()))
                    if val_complete:
                        for sub_path, leaf_ty in val_leaves:
                            dst_idx = (*inst.indices, *sub_path)
                            if (
                                inst.val.var is not None
                                and inst.val.var.startswith("%")
                                and (orig_val, (*orig_val_pref, *sub_path))
                                in env.struct_cond_undef_fields
                            ):
                                new_cu_fields[dst_idx] = env.struct_cond_undef_fields[
                                    (orig_val, (*orig_val_pref, *sub_path))
                                ]
                                continue
                            res = _resolve_struct_leaf(inst.val, sub_path, leaf_ty, env, fresh)
                            if res is not None:
                                new_fields[dst_idx] = res[0]
                                if res[1] is not None:
                                    new_bases[dst_idx] = res[1]
                                if res[2] is not None:
                                    new_offs[dst_idx] = res[2]
                    elif inst.val.var is not None and inst.val.var.startswith("%"):
                        vplen = len(orig_val_pref)
                        for (agg_name, indices), sym in list(env.struct_fields.items()):
                            if (
                                agg_name == orig_val
                                and len(indices) > vplen
                                and indices[:vplen] == orig_val_pref
                            ):
                                dst_idx = (*inst.indices, *indices[vplen:])
                                new_fields[dst_idx] = sym
                                if (agg_name, indices) in env.struct_ptr_bases:
                                    new_bases[dst_idx] = env.struct_ptr_bases[(agg_name, indices)]
                                if (agg_name, indices) in env.struct_ptr_offsets:
                                    new_offs[dst_idx] = env.struct_ptr_offsets[(agg_name, indices)]
            elif inst.val.var is not None and inst.val.var in env.cond_undef_vars:
                new_cu_fields[inst.indices] = env.cond_undef_vars[inst.val.var]
            else:
                new_fields[inst.indices] = _eval_operand(inst.val, env, fresh)
                if inst.val.ty.kind == "ptr":
                    new_bases[inst.indices] = _get_ptr_base(inst.val, env, fresh)
                    new_offs[inst.indices] = _get_ptr_offset(inst.val, env, fresh)

        _purge_struct_dest(inst.dest, env)
        _clear_undef_dest(inst.dest, env)
        for rel_idx, sym in new_fields.items():
            env.struct_fields[(inst.dest, rel_idx)] = sym
        for rel_idx, cu_sym in new_cu_fields.items():
            env.struct_cond_undef_fields[(inst.dest, rel_idx)] = cu_sym
        for rel_idx, bsym in new_bases.items():
            env.struct_ptr_bases[(inst.dest, rel_idx)] = bsym
        for rel_idx, osym in new_offs.items():
            env.struct_ptr_offsets[(inst.dest, rel_idx)] = osym
        env.constructed_aggs.add(inst.dest)
        env.values[inst.dest] = fresh.for_type(inst.agg_ty, tag="agg")
        return

    if isinstance(inst, GepInst):
        if _is_tainted_undef_operand(inst.base, env) or _is_may_undef_operand(inst.index, env):
            env.values.pop(inst.dest, None)
            env.ptr_bases.pop(inst.dest, None)
            env.ptr_offsets.pop(inst.dest, None)
            env.ptr_root_addrs.pop(inst.dest, None)
            env.cond_undef_vars.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
            return
        base_addr = _get_ptr_addr(inst.base, env, fresh)
        base_base = _get_ptr_base(inst.base, env, fresh)
        base_off = _get_ptr_offset(inst.base, env, fresh)
        base_key = inst.base.var or str(inst.base)
        root_addr = env.ptr_root_addrs.get(base_key, base_addr)
        if inst.index.var is not None and inst.index.var in env.cond_undef_vars:
            cu_idx = env.cond_undef_vars[inst.index.var]
            eb_bv = z3.BitVecVal(inst.elem_bytes, 64)
            addr_cu = _lift_unary_cond_undef(
                cu_idx,
                inst.base.ty,
                lambda iv: base_addr + _as_signed_bv(iv, 64) * eb_bv,
            )
            _store_cond_or_undef_scalar(inst.dest, addr_cu, env)
            if inst.dest in env.cond_undef_vars:
                idx_bv_cu = _as_signed_bv(_eval_cond_undef(cu_idx, fresh), 64)
                env.ptr_bases[inst.dest] = base_base
                env.ptr_offsets[inst.dest] = base_off + idx_bv_cu * eb_bv
                env.ptr_root_addrs[inst.dest] = root_addr
            else:
                env.ptr_bases.pop(inst.dest, None)
                env.ptr_offsets.pop(inst.dest, None)
                env.ptr_root_addrs.pop(inst.dest, None)
            return
        idx_bv = _as_signed_bv(_eval_operand(inst.index, env, fresh), 64)
        byte_delta = idx_bv * z3.BitVecVal(inst.elem_bytes, 64)
        _clear_undef_dest(inst.dest, env)
        env.values[inst.dest] = base_addr + byte_delta
        env.ptr_bases[inst.dest] = base_base
        env.ptr_offsets[inst.dest] = base_off + byte_delta
        env.ptr_root_addrs[inst.dest] = root_addr
        if inst.base.var is not None:
            base_norm = normalize_local_ssa_name(inst.base.var)
            dst_norm = normalize_local_ssa_name(inst.dest)
            if base_norm in env.slot_alloca_roots:
                env.slot_alloca_roots[dst_norm] = env.slot_alloca_roots[base_norm]
                if base_norm in env.slot_const_byte_offsets and inst.index.const_int is not None:
                    byte_delta_const = inst.index.const_int * inst.elem_bytes
                    env.slot_const_byte_offsets[dst_norm] = (
                        env.slot_const_byte_offsets[base_norm] + byte_delta_const
                    )
                    if byte_delta_const >= 0 and byte_delta_const % 8 == 0:
                        env.gep_array_slots[dst_norm] = (base_norm, byte_delta_const // 8)
                else:
                    env.slot_const_byte_offsets.pop(dst_norm, None)
        return

    if isinstance(inst, IntrinsicInst):
        if any(_is_may_undef_operand(a, env) for a in inst.args):
            env.values.pop(inst.dest, None)
            env.cond_undef_vars.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
            return
        bits = inst.ty.bits if inst.ty.kind == "int" and inst.ty.bits > 0 else 64
        has_cu = any(_has_cond_undef_operand(a, env) for a in inst.args)

        def _arg_node(arg_op: Operand) -> Z3Val | _CondUndefExpr:
            if arg_op.var is not None and arg_op.var in env.cond_undef_vars:
                return env.cond_undef_vars[arg_op.var]
            return _eval_operand(arg_op, env, fresh)

        if inst.name in ("smax", "smin", "umax", "umin") and len(inst.args) >= 2:

            def _eval_intr2(lv: Z3Val, rv: Z3Val) -> Z3Val:
                a = _as_bv(lv, bits)
                b = _as_bv(rv, bits)
                if inst.name == "smax":
                    return cast(z3.BitVecRef, z3.If(a >= b, a, b))
                if inst.name == "smin":
                    return cast(z3.BitVecRef, z3.If(a <= b, a, b))
                if inst.name == "umax":
                    return cast(z3.BitVecRef, z3.If(z3.UGT(a, b), a, b))
                return cast(z3.BitVecRef, z3.If(z3.ULT(a, b), a, b))

            if has_cu:
                _store_cond_or_undef_scalar(
                    inst.dest,
                    _lift_binary_cond_undef(
                        _arg_node(inst.args[0]), _arg_node(inst.args[1]), inst.ty, _eval_intr2
                    ),
                    env,
                )
            else:
                _clear_undef_dest(inst.dest, env)
                env.values[inst.dest] = _eval_intr2(
                    _eval_operand(inst.args[0], env, fresh),
                    _eval_operand(inst.args[1], env, fresh),
                )
        elif inst.name == "abs" and len(inst.args) >= 1:

            def _eval_abs(av: Z3Val) -> Z3Val:
                a = _as_bv(av, bits)
                return cast(z3.BitVecRef, z3.If(a >= z3.BitVecVal(0, bits), a, -a))

            if has_cu:
                _store_cond_or_undef_scalar(
                    inst.dest,
                    _lift_unary_cond_undef(_arg_node(inst.args[0]), inst.ty, _eval_abs),
                    env,
                )
            else:
                _clear_undef_dest(inst.dest, env)
                env.values[inst.dest] = _eval_abs(_eval_operand(inst.args[0], env, fresh))
        elif has_cu:
            env.values.pop(inst.dest, None)
            env.cond_undef_vars.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
        else:
            _clear_undef_dest(inst.dest, env)
            env.values[inst.dest] = fresh.for_type(inst.ty, tag="intr")
        return

    if isinstance(inst, (FPBinOpInst, FPUnaryInst)):
        _clear_undef_dest(inst.dest, env)
        env.values[inst.dest] = fresh.for_type(inst.ty, tag="fp")
        return

    if isinstance(inst, FCmpInst):
        _clear_undef_dest(inst.dest, env)
        env.values[inst.dest] = fresh.for_type(I1_TYPE, tag="fcmp")
        return

    if isinstance(inst, DivergentMarkInst):
        v = _eval_operand(inst.val, env, fresh)
        if z3.is_bv(v):
            bv = cast(z3.BitVecRef, v)
            if all(existing.get_id() != bv.get_id() for existing in env.divergent_tid_vals):
                env.divergent_tid_vals.append(bv)
        return

    if isinstance(inst, UnknownInst):
        if inst.dest is None:
            parsed_store = _parse_local_slot_store(inst.raw)
            if parsed_store is not None:
                dst_slot, stored_op = parsed_store
                store_bytes = _type_store_byte_size(stored_op.ty)
                _invalidate_local_slots_for_store(dst_slot, store_bytes, env)
                env.local_slot_stores[dst_slot] = stored_op
                env.local_slot_store_bytes[dst_slot] = store_bytes
            else:
                s_raw = inst.raw.strip()
                if s_raw.startswith(("store ", "atomicrmw ", "cmpxchg ")):
                    m_dst = _STORE_DEST_PTR_RE.search(s_raw)
                    if m_dst is not None:
                        _invalidate_local_slots_for_store(m_dst.group(1), None, env)
                    else:
                        env.local_slot_stores.clear()
                        env.local_slot_store_bytes.clear()
            return
        rhs = inst.raw.split("=", 1)[1].strip() if "=" in inst.raw else ""
        norm_dest = normalize_local_ssa_name(inst.dest)
        if rhs.startswith(("atomicrmw ", "cmpxchg ")):
            m_dst = _ATOMIC_DEST_PTR_RE.search(rhs)
            if m_dst is not None:
                _invalidate_local_slots_for_store(m_dst.group(1), None, env)
            else:
                env.local_slot_stores.clear()
                env.local_slot_store_bytes.clear()
        elif rhs.startswith("alloca "):
            env.slot_alloca_roots[norm_dest] = norm_dest
            env.slot_const_byte_offsets[norm_dest] = 0
        else:
            m_gep_slot = _GEP_PTR_ARRAY_SLOT_RE.search(inst.raw)
            if m_gep_slot is not None:
                arr_norm = normalize_local_ssa_name(m_gep_slot.group(1))
                slot_idx = int(m_gep_slot.group(2))
                env.gep_array_slots[norm_dest] = (arr_norm, slot_idx)
                if arr_norm in env.slot_alloca_roots:
                    env.slot_alloca_roots[norm_dest] = env.slot_alloca_roots[arr_norm]
                    if arr_norm in env.slot_const_byte_offsets:
                        env.slot_const_byte_offsets[norm_dest] = (
                            env.slot_const_byte_offsets[arr_norm] + slot_idx * 8
                        )
            elif rhs.startswith("getelementptr"):
                m_gep_zero = _GEP_ALL_ZERO_INDICES_RE.search(rhs)
                if m_gep_zero is not None:
                    base_norm = normalize_local_ssa_name(m_gep_zero.group(1))
                    if base_norm in env.slot_alloca_roots:
                        env.slot_alloca_roots[norm_dest] = env.slot_alloca_roots[base_norm]
                        if base_norm in env.slot_const_byte_offsets:
                            env.slot_const_byte_offsets[norm_dest] = env.slot_const_byte_offsets[
                                base_norm
                            ]
                else:
                    m_gep_base = _GEP_UNKNOWN_BASE_PTR_RE.search(rhs)
                    if m_gep_base is not None:
                        base_norm = normalize_local_ssa_name(m_gep_base.group(1))
                        if base_norm in env.slot_alloca_roots:
                            env.slot_alloca_roots[norm_dest] = env.slot_alloca_roots[base_norm]
        parsed_load = _parse_local_slot_load(inst.raw)
        if parsed_load is not None:
            load_ty, src_slot = parsed_load
            stored_op = env.local_slot_stores.get(src_slot)
            if (
                stored_op is not None
                and load_ty.kind == "ptr"
                and (
                    stored_op.ty.kind == "ptr"
                    or (stored_op.ty.kind == "int" and stored_op.ty.bits == 64)
                )
            ):
                _clear_undef_dest(inst.dest, env)
                _purge_struct_dest(inst.dest, env)
                if stored_op.ty.kind == "ptr":
                    src_addr = _get_ptr_addr(stored_op, env, fresh)
                    src_base = _get_ptr_base(stored_op, env, fresh)
                    src_off = _get_ptr_offset(stored_op, env, fresh)
                    src_key = stored_op.var or str(stored_op)
                    env.values[inst.dest] = src_addr
                    env.ptr_bases[inst.dest] = src_base
                    env.ptr_offsets[inst.dest] = src_off
                    env.ptr_root_addrs[inst.dest] = env.ptr_root_addrs.get(src_key, src_addr)
                else:
                    src_addr = _as_bv(_eval_operand(stored_op, env, fresh), 64)
                    env.values[inst.dest] = src_addr
                    env.ptr_bases[inst.dest] = fresh.bv(64, tag="pbase_cast")
                    env.ptr_offsets[inst.dest] = z3.BitVecVal(0, 64)
                    env.ptr_root_addrs[inst.dest] = src_addr
                return
        _clear_undef_dest(inst.dest, env)
        if _is_tracked_agg_type(inst.ty):
            _purge_struct_dest(inst.dest, env)
            env.constructed_aggs.add(inst.dest)
        env.values[inst.dest] = fresh.for_type(inst.ty, tag="unk")


def _eval_bv_binop(op: str, a: z3.BitVecRef, b: z3.BitVecRef, fresh: _FreshGen) -> z3.BitVecRef:
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "sdiv":
        return a / b
    if op == "udiv":
        return z3.UDiv(a, b)
    if op == "srem":
        return z3.SRem(a, b)
    if op == "urem":
        return z3.URem(a, b)
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op == "xor":
        return a ^ b
    if op == "shl":
        return a << b
    if op == "lshr":
        return z3.LShR(a, b)
    if op == "ashr":
        return a >> b
    return fresh.bv(a.size(), tag=f"op_{op}")


def _eval_icmp(pred: str, a: z3.BitVecRef, b: z3.BitVecRef) -> z3.BoolRef:
    if pred == "eq":
        return cast(z3.BoolRef, a == b)
    if pred == "ne":
        return cast(z3.BoolRef, a != b)
    if pred == "slt":
        return cast(z3.BoolRef, a < b)
    if pred == "sle":
        return cast(z3.BoolRef, a <= b)
    if pred == "sgt":
        return cast(z3.BoolRef, a > b)
    if pred == "sge":
        return cast(z3.BoolRef, a >= b)
    if pred == "ult":
        return z3.ULT(a, b)
    if pred == "ule":
        return z3.ULE(a, b)
    if pred == "ugt":
        return z3.UGT(a, b)
    if pred == "uge":
        return z3.UGE(a, b)
    raise ValueError(f"Unsupported icmp predicate: {pred}")


# ---------------------------------------------------------------------------
# Phase 2 IR Fact Extraction & Cone-of-Influence / Minimization Helpers
# ---------------------------------------------------------------------------

_LOAD_PREFIX_RE = re.compile(
    r'^(?:(?:%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+)\s*=\s*)?load\s+(?:volatile\s+)?(.*)$'
)
_STORE_PREFIX_RE = re.compile(r"^store\s+(?:volatile\s+)?(.*)$")
_ALIGN_TAIL_RE = re.compile(r"^align\s+(\d+)$")
_RAW_CALL_RE = re.compile(r"(?:^|\s)(?:call|invoke|callbr)\b")
_RAW_SSA_LHS_RE = re.compile(r'^\s*(?:%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+)\s*=\s*')


def _strip_raw_ssa_lhs(raw: str) -> str:
    return _RAW_SSA_LHS_RE.sub("", raw, count=1)


_WS_SAFE_IMPURE_RAW_RE = re.compile(
    r"^(?:store|atomicrmw|cmpxchg|fence|va_arg|landingpad|catchpad|cleanuppad)\b"
    r"|^load\s+(?:volatile|atomic)\b"
    r"|^(?:(?:musttail|tail|notail)\s+)?(?:call|invoke|callbr)\b"
    r"|^__mover_ambiguous_val_id__\b"
)
_WS_SAFE_ANY_CALL_RE = re.compile(r"(?:^|\s)(?:call|invoke|callbr)\b")


def _is_pure_value_fn_ws_safe(fn: VIRFunction) -> bool:
    """Whitespace-safe wrapper around `is_pure_value_function` rejecting tab-separated
    impure instructions (`store\\t`, `call\\t`, `load\\tvolatile`, etc.) inside `UnknownInst`.
    """
    if not is_pure_value_function(fn):
        return False
    for blk in fn.blocks:
        for inst in blk.instructions:
            if isinstance(inst, UnknownInst):
                rhs = _strip_raw_ssa_lhs(inst.raw).lstrip()
                if _WS_SAFE_IMPURE_RAW_RE.match(rhs) is not None:
                    return False
                if _WS_SAFE_ANY_CALL_RE.search(rhs) is not None:
                    return False
    return True


_POINTER_FREE_SCALAR_TYPES = frozenset(
    {
        "void",
        "half",
        "bfloat",
        "float",
        "double",
        "fp128",
        "x86_fp80",
        "ppc_fp128",
        "x86_mmx",
        "x86_amx",
        "label",
        "metadata",
        "token",
    }
)


def _raw_llvm_type_may_contain_ptr(ty_str: str) -> bool:
    """Return False ONLY when `ty_str` is provably pointer-free; True otherwise."""
    s = ty_str.strip()
    if not s:
        return True
    if s in _POINTER_FREE_SCALAR_TYPES:
        return False
    if re.fullmatch(r"i\d+", s) is not None:
        return False
    if s.startswith("<{") and s.endswith("}>"):
        inner = s[2:-2].strip()
        if not inner:
            return False
        return any(_raw_llvm_type_may_contain_ptr(f) for f in _split_top_level(inner))
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return False
        return any(_raw_llvm_type_may_contain_ptr(f) for f in _split_top_level(inner))
    if s.startswith("[") and s.endswith("]"):
        m_arr = re.fullmatch(r"\[\s*\d+\s*x\s*(.+)\s*\]", s)
        if m_arr is None:
            return True
        return _raw_llvm_type_may_contain_ptr(m_arr.group(1))
    if s.startswith("<") and s.endswith(">"):
        m_vec = re.fullmatch(r"<\s*(?:vscale\s*x\s*)?\d+\s*x\s*(.+)\s*>", s)
        if m_vec is None:
            return True
        return _raw_llvm_type_may_contain_ptr(m_vec.group(1))
    return True


def _vir_type_may_contain_ptr(ty: VIRType) -> bool:
    """Return False ONLY when `ty` is provably pointer-free; True otherwise."""
    if ty.kind in ("void", "int"):
        return False
    if ty.kind == "ptr":
        return True
    if ty.kind == "struct":
        return any(_vir_type_may_contain_ptr(f) for f in ty.fields)
    return _raw_llvm_type_may_contain_ptr(ty.raw)


def _to_signed_bits(val: int, bits: int) -> int:
    masked = val & ((1 << bits) - 1)
    sign_bit = 1 << (bits - 1)
    return masked - (1 << bits) if (masked & sign_bit) else masked


def _llvm_access_byte_size(ty_str: str) -> int | None:
    """Return exact byte width for LLVM scalar, pointer, fixed-SIMD-vector, and array types."""
    s = ty_str.strip()
    fixed = {
        "i1": 1,
        "i8": 1,
        "i16": 2,
        "half": 2,
        "bfloat": 2,
        "i32": 4,
        "float": 4,
        "i64": 8,
        "double": 8,
        "i128": 16,
        "fp128": 16,
        "ppc_fp128": 16,
        "ptr": 8,
    }
    if s in fixed:
        return fixed[s]
    if _PTR_ADDRSPACE_RE.match(s) is not None:
        return 8
    m_int = re.fullmatch(r"i(\d+)", s)
    if m_int:
        bits = int(m_int.group(1))
        return (bits + 7) // 8 if bits >= 1 else None
    m_arr = re.fullmatch(r"\[\s*(\d+)\s*x\s*([^\]]+)\s*\]", s)
    if m_arr:
        count = int(m_arr.group(1))
        inner = _llvm_access_byte_size(m_arr.group(2))
        return count * inner if (count > 0 and inner is not None) else None
    m_vec = re.fullmatch(r"<\s*(\d+)\s*x\s*([^>]+)\s*>", s)
    if m_vec:
        count = int(m_vec.group(1))
        inner = _llvm_access_byte_size(m_vec.group(2))
        return count * inner if (count > 0 and inner is not None) else None
    return None


def _consume_llvm_type_str(text: str) -> tuple[str, str]:
    s = text.lstrip()
    if not s:
        return "", ""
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
                    return s[: i + 1].strip(), s[i + 1 :].lstrip()
        return "", ""
    m_ptr = _CONSUME_PTR_RE.match(s)
    if m_ptr is not None:
        tail = m_ptr.group(2)
        prefix = s[: len(s) - len(tail)].strip()
        return prefix, tail.lstrip()
    m_qt = re.match(r'^(%"(?:\\.|[^"\\])*")\s*(.*)$', s)
    if m_qt is not None:
        return m_qt.group(1), m_qt.group(2).lstrip()
    m_tok = re.match(r"^([^\s,()\[\]{}]+)\s*(.*)$", s)
    if m_tok is not None:
        return m_tok.group(1), m_tok.group(2).lstrip()
    parts = s.split(None, 1)
    return parts[0], (parts[1].lstrip() if len(parts) > 1 else "")


def _parse_load_store_raw(raw: str) -> tuple[str, int | None, int | None] | None:
    """Parse non-atomic LLVM `load`/`store` into `(ptr_ssa_var, access_bytes, cur_align)`."""
    s = raw.strip()
    if (
        re.search(r"\bload\s+atomic\b", s) is not None
        or re.match(r"^store\s+atomic\b", s) is not None
    ):
        return None

    ty_str = ""
    parts: list[str]
    m_ld = _LOAD_PREFIX_RE.match(s)
    if m_ld is not None:
        parts = _split_top_level(m_ld.group(1))
        if len(parts) < 2:
            return None
        ty_str = parts[0].strip()
    else:
        m_st = _STORE_PREFIX_RE.match(s)
        if m_st is None:
            return None
        parts = _split_top_level(m_st.group(1))
        if len(parts) < 2:
            return None
        val_blob = _strip_param_attrs(parts[0])
        ty_str, _ = _consume_llvm_type_str(val_blob)

    ptr_ty, ptr_rest = _consume_llvm_type(_strip_param_attrs(parts[1]))
    if ptr_ty.kind != "ptr" or not ptr_rest:
        return None
    ptr_op = parse_operand(ptr_rest, ptr_ty)
    if ptr_op.var is None or not ptr_op.var.startswith("%"):
        return None

    cur_align: int | None = None
    for extra in parts[2:]:
        m_al = _ALIGN_TAIL_RE.match(extra.strip())
        if m_al is not None:
            cur_align = int(m_al.group(1))
            break

    access_bytes = _llvm_access_byte_size(ty_str) if ty_str else None
    return ptr_op.var, access_bytes, cur_align


_SMEM_LOAD_RE = re.compile(r"^(?:%[^\s=]+\s*=\s*)?load\s+(?:atomic\s+)?(?:volatile\s+)?(.+)$")
_SMEM_STORE_RE = re.compile(r"^store\s+(?:atomic\s+)?(?:volatile\s+)?(.+)$")
_SMEM_ATOMICRMW_RE = re.compile(r"^(?:%[^\s=]+\s*=\s*)?atomicrmw\s+(?:volatile\s+)?[a-z_]+\s+(.+)$")
_SMEM_CMPXCHG_RE = re.compile(r"^(?:%[^\s=]+\s*=\s*)?cmpxchg\s+(?:weak\s+)?(?:volatile\s+)?(.+)$")


def _parse_smem_rw_raw(raw: str) -> tuple[Literal["R", "W"], Operand, int, bool] | None:
    """Parse LLVM ``load``/``store``/``atomicrmw``/``cmpxchg`` for shared-memory race analysis.

    Returns ``(rw_kind, ptr_op, access_bytes, explicit_as3)`` or ``None``.
    """
    s = raw.strip()
    rw: Literal["R", "W"]
    ty_str = ""
    ptr_part = ""

    m_ld = _SMEM_LOAD_RE.match(s)
    if m_ld is not None:
        parts = _split_top_level(m_ld.group(1))
        if len(parts) < 2:
            return None
        rw = "R"
        ty_str = parts[0].strip()
        ptr_part = parts[1]
    else:
        m_st = _SMEM_STORE_RE.match(s)
        if m_st is not None:
            parts = _split_top_level(m_st.group(1))
            if len(parts) < 2:
                return None
            rw = "W"
            val_blob = _strip_param_attrs(parts[0])
            ty_str, _ = _consume_llvm_type_str(val_blob)
            ptr_part = parts[1]
        else:
            m_rmw = _SMEM_ATOMICRMW_RE.match(s)
            if m_rmw is not None:
                parts = _split_top_level(m_rmw.group(1))
                if len(parts) < 2:
                    return None
                rw = "W"
                ptr_part = parts[0]
                ty_str, _ = _consume_llvm_type_str(_strip_param_attrs(parts[1]))
            else:
                m_cx = _SMEM_CMPXCHG_RE.match(s)
                if m_cx is None:
                    return None
                parts = _split_top_level(m_cx.group(1))
                if len(parts) < 2:
                    return None
                rw = "W"
                ptr_part = parts[0]
                ty_str, _ = _consume_llvm_type_str(_strip_param_attrs(parts[1]))

    ptr_ty, ptr_rest = _consume_llvm_type(_strip_param_attrs(ptr_part))
    if ptr_ty.kind != "ptr" or not ptr_rest:
        return None
    ptr_op = parse_operand(ptr_rest, ptr_ty)
    if ptr_op.var is None:
        return None
    access_bytes = (_llvm_access_byte_size(ty_str) if ty_str else None) or 4
    explicit_as3 = ptr_ty.raw == "ptr addrspace(3)"
    return rw, ptr_op, access_bytes, explicit_as3


def _compute_smem_ssa_vars(fn: VIRFunction, shared_globals: set[str] | frozenset[str]) -> set[str]:
    """Compute the set of SSA/global pointer names rooted in ``ptr addrspace(3)``."""
    smem_vars: set[str] = set(shared_globals)
    for p in fn.params:
        if "addrspace(3)" in p.ty.raw:
            smem_vars.add(p.name)
            smem_vars.add(normalize_local_ssa_name(p.name))

    for blk in fn.blocks:
        for inst in blk.instructions:
            if (
                isinstance(inst, CastInst)
                and ("addrspace(3)" in inst.src_ty.raw or "addrspace(3)" in inst.dst_ty.raw)
            ) or (
                isinstance(inst, UnknownInst)
                and inst.dest is not None
                and "addrspace(3)" in inst.raw
                and (inst.ty.kind == "ptr" or "addrspace(3)" in inst.ty.raw)
            ):
                dest = inst.dest
                if dest is not None:
                    smem_vars.add(dest)
                    smem_vars.add(normalize_local_ssa_name(dest))

    def _has_var(v: str | None) -> bool:
        if v is None:
            return False
        return v in smem_vars or normalize_local_ssa_name(v) in smem_vars

    def _add_var(v: str) -> bool:
        nv = normalize_local_ssa_name(v)
        if v in smem_vars and nv in smem_vars:
            return False
        smem_vars.add(v)
        smem_vars.add(nv)
        return True

    changed = True
    while changed:
        changed = False
        for blk in fn.blocks:
            for inst in blk.instructions:
                if (
                    (
                        isinstance(inst, GepInst)
                        and ("addrspace(3)" in inst.base.ty.raw or _has_var(inst.base.var))
                        and _add_var(inst.dest)
                    )
                    or (
                        isinstance(inst, CastInst)
                        and (inst.dst_ty.kind == "ptr" or "addrspace(3)" in inst.dst_ty.raw)
                        and _has_var(inst.val.var)
                        and _add_var(inst.dest)
                    )
                    or (
                        isinstance(inst, InsertValueInst)
                        and (
                            "addrspace(3)" in inst.agg_ty.raw
                            or _has_var(inst.agg.var)
                            or _has_var(inst.val.var)
                        )
                        and _add_var(inst.dest)
                    )
                    or (
                        isinstance(inst, ExtractValueInst)
                        and (
                            "addrspace(3)" in inst.ty.raw
                            or (inst.ty.kind == "ptr" and _has_var(inst.agg.var))
                        )
                        and _add_var(inst.dest)
                    )
                    or (
                        isinstance(inst, PhiInst)
                        and (
                            inst.ty.kind == "ptr"
                            or inst.ty.kind == "other"
                            or "addrspace(3)" in inst.ty.raw
                        )
                        and any(_has_var(op.var) for op, _ in inst.incoming)
                        and _add_var(inst.dest)
                    )
                    or (
                        isinstance(inst, SelectInst)
                        and (
                            inst.ty.kind == "ptr"
                            or inst.ty.kind == "other"
                            or "addrspace(3)" in inst.ty.raw
                        )
                        and (_has_var(inst.true_val.var) or _has_var(inst.false_val.var))
                        and _add_var(inst.dest)
                    )
                ):
                    changed = True
    return smem_vars


@dataclass(frozen=True)
class _SmemAccess:
    """Symbolic record of a shared-memory (``addrspace(3)``) read or write access."""

    inst: UnknownInst
    rw: Literal["R", "W"]
    base: z3.BitVecRef
    offset: z3.BitVecRef
    access_bytes: int
    pc: tuple[z3.BoolRef, ...]
    tid_sym: z3.BitVecRef | None
    tid_y_sym: z3.BitVecRef | None
    tid_z_sym: z3.BitVecRef | None
    loc: SourceLoc | None


def _mma_expected_coords(
    shape: str,
    operand: str,
    lane_bv: z3.BitVecRef,
    reg_bv: z3.BitVecRef,
) -> tuple[int, z3.BitVecRef, z3.BitVecRef] | None:
    """Return ``(max_reg, expected_row, expected_col)`` for NVIDIA PTX ISA MMA fragments."""
    group_id = z3.LShR(lane_bv, z3.BitVecVal(2, 64))
    tid_in_group = lane_bv & z3.BitVecVal(3, 64)
    one = z3.BitVecVal(1, 64)
    two = z3.BitVecVal(2, 64)
    eight = z3.BitVecVal(8, 64)

    if shape in ("m16n8k16_bf16", "m16n8k16_f16"):
        if operand == "A":
            exp_row = group_id + (z3.LShR(reg_bv, one) & one) * eight
            exp_col = z3.LShR(reg_bv, two) * eight + tid_in_group * two + (reg_bv & one)
            return 8, cast(z3.BitVecRef, exp_row), cast(z3.BitVecRef, exp_col)
        if operand == "B":
            exp_row = z3.LShR(reg_bv, one) * eight + tid_in_group * two + (reg_bv & one)
            exp_col = group_id
            return 4, cast(z3.BitVecRef, exp_row), cast(z3.BitVecRef, exp_col)
        if operand in ("C", "D"):
            exp_row = group_id + z3.LShR(reg_bv, one) * eight
            exp_col = tid_in_group * two + (reg_bv & one)
            return 4, cast(z3.BitVecRef, exp_row), cast(z3.BitVecRef, exp_col)
        return None
    if shape == "m16n8k8_f16":
        if operand in ("A", "C", "D"):
            exp_row = group_id + z3.LShR(reg_bv, one) * eight
            exp_col = tid_in_group * two + (reg_bv & one)
            return 4, cast(z3.BitVecRef, exp_row), cast(z3.BitVecRef, exp_col)
        if operand == "B":
            exp_row = tid_in_group * two + (reg_bv & one)
            exp_col = group_id
            return 2, cast(z3.BitVecRef, exp_row), cast(z3.BitVecRef, exp_col)
        return None
    return None


def _parse_load_store_ptr(raw: str) -> tuple[str, int] | None:
    """Extract `(ptr_ssa_name, current_align)` from an LLVM `load`/`store` line."""
    parsed = _parse_load_store_raw(raw)
    if parsed is None or parsed[2] is None:
        return None
    return parsed[0], parsed[2]


def _parse_load_store_access(raw: str) -> tuple[str, int, int | None] | None:
    """Extract `(ptr_ssa_name, exact_access_bytes, current_align)` from a `load`/`store`."""
    parsed = _parse_load_store_raw(raw)
    if parsed is None or parsed[1] is None or parsed[1] <= 0:
        return None
    return parsed[0], parsed[1], parsed[2]


def _iter_struct_ptr_paths(ty: VIRType, prefix: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    if ty.kind == "ptr":
        return [prefix]
    if ty.kind == "struct":
        out: list[tuple[int, ...]] = []
        for idx, fty in enumerate(ty.fields):
            out.extend(_iter_struct_ptr_paths(fty, (*prefix, idx)))
        return out
    if ty.kind == "other" and _vir_type_may_contain_ptr(ty):
        return [(*prefix, -1)]
    return []


_ANY_LOAD_PREFIX_RE = re.compile(
    r'^(?:(?:%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+)\s*=\s*)?load\s+(?:atomic\s+)?(?:volatile\s+)?(.*)$'
)
_STRICT_PLAIN_LOAD_PREFIX_RE = re.compile(
    r'^(?:(?:%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+)\s*=\s*)?load\s+(?!atomic\b)(?!volatile\b)(.*)$'
)
_ANY_STORE_PREFIX_RE = re.compile(r"^store\s+(?:atomic\s+)?(?:volatile\s+)?(.*)$")
_STRICT_PLAIN_STORE_PREFIX_RE = re.compile(r"^store\s+(?!atomic\b)(?!volatile\b)(.*)$")
_ALLOCA_ASSIGN_RE = re.compile(
    r'^(?:(?:%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+)\s*=\s*)?alloca\b\s*(?:inalloca\s+)?(.*)$'
)
_QUOTED_LOCAL_SSA_RE = re.compile(r'%"(?:\\.|[^"\\])*"')
_LOCAL_SSA_TOK_RE = re.compile(r'%"(?:\\.|[^"\\])*"|%[A-Za-z0-9_.$-]+')
_GLOBAL_REF_RE = re.compile(r'@(?:%"(?:\\.|[^"\\])*"|"(?:\\.|[^"\\])*"|[A-Za-z0-9_.$-]+)')
_RAW_DIRECT_CALL_RE = re.compile(
    r'\b(?:call|invoke|callbr)\b[^@%(]*(@(?:%"(?:\\.|[^"\\])*"|"(?:\\.|[^"\\])*"|[A-Za-z0-9_.$-]+))\s*\('
)
_RAW_MUTATING_OR_PTR_OP_RE = re.compile(r"^(?:atomicrmw|cmpxchg|va_arg)\b")


def _extract_local_ssa_tokens(text: str) -> list[str]:
    return [normalize_local_ssa_name(tok) for tok in _LOCAL_SSA_TOK_RE.findall(text)]


def _extract_raw_direct_call_args(raw_rhs: str) -> list[str] | None:
    """Extract top-level argument strings from `call ... @callee(arg0, arg1, ...)`."""
    m_rc = _RAW_DIRECT_CALL_RE.search(raw_rhs)
    if m_rc is None:
        return None
    open_idx = m_rc.end() - 1
    if open_idx < 0 or open_idx >= len(raw_rhs) or raw_rhs[open_idx] != "(":
        return None
    depth = 0
    in_quotes = False
    i = open_idx
    while i < len(raw_rhs):
        ch = raw_rhs[i]
        if ch == '"' and (i == 0 or raw_rhs[i - 1] != "\\"):
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return _split_top_level(raw_rhs[open_idx + 1 : i])
        i += 1
    return None


def _inst_operands(inst: Instruction) -> list[Operand]:
    if isinstance(inst, PhiInst):
        return [op for op, _ in inst.incoming]
    if isinstance(inst, (BinOpInst, ICmpInst)):
        return [inst.lhs, inst.rhs]
    if isinstance(inst, SelectInst):
        return [inst.cond, inst.true_val, inst.false_val]
    if isinstance(inst, CastInst):
        return [inst.val]
    if isinstance(inst, ExtractValueInst):
        return [inst.agg]
    if isinstance(inst, InsertValueInst):
        return [inst.agg, inst.val]
    if isinstance(inst, GepInst):
        return [inst.base, inst.index]
    if isinstance(inst, (IntrinsicInst, CallInst)):
        return list(inst.args)
    if isinstance(inst, ContractInst):
        return [inst.cond]
    if isinstance(inst, DivergentMarkInst):
        return [inst.val]
    if isinstance(inst, PtrContractInst):
        return [op for op in (inst.ptr_a, inst.ptr_b, inst.len_a, inst.len_b) if op is not None]
    return []


def _operand_has_global_ref(op: Operand) -> bool:
    if not op.var or op.var.startswith("%"):
        return False
    if re.search(r"\binttoptr\b", op.var) is not None:
        return True
    return _GLOBAL_REF_RE.search(op.var) is not None


def _analyze_local_allocas(
    fn: VIRFunction,
    reachable: set[str],
    mod_fn_map: dict[str, VIRFunction] | None = None,
) -> tuple[set[str], set[str]]:
    """Return `(local_alloca_ptrs, ptr_safe_alloca_ptrs)` via fixed-point escape & type analysis.

    - `local_alloca_ptrs`: SSA pointers derived strictly from unescaped function-local `alloca`s.
    - `ptr_safe_alloca_ptrs`: strict subset of `local_alloca_ptrs` at zero byte offset from
      unescaped single-slot `alloca ptr` roots written exclusively via plain `store ptr` or
      8-byte `@llvm.memcpy`/`@llvm.memmove` from `ptr_safe_alloca_ptrs` (forbidding `i64 -> ptr`
      stack type-punning, `@llvm.memset`, struct punning, or non-zero GEP offsets).
    """
    alloca_roots: set[str] = set()
    single_ptr_alloca_roots: set[str] = set()
    defined_ssa_vars: set[str] = set()
    for blk in fn.blocks:
        if blk.label not in reachable:
            continue
        for inst in blk.instructions:
            d_info = _inst_dest_type(inst)
            if d_info is not None:
                defined_ssa_vars.add(d_info[0])
            if isinstance(inst, UnknownInst) and inst.dest is not None:
                m_al = _ALLOCA_ASSIGN_RE.match(inst.raw.strip())
                if m_al is not None:
                    alloca_roots.add(inst.dest)
                    al_parts = _split_top_level(m_al.group(1))
                    if al_parts and _PTR_ADDRSPACE_RE.match(al_parts[0].strip()) is not None:
                        extras_ok = True
                        for extra in al_parts[1:]:
                            ex_s = extra.strip()
                            if (
                                _ALIGN_TAIL_RE.match(ex_s) is None
                                and re.fullmatch(r"addrspace\(\s*\d+\s*\)", ex_s) is None
                                and re.fullmatch(r"i\d+\s+1", ex_s) is None
                            ):
                                extras_ok = False
                                break
                        if extras_ok:
                            single_ptr_alloca_roots.add(inst.dest)
    if not alloca_roots:
        return set(), set()

    # 1) Fixed-point `(may_roots, may_external)` over all reachable instructions.
    #    - `may_roots[v]`: over-approximation of all `alloca` roots whose address/bits reach `v`
    #      (excluding `load` result values, which carry the pointee stored *inside* the slot).
    #    - `may_external`: over-approximation of any SSA value that may carry a non-`alloca`
    #      value (params, globals/constants, `load`s, calls, `inttoptr`, mixed `select`/`phi`).
    may_roots: dict[str, set[str]] = {r: {r} for r in alloca_roots}
    may_external: set[str] = {normalize_local_ssa_name(p.name) for p in fn.params}

    def _op_is_external(op: Operand) -> bool:
        if op.var is None or not op.var.startswith("%"):
            return True
        return op.var in may_external or op.var not in defined_ssa_vars

    changed_flow = True
    while changed_flow:
        changed_flow = False
        for blk in fn.blocks:
            if blk.label not in reachable:
                continue
            for inst in blk.instructions:
                d_info = _inst_dest_type(inst)
                if d_info is None:
                    continue
                dest_var = d_info[0]
                if dest_var in alloca_roots:
                    continue

                src_vars: list[str] = []
                is_ext = False
                if isinstance(inst, GepInst):
                    for op in (inst.base, inst.index):
                        if op.var is not None:
                            src_vars.append(op.var)
                    is_ext = _op_is_external(inst.base)
                elif isinstance(inst, CastInst):
                    if inst.val.var is not None:
                        src_vars.append(inst.val.var)
                    if inst.op in ("bitcast", "addrspacecast"):
                        is_ext = _op_is_external(inst.val)
                    else:
                        is_ext = True
                elif isinstance(inst, SelectInst):
                    for op in (inst.true_val, inst.false_val):
                        if op.var is not None:
                            src_vars.append(op.var)
                    is_ext = _op_is_external(inst.true_val) or _op_is_external(inst.false_val)
                elif isinstance(inst, PhiInst):
                    for op, _ in inst.incoming:
                        if op.var is not None:
                            src_vars.append(op.var)
                    is_ext = not inst.incoming or any(
                        _op_is_external(op) for op, _ in inst.incoming
                    )
                elif isinstance(inst, InsertValueInst):
                    for op in (inst.agg, inst.val):
                        if op.var is not None:
                            src_vars.append(op.var)
                    is_ext = True
                elif isinstance(inst, ExtractValueInst):
                    if inst.agg.var is not None:
                        src_vars.append(inst.agg.var)
                    is_ext = True
                elif isinstance(inst, (BinOpInst, ICmpInst)):
                    for op in (inst.lhs, inst.rhs):
                        if op.var is not None:
                            src_vars.append(op.var)
                    is_ext = True
                elif isinstance(inst, (CallInst, IntrinsicInst)):
                    is_ext = True
                elif isinstance(inst, UnknownInst):
                    s_inst = inst.raw.strip()
                    if _ANY_LOAD_PREFIX_RE.match(s_inst) is not None:
                        is_ext = True
                    else:
                        src_vars.extend(_inst_operand_vars(inst))
                        raw_rhs = _strip_raw_ssa_lhs(s_inst).strip()
                        if re.match(r"^getelementptr\b", raw_rhs) is not None:
                            gep_parts = _split_top_level(raw_rhs)
                            if len(gep_parts) >= 2:
                                b_ty, b_rest = _consume_llvm_type(_strip_param_attrs(gep_parts[1]))
                                if b_ty.kind == "ptr" and b_rest:
                                    b_op = parse_operand(b_rest, b_ty)
                                    is_ext = _op_is_external(b_op)
                                else:
                                    is_ext = True
                            else:
                                is_ext = True
                        else:
                            is_ext = True
                else:
                    is_ext = True

                if is_ext and dest_var not in may_external:
                    may_external.add(dest_var)
                    changed_flow = True

                merged: set[str] = set()
                for sv in src_vars:
                    t = may_roots.get(sv)
                    if t:
                        merged |= t
                if merged:
                    prev_t = may_roots.get(dest_var)
                    if prev_t is None or not merged.issubset(prev_t):
                        may_roots[dest_var] = (prev_t | merged) if prev_t is not None else merged
                        changed_flow = True

    # 2) Collect direct escapes, `@llvm.memcpy`/`@llvm.memmove` transfer sites, and
    #    any type/offset operations that disqualify an `alloca ptr` from `ptr_safe_roots`.
    escaped_roots: set[str] = set()
    ptr_disqualified_roots: set[str] = set()
    memtransfer_sites: list[tuple[str, str | None, int | None]] = []
    store_sites: list[tuple[set[str], str | None, bool]] = []

    _SAFE_META_INTRINSICS = ("llvm.lifetime.", "llvm.invariant.", "llvm.dbg.", "llvm.assume")

    for blk in fn.blocks:
        if blk.label not in reachable:
            continue
        term = blk.terminator
        if isinstance(term, RetTerm) and term.val is not None and term.val.var in may_roots:
            escaped_roots |= may_roots[term.val.var]
        for inst in blk.instructions:
            if isinstance(inst, GepInst):
                if inst.index.const_int != 0 and inst.base.var in may_roots:
                    ptr_disqualified_roots |= may_roots[inst.base.var]
                if inst.index.var in may_roots:
                    ptr_disqualified_roots |= may_roots[inst.index.var]
            elif isinstance(inst, (BinOpInst, InsertValueInst, ExtractValueInst)):
                for op in _inst_operands(inst):
                    if op.var is not None and op.var in may_roots:
                        ptr_disqualified_roots |= may_roots[op.var]
            elif isinstance(inst, CastInst) and inst.op not in ("bitcast", "addrspacecast"):
                if inst.val.var is not None and inst.val.var in may_roots:
                    ptr_disqualified_roots |= may_roots[inst.val.var]
            elif isinstance(inst, CallInst):
                if inst.callee.startswith("__mover_") and (
                    mod_fn_map is None or inst.callee not in mod_fn_map
                ):
                    continue
                if inst.callee.startswith(("llvm.memcpy", "llvm.memmove")):
                    if (
                        len(inst.args) >= 3
                        and inst.args[0].var is not None
                        and inst.args[0].var.startswith("%")
                    ):
                        dst_v = inst.args[0].var
                        raw_sv = inst.args[1].var
                        src_v = raw_sv if (raw_sv is not None and raw_sv.startswith("%")) else None
                        memtransfer_sites.append((dst_v, src_v, inst.args[2].const_int))
                        for extra_arg in inst.args[2:]:
                            if extra_arg.var is not None and extra_arg.var in may_roots:
                                escaped_roots |= may_roots[extra_arg.var]
                    else:
                        for arg in inst.args:
                            if arg.var is not None and arg.var in may_roots:
                                escaped_roots |= may_roots[arg.var]
                                ptr_disqualified_roots |= may_roots[arg.var]
                elif inst.callee.startswith("llvm.memset"):
                    if inst.args and inst.args[0].var is not None and inst.args[0].var in may_roots:
                        ptr_disqualified_roots |= may_roots[inst.args[0].var]
                    for extra_arg in inst.args[1:]:
                        if extra_arg.var is not None and extra_arg.var in may_roots:
                            escaped_roots |= may_roots[extra_arg.var]
                            ptr_disqualified_roots |= may_roots[extra_arg.var]
                elif not inst.callee.startswith(_SAFE_META_INTRINSICS):
                    for arg in inst.args:
                        if arg.var is not None and arg.var in may_roots:
                            escaped_roots |= may_roots[arg.var]
                            ptr_disqualified_roots |= may_roots[arg.var]
            elif isinstance(inst, UnknownInst):
                s = inst.raw.strip()
                m_st = _ANY_STORE_PREFIX_RE.match(s)
                if m_st is not None:
                    parts = _split_top_level(m_st.group(1))
                    if parts:
                        val_blob = _strip_param_attrs(parts[0])
                        val_ty_str, _ = _consume_llvm_type_str(val_blob)
                        _, val_rest = _consume_llvm_type(val_blob)
                        for v_tok in _extract_local_ssa_tokens(val_rest):
                            if v_tok in may_roots:
                                escaped_roots |= may_roots[v_tok]
                        dst_vars = (
                            _extract_local_ssa_tokens(parts[1])
                            if len(parts) >= 2
                            else _inst_operand_vars(inst)
                        )
                        touched: set[str] = set()
                        for dv in dst_vars:
                            t = may_roots.get(dv)
                            if t:
                                touched |= t
                        if touched:
                            is_plain_ptr_store = (
                                _STRICT_PLAIN_STORE_PREFIX_RE.match(s) is not None
                                and _PTR_ADDRSPACE_RE.match(val_ty_str.strip()) is not None
                            )
                            parsed_st = _parse_load_store_raw(s) if is_plain_ptr_store else None
                            dst_ptr_var = parsed_st[0] if parsed_st is not None else None
                            store_sites.append((touched, dst_ptr_var, is_plain_ptr_store))
                    else:
                        for v_tok in _inst_operand_vars(inst):
                            if v_tok in may_roots:
                                escaped_roots |= may_roots[v_tok]
                                ptr_disqualified_roots |= may_roots[v_tok]
                    continue

                raw_rhs = _strip_raw_ssa_lhs(s).strip()
                if re.match(r"^getelementptr\b", raw_rhs) is not None:
                    for v_tok in _inst_operand_vars(inst):
                        if v_tok in may_roots:
                            ptr_disqualified_roots |= may_roots[v_tok]
                if _RAW_CALL_RE.search(raw_rhs) is not None:
                    m_rc = _RAW_DIRECT_CALL_RE.search(raw_rhs)
                    callee_tok = m_rc.group(1) if m_rc is not None else ""
                    norm_callee = _normalize_raw_callee_token(callee_tok) if callee_tok else ""
                    if norm_callee.startswith("__mover_") and (
                        mod_fn_map is None or norm_callee not in mod_fn_map
                    ):
                        continue
                    if norm_callee.startswith(("llvm.memcpy", "llvm.memmove")):
                        arg_strs = _extract_raw_direct_call_args(raw_rhs)
                        if arg_strs is not None and len(arg_strs) >= 3:
                            d_ty, d_rest = _consume_llvm_type(_strip_param_attrs(arg_strs[0]))
                            s_ty, s_rest = _consume_llvm_type(_strip_param_attrs(arg_strs[1]))
                            l_ty, l_rest = _consume_llvm_type(_strip_param_attrs(arg_strs[2]))
                            d_op = parse_operand(d_rest, d_ty) if d_rest else Operand()
                            s_op = parse_operand(s_rest, s_ty) if s_rest else Operand()
                            l_op = parse_operand(l_rest, l_ty) if l_rest else Operand()
                            d_toks = _extract_local_ssa_tokens(arg_strs[0])
                            s_toks = _extract_local_ssa_tokens(arg_strs[1])
                            if (
                                d_op.var is not None
                                and d_op.var.startswith("%")
                                and d_toks == [d_op.var]
                            ):
                                src_v = (
                                    s_op.var
                                    if (
                                        s_op.var is not None
                                        and s_op.var.startswith("%")
                                        and s_toks == [s_op.var]
                                    )
                                    else None
                                )
                                memtransfer_sites.append((d_op.var, src_v, l_op.const_int))
                                for extra_s in arg_strs[2:]:
                                    for v_tok in _extract_local_ssa_tokens(extra_s):
                                        if v_tok in may_roots:
                                            escaped_roots |= may_roots[v_tok]
                            else:
                                for v_tok in _inst_operand_vars(inst):
                                    if v_tok in may_roots:
                                        escaped_roots |= may_roots[v_tok]
                                        ptr_disqualified_roots |= may_roots[v_tok]
                        else:
                            for v_tok in _inst_operand_vars(inst):
                                if v_tok in may_roots:
                                    escaped_roots |= may_roots[v_tok]
                                    ptr_disqualified_roots |= may_roots[v_tok]
                    elif norm_callee.startswith("llvm.memset"):
                        arg_strs = _extract_raw_direct_call_args(raw_rhs)
                        if arg_strs is not None and arg_strs:
                            for v_tok in _extract_local_ssa_tokens(arg_strs[0]):
                                if v_tok in may_roots:
                                    ptr_disqualified_roots |= may_roots[v_tok]
                            for extra_s in arg_strs[1:]:
                                for v_tok in _extract_local_ssa_tokens(extra_s):
                                    if v_tok in may_roots:
                                        escaped_roots |= may_roots[v_tok]
                                        ptr_disqualified_roots |= may_roots[v_tok]
                        else:
                            for v_tok in _inst_operand_vars(inst):
                                if v_tok in may_roots:
                                    escaped_roots |= may_roots[v_tok]
                                    ptr_disqualified_roots |= may_roots[v_tok]
                    elif not norm_callee.startswith(_SAFE_META_INTRINSICS):
                        for v_tok in _inst_operand_vars(inst):
                            if v_tok in may_roots:
                                escaped_roots |= may_roots[v_tok]
                                ptr_disqualified_roots |= may_roots[v_tok]
                elif _RAW_MUTATING_OR_PTR_OP_RE.match(raw_rhs) is not None:
                    for v_tok in _inst_operand_vars(inst):
                        if v_tok in may_roots:
                            escaped_roots |= may_roots[v_tok]
                            ptr_disqualified_roots |= may_roots[v_tok]

    # 3) Fixed-point propagation of `escaped_roots` and `local_alloca_ptrs` across
    #    `@llvm.memcpy` and `@llvm.memmove` (`src_v` must itself be in `local_alloca_ptrs`).
    while True:
        local_alloca_ptrs = {
            v
            for v, rs in may_roots.items()
            if rs and v not in may_external and not (rs & escaped_roots)
        }
        newly_escaped: set[str] = set()
        for dst_v, src_v, _copy_len in memtransfer_sites:
            dst_roots = may_roots.get(dst_v)
            if dst_roots and (src_v is None or src_v not in local_alloca_ptrs):
                newly_escaped |= dst_roots - escaped_roots
        if not newly_escaped:
            break
        escaped_roots |= newly_escaped

    # 4) Fixed-point computation of `ptr_safe_alloca_ptrs` (strict zero-offset subset of
    #    unescaped single-slot `alloca ptr` slots written solely via `store ptr` or 8-byte
    #    `memcpy`/`memmove` from `ptr_safe_alloca_ptrs`).
    ptr_safe_roots = (single_ptr_alloca_roots - escaped_roots) - ptr_disqualified_roots

    def _compute_zero_offset_ptrs(safe_roots: set[str]) -> set[str]:
        if not safe_roots:
            return set()
        z_ptrs: set[str] = set(safe_roots)
        changed_z = True
        while changed_z:
            changed_z = False
            for blk in fn.blocks:
                if blk.label not in reachable:
                    continue
                for inst in blk.instructions:
                    d_info = _inst_dest_type(inst)
                    if d_info is None:
                        continue
                    dv = d_info[0]
                    if dv in z_ptrs or dv in may_external:
                        continue
                    rs = may_roots.get(dv)
                    if not rs or not rs.issubset(safe_roots):
                        continue
                    ok_z = False
                    if isinstance(inst, CastInst) and inst.op in ("bitcast", "addrspacecast"):
                        ok_z = inst.val.var in z_ptrs
                    elif isinstance(inst, GepInst) and inst.index.const_int == 0:
                        ok_z = inst.base.var in z_ptrs
                    elif isinstance(inst, SelectInst):
                        ok_z = inst.true_val.var in z_ptrs and inst.false_val.var in z_ptrs
                    elif isinstance(inst, PhiInst):
                        ok_z = bool(inst.incoming) and all(
                            op.var in z_ptrs for op, _ in inst.incoming
                        )
                    if ok_z:
                        z_ptrs.add(dv)
                        changed_z = True
        return z_ptrs

    while True:
        ptr_safe_alloca_ptrs = _compute_zero_offset_ptrs(ptr_safe_roots)
        if not ptr_safe_roots:
            break
        newly_disq: set[str] = set()
        for touched, dst_ptr_var, is_plain_ptr_store in store_sites:
            cand_t = touched & ptr_safe_roots
            if not cand_t:
                continue
            if (
                not is_plain_ptr_store
                or dst_ptr_var is None
                or dst_ptr_var not in ptr_safe_alloca_ptrs
            ):
                newly_disq |= cand_t
        for dst_v, src_v, copy_len in memtransfer_sites:
            cand_t = may_roots.get(dst_v, set()) & ptr_safe_roots
            if not cand_t:
                continue
            if (
                dst_v not in ptr_safe_alloca_ptrs
                or src_v is None
                or src_v not in ptr_safe_alloca_ptrs
                or copy_len != 8
            ):
                newly_disq |= cand_t
        if not newly_disq:
            break
        ptr_safe_roots -= newly_disq

    return local_alloca_ptrs, ptr_safe_alloca_ptrs


def _compute_local_alloca_ptrs(fn: VIRFunction, reachable: set[str]) -> set[str]:
    """Return SSA pointer variables derived solely from unescaped function-local `alloca` slots."""
    local_alloca_ptrs, _ = _analyze_local_allocas(fn, reachable)
    return local_alloca_ptrs


def _normalize_raw_callee_token(raw_tok: str) -> str:
    s = raw_tok.strip()
    if s.startswith("@"):
        return _extract_callee_name(s)
    if s.startswith("%"):
        return normalize_local_ssa_name(s)[1:]
    return _extract_callee_name(f"@{s}")


def _is_safe_invariant_start_token(fn: VIRFunction, call_inst: CallInst) -> bool:
    """Return True iff `call_inst` is `@llvm.invariant.start.*` whose opaque token `dest`
    is never dereferenced, stored, cast, or passed anywhere except `@llvm.invariant.end.*` arg 0.
    """
    if not call_inst.callee.startswith("llvm.invariant.start."):
        return False
    dest = call_inst.dest
    if dest is None:
        return True
    for blk in fn.blocks:
        term = blk.terminator
        if isinstance(term, CondBrTerm) and term.cond.var == dest:
            return False
        if isinstance(term, RetTerm) and term.val is not None and term.val.var == dest:
            return False
        for u in blk.instructions:
            if u is call_inst:
                continue
            if isinstance(u, UnknownInst):
                if dest in _extract_local_ssa_tokens(u.raw):
                    return False
                continue
            ops = _inst_operands(u)
            if any(op.var == dest for op in ops) and not (
                isinstance(u, CallInst)
                and u.callee.startswith("llvm.invariant.end.")
                and len(u.args) >= 1
                and u.args[0].var == dest
                and all(a.var != dest for a in u.args[1:])
            ):
                return False
    return True


def _fn_has_untracked_ptr_source(
    fn: VIRFunction,
    mod_fn_map: dict[str, VIRFunction] | None = None,
    _seen: set[str] | None = None,
) -> bool:
    """Return True if `fn` can materialize an untracked pointer (`inttoptr`, `@global`,
    escaped/non-local/type-punned pointer load, pointer-returning intrinsic/call,
    `atomicrmw`/`cmpxchg`/`va_arg`, or unparsed terminator) or execute an impure/opaque
    call that could read or write aliased memory outside `fn`'s tracked parameters.
    """
    seen = set(_seen) if _seen is not None else set()
    if fn.name in seen:
        return True
    seen.add(fn.name)

    reachable = _compute_reachable_blocks(fn)
    if _has_unparsed_reachable_terminator(fn, reachable):
        return True
    _, ptr_safe_alloca_ptrs = _analyze_local_allocas(fn, reachable, mod_fn_map=mod_fn_map)
    for blk in fn.blocks:
        if blk.label not in reachable:
            continue
        term = blk.terminator
        if isinstance(term, CondBrTerm) and _operand_has_global_ref(term.cond):
            return True
        if isinstance(term, RetTerm) and term.val is not None and _operand_has_global_ref(term.val):
            return True
        for inst in blk.instructions:
            if isinstance(inst, CastInst) and inst.op == "inttoptr":
                return True
            if isinstance(inst, IntrinsicInst) and _vir_type_may_contain_ptr(inst.ty):
                return True
            if any(_operand_has_global_ref(op) for op in _inst_operands(inst)):
                return True
            if isinstance(inst, CallInst):
                if inst.callee.startswith("%"):
                    return True
                if _vir_type_may_contain_ptr(inst.ret_ty) and not _is_safe_invariant_start_token(
                    fn, inst
                ):
                    return True
                is_exempt_callee = inst.callee.startswith("llvm.") or (
                    inst.callee.startswith("__mover_")
                    and (mod_fn_map is None or inst.callee not in mod_fn_map)
                )
                if not is_exempt_callee:
                    callee_fn = mod_fn_map.get(inst.callee) if mod_fn_map is not None else None
                    if (
                        callee_fn is None
                        or not _is_pure_value_fn_ws_safe(callee_fn)
                        or _fn_has_untracked_ptr_source(callee_fn, mod_fn_map, seen)
                    ):
                        return True
            elif isinstance(inst, UnknownInst):
                s = inst.raw.strip()
                if s.startswith("__mover_ambiguous_val_id__"):
                    return True
                no_local_quotes = _QUOTED_LOCAL_SSA_RE.sub("%_q", s)
                if re.search(r"\binttoptr\b", no_local_quotes) is not None:
                    return True
                raw_rhs = _strip_raw_ssa_lhs(no_local_quotes).strip()
                if _RAW_MUTATING_OR_PTR_OP_RE.match(raw_rhs) is not None:
                    return True
                direct_callee_span: tuple[int, int] | None = None
                m_raw_call_kw = re.match(
                    r"^(?:(?:musttail|tail|notail)\s+)?(?:call|invoke|callbr)\s+(.+)$",
                    raw_rhs,
                )
                if m_raw_call_kw is not None:
                    after_kw = m_raw_call_kw.group(1)
                    call_body = _strip_call_prefixes(after_kw)
                    ret_ty_str, rest_after_ret = _consume_llvm_type_str(call_body)
                    if not ret_ty_str:
                        return True
                    call_may_ret_ptr = (
                        _vir_type_may_contain_ptr(inst.ty)
                        if (
                            inst.dest is not None and (inst.ty.kind != "other" or bool(inst.ty.raw))
                        )
                        else _raw_llvm_type_may_contain_ptr(ret_ty_str)
                    )
                    if call_may_ret_ptr:
                        return True
                    rest_c = rest_after_ret.lstrip()
                    if rest_c.startswith("("):
                        sig_c = _consume_leading_parens(rest_c)
                        if sig_c is None:
                            return True
                        _, rest_c = sig_c
                    m_as_c = re.match(r"^addrspace\(\s*\d+\s*\)\s*", rest_c)
                    if m_as_c is not None:
                        rest_c = rest_c[m_as_c.end() :]
                    m_dc = re.match(
                        r'^(@(?:%"(?:\\.|[^"\\])*"|"(?:\\.|[^"\\])*"|[A-Za-z0-9_.$-]+))\s*\(',
                        rest_c,
                    )
                    if m_dc is None:
                        return True
                    callee_tok = m_dc.group(1)
                    rel_idx = len(raw_rhs) - len(rest_c)
                    direct_callee_span = (rel_idx, rel_idx + len(callee_tok))
                    c_name = _normalize_raw_callee_token(callee_tok)
                    is_exempt_callee = c_name.startswith("llvm.") or (
                        c_name.startswith("__mover_")
                        and (mod_fn_map is None or c_name not in mod_fn_map)
                    )
                    if not is_exempt_callee:
                        callee_fn = mod_fn_map.get(c_name) if mod_fn_map is not None else None
                        if (
                            callee_fn is None
                            or not _is_pure_value_fn_ws_safe(callee_fn)
                            or _fn_has_untracked_ptr_source(callee_fn, mod_fn_map, seen)
                        ):
                            return True
                elif _RAW_CALL_RE.search(raw_rhs) is not None:
                    return True

                scrubbed_rhs = (
                    raw_rhs[: direct_callee_span[0]] + " " + raw_rhs[direct_callee_span[1] :]
                    if direct_callee_span is not None
                    else raw_rhs
                )
                if _GLOBAL_REF_RE.search(scrubbed_rhs) is not None:
                    return True

                m_ld = _ANY_LOAD_PREFIX_RE.match(s)
                if m_ld is not None:
                    parts = _split_top_level(m_ld.group(1))
                    loaded_ty_str = parts[0].strip() if parts else ""
                    load_may_have_ptr = (
                        _vir_type_may_contain_ptr(inst.ty)
                        if (
                            inst.dest is not None and (inst.ty.kind != "other" or bool(inst.ty.raw))
                        )
                        else _raw_llvm_type_may_contain_ptr(loaded_ty_str)
                    )
                    if load_may_have_ptr:
                        is_plain_direct_ptr = (
                            inst.dest is not None
                            and inst.ty.kind == "ptr"
                            and _STRICT_PLAIN_LOAD_PREFIX_RE.match(s) is not None
                        )
                        if not is_plain_direct_ptr:
                            return True
                        parsed = _parse_load_store_raw(s)
                        if parsed is None or parsed[0] not in ptr_safe_alloca_ptrs:
                            return True
    return False


def _compute_slice_scope_meta(
    fn: VIRFunction,
    loops: dict[str, _NaturalLoop],
    dom: dict[str, set[str]],
    preds: dict[str, list[str]],
) -> dict[int, tuple[bool, set[int]]]:
    """Return `marker_ir_line -> (is_function_entry, dominated_mem_ir_lines)`."""
    if not fn.blocks:
        return {}
    reachable = _compute_reachable_blocks(fn)
    bmap = fn.block_map()

    markers: list[tuple[str, int, PtrContractInst]] = []
    mem_sites: list[tuple[str, int, int]] = []
    for blk in fn.blocks:
        if blk.label not in reachable:
            continue
        for idx, inst in enumerate(blk.instructions):
            if (
                isinstance(inst, PtrContractInst)
                and inst.kind in ("requires_disjoint_slices", "prove_disjoint_slices")
                and inst.ir_line > 0
            ):
                markers.append((blk.label, idx, inst))
            elif (
                isinstance(inst, UnknownInst)
                and inst.ir_line > 0
                and _parse_load_store_access(inst.raw) is not None
            ):
                mem_sites.append((blk.label, idx, inst.ir_line))

    if not markers:
        return {}

    pdom = _compute_pdom_sets(fn, reachable)
    entry = fn.blocks[0].label
    entry_pdom = pdom.get(entry, set())

    # Track pointers derived from function-local `alloca` stack slots so entry stack
    # zero-initialization (emitted by Mojo before any user code) does not disqualify
    # function-entry `requires_disjoint_slices` markers.
    local_alloca_ptrs = _compute_local_alloca_ptrs(fn, reachable)

    def _is_blocking_pre_entry_inst(inst: Instruction) -> bool:
        if isinstance(inst, CallInst):
            return not inst.callee.startswith("llvm.")
        if isinstance(inst, UnknownInst):
            stripped = inst.raw.lstrip()
            if re.match(r"^store\b", stripped) is not None:
                parsed = _parse_load_store_raw(inst.raw)
                return parsed is None or parsed[0] not in local_alloca_ptrs
            raw_rhs = inst.raw.split("=", 1)[-1] if "=" in inst.raw else inst.raw
            if _RAW_CALL_RE.search(raw_rhs) and "@llvm." not in raw_rhs:
                return True
        return False

    meta: dict[int, tuple[bool, set[int]]] = {}
    for m_lbl, m_idx, marker in markers:
        enclosing_loops = [lp for lp in loops.values() if m_lbl in lp.body]
        is_entry = False
        if (
            marker.kind == "requires_disjoint_slices"
            and not enclosing_loops
            and m_lbl in entry_pdom
        ):
            m_blk = bmap[m_lbl]
            prefix_clean = all(
                not _is_blocking_pre_entry_inst(pre) for pre in m_blk.instructions[:m_idx]
            )
            if prefix_clean:
                anc_clean = True
                seen_anc: set[str] = {m_lbl}
                stack = [p for p in preds.get(m_lbl, []) if p in reachable]
                while stack:
                    anc = stack.pop()
                    if anc in seen_anc:
                        continue
                    seen_anc.add(anc)
                    if any(anc in lp.body for lp in loops.values()):
                        anc_clean = False
                        break
                    ablk = bmap.get(anc)
                    if ablk is None:
                        continue
                    if any(_is_blocking_pre_entry_inst(ainst) for ainst in ablk.instructions):
                        anc_clean = False
                        break
                    for p in preds.get(anc, []):
                        if p in reachable and p not in seen_anc:
                            stack.append(p)
                is_entry = anc_clean

        dom_lines: set[int] = set()
        for mem_lbl, mem_idx, mem_line in mem_sites:
            is_dom = (mem_lbl == m_lbl and mem_idx > m_idx) or (
                mem_lbl != m_lbl and m_lbl in dom.get(mem_lbl, set())
            )
            if not is_dom:
                continue
            if all(mem_lbl in lp.body for lp in enclosing_loops):
                dom_lines.add(mem_line)
        meta[marker.ir_line] = (is_entry, dom_lines)
    return meta


def _collect_bv_const_bounds(
    formulas: list[z3.BoolRef], target: z3.BitVecRef
) -> tuple[set[int], set[int]]:
    """Collect candidate signed lower/upper integer bounds for `target` from Z3 formulas."""
    bits = target.size()
    min_v = -(1 << (bits - 1))
    max_v = (1 << (bits - 1)) - 1
    lows: set[int] = {0, 1}
    highs: set[int] = {max_v}

    visited: set[int] = set()
    stack: list[z3.ExprRef] = list(formulas)
    while stack:
        expr = stack.pop()
        eid = expr.get_id()
        if eid in visited:
            continue
        visited.add(eid)
        kind = expr.decl().kind()
        if kind in (z3.Z3_OP_SLT, z3.Z3_OP_SLEQ, z3.Z3_OP_SGT, z3.Z3_OP_SGEQ, z3.Z3_OP_EQ):
            a0, a1 = expr.arg(0), expr.arg(1)
            if a0.eq(target) and z3.is_bv_value(a1):
                c = cast(z3.BitVecNumRef, a1).as_signed_long()
                if kind == z3.Z3_OP_SGEQ:
                    lows.add(c)
                elif kind == z3.Z3_OP_SGT and c < max_v:
                    lows.add(c + 1)
                elif kind == z3.Z3_OP_SLEQ:
                    highs.add(c)
                elif kind == z3.Z3_OP_SLT and c > min_v:
                    highs.add(c - 1)
                elif kind == z3.Z3_OP_EQ:
                    lows.add(c)
                    highs.add(c)
            elif a1.eq(target) and z3.is_bv_value(a0):
                c = cast(z3.BitVecNumRef, a0).as_signed_long()
                if kind == z3.Z3_OP_SLEQ:
                    lows.add(c)
                elif kind == z3.Z3_OP_SLT and c < max_v:
                    lows.add(c + 1)
                elif kind == z3.Z3_OP_SGEQ:
                    highs.add(c)
                elif kind == z3.Z3_OP_SGT and c > min_v:
                    highs.add(c - 1)
                elif kind == z3.Z3_OP_EQ:
                    lows.add(c)
                    highs.add(c)
        else:
            stack.extend(expr.children())
    return lows, highs


def _collect_pow2_eq_candidates(formulas: list[z3.BoolRef], bits: int) -> set[int]:
    cands: set[int] = set()
    visited: set[int] = set()
    stack: list[z3.ExprRef] = list(formulas)
    while stack:
        expr = stack.pop()
        eid = expr.get_id()
        if eid in visited:
            continue
        visited.add(eid)
        if expr.decl().kind() == z3.Z3_OP_EQ and expr.num_args() == 2:
            for side in (expr.arg(0), expr.arg(1)):
                if z3.is_bv_value(side) and cast(z3.BitVecRef, side).size() == bits:
                    c = cast(z3.BitVecNumRef, side).as_signed_long()
                    if c > 0 and (c & (c - 1)) == 0:
                        cands.add(c)
        else:
            stack.extend(expr.children())
    return cands


@dataclass
class _DivRemAccum:
    op: Literal["sdiv", "srem"]
    seen_paths: int = 0
    nonneg_all: bool = True
    exact_all: bool = True
    const_shift: int | Literal["UNSET"] | None = "UNSET"
    pow2_all: bool = True
    select_divisor_nonzero_all: bool = True


_LeafKey = tuple[str, str]


def _collect_z3_leaves(expr: z3.ExprRef) -> set[_LeafKey]:
    leaves: set[_LeafKey] = set()
    visited: set[int] = set()
    stack: list[z3.ExprRef] = [expr]
    while stack:
        cur = stack.pop()
        cid = cur.get_id()
        if cid in visited:
            continue
        visited.add(cid)
        if cur.num_args() == 0 and cur.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            leaves.add((str(cur.sort()), cur.decl().name()))
        else:
            stack.extend(cur.children())
    return leaves


def _collect_uninterpreted_leaves(exprs: Iterable[z3.ExprRef]) -> list[z3.ExprRef]:
    """Collect distinct 0-arity uninterpreted Z3 leaf constants in deterministic order."""
    out: list[z3.ExprRef] = []
    visited: set[int] = set()
    seen_leaves: set[int] = set()
    stack: list[z3.ExprRef] = list(reversed(list(exprs)))
    while stack:
        cur = stack.pop()
        cid = cur.get_id()
        if cid in visited:
            continue
        visited.add(cid)
        if cur.num_args() == 0 and cur.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            if cid not in seen_leaves:
                seen_leaves.add(cid)
                out.append(cur)
        else:
            stack.extend(reversed(cur.children()))
    return out


def _flatten_conjuncts(assumptions: list[z3.BoolRef]) -> list[z3.ExprRef]:
    flat: list[z3.ExprRef] = []
    seen: set[int] = set()
    stack: list[z3.ExprRef] = list(reversed(assumptions))
    while stack:
        cur = stack.pop()
        kind = cur.decl().kind()
        if kind == z3.Z3_OP_AND:
            stack.extend(reversed(cur.children()))
        elif kind == z3.Z3_OP_ITE and cur.num_args() == 3 and z3.is_false(cur.arg(2)):
            stack.append(cur.arg(1))
            stack.append(cur.arg(0))
        else:
            cid = cur.get_id()
            if cid not in seen:
                seen.add(cid)
                flat.append(cur)
    return flat


def _slice_assumptions_coi(
    assumptions: list[z3.BoolRef],
    goal: z3.BoolRef,
) -> list[z3.BoolRef]:
    """Prune `assumptions` to the transitive cone-of-influence of `goal`.

    Dropping conjuncts over variables completely disjoint from `cone(goal)` weakens
    `assumptions` (`A_cone <= A`), which is 100% sound for entailment (`A_cone => goal`
    implies `A => goal`) while avoiding unrelated 64x64 BV multipliers.
    """
    if not assumptions:
        return []
    cone = set(_collect_z3_leaves(goal))
    flat = [cast(z3.BoolRef, c) for c in _flatten_conjuncts(assumptions)]
    if not cone:
        return [c for c in flat if not _collect_z3_leaves(c)]
    clause_pairs = [(c, _collect_z3_leaves(c)) for c in flat]
    kept: list[z3.BoolRef] = []
    pending = clause_pairs
    changed = True
    while changed:
        changed = False
        next_pending: list[tuple[z3.BoolRef, set[_LeafKey]]] = []
        for c, lv in pending:
            if not lv or (lv & cone):
                kept.append(c)
                if not lv.issubset(cone):
                    cone |= lv
                    changed = True
            else:
                next_pending.append((c, lv))
        pending = next_pending
    return kept


def _filter_cone_of_influence(
    assumptions: list[z3.BoolRef],
    goal: z3.BoolRef,
    named_inputs: dict[str, Z3Val],
) -> dict[str, Z3Val]:
    if not named_inputs:
        return {}
    cone = _collect_z3_leaves(goal)
    if not cone:
        for c in _flatten_conjuncts(assumptions):
            cone |= _collect_z3_leaves(c)
        if not cone:
            return dict(named_inputs)
    clause_leaves = [
        lv for lv in (_collect_z3_leaves(c) for c in _flatten_conjuncts(assumptions)) if lv
    ]
    changed = True
    while changed:
        changed = False
        remaining: list[set[_LeafKey]] = []
        for lv in clause_leaves:
            if lv & cone:
                if not lv.issubset(cone):
                    cone |= lv
                    changed = True
            else:
                remaining.append(lv)
        clause_leaves = remaining
    return {name: sym for name, sym in named_inputs.items() if _collect_z3_leaves(sym) & cone}


def _infer_unsigned_narrow_inputs(
    assumptions: list[z3.BoolRef],
    goal: z3.BoolRef,
    active_inputs: dict[str, Z3Val],
    explicit_unsigned: set[str],
) -> set[str]:
    """Identify `< 64`-bit BV inputs that represent unsigned values (`UInt8`/`UInt16`/`UInt32`)."""
    out = set(explicit_unsigned)
    candidates: dict[int, str] = {}
    for name, sym in active_inputs.items():
        if name in out or not z3.is_bv(sym):
            continue
        w = cast(z3.BitVecRef, sym).size()
        if 1 < w < 64:
            candidates[sym.get_id()] = name
    if not candidates:
        return out

    saw_unsigned: set[str] = set()
    saw_signed: set[str] = set()
    visited: set[int] = set()
    stack: list[z3.ExprRef] = [*assumptions, goal]
    while stack:
        cur = stack.pop()
        cid = cur.get_id()
        if cid in visited:
            continue
        visited.add(cid)
        kind = cur.decl().kind()
        nargs = cur.num_args()
        if kind == z3.Z3_OP_ZERO_EXT and nargs == 1:
            nm = candidates.get(cur.arg(0).get_id())
            if nm is not None:
                saw_unsigned.add(nm)
        elif (
            kind == z3.Z3_OP_CONCAT
            and nargs == 2
            and z3.is_bv_value(cur.arg(0))
            and cast(z3.BitVecNumRef, cur.arg(0)).as_long() == 0
        ):
            nm = candidates.get(cur.arg(1).get_id())
            if nm is not None:
                saw_unsigned.add(nm)
        elif kind in (z3.Z3_OP_ULT, z3.Z3_OP_ULEQ, z3.Z3_OP_UGT, z3.Z3_OP_UGEQ):
            for ch in cur.children():
                nm = candidates.get(ch.get_id())
                if nm is not None:
                    saw_unsigned.add(nm)
        elif kind == z3.Z3_OP_SIGN_EXT and nargs == 1:
            nm = candidates.get(cur.arg(0).get_id())
            if nm is not None:
                saw_signed.add(nm)
        elif kind in (z3.Z3_OP_SLT, z3.Z3_OP_SLEQ, z3.Z3_OP_SGT, z3.Z3_OP_SGEQ):
            for ch in cur.children():
                nm = candidates.get(ch.get_id())
                if nm is not None:
                    saw_signed.add(nm)
        stack.extend(cur.children())

    out.update(saw_unsigned - saw_signed)
    return out


def _extract_bv_ce(
    model: z3.ModelRef,
    active_inputs: dict[str, Z3Val],
    unsigned_inputs: set[str] | None = None,
) -> dict[str, int]:
    u_set = unsigned_inputs or set()
    ce: dict[str, int] = {}
    for name, sym in active_inputs.items():
        v = _int_from_model(model, sym, unsigned=(name in u_set))
        if v is not None:
            ce[name] = v
    return ce


def _minimize_bv_counterexample(
    solver: z3.Solver,
    initial_ce: dict[str, int],
    active_inputs: dict[str, Z3Val],
    timeout_ms: int,
    unsigned_inputs: set[str] | None = None,
) -> dict[str, int]:
    if not initial_ce or all(v == 0 for v in initial_ce.values()):
        return initial_ce
    u_set = unsigned_inputs or set()
    bv_targets: list[tuple[str, z3.BitVecRef, bool]] = []
    for name, sym in active_inputs.items():
        if z3.is_bv(sym):
            bv = cast(z3.BitVecRef, sym)
            if bv.size() > 1:
                bv_targets.append((name, bv, name in u_set and bv.size() < 64))
    if not bv_targets:
        return initial_ce

    def _target_bounds(
        name: str, w: int, is_u_narrow: bool, box_lo: int, box_hi: int
    ) -> tuple[int, int]:
        clamp_nonneg = name.startswith(("addr(", "len(")) or is_u_narrow
        raw_lo = max(0, box_lo) if clamp_nonneg else box_lo
        if is_u_narrow:
            return max(0, raw_lo), min(box_hi, (1 << w) - 1)
        min_s = -(1 << (w - 1))
        max_s = (1 << (w - 1)) - 1
        return max(raw_lo, min_s), min(box_hi, max_s)

    best_ce = initial_ce
    for box_lo, box_hi, box_ms in (
        (0, 0, 15),
        (0, 1, 15),
        (-2, 8, 25),
        (-16, 64, 50),
    ):
        if all(
            lo_b <= best_ce.get(name, 0) <= hi_b
            for name, bv, is_un in bv_targets
            for lo_b, hi_b in (_target_bounds(name, bv.size(), is_un, box_lo, box_hi),)
        ):
            break
        solver.push()
        solver.set("timeout", min(timeout_ms, box_ms))
        for name, bv, is_un in bv_targets:
            w = bv.size()
            lo_b, hi_b = _target_bounds(name, w, is_un, box_lo, box_hi)
            if lo_b <= hi_b:
                if is_un:
                    solver.add(
                        z3.UGE(bv, z3.BitVecVal(lo_b, w)),
                        z3.ULE(bv, z3.BitVecVal(hi_b, w)),
                    )
                else:
                    solver.add(bv >= z3.BitVecVal(lo_b, w), bv <= z3.BitVecVal(hi_b, w))
        if solver.check() == z3.sat:
            best_ce = _extract_bv_ce(solver.model(), active_inputs, u_set)
            solver.pop()
            break
        solver.pop()
    return best_ce


def _inst_dest_type(inst: Instruction) -> tuple[str, VIRType] | None:
    if isinstance(
        inst,
        (PhiInst, BinOpInst, FPBinOpInst, FPUnaryInst, SelectInst, ExtractValueInst, IntrinsicInst),
    ):
        return inst.dest, inst.ty
    if isinstance(inst, (ICmpInst, FCmpInst)):
        return inst.dest, I1_TYPE
    if isinstance(inst, CastInst):
        return inst.dest, inst.dst_ty
    if isinstance(inst, InsertValueInst):
        return inst.dest, inst.agg_ty
    if isinstance(inst, GepInst):
        return inst.dest, PTR_TYPE
    if isinstance(inst, CallInst) and inst.dest is not None:
        return inst.dest, inst.ret_ty
    if isinstance(inst, UnknownInst) and inst.dest is not None:
        return inst.dest, inst.ty
    return None


def _inst_operand_vars(inst: Instruction) -> list[str]:
    ops: list[Operand] = []
    if isinstance(inst, PhiInst):
        ops.extend(op for op, _ in inst.incoming)
    elif isinstance(inst, (BinOpInst, ICmpInst, FPBinOpInst, FCmpInst)):
        ops.extend((inst.lhs, inst.rhs))
    elif isinstance(inst, SelectInst):
        ops.extend((inst.cond, inst.true_val, inst.false_val))
    elif isinstance(inst, (CastInst, FPUnaryInst, FPContractInst)):
        ops.append(inst.val)
    elif isinstance(inst, ExtractValueInst):
        ops.append(inst.agg)
    elif isinstance(inst, InsertValueInst):
        ops.extend((inst.agg, inst.val))
    elif isinstance(inst, GepInst):
        ops.extend((inst.base, inst.index))
    elif isinstance(inst, (IntrinsicInst, CallInst)):
        ops.extend(inst.args)
    elif isinstance(inst, (ContractInst, DivergentMarkInst)):
        ops.append(inst.cond if isinstance(inst, ContractInst) else inst.val)
    elif isinstance(inst, PtrContractInst):
        ops.append(inst.ptr_a)
        if inst.ptr_b is not None:
            ops.append(inst.ptr_b)
        if inst.len_a is not None:
            ops.append(inst.len_a)
        if inst.len_b is not None:
            ops.append(inst.len_b)
    elif isinstance(inst, UnknownInst):
        return _extract_local_ssa_tokens(_strip_raw_ssa_lhs(inst.raw))
    return [op.var for op in ops if op.var is not None]


def _contains_unsigned_cmp(exprs: list[z3.BoolRef]) -> bool:
    visited: set[int] = set()
    stack: list[z3.ExprRef] = list(exprs)
    while stack:
        cur = stack.pop()
        cid = cur.get_id()
        if cid in visited:
            continue
        visited.add(cid)
        if cur.decl().kind() in (z3.Z3_OP_ULT, z3.Z3_OP_ULEQ, z3.Z3_OP_UGT, z3.Z3_OP_UGEQ):
            return True
        stack.extend(cur.children())
    return False


_FLIP_CMP_PRED: dict[str, str] = {
    "slt": "sgt",
    "sle": "sge",
    "sgt": "slt",
    "sge": "sle",
    "ult": "ugt",
    "ule": "uge",
    "ugt": "ult",
    "uge": "ule",
    "ne": "ne",
    "eq": "eq",
}


def _extract_phi_guard_bounds(
    guard: z3.BoolRef, h_sym: z3.BitVecRef
) -> list[tuple[str, z3.BitVecRef]]:
    """Extract normalized `(pred, limit_bv)` bounds on `h_sym` from loop `guard`."""
    bits = h_sym.size()
    found: list[tuple[str, z3.BitVecRef]] = []
    seen_pairs: set[tuple[str, int]] = set()
    seen_limits: set[int] = set()

    def _add(pred: str, lim: z3.BitVecRef) -> None:
        key = (pred, lim.get_id())
        if key not in seen_pairs:
            seen_pairs.add(key)
            seen_limits.add(lim.get_id())
            found.append((pred, lim))

    def _visit(e: z3.ExprRef, neg: bool) -> None:
        k = e.decl().kind()
        nargs = e.num_args()
        if k == z3.Z3_OP_NOT and nargs == 1:
            _visit(e.arg(0), not neg)
            return
        if k == z3.Z3_OP_XOR and nargs == 2:
            if z3.is_true(e.arg(1)):
                _visit(e.arg(0), not neg)
                return
            if z3.is_true(e.arg(0)):
                _visit(e.arg(1), not neg)
                return
            if z3.is_false(e.arg(1)):
                _visit(e.arg(0), neg)
                return
            if z3.is_false(e.arg(0)):
                _visit(e.arg(1), neg)
                return
        if k == z3.Z3_OP_EQ and nargs == 2 and z3.is_bool(e.arg(0)):
            if z3.is_false(e.arg(1)):
                _visit(e.arg(0), not neg)
                return
            if z3.is_false(e.arg(0)):
                _visit(e.arg(1), not neg)
                return
            if z3.is_true(e.arg(1)):
                _visit(e.arg(0), neg)
                return
            if z3.is_true(e.arg(0)):
                _visit(e.arg(1), neg)
                return
        if (k == z3.Z3_OP_AND and not neg) or (k == z3.Z3_OP_OR and neg):
            for ch in e.children():
                _visit(ch, neg)
            return
        if k == z3.Z3_OP_ITE and nargs == 3 and z3.is_bool(e):
            if not neg and z3.is_false(e.arg(2)):
                _visit(e.arg(0), False)
                _visit(e.arg(1), False)
                return
            if neg and z3.is_true(e.arg(1)):
                _visit(e.arg(0), True)
                _visit(e.arg(2), True)
                return

        if nargs != 2 or not z3.is_bv(e.arg(0)) or not z3.is_bv(e.arg(1)):
            return
        a0 = cast(z3.BitVecRef, e.arg(0))
        a1 = cast(z3.BitVecRef, e.arg(1))
        if a0.size() != bits or a1.size() != bits:
            return

        norm_map: dict[tuple[int, bool], str] = {
            (z3.Z3_OP_SLT, False): "slt",
            (z3.Z3_OP_SGEQ, True): "slt",
            (z3.Z3_OP_SLEQ, False): "sle",
            (z3.Z3_OP_SGT, True): "sle",
            (z3.Z3_OP_SGT, False): "sgt",
            (z3.Z3_OP_SLEQ, True): "sgt",
            (z3.Z3_OP_SGEQ, False): "sge",
            (z3.Z3_OP_SLT, True): "sge",
            (z3.Z3_OP_ULT, False): "ult",
            (z3.Z3_OP_UGEQ, True): "ult",
            (z3.Z3_OP_ULEQ, False): "ule",
            (z3.Z3_OP_UGT, True): "ule",
            (z3.Z3_OP_UGT, False): "ugt",
            (z3.Z3_OP_ULEQ, True): "ugt",
            (z3.Z3_OP_UGEQ, False): "uge",
            (z3.Z3_OP_ULT, True): "uge",
            (z3.Z3_OP_DISTINCT, False): "ne",
            (z3.Z3_OP_EQ, True): "ne",
            (z3.Z3_OP_EQ, False): "eq",
            (z3.Z3_OP_DISTINCT, True): "eq",
        }
        op_name = norm_map.get((k, neg))
        if op_name is None:
            return
        if a0.eq(h_sym) and not a1.eq(h_sym):
            _add(op_name, a1)
        elif a1.eq(h_sym) and not a0.eq(h_sym):
            _add(_FLIP_CMP_PRED[op_name], a0)

    _visit(guard, False)

    # Sub-AST fallback for multi-block SESE `If`-joined guards (e.g. `range(0, n, step)`).
    cmp_kinds = {
        z3.Z3_OP_SLT,
        z3.Z3_OP_SLEQ,
        z3.Z3_OP_SGT,
        z3.Z3_OP_SGEQ,
        z3.Z3_OP_ULT,
        z3.Z3_OP_ULEQ,
        z3.Z3_OP_UGT,
        z3.Z3_OP_UGEQ,
        z3.Z3_OP_EQ,
        z3.Z3_OP_DISTINCT,
    }
    visited_ast: set[int] = set()
    stack: list[z3.ExprRef] = [guard]
    while stack:
        cur = stack.pop()
        cid = cur.get_id()
        if cid in visited_ast:
            continue
        visited_ast.add(cid)
        if cur.decl().kind() in cmp_kinds and cur.num_args() == 2 and z3.is_bv(cur.arg(0)):
            a0 = cast(z3.BitVecRef, cur.arg(0))
            a1 = cast(z3.BitVecRef, cur.arg(1))
            if a0.size() == bits and a1.size() == bits:
                if a0.eq(h_sym) and not a1.eq(h_sym) and a1.get_id() not in seen_limits:
                    _add("ne", a1)
                elif a1.eq(h_sym) and not a0.eq(h_sym) and a0.get_id() not in seen_limits:
                    _add("ne", a0)
        stack.extend(cur.children())

    return found


# ---------------------------------------------------------------------------
# Main Verifier Class
# ---------------------------------------------------------------------------


class ModuleVerifier:
    """Verifies all user-defined functions in a `VIRModule` with Z3."""

    def __init__(
        self,
        module: VIRModule,
        timeout_ms: int = 5000,
        max_paths: int = 128,
        *,
        collect_facts: bool = False,
        cache: VerificationCache | None = None,
    ) -> None:
        self.module = module
        self.timeout_ms = timeout_ms
        self.max_paths = max_paths
        self.collect_facts = collect_facts
        self.cache = cache
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._vir_digest_memo: dict[str, str] = {}
        self.fresh = _FreshGen("m")
        self.report = VerificationReport(
            source_file=module.source_file,
            proven_facts=ProvenModuleFacts() if collect_facts else None,
            cache_stats=CacheStats(enabled=cache is not None),
        )
        self._summaries: dict[str, _FunctionSummary] = {}
        self._nonuser_summaries: dict[str, _FunctionSummary | None] = {}
        self._building_nonuser: set[str] = set()
        self._called_functions: set[str] = set()
        self._fn_called_functions: set[str] = set()
        self._seen_axioms: set[tuple[str, SourceLoc | None, str]] = set()
        self._obligation_sites: dict[tuple[str, tuple[object, ...]], int] = {}
        self._pinned_z3_refs: list[object] = []
        self._gpu_func_handles: dict[int, str] = {}
        self._tainted_undef_sym_ids: set[int] = set()
        self._sat_cache: dict[tuple[int, ...], bool] = {}
        self._entails_cache: dict[tuple[tuple[int, ...], int, int], bool] = {}
        # Per-function fact-collection state (reset in `_verify_function`).
        self._fn_collect_body: bool = False
        self._fn_facts_truncated: bool = False
        self._fn_align_states: dict[int, int] = {}
        self._fn_branch_states: dict[int, bool | Literal["BOTH"]] = {}
        self._fn_gpu_launch_sites: dict[int, list[tuple[str, tuple[Operand, ...]]]] = {}
        self._fn_has_align_contracts: bool = False
        self._fn_max_contract_align: int = 16
        self._fn_has_any_contracts: bool = False
        self._fn_has_div_rem: bool = False
        self._fn_div_rem_states: dict[int, _DivRemAccum] = {}
        self._fn_select_nonzero_guard: dict[str, Operand] = {}
        self._fn_slice_meta: dict[int, tuple[bool, set[int]]] = {}
        self._fn_reached_slice_markers: set[int] = set()
        self._fn_slice_mem_states: dict[tuple[int, int], Literal["LHS", "RHS", "NONE"]] = {}
        self._fn_failed_z3_call_sites: set[int] = set()
        self._fn_ptr_array_allocas: set[str] = set()
        self._fn_has_race_free: bool = False
        self._fn_smem_ssa_vars: set[str] = set()
        self._fn_smem_accesses: list[_SmemAccess] = []
        self._fn_smem_seen_keys: set[tuple[int, tuple[int, ...]]] = set()
        self._fn_loop_phi_syms: dict[str, dict[int, z3.ExprRef]] = {}
        self._target_source_path: str = module.source_file
        self._target_source_name: str = Path(module.source_file).name if module.source_file else ""

    def _norm_loc(self, loc: SourceLoc | None) -> SourceLoc | None:
        if loc is None or not self._target_source_name or loc.file == self._target_source_path:
            return loc
        if Path(loc.file).name == self._target_source_name:
            return SourceLoc(
                file=self._target_source_path,
                line=loc.line,
                column=loc.column,
            )
        return loc

    def _mark_tainted_undef_sym(self, sym: z3.ExprRef) -> None:
        self._pinned_z3_refs.append(sym)
        self._tainted_undef_sym_ids.add(sym.get_id())

    def verify(self) -> VerificationReport:
        user_fns = [fn for fn in self.module.functions.values() if fn.is_user_defined]

        # Register checked functions in original `user_fns` order and compute bottom-up
        # call-graph order (post-order DFS over `CallInst` edges) before building summaries
        # so multi-hop callees expose `may_return_undef` & `struct_return_summaries` first.
        user_fn_map = {fn.name: fn for fn in user_fns}
        callees_of: dict[str, list[str]] = {}
        for fn in user_fns:
            disp = _user_fn_display_name(fn.display_name)
            if disp != "main" or "main" not in self.report.functions_checked:
                self.report.functions_checked.append(disp)
            if (
                disp not in self.report.function_symbols
                or fn.display_name != "__mojo_main_prototype"
            ):
                self.report.function_symbols[disp] = fn.name
            seen_c: set[str] = set()
            c_list: list[str] = []
            for blk in fn.blocks:
                for inst in blk.instructions:
                    if isinstance(inst, CallInst):
                        if (
                            inst.callee != fn.name
                            and inst.callee in user_fn_map
                            and inst.callee not in seen_c
                        ):
                            seen_c.add(inst.callee)
                            c_list.append(inst.callee)
                        else:
                            k_sym = self._resolve_gpu_kernel_symbol_static(inst)
                            if (
                                k_sym is not None
                                and k_sym != fn.name
                                and k_sym in user_fn_map
                                and k_sym not in seen_c
                            ):
                                seen_c.add(k_sym)
                                c_list.append(k_sym)
            callees_of[fn.name] = c_list

        visited_cg: set[str] = set()
        verify_order: list[VIRFunction] = []

        def _dfs_cg(fname: str) -> None:
            if fname in visited_cg:
                return
            visited_cg.add(fname)
            for cname in callees_of.get(fname, ()):
                _dfs_cg(cname)
            verify_order.append(user_fn_map[fname])

        for fn in user_fns:
            _dfs_cg(fn.name)

        # Pass 1: Extract entry `requires` & return/struct summaries in `verify_order`.
        for fn in verify_order:
            self._summaries[fn.name] = self._build_summary(fn)

        # Pass 1b: Propagate transitive `noundef` contract parameter/leaf dependencies
        # across multi-hop call chains (and any reachable non-user helpers / recursive SCCs).
        self._compute_transitive_contract_deps(verify_order)

        # Pass 2: Verify user functions in bottom-up call-graph order.
        for fn in verify_order:
            self._verify_function(fn)

        for fn in user_fns:
            fn_disp = _user_fn_display_name(fn.display_name)
            proven_unreach_locs = {
                ob.loc
                for ob in self.report.obligations
                if ob.function == fn_disp
                and "verified_unreachable" in ob.detail
                and ob.status == "PROVEN"
            }
            failed_unreach_locs = {
                ob.loc
                for ob in self.report.obligations
                if ob.function == fn_disp
                and "verified_unreachable" in ob.detail
                and ob.status != "PROVEN"
            }
            dead_blocks = {
                blk.label
                for blk in fn.blocks
                if any(
                    isinstance(inst, ContractInst)
                    and inst.kind == "unreachable"
                    and self._norm_loc(inst.loc) in proven_unreach_locs
                    and self._norm_loc(inst.loc) not in failed_unreach_locs
                    for inst in blk.instructions
                )
            }
            for berr in analyze_divergent_barriers(fn, dead_blocks=dead_blocks):
                b_fn = _user_fn_display_name(berr.function)
                b_loc = self._norm_loc(berr.loc)
                self.report.obligations.append(
                    ObligationResult(
                        kind="divergent_barrier",
                        function=b_fn,
                        loc=b_loc,
                        status="FAILED",
                        detail=f"[ERROR: {berr.code}] {berr.reason}",
                        hint=(
                            "Move the barrier outside thread-divergent branches/loops or "
                            "ensure all threads in the CTA/warp execute the barrier uniformly "
                            "(avoid early `return` on `thread_idx` before `barrier()`)."
                        ),
                    )
                )
            pure_warns = analyze_pure_fn_assumes(fn) if _is_pure_value_fn_ws_safe(fn) else ()
            for w in (*analyze_divergent_assumes(fn, dead_blocks=dead_blocks), *pure_warns):
                w_fn = "main" if w.function == "__mojo_main_prototype" else w.function
                w_loc = self._norm_loc(w.loc)
                if w_fn != w.function or w_loc != w.loc:
                    w = DivergenceWarning(
                        function=w_fn, loc=w_loc, kind=w.kind, reason=w.reason, code=w.code
                    )
                self.report.warnings.append(w)

        # Pass 3: Flag any function with `requires` that had zero verified internal callers.
        for fn in user_fns:
            summary = self._summaries[fn.name]
            total_reqs = len(summary.requires_formulas) + len(summary.fp_requires)
            if total_reqs > 0 and fn.name not in self._called_functions:
                self.report.entrypoint_preconditions.append(
                    EntrypointPrecondition(
                        function=_user_fn_display_name(fn.display_name),
                        loc=self._norm_loc(fn.loc),
                        requires_count=total_reqs,
                    )
                )

        if self.collect_facts and not self.report.ok:
            self.report.proven_facts = ProvenModuleFacts()

        self.report.cache_stats = CacheStats(
            enabled=self.cache is not None,
            hits=self._cache_hits,
            misses=self._cache_misses,
        )
        return self.report

    # ------------------------------------------------------------------
    # Z3 Proof Check Helper
    # ------------------------------------------------------------------

    def _is_sat(self, constraints: list[z3.BoolRef]) -> bool:
        if not constraints:
            return True
        flat = tuple(cast(z3.BoolRef, c) for c in _flatten_conjuncts(constraints))
        flat_key = tuple(c.get_id() for c in flat)
        cached = self._sat_cache.get(flat_key)
        if cached is not None:
            return cached
        self._pinned_z3_refs.append(flat)
        if self._has_nonlinear_bv64(list(flat)):
            lin = tuple(c for c in flat if not self._has_nonlinear_bv64([c]))
            if lin:
                lin_key = tuple(c.get_id() for c in lin)
                lin_sat = self._sat_cache.get(lin_key)
                if lin_sat is None:
                    self._pinned_z3_refs.append(lin)
                    s_lin = z3.Solver()
                    s_lin.set("timeout", min(self.timeout_ms, 50))
                    for c in lin:
                        s_lin.add(c)
                    lin_sat = s_lin.check() != z3.unsat
                    self._sat_cache[lin_key] = lin_sat
                if not lin_sat:
                    self._sat_cache[flat_key] = False
                    return False
            s = z3.Solver()
            s.set("timeout", min(self.timeout_ms, 25))
            for c in flat:
                s.add(c)
            out = s.check() != z3.unsat
            self._sat_cache[flat_key] = out
            return out

        s = z3.Solver()
        s.set("timeout", min(self.timeout_ms, 150))
        for c in flat:
            s.add(c)
        out = s.check() != z3.unsat
        self._sat_cache[flat_key] = out
        return out

    @staticmethod
    def _has_nonlinear_bv64(exprs: list[z3.BoolRef]) -> bool:
        visited: set[int] = set()
        stack: list[z3.ExprRef] = list(exprs)
        while stack:
            cur = stack.pop()
            cid = cur.get_id()
            if cid in visited:
                continue
            visited.add(cid)
            k = cur.decl().kind()
            if k == z3.Z3_OP_BMUL and cast(z3.BitVecRef, cur).size() >= 32:
                non_const = sum(1 for ch in cur.children() if not z3.is_bv_value(ch))
                if non_const >= 2:
                    return True
            elif (
                k in (z3.Z3_OP_BSDIV, z3.Z3_OP_BUDIV, z3.Z3_OP_BSREM, z3.Z3_OP_BUREM)
                and cur.num_args() == 2
                and not z3.is_bv_value(cur.arg(1))
            ):
                return True
            stack.extend(cur.children())
        return False

    def _check_entails(
        self,
        assumptions: list[z3.BoolRef],
        goal: z3.BoolRef,
        *,
        bv_timeout_ms: int = 300,
    ) -> bool:
        """Return True ONLY if Z3 (or overflow-guarded Int) proves `assumptions => goal`."""
        sliced = _slice_assumptions_coi(assumptions, goal)
        eff_bv_timeout = min(self.timeout_ms, bv_timeout_ms)
        cache_key = (tuple(c.get_id() for c in sliced), goal.get_id(), eff_bv_timeout)
        cached = self._entails_cache.get(cache_key)
        if cached is not None:
            return cached
        self._pinned_z3_refs.append((sliced, goal))
        s = z3.Solver()
        s.set("timeout", eff_bv_timeout)
        for a in sliced:
            s.add(a)
        s.add(z3.Not(goal))
        res = s.check()
        if res == z3.unsat:
            self._entails_cache[cache_key] = True
            return True
        if res == z3.sat:
            self._entails_cache[cache_key] = False
            return False
        hybrid_status, _ = try_prove_bv_via_guarded_int(
            sliced, goal, {}, timeout_ms=self.timeout_ms
        )
        out = hybrid_status == "PROVEN"
        self._entails_cache[cache_key] = out
        return out

    def _extract_fn_signature_facts(self, fn: VIRFunction) -> ProvenFunctionFacts:
        """Derive sound parameter/return LLVM attributes from `fn`'s entry contracts."""
        loop_backedge_lines: set[int] = set()
        bmap = fn.block_map()
        for header, loop in _find_natural_loops(fn).items():
            for pred_lbl in loop.backedge_preds:
                pred_blk = bmap.get(pred_lbl)
                if pred_blk is None or pred_blk.terminator is None:
                    continue
                term = pred_blk.terminator
                if (isinstance(term, BrTerm) and term.target == header and term.ir_line > 0) or (
                    isinstance(term, CondBrTerm)
                    and (term.true_target == header or term.false_target == header)
                    and term.ir_line > 0
                ):
                    loop_backedge_lines.add(term.ir_line)

        facts = ProvenFunctionFacts(
            linkage_name=fn.name,
            display_name=fn.display_name,
            ir_define_line=fn.ir_define_line,
            ir_end_line=fn.ir_end_line,
            is_pure_value_fn=_is_pure_value_fn_ws_safe(fn),
            divergent_ir_lines=find_divergent_contract_lines(fn),
            loop_backedge_lines=loop_backedge_lines,
        )
        summary = self._summaries.get(fn.name)
        if summary is None or _has_unparsed_reachable_terminator(fn):
            return facts

        entry_assumps = [f for f, _ in summary.requires_formulas]
        has_align_req = any(
            isinstance(inst, PtrContractInst) and inst.kind == "requires_aligned"
            for blk in fn.blocks
            for inst in blk.instructions
        )
        has_nonnull_req = any(
            isinstance(inst, PtrContractInst) and inst.kind == "requires_nonnull"
            for blk in fn.blocks
            for inst in blk.instructions
        )
        has_disjoint_contract = any(
            isinstance(inst, PtrContractInst)
            and inst.kind in ("requires_disjoint", "axiom_disjoint")
            for blk in fn.blocks
            for inst in blk.instructions
        )

        if entry_assumps and self._is_sat(entry_assumps):
            for idx, (param, p_sym) in enumerate(
                zip(fn.params, summary.summary_param_syms, strict=False)
            ):
                if param.ty.kind == "int" and param.ty.bits in (8, 16, 32, 64):
                    bits = param.ty.bits
                    p_bv = _as_bv(p_sym, bits)
                    min_v = -(1 << (bits - 1))
                    max_v = (1 << (bits - 1)) - 1
                    low_cands, high_cands = _collect_bv_const_bounds(entry_assumps, p_bv)

                    proven_lo = min_v
                    for lo in sorted(low_cands, reverse=True):
                        if lo <= min_v or lo > max_v:
                            continue
                        if self._check_entails(
                            entry_assumps, cast(z3.BoolRef, p_bv >= z3.BitVecVal(lo, bits))
                        ):
                            proven_lo = lo
                            break

                    proven_hi = max_v
                    for hi in sorted(high_cands):
                        if hi < proven_lo or hi >= max_v:
                            continue
                        if self._check_entails(
                            entry_assumps, cast(z3.BoolRef, p_bv <= z3.BitVecVal(hi, bits))
                        ):
                            proven_hi = hi
                            break

                    if proven_lo > min_v or proven_hi < max_v:
                        hi_excl = min_v if proven_hi == max_v else proven_hi + 1
                        if proven_lo != hi_excl:
                            facts.param_ranges[idx] = (bits, proven_lo, hi_excl)

                elif param.ty.kind == "ptr":
                    p_bv = _as_bv(p_sym, 64)
                    if has_align_req:
                        for align in (64, 32, 16, 8, 4):
                            mask = z3.BitVecVal(align - 1, 64)
                            if self._check_entails(
                                entry_assumps,
                                cast(z3.BoolRef, (p_bv & mask) == z3.BitVecVal(0, 64)),
                            ):
                                facts.param_align[idx] = align
                                break
                    if has_nonnull_req and self._check_entails(
                        entry_assumps, cast(z3.BoolRef, p_bv != z3.BitVecVal(0, 64))
                    ):
                        facts.param_nonnull.add(idx)

        # Derive `param_noalias` for direct `ptr` parameters proven mutually disjoint
        # from ALL other input pointer leaves (including struct/Span/TileTensor/[N x ptr] fields),
        # suppressed when the body materializes untracked pointers (`inttoptr`, `@global`, etc.).
        entry_local_assumps = [*entry_assumps, *summary.entry_axiom_formulas]
        if (
            has_disjoint_contract
            and entry_local_assumps
            and not _fn_has_untracked_ptr_source(fn, self.module.functions)
        ):
            ptr_leaves: list[tuple[int, tuple[int, ...], z3.BitVecRef]] = []
            for idx, param in enumerate(fn.params):
                p_key = normalize_local_ssa_name(param.name)
                if param.ty.kind == "ptr":
                    base_bv = summary.summary_param_bases.get(p_key)
                    if base_bv is None:
                        base_bv = self.fresh.bv(64, tag=f"ubase_{idx}")
                    ptr_leaves.append((idx, (), base_bv))
                elif param.ty.kind == "struct":
                    for fpath in _iter_struct_ptr_paths(param.ty):
                        base_bv = summary.summary_struct_ptr_bases.get((p_key, fpath))
                        if base_bv is None:
                            base_bv = self.fresh.bv(64, tag=f"usbase_{idx}")
                        ptr_leaves.append((idx, fpath, base_bv))
                elif param.ty.kind == "other" and _vir_type_may_contain_ptr(param.ty):
                    ptr_leaves.append((idx, (-1,), self.fresh.bv(64, tag=f"uother_{idx}")))

            if len(ptr_leaves) >= 2 and self._is_sat(entry_local_assumps):
                noalias_set: set[int] = set()
                for idx, fpath, base_i in ptr_leaves:
                    if fpath != () or fn.params[idx].ty.kind != "ptr":
                        continue
                    all_disjoint = True
                    for other_idx, _, base_j in ptr_leaves:
                        if other_idx == idx:
                            continue
                        if not self._check_entails(
                            entry_local_assumps, cast(z3.BoolRef, base_i != base_j)
                        ):
                            all_disjoint = False
                            break
                    if all_disjoint:
                        noalias_set.add(idx)
                facts.param_noalias = frozenset(noalias_set)

        # Return-value range attribute when proven across every return summary path.
        if (
            fn.ret_ty.kind == "int"
            and fn.ret_ty.bits in (8, 16, 32, 64)
            and not summary.may_return_undef
            and summary.return_summaries
            and all(ret_v is not None for _, ret_v, _ in summary.return_summaries)
        ):
            bits = fn.ret_ty.bits
            min_v = -(1 << (bits - 1))
            for cand_lo in (1, 0):
                all_hold = True
                seen_sat_return = False
                for path_f, ret_v, ens_list in summary.return_summaries:
                    assert ret_v is not None
                    r_bv = _as_bv(ret_v, bits)
                    path_assumps = [path_f, *ens_list]
                    if not self._is_sat(path_assumps):
                        continue
                    seen_sat_return = True
                    if not self._check_entails(
                        path_assumps, cast(z3.BoolRef, r_bv >= z3.BitVecVal(cand_lo, bits))
                    ):
                        all_hold = False
                        break
                if all_hold and seen_sat_return:
                    facts.return_range = (bits, cand_lo, min_v)
                    break

        return facts

    def _slice_contains_access(
        self,
        pc: list[z3.BoolRef],
        *,
        scope: _ActiveSliceScope,
        ptr_base: z3.BitVecRef,
        ptr_off: z3.BitVecRef,
        access_bytes: int,
        slice_base: z3.BitVecRef,
        slice_off: z3.BitVecRef,
        slice_len: z3.BitVecRef,
        slice_elem_bytes: int,
    ) -> bool:
        if (
            not z3.simplify(ptr_base).eq(z3.simplify(slice_base))
            or slice_elem_bytes <= 0
            or access_bytes <= 0
        ):
            return False
        z0 = z3.BitVecVal(0, 64)
        z1 = z3.BitVecVal(1, 64)
        rel_off = cast(z3.BitVecRef, z3.simplify(ptr_off - slice_off))
        rel_end = rel_off + z3.BitVecVal(access_bytes, 64)
        if (slice_elem_bytes & (slice_elem_bytes - 1)) == 0:
            shift = slice_elem_bytes.bit_length() - 1
            last_elem_idx = (
                (rel_end - z1) if shift == 0 else z3.LShR(rel_end - z1, z3.BitVecVal(shift, 64))
            )
        else:
            last_elem_idx = (rel_end - z1) / z3.BitVecVal(slice_elem_bytes, 64)
        goal = cast(
            z3.BoolRef,
            z3.And(
                rel_off >= z0,
                rel_end > rel_off,
                slice_len > z0,
                last_elem_idx < slice_len,
            ),
        )
        if self._check_entails(pc, goal):
            return True
        # Require `slice_len > 0` on `pc` directly so `0`-length empty slices never
        # classify accesses, then evaluate under `same_alloc_assumps` via a two-step
        # Z3-proven deductive cut (`same_alloc_assumps => valid_cap` with exact
        # `(1 << 62) // eb` bound, avoiding 5-`BMUL` bit-blasting & unlocking Stage 2!).
        if not self._check_entails(pc, cast(z3.BoolRef, slice_len > z0)):
            return False
        same_alloc_assumps = [
            *pc,
            cast(z3.BoolRef, scope.base_a == scope.base_b),
            cast(z3.BoolRef, scope.len_a != z0),
            cast(z3.BoolRef, scope.len_b != z0),
        ]
        if not self._is_sat(same_alloc_assumps):
            return False
        valid_cap = cast(
            z3.BoolRef,
            z3.And(
                slice_len > z0,
                slice_len <= z3.BitVecVal((1 << 62) // slice_elem_bytes, 64),
            ),
        )
        if self._check_entails(
            same_alloc_assumps, valid_cap, bv_timeout_ms=min(self.timeout_ms, 1500)
        ):
            pc_no_or = [cast(z3.BoolRef, c) for c in _flatten_conjuncts(pc) if not z3.is_or(c)]
            if self._check_entails([*pc_no_or, valid_cap], goal):
                return True
            if self._check_entails([*pc, valid_cap], goal):
                return True
        return self._check_entails(same_alloc_assumps, goal)

    def _observe_smem_access(
        self,
        inst: UnknownInst,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
    ) -> None:
        """Record a symbolic shared-memory R/W access for ``prove_race_free()``."""
        parsed_rw = _parse_smem_rw_raw(inst.raw)
        if parsed_rw is None:
            return
        rw, ptr_op, access_bytes, explicit_as3 = parsed_rw
        if not explicit_as3:
            p_var = ptr_op.var
            if p_var is None or (
                p_var not in self._fn_smem_ssa_vars
                and normalize_local_ssa_name(p_var) not in self._fn_smem_ssa_vars
            ):
                return

        dedup_key = (id(inst), tuple(c.get_id() for c in pc))
        if dedup_key in self._fn_smem_seen_keys:
            return
        self._fn_smem_seen_keys.add(dedup_key)

        base = _get_ptr_base(ptr_op, env, self.fresh)
        offset = _get_ptr_offset(ptr_op, env, self.fresh)

        tid_val: Z3Val | None = env.values.get("__gpu_sreg__:llvm.nvvm.read.ptx.sreg.tid.x")
        if tid_val is None:
            tid_val = env.values.get("__gpu_sreg__:llvm.amdgcn.workitem.id.x")
        if tid_val is None and env.divergent_tid_vals:
            cand = env.divergent_tid_vals[0]
            if z3.is_const(cand) and cand.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                tid_val = cand
            else:
                consts = _collect_z3_uninterpreted_consts(cand)
                if len(consts) == 1 and z3.is_bv(consts[0]):
                    tid_val = cast(z3.BitVecRef, consts[0])
        tid_sym = (
            cast(z3.BitVecRef, tid_val) if (tid_val is not None and z3.is_bv(tid_val)) else None
        )

        tid_y_val: Z3Val | None = env.values.get("__gpu_sreg__:llvm.nvvm.read.ptx.sreg.tid.y")
        if tid_y_val is None:
            tid_y_val = env.values.get("__gpu_sreg__:llvm.amdgcn.workitem.id.y")
        tid_y_sym = (
            cast(z3.BitVecRef, tid_y_val)
            if (tid_y_val is not None and z3.is_bv(tid_y_val))
            else None
        )
        tid_z_val: Z3Val | None = env.values.get("__gpu_sreg__:llvm.nvvm.read.ptx.sreg.tid.z")
        if tid_z_val is None:
            tid_z_val = env.values.get("__gpu_sreg__:llvm.amdgcn.workitem.id.z")
        tid_z_sym = (
            cast(z3.BitVecRef, tid_z_val)
            if (tid_z_val is not None and z3.is_bv(tid_z_val))
            else None
        )

        self._fn_smem_accesses.append(
            _SmemAccess(
                inst=inst,
                rw=rw,
                base=base,
                offset=offset,
                access_bytes=access_bytes,
                pc=tuple(pc),
                tid_sym=tid_sym,
                tid_y_sym=tid_y_sym,
                tid_z_sym=tid_z_sym,
                loc=inst.loc,
            )
        )

    def _observe_mem_inst(
        self,
        inst: UnknownInst,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
    ) -> None:
        """Record proven alignment upgrades, slice containment, and smem accesses."""
        if self._fn_has_race_free:
            self._observe_smem_access(inst, env, pc)
        if not (
            self.collect_facts
            and self._fn_collect_body
            and inst.ir_line > 0
            and (self._fn_has_align_contracts or bool(self._fn_slice_meta))
        ):
            return
        parsed = _parse_load_store_raw(inst.raw)
        if parsed is None:
            return
        ptr_var, access_bytes, cur_align = parsed

        # 1) Alignment upgrades
        eff_align = cur_align if cur_align is not None else 0
        if (
            self._fn_has_align_contracts
            and eff_align < self._fn_max_contract_align
            and self._fn_align_states.get(inst.ir_line) != 0
        ):
            addr = _as_bv(_eval_operand(Operand(var=ptr_var, ty=PTR_TYPE), env, self.fresh), 64)
            root_addr = env.ptr_root_addrs.get(ptr_var)
            z0 = z3.BitVecVal(0, 64)

            proven_a = 0
            for cand_a in (128, 64, 32, 16, 8):
                if cand_a > self._fn_max_contract_align or cand_a <= eff_align:
                    continue
                mask = z3.BitVecVal(cand_a - 1, 64)
                if self._check_entails(pc, cast(z3.BoolRef, (addr & mask) == z0)):
                    proven_a = cand_a
                    break
                if root_addr is not None:
                    rel_from_root = z3.simplify(addr - root_addr)
                    if self._check_entails(
                        pc, cast(z3.BoolRef, (root_addr & mask) == z0)
                    ) and self._check_entails(pc, cast(z3.BoolRef, (rel_from_root & mask) == z0)):
                        proven_a = cand_a
                        break

            prev = self._fn_align_states.get(inst.ir_line)
            if prev is None:
                self._fn_align_states[inst.ir_line] = proven_a
            else:
                self._fn_align_states[inst.ir_line] = min(prev, proven_a)

        # 2) Disjoint-slice containment tracking
        if self._fn_slice_meta and access_bytes is not None and access_bytes > 0:
            ptr_op = Operand(var=ptr_var, ty=PTR_TYPE)
            ptr_base = _get_ptr_base(ptr_op, env, self.fresh)
            ptr_off_bv = _get_ptr_offset(ptr_op, env, self.fresh)
            for marker_line, (_is_entry, dom_lines) in self._fn_slice_meta.items():
                if inst.ir_line not in dom_lines:
                    continue
                k = (marker_line, inst.ir_line)
                if self._fn_slice_mem_states.get(k) == "NONE":
                    continue
                scope = env.active_slices.get(marker_line)
                if scope is None:
                    self._fn_slice_mem_states[k] = "NONE"
                    continue
                in_lhs = self._slice_contains_access(
                    pc,
                    scope=scope,
                    ptr_base=ptr_base,
                    ptr_off=ptr_off_bv,
                    access_bytes=access_bytes,
                    slice_base=scope.base_a,
                    slice_off=scope.off_a,
                    slice_len=scope.len_a,
                    slice_elem_bytes=scope.elem_bytes_a,
                )
                in_rhs = (not in_lhs) and self._slice_contains_access(
                    pc,
                    scope=scope,
                    ptr_base=ptr_base,
                    ptr_off=ptr_off_bv,
                    access_bytes=access_bytes,
                    slice_base=scope.base_b,
                    slice_off=scope.off_b,
                    slice_len=scope.len_b,
                    slice_elem_bytes=scope.elem_bytes_b,
                )
                obs: Literal["LHS", "RHS", "NONE"] = (
                    "LHS" if in_lhs else ("RHS" if in_rhs else "NONE")
                )
                prev_obs = self._fn_slice_mem_states.get(k)
                if prev_obs is None:
                    self._fn_slice_mem_states[k] = obs
                elif prev_obs != obs:
                    self._fn_slice_mem_states[k] = "NONE"

    def _observe_div_rem(
        self,
        inst: BinOpInst,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
    ) -> None:
        """Record Z3-proven `sdiv`/`srem` rewrite properties intersected across all paths."""
        if not (
            self.collect_facts
            and self._fn_collect_body
            and self._fn_has_div_rem
            and inst.ir_line > 0
            and inst.op in ("sdiv", "srem")
            and inst.ty.kind == "int"
            and inst.ty.bits >= 2
        ):
            return

        op_lit = inst.op
        acc = self._fn_div_rem_states.get(inst.ir_line)
        if acc is None:
            acc = _DivRemAccum(op=op_lit)
            self._fn_div_rem_states[inst.ir_line] = acc
        elif not acc.nonneg_all:
            acc.seen_paths += 1
            return

        bits = inst.ty.bits
        lhs_c = (
            _to_signed_bits(inst.lhs.const_int, bits) if inst.lhs.const_int is not None else None
        )
        rhs_c = (
            _to_signed_bits(inst.rhs.const_int, bits) if inst.rhs.const_int is not None else None
        )
        if (lhs_c is not None and lhs_c < 0) or (rhs_c is not None and rhs_c <= 0):
            acc.seen_paths += 1
            acc.nonneg_all = False
            acc.exact_all = False
            acc.const_shift = None
            acc.pow2_all = False
            acc.select_divisor_nonzero_all = False
            return

        lhs_bv = _as_bv(_eval_operand(inst.lhs, env, self.fresh), bits)
        rhs_bv = _as_bv(_eval_operand(inst.rhs, env, self.fresh), bits)
        if rhs_c is None:
            simp_rhs = z3.simplify(rhs_bv)
            if z3.is_bv_value(simp_rhs):
                rhs_c = cast(z3.BitVecNumRef, simp_rhs).as_signed_long()
                if rhs_c <= 0:
                    acc.seen_paths += 1
                    acc.nonneg_all = False
                    acc.exact_all = False
                    acc.const_shift = None
                    acc.pow2_all = False
                    acc.select_divisor_nonzero_all = False
                    return

        z0 = z3.BitVecVal(0, bits)
        z1 = z3.BitVecVal(1, bits)
        if lhs_c is not None and rhs_c is not None:
            p_nonneg = True
        elif rhs_c is not None:
            p_nonneg = self._check_entails(pc, cast(z3.BoolRef, lhs_bv >= z0))
        elif lhs_c is not None:
            p_nonneg = self._check_entails(pc, cast(z3.BoolRef, rhs_bv > z0))
        else:
            p_nonneg = self._check_entails(pc, cast(z3.BoolRef, z3.And(lhs_bv >= z0, rhs_bv > z0)))

        if not p_nonneg:
            acc.seen_paths += 1
            acc.nonneg_all = False
            acc.exact_all = False
            acc.const_shift = None
            acc.pow2_all = False
            acc.select_divisor_nonzero_all = False
            return

        p_const_shift: int | None = None
        if rhs_c is not None:
            if (rhs_c & (rhs_c - 1)) == 0:
                p_const_shift = rhs_c.bit_length() - 1
                p_pow2 = True
            else:
                p_pow2 = False
        else:
            need_pow2 = acc.pow2_all or acc.const_shift is not None
            p_pow2 = (
                self._check_entails(pc, cast(z3.BoolRef, (rhs_bv & (rhs_bv - z1)) == z0))
                if need_pow2
                else False
            )
            if p_pow2 and acc.const_shift is not None:
                for cand in sorted(_collect_pow2_eq_candidates(pc, bits)):
                    if self._check_entails(
                        pc, cast(z3.BoolRef, rhs_bv == z3.BitVecVal(cand, bits))
                    ):
                        p_const_shift = cand.bit_length() - 1
                        break

        if op_lit != "sdiv" or not acc.exact_all:
            p_exact = False
        elif lhs_c is not None and rhs_c is not None:
            p_exact = (lhs_c % rhs_c) == 0
        elif p_const_shift == 0:
            p_exact = True
        elif p_const_shift is not None:
            mask = z3.BitVecVal((1 << p_const_shift) - 1, bits)
            p_exact = self._check_entails(pc, cast(z3.BoolRef, (lhs_bv & mask) == z0))
        else:
            p_exact = self._check_entails(pc, cast(z3.BoolRef, z3.SRem(lhs_bv, rhs_bv) == z0))

        raw_d_op = (
            self._fn_select_nonzero_guard.get(inst.rhs.var) if inst.rhs.var is not None else None
        )
        if raw_d_op is not None and acc.select_divisor_nonzero_all:
            raw_d_bv = _as_bv(_eval_operand(raw_d_op, env, self.fresh), bits)
            p_sel_nonzero = self._check_entails(pc, cast(z3.BoolRef, raw_d_bv != z0))
        else:
            p_sel_nonzero = False

        acc.seen_paths += 1
        acc.nonneg_all = acc.nonneg_all and p_nonneg
        acc.exact_all = (op_lit == "sdiv") and acc.exact_all and p_exact
        if acc.const_shift == "UNSET":
            acc.const_shift = p_const_shift
        elif acc.const_shift != p_const_shift:
            acc.const_shift = None
        acc.pow2_all = acc.pow2_all and p_pow2
        acc.select_divisor_nonzero_all = acc.select_divisor_nonzero_all and p_sel_nonzero

    def _observe_branch(
        self,
        term: CondBrTerm,
        cond_b: z3.BoolRef,
        pc: list[z3.BoolRef],
        loops: dict[str, _NaturalLoop],
        block_label: str,
    ) -> None:
        """Record whether a non-loop-header `CondBrTerm` is provably constant on this path."""
        if not (
            self.collect_facts
            and self._fn_has_any_contracts
            and term.ir_line > 0
            and not term.cond.is_const
        ):
            return
        if block_label in loops:
            return
        if self._fn_branch_states.get(term.ir_line) == "BOTH":
            return

        if self._check_entails(pc, cond_b):
            obs: bool | Literal["BOTH"] = True
        elif self._check_entails(pc, cast(z3.BoolRef, z3.Not(cond_b))):
            obs = False
        else:
            obs = "BOTH"

        prev = self._fn_branch_states.get(term.ir_line)
        if prev is None:
            self._fn_branch_states[term.ir_line] = obs
        elif prev != obs:
            self._fn_branch_states[term.ir_line] = "BOTH"

    def _record_site_obligation(
        self,
        site_key: tuple[str, tuple[object, ...]],
        ob: ObligationResult,
    ) -> ObligationResult:
        severity = {"PROVEN": 0, "UNKNOWN": 1, "FAILED": 2}
        existing_idx = self._obligation_sites.get(site_key)
        if existing_idx is None:
            self._obligation_sites[site_key] = len(self.report.obligations)
            self.report.obligations.append(ob)
            return ob
        prev_ob = self.report.obligations[existing_idx]
        if severity[ob.status] > severity[prev_ob.status]:
            self.report.obligations[existing_idx] = ob
            return ob
        return prev_ob

    def _prove_bank_conflict_free(
        self,
        *,
        fn: VIRFunction,
        inst: PtrContractInst,
        addr_expr: z3.BitVecRef,
        cur_env: _SymbolicEnv,
        cur_pc: list[z3.BoolRef],
        detail_suffix: str = "",
    ) -> ObligationResult:
        """Prove 2-thread shared-memory bank-conflict freedom via QF_BV Z3 query."""
        fn_disp = _user_fn_display_name(fn.display_name)
        loc = self._norm_loc(inst.loc)
        site_key = (fn.name, ("inst", id(inst)))
        detail = f"`{_ptr_contract_label(inst)}` shared-memory bank-conflict check{detail_suffix}"

        # Identify the thread-ID variable (`tid.x` hardware sreg or explicit `mark_divergent`).
        tid_val: Z3Val | None = cur_env.values.get("__gpu_sreg__:llvm.nvvm.read.ptx.sreg.tid.x")
        if tid_val is None:
            tid_val = cur_env.values.get("__gpu_sreg__:llvm.amdgcn.workitem.id.x")
        if tid_val is None and cur_env.divergent_tid_vals:
            cand = cur_env.divergent_tid_vals[0]
            if z3.is_const(cand) and cand.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                tid_val = cand
            else:
                consts = _collect_z3_uninterpreted_consts(cand)
                if len(consts) == 1 and z3.is_bv(consts[0]):
                    tid_val = cast(z3.BitVecRef, consts[0])

        if tid_val is None or not z3.is_bv(tid_val):
            ob = ObligationResult(
                kind="prove",
                function=fn_disp,
                loc=loc,
                status="UNKNOWN",
                detail=detail,
                unknown_reason="missing_thread_id",
                hint=(
                    "No GPU `thread_idx.x` (or `mover.mark_divergent(tid)` / "
                    "`mover.gpu_launch_bounds(...)`) variable found in scope for "
                    "`prove_bank_conflict_free`."
                ),
            )
            self._record_site_obligation(site_key, ob)
            return ob

        tid_sym = cast(z3.BitVecRef, tid_val)

        # Fail closed if `addr_expr` also depends on `tid.y` / `tid.z` (2D/3D warp lane
        # linearization requires known `bdim.x`, which is outside the 1D `tid.x` model).
        addr_const_ids = {c.get_id() for c in _collect_z3_uninterpreted_consts(addr_expr)}
        for extra_sreg in (
            "__gpu_sreg__:llvm.nvvm.read.ptx.sreg.tid.y",
            "__gpu_sreg__:llvm.nvvm.read.ptx.sreg.tid.z",
            "__gpu_sreg__:llvm.amdgcn.workitem.id.y",
            "__gpu_sreg__:llvm.amdgcn.workitem.id.z",
        ):
            extra_v = cur_env.values.get(extra_sreg)
            if extra_v is not None and extra_v.get_id() in addr_const_ids:
                ob = ObligationResult(
                    kind="prove",
                    function=fn_disp,
                    loc=loc,
                    status="UNKNOWN",
                    detail=detail,
                    unknown_reason="multidim_tid_unsupported",
                    hint=(
                        "Address depends on multi-dimensional `thread_idx.y`/`thread_idx.z`; "
                        "`prove_bank_conflict_free` currently verifies 1D `thread_idx.x` warps."
                    ),
                )
                self._record_site_obligation(site_key, ob)
                return ob

        access_bytes = max(1, inst.access_bytes)
        num_banks = max(1, inst.num_banks)
        warp_size = max(1, inst.warp_size)
        group_size = min(warp_size, max(1, (num_banks * 4) // access_bytes))
        words = max(1, (access_bytes + 3) // 4)

        tid_bits = tid_sym.size()
        tid1 = self.fresh.bv(tid_bits, tag="bcf_tid1")
        tid2 = self.fresh.bv(tid_bits, tag="bcf_tid2")

        addr1 = cast(z3.BitVecRef, z3.substitute(addr_expr, (tid_sym, tid1)))
        addr2 = cast(z3.BitVecRef, z3.substitute(addr_expr, (tid_sym, tid2)))
        pc1 = [cast(z3.BoolRef, z3.substitute(c, (tid_sym, tid1))) for c in cur_pc]
        pc2 = [cast(z3.BoolRef, z3.substitute(c, (tid_sym, tid2))) for c in cur_pc]

        solver = z3.Solver()
        solver.set("timeout", self.timeout_ms)
        if pc1:
            solver.add(*pc1)
        if pc2:
            solver.add(*pc2)

        solver.add(z3.ULT(tid1, tid2))
        if group_size > 1 and (group_size & (group_size - 1)) == 0:
            g_shift = group_size.bit_length() - 1
            solver.add(z3.LShR(tid1, g_shift) == z3.LShR(tid2, g_shift))
        else:
            gs_bv = z3.BitVecVal(group_size, tid_bits)
            solver.add(z3.UDiv(tid1, gs_bv) == z3.UDiv(tid2, gs_bv))

        b1_base = z3.LShR(addr1, 2)
        b2_base = z3.LShR(addr2, 2)
        bank_sym = self.fresh.bv(64, tag="bcf_bank")
        is_pow2_banks = (num_banks & (num_banks - 1)) == 0
        if is_pow2_banks:
            bank_mask = z3.BitVecVal(num_banks - 1, 64)
            t1_banks = [
                ((b1_base + z3.BitVecVal(w, 64)) & bank_mask) == bank_sym for w in range(words)
            ]
            t2_banks = [
                ((b2_base + z3.BitVecVal(w, 64)) & bank_mask) == bank_sym for w in range(words)
            ]
            if access_bytes > 1:
                b1_end = z3.LShR(addr1 + z3.BitVecVal(access_bytes - 1, 64), 2)
                b2_end = z3.LShR(addr2 + z3.BitVecVal(access_bytes - 1, 64), 2)
                t1_banks.append((b1_end & bank_mask) == bank_sym)
                t2_banks.append((b2_end & bank_mask) == bank_sym)
        else:
            nb_bv = z3.BitVecVal(num_banks, 64)
            t1_banks = [
                z3.URem(b1_base + z3.BitVecVal(w, 64), nb_bv) == bank_sym for w in range(words)
            ]
            t2_banks = [
                z3.URem(b2_base + z3.BitVecVal(w, 64), nb_bv) == bank_sym for w in range(words)
            ]
            if access_bytes > 1:
                b1_end = z3.LShR(addr1 + z3.BitVecVal(access_bytes - 1, 64), 2)
                b2_end = z3.LShR(addr2 + z3.BitVecVal(access_bytes - 1, 64), 2)
                t1_banks.append(z3.URem(b1_end, nb_bv) == bank_sym)
                t2_banks.append(z3.URem(b2_end, nb_bv) == bank_sym)

        solver.add(z3.Or(*t1_banks) if len(t1_banks) > 1 else t1_banks[0])
        solver.add(z3.Or(*t2_banks) if len(t2_banks) > 1 else t2_banks[0])

        res = solver.check()
        if res == z3.unsat:
            ob = ObligationResult(
                kind="prove",
                function=fn_disp,
                loc=loc,
                status="PROVEN",
                detail=detail,
            )
            self._record_site_obligation(site_key, ob)
            return ob

        if res == z3.sat:
            model = solver.model()
            v1_eval = model.eval(tid1, model_completion=True)
            v2_eval = model.eval(tid2, model_completion=True)
            b_eval = model.eval(bank_sym, model_completion=True)
            v1 = v1_eval.as_long() if isinstance(v1_eval, z3.BitVecNumRef) else 0
            v2 = v2_eval.as_long() if isinstance(v2_eval, z3.BitVecNumRef) else 1
            b_val = b_eval.as_long() if isinstance(b_eval, z3.BitVecNumRef) else 0
            ce = {"tid1": v1, "tid2": v2, "bank": b_val}
            ob = ObligationResult(
                kind="prove",
                function=fn_disp,
                loc=loc,
                status="FAILED",
                detail=detail,
                counterexample=ce,
                hint=(
                    f"Threads tid1={v1} and tid2={v2} in the same {group_size}-thread "
                    f"transaction group collide on shared-memory bank {b_val}. "
                    "Add row padding (+1 element) or XOR bank swizzling (e.g. `c ^ (tid & 7)`)."
                ),
                candidate_preconditions=build_candidate_preconditions(
                    status="FAILED",
                    kind="prove",
                    detail=detail,
                    counterexample=ce,
                    source_snippet=read_source_line(loc),
                ),
            )
            self._record_site_obligation(site_key, ob)
            return ob

        ob = ObligationResult(
            kind="prove",
            function=fn_disp,
            loc=loc,
            status="UNKNOWN",
            detail=detail,
            unknown_reason="solver_timeout",
            hint=build_obligation_hint(
                status="UNKNOWN",
                kind="prove",
                detail=detail,
                counterexample={},
                unknown_reason="solver_timeout",
            ),
            candidate_preconditions=build_candidate_preconditions(
                status="UNKNOWN",
                kind="prove",
                detail=detail,
                counterexample={},
                unknown_reason="solver_timeout",
                source_snippet=read_source_line(loc),
            ),
        )
        self._record_site_obligation(site_key, ob)
        return ob

    def _prove_mma_fragment_layout(
        self,
        *,
        fn: VIRFunction,
        inst: PtrContractInst,
        cur_env: _SymbolicEnv,
        cur_pc: list[z3.BoolRef],
        detail_suffix: str = "",
    ) -> ObligationResult:
        """Prove MMA fragment `(lane_id, reg_idx) -> (row, col)` against NVIDIA PTX ISA spec."""
        fn_disp = _user_fn_display_name(fn.display_name)
        loc = self._norm_loc(inst.loc)
        site_key = (fn.name, ("inst", id(inst)))
        parts = inst.reason.split("__", 1)
        shape = parts[0] if len(parts) == 2 else inst.reason
        operand = parts[1] if len(parts) == 2 else ""
        detail = (
            f'`mover.prove_mma_fragment_layout["{shape}", "{operand}"](...)` '
            f"PTX ISA fragment layout check{detail_suffix}"
        )

        assert inst.ptr_b is not None and inst.len_a is not None and inst.len_b is not None
        lane_bv = _as_bv(_eval_operand(inst.ptr_a, cur_env, self.fresh), 64)
        reg_bv = _as_bv(_eval_operand(inst.ptr_b, cur_env, self.fresh), 64)
        row_bv = _as_bv(_eval_operand(inst.len_a, cur_env, self.fresh), 64)
        col_bv = _as_bv(_eval_operand(inst.len_b, cur_env, self.fresh), 64)

        spec = _mma_expected_coords(shape, operand, lane_bv, reg_bv)
        if spec is None:
            ob = ObligationResult(
                kind="prove",
                function=fn_disp,
                loc=loc,
                status="FAILED",
                detail=f"{detail} (unsupported MMA shape/operand)",
                hint=(
                    "Supported MMA shapes: `m16n8k16_bf16`, `m16n8k16_f16`, `m16n8k8_f16` "
                    "with operands `A`, `B`, `C`, or `D`."
                ),
            )
            self._record_site_obligation(site_key, ob)
            return ob

        max_reg, exp_row, exp_col = spec
        zero64 = z3.BitVecVal(0, 64)
        goal = z3.And(
            lane_bv >= zero64,
            lane_bv < z3.BitVecVal(32, 64),
            reg_bv >= zero64,
            reg_bv < z3.BitVecVal(max_reg, 64),
            row_bv == exp_row,
            col_bv == exp_col,
        )

        solver = z3.SolverFor("QF_BV")
        solver.set("timeout", self.timeout_ms)
        solver.add(*cur_pc)
        solver.add(z3.Not(goal))
        res = solver.check()

        if res == z3.unsat:
            ob = ObligationResult(
                kind="prove",
                function=fn_disp,
                loc=loc,
                status="PROVEN",
                detail=detail,
            )
            self._record_site_obligation(site_key, ob)
            return ob

        if res == z3.sat:
            model = solver.model()

            def _eval_s64(expr: z3.BitVecRef) -> int:
                val = model.eval(expr, model_completion=True)
                return val.as_signed_long() if isinstance(val, z3.BitVecNumRef) else 0

            lane_v = _eval_s64(lane_bv)
            reg_v = _eval_s64(reg_bv)
            got_row = _eval_s64(row_bv)
            got_col = _eval_s64(col_bv)
            exp_row_v = _eval_s64(exp_row)
            exp_col_v = _eval_s64(exp_col)
            ce = {
                "lane_id": lane_v,
                "reg_idx": reg_v,
                "got_row": got_row,
                "got_col": got_col,
                "expected_row": exp_row_v,
                "expected_col": exp_col_v,
            }
            ob = ObligationResult(
                kind="prove",
                function=fn_disp,
                loc=loc,
                status="FAILED",
                detail=detail,
                counterexample=ce,
                hint=(
                    f"MMA fragment `{shape}` operand `{operand}` mismatch for "
                    f"lane_id={lane_v}, reg_idx={reg_v}: got ({got_row}, {got_col}), "
                    f"expected ({exp_row_v}, {exp_col_v})."
                ),
            )
            self._record_site_obligation(site_key, ob)
            return ob

        ob = ObligationResult(
            kind="prove",
            function=fn_disp,
            loc=loc,
            status="UNKNOWN",
            detail=detail,
            unknown_reason="solver_timeout",
        )
        self._record_site_obligation(site_key, ob)
        return ob

    def _prove_race_free(
        self,
        *,
        fn: VIRFunction,
        inst: PtrContractInst,
        inst_phases: dict[int, int],
        loops: dict[str, _NaturalLoop],
        dead_blocks: set[str],
        fn_obs: list[ObligationResult] | None = None,
    ) -> ObligationResult:
        """Prove CTA-wide shared-memory data-race freedom across barrier-delimited phases."""
        fn_disp = _user_fn_display_name(fn.display_name)
        loc = self._norm_loc(inst.loc)
        site_key = (fn.name, ("inst", id(inst)))
        detail = "`mover.prove_race_free()` shared-memory data-race check"

        # Bug 3: Fail closed if CFG has unparsed reachable terminators, path budget
        # truncation, or unsupported loops that may hide shared-memory accesses.
        has_incomplete_paths = (
            _has_unparsed_reachable_terminator(fn)
            or self._fn_facts_truncated
            or any(
                ob.kind in ("loop_unsupported", "path_budget_exceeded")
                or ob.unknown_reason in ("loop_unsupported", "path_budget_exceeded", "path_limit")
                for ob in (fn_obs or ())
            )
        )
        if has_incomplete_paths:
            ob = ObligationResult(
                kind="prove",
                function=fn_disp,
                loc=loc,
                status="UNKNOWN",
                detail=detail,
                unknown_reason="incomplete_cfg_or_paths",
                hint=(
                    "Function has an unparsed reachable terminator, unsupported loop, "
                    "or exceeded path budget; `prove_race_free()` fails closed."
                ),
            )
            self._record_site_obligation(site_key, ob)
            return ob

        # Bug 2: Fail closed if any reachable non-dead block contains an unsupported
        # shared-memory operation (memset/memcpy/memmove on addrspace(3), non-pure
        # call taking an smem pointer, or inline asm touching shared memory).
        bmap = fn.block_map()
        reachable_labels: set[str] = set()
        if fn.blocks:
            wl = [fn.blocks[0].label]
            while wl:
                lbl = wl.pop()
                if lbl in reachable_labels or lbl in dead_blocks:
                    continue
                reachable_labels.add(lbl)
                rblk = bmap.get(lbl)
                if rblk is None:
                    continue
                for succ in _cfg_succs(rblk):
                    if succ not in reachable_labels and succ not in dead_blocks:
                        wl.append(succ)

        def _is_smem_op(op: Operand) -> bool:
            if "addrspace(3)" in op.ty.raw:
                return True
            return op.var is not None and (
                op.var in self._fn_smem_ssa_vars
                or normalize_local_ssa_name(op.var) in self._fn_smem_ssa_vars
            )

        def _is_safe_race_free_call(call_inst: CallInst) -> bool:
            c = call_inst.callee
            return (
                is_cta_barrier_inst(call_inst)
                or c.startswith(
                    (
                        "__mover_",
                        "llvm.nvvm.bar.warp.sync",
                        "llvm.amdgcn.wave.barrier",
                        "llvm.nvvm.read.ptx.sreg.",
                        "llvm.amdgcn.workitem.id.",
                        "llvm.amdgcn.workgroup.id.",
                        "llvm.lifetime.",
                        "llvm.dbg.",
                        "llvm.assume",
                        "llvm.invariant.",
                        "llvm.prefetch",
                    )
                )
                or c.startswith(_PURE_LLVM_INTRINSIC_PREFIXES)
            )

        def _callee_may_touch_smem(start_callee: str) -> bool:
            visited: set[str] = set()
            work: list[str] = [start_callee]
            while work:
                cname = work.pop()
                if cname in visited:
                    continue
                visited.add(cname)
                cfn = self.module.functions.get(cname)
                if cfn is None:
                    if not cname.startswith("llvm.") and self.module.shared_globals:
                        return True
                    continue
                if self._fn_uses_addrspace3(cfn)[0]:
                    return True
                for cblk in cfn.blocks:
                    for cinst in cblk.instructions:
                        if isinstance(cinst, CallInst) and not _is_safe_race_free_call(cinst):
                            cc = cinst.callee
                            if cc not in visited:
                                work.append(cc)
            return False

        for blk in fn.blocks:
            if blk.label not in reachable_labels:
                continue
            for b_inst in blk.instructions:
                unsupported_op: str | None = None
                if isinstance(b_inst, CallInst):
                    callee = b_inst.callee
                    has_smem_arg = any(_is_smem_op(a) for a in b_inst.args)
                    if callee.startswith(("llvm.memset", "llvm.memcpy", "llvm.memmove")):
                        if ".p3." in callee or callee.endswith(".p3") or has_smem_arg:
                            unsupported_op = f"call @{callee}"
                    elif not _is_safe_race_free_call(b_inst) and (
                        has_smem_arg or _callee_may_touch_smem(callee)
                    ):
                        unsupported_op = f"call @{callee}"
                elif isinstance(b_inst, UnknownInst):
                    raw = b_inst.raw
                    if (
                        " asm " in raw
                        and not is_cta_barrier_inst(b_inst)
                        and _INLINE_ASM_BARRIER_RE.search(raw) is None
                    ):
                        touches_smem = (
                            ".shared" in raw
                            or "addrspace(3)" in raw
                            or any(
                                tok in self._fn_smem_ssa_vars
                                or normalize_local_ssa_name(tok) in self._fn_smem_ssa_vars
                                for tok in re.findall(r"[%@][A-Za-z0-9_.$]+", raw)
                            )
                        )
                        if touches_smem:
                            unsupported_op = "inline asm touching shared memory"
                if unsupported_op is not None:
                    ob = ObligationResult(
                        kind="prove",
                        function=fn_disp,
                        loc=loc,
                        status="UNKNOWN",
                        detail=detail,
                        unknown_reason="unsupported_smem_op",
                        hint=(
                            f"Unsupported shared-memory operation ({unsupported_op}) "
                            "in reachable block; `prove_race_free()` fails closed."
                        ),
                    )
                    self._record_site_obligation(site_key, ob)
                    return ob

        by_phase: dict[int, list[_SmemAccess]] = {}
        for acc in self._fn_smem_accesses:
            pid = inst_phases.get(id(acc.inst))
            if pid is None:
                continue
            by_phase.setdefault(pid, []).append(acc)

        has_any_write = any(acc.rw == "W" for accs in by_phase.values() for acc in accs)
        if not has_any_write:
            ob = ObligationResult(
                kind="prove",
                function=fn_disp,
                loc=loc,
                status="PROVEN",
                detail=detail,
            )
            self._record_site_obligation(site_key, ob)
            return ob

        # Identify natural loops with a barrier-free cycle from header back to header
        # (no uniform CTA barrier separating iterations) as well as loops with a
        # mid-loop barrier and no trailing barrier whose backedge merges post-barrier
        # tail (iter i) and pre-barrier head (iter i+1) into the same phase.
        barrierless_phi_syms_map: dict[int, z3.ExprRef] = {}
        cross_iter_loop_phis: list[tuple[list[z3.ExprRef], dict[int, int]]] = []
        if loops and self._fn_loop_phi_syms:
            _, cta_div_blocks = _compute_divergence_sets(
                fn, warp_level=False, dead_blocks=dead_blocks
            )
            for hdr, loop in loops.items():
                loop_syms = self._fn_loop_phi_syms.get(hdr)
                if not loop_syms:
                    continue
                # Check if there is a barrier-free path from loop.header back to loop.header.
                visited_blks: set[str] = set()
                work_blks: list[str] = [hdr]
                has_barrier_free_cycle = False
                while work_blks and not has_barrier_free_cycle:
                    lbl = work_blks.pop()
                    if lbl in visited_blks or lbl in dead_blocks:
                        continue
                    visited_blks.add(lbl)
                    blk = bmap.get(lbl)
                    if blk is None:
                        continue
                    if lbl not in cta_div_blocks and any(
                        is_cta_barrier_inst(b_inst) for b_inst in blk.instructions
                    ):
                        continue
                    for succ in _cfg_succs(blk):
                        if succ in dead_blocks:
                            continue
                        if succ == hdr:
                            has_barrier_free_cycle = True
                            break
                        if succ in loop.body and succ not in visited_blks:
                            work_blks.append(succ)
                if has_barrier_free_cycle:
                    barrierless_phi_syms_map.update(loop_syms)
                else:
                    # Bug 1: If a loop has a mid-loop barrier and no trailing barrier,
                    # pairs (a, b) from different intra-iteration segments merged across
                    # this loop's backedge execute in different iterations (i vs i+1)
                    # and must freshen this loop's PHI symbols independently.
                    backedges = {
                        (u, hdr)
                        for u in loop.body
                        if u not in dead_blocks
                        and (ublk := bmap.get(u)) is not None
                        and hdr in _cfg_succs(ublk)
                    }
                    if backedges:
                        no_be_map = extract_barrier_phases(
                            fn, dead_blocks=dead_blocks, skip_edges=backedges
                        )
                        no_be_inst_phases: dict[int, int] = {}
                        for blk in fn.blocks:
                            if blk.label in dead_blocks:
                                continue
                            for i_idx, b_inst in enumerate(blk.instructions):
                                no_be_pid = no_be_map.get((blk.label, i_idx))
                                if no_be_pid is not None:
                                    no_be_inst_phases[id(b_inst)] = no_be_pid
                        cross_iter_loop_phis.append((list(loop_syms.values()), no_be_inst_phases))
        barrierless_phi_syms = list(barrierless_phi_syms_map.values())

        # Check all same-phase (W, W) and (R, W) pairs (including a == b for W).
        for pid, accs in sorted(by_phase.items()):
            n_acc = len(accs)
            for i in range(n_acc):
                a = accs[i]
                for j in range(i, n_acc):
                    b = accs[j]
                    if a.rw != "W" and b.rw != "W":
                        continue
                    tid_x_a = a.tid_sym if a.tid_sym is not None else b.tid_sym
                    tid_x_b = b.tid_sym if b.tid_sym is not None else a.tid_sym
                    tid_y_a = a.tid_y_sym if a.tid_y_sym is not None else b.tid_y_sym
                    tid_y_b = b.tid_y_sym if b.tid_y_sym is not None else a.tid_y_sym
                    tid_z_a = a.tid_z_sym if a.tid_z_sym is not None else b.tid_z_sym
                    tid_z_b = b.tid_z_sym if b.tid_z_sym is not None else a.tid_z_sym

                    subs1: list[tuple[z3.ExprRef, z3.ExprRef]] = []
                    subs2: list[tuple[z3.ExprRef, z3.ExprRef]] = []
                    tid_sym_ids: set[int] = set()
                    tid_axis_pairs: list[tuple[str, z3.BitVecRef, z3.BitVecRef]] = []
                    for axis_name, ta, tb in (
                        ("x", tid_x_a, tid_x_b),
                        ("y", tid_y_a, tid_y_b),
                        ("z", tid_z_a, tid_z_b),
                    ):
                        if ta is None or tb is None:
                            continue
                        t1_ax = z3.BitVec(f"race_tid1_{axis_name}_p{pid}_{i}_{j}", ta.size())
                        t2_ax = z3.BitVec(f"race_tid2_{axis_name}_p{pid}_{i}_{j}", tb.size())
                        subs1.append((ta, t1_ax))
                        subs2.append((tb, t2_ax))
                        tid_sym_ids.add(ta.get_id())
                        tid_sym_ids.add(tb.get_id())
                        cmp1, cmp2 = t1_ax, t2_ax
                        if cmp1.size() != cmp2.size():
                            max_bits = max(cmp1.size(), cmp2.size())
                            if cmp1.size() < max_bits:
                                cmp1 = z3.ZeroExt(max_bits - cmp1.size(), cmp1)
                            if cmp2.size() < max_bits:
                                cmp2 = z3.ZeroExt(max_bits - cmp2.size(), cmp2)
                        tid_axis_pairs.append((axis_name, cmp1, cmp2))

                    if not tid_axis_pairs:
                        ob = ObligationResult(
                            kind="prove",
                            function=fn_disp,
                            loc=loc,
                            status="UNKNOWN",
                            detail=detail,
                            unknown_reason="missing_thread_id",
                            hint=(
                                "No GPU `thread_idx.x` (or `mover.gpu_launch_bounds(...)`) "
                                "variable found in scope for `prove_race_free()`."
                            ),
                        )
                        self._record_site_obligation(site_key, ob)
                        return ob

                    pair_phi_syms_map: dict[int, z3.ExprRef] = {
                        s.get_id(): s for s in barrierless_phi_syms
                    }
                    for loop_phi_list, no_be_inst_phases in cross_iter_loop_phis:
                        if no_be_inst_phases.get(id(a.inst)) != no_be_inst_phases.get(id(b.inst)):
                            for s in loop_phi_list:
                                pair_phi_syms_map[s.get_id()] = s
                    pair_phi_syms = list(pair_phi_syms_map.values())

                    if pair_phi_syms:
                        a_const_ids = {
                            c.get_id()
                            for expr in (a.base, a.offset, *a.pc)
                            for c in _collect_z3_uninterpreted_consts(expr)
                        }
                        b_const_ids = {
                            c.get_id()
                            for expr in (b.base, b.offset, *b.pc)
                            for c in _collect_z3_uninterpreted_consts(expr)
                        }
                        for k_idx, phi_sym in enumerate(pair_phi_syms):
                            phi_id = phi_sym.get_id()
                            if phi_id in tid_sym_ids:
                                continue
                            if phi_id in a_const_ids:
                                subs1.append(
                                    (
                                        phi_sym,
                                        z3.Const(
                                            f"race_phi1_p{pid}_{i}_{j}_{k_idx}",
                                            phi_sym.sort(),
                                        ),
                                    )
                                )
                            if phi_id in b_const_ids:
                                subs2.append(
                                    (
                                        phi_sym,
                                        z3.Const(
                                            f"race_phi2_p{pid}_{i}_{j}_{k_idx}",
                                            phi_sym.sort(),
                                        ),
                                    )
                                )

                    base1 = cast(z3.BitVecRef, z3.substitute(a.base, *subs1))
                    off1 = cast(z3.BitVecRef, z3.substitute(a.offset, *subs1))
                    pc1 = [cast(z3.BoolRef, z3.substitute(c, *subs1)) for c in a.pc]

                    base2 = cast(z3.BitVecRef, z3.substitute(b.base, *subs2))
                    off2 = cast(z3.BitVecRef, z3.substitute(b.offset, *subs2))
                    pc2 = [cast(z3.BoolRef, z3.substitute(c, *subs2)) for c in b.pc]

                    a_sz = z3.BitVecVal(max(1, a.access_bytes), 64)
                    b_sz = z3.BitVecVal(max(1, b.access_bytes), 64)
                    end1 = off1 + a_sz
                    end2 = off2 + b_sz

                    solver = z3.SolverFor("QF_BV")
                    solver.set("timeout", self.timeout_ms)
                    solver.add(*pc1)
                    solver.add(*pc2)
                    if i == j:
                        # Strict lexicographic order over active (x, y, z) thread axes.
                        lex_disj: list[z3.BoolRef] = []
                        eq_prefix: list[z3.BoolRef] = []
                        for _, cmp1, cmp2 in reversed(tid_axis_pairs):
                            clause = (
                                z3.And(*eq_prefix, z3.ULT(cmp1, cmp2))
                                if eq_prefix
                                else z3.ULT(cmp1, cmp2)
                            )
                            lex_disj.append(clause)
                            eq_prefix.append(cmp1 == cmp2)
                        solver.add(lex_disj[0] if len(lex_disj) == 1 else z3.Or(*lex_disj))
                    else:
                        neq_clauses = [cmp1 != cmp2 for _, cmp1, cmp2 in tid_axis_pairs]
                        solver.add(neq_clauses[0] if len(neq_clauses) == 1 else z3.Or(*neq_clauses))
                    solver.add(base1 == base2)
                    # Non-wrapping 64-bit byte-interval overlap:
                    # [off1, off1 + a_sz) ∩ [off2, off2 + b_sz) != ∅
                    solver.add(z3.UGT(end1, off1), z3.UGT(end2, off2))
                    solver.add(z3.ULT(off1, end2), z3.ULT(off2, end1))

                    res = solver.check()
                    if res == z3.unsat:
                        continue
                    if res == z3.sat:
                        model = solver.model()
                        _, primary_t1, primary_t2 = tid_axis_pairs[0]
                        t1_eval = model.eval(primary_t1, model_completion=True)
                        t2_eval = model.eval(primary_t2, model_completion=True)
                        off_eval = model.eval(off1, model_completion=True)
                        v1 = t1_eval.as_long() if isinstance(t1_eval, z3.BitVecNumRef) else 0
                        v2 = t2_eval.as_long() if isinstance(t2_eval, z3.BitVecNumRef) else 1
                        off_v = off_eval.as_long() if isinstance(off_eval, z3.BitVecNumRef) else 0
                        race_kind = "WAW" if (a.rw == "W" and b.rw == "W") else "RAW/WAR"
                        ce: dict[str, int] = {"tid1": v1, "tid2": v2, "offset": off_v}
                        for ax_name, ax_t1, ax_t2 in tid_axis_pairs[1:]:
                            e1 = model.eval(ax_t1, model_completion=True)
                            e2 = model.eval(ax_t2, model_completion=True)
                            av1 = e1.as_long() if isinstance(e1, z3.BitVecNumRef) else 0
                            av2 = e2.as_long() if isinstance(e2, z3.BitVecNumRef) else 0
                            if av1 != 0 or av2 != 0:
                                ce[f"tid1_{ax_name}"] = av1
                                ce[f"tid2_{ax_name}"] = av2
                        ob = ObligationResult(
                            kind="prove",
                            function=fn_disp,
                            loc=loc,
                            status="FAILED",
                            detail=(
                                f"[ERROR: SHARED_MEM_RACE] {race_kind} shared-memory data race "
                                f"between threads tid1={v1} and tid2={v2} at byte offset {off_v} "
                                f"in barrier phase {pid}"
                            ),
                            counterexample=ce,
                            hint=(
                                f"Threads tid1={v1} and tid2={v2} concurrently access shared "
                                f"memory byte offset {off_v} without an intervening CTA "
                                "`barrier()` (if inside a loop, ensure a trailing `barrier()` "
                                "separates loop reads from the next iteration's writes)."
                            ),
                        )
                        self._record_site_obligation(site_key, ob)
                        return ob

                    ob = ObligationResult(
                        kind="prove",
                        function=fn_disp,
                        loc=loc,
                        status="UNKNOWN",
                        detail=detail,
                        unknown_reason="solver_timeout",
                    )
                    self._record_site_obligation(site_key, ob)
                    return ob

        ob = ObligationResult(
            kind="prove",
            function=fn_disp,
            loc=loc,
            status="PROVEN",
            detail=detail,
        )
        self._record_site_obligation(site_key, ob)
        return ob

    def _prove_obligation(
        self,
        *,
        kind: ObligationKind,
        fn: VIRFunction,
        loc: SourceLoc | None,
        detail: str,
        assumptions: list[z3.BoolRef],
        goal: z3.BoolRef,
        named_inputs: dict[str, Z3Val],
        site_id: tuple[object, ...],
        unsigned_inputs: set[str] | None = None,
        callee_name: str | None = None,
        callee_loc: SourceLoc | None = None,
    ) -> ObligationResult:
        site_key = (fn.name, site_id)
        existing_idx = self._obligation_sites.get(site_key)
        if existing_idx is not None and self.report.obligations[existing_idx].status == "FAILED":
            return self.report.obligations[existing_idx]

        fn_disp = _user_fn_display_name(fn.display_name)
        loc = self._norm_loc(loc)
        c_loc = self._norm_loc(callee_loc) if kind == "call_requires" else None
        c_snip = read_source_line(c_loc) if c_loc is not None else None
        explicit_u = unsigned_inputs or set()

        s = z3.Solver()
        s.set("timeout", min(self.timeout_ms, 500))
        for a in assumptions:
            s.add(a)
        s.add(z3.Not(goal))
        res = s.check()
        if res == z3.unsat:
            ob = ObligationResult(
                kind=kind, function=fn_disp, loc=loc, status="PROVEN", detail=detail
            )
        elif res == z3.sat:
            active_inputs = _filter_cone_of_influence(assumptions, goal, named_inputs)
            u_names = _infer_unsigned_narrow_inputs(assumptions, goal, active_inputs, explicit_u)
            raw_ce = _extract_bv_ce(s.model(), active_inputs, u_names)
            ce = _minimize_bv_counterexample(s, raw_ce, active_inputs, self.timeout_ms, u_names)
            hint = build_obligation_hint(
                status="FAILED",
                kind=kind,
                detail=detail,
                counterexample=ce,
                callee_name=callee_name,
                callee_snippet=c_snip,
            )
            ob = ObligationResult(
                kind=kind,
                function=fn_disp,
                loc=loc,
                status="FAILED",
                detail=detail,
                counterexample=ce,
                callee_loc=c_loc,
                callee_snippet=c_snip,
                unknown_reason=None,
                hint=hint,
                candidate_preconditions=build_candidate_preconditions(
                    status="FAILED",
                    kind=kind,
                    detail=detail,
                    counterexample=ce,
                    callee_name=callee_name,
                    callee_snippet=c_snip,
                    source_snippet=read_source_line(loc),
                ),
            )
        else:
            # Stage 2: Sound overflow-guarded Int fallback for nonlinear 64-bit index math!
            active_inputs = _filter_cone_of_influence(assumptions, goal, named_inputs)
            u_names = _infer_unsigned_narrow_inputs(assumptions, goal, active_inputs, explicit_u)
            hybrid_ce: dict[str, int] = {}
            hybrid_status, hybrid_reason = try_prove_bv_via_guarded_int_detailed(
                assumptions,
                goal,
                active_inputs,
                timeout_ms=self.timeout_ms,
                counterexample_out=hybrid_ce,
                unsigned_inputs=u_names,
            )
            if hybrid_status == "PROVEN":
                ob = ObligationResult(
                    kind=kind, function=fn_disp, loc=loc, status="PROVEN", detail=detail
                )
            elif hybrid_status == "FAILED":
                hint = build_obligation_hint(
                    status="FAILED",
                    kind=kind,
                    detail=detail,
                    counterexample=hybrid_ce,
                    callee_name=callee_name,
                    callee_snippet=c_snip,
                )
                ob = ObligationResult(
                    kind=kind,
                    function=fn_disp,
                    loc=loc,
                    status="FAILED",
                    detail=detail,
                    counterexample=hybrid_ce,
                    callee_loc=c_loc,
                    callee_snippet=c_snip,
                    unknown_reason=None,
                    hint=hint,
                    candidate_preconditions=build_candidate_preconditions(
                        status="FAILED",
                        kind=kind,
                        detail=detail,
                        counterexample=hybrid_ce,
                        callee_name=callee_name,
                        callee_snippet=c_snip,
                        source_snippet=read_source_line(loc),
                    ),
                )
            else:
                reason = hybrid_reason or "solver_timeout"
                hint = build_obligation_hint(
                    status="UNKNOWN",
                    kind=kind,
                    detail=detail,
                    counterexample={},
                    unknown_reason=reason,
                    callee_name=callee_name,
                    callee_snippet=c_snip,
                )
                ob = ObligationResult(
                    kind=kind,
                    function=fn_disp,
                    loc=loc,
                    status="UNKNOWN",
                    detail=f"{detail} ({reason})",
                    callee_loc=c_loc,
                    callee_snippet=c_snip,
                    unknown_reason=reason,
                    hint=hint,
                    candidate_preconditions=build_candidate_preconditions(
                        status="UNKNOWN",
                        kind=kind,
                        detail=detail,
                        counterexample={},
                        unknown_reason=reason,
                        callee_name=callee_name,
                        callee_snippet=c_snip,
                        source_snippet=read_source_line(loc),
                    ),
                )

        return self._record_site_obligation(site_key, ob)

    def _record_axiom(self, fn: VIRFunction, inst: ContractInst) -> None:
        fn_disp = _user_fn_display_name(fn.display_name)
        ax_loc = self._norm_loc(inst.loc)
        key = (fn_disp, ax_loc, inst.reason)
        if key not in self._seen_axioms:
            self._seen_axioms.add(key)
            self.report.axioms.append(AxiomRecord(function=fn_disp, loc=ax_loc, reason=inst.reason))

    # ------------------------------------------------------------------
    # Function Summary Extraction & Parameter Alignment
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_mangled_param_types(linkage_name: str) -> list[str]:
        """Extract top-level mangled Mojo parameter type strings from `linkage_name`."""
        open_idx = -1
        bdepth = 0
        for i, ch in enumerate(linkage_name):
            if ch == "[":
                bdepth += 1
            elif ch == "]":
                bdepth = max(0, bdepth - 1)
            elif ch == "(" and bdepth == 0:
                open_idx = i
                break
        if open_idx < 0:
            return []

        pdepth = 0
        sdepth = 0
        adepth = 0
        close_idx = -1
        for i in range(open_idx, len(linkage_name)):
            ch = linkage_name[i]
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
                if pdepth == 0:
                    close_idx = i
                    break
            elif ch == "[":
                sdepth += 1
            elif ch == "]":
                sdepth = max(0, sdepth - 1)
            elif ch == "<":
                adepth += 1
            elif ch == ">":
                adepth = max(0, adepth - 1)
        if close_idx < 0:
            return []

        inner = linkage_name[open_idx + 1 : close_idx].strip()
        if not inner:
            return []
        slots: list[str] = []
        pdepth = sdepth = adepth = cdepth = 0
        start = 0
        for i, ch in enumerate(inner):
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth = max(0, pdepth - 1)
            elif ch == "[":
                sdepth += 1
            elif ch == "]":
                sdepth = max(0, sdepth - 1)
            elif ch == "<":
                adepth += 1
            elif ch == ">":
                adepth = max(0, adepth - 1)
            elif ch == "{":
                cdepth += 1
            elif ch == "}":
                cdepth = max(0, cdepth - 1)
            elif ch == "," and pdepth == 0 and sdepth == 0 and adepth == 0 and cdepth == 0:
                slots.append(inner[start:i].strip())
                start = i + 1
        tail = inner[start:].strip()
        if tail:
            slots.append(tail)
        return slots

    @staticmethod
    def _is_unsigned_narrow_mangled(m_type: str) -> bool:
        return bool(re.search(r"DType\.uint(?:8|16|32)\b|::UInt(?:8|16|32)\b", m_type) is not None)

    @staticmethod
    def _mangled_type_matches_vir(m_type: str, vty: VIRType) -> bool:
        head = m_type.split("[", 1)[0]
        if head.endswith("::Span") or m_type.startswith("Span["):
            return _is_ptr_len_struct(vty)
        if head.endswith(("::Pointer", "::UnsafePointer")) or m_type.startswith(
            ("Pointer[", "UnsafePointer[")
        ):
            return vty.kind == "ptr"
        if head.endswith("::StaticTuple") or m_type.startswith("StaticTuple["):
            return vty.kind == "other"
        if head.endswith("::Bool") or m_type == "Bool":
            return vty.kind == "int" and vty.bits == 1
        if head.endswith("::SIMD") or m_type.startswith("SIMD["):
            if re.search(r"DType\.bool\b", m_type) and ", 1]" in m_type:
                return vty.kind == "int" and vty.bits == 1
            m_int = re.search(r"DType\.u?int(8|16|32|64)\b", m_type)
            if m_int and ", 1]" in m_type:
                bits = int(m_int.group(1))
                return vty.kind == "int" and vty.bits == bits
            if re.search(r"DType\.(?:u?int|index)\b", m_type) and ", 1]" in m_type:
                return vty.kind == "int" and vty.bits == 64
            return vty.kind == "other"
        return True

    def _align_mojo_params(
        self, fn: VIRFunction, norm_loc: SourceLoc | None
    ) -> tuple[list[str], set[str]]:
        """Align `fn.params` to Mojo source parameter names (handling `_REMOVED_ARG` DAE)
        and identify unsigned `< 64`-bit parameters (`UInt8`/`UInt16`/`UInt32`).
        """
        k_len = len(fn.params)
        if k_len == 0:
            return [], set()

        src_names = extract_mojo_param_names(norm_loc)
        mangled_slots = self._parse_mangled_param_types(fn.name)
        unsigned_names: set[str] = set()

        if len(src_names) == k_len:
            if len(mangled_slots) == k_len:
                for name, p, m_str in zip(src_names, fn.params, mangled_slots, strict=False):
                    if (
                        p.ty.kind == "int"
                        and 1 < p.ty.bits < 64
                        and self._is_unsigned_narrow_mangled(m_str)
                    ):
                        unsigned_names.add(name)
            return src_names, unsigned_names

        # Parameter count mismatch (e.g., Mojo `_REMOVED_ARG` dead-argument elimination).
        if len(src_names) > k_len:
            m_len = len(src_names)
            has_mangled = len(mangled_slots) == m_len
            body_idents = extract_mojo_fn_body_idents(norm_loc)

            # Detect per-parameter signed vs unsigned IR usage to disambiguate `Int32` vs `UInt32`.
            param_u_use: dict[str, bool] = {
                normalize_local_ssa_name(p.name): False for p in fn.params
            }
            param_s_use: dict[str, bool] = {
                normalize_local_ssa_name(p.name): False for p in fn.params
            }
            for blk in fn.blocks:
                for inst in blk.instructions:
                    if isinstance(inst, CastInst) and inst.val.var in param_u_use:
                        if inst.op == "zext":
                            param_u_use[inst.val.var] = True
                        elif inst.op == "sext":
                            param_s_use[inst.val.var] = True
                    elif isinstance(inst, ICmpInst):
                        for side in (inst.lhs, inst.rhs):
                            if side.var in param_u_use:
                                if inst.pred in ("ult", "ule", "ugt", "uge"):
                                    param_u_use[side.var] = True
                                elif inst.pred in ("slt", "sle", "sgt", "sge"):
                                    param_s_use[side.var] = True

            def _find_subseqs(
                *, require_body_ref: bool, strict_sign: bool
            ) -> list[tuple[int, ...]]:
                matches: list[tuple[int, ...]] = []

                def _rec(k_idx: int, min_j: int, cur: list[int]) -> None:
                    if len(matches) > 16:
                        return
                    if k_idx == k_len:
                        matches.append(tuple(cur))
                        return
                    p = fn.params[k_idx]
                    p_key = normalize_local_ssa_name(p.name)
                    rem = k_len - k_idx - 1
                    for j in range(min_j, m_len - rem):
                        sname = src_names[j]
                        if require_body_ref and body_idents and sname not in body_idents:
                            continue
                        if has_mangled:
                            mslot = mangled_slots[j]
                            if not self._mangled_type_matches_vir(mslot, p.ty):
                                continue
                            if strict_sign and p.ty.kind == "int" and 1 < p.ty.bits < 64:
                                is_u_slot = self._is_unsigned_narrow_mangled(mslot)
                                if param_u_use[p_key] and not param_s_use[p_key] and not is_u_slot:
                                    continue
                                if param_s_use[p_key] and not param_u_use[p_key] and is_u_slot:
                                    continue
                        cur.append(j)
                        _rec(k_idx + 1, j + 1, cur)
                        cur.pop()

                _rec(0, 0, [])
                return matches

            cands = _find_subseqs(require_body_ref=True, strict_sign=True)
            if not cands:
                cands = _find_subseqs(require_body_ref=True, strict_sign=False)
            if not cands and has_mangled:
                cands = _find_subseqs(require_body_ref=False, strict_sign=True)

            if cands and len(cands) <= 16:
                aligned: list[str] = []
                for k_idx, p in enumerate(fn.params):
                    j_vals = {seq[k_idx] for seq in cands}
                    if len(j_vals) == 1:
                        j_only = next(iter(j_vals))
                        fname = src_names[j_only]
                        aligned.append(fname)
                        if (
                            has_mangled
                            and p.ty.kind == "int"
                            and 1 < p.ty.bits < 64
                            and self._is_unsigned_narrow_mangled(mangled_slots[j_only])
                        ):
                            unsigned_names.add(fname)
                    else:
                        aligned.append(f"arg{k_idx}")
                return aligned, unsigned_names

        # Safe fallback: NEVER blindly shift `src_names[idx]` onto mismatched LLVM params!
        fallback = [f"arg{idx}" for idx in range(k_len)]
        if len(mangled_slots) == k_len:
            for name, p, m_str in zip(fallback, fn.params, mangled_slots, strict=False):
                if (
                    p.ty.kind == "int"
                    and 1 < p.ty.bits < 64
                    and self._is_unsigned_narrow_mangled(m_str)
                ):
                    unsigned_names.add(name)
        return fallback, unsigned_names

    def _fn_uses_addrspace3(self, fn: VIRFunction) -> tuple[bool, list[str]]:
        """Detect whether `fn` uses `ptr addrspace(3)` and return referenced shared globals."""
        uses_as3 = any("addrspace(3)" in p.ty.raw for p in fn.params)
        shared_set = self.module.shared_globals
        used_globals: list[str] = []
        seen_globals: set[str] = set()

        def _check_op(op: Operand | None, force_as3: bool = False) -> None:
            nonlocal uses_as3
            if op is None:
                return
            is_as3 = force_as3 or ("addrspace(3)" in op.ty.raw)
            if is_as3:
                uses_as3 = True
            if op.var and op.var.startswith("@") and (is_as3 or op.var in shared_set):
                uses_as3 = True
                if op.var not in seen_globals:
                    seen_globals.add(op.var)
                    used_globals.append(op.var)

        for blk in fn.blocks:
            for inst in blk.instructions:
                if isinstance(inst, GepInst):
                    _check_op(inst.base)
                elif isinstance(inst, CastInst):
                    if (
                        inst.src_ty.raw == "ptr addrspace(3)"
                        or inst.dst_ty.raw == "ptr addrspace(3)"
                    ):
                        uses_as3 = True
                    _check_op(inst.val, force_as3=(inst.src_ty.raw == "ptr addrspace(3)"))
                elif isinstance(inst, PtrContractInst):
                    _check_op(inst.ptr_a)
                    _check_op(inst.ptr_b)
                elif isinstance(inst, CallInst):
                    for arg in inst.args:
                        _check_op(arg)
                elif isinstance(inst, UnknownInst) and "addrspace(3)" in inst.raw:
                    uses_as3 = True
                    as3_g_re = r'ptr\s+addrspace\(3\)\s+(@(?:"[^"]*"|[A-Za-z0-9_.$-]+))'
                    for m_g in re.finditer(as3_g_re, inst.raw):
                        g_name = m_g.group(1)
                        if g_name not in seen_globals:
                            seen_globals.add(g_name)
                            used_globals.append(g_name)
        return uses_as3, used_globals

    def _initial_addrspace_constraints(
        self, fn: VIRFunction, env: _SymbolicEnv, used_shared_globals: list[str]
    ) -> list[z3.BoolRef]:
        """Build entry constraints for `ptr addrspace(3)` window alignment and disjointness."""
        pcs: list[z3.BoolRef] = []
        if env.smem_window_base is not None:
            # PTX `cvta.shared.u64` maps shared memory into a 4096-byte page-aligned generic window.
            pcs.append((env.smem_window_base & z3.BitVecVal(4095, 64)) == z3.BitVecVal(0, 64))

        as3_params: list[str] = []
        as1_params: list[str] = []
        for p in fn.params:
            if p.ty.kind != "ptr":
                continue
            p_key = normalize_local_ssa_name(p.name)
            if p.ty.raw == "ptr addrspace(3)":
                as3_params.append(p_key)
            elif p.ty.raw == "ptr addrspace(1)":
                as1_params.append(p_key)

        for p3 in as3_params:
            for p1 in as1_params:
                pcs.append(env.ptr_bases[p3] != env.ptr_bases[p1])

        for i_g, g_name in enumerate(used_shared_globals):
            g_align = self.module.global_aligns.get(g_name, 0)
            if g_align >= 2 and g_name in env.values:
                pcs.append(
                    (_as_bv(env.values[g_name], 64) & z3.BitVecVal(g_align - 1, 64))
                    == z3.BitVecVal(0, 64)
                )
            for p1 in as1_params:
                pcs.append(env.ptr_bases[g_name] != env.ptr_bases[p1])
            for g_other in used_shared_globals[i_g + 1 :]:
                if (
                    g_name not in self.module.external_shared_globals
                    and g_other not in self.module.external_shared_globals
                ):
                    pcs.append(env.ptr_bases[g_name] != env.ptr_bases[g_other])

        return pcs

    def _resolve_gpu_kernel_symbol_static(self, inst: CallInst) -> str | None:
        """Resolve a GPU kernel symbol statically from `_load_function` or `_enqueue_packed*`."""
        if _is_gpu_load_fn_call(inst.callee) and len(inst.args) >= 3:
            k_str = _extract_static_string_global(inst.args[2], self.module.global_strings)
            if k_str and k_str in self.module.functions:
                return k_str
        if _is_gpu_enqueue_call(inst.callee) and len(inst.args) >= 4:
            k_str = _extract_static_string_global(inst.args[3], self.module.global_strings)
            if k_str:
                if k_str in self.module.functions:
                    return k_str
                matches = [
                    kfn.name
                    for kfn in self.module.functions.values()
                    if kfn.is_gpu_kernel and kfn.display_name == k_str
                ]
                if len(matches) == 1:
                    return matches[0]
        return None

    def _initial_gpu_sreg_constraints(self, fn: VIRFunction, env: _SymbolicEnv) -> list[z3.BoolRef]:
        """Assert NVPTX/AMDGPU ISA sreg invariants on `ptx_kernel`/`amdgpu_kernel` (0 axioms)."""
        if not fn.is_gpu_kernel:
            return []
        used_callees: set[str] = set()
        for blk in fn.blocks:
            for inst in blk.instructions:
                if (
                    isinstance(inst, CallInst)
                    and not inst.args
                    and inst.callee.startswith(
                        (
                            "llvm.nvvm.read.ptx.sreg.",
                            "llvm.amdgcn.workitem.id.",
                            "llvm.amdgcn.workgroup.id.",
                        )
                    )
                ):
                    used_callees.add(inst.callee)
        if not used_callees:
            return []

        def _get_sreg(callee_name: str) -> z3.BitVecRef:
            sreg_key = f"__gpu_sreg__:{callee_name}"
            existing = env.values.get(sreg_key)
            if existing is not None and z3.is_bv(existing):
                return cast(z3.BitVecRef, existing)
            short = callee_name.rsplit(".sreg.", 1)[-1].rsplit(".amdgcn.", 1)[-1]
            sym = self.fresh.bv(32, tag=short.replace(".", "_"))
            env.values[sreg_key] = sym
            env.named_inputs[short] = sym
            return sym

        pcs: list[z3.BoolRef] = []
        used_ntid_syms: list[z3.BitVecRef] = []
        for axis in ("x", "y", "z"):
            tid_nv = f"llvm.nvvm.read.ptx.sreg.tid.{axis}"
            tid_amd = f"llvm.amdgcn.workitem.id.{axis}"
            ntid_nv = f"llvm.nvvm.read.ptx.sreg.ntid.{axis}"
            if tid_nv in used_callees or tid_amd in used_callees or ntid_nv in used_callees:
                ntid_sym = _get_sreg(ntid_nv)
                used_ntid_syms.append(ntid_sym)
                pcs.append(ntid_sym >= z3.BitVecVal(1, 32))
                pcs.append(ntid_sym <= z3.BitVecVal(1024, 32))
                if tid_nv in used_callees:
                    tid_sym = _get_sreg(tid_nv)
                    pcs.append(tid_sym >= z3.BitVecVal(0, 32))
                    pcs.append(tid_sym < ntid_sym)
                if tid_amd in used_callees:
                    tid_a_sym = _get_sreg(tid_amd)
                    pcs.append(tid_a_sym >= z3.BitVecVal(0, 32))
                    pcs.append(tid_a_sym < ntid_sym)

            ctaid_nv = f"llvm.nvvm.read.ptx.sreg.ctaid.{axis}"
            ctaid_amd = f"llvm.amdgcn.workgroup.id.{axis}"
            nctaid_nv = f"llvm.nvvm.read.ptx.sreg.nctaid.{axis}"
            if ctaid_nv in used_callees or ctaid_amd in used_callees or nctaid_nv in used_callees:
                nctaid_sym = _get_sreg(nctaid_nv)
                pcs.append(nctaid_sym >= z3.BitVecVal(1, 32))
                pcs.append(nctaid_sym <= z3.BitVecVal(2_147_483_647, 32))
                if ctaid_nv in used_callees:
                    ctaid_sym = _get_sreg(ctaid_nv)
                    pcs.append(ctaid_sym >= z3.BitVecVal(0, 32))
                    pcs.append(ctaid_sym < nctaid_sym)
                if ctaid_amd in used_callees:
                    ctaid_a_sym = _get_sreg(ctaid_amd)
                    pcs.append(ctaid_a_sym >= z3.BitVecVal(0, 32))
                    pcs.append(ctaid_a_sym < nctaid_sym)

        if len(used_ntid_syms) > 1:
            prod: z3.BitVecRef = z3.ZeroExt(32, used_ntid_syms[0])
            for ns in used_ntid_syms[1:]:
                prod = prod * z3.ZeroExt(32, ns)
            pcs.append(prod <= z3.BitVecVal(1024, 64))

        if "llvm.nvvm.read.ptx.sreg.laneid" in used_callees:
            # PTX ISA §9.7.13: %laneid = linear_tid mod 32, where
            # linear_tid = tid.x + ntid.x * (tid.y + ntid.y * tid.z).
            tx = _get_sreg("llvm.nvvm.read.ptx.sreg.tid.x")
            nx = _get_sreg("llvm.nvvm.read.ptx.sreg.ntid.x")
            linear_tid: z3.BitVecRef = tx
            if (
                "llvm.nvvm.read.ptx.sreg.tid.y" in used_callees
                or "llvm.nvvm.read.ptx.sreg.tid.z" in used_callees
            ):
                ty = _get_sreg("llvm.nvvm.read.ptx.sreg.tid.y")
                if "llvm.nvvm.read.ptx.sreg.tid.z" in used_callees:
                    ny = _get_sreg("llvm.nvvm.read.ptx.sreg.ntid.y")
                    tz = _get_sreg("llvm.nvvm.read.ptx.sreg.tid.z")
                    linear_tid = tx + nx * (ty + ny * tz)
                else:
                    linear_tid = tx + nx * ty
            lane_expr = linear_tid & z3.BitVecVal(31, 32)
            env.values["__gpu_sreg__:llvm.nvvm.read.ptx.sreg.laneid"] = lane_expr
            env.named_inputs["laneid"] = lane_expr
        return pcs

    def _make_initial_env(
        self, fn: VIRFunction, tag_prefix: str = "arg"
    ) -> tuple[_SymbolicEnv, list[Z3Val]]:
        values: dict[str, Z3Val] = {}
        named_inputs: dict[str, Z3Val] = {}
        ptr_bases: dict[str, z3.BitVecRef] = {}
        ptr_offsets: dict[str, z3.BitVecRef] = {}
        ptr_root_addrs: dict[str, z3.BitVecRef] = {}
        param_display_names: dict[str, tuple[str, VIRType]] = {}
        param_syms: list[Z3Val] = []
        aligned_names, unsigned_inputs = self._align_mojo_params(fn, self._norm_loc(fn.loc))
        for idx, p in enumerate(fn.params):
            p_key = normalize_local_ssa_name(p.name)
            sym = self.fresh.for_type(p.ty, tag=f"{tag_prefix}{idx}")
            values[p_key] = sym
            param_syms.append(sym)
            friendly = aligned_names[idx] if idx < len(aligned_names) else f"arg{idx}"
            param_display_names[p_key] = (friendly, p.ty)
            if p.ty.kind == "int":
                named_inputs[friendly] = sym
            elif p.ty.kind == "ptr":
                ptr_bases[p_key] = self.fresh.bv(64, tag=f"{tag_prefix}_base{idx}")
                ptr_offsets[p_key] = self.fresh.bv(64, tag=f"{tag_prefix}_off{idx}")
                ptr_root_addrs[p_key] = _as_bv(sym, 64)
                named_inputs[f"addr({friendly})"] = sym

        uses_as3, used_shared_globals = self._fn_uses_addrspace3(fn)
        smem_window_base = self.fresh.bv(64, tag=f"{tag_prefix}_smem_win") if uses_as3 else None
        for g_idx, g_name in enumerate(used_shared_globals):
            g_addr = self.fresh.bv(64, tag=f"{tag_prefix}_smem_g{g_idx}")
            values[g_name] = g_addr
            ptr_bases[g_name] = self.fresh.bv(64, tag=f"{tag_prefix}_smem_gbase{g_idx}")
            ptr_offsets[g_name] = z3.BitVecVal(0, 64)
            ptr_root_addrs[g_name] = g_addr

        return (
            _SymbolicEnv(
                values=values,
                struct_fields={},
                named_inputs=named_inputs,
                ptr_bases=ptr_bases,
                ptr_offsets=ptr_offsets,
                ptr_root_addrs=ptr_root_addrs,
                struct_ptr_bases={},
                param_display_names=param_display_names,
                unsigned_inputs=unsigned_inputs,
                smem_window_base=smem_window_base,
                alloc_ptr_bases=list(ptr_bases.values()),
            ),
            param_syms,
        )

    def _build_summary(self, fn: VIRFunction) -> _FunctionSummary:
        loops = _find_natural_loops(fn)
        env, param_syms = self._make_initial_env(fn, tag_prefix="sum")
        param_names = {normalize_local_ssa_name(p.name) for p in fn.params}
        bmap = fn.block_map()
        reachable_sum = _compute_reachable_blocks(fn)
        has_unparsed_term = _has_unparsed_reachable_terminator(fn, reachable_sum)
        dom_sum, _ = _compute_dominators(fn)
        fn_ipdom_sum = _compute_ipdom(fn)

        req_by_loc: dict[SourceLoc | None, list[z3.BoolRef]] = {}
        axiom_by_site: dict[tuple[SourceLoc | None, int], list[z3.BoolRef]] = {}
        collected_req_ids: set[int] = set()
        req_truncated = [False]
        req_visits = [0]
        if fn.blocks:
            self._collect_requires_formulas(
                bmap=bmap,
                dom=dom_sum,
                fn_ipdom=fn_ipdom_sum,
                loops=loops,
                param_names=param_names,
                active_path=frozenset(),
                block_label=fn.blocks[0].label,
                prev_label=None,
                env=env,
                root_env=env,
                pc=[],
                req_by_loc=req_by_loc,
                axiom_by_site=axiom_by_site,
                collected_req_ids=collected_req_ids,
                req_truncated=req_truncated,
                visits=req_visits,
                depth=0,
            )
        fp_requires = extract_fn_fp_requires(fn)
        fp_def_map: dict[str, Instruction] = {}
        for blk in fn.blocks:
            for inst in blk.instructions:
                inst_dest = getattr(inst, "dest", None)
                if isinstance(inst_dest, str) and inst_dest:
                    fp_def_map[inst_dest] = inst
        fp_param_names = {normalize_local_ssa_name(p.name) for p in fn.params}
        fp_covered_locs = {r.loc for r in fp_requires if r.label == "requires(fp_cmp)"}
        if fn.blocks and fp_covered_locs:
            # Only pop `req_by_loc[loc]` when EVERY `requires` contract at `loc` is
            # logically equivalent to its extracted `FPState`s (preventing a stronger
            # `requires` sharing `loc=None` from being dropped).
            non_exact_locs: set[SourceLoc | None] = set()
            exact_insts: list[ContractInst] = []
            for blk in fn.blocks:
                for inst in blk.instructions:
                    if (
                        isinstance(inst, PtrContractInst)
                        and _ptr_contract_role(inst.kind) == "requires"
                    ):
                        non_exact_locs.add(inst.loc)
                    elif isinstance(inst, ContractInst) and inst.kind == "requires":
                        if (
                            blk is fn.blocks[0]
                            and inst.loc in fp_covered_locs
                            and is_exact_fp_state_condition(inst.cond, fp_def_map, fp_param_names)
                        ):
                            exact_insts.append(inst)
                        else:
                            non_exact_locs.add(inst.loc)
            for inst in exact_insts:
                if inst.loc not in non_exact_locs:
                    req_by_loc.pop(inst.loc, None)
                    collected_req_ids.add(id(inst))

        all_req_insts: list[ContractInst | PtrContractInst] = [
            inst
            for blk in fn.blocks
            for inst in blk.instructions
            if (isinstance(inst, ContractInst) and inst.kind == "requires")
            or (isinstance(inst, PtrContractInst) and _ptr_contract_role(inst.kind) == "requires")
        ]
        entry_inst_ids = {id(i) for i in _uncond_entry_prefix_insts(fn, loops)}
        non_entry_reqs = [inst for inst in all_req_insts if id(inst) not in entry_inst_ids]
        if has_unparsed_term and non_entry_reqs:
            req_truncated[0] = True

        # Fail-closed completeness guard: any `requires` contract not collected across ALL
        # satisfiable entry paths (e.g., placed inside/after a loop, past `depth > 64` or
        # `visits > 256`, or behind an unparsed terminator) becomes an unprovable `False`
        # obligation so callers fail `call_requires` and Pass 3 audits uncalled functions.
        appended_false_req = False
        for inst in all_req_insts:
            if id(inst) not in collected_req_ids:
                req_by_loc.setdefault(inst.loc, []).append(z3.BoolVal(False))
                appended_false_req = True
        if req_truncated[0] and all_req_insts and not appended_false_req:
            trunc_loc = non_entry_reqs[0].loc if non_entry_reqs else all_req_insts[0].loc
            req_by_loc.setdefault(trunc_loc, []).append(z3.BoolVal(False))

        requires_formulas: list[tuple[z3.BoolRef, SourceLoc | None]] = [
            (
                cast(z3.BoolRef, z3.And(*clauses)) if len(clauses) > 1 else clauses[0],
                loc,
            )
            for loc, clauses in req_by_loc.items()
        ]

        entry_axiom_formulas: list[z3.BoolRef] = [
            cast(z3.BoolRef, z3.And(*clauses)) if len(clauses) > 1 else clauses[0]
            for clauses in axiom_by_site.values()
        ]

        has_ensures = any(
            (isinstance(inst, ContractInst) and inst.kind == "ensures")
            or (isinstance(inst, PtrContractInst) and _ptr_contract_role(inst.kind) == "ensures")
            for blk in fn.blocks
            for inst in blk.instructions
        )
        ensures_aligns = tuple(
            sorted(
                {
                    inst.align
                    for blk in fn.blocks
                    for inst in blk.instructions
                    if isinstance(inst, PtrContractInst)
                    and inst.kind == "ensures_aligned"
                    and inst.align > 0
                }
            )
        )
        has_unreachable = any(isinstance(blk.terminator, UnreachableTerm) for blk in fn.blocks)
        body_may_have_undef = self._fn_body_may_have_undef_source(fn)
        return_summaries: list[tuple[z3.BoolRef, Z3Val | None, list[z3.BoolRef]]] = []
        struct_return_summaries: list[dict[tuple[int, ...], _StructLeafReturnSummary]] = []
        ptr_return_bases: list[z3.BitVecRef | None] = []
        ptr_return_offsets: list[z3.BitVecRef | None] = []
        may_return_undef_box = [False]
        if fn.blocks and not has_unparsed_term:
            want_full_ret_sum = (
                not loops
                or has_ensures
                or _is_tracked_agg_type(fn.ret_ty)
                or fn.ret_ty.kind == "ptr"
            )
            if want_full_ret_sum:
                truncated_sum = [False]
                visits_sum = [0]
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    dom=dom_sum,
                    fn_ipdom=fn_ipdom_sum,
                    loops=loops,
                    param_names=param_names,
                    visited_loops=set(),
                    active_path=frozenset(),
                    block_label=fn.blocks[0].label,
                    prev_label=None,
                    env=env,
                    root_env=env,
                    pc=[],
                    ensures_seen=[],
                    out=return_summaries,
                    struct_out=struct_return_summaries,
                    ptr_bases_out=ptr_return_bases,
                    ptr_offsets_out=ptr_return_offsets,
                    may_return_undef=may_return_undef_box,
                    truncated=truncated_sum,
                    visits=visits_sum,
                    depth=0,
                )
                if truncated_sum[0]:
                    return_summaries.clear()
                    struct_return_summaries.clear()
                    ptr_return_bases.clear()
                    ptr_return_offsets.clear()
                    if body_may_have_undef and fn.ret_ty.kind != "void":
                        may_return_undef_box[0] = True
            elif body_may_have_undef and fn.ret_ty.kind != "void":
                probe_out: list[tuple[z3.BoolRef, Z3Val | None, list[z3.BoolRef]]] = []
                probe_struct_out: list[dict[tuple[int, ...], _StructLeafReturnSummary]] = []
                truncated_probe = [False]
                visits_probe = [0]
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    dom=dom_sum,
                    fn_ipdom=fn_ipdom_sum,
                    loops=loops,
                    param_names=param_names,
                    visited_loops=set(),
                    active_path=frozenset(),
                    block_label=fn.blocks[0].label,
                    prev_label=None,
                    env=env,
                    root_env=env,
                    pc=[],
                    ensures_seen=[],
                    out=probe_out,
                    struct_out=probe_struct_out,
                    may_return_undef=may_return_undef_box,
                    truncated=truncated_probe,
                    visits=visits_probe,
                    depth=0,
                )
                if truncated_probe[0]:
                    may_return_undef_box[0] = True
        elif has_unparsed_term and body_may_have_undef and fn.ret_ty.kind != "void":
            may_return_undef_box[0] = True

        return _FunctionSummary(
            fn=fn,
            requires_formulas=requires_formulas,
            has_loops=bool(loops),
            return_summaries=return_summaries,
            summary_param_syms=param_syms,
            summary_param_bases={k: v for k, v in env.ptr_bases.items() if k in param_names},
            summary_param_offsets={k: v for k, v in env.ptr_offsets.items() if k in param_names},
            summary_struct_fields={
                k: v for k, v in env.struct_fields.items() if k[0] in param_names
            },
            summary_struct_ptr_bases={
                k: v for k, v in env.struct_ptr_bases.items() if k[0] in param_names
            },
            summary_struct_ptr_offsets={
                k: v for k, v in env.struct_ptr_offsets.items() if k[0] in param_names
            },
            entry_axiom_formulas=entry_axiom_formulas,
            may_return_undef=may_return_undef_box[0],
            has_unreachable=has_unreachable,
            struct_return_summaries=struct_return_summaries,
            fp_requires=fp_requires,
            ptr_return_bases=ptr_return_bases,
            ptr_return_offsets=ptr_return_offsets,
            ensures_aligns=ensures_aligns,
            summary_gpu_sregs={
                k[len("__gpu_sreg__:") :]: v
                for k, v in env.values.items()
                if k.startswith("__gpu_sreg__:")
            },
        )

    def _get_any_summary(self, callee_name: str) -> _FunctionSummary | None:
        return self._summaries.get(callee_name) or self._get_nonuser_summary(callee_name)

    def _is_operand_tainted_on_path(
        self,
        op: Operand,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef] | None = None,
    ) -> bool:
        if _is_may_undef_operand(op, env):
            return True
        if op.var is not None and op.var in env.cond_undef_vars:
            if pc is None:
                return True
            def_guard = _cond_undef_defined_guard(env.cond_undef_vars[op.var])
            return not self._check_entails(pc, def_guard)
        return False

    def _entails_shift_rhs_in_range(
        self, rhs: Operand, bits: int, env: _SymbolicEnv, pc: list[z3.BoolRef]
    ) -> bool:
        if self._is_operand_tainted_on_path(rhs, env, pc):
            return False
        rv = _eval_operand(rhs, env, self.fresh)
        in_range = (
            cast(z3.BoolRef, z3.Not(_as_bool(rv)))
            if bits == 1
            else z3.ULT(_as_bv(rv, bits), z3.BitVecVal(bits, bits))
        )
        return self._check_entails(pc, in_range)

    def _fn_body_may_have_undef_source(self, fn: VIRFunction) -> bool:
        for blk in fn.blocks:
            term = blk.terminator
            if isinstance(term, RetTerm) and term.val is not None and _is_undef_operand(term.val):
                return True
            for inst in blk.instructions:
                if _inst_directly_carries_undef(inst):
                    return True
                if any(_is_undef_operand(op) for op in _inst_operands(inst)):
                    return True
                if (
                    isinstance(inst, BinOpInst)
                    and inst.op in ("shl", "lshr", "ashr")
                    and inst.rhs.const_int is None
                ):
                    return True
                if (
                    isinstance(inst, UnknownInst)
                    and inst.dest is not None
                    and (_is_tracked_agg_type(inst.ty) or inst.ty == OTHER_TYPE)
                ):
                    return True
                if isinstance(inst, CallInst):
                    if _is_tracked_agg_type(inst.ret_ty):
                        return True
                    csum = self._get_any_summary(inst.callee)
                    if csum is not None and csum.may_return_undef:
                        return True
        return False

    def _compute_transitive_contract_deps(self, verify_order: list[VIRFunction]) -> None:
        all_sums: list[_FunctionSummary] = []
        seen_names: set[str] = set()
        work: list[_FunctionSummary] = [self._summaries[fn.name] for fn in verify_order]
        while work:
            cur_s = work.pop(0)
            if cur_s.fn.name in seen_names:
                continue
            seen_names.add(cur_s.fn.name)
            all_sums.append(cur_s)
            for blk in cur_s.fn.blocks:
                for inst in blk.instructions:
                    if isinstance(inst, CallInst) and inst.callee not in seen_names:
                        cs = self._get_any_summary(inst.callee)
                        if cs is not None:
                            work.append(cs)

        for s in all_sums:
            z3_exprs: list[z3.ExprRef] = [
                *(f for f, _ in s.requires_formulas),
                *s.entry_axiom_formulas,
            ]
            if not z3_exprs:
                continue
            z3_ids = {sym.get_id() for sym in _collect_uninterpreted_leaves(z3_exprs)}
            p_idx_map = {normalize_local_ssa_name(p.name): idx for idx, p in enumerate(s.fn.params)}
            for idx, p in enumerate(s.fn.params):
                p_key = normalize_local_ssa_name(p.name)
                if idx < len(s.summary_param_syms) and s.summary_param_syms[idx].get_id() in z3_ids:
                    s.contract_dep_params.add(idx)
                pb = s.summary_param_bases.get(p_key)
                po = s.summary_param_offsets.get(p_key)
                if (pb is not None and pb.get_id() in z3_ids) or (
                    po is not None and po.get_id() in z3_ids
                ):
                    s.contract_dep_params.add(idx)
            for (p_name, lpath), fsym in s.summary_struct_fields.items():
                if fsym.get_id() in z3_ids and p_name in p_idx_map:
                    p_i = p_idx_map[p_name]
                    if _is_tracked_agg_type(s.fn.params[p_i].ty):
                        s.contract_dep_agg_leaves.add((p_i, lpath))
                    else:
                        s.contract_dep_params.add(p_i)
            for (p_name, lpath), bsym in (
                *s.summary_struct_ptr_bases.items(),
                *s.summary_struct_ptr_offsets.items(),
            ):
                if bsym.get_id() in z3_ids and p_name in p_idx_map:
                    p_i = p_idx_map[p_name]
                    if _is_tracked_agg_type(s.fn.params[p_i].ty):
                        s.contract_dep_agg_leaves.add((p_i, lpath))
                    else:
                        s.contract_dep_params.add(p_i)

        changed_global = True
        while changed_global:
            changed_global = False
            for s in all_sums:
                fn = s.fn
                reach = _compute_reachable_blocks(fn)
                reach_insts = [
                    inst for blk in fn.blocks if blk.label in reach for inst in blk.instructions
                ]
                static_undef: set[str] = set()
                su_changed = True
                while su_changed:
                    su_changed = False
                    for inst in reach_insts:
                        d_info = _inst_dest_type(inst)
                        if d_info is None or d_info[0] in static_undef:
                            continue
                        dst, dty = d_info
                        if _is_tracked_agg_type(dty):
                            continue
                        if _inst_directly_carries_undef(inst) or (
                            not isinstance(inst, (PhiInst, SelectInst, CallInst))
                            and any(
                                op.var is not None and op.var in static_undef
                                for op in _inst_operands(inst)
                            )
                        ):
                            static_undef.add(dst)
                            su_changed = True

                dep_vars: set[str] = set()
                dep_agg_leaves: set[tuple[str, tuple[int, ...]]] = set()
                internal_undef = s.has_internal_undef_contract

                def _seed_op(
                    op: Operand,
                    *,
                    _fn_is_user: bool = fn.is_user_defined,
                    _su: set[str] = static_undef,
                    _dv: set[str] = dep_vars,
                    _dal: set[tuple[str, tuple[int, ...]]] = dep_agg_leaves,
                ) -> bool:
                    if _is_undef_operand(op) or (op.var is not None and op.var in _su):
                        return not _fn_is_user
                    if op.var is not None and op.var.startswith("%"):
                        if _is_tracked_agg_type(op.ty):
                            lvs, comp = _expand_agg_leaf_types(op.ty)
                            if comp and lvs:
                                for lp, _ in lvs:
                                    _dal.add((op.var, lp))
                            else:
                                _dv.add(op.var)
                        else:
                            _dv.add(op.var)
                    return False

                for inst in reach_insts:
                    if isinstance(inst, ContractInst):
                        if _seed_op(inst.cond):
                            internal_undef = True
                    elif isinstance(inst, PtrContractInst):
                        for pop in (inst.ptr_a, inst.ptr_b, inst.len_a, inst.len_b):
                            if pop is not None and _seed_op(pop):
                                internal_undef = True
                    elif _is_ambiguous_or_unparsed_mover_inst(inst):
                        for v in _inst_operand_vars(inst):
                            dep_vars.add(v)
                    elif isinstance(inst, CallInst):
                        cs = self._get_any_summary(inst.callee)
                        if cs is not None:
                            if cs.has_internal_undef_contract and not fn.is_user_defined:
                                internal_undef = True
                            for j in cs.contract_dep_params:
                                if j < len(inst.args) and _seed_op(inst.args[j]):
                                    internal_undef = True
                            for j, slp in cs.contract_dep_agg_leaves:
                                if j < len(inst.args):
                                    a_j = inst.args[j]
                                    if _is_undef_operand(a_j) or (
                                        a_j.var is not None and a_j.var in static_undef
                                    ):
                                        if not fn.is_user_defined:
                                            internal_undef = True
                                    elif a_j.var is not None and a_j.var.startswith("%"):
                                        dep_agg_leaves.add((a_j.var, slp))

                local_changed = True
                while local_changed:
                    local_changed = False
                    prev_sizes = (len(dep_vars), len(dep_agg_leaves), internal_undef)
                    for inst in reversed(reach_insts):
                        if isinstance(inst, ExtractValueInst):
                            if inst.dest in dep_vars:
                                if _is_undef_operand(inst.agg) and not fn.is_user_defined:
                                    internal_undef = True
                                elif inst.agg.var is not None and inst.agg.var.startswith("%"):
                                    if _is_tracked_agg_type(inst.ty):
                                        lvs, comp = _expand_agg_leaf_types(inst.ty)
                                        if comp and lvs:
                                            for lp, _ in lvs:
                                                dep_agg_leaves.add(
                                                    (inst.agg.var, (*inst.indices, *lp))
                                                )
                                        else:
                                            dep_vars.add(inst.agg.var)
                                    else:
                                        dep_agg_leaves.add((inst.agg.var, inst.indices))
                            for d_var, sub_p in list(dep_agg_leaves):
                                if d_var == inst.dest:
                                    if _is_undef_operand(inst.agg) and not fn.is_user_defined:
                                        internal_undef = True
                                    elif inst.agg.var is not None and inst.agg.var.startswith("%"):
                                        dep_agg_leaves.add((inst.agg.var, (*inst.indices, *sub_p)))
                        elif isinstance(inst, InsertValueInst):
                            ilen = len(inst.indices)
                            if inst.dest in dep_vars:
                                for iv_op in (inst.agg, inst.val):
                                    if _seed_op(iv_op):
                                        internal_undef = True
                            for d_var, lpath in list(dep_agg_leaves):
                                if d_var != inst.dest:
                                    continue
                                common = min(len(lpath), ilen)
                                if lpath[:common] == inst.indices[:common]:
                                    if len(lpath) <= ilen:
                                        if _seed_op(inst.val):
                                            internal_undef = True
                                    else:
                                        if _is_undef_operand(inst.val) and not fn.is_user_defined:
                                            internal_undef = True
                                        elif inst.val.var is not None and inst.val.var.startswith(
                                            "%"
                                        ):
                                            dep_agg_leaves.add((inst.val.var, lpath[ilen:]))
                                else:
                                    if _is_undef_operand(inst.agg) and not fn.is_user_defined:
                                        internal_undef = True
                                    elif inst.agg.var is not None and inst.agg.var.startswith("%"):
                                        dep_agg_leaves.add((inst.agg.var, lpath))
                        elif isinstance(inst, SelectInst):
                            if inst.dest in dep_vars:
                                for sop in (inst.cond, inst.true_val, inst.false_val):
                                    if _seed_op(sop):
                                        internal_undef = True
                            for d_var, lpath in list(dep_agg_leaves):
                                if d_var != inst.dest:
                                    continue
                                if _seed_op(inst.cond):
                                    internal_undef = True
                                for arm_op in (inst.true_val, inst.false_val):
                                    if arm_op.var is not None and arm_op.var.startswith("%"):
                                        dep_agg_leaves.add((arm_op.var, lpath))
                        elif isinstance(inst, PhiInst):
                            if inst.dest in dep_vars:
                                for iop, _ in inst.incoming:
                                    if iop.var is not None and iop.var.startswith("%"):
                                        dep_vars.add(iop.var)
                            for d_var, lpath in list(dep_agg_leaves):
                                if d_var != inst.dest:
                                    continue
                                for iop, _ in inst.incoming:
                                    if iop.var is not None and iop.var.startswith("%"):
                                        dep_agg_leaves.add((iop.var, lpath))
                        elif isinstance(inst, CallInst):
                            if inst.dest is not None and (
                                inst.dest in dep_vars
                                or any(dv == inst.dest for dv, _ in dep_agg_leaves)
                            ):
                                for cop in inst.args:
                                    _ = _seed_op(cop)
                        else:
                            d_info = _inst_dest_type(inst)
                            if d_info is not None and (
                                d_info[0] in dep_vars
                                or any(dv == d_info[0] for dv, _ in dep_agg_leaves)
                            ):
                                for v in _inst_operand_vars(inst):
                                    dep_vars.add(v)
                    if (len(dep_vars), len(dep_agg_leaves), internal_undef) != prev_sizes:
                        local_changed = True

                before_fn = (
                    len(s.contract_dep_params),
                    len(s.contract_dep_agg_leaves),
                    s.has_internal_undef_contract,
                )
                if internal_undef:
                    s.has_internal_undef_contract = True
                for idx, p in enumerate(fn.params):
                    p_key = normalize_local_ssa_name(p.name)
                    if p_key in dep_vars:
                        s.contract_dep_params.add(idx)
                    for agg_v, lpath in dep_agg_leaves:
                        if agg_v == p_key:
                            if _is_tracked_agg_type(p.ty):
                                s.contract_dep_agg_leaves.add((idx, lpath))
                            else:
                                s.contract_dep_params.add(idx)
                after_fn = (
                    len(s.contract_dep_params),
                    len(s.contract_dep_agg_leaves),
                    s.has_internal_undef_contract,
                )
                if after_fn != before_fn:
                    changed_global = True

    def _collect_requires_formulas(
        self,
        *,
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        fn_ipdom: dict[str, str],
        loops: dict[str, _NaturalLoop],
        param_names: set[str],
        active_path: frozenset[str],
        block_label: str,
        prev_label: str | None,
        env: _SymbolicEnv,
        root_env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        req_by_loc: dict[SourceLoc | None, list[z3.BoolRef]],
        axiom_by_site: dict[tuple[SourceLoc | None, int], list[z3.BoolRef]],
        collected_req_ids: set[int],
        req_truncated: list[bool],
        visits: list[int],
        depth: int,
    ) -> None:
        max_visits = 256
        visits[0] += 1
        if block_label not in bmap:
            return
        if (
            depth > 64
            or visits[0] > max_visits
            or block_label in active_path
            or block_label in loops
        ):
            if self._can_reach_any_requires(bmap, block_label):
                req_truncated[0] = True
            return
        blk = bmap[block_label]
        cur_env = env.copy()
        cur_env.struct_fields = root_env.struct_fields
        cur_env.struct_cond_undef_fields = root_env.struct_cond_undef_fields
        cur_env.struct_ptr_bases = root_env.struct_ptr_bases
        cur_env.struct_ptr_offsets = root_env.struct_ptr_offsets
        cur_env.struct_origins = root_env.struct_origins
        cur_env.constructed_aggs = root_env.constructed_aggs
        cur_pc = list(pc)

        for inst in blk.instructions:
            if _is_unparsed_terminator_inst(inst):
                return
            if isinstance(inst, PhiInst):
                self._bind_phi(inst, prev_label, env, cur_env)
            elif isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, cur_env, self.fresh))
                if inst.kind == "requires":
                    collected_req_ids.add(id(inst))
                    implied = (
                        cast(z3.BoolRef, z3.Implies(z3.And(*cur_pc), cond_b)) if cur_pc else cond_b
                    )
                    req_by_loc.setdefault(inst.loc, []).append(implied)
                    cur_pc.append(cond_b)
                elif inst.kind == "axiom":
                    implied = (
                        cast(z3.BoolRef, z3.Implies(z3.And(*cur_pc), cond_b)) if cur_pc else cond_b
                    )
                    axiom_by_site.setdefault((inst.loc, inst.ir_line), []).append(implied)
                    cur_pc.append(cond_b)
            elif isinstance(inst, PtrContractInst):
                role = _ptr_contract_role(inst.kind)
                cond_b = _ptr_contract_formula(inst, cur_env, self.fresh)
                if role == "requires":
                    collected_req_ids.add(id(inst))
                    implied = (
                        cast(z3.BoolRef, z3.Implies(z3.And(*cur_pc), cond_b)) if cur_pc else cond_b
                    )
                    req_by_loc.setdefault(inst.loc, []).append(implied)
                    cur_pc.append(cond_b)
                elif role == "axiom":
                    implied = (
                        cast(z3.BoolRef, z3.Implies(z3.And(*cur_pc), cond_b)) if cur_pc else cond_b
                    )
                    axiom_by_site.setdefault((inst.loc, inst.ir_line), []).append(implied)
                    cur_pc.append(cond_b)
            elif isinstance(inst, CallInst):
                if (
                    inst.dest is not None
                    and not inst.args
                    and inst.callee.startswith(
                        (
                            "llvm.nvvm.read.ptx.sreg.",
                            "llvm.amdgcn.workitem.id.",
                            "llvm.amdgcn.workgroup.id.",
                        )
                    )
                ):
                    _clear_undef_dest(inst.dest, cur_env)
                    _purge_struct_dest(inst.dest, cur_env)
                    sreg_key = f"__gpu_sreg__:{inst.callee}"
                    cached = root_env.values.get(sreg_key)
                    short = inst.callee.rsplit(".sreg.", 1)[-1].rsplit(".amdgcn.", 1)[-1]
                    if cached is None:
                        cached = self.fresh.for_type(inst.ret_ty, tag=short.replace(".", "_"))
                        root_env.values[sreg_key] = cached
                        root_env.named_inputs[short] = cached
                    cur_env.values[sreg_key] = cached
                    cur_env.values[inst.dest] = cached
                    cur_env.named_inputs[short] = cached
                else:
                    actual_vals_req = [_eval_operand(arg, cur_env, self.fresh) for arg in inst.args]
                    csum_req = self._summaries.get(inst.callee)
                    if csum_req is None:
                        self._bind_unsummarized_call_dest(inst, cur_env, tag="req_call")
                    else:
                        subs_req = self._build_callee_subs(
                            csum_req, inst.args, actual_vals_req, cur_env, pc=cur_pc
                        )
                        self._bind_summarized_call_dest(
                            inst,
                            csum_req,
                            subs_req,
                            cur_env,
                            tag="req_call",
                            trust_pure_struct_dataflow=not csum_req.has_unreachable,
                        )
            else:
                _eval_pure_inst(inst, cur_env, self.fresh)

        for pname in param_names:
            if pname in cur_env.ptr_bases and pname not in root_env.ptr_bases:
                root_env.ptr_bases[pname] = cur_env.ptr_bases[pname]
            if pname in cur_env.ptr_offsets and pname not in root_env.ptr_offsets:
                root_env.ptr_offsets[pname] = cur_env.ptr_offsets[pname]

        next_active_path = active_path | {block_label}
        term = blk.terminator
        if isinstance(term, BrTerm):
            if self._can_reach_requires_or_axiom(bmap, term.target):
                self._collect_requires_formulas(
                    bmap=bmap,
                    dom=dom,
                    fn_ipdom=fn_ipdom,
                    loops=loops,
                    param_names=param_names,
                    active_path=next_active_path,
                    block_label=term.target,
                    prev_label=block_label,
                    env=cur_env,
                    root_env=root_env,
                    pc=cur_pc,
                    req_by_loc=req_by_loc,
                    axiom_by_site=axiom_by_site,
                    collected_req_ids=collected_req_ids,
                    req_truncated=req_truncated,
                    visits=visits,
                    depth=depth + 1,
                )
        elif isinstance(term, CondBrTerm):
            join_lbl = fn_ipdom.get(block_label)
            if join_lbl is not None and self._can_collapse_summary_diamond(
                bmap, dom, loops, block_label, join_lbl
            ):
                if self._can_reach_requires_or_axiom(bmap, join_lbl):
                    _invalidate_local_slot_stores_in_diamond(bmap, block_label, join_lbl, cur_env)
                    self._collect_requires_formulas(
                        bmap=bmap,
                        dom=dom,
                        fn_ipdom=fn_ipdom,
                        loops=loops,
                        param_names=param_names,
                        active_path=next_active_path,
                        block_label=join_lbl,
                        prev_label=None,
                        env=cur_env,
                        root_env=root_env,
                        pc=cur_pc,
                        req_by_loc=req_by_loc,
                        axiom_by_site=axiom_by_site,
                        collected_req_ids=collected_req_ids,
                        req_truncated=req_truncated,
                        visits=visits,
                        depth=depth + 1,
                    )
                return
            c = _as_bool(_eval_operand(term.cond, cur_env, self.fresh))
            for tgt, br_c in ((term.true_target, c), (term.false_target, z3.Not(c))):
                if self._can_reach_requires_or_axiom(bmap, tgt) and self._is_sat([*cur_pc, br_c]):
                    self._collect_requires_formulas(
                        bmap=bmap,
                        dom=dom,
                        fn_ipdom=fn_ipdom,
                        loops=loops,
                        param_names=param_names,
                        active_path=next_active_path,
                        block_label=tgt,
                        prev_label=block_label,
                        env=cur_env,
                        root_env=root_env,
                        pc=[*cur_pc, br_c],
                        req_by_loc=req_by_loc,
                        axiom_by_site=axiom_by_site,
                        collected_req_ids=collected_req_ids,
                        req_truncated=req_truncated,
                        visits=visits,
                        depth=depth + 1,
                    )

    @staticmethod
    def _can_reach_requires_or_axiom(bmap: dict[str, BasicBlock], start: str) -> bool:
        visited: set[str] = set()
        stack = [start]
        while stack:
            lbl = stack.pop()
            if lbl in visited or lbl not in bmap:
                continue
            visited.add(lbl)
            blk = bmap[lbl]
            for inst in blk.instructions:
                if isinstance(inst, ContractInst) and inst.kind in ("requires", "axiom"):
                    return True
                if isinstance(inst, PtrContractInst) and _ptr_contract_role(inst.kind) in (
                    "requires",
                    "axiom",
                ):
                    return True
            for succ in _cfg_succs(blk):
                stack.append(succ)
        return False

    @staticmethod
    def _can_reach_any_requires(bmap: dict[str, BasicBlock], start: str) -> bool:
        visited: set[str] = set()
        stack = [start]
        while stack:
            lbl = stack.pop()
            if lbl in visited or lbl not in bmap:
                continue
            visited.add(lbl)
            blk = bmap[lbl]
            for inst in blk.instructions:
                if isinstance(inst, ContractInst) and inst.kind == "requires":
                    return True
                if (
                    isinstance(inst, PtrContractInst)
                    and _ptr_contract_role(inst.kind) == "requires"
                ):
                    return True
            for succ in _cfg_succs(blk):
                stack.append(succ)
        return False

    @staticmethod
    def _can_collapse_summary_diamond(
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        loops: dict[str, _NaturalLoop],
        branch_blk: str,
        join_blk: str,
    ) -> bool:
        """Return True iff the region strictly between `branch_blk` and `join_blk` is an
        acyclic, SESE (`branch_blk in dom[b]`), `<= 16`-block diamond with zero `RetTerm`s,
        zero contracts (`ContractInst`/`PtrContractInst`), and zero `PhiInst`s at `join_blk`.
        """
        if join_blk == branch_blk or join_blk not in bmap or branch_blk not in bmap:
            return False
        jblk = bmap[join_blk]
        if any(isinstance(inst, PhiInst) for inst in jblk.instructions):
            return False

        visited: set[str] = set()
        stack = [s for s in _cfg_succs(bmap[branch_blk]) if s != join_blk]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            if cur in loops or cur not in bmap or branch_blk not in dom.get(cur, set()):
                return False
            visited.add(cur)
            if len(visited) > 16:
                return False
            cblk = bmap[cur]
            for inst in cblk.instructions:
                if isinstance(inst, (ContractInst, PtrContractInst)):
                    return False
            succs = _cfg_succs(cblk)
            if not succs:
                return False
            for s in succs:
                if s != join_blk:
                    stack.append(s)

        if visited:
            indeg: dict[str, int] = {v: 0 for v in visited}
            for v in visited:
                for s in _cfg_succs(bmap[v]):
                    if s in indeg:
                        indeg[s] += 1
            q = [v for v, d in indeg.items() if d == 0]
            seen_topo = 0
            while q:
                v = q.pop()
                seen_topo += 1
                for s in _cfg_succs(bmap[v]):
                    if s in indeg:
                        indeg[s] -= 1
                        if indeg[s] == 0:
                            q.append(s)
            if seen_topo != len(visited):
                return False
        return True

    def _collect_return_summaries(
        self,
        *,
        fn: VIRFunction,
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        fn_ipdom: dict[str, str],
        loops: dict[str, _NaturalLoop],
        param_names: set[str],
        visited_loops: set[str],
        active_path: frozenset[str],
        block_label: str,
        prev_label: str | None,
        env: _SymbolicEnv,
        root_env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        ensures_seen: list[z3.BoolRef],
        out: list[tuple[z3.BoolRef, Z3Val | None, list[z3.BoolRef]]],
        struct_out: list[dict[tuple[int, ...], _StructLeafReturnSummary]],
        may_return_undef: list[bool],
        truncated: list[bool],
        visits: list[int],
        depth: int,
        ptr_bases_out: list[z3.BitVecRef | None] | None = None,
        ptr_offsets_out: list[z3.BitVecRef | None] | None = None,
    ) -> None:
        max_visits = 256
        if truncated[0]:
            return
        visits[0] += 1
        if (
            depth > 64
            or len(out) >= 64
            or visits[0] > max_visits
            or block_label not in bmap
            or block_label in active_path
        ):
            truncated[0] = True
            return
        if block_label in loops:
            if block_label in visited_loops:
                truncated[0] = True
                return
            loop = loops[block_label]
            havoc_env = env.copy()
            havoc_env.struct_fields = root_env.struct_fields
            havoc_env.struct_cond_undef_fields = root_env.struct_cond_undef_fields
            havoc_env.struct_ptr_bases = root_env.struct_ptr_bases
            havoc_env.struct_ptr_offsets = root_env.struct_ptr_offsets
            havoc_env.struct_origins = root_env.struct_origins
            havoc_env.constructed_aggs = root_env.constructed_aggs
            loop_body_insts: list[Instruction] = []
            for lbl in loop.body:
                if lbl not in bmap:
                    continue
                for binst in bmap[lbl].instructions:
                    loop_body_insts.append(binst)
                    dest_info = _inst_dest_type(binst)
                    if dest_info is not None:
                        dest, bty = dest_info
                        _clear_undef_dest(dest, havoc_env)
                        if _is_tracked_agg_type(bty):
                            _purge_struct_dest(dest, havoc_env)
                            havoc_env.constructed_aggs.add(dest)
                            havoc_env.values[dest] = self.fresh.for_type(bty, tag="loop_sum")
                        elif _inst_directly_carries_undef(binst):
                            havoc_env.values.pop(dest, None)
                            havoc_env.undef_vars.add(dest)
                        else:
                            havoc_env.values[dest] = self.fresh.for_type(bty, tag="loop_sum")
                        havoc_env.ptr_bases.pop(dest, None)
                        havoc_env.ptr_offsets.pop(dest, None)
                        havoc_env.ptr_root_addrs.pop(dest, None)
            _propagate_havoc_undef_in_loop_body(
                loop_body_insts,
                havoc_env,
                self._get_any_summary,
                entails_shift_in_range=lambda rop, sbits: self._entails_shift_rhs_in_range(
                    rop, sbits, havoc_env, pc
                ),
            )
            exits: list[tuple[str, str]] = []
            seen_exits: set[tuple[str, str]] = set()
            for lbl in loop.body:
                if lbl not in bmap:
                    continue
                for succ in _cfg_succs(bmap[lbl]):
                    if succ not in loop.body and (lbl, succ) not in seen_exits:
                        seen_exits.add((lbl, succ))
                        exits.append((lbl, succ))
            next_visited = visited_loops | {block_label}
            next_active = active_path - loop.body
            for src_lbl, exit_lbl in exits:
                if truncated[0]:
                    return
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    fn_ipdom=fn_ipdom,
                    loops=loops,
                    param_names=param_names,
                    visited_loops=next_visited,
                    active_path=next_active,
                    block_label=exit_lbl,
                    prev_label=src_lbl,
                    env=havoc_env,
                    root_env=root_env,
                    pc=list(pc),
                    ensures_seen=list(ensures_seen),
                    out=out,
                    struct_out=struct_out,
                    ptr_bases_out=ptr_bases_out,
                    ptr_offsets_out=ptr_offsets_out,
                    may_return_undef=may_return_undef,
                    truncated=truncated,
                    visits=visits,
                    depth=depth + 1,
                )
            return
        blk = bmap[block_label]
        cur_env = env.copy()
        cur_env.struct_fields = root_env.struct_fields
        cur_env.struct_cond_undef_fields = root_env.struct_cond_undef_fields
        cur_env.struct_ptr_bases = root_env.struct_ptr_bases
        cur_env.struct_ptr_offsets = root_env.struct_ptr_offsets
        cur_env.struct_origins = root_env.struct_origins
        cur_env.constructed_aggs = root_env.constructed_aggs
        cur_pc = list(pc)
        cur_ens = list(ensures_seen)

        for inst in blk.instructions:
            if isinstance(inst, PhiInst):
                self._bind_phi(inst, prev_label, env, cur_env)
            elif isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, cur_env, self.fresh))
                if inst.kind in ("requires", "axiom"):
                    cur_pc.append(cond_b)
                elif inst.kind == "ensures":
                    cur_ens.append(cond_b)
            elif isinstance(inst, PtrContractInst):
                role = _ptr_contract_role(inst.kind)
                if role in ("requires", "axiom"):
                    cur_pc.append(_ptr_contract_formula(inst, cur_env, self.fresh))
                elif role == "ensures":
                    cur_ens.append(_ptr_contract_formula(inst, cur_env, self.fresh))
            elif isinstance(inst, CallInst):
                actual_vals_sum = [_eval_operand(arg, cur_env, self.fresh) for arg in inst.args]
                csum_in = self._summaries.get(inst.callee)
                if csum_in is None:
                    self._bind_unsummarized_call_dest(inst, cur_env, tag="call", pc=cur_pc)
                else:
                    subs_in = self._build_callee_subs(
                        csum_in, inst.args, actual_vals_sum, cur_env, pc=cur_pc
                    )
                    self._bind_summarized_call_dest(
                        inst,
                        csum_in,
                        subs_in,
                        cur_env,
                        tag="call",
                        trust_pure_struct_dataflow=not csum_in.has_unreachable,
                        pc=cur_pc,
                    )
            else:
                _eval_pure_inst(inst, cur_env, self.fresh)

        for pname in param_names:
            if pname in cur_env.ptr_bases and pname not in root_env.ptr_bases:
                root_env.ptr_bases[pname] = cur_env.ptr_bases[pname]
            if pname in cur_env.ptr_offsets and pname not in root_env.ptr_offsets:
                root_env.ptr_offsets[pname] = cur_env.ptr_offsets[pname]

        next_active_path = active_path | {block_label}
        term = blk.terminator
        if isinstance(term, RetTerm):
            if len(out) >= 64:
                truncated[0] = True
                return
            path_formula = z3.And(*cur_pc) if cur_pc else z3.BoolVal(True)
            if _is_tracked_agg_type(fn.ret_ty):
                struct_leaves: dict[tuple[int, ...], _StructLeafReturnSummary] = {}
                ret_leaves, ret_complete = _expand_agg_leaf_types(fn.ret_ty)
                if (
                    term.val is None
                    or self._is_operand_tainted_on_path(term.val, cur_env, cur_pc)
                    or not ret_complete
                ):
                    may_return_undef[0] = True
                else:
                    for leaf_path, leaf_ty in ret_leaves:
                        res = _resolve_struct_leaf(
                            term.val,
                            leaf_path,
                            leaf_ty,
                            cur_env,
                            self.fresh,
                            entails_fn=lambda g: self._check_entails(cur_pc, g),
                        )
                        if res is not None:
                            struct_leaves[leaf_path] = _StructLeafReturnSummary(
                                val=res[0], ptr_base=res[1], ptr_offset=res[2]
                            )
                        else:
                            may_return_undef[0] = True
                out.append((cast(z3.BoolRef, path_formula), None, cur_ens))
                struct_out.append(struct_leaves)
                if ptr_bases_out is not None:
                    ptr_bases_out.append(None)
                if ptr_offsets_out is not None:
                    ptr_offsets_out.append(None)
            elif term.val is not None and self._is_operand_tainted_on_path(
                term.val, cur_env, cur_pc
            ):
                may_return_undef[0] = True
                out.append((cast(z3.BoolRef, path_formula), None, cur_ens))
                if ptr_bases_out is not None:
                    ptr_bases_out.append(None)
                if ptr_offsets_out is not None:
                    ptr_offsets_out.append(None)
            else:
                ret_val = (
                    _eval_operand(term.val, cur_env, self.fresh) if term.val is not None else None
                )
                out.append((cast(z3.BoolRef, path_formula), ret_val, cur_ens))
                if ptr_bases_out is not None and ptr_offsets_out is not None:
                    if fn.ret_ty.kind == "ptr" and term.val is not None:
                        ptr_bases_out.append(_get_ptr_base(term.val, cur_env, self.fresh))
                        ptr_offsets_out.append(_get_ptr_offset(term.val, cur_env, self.fresh))
                    else:
                        ptr_bases_out.append(None)
                        ptr_offsets_out.append(None)
        elif isinstance(term, BrTerm):
            self._collect_return_summaries(
                fn=fn,
                bmap=bmap,
                dom=dom,
                fn_ipdom=fn_ipdom,
                loops=loops,
                param_names=param_names,
                visited_loops=visited_loops,
                active_path=next_active_path,
                block_label=term.target,
                prev_label=block_label,
                env=cur_env,
                root_env=root_env,
                pc=cur_pc,
                ensures_seen=cur_ens,
                out=out,
                struct_out=struct_out,
                ptr_bases_out=ptr_bases_out,
                ptr_offsets_out=ptr_offsets_out,
                may_return_undef=may_return_undef,
                truncated=truncated,
                visits=visits,
                depth=depth + 1,
            )
        elif isinstance(term, CondBrTerm):
            join_lbl = fn_ipdom.get(block_label)
            if join_lbl is not None and self._can_collapse_summary_diamond(
                bmap, dom, loops, block_label, join_lbl
            ):
                _invalidate_local_slot_stores_in_diamond(bmap, block_label, join_lbl, cur_env)
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    fn_ipdom=fn_ipdom,
                    loops=loops,
                    param_names=param_names,
                    visited_loops=visited_loops,
                    active_path=next_active_path,
                    block_label=join_lbl,
                    prev_label=None,
                    env=cur_env,
                    root_env=root_env,
                    pc=cur_pc,
                    ensures_seen=cur_ens,
                    out=out,
                    struct_out=struct_out,
                    ptr_bases_out=ptr_bases_out,
                    ptr_offsets_out=ptr_offsets_out,
                    may_return_undef=may_return_undef,
                    truncated=truncated,
                    visits=visits,
                    depth=depth + 1,
                )
                return
            c = _as_bool(_eval_operand(term.cond, cur_env, self.fresh))
            if self._is_sat([*cur_pc, c]):
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    fn_ipdom=fn_ipdom,
                    loops=loops,
                    param_names=param_names,
                    visited_loops=visited_loops,
                    active_path=next_active_path,
                    block_label=term.true_target,
                    prev_label=block_label,
                    env=cur_env,
                    root_env=root_env,
                    pc=[*cur_pc, c],
                    ensures_seen=cur_ens,
                    out=out,
                    struct_out=struct_out,
                    ptr_bases_out=ptr_bases_out,
                    ptr_offsets_out=ptr_offsets_out,
                    may_return_undef=may_return_undef,
                    truncated=truncated,
                    visits=visits,
                    depth=depth + 1,
                )
            if not truncated[0] and self._is_sat([*cur_pc, z3.Not(c)]):
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    fn_ipdom=fn_ipdom,
                    loops=loops,
                    param_names=param_names,
                    visited_loops=visited_loops,
                    active_path=next_active_path,
                    block_label=term.false_target,
                    prev_label=block_label,
                    env=cur_env,
                    root_env=root_env,
                    pc=[*cur_pc, z3.Not(c)],
                    ensures_seen=cur_ens,
                    out=out,
                    struct_out=struct_out,
                    ptr_bases_out=ptr_bases_out,
                    ptr_offsets_out=ptr_offsets_out,
                    may_return_undef=may_return_undef,
                    truncated=truncated,
                    visits=visits,
                    depth=depth + 1,
                )
        elif not isinstance(term, UnreachableTerm):
            truncated[0] = True

    def _eval_phi(self, inst: PhiInst, prev_label: str | None, prev_env: _SymbolicEnv) -> Z3Val:
        for op, pred_lbl in inst.incoming:
            if pred_lbl == prev_label:
                return _eval_operand(op, prev_env, self.fresh)
        return self.fresh.for_type(inst.ty, tag="phi")

    def _bind_phi(
        self,
        inst: PhiInst,
        prev_label: str | None,
        prev_env: _SymbolicEnv,
        target_env: _SymbolicEnv,
    ) -> None:
        for op, pred_lbl in inst.incoming:
            if pred_lbl == prev_label:
                if _is_tracked_agg_type(inst.ty):
                    resolved_leaves: list[
                        tuple[
                            tuple[int, ...],
                            VIRType,
                            Z3Val,
                            z3.BitVecRef | None,
                            z3.BitVecRef | None,
                        ]
                    ] = []
                    resolved_cu_leaves: list[tuple[tuple[int, ...], _CondUndefExpr]] = []
                    phi_leaves, phi_complete = _expand_agg_leaf_types(inst.ty)
                    orig_op, orig_op_pref = (
                        prev_env.struct_origins.get(op.var, (op.var, ()))
                        if (
                            op.var is not None
                            and op.var.startswith("%")
                            and not _is_tainted_undef_operand(op, prev_env)
                        )
                        else ("", ())
                    )
                    if phi_complete:
                        for leaf_path, leaf_ty in phi_leaves:
                            if (
                                orig_op
                                and (orig_op, (*orig_op_pref, *leaf_path))
                                in prev_env.struct_cond_undef_fields
                            ):
                                resolved_cu_leaves.append(
                                    (
                                        leaf_path,
                                        prev_env.struct_cond_undef_fields[
                                            (orig_op, (*orig_op_pref, *leaf_path))
                                        ],
                                    )
                                )
                                continue
                            res = _resolve_struct_leaf(op, leaf_path, leaf_ty, prev_env, self.fresh)
                            if res is not None:
                                resolved_leaves.append((leaf_path, leaf_ty, res[0], res[1], res[2]))
                    target_env.named_inputs.update(prev_env.named_inputs)
                    _purge_struct_dest(inst.dest, target_env)
                    _clear_undef_dest(inst.dest, target_env)
                    target_env.constructed_aggs.add(inst.dest)
                    for leaf_path, leaf_ty, f_val, f_base, f_off in resolved_leaves:
                        target_env.struct_fields[(inst.dest, leaf_path)] = f_val
                        if leaf_ty.kind == "ptr":
                            if f_base is not None:
                                target_env.struct_ptr_bases[(inst.dest, leaf_path)] = f_base
                            if f_off is not None:
                                target_env.struct_ptr_offsets[(inst.dest, leaf_path)] = f_off
                    for leaf_path, cu_val in resolved_cu_leaves:
                        target_env.struct_cond_undef_fields[(inst.dest, leaf_path)] = cu_val
                    target_env.values[inst.dest] = self.fresh.for_type(inst.ty, tag="phi_agg")
                    return
                if _is_may_undef_operand(op, prev_env):
                    target_env.values.pop(inst.dest, None)
                    target_env.ptr_bases.pop(inst.dest, None)
                    target_env.ptr_offsets.pop(inst.dest, None)
                    target_env.ptr_root_addrs.pop(inst.dest, None)
                    target_env.cond_undef_vars.pop(inst.dest, None)
                    target_env.undef_vars.add(inst.dest)
                    return
                if op.var is not None and op.var in prev_env.cond_undef_vars:
                    cu_val = prev_env.cond_undef_vars[op.var]
                    target_env.values.pop(inst.dest, None)
                    target_env.undef_vars.discard(inst.dest)
                    target_env.cond_undef_vars[inst.dest] = cu_val
                    if inst.ty.kind == "ptr":
                        if op.var in prev_env.ptr_bases:
                            target_env.ptr_bases[inst.dest] = prev_env.ptr_bases[op.var]
                        if op.var in prev_env.ptr_offsets:
                            target_env.ptr_offsets[inst.dest] = prev_env.ptr_offsets[op.var]
                        if op.var in prev_env.ptr_root_addrs:
                            target_env.ptr_root_addrs[inst.dest] = prev_env.ptr_root_addrs[op.var]
                    return
                val = _eval_operand(op, prev_env, self.fresh)
                s_base = _get_ptr_base(op, prev_env, self.fresh) if inst.ty.kind == "ptr" else None
                s_off = _get_ptr_offset(op, prev_env, self.fresh) if inst.ty.kind == "ptr" else None
                src_addr = _as_bv(val, 64) if inst.ty.kind == "ptr" else None
                src_key = op.var or str(op)
                s_root = (
                    prev_env.ptr_root_addrs.get(src_key, src_addr) if src_addr is not None else None
                )
                _clear_undef_dest(inst.dest, target_env)
                target_env.values[inst.dest] = val
                if inst.ty.kind == "ptr":
                    assert s_base is not None and s_off is not None and s_root is not None
                    target_env.ptr_bases[inst.dest] = s_base
                    target_env.ptr_offsets[inst.dest] = s_off
                    target_env.ptr_root_addrs[inst.dest] = s_root
                return
        _clear_undef_dest(inst.dest, target_env)
        if _is_tracked_agg_type(inst.ty):
            _purge_struct_dest(inst.dest, target_env)
            target_env.constructed_aggs.add(inst.dest)
            target_env.values[inst.dest] = self.fresh.for_type(inst.ty, tag="phi")
        elif any(_is_tainted_undef_operand(op, prev_env) for op, _ in inst.incoming):
            target_env.values.pop(inst.dest, None)
            target_env.ptr_bases.pop(inst.dest, None)
            target_env.ptr_offsets.pop(inst.dest, None)
            target_env.ptr_root_addrs.pop(inst.dest, None)
            target_env.undef_vars.add(inst.dest)
        else:
            target_env.values[inst.dest] = self.fresh.for_type(inst.ty, tag="phi")

    # ------------------------------------------------------------------
    # Function Verification (Path-Sensitive Acyclic + Inductive Loops)
    # ------------------------------------------------------------------

    @staticmethod
    def _summary_has_call_obligations(csum: _FunctionSummary | None) -> bool:
        return bool(
            csum is not None
            and (
                csum.requires_formulas
                or csum.contract_dep_params
                or csum.contract_dep_agg_leaves
                or csum.has_internal_undef_contract
            )
        )

    def _relevant_blocks(self, fn: VIRFunction, preds: dict[str, list[str]]) -> set[str]:
        """Return CFG blocks that can reach at least one contract, checked call, or lowered fact."""
        want_mem = self._fn_has_align_contracts or bool(self._fn_slice_meta)
        seeds: set[str] = set()
        for blk in fn.blocks:
            for inst in blk.instructions:
                if isinstance(inst, (ContractInst, PtrContractInst)):
                    seeds.add(blk.label)
                    break
                if isinstance(inst, CallInst):
                    callee_sum = self._get_any_summary(inst.callee)
                    if self._summary_has_call_obligations(callee_sum) or _is_gpu_enqueue_call(
                        inst.callee
                    ):
                        seeds.add(blk.label)
                        break
                if (
                    self._fn_has_div_rem
                    and isinstance(inst, BinOpInst)
                    and inst.op in ("sdiv", "srem")
                    and inst.ir_line > 0
                ):
                    seeds.add(blk.label)
                    break
                if isinstance(inst, UnknownInst) and (
                    (want_mem and inst.ir_line > 0 and _parse_load_store_raw(inst.raw) is not None)
                    or (self._fn_has_race_free and _parse_smem_rw_raw(inst.raw) is not None)
                ):
                    seeds.add(blk.label)
                    break
            if self._fn_has_any_contracts and isinstance(blk.terminator, CondBrTerm):
                seeds.add(blk.label)
        relevant = set(seeds)
        worklist = list(seeds)
        while worklist:
            cur = worklist.pop()
            for p in preds.get(cur, []):
                if p not in relevant:
                    relevant.add(p)
                    worklist.append(p)
        return relevant

    def _get_vir_digest(self, fn: VIRFunction) -> str:
        cached = self._vir_digest_memo.get(fn.name)
        if cached is not None:
            return cached
        digest = digest_vir_function(fn, norm_loc=self._norm_loc)
        self._vir_digest_memo[fn.name] = digest
        return digest

    def _compute_fn_cache_key(self, fn: VIRFunction) -> tuple[str, dict[str, SourceLoc | None]]:
        fn_norm_loc = self._norm_loc(fn.loc)
        fn_vir = serialize_vir_function(fn, norm_loc=self._norm_loc)
        mojo_param_names = extract_mojo_param_names(fn_norm_loc, fn_name=fn.display_name)
        _, used_shared = self._fn_uses_addrspace3(fn)
        smem_context = [
            [
                g,
                self.module.global_aligns.get(g, 0),
                g in self.module.shared_globals,
                g in self.module.external_shared_globals,
            ]
            for g in sorted(used_shared)
        ]

        global_strings_map: dict[str, str] = {}
        gpu_targets: set[str] = set()
        direct_callee_locs: dict[str, SourceLoc | None] = {}

        def _collect_call_refs(cur_fn: VIRFunction, *, is_root: bool) -> list[str]:
            next_callees: list[str] = []
            for blk in cur_fn.blocks:
                for inst in blk.instructions:
                    if not isinstance(inst, CallInst):
                        continue
                    for arg in inst.args:
                        if arg.var:
                            for m in _STATIC_STRING_GLOBAL_RE.finditer(arg.var):
                                g_tok = m.group(0)
                                if g_tok in self.module.global_strings:
                                    global_strings_map[g_tok] = self.module.global_strings[g_tok]
                    if inst.callee in self.module.functions:
                        next_callees.append(inst.callee)
                        if is_root and inst.callee != cur_fn.name:
                            direct_callee_locs[inst.callee] = self._norm_loc(
                                self.module.functions[inst.callee].loc
                            )
                    k_sym = self._resolve_gpu_kernel_symbol_static(inst)
                    if k_sym is not None:
                        if is_root:
                            gpu_targets.add(k_sym)
                        if k_sym in self.module.functions:
                            next_callees.append(k_sym)
                            if is_root and k_sym != cur_fn.name:
                                direct_callee_locs[k_sym] = self._norm_loc(
                                    self.module.functions[k_sym].loc
                                )
            return next_callees

        visited: set[str] = {fn.name}
        queue: list[str] = []
        for c_name in _collect_call_refs(fn, is_root=True):
            if c_name not in visited:
                visited.add(c_name)
                queue.append(c_name)

        while queue:
            cur_name = queue.pop(0)
            cur_fn = self.module.functions.get(cur_name)
            if cur_fn is None:
                continue
            for nxt in _collect_call_refs(cur_fn, is_root=False):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        callee_deps: list[dict[str, object]] = []
        for c_name in sorted(visited - {fn.name}):
            c_fn = self.module.functions[c_name]
            dep: dict[str, object] = {
                "name": c_name,
                "vir_digest": self._get_vir_digest(c_fn),
            }
            csum = self._summaries.get(c_name)
            if csum is not None:
                c_loc = self._norm_loc(c_fn.loc)
                req_snips = [
                    read_source_line(self._norm_loc(rl)) for _, rl in csum.requires_formulas
                ]
                fp_req_snips = [read_source_line(self._norm_loc(fr.loc)) for fr in csum.fp_requires]
                _, c_smem = self._fn_uses_addrspace3(c_fn)
                dep["ensures_verified"] = bool(csum.ensures_verified)
                dep["ensures_aligns"] = list(csum.ensures_aligns)
                dep["fp_ensures"] = (
                    serialize_fp_ensures(csum.fp_ensures) if csum.ensures_verified else None
                )
                dep["callee_param_names"] = extract_mojo_param_names(
                    c_loc, fn_name=c_fn.display_name
                )
                dep["callee_requires_snippets"] = [
                    *req_snips,
                    *fp_req_snips,
                ]
                dep["smem_context"] = [
                    [
                        g,
                        self.module.global_aligns.get(g, 0),
                        g in self.module.shared_globals,
                        g in self.module.external_shared_globals,
                    ]
                    for g in sorted(c_smem)
                ]
            callee_deps.append(dep)

        key = compute_fn_cache_key(
            fn_vir=fn_vir,
            source_file=self.module.source_file,
            timeout_ms=self.timeout_ms,
            max_paths=self.max_paths,
            collect_facts=self.collect_facts,
            mojo_param_names=mojo_param_names,
            smem_context=smem_context,
            global_strings_context=[[k, v] for k, v in sorted(global_strings_map.items())],
            gpu_kernel_targets=sorted(gpu_targets),
            callee_deps=callee_deps,
        )
        return key, direct_callee_locs

    def _verify_function(self, fn: VIRFunction) -> None:
        if not fn.blocks:
            return

        cache_key: str | None = None
        direct_callee_locs: dict[str, SourceLoc | None] = {}
        fn_norm_loc = self._norm_loc(fn.loc)
        fn_file_bases: dict[str, int] | None = None
        if self.cache is not None:
            fn_file_bases = compute_fn_file_bases(fn, norm_loc=self._norm_loc)
            cache_key, direct_callee_locs = self._compute_fn_cache_key(fn)
            raw_cached = self.cache.get_raw(cache_key)
            if raw_cached is not None:
                decoded = decode_cached_function_result(
                    raw_cached,
                    fn_loc=fn_norm_loc,
                    base_ir=fn.ir_define_line,
                    callee_locs=direct_callee_locs,
                    file_bases=fn_file_bases,
                )
                if decoded is not None:
                    self.report.obligations.extend(decoded.obligations)
                    for ax in decoded.axioms:
                        self._seen_axioms.add((ax.function, ax.loc, ax.reason))
                        self.report.axioms.append(ax)
                    self._called_functions.update(decoded.called_functions)
                    fn_sum = self._summaries.get(fn.name)
                    if fn_sum is not None:
                        fn_sum.ensures_verified = decoded.ensures_verified
                        fn_sum.fp_ensures = decoded.fp_ensures
                    if (
                        self.collect_facts
                        and self.report.proven_facts is not None
                        and decoded.proven_facts is not None
                    ):
                        self.report.proven_facts.functions[fn.name] = decoded.proven_facts
                    self._cache_hits += 1
                    return

        axioms_start = len(self.report.axioms)
        self._fn_called_functions = set()
        collect_body = (
            self.collect_facts
            and fn.display_name not in ("main", "__mojo_main_prototype")
            and not _user_fn_display_name(fn.display_name).startswith("__mv_dispatch_")
        )
        self._fn_collect_body = collect_body
        self._fn_facts_truncated = False
        self._fn_align_states = {}
        self._fn_branch_states = {}
        self._fn_div_rem_states = {}
        self._fn_reached_slice_markers = set()
        self._fn_slice_mem_states = {}
        self._fn_failed_z3_call_sites = set()
        self._fn_gpu_launch_sites = {}

        align_contracts = [
            inst.align
            for blk in fn.blocks
            for inst in blk.instructions
            if isinstance(inst, PtrContractInst)
            and inst.kind.endswith("_aligned")
            and inst.align > 0
        ]
        callee_ensures_aligns: list[int] = []
        for blk in fn.blocks:
            for inst in blk.instructions:
                if isinstance(inst, CallInst):
                    csum = self._summaries.get(inst.callee)
                    if csum is not None and csum.ensures_verified and csum.ensures_aligns:
                        callee_ensures_aligns.extend(csum.ensures_aligns)
        _, used_shared_globals = self._fn_uses_addrspace3(fn)
        smem_aligns = [
            self.module.global_aligns[g]
            for g in used_shared_globals
            if self.module.global_aligns.get(g, 0) >= 8
        ]
        has_ptrtoint = any(
            isinstance(inst, CastInst) and inst.op == "ptrtoint"
            for blk in fn.blocks
            for inst in blk.instructions
        )
        self._fn_has_any_contracts = collect_body and any(
            isinstance(inst, (ContractInst, PtrContractInst))
            for blk in fn.blocks
            for inst in blk.instructions
        )
        all_aligns = [
            *align_contracts,
            *callee_ensures_aligns,
            *(smem_aligns if self._fn_has_any_contracts else []),
        ]
        self._fn_has_align_contracts = collect_body and (
            bool(all_aligns) or (has_ptrtoint and self._fn_has_any_contracts)
        )
        self._fn_max_contract_align = (
            max([*all_aligns, 64])
            if (has_ptrtoint and self._fn_has_any_contracts)
            else (max(all_aligns) if all_aligns else 16)
        )
        self._fn_has_div_rem = collect_body and any(
            isinstance(inst, BinOpInst) and inst.op in ("sdiv", "srem") and inst.ir_line > 0
            for blk in fn.blocks
            for inst in blk.instructions
        )
        self._fn_ptr_array_allocas = {
            normalize_local_ssa_name(inst.dest)
            for blk in fn.blocks
            for inst in blk.instructions
            if isinstance(inst, UnknownInst)
            and inst.dest is not None
            and _ALLOCA_PTR_ARRAY_RE.search(inst.raw) is not None
        }
        self._fn_has_race_free = any(
            isinstance(inst, PtrContractInst) and inst.kind == "prove_race_free"
            for blk in fn.blocks
            for inst in blk.instructions
        )
        self._fn_smem_ssa_vars = (
            _compute_smem_ssa_vars(fn, self.module.shared_globals)
            if self._fn_has_race_free
            else set()
        )
        self._fn_smem_accesses = []
        self._fn_smem_seen_keys = set()
        self._fn_loop_phi_syms = {}
        self._fn_select_nonzero_guard = {}
        if self._fn_has_div_rem:
            icmp_zero: dict[str, tuple[str, str]] = {}
            for blk in fn.blocks:
                for inst in blk.instructions:
                    if isinstance(inst, ICmpInst) and inst.pred in ("eq", "ne"):
                        if inst.lhs.const_int == 0 and inst.rhs.var is not None:
                            icmp_zero[inst.dest] = (inst.pred, inst.rhs.var)
                        elif inst.rhs.const_int == 0 and inst.lhs.var is not None:
                            icmp_zero[inst.dest] = (inst.pred, inst.lhs.var)
            for blk in fn.blocks:
                for inst in blk.instructions:
                    if isinstance(inst, SelectInst) and inst.cond.var is not None:
                        cmp_info = icmp_zero.get(inst.cond.var)
                        if cmp_info is not None:
                            pred, d_var = cmp_info
                            if (
                                pred == "eq"
                                and inst.true_val.const_int == 1
                                and inst.false_val.var == d_var
                            ):
                                self._fn_select_nonzero_guard[inst.dest] = inst.false_val
                            elif (
                                pred == "ne"
                                and inst.false_val.const_int == 1
                                and inst.true_val.var == d_var
                            ):
                                self._fn_select_nonzero_guard[inst.dest] = inst.true_val

        dom, preds = _compute_dominators(fn)
        loops = _find_natural_loops(fn)
        self._fn_slice_meta = (
            _compute_slice_scope_meta(fn, loops, dom, preds) if collect_body else {}
        )

        fn_facts: ProvenFunctionFacts | None = None
        if self.collect_facts:
            fn_facts = self._extract_fn_signature_facts(fn)

        obs_start = len(self.report.obligations)
        relevant = self._relevant_blocks(fn, preds)
        if relevant:
            bmap = fn.block_map()
            fn_ipdom = _compute_ipdom(fn)
            env, _ = self._make_initial_env(fn, tag_prefix="arg")
            init_pc = self._initial_addrspace_constraints(fn, env, used_shared_globals)
            init_pc.extend(self._initial_gpu_sreg_constraints(fn, env))
            path_counter = [0]
            self._exec_block(
                fn=fn,
                bmap=bmap,
                dom=dom,
                loops=loops,
                relevant=relevant,
                fn_ipdom=fn_ipdom,
                block_label=fn.blocks[0].label,
                prev_label=None,
                env=env,
                pc=init_pc,
                active_loops=set(),
                path_counter=path_counter,
            )

        if self._fn_has_race_free:
            fn_disp_rf = _user_fn_display_name(fn.display_name)
            fn_obs = self.report.obligations[obs_start:]
            proven_unreach_rf = {
                ob.loc
                for ob in fn_obs
                if ob.function == fn_disp_rf
                and "verified_unreachable" in ob.detail
                and ob.status == "PROVEN"
            }
            failed_unreach_rf = {
                ob.loc
                for ob in fn_obs
                if ob.function == fn_disp_rf
                and "verified_unreachable" in ob.detail
                and ob.status != "PROVEN"
            }
            dead_blocks_rf = {
                blk.label
                for blk in fn.blocks
                if any(
                    isinstance(b_inst, ContractInst)
                    and b_inst.kind == "unreachable"
                    and self._norm_loc(b_inst.loc) in proven_unreach_rf
                    and self._norm_loc(b_inst.loc) not in failed_unreach_rf
                    for b_inst in blk.instructions
                )
            }
            phase_map = extract_barrier_phases(fn, dead_blocks=dead_blocks_rf)
            inst_id_phases: dict[int, int] = {}
            race_free_insts: list[PtrContractInst] = []
            for blk in fn.blocks:
                if blk.label in dead_blocks_rf:
                    continue
                for i_idx, b_inst in enumerate(blk.instructions):
                    pid = phase_map.get((blk.label, i_idx))
                    if pid is not None:
                        inst_id_phases[id(b_inst)] = pid
                    if isinstance(b_inst, PtrContractInst) and b_inst.kind == "prove_race_free":
                        race_free_insts.append(b_inst)
            for rf_inst in race_free_insts:
                self._prove_race_free(
                    fn=fn,
                    inst=rf_inst,
                    inst_phases=inst_id_phases,
                    loops=loops,
                    dead_blocks=dead_blocks_rf,
                    fn_obs=fn_obs,
                )

        if _has_unparsed_reachable_terminator(fn):
            self._fn_facts_truncated = True
            fn_disp = _user_fn_display_name(fn.display_name)
            entry_prefix_ids = {id(i) for i in _uncond_entry_prefix_insts(fn, loops)}
            for blk in fn.blocks:
                for inst in blk.instructions:
                    if isinstance(inst, ContractInst) and inst.kind == "axiom":
                        self._record_axiom(fn, inst)
                    elif (
                        isinstance(inst, PtrContractInst)
                        and _ptr_contract_role(inst.kind) == "axiom"
                    ):
                        self._record_axiom(
                            fn,
                            ContractInst(
                                kind="axiom",
                                cond=inst.ptr_a,
                                reason=inst.reason,
                                loc=inst.loc,
                            ),
                        )
            for blk in fn.blocks:
                for inst in blk.instructions:
                    if id(inst) in entry_prefix_ids:
                        continue
                    if isinstance(inst, ContractInst) and inst.kind in (
                        "prove",
                        "ensures",
                        "invariant",
                    ):
                        ob_kind: ObligationKind = "ensures" if inst.kind == "ensures" else "prove"
                        base_detail = (
                            "`mover.ensures(...)` postcondition"
                            if inst.kind == "ensures"
                            else (
                                "`mover.invariant(...)` obligation"
                                if inst.kind == "invariant"
                                else "`mover.prove(...)` obligation"
                            )
                        )
                        detail = f"{base_detail} (path_limit)"
                        existing_keys = [
                            sk
                            for sk in self._obligation_sites
                            if sk[0] == fn.name and len(sk[1]) >= 2 and sk[1][-1] == id(inst)
                        ]
                        target_keys = existing_keys or [(fn.name, ("inst", id(inst)))]
                        for sk in target_keys:
                            sk_kind: ObligationKind = (
                                "invariant_entry"
                                if sk[1][0] == "inv_entry"
                                else ("invariant_step" if sk[1][0] == "inv_step" else ob_kind)
                            )
                            ob_loc = self._norm_loc(inst.loc)
                            self._record_site_obligation(
                                sk,
                                ObligationResult(
                                    kind=sk_kind,
                                    function=fn_disp,
                                    loc=ob_loc,
                                    status="UNKNOWN",
                                    detail=detail,
                                    unknown_reason="path_limit",
                                    hint=build_obligation_hint(
                                        status="UNKNOWN",
                                        kind=sk_kind,
                                        detail=detail,
                                        counterexample={},
                                        unknown_reason="path_limit",
                                    ),
                                    candidate_preconditions=build_candidate_preconditions(
                                        status="UNKNOWN",
                                        kind=sk_kind,
                                        detail=detail,
                                        counterexample={},
                                        unknown_reason="path_limit",
                                        source_snippet=read_source_line(ob_loc),
                                    ),
                                ),
                            )
                    elif isinstance(inst, PtrContractInst) and _ptr_contract_role(inst.kind) in (
                        "prove",
                        "ensures",
                    ):
                        ptr_role = _ptr_contract_role(inst.kind)
                        ob_kind_ptr: Literal["prove", "ensures"] = (
                            "ensures" if ptr_role == "ensures" else "prove"
                        )
                        detail = (
                            f"`{_ptr_contract_label(inst)}` pointer postcondition (path_limit)"
                            if ptr_role == "ensures"
                            else f"`{_ptr_contract_label(inst)}` pointer obligation (path_limit)"
                        )
                        ptr_loc = self._norm_loc(inst.loc)
                        self._record_site_obligation(
                            (fn.name, ("inst", id(inst))),
                            ObligationResult(
                                kind=ob_kind_ptr,
                                function=fn_disp,
                                loc=ptr_loc,
                                status="UNKNOWN",
                                detail=detail,
                                unknown_reason="path_limit",
                                hint=build_obligation_hint(
                                    status="UNKNOWN",
                                    kind=ob_kind_ptr,
                                    detail=detail,
                                    counterexample={},
                                    unknown_reason="path_limit",
                                ),
                                candidate_preconditions=build_candidate_preconditions(
                                    status="UNKNOWN",
                                    kind=ob_kind_ptr,
                                    detail=detail,
                                    counterexample={},
                                    unknown_reason="path_limit",
                                    source_snippet=read_source_line(ptr_loc),
                                ),
                            ),
                        )
                    elif isinstance(inst, CallInst):
                        callee_sum = self._get_any_summary(inst.callee)
                        callee_target = inst.callee
                        if callee_sum is None and _is_gpu_enqueue_call(inst.callee):
                            k_sym = self._resolve_gpu_kernel_symbol_static(inst)
                            if k_sym is not None:
                                callee_sum = self._summaries.get(k_sym)
                                callee_target = k_sym
                        if callee_sum is not None:
                            self._mark_called(callee_target)
                            callee_disp = _user_fn_display_name(callee_sum.fn.display_name)
                            for req_idx, (_, req_loc) in enumerate(callee_sum.requires_formulas):
                                suffix = (
                                    f" (#{req_idx + 1})"
                                    if len(callee_sum.requires_formulas) > 1
                                    else ""
                                )
                                c_loc = self._norm_loc(req_loc)
                                c_snip = read_source_line(c_loc) if c_loc is not None else None
                                detail = (
                                    f"call to `{callee_disp}` satisfies `requires`"
                                    f"{suffix} (path_limit)"
                                )
                                call_ob_loc = self._norm_loc(inst.loc or req_loc)
                                self._record_site_obligation(
                                    (fn.name, ("call_req", id(inst), req_idx)),
                                    ObligationResult(
                                        kind="call_requires",
                                        function=fn_disp,
                                        loc=call_ob_loc,
                                        status="UNKNOWN",
                                        detail=detail,
                                        callee_loc=c_loc,
                                        callee_snippet=c_snip,
                                        unknown_reason="path_limit",
                                        hint=build_obligation_hint(
                                            status="UNKNOWN",
                                            kind="call_requires",
                                            detail=detail,
                                            counterexample={},
                                            unknown_reason="path_limit",
                                            callee_name=callee_disp,
                                            callee_snippet=c_snip,
                                        ),
                                        candidate_preconditions=build_candidate_preconditions(
                                            status="UNKNOWN",
                                            kind="call_requires",
                                            detail=detail,
                                            counterexample={},
                                            unknown_reason="path_limit",
                                            callee_name=callee_disp,
                                            callee_snippet=c_snip,
                                            source_snippet=read_source_line(call_ob_loc),
                                        ),
                                    ),
                                )
                            if (
                                not callee_sum.requires_formulas
                                and self._summary_has_call_obligations(callee_sum)
                            ):
                                c_loc = self._norm_loc(callee_sum.fn.loc)
                                c_snip = read_source_line(c_loc) if c_loc is not None else None
                                detail = (
                                    f"call to `{callee_disp}` passes `noundef` arguments "
                                    "to callee contracts (path_limit)"
                                )
                                noundef_loc = self._norm_loc(inst.loc or callee_sum.fn.loc)
                                self._record_site_obligation(
                                    (fn.name, ("call_req_noundef", id(inst))),
                                    ObligationResult(
                                        kind="call_requires",
                                        function=fn_disp,
                                        loc=noundef_loc,
                                        status="UNKNOWN",
                                        detail=detail,
                                        callee_loc=c_loc,
                                        callee_snippet=c_snip,
                                        unknown_reason="path_limit",
                                        hint=build_obligation_hint(
                                            status="UNKNOWN",
                                            kind="call_requires",
                                            detail=detail,
                                            counterexample={},
                                            unknown_reason="path_limit",
                                            callee_name=callee_disp,
                                            callee_snippet=c_snip,
                                        ),
                                        candidate_preconditions=build_candidate_preconditions(
                                            status="UNKNOWN",
                                            kind="call_requires",
                                            detail=detail,
                                            counterexample={},
                                            unknown_reason="path_limit",
                                            callee_name=callee_disp,
                                            callee_snippet=c_snip,
                                            source_snippet=read_source_line(noundef_loc),
                                        ),
                                    ),
                                )
            reach_fn = _compute_reachable_blocks(fn)
            bad_unparsed_inst: Instruction | None = None
            for blk in fn.blocks:
                for inst in blk.instructions:
                    if isinstance(inst, UnknownInst) and inst.raw.strip().startswith(
                        "__mover_ambiguous_val_id__"
                    ):
                        bad_unparsed_inst = inst
                        break
                    if blk.label in reach_fn and _is_ambiguous_or_unparsed_mover_inst(inst):
                        bad_unparsed_inst = inst
                        break
                if bad_unparsed_inst is not None:
                    break
            if bad_unparsed_inst is not None and all(
                ob.status == "PROVEN" for ob in self.report.obligations[obs_start:]
            ):
                bad_loc = self._norm_loc(getattr(bad_unparsed_inst, "loc", None) or fn.loc)
                detail = "unparsed or ambiguous contract/call instruction (path_limit)"
                self._record_site_obligation(
                    (fn.name, ("unparsed_mover_or_call", id(bad_unparsed_inst))),
                    ObligationResult(
                        kind="prove",
                        function=fn_disp,
                        loc=bad_loc,
                        status="UNKNOWN",
                        detail=detail,
                        unknown_reason="path_limit",
                        hint=build_obligation_hint(
                            status="UNKNOWN",
                            kind="prove",
                            detail=detail,
                            counterexample={},
                            unknown_reason="path_limit",
                        ),
                        candidate_preconditions=build_candidate_preconditions(
                            status="UNKNOWN",
                            kind="prove",
                            detail=detail,
                            counterexample={},
                            unknown_reason="path_limit",
                            source_snippet=read_source_line(bad_loc),
                        ),
                    ),
                )

        # Record CFG-reachable `verified_unreachable()` sites that no SAT path reached:
        # PROVEN dead if exploration was exhaustive, else UNKNOWN (path_limit, fail-closed).
        reach_fn_unreach = _compute_reachable_blocks(fn)
        fn_disp_unreach = _user_fn_display_name(fn.display_name)
        for blk in fn.blocks:
            if blk.label not in reach_fn_unreach:
                continue
            for inst in blk.instructions:
                if isinstance(inst, ContractInst) and inst.kind == "unreachable":
                    site_key = (fn.name, ("inst", id(inst)))
                    if site_key not in self._obligation_sites:
                        if self._fn_facts_truncated:
                            detail = "`mover.verified_unreachable()` reachability (path_limit)"
                            unreach_loc = self._norm_loc(inst.loc)
                            self._record_site_obligation(
                                site_key,
                                ObligationResult(
                                    kind="prove",
                                    function=fn_disp_unreach,
                                    loc=unreach_loc,
                                    status="UNKNOWN",
                                    detail=detail,
                                    unknown_reason="path_limit",
                                    hint=build_obligation_hint(
                                        status="UNKNOWN",
                                        kind="prove",
                                        detail=detail,
                                        counterexample={},
                                        unknown_reason="path_limit",
                                    ),
                                    candidate_preconditions=build_candidate_preconditions(
                                        status="UNKNOWN",
                                        kind="prove",
                                        detail=detail,
                                        counterexample={},
                                        unknown_reason="path_limit",
                                        source_snippet=read_source_line(unreach_loc),
                                    ),
                                ),
                            )
                        else:
                            self._record_site_obligation(
                                site_key,
                                ObligationResult(
                                    kind="prove",
                                    function=fn_disp_unreach,
                                    loc=self._norm_loc(inst.loc),
                                    status="PROVEN",
                                    detail=(
                                        "`mover.verified_unreachable()` "
                                        "unreachable branch proved dead"
                                    ),
                                ),
                            )

        # Run sound IEEE-754 abstract-interpretation pass for F13 float contracts & FMF.
        fn_sum = self._summaries.get(fn.name)
        fp_disjoint_pairs: set[tuple[str, str]] = set()
        if fn_facts is not None and fn_facts.param_noalias:
            noalias_list = sorted(fn_facts.param_noalias)
            for idx_a in range(len(noalias_list)):
                for idx_b in range(idx_a + 1, len(noalias_list)):
                    pa = fn.params[noalias_list[idx_a]].name
                    pb = fn.params[noalias_list[idx_b]].name
                    fp_disjoint_pairs.add((pa, pb))
                    fp_disjoint_pairs.add((pb, pa))

        callee_fp_reqs: dict[str, list[FPRequiresSummary]] = {
            cname: csum.fp_requires for cname, csum in self._summaries.items() if csum.fp_requires
        }

        param_name_to_idx_fp = {p.name: i for i, p in enumerate(fn.params)}

        def _query_int_sign_for_fp(op: Operand, is_unsigned: bool) -> tuple[bool, bool, bool]:
            if op.var is None:
                return False, is_unsigned, False
            p_idx = param_name_to_idx_fp.get(op.var)
            if p_idx is None:
                return False, is_unsigned, False
            if fn_facts is not None and p_idx in fn_facts.param_ranges:
                bits_r, lo_inc, hi_exc = fn_facts.param_ranges[p_idx]
                smin = -(1 << (bits_r - 1))
                smax = (1 << (bits_r - 1)) - 1
                hi_inc = smax if hi_exc == smin else (hi_exc - 1)
                if lo_inc <= hi_inc:
                    is_pos = lo_inc > 0
                    is_nonneg = is_unsigned or lo_inc >= 0
                    fits_half = (
                        (lo_inc >= 0 and hi_inc <= 65504)
                        if is_unsigned
                        else (lo_inc >= -65504 and hi_inc <= 65504)
                    )
                    return is_pos, is_nonneg, fits_half
            if fn_sum is not None and p_idx < len(fn_sum.summary_param_syms):
                sym = fn_sum.summary_param_syms[p_idx]
                assumps = [
                    *(f for f, _ in fn_sum.requires_formulas),
                    *fn_sum.entry_axiom_formulas,
                ]
                if assumps and isinstance(sym, z3.BitVecRef) and self._is_sat(assumps):
                    bits = sym.size()
                    zero = z3.BitVecVal(0, bits)
                    if is_unsigned:
                        is_pos = self._check_entails(assumps, z3.UGT(sym, zero))
                        is_nonneg = True
                        fits_half = (
                            self._check_entails(assumps, z3.ULE(sym, z3.BitVecVal(65504, bits)))
                            if bits > 16
                            else False
                        )
                    else:
                        is_pos = self._check_entails(assumps, sym > zero)
                        is_nonneg = is_pos or self._check_entails(assumps, sym >= zero)
                        fits_half = (
                            self._check_entails(
                                assumps,
                                z3.And(
                                    sym >= z3.BitVecVal(-65504, bits),
                                    sym <= z3.BitVecVal(65504, bits),
                                ),
                            )
                            if bits > 16
                            else False
                        )
                    return is_pos, is_nonneg, fits_half
            return False, is_unsigned, False

        fp_fn_disp = _user_fn_display_name(fn.display_name)
        callee_written_params: dict[str, set[int] | None] = {
            cname: summarize_fn_write_params(cfn)
            for cname, cfn in self.module.functions.items()
            if cfn.blocks
        }
        callee_fp_ens: dict[str, FPEnsuresSummary] = {
            cname: csum.fp_ensures
            for cname, csum in self._summaries.items()
            if csum.ensures_verified and csum.fp_ensures is not None
        }
        reach_for_nonuser_fp = _compute_reachable_blocks(fn)
        for blk in fn.blocks:
            if blk.label not in reach_for_nonuser_fp:
                continue
            for inst in blk.instructions:
                if not isinstance(inst, CallInst):
                    continue
                cname = inst.callee
                if cname in self._summaries or cname in callee_fp_ens:
                    continue
                nsum = self._get_nonuser_summary(cname)
                if nsum is None:
                    continue
                if nsum.ensures_verified and nsum.fp_ensures is not None:
                    callee_fp_ens[cname] = nsum.fp_ensures
                    continue
                cfn = nsum.fn
                if (
                    cfn.ret_ty.kind in ("float", "ptr", "struct")
                    and not nsum.has_unreachable
                    and not nsum.requires_formulas
                    and not nsum.fp_requires
                    and not nsum.entry_axiom_formulas
                    and not _fn_has_any_axiom_or_requires(cfn)
                    and self._is_tiny_pure_nonuser_helper(cfn)
                ):
                    fp_sub = analyze_function_fp(
                        cfn,
                        fn_display_name=cfn.display_name,
                        disjoint_ptr_pairs=set(),
                        callee_fp_requires={},
                        callee_written_params=callee_written_params,
                        norm_loc=self._norm_loc,
                        infer_return_ensures=True,
                    )
                    if (
                        not fp_sub.axioms
                        and all(ob.status == "PROVEN" for ob in fp_sub.obligations)
                        and fp_sub.fp_ensures is not None
                    ):
                        nsum.fp_ensures = fp_sub.fp_ensures
                        nsum.ensures_verified = True
                        callee_fp_ens[cname] = fp_sub.fp_ensures
        for cname, nsum in self._nonuser_summaries.items():
            if (
                cname not in callee_fp_ens
                and nsum is not None
                and nsum.ensures_verified
                and nsum.fp_ensures is not None
            ):
                callee_fp_ens[cname] = nsum.fp_ensures
        fp_res = analyze_function_fp(
            fn,
            fn_display_name=fp_fn_disp,
            disjoint_ptr_pairs=fp_disjoint_pairs,
            callee_fp_requires=callee_fp_reqs,
            callee_written_params=callee_written_params,
            callee_fp_ensures=callee_fp_ens,
            failed_z3_call_sites=self._fn_failed_z3_call_sites,
            gpu_launch_sites=self._fn_gpu_launch_sites,
            query_int_sign=_query_int_sign_for_fp,
            norm_loc=self._norm_loc,
        )
        for fp_ob in fp_res.obligations:
            self.report.obligations.append(fp_ob)
        if callee_fp_reqs:
            reach_fp = _compute_reachable_blocks(fn)
            for blk in fn.blocks:
                if blk.label not in reach_fp:
                    continue
                for inst in blk.instructions:
                    if isinstance(inst, CallInst) and inst.callee in callee_fp_reqs:
                        self._mark_called(inst.callee)
        for ax_reason, ax_loc, _ax_detail in fp_res.axioms:
            self.report.axioms.append(
                AxiomRecord(function=fp_fn_disp, loc=ax_loc, reason=ax_reason)
            )

        fn_ok = all(ob.status == "PROVEN" for ob in self.report.obligations[obs_start:])
        if fn_sum is not None:
            fn_sum.ensures_verified = fn_ok and not self._fn_facts_truncated
            fn_sum.fp_ensures = fp_res.fp_ensures if fn_sum.ensures_verified else None
        if (
            self.collect_facts
            and fn_facts is not None
            and self.report.proven_facts is not None
            and fn_ok
            and not self._fn_facts_truncated
        ):
            fn_facts.mem_align_upgrades = {
                ln: align for ln, align in self._fn_align_states.items() if align > 0
            }
            fn_facts.branch_folds = {
                ln: val for ln, val in self._fn_branch_states.items() if isinstance(val, bool)
            }
            for ln, acc in sorted(self._fn_div_rem_states.items()):
                if acc.seen_paths >= 1 and acc.nonneg_all:
                    c_shift = acc.const_shift if isinstance(acc.const_shift, int) else None
                    fn_facts.div_rem_rewrites[ln] = DivRemRewriteFact(
                        ir_line=ln,
                        op=acc.op,
                        nonneg_operands=True,
                        exact_div=(acc.op == "sdiv" and acc.exact_all),
                        const_pow2_shift=c_shift,
                        dynamic_pow2_divisor=(acc.pow2_all and c_shift is None),
                        select_divisor_nonzero=acc.select_divisor_nonzero_all,
                    )
            scopes: list[DisjointSliceScopeFact] = []
            for marker_line in sorted(self._fn_slice_meta):
                if marker_line not in self._fn_reached_slice_markers:
                    continue
                is_entry, dom_lines = self._fn_slice_meta[marker_line]
                lhs_lines = frozenset(
                    ln
                    for ln in dom_lines
                    if self._fn_slice_mem_states.get((marker_line, ln)) == "LHS"
                )
                rhs_lines = frozenset(
                    ln
                    for ln in dom_lines
                    if self._fn_slice_mem_states.get((marker_line, ln)) == "RHS"
                )
                if lhs_lines and rhs_lines and not (lhs_lines & rhs_lines):
                    scopes.append(
                        DisjointSliceScopeFact(
                            marker_ir_line=marker_line,
                            is_function_entry=is_entry,
                            lhs_LoadStoreLines=lhs_lines,
                            rhs_LoadStoreLines=rhs_lines,
                        )
                    )
            fn_facts.disjoint_slice_scopes = tuple(scopes)
            fn_facts.fp_fast_math_flags = dict(fp_res.fp_fast_math_flags)
            self.report.proven_facts.functions[fn.name] = fn_facts

        if self.cache is not None and cache_key is not None:
            self._cache_misses += 1
            stored_facts = (
                self.report.proven_facts.functions.get(fn.name)
                if (self.collect_facts and self.report.proven_facts is not None)
                else None
            )
            payload = encode_cached_function_result(
                key=cache_key,
                fn_loc=fn_norm_loc,
                base_ir=fn.ir_define_line,
                callee_locs=direct_callee_locs,
                file_bases=fn_file_bases,
                obligations=self.report.obligations[obs_start:],
                axioms=self.report.axioms[axioms_start:],
                called_functions=sorted(self._fn_called_functions),
                ensures_verified=bool(fn_sum.ensures_verified) if fn_sum is not None else False,
                fp_ensures=fn_sum.fp_ensures if fn_sum is not None else None,
                proven_facts=stored_facts,
            )
            self.cache.put_raw(cache_key, payload)

    def _mark_called(self, fn_name: str) -> None:
        """Record `fn_name` as called both module-wide and by the current function."""
        self._called_functions.add(fn_name)
        self._fn_called_functions.add(fn_name)

    def _has_any_tainted_call_arg(
        self,
        actual_args: tuple[Operand, ...],
        env: _SymbolicEnv,
        pc: list[z3.BoolRef] | None = None,
    ) -> bool:
        entails_fn = (lambda g: self._check_entails(pc, g)) if pc is not None else None
        for arg in actual_args:
            if self._is_operand_tainted_on_path(arg, env, pc):
                return True
            if _is_tracked_agg_type(arg.ty):
                leaves, is_complete = _expand_agg_leaf_types(arg.ty)
                if not is_complete:
                    orig_a = (
                        env.struct_origins.get(arg.var, (arg.var, ()))[0]
                        if (arg.var is not None and arg.var.startswith("%"))
                        else ""
                    )
                    if not orig_a or orig_a in env.constructed_aggs:
                        return True
                else:
                    for leaf_path, leaf_ty in leaves:
                        if (
                            _resolve_struct_leaf(
                                arg, leaf_path, leaf_ty, env, self.fresh, entails_fn=entails_fn
                            )
                            is None
                        ):
                            return True
            elif arg.var is not None and arg.var in env.constructed_aggs:
                return True
        return False

    def _is_tiny_pure_nonuser_helper(
        self,
        callee_fn: VIRFunction,
        _seen: frozenset[str] = frozenset(),
    ) -> bool:
        """Fail-closed purity, acyclicity, and size gate for stdlib/MAX helper summaries."""
        if callee_fn.name in _seen or len(_seen) >= 4:
            return False
        if not callee_fn.blocks:
            return False
        if len(callee_fn.blocks) > 8:
            return False
        if sum(len(b.instructions) for b in callee_fn.blocks) > 64:
            return False
        if _find_natural_loops(callee_fn):
            return False
        reach = _compute_reachable_blocks(callee_fn)
        if _has_unparsed_reachable_terminator(callee_fn, reach):
            return False
        if summarize_fn_write_params(callee_fn) != set():
            return False
        if _fn_has_any_axiom_or_requires(callee_fn):
            return False
        next_seen = _seen | {callee_fn.name}
        for blk in callee_fn.blocks:
            for inst in blk.instructions:
                if isinstance(inst, UnknownInst):
                    raw_s = inst.raw.strip()
                    if any(
                        tok in raw_s
                        for tok in (
                            "store ",
                            "atomicrmw",
                            "cmpxchg",
                            "invoke ",
                            "callbr ",
                            "asm ",
                        )
                    ):
                        return False
                elif isinstance(inst, CallInst):
                    if inst.callee.startswith(_PURE_LLVM_INTRINSIC_PREFIXES):
                        continue
                    sub_fn = self.module.functions.get(inst.callee)
                    if sub_fn is None or not self._is_tiny_pure_nonuser_helper(sub_fn, next_seen):
                        return False
        return True

    def _get_nonuser_summary(self, callee_name: str) -> _FunctionSummary | None:
        if callee_name in self._nonuser_summaries:
            return self._nonuser_summaries[callee_name]
        if callee_name in self._building_nonuser:
            return None
        callee_fn = self.module.functions.get(callee_name)
        if (
            callee_fn is None
            or not callee_fn.blocks
            or callee_fn.name.startswith(("llvm.", "__mover_"))
        ):
            self._nonuser_summaries[callee_name] = None
            return None
        is_stdlib_helper = callee_fn.name.startswith(("std::", "KGEN_")) or (
            callee_fn.loc is not None
            and (callee_fn.loc.file.startswith("Mojo/stdlib/") or "/stdlib/" in callee_fn.loc.file)
        )
        if is_stdlib_helper and (
            len(self._building_nonuser) >= 4 or not self._is_tiny_pure_nonuser_helper(callee_fn)
        ):
            self._nonuser_summaries[callee_name] = None
            return None
        self._building_nonuser.add(callee_name)
        try:
            nsum = self._build_summary(callee_fn)
        finally:
            self._building_nonuser.discard(callee_name)
        if is_stdlib_helper and (
            nsum.has_unreachable
            or nsum.requires_formulas
            or nsum.fp_requires
            or nsum.entry_axiom_formulas
        ):
            self._nonuser_summaries[callee_name] = None
            return None
        self._nonuser_summaries[callee_name] = nsum
        return nsum

    def _bind_unsummarized_call_dest(
        self,
        inst: CallInst,
        env: _SymbolicEnv,
        *,
        tag: str,
        pc: list[z3.BoolRef] | None = None,
    ) -> None:
        _invalidate_call_ptr_slots(inst, env)
        if inst.dest is None:
            return
        if not (_is_gpu_alloc_call(inst.callee) or _is_gpu_load_fn_call(inst.callee)):
            nsum = self._get_nonuser_summary(inst.callee)
            if nsum is not None:
                actual_vals = [_eval_operand(arg, env, self.fresh) for arg in inst.args]
                subs = self._build_callee_subs(nsum, inst.args, actual_vals, env, pc=pc)
                self._bind_summarized_call_dest(
                    inst,
                    nsum,
                    subs,
                    env,
                    tag=tag,
                    trust_pure_struct_dataflow=(
                        not nsum.has_unreachable
                        and not nsum.entry_axiom_formulas
                        and not nsum.requires_formulas
                        and not nsum.fp_requires
                        and not _fn_has_any_axiom_or_requires(nsum.fn)
                    ),
                    pc=pc,
                )
                return
        if _is_gpu_alloc_call(inst.callee) or _is_gpu_load_fn_call(inst.callee):
            has_tainted_arg = self._has_any_tainted_call_arg(inst.args[1:], env, pc=pc)
        else:
            has_tainted_arg = self._has_any_tainted_call_arg(inst.args, env, pc=pc)
        if _is_tracked_agg_type(inst.ret_ty):
            _clear_undef_dest(inst.dest, env)
            _purge_struct_dest(inst.dest, env)
            env.constructed_aggs.add(inst.dest)
            env.values[inst.dest] = self.fresh.for_type(inst.ret_ty, tag=tag)
            ret_leaves, ret_complete = _expand_agg_leaf_types(inst.ret_ty)
            if not has_tainted_arg and ret_complete:
                for leaf_path, leaf_ty in ret_leaves:
                    if _is_tracked_agg_type(leaf_ty) or leaf_ty.kind == "void":
                        continue
                    f_tag = f"{tag}_{inst.dest.lstrip('%')}_f{'_'.join(str(x) for x in leaf_path)}"
                    env.struct_fields[(inst.dest, leaf_path)] = self.fresh.for_type(
                        leaf_ty, tag=f_tag
                    )
                    if leaf_ty.kind == "ptr":
                        env.struct_ptr_bases[(inst.dest, leaf_path)] = self.fresh.bv(
                            64, tag=f"sbase_{inst.dest.lstrip('%')}"
                        )
                        env.struct_ptr_offsets[(inst.dest, leaf_path)] = self.fresh.bv(
                            64, tag=f"soff_{inst.dest.lstrip('%')}"
                        )
                if _is_gpu_alloc_call(inst.callee) and pc is not None:
                    buf_leaf = (2, 0)
                    if (inst.dest, buf_leaf) in env.struct_fields and (
                        inst.dest,
                        buf_leaf,
                    ) in env.struct_ptr_bases:
                        buf_addr = _as_bv(env.struct_fields[(inst.dest, buf_leaf)], 64)
                        buf_base = env.struct_ptr_bases[(inst.dest, buf_leaf)]
                        env.struct_ptr_offsets[(inst.dest, buf_leaf)] = z3.BitVecVal(0, 64)
                        alloc_constrs: list[z3.BoolRef] = [
                            (buf_addr & z3.BitVecVal(255, 64)) == z3.BitVecVal(0, 64),
                            buf_addr != z3.BitVecVal(0, 64),
                        ]
                        for prev_base in env.alloc_ptr_bases:
                            alloc_constrs.append(buf_base != prev_base)
                        alloc_conj = z3.And(*alloc_constrs)
                        is_err = env.struct_fields.get((inst.dest, (0,)))
                        if is_err is not None and z3.is_bool(is_err):
                            pc.append(cast(z3.BoolRef, z3.Implies(z3.Not(is_err), alloc_conj)))
                        elif is_err is not None and z3.is_bv(is_err):
                            is_err_bv = cast(z3.BitVecRef, is_err)
                            pc.append(
                                cast(
                                    z3.BoolRef,
                                    z3.Implies(
                                        is_err_bv == z3.BitVecVal(0, is_err_bv.size()), alloc_conj
                                    ),
                                )
                            )
                        else:
                            pc.append(alloc_conj)
                        env.alloc_ptr_bases.append(buf_base)
                elif _is_gpu_load_fn_call(inst.callee):
                    k_sym = self._resolve_gpu_kernel_symbol_static(inst)
                    if k_sym is not None:
                        for leaf_path, leaf_ty in ret_leaves:
                            if leaf_path and leaf_path[0] == 1 and leaf_ty.kind == "ptr":
                                handle_val = env.struct_fields.get((inst.dest, leaf_path))
                                if handle_val is not None:
                                    self._pinned_z3_refs.append(handle_val)
                                    self._gpu_func_handles[handle_val.get_id()] = k_sym
                                    break
            return
        if not inst.args and inst.callee.startswith(
            (
                "llvm.nvvm.read.ptx.sreg.",
                "llvm.amdgcn.workitem.id.",
                "llvm.amdgcn.workgroup.id.",
            )
        ):
            _clear_undef_dest(inst.dest, env)
            _purge_struct_dest(inst.dest, env)
            sreg_key = f"__gpu_sreg__:{inst.callee}"
            cached = env.values.get(sreg_key)
            if cached is None:
                short = inst.callee.rsplit(".sreg.", 1)[-1].rsplit(".amdgcn.", 1)[-1]
                cached = self.fresh.for_type(inst.ret_ty, tag=short.replace(".", "_"))
                env.values[sreg_key] = cached
                env.named_inputs[short] = cached
            env.values[inst.dest] = cached
            return
        if has_tainted_arg:
            _purge_struct_dest(inst.dest, env)
            env.values.pop(inst.dest, None)
            env.ptr_bases.pop(inst.dest, None)
            env.ptr_offsets.pop(inst.dest, None)
            env.ptr_root_addrs.pop(inst.dest, None)
            env.cond_undef_vars.pop(inst.dest, None)
            env.undef_vars.add(inst.dest)
            return
        _clear_undef_dest(inst.dest, env)
        _purge_struct_dest(inst.dest, env)
        env.values[inst.dest] = self.fresh.for_type(inst.ret_ty, tag=tag)

    def _build_callee_subs(
        self,
        summary: _FunctionSummary,
        actual_args: tuple[Operand, ...],
        actual_vals: list[Z3Val],
        env: _SymbolicEnv,
        *,
        pc: list[z3.BoolRef] | None = None,
    ) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
        subs: list[tuple[z3.ExprRef, z3.ExprRef]] = []
        for p, p_sym, actual_arg, actual_val in zip(
            summary.fn.params, summary.summary_param_syms, actual_args, actual_vals, strict=False
        ):
            p_key = normalize_local_ssa_name(p.name)
            arg_is_tainted = self._is_operand_tainted_on_path(actual_arg, env, pc)
            if arg_is_tainted:
                sub_v = self.fresh.for_type(p.ty, tag="tainted_arg")
                self._mark_tainted_undef_sym(sub_v)
            else:
                sub_v = actual_val
            if p_sym.sort() == sub_v.sort():
                subs.append((p_sym, sub_v))
            sum_pbase = summary.summary_param_bases.get(p_key)
            if sum_pbase is not None:
                if arg_is_tainted:
                    caller_pbase = self.fresh.bv(64, tag="tainted_pbase")
                    self._mark_tainted_undef_sym(caller_pbase)
                else:
                    caller_pbase = _get_ptr_base(actual_arg, env, self.fresh)
                subs.append((sum_pbase, caller_pbase))
            sum_poff = summary.summary_param_offsets.get(p_key)
            if sum_poff is not None:
                if arg_is_tainted:
                    caller_poff = self.fresh.bv(64, tag="tainted_poff")
                    self._mark_tainted_undef_sym(caller_poff)
                else:
                    caller_poff = _get_ptr_offset(actual_arg, env, self.fresh)
                subs.append((sum_poff, caller_poff))
        for (p_name, indices), sum_fsym in summary.summary_struct_fields.items():
            for p, actual_arg in zip(summary.fn.params, actual_args, strict=False):
                if normalize_local_ssa_name(p.name) == p_name:
                    field_ty = (
                        I1_TYPE
                        if z3.is_bool(sum_fsym)
                        else VIRType(
                            kind="int",
                            bits=cast(z3.BitVecRef, sum_fsym).size() if z3.is_bv(sum_fsym) else 64,
                        )
                    )
                    if (
                        actual_arg.var is not None
                        and actual_arg.var.startswith("%")
                        and not self._is_operand_tainted_on_path(actual_arg, env, pc)
                    ):
                        orig_agg, orig_prefix = env.struct_origins.get(
                            actual_arg.var, (actual_arg.var, ())
                        )
                        lookup_agg = orig_agg
                        lookup_indices = (*orig_prefix, *indices)
                        caller_fsym: Z3Val | None = None
                        if (
                            lookup_agg not in env.undef_vars
                            and lookup_agg not in env.cond_undef_vars
                        ):
                            caller_fsym = env.struct_fields.get((lookup_agg, lookup_indices))
                            if (
                                caller_fsym is None
                                and pc is not None
                                and (lookup_agg, lookup_indices) in env.struct_cond_undef_fields
                            ):
                                cu_leaf = env.struct_cond_undef_fields[(lookup_agg, lookup_indices)]
                                if self._check_entails(pc, _cond_undef_defined_guard(cu_leaf)):
                                    caller_fsym = _eval_cond_undef(cu_leaf, self.fresh)
                        if caller_fsym is None:
                            tag_idx = "_".join(str(x) for x in lookup_indices)
                            caller_fsym = self.fresh.for_type(field_ty, tag=f"cfield_{tag_idx}")
                            if (
                                lookup_agg not in env.constructed_aggs
                                and lookup_agg not in env.undef_vars
                                and lookup_agg not in env.cond_undef_vars
                            ):
                                env.struct_fields[(lookup_agg, lookup_indices)] = caller_fsym
                                param_info = env.param_display_names.get(lookup_agg)
                                if param_info is not None:
                                    p_friendly, p_ty = param_info
                                    leaf_ty = _descend_agg_type(p_ty, lookup_indices)
                                    if leaf_ty is None or not _is_tracked_agg_type(leaf_ty):
                                        env.named_inputs[
                                            _format_param_struct_field_name(
                                                p_friendly, p_ty, lookup_indices
                                            )
                                        ] = caller_fsym
                            else:
                                self._mark_tainted_undef_sym(caller_fsym)
                    else:
                        caller_fsym = self.fresh.for_type(field_ty, tag="cfield_undef")
                        self._mark_tainted_undef_sym(caller_fsym)
                    if sum_fsym.sort() == caller_fsym.sort():
                        subs.append((sum_fsym, caller_fsym))
        for (p_name, indices), sum_sbase in summary.summary_struct_ptr_bases.items():
            for p, actual_arg in zip(summary.fn.params, actual_args, strict=False):
                if normalize_local_ssa_name(p.name) == p_name:
                    if (
                        actual_arg.var is not None
                        and actual_arg.var.startswith("%")
                        and not self._is_operand_tainted_on_path(actual_arg, env, pc)
                    ):
                        orig_agg, orig_prefix = env.struct_origins.get(
                            actual_arg.var, (actual_arg.var, ())
                        )
                        lookup_agg = orig_agg
                        lookup_indices = (*orig_prefix, *indices)
                        caller_sbase = (
                            None
                            if lookup_agg in env.undef_vars or lookup_agg in env.cond_undef_vars
                            else env.struct_ptr_bases.get((lookup_agg, lookup_indices))
                        )
                        if caller_sbase is None:
                            tag_idx = "_".join(str(x) for x in lookup_indices)
                            caller_sbase = self.fresh.bv(
                                64, tag=f"csbase_{lookup_agg.lstrip('%')}_{tag_idx}"
                            )
                            if (
                                lookup_agg not in env.constructed_aggs
                                and lookup_agg not in env.undef_vars
                                and lookup_agg not in env.cond_undef_vars
                            ):
                                env.struct_ptr_bases[(lookup_agg, lookup_indices)] = caller_sbase
                            else:
                                self._mark_tainted_undef_sym(caller_sbase)
                    else:
                        caller_sbase = self.fresh.bv(64, tag="csbase_undef")
                        self._mark_tainted_undef_sym(caller_sbase)
                    subs.append((sum_sbase, caller_sbase))
        for (p_name, indices), sum_soff in summary.summary_struct_ptr_offsets.items():
            for p, actual_arg in zip(summary.fn.params, actual_args, strict=False):
                if normalize_local_ssa_name(p.name) == p_name:
                    if (
                        actual_arg.var is not None
                        and actual_arg.var.startswith("%")
                        and not self._is_operand_tainted_on_path(actual_arg, env, pc)
                    ):
                        orig_agg, orig_prefix = env.struct_origins.get(
                            actual_arg.var, (actual_arg.var, ())
                        )
                        lookup_agg = orig_agg
                        lookup_indices = (*orig_prefix, *indices)
                        caller_soff = (
                            None
                            if lookup_agg in env.undef_vars or lookup_agg in env.cond_undef_vars
                            else env.struct_ptr_offsets.get((lookup_agg, lookup_indices))
                        )
                        if caller_soff is None:
                            tag_idx = "_".join(str(x) for x in lookup_indices)
                            caller_soff = self.fresh.bv(
                                64, tag=f"csoff_{lookup_agg.lstrip('%')}_{tag_idx}"
                            )
                            if (
                                lookup_agg not in env.constructed_aggs
                                and lookup_agg not in env.undef_vars
                                and lookup_agg not in env.cond_undef_vars
                            ):
                                env.struct_ptr_offsets[(lookup_agg, lookup_indices)] = caller_soff
                            else:
                                self._mark_tainted_undef_sym(caller_soff)
                    else:
                        caller_soff = self.fresh.bv(64, tag="csoff_undef")
                        self._mark_tainted_undef_sym(caller_soff)
                    subs.append((sum_soff, caller_soff))
        return subs

    def _tainted_formal_src_ids(self, subs: list[tuple[z3.ExprRef, z3.ExprRef]]) -> set[int]:
        if not self._tainted_undef_sym_ids:
            return set()
        return {src.get_id() for src, dst in subs if dst.get_id() in self._tainted_undef_sym_ids}

    @staticmethod
    def _exprs_mention_any_id(exprs: Iterable[z3.ExprRef], target_ids: set[int]) -> bool:
        if not target_ids:
            return False
        return any(sym.get_id() in target_ids for sym in _collect_uninterpreted_leaves(exprs))

    def _alpha_freshen_call_subs(
        self,
        exprs: Iterable[z3.ExprRef],
        subs: list[tuple[z3.ExprRef, z3.ExprRef]],
    ) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
        """Alpha-freshen any internal/existential Z3 leaf symbols not bound by `subs`."""
        bound_ids = {src.get_id() for src, _ in subs}
        call_subs = list(subs)
        for sym in _collect_uninterpreted_leaves(exprs):
            sid = sym.get_id()
            if sid in bound_ids:
                continue
            bound_ids.add(sid)
            if z3.is_bv(sym):
                fresh_sk: z3.ExprRef = self.fresh.bv(cast(z3.BitVecRef, sym).size(), "sk")
            elif z3.is_bool(sym):
                fresh_sk = self.fresh.bool("sk")
            elif z3.is_int(sym):
                fresh_sk = z3.FreshInt("sk")
            else:
                fresh_sk = z3.FreshConst(sym.sort(), "sk")
            call_subs.append((sym, fresh_sk))
        return call_subs

    def _instantiate_callee_req(
        self,
        req_formula: z3.BoolRef,
        subs: list[tuple[z3.ExprRef, z3.ExprRef]],
    ) -> z3.BoolRef:
        tainted_src_ids = self._tainted_formal_src_ids(subs)
        if tainted_src_ids and self._exprs_mention_any_id([req_formula], tainted_src_ids):
            return self.fresh.bool("undef_req")
        call_subs = self._alpha_freshen_call_subs([req_formula], subs)
        return (
            cast(z3.BoolRef, z3.substitute(req_formula, *call_subs)) if call_subs else req_formula
        )

    def _build_call_ensures_postcond(
        self,
        summary: _FunctionSummary,
        subs: list[tuple[z3.ExprRef, z3.ExprRef]],
        ret_sym: Z3Val | None,
        *,
        precomputed_call_subs: list[tuple[z3.ExprRef, z3.ExprRef]] | None = None,
        ret_base_sym: z3.BitVecRef | None = None,
        ret_off_sym: z3.BitVecRef | None = None,
    ) -> z3.BoolRef | None:
        if (
            summary.may_return_undef
            or not summary.return_summaries
            or not any(ens for _, _, ens in summary.return_summaries)
        ):
            return None
        has_ptr_meta = (
            ret_base_sym is not None
            and ret_off_sym is not None
            and len(summary.ptr_return_bases) == len(summary.return_summaries)
            and len(summary.ptr_return_offsets) == len(summary.return_summaries)
        )
        all_exprs: list[z3.ExprRef] = []
        for idx, (path_f, ret_v, ens_list) in enumerate(summary.return_summaries):
            all_exprs.append(path_f)
            if ret_v is not None and ret_sym is not None:
                all_exprs.append(ret_v)
            all_exprs.extend(ens_list)
            if has_ptr_meta:
                pb_i = summary.ptr_return_bases[idx]
                po_i = summary.ptr_return_offsets[idx]
                if pb_i is not None:
                    all_exprs.append(pb_i)
                if po_i is not None:
                    all_exprs.append(po_i)
        tainted_src_ids = self._tainted_formal_src_ids(subs)
        if tainted_src_ids and self._exprs_mention_any_id(all_exprs, tainted_src_ids):
            return None
        call_subs = (
            precomputed_call_subs
            if precomputed_call_subs is not None
            else self._alpha_freshen_call_subs(all_exprs, subs)
        )
        disjuncts: list[z3.BoolRef] = []
        for idx, (path_f, ret_v, ens_list) in enumerate(summary.return_summaries):
            clauses: list[z3.BoolRef] = [
                cast(z3.BoolRef, z3.substitute(path_f, *call_subs)) if call_subs else path_f
            ]
            if ret_sym is not None and ret_v is not None:
                sub_ret = z3.substitute(ret_v, *call_subs) if call_subs else ret_v
                if sub_ret.sort() == ret_sym.sort():
                    clauses.append(cast(z3.BoolRef, ret_sym == sub_ret))
            if has_ptr_meta:
                pb_i = summary.ptr_return_bases[idx]
                po_i = summary.ptr_return_offsets[idx]
                if pb_i is not None and ret_base_sym is not None:
                    sub_pb = z3.substitute(pb_i, *call_subs) if call_subs else pb_i
                    clauses.append(cast(z3.BoolRef, ret_base_sym == sub_pb))
                if po_i is not None and ret_off_sym is not None:
                    sub_po = z3.substitute(po_i, *call_subs) if call_subs else po_i
                    clauses.append(cast(z3.BoolRef, ret_off_sym == sub_po))
            for e in ens_list:
                clauses.append(cast(z3.BoolRef, z3.substitute(e, *call_subs)) if call_subs else e)
            disjuncts.append(cast(z3.BoolRef, z3.And(*clauses)))
        return cast(z3.BoolRef, z3.Or(*disjuncts)) if disjuncts else None

    def _bind_summarized_call_dest(
        self,
        inst: CallInst,
        summary: _FunctionSummary,
        subs: list[tuple[z3.ExprRef, z3.ExprRef]],
        env: _SymbolicEnv,
        *,
        tag: str,
        reqs_proven: bool = False,
        trust_pure_struct_dataflow: bool = False,
        pc: list[z3.BoolRef] | None = None,
    ) -> tuple[Z3Val | None, z3.BoolRef | None]:
        """Bind `inst.dest` in `env` with full `undef` / leaf-aware aggregate tracking and
        return `(ret_sym, ensures_postcond_or_none)`.
        """
        tainted_src_ids = self._tainted_formal_src_ids(subs)

        if inst.dest is not None and _is_tracked_agg_type(inst.ret_ty):
            _clear_undef_dest(inst.dest, env)
            _purge_struct_dest(inst.dest, env)
            env.constructed_aggs.add(inst.dest)
            env.values[inst.dest] = self.fresh.for_type(inst.ret_ty, tag=tag)

            all_struct_exprs: list[z3.ExprRef] = []
            for path_f, ret_v, ens_list in summary.return_summaries:
                all_struct_exprs.append(path_f)
                if ret_v is not None:
                    all_struct_exprs.append(ret_v)
                all_struct_exprs.extend(ens_list)
            for sdict in summary.struct_return_summaries:
                for lsum in sdict.values():
                    all_struct_exprs.append(lsum.val)
                    if lsum.ptr_base is not None:
                        all_struct_exprs.append(lsum.ptr_base)
                    if lsum.ptr_offset is not None:
                        all_struct_exprs.append(lsum.ptr_offset)
            call_subs = self._alpha_freshen_call_subs(all_struct_exprs, subs)

            ret_leaves, ret_complete = _expand_agg_leaf_types(inst.ret_ty)
            can_populate_leaves = (
                ret_complete
                and bool(summary.return_summaries)
                and len(summary.struct_return_summaries) == len(summary.return_summaries)
                and (
                    trust_pure_struct_dataflow
                    or (
                        summary.ensures_verified
                        and (
                            reqs_proven
                            or not summary.has_unreachable
                            or not summary.requires_formulas
                        )
                    )
                )
            )
            if can_populate_leaves:
                for leaf_path, leaf_ty in ret_leaves:
                    if _is_tracked_agg_type(leaf_ty) or leaf_ty.kind == "void":
                        continue
                    path_entries: list[
                        tuple[z3.BoolRef, Z3Val, z3.BitVecRef | None, z3.BitVecRef | None]
                    ] = []
                    leaf_ok = True
                    for (path_f, _, _), sdict in zip(
                        summary.return_summaries, summary.struct_return_summaries, strict=True
                    ):
                        lsum = sdict.get(leaf_path)
                        if lsum is None:
                            leaf_ok = False
                            break
                        check_exprs: list[z3.ExprRef] = [path_f, lsum.val]
                        if lsum.ptr_base is not None:
                            check_exprs.append(lsum.ptr_base)
                        if lsum.ptr_offset is not None:
                            check_exprs.append(lsum.ptr_offset)
                        if tainted_src_ids and self._exprs_mention_any_id(
                            check_exprs, tainted_src_ids
                        ):
                            leaf_ok = False
                            break
                        sub_pf = (
                            cast(z3.BoolRef, z3.substitute(path_f, *call_subs))
                            if call_subs
                            else path_f
                        )
                        sub_lv = (
                            cast(Z3Val, z3.substitute(lsum.val, *call_subs))
                            if call_subs
                            else lsum.val
                        )
                        sub_lb = (
                            cast(z3.BitVecRef, z3.substitute(lsum.ptr_base, *call_subs))
                            if (lsum.ptr_base is not None and call_subs)
                            else lsum.ptr_base
                        )
                        sub_lo = (
                            cast(z3.BitVecRef, z3.substitute(lsum.ptr_offset, *call_subs))
                            if (lsum.ptr_offset is not None and call_subs)
                            else lsum.ptr_offset
                        )
                        path_entries.append((sub_pf, sub_lv, sub_lb, sub_lo))
                    if not leaf_ok or not path_entries:
                        continue
                    _acc_pf, acc_lv, acc_lb, acc_lo = path_entries[-1]
                    for pf_i, lv_i, lb_i, lo_i in reversed(path_entries[:-1]):
                        if leaf_ty.kind == "int" and leaf_ty.bits == 1:
                            acc_lv = cast(z3.BoolRef, z3.If(pf_i, _as_bool(lv_i), _as_bool(acc_lv)))
                        else:
                            bits = (
                                leaf_ty.bits if leaf_ty.kind == "int" and leaf_ty.bits > 0 else 64
                            )
                            acc_lv = cast(
                                z3.BitVecRef,
                                z3.If(pf_i, _as_bv(lv_i, bits), _as_bv(acc_lv, bits)),
                            )
                        if leaf_ty.kind == "ptr":
                            acc_lb = (
                                cast(z3.BitVecRef, z3.If(pf_i, lb_i, acc_lb))
                                if (lb_i is not None and acc_lb is not None)
                                else None
                            )
                            acc_lo = (
                                cast(z3.BitVecRef, z3.If(pf_i, lo_i, acc_lo))
                                if (lo_i is not None and acc_lo is not None)
                                else None
                            )
                    env.struct_fields[(inst.dest, leaf_path)] = acc_lv
                    if leaf_ty.kind == "ptr":
                        env.struct_ptr_bases[(inst.dest, leaf_path)] = (
                            acc_lb
                            if acc_lb is not None
                            else self.fresh.bv(64, tag=f"sbase_{inst.dest.lstrip('%')}")
                        )
                        env.struct_ptr_offsets[(inst.dest, leaf_path)] = (
                            acc_lo
                            if acc_lo is not None
                            else self.fresh.bv(64, tag=f"soff_{inst.dest.lstrip('%')}")
                        )

            post_struct: z3.BoolRef | None = None
            if summary.return_summaries and any(ens for _, _, ens in summary.return_summaries):
                ens_exprs = [e for pf, _, ens in summary.return_summaries for e in (pf, *ens)]
                if not (tainted_src_ids and self._exprs_mention_any_id(ens_exprs, tainted_src_ids)):
                    disjuncts: list[z3.BoolRef] = []
                    for path_f, _, ens_list in summary.return_summaries:
                        clauses: list[z3.BoolRef] = [
                            cast(z3.BoolRef, z3.substitute(path_f, *call_subs))
                            if call_subs
                            else path_f
                        ]
                        for e in ens_list:
                            clauses.append(
                                cast(z3.BoolRef, z3.substitute(e, *call_subs)) if call_subs else e
                            )
                        disjuncts.append(cast(z3.BoolRef, z3.And(*clauses)))
                    post_struct = cast(z3.BoolRef, z3.Or(*disjuncts)) if disjuncts else None
            return None, post_struct

        # Scalar / pointer / void call return
        is_ret_tainted = False
        if summary.may_return_undef:
            is_ret_tainted = True
        elif summary.return_summaries:
            if tainted_src_ids:
                ret_exprs: list[z3.ExprRef] = []
                for path_f, ret_v, ens_list in summary.return_summaries:
                    ret_exprs.append(path_f)
                    if ret_v is not None:
                        ret_exprs.append(ret_v)
                    ret_exprs.extend(ens_list)
                if any(
                    ret_v is None and inst.ret_ty.kind != "void"
                    for _, ret_v, _ in summary.return_summaries
                ) or self._exprs_mention_any_id(ret_exprs, tainted_src_ids):
                    is_ret_tainted = True
        elif tainted_src_ids or self._has_any_tainted_call_arg(inst.args, env, pc=pc):
            is_ret_tainted = True

        ret_sym: Z3Val | None = None
        ret_base_sym: z3.BitVecRef | None = None
        ret_off_sym: z3.BitVecRef | None = None
        if inst.dest is not None:
            _purge_struct_dest(inst.dest, env)
            if is_ret_tainted:
                env.values.pop(inst.dest, None)
                env.ptr_bases.pop(inst.dest, None)
                env.ptr_offsets.pop(inst.dest, None)
                env.ptr_root_addrs.pop(inst.dest, None)
                env.cond_undef_vars.pop(inst.dest, None)
                env.undef_vars.add(inst.dest)
                return None, None
            _clear_undef_dest(inst.dest, env)
            ret_sym = self.fresh.for_type(inst.ret_ty, tag=tag)
            env.values[inst.dest] = ret_sym
            if inst.ret_ty.kind == "ptr":
                ret_base_sym = self.fresh.bv(64, tag=f"retbase_{inst.dest.lstrip('%')}")
                ret_off_sym = self.fresh.bv(64, tag=f"retoff_{inst.dest.lstrip('%')}")
                env.ptr_bases[inst.dest] = ret_base_sym
                env.ptr_offsets[inst.dest] = ret_off_sym
                env.ptr_root_addrs.pop(inst.dest, None)
        elif is_ret_tainted:
            return None, None

        scalar_call_subs: list[tuple[z3.ExprRef, z3.ExprRef]] | None = None
        if summary.return_summaries:
            all_scalar_exprs: list[z3.ExprRef] = []
            for path_f, ret_v, ens_list in summary.return_summaries:
                all_scalar_exprs.append(path_f)
                if ret_v is not None:
                    all_scalar_exprs.append(ret_v)
                all_scalar_exprs.extend(ens_list)
            for pb_i in summary.ptr_return_bases:
                if pb_i is not None:
                    all_scalar_exprs.append(pb_i)
            for po_i in summary.ptr_return_offsets:
                if po_i is not None:
                    all_scalar_exprs.append(po_i)
            scalar_call_subs = self._alpha_freshen_call_subs(all_scalar_exprs, subs)

        post = self._build_call_ensures_postcond(
            summary,
            subs,
            ret_sym,
            precomputed_call_subs=scalar_call_subs,
            ret_base_sym=ret_base_sym,
            ret_off_sym=ret_off_sym,
        )
        if (
            post is None
            and trust_pure_struct_dataflow
            and inst.dest is not None
            and inst.ret_ty.kind == "ptr"
            and summary.return_summaries
            and len(summary.ptr_return_bases) == len(summary.return_summaries)
            and len(summary.ptr_return_offsets) == len(summary.return_summaries)
            and scalar_call_subs is not None
        ):
            ptr_entries: list[tuple[z3.BoolRef, z3.BitVecRef, z3.BitVecRef, z3.BitVecRef]] = []
            ptr_ok = True
            for (path_f, ret_v, _), pb_i, po_i in zip(
                summary.return_summaries,
                summary.ptr_return_bases,
                summary.ptr_return_offsets,
                strict=True,
            ):
                if ret_v is None or pb_i is None or po_i is None:
                    ptr_ok = False
                    break
                if tainted_src_ids and self._exprs_mention_any_id(
                    [path_f, ret_v, pb_i, po_i], tainted_src_ids
                ):
                    ptr_ok = False
                    break
                sub_pf = (
                    cast(z3.BoolRef, z3.substitute(path_f, *scalar_call_subs))
                    if scalar_call_subs
                    else path_f
                )
                sub_rv = _as_bv(
                    cast(Z3Val, z3.substitute(ret_v, *scalar_call_subs))
                    if scalar_call_subs
                    else ret_v,
                    64,
                )
                sub_pb = (
                    cast(z3.BitVecRef, z3.substitute(pb_i, *scalar_call_subs))
                    if scalar_call_subs
                    else pb_i
                )
                sub_po = (
                    cast(z3.BitVecRef, z3.substitute(po_i, *scalar_call_subs))
                    if scalar_call_subs
                    else po_i
                )
                ptr_entries.append((sub_pf, sub_rv, sub_pb, sub_po))
            if ptr_ok and ptr_entries:
                _, acc_rv, acc_pb, acc_po = ptr_entries[-1]
                for pf_i, rv_i, pb_i2, po_i2 in reversed(ptr_entries[:-1]):
                    acc_rv = cast(z3.BitVecRef, z3.If(pf_i, rv_i, acc_rv))
                    acc_pb = cast(z3.BitVecRef, z3.If(pf_i, pb_i2, acc_pb))
                    acc_po = cast(z3.BitVecRef, z3.If(pf_i, po_i2, acc_po))
                env.values[inst.dest] = acc_rv
                env.ptr_bases[inst.dest] = acc_pb
                env.ptr_offsets[inst.dest] = acc_po
                ret_sym = acc_rv
        elif (
            post is None
            and trust_pure_struct_dataflow
            and inst.dest is not None
            and inst.ret_ty.kind == "int"
            and summary.return_summaries
            and scalar_call_subs is not None
        ):
            int_entries: list[tuple[z3.BoolRef, Z3Val]] = []
            int_ok = True
            for path_f, ret_v, _ in summary.return_summaries:
                if ret_v is None:
                    int_ok = False
                    break
                if tainted_src_ids and self._exprs_mention_any_id([path_f, ret_v], tainted_src_ids):
                    int_ok = False
                    break
                sub_pf = (
                    cast(z3.BoolRef, z3.substitute(path_f, *scalar_call_subs))
                    if scalar_call_subs
                    else path_f
                )
                sub_rv_raw = (
                    cast(Z3Val, z3.substitute(ret_v, *scalar_call_subs))
                    if scalar_call_subs
                    else ret_v
                )
                sub_rv_norm: Z3Val = (
                    _as_bool(sub_rv_raw)
                    if inst.ret_ty.bits == 1
                    else _as_bv(sub_rv_raw, inst.ret_ty.bits)
                )
                int_entries.append((sub_pf, sub_rv_norm))
            if int_ok and int_entries:
                _, acc_rv_int = int_entries[-1]
                for pf_i, rv_i in reversed(int_entries[:-1]):
                    acc_rv_int = cast(Z3Val, z3.If(pf_i, rv_i, acc_rv_int))
                env.values[inst.dest] = acc_rv_int
                ret_sym = acc_rv_int
        return ret_sym, post

    def _call_violates_transitive_noundef(
        self,
        inst: CallInst,
        summary: _FunctionSummary,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef] | None = None,
        *,
        actual_args: tuple[Operand, ...] | None = None,
    ) -> bool:
        if summary.has_internal_undef_contract:
            return True
        if not summary.contract_dep_params and not summary.contract_dep_agg_leaves:
            return False
        call_args = actual_args if actual_args is not None else inst.args
        entails_fn = (lambda g: self._check_entails(pc, g)) if pc is not None else None
        for idx in summary.contract_dep_params:
            if idx >= len(call_args):
                continue
            arg = call_args[idx]
            if self._is_operand_tainted_on_path(arg, env, pc):
                return True
            if _is_tracked_agg_type(arg.ty):
                leaves, is_complete = _expand_agg_leaf_types(arg.ty)
                if not is_complete:
                    orig_a = (
                        env.struct_origins.get(arg.var, (arg.var, ()))[0]
                        if (arg.var is not None and arg.var.startswith("%"))
                        else ""
                    )
                    if not orig_a or orig_a in env.constructed_aggs:
                        return True
                else:
                    for lp, lty in leaves:
                        if (
                            _resolve_struct_leaf(
                                arg, lp, lty, env, self.fresh, entails_fn=entails_fn
                            )
                            is None
                        ):
                            return True
            elif arg.var is not None and arg.var in env.constructed_aggs:
                return True
        for idx, leaf_path in summary.contract_dep_agg_leaves:
            if idx >= len(call_args):
                continue
            arg = call_args[idx]
            if self._is_operand_tainted_on_path(arg, env, pc):
                return True
            p_ty = summary.fn.params[idx].ty if idx < len(summary.fn.params) else arg.ty
            leaf_ty = _descend_agg_type(p_ty, leaf_path) or I64_TYPE
            if (
                _resolve_struct_leaf(
                    arg, leaf_path, leaf_ty, env, self.fresh, entails_fn=entails_fn
                )
                is None
            ):
                return True
        return False

    def _check_call_requires(
        self,
        fn: VIRFunction,
        inst: CallInst,
        summary: _FunctionSummary,
        subs: list[tuple[z3.ExprRef, z3.ExprRef]],
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        *,
        actual_args: tuple[Operand, ...] | None = None,
        extra_named_inputs: dict[str, Z3Val] | None = None,
    ) -> bool:
        callee_disp = _user_fn_display_name(summary.fn.display_name)
        named_in = (
            {**env.named_inputs, **extra_named_inputs} if extra_named_inputs else env.named_inputs
        )
        all_proven = True
        for req_idx, (req_formula, req_loc) in enumerate(summary.requires_formulas):
            goal = self._instantiate_callee_req(req_formula, subs)
            suffix = f" (#{req_idx + 1})" if len(summary.requires_formulas) > 1 else ""
            ob = self._prove_obligation(
                kind="call_requires",
                fn=fn,
                loc=inst.loc or req_loc,
                detail=f"call to `{callee_disp}` satisfies `requires`{suffix}",
                assumptions=pc,
                goal=goal,
                named_inputs=named_in,
                site_id=("call_req", id(inst), req_idx),
                unsigned_inputs=env.unsigned_inputs,
                callee_name=callee_disp,
                callee_loc=req_loc,
            )
            if ob.status != "PROVEN":
                all_proven = False
        if all_proven and self._call_violates_transitive_noundef(
            inst, summary, env, pc, actual_args=actual_args
        ):
            undef_goal = self.fresh.bool("undef_transitive_req")
            callee_loc = (
                summary.requires_formulas[0][1] if summary.requires_formulas else summary.fn.loc
            )
            ob_u = self._prove_obligation(
                kind="call_requires",
                fn=fn,
                loc=inst.loc or callee_loc,
                detail=f"call to `{callee_disp}` passes `noundef` arguments to callee contracts",
                assumptions=pc,
                goal=undef_goal,
                named_inputs=named_in,
                site_id=("call_req_noundef", id(inst)),
                unsigned_inputs=env.unsigned_inputs,
                callee_name=callee_disp,
                callee_loc=callee_loc,
            )
            if ob_u.status != "PROVEN":
                all_proven = False
        return all_proven

    def _extract_gpu_dim_triple(
        self,
        op: Operand,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        tag_prefix: str,
    ) -> tuple[z3.BitVecRef, z3.BitVecRef, z3.BitVecRef]:
        """Extract `(x, y, z)` 64-bit BitVecs from a static or dynamic `Dim` struct operand."""
        static_dims = _parse_static_dim_triple(op)
        if static_dims is not None:
            return (
                z3.BitVecVal(static_dims[0], 64),
                z3.BitVecVal(static_dims[1], 64),
                z3.BitVecVal(static_dims[2], 64),
            )

        def entails_fn(g: z3.BoolRef) -> bool:
            return self._check_entails(pc, g)

        coords: list[z3.BitVecRef] = []
        for idx, axis in enumerate(("x", "y", "z")):
            resolved = None
            if (
                op.var is not None
                and op.var.startswith("%")
                and not self._is_operand_tainted_on_path(op, env, pc)
            ):
                resolved = _resolve_struct_leaf(
                    op, (0, 0, idx), I64_TYPE, env, self.fresh, entails_fn=entails_fn
                )
            if resolved is None:
                coords.append(self.fresh.bv(64, tag=f"{tag_prefix}_{axis}"))
            else:
                coords.append(_as_bv(resolved[0], 64))
        return coords[0], coords[1], coords[2]

    def _handle_gpu_enqueue_call(
        self,
        fn: VIRFunction,
        inst: CallInst,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
    ) -> None:
        """Verify a host `_enqueue_packed*` call site against the target GPU kernel's contracts."""
        kernel_name: str | None = None
        if len(inst.args) >= 2:
            h_op = inst.args[1]
            if h_op.var is not None and h_op.var.startswith("%"):
                orig_agg, orig_prefix = env.struct_origins.get(h_op.var, (h_op.var, ()))
                for (s_agg, s_path), s_val in env.struct_fields.items():
                    if s_agg == orig_agg and s_path[: len(orig_prefix)] == orig_prefix:
                        k_found = self._gpu_func_handles.get(s_val.get_id())
                        if k_found is not None:
                            kernel_name = k_found
                            break
        if kernel_name is None:
            kernel_name = self._resolve_gpu_kernel_symbol_static(inst)
        if kernel_name is None or kernel_name not in self._summaries:
            return

        kernel_summary = self._summaries[kernel_name]
        self._mark_called(kernel_name)
        callee_disp = _user_fn_display_name(kernel_summary.fn.display_name)

        n_args = (
            inst.args[6].const_int
            if len(inst.args) >= 7 and inst.args[6].const_int is not None
            else len(kernel_summary.fn.params)
        )
        dense_arr_var = (
            normalize_local_ssa_name(inst.args[4].var)
            if len(inst.args) >= 5 and inst.args[4].var
            else ""
        )
        slot_by_idx: dict[int, str] = {}
        if dense_arr_var:
            for slot_var, (arr_var, slot_idx) in env.gep_array_slots.items():
                if arr_var == dense_arr_var:
                    slot_by_idx[slot_idx] = slot_var

        unpacked_list: list[Operand] = []
        for k in range(max(0, n_args)):
            p_ty = kernel_summary.fn.params[k].ty if k < len(kernel_summary.fn.params) else I64_TYPE
            ptr_slot = slot_by_idx.get(k)
            val_slot_op = env.local_slot_stores.get(ptr_slot) if ptr_slot is not None else None
            arg_op: Operand | None = None
            if val_slot_op is not None and val_slot_op.var:
                arg_op = env.local_slot_stores.get(normalize_local_ssa_name(val_slot_op.var))
            if arg_op is None:
                arg_op = Operand(var=f"%__gpu_unpacked_unk_{id(inst)}_{k}", ty=p_ty)
            unpacked_list.append(arg_op)
        unpacked_args = tuple(unpacked_list)

        launch_list = self._fn_gpu_launch_sites.setdefault(id(inst), [])
        launch_entry = (kernel_name, unpacked_args)
        if launch_entry not in launch_list:
            launch_list.append(launch_entry)

        if len(inst.args) >= 9:
            gx, gy, gz = self._extract_gpu_dim_triple(inst.args[7], env, pc, "grid_dim")
            bx, by, bz = self._extract_gpu_dim_triple(inst.args[8], env, pc, "block_dim")
        else:
            gx = self.fresh.bv(64, tag="grid_dim_x")
            gy = self.fresh.bv(64, tag="grid_dim_y")
            gz = self.fresh.bv(64, tag="grid_dim_z")
            bx = self.fresh.bv(64, tag="block_dim_x")
            by = self.fresh.bv(64, tag="block_dim_y")
            bz = self.fresh.bv(64, tag="block_dim_z")

        dim_named: dict[str, Z3Val] = {
            "block_dim.x": bx,
            "block_dim.y": by,
            "block_dim.z": bz,
            "grid_dim.x": gx,
            "grid_dim.y": gy,
            "grid_dim.z": gz,
        }
        hw_goal = z3.And(
            bx >= z3.BitVecVal(1, 64),
            bx <= z3.BitVecVal(1024, 64),
            by >= z3.BitVecVal(1, 64),
            by <= z3.BitVecVal(1024, 64),
            bz >= z3.BitVecVal(1, 64),
            bz <= z3.BitVecVal(1024, 64),
            bx * by * bz <= z3.BitVecVal(1024, 64),
            gx >= z3.BitVecVal(1, 64),
            gx <= z3.BitVecVal(2_147_483_647, 64),
            gy >= z3.BitVecVal(1, 64),
            gy <= z3.BitVecVal(2_147_483_647, 64),
            gz >= z3.BitVecVal(1, 64),
            gz <= z3.BitVecVal(2_147_483_647, 64),
        )
        ob_hw = self._prove_obligation(
            kind="call_requires",
            fn=fn,
            loc=inst.loc or kernel_summary.fn.loc,
            detail=f"GPU launch of `{callee_disp}` satisfies hardware grid/block dim bounds",
            assumptions=pc,
            goal=hw_goal,
            named_inputs={**env.named_inputs, **dim_named},
            site_id=("gpu_launch_hw_dims", id(inst)),
            unsigned_inputs=env.unsigned_inputs,
            callee_name=callee_disp,
            callee_loc=kernel_summary.fn.loc,
        )
        hw_ok = ob_hw.status == "PROVEN"
        if ob_hw.status == "FAILED":
            for dk, dv in dim_named.items():
                if dk not in ob_hw.counterexample and z3.is_bv_value(dv):
                    ob_hw.counterexample[dk] = cast(z3.BitVecNumRef, dv).as_signed_long()

        actual_kernel_vals = [_eval_operand(arg, env, self.fresh) for arg in unpacked_args]
        k_aligned_names, _ = self._align_mojo_params(
            kernel_summary.fn, self._norm_loc(kernel_summary.fn.loc)
        )
        launch_named: dict[str, Z3Val] = dict(dim_named)
        for p_idx, (kp, kval) in enumerate(
            zip(kernel_summary.fn.params, actual_kernel_vals, strict=False)
        ):
            kfriendly = k_aligned_names[p_idx] if p_idx < len(k_aligned_names) else f"arg{p_idx}"
            if kp.ty.kind == "int":
                launch_named[kfriendly] = kval
            elif kp.ty.kind == "ptr":
                launch_named[f"addr({kfriendly})"] = kval

        subs = self._build_callee_subs(
            kernel_summary, unpacked_args, actual_kernel_vals, env, pc=pc
        )
        launch_pc = list(pc)
        bdim_map = {"x": bx, "y": by, "z": bz}
        gdim_map = {"x": gx, "y": gy, "z": gz}
        for sreg_callee, sreg_sym in kernel_summary.summary_gpu_sregs.items():
            if not z3.is_bv(sreg_sym):
                continue
            sreg_bv = cast(z3.BitVecRef, sreg_sym)
            bits = sreg_bv.size()
            axis = sreg_callee.rsplit(".", 1)[-1]
            if axis not in ("x", "y", "z"):
                continue
            if ".ntid." in sreg_callee:
                dim_v = bdim_map[axis]
                sub_v = z3.Extract(bits - 1, 0, dim_v) if bits < 64 else _as_bv(dim_v, bits)
                subs.append((sreg_bv, sub_v))
            elif ".nctaid." in sreg_callee:
                dim_v = gdim_map[axis]
                sub_v = z3.Extract(bits - 1, 0, dim_v) if bits < 64 else _as_bv(dim_v, bits)
                subs.append((sreg_bv, sub_v))
            elif (".tid." in sreg_callee or ".workitem.id." in sreg_callee) and hw_ok:
                dim_v = bdim_map[axis]
                bound_v = z3.Extract(bits - 1, 0, dim_v) if bits < 64 else _as_bv(dim_v, bits)
                tid_local = self.fresh.bv(bits, tag=f"launch_tid_{axis}")
                subs.append((sreg_bv, tid_local))
                launch_pc.append(tid_local >= z3.BitVecVal(0, bits))
                launch_pc.append(tid_local < bound_v)
            elif (".ctaid." in sreg_callee or ".workgroup.id." in sreg_callee) and hw_ok:
                dim_v = gdim_map[axis]
                bound_v = z3.Extract(bits - 1, 0, dim_v) if bits < 64 else _as_bv(dim_v, bits)
                ctaid_local = self.fresh.bv(bits, tag=f"launch_ctaid_{axis}")
                subs.append((sreg_bv, ctaid_local))
                launch_pc.append(ctaid_local >= z3.BitVecVal(0, bits))
                launch_pc.append(ctaid_local < bound_v)

        ob_before = len(self.report.obligations)
        reqs_ok = self._check_call_requires(
            fn,
            inst,
            kernel_summary,
            subs,
            env,
            launch_pc,
            actual_args=unpacked_args,
            extra_named_inputs=launch_named,
        )
        if not reqs_ok:
            for ob_r in self.report.obligations[ob_before:]:
                if ob_r.status == "FAILED":
                    for lk, lv in launch_named.items():
                        if lk not in ob_r.counterexample and z3.is_bv_value(lv):
                            ob_r.counterexample[lk] = cast(z3.BitVecNumRef, lv).as_signed_long()
        if not (hw_ok and reqs_ok):
            self._fn_failed_z3_call_sites.add(id(inst))

    def _handle_call(
        self,
        fn: VIRFunction,
        inst: CallInst,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
    ) -> bool:
        """Execute `inst`; return True if `pc` was strengthened with callee `ensures`."""
        actual_vals = [_eval_operand(arg, env, self.fresh) for arg in inst.args]
        summary = self._summaries.get(inst.callee)

        if summary is None:
            if _is_gpu_enqueue_call(inst.callee):
                self._handle_gpu_enqueue_call(fn, inst, env, pc)
                self._bind_unsummarized_call_dest(inst, env, tag="extcall", pc=pc)
                return False
            nsum = self._get_nonuser_summary(inst.callee)
            if nsum is not None and (
                nsum.requires_formulas
                or self._call_violates_transitive_noundef(inst, nsum, env, pc)
            ):
                subs_nu = self._build_callee_subs(nsum, inst.args, actual_vals, env, pc=pc)
                _ = self._check_call_requires(fn, inst, nsum, subs_nu, env, pc)
            self._bind_unsummarized_call_dest(inst, env, tag="extcall", pc=pc)
            return False

        self._mark_called(inst.callee)
        subs = self._build_callee_subs(summary, inst.args, actual_vals, env, pc=pc)
        reqs_ok = self._check_call_requires(fn, inst, summary, subs, env, pc)
        if not reqs_ok:
            self._fn_failed_z3_call_sites.add(id(inst))

        _, post = self._bind_summarized_call_dest(
            inst, summary, subs, env, tag="ret", reqs_proven=reqs_ok, pc=pc
        )
        _invalidate_call_ptr_slots(inst, env)
        if reqs_ok and summary.ensures_verified and post is not None:
            pc.append(post)
            return True
        return False

    def _region_has_fact_or_runtime_call(self, cblk: BasicBlock) -> tuple[bool, bool, bool]:
        """Return `(has_contract_or_user_call, has_runtime_call, has_fact_target)` for `cblk`."""
        has_runtime_call = False
        has_fact_target = False
        want_mem = self._fn_has_align_contracts or bool(self._fn_slice_meta)
        for inst in cblk.instructions:
            if isinstance(inst, (ContractInst, PtrContractInst)):
                return True, False, True
            if isinstance(inst, CallInst):
                if (
                    inst.callee in self._summaries
                    or self._summary_has_call_obligations(self._get_nonuser_summary(inst.callee))
                    or _is_gpu_enqueue_call(inst.callee)
                    or _is_gpu_alloc_call(inst.callee)
                ):
                    return True, True, False
                if not inst.callee.startswith("llvm."):
                    has_runtime_call = True
            elif isinstance(inst, GepInst):
                if (
                    self._fn_ptr_array_allocas
                    and inst.base.var is not None
                    and normalize_local_ssa_name(inst.base.var) in self._fn_ptr_array_allocas
                    and inst.index.const_int is not None
                    and inst.elem_bytes * inst.index.const_int >= 0
                    and (inst.elem_bytes * inst.index.const_int) % 8 == 0
                ):
                    return True, False, False
            elif isinstance(inst, UnknownInst):
                if inst.dest is not None and _GEP_PTR_ARRAY_SLOT_RE.search(inst.raw) is not None:
                    return True, False, False
                if self._fn_has_race_free:
                    parsed_smem = _parse_smem_rw_raw(inst.raw)
                    if parsed_smem is not None:
                        _, smem_ptr_op, _, smem_explicit_as3 = parsed_smem
                        smem_p_var = smem_ptr_op.var
                        if smem_explicit_as3 or (
                            smem_p_var is not None
                            and (
                                smem_p_var in self._fn_smem_ssa_vars
                                or normalize_local_ssa_name(smem_p_var) in self._fn_smem_ssa_vars
                            )
                        ):
                            return True, False, False
                raw_rhs = inst.raw.split("=", 1)[-1] if "=" in inst.raw else inst.raw
                if _RAW_CALL_RE.search(raw_rhs) and "@llvm." not in raw_rhs:
                    has_runtime_call = True
                elif want_mem and inst.ir_line > 0 and _parse_load_store_raw(inst.raw) is not None:
                    has_fact_target = True
            elif (
                self._fn_has_div_rem
                and isinstance(inst, BinOpInst)
                and inst.op in ("sdiv", "srem")
                and inst.ir_line > 0
            ):
                has_fact_target = True
        if (
            self._fn_has_any_contracts
            and isinstance(cblk.terminator, CondBrTerm)
            and cblk.terminator.ir_line > 0
        ):
            has_fact_target = True
        return False, has_runtime_call, has_fact_target

    def _can_collapse_fn_diamond(
        self,
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        loops: dict[str, _NaturalLoop],
        branch_blk: str,
        join_blk: str,
    ) -> bool:
        """Return True iff every block strictly between `branch_blk` and `join_blk`
        is an acyclic, SESE, obligation-free boilerplate diamond with no user calls,
        no loops, and no `phi` nodes at `join_blk` (except opaque GPU-host runtime
        boilerplate diamonds whose `phi` outputs can be soundly havoced).
        """
        blk = bmap[branch_blk]
        visited: set[str] = set()
        has_runtime_call = False
        has_gpu_host_rt_call = False
        has_fact_target = False
        stack = [s for s in _cfg_succs(blk) if s != join_blk]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            if cur in loops or cur not in bmap or branch_blk not in dom.get(cur, set()):
                return False
            visited.add(cur)
            cblk = bmap[cur]
            must_abort, blk_rt_call, blk_fact = self._region_has_fact_or_runtime_call(cblk)
            if must_abort:
                return False
            if blk_rt_call and not has_gpu_host_rt_call:
                for cinst in cblk.instructions:
                    if isinstance(cinst, CallInst) and (
                        "max::gpu::host::" in cinst.callee
                        or "SourceLocation" in cinst.callee
                        or "AsyncRT" in cinst.callee
                    ):
                        has_gpu_host_rt_call = True
                        break
            has_runtime_call = has_runtime_call or blk_rt_call
            has_fact_target = has_fact_target or blk_fact
            succs = _cfg_succs(cblk)
            if not succs:
                return False
            for s in succs:
                if s != join_blk:
                    stack.append(s)
        if self._fn_collect_body and not has_runtime_call and has_fact_target:
            return False
        jblk = bmap.get(join_blk)
        if jblk is None:
            return False
        if (
            has_gpu_host_rt_call
            or (has_runtime_call and not self._fn_collect_body)
            or (
                not self._fn_collect_body
                and blk.terminator is not None
                and blk.terminator.loc is not None
                and blk.terminator.loc.file.startswith("Mojo/stdlib/")
            )
        ) and not (self._fn_collect_body and has_fact_target):
            return True
        return all(not isinstance(inst, PhiInst) for inst in jblk.instructions)

    def _exec_block(
        self,
        *,
        fn: VIRFunction,
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        loops: dict[str, _NaturalLoop],
        relevant: set[str],
        fn_ipdom: dict[str, str],
        block_label: str,
        prev_label: str | None,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        active_loops: set[str],
        path_counter: list[int],
    ) -> None:
        if block_label not in bmap or block_label not in relevant:
            return

        if block_label in loops and block_label not in active_loops:
            self._verify_loop(
                fn=fn,
                bmap=bmap,
                dom=dom,
                loops=loops,
                relevant=relevant,
                fn_ipdom=fn_ipdom,
                loop=loops[block_label],
                entry_pred=prev_label,
                entry_env=env,
                entry_pc=pc,
                active_loops=active_loops,
                path_counter=path_counter,
            )
            return

        fn_disp = _user_fn_display_name(fn.display_name)
        path_counter[0] += 1
        # Allow large straight-line host harnesses (e.g. multi-kernel benchmark `main()`)
        # when `self.max_paths` is at default scale, while still capping exponential splits.
        visit_limit = (
            max(self.max_paths, len(relevant) * 2) if self.max_paths >= 64 else self.max_paths
        )
        if path_counter[0] > visit_limit:
            self._fn_facts_truncated = True
            detail = f"path limit ({self.max_paths}) exceeded in `{fn_disp}`"
            pl_loc = self._norm_loc(fn.loc)
            self._record_site_obligation(
                (fn.name, ("path_limit",)),
                ObligationResult(
                    kind="prove",
                    function=fn_disp,
                    loc=pl_loc,
                    status="UNKNOWN",
                    detail=detail,
                    unknown_reason="path_limit",
                    hint=build_obligation_hint(
                        status="UNKNOWN",
                        kind="prove",
                        detail=detail,
                        counterexample={},
                        unknown_reason="path_limit",
                    ),
                    candidate_preconditions=build_candidate_preconditions(
                        status="UNKNOWN",
                        kind="prove",
                        detail=detail,
                        counterexample={},
                        unknown_reason="path_limit",
                        source_snippet=read_source_line(pl_loc),
                    ),
                ),
            )
            return

        blk = bmap[block_label]
        cur_env = env.copy()
        cur_pc = list(pc)
        pc_sat: bool | None = True if not cur_pc else None

        def _ensure_pc_sat() -> bool:
            nonlocal pc_sat
            if pc_sat is None:
                pc_sat = self._is_sat(cur_pc)
            return pc_sat

        for inst in blk.instructions:
            if _is_unparsed_terminator_inst(inst):
                self._fn_facts_truncated = True
                return
            if isinstance(inst, PhiInst):
                self._bind_phi(inst, prev_label, env, cur_env)
            elif isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, cur_env, self.fresh))
                if inst.kind == "requires":
                    cur_pc.append(cond_b)
                    pc_sat = None
                elif inst.kind == "axiom":
                    self._record_axiom(fn, inst)
                    cur_pc.append(cond_b)
                    pc_sat = None
                elif inst.kind == "prove":
                    ob = self._prove_obligation(
                        kind="prove",
                        fn=fn,
                        loc=inst.loc,
                        detail="`mover.prove(...)` obligation",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                        site_id=("inst", id(inst)),
                        unsigned_inputs=cur_env.unsigned_inputs,
                    )
                    if ob.status == "PROVEN":
                        cur_pc.append(cond_b)
                        pc_sat = None
                elif inst.kind == "ensures":
                    ob = self._prove_obligation(
                        kind="ensures",
                        fn=fn,
                        loc=inst.loc,
                        detail="`mover.ensures(...)` postcondition",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                        site_id=("inst", id(inst)),
                        unsigned_inputs=cur_env.unsigned_inputs,
                    )
                    if ob.status == "PROVEN":
                        cur_pc.append(cond_b)
                        pc_sat = None
                elif inst.kind == "invariant":
                    ob = self._prove_obligation(
                        kind="prove",
                        fn=fn,
                        loc=inst.loc,
                        detail="`mover.invariant(...)` outside loop",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                        site_id=("inst", id(inst)),
                        unsigned_inputs=cur_env.unsigned_inputs,
                    )
                    if ob.status == "PROVEN":
                        cur_pc.append(cond_b)
                        pc_sat = None
                elif inst.kind == "unreachable":
                    self._prove_obligation(
                        kind="prove",
                        fn=fn,
                        loc=inst.loc,
                        detail="`mover.verified_unreachable()` branch is reachable",
                        assumptions=cur_pc,
                        goal=z3.BoolVal(False),
                        named_inputs=cur_env.named_inputs,
                        site_id=("inst", id(inst)),
                        unsigned_inputs=cur_env.unsigned_inputs,
                    )
            elif isinstance(inst, PtrContractInst):
                if inst.kind == "prove_bank_conflict_free":
                    addr_bv = _get_ptr_addr(inst.ptr_a, cur_env, self.fresh)
                    self._prove_bank_conflict_free(
                        fn=fn,
                        inst=inst,
                        addr_expr=addr_bv,
                        cur_env=cur_env,
                        cur_pc=cur_pc,
                    )
                    continue
                if inst.kind == "prove_mma_fragment_layout":
                    if _ensure_pc_sat():
                        self._prove_mma_fragment_layout(
                            fn=fn,
                            inst=inst,
                            cur_env=cur_env,
                            cur_pc=cur_pc,
                        )
                    continue
                if inst.kind == "prove_race_free":
                    continue
                role = _ptr_contract_role(inst.kind)
                cond_b = _ptr_contract_formula(inst, cur_env, self.fresh)
                ptr_prove_ok = True
                if role == "requires":
                    cur_pc.append(cond_b)
                    pc_sat = None
                elif role == "axiom":
                    self._record_axiom(
                        fn,
                        ContractInst(
                            kind="axiom",
                            cond=inst.ptr_a,
                            reason=inst.reason,
                            loc=inst.loc,
                        ),
                    )
                    cur_pc.append(cond_b)
                    pc_sat = None
                elif role == "prove":
                    ob = self._prove_obligation(
                        kind="prove",
                        fn=fn,
                        loc=inst.loc,
                        detail=f"`{_ptr_contract_label(inst)}` pointer obligation",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                        site_id=("inst", id(inst)),
                        unsigned_inputs=cur_env.unsigned_inputs,
                    )
                    ptr_prove_ok = ob.status == "PROVEN"
                    if ptr_prove_ok:
                        cur_pc.append(cond_b)
                        pc_sat = None
                elif role == "ensures":
                    ob = self._prove_obligation(
                        kind="ensures",
                        fn=fn,
                        loc=inst.loc,
                        detail=f"`{_ptr_contract_label(inst)}` pointer postcondition",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                        site_id=("inst", id(inst)),
                        unsigned_inputs=cur_env.unsigned_inputs,
                    )
                    ptr_prove_ok = ob.status == "PROVEN"
                    if ptr_prove_ok:
                        cur_pc.append(cond_b)
                        pc_sat = None
                if (
                    ptr_prove_ok
                    and inst.kind in ("requires_disjoint_slices", "prove_disjoint_slices")
                    and inst.ir_line > 0
                ):
                    cur_env.active_slices[inst.ir_line] = _make_active_slice_scope(
                        inst, cur_env, self.fresh
                    )
                    if self._fn_collect_body and _ensure_pc_sat():
                        self._fn_reached_slice_markers.add(inst.ir_line)
            elif isinstance(inst, CallInst):
                if self._handle_call(fn, inst, cur_env, cur_pc):
                    pc_sat = None
            else:
                if (
                    isinstance(inst, UnknownInst)
                    and (
                        (
                            (self._fn_has_align_contracts or bool(self._fn_slice_meta))
                            and inst.ir_line > 0
                        )
                        or self._fn_has_race_free
                    )
                    and _ensure_pc_sat()
                ):
                    self._observe_mem_inst(inst, cur_env, cur_pc)
                elif (
                    self._fn_has_div_rem
                    and isinstance(inst, BinOpInst)
                    and inst.op in ("sdiv", "srem")
                    and inst.ir_line > 0
                    and _ensure_pc_sat()
                ):
                    self._observe_div_rem(inst, cur_env, cur_pc)
                _eval_pure_inst(inst, cur_env, self.fresh)

        term = blk.terminator
        if isinstance(term, (RetTerm, UnreachableTerm)) or term is None:
            return
        if isinstance(term, BrTerm):
            self._exec_block(
                fn=fn,
                bmap=bmap,
                dom=dom,
                loops=loops,
                relevant=relevant,
                fn_ipdom=fn_ipdom,
                block_label=term.target,
                prev_label=block_label,
                env=cur_env,
                pc=cur_pc,
                active_loops=active_loops,
                path_counter=path_counter,
            )
            return
        if isinstance(term, CondBrTerm):
            cond_b = _as_bool(_eval_operand(term.cond, cur_env, self.fresh))
            if self._fn_has_any_contracts and term.ir_line > 0 and _ensure_pc_sat():
                self._observe_branch(term, cond_b, cur_pc, loops, block_label)
            join = fn_ipdom.get(block_label)
            if (
                join is not None
                and join in relevant
                and self._can_collapse_fn_diamond(bmap, dom, loops, block_label, join)
            ):
                _invalidate_local_slot_stores_in_diamond(bmap, block_label, join, cur_env)
                self._exec_block(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    loops=loops,
                    relevant=relevant,
                    fn_ipdom=fn_ipdom,
                    block_label=join,
                    prev_label=None,
                    env=cur_env,
                    pc=cur_pc,
                    active_loops=active_loops,
                    path_counter=path_counter,
                )
                return
            if term.true_target in relevant and self._is_sat([*cur_pc, cond_b]):
                self._exec_block(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    loops=loops,
                    relevant=relevant,
                    fn_ipdom=fn_ipdom,
                    block_label=term.true_target,
                    prev_label=block_label,
                    env=cur_env,
                    pc=[*cur_pc, cond_b],
                    active_loops=active_loops,
                    path_counter=path_counter,
                )
            if term.false_target in relevant and self._is_sat([*cur_pc, z3.Not(cond_b)]):
                self._exec_block(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    loops=loops,
                    relevant=relevant,
                    fn_ipdom=fn_ipdom,
                    block_label=term.false_target,
                    prev_label=block_label,
                    env=cur_env,
                    pc=[*cur_pc, z3.Not(cond_b)],
                    active_loops=active_loops,
                    path_counter=path_counter,
                )

    # ------------------------------------------------------------------
    # Inductive Natural Loop Verification (Sound Base + Step)
    # ------------------------------------------------------------------

    @staticmethod
    def _find_loop_header_region(
        bmap: dict[str, BasicBlock],
        loop: _NaturalLoop,
    ) -> tuple[list[str], str, str, str] | None:
        """Identify either a single-block or pure acyclic SESE multi-block loop header.

        Returns `(topo_region_order, guard_blk_label, body_entry_label, exit_target_label)`
        or `None` if the loop is not header-guarded.
        """
        header_blk = bmap[loop.header]
        term = header_blk.terminator
        if isinstance(term, CondBrTerm):
            t_in = term.true_target in loop.body
            f_in = term.false_target in loop.body
            if t_in and not f_in:
                return [loop.header], loop.header, term.true_target, term.false_target
            if f_in and not t_in:
                return [loop.header], loop.header, term.false_target, term.true_target

        # Multi-block SESE pure header check (e.g. Mojo `_StridedRangeIterator` with symbolic step)
        exiting_blks: list[tuple[str, str, str]] = []
        for lbl in loop.body:
            if lbl == loop.header:
                continue
            blk = bmap.get(lbl)
            if blk is None:
                continue
            bterm = blk.terminator
            if isinstance(bterm, CondBrTerm):
                t_in = bterm.true_target in loop.body
                f_in = bterm.false_target in loop.body
                if t_in and not f_in and bterm.true_target != loop.header:
                    exiting_blks.append((lbl, bterm.true_target, bterm.false_target))
                elif f_in and not t_in and bterm.false_target != loop.header:
                    exiting_blks.append((lbl, bterm.false_target, bterm.true_target))
            else:
                for s in _cfg_succs(blk):
                    if s not in loop.body:
                        return None

        if len(exiting_blks) != 1:
            return None
        guard_lbl, body_entry, exit_target = exiting_blks[0]

        region: set[str] = {loop.header}
        stack = [loop.header]
        while stack:
            cur = stack.pop()
            if cur == guard_lbl:
                continue
            cblk = bmap.get(cur)
            if cblk is None:
                return None
            succs = _cfg_succs(cblk)
            if not succs:
                return None
            for s in succs:
                if s == loop.header or s not in loop.body or s in loop.child_headers:
                    return None
                if s not in region:
                    region.add(s)
                    if len(region) > 16:
                        return None
                    stack.append(s)

        if guard_lbl not in region:
            return None

        # Ensure no side-entries from `loop.body - region` into `region - {loop.header}`.
        for out_lbl in loop.body - region:
            oblk = bmap.get(out_lbl)
            if oblk is None:
                continue
            for s in _cfg_succs(oblk):
                if s in region and s != loop.header:
                    return None

        # Ensure region contains only pure instructions and is acyclic (Kahn topological sort).
        indeg: dict[str, int] = {r: 0 for r in region}
        for r in region:
            rblk = bmap[r]
            for inst in rblk.instructions:
                if isinstance(inst, (UnknownInst, DivergentMarkInst)):
                    return None
            if r != guard_lbl:
                for s in _cfg_succs(rblk):
                    if s in indeg:
                        indeg[s] += 1

        queue = [loop.header] if indeg[loop.header] == 0 else []
        topo: list[str] = []
        while queue:
            cur = queue.pop(0)
            topo.append(cur)
            if cur == guard_lbl:
                continue
            for s in _cfg_succs(bmap[cur]):
                if s in indeg:
                    indeg[s] -= 1
                    if indeg[s] == 0:
                        queue.append(s)

        if len(topo) != len(region) or topo[-1] != guard_lbl:
            return None
        return topo, guard_lbl, body_entry, exit_target

    @staticmethod
    def _select_primary_induction_phi(
        bmap: dict[str, BasicBlock],
        header_phis: list[PhiInst],
        loop: _NaturalLoop,
        header_region_order: list[str],
        guard_lbl: str,
    ) -> PhiInst | None:
        int_phis = [p for p in header_phis if p.ty.kind == "int" and p.ty.bits > 1]
        if not int_phis:
            return None
        if len(int_phis) == 1:
            return int_phis[0]

        guard_term = bmap[guard_lbl].terminator
        if not isinstance(guard_term, CondBrTerm):
            return int_phis[0]

        def_map: dict[str, Instruction] = {}
        work: list[str | None] = []
        for r_lbl in header_region_order:
            rblk = bmap[r_lbl]
            for inst in rblk.instructions:
                if r_lbl == loop.header and isinstance(inst, PhiInst):
                    continue
                d_info = _inst_dest_type(inst)
                if d_info is not None:
                    def_map[d_info[0]] = inst
            if isinstance(rblk.terminator, CondBrTerm) and rblk.terminator.cond.var is not None:
                work.append(rblk.terminator.cond.var)

        guard_slice: set[str] = set()
        while work:
            v = work.pop()
            if v is None or v in guard_slice:
                continue
            guard_slice.add(v)
            dinst = def_map.get(v)
            if dinst is not None:
                work.extend(_inst_operand_vars(dinst))

        guard_phis = [p for p in int_phis if p.dest in guard_slice]

        header_set = set(header_region_order)
        body_used_vars: set[str] = set()
        for lbl in loop.body - header_set:
            blk = bmap.get(lbl)
            if blk is None:
                continue
            for inst in blk.instructions:
                body_used_vars.update(_inst_operand_vars(inst))
            if isinstance(blk.terminator, CondBrTerm) and blk.terminator.cond.var is not None:
                body_used_vars.add(blk.terminator.cond.var)
            elif (
                isinstance(blk.terminator, RetTerm)
                and blk.terminator.val is not None
                and blk.terminator.val.var is not None
            ):
                body_used_vars.add(blk.terminator.val.var)

        # Propagate body usage backwards through internal header-region instructions/phis
        # (e.g. `%yielded` in `_StridedRangeIterator`).
        for r_lbl in reversed(header_region_order):
            for inst in reversed(bmap[r_lbl].instructions):
                if r_lbl == loop.header and isinstance(inst, PhiInst):
                    continue
                d_info = _inst_dest_type(inst)
                if d_info is not None and d_info[0] in body_used_vars:
                    body_used_vars.update(_inst_operand_vars(inst))

        guard_and_body = [p for p in guard_phis if p.dest in body_used_vars]
        body_only = [p for p in int_phis if p.dest in body_used_vars]
        pool = guard_and_body or body_only or guard_phis or int_phis
        if len(pool) == 1:
            return pool[0]

        # Tie-break: prefer autonomous induction phis (`i' = i + step`, depending only on
        # `p.dest`) over accumulators (`acc' = acc + i`, depending on >= 2 header phis).
        hdr_phi_dests = {p.dest for p in header_phis}
        loop_def_map: dict[str, Instruction] = {}
        for lbl in loop.body:
            blk = bmap.get(lbl)
            if blk is None:
                continue
            for inst in blk.instructions:
                if lbl == loop.header and isinstance(inst, PhiInst):
                    continue
                d_info = _inst_dest_type(inst)
                if d_info is not None:
                    loop_def_map[d_info[0]] = inst

        def _backedge_hdr_deps(phi: PhiInst) -> set[str]:
            deps: set[str] = set()
            seen_v: set[str] = set()
            stk = [
                op.var
                for op, pred_lbl in phi.incoming
                if pred_lbl in loop.body and op.var is not None
            ]
            while stk:
                cur_v = stk.pop()
                if cur_v in seen_v:
                    continue
                seen_v.add(cur_v)
                if cur_v in hdr_phi_dests:
                    deps.add(cur_v)
                    continue
                d_inst = loop_def_map.get(cur_v)
                if d_inst is not None:
                    stk.extend(_inst_operand_vars(d_inst))
            return deps

        autonomous = [p for p in pool if _backedge_hdr_deps(p) == {p.dest}]
        return autonomous[0] if autonomous else pool[0]

    def _loop_has_obligation(
        self,
        bmap: dict[str, BasicBlock],
        loop: _NaturalLoop,
        *,
        include_post_loop: bool,
        enclosing_bodies: set[str] | None = None,
    ) -> bool:
        outer_set = enclosing_bodies or set()
        visited: set[str] = set()
        stack = list(loop.body)
        while stack:
            lbl = stack.pop()
            if lbl in visited:
                continue
            if not include_post_loop and lbl not in loop.body and lbl in outer_set:
                continue
            visited.add(lbl)
            blk = bmap.get(lbl)
            if blk is None:
                continue
            for inst in blk.instructions:
                if isinstance(inst, ContractInst) and inst.kind in (
                    "prove",
                    "ensures",
                    "invariant",
                    "axiom",
                    "unreachable",
                ):
                    return True
                if isinstance(inst, PtrContractInst) and _ptr_contract_role(inst.kind) in (
                    "prove",
                    "ensures",
                    "axiom",
                ):
                    return True
                if isinstance(inst, CallInst):
                    csum = self._get_any_summary(inst.callee)
                    if self._summary_has_call_obligations(csum):
                        return True
            for succ in _cfg_succs(blk):
                if succ not in visited and (
                    include_post_loop or succ in loop.body or succ not in outer_set
                ):
                    stack.append(succ)
        return False

    def _verify_loop(
        self,
        *,
        fn: VIRFunction,
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        loops: dict[str, _NaturalLoop],
        relevant: set[str],
        fn_ipdom: dict[str, str],
        loop: _NaturalLoop,
        entry_pred: str | None,
        entry_env: _SymbolicEnv,
        entry_pc: list[z3.BoolRef],
        active_loops: set[str],
        path_counter: list[int],
        continue_after_exit: bool = True,
    ) -> None:
        fn_disp = _user_fn_display_name(fn.display_name)
        header_blk = bmap[loop.header]
        header_phis = [inst for inst in header_blk.instructions if isinstance(inst, PhiInst)]

        enclosing_bodies: set[str] = set().union(
            *(loops[h].body for h in active_loops if h in loops)
        )

        def _fail_closed_unstructured_loop() -> None:
            has_ob = self._loop_has_obligation(
                bmap,
                loop,
                include_post_loop=continue_after_exit,
                enclosing_bodies=enclosing_bodies,
            )
            self._fn_facts_truncated = True
            if has_ob:
                detail = f"loop at block %{loop.header} is not a simple header-guarded loop"
                loop_loc = self._norm_loc(
                    header_blk.terminator.loc if header_blk.terminator else fn.loc
                )
                self._record_site_obligation(
                    (fn.name, ("loop_unsupported", loop.header)),
                    ObligationResult(
                        kind="loop_unsupported",
                        function=fn_disp,
                        loc=loop_loc,
                        status="UNKNOWN",
                        detail=detail,
                        unknown_reason="loop_unsupported",
                        hint=build_obligation_hint(
                            status="UNKNOWN",
                            kind="loop_unsupported",
                            detail=detail,
                            counterexample={},
                            unknown_reason="loop_unsupported",
                        ),
                        candidate_preconditions=build_candidate_preconditions(
                            status="UNKNOWN",
                            kind="loop_unsupported",
                            detail=detail,
                            counterexample={},
                            unknown_reason="loop_unsupported",
                            source_snippet=read_source_line(loop_loc),
                        ),
                    ),
                )
                return

            if continue_after_exit:
                after_env = entry_env.copy()
                uhavoc_insts: list[Instruction] = []
                for lbl in loop.body:
                    lblk = bmap.get(lbl)
                    if lblk is None:
                        continue
                    for binst in lblk.instructions:
                        uhavoc_insts.append(binst)
                        d_info = _inst_dest_type(binst)
                        if d_info is not None:
                            dest, dty = d_info
                            _clear_undef_dest(dest, after_env)
                            if _is_tracked_agg_type(dty):
                                _purge_struct_dest(dest, after_env)
                                after_env.constructed_aggs.add(dest)
                                after_env.values[dest] = self.fresh.for_type(
                                    dty, tag=f"uhavoc_{dest.lstrip('%')}"
                                )
                            elif _inst_directly_carries_undef(binst):
                                after_env.values.pop(dest, None)
                                after_env.undef_vars.add(dest)
                            else:
                                after_env.values[dest] = self.fresh.for_type(
                                    dty, tag=f"uhavoc_{dest.lstrip('%')}"
                                )
                            after_env.ptr_bases.pop(dest, None)
                            after_env.ptr_offsets.pop(dest, None)
                            after_env.ptr_root_addrs.pop(dest, None)
                _propagate_havoc_undef_in_loop_body(
                    uhavoc_insts,
                    after_env,
                    self._get_any_summary,
                    entails_shift_in_range=lambda rop, sbits: self._entails_shift_rhs_in_range(
                        rop, sbits, after_env, entry_pc
                    ),
                )
                seen_exits: set[str] = set()
                for lbl in loop.body:
                    lblk = bmap.get(lbl)
                    if lblk is None:
                        continue
                    for s in _cfg_succs(lblk):
                        if s not in loop.body and s in relevant and s not in seen_exits:
                            seen_exits.add(s)
                            self._exec_block(
                                fn=fn,
                                bmap=bmap,
                                dom=dom,
                                loops=loops,
                                relevant=relevant,
                                fn_ipdom=fn_ipdom,
                                block_label=s,
                                prev_label=None,
                                env=after_env,
                                pc=list(entry_pc),
                                active_loops=active_loops | {loop.header},
                                path_counter=path_counter,
                            )

        hdr_info = self._find_loop_header_region(bmap, loop)
        if hdr_info is None:
            _fail_closed_unstructured_loop()
            return

        header_region_order, guard_lbl, body_entry, exit_target = hdr_info
        guard_blk = bmap[guard_lbl]
        guard_term = cast(CondBrTerm, guard_blk.terminator)

        # 1) Build base-case env (`phi := entry value`) and havoc env (`phi := fresh`).
        base_env = entry_env.copy()
        phi_havoc_syms: dict[str, Z3Val] = {}
        entry_phi_vals: dict[str, Z3Val] = {}
        havoc_undef_scalar_phis: set[str] = set()
        havoc_init_struct_leaves: dict[str, set[tuple[int, ...]]] = {}
        struct_phi_leaf_types: dict[str, dict[tuple[int, ...], VIRType]] = {}

        for phi in header_phis:
            entry_ops = [op for op, pred in phi.incoming if pred == entry_pred]
            back_ops = [op for op, pred in phi.incoming if pred != entry_pred]
            if _is_tracked_agg_type(phi.ty):
                phi_lvs, phi_comp = _expand_agg_leaf_types(phi.ty)
                lmap = {
                    lp: lty
                    for lp, lty in (phi_lvs if phi_comp else ())
                    if not _is_tracked_agg_type(lty) and lty.kind != "void"
                }
                struct_phi_leaf_types[phi.dest] = lmap
                if not phi_comp or not entry_ops or any(_is_undef_operand(op) for op in back_ops):
                    havoc_init_struct_leaves[phi.dest] = set()
                else:
                    init_leaves: set[tuple[int, ...]] = set()
                    for lp, lty in lmap.items():
                        if all(
                            _resolve_struct_leaf(
                                eop,
                                lp,
                                lty,
                                entry_env,
                                self.fresh,
                                entails_fn=lambda g: self._check_entails(entry_pc, g),
                            )
                            is not None
                            for eop in entry_ops
                        ):
                            init_leaves.add(lp)
                    havoc_init_struct_leaves[phi.dest] = init_leaves
            else:
                if (
                    not entry_ops
                    or any(
                        self._is_operand_tainted_on_path(eop, entry_env, entry_pc)
                        for eop in entry_ops
                    )
                    or any(_is_undef_operand(bop) for bop in back_ops)
                ):
                    havoc_undef_scalar_phis.add(phi.dest)

        primary_phi = self._select_primary_induction_phi(
            bmap, header_phis, loop, header_region_order, guard_lbl
        )
        param_names = frozenset(name for name, _ in entry_env.param_display_names.values())
        primary_loop_name: str | None = None
        if primary_phi is not None:
            cand_locs = [
                self._norm_loc(primary_phi.loc),
                *(self._norm_loc(p.loc) for p in header_phis),
                self._norm_loc(guard_term.loc),
                self._norm_loc(header_blk.terminator.loc if header_blk.terminator else None),
            ]
            for cloc in cand_locs:
                extracted = extract_mojo_loop_var_name(cloc, exclude_names=param_names)
                if extracted is not None:
                    primary_loop_name = extracted
                    break

        seen_phi_sigs: dict[
            tuple[VIRType, tuple[tuple[Operand, str], ...]], tuple[Z3Val, Z3Val]
        ] = {}
        havoc_named_phi_inputs: dict[str, Z3Val] = {}
        if (
            primary_phi is not None
            and not _is_tracked_agg_type(primary_phi.ty)
            and primary_phi.dest not in havoc_undef_scalar_phis
        ):
            p_sig = (primary_phi.ty, primary_phi.incoming)
            p_eval = self._eval_phi(primary_phi, entry_pred, entry_env)
            p_hsym = self.fresh.for_type(primary_phi.ty, tag=f"loop_{primary_phi.dest.lstrip('%')}")
            seen_phi_sigs[p_sig] = (p_eval, p_hsym)
            havoc_named_phi_inputs[primary_loop_name or "loop_idx"] = p_hsym

        secondary_idx = 0
        for phi in header_phis:
            can_dedup = (
                not _is_tracked_agg_type(phi.ty)
                and phi.dest not in havoc_undef_scalar_phis
                and not any(
                    self._is_operand_tainted_on_path(op, entry_env, entry_pc)
                    for op, _ in phi.incoming
                )
            )
            sig = (phi.ty, phi.incoming)
            if can_dedup and sig in seen_phi_sigs:
                e_val, h_sym = seen_phi_sigs[sig]
            else:
                e_val = self._eval_phi(phi, entry_pred, entry_env)
                h_sym = self.fresh.for_type(phi.ty, tag=f"loop_{phi.dest.lstrip('%')}")
                if can_dedup:
                    seen_phi_sigs[sig] = (e_val, h_sym)
                if (
                    can_dedup
                    and primary_loop_name is None
                    and phi.ty.kind in ("int", "ptr")
                    and (phi.ty.kind == "ptr" or phi.ty.bits > 1)
                ):
                    secondary_idx += 1
                    havoc_named_phi_inputs[f"loop_state_{secondary_idx}"] = h_sym
            self._bind_phi(phi, entry_pred, entry_env, base_env)
            if can_dedup and phi.dest in base_env.values:
                base_env.values[phi.dest] = e_val
            phi_havoc_syms[phi.dest] = h_sym
            entry_phi_vals[phi.dest] = base_env.values.get(phi.dest, e_val)
            if (
                self._fn_has_race_free
                and z3.is_const(h_sym)
                and h_sym.decl().kind() == z3.Z3_OP_UNINTERPRETED
            ):
                self._fn_loop_phi_syms.setdefault(loop.header, {})[h_sym.get_id()] = h_sym

        def _make_havoc_env_for_phis() -> _SymbolicEnv:
            h_env = entry_env.copy()
            h_env.named_inputs.update(base_env.named_inputs)
            for k_name, sym_v in havoc_named_phi_inputs.items():
                if all(sym_v is not phi_havoc_syms.get(u_p) for u_p in havoc_undef_scalar_phis):
                    h_env.named_inputs[k_name] = sym_v
            for phi in header_phis:
                if _is_tracked_agg_type(phi.ty):
                    _purge_struct_dest(phi.dest, h_env)
                    _clear_undef_dest(phi.dest, h_env)
                    h_env.constructed_aggs.add(phi.dest)
                    allowed_lps = havoc_init_struct_leaves.get(phi.dest, set())
                    for lp, lty in struct_phi_leaf_types.get(phi.dest, {}).items():
                        if lp not in allowed_lps:
                            continue
                        l_tag = f"loop_{phi.dest.lstrip('%')}_f{'_'.join(str(x) for x in lp)}"
                        lf_sym = self.fresh.for_type(lty, tag=l_tag)
                        h_env.struct_fields[(phi.dest, lp)] = lf_sym
                        if self._fn_has_race_free and z3.is_const(lf_sym):
                            self._fn_loop_phi_syms.setdefault(loop.header, {})[lf_sym.get_id()] = (
                                lf_sym
                            )
                        if lty.kind == "ptr":
                            lb_sym = self.fresh.bv(64, tag=f"lsbase_{phi.dest.lstrip('%')}")
                            lo_sym = self.fresh.bv(64, tag=f"lsoff_{phi.dest.lstrip('%')}")
                            h_env.struct_ptr_bases[(phi.dest, lp)] = lb_sym
                            h_env.struct_ptr_offsets[(phi.dest, lp)] = lo_sym
                            if self._fn_has_race_free:
                                hdr_syms = self._fn_loop_phi_syms.setdefault(loop.header, {})
                                hdr_syms[lb_sym.get_id()] = lb_sym
                                hdr_syms[lo_sym.get_id()] = lo_sym
                    h_env.values[phi.dest] = phi_havoc_syms[phi.dest]
                elif phi.dest in havoc_undef_scalar_phis:
                    h_env.values.pop(phi.dest, None)
                    h_env.ptr_bases.pop(phi.dest, None)
                    h_env.ptr_offsets.pop(phi.dest, None)
                    h_env.ptr_root_addrs.pop(phi.dest, None)
                    h_env.cond_undef_vars.pop(phi.dest, None)
                    h_env.undef_vars.add(phi.dest)
                else:
                    _clear_undef_dest(phi.dest, h_env)
                    if phi.ty.kind == "ptr":
                        h_env.ptr_bases.pop(phi.dest, None)
                        h_env.ptr_offsets.pop(phi.dest, None)
                        h_env.ptr_root_addrs.pop(phi.dest, None)
                    h_env.values[phi.dest] = phi_havoc_syms[phi.dest]
            return h_env

        havoc_env = _make_havoc_env_for_phis()

        header_non_phis = [
            inst for inst in header_blk.instructions if not isinstance(inst, PhiInst)
        ]
        header_has_obligations = any(
            isinstance(inst, (ContractInst, PtrContractInst, CallInst))
            for r_lbl in header_region_order
            for inst in bmap[r_lbl].instructions
        )

        def _eval_header_inst(
            inst: Instruction,
            target_env: _SymbolicEnv,
            rc: z3.BoolRef,
            hdr_pc_acc: list[z3.BoolRef],
            *,
            check_obligations: bool,
            is_base_hdr: bool,
            skip_invariants: bool = False,
            inv_specs_out: list[tuple[ContractInst, z3.BoolRef]] | None = None,
            pending_call_posts_out: dict[int, z3.BoolRef] | None = None,
            proven_invs_out: set[int] | None = None,
            proven_calls_out: set[int] | None = None,
            check_inv_step_ids: set[int] | None = None,
            failed_inv_step_out: set[int] | None = None,
        ) -> None:
            def _cond_clause(f: z3.BoolRef) -> z3.BoolRef:
                return f if z3.is_true(rc) else cast(z3.BoolRef, z3.Implies(rc, f))

            def _active_pc() -> list[z3.BoolRef]:
                return list(hdr_pc_acc) if z3.is_true(rc) else [*hdr_pc_acc, rc]

            if isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, target_env, self.fresh))
                if inst.kind == "requires":
                    hdr_pc_acc.append(_cond_clause(cond_b))
                elif inst.kind == "axiom":
                    if check_obligations and self._is_sat(_active_pc()):
                        self._record_axiom(fn, inst)
                    hdr_pc_acc.append(_cond_clause(cond_b))
                elif inst.kind in ("prove", "ensures"):
                    if check_obligations:
                        apc = _active_pc()
                        if self._is_sat(apc):
                            ob = self._prove_obligation(
                                kind="prove" if inst.kind == "prove" else "ensures",
                                fn=fn,
                                loc=inst.loc,
                                detail=(
                                    "`mover.prove(...)` inside loop"
                                    if inst.kind == "prove"
                                    else "`mover.ensures(...)` inside loop"
                                ),
                                assumptions=apc,
                                goal=cond_b,
                                named_inputs=target_env.named_inputs,
                                site_id=("inst", id(inst)),
                                unsigned_inputs=target_env.unsigned_inputs,
                            )
                            if ob.status == "PROVEN":
                                hdr_pc_acc.append(_cond_clause(cond_b))
                elif inst.kind == "invariant":
                    if inv_specs_out is not None:
                        inv_specs_out.append((inst, _cond_clause(cond_b)))
                    if check_inv_step_ids is not None:
                        if id(inst) in check_inv_step_ids:
                            apc = _active_pc()
                            if self._is_sat(apc):
                                ob = self._prove_obligation(
                                    kind="invariant_step",
                                    fn=fn,
                                    loc=inst.loc,
                                    detail="loop `mover.invariant(...)` preserved by iteration",
                                    assumptions=apc,
                                    goal=cond_b,
                                    named_inputs=target_env.named_inputs,
                                    site_id=("invariant_step", loop.header, id(inst)),
                                    unsigned_inputs=target_env.unsigned_inputs,
                                )
                                if ob.status == "PROVEN":
                                    hdr_pc_acc.append(_cond_clause(cond_b))
                                elif failed_inv_step_out is not None:
                                    failed_inv_step_out.add(id(inst))
                    elif check_obligations and is_base_hdr and not skip_invariants:
                        apc = _active_pc()
                        if self._is_sat(apc):
                            ob = self._prove_obligation(
                                kind="invariant_entry",
                                fn=fn,
                                loc=inst.loc,
                                detail="loop `mover.invariant(...)` holds on entry",
                                assumptions=apc,
                                goal=cond_b,
                                named_inputs=target_env.named_inputs,
                                site_id=("invariant_entry", loop.header, id(inst)),
                                unsigned_inputs=target_env.unsigned_inputs,
                            )
                            if ob.status == "PROVEN":
                                hdr_pc_acc.append(_cond_clause(cond_b))
                                if proven_invs_out is not None:
                                    proven_invs_out.add(id(inst))
                        elif proven_invs_out is not None:
                            proven_invs_out.add(id(inst))
                elif inst.kind == "unreachable" and check_obligations:
                    apc = _active_pc()
                    if self._is_sat(apc):
                        self._prove_obligation(
                            kind="prove",
                            fn=fn,
                            loc=inst.loc,
                            detail="`mover.verified_unreachable()` branch is reachable inside loop",
                            assumptions=apc,
                            goal=z3.BoolVal(False),
                            named_inputs=target_env.named_inputs,
                            site_id=("inst", id(inst)),
                            unsigned_inputs=target_env.unsigned_inputs,
                        )
                return

            if isinstance(inst, PtrContractInst):
                if inst.kind == "prove_bank_conflict_free":
                    if check_obligations:
                        apc = _active_pc()
                        if self._is_sat(apc):
                            addr_bv = _get_ptr_addr(inst.ptr_a, target_env, self.fresh)
                            self._prove_bank_conflict_free(
                                fn=fn,
                                inst=inst,
                                addr_expr=addr_bv,
                                cur_env=target_env,
                                cur_pc=apc,
                                detail_suffix=" inside loop",
                            )
                    return
                if inst.kind == "prove_mma_fragment_layout":
                    if check_obligations:
                        apc = _active_pc()
                        if self._is_sat(apc):
                            self._prove_mma_fragment_layout(
                                fn=fn,
                                inst=inst,
                                cur_env=target_env,
                                cur_pc=apc,
                                detail_suffix=" inside loop",
                            )
                    return
                if inst.kind == "prove_race_free":
                    return
                role = _ptr_contract_role(inst.kind)
                cond_b = _ptr_contract_formula(inst, target_env, self.fresh)
                if role == "requires":
                    hdr_pc_acc.append(_cond_clause(cond_b))
                elif role == "axiom":
                    if check_obligations and self._is_sat(_active_pc()):
                        self._record_axiom(
                            fn,
                            ContractInst(
                                kind="axiom",
                                cond=inst.ptr_a,
                                reason=inst.reason,
                                loc=inst.loc,
                            ),
                        )
                    hdr_pc_acc.append(_cond_clause(cond_b))
                elif role in ("prove", "ensures") and check_obligations:
                    apc = _active_pc()
                    if self._is_sat(apc):
                        ob_k: Literal["prove", "ensures"] = (
                            "ensures" if role == "ensures" else "prove"
                        )
                        ob = self._prove_obligation(
                            kind=ob_k,
                            fn=fn,
                            loc=inst.loc,
                            detail=f"`{_ptr_contract_label(inst)}` inside loop",
                            assumptions=apc,
                            goal=cond_b,
                            named_inputs=target_env.named_inputs,
                            site_id=("inst", id(inst)),
                            unsigned_inputs=target_env.unsigned_inputs,
                        )
                        if ob.status == "PROVEN":
                            hdr_pc_acc.append(_cond_clause(cond_b))
                return

            if isinstance(inst, CallInst):
                actual_vals = [_eval_operand(arg, target_env, self.fresh) for arg in inst.args]
                apc_cur = _active_pc()
                csum = self._summaries.get(inst.callee)
                if csum is None:
                    nsum = self._get_nonuser_summary(inst.callee)
                    if (
                        check_obligations
                        and nsum is not None
                        and (
                            nsum.requires_formulas
                            or self._call_violates_transitive_noundef(
                                inst, nsum, target_env, apc_cur
                            )
                        )
                        and self._is_sat(apc_cur)
                    ):
                        snap_nu = target_env.copy()
                        subs_nu = self._build_callee_subs(
                            nsum, inst.args, actual_vals, snap_nu, pc=apc_cur
                        )
                        _ = self._check_call_requires(fn, inst, nsum, subs_nu, snap_nu, apc_cur)
                    self._bind_unsummarized_call_dest(inst, target_env, tag="hcall", pc=apc_cur)
                    return

                call_env_snap = target_env.copy()
                subs = self._build_callee_subs(
                    csum, inst.args, actual_vals, call_env_snap, pc=apc_cur
                )
                target_env.struct_fields.update(call_env_snap.struct_fields)
                target_env.struct_ptr_bases.update(call_env_snap.struct_ptr_bases)
                target_env.struct_ptr_offsets.update(call_env_snap.struct_ptr_offsets)
                target_env.named_inputs.update(call_env_snap.named_inputs)

                if check_obligations:
                    apc = apc_cur
                    if self._is_sat(apc):
                        self._mark_called(inst.callee)
                        reqs_ok = self._check_call_requires(
                            fn, inst, csum, subs, call_env_snap, apc
                        )
                        if not reqs_ok:
                            self._fn_failed_z3_call_sites.add(id(inst))
                        _, post = self._bind_summarized_call_dest(
                            inst, csum, subs, target_env, tag="hret", reqs_proven=reqs_ok, pc=apc
                        )
                        if reqs_ok:
                            if proven_calls_out is not None:
                                proven_calls_out.add(id(inst))
                            if csum.ensures_verified and post is not None:
                                hdr_pc_acc.append(_cond_clause(post))
                    else:
                        self._bind_summarized_call_dest(
                            inst, csum, subs, target_env, tag="hret", reqs_proven=False, pc=apc
                        )
                        if proven_calls_out is not None:
                            proven_calls_out.add(id(inst))
                elif check_inv_step_ids is not None:
                    reqs_entailed = False
                    if csum.ensures_verified and not self._call_violates_transitive_noundef(
                        inst, csum, call_env_snap, apc_cur
                    ):
                        apc = apc_cur
                        reqs_entailed = all(
                            self._check_entails(apc, self._instantiate_callee_req(rf, subs))
                            for rf, _ in csum.requires_formulas
                        )
                    _, post = self._bind_summarized_call_dest(
                        inst,
                        csum,
                        subs,
                        target_env,
                        tag="hret",
                        reqs_proven=reqs_entailed,
                        pc=apc_cur,
                    )
                    if csum.ensures_verified and reqs_entailed and post is not None:
                        hdr_pc_acc.append(_cond_clause(post))
                else:
                    no_req_or_taint = (
                        not csum.requires_formulas
                        and not self._call_violates_transitive_noundef(
                            inst, csum, call_env_snap, apc_cur
                        )
                    )
                    _, post = self._bind_summarized_call_dest(
                        inst,
                        csum,
                        subs,
                        target_env,
                        tag="hret",
                        reqs_proven=no_req_or_taint,
                        pc=apc_cur,
                    )
                    if csum.ensures_verified and post is not None:
                        if no_req_or_taint:
                            hdr_pc_acc.append(_cond_clause(post))
                        elif pending_call_posts_out is not None:
                            pending_call_posts_out[id(inst)] = _cond_clause(post)
                return

            _eval_pure_inst(inst, target_env, self.fresh)

        def _eval_header_region_into(
            phi_assignment: dict[str, Z3Val],
            target_env: _SymbolicEnv,
            *,
            hdr_pc_out: list[z3.BoolRef] | None = None,
            check_obligations: bool = False,
            is_base_hdr: bool = False,
            skip_invariants: bool = False,
            inv_specs_out: list[tuple[ContractInst, z3.BoolRef]] | None = None,
            pending_call_posts_out: dict[int, z3.BoolRef] | None = None,
            proven_invs_out: set[int] | None = None,
            proven_calls_out: set[int] | None = None,
            check_inv_step_ids: set[int] | None = None,
            failed_inv_step_out: set[int] | None = None,
        ) -> z3.BoolRef:
            for pname, pval in phi_assignment.items():
                if pname not in target_env.undef_vars and pname not in target_env.cond_undef_vars:
                    target_env.values[pname] = pval
            acc_pc = hdr_pc_out if hdr_pc_out is not None else []
            if len(header_region_order) == 1:
                true_rc = z3.BoolVal(True)
                for inst in header_non_phis:
                    _eval_header_inst(
                        inst,
                        target_env,
                        true_rc,
                        acc_pc,
                        check_obligations=check_obligations,
                        is_base_hdr=is_base_hdr,
                        skip_invariants=skip_invariants,
                        inv_specs_out=inv_specs_out,
                        pending_call_posts_out=pending_call_posts_out,
                        proven_invs_out=proven_invs_out,
                        proven_calls_out=proven_calls_out,
                        check_inv_step_ids=check_inv_step_ids,
                        failed_inv_step_out=failed_inv_step_out,
                    )
            else:
                reach_cond: dict[str, z3.BoolRef] = {loop.header: z3.BoolVal(True)}
                edge_cond: dict[tuple[str, str], z3.BoolRef] = {}
                for r_lbl in header_region_order:
                    rblk = bmap[r_lbl]
                    if r_lbl != loop.header:
                        in_edges = [
                            edge_cond[(p_lbl, r_lbl)]
                            for p_lbl in header_region_order
                            if (p_lbl, r_lbl) in edge_cond
                        ]
                        reach_cond[r_lbl] = (
                            z3.BoolVal(False)
                            if not in_edges
                            else (
                                in_edges[0]
                                if len(in_edges) == 1
                                else cast(z3.BoolRef, z3.Or(*in_edges))
                            )
                        )
                    rc = reach_cond[r_lbl]
                    for inst in rblk.instructions:
                        if isinstance(inst, PhiInst):
                            if r_lbl == loop.header:
                                continue
                            valid_in = [
                                (op, p_lbl)
                                for op, p_lbl in inst.incoming
                                if (p_lbl, r_lbl) in edge_cond
                            ]
                            if _is_tracked_agg_type(inst.ty):
                                combined_leaves: list[
                                    tuple[
                                        tuple[int, ...],
                                        VIRType,
                                        Z3Val,
                                        z3.BitVecRef | None,
                                        z3.BitVecRef | None,
                                    ]
                                ] = []
                                sese_lvs, sese_comp = _expand_agg_leaf_types(inst.ty)
                                if valid_in and sese_comp:
                                    for leaf_path, leaf_ty in sese_lvs:
                                        if _is_tracked_agg_type(leaf_ty) or leaf_ty.kind == "void":
                                            continue
                                        arm_res = [
                                            _resolve_struct_leaf(
                                                op, leaf_path, leaf_ty, target_env, self.fresh
                                            )
                                            for op, _ in valid_in
                                        ]
                                        if all(r is not None for r in arm_res):
                                            last_r = arm_res[-1]
                                            assert last_r is not None
                                            acc_lv = last_r[0]
                                            acc_lb = last_r[1]
                                            acc_lo = last_r[2]
                                            for idx_a in range(len(valid_in) - 2, -1, -1):
                                                ec = edge_cond[(valid_in[idx_a][1], r_lbl)]
                                                cur_r = arm_res[idx_a]
                                                assert cur_r is not None
                                                if leaf_ty.kind == "int" and leaf_ty.bits == 1:
                                                    acc_lv = cast(
                                                        z3.BoolRef,
                                                        z3.If(
                                                            ec,
                                                            _as_bool(cur_r[0]),
                                                            _as_bool(acc_lv),
                                                        ),
                                                    )
                                                else:
                                                    lw = (
                                                        leaf_ty.bits
                                                        if leaf_ty.kind == "int"
                                                        and leaf_ty.bits > 0
                                                        else 64
                                                    )
                                                    acc_lv = cast(
                                                        z3.BitVecRef,
                                                        z3.If(
                                                            ec,
                                                            _as_bv(cur_r[0], lw),
                                                            _as_bv(acc_lv, lw),
                                                        ),
                                                    )
                                                if leaf_ty.kind == "ptr":
                                                    cb = (
                                                        cur_r[1]
                                                        if cur_r[1] is not None
                                                        else self.fresh.bv(64, tag="hsbase")
                                                    )
                                                    ab = (
                                                        acc_lb
                                                        if acc_lb is not None
                                                        else self.fresh.bv(64, tag="hsbase")
                                                    )
                                                    co = (
                                                        cur_r[2]
                                                        if cur_r[2] is not None
                                                        else self.fresh.bv(64, tag="hsoff")
                                                    )
                                                    ao = (
                                                        acc_lo
                                                        if acc_lo is not None
                                                        else self.fresh.bv(64, tag="hsoff")
                                                    )
                                                    acc_lb = cast(z3.BitVecRef, z3.If(ec, cb, ab))
                                                    acc_lo = cast(z3.BitVecRef, z3.If(ec, co, ao))
                                            combined_leaves.append(
                                                (leaf_path, leaf_ty, acc_lv, acc_lb, acc_lo)
                                            )
                                _purge_struct_dest(inst.dest, target_env)
                                _clear_undef_dest(inst.dest, target_env)
                                target_env.constructed_aggs.add(inst.dest)
                                for leaf_path, leaf_ty, acc_lv, acc_lb, acc_lo in combined_leaves:
                                    target_env.struct_fields[(inst.dest, leaf_path)] = acc_lv
                                    if leaf_ty.kind == "ptr":
                                        if acc_lb is not None:
                                            target_env.struct_ptr_bases[(inst.dest, leaf_path)] = (
                                                acc_lb
                                            )
                                        if acc_lo is not None:
                                            target_env.struct_ptr_offsets[
                                                (inst.dest, leaf_path)
                                            ] = acc_lo
                                target_env.values[inst.dest] = self.fresh.for_type(
                                    inst.ty, tag="hphi"
                                )
                            elif inst.ty.kind == "ptr":
                                if not valid_in or any(
                                    _is_tainted_undef_operand(op, target_env) for op, _ in valid_in
                                ):
                                    target_env.values.pop(inst.dest, None)
                                    target_env.ptr_bases.pop(inst.dest, None)
                                    target_env.ptr_offsets.pop(inst.dest, None)
                                    target_env.ptr_root_addrs.pop(inst.dest, None)
                                    target_env.cond_undef_vars.pop(inst.dest, None)
                                    target_env.undef_vars.add(inst.dest)
                                else:
                                    last_op = valid_in[-1][0]
                                    acc_p = _as_bv(
                                        _eval_operand(last_op, target_env, self.fresh), 64
                                    )
                                    acc_b = _get_ptr_base(last_op, target_env, self.fresh)
                                    acc_o = _get_ptr_offset(last_op, target_env, self.fresh)
                                    acc_rt = target_env.ptr_root_addrs.get(
                                        last_op.var or str(last_op), acc_p
                                    )
                                    for op, p_lbl in reversed(valid_in[:-1]):
                                        ec = edge_cond[(p_lbl, r_lbl)]
                                        ov_p = _as_bv(_eval_operand(op, target_env, self.fresh), 64)
                                        ov_b = _get_ptr_base(op, target_env, self.fresh)
                                        ov_o = _get_ptr_offset(op, target_env, self.fresh)
                                        ov_rt = target_env.ptr_root_addrs.get(
                                            op.var or str(op), ov_p
                                        )
                                        acc_p = cast(z3.BitVecRef, z3.If(ec, ov_p, acc_p))
                                        acc_b = cast(z3.BitVecRef, z3.If(ec, ov_b, acc_b))
                                        acc_o = cast(z3.BitVecRef, z3.If(ec, ov_o, acc_o))
                                        acc_rt = cast(z3.BitVecRef, z3.If(ec, ov_rt, acc_rt))
                                    _clear_undef_dest(inst.dest, target_env)
                                    target_env.values[inst.dest] = acc_p
                                    target_env.ptr_bases[inst.dest] = acc_b
                                    target_env.ptr_offsets[inst.dest] = acc_o
                                    target_env.ptr_root_addrs[inst.dest] = acc_rt
                            elif not valid_in or all(
                                _is_may_undef_operand(op, target_env) for op, _ in valid_in
                            ):
                                target_env.values.pop(inst.dest, None)
                                target_env.cond_undef_vars.pop(inst.dest, None)
                                target_env.undef_vars.add(inst.dest)
                            elif any(
                                _is_tainted_undef_operand(op, target_env) for op, _ in valid_in
                            ):
                                last_op = valid_in[-1][0]
                                acc_cu: Z3Val | _CondUndefExpr | None = (
                                    None
                                    if _is_may_undef_operand(last_op, target_env)
                                    else (
                                        target_env.cond_undef_vars[last_op.var]
                                        if (
                                            last_op.var is not None
                                            and last_op.var in target_env.cond_undef_vars
                                        )
                                        else _eval_operand(last_op, target_env, self.fresh)
                                    )
                                )
                                for op, p_lbl in reversed(valid_in[:-1]):
                                    ec = edge_cond[(p_lbl, r_lbl)]
                                    arm_cu: Z3Val | _CondUndefExpr | None = (
                                        None
                                        if _is_may_undef_operand(op, target_env)
                                        else (
                                            target_env.cond_undef_vars[op.var]
                                            if (
                                                op.var is not None
                                                and op.var in target_env.cond_undef_vars
                                            )
                                            else _eval_operand(op, target_env, self.fresh)
                                        )
                                    )
                                    acc_cu = _CondUndefExpr(
                                        cond=ec,
                                        true_branch=arm_cu,
                                        false_branch=acc_cu,
                                        ty=inst.ty,
                                    )
                                assert isinstance(acc_cu, _CondUndefExpr)
                                target_env.values.pop(inst.dest, None)
                                target_env.undef_vars.discard(inst.dest)
                                target_env.cond_undef_vars[inst.dest] = acc_cu
                            else:
                                acc_v = _eval_operand(valid_in[-1][0], target_env, self.fresh)
                                for op, p_lbl in reversed(valid_in[:-1]):
                                    ec = edge_cond[(p_lbl, r_lbl)]
                                    ov = _eval_operand(op, target_env, self.fresh)
                                    if inst.ty.kind == "int" and inst.ty.bits == 1:
                                        acc_v = cast(
                                            z3.BoolRef,
                                            z3.If(ec, _as_bool(ov), _as_bool(acc_v)),
                                        )
                                    else:
                                        w = (
                                            inst.ty.bits
                                            if inst.ty.kind == "int" and inst.ty.bits > 0
                                            else 64
                                        )
                                        acc_v = cast(
                                            z3.BitVecRef,
                                            z3.If(ec, _as_bv(ov, w), _as_bv(acc_v, w)),
                                        )
                                _clear_undef_dest(inst.dest, target_env)
                                target_env.values[inst.dest] = acc_v
                        else:
                            _eval_header_inst(
                                inst,
                                target_env,
                                rc,
                                acc_pc,
                                check_obligations=check_obligations,
                                is_base_hdr=is_base_hdr,
                                skip_invariants=skip_invariants,
                                inv_specs_out=inv_specs_out,
                                pending_call_posts_out=pending_call_posts_out,
                                proven_invs_out=proven_invs_out,
                                proven_calls_out=proven_calls_out,
                                check_inv_step_ids=check_inv_step_ids,
                                failed_inv_step_out=failed_inv_step_out,
                            )
                    if r_lbl == guard_lbl:
                        break
                    rterm = rblk.terminator
                    if isinstance(rterm, BrTerm):
                        prev_ec = edge_cond.get((r_lbl, rterm.target))
                        edge_cond[(r_lbl, rterm.target)] = (
                            rc if prev_ec is None else cast(z3.BoolRef, z3.Or(prev_ec, rc))
                        )
                    elif isinstance(rterm, CondBrTerm):
                        bc = _as_bool(_eval_operand(rterm.cond, target_env, self.fresh))
                        t_ec = cast(z3.BoolRef, z3.And(rc, bc))
                        f_ec = cast(z3.BoolRef, z3.And(rc, z3.Not(bc)))
                        for tgt, ec_val in ((rterm.true_target, t_ec), (rterm.false_target, f_ec)):
                            prev_ec = edge_cond.get((r_lbl, tgt))
                            edge_cond[(r_lbl, tgt)] = (
                                ec_val
                                if prev_ec is None
                                else cast(z3.BoolRef, z3.Or(prev_ec, ec_val))
                            )

            c = _as_bool(_eval_operand(guard_term.cond, target_env, self.fresh))
            return c if guard_term.true_target == body_entry else cast(z3.BoolRef, z3.Not(c))

        base_pre_hdr_env = base_env.copy()
        base_hdr_facts: list[z3.BoolRef] = []
        base_guard = _eval_header_region_into(entry_phi_vals, base_env, hdr_pc_out=base_hdr_facts)

        # 2) Precompute useful blocks and loop-body post-dominators.
        header_region_set = set(header_region_order)
        loop_useful = self._loop_useful_blocks(bmap, loops, loop, relevant)
        loop_ipdom = _compute_ipdom(
            fn, allowed_blocks=loop.body - header_region_set, virtual_exit=loop.header
        )

        def _apply_equated_guard_phis(
            eq_map: dict[str, str],
            phi_vals: dict[str, Z3Val],
            target_env: _SymbolicEnv,
        ) -> None:
            for g_dest, h_dest in eq_map.items():
                if h_dest in target_env.undef_vars:
                    target_env.values.pop(g_dest, None)
                    target_env.cond_undef_vars.pop(g_dest, None)
                    target_env.undef_vars.add(g_dest)
                elif h_dest in target_env.cond_undef_vars:
                    target_env.values.pop(g_dest, None)
                    target_env.undef_vars.discard(g_dest)
                    target_env.cond_undef_vars[g_dest] = target_env.cond_undef_vars[h_dest]
                elif h_dest in phi_vals:
                    _clear_undef_dest(g_dest, target_env)
                    target_env.values[g_dest] = phi_vals[h_dest]

        def _bind_header_phis_from_backedge(
            be_from: str, be_env: _SymbolicEnv, target_env: _SymbolicEnv
        ) -> dict[str, Z3Val]:
            next_map: dict[str, Z3Val] = {}
            for phi in header_phis:
                self._bind_phi(phi, be_from, be_env, target_env)
                if (
                    phi.dest in target_env.values
                    and phi.dest not in target_env.undef_vars
                    and phi.dest not in target_env.cond_undef_vars
                ):
                    next_map[phi.dest] = target_env.values[phi.dest]
            return next_map

        # Trace `havoc_env` + `body_paths_havoc` to a monotone fixed point over `undef`
        # propagation across backedges (`havoc_undef_scalar_phis` & `havoc_init_struct_leaves`).
        while True:
            havoc_env = _make_havoc_env_for_phis()
            havoc_pre_hdr_env = havoc_env.copy()
            havoc_hdr_facts = []
            havoc_hdr_inv_specs = []
            pending_havoc_call_posts = {}
            havoc_guard = _eval_header_region_into(
                phi_havoc_syms,
                havoc_env,
                hdr_pc_out=havoc_hdr_facts,
                inv_specs_out=havoc_hdr_inv_specs,
                pending_call_posts_out=pending_havoc_call_posts,
            )

            # In multi-block SESE headers (e.g. `_StridedRangeIterator`), simplify internal
            # `guard_lbl` phis (such as `%yielded = phi [undef, ...], [%ivar, ...]`) to `h_sym`
            # ONLY when `hphi.dest` is an actual incoming SSA operand of `ginst` AND
            # `entry_pc /\ havoc_hdr_facts /\ havoc_guard` entails equality!
            equated_guard_phis: dict[str, str] = {}
            if len(header_region_order) > 1:
                guard_assumps = [*entry_pc, *havoc_hdr_facts, havoc_guard]
                for ginst in guard_blk.instructions:
                    if (
                        isinstance(ginst, PhiInst)
                        and ginst.ty.kind == "int"
                        and ginst.ty.bits > 1
                        and ginst.dest not in havoc_env.undef_vars
                        and (
                            ginst.dest in havoc_env.values
                            or ginst.dest in havoc_env.cond_undef_vars
                        )
                    ):
                        gbits = ginst.ty.bits
                        g_bv = _as_bv(
                            _eval_operand(
                                Operand(var=ginst.dest, ty=ginst.ty), havoc_env, self.fresh
                            ),
                            gbits,
                        )
                        for hphi in header_phis:
                            if (
                                hphi.ty.kind == "int"
                                and hphi.ty.bits == gbits
                                and hphi.dest not in havoc_undef_scalar_phis
                                and hphi.dest not in base_env.undef_vars
                                and hphi.dest not in base_env.cond_undef_vars
                                and any(op.var == hphi.dest for op, _ in ginst.incoming)
                            ):
                                h_bv = _as_bv(phi_havoc_syms[hphi.dest], gbits)
                                if self._check_entails(
                                    guard_assumps, cast(z3.BoolRef, g_bv == h_bv)
                                ):
                                    equated_guard_phis[ginst.dest] = hphi.dest
                                    break

            body_havoc_env = havoc_env.copy()
            _apply_equated_guard_phis(equated_guard_phis, phi_havoc_syms, body_havoc_env)

            body_truncated = [False]
            body_paths_havoc = self._trace_loop_body(
                bmap=bmap,
                dom=dom,
                loops=loops,
                loop=loop,
                useful=loop_useful,
                ipdom=loop_ipdom,
                start_label=body_entry,
                prev_label=guard_lbl,
                env=body_havoc_env,
                pc=[*entry_pc, *havoc_hdr_facts, havoc_guard],
                truncated=body_truncated,
            )
            if body_truncated[0]:
                break

            undef_refined = False
            for bp in body_paths_havoc:
                if bp.backedge_from is None:
                    continue
                for phi in header_phis:
                    for op, pred_lbl in phi.incoming:
                        if pred_lbl != bp.backedge_from:
                            continue
                        if _is_tracked_agg_type(phi.ty):
                            cur_lps = havoc_init_struct_leaves.get(phi.dest)
                            if not cur_lps:
                                continue
                            lmap = struct_phi_leaf_types[phi.dest]
                            for lp in list(cur_lps):
                                if (
                                    _resolve_struct_leaf(
                                        op,
                                        lp,
                                        lmap[lp],
                                        bp.end_env,
                                        self.fresh,
                                        entails_fn=lambda g, _bp=bp: self._check_entails(
                                            _bp.path_pc, g
                                        ),
                                    )
                                    is None
                                ):
                                    cur_lps.discard(lp)
                                    undef_refined = True
                        elif (
                            phi.dest not in havoc_undef_scalar_phis
                            and self._is_operand_tainted_on_path(op, bp.end_env, bp.path_pc)
                        ):
                            havoc_undef_scalar_phis.add(phi.dest)
                            undef_refined = True
            if not undef_refined:
                break

        body_base_env = base_env.copy()
        _apply_equated_guard_phis(equated_guard_phis, entry_phi_vals, body_base_env)
        if not body_truncated[0]:
            body_paths_base = self._trace_loop_body(
                bmap=bmap,
                dom=dom,
                loops=loops,
                loop=loop,
                useful=loop_useful,
                ipdom=loop_ipdom,
                start_label=body_entry,
                prev_label=guard_lbl,
                env=body_base_env,
                pc=[*entry_pc, *base_hdr_facts, base_guard],
                truncated=body_truncated,
            )
        else:
            body_paths_base = []

        has_multilevel_outer_jump = not continue_after_exit and any(
            bp.exit_edge is not None
            and bp.exit_edge[1] != exit_target
            and bp.exit_edge[1] in enclosing_bodies
            for bp in body_paths_havoc
        )
        if body_truncated[0] or has_multilevel_outer_jump:
            _fail_closed_unstructured_loop()
            return

        # Collect constant strides, symbolic `(4, 8, 16, 32, 64)` pow2 stride candidates,
        # and loop-invariant symbolic stride operands added to loop phis.
        loop_defined_vars: set[str] = set()
        for blk_lbl in loop.body:
            if blk_lbl not in bmap:
                continue
            for inst in bmap[blk_lbl].instructions:
                d_info = _inst_dest_type(inst)
                if d_info is not None:
                    loop_defined_vars.add(d_info[0])

        # Map any equated SESE `guard_lbl` `%yielded` phi back to its `header_phis` dest
        # so `next_i = %yielded + step` in `loop.body` registers strides on `%ivar`!
        phi_alias_map: dict[str, str] = {phi.dest: phi.dest for phi in header_phis}
        for g_dest, h_dest in equated_guard_phis.items():
            phi_alias_map[g_dest] = h_dest

        # Restrict stride candidate extraction to instructions that actually feed a
        # header phi's backedge incoming value (ignoring offsets like `bid * stride + c`).
        loop_inst_by_dest: dict[str, Instruction] = {}
        for blk_lbl in loop.body:
            if blk_lbl not in bmap:
                continue
            for inst in bmap[blk_lbl].instructions:
                if blk_lbl == loop.header and isinstance(inst, PhiInst):
                    continue
                d_info = _inst_dest_type(inst)
                if d_info is not None:
                    loop_inst_by_dest[d_info[0]] = inst

        phi_backedge_defs: dict[str, set[str]] = {}
        for phi in header_phis:
            bdefs: set[str] = set()
            stk = [
                op.var
                for op, pred_lbl in phi.incoming
                if pred_lbl in loop.body and op.var is not None
            ]
            while stk:
                cv = stk.pop()
                if cv in bdefs:
                    continue
                bdefs.add(cv)
                d_inst = loop_inst_by_dest.get(cv)
                if d_inst is not None:
                    stk.extend(_inst_operand_vars(d_inst))
            phi_backedge_defs[phi.dest] = bdefs

        detected_strides: dict[str, set[int]] = {}
        symbolic_stride_ops: dict[str, list[Operand]] = {}
        for blk_lbl in loop.body:
            if blk_lbl not in bmap:
                continue
            for inst in bmap[blk_lbl].instructions:
                if not isinstance(inst, BinOpInst) or inst.ty.kind != "int" or inst.ty.bits <= 1:
                    continue
                ibits = inst.ty.bits
                if inst.op == "add":
                    for p_op, s_op in ((inst.lhs, inst.rhs), (inst.rhs, inst.lhs)):
                        target_phi = phi_alias_map.get(p_op.var or "")
                        if target_phi is None or inst.dest not in phi_backedge_defs.get(
                            target_phi, set()
                        ):
                            continue
                        if s_op.const_int is not None:
                            c_s = abs(_to_signed_bits(s_op.const_int, ibits))
                            if 1 < c_s <= (1 << 30):
                                detected_strides.setdefault(target_phi, set()).add(c_s)
                        elif s_op.var is not None:
                            if s_op.var not in loop_defined_vars:
                                symbolic_stride_ops.setdefault(target_phi, []).append(s_op)
                                step_bv = _as_bv(_eval_operand(s_op, entry_env, self.fresh), ibits)
                                if self._check_entails(
                                    entry_pc,
                                    cast(
                                        z3.BoolRef,
                                        (step_bv & z3.BitVecVal(3, ibits))
                                        == z3.BitVecVal(0, ibits),
                                    ),
                                ):
                                    detected_strides.setdefault(target_phi, set()).update(
                                        (4, 8, 16, 32, 64)
                                    )
                            else:
                                detected_strides.setdefault(target_phi, set()).update(
                                    (4, 8, 16, 32, 64)
                                )
                elif inst.op == "sub":
                    target_phi = phi_alias_map.get(inst.lhs.var or "")
                    if target_phi is not None and inst.dest in phi_backedge_defs.get(
                        target_phi, set()
                    ):
                        if inst.rhs.const_int is not None:
                            c_s = abs(_to_signed_bits(inst.rhs.const_int, ibits))
                            if 1 < c_s <= (1 << 30):
                                detected_strides.setdefault(target_phi, set()).add(c_s)
                        elif inst.rhs.var is not None:
                            if inst.rhs.var not in loop_defined_vars:
                                step_bv = _as_bv(
                                    _eval_operand(inst.rhs, entry_env, self.fresh), ibits
                                )
                                if self._check_entails(
                                    entry_pc,
                                    cast(
                                        z3.BoolRef,
                                        (step_bv & z3.BitVecVal(3, ibits))
                                        == z3.BitVecVal(0, ibits),
                                    ),
                                ):
                                    detected_strides.setdefault(target_phi, set()).update(
                                        (4, 8, 16, 32, 64)
                                    )
                            else:
                                detected_strides.setdefault(target_phi, set()).update(
                                    (4, 8, 16, 32, 64)
                                )

        # 3) Auto-infer header invariants (`verified_auto_invs`, valid in body AND at exit)
        # via a non-circular Z3-verified fixed point (up to 3 passes).
        has_unsigned_ctx = _contains_unsigned_cmp([*entry_pc, havoc_guard])
        has_backedge = any(bp.backedge_from is not None for bp in body_paths_havoc)

        # Each candidate entry is `(havoc_pred, base_pred, eval_next_fn)`.
        all_candidates: list[
            tuple[z3.BoolRef, z3.BoolRef, Callable[[z3.BitVecRef], z3.BoolRef]]
        ] = []
        phi_tagged_candidates: list[
            tuple[z3.BoolRef, z3.BoolRef, PhiInst, Callable[[z3.BitVecRef], z3.BoolRef]]
        ] = []
        phi_guard_bounds: dict[str, list[tuple[str, z3.BitVecRef]]] = {}

        for phi in header_phis:
            if (
                phi.ty.kind != "int"
                or phi.ty.bits <= 1
                or phi.dest in havoc_undef_scalar_phis
                or phi.dest in base_env.undef_vars
                or phi.dest in base_env.cond_undef_vars
            ):
                continue
            cand_start = len(all_candidates)
            bits = phi.ty.bits
            e_bv = _as_bv(entry_phi_vals[phi.dest], bits)
            h_sym = _as_bv(phi_havoc_syms[phi.dest], bits)
            z0 = z3.BitVecVal(0, bits)
            z1 = z3.BitVecVal(1, bits)
            int_min_bv = z3.BitVecVal(-(1 << (bits - 1)), bits)
            int_max_bv = z3.BitVecVal((1 << (bits - 1)) - 1, bits)
            uint_max_bv = z3.BitVecVal((1 << bits) - 1, bits)

            # Start-value monotone bounds (count-up `>= start` and countdown `<= start`).
            all_candidates.append(
                (
                    cast(z3.BoolRef, h_sym >= e_bv),
                    z3.BoolVal(True),
                    lambda nbv, eb=e_bv: cast(z3.BoolRef, nbv >= eb),
                )
            )
            all_candidates.append(
                (
                    cast(z3.BoolRef, h_sym <= e_bv),
                    z3.BoolVal(True),
                    lambda nbv, eb=e_bv: cast(z3.BoolRef, nbv <= eb),
                )
            )
            if has_unsigned_ctx:
                all_candidates.append(
                    (
                        cast(z3.BoolRef, z3.UGE(h_sym, e_bv)),
                        z3.BoolVal(True),
                        lambda nbv, eb=e_bv: cast(z3.BoolRef, z3.UGE(nbv, eb)),
                    )
                )
                all_candidates.append(
                    (
                        cast(z3.BoolRef, z3.ULE(h_sym, e_bv)),
                        z3.BoolVal(True),
                        lambda nbv, eb=e_bv: cast(z3.BoolRef, z3.ULE(nbv, eb)),
                    )
                )

            # Constant & power-of-2 stride congruence candidates (checked BEFORE guard limits
            # so `while i != n: i += 8` has `(i & 7) == 0` available when proving `i <= n`!).
            e_is_zero = z3.is_bv_value(z3.simplify(e_bv)) and (
                cast(z3.BitVecNumRef, z3.simplify(e_bv)).as_long() == 0
            )
            for stride in sorted(detected_strides.get(phi.dest, ())):
                if (stride & (stride - 1)) == 0:
                    mask = z3.BitVecVal(stride - 1, bits)
                    if e_is_zero:
                        all_candidates.append(
                            (
                                cast(z3.BoolRef, (h_sym & mask) == z0),
                                z3.BoolVal(True),
                                lambda nbv, m=mask, z=z0: cast(z3.BoolRef, (nbv & m) == z),
                            )
                        )
                    else:
                        all_candidates.append(
                            (
                                cast(z3.BoolRef, ((h_sym - e_bv) & mask) == z0),
                                z3.BoolVal(True),
                                lambda nbv, eb=e_bv, m=mask, z=z0: cast(
                                    z3.BoolRef, ((nbv - eb) & m) == z
                                ),
                            )
                        )
                else:
                    sv = z3.BitVecVal(stride, bits)
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, z3.SRem(h_sym - e_bv, sv) == z0),
                            z3.BoolVal(True),
                            lambda nbv, eb=e_bv, s=sv, z=z0: cast(
                                z3.BoolRef, z3.SRem(nbv - eb, s) == z
                            ),
                        )
                    )

            gbounds = _extract_phi_guard_bounds(havoc_guard, h_sym)
            phi_guard_bounds[phi.dest] = gbounds
            for pred, lim_bv in gbounds:
                if pred == "slt":
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, h_sym <= lim_bv),
                            cast(z3.BoolRef, e_bv <= lim_bv),
                            lambda nbv, lb=lim_bv: cast(z3.BoolRef, nbv <= lb),
                        )
                    )
                elif pred == "sle":
                    lim_p1 = lim_bv + z1
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, h_sym <= lim_p1),
                            cast(z3.BoolRef, z3.And(lim_bv < int_max_bv, e_bv <= lim_p1)),
                            lambda nbv, lp=lim_p1: cast(z3.BoolRef, nbv <= lp),
                        )
                    )
                elif pred == "sgt":
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, h_sym >= lim_bv),
                            cast(z3.BoolRef, e_bv >= lim_bv),
                            lambda nbv, lb=lim_bv: cast(z3.BoolRef, nbv >= lb),
                        )
                    )
                elif pred == "sge":
                    lim_m1 = lim_bv - z1
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, h_sym >= lim_m1),
                            cast(z3.BoolRef, z3.And(lim_bv > int_min_bv, e_bv >= lim_m1)),
                            lambda nbv, lm=lim_m1: cast(z3.BoolRef, nbv >= lm),
                        )
                    )
                elif pred == "ult":
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, z3.ULE(h_sym, lim_bv)),
                            cast(z3.BoolRef, z3.ULE(e_bv, lim_bv)),
                            lambda nbv, lb=lim_bv: cast(z3.BoolRef, z3.ULE(nbv, lb)),
                        )
                    )
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, h_sym <= lim_bv),
                            cast(z3.BoolRef, z3.And(lim_bv >= z0, e_bv >= z0, e_bv <= lim_bv)),
                            lambda nbv, lb=lim_bv: cast(z3.BoolRef, nbv <= lb),
                        )
                    )
                elif pred == "ule":
                    lim_p1 = lim_bv + z1
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, z3.ULE(h_sym, lim_p1)),
                            cast(
                                z3.BoolRef,
                                z3.And(z3.ULT(lim_bv, uint_max_bv), z3.ULE(e_bv, lim_p1)),
                            ),
                            lambda nbv, lp=lim_p1: cast(z3.BoolRef, z3.ULE(nbv, lp)),
                        )
                    )
                elif pred == "ugt":
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, z3.UGE(h_sym, lim_bv)),
                            cast(z3.BoolRef, z3.UGE(e_bv, lim_bv)),
                            lambda nbv, lb=lim_bv: cast(z3.BoolRef, z3.UGE(nbv, lb)),
                        )
                    )
                elif pred == "uge":
                    lim_m1 = lim_bv - z1
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, z3.UGE(h_sym, lim_m1)),
                            cast(z3.BoolRef, z3.And(z3.UGT(lim_bv, z0), z3.UGE(e_bv, lim_m1))),
                            lambda nbv, lm=lim_m1: cast(z3.BoolRef, z3.UGE(nbv, lm)),
                        )
                    )
                elif pred == "ne":
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, h_sym <= lim_bv),
                            cast(z3.BoolRef, e_bv <= lim_bv),
                            lambda nbv, lb=lim_bv: cast(z3.BoolRef, nbv <= lb),
                        )
                    )
                    all_candidates.append(
                        (
                            cast(z3.BoolRef, h_sym >= lim_bv),
                            cast(z3.BoolRef, e_bv >= lim_bv),
                            lambda nbv, lb=lim_bv: cast(z3.BoolRef, nbv >= lb),
                        )
                    )
                    if has_unsigned_ctx:
                        all_candidates.append(
                            (
                                cast(z3.BoolRef, z3.ULE(h_sym, lim_bv)),
                                cast(z3.BoolRef, z3.ULE(e_bv, lim_bv)),
                                lambda nbv, lb=lim_bv: cast(z3.BoolRef, z3.ULE(nbv, lb)),
                            )
                        )
                        all_candidates.append(
                            (
                                cast(z3.BoolRef, z3.UGE(h_sym, lim_bv)),
                                cast(z3.BoolRef, z3.UGE(e_bv, lim_bv)),
                                lambda nbv, lb=lim_bv: cast(z3.BoolRef, z3.UGE(nbv, lb)),
                            )
                        )

            for ch, cb, nfn in all_candidates[cand_start:]:
                phi_tagged_candidates.append((ch, cb, phi, nfn))

        verified_auto_invs: list[z3.BoolRef] = []
        verified_auto_ids: set[int] = set()
        if body_paths_havoc:
            # Filter candidates whose base case holds on entry once.
            base_valid_cands: list[
                tuple[z3.BoolRef, PhiInst, Callable[[z3.BitVecRef], z3.BoolRef]]
            ] = []
            for cand_havoc, cand_base, c_phi, next_fn in phi_tagged_candidates:
                if cand_havoc.get_id() in verified_auto_ids:
                    continue
                if not z3.is_true(cand_base) and not self._check_entails(entry_pc, cand_base):
                    continue
                base_valid_cands.append((cand_havoc, c_phi, next_fn))

            for _pass in range(3):
                added_in_pass = False
                still_pending: list[
                    tuple[z3.BoolRef, PhiInst, Callable[[z3.BitVecRef], z3.BoolRef]]
                ] = []
                for cand_havoc, c_phi, next_fn in base_valid_cands:
                    if cand_havoc.get_id() in verified_auto_ids:
                        continue
                    cbits = c_phi.ty.bits
                    all_preserved = True
                    hdr_only_pc = [
                        *entry_pc,
                        *havoc_hdr_facts,
                        havoc_guard,
                        *verified_auto_invs,
                        cand_havoc,
                    ]
                    proven_next_ids: set[int] = set()
                    for bpath in body_paths_havoc:
                        if bpath.backedge_from is None:
                            continue
                        next_bv = _as_bv(
                            self._eval_phi(c_phi, bpath.backedge_from, bpath.end_env), cbits
                        )
                        cand_next = next_fn(next_bv)
                        cn_id = cand_next.get_id()
                        if cn_id in proven_next_ids:
                            continue
                        if self._check_entails(hdr_only_pc, cand_next):
                            proven_next_ids.add(cn_id)
                            continue
                        if not self._check_entails(
                            [*bpath.path_pc, *verified_auto_invs, cand_havoc], cand_next
                        ):
                            all_preserved = False
                            break
                    if all_preserved:
                        verified_auto_ids.add(cand_havoc.get_id())
                        verified_auto_invs.append(cand_havoc)
                        added_in_pass = True
                    else:
                        still_pending.append((cand_havoc, c_phi, next_fn))
                base_valid_cands = still_pending
                if not added_in_pass or not base_valid_cands:
                    break

        # 3b) Infer body-only upper-bound & strided strengthening (`verified_body_facts`),
        # kept strictly separate from `verified_auto_invs` so `exit_pc` stays satisfiable!
        verified_body_facts: list[z3.BoolRef] = []
        verified_body_ids: set[int] = set()

        def _add_body_fact(f: z3.BoolRef) -> None:
            fid = f.get_id()
            if fid not in verified_body_ids and fid not in verified_auto_ids:
                verified_body_ids.add(fid)
                verified_body_facts.append(f)

        body_guard_assumps = [*entry_pc, havoc_guard, *verified_auto_invs]
        for phi in header_phis:
            if (
                phi.ty.kind != "int"
                or phi.ty.bits <= 1
                or phi.dest in havoc_undef_scalar_phis
                or phi.dest in base_env.undef_vars
                or phi.dest in base_env.cond_undef_vars
            ):
                continue
            bits = phi.ty.bits
            e_bv = _as_bv(entry_phi_vals[phi.dest], bits)
            h_sym = _as_bv(phi_havoc_syms[phi.dest], bits)
            z0 = z3.BitVecVal(0, bits)

            cand_limits: list[z3.BitVecRef] = []
            seen_lim_ids: set[int] = set()
            for _pred, lim_bv in phi_guard_bounds.get(phi.dest, ()):
                if lim_bv.get_id() not in seen_lim_ids:
                    seen_lim_ids.add(lim_bv.get_id())
                    cand_limits.append(lim_bv)

            cand_strides: list[tuple[z3.BitVecRef, int | None]] = [
                (z3.BitVecVal(s, bits), s) for s in sorted(detected_strides.get(phi.dest, ()))
            ]
            seen_stride_ids: set[int] = {sbv.get_id() for sbv, _ in cand_strides}
            for s_op in symbolic_stride_ops.get(phi.dest, ()):
                sbv = _as_bv(_eval_operand(s_op, entry_env, self.fresh), bits)
                if sbv.get_id() not in seen_stride_ids:
                    seen_stride_ids.add(sbv.get_id())
                    cand_strides.append((sbv, None))

            for lim_bv in cand_limits:
                strict_lt = cast(z3.BoolRef, h_sym < lim_bv)
                if not self._check_entails(body_guard_assumps, strict_lt):
                    continue
                _add_body_fact(strict_lt)

                if not has_backedge or not cand_strides:
                    continue
                if not self._check_entails(body_guard_assumps, cast(z3.BoolRef, h_sym >= e_bv)):
                    continue

                for stride_bv, const_s in cand_strides:
                    if not self._check_entails(
                        entry_pc,
                        cast(z3.BoolRef, z3.And(e_bv >= z0, stride_bv > z0, e_bv <= lim_bv)),
                    ):
                        continue
                    if const_s is not None and (const_s & (const_s - 1)) == 0:
                        smask = z3.BitVecVal(const_s - 1, bits)
                        div_lim_goal = cast(z3.BoolRef, ((lim_bv - e_bv) & smask) == z0)
                        rem_cur = (h_sym - e_bv) & smask
                    else:
                        div_lim_goal = cast(z3.BoolRef, z3.SRem(lim_bv - e_bv, stride_bv) == z0)
                        rem_cur = z3.SRem(h_sym - e_bv, stride_bv)
                    if not self._check_entails(entry_pc, div_lim_goal):
                        continue

                    joint_cur = cast(
                        z3.BoolRef, z3.And(h_sym >= e_bv, h_sym <= lim_bv, rem_cur == z0)
                    )
                    joint_ok = True
                    for bpath in body_paths_havoc:
                        if bpath.backedge_from is None:
                            continue
                        next_bv = _as_bv(
                            self._eval_phi(phi, bpath.backedge_from, bpath.end_env), bits
                        )
                        if const_s is not None and (const_s & (const_s - 1)) == 0:
                            rem_next = (next_bv - e_bv) & z3.BitVecVal(const_s - 1, bits)
                        else:
                            rem_next = z3.SRem(next_bv - e_bv, stride_bv)
                        joint_next = cast(
                            z3.BoolRef,
                            z3.And(next_bv >= e_bv, next_bv <= lim_bv, rem_next == z0),
                        )
                        if not self._check_entails(
                            [*bpath.path_pc, *verified_auto_invs, joint_cur], joint_next
                        ):
                            joint_ok = False
                            break
                    if joint_ok:
                        _add_body_fact(cast(z3.BoolRef, h_sym <= lim_bv - stride_bv))
                        _add_body_fact(cast(z3.BoolRef, h_sym + stride_bv <= lim_bv))

        # 3c) Verify contracts, inductive header `invariant`s, & call `requires` inside the
        # loop header region on BOTH iteration-0 entry (`entry_pc`) and post-backedge iterations.
        verified_hdr_step_facts: list[z3.BoolRef] = []
        verified_base_extra: list[z3.BoolRef] = []
        iter0_can_enter = True
        if header_has_obligations:
            base_proven_hdr_invs: set[int] = set()
            base_proven_hdr_calls: set[int] = set()
            entry_is_sat = self._is_sat(entry_pc)
            if entry_is_sat:
                verified_base_hdr_pc = list(entry_pc)
                verified_base_guard = _eval_header_region_into(
                    entry_phi_vals,
                    base_pre_hdr_env.copy(),
                    hdr_pc_out=verified_base_hdr_pc,
                    check_obligations=True,
                    is_base_hdr=True,
                    proven_invs_out=base_proven_hdr_invs,
                    proven_calls_out=base_proven_hdr_calls,
                )
                verified_base_extra = verified_base_hdr_pc[len(entry_pc) :]
                iter0_can_enter = self._is_sat([*verified_base_hdr_pc, verified_base_guard])
            else:
                iter0_can_enter = False

            # Inductive Houdini fixed-point check for `ContractInst(kind="invariant")` in header.
            if entry_is_sat and havoc_hdr_inv_specs and has_backedge:
                cand_specs = [
                    (ii, hc) for ii, hc in havoc_hdr_inv_specs if id(ii) in base_proven_hdr_invs
                ]
                while cand_specs:
                    cand_ids = {id(ii) for ii, _ in cand_specs}
                    cand_clauses = [hc for _, hc in cand_specs]
                    failed_inv_ids: set[int] = set()
                    for bpath in body_paths_havoc:
                        if bpath.backedge_from is None:
                            continue
                        allowed_call_gates: set[int] = set()
                        for c_inst, c_sum, c_subs, c_env, c_pc, _c_ex, _c_seq in bpath.calls:
                            if not c_sum.ensures_verified:
                                continue
                            c_assumps = [
                                *c_pc,
                                *verified_auto_invs,
                                *verified_body_facts,
                                *cand_clauses,
                            ]
                            if not self._call_violates_transitive_noundef(
                                c_inst, c_sum, c_env, c_assumps
                            ) and all(
                                self._check_entails(
                                    c_assumps, self._instantiate_callee_req(rf, c_subs)
                                )
                                for rf, _ in c_sum.requires_formulas
                            ):
                                allowed_call_gates.add(id(c_inst))
                        step_extra = [
                            f
                            for gid, f in bpath.end_extra
                            if gid is None or gid in allowed_call_gates
                        ]
                        step_pc_hdr = [
                            *bpath.path_pc,
                            *verified_auto_invs,
                            *verified_body_facts,
                            *cand_clauses,
                            *step_extra,
                        ]
                        if not self._is_sat(step_pc_hdr):
                            continue
                        next_hdr_env = entry_env.copy()
                        next_phis_hdr = _bind_header_phis_from_backedge(
                            bpath.backedge_from, bpath.end_env, next_hdr_env
                        )
                        next_hdr_env.named_inputs.update(bpath.end_env.named_inputs)
                        next_hdr_env.unsigned_inputs.update(bpath.end_env.unsigned_inputs)
                        _ = _eval_header_region_into(
                            next_phis_hdr,
                            next_hdr_env,
                            hdr_pc_out=list(step_pc_hdr),
                            check_obligations=False,
                            check_inv_step_ids=cand_ids - failed_inv_ids,
                            failed_inv_step_out=failed_inv_ids,
                        )
                    if failed_inv_ids:
                        cand_specs = [
                            (ii, hc) for ii, hc in cand_specs if id(ii) not in failed_inv_ids
                        ]
                    else:
                        break
                verified_hdr_step_facts.extend(hc for _, hc in cand_specs)

            if has_backedge and iter0_can_enter:
                havoc_proven_hdr_calls: set[int] = set()
                _ = _eval_header_region_into(
                    phi_havoc_syms,
                    havoc_pre_hdr_env.copy(),
                    hdr_pc_out=[*entry_pc, *verified_auto_invs, *verified_hdr_step_facts],
                    check_obligations=True,
                    is_base_hdr=False,
                    skip_invariants=True,
                    proven_calls_out=havoc_proven_hdr_calls,
                )
                for call_id, hpost_clause in pending_havoc_call_posts.items():
                    if call_id in base_proven_hdr_calls and call_id in havoc_proven_hdr_calls:
                        verified_hdr_step_facts.append(hpost_clause)

        # 3d) Observe facts in `header_non_phis` under pre-guard `hdr_pc` (no body facts!).
        if (self._fn_collect_body or self._fn_has_race_free) and len(header_region_order) == 1:
            hdr_pc = [*entry_pc, *verified_auto_invs]
            if (
                (
                    self._fn_has_align_contracts
                    or bool(self._fn_slice_meta)
                    or self._fn_has_div_rem
                    or self._fn_has_race_free
                )
                and header_non_phis
                and self._is_sat(hdr_pc)
            ):
                hdr_obs_env = havoc_pre_hdr_env.copy()
                for inst in header_non_phis:
                    if isinstance(inst, UnknownInst):
                        self._observe_mem_inst(inst, hdr_obs_env, hdr_pc)
                    elif isinstance(inst, BinOpInst) and inst.op in ("sdiv", "srem"):
                        self._observe_div_rem(inst, hdr_obs_env, hdr_pc)
                    _eval_pure_inst(inst, hdr_obs_env, self.fresh)

        # 4a) Verify explicit `mover.invariant(...)` in `loop.body` on iteration-0 entry,
        #     gating sequential invariants by `id(inst)` so failed entry invariants never
        #     poison subsequent invariants or body obligations.
        loop_body_invs = [*verified_auto_invs, *verified_hdr_step_facts, *verified_body_facts]

        def _compute_allowed_gates_on_path(
            path_obj: _LoopBodyPath,
            extra_base_facts: list[z3.BoolRef],
            active_inv_ids: set[int],
        ) -> set[int]:
            gates: set[int] = set(active_inv_ids)
            for c_inst, c_sum, c_subs, c_env, c_pc, c_ex, _c_seq in path_obj.calls:
                if not c_sum.ensures_verified:
                    continue
                c_filt = [f for gid, f in c_ex if gid is None or gid in gates]
                c_assumps = [*extra_base_facts, *c_pc, *c_filt]
                if not self._call_violates_transitive_noundef(
                    c_inst, c_sum, c_env, c_assumps
                ) and all(
                    self._check_entails(c_assumps, self._instantiate_callee_req(rf, c_subs))
                    for rf, _ in c_sum.requires_formulas
                ):
                    gates.add(id(c_inst))
            return gates

        all_body_inv_ids: set[int] = {
            id(inv_inst)
            for bp in (*body_paths_base, *body_paths_havoc)
            for inv_inst, *_ in bp.invariants
        }
        entry_failed_inv_ids: set[int] = set()
        if iter0_can_enter:
            for bpath in body_paths_base:
                b_entry_pc = [*bpath.path_pc, *verified_base_extra]
                if not self._is_sat(b_entry_pc):
                    continue
                cur_entry_inv_ids: set[int] = set()
                for inv_inst, inv_cond_0, inv_pc_0, inv_extra_0 in bpath.invariants:
                    entry_gates = (
                        _compute_allowed_gates_on_path(
                            bpath,
                            verified_base_extra,
                            cur_entry_inv_ids - entry_failed_inv_ids,
                        )
                        if bpath.calls
                        else (cur_entry_inv_ids - entry_failed_inv_ids)
                    )
                    filt_ex_0 = [f for gid, f in inv_extra_0 if gid is None or gid in entry_gates]
                    inv_assumps_0 = [*inv_pc_0, *verified_base_extra, *filt_ex_0]
                    if not self._is_sat(inv_assumps_0):
                        continue
                    ob_entry = self._prove_obligation(
                        kind="invariant_entry",
                        fn=fn,
                        loc=inv_inst.loc,
                        detail="loop `mover.invariant(...)` holds on entry",
                        assumptions=inv_assumps_0,
                        goal=inv_cond_0,
                        named_inputs=bpath.end_env.named_inputs,
                        site_id=("inv_entry", loop.header, id(inv_inst)),
                        unsigned_inputs=bpath.end_env.unsigned_inputs,
                    )
                    if ob_entry.status == "PROVEN":
                        if id(inv_inst) not in entry_failed_inv_ids:
                            cur_entry_inv_ids.add(id(inv_inst))
                    else:
                        entry_failed_inv_ids.add(id(inv_inst))
                        cur_entry_inv_ids.discard(id(inv_inst))
        else:
            entry_failed_inv_ids = set(all_body_inv_ids)

        # 4b) Houdini fixed-point `invariant_step` pruning across all reachable backedges
        #     (run BEFORE Step 5 so failed/coupled body invariants never poison `prove`,
        #     `call_requires`, lowered fact observations, `verified_exit_invs`, or `break_pc`).
        cand_body_inv_ids: set[int] = all_body_inv_ids - entry_failed_inv_ids
        backedge_next_cache: list[tuple[_LoopBodyPath, list[_LoopBodyPath]]] = []
        if iter0_can_enter and all_body_inv_ids:
            for bpath in body_paths_havoc:
                if bpath.backedge_from is None:
                    continue
                if not self._is_sat([*bpath.path_pc, *loop_body_invs]):
                    continue
                next_env_b = entry_env.copy()
                next_phis_b = _bind_header_phis_from_backedge(
                    bpath.backedge_from, bpath.end_env, next_env_b
                )
                next_env_b.named_inputs.update(bpath.end_env.named_inputs)
                next_env_b.unsigned_inputs.update(bpath.end_env.unsigned_inputs)
                next_hdr_facts_b: list[z3.BoolRef] = []
                next_guard_b = _eval_header_region_into(
                    next_phis_b, next_env_b, hdr_pc_out=next_hdr_facts_b
                )
                _apply_equated_guard_phis(equated_guard_phis, next_phis_b, next_env_b)
                next_paths_b = self._trace_loop_body(
                    bmap=bmap,
                    dom=dom,
                    loops=loops,
                    loop=loop,
                    useful=loop_useful,
                    ipdom=loop_ipdom,
                    start_label=body_entry,
                    prev_label=guard_lbl,
                    env=next_env_b,
                    pc=[*next_hdr_facts_b, next_guard_b],
                )
                if any(np.invariants for np in next_paths_b):
                    backedge_next_cache.append((bpath, next_paths_b))

        while cand_body_inv_ids and backedge_next_cache:
            newly_failed: set[int] = set()
            for bpath, next_paths_b in backedge_next_cache:
                allowed_bpath_gates = _compute_allowed_gates_on_path(
                    bpath, loop_body_invs, cand_body_inv_ids
                )
                step_extra_b = [
                    f for gid, f in bpath.end_extra if gid is None or gid in allowed_bpath_gates
                ]
                step_base_pc = [*bpath.path_pc, *loop_body_invs, *step_extra_b]
                if not self._is_sat(step_base_pc):
                    continue
                for npath in next_paths_b:
                    if not self._is_sat([*step_base_pc, *npath.path_pc]):
                        continue
                    cur_next_inv_ids: set[int] = set()
                    for inv_inst, inv_cond_n, inv_pc_n, inv_extra_n in npath.invariants:
                        inv_id = id(inv_inst)
                        if inv_id not in cand_body_inv_ids:
                            continue
                        active_next = cur_next_inv_ids - newly_failed
                        next_gates = (
                            _compute_allowed_gates_on_path(npath, step_base_pc, active_next)
                            if npath.calls
                            else active_next
                        )
                        filt_ex_n = [
                            f for gid, f in inv_extra_n if gid is None or gid in next_gates
                        ]
                        inv_assumps_n = [*step_base_pc, *inv_pc_n, *filt_ex_n]
                        if not self._is_sat(inv_assumps_n):
                            continue
                        ob_step = self._prove_obligation(
                            kind="invariant_step",
                            fn=fn,
                            loc=inv_inst.loc,
                            detail="loop `mover.invariant(...)` preserved by iteration",
                            assumptions=inv_assumps_n,
                            goal=inv_cond_n,
                            named_inputs=bpath.end_env.named_inputs,
                            site_id=("inv_step", loop.header, inv_id),
                            unsigned_inputs=bpath.end_env.unsigned_inputs,
                        )
                        if ob_step.status == "PROVEN":
                            if inv_id not in newly_failed:
                                cur_next_inv_ids.add(inv_id)
                        else:
                            newly_failed.add(inv_id)
                            cur_next_inv_ids.discard(inv_id)
            if not newly_failed:
                break
            cand_body_inv_ids -= newly_failed

        verified_body_inv_ids: set[int] = set(cand_body_inv_ids)

        # Also record `invariant_step` obligations for any `entry_failed_inv_ids` reachable
        # on backedges under `verified_body_inv_ids` (never assuming failed entry invariants!).
        if iter0_can_enter and entry_failed_inv_ids and backedge_next_cache:
            for bpath, next_paths_b in backedge_next_cache:
                allowed_bpath_gates = _compute_allowed_gates_on_path(
                    bpath, loop_body_invs, verified_body_inv_ids
                )
                step_extra_b = [
                    f for gid, f in bpath.end_extra if gid is None or gid in allowed_bpath_gates
                ]
                step_base_pc = [*bpath.path_pc, *loop_body_invs, *step_extra_b]
                if not self._is_sat(step_base_pc):
                    continue
                for npath in next_paths_b:
                    if not self._is_sat([*step_base_pc, *npath.path_pc]):
                        continue
                    next_gates = (
                        _compute_allowed_gates_on_path(npath, step_base_pc, verified_body_inv_ids)
                        if npath.calls
                        else verified_body_inv_ids
                    )
                    for inv_inst, inv_cond_n, inv_pc_n, inv_extra_n in npath.invariants:
                        inv_id = id(inv_inst)
                        if inv_id not in entry_failed_inv_ids:
                            continue
                        filt_ex_n = [
                            f for gid, f in inv_extra_n if gid is None or gid in next_gates
                        ]
                        inv_assumps_n = [*step_base_pc, *inv_pc_n, *filt_ex_n]
                        if not self._is_sat(inv_assumps_n):
                            continue
                        self._prove_obligation(
                            kind="invariant_step",
                            fn=fn,
                            loc=inv_inst.loc,
                            detail="loop `mover.invariant(...)` preserved by iteration",
                            assumptions=inv_assumps_n,
                            goal=inv_cond_n,
                            named_inputs=bpath.end_env.named_inputs,
                            site_id=("inv_step", loop.header, inv_id),
                            unsigned_inputs=bpath.end_env.unsigned_inputs,
                        )

        # 5) Verify body obligations + observe lowered facts!
        # Seed `proven_gates` strictly with `verified_body_inv_ids`; only obligations that
        # return `"PROVEN"` unlock their downstream gated facts!
        filtered_end_extra_by_path: list[tuple[_LoopBodyPath, list[z3.BoolRef]]] = []
        seen_prove_queries: dict[tuple[int, tuple[int, ...]], bool] = {}
        seen_call_queries: dict[tuple[int, tuple[int, ...]], bool] = {}
        seen_obs_branches: set[tuple[int, tuple[int, ...]]] = set()
        seen_obs_mem: set[tuple[int, tuple[int, ...]]] = set()
        seen_obs_div: set[tuple[int, tuple[int, ...]]] = set()
        seen_inner_queries: set[tuple[str, str, tuple[int, ...]]] = set()

        def _pc_sig(clauses: list[z3.BoolRef]) -> tuple[int, ...]:
            return tuple(c.get_id() for c in clauses)

        for bpath in body_paths_havoc:
            proven_gates: set[int] = set(verified_body_inv_ids)

            def _filt_ex(
                raw_ex: list[tuple[int | None, z3.BoolRef]],
                _pg: set[int] = proven_gates,
            ) -> list[z3.BoolRef]:
                return [f for gid, f in raw_ex if gid is None or gid in _pg]

            assumptions = [*bpath.path_pc, *loop_body_invs]
            path_is_sat = self._is_sat(assumptions)

            for ax in bpath.axioms:
                if path_is_sat:
                    self._record_axiom(fn, ax)

            ordered_events: list[tuple[int, str, int]] = [
                *((seq, "prove", idx) for idx, (*_, seq) in enumerate(bpath.proves)),
                *((seq, "ensures", idx) for idx, (*_, seq) in enumerate(bpath.ensures)),
                *((seq, "call", idx) for idx, (*_, seq) in enumerate(bpath.calls)),
            ]
            ordered_events.sort()

            for _seq, ev_kind, ev_idx in ordered_events:
                if ev_kind == "prove":
                    pr_inst, pr_cond, pr_pc, pr_extra, _ = bpath.proves[ev_idx]
                    pr_assumps = [*pr_pc, *loop_body_invs, *_filt_ex(pr_extra)]
                    q_key = (id(pr_inst), _pc_sig(pr_assumps))
                    if q_key in seen_prove_queries:
                        if seen_prove_queries[q_key]:
                            proven_gates.add(id(pr_inst))
                        continue
                    if not (path_is_sat or self._is_sat(pr_assumps)):
                        seen_prove_queries[q_key] = True
                        continue
                    if (
                        isinstance(pr_inst, PtrContractInst)
                        and pr_inst.kind == "prove_bank_conflict_free"
                    ):
                        ob = self._prove_bank_conflict_free(
                            fn=fn,
                            inst=pr_inst,
                            addr_expr=cast(z3.BitVecRef, pr_cond),
                            cur_env=bpath.end_env,
                            cur_pc=pr_assumps,
                            detail_suffix=" inside loop",
                        )
                    elif (
                        isinstance(pr_inst, PtrContractInst)
                        and pr_inst.kind == "prove_mma_fragment_layout"
                    ):
                        ob = self._prove_mma_fragment_layout(
                            fn=fn,
                            inst=pr_inst,
                            cur_env=bpath.end_env,
                            cur_pc=pr_assumps,
                            detail_suffix=" inside loop",
                        )
                    else:
                        if isinstance(pr_inst, PtrContractInst):
                            pr_detail = f"`{_ptr_contract_label(pr_inst)}` inside loop"
                        elif isinstance(pr_inst, ContractInst) and pr_inst.kind == "unreachable":
                            pr_detail = (
                                "`mover.verified_unreachable()` branch is reachable inside loop"
                            )
                        else:
                            pr_detail = "`mover.prove(...)` inside loop"
                        ob = self._prove_obligation(
                            kind="prove",
                            fn=fn,
                            loc=pr_inst.loc,
                            detail=pr_detail,
                            assumptions=pr_assumps,
                            goal=cast(z3.BoolRef, pr_cond),
                            named_inputs=bpath.end_env.named_inputs,
                            site_id=("inst", id(pr_inst)),
                            unsigned_inputs=bpath.end_env.unsigned_inputs,
                        )
                    is_pr_ok = ob.status == "PROVEN"
                    seen_prove_queries[q_key] = is_pr_ok
                    if is_pr_ok:
                        proven_gates.add(id(pr_inst))
                elif ev_kind == "ensures":
                    en_inst, en_cond, en_pc, en_extra, _ = bpath.ensures[ev_idx]
                    en_assumps = [*en_pc, *loop_body_invs, *_filt_ex(en_extra)]
                    q_key = (id(en_inst), _pc_sig(en_assumps))
                    if q_key in seen_prove_queries:
                        if seen_prove_queries[q_key]:
                            proven_gates.add(id(en_inst))
                        continue
                    if not (path_is_sat or self._is_sat(en_assumps)):
                        seen_prove_queries[q_key] = True
                        continue
                    en_detail = (
                        f"`{_ptr_contract_label(en_inst)}` inside loop"
                        if isinstance(en_inst, PtrContractInst)
                        else "`mover.ensures(...)` inside loop"
                    )
                    ob = self._prove_obligation(
                        kind="ensures",
                        fn=fn,
                        loc=en_inst.loc,
                        detail=en_detail,
                        assumptions=en_assumps,
                        goal=en_cond,
                        named_inputs=bpath.end_env.named_inputs,
                        site_id=("inst", id(en_inst)),
                        unsigned_inputs=bpath.end_env.unsigned_inputs,
                    )
                    is_en_ok = ob.status == "PROVEN"
                    seen_prove_queries[q_key] = is_en_ok
                    if is_en_ok:
                        proven_gates.add(id(en_inst))
                else:
                    (
                        call_inst,
                        call_summary,
                        call_subs,
                        call_env,
                        call_pc,
                        call_extra,
                        _,
                    ) = bpath.calls[ev_idx]
                    call_assumps = [*call_pc, *loop_body_invs, *_filt_ex(call_extra)]
                    cq_key = (id(call_inst), _pc_sig(call_assumps))
                    if cq_key in seen_call_queries:
                        if seen_call_queries[cq_key]:
                            proven_gates.add(id(call_inst))
                        continue
                    if not (path_is_sat or self._is_sat(call_assumps)):
                        seen_call_queries[cq_key] = True
                        proven_gates.add(id(call_inst))
                        continue
                    self._mark_called(call_inst.callee)
                    is_call_ok = self._check_call_requires(
                        fn, call_inst, call_summary, call_subs, call_env, call_assumps
                    )
                    seen_call_queries[cq_key] = is_call_ok
                    if is_call_ok:
                        proven_gates.add(id(call_inst))
                    else:
                        self._fn_failed_z3_call_sites.add(id(call_inst))

            if self._fn_collect_body or self._fn_has_race_free:
                for mem_inst, mem_env, mem_pc, mem_extra in bpath.mem_ops:
                    mem_assumps = [*mem_pc, *loop_body_invs, *_filt_ex(mem_extra)]
                    mq_key = (id(mem_inst), _pc_sig(mem_assumps))
                    if mq_key in seen_obs_mem:
                        continue
                    seen_obs_mem.add(mq_key)
                    if self._is_sat(mem_assumps):
                        self._observe_mem_inst(mem_inst, mem_env, mem_assumps)
            if self._fn_collect_body:
                for sm_gate, sm_line, sm_pc, sm_extra in bpath.slice_markers:
                    if sm_gate is not None and sm_gate not in proven_gates:
                        continue
                    if sm_line in self._fn_reached_slice_markers:
                        continue
                    sm_assumps = [*sm_pc, *loop_body_invs, *_filt_ex(sm_extra)]
                    if self._is_sat(sm_assumps):
                        self._fn_reached_slice_markers.add(sm_line)
                for br_term, br_cond, br_pc, br_extra, br_lbl in bpath.branches:
                    br_assumps = [*br_pc, *loop_body_invs, *_filt_ex(br_extra)]
                    bq_key = (id(br_term), _pc_sig(br_assumps))
                    if bq_key in seen_obs_branches:
                        continue
                    seen_obs_branches.add(bq_key)
                    if self._is_sat(br_assumps):
                        self._observe_branch(br_term, br_cond, br_assumps, loops, br_lbl)
                for div_inst, div_env, div_pc, div_extra in bpath.div_ops:
                    div_assumps = [*div_pc, *loop_body_invs, *_filt_ex(div_extra)]
                    dq_key = (id(div_inst), _pc_sig(div_assumps))
                    if dq_key in seen_obs_div:
                        continue
                    seen_obs_div.add(dq_key)
                    if self._is_sat(div_assumps):
                        self._observe_div_rem(div_inst, div_env, div_assumps)

            for inner_hdr, inner_pred, inner_env, inner_pc, inner_extra in bpath.inner_loops:
                inner_entry_pc = [*inner_pc, *loop_body_invs, *_filt_ex(inner_extra)]
                iq_key = (inner_hdr, inner_pred, _pc_sig(inner_entry_pc))
                if iq_key in seen_inner_queries:
                    continue
                seen_inner_queries.add(iq_key)
                if not self._is_sat(inner_entry_pc):
                    continue
                self._verify_loop(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    loops=loops,
                    relevant=relevant,
                    fn_ipdom=fn_ipdom,
                    loop=loops[inner_hdr],
                    entry_pred=inner_pred,
                    entry_env=inner_env,
                    entry_pc=inner_entry_pc,
                    active_loops=active_loops | {loop.header},
                    path_counter=path_counter,
                    continue_after_exit=False,
                )

            filt_end_extra = _filt_ex(bpath.end_extra)
            filtered_end_extra_by_path.append((bpath, filt_end_extra))

        # 5b) Soundly promote explicit `invariant(...)` formulas in `verified_body_inv_ids`
        # to the loop exit ONLY when a Houdini fixed point proves they hold unconditionally
        # at the loop header (both 0-iteration entry without `base_guard` and every reachable
        # final backedge without `next_guard`), NEVER assuming body-only `verified_body_inv_ids`
        # at the unguarded post-transition target state.
        verified_exit_invs: list[z3.BoolRef] = []
        if (
            continue_after_exit
            and exit_target in relevant
            and verified_body_inv_ids
            and not self._fn_facts_truncated
        ):
            havoc_inv_clauses: dict[int, list[z3.BoolRef]] = {}
            base_pc_prefix_len = len(entry_pc) + len(havoc_hdr_facts) + 1
            for bpath in body_paths_havoc:
                for inv_inst, inv_cond, inv_pc, _inv_ex in bpath.invariants:
                    inv_id = id(inv_inst)
                    if inv_id not in verified_body_inv_ids:
                        continue
                    extra = inv_pc[base_pc_prefix_len:]
                    clause = (
                        cast(z3.BoolRef, z3.Implies(z3.And(*extra), inv_cond))
                        if extra
                        else inv_cond
                    )
                    havoc_inv_clauses.setdefault(inv_id, []).append(clause)

            if havoc_inv_clauses:
                uncond_trunc = [False]
                uncond_base_paths = self._trace_loop_body(
                    bmap=bmap,
                    dom=dom,
                    loops=loops,
                    loop=loop,
                    useful=loop_useful,
                    ipdom=loop_ipdom,
                    start_label=body_entry,
                    prev_label=guard_lbl,
                    env=body_base_env,
                    pc=[*entry_pc, *base_hdr_facts],
                    truncated=uncond_trunc,
                    assume_body_contracts=False,
                )

                backedge_uncond_next_paths: list[list[_LoopBodyPath]] = []
                if not uncond_trunc[0]:
                    for bpath in body_paths_havoc:
                        if bpath.backedge_from is None:
                            continue
                        assumptions_u = [*bpath.path_pc, *loop_body_invs]
                        if not self._is_sat(assumptions_u):
                            continue
                        u_gates = _compute_allowed_gates_on_path(
                            bpath, loop_body_invs, verified_body_inv_ids
                        )
                        filt_end_extra_u = [
                            f for gid, f in bpath.end_extra if gid is None or gid in u_gates
                        ]
                        step_pc_u = [*assumptions_u, *filt_end_extra_u]
                        next_env_u = entry_env.copy()
                        next_phis_u = _bind_header_phis_from_backedge(
                            bpath.backedge_from, bpath.end_env, next_env_u
                        )
                        next_hdr_facts_u: list[z3.BoolRef] = []
                        _ = _eval_header_region_into(
                            next_phis_u, next_env_u, hdr_pc_out=next_hdr_facts_u
                        )
                        _apply_equated_guard_phis(equated_guard_phis, next_phis_u, next_env_u)
                        next_pc_u = [*step_pc_u, *next_hdr_facts_u]
                        if not self._is_sat(next_pc_u):
                            continue
                        uncond_next_paths = self._trace_loop_body(
                            bmap=bmap,
                            dom=dom,
                            loops=loops,
                            loop=loop,
                            useful=loop_useful,
                            ipdom=loop_ipdom,
                            start_label=body_entry,
                            prev_label=guard_lbl,
                            env=next_env_u,
                            pc=next_pc_u,
                            truncated=uncond_trunc,
                            assume_body_contracts=False,
                        )
                        if uncond_trunc[0]:
                            break
                        backedge_uncond_next_paths.append(uncond_next_paths)

                def _failed_uncond_on(
                    paths: list[_LoopBodyPath],
                    active_uncond_ids: set[int],
                ) -> set[int]:
                    failed_ids: set[int] = set()
                    seen_ids: set[int] = set()
                    has_sat_path = False
                    for p in paths:
                        end_sat = self._is_sat(p.path_pc)
                        if end_sat:
                            has_sat_path = True
                        cur_ok_on_p: set[int] = set()
                        visited_on_p: set[int] = set()
                        for ii, ic, ipc, iex in p.invariants:
                            iid = id(ii)
                            if iid not in active_uncond_ids:
                                continue
                            avail_ok = cur_ok_on_p - failed_ids
                            filt_iex = [f for gid, f in iex if gid is None or gid in avail_ok]
                            site_pc = [*ipc, *filt_iex]
                            if not self._is_sat(site_pc):
                                continue
                            has_sat_path = True
                            seen_ids.add(iid)
                            visited_on_p.add(iid)
                            if self._check_entails(site_pc, ic):
                                if iid not in failed_ids:
                                    cur_ok_on_p.add(iid)
                            else:
                                failed_ids.add(iid)
                                cur_ok_on_p.discard(iid)
                        if end_sat:
                            failed_ids |= active_uncond_ids - visited_on_p
                    if has_sat_path:
                        failed_ids |= active_uncond_ids - seen_ids
                    return failed_ids

                cand_exit_inv_ids: set[int] = (
                    set() if uncond_trunc[0] else set(havoc_inv_clauses.keys())
                )
                while cand_exit_inv_ids:
                    failed_exit = _failed_uncond_on(uncond_base_paths, cand_exit_inv_ids)
                    for unp in backedge_uncond_next_paths:
                        failed_exit |= _failed_uncond_on(unp, cand_exit_inv_ids)
                    if not failed_exit:
                        break
                    cand_exit_inv_ids -= failed_exit

                for target_inv_id, clauses in havoc_inv_clauses.items():
                    if target_inv_id in cand_exit_inv_ids:
                        verified_exit_invs.extend(clauses)

        # 6) Continue verification after loop exit:
        # - Normal header-guard exit `(guard_lbl, exit_target)` under `Not(havoc_guard)`
        #   (strictly excluding body-only `verified_body_facts`!).
        # - Every non-header loop exit `(b_src, b_tgt)` (`break` or early `return` out of
        #   `loop.body`) under its exact body path PC (`WITHOUT Not(havoc_guard)`!).
        next_active_loops = active_loops | {loop.header}
        if continue_after_exit:
            exit_pc = [
                *entry_pc,
                *havoc_hdr_facts,
                *verified_auto_invs,
                *verified_hdr_step_facts,
                *verified_exit_invs,
                z3.Not(havoc_guard),
            ]
            if exit_target in relevant and self._is_sat(exit_pc):
                self._exec_block(
                    fn=fn,
                    bmap=bmap,
                    dom=dom,
                    loops=loops,
                    relevant=relevant,
                    fn_ipdom=fn_ipdom,
                    block_label=exit_target,
                    prev_label=guard_lbl,
                    env=havoc_env,
                    pc=exit_pc,
                    active_loops=next_active_loops,
                    path_counter=path_counter,
                )
            for bpath, filt_end_extra in filtered_end_extra_by_path:
                if bpath.exit_edge is None:
                    continue
                b_src, b_tgt = bpath.exit_edge
                if b_tgt not in relevant:
                    continue
                break_pc = [*bpath.path_pc, *loop_body_invs, *filt_end_extra]
                if self._is_sat(break_pc):
                    self._exec_block(
                        fn=fn,
                        bmap=bmap,
                        dom=dom,
                        loops=loops,
                        relevant=relevant,
                        fn_ipdom=fn_ipdom,
                        block_label=b_tgt,
                        prev_label=b_src,
                        env=bpath.end_env,
                        pc=break_pc,
                        active_loops=next_active_loops,
                        path_counter=path_counter,
                    )
        else:
            # Nested inner loop: execute any exit edge leaving ALL enclosing outer loops
            # (e.g. an early function `return` block inside a nested loop!).
            for bpath, filt_end_extra in filtered_end_extra_by_path:
                if bpath.exit_edge is None:
                    continue
                b_src, b_tgt = bpath.exit_edge
                if b_tgt in enclosing_bodies or b_tgt not in relevant:
                    continue
                break_pc = [*bpath.path_pc, *loop_body_invs, *filt_end_extra]
                if self._is_sat(break_pc):
                    self._exec_block(
                        fn=fn,
                        bmap=bmap,
                        dom=dom,
                        loops=loops,
                        relevant=relevant,
                        fn_ipdom=fn_ipdom,
                        block_label=b_tgt,
                        prev_label=b_src,
                        env=bpath.end_env,
                        pc=break_pc,
                        active_loops=next_active_loops,
                        path_counter=path_counter,
                    )

    def _loop_useful_blocks(
        self,
        bmap: dict[str, BasicBlock],
        loops: dict[str, _NaturalLoop],
        loop: _NaturalLoop,
        relevant: set[str],
    ) -> set[str]:
        """Return loop blocks reaching backedge, child loop, obligation, exit, or lowered fact."""
        _ = loops
        want_mem = self._fn_has_align_contracts or bool(self._fn_slice_meta)
        preds_in: dict[str, list[str]] = {lbl: [] for lbl in loop.body}
        seeds: set[str] = {loop.header, *loop.backedge_preds, *loop.child_headers}
        for lbl in loop.body:
            blk = bmap.get(lbl)
            if blk is None:
                continue
            for inst in blk.instructions:
                if isinstance(inst, (ContractInst, PtrContractInst)):
                    seeds.add(lbl)
                elif isinstance(inst, CallInst):
                    csum = self._get_any_summary(inst.callee)
                    if self._summary_has_call_obligations(csum):
                        seeds.add(lbl)
                elif (
                    self._fn_has_div_rem
                    and isinstance(inst, BinOpInst)
                    and inst.op in ("sdiv", "srem")
                    and inst.ir_line > 0
                ) or (
                    isinstance(inst, UnknownInst)
                    and (
                        (
                            want_mem
                            and inst.ir_line > 0
                            and _parse_load_store_raw(inst.raw) is not None
                        )
                        or (self._fn_has_race_free and _parse_smem_rw_raw(inst.raw) is not None)
                    )
                ):
                    seeds.add(lbl)
            if self._fn_has_any_contracts and isinstance(blk.terminator, CondBrTerm):
                seeds.add(lbl)
            for succ in _cfg_succs(blk):
                if succ in preds_in:
                    preds_in[succ].append(lbl)
                elif succ in relevant:
                    # Never prune loop blocks branching to early-return or post-loop exits!
                    seeds.add(lbl)

        useful = set(seeds)
        worklist = list(seeds)
        while worklist:
            cur = worklist.pop()
            for p in preds_in.get(cur, []):
                if p not in useful:
                    useful.add(p)
                    worklist.append(p)
        return useful

    def _can_collapse_diamond(
        self,
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        loop: _NaturalLoop,
        branch_blk: str,
        join_blk: str,
    ) -> bool:
        """Return True iff every block strictly between `branch_blk` and `join_blk`
        inside `loop.body` is SESE, free of contracts, user calls, child loops, and exits,
        and `join_blk` has no phis depending on the skipped region.
        """
        blk = bmap[branch_blk]
        visited: set[str] = set()
        has_runtime_call = False
        has_fact_target = False
        stack = [s for s in _cfg_succs(blk) if s != join_blk]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            if (
                cur == loop.header
                or cur not in loop.body
                or cur in loop.child_headers
                or branch_blk not in dom.get(cur, set())
            ):
                return False
            visited.add(cur)
            cblk = bmap.get(cur)
            if cblk is None:
                return False
            must_abort, blk_rt_call, blk_fact = self._region_has_fact_or_runtime_call(cblk)
            if must_abort:
                return False
            has_runtime_call = has_runtime_call or blk_rt_call
            has_fact_target = has_fact_target or blk_fact
            succs = _cfg_succs(cblk)
            if not succs:
                return False
            for s in succs:
                if s != join_blk:
                    stack.append(s)
        if self._fn_collect_body and not has_runtime_call and has_fact_target:
            return False
        jblk = bmap.get(join_blk)
        if jblk is None:
            return False
        return all(not isinstance(inst, PhiInst) for inst in jblk.instructions)

    def _trace_loop_body(
        self,
        *,
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        loops: dict[str, _NaturalLoop],
        loop: _NaturalLoop,
        useful: set[str],
        ipdom: dict[str, str],
        start_label: str,
        prev_label: str,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        truncated: list[bool] | None = None,
        assume_body_contracts: bool = True,
    ) -> list[_LoopBodyPath]:
        results: list[_LoopBodyPath] = []
        trunc_box = truncated if truncated is not None else [False]
        self._trace_loop_body_rec(
            bmap=bmap,
            dom=dom,
            loops=loops,
            loop=loop,
            useful=useful,
            ipdom=ipdom,
            block_label=start_label,
            prev_label=prev_label,
            env=env,
            pc=pc,
            extra_facts=[],
            invariants=[],
            proves=[],
            ensures=[],
            axioms=[],
            calls=[],
            inner_loops=[],
            mem_ops=[],
            div_ops=[],
            slice_markers=[],
            branches=[],
            out=results,
            truncated=trunc_box,
            depth=0,
            assume_body_contracts=assume_body_contracts,
        )
        return results

    def _trace_loop_body_rec(
        self,
        *,
        bmap: dict[str, BasicBlock],
        dom: dict[str, set[str]],
        loops: dict[str, _NaturalLoop],
        loop: _NaturalLoop,
        useful: set[str],
        ipdom: dict[str, str],
        block_label: str,
        prev_label: str,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        extra_facts: list[tuple[int | None, z3.BoolRef]],
        invariants: list[
            tuple[
                ContractInst,
                z3.BoolRef,
                list[z3.BoolRef],
                list[tuple[int | None, z3.BoolRef]],
            ]
        ],
        proves: list[
            tuple[
                ContractInst | PtrContractInst,
                z3.ExprRef,
                list[z3.BoolRef],
                list[tuple[int | None, z3.BoolRef]],
                int,
            ]
        ],
        ensures: list[
            tuple[
                ContractInst | PtrContractInst,
                z3.BoolRef,
                list[z3.BoolRef],
                list[tuple[int | None, z3.BoolRef]],
                int,
            ]
        ],
        axioms: list[ContractInst],
        calls: list[
            tuple[
                CallInst,
                _FunctionSummary,
                list[tuple[z3.ExprRef, z3.ExprRef]],
                _SymbolicEnv,
                list[z3.BoolRef],
                list[tuple[int | None, z3.BoolRef]],
                int,
            ]
        ],
        inner_loops: list[
            tuple[str, str, _SymbolicEnv, list[z3.BoolRef], list[tuple[int | None, z3.BoolRef]]]
        ],
        mem_ops: list[
            tuple[UnknownInst, _SymbolicEnv, list[z3.BoolRef], list[tuple[int | None, z3.BoolRef]]]
        ],
        div_ops: list[
            tuple[BinOpInst, _SymbolicEnv, list[z3.BoolRef], list[tuple[int | None, z3.BoolRef]]]
        ],
        slice_markers: list[
            tuple[int | None, int, list[z3.BoolRef], list[tuple[int | None, z3.BoolRef]]]
        ],
        branches: list[
            tuple[
                CondBrTerm,
                z3.BoolRef,
                list[z3.BoolRef],
                list[tuple[int | None, z3.BoolRef]],
                str,
            ]
        ],
        out: list[_LoopBodyPath],
        truncated: list[bool],
        depth: int,
        assume_body_contracts: bool = True,
    ) -> None:
        if depth > 32 or len(out) > 64:
            self._fn_facts_truncated = True
            truncated[0] = True
            return
        if block_label not in bmap or block_label not in useful:
            return

        if block_label in loop.child_headers and block_label in loops:
            inner = loops[block_label]
            next_inner_loops = [
                *inner_loops,
                (inner.header, prev_label, env.copy(), list(pc), list(extra_facts)),
            ]
            after_env = env.copy()
            inner_havoc_insts: list[Instruction] = []
            for ib_lbl in inner.body:
                iblk = bmap.get(ib_lbl)
                if iblk is None:
                    continue
                for binst in iblk.instructions:
                    inner_havoc_insts.append(binst)
                    d_info = _inst_dest_type(binst)
                    if d_info is not None:
                        dest, dty = d_info
                        _clear_undef_dest(dest, after_env)
                        if _is_tracked_agg_type(dty):
                            _purge_struct_dest(dest, after_env)
                            after_env.constructed_aggs.add(dest)
                            after_env.values[dest] = self.fresh.for_type(
                                dty, tag=f"inner_{dest.lstrip('%')}"
                            )
                        elif _inst_directly_carries_undef(binst):
                            after_env.values.pop(dest, None)
                            after_env.undef_vars.add(dest)
                        else:
                            after_env.values[dest] = self.fresh.for_type(
                                dty, tag=f"inner_{dest.lstrip('%')}"
                            )
                        after_env.ptr_bases.pop(dest, None)
                        after_env.ptr_offsets.pop(dest, None)
                        after_env.ptr_root_addrs.pop(dest, None)
            _propagate_havoc_undef_in_loop_body(
                inner_havoc_insts,
                after_env,
                self._get_any_summary,
                entails_shift_in_range=lambda rop, sbits: self._entails_shift_rhs_in_range(
                    rop, sbits, after_env, pc
                ),
            )

            inner_exits: list[tuple[str, str]] = []
            seen_iexits: set[tuple[str, str]] = set()
            for ib_lbl in inner.body:
                iblk = bmap.get(ib_lbl)
                if iblk is None:
                    continue
                for s in _cfg_succs(iblk):
                    if s not in inner.body and (ib_lbl, s) not in seen_iexits:
                        seen_iexits.add((ib_lbl, s))
                        inner_exits.append((ib_lbl, s))

            progressed = False
            for exit_src, inner_exit in inner_exits:
                if inner_exit == loop.header:
                    progressed = True
                    out.append(
                        _LoopBodyPath(
                            backedge_from=exit_src,
                            end_env=after_env,
                            path_pc=pc,
                            end_extra=extra_facts,
                            invariants=invariants,
                            proves=proves,
                            ensures=ensures,
                            axioms=axioms,
                            calls=calls,
                            inner_loops=next_inner_loops,
                            mem_ops=mem_ops,
                            div_ops=div_ops,
                            slice_markers=slice_markers,
                            branches=branches,
                        )
                    )
                elif inner_exit in loop.body:
                    progressed = True
                    self._trace_loop_body_rec(
                        bmap=bmap,
                        dom=dom,
                        loops=loops,
                        loop=loop,
                        useful=useful,
                        ipdom=ipdom,
                        block_label=inner_exit,
                        prev_label=exit_src,
                        env=after_env,
                        pc=pc,
                        extra_facts=extra_facts,
                        invariants=invariants,
                        proves=proves,
                        ensures=ensures,
                        axioms=axioms,
                        calls=calls,
                        inner_loops=next_inner_loops,
                        mem_ops=mem_ops,
                        div_ops=div_ops,
                        slice_markers=slice_markers,
                        branches=branches,
                        out=out,
                        truncated=truncated,
                        depth=depth + 1,
                        assume_body_contracts=assume_body_contracts,
                    )
                else:
                    progressed = True
                    out.append(
                        _LoopBodyPath(
                            backedge_from=None,
                            exit_edge=(exit_src, inner_exit),
                            end_env=after_env,
                            path_pc=pc,
                            end_extra=extra_facts,
                            invariants=invariants,
                            proves=proves,
                            ensures=ensures,
                            axioms=axioms,
                            calls=calls,
                            inner_loops=next_inner_loops,
                            mem_ops=mem_ops,
                            div_ops=div_ops,
                            slice_markers=slice_markers,
                            branches=branches,
                        )
                    )
            if not progressed:
                out.append(
                    _LoopBodyPath(
                        backedge_from=None,
                        end_env=after_env,
                        path_pc=pc,
                        end_extra=extra_facts,
                        invariants=invariants,
                        proves=proves,
                        ensures=ensures,
                        axioms=axioms,
                        calls=calls,
                        inner_loops=next_inner_loops,
                        mem_ops=mem_ops,
                        div_ops=div_ops,
                        slice_markers=slice_markers,
                        branches=branches,
                    )
                )
            return

        blk = bmap[block_label]
        cur_env = env.copy()
        cur_pc = list(pc)
        cur_extra = list(extra_facts)
        cur_invs = list(invariants)
        cur_proves = list(proves)
        cur_ens = list(ensures)
        cur_axioms = list(axioms)
        cur_calls = list(calls)
        cur_inner = list(inner_loops)
        cur_mem_ops = list(mem_ops)
        cur_div_ops = list(div_ops)
        cur_slice_markers = list(slice_markers)
        cur_branches = list(branches)
        want_mem = self._fn_has_align_contracts or bool(self._fn_slice_meta)

        for inst in blk.instructions:
            if _is_unparsed_terminator_inst(inst):
                self._fn_facts_truncated = True
                truncated[0] = True
                return
            if isinstance(inst, PhiInst):
                self._bind_phi(inst, prev_label, env, cur_env)
            elif isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, cur_env, self.fresh))
                if inst.kind == "invariant":
                    inv_extra = list(cur_extra)
                    cur_invs.append((inst, cond_b, list(cur_pc), inv_extra))
                    cur_extra.append((id(inst), cond_b))
                elif inst.kind == "prove":
                    seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                    cur_proves.append((inst, cond_b, list(cur_pc), list(cur_extra), seq_idx))
                    cur_extra.append((id(inst), cond_b))
                elif inst.kind == "ensures":
                    seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                    cur_ens.append((inst, cond_b, list(cur_pc), list(cur_extra), seq_idx))
                    cur_extra.append((id(inst), cond_b))
                elif inst.kind == "axiom" and assume_body_contracts:
                    cur_axioms.append(inst)
                    cur_pc.append(cond_b)
                elif inst.kind == "requires" and assume_body_contracts:
                    cur_pc.append(cond_b)
                elif inst.kind == "unreachable":
                    seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                    cur_proves.append(
                        (inst, z3.BoolVal(False), list(cur_pc), list(cur_extra), seq_idx)
                    )
            elif isinstance(inst, PtrContractInst):
                if inst.kind == "prove_bank_conflict_free":
                    addr_bv = _get_ptr_addr(inst.ptr_a, cur_env, self.fresh)
                    seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                    cur_proves.append((inst, addr_bv, list(cur_pc), list(cur_extra), seq_idx))
                    continue
                if inst.kind == "prove_mma_fragment_layout":
                    seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                    cur_proves.append(
                        (inst, z3.BoolVal(True), list(cur_pc), list(cur_extra), seq_idx)
                    )
                    continue
                if inst.kind == "prove_race_free":
                    continue
                role = _ptr_contract_role(inst.kind)
                cond_b = _ptr_contract_formula(inst, cur_env, self.fresh)
                sm_gate: int | None = None
                if role == "prove":
                    seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                    cur_proves.append((inst, cond_b, list(cur_pc), list(cur_extra), seq_idx))
                    cur_extra.append((id(inst), cond_b))
                    sm_gate = id(inst)
                elif role == "ensures":
                    seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                    cur_ens.append((inst, cond_b, list(cur_pc), list(cur_extra), seq_idx))
                    cur_extra.append((id(inst), cond_b))
                elif role == "axiom" and assume_body_contracts:
                    cur_axioms.append(
                        ContractInst(
                            kind="axiom",
                            cond=inst.ptr_a,
                            reason=inst.reason,
                            loc=inst.loc,
                        )
                    )
                    cur_pc.append(cond_b)
                elif role == "requires" and assume_body_contracts:
                    cur_pc.append(cond_b)
                if (
                    inst.kind in ("requires_disjoint_slices", "prove_disjoint_slices")
                    and inst.ir_line > 0
                ):
                    cur_env.active_slices[inst.ir_line] = _make_active_slice_scope(
                        inst, cur_env, self.fresh
                    )
                    if self._fn_collect_body:
                        cur_slice_markers.append(
                            (sm_gate, inst.ir_line, list(cur_pc), list(cur_extra))
                        )
            elif isinstance(inst, CallInst):
                actual_vals = [_eval_operand(arg, cur_env, self.fresh) for arg in inst.args]
                csum = self._summaries.get(inst.callee)
                if csum is None:
                    nsum = self._get_nonuser_summary(inst.callee)
                    if nsum is not None and (
                        nsum.requires_formulas
                        or self._call_violates_transitive_noundef(inst, nsum, cur_env, cur_pc)
                    ):
                        call_env_nu = cur_env.copy()
                        subs_nu = self._build_callee_subs(
                            nsum, inst.args, actual_vals, call_env_nu, pc=cur_pc
                        )
                        seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                        cur_calls.append(
                            (
                                inst,
                                nsum,
                                subs_nu,
                                call_env_nu,
                                list(cur_pc),
                                list(cur_extra),
                                seq_idx,
                            )
                        )
                    self._bind_unsummarized_call_dest(inst, cur_env, tag="lcall", pc=cur_pc)
                else:
                    call_env_snap = cur_env.copy()
                    subs = self._build_callee_subs(
                        csum, inst.args, actual_vals, call_env_snap, pc=cur_pc
                    )
                    cur_env.struct_fields.update(call_env_snap.struct_fields)
                    cur_env.struct_ptr_bases.update(call_env_snap.struct_ptr_bases)
                    cur_env.struct_ptr_offsets.update(call_env_snap.struct_ptr_offsets)
                    cur_env.named_inputs.update(call_env_snap.named_inputs)
                    seq_idx = len(cur_proves) + len(cur_ens) + len(cur_calls)
                    cur_calls.append(
                        (inst, csum, subs, call_env_snap, list(cur_pc), list(cur_extra), seq_idx)
                    )
                    no_req_or_taint = (
                        not csum.requires_formulas
                        and not self._call_violates_transitive_noundef(
                            inst, csum, call_env_snap, cur_pc
                        )
                    )
                    _, post = self._bind_summarized_call_dest(
                        inst,
                        csum,
                        subs,
                        cur_env,
                        tag="lret",
                        reqs_proven=no_req_or_taint,
                        pc=cur_pc,
                    )
                    if csum.ensures_verified and assume_body_contracts and post is not None:
                        cur_extra.append((id(inst), post))
            else:
                if isinstance(inst, UnknownInst) and (
                    (
                        self._fn_collect_body
                        and want_mem
                        and inst.ir_line > 0
                        and _parse_load_store_raw(inst.raw) is not None
                    )
                    or (self._fn_has_race_free and _parse_smem_rw_raw(inst.raw) is not None)
                ):
                    cur_mem_ops.append((inst, cur_env.copy(), list(cur_pc), list(cur_extra)))
                elif (
                    self._fn_collect_body
                    and self._fn_has_div_rem
                    and isinstance(inst, BinOpInst)
                    and inst.op in ("sdiv", "srem")
                    and inst.ir_line > 0
                ):
                    cur_div_ops.append((inst, cur_env.copy(), list(cur_pc), list(cur_extra)))
                _eval_pure_inst(inst, cur_env, self.fresh)

        term = blk.terminator
        if isinstance(term, BrTerm):
            if term.target == loop.header:
                out.append(
                    _LoopBodyPath(
                        backedge_from=block_label,
                        end_env=cur_env,
                        path_pc=cur_pc,
                        end_extra=cur_extra,
                        invariants=cur_invs,
                        proves=cur_proves,
                        ensures=cur_ens,
                        axioms=cur_axioms,
                        calls=cur_calls,
                        inner_loops=cur_inner,
                        mem_ops=cur_mem_ops,
                        div_ops=cur_div_ops,
                        slice_markers=cur_slice_markers,
                        branches=cur_branches,
                    )
                )
            elif term.target in loop.body:
                if term.target in useful:
                    self._trace_loop_body_rec(
                        bmap=bmap,
                        dom=dom,
                        loops=loops,
                        loop=loop,
                        useful=useful,
                        ipdom=ipdom,
                        block_label=term.target,
                        prev_label=block_label,
                        env=cur_env,
                        pc=cur_pc,
                        extra_facts=cur_extra,
                        invariants=cur_invs,
                        proves=cur_proves,
                        ensures=cur_ens,
                        axioms=cur_axioms,
                        calls=cur_calls,
                        inner_loops=cur_inner,
                        mem_ops=cur_mem_ops,
                        div_ops=cur_div_ops,
                        slice_markers=cur_slice_markers,
                        branches=cur_branches,
                        out=out,
                        truncated=truncated,
                        depth=depth + 1,
                        assume_body_contracts=assume_body_contracts,
                    )
                else:
                    out.append(
                        _LoopBodyPath(
                            backedge_from=None,
                            end_env=cur_env,
                            path_pc=cur_pc,
                            end_extra=cur_extra,
                            invariants=cur_invs,
                            proves=cur_proves,
                            ensures=cur_ens,
                            axioms=cur_axioms,
                            calls=cur_calls,
                            inner_loops=cur_inner,
                            mem_ops=cur_mem_ops,
                            div_ops=cur_div_ops,
                            slice_markers=cur_slice_markers,
                            branches=cur_branches,
                        )
                    )
            else:
                out.append(
                    _LoopBodyPath(
                        backedge_from=None,
                        exit_edge=(block_label, term.target),
                        end_env=cur_env,
                        path_pc=cur_pc,
                        end_extra=cur_extra,
                        invariants=cur_invs,
                        proves=cur_proves,
                        ensures=cur_ens,
                        axioms=cur_axioms,
                        calls=cur_calls,
                        inner_loops=cur_inner,
                        mem_ops=cur_mem_ops,
                        div_ops=cur_div_ops,
                        slice_markers=cur_slice_markers,
                        branches=cur_branches,
                    )
                )
        elif isinstance(term, CondBrTerm):
            c = _as_bool(_eval_operand(term.cond, cur_env, self.fresh))
            if self._fn_collect_body and self._fn_has_any_contracts and term.ir_line > 0:
                cur_branches.append((term, c, list(cur_pc), list(cur_extra), block_label))

            join = ipdom.get(block_label)
            if join is not None and self._can_collapse_diamond(bmap, dom, loop, block_label, join):
                _invalidate_local_slot_stores_in_diamond(bmap, block_label, join, cur_env)
                self._trace_loop_body_rec(
                    bmap=bmap,
                    dom=dom,
                    loops=loops,
                    loop=loop,
                    useful=useful,
                    ipdom=ipdom,
                    block_label=join,
                    prev_label=block_label,
                    env=cur_env,
                    pc=cur_pc,
                    extra_facts=cur_extra,
                    invariants=cur_invs,
                    proves=cur_proves,
                    ensures=cur_ens,
                    axioms=cur_axioms,
                    calls=cur_calls,
                    inner_loops=cur_inner,
                    mem_ops=cur_mem_ops,
                    div_ops=cur_div_ops,
                    slice_markers=cur_slice_markers,
                    branches=cur_branches,
                    out=out,
                    truncated=truncated,
                    depth=depth + 1,
                    assume_body_contracts=assume_body_contracts,
                )
                return

            for tgt, branch_c in ((term.true_target, c), (term.false_target, z3.Not(c))):
                next_pc = [*cur_pc, branch_c]
                if tgt == loop.header:
                    out.append(
                        _LoopBodyPath(
                            backedge_from=block_label,
                            end_env=cur_env,
                            path_pc=next_pc,
                            end_extra=cur_extra,
                            invariants=cur_invs,
                            proves=cur_proves,
                            ensures=cur_ens,
                            axioms=cur_axioms,
                            calls=cur_calls,
                            inner_loops=cur_inner,
                            mem_ops=cur_mem_ops,
                            div_ops=cur_div_ops,
                            slice_markers=cur_slice_markers,
                            branches=cur_branches,
                        )
                    )
                elif tgt in loop.body:
                    if tgt in useful:
                        self._trace_loop_body_rec(
                            bmap=bmap,
                            dom=dom,
                            loops=loops,
                            loop=loop,
                            useful=useful,
                            ipdom=ipdom,
                            block_label=tgt,
                            prev_label=block_label,
                            env=cur_env,
                            pc=next_pc,
                            extra_facts=cur_extra,
                            invariants=cur_invs,
                            proves=cur_proves,
                            ensures=cur_ens,
                            axioms=cur_axioms,
                            calls=cur_calls,
                            inner_loops=cur_inner,
                            mem_ops=cur_mem_ops,
                            div_ops=cur_div_ops,
                            slice_markers=cur_slice_markers,
                            branches=cur_branches,
                            out=out,
                            truncated=truncated,
                            depth=depth + 1,
                            assume_body_contracts=assume_body_contracts,
                        )
                    else:
                        out.append(
                            _LoopBodyPath(
                                backedge_from=None,
                                end_env=cur_env,
                                path_pc=next_pc,
                                end_extra=cur_extra,
                                invariants=cur_invs,
                                proves=cur_proves,
                                ensures=cur_ens,
                                axioms=cur_axioms,
                                calls=cur_calls,
                                inner_loops=cur_inner,
                                mem_ops=cur_mem_ops,
                                div_ops=cur_div_ops,
                                slice_markers=cur_slice_markers,
                                branches=cur_branches,
                            )
                        )
                else:
                    out.append(
                        _LoopBodyPath(
                            backedge_from=None,
                            exit_edge=(block_label, tgt),
                            end_env=cur_env,
                            path_pc=next_pc,
                            end_extra=cur_extra,
                            invariants=cur_invs,
                            proves=cur_proves,
                            ensures=cur_ens,
                            axioms=cur_axioms,
                            calls=cur_calls,
                            inner_loops=cur_inner,
                            mem_ops=cur_mem_ops,
                            div_ops=cur_div_ops,
                            slice_markers=cur_slice_markers,
                            branches=cur_branches,
                        )
                    )
        else:
            out.append(
                _LoopBodyPath(
                    backedge_from=None,
                    end_env=cur_env,
                    path_pc=cur_pc,
                    end_extra=cur_extra,
                    invariants=cur_invs,
                    proves=cur_proves,
                    ensures=cur_ens,
                    axioms=cur_axioms,
                    calls=cur_calls,
                    inner_loops=cur_inner,
                    mem_ops=cur_mem_ops,
                    div_ops=cur_div_ops,
                    slice_markers=cur_slice_markers,
                    branches=cur_branches,
                )
            )


@dataclass
class _LoopBodyPath:
    backedge_from: str | None
    end_env: _SymbolicEnv
    path_pc: list[z3.BoolRef]
    end_extra: list[tuple[int | None, z3.BoolRef]]
    invariants: list[
        tuple[
            ContractInst,
            z3.BoolRef,
            list[z3.BoolRef],
            list[tuple[int | None, z3.BoolRef]],
        ]
    ]
    proves: list[
        tuple[
            ContractInst | PtrContractInst,
            z3.ExprRef,
            list[z3.BoolRef],
            list[tuple[int | None, z3.BoolRef]],
            int,
        ]
    ]
    ensures: list[
        tuple[
            ContractInst | PtrContractInst,
            z3.BoolRef,
            list[z3.BoolRef],
            list[tuple[int | None, z3.BoolRef]],
            int,
        ]
    ]
    axioms: list[ContractInst]
    calls: list[
        tuple[
            CallInst,
            _FunctionSummary,
            list[tuple[z3.ExprRef, z3.ExprRef]],
            _SymbolicEnv,
            list[z3.BoolRef],
            list[tuple[int | None, z3.BoolRef]],
            int,
        ]
    ]
    exit_edge: tuple[str, str] | None = None
    inner_loops: list[
        tuple[str, str, _SymbolicEnv, list[z3.BoolRef], list[tuple[int | None, z3.BoolRef]]]
    ] = field(default_factory=list)
    mem_ops: list[
        tuple[UnknownInst, _SymbolicEnv, list[z3.BoolRef], list[tuple[int | None, z3.BoolRef]]]
    ] = field(default_factory=list)
    div_ops: list[
        tuple[BinOpInst, _SymbolicEnv, list[z3.BoolRef], list[tuple[int | None, z3.BoolRef]]]
    ] = field(default_factory=list)
    slice_markers: list[
        tuple[int | None, int, list[z3.BoolRef], list[tuple[int | None, z3.BoolRef]]]
    ] = field(default_factory=list)
    branches: list[
        tuple[
            CondBrTerm,
            z3.BoolRef,
            list[z3.BoolRef],
            list[tuple[int | None, z3.BoolRef]],
            str,
        ]
    ] = field(default_factory=list)


def verify_module(
    module: VIRModule,
    *,
    timeout_ms: int = 5000,
    max_paths: int = 128,
    collect_facts: bool = False,
    cache: VerificationCache | None = None,
) -> VerificationReport:
    """Verify all user-defined functions in `module` and return a `VerificationReport`."""
    return ModuleVerifier(
        module,
        timeout_ms=timeout_ms,
        max_paths=max_paths,
        collect_facts=collect_facts,
        cache=cache,
    ).verify()
