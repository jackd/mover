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
from dataclasses import dataclass, field
from typing import Literal, cast

import z3

from mover.diagnostics import extract_mojo_param_names, read_source_snippet
from mover.divergence import (
    DivergenceWarning,
    analyze_divergent_assumes,
    find_divergent_contract_lines,
)
from mover.lints import analyze_pure_fn_assumes, is_pure_value_function
from mover.smt_hybrid import try_prove_bv_via_guarded_int
from mover.vir import (
    PTR_TYPE,
    BasicBlock,
    BinOpInst,
    BrTerm,
    CallInst,
    CastInst,
    CondBrTerm,
    ContractInst,
    ExtractValueInst,
    GepInst,
    ICmpInst,
    InsertValueInst,
    Instruction,
    IntrinsicInst,
    Operand,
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

ObligationStatus = Literal["PROVEN", "FAILED", "UNKNOWN"]
ObligationKind = Literal[
    "prove",
    "ensures",
    "call_requires",
    "invariant_entry",
    "invariant_step",
    "loop_unsupported",
]


@dataclass(frozen=True)
class ObligationResult:
    kind: ObligationKind
    function: str
    loc: SourceLoc | None
    status: ObligationStatus
    detail: str
    counterexample: dict[str, int] = field(default_factory=dict)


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
    # 1-indexed IR line of a `load`/`store` -> proven alignment upgrade (> current align)
    mem_align_upgrades: dict[int, int] = field(default_factory=dict)
    # 1-indexed IR line of a non-loop-header `CondBrTerm` -> proven constant bool
    branch_folds: dict[int, bool] = field(default_factory=dict)
    # 1-indexed IR lines of warp-divergent contract markers (suppress `@llvm.assume`)
    divergent_ir_lines: set[int] = field(default_factory=set)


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
                    ce = ", ".join(f"{k}={v}" for k, v in sorted(ob.counterexample.items()))
                    lines.append(f"           counterexample: {ce}")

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


def _signed_int_from_model(model: z3.ModelRef, sym: Z3Val) -> int | None:
    val = model.evaluate(sym, model_completion=True)
    if z3.is_bv_value(val):
        bv = cast(z3.BitVecNumRef, val)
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
# CFG & Dominator / Natural Loop analysis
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


def _compute_dominators(fn: VIRFunction) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    labels = [b.label for b in fn.blocks]
    preds: dict[str, list[str]] = {lbl: [] for lbl in labels}
    for b in fn.blocks:
        for s in _cfg_succs(b):
            if s in preds:
                preds[s].append(b.label)

    if not labels:
        return {}, preds

    entry = labels[0]
    all_set = set(labels)
    dom: dict[str, set[str]] = {lbl: set(all_set) for lbl in labels}
    dom[entry] = {entry}

    changed = True
    while changed:
        changed = False
        for lbl in labels[1:]:
            if not preds[lbl]:
                new_dom = {lbl}
            else:
                inter = set.intersection(*(dom[p] for p in preds[lbl]))
                new_dom = inter | {lbl}
            if new_dom != dom[lbl]:
                dom[lbl] = new_dom
                changed = True
    return dom, preds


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
        # Immediate post-dominator is the strict post-dominator with the largest pdom set
        # (equivalently, the one post-dominated by all other strict post-dominators).
        best = max(strict, key=lambda c: len(pdom[c]))
        ipdom[lbl] = best
    return ipdom


def _find_natural_loops(fn: VIRFunction) -> dict[str, _NaturalLoop]:
    dom, preds = _compute_dominators(fn)
    bmap = fn.block_map()
    backedges_by_header: dict[str, list[str]] = {}
    for b in fn.blocks:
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
                    if p not in body and p in bmap:
                        worklist.append(p)
        entry_preds = [p for p in preds.get(header, []) if p not in body]
        loops[header] = _NaturalLoop(
            header=header,
            body=body,
            backedge_preds=bedges,
            entry_preds=entry_preds,
        )

    # Compute direct parent-child nesting between natural loops.
    for h_in, l_in in loops.items():
        # Find the smallest enclosing loop whose body strictly contains l_in.body.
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
    symbolic_ptr_offsets: bool = False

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
            symbolic_ptr_offsets=self.symbolic_ptr_offsets,
        )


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


def _get_ptr_base(op: Operand, env: _SymbolicEnv, fresh: _FreshGen) -> z3.BitVecRef:
    key = op.var or str(op)
    if key not in env.ptr_bases:
        env.ptr_bases[key] = fresh.bv(64, tag=f"base_{key.lstrip('%')}")
        env.ptr_offsets.setdefault(key, z3.BitVecVal(0, 64))
    return env.ptr_bases[key]


def _get_ptr_offset(op: Operand, env: _SymbolicEnv, fresh: _FreshGen) -> z3.BitVecRef:
    key = op.var or str(op)
    _ = _get_ptr_base(op, env, fresh)
    if key not in env.ptr_offsets:
        env.ptr_offsets[key] = z3.BitVecVal(0, 64)
    return env.ptr_offsets[key]


def _ptr_contract_formula(inst: PtrContractInst, env: _SymbolicEnv, fresh: _FreshGen) -> z3.BoolRef:
    if inst.kind in ("requires_aligned", "prove_aligned", "axiom_aligned"):
        addr = _as_bv(_eval_operand(inst.ptr_a, env, fresh), 64)
        mask = z3.BitVecVal(max(1, inst.align) - 1, 64)
        return cast(z3.BoolRef, (addr & mask) == z3.BitVecVal(0, 64))
    if inst.kind in ("requires_nonnull", "prove_nonnull", "axiom_nonnull"):
        addr = _as_bv(_eval_operand(inst.ptr_a, env, fresh), 64)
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
        max_elems = z3.BitVecVal(1 << 50, 64)
        end_a = off_a + la * z3.BitVecVal(inst.elem_bytes_a, 64)
        end_b = off_b + lb * z3.BitVecVal(inst.elem_bytes_b, 64)
        valid_a = z3.And(la >= z0, la <= max_elems, off_a >= z0, end_a >= off_a)
        valid_b = z3.And(lb >= z0, lb <= max_elems, off_b >= z0, end_b >= off_b)
        intervals_disjoint = z3.And(valid_a, valid_b, z3.Or(end_a <= off_b, end_b <= off_a))
        return cast(z3.BoolRef, z3.Or(b1 != b2, la == z0, lb == z0, intervals_disjoint))
    assert inst.ptr_b is not None
    b1 = _get_ptr_base(inst.ptr_a, env, fresh)
    b2 = _get_ptr_base(inst.ptr_b, env, fresh)
    return cast(z3.BoolRef, b1 != b2)


def _ptr_contract_role(kind: str) -> Literal["requires", "prove", "axiom"]:
    if kind.startswith("requires_"):
        return "requires"
    if kind.startswith("prove_"):
        return "prove"
    return "axiom"


def _eval_operand(op: Operand, env: _SymbolicEnv, fresh: _FreshGen) -> Z3Val:
    if op.const_int is not None:
        if op.ty.kind == "int" and op.ty.bits == 1:
            return z3.BoolVal(op.const_int != 0)
        bits = op.ty.bits if op.ty.kind == "int" and op.ty.bits > 0 else 64
        return z3.BitVecVal(op.const_int, bits)
    if op.var is not None and op.var in env.values:
        return env.values[op.var]
    sym = fresh.for_type(op.ty, tag="ext")
    if op.var is not None:
        env.values[op.var] = sym
    return sym


def _eval_pure_inst(
    inst: Instruction,
    env: _SymbolicEnv,
    fresh: _FreshGen,
) -> None:
    """Evaluate a pure scalar/struct SSA instruction into `env`."""
    if isinstance(inst, BinOpInst):
        bits = inst.ty.bits if inst.ty.bits > 0 else 64
        if bits == 1:
            a_b = _as_bool(_eval_operand(inst.lhs, env, fresh))
            b_b = _as_bool(_eval_operand(inst.rhs, env, fresh))
            if inst.op == "and":
                env.values[inst.dest] = z3.And(a_b, b_b)
            elif inst.op == "or":
                env.values[inst.dest] = z3.Or(a_b, b_b)
            elif inst.op == "xor":
                env.values[inst.dest] = z3.Xor(a_b, b_b)
            else:
                a_bv = _as_bv(a_b, 1)
                b_bv = _as_bv(b_b, 1)
                env.values[inst.dest] = _eval_bv_binop(inst.op, a_bv, b_bv, fresh)
            return

        a = _as_bv(_eval_operand(inst.lhs, env, fresh), bits)
        b = _as_bv(_eval_operand(inst.rhs, env, fresh), bits)
        env.values[inst.dest] = _eval_bv_binop(inst.op, a, b, fresh)
        return

    if isinstance(inst, ICmpInst):
        if inst.ty.kind == "int" and inst.ty.bits == 1:
            la = _as_bool(_eval_operand(inst.lhs, env, fresh))
            rb = _as_bool(_eval_operand(inst.rhs, env, fresh))
            if inst.pred == "eq":
                env.values[inst.dest] = la == rb
                return
            if inst.pred == "ne":
                env.values[inst.dest] = la != rb
                return
        bits = inst.ty.bits if inst.ty.kind == "int" and inst.ty.bits > 0 else 64
        a = _as_bv(_eval_operand(inst.lhs, env, fresh), bits)
        b = _as_bv(_eval_operand(inst.rhs, env, fresh), bits)
        env.values[inst.dest] = _eval_icmp(inst.pred, a, b)
        return

    if isinstance(inst, SelectInst):
        cond = _as_bool(_eval_operand(inst.cond, env, fresh))
        tv = _eval_operand(inst.true_val, env, fresh)
        fv = _eval_operand(inst.false_val, env, fresh)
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
        v = _eval_operand(inst.val, env, fresh)
        dst_bits = inst.dst_ty.bits if inst.dst_ty.kind == "int" and inst.dst_ty.bits > 0 else 64
        if inst.op == "zext":
            if z3.is_bool(v):
                env.values[inst.dest] = z3.If(
                    cast(z3.BoolRef, v),
                    z3.BitVecVal(1, dst_bits),
                    z3.BitVecVal(0, dst_bits),
                )
            else:
                bv = _as_bv(v, inst.src_ty.bits or 64)
                env.values[inst.dest] = (
                    z3.ZeroExt(dst_bits - bv.size(), bv) if dst_bits > bv.size() else bv
                )
        elif inst.op == "sext":
            if z3.is_bool(v):
                env.values[inst.dest] = z3.If(
                    cast(z3.BoolRef, v),
                    z3.BitVecVal(-1, dst_bits),
                    z3.BitVecVal(0, dst_bits),
                )
            else:
                bv = _as_bv(v, inst.src_ty.bits or 64)
                env.values[inst.dest] = (
                    z3.SignExt(dst_bits - bv.size(), bv) if dst_bits > bv.size() else bv
                )
        elif inst.op == "trunc":
            bv = _as_bv(v, inst.src_ty.bits or 64)
            if dst_bits == 1:
                env.values[inst.dest] = z3.Extract(0, 0, bv) == z3.BitVecVal(1, 1)
            else:
                env.values[inst.dest] = z3.Extract(dst_bits - 1, 0, bv)
        return

    if isinstance(inst, ExtractValueInst):
        agg_name = inst.agg.var or str(inst.agg)
        key = (agg_name, inst.indices)
        if key not in env.struct_fields:
            field_tag = f"{agg_name.lstrip('%')}_f{'_'.join(str(x) for x in inst.indices)}"
            sym = fresh.for_type(inst.ty, tag=field_tag)
            env.struct_fields[key] = sym
            env.named_inputs[f"arg{agg_name.lstrip('%')}.field{inst.indices[0]}"] = sym
        env.values[inst.dest] = env.struct_fields[key]
        if inst.ty.kind == "ptr":
            if key not in env.struct_ptr_bases:
                env.struct_ptr_bases[key] = fresh.bv(64, tag=f"sbase_{agg_name.lstrip('%')}")
            if key not in env.struct_ptr_offsets:
                env.struct_ptr_offsets[key] = (
                    fresh.bv(64, tag=f"soff_{agg_name.lstrip('%')}")
                    if env.symbolic_ptr_offsets
                    else z3.BitVecVal(0, 64)
                )
            env.ptr_bases[inst.dest] = env.struct_ptr_bases[key]
            env.ptr_offsets[inst.dest] = env.struct_ptr_offsets[key]
        return

    if isinstance(inst, InsertValueInst):
        src_agg = inst.agg.var or str(inst.agg)
        # Propagate existing fields and pointer provenances/offsets from source aggregate.
        for (agg_name, indices), sym in list(env.struct_fields.items()):
            if agg_name == src_agg:
                env.struct_fields[(inst.dest, indices)] = sym
        for (agg_name, indices), bsym in list(env.struct_ptr_bases.items()):
            if agg_name == src_agg:
                env.struct_ptr_bases[(inst.dest, indices)] = bsym
        for (agg_name, indices), osym in list(env.struct_ptr_offsets.items()):
            if agg_name == src_agg:
                env.struct_ptr_offsets[(inst.dest, indices)] = osym
        env.struct_fields[(inst.dest, inst.indices)] = _eval_operand(inst.val, env, fresh)
        if inst.val.ty.kind == "ptr":
            env.struct_ptr_bases[(inst.dest, inst.indices)] = _get_ptr_base(inst.val, env, fresh)
            env.struct_ptr_offsets[(inst.dest, inst.indices)] = _get_ptr_offset(
                inst.val, env, fresh
            )
        env.values[inst.dest] = fresh.for_type(inst.agg_ty, tag="agg")
        return

    if isinstance(inst, GepInst):
        base_addr = _as_bv(_eval_operand(inst.base, env, fresh), 64)
        base_off = _get_ptr_offset(inst.base, env, fresh)
        base_key = inst.base.var or str(inst.base)
        root_addr = env.ptr_root_addrs.get(base_key, base_addr)
        idx_bv = _as_bv(_eval_operand(inst.index, env, fresh), 64)
        byte_delta = idx_bv * z3.BitVecVal(inst.elem_bytes, 64)
        env.values[inst.dest] = base_addr + byte_delta
        env.ptr_bases[inst.dest] = _get_ptr_base(inst.base, env, fresh)
        env.ptr_offsets[inst.dest] = base_off + byte_delta
        env.ptr_root_addrs[inst.dest] = root_addr
        return

    if isinstance(inst, IntrinsicInst):
        bits = inst.ty.bits if inst.ty.kind == "int" and inst.ty.bits > 0 else 64
        if inst.name == "smax" and len(inst.args) >= 2:
            a = _as_bv(_eval_operand(inst.args[0], env, fresh), bits)
            b = _as_bv(_eval_operand(inst.args[1], env, fresh), bits)
            env.values[inst.dest] = z3.If(a >= b, a, b)
        elif inst.name == "smin" and len(inst.args) >= 2:
            a = _as_bv(_eval_operand(inst.args[0], env, fresh), bits)
            b = _as_bv(_eval_operand(inst.args[1], env, fresh), bits)
            env.values[inst.dest] = z3.If(a <= b, a, b)
        elif inst.name == "umax" and len(inst.args) >= 2:
            a = _as_bv(_eval_operand(inst.args[0], env, fresh), bits)
            b = _as_bv(_eval_operand(inst.args[1], env, fresh), bits)
            env.values[inst.dest] = z3.If(z3.UGT(a, b), a, b)
        elif inst.name == "umin" and len(inst.args) >= 2:
            a = _as_bv(_eval_operand(inst.args[0], env, fresh), bits)
            b = _as_bv(_eval_operand(inst.args[1], env, fresh), bits)
            env.values[inst.dest] = z3.If(z3.ULT(a, b), a, b)
        elif inst.name == "abs" and len(inst.args) >= 1:
            a = _as_bv(_eval_operand(inst.args[0], env, fresh), bits)
            env.values[inst.dest] = z3.If(a >= z3.BitVecVal(0, bits), a, -a)
        else:
            env.values[inst.dest] = fresh.for_type(inst.ty, tag="intr")
        return

    if isinstance(inst, UnknownInst) and inst.dest is not None:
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
# Phase 2 IR Fact Extraction Helpers
# ---------------------------------------------------------------------------

_LOAD_STORE_PTR_RE = re.compile(
    r",\s*ptr\s+(?:addrspace\(\d+\)\s+)?(%[A-Za-z0-9_.$-]+),\s*align\s+(\d+)"
)


def _parse_load_store_ptr(raw: str) -> tuple[str, int] | None:
    """Extract `(ptr_ssa_name, current_align)` from an LLVM `load`/`store` line."""
    s = raw.strip()
    is_load = bool(re.match(r"^%[A-Za-z0-9_.$-]+\s*=\s*load\s+(?:volatile\s+)?", s))
    is_store = s.startswith("store ") and not s.startswith("store atomic ")
    if not (is_load or is_store):
        return None
    if "load atomic " in s:
        return None
    m = _LOAD_STORE_PTR_RE.search(s)
    if not m:
        return None
    return m.group(1), int(m.group(2))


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
    ) -> None:
        self.module = module
        self.timeout_ms = timeout_ms
        self.max_paths = max_paths
        self.collect_facts = collect_facts
        self.fresh = _FreshGen("m")
        self.report = VerificationReport(
            source_file=module.source_file,
            proven_facts=ProvenModuleFacts() if collect_facts else None,
        )
        self._summaries: dict[str, _FunctionSummary] = {}
        self._called_functions: set[str] = set()
        self._seen_axioms: set[tuple[str, SourceLoc | None, str]] = set()
        self._seen_obligations: set[tuple[ObligationKind, str, SourceLoc | None, str]] = set()
        # Per-function fact-collection state (reset in `_verify_function`).
        self._fn_facts_truncated: bool = False
        self._fn_align_states: dict[int, int] = {}
        self._fn_branch_states: dict[int, bool | Literal["BOTH"]] = {}
        self._fn_has_align_contracts: bool = False
        self._fn_max_contract_align: int = 16
        self._fn_has_any_contracts: bool = False

    def verify(self) -> VerificationReport:
        user_fns = [fn for fn in self.module.functions.values() if fn.is_user_defined]

        # Pass 1: Extract entry `requires` and return `ensures` summaries for all user functions.
        for fn in user_fns:
            self._summaries[fn.name] = self._build_summary(fn)

        # Pass 2: Verify each user function (including interprocedural call-site checks
        # and static GPU warp-divergence assume warnings).
        for fn in user_fns:
            self.report.functions_checked.append(fn.display_name)
            self.report.function_symbols[fn.display_name] = fn.name
            self._verify_function(fn)
            self.report.warnings.extend(analyze_divergent_assumes(fn))
            self.report.warnings.extend(analyze_pure_fn_assumes(fn))

        # Pass 3: Flag any function with `requires` that had zero verified internal callers.
        for fn in user_fns:
            summary = self._summaries[fn.name]
            if summary.requires_formulas and fn.name not in self._called_functions:
                self.report.entrypoint_preconditions.append(
                    EntrypointPrecondition(
                        function=fn.display_name,
                        loc=fn.loc,
                        requires_count=len(summary.requires_formulas),
                    )
                )

        return self.report

    # ------------------------------------------------------------------
    # Z3 Proof Check Helper
    # ------------------------------------------------------------------

    def _is_sat(self, constraints: list[z3.BoolRef]) -> bool:
        s = z3.Solver()
        # Snappy feasibility check: returning True on `unknown` is conservatively
        # sound (we explore the branch rather than pruning it) and avoids wasting
        # seconds bit-blasting nonlinear BV64 multiplication during CFG pruning.
        s.set("timeout", min(self.timeout_ms, 150))
        for c in constraints:
            s.add(c)
        return s.check() != z3.unsat

    def _check_entails(self, assumptions: list[z3.BoolRef], goal: z3.BoolRef) -> bool:
        """Return True ONLY if Z3 (or overflow-guarded Int) proves `assumptions => goal`."""
        s = z3.Solver()
        s.set("timeout", min(self.timeout_ms, 300))
        for a in assumptions:
            s.add(a)
        s.add(z3.Not(goal))
        res = s.check()
        if res == z3.unsat:
            return True
        if res == z3.sat:
            return False
        hybrid_status, _ = try_prove_bv_via_guarded_int(
            assumptions, goal, {}, timeout_ms=min(self.timeout_ms, 1000)
        )
        return hybrid_status == "PROVEN"

    def _extract_fn_signature_facts(self, fn: VIRFunction) -> ProvenFunctionFacts:
        """Derive sound parameter/return LLVM attributes from `fn`'s entry contracts."""
        facts = ProvenFunctionFacts(
            linkage_name=fn.name,
            display_name=fn.display_name,
            ir_define_line=fn.ir_define_line,
            ir_end_line=fn.ir_end_line,
            is_pure_value_fn=is_pure_value_function(fn),
            divergent_ir_lines=find_divergent_contract_lines(fn),
        )
        summary = self._summaries.get(fn.name)
        if summary is None:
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

        if entry_assumps:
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

        # Return-value range attribute when proven across every return summary path.
        if (
            fn.ret_ty.kind == "int"
            and fn.ret_ty.bits in (8, 16, 32, 64)
            and summary.return_summaries
            and all(ret_v is not None for _, ret_v, _ in summary.return_summaries)
        ):
            bits = fn.ret_ty.bits
            min_v = -(1 << (bits - 1))
            for cand_lo in (1, 0):
                all_hold = True
                for path_f, ret_v, ens_list in summary.return_summaries:
                    assert ret_v is not None
                    r_bv = _as_bv(ret_v, bits)
                    path_assumps = [path_f, *ens_list]
                    if not self._is_sat(path_assumps):
                        continue
                    if not self._check_entails(
                        path_assumps, cast(z3.BoolRef, r_bv >= z3.BitVecVal(cand_lo, bits))
                    ):
                        all_hold = False
                        break
                if all_hold:
                    facts.return_range = (bits, cand_lo, min_v)
                    break

        return facts

    def _observe_mem_inst(
        self,
        inst: UnknownInst,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
    ) -> None:
        """Record proven alignment upgrades for a `load`/`store` instruction."""
        if not (self.collect_facts and self._fn_has_align_contracts and inst.ir_line > 0):
            return
        parsed = _parse_load_store_ptr(inst.raw)
        if parsed is None:
            return
        ptr_var, cur_align = parsed
        if cur_align >= self._fn_max_contract_align:
            return
        if self._fn_align_states.get(inst.ir_line) == 0:
            return

        addr = _as_bv(_eval_operand(Operand(var=ptr_var, ty=PTR_TYPE), env, self.fresh), 64)
        root_addr = env.ptr_root_addrs.get(ptr_var)
        ptr_off = env.ptr_offsets.get(ptr_var)
        z0 = z3.BitVecVal(0, 64)

        proven_a = 0
        for cand_a in (64, 32, 16, 8):
            if cand_a > self._fn_max_contract_align or cand_a <= cur_align:
                continue
            mask = z3.BitVecVal(cand_a - 1, 64)
            if self._check_entails(pc, cast(z3.BoolRef, (addr & mask) == z0)):
                proven_a = cand_a
                break
            if (
                root_addr is not None
                and ptr_off is not None
                and self._check_entails(pc, cast(z3.BoolRef, (root_addr & mask) == z0))
                and self._check_entails(pc, cast(z3.BoolRef, (ptr_off & mask) == z0))
            ):
                proven_a = cand_a
                break

        prev = self._fn_align_states.get(inst.ir_line)
        if prev is None:
            self._fn_align_states[inst.ir_line] = proven_a
        else:
            self._fn_align_states[inst.ir_line] = min(prev, proven_a)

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
    ) -> ObligationResult:
        s = z3.Solver()
        # Use a snappy Stage-1 BitVec64 budget so nonlinear 64-bit mul queries fall
        # through quickly to Stage 2 (sound overflow-guarded Int), while linear and
        # bitwise BitVec64 queries still finish in <10ms.
        s.set("timeout", min(self.timeout_ms, 500))
        for a in assumptions:
            s.add(a)
        s.add(z3.Not(goal))
        res = s.check()
        if res == z3.unsat:
            ob = ObligationResult(
                kind=kind, function=fn.display_name, loc=loc, status="PROVEN", detail=detail
            )
        elif res == z3.sat:
            model = s.model()
            ce: dict[str, int] = {}
            for name, sym in named_inputs.items():
                v = _signed_int_from_model(model, sym)
                if v is not None:
                    ce[name] = v
            ob = ObligationResult(
                kind=kind,
                function=fn.display_name,
                loc=loc,
                status="FAILED",
                detail=detail,
                counterexample=ce,
            )
        else:
            # Stage 2: Sound overflow-guarded Int fallback for nonlinear 64-bit index math!
            hybrid_status, hybrid_ce = try_prove_bv_via_guarded_int(
                assumptions, goal, named_inputs, timeout_ms=self.timeout_ms
            )
            if hybrid_status == "PROVEN":
                ob = ObligationResult(
                    kind=kind, function=fn.display_name, loc=loc, status="PROVEN", detail=detail
                )
            elif hybrid_status == "FAILED":
                ob = ObligationResult(
                    kind=kind,
                    function=fn.display_name,
                    loc=loc,
                    status="FAILED",
                    detail=detail,
                    counterexample=hybrid_ce,
                )
            else:
                ob = ObligationResult(
                    kind=kind,
                    function=fn.display_name,
                    loc=loc,
                    status="UNKNOWN",
                    detail=f"{detail} (solver timeout/unknown)",
                )

        # Deduplicate identical PROVEN obligations across diamond paths, but always keep failures.
        key = (kind, fn.display_name, loc, detail)
        if ob.status != "PROVEN" or key not in self._seen_obligations:
            self._seen_obligations.add(key)
            self.report.obligations.append(ob)
        return ob

    def _record_axiom(self, fn: VIRFunction, inst: ContractInst) -> None:
        key = (fn.display_name, inst.loc, inst.reason)
        if key not in self._seen_axioms:
            self._seen_axioms.add(key)
            self.report.axioms.append(
                AxiomRecord(function=fn.display_name, loc=inst.loc, reason=inst.reason)
            )

    # ------------------------------------------------------------------
    # Function Summary Extraction (for interprocedural requires/ensures)
    # ------------------------------------------------------------------

    def _make_initial_env(
        self, fn: VIRFunction, tag_prefix: str = "arg"
    ) -> tuple[_SymbolicEnv, list[Z3Val]]:
        values: dict[str, Z3Val] = {}
        named_inputs: dict[str, Z3Val] = {}
        ptr_bases: dict[str, z3.BitVecRef] = {}
        param_syms: list[Z3Val] = []
        src_param_names = extract_mojo_param_names(fn.loc)
        for idx, p in enumerate(fn.params):
            sym = self.fresh.for_type(p.ty, tag=f"{tag_prefix}{idx}")
            values[p.name] = sym
            param_syms.append(sym)
            friendly = src_param_names[idx] if idx < len(src_param_names) else f"arg{idx}"
            if p.ty.kind == "int":
                named_inputs[friendly] = sym
            elif p.ty.kind == "ptr":
                ptr_bases[p.name] = self.fresh.bv(64, tag=f"{tag_prefix}_base{idx}")
                named_inputs[f"addr({friendly})"] = sym
        return (
            _SymbolicEnv(
                values=values,
                struct_fields={},
                named_inputs=named_inputs,
                ptr_bases=ptr_bases,
                struct_ptr_bases={},
                symbolic_ptr_offsets=(tag_prefix == "sum"),
            ),
            param_syms,
        )

    def _build_summary(self, fn: VIRFunction) -> _FunctionSummary:
        loops = _find_natural_loops(fn)
        env, param_syms = self._make_initial_env(fn, tag_prefix="sum")
        bmap = fn.block_map()

        # Collect `requires` formulas even across short-circuit `and`/`or` diamonds
        # (stopping before any loop header so entry preconditions stay loop-free).
        req_by_loc: dict[SourceLoc | None, list[z3.BoolRef]] = {}
        if fn.blocks:
            self._collect_requires_formulas(
                bmap=bmap,
                loops=loops,
                block_label=fn.blocks[0].label,
                prev_label=None,
                env=env,
                root_env=env,
                pc=[],
                req_by_loc=req_by_loc,
                depth=0,
            )
        requires_formulas: list[tuple[z3.BoolRef, SourceLoc | None]] = [
            (
                cast(z3.BoolRef, z3.And(*clauses)) if len(clauses) > 1 else clauses[0],
                loc,
            )
            for loc, clauses in req_by_loc.items()
        ]

        # Extract return-path postcondition summaries (for acyclic functions, and for
        # loop-bearing functions that declare `ensures`, soundly havocing loop bodies).
        has_ensures = any(
            isinstance(inst, ContractInst) and inst.kind == "ensures"
            for blk in fn.blocks
            for inst in blk.instructions
        )
        return_summaries: list[tuple[z3.BoolRef, Z3Val | None, list[z3.BoolRef]]] = []
        if fn.blocks and (not loops or has_ensures):
            self._collect_return_summaries(
                fn=fn,
                bmap=bmap,
                loops=loops,
                visited_loops=set(),
                block_label=fn.blocks[0].label,
                prev_label=None,
                env=env,
                pc=[],
                ensures_seen=[],
                out=return_summaries,
                depth=0,
            )

        return _FunctionSummary(
            fn=fn,
            requires_formulas=requires_formulas,
            has_loops=bool(loops),
            return_summaries=return_summaries,
            summary_param_syms=param_syms,
            summary_param_bases=dict(env.ptr_bases),
            summary_param_offsets=dict(env.ptr_offsets),
            summary_struct_fields=dict(env.struct_fields),
            summary_struct_ptr_bases=dict(env.struct_ptr_bases),
            summary_struct_ptr_offsets=dict(env.struct_ptr_offsets),
        )

    def _collect_requires_formulas(
        self,
        *,
        bmap: dict[str, BasicBlock],
        loops: dict[str, _NaturalLoop],
        block_label: str,
        prev_label: str | None,
        env: _SymbolicEnv,
        root_env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        req_by_loc: dict[SourceLoc | None, list[z3.BoolRef]],
        depth: int,
    ) -> None:
        if depth > 32 or block_label not in bmap or block_label in loops:
            return
        blk = bmap[block_label]
        cur_env = env.copy()
        # Share root struct field & provenance tables so all branches map the same
        # parameter field (e.g. `Span` ptr/len) to the exact same Z3 symbol.
        cur_env.struct_fields = root_env.struct_fields
        cur_env.struct_ptr_bases = root_env.struct_ptr_bases
        cur_env.struct_ptr_offsets = root_env.struct_ptr_offsets
        cur_pc = list(pc)

        for inst in blk.instructions:
            if isinstance(inst, PhiInst):
                cur_env.values[inst.dest] = self._eval_phi(inst, prev_label, env)
            elif isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, cur_env, self.fresh))
                if inst.kind == "requires":
                    implied = (
                        cast(z3.BoolRef, z3.Implies(z3.And(*cur_pc), cond_b)) if cur_pc else cond_b
                    )
                    req_by_loc.setdefault(inst.loc, []).append(implied)
                    cur_pc.append(cond_b)
                elif inst.kind == "axiom":
                    cur_pc.append(cond_b)
            elif isinstance(inst, PtrContractInst):
                role = _ptr_contract_role(inst.kind)
                cond_b = _ptr_contract_formula(inst, cur_env, self.fresh)
                root_env.ptr_bases.update(cur_env.ptr_bases)
                root_env.ptr_offsets.update(cur_env.ptr_offsets)
                if role == "requires":
                    implied = (
                        cast(z3.BoolRef, z3.Implies(z3.And(*cur_pc), cond_b)) if cur_pc else cond_b
                    )
                    req_by_loc.setdefault(inst.loc, []).append(implied)
                    cur_pc.append(cond_b)
                elif role == "axiom":
                    cur_pc.append(cond_b)
            elif isinstance(inst, CallInst):
                # Stop scanning entry preconditions once we hit a real function call.
                return
            else:
                _eval_pure_inst(inst, cur_env, self.fresh)

        term = blk.terminator
        if isinstance(term, BrTerm):
            self._collect_requires_formulas(
                bmap=bmap,
                loops=loops,
                block_label=term.target,
                prev_label=block_label,
                env=cur_env,
                root_env=root_env,
                pc=cur_pc,
                req_by_loc=req_by_loc,
                depth=depth + 1,
            )
        elif isinstance(term, CondBrTerm):
            # Only branch further if a downstream block before loops contains `requires`.
            c = _as_bool(_eval_operand(term.cond, cur_env, self.fresh))
            for tgt, br_c in ((term.true_target, c), (term.false_target, z3.Not(c))):
                if self._can_reach_requires(bmap, loops, tgt) and self._is_sat([*cur_pc, br_c]):
                    self._collect_requires_formulas(
                        bmap=bmap,
                        loops=loops,
                        block_label=tgt,
                        prev_label=block_label,
                        env=cur_env,
                        root_env=root_env,
                        pc=[*cur_pc, br_c],
                        req_by_loc=req_by_loc,
                        depth=depth + 1,
                    )

    @staticmethod
    def _can_reach_requires(
        bmap: dict[str, BasicBlock], loops: dict[str, _NaturalLoop], start: str
    ) -> bool:
        visited: set[str] = set()
        stack = [start]
        while stack:
            lbl = stack.pop()
            if lbl in visited or lbl not in bmap or lbl in loops:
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
                if isinstance(inst, CallInst):
                    return False
            for succ in _cfg_succs(blk):
                stack.append(succ)
        return False

    def _collect_return_summaries(
        self,
        *,
        fn: VIRFunction,
        bmap: dict[str, BasicBlock],
        loops: dict[str, _NaturalLoop],
        visited_loops: set[str],
        block_label: str,
        prev_label: str | None,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        ensures_seen: list[z3.BoolRef],
        out: list[tuple[z3.BoolRef, Z3Val | None, list[z3.BoolRef]]],
        depth: int,
    ) -> None:
        if depth > 64 or len(out) > 64 or block_label not in bmap:
            return
        if block_label in loops:
            if block_label in visited_loops:
                return
            loop = loops[block_label]
            havoc_env = env.copy()
            for lbl in loop.body:
                if lbl not in bmap:
                    continue
                for binst in bmap[lbl].instructions:
                    dest = getattr(binst, "dest", None)
                    if dest is not None:
                        bty = getattr(binst, "ty", getattr(binst, "ret_ty", VIRType("int", 64)))
                        havoc_env.values[dest] = self.fresh.for_type(bty, tag="loop_sum")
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
            for src_lbl, exit_lbl in exits:
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    loops=loops,
                    visited_loops=next_visited,
                    block_label=exit_lbl,
                    prev_label=src_lbl,
                    env=havoc_env,
                    pc=list(pc),
                    ensures_seen=list(ensures_seen),
                    out=out,
                    depth=depth + 1,
                )
            return
        blk = bmap[block_label]
        cur_env = env.copy()
        cur_pc = list(pc)
        cur_ens = list(ensures_seen)

        for inst in blk.instructions:
            if isinstance(inst, PhiInst):
                val = self._eval_phi(inst, prev_label, env)
                cur_env.values[inst.dest] = val
            elif isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, cur_env, self.fresh))
                if inst.kind in ("requires", "axiom"):
                    cur_pc.append(cond_b)
                elif inst.kind == "ensures":
                    cur_ens.append(cond_b)
            elif isinstance(inst, CallInst):
                if inst.dest is not None:
                    cur_env.values[inst.dest] = self.fresh.for_type(inst.ret_ty, tag="call")
            else:
                _eval_pure_inst(inst, cur_env, self.fresh)

        term = blk.terminator
        if isinstance(term, RetTerm):
            ret_val = _eval_operand(term.val, cur_env, self.fresh) if term.val is not None else None
            path_formula = z3.And(*cur_pc) if cur_pc else z3.BoolVal(True)
            out.append((cast(z3.BoolRef, path_formula), ret_val, cur_ens))
        elif isinstance(term, BrTerm):
            self._collect_return_summaries(
                fn=fn,
                bmap=bmap,
                loops=loops,
                visited_loops=visited_loops,
                block_label=term.target,
                prev_label=block_label,
                env=cur_env,
                pc=cur_pc,
                ensures_seen=cur_ens,
                out=out,
                depth=depth + 1,
            )
        elif isinstance(term, CondBrTerm):
            c = _as_bool(_eval_operand(term.cond, cur_env, self.fresh))
            if self._is_sat([*cur_pc, c]):
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    loops=loops,
                    visited_loops=visited_loops,
                    block_label=term.true_target,
                    prev_label=block_label,
                    env=cur_env,
                    pc=[*cur_pc, c],
                    ensures_seen=cur_ens,
                    out=out,
                    depth=depth + 1,
                )
            if self._is_sat([*cur_pc, z3.Not(c)]):
                self._collect_return_summaries(
                    fn=fn,
                    bmap=bmap,
                    loops=loops,
                    visited_loops=visited_loops,
                    block_label=term.false_target,
                    prev_label=block_label,
                    env=cur_env,
                    pc=[*cur_pc, z3.Not(c)],
                    ensures_seen=cur_ens,
                    out=out,
                    depth=depth + 1,
                )

    def _eval_phi(self, inst: PhiInst, prev_label: str | None, prev_env: _SymbolicEnv) -> Z3Val:
        for op, pred_lbl in inst.incoming:
            if pred_lbl == prev_label:
                return _eval_operand(op, prev_env, self.fresh)
        return self.fresh.for_type(inst.ty, tag="phi")

    # ------------------------------------------------------------------
    # Function Verification (Path-Sensitive Acyclic + Inductive Loops)
    # ------------------------------------------------------------------

    def _relevant_blocks(self, fn: VIRFunction) -> set[str]:
        """Return CFG blocks that can reach at least one contract, checked call, or lowered fact."""
        _, preds = _compute_dominators(fn)
        collect_body = self.collect_facts and fn.display_name not in (
            "main",
            "__mojo_main_prototype",
        )
        has_any_contract = any(
            isinstance(inst, (ContractInst, PtrContractInst))
            for blk in fn.blocks
            for inst in blk.instructions
        )
        seeds: set[str] = set()
        for blk in fn.blocks:
            for inst in blk.instructions:
                if isinstance(inst, (ContractInst, PtrContractInst)):
                    seeds.add(blk.label)
                    break
                if isinstance(inst, CallInst):
                    callee_sum = self._summaries.get(inst.callee)
                    if callee_sum is not None and callee_sum.requires_formulas:
                        seeds.add(blk.label)
                        break
                if (
                    collect_body
                    and has_any_contract
                    and isinstance(inst, UnknownInst)
                    and _parse_load_store_ptr(inst.raw) is not None
                ):
                    seeds.add(blk.label)
                    break
            if collect_body and has_any_contract and isinstance(blk.terminator, CondBrTerm):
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

    def _verify_function(self, fn: VIRFunction) -> None:
        if not fn.blocks:
            return
        collect_body = self.collect_facts and fn.display_name not in (
            "main",
            "__mojo_main_prototype",
        )
        self._fn_facts_truncated = False
        self._fn_align_states = {}
        self._fn_branch_states = {}
        align_contracts = [
            inst.align
            for blk in fn.blocks
            for inst in blk.instructions
            if isinstance(inst, PtrContractInst)
            and inst.kind.endswith("_aligned")
            and inst.align > 0
        ]
        self._fn_has_align_contracts = collect_body and bool(align_contracts)
        self._fn_max_contract_align = max(align_contracts) if align_contracts else 16
        self._fn_has_any_contracts = collect_body and any(
            isinstance(inst, (ContractInst, PtrContractInst))
            for blk in fn.blocks
            for inst in blk.instructions
        )

        fn_facts: ProvenFunctionFacts | None = None
        if self.collect_facts:
            fn_facts = self._extract_fn_signature_facts(fn)

        relevant = self._relevant_blocks(fn)
        if relevant:
            bmap = fn.block_map()
            loops = _find_natural_loops(fn)
            fn_ipdom = _compute_ipdom(fn)
            env, _ = self._make_initial_env(fn, tag_prefix="arg")
            path_counter = [0]
            self._exec_block(
                fn=fn,
                bmap=bmap,
                loops=loops,
                relevant=relevant,
                fn_ipdom=fn_ipdom,
                block_label=fn.blocks[0].label,
                prev_label=None,
                env=env,
                pc=[],
                active_loops=set(),
                path_counter=path_counter,
            )

        if self.collect_facts and fn_facts is not None and self.report.proven_facts is not None:
            if not self._fn_facts_truncated:
                fn_facts.mem_align_upgrades = {
                    ln: align for ln, align in self._fn_align_states.items() if align > 0
                }
                fn_facts.branch_folds = {
                    ln: val for ln, val in self._fn_branch_states.items() if isinstance(val, bool)
                }
            self.report.proven_facts.functions[fn.name] = fn_facts

    def _build_callee_subs(
        self,
        summary: _FunctionSummary,
        actual_args: tuple[Operand, ...],
        actual_vals: list[Z3Val],
        env: _SymbolicEnv,
    ) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
        subs: list[tuple[z3.ExprRef, z3.ExprRef]] = []
        for p, p_sym, actual_arg, actual_val in zip(
            summary.fn.params, summary.summary_param_syms, actual_args, actual_vals, strict=False
        ):
            if p_sym.sort() == actual_val.sort():
                subs.append((p_sym, actual_val))
            # Forward direct Pointer provenance (base ID) from caller to callee.
            sum_pbase = summary.summary_param_bases.get(p.name)
            if sum_pbase is not None:
                caller_pbase = _get_ptr_base(actual_arg, env, self.fresh)
                subs.append((sum_pbase, caller_pbase))
        for (p_name, indices), sum_fsym in summary.summary_struct_fields.items():
            for p, actual_arg in zip(summary.fn.params, actual_args, strict=False):
                if p.name == p_name and actual_arg.var is not None:
                    caller_fsym = env.struct_fields.get((actual_arg.var, indices))
                    if caller_fsym is None:
                        # Lazily create symbolic struct field on caller arg if not yet extracted.
                        caller_fsym = self.fresh.for_type(
                            VIRType(kind="int", bits=64), tag=f"cfield_{indices[0]}"
                        )
                        env.struct_fields[(actual_arg.var, indices)] = caller_fsym
                        env.named_inputs[f"arg{actual_arg.var.lstrip('%')}.field{indices[0]}"] = (
                            caller_fsym
                        )
                    if sum_fsym.sort() == caller_fsym.sort():
                        subs.append((sum_fsym, caller_fsym))
        # Forward Span / struct pointer field provenance & relative byte offset.
        for (p_name, indices), sum_sbase in summary.summary_struct_ptr_bases.items():
            for p, actual_arg in zip(summary.fn.params, actual_args, strict=False):
                if p.name == p_name and actual_arg.var is not None:
                    caller_sbase = env.struct_ptr_bases.get((actual_arg.var, indices))
                    if caller_sbase is None:
                        caller_sbase = self.fresh.bv(
                            64, tag=f"csbase_{actual_arg.var.lstrip('%')}_{indices[0]}"
                        )
                        env.struct_ptr_bases[(actual_arg.var, indices)] = caller_sbase
                    subs.append((sum_sbase, caller_sbase))
        for (p_name, indices), sum_soff in summary.summary_struct_ptr_offsets.items():
            for p, actual_arg in zip(summary.fn.params, actual_args, strict=False):
                if p.name == p_name and actual_arg.var is not None:
                    caller_soff = env.struct_ptr_offsets.get((actual_arg.var, indices))
                    if caller_soff is None:
                        caller_soff = z3.BitVecVal(0, 64)
                        env.struct_ptr_offsets[(actual_arg.var, indices)] = caller_soff
                    subs.append((sum_soff, caller_soff))
        return subs

    def _handle_call(
        self,
        fn: VIRFunction,
        inst: CallInst,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
    ) -> None:
        actual_vals = [_eval_operand(arg, env, self.fresh) for arg in inst.args]
        summary = self._summaries.get(inst.callee)

        if summary is None:
            if inst.dest is not None:
                if not inst.args and inst.callee.startswith(
                    (
                        "llvm.nvvm.read.ptx.sreg.",
                        "llvm.amdgcn.workitem.id.",
                        "llvm.amdgcn.workgroup.id.",
                    )
                ):
                    sreg_key = f"__gpu_sreg__:{inst.callee}"
                    cached = env.values.get(sreg_key)
                    if cached is None:
                        short = inst.callee.rsplit(".sreg.", 1)[-1].rsplit(".amdgcn.", 1)[-1]
                        cached = self.fresh.for_type(inst.ret_ty, tag=short.replace(".", "_"))
                        env.values[sreg_key] = cached
                        env.named_inputs[short] = cached
                    env.values[inst.dest] = cached
                else:
                    env.values[inst.dest] = self.fresh.for_type(inst.ret_ty, tag="extcall")
            return

        self._called_functions.add(inst.callee)
        subs = self._build_callee_subs(summary, inst.args, actual_vals, env)

        # 1) Prove every entry `requires` of callee using actual arguments.
        for req_idx, (req_formula, req_loc) in enumerate(summary.requires_formulas):
            goal = cast(z3.BoolRef, z3.substitute(req_formula, *subs)) if subs else req_formula
            suffix = f" (#{req_idx + 1})" if len(summary.requires_formulas) > 1 else ""
            self._prove_obligation(
                kind="call_requires",
                fn=fn,
                loc=inst.loc or req_loc,
                detail=f"call to `{summary.fn.display_name}` satisfies `requires`{suffix}",
                assumptions=pc,
                goal=goal,
                named_inputs=env.named_inputs,
            )

        # 2) Bind return value and assume callee's proven `ensures` postconditions.
        ret_sym: Z3Val | None = None
        if inst.dest is not None:
            ret_sym = self.fresh.for_type(inst.ret_ty, tag="ret")
            env.values[inst.dest] = ret_sym

        if summary.return_summaries and any(ens for _, _, ens in summary.return_summaries):
            disjuncts: list[z3.BoolRef] = []
            for path_f, ret_v, ens_list in summary.return_summaries:
                clauses: list[z3.BoolRef] = [
                    cast(z3.BoolRef, z3.substitute(path_f, *subs)) if subs else path_f
                ]
                if ret_sym is not None and ret_v is not None:
                    sub_ret = z3.substitute(ret_v, *subs) if subs else ret_v
                    if sub_ret.sort() == ret_sym.sort():
                        clauses.append(cast(z3.BoolRef, ret_sym == sub_ret))
                for e in ens_list:
                    clauses.append(cast(z3.BoolRef, z3.substitute(e, *subs)) if subs else e)
                disjuncts.append(cast(z3.BoolRef, z3.And(*clauses)))
            if disjuncts:
                pc.append(cast(z3.BoolRef, z3.Or(*disjuncts)))

    def _can_collapse_fn_diamond(
        self,
        bmap: dict[str, BasicBlock],
        loops: dict[str, _NaturalLoop],
        branch_blk: str,
        join_blk: str,
    ) -> bool:
        """Return True iff every block strictly between `branch_blk` and `join_blk`
        is an acyclic, obligation-free boilerplate diamond (e.g. inlined stdlib
        `List.__init__` / allocator checks) with no user calls, no loops, and no
        `phi` nodes at `join_blk`.
        """
        blk = bmap[branch_blk]
        visited: set[str] = set()
        has_any_call = False
        stack = [s for s in _cfg_succs(blk) if s != join_blk]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            if cur in loops or cur not in bmap:
                return False
            visited.add(cur)
            cblk = bmap[cur]
            for inst in cblk.instructions:
                if isinstance(inst, (ContractInst, PtrContractInst)):
                    return False
                if isinstance(inst, CallInst):
                    has_any_call = True
                    if inst.callee in self._summaries:
                        return False
            succs = _cfg_succs(cblk)
            if not succs:
                return False
            for s in succs:
                if s != join_blk:
                    stack.append(s)
        if self._fn_has_any_contracts and not has_any_call and len(visited) <= 4:
            return False
        jblk = bmap.get(join_blk)
        if jblk is None:
            return False
        return all(not isinstance(inst, PhiInst) for inst in jblk.instructions)

    def _exec_block(
        self,
        *,
        fn: VIRFunction,
        bmap: dict[str, BasicBlock],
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

        # Entering a natural loop from outside -> verify inductively!
        if block_label in loops and block_label not in active_loops:
            self._verify_loop(
                fn=fn,
                bmap=bmap,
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

        path_counter[0] += 1
        if path_counter[0] > self.max_paths:
            self._fn_facts_truncated = True
            self.report.obligations.append(
                ObligationResult(
                    kind="prove",
                    function=fn.display_name,
                    loc=fn.loc,
                    status="UNKNOWN",
                    detail=f"path limit ({self.max_paths}) exceeded in `{fn.display_name}`",
                )
            )
            return

        blk = bmap[block_label]
        cur_env = env.copy()
        cur_pc = list(pc)

        for inst in blk.instructions:
            if isinstance(inst, PhiInst):
                cur_env.values[inst.dest] = self._eval_phi(inst, prev_label, env)
            elif isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, cur_env, self.fresh))
                if inst.kind == "requires":
                    cur_pc.append(cond_b)
                elif inst.kind == "axiom":
                    self._record_axiom(fn, inst)
                    cur_pc.append(cond_b)
                elif inst.kind == "prove":
                    self._prove_obligation(
                        kind="prove",
                        fn=fn,
                        loc=inst.loc,
                        detail="`mover.prove(...)` obligation",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                    )
                    cur_pc.append(cond_b)
                elif inst.kind == "ensures":
                    self._prove_obligation(
                        kind="ensures",
                        fn=fn,
                        loc=inst.loc,
                        detail="`mover.ensures(...)` postcondition",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                    )
                    cur_pc.append(cond_b)
                elif inst.kind == "invariant":
                    # Outside a loop, treat defensively as a `prove` obligation.
                    self._prove_obligation(
                        kind="prove",
                        fn=fn,
                        loc=inst.loc,
                        detail="`mover.invariant(...)` outside loop",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                    )
                    cur_pc.append(cond_b)
            elif isinstance(inst, PtrContractInst):
                role = _ptr_contract_role(inst.kind)
                cond_b = _ptr_contract_formula(inst, cur_env, self.fresh)
                if role == "requires":
                    cur_pc.append(cond_b)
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
                elif role == "prove":
                    self._prove_obligation(
                        kind="prove",
                        fn=fn,
                        loc=inst.loc,
                        detail=f"`mover.{inst.kind}(...)` pointer obligation",
                        assumptions=cur_pc,
                        goal=cond_b,
                        named_inputs=cur_env.named_inputs,
                    )
                    cur_pc.append(cond_b)
            elif isinstance(inst, CallInst):
                self._handle_call(fn, inst, cur_env, cur_pc)
            else:
                if isinstance(inst, UnknownInst):
                    self._observe_mem_inst(inst, cur_env, cur_pc)
                _eval_pure_inst(inst, cur_env, self.fresh)

        term = blk.terminator
        if isinstance(term, (RetTerm, UnreachableTerm)) or term is None:
            return
        if isinstance(term, BrTerm):
            self._exec_block(
                fn=fn,
                bmap=bmap,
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
            self._observe_branch(term, cond_b, cur_pc, loops, block_label)
            join = fn_ipdom.get(block_label)
            if (
                join is not None
                and join in relevant
                and self._can_collapse_fn_diamond(bmap, loops, block_label, join)
            ):
                self._exec_block(
                    fn=fn,
                    bmap=bmap,
                    loops=loops,
                    relevant=relevant,
                    fn_ipdom=fn_ipdom,
                    block_label=join,
                    prev_label=block_label,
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

    def _verify_loop(
        self,
        *,
        fn: VIRFunction,
        bmap: dict[str, BasicBlock],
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
        header_blk = bmap[loop.header]
        header_phis = [inst for inst in header_blk.instructions if isinstance(inst, PhiInst)]

        # 1) Build base-case environment (phi := entry value) and havoc environment (phi := fresh).
        base_env = entry_env.copy()
        havoc_env = entry_env.copy()
        phi_havoc_syms: dict[str, Z3Val] = {}
        entry_phi_vals: dict[str, Z3Val] = {}

        for phi in header_phis:
            e_val = self._eval_phi(phi, entry_pred, entry_env)
            h_sym = self.fresh.for_type(phi.ty, tag=f"loop_{phi.dest.lstrip('%')}")
            base_env.values[phi.dest] = e_val
            havoc_env.values[phi.dest] = h_sym
            havoc_env.named_inputs[f"loop_var({phi.dest})"] = h_sym
            phi_havoc_syms[phi.dest] = h_sym
            entry_phi_vals[phi.dest] = e_val

        # Evaluate non-phi header instructions on BOTH base_env and havoc_env to get loop guard.
        header_non_phis = [
            inst for inst in header_blk.instructions if not isinstance(inst, PhiInst)
        ]
        for inst in header_non_phis:
            _eval_pure_inst(inst, base_env, self.fresh)
            _eval_pure_inst(inst, havoc_env, self.fresh)

        # Helper to evaluate header guard condition for any assignment of header phis.
        def eval_header_guard(
            phi_assignment: dict[str, Z3Val],
        ) -> tuple[z3.BoolRef | None, str | None, str | None]:
            tmp_env = entry_env.copy()
            for pname, pval in phi_assignment.items():
                tmp_env.values[pname] = pval
            for inst in header_non_phis:
                _eval_pure_inst(inst, tmp_env, self.fresh)
            term = header_blk.terminator
            if isinstance(term, CondBrTerm):
                c = _as_bool(_eval_operand(term.cond, tmp_env, self.fresh))
                t_in = term.true_target in loop.body
                f_in = term.false_target in loop.body
                if t_in and not f_in:
                    return c, term.true_target, term.false_target
                if f_in and not t_in:
                    return z3.Not(c), term.false_target, term.true_target
            return None, None, None

        base_guard, body_entry, exit_target = eval_header_guard(entry_phi_vals)
        havoc_guard, _, _ = eval_header_guard(phi_havoc_syms)

        if base_guard is None or havoc_guard is None or body_entry is None or exit_target is None:
            self._fn_facts_truncated = True
            self.report.obligations.append(
                ObligationResult(
                    kind="loop_unsupported",
                    function=fn.display_name,
                    loc=header_blk.terminator.loc if header_blk.terminator else fn.loc,
                    status="UNKNOWN",
                    detail=f"loop at block %{loop.header} is not a simple header-guarded loop",
                )
            )
            return

        # 2) Precompute loop-body blocks that can reach either a contract/checked-call
        # or the loop header backedge, plus immediate post-dominators for sound
        # collapsing of obligation-free boilerplate diamonds (e.g. Span panic formatters).
        loop_useful = self._loop_useful_blocks(bmap, loops, loop)
        loop_ipdom = _compute_ipdom(
            fn, allowed_blocks=loop.body - {loop.header}, virtual_exit=loop.header
        )

        # Trace all acyclic paths through loop body (body_entry -> backedge to header),
        # stepping over direct child loops (which are verified recursively in step 5).
        body_paths_base = self._trace_loop_body(
            bmap=bmap,
            loops=loops,
            loop=loop,
            useful=loop_useful,
            ipdom=loop_ipdom,
            start_label=body_entry,
            prev_label=loop.header,
            env=base_env,
            pc=[*entry_pc, base_guard],
        )
        body_paths_havoc = self._trace_loop_body(
            bmap=bmap,
            loops=loops,
            loop=loop,
            useful=loop_useful,
            ipdom=loop_ipdom,
            start_label=body_entry,
            prev_label=loop.header,
            env=havoc_env,
            pc=[*entry_pc, havoc_guard],
        )

        # Collect constant positive strides (and power-of-2 candidates for symbolic strides
        # such as `step = block_dim * 4`) added to loop phis for modular auto-invariants.
        detected_strides: dict[str, set[int]] = {}
        for blk_lbl in loop.body:
            if blk_lbl not in bmap:
                continue
            for inst in bmap[blk_lbl].instructions:
                if isinstance(inst, BinOpInst) and inst.op == "add":
                    if inst.lhs.var in phi_havoc_syms:
                        if inst.rhs.const_int is not None and inst.rhs.const_int > 1:
                            detected_strides.setdefault(inst.lhs.var, set()).add(inst.rhs.const_int)
                        elif inst.rhs.var is not None and self._fn_has_align_contracts:
                            detected_strides.setdefault(inst.lhs.var, set()).update((4, 8, 16))
                    elif inst.rhs.var in phi_havoc_syms:
                        if inst.lhs.const_int is not None and inst.lhs.const_int > 1:
                            detected_strides.setdefault(inst.rhs.var, set()).add(inst.lhs.const_int)
                        elif inst.lhs.var is not None and self._fn_has_align_contracts:
                            detected_strides.setdefault(inst.rhs.var, set()).update((4, 8, 16))

        # 3) Auto-infer monotone lower-bound (`phi >= start`) and step congruence
        # (`(phi - start) % step == 0`) invariants — ONLY assumed if Z3 proves both
        # base case and inductive backedge preservation!
        verified_auto_invs: list[z3.BoolRef] = []
        for phi in header_phis:
            if phi.ty.kind != "int" or phi.ty.bits <= 1:
                continue
            bits = phi.ty.bits
            e_bv = _as_bv(entry_phi_vals[phi.dest], bits)
            h_sym = _as_bv(phi_havoc_syms[phi.dest], bits)

            candidates: list[tuple[z3.BoolRef, z3.BoolRef, str, int | z3.BitVecRef | None]] = [
                # (havoc_pred, base_pred, kind, param)
                (
                    cast(z3.BoolRef, h_sym >= e_bv),
                    cast(z3.BoolRef, e_bv >= e_bv),
                    "lb",
                    None,
                )
            ]
            # Upper-bound candidate `h_sym <= limit` whenever header guard is `h_sym < limit`.
            if (
                havoc_guard.decl().kind() == z3.Z3_OP_SLT
                and havoc_guard.arg(0).eq(h_sym)
                and z3.is_bv(havoc_guard.arg(1))
                and cast(z3.BitVecRef, havoc_guard.arg(1)).size() == bits
            ):
                limit_bv = cast(z3.BitVecRef, havoc_guard.arg(1))
                candidates.append(
                    (
                        cast(z3.BoolRef, h_sym <= limit_bv),
                        cast(z3.BoolRef, e_bv <= limit_bv),
                        "ub",
                        limit_bv,
                    )
                )
            for stride in sorted(detected_strides.get(phi.dest, ())):
                if (stride & (stride - 1)) == 0:
                    mask = z3.BitVecVal(stride - 1, bits)
                    z0 = z3.BitVecVal(0, bits)
                    candidates.append(
                        (
                            cast(z3.BoolRef, ((h_sym - e_bv) & mask) == z0),
                            cast(z3.BoolRef, z3.BoolVal(True)),
                            "stride",
                            stride,
                        )
                    )
                else:
                    sv = z3.BitVecVal(stride, bits)
                    z0 = z3.BitVecVal(0, bits)
                    candidates.append(
                        (
                            cast(z3.BoolRef, z3.SRem(h_sym - e_bv, sv) == z0),
                            cast(z3.BoolRef, z3.BoolVal(True)),
                            "stride",
                            stride,
                        )
                    )

            for cand_havoc, cand_base, cand_kind, cand_param in candidates:
                # Base case MUST hold unconditionally under `entry_pc`!
                if not z3.is_true(cand_base) and not self._check_entails(entry_pc, cand_base):
                    continue

                all_preserved = bool(body_paths_havoc)
                for bpath in body_paths_havoc:
                    if bpath.backedge_from is None:
                        continue
                    next_bv = _as_bv(self._eval_phi(phi, bpath.backedge_from, bpath.end_env), bits)
                    if cand_kind == "lb":
                        cand_next = cast(z3.BoolRef, next_bv >= e_bv)
                    elif cand_kind == "ub":
                        cand_next = cast(z3.BoolRef, next_bv <= cast(z3.BitVecRef, cand_param))
                    else:
                        stride_val = cast(int, cand_param)
                        if (stride_val & (stride_val - 1)) == 0:
                            mask = z3.BitVecVal(stride_val - 1, bits)
                            cand_next = cast(
                                z3.BoolRef, ((next_bv - e_bv) & mask) == z3.BitVecVal(0, bits)
                            )
                        else:
                            sv = z3.BitVecVal(stride_val, bits)
                            cand_next = cast(
                                z3.BoolRef, z3.SRem(next_bv - e_bv, sv) == z3.BitVecVal(0, bits)
                            )
                    if not self._check_entails(
                        [*bpath.path_pc, *verified_auto_invs, cand_havoc], cand_next
                    ):
                        all_preserved = False
                        break
                if all_preserved:
                    verified_auto_invs.append(cand_havoc)

        # 4) Verify explicit `mover.invariant(...)` base case on entry!
        for bpath in body_paths_base:
            if not self._is_sat(bpath.path_pc):
                continue
            for inv_inst, inv_cond, inv_pc in bpath.invariants:
                self._prove_obligation(
                    kind="invariant_entry",
                    fn=fn,
                    loc=inv_inst.loc,
                    detail="loop `mover.invariant(...)` holds on entry",
                    assumptions=inv_pc,
                    goal=inv_cond,
                    named_inputs=bpath.end_env.named_inputs,
                )

        # 5) Verify body obligations + backedge invariant preservation under havoc state!
        for bpath in body_paths_havoc:
            if self.collect_facts:
                for br_term, br_cond, br_pc, br_invs, br_lbl in bpath.branches:
                    br_assumps = [*br_pc, *verified_auto_invs, *br_invs]
                    if self._is_sat(br_assumps):
                        self._observe_branch(br_term, br_cond, br_assumps, loops, br_lbl)
                for mem_inst, mem_env, mem_pc, mem_invs in bpath.mem_ops:
                    mem_assumps = [*mem_pc, *verified_auto_invs, *mem_invs]
                    if self._is_sat(mem_assumps):
                        self._observe_mem_inst(mem_inst, mem_env, mem_assumps)

            assumptions = [*bpath.path_pc, *verified_auto_invs]
            if not self._is_sat(assumptions):
                continue

            # Replay instructions in order on the havoc path so invariant assumptions
            # apply to subsequent `prove` / `call_requires` checks!
            step_pc = list(assumptions)
            for inv_inst, inv_cond, _ in bpath.invariants:
                _ = inv_inst
                step_pc.append(inv_cond)

            for ax in bpath.axioms:
                self._record_axiom(fn, ax)
                step_pc.append(_as_bool(_eval_operand(ax.cond, bpath.end_env, self.fresh)))

            for pr_inst, pr_cond in bpath.proves:
                self._prove_obligation(
                    kind="prove",
                    fn=fn,
                    loc=pr_inst.loc,
                    detail="`mover.prove(...)` inside loop",
                    assumptions=step_pc,
                    goal=pr_cond,
                    named_inputs=bpath.end_env.named_inputs,
                )
                step_pc.append(pr_cond)

            for en_inst, en_cond in bpath.ensures:
                self._prove_obligation(
                    kind="ensures",
                    fn=fn,
                    loc=en_inst.loc,
                    detail="`mover.ensures(...)` inside loop",
                    assumptions=step_pc,
                    goal=en_cond,
                    named_inputs=bpath.end_env.named_inputs,
                )
                step_pc.append(en_cond)

            for call_inst in bpath.calls:
                self._handle_call(fn, call_inst, bpath.end_env, step_pc)

            # Recursively verify any direct nested child loops encountered on this path,
            # inheriting all proven outer-loop facts (`step_pc`)!
            for inner_hdr, inner_pred, inner_env, inner_pc in bpath.inner_loops:
                self._verify_loop(
                    fn=fn,
                    bmap=bmap,
                    loops=loops,
                    relevant=relevant,
                    fn_ipdom=fn_ipdom,
                    loop=loops[inner_hdr],
                    entry_pred=inner_pred,
                    entry_env=inner_env,
                    entry_pc=[*step_pc, *inner_pc],
                    active_loops=active_loops | {loop.header},
                    path_counter=path_counter,
                    continue_after_exit=False,
                )

            # Backedge preservation check for every explicit invariant (if loop continues).
            if bpath.backedge_from is not None and bpath.invariants:
                next_phis: dict[str, Z3Val] = {
                    phi.dest: self._eval_phi(phi, bpath.backedge_from, bpath.end_env)
                    for phi in header_phis
                }
                next_guard, _, _ = eval_header_guard(next_phis)
                if next_guard is not None:
                    next_env = entry_env.copy()
                    for pname, pval in next_phis.items():
                        next_env.values[pname] = pval
                    for inst in header_non_phis:
                        _eval_pure_inst(inst, next_env, self.fresh)
                    next_paths = self._trace_loop_body(
                        bmap=bmap,
                        loops=loops,
                        loop=loop,
                        useful=loop_useful,
                        ipdom=loop_ipdom,
                        start_label=body_entry,
                        prev_label=loop.header,
                        env=next_env,
                        pc=[*step_pc, next_guard],
                    )
                    for npath in next_paths:
                        if not self._is_sat(npath.path_pc):
                            continue
                        for inv_inst, inv_cond, inv_pc in npath.invariants:
                            self._prove_obligation(
                                kind="invariant_step",
                                fn=fn,
                                loc=inv_inst.loc,
                                detail="loop `mover.invariant(...)` preserved by iteration",
                                assumptions=inv_pc,
                                goal=inv_cond,
                                named_inputs=bpath.end_env.named_inputs,
                            )

        # 5b) Soundly promote explicit `invariant(...)` formulas to the loop exit ONLY
        # when Z3 proves they hold unconditionally at the loop header (both on entry
        # without `base_guard` — covering 0 iterations — and on every backedge without
        # `next_guard` — covering the final exiting iteration!).
        verified_exit_invs: list[z3.BoolRef] = []
        if continue_after_exit and exit_target in relevant:
            havoc_inv_clauses: dict[SourceLoc | None, list[z3.BoolRef]] = {}
            base_pc_prefix_len = len(entry_pc) + 1  # [*entry_pc, havoc_guard]
            for bpath in body_paths_havoc:
                for inv_inst, inv_cond, inv_pc in bpath.invariants:
                    extra = inv_pc[base_pc_prefix_len:]
                    clause = (
                        cast(z3.BoolRef, z3.Implies(z3.And(*extra), inv_cond))
                        if extra
                        else inv_cond
                    )
                    havoc_inv_clauses.setdefault(inv_inst.loc, []).append(clause)

            if havoc_inv_clauses:
                uncond_base_paths = self._trace_loop_body(
                    bmap=bmap,
                    loops=loops,
                    loop=loop,
                    useful=loop_useful,
                    ipdom=loop_ipdom,
                    start_label=body_entry,
                    prev_label=loop.header,
                    env=base_env,
                    pc=list(entry_pc),
                )

                def _check_uncond_holds(
                    paths: list[_LoopBodyPath], target_loc: SourceLoc | None
                ) -> bool:
                    found = False
                    for p in paths:
                        if not self._is_sat(p.path_pc):
                            continue
                        for ii, ic, ipc in p.invariants:
                            if ii.loc != target_loc:
                                continue
                            found = True
                            s = z3.Solver()
                            s.set("timeout", min(self.timeout_ms, 500))
                            for a in ipc:
                                s.add(a)
                            s.add(z3.Not(ic))
                            if s.check() != z3.unsat:
                                return False
                    return found

                for inv_loc, clauses in havoc_inv_clauses.items():
                    if not _check_uncond_holds(uncond_base_paths, inv_loc):
                        continue
                    all_backedges_hold = True
                    for bpath in body_paths_havoc:
                        if bpath.backedge_from is None:
                            continue
                        assumptions = [*bpath.path_pc, *verified_auto_invs]
                        if not self._is_sat(assumptions):
                            continue
                        step_pc_u = list(assumptions)
                        for _, ic, _ in bpath.invariants:
                            step_pc_u.append(ic)
                        next_phis_u: dict[str, Z3Val] = {
                            phi.dest: self._eval_phi(phi, bpath.backedge_from, bpath.end_env)
                            for phi in header_phis
                        }
                        next_env_u = entry_env.copy()
                        for pname, pval in next_phis_u.items():
                            next_env_u.values[pname] = pval
                        for inst in header_non_phis:
                            _eval_pure_inst(inst, next_env_u, self.fresh)
                        uncond_next_paths = self._trace_loop_body(
                            bmap=bmap,
                            loops=loops,
                            loop=loop,
                            useful=loop_useful,
                            ipdom=loop_ipdom,
                            start_label=body_entry,
                            prev_label=loop.header,
                            env=next_env_u,
                            pc=step_pc_u,
                        )
                        if not _check_uncond_holds(uncond_next_paths, inv_loc):
                            all_backedges_hold = False
                            break
                    if all_backedges_hold:
                        verified_exit_invs.extend(clauses)

        # 6) Continue verification after loop exit (`Not(havoc_guard)`).
        if continue_after_exit:
            exit_pc = [*entry_pc, *verified_auto_invs, *verified_exit_invs, z3.Not(havoc_guard)]
            if exit_target in relevant and self._is_sat(exit_pc):
                self._exec_block(
                    fn=fn,
                    bmap=bmap,
                    loops=loops,
                    relevant=relevant,
                    fn_ipdom=fn_ipdom,
                    block_label=exit_target,
                    prev_label=loop.header,
                    env=havoc_env,
                    pc=exit_pc,
                    active_loops=active_loops | {loop.header},
                    path_counter=path_counter,
                )

    def _loop_useful_blocks(
        self,
        bmap: dict[str, BasicBlock],
        loops: dict[str, _NaturalLoop],
        loop: _NaturalLoop,
    ) -> set[str]:
        """Return loop blocks that can reach the backedge, a child loop, or an obligation."""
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
                    csum = self._summaries.get(inst.callee)
                    if csum is not None and csum.requires_formulas:
                        seeds.add(lbl)
            for succ in _cfg_succs(blk):
                if succ in preds_in:
                    preds_in[succ].append(lbl)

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
        loop: _NaturalLoop,
        branch_blk: str,
        join_blk: str,
    ) -> bool:
        """Return True iff every block strictly between `branch_blk` and `join_blk`
        inside `loop.body` is free of contracts, user calls, child loops, and exits,
        and `join_blk` has no phis depending on the skipped region.
        """
        blk = bmap[branch_blk]
        visited: set[str] = set()
        has_any_call = False
        stack = [s for s in _cfg_succs(blk) if s != join_blk]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            if cur == loop.header or cur not in loop.body or cur in loop.child_headers:
                return False
            visited.add(cur)
            cblk = bmap.get(cur)
            if cblk is None:
                return False
            for inst in cblk.instructions:
                if isinstance(inst, (ContractInst, PtrContractInst)):
                    return False
                if isinstance(inst, CallInst):
                    has_any_call = True
                    if inst.callee in self._summaries:
                        return False
            succs = _cfg_succs(cblk)
            if not succs:
                return False
            for s in succs:
                if s != join_blk:
                    stack.append(s)
        # When collecting Phase 2 IR lowering facts, keep small call-free user `if`
        # diamonds (e.g. `if idx >= 0 and idx < cap: load/store`) uncollapsed so we
        # can prove constant branches and memory alignments inside them.
        if self.collect_facts and not has_any_call and len(visited) <= 4:
            return False
        # Ensure `join_blk` does not need concrete incoming values from skipped blocks.
        jblk = bmap.get(join_blk)
        if jblk is None:
            return False
        return all(not isinstance(inst, PhiInst) for inst in jblk.instructions)

    def _trace_loop_body(
        self,
        *,
        bmap: dict[str, BasicBlock],
        loops: dict[str, _NaturalLoop],
        loop: _NaturalLoop,
        useful: set[str],
        ipdom: dict[str, str],
        start_label: str,
        prev_label: str,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
    ) -> list[_LoopBodyPath]:
        results: list[_LoopBodyPath] = []
        self._trace_loop_body_rec(
            bmap=bmap,
            loops=loops,
            loop=loop,
            useful=useful,
            ipdom=ipdom,
            block_label=start_label,
            prev_label=prev_label,
            env=env,
            pc=pc,
            invariants=[],
            proves=[],
            ensures=[],
            axioms=[],
            calls=[],
            inner_loops=[],
            mem_ops=[],
            branches=[],
            out=results,
            depth=0,
        )
        return results

    def _trace_loop_body_rec(
        self,
        *,
        bmap: dict[str, BasicBlock],
        loops: dict[str, _NaturalLoop],
        loop: _NaturalLoop,
        useful: set[str],
        ipdom: dict[str, str],
        block_label: str,
        prev_label: str,
        env: _SymbolicEnv,
        pc: list[z3.BoolRef],
        invariants: list[tuple[ContractInst, z3.BoolRef, list[z3.BoolRef]]],
        proves: list[tuple[ContractInst, z3.BoolRef]],
        ensures: list[tuple[ContractInst, z3.BoolRef]],
        axioms: list[ContractInst],
        calls: list[CallInst],
        inner_loops: list[tuple[str, str, _SymbolicEnv, list[z3.BoolRef]]],
        mem_ops: list[tuple[UnknownInst, _SymbolicEnv, list[z3.BoolRef], list[z3.BoolRef]]],
        branches: list[tuple[CondBrTerm, z3.BoolRef, list[z3.BoolRef], list[z3.BoolRef], str]],
        out: list[_LoopBodyPath],
        depth: int,
    ) -> None:
        if depth > 32 or len(out) > 64:
            self._fn_facts_truncated = True
            return
        if block_label not in bmap or block_label not in useful:
            return

        # If we reach a direct nested child loop header, record it for recursive
        # verification, havoc its loop-carried phis, and continue from its exit block!
        if block_label in loop.child_headers and block_label in loops:
            inner = loops[block_label]
            inner_hdr_blk = bmap[inner.header]
            next_inner_loops = [
                *inner_loops,
                (inner.header, prev_label, env.copy(), list(pc)),
            ]
            after_env = env.copy()
            for inst in inner_hdr_blk.instructions:
                if isinstance(inst, PhiInst):
                    after_env.values[inst.dest] = self.fresh.for_type(
                        inst.ty, tag=f"inner_{inst.dest.lstrip('%')}"
                    )
            term = inner_hdr_blk.terminator
            inner_exit: str | None = None
            if isinstance(term, CondBrTerm):
                if term.true_target not in inner.body:
                    inner_exit = term.true_target
                elif term.false_target not in inner.body:
                    inner_exit = term.false_target
            if inner_exit is not None and inner_exit in loop.body:
                self._trace_loop_body_rec(
                    bmap=bmap,
                    loops=loops,
                    loop=loop,
                    useful=useful,
                    ipdom=ipdom,
                    block_label=inner_exit,
                    prev_label=inner.header,
                    env=after_env,
                    pc=pc,
                    invariants=invariants,
                    proves=proves,
                    ensures=ensures,
                    axioms=axioms,
                    calls=calls,
                    inner_loops=next_inner_loops,
                    mem_ops=mem_ops,
                    branches=branches,
                    out=out,
                    depth=depth + 1,
                )
            else:
                out.append(
                    _LoopBodyPath(
                        backedge_from=None,
                        end_env=after_env,
                        path_pc=pc,
                        invariants=invariants,
                        proves=proves,
                        ensures=ensures,
                        axioms=axioms,
                        calls=calls,
                        inner_loops=next_inner_loops,
                        mem_ops=mem_ops,
                        branches=branches,
                    )
                )
            return

        blk = bmap[block_label]
        cur_env = env.copy()
        cur_pc = list(pc)
        cur_invs = list(invariants)
        cur_proves = list(proves)
        cur_ens = list(ensures)
        cur_axioms = list(axioms)
        cur_calls = list(calls)
        cur_inner = list(inner_loops)
        cur_mem_ops = list(mem_ops)
        cur_branches = list(branches)

        for inst in blk.instructions:
            if isinstance(inst, PhiInst):
                cur_env.values[inst.dest] = self._eval_phi(inst, prev_label, env)
            elif isinstance(inst, ContractInst):
                cond_b = _as_bool(_eval_operand(inst.cond, cur_env, self.fresh))
                if inst.kind == "invariant":
                    cur_invs.append((inst, cond_b, list(cur_pc)))
                elif inst.kind == "prove":
                    cur_proves.append((inst, cond_b))
                elif inst.kind == "ensures":
                    cur_ens.append((inst, cond_b))
                elif inst.kind == "axiom":
                    cur_axioms.append(inst)
                    cur_pc.append(cond_b)
                elif inst.kind == "requires":
                    cur_pc.append(cond_b)
            elif isinstance(inst, PtrContractInst):
                role = _ptr_contract_role(inst.kind)
                cond_b = _ptr_contract_formula(inst, cur_env, self.fresh)
                if role == "prove":
                    cur_proves.append(
                        (
                            ContractInst(kind="prove", cond=inst.ptr_a, loc=inst.loc),
                            cond_b,
                        )
                    )
                elif role == "axiom":
                    cur_axioms.append(
                        ContractInst(
                            kind="axiom",
                            cond=inst.ptr_a,
                            reason=inst.reason,
                            loc=inst.loc,
                        )
                    )
                    cur_pc.append(cond_b)
                elif role == "requires":
                    cur_pc.append(cond_b)
            elif isinstance(inst, CallInst):
                cur_calls.append(inst)
                if inst.dest is not None:
                    if not inst.args and inst.callee.startswith(
                        (
                            "llvm.nvvm.read.ptx.sreg.",
                            "llvm.amdgcn.workitem.id.",
                            "llvm.amdgcn.workgroup.id.",
                        )
                    ):
                        sreg_key = f"__gpu_sreg__:{inst.callee}"
                        cached = cur_env.values.get(sreg_key)
                        if cached is None:
                            short = inst.callee.rsplit(".sreg.", 1)[-1].rsplit(".amdgcn.", 1)[-1]
                            cached = self.fresh.for_type(inst.ret_ty, tag=short.replace(".", "_"))
                            cur_env.values[sreg_key] = cached
                            cur_env.named_inputs[short] = cached
                        cur_env.values[inst.dest] = cached
                    else:
                        cur_env.values[inst.dest] = self.fresh.for_type(inst.ret_ty, tag="lcall")
            else:
                if (
                    self.collect_facts
                    and self._fn_has_align_contracts
                    and isinstance(inst, UnknownInst)
                    and inst.ir_line > 0
                    and _parse_load_store_ptr(inst.raw) is not None
                ):
                    cur_mem_ops.append(
                        (
                            inst,
                            cur_env.copy(),
                            list(cur_pc),
                            [ic for _, ic, _ in cur_invs],
                        )
                    )
                _eval_pure_inst(inst, cur_env, self.fresh)

        term = blk.terminator
        if isinstance(term, BrTerm):
            if term.target == loop.header:
                out.append(
                    _LoopBodyPath(
                        backedge_from=block_label,
                        end_env=cur_env,
                        path_pc=cur_pc,
                        invariants=cur_invs,
                        proves=cur_proves,
                        ensures=cur_ens,
                        axioms=cur_axioms,
                        calls=cur_calls,
                        inner_loops=cur_inner,
                        mem_ops=cur_mem_ops,
                        branches=cur_branches,
                    )
                )
            elif term.target in loop.body:
                self._trace_loop_body_rec(
                    bmap=bmap,
                    loops=loops,
                    loop=loop,
                    useful=useful,
                    ipdom=ipdom,
                    block_label=term.target,
                    prev_label=block_label,
                    env=cur_env,
                    pc=cur_pc,
                    invariants=cur_invs,
                    proves=cur_proves,
                    ensures=cur_ens,
                    axioms=cur_axioms,
                    calls=cur_calls,
                    inner_loops=cur_inner,
                    mem_ops=cur_mem_ops,
                    branches=cur_branches,
                    out=out,
                    depth=depth + 1,
                )
            else:
                out.append(
                    _LoopBodyPath(
                        backedge_from=None,
                        end_env=cur_env,
                        path_pc=cur_pc,
                        invariants=cur_invs,
                        proves=cur_proves,
                        ensures=cur_ens,
                        axioms=cur_axioms,
                        calls=cur_calls,
                        inner_loops=cur_inner,
                        mem_ops=cur_mem_ops,
                        branches=cur_branches,
                    )
                )
        elif isinstance(term, CondBrTerm):
            c = _as_bool(_eval_operand(term.cond, cur_env, self.fresh))
            if self.collect_facts and self._fn_has_any_contracts and term.ir_line > 0:
                cur_branches.append(
                    (
                        term,
                        c,
                        list(cur_pc),
                        [ic for _, ic, _ in cur_invs],
                        block_label,
                    )
                )

            # Soundly collapse obligation-free boilerplate diamonds (such as inlined
            # `Span.__getitem__` bounds-error formatters) directly to their join block!
            join = ipdom.get(block_label)
            if join is not None and self._can_collapse_diamond(bmap, loop, block_label, join):
                self._trace_loop_body_rec(
                    bmap=bmap,
                    loops=loops,
                    loop=loop,
                    useful=useful,
                    ipdom=ipdom,
                    block_label=join,
                    prev_label=block_label,
                    env=cur_env,
                    pc=cur_pc,
                    invariants=cur_invs,
                    proves=cur_proves,
                    ensures=cur_ens,
                    axioms=cur_axioms,
                    calls=cur_calls,
                    inner_loops=cur_inner,
                    mem_ops=cur_mem_ops,
                    branches=cur_branches,
                    out=out,
                    depth=depth + 1,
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
                            invariants=cur_invs,
                            proves=cur_proves,
                            ensures=cur_ens,
                            axioms=cur_axioms,
                            calls=cur_calls,
                            inner_loops=cur_inner,
                            mem_ops=cur_mem_ops,
                            branches=cur_branches,
                        )
                    )
                elif tgt in loop.body and tgt in useful:
                    self._trace_loop_body_rec(
                        bmap=bmap,
                        loops=loops,
                        loop=loop,
                        useful=useful,
                        ipdom=ipdom,
                        block_label=tgt,
                        prev_label=block_label,
                        env=cur_env,
                        pc=next_pc,
                        invariants=cur_invs,
                        proves=cur_proves,
                        ensures=cur_ens,
                        axioms=cur_axioms,
                        calls=cur_calls,
                        inner_loops=cur_inner,
                        mem_ops=cur_mem_ops,
                        branches=cur_branches,
                        out=out,
                        depth=depth + 1,
                    )
                else:
                    out.append(
                        _LoopBodyPath(
                            backedge_from=None,
                            end_env=cur_env,
                            path_pc=next_pc,
                            invariants=cur_invs,
                            proves=cur_proves,
                            ensures=cur_ens,
                            axioms=cur_axioms,
                            calls=cur_calls,
                            inner_loops=cur_inner,
                            mem_ops=cur_mem_ops,
                            branches=cur_branches,
                        )
                    )
        else:
            out.append(
                _LoopBodyPath(
                    backedge_from=None,
                    end_env=cur_env,
                    path_pc=cur_pc,
                    invariants=cur_invs,
                    proves=cur_proves,
                    ensures=cur_ens,
                    axioms=cur_axioms,
                    calls=cur_calls,
                    inner_loops=cur_inner,
                    mem_ops=cur_mem_ops,
                    branches=cur_branches,
                )
            )


@dataclass
class _LoopBodyPath:
    backedge_from: str | None
    end_env: _SymbolicEnv
    path_pc: list[z3.BoolRef]
    invariants: list[tuple[ContractInst, z3.BoolRef, list[z3.BoolRef]]]
    proves: list[tuple[ContractInst, z3.BoolRef]]
    ensures: list[tuple[ContractInst, z3.BoolRef]]
    axioms: list[ContractInst]
    calls: list[CallInst]
    inner_loops: list[tuple[str, str, _SymbolicEnv, list[z3.BoolRef]]] = field(default_factory=list)
    mem_ops: list[tuple[UnknownInst, _SymbolicEnv, list[z3.BoolRef], list[z3.BoolRef]]] = field(
        default_factory=list
    )
    branches: list[tuple[CondBrTerm, z3.BoolRef, list[z3.BoolRef], list[z3.BoolRef], str]] = field(
        default_factory=list
    )


def verify_module(
    module: VIRModule,
    *,
    timeout_ms: int = 5000,
    max_paths: int = 128,
    collect_facts: bool = False,
) -> VerificationReport:
    """Verify all user-defined functions in `module` and return a `VerificationReport`."""
    return ModuleVerifier(
        module,
        timeout_ms=timeout_ms,
        max_paths=max_paths,
        collect_facts=collect_facts,
    ).verify()
