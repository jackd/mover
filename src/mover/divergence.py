"""Static GPU warp-divergence analysis for detecting divergent `assume` hazards.

On GPU backends (NVPTX / AMDGPU), emitting `@llvm.assume` on a thread-divergent
condition or inside a divergent branch can interfere with `StructurizeCFG` and
uniformity analyses (see docs/research/01-landscape-and-design.md).

This pass performs conservative forward SSA taint propagation from:
  - Explicit `mover.mark_divergent(v)` / `gpu_launch_bounds(...)` markers, and
  - Hardware thread-ID intrinsics (`llvm.nvvm.read.ptx.sreg.tid.*`,
    `llvm.amdgcn.workitem.id.*`),
plus control-dependence propagation from divergent `CondBrTerm` branches up to
their immediate post-dominator (`ipdom`).
"""

from __future__ import annotations

from dataclasses import dataclass

from mover.vir import (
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
    IntrinsicInst,
    Operand,
    PhiInst,
    PtrContractInst,
    SelectInst,
    SourceLoc,
    VIRFunction,
)

_GPU_DIVERGENT_INTRINSIC_PREFIXES = (
    "llvm.nvvm.read.ptx.sreg.tid.",
    "llvm.amdgcn.workitem.id.",
)


@dataclass(frozen=True)
class DivergenceWarning:
    function: str
    loc: SourceLoc | None
    kind: str
    reason: str
    code: str = "DIVERGENT_ASSUME"


VerificationWarning = DivergenceWarning


def _op_is_divergent(op: Operand | None, div_vars: set[str]) -> bool:
    return op is not None and op.var is not None and op.var in div_vars


def _cfg_succs_local(term: object) -> list[str]:
    if isinstance(term, BrTerm):
        return [term.target]
    if isinstance(term, CondBrTerm):
        return [term.true_target, term.false_target]
    return []


def _compute_fn_ipdom(fn: VIRFunction) -> dict[str, str]:
    bmap = fn.block_map()
    nodes = [b.label for b in fn.blocks]
    node_set = set(nodes)
    if not nodes:
        return {}
    exit_s = "__EXIT__"
    succs: dict[str, list[str]] = {lbl: [] for lbl in nodes}
    for lbl in nodes:
        raw = _cfg_succs_local(bmap[lbl].terminator)
        if not raw:
            succs[lbl].append(exit_s)
        else:
            for s in raw:
                succs[lbl].append(s if s in node_set else exit_s)

    all_n = node_set | {exit_s}
    pdom: dict[str, set[str]] = {lbl: set(all_n) for lbl in nodes}
    pdom[exit_s] = {exit_s}
    changed = True
    while changed:
        changed = False
        for lbl in reversed(nodes):
            inter = set.intersection(*(pdom[s] for s in succs[lbl]))
            new_p = inter | {lbl}
            if new_p != pdom[lbl]:
                pdom[lbl] = new_p
                changed = True

    ipdom: dict[str, str] = {}
    for lbl in nodes:
        strict = pdom[lbl] - {lbl, exit_s}
        if strict:
            ipdom[lbl] = max(strict, key=lambda c: len(pdom[c]))
    return ipdom


def _collect_divergent_contracts(
    fn: VIRFunction,
) -> list[tuple[ContractInst | PtrContractInst, DivergenceWarning]]:
    """Return `(inst, warning)` for every warp-divergent assume-emitting contract in `fn`."""
    if not fn.blocks:
        return []

    div_vars: set[str] = set()
    bmap = fn.block_map()

    # 1) Seed divergent SSA variables from markers & GPU thread-ID intrinsics.
    for blk in fn.blocks:
        for inst in blk.instructions:
            if isinstance(inst, DivergentMarkInst) and inst.val.var is not None:
                div_vars.add(inst.val.var)
            elif (
                isinstance(inst, CallInst)
                and inst.dest is not None
                and inst.callee.startswith(_GPU_DIVERGENT_INTRINSIC_PREFIXES)
            ):
                div_vars.add(inst.dest)

    if not div_vars:
        return []

    # 2) Fixed-point SSA data-dependence propagation.
    changed = True
    while changed:
        changed = False
        for blk in fn.blocks:
            for inst in blk.instructions:
                dest: str | None = None
                is_div = False
                if isinstance(inst, (BinOpInst, ICmpInst)):
                    dest = inst.dest
                    is_div = _op_is_divergent(inst.lhs, div_vars) or _op_is_divergent(
                        inst.rhs, div_vars
                    )
                elif isinstance(inst, SelectInst):
                    dest = inst.dest
                    is_div = (
                        _op_is_divergent(inst.cond, div_vars)
                        or _op_is_divergent(inst.true_val, div_vars)
                        or _op_is_divergent(inst.false_val, div_vars)
                    )
                elif isinstance(inst, CastInst):
                    dest = inst.dest
                    is_div = _op_is_divergent(inst.val, div_vars)
                elif isinstance(inst, ExtractValueInst):
                    dest = inst.dest
                    is_div = _op_is_divergent(inst.agg, div_vars)
                elif isinstance(inst, InsertValueInst):
                    dest = inst.dest
                    is_div = _op_is_divergent(inst.agg, div_vars) or _op_is_divergent(
                        inst.val, div_vars
                    )
                elif isinstance(inst, GepInst):
                    dest = inst.dest
                    is_div = _op_is_divergent(inst.base, div_vars) or _op_is_divergent(
                        inst.index, div_vars
                    )
                elif isinstance(inst, IntrinsicInst):
                    dest = inst.dest
                    is_div = any(_op_is_divergent(a, div_vars) for a in inst.args)
                elif isinstance(inst, PhiInst):
                    dest = inst.dest
                    is_div = any(_op_is_divergent(op, div_vars) for op, _ in inst.incoming)

                if dest is not None and is_div and dest not in div_vars:
                    div_vars.add(dest)
                    changed = True

    # 3) Control-dependence: any block strictly between a divergent CondBr and its ipdom
    # executes under divergent warp control flow.
    ipdom = _compute_fn_ipdom(fn)
    div_blocks: set[str] = set()
    for blk in fn.blocks:
        term = blk.terminator
        if isinstance(term, CondBrTerm) and _op_is_divergent(term.cond, div_vars):
            join = ipdom.get(blk.label)
            stack = [term.true_target, term.false_target]
            visited: set[str] = set()
            while stack:
                cur = stack.pop()
                if cur == join or cur in visited or cur not in bmap:
                    continue
                visited.add(cur)
                div_blocks.add(cur)
                for s in _cfg_succs_local(bmap[cur].terminator):
                    stack.append(s)

    # 4) Flag any contract marker that emits an `assume` on a divergent condition or inside
    # a divergent block (skip `gpu_launch_bounds`'s own hardware axiom).
    matches: list[tuple[ContractInst | PtrContractInst, DivergenceWarning]] = []
    for blk in fn.blocks:
        in_div_blk = blk.label in div_blocks
        for inst in blk.instructions:
            if isinstance(inst, ContractInst):
                if inst.kind == "axiom" and inst.reason.startswith("GPU hardware guarantees"):
                    continue
                cond_div = _op_is_divergent(inst.cond, div_vars)
                if in_div_blk or cond_div:
                    why = (
                        "inside a warp-divergent branch"
                        if in_div_blk
                        else "depends on a warp-divergent thread value"
                    )
                    matches.append(
                        (
                            inst,
                            DivergenceWarning(
                                function=fn.display_name,
                                loc=inst.loc,
                                kind=inst.kind,
                                reason=(
                                    f"`mover.{inst.kind}` {why}; consider hoisting to a "
                                    "warp-uniform condition for GPU targets"
                                ),
                            ),
                        )
                    )
            elif isinstance(inst, PtrContractInst):
                if inst.kind in ("requires_disjoint_slices", "prove_disjoint_slices"):
                    continue  # Does not emit llvm.assume
                ptr_div = _op_is_divergent(inst.ptr_a, div_vars) or _op_is_divergent(
                    inst.ptr_b, div_vars
                )
                if in_div_blk or ptr_div:
                    why = (
                        "inside a warp-divergent branch"
                        if in_div_blk
                        else "depends on a warp-divergent pointer"
                    )
                    matches.append(
                        (
                            inst,
                            DivergenceWarning(
                                function=fn.display_name,
                                loc=inst.loc,
                                kind=inst.kind,
                                reason=(
                                    f"`mover.{inst.kind}` {why}; prefer warp-uniform "
                                    "alignment/disjointness hints on GPU targets"
                                ),
                            ),
                        )
                    )
    return matches


def analyze_divergent_assumes(fn: VIRFunction) -> list[DivergenceWarning]:
    """Return warnings for any `assume`-emitting contract in `fn` that is warp-divergent."""
    warnings: list[DivergenceWarning] = []
    seen: set[tuple[SourceLoc | None, str]] = set()
    for inst, w in _collect_divergent_contracts(fn):
        key = (inst.loc, inst.kind)
        if key not in seen:
            seen.add(key)
            warnings.append(w)
    return warnings


def find_divergent_contract_lines(fn: VIRFunction) -> set[int]:
    """Return 1-indexed IR line numbers of warp-divergent contract markers in `fn`."""
    return {inst.ir_line for inst, _ in _collect_divergent_contracts(fn) if inst.ir_line > 0}
