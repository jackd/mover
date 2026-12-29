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

import re
from dataclasses import dataclass

from mover.llvm_parser import normalize_local_ssa_name
from mover.vir import (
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
    FPUnaryInst,
    GepInst,
    ICmpInst,
    InsertValueInst,
    IntrinsicInst,
    Operand,
    PhiInst,
    PtrContractInst,
    SelectInst,
    SourceLoc,
    UnknownInst,
    VIRFunction,
)

_GPU_DIVERGENT_INTRINSIC_PREFIXES = (
    "llvm.nvvm.read.ptx.sreg.tid.",
    "llvm.nvvm.read.ptx.sreg.laneid",
    "llvm.amdgcn.workitem.id.",
)

_GPU_CTA_BARRIER_INTRINSIC_PREFIXES = (
    "llvm.nvvm.barrier.",
    "llvm.nvvm.barrier0",
    "llvm.nvvm.barrier",
    "llvm.nvvm.bar.sync",
    "llvm.amdgcn.s.barrier",
)

_GPU_WARP_BARRIER_INTRINSIC_PREFIXES = (
    "llvm.nvvm.bar.warp.sync",
    "llvm.nvvm.barrier.warp.sync",
    "llvm.amdgcn.wave.barrier",
)

_INLINE_ASM_BARRIER_RE = re.compile(
    r'\basm\b[^"]*"[^"]*\b('
    r"bar\.warp\.sync|barrier\.warp\.sync|"
    r"barrier\.cta\.sync|barrier\.cta\.arrive|"
    r"bar\.sync|bar\.arrive|barrier\.sync|barrier\.arrive|"
    r"s_barrier"
    r")\b"
)
_INLINE_ASM_FULL_CTA_SYNC_RE = re.compile(r'\basm\b[^"]*"([^"]*)"')
_PTX_CTA_SYNC_STMT_RE = re.compile(
    r"^\s*(?:bar\.sync|barrier\.sync|barrier\.cta\.sync(?:\.aligned)?)\s+([^;,]+)\s*$"
)
_SSA_VAR_RE = re.compile(r'%(?:"[^"]*"|[A-Za-z0-9_.$-]+)')
_LOAD_SRC_PTR_RE = re.compile(
    r"\bload\b[^,]*,\s*ptr(?:\s+addrspace\(\d+\))?\s+(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))"
)
_STORE_DST_PTR_RE = re.compile(
    r"\bstore\b(.*),\s*ptr(?:\s+addrspace\(\d+\))?\s+(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))"
)


@dataclass(frozen=True)
class DivergenceWarning:
    function: str
    loc: SourceLoc | None
    kind: str
    reason: str
    code: str = "DIVERGENT_ASSUME"


@dataclass(frozen=True)
class DivergentBarrierError:
    function: str
    loc: SourceLoc | None
    barrier: str
    reason: str
    code: str = "DIVERGENT_BARRIER"


VerificationWarning = DivergenceWarning


def _op_is_divergent(op: Operand | None, div_vars: set[str]) -> bool:
    return op is not None and op.var is not None and op.var in div_vars


def _cfg_succs_local(term: object, dead_blocks: set[str] | None = None) -> list[str]:
    if isinstance(term, BrTerm):
        return [term.target]
    if isinstance(term, CondBrTerm):
        if dead_blocks:
            t_dead = term.true_target in dead_blocks
            f_dead = term.false_target in dead_blocks
            if t_dead and not f_dead:
                return [term.false_target]
            if f_dead and not t_dead:
                return [term.true_target]
        return [term.true_target, term.false_target]
    return []


def _compute_fn_ipdom(fn: VIRFunction, dead_blocks: set[str] | None = None) -> dict[str, str]:
    bmap = fn.block_map()
    nodes = [b.label for b in fn.blocks]
    node_set = set(nodes)
    if not nodes:
        return {}
    exit_s = "__EXIT__"
    succs: dict[str, list[str]] = {lbl: [] for lbl in nodes}
    for lbl in nodes:
        raw = _cfg_succs_local(bmap[lbl].terminator, dead_blocks)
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


def _compute_linear_tid_vars(
    fn: VIRFunction, cta_div_vars: set[str], warp_size: int = 32
) -> tuple[set[str], set[str]]:
    """Return `(linear_tid, nonneg_linear_tid)` SSA vars congruent to `tid.x (mod warp_size)`.

    For any `v` in `linear_tid` (`tid.x + warp_size * U` where `U` is CTA-uniform),
    `v udiv (k * warp_size)` and `v >> log2(warp_size)` are mathematically warp-uniform.
    Signed `v sdiv (k * warp_size)` is only warp-uniform when `v` is guaranteed non-negative
    (`v in nonneg_linear_tid`), because LLVM `sdiv` truncates toward zero.
    """
    linear_tid: set[str] = set()
    nonneg_linear_tid: set[str] = set()
    mult_of_warp: set[str] = set()

    def _is_cta_uniform(op: Operand) -> bool:
        return not _op_is_divergent(op, cta_div_vars)

    def _is_mult_of_warp(op: Operand) -> bool:
        if op.const_int is not None:
            return op.const_int % warp_size == 0
        return op.var is not None and op.var in mult_of_warp

    def _is_nonneg_warp_const(op: Operand) -> bool:
        return (
            op.const_int is not None
            and 0 <= op.const_int < (1 << 30)
            and op.const_int % warp_size == 0
        )

    for blk in fn.blocks:
        for inst in blk.instructions:
            if (
                isinstance(inst, CallInst)
                and inst.dest is not None
                and inst.callee in ("llvm.nvvm.read.ptx.sreg.tid.x", "llvm.amdgcn.workitem.id.x")
            ):
                linear_tid.add(inst.dest)
                nonneg_linear_tid.add(inst.dest)

    if not linear_tid:
        return set(), set()

    shift_min = warp_size.bit_length() - 1
    changed = True
    while changed:
        changed = False
        for blk in fn.blocks:
            for inst in blk.instructions:
                if isinstance(inst, CastInst) and inst.op in ("zext", "sext"):
                    if inst.val.var in linear_tid:
                        if inst.dest not in linear_tid:
                            linear_tid.add(inst.dest)
                            changed = True
                        if (
                            (
                                inst.op == "zext"
                                and inst.dst_ty.kind == "int"
                                and inst.src_ty.kind == "int"
                                and inst.dst_ty.bits > inst.src_ty.bits
                            )
                            or inst.val.var in nonneg_linear_tid
                        ) and inst.dest not in nonneg_linear_tid:
                            nonneg_linear_tid.add(inst.dest)
                            changed = True
                    if inst.val.var in mult_of_warp and inst.dest not in mult_of_warp:
                        mult_of_warp.add(inst.dest)
                        changed = True
                elif isinstance(inst, BinOpInst):
                    if (
                        inst.op == "mul"
                        and _is_cta_uniform(inst.lhs)
                        and _is_cta_uniform(inst.rhs)
                        and (_is_mult_of_warp(inst.lhs) or _is_mult_of_warp(inst.rhs))
                    ) or (
                        inst.op == "shl"
                        and _is_cta_uniform(inst.lhs)
                        and _is_cta_uniform(inst.rhs)
                        and inst.rhs.const_int is not None
                        and inst.rhs.const_int >= shift_min
                    ):
                        if inst.dest not in mult_of_warp:
                            mult_of_warp.add(inst.dest)
                            changed = True
                    elif inst.op == "add":
                        if (inst.lhs.var in linear_tid and _is_mult_of_warp(inst.rhs)) or (
                            inst.rhs.var in linear_tid and _is_mult_of_warp(inst.lhs)
                        ):
                            if inst.dest not in linear_tid:
                                linear_tid.add(inst.dest)
                                changed = True
                            if (
                                (
                                    inst.lhs.var in nonneg_linear_tid
                                    and _is_nonneg_warp_const(inst.rhs)
                                )
                                or (
                                    inst.rhs.var in nonneg_linear_tid
                                    and _is_nonneg_warp_const(inst.lhs)
                                )
                            ) and inst.dest not in nonneg_linear_tid:
                                nonneg_linear_tid.add(inst.dest)
                                changed = True
                        elif (
                            _is_mult_of_warp(inst.lhs)
                            and _is_mult_of_warp(inst.rhs)
                            and inst.dest not in mult_of_warp
                        ):
                            mult_of_warp.add(inst.dest)
                            changed = True
    return linear_tid, nonneg_linear_tid


def _compute_known_zero_vars(fn: VIRFunction) -> set[str]:
    """Return SSA vars proven identically zero on all lanes (e.g. floor-div fixup on `zext tid`)."""
    nonneg_i64: set[str] = set()
    zero_vars: set[str] = set()

    def _is_nonneg_i64_const(op: Operand) -> bool:
        return op.const_int is not None and 0 <= op.const_int < (1 << 63)

    def _is_known_zero(op: Operand) -> bool:
        return op.const_int == 0 or (op.var is not None and op.var in zero_vars)

    changed = True
    while changed:
        changed = False
        for blk in fn.blocks:
            for inst in blk.instructions:
                if (
                    isinstance(inst, CastInst)
                    and inst.op == "zext"
                    and inst.dst_ty.kind == "int"
                    and inst.dst_ty.bits == 64
                    and inst.src_ty.kind == "int"
                    and inst.src_ty.bits < 64
                    and inst.dest not in nonneg_i64
                ):
                    nonneg_i64.add(inst.dest)
                    changed = True
                elif isinstance(inst, BinOpInst) and inst.ty.kind == "int" and inst.ty.bits == 64:
                    if inst.op == "xor":
                        lhs_nn = inst.lhs.var in nonneg_i64 or _is_nonneg_i64_const(inst.lhs)
                        rhs_nn = inst.rhs.var in nonneg_i64 or _is_nonneg_i64_const(inst.rhs)
                        if lhs_nn and rhs_nn and inst.dest not in nonneg_i64:
                            nonneg_i64.add(inst.dest)
                            changed = True
                    elif inst.op == "and":
                        lhs_nn = inst.lhs.var in nonneg_i64 or _is_nonneg_i64_const(inst.lhs)
                        rhs_nn = inst.rhs.var in nonneg_i64 or _is_nonneg_i64_const(inst.rhs)
                        if (lhs_nn or rhs_nn) and inst.dest not in nonneg_i64:
                            nonneg_i64.add(inst.dest)
                            changed = True
                    elif (
                        inst.op in ("ashr", "lshr")
                        and inst.lhs.var in nonneg_i64
                        and inst.rhs.const_int == 63
                        and inst.dest not in zero_vars
                    ):
                        zero_vars.add(inst.dest)
                        changed = True
                elif (
                    isinstance(inst, SelectInst)
                    and _is_known_zero(inst.true_val)
                    and _is_known_zero(inst.false_val)
                    and inst.dest not in zero_vars
                ):
                    zero_vars.add(inst.dest)
                    changed = True
    return zero_vars


def _is_warp_uniform_sanitizer(
    inst: object,
    linear_tid_vars: set[str],
    nonneg_linear_tid_vars: set[str],
    warp_size: int = 32,
) -> bool:
    """Return True if `inst` maps a linear thread ID to a warp-uniform value (e.g. `tid // 32`)."""
    if not linear_tid_vars:
        return False
    shift_min = warp_size.bit_length() - 1
    if isinstance(inst, BinOpInst):
        if inst.rhs.const_int is None:
            return False
        if inst.op == "udiv":
            if inst.lhs.var not in linear_tid_vars:
                return False
            c = inst.rhs.const_int
            return c >= warp_size and c % warp_size == 0
        if inst.op == "sdiv":
            if inst.lhs.var not in nonneg_linear_tid_vars:
                return False
            c = inst.rhs.const_int
            return c >= warp_size and c % warp_size == 0
        if inst.op in ("lshr", "ashr"):
            if inst.lhs.var not in linear_tid_vars:
                return False
            return inst.rhs.const_int >= shift_min
    return False


def _has_warp_aligned_block_dim_x(
    fn: VIRFunction,
    cta_div_blocks: set[str],
    warp_size: int = 32,
    dead_blocks: set[str] | None = None,
) -> bool:
    """Return True if a CTA-uniform `requires`/`axiom` guarantees `block_dim.x % warp_size == 0`.

    Under CUDA/AMDGPU hardware warp linearization `L = tid.x + bdim.x * (tid.y + bdim.y * tid.z)`,
    when `warp_size | bdim.x`, every warp has constant `(tid.y, tid.z)` (warp-uniform, though still
    CTA-divergent).
    """
    ntid_x_vars: set[str] = set()
    defs: dict[str, object] = {}
    for blk in fn.blocks:
        for inst in blk.instructions:
            dest = getattr(inst, "dest", None)
            if isinstance(dest, str):
                defs[dest] = inst
            if (
                isinstance(inst, CallInst)
                and inst.dest is not None
                and inst.callee
                in ("llvm.nvvm.read.ptx.sreg.ntid.x", "llvm.amdgcn.workgroup.size.x")
            ):
                ntid_x_vars.add(inst.dest)

    if not ntid_x_vars:
        return False

    changed = True
    while changed:
        changed = False
        for blk in fn.blocks:
            for inst in blk.instructions:
                if (
                    isinstance(inst, CastInst)
                    and inst.op in ("zext", "sext")
                    and inst.val.var in ntid_x_vars
                    and inst.dest not in ntid_x_vars
                ):
                    ntid_x_vars.add(inst.dest)
                    changed = True

    assumed_conds: list[str] = []
    bmap = fn.block_map()
    ipdom = _compute_fn_ipdom(fn, dead_blocks)
    seen_pdom: set[str] = set()
    cur_lbl: str | None = fn.blocks[0].label if fn.blocks else None
    while cur_lbl is not None and cur_lbl not in seen_pdom:
        seen_pdom.add(cur_lbl)
        blk = bmap.get(cur_lbl)
        if blk is None:
            break
        if blk.label not in cta_div_blocks:
            for inst in blk.instructions:
                if (
                    isinstance(inst, ContractInst)
                    and inst.kind in ("requires", "axiom")
                    and inst.cond.var is not None
                ):
                    assumed_conds.append(inst.cond.var)
        cur_lbl = ipdom.get(cur_lbl)

    visited: set[str] = set()
    while assumed_conds:
        cv = assumed_conds.pop()
        if cv in visited or cv not in defs:
            continue
        visited.add(cv)
        cinst = defs[cv]
        if isinstance(cinst, BinOpInst) and cinst.op == "and":
            if cinst.lhs.var is not None:
                assumed_conds.append(cinst.lhs.var)
            if cinst.rhs.var is not None:
                assumed_conds.append(cinst.rhs.var)
        elif isinstance(cinst, ICmpInst) and cinst.pred == "eq":
            # Pattern 1: `bdim.x == K` where `K > 0` and `K % warp_size == 0`
            for a, b in ((cinst.lhs, cinst.rhs), (cinst.rhs, cinst.lhs)):
                if (
                    a.var in ntid_x_vars
                    and b.const_int is not None
                    and b.const_int > 0
                    and b.const_int % warp_size == 0
                ):
                    return True
                # Pattern 2: `(bdim.x % K) == 0` or `(bdim.x & (K - 1)) == 0`
                if a.var in defs and b.const_int == 0:
                    sub = defs[a.var]
                    if isinstance(sub, BinOpInst) and sub.lhs.var in ntid_x_vars:
                        k = sub.rhs.const_int
                        if (
                            sub.op in ("urem", "srem")
                            and k is not None
                            and k > 0
                            and k % warp_size == 0
                        ):
                            return True
                        if (
                            sub.op == "and"
                            and k is not None
                            and (k & (warp_size - 1)) == (warp_size - 1)
                        ):
                            return True
    return False


_GPU_YZ_TID_CALLEES = frozenset(
    {
        "llvm.nvvm.read.ptx.sreg.tid.y",
        "llvm.nvvm.read.ptx.sreg.tid.z",
        "llvm.amdgcn.workitem.id.y",
        "llvm.amdgcn.workitem.id.z",
    }
)

_GPU_YZ_DIM_CALLEES = frozenset(
    {
        "llvm.nvvm.read.ptx.sreg.ntid.y",
        "llvm.nvvm.read.ptx.sreg.ntid.z",
        "llvm.amdgcn.workgroup.size.y",
        "llvm.amdgcn.workgroup.size.z",
    }
)


def _compute_divergence_sets(
    fn: VIRFunction,
    *,
    warp_level: bool = False,
    cta_div_vars: set[str] | None = None,
    cta_div_blocks: set[str] | None = None,
    _exclude_yz_tid: bool = False,
    dead_blocks: set[str] | None = None,
) -> tuple[set[str], set[str]]:
    """Compute `(div_vars, div_blocks)` via coupled data/control-dependence fixed-point."""
    if not fn.blocks:
        return set(), set()

    div_vars: set[str] = set()
    div_blocks: set[str] = set()
    bmap = fn.block_map()

    warp_aligned_bdim_x = False
    if warp_level:
        if cta_div_vars is None or cta_div_blocks is None:
            cta_div_vars, cta_div_blocks = _compute_divergence_sets(
                fn, warp_level=False, dead_blocks=dead_blocks
            )
        warp_aligned_bdim_x = _has_warp_aligned_block_dim_x(
            fn, cta_div_blocks, dead_blocks=dead_blocks
        )
    skip_yz = _exclude_yz_tid or warp_aligned_bdim_x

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
                if skip_yz and inst.callee in _GPU_YZ_TID_CALLEES:
                    continue
                div_vars.add(inst.dest)

    if not div_vars:
        return set(), set()

    ipdom = _compute_fn_ipdom(fn, dead_blocks)
    if warp_level:
        assert cta_div_vars is not None
        uses_yz = any(
            isinstance(inst, CallInst)
            and (inst.callee in _GPU_YZ_TID_CALLEES or inst.callee in _GPU_YZ_DIM_CALLEES)
            for blk in fn.blocks
            for inst in blk.instructions
        )
        if uses_yz and not warp_aligned_bdim_x:
            # In a 2D/3D CTA without `bdim.x % 32 == 0`, warps span `(tid.x, tid.y, tid.z)`
            # boundaries so `tid.x // 32` is NOT warp-uniform.
            linear_tid_vars = set()
            nonneg_linear_tid_vars = set()
        else:
            # When `bdim.x % 32 == 0`, `tid.y`/`tid.z` are warp-uniform, so only variables
            # dependent on `tid.x`/`laneid`/explicit markers are disallowed in `mult_of_warp`.
            if warp_aligned_bdim_x:
                guard_div_vars, _ = _compute_divergence_sets(
                    fn, warp_level=False, _exclude_yz_tid=True, dead_blocks=dead_blocks
                )
            else:
                guard_div_vars = cta_div_vars
            linear_tid_vars, nonneg_linear_tid_vars = _compute_linear_tid_vars(fn, guard_div_vars)
        zero_vars = _compute_known_zero_vars(fn)
    else:
        linear_tid_vars = set()
        nonneg_linear_tid_vars = set()
        zero_vars = set()

    def_map: dict[str, object] = {}
    alloca_roots: set[str] = set()
    for blk in fn.blocks:
        for inst in blk.instructions:
            inst_dest = getattr(inst, "dest", None)
            if isinstance(inst_dest, str) and inst_dest:
                norm_d = normalize_local_ssa_name(inst_dest)
                def_map[norm_d] = inst
                if isinstance(inst, UnknownInst):
                    rhs_d = (
                        inst.raw.split("=", 1)[1].strip() if "=" in inst.raw else inst.raw.strip()
                    )
                    if rhs_d.startswith("alloca ") or rhs_d == "alloca":
                        alloca_roots.add(norm_d)

    def _trace_alloca_root(ssa: str) -> str | None:
        cur = normalize_local_ssa_name(ssa)
        seen_r: set[str] = set()
        for _ in range(16):
            if cur in alloca_roots:
                return cur
            if cur in seen_r:
                return None
            seen_r.add(cur)
            d_inst = def_map.get(cur)
            if isinstance(d_inst, GepInst) and d_inst.base.var is not None:
                cur = normalize_local_ssa_name(d_inst.base.var)
            elif (
                isinstance(d_inst, CastInst)
                and d_inst.op in ("bitcast", "addrspacecast")
                and d_inst.val.var is not None
            ):
                cur = normalize_local_ssa_name(d_inst.val.var)
            else:
                return None
        return cur if cur in alloca_roots else None

    # 2) Coupled fixed-point: SSA/alloca data-dependence <-> control-dependence (`div_blocks`).
    div_alloca_roots: set[str] = set()
    changed = True
    while changed:
        changed = False
        for blk in fn.blocks:
            in_div_blk = blk.label in div_blocks
            for inst in blk.instructions:
                if warp_level and _is_warp_uniform_sanitizer(
                    inst, linear_tid_vars, nonneg_linear_tid_vars
                ):
                    continue
                if (
                    isinstance(inst, CallInst)
                    and inst.callee.startswith(("llvm.memcpy.", "llvm.memmove.", "llvm.memset."))
                    and inst.args
                    and inst.args[0].var is not None
                ):
                    a_root = _trace_alloca_root(inst.args[0].var)
                    if a_root is not None and a_root not in div_alloca_roots:
                        src_tainted = (
                            len(inst.args) >= 2
                            and inst.args[1].var is not None
                            and _trace_alloca_root(inst.args[1].var) in div_alloca_roots
                        )
                        if (
                            in_div_blk
                            or src_tainted
                            or any(_op_is_divergent(a, div_vars) for a in inst.args)
                        ):
                            div_alloca_roots.add(a_root)
                            changed = True
                if isinstance(inst, UnknownInst) and inst.dest is None:
                    m_st = _STORE_DST_PTR_RE.search(inst.raw)
                    if m_st is not None:
                        val_part, dst_ptr_tok = m_st.group(1), m_st.group(2)
                        a_root = _trace_alloca_root(dst_ptr_tok)
                        if a_root is not None and a_root not in div_alloca_roots:
                            dst_norm = normalize_local_ssa_name(dst_ptr_tok)
                            val_div = any(
                                normalize_local_ssa_name(t) in div_vars
                                for t in _SSA_VAR_RE.findall(val_part)
                            )
                            if in_div_blk or dst_norm in div_vars or val_div:
                                div_alloca_roots.add(a_root)
                                changed = True
                    continue

                dest: str | None = None
                is_div = False
                if isinstance(inst, (BinOpInst, ICmpInst, FPBinOpInst, FCmpInst)):
                    dest = inst.dest
                    is_div = (
                        False
                        if dest in zero_vars
                        else (
                            _op_is_divergent(inst.lhs, div_vars)
                            or _op_is_divergent(inst.rhs, div_vars)
                        )
                    )
                elif isinstance(inst, SelectInst):
                    dest = inst.dest
                    is_div = (
                        False
                        if dest in zero_vars
                        else (
                            _op_is_divergent(inst.cond, div_vars)
                            or _op_is_divergent(inst.true_val, div_vars)
                            or _op_is_divergent(inst.false_val, div_vars)
                        )
                    )
                elif isinstance(inst, (CastInst, FPUnaryInst)):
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
                elif isinstance(inst, IntrinsicInst) or (
                    isinstance(inst, CallInst) and inst.dest is not None
                ):
                    dest = inst.dest
                    is_div = any(_op_is_divergent(a, div_vars) for a in inst.args)
                elif isinstance(inst, PhiInst):
                    dest = inst.dest
                    is_div = any(
                        _op_is_divergent(op, div_vars) or pred in div_blocks
                        for op, pred in inst.incoming
                    )
                elif isinstance(inst, UnknownInst) and inst.dest is not None:
                    dest = inst.dest
                    rhs = inst.raw.split("=", 1)[1] if "=" in inst.raw else inst.raw
                    is_div = any(
                        normalize_local_ssa_name(tok) in div_vars
                        for tok in _SSA_VAR_RE.findall(rhs)
                    )
                    if not is_div and rhs.lstrip().startswith("load"):
                        m_ld = _LOAD_SRC_PTR_RE.search(rhs)
                        if (
                            m_ld is not None
                            and _trace_alloca_root(m_ld.group(1)) in div_alloca_roots
                        ):
                            is_div = True

                if dest is not None and is_div and dest not in div_vars:
                    div_vars.add(dest)
                    changed = True

        # Control-dependence: any block strictly between a divergent CondBr and its ipdom
        # executes under divergent warp control flow.
        for blk in fn.blocks:
            term = blk.terminator
            if isinstance(term, CondBrTerm) and _op_is_divergent(term.cond, div_vars):
                live_succs = _cfg_succs_local(term, dead_blocks)
                if len(live_succs) <= 1:
                    continue
                join = ipdom.get(blk.label)
                stack = list(live_succs)
                visited: set[str] = set()
                while stack:
                    cur = stack.pop()
                    if cur == join or cur in visited or cur not in bmap:
                        continue
                    visited.add(cur)
                    if cur not in div_blocks:
                        div_blocks.add(cur)
                        changed = True
                    for s in _cfg_succs_local(bmap[cur].terminator, dead_blocks):
                        stack.append(s)

    return div_vars, div_blocks


def _collect_divergent_contracts(
    fn: VIRFunction,
    *,
    dead_blocks: set[str] | None = None,
) -> list[tuple[ContractInst | PtrContractInst, DivergenceWarning]]:
    """Return `(inst, warning)` for every warp-divergent assume-emitting contract in `fn`."""
    div_vars, div_blocks = _compute_divergence_sets(fn, dead_blocks=dead_blocks)
    if not div_vars:
        return []

    # Flag any contract marker that emits an `assume` on a divergent condition or inside
    # a divergent block (skip `gpu_launch_bounds`'s own hardware axiom and verify-only
    # markers inside `verified_*` intrinsics).
    matches: list[tuple[ContractInst | PtrContractInst, DivergenceWarning]] = []
    for blk in fn.blocks:
        in_div_blk = blk.label in div_blocks
        for inst in blk.instructions:
            if isinstance(inst, ContractInst):
                if inst.kind == "unreachable" or not inst.emits_assume:
                    continue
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
                if not inst.emits_assume or inst.kind in (
                    "ensures_aligned",
                    "ensures_disjoint",
                    "requires_disjoint_slices",
                    "prove_disjoint_slices",
                    "prove_bank_conflict_free",
                    "prove_race_free",
                    "prove_mma_fragment_layout",
                    "prove_tma_swizzle_box",
                ):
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


def analyze_divergent_barriers(
    fn: VIRFunction,
    *,
    dead_blocks: set[str] | None = None,
) -> list[DivergentBarrierError]:
    """Return errors for any GPU barrier / warp-sync executing inside a divergent block."""
    cta_div_vars, cta_div_blocks = _compute_divergence_sets(
        fn, warp_level=False, dead_blocks=dead_blocks
    )
    if not cta_div_blocks:
        return []
    warp_div_blocks: set[str] | None = None

    errors: list[DivergentBarrierError] = []
    seen: set[tuple[SourceLoc | None, str]] = set()
    for blk in fn.blocks:
        if blk.label not in cta_div_blocks:
            continue
        for inst in blk.instructions:
            barrier_name: str | None = None
            is_warp_barrier = False
            if isinstance(inst, CallInst):
                if inst.callee.startswith(_GPU_WARP_BARRIER_INTRINSIC_PREFIXES):
                    barrier_name = inst.callee
                    is_warp_barrier = True
                elif inst.callee.startswith(_GPU_CTA_BARRIER_INTRINSIC_PREFIXES):
                    barrier_name = inst.callee
            elif isinstance(inst, UnknownInst):
                m = _INLINE_ASM_BARRIER_RE.search(inst.raw)
                if m is not None:
                    op_name = m.group(1)
                    barrier_name = f"inline asm `{op_name}`"
                    is_warp_barrier = op_name in ("bar.warp.sync", "barrier.warp.sync")
            if barrier_name is None:
                continue
            if is_warp_barrier:
                if warp_div_blocks is None:
                    _, warp_div_blocks = _compute_divergence_sets(
                        fn,
                        warp_level=True,
                        cta_div_vars=cta_div_vars,
                        cta_div_blocks=cta_div_blocks,
                        dead_blocks=dead_blocks,
                    )
                if blk.label not in warp_div_blocks:
                    continue
            key = (inst.loc, barrier_name)
            if key in seen:
                continue
            seen.add(key)
            errors.append(
                DivergentBarrierError(
                    function=fn.display_name,
                    loc=inst.loc,
                    barrier=barrier_name,
                    reason=(
                        f"GPU barrier `{barrier_name}` executes under thread-divergent "
                        "control flow (potential warp/CTA deadlock)"
                    ),
                )
            )
    return errors


def analyze_divergent_assumes(
    fn: VIRFunction,
    *,
    dead_blocks: set[str] | None = None,
) -> list[DivergenceWarning]:
    """Return warnings for any `assume`-emitting contract in `fn` that is warp-divergent."""
    warnings: list[DivergenceWarning] = []
    seen: set[tuple[SourceLoc | None, str]] = set()
    for inst, w in _collect_divergent_contracts(fn, dead_blocks=dead_blocks):
        key = (inst.loc, inst.kind)
        if key not in seen:
            seen.add(key)
            warnings.append(w)
    return warnings


def find_divergent_contract_lines(
    fn: VIRFunction,
    *,
    dead_blocks: set[str] | None = None,
) -> set[int]:
    """Return 1-indexed IR line numbers of warp-divergent contract markers in `fn`."""
    return {
        inst.ir_line
        for inst, _ in _collect_divergent_contracts(fn, dead_blocks=dead_blocks)
        if inst.ir_line > 0
    }


def is_cta_barrier_inst(inst: object) -> bool:
    """Return True iff ``inst`` is a blocking, full-CTA GPU synchronization barrier."""
    if isinstance(inst, CallInst):
        c = inst.callee
        if c.startswith(_GPU_WARP_BARRIER_INTRINSIC_PREFIXES) or ".arrive" in c:
            return False
        if c in ("llvm.nvvm.barrier0", "llvm.amdgcn.s.barrier"):
            return True
        if c == "llvm.nvvm.barrier.cta.sync.aligned.all":
            return len(inst.args) <= 1
        if c in ("llvm.nvvm.bar.sync", "llvm.nvvm.barrier"):
            if len(inst.args) <= 1:
                return True
            return len(inst.args) == 2 and inst.args[1].const_int == 0
        return False
    if isinstance(inst, UnknownInst):
        m = _INLINE_ASM_FULL_CTA_SYNC_RE.search(inst.raw)
        if m is not None:
            for stmt in m.group(1).split(";"):
                s = stmt.strip()
                if not s:
                    continue
                if s == "s_barrier" or _PTX_CTA_SYNC_STMT_RE.match(s) is not None:
                    return True
    return False


def extract_barrier_phases(
    fn: VIRFunction,
    *,
    dead_blocks: set[str] | None = None,
    skip_edges: set[tuple[str, str]] | None = None,
) -> dict[tuple[str, int], int]:
    """Partition instructions in ``fn`` into CTA-barrier-delimited synchronization phases.

    Splits each live basic block at uniform CTA barriers (ignoring barriers inside
    CTA-divergent blocks, which cannot be trusted to synchronize the CTA), then
    unions the exit segment of every block ``u`` with the entry segment of every
    CFG successor ``v`` via union-find.

    Crucially, if a loop backedge has no trailing CTA barrier between loop-tail
    and loop-head, the loop-tail segment and loop-head segment are merged into
    the same phase (catching cross-iteration WAR/RAW/WAW shared-memory races).
    If a trailing CTA barrier separates them, they remain in distinct phases.

    Returns a mapping ``(block_label, inst_idx) -> phase_id``.
    """
    dead = dead_blocks or set()
    _, cta_div_blocks = _compute_divergence_sets(fn, warp_level=False, dead_blocks=dead_blocks)

    live_blocks = [b for b in fn.blocks if b.label not in dead]
    live_labels = {b.label for b in live_blocks}

    # Assign each instruction to a (block_label, seg_idx) segment.
    seg_count: dict[str, int] = {}
    inst_seg: dict[tuple[str, int], tuple[str, int]] = {}
    for blk in live_blocks:
        seg_idx = 0
        is_div_blk = blk.label in cta_div_blocks
        for i_idx, inst in enumerate(blk.instructions):
            if not is_div_blk and is_cta_barrier_inst(inst):
                seg_idx += 1
            else:
                inst_seg[(blk.label, i_idx)] = (blk.label, seg_idx)
        seg_count[blk.label] = seg_idx + 1

    # Union-find over (block_label, seg_idx) nodes.
    parent: dict[tuple[str, int], tuple[str, int]] = {}
    for lbl, cnt in seg_count.items():
        for s in range(cnt):
            node = (lbl, s)
            parent[node] = node

    def _find(x: tuple[str, int]) -> tuple[str, int]:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: tuple[str, int], b: tuple[str, int]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for blk in live_blocks:
        exit_node = (blk.label, seg_count[blk.label] - 1)
        for succ in _cfg_succs_local(blk.terminator, dead_blocks=dead_blocks):
            if succ in live_labels and (skip_edges is None or (blk.label, succ) not in skip_edges):
                _union(exit_node, (succ, 0))

    # Normalize connected-component roots to deterministic 0..K-1 phase IDs.
    root_to_phase: dict[tuple[str, int], int] = {}
    inst_phase: dict[tuple[str, int], int] = {}
    for key, seg_node in inst_seg.items():
        root = _find(seg_node)
        pid = root_to_phase.get(root)
        if pid is None:
            pid = len(root_to_phase)
            root_to_phase[root] = pid
        inst_phase[key] = pid

    return inst_phase
