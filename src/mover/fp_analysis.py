"""Sound 7-state IEEE-754 abstract-interpretation pass for F13 float contracts.

Proves floating-point value-domain properties (`isfinite`, `positive`, `nonneg`)
and determines which FP instructions can soundly receive LLVM `nnan` and/or `ninf`
fast-math flags without enabling unsafe global `-ffast-math`.

Soundness invariants (non-negotiable):
1. `fadd`, `fsub`, `fmul`, and `fdiv` NEVER emit `ninf` (overflow to `+-Inf` trap).
2. `fdiv a, b` with only `nonneg` on `b` (allowing `+-0.0`) NEVER emits `nnan` or `ninf`.
3. `fmul a, b` where `0.0 * Inf` is possible NEVER emits `nnan`.
4. `# @requires(eps > 0.0)` proves `POS_NO_NAN` (since `+Inf > 0.0` is true in IEEE-754),
   NOT `POS_FINITE`, unless combined with `requires_isfinite(eps)` or a finite upper bound.
5. `requires_isfinite(ptr)` element facts are invalidated on loads after any unverified
   `store` (or mutating call) to a possibly-aliasing pointer; proven disjoint pointers
   (via `requires_disjoint` / `axiom_disjoint` / `param_noalias`) remain intact.
6. `sitofp`/`uitofp` into `half` (`Float16`, max 65504) requires Z3 proof of `|x| <= 65504`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from mover.diagnostics import (
    build_candidate_preconditions,
    extract_mojo_param_names,
    read_source_line,
)
from mover.llvm_parser import _parse_float_literal, normalize_local_ssa_name
from mover.vir import (
    BasicBlock,
    BinOpInst,
    BrTerm,
    CallInst,
    CastInst,
    CondBrTerm,
    ContractInst,
    ExtractValueInst,
    FCmpInst,
    FPBinOpInst,
    FPContractInst,
    FPUnaryInst,
    GepInst,
    InsertValueInst,
    Instruction,
    IntrinsicInst,
    ObligationResult,
    Operand,
    PhiInst,
    PtrContractInst,
    RetTerm,
    SelectInst,
    SourceLoc,
    UnknownInst,
    VIRFunction,
    VIRType,
)

FPSign = Literal["any", "nonneg", "pos", "nonzero"]
FPReqKind = Literal["isfinite", "positive", "nonneg"]

# Callback from Z3 integer prover: given an integer Operand in a function, returns
# `(is_pos, is_nonneg, fits_half)` where `fits_half` means proven within [-65504, 65504]
# (or [0, 65504] for unsigned).
IntSignQuery = Callable[[Operand, bool], tuple[bool, bool, bool]]


@dataclass(frozen=True)
class FPState:
    """Abstract IEEE-754 value-domain state for an SSA float or vector-of-float."""

    no_nan: bool = False
    no_inf: bool = False
    sign: FPSign = "any"

    @property
    def is_finite(self) -> bool:
        return self.no_nan and self.no_inf

    @property
    def is_nonneg(self) -> bool:
        return self.no_nan and self.sign in ("nonneg", "pos")

    @property
    def is_pos(self) -> bool:
        return self.no_nan and self.sign == "pos"

    @property
    def is_nonzero(self) -> bool:
        return self.no_nan and self.sign in ("pos", "nonzero")


TOP = FPState(False, False, "any")
NO_NAN = FPState(True, False, "any")
FINITE = FPState(True, True, "any")
NONNEG_NO_NAN = FPState(True, False, "nonneg")
NONNEG_FINITE = FPState(True, True, "nonneg")
POS_NO_NAN = FPState(True, False, "pos")
POS_FINITE = FPState(True, True, "pos")
NONZERO_NO_NAN = FPState(True, False, "nonzero")
NONZERO_FINITE = FPState(True, True, "nonzero")


def join_fp_state(a: FPState, b: FPState) -> FPState:
    """Least upper bound (sound merge across CFG paths, phis, selects, max/min)."""
    no_nan = a.no_nan and b.no_nan
    no_inf = a.no_inf and b.no_inf
    if not no_nan:
        return FPState(False, no_inf, "any")
    if a.sign == b.sign:
        sign: FPSign = a.sign
    elif {a.sign, b.sign} == {"pos", "nonneg"}:
        sign = "nonneg"
    elif {a.sign, b.sign} == {"pos", "nonzero"}:
        sign = "nonzero"
    else:
        sign = "any"
    return FPState(no_nan, no_inf, sign)


def meet_fp_state(a: FPState, b: FPState) -> FPState:
    """Greatest lower bound (combining multiple preconditions on the same value)."""
    no_nan = a.no_nan or b.no_nan
    no_inf = a.no_inf or b.no_inf
    signs = {a.sign, b.sign}
    if "pos" in signs or signs == {"nonneg", "nonzero"}:
        sign: FPSign = "pos"
        no_nan = True
    elif "nonneg" in signs:
        sign = "nonneg"
        no_nan = True
    elif "nonzero" in signs:
        sign = "nonzero"
        no_nan = True
    else:
        sign = "any"
    return FPState(no_nan, no_inf, sign)


def fp_state_satisfies(state: FPState, target: FPState) -> bool:
    """Return True iff `state` is at least as strong as `target` (state <= target)."""
    if target.no_nan and not state.no_nan:
        return False
    if target.no_inf and not state.no_inf:
        return False
    if target.sign == "any":
        return True
    if target.sign == "pos":
        return state.sign == "pos"
    if target.sign == "nonneg":
        return state.sign in ("pos", "nonneg")
    if target.sign == "nonzero":
        return state.sign in ("pos", "nonzero")
    return False


def fp_state_for_req(req: FPReqKind) -> FPState:
    if req == "isfinite":
        return FINITE
    if req == "positive":
        return POS_FINITE
    return NONNEG_FINITE


def fp_state_from_const(val: float) -> FPState:
    if math.isnan(val):
        return TOP
    if math.isinf(val):
        return POS_NO_NAN if val > 0.0 else NONZERO_NO_NAN
    if val > 0.0:
        return POS_FINITE
    if val == 0.0:
        return NONNEG_FINITE
    return NONZERO_FINITE


def fp_contract_req_kind(kind: str) -> FPReqKind:
    if kind.endswith("_isfinite"):
        return "isfinite"
    if kind.endswith("_positive"):
        return "positive"
    return "nonneg"


def fp_contract_role(kind: str) -> Literal["requires", "prove", "axiom", "ensures"]:
    if kind.startswith("requires_"):
        return "requires"
    if kind.startswith("prove_"):
        return "prove"
    if kind.startswith("ensures_"):
        return "ensures"
    return "axiom"


@dataclass(frozen=True)
class FPRequiresSummary:
    """Summary of one floating-point precondition on a function parameter.

    `param_idx == -1` represents a fail-closed unsummarizable floating-point
    precondition (e.g., on a derived SSA expression or post-mutation pointer).
    """

    param_idx: int
    required_state: FPState
    label: str
    is_ptr_elems: bool = False
    loc: SourceLoc | None = None
    field_path: tuple[int, ...] = ()
    required_ptr_ty: str | None = None


@dataclass(frozen=True)
class FPEnsuresSummary:
    """Verified floating-point postconditions for interprocedural propagation."""

    return_val_state: FPState = TOP
    return_ptr_state: FPState = TOP
    return_ptr_ty: str | None = None
    param_ptr_ensures: tuple[tuple[int, FPState, str | None], ...] = ()


@dataclass
class FPAnalysisResult:
    """Result of running the IEEE-754 abstract-interpretation pass on a function."""

    obligations: list[ObligationResult] = field(default_factory=list)
    axioms: list[tuple[str, SourceLoc | None, str]] = field(default_factory=list)
    fp_fast_math_flags: dict[int, tuple[str, ...]] = field(default_factory=dict)
    fp_ensures: FPEnsuresSummary | None = None


# ---------------------------------------------------------------------------
# Helpers: CFG reachability, SSA def-map, pointer root tracing, load/store parsing
# ---------------------------------------------------------------------------

_FP_SCALAR_TY_RE = re.compile(r"\b(half|bfloat|float|double)\b")
_FP_LOAD_PTR_RE = re.compile(
    r"\bload\b[^,]*,\s*ptr(?:\s+addrspace\(\d+\))?\s+(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))"
)
_STORE_RE = re.compile(
    r"\bstore\s+(?:(?:atomic|volatile)\s+)*"
    r"(half|bfloat|float|double|<\s*\d+\s*x\s*(?:half|bfloat|float|double)\s*>)\s+"
    r"([^,]+),\s*ptr(?:\s+addrspace\(\d+\))?\s+(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))"
)
_ANY_STORE_PTR_RE = re.compile(
    r"\bstore\b[^,]*,\s*ptr(?:\s+addrspace\(\d+\))?\s+(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))"
)
_PACKED_INT_STORE_RE = re.compile(
    r"\bstore\s+(?:(?:atomic|volatile)\s+)*"
    r"(i\d+|<\s*\d+\s*x\s*i\d+\s*>)\s+"
    r"(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))\s*,\s*"
    r"ptr(?:\s+addrspace\(\d+\))?\s+(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))"
)
_INT_VEC_TY_RE = re.compile(r"^<\s*(\d+)\s*x\s*i(\d+)\s*>$")


def _fp_scalar_elem_type(raw_ty: str) -> str | None:
    """Return the scalar FP element type (`half`/`bfloat`/`float`/`double`) or None."""
    m = _FP_SCALAR_TY_RE.search(raw_ty)
    return m.group(1) if m is not None else None


def _type_total_bits(ty: VIRType) -> int | None:
    """Return total bitwidth for scalar/vector int or float types, else None."""
    if ty.kind in ("int", "float") and ty.bits > 0 and ty.vec_lanes > 0:
        return ty.bits * ty.vec_lanes
    m = _INT_VEC_TY_RE.match(ty.raw.strip())
    if m is not None:
        lanes, bits = int(m.group(1)), int(m.group(2))
        if lanes > 0 and bits > 0:
            return lanes * bits
    return None


def _raw_int_type_bits(raw_ty: str) -> int | None:
    """Return total bitwidth for a raw LLVM int or int-vector type string, else None."""
    s = raw_ty.strip()
    if s.startswith("i") and s[1:].isdigit():
        b = int(s[1:])
        return b if b > 0 else None
    m = _INT_VEC_TY_RE.match(s)
    if m is not None:
        lanes, bits = int(m.group(1)), int(m.group(2))
        if lanes > 0 and bits > 0:
            return lanes * bits
    return None


_INSERTELEMENT_LANE0_RE = re.compile(
    r"^\s*insertelement\s+<\s*\d+\s*x\s*(?:half|bfloat|float|double)\s*>\s+"
    r"(?:poison|undef)\s*,\s*(?:half|bfloat|float|double)\s+([^,]+),\s*i\d+\s+0\b"
)
_SHUFFLE_SPLAT0_RE = re.compile(
    r"^\s*shufflevector\s+<\s*\d+\s*x\s*(?:half|bfloat|float|double)\s*>\s+"
    r"(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))\s*,\s*"
    r"<\s*\d+\s*x\s*(?:half|bfloat|float|double)\s*>\s+(?:poison|undef)\s*,\s*"
    r"<\s*\d+\s*x\s*i\d+\s*>\s+zeroinitializer\b"
)
_EXTRACTELEMENT_RE = re.compile(
    r"^\s*extractelement\s+<\s*\d+\s*x\s*(?:half|bfloat|float|double)\s*>\s+"
    r"(%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+))\s*,"
)

# Known pure/read-only LLVM intrinsics that never write to memory (so they do not
# invalidate tracked `requires_isfinite(ptr)` element states when parsed as `CallInst`).
_PURE_LLVM_INTRINSIC_PREFIXES: tuple[str, ...] = (
    "llvm.exp.",
    "llvm.exp2.",
    "llvm.log.",
    "llvm.log2.",
    "llvm.log10.",
    "llvm.pow.",
    "llvm.powi.",
    "llvm.sin.",
    "llvm.cos.",
    "llvm.fma.",
    "llvm.fmuladd.",
    "llvm.floor.",
    "llvm.ceil.",
    "llvm.trunc.",
    "llvm.round.",
    "llvm.rint.",
    "llvm.nearbyint.",
    "llvm.copysign.",
    "llvm.dbg.",
    "llvm.assume",
    "llvm.experimental.noalias.scope.decl",
    "llvm.nvvm.ex2.approx.",
    "llvm.nvvm.lg2.approx.",
    "llvm.nvvm.rcp.approx.",
    "llvm.nvvm.read.ptx.sreg.",
    "llvm.nvvm.fma.",
    "llvm.nvvm.add.",
    "llvm.nvvm.mul.",
    "llvm.nvvm.div.",
    "llvm.nvvm.sqrt.",
    "llvm.nvvm.rsqrt.",
    "llvm.nvvm.fabs.",
    "llvm.nvvm.fmax.",
    "llvm.nvvm.fmin.",
    "llvm.nvvm.sin.",
    "llvm.nvvm.cos.",
    "llvm.nvvm.tanh.",
    "llvm.nvvm.d2f.",
    "llvm.nvvm.f2h.",
    "llvm.nvvm.ff2bf16x2.",
    "llvm.nvvm.ff2f16x2.",
    "llvm.nvvm.f2bf16.",
    "llvm.vector.splice.",
    "llvm.vector.reduce.",
    "llvm.bitreverse.",
    "llvm.bswap.",
    "llvm.ctpop.",
    "llvm.ctlz.",
    "llvm.cttz.",
    "llvm.fshl.",
    "llvm.fshr.",
)


def _build_def_map(fn: VIRFunction) -> dict[str, Instruction]:
    defs: dict[str, Instruction] = {}
    for blk in fn.blocks:
        for inst in blk.instructions:
            dest = getattr(inst, "dest", None)
            if isinstance(dest, str) and dest:
                defs[dest] = inst
    return defs


def _trace_ptr_root(
    ssa: str,
    def_map: dict[str, Instruction],
    *,
    max_depth: int = 16,
    initial_path: tuple[int, ...] = (),
) -> str:
    """Trace a pointer SSA value back through GEP / casts / aggregate extractvalue to its root."""
    cur = normalize_local_ssa_name(ssa)
    path: tuple[int, ...] = initial_path
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for _ in range(max_depth):
        state = (cur, path)
        if state in seen:
            break
        seen.add(state)
        inst = def_map.get(cur)
        if inst is None:
            break
        if not path and isinstance(inst, GepInst) and inst.base.var:
            cur = normalize_local_ssa_name(inst.base.var)
            continue
        if (
            not path
            and isinstance(inst, CastInst)
            and inst.op in ("addrspacecast", "bitcast")
            and inst.val.var
        ):
            cur = normalize_local_ssa_name(inst.val.var)
            continue
        if isinstance(inst, ExtractValueInst) and inst.agg.var:
            path = (*inst.indices, *path)
            cur = normalize_local_ssa_name(inst.agg.var)
            continue
        if isinstance(inst, InsertValueInst):
            if not path:
                if inst.indices == (0,) and inst.val.var:
                    cur = normalize_local_ssa_name(inst.val.var)
                    continue
                if inst.indices != (0,) and inst.agg.var:
                    cur = normalize_local_ssa_name(inst.agg.var)
                    continue
            else:
                n_idx = len(inst.indices)
                if path[:n_idx] == inst.indices:
                    if inst.val.var:
                        path = path[n_idx:]
                        cur = normalize_local_ssa_name(inst.val.var)
                        continue
                    break
                if inst.indices[: len(path)] != path and inst.agg.var:
                    cur = normalize_local_ssa_name(inst.agg.var)
                    continue
                break
        if not path and isinstance(inst, PhiInst) and inst.incoming:
            roots: set[str] = set()
            ok = True
            for op, _pred in inst.incoming:
                if op.var is None:
                    ok = False
                    break
                r = normalize_local_ssa_name(op.var)
                if (r, ()) not in seen:
                    roots.add(_trace_ptr_root(r, def_map, max_depth=max_depth - 1))
            if ok and len(roots) == 1:
                return next(iter(roots))
            break
        break
    if not path or all(i == 0 for i in path):
        return cur
    return f"{cur}#{'.'.join(str(i) for i in path)}"


def _strip_lhs(raw: str) -> str:
    if "=" in raw:
        lhs, rhs = raw.split("=", 1)
        if lhs.strip().startswith("%"):
            return rhs.strip()
    return raw.strip()


def _extract_fcmp_refinements(
    cond: Operand, def_map: dict[str, Instruction], *, _depth: int = 0
) -> list[tuple[str, FPState]]:
    """Extract sound `(ssa_var, FPState)` refinements implied by a boolean `cond == true`.

    Crucial IEEE-754 soundness rule:
    - `x > 0.0` (`fcmp ogt x, 0.0`) is TRUE for `+Inf`, so it refines `x` to `POS_NO_NAN`,
      NEVER `POS_FINITE`!
    - `x >= 0.0` (`fcmp oge x, 0.0`) refines `x` to `NONNEG_NO_NAN`.
    - `x < C` where `C` is finite refines `x` to `NO_NAN` (still allows `-Inf`).
    - `x == x` (`fcmp oeq x, x`) or `fcmp ord x, y` refines to `NO_NAN`.
    - `llvm.is.fpclass(x, 504)` (finite bitmask `0x1f8`) refines `x` to `FINITE`.
    """
    if _depth > 8 or cond.var is None:
        return []
    inst = def_map.get(cond.var)
    if inst is None:
        return []
    if isinstance(inst, BinOpInst) and inst.op == "and":
        return _extract_fcmp_refinements(
            inst.lhs, def_map, _depth=_depth + 1
        ) + _extract_fcmp_refinements(inst.rhs, def_map, _depth=_depth + 1)
    if isinstance(inst, IntrinsicInst) and inst.name == "fp_is_fpclass" and len(inst.args) == 2:
        val_op, mask_op = inst.args
        if val_op.var and mask_op.const_int is not None:
            mask = mask_op.const_int
            # LLVM fpclass bits: 0x001=snan, 0x002=qnan, 0x004=-inf, 0x200=+inf
            # Finite mask = 0x1f8 = 504 (no NaN, no +/-Inf)
            no_nan = (mask & 0x003) == 0
            no_inf = (mask & 0x204) == 0
            # Positive-only mask subset (pos subnormal/normal: 0x180, +inf: 0x200)
            only_pos = (mask & ~0x380) == 0 and mask != 0
            # Nonneg mask subset (-0.0: 0x020, +0.0: 0x040, +sub/+norm: 0x180, +inf: 0x200)
            only_nonneg = (mask & ~0x3E0) == 0 and mask != 0
            # Nonzero mask subset (excludes NaN 0x003 and +/-0.0 0x060)
            only_nonzero = (mask & ~0x39C) == 0 and mask != 0
            sign: FPSign = (
                "pos"
                if only_pos
                else ("nonneg" if only_nonneg else ("nonzero" if only_nonzero else "any"))
            )
            if no_nan or no_inf or sign != "any":
                return [(val_op.var, FPState(no_nan or sign != "any", no_inf, sign))]
        return []
    if not isinstance(inst, FCmpInst):
        return []

    pred = inst.pred
    lhs, rhs = inst.lhs, inst.rhs
    out: list[tuple[str, FPState]] = []

    # Any ordered predicate (`o*`) implies neither operand is NaN.
    if pred in ("oeq", "ogt", "oge", "olt", "ole", "one", "ord"):
        if lhs.var:
            out.append((lhs.var, NO_NAN))
        if rhs.var:
            out.append((rhs.var, NO_NAN))

    # Compare variable against float constant
    if lhs.var and rhs.const_float is not None and not math.isnan(rhs.const_float):
        c = rhs.const_float
        if pred == "ogt":
            if c >= 0.0 and not math.isinf(c):
                out.append((lhs.var, POS_NO_NAN))
        elif pred == "oge":
            if c > 0.0 and not math.isinf(c):
                out.append((lhs.var, POS_NO_NAN))
            elif c == 0.0:
                out.append((lhs.var, NONNEG_NO_NAN))
        elif pred == "oeq" and math.isfinite(c):
            out.append((lhs.var, fp_state_from_const(c)))
        elif pred == "one" and c == 0.0:
            out.append((lhs.var, NONZERO_NO_NAN))
    elif rhs.var and lhs.const_float is not None and not math.isnan(lhs.const_float):
        c = lhs.const_float
        if pred == "olt":
            if c >= 0.0 and not math.isinf(c):
                out.append((rhs.var, POS_NO_NAN))
        elif pred == "ole":
            if c > 0.0 and not math.isinf(c):
                out.append((rhs.var, POS_NO_NAN))
            elif c == 0.0:
                out.append((rhs.var, NONNEG_NO_NAN))
        elif pred == "oeq" and math.isfinite(c):
            out.append((rhs.var, fp_state_from_const(c)))
        elif pred == "one" and c == 0.0:
            out.append((rhs.var, NONZERO_NO_NAN))

    return out


# Exact LLVM `llvm.is.fpclass` bitmasks that are logically equivalent to an `FPState`:
#   0x1f8 (504) = FINITE         (all except sNaN/qNaN/+-Inf)
#   0x3fc (1020) = NO_NAN        (all except sNaN/qNaN)
#   0x180 (384) = POS_FINITE     (+subnormal | +normal)
#   0x380 (896) = POS_NO_NAN     (+subnormal | +normal | +Inf)
#   0x1e0 (480) = NONNEG_FINITE  (-0.0 | +0.0 | +subnormal | +normal)
#   0x3e0 (992) = NONNEG_NO_NAN  (-0.0 | +0.0 | +subnormal | +normal | +Inf)
#   0x198 (408) = NONZERO_FINITE (-normal | -subnormal | +subnormal | +normal)
#   0x39c (924) = NONZERO_NO_NAN (-Inf | -normal | -subnormal | +subnormal | +normal | +Inf)
_EXACT_FPCLASS_MASKS = frozenset({0x1F8, 0x3FC, 0x180, 0x380, 0x1E0, 0x3E0, 0x198, 0x39C})


def is_exact_fp_state_condition(
    cond: Operand,
    def_map: dict[str, Instruction],
    param_names: set[str] | None = None,
    *,
    _depth: int = 0,
) -> bool:
    """Return True iff `cond` is logically equivalent to the `FPState`s extracted by
    `_extract_fcmp_refinements(cond, def_map)`.

    Crucial soundness rule: strictly stronger predicates like `x > 10.0`, `a > b`,
    `x < 100.0`, or `x == 5.0` MUST return False so `prover.py` does NOT discard their
    Z3 `requires` obligation (which would falsely report `PROVEN` on violating callers!).
    If `param_names` is provided, every referenced SSA variable must also be in `param_names`.
    """
    if _depth > 8 or cond.var is None:
        return False
    inst = def_map.get(cond.var)
    if inst is None:
        return False

    def _var_ok(var: str) -> bool:
        return param_names is None or normalize_local_ssa_name(var) in param_names

    if isinstance(inst, BinOpInst) and inst.op == "and":
        return is_exact_fp_state_condition(
            inst.lhs, def_map, param_names, _depth=_depth + 1
        ) and is_exact_fp_state_condition(inst.rhs, def_map, param_names, _depth=_depth + 1)

    if isinstance(inst, IntrinsicInst) and inst.name == "fp_is_fpclass" and len(inst.args) == 2:
        val_op, mask_op = inst.args
        return (
            val_op.var is not None
            and _var_ok(val_op.var)
            and mask_op.const_int in _EXACT_FPCLASS_MASKS
        )

    if not isinstance(inst, FCmpInst):
        return False

    pred = inst.pred
    lhs, rhs = inst.lhs, inst.rhs

    # `fcmp ord x, y` <=> `not isnan(x) and not isnan(y)`
    if pred == "ord":
        lhs_ok = (lhs.var is not None and _var_ok(lhs.var)) or (
            lhs.const_float is not None and not math.isnan(lhs.const_float)
        )
        rhs_ok = (rhs.var is not None and _var_ok(rhs.var)) or (
            rhs.const_float is not None and not math.isnan(rhs.const_float)
        )
        return lhs_ok and rhs_ok and (lhs.var is not None or rhs.var is not None)

    # `fcmp oeq x, x` <=> `not isnan(x)`
    if pred == "oeq":
        return (
            lhs.var is not None
            and rhs.var is not None
            and normalize_local_ssa_name(lhs.var) == normalize_local_ssa_name(rhs.var)
            and _var_ok(lhs.var)
        )

    # Exact comparisons against 0.0:
    # `x > 0.0` (ogt x, 0.0 / olt 0.0, x) <=> POS_NO_NAN(x)
    # `x >= 0.0` (oge x, 0.0 / ole 0.0, x) <=> NONNEG_NO_NAN(x)
    # `x != 0.0` (one x, 0.0 / one 0.0, x) <=> NONZERO_NO_NAN(x)
    if lhs.var is not None and rhs.const_float == 0.0 and _var_ok(lhs.var):
        return pred in ("ogt", "oge", "one")
    if rhs.var is not None and lhs.const_float == 0.0 and _var_ok(rhs.var):
        return pred in ("olt", "ole", "one")

    return False


def is_pure_fp_condition(
    cond: Operand, def_map: dict[str, Instruction], *, _depth: int = 0
) -> bool:
    """Return True if `cond` is purely built from `FCmpInst` / `fp_is_fpclass` and `and`."""
    if _depth > 8 or cond.var is None:
        return False
    inst = def_map.get(cond.var)
    if inst is None:
        return False
    if isinstance(inst, FCmpInst):
        return True
    if isinstance(inst, IntrinsicInst) and inst.name == "fp_is_fpclass":
        return True
    if isinstance(inst, BinOpInst) and inst.op == "and":
        return is_pure_fp_condition(inst.lhs, def_map, _depth=_depth + 1) and is_pure_fp_condition(
            inst.rhs, def_map, _depth=_depth + 1
        )
    return False


def _is_local_alloca_root(root: str, def_map: dict[str, Instruction]) -> bool:
    def_inst = def_map.get(root)
    return isinstance(def_inst, UnknownInst) and _strip_lhs(def_inst.raw).startswith("alloca ")


def _inst_may_mutate_caller_memory(inst: Instruction, def_map: dict[str, Instruction]) -> bool:
    """Return True if `inst` may mutate non-alloca (caller-visible) memory."""
    if isinstance(inst, (ContractInst, PtrContractInst, FPContractInst)):
        return False
    if isinstance(inst, CallInst):
        if inst.callee.startswith(("__mover_", "llvm.lifetime.", *_PURE_LLVM_INTRINSIC_PREFIXES)):
            return False
        if (
            inst.callee.startswith(("llvm.memcpy.", "llvm.memmove.", "llvm.memset."))
            and inst.args
            and inst.args[0].ty.kind == "ptr"
            and inst.args[0].var
        ):
            dst_root = _trace_ptr_root(inst.args[0].var, def_map)
            return not _is_local_alloca_root(dst_root, def_map)
        return True
    if isinstance(inst, UnknownInst):
        rhs = _strip_lhs(inst.raw)
        if "call " in rhs or "invoke " in rhs or rhs.startswith(("atomicrmw ", "cmpxchg ")):
            return True
        if "store " in rhs or rhs.startswith("store "):
            m_st = _ANY_STORE_PTR_RE.search(rhs)
            if m_st is None:
                return True
            dst_root = _trace_ptr_root(m_st.group(1), def_map)
            return not _is_local_alloca_root(dst_root, def_map)
    return False


def extract_fn_fp_requires(fn: VIRFunction) -> list[FPRequiresSummary]:
    """Extract parameter-level floating-point preconditions for interprocedural call checking.

    Fail-closed invariant: every reachable `FPContractInst` with `role == "requires"`
    produces at least one `FPRequiresSummary`. Any precondition whose target cannot be
    mapped soundly to an unmutated entry parameter (or aggregate parameter field path)
    emits `param_idx = -1` so call sites fail closed rather than silently dropping it.
    """
    if not fn.blocks:
        return []
    def_map = _build_def_map(fn)
    param_to_idx = {normalize_local_ssa_name(p.name): i for i, p in enumerate(fn.params)}
    param_names = set(param_to_idx)
    rpo, _preds = _compute_rpo(fn)
    bmap = fn.block_map()
    out: list[FPRequiresSummary] = []
    saw_caller_mem_mutation = False

    for lbl in rpo:
        blk = bmap[lbl]
        for inst in blk.instructions:
            if isinstance(inst, FPContractInst) and fp_contract_role(inst.kind) == "requires":
                req = fp_contract_req_kind(inst.kind)
                req_state = fp_state_for_req(req)
                if inst.val.var is None or (inst.is_ptr_elems and saw_caller_mem_mutation):
                    out.append(
                        FPRequiresSummary(
                            param_idx=-1,
                            required_state=req_state,
                            label=inst.kind,
                            is_ptr_elems=inst.is_ptr_elems,
                            loc=inst.loc,
                            required_ptr_ty=inst.ptr_elem_ty,
                        )
                    )
                    continue
                target_ssa = (
                    _trace_ptr_root(inst.val.var, def_map)
                    if inst.is_ptr_elems
                    else normalize_local_ssa_name(inst.val.var)
                )
                fpath: tuple[int, ...] = ()
                base_ssa = target_ssa
                if inst.is_ptr_elems and "#" in target_ssa:
                    base_part, raw_path = target_ssa.split("#", 1)
                    try:
                        fpath = tuple(int(part) for part in raw_path.split("."))
                        base_ssa = base_part
                    except ValueError:
                        base_ssa = ""
                p_idx = param_to_idx.get(base_ssa)
                if p_idx is not None:
                    out.append(
                        FPRequiresSummary(
                            param_idx=p_idx,
                            required_state=req_state,
                            label=inst.kind,
                            is_ptr_elems=inst.is_ptr_elems,
                            loc=inst.loc,
                            field_path=fpath,
                            required_ptr_ty=inst.ptr_elem_ty,
                        )
                    )
                else:
                    out.append(
                        FPRequiresSummary(
                            param_idx=-1,
                            required_state=req_state,
                            label=inst.kind,
                            is_ptr_elems=inst.is_ptr_elems,
                            loc=inst.loc,
                            required_ptr_ty=inst.ptr_elem_ty,
                        )
                    )
            elif (
                isinstance(inst, ContractInst)
                and inst.kind == "requires"
                and is_exact_fp_state_condition(inst.cond, def_map, param_names)
            ):
                for ssa_var, st in _extract_fcmp_refinements(inst.cond, def_map):
                    p_idx = param_to_idx.get(normalize_local_ssa_name(ssa_var))
                    if p_idx is not None:
                        out.append(
                            FPRequiresSummary(
                                param_idx=p_idx,
                                required_state=st,
                                label="requires(fp_cmp)",
                                is_ptr_elems=False,
                                loc=inst.loc,
                            )
                        )
            elif _inst_may_mutate_caller_memory(inst, def_map):
                saw_caller_mem_mutation = True
    return out


def summarize_fn_write_params(fn: VIRFunction) -> set[int] | None:
    """Return the set of direct `ptr` parameter indices `fn` may write to, or `None` if
    `fn` may write arbitrary/escaped/global memory (e.g., via calls or non-param stores).

    Soundness invariant: returns a `set[int]` ONLY when every memory-writing instruction
    in `fn` provably writes only to a local `alloca` or a direct `ptr` parameter of `fn`.
    """
    if not fn.blocks:
        return None
    def_map = _build_def_map(fn)
    param_to_idx = {normalize_local_ssa_name(p.name): i for i, p in enumerate(fn.params)}
    written: set[int] = set()

    def _record_dst_root(ssa: str) -> bool:
        root = _trace_ptr_root(ssa, def_map)
        p_idx = param_to_idx.get(root)
        if p_idx is not None:
            if fn.params[p_idx].ty.kind != "ptr":
                return False
            written.add(p_idx)
            return True
        def_inst = def_map.get(root)
        return isinstance(def_inst, UnknownInst) and _strip_lhs(def_inst.raw).startswith("alloca ")

    for blk in fn.blocks:
        for inst in blk.instructions:
            if isinstance(inst, CallInst):
                if inst.callee.startswith(("llvm.memcpy.", "llvm.memmove.", "llvm.memset.")):
                    if inst.args and inst.args[0].ty.kind == "ptr" and inst.args[0].var:
                        if not _record_dst_root(inst.args[0].var):
                            return None
                    else:
                        return None
                elif inst.callee.startswith(("llvm.lifetime.", *_PURE_LLVM_INTRINSIC_PREFIXES)):
                    continue
                else:
                    return None
            elif isinstance(inst, UnknownInst):
                rhs = _strip_lhs(inst.raw)
                if "call " in rhs or "invoke " in rhs or rhs.startswith(("atomicrmw ", "cmpxchg ")):
                    return None
                if "store " in rhs or rhs.startswith("store "):
                    m_st = _ANY_STORE_PTR_RE.search(rhs)
                    if m_st is None or not _record_dst_root(m_st.group(1)):
                        return None
    return written


# ---------------------------------------------------------------------------
# Abstract Transfer Functions
# ---------------------------------------------------------------------------


def _eval_operand(op: Operand, val_env: dict[str, FPState]) -> FPState:
    if op.const_float is not None:
        return fp_state_from_const(op.const_float)
    if op.var is not None:
        return val_env.get(normalize_local_ssa_name(op.var), TOP)
    return TOP


def _transfer_fp_binop(
    inst: FPBinOpInst, val_env: dict[str, FPState]
) -> tuple[FPState, tuple[str, ...]]:
    """Sound IEEE-754 transfer function for `fadd`/`fsub`/`fmul`/`fdiv`/`frem`.

    NEVER emits `ninf` on `fadd`, `fsub`, `fmul`, or `fdiv` (overflow-to-+-Inf trap).
    """
    a = _eval_operand(inst.lhs, val_env)
    b = _eval_operand(inst.rhs, val_env)
    op = inst.op

    if op == "fmul":
        # Self-squaring `x * x` (same SSA variable) is always >= 0 and non-NaN if `x.no_nan`.
        if (
            inst.lhs.var is not None
            and inst.rhs.var is not None
            and normalize_local_ssa_name(inst.lhs.var) == normalize_local_ssa_name(inst.rhs.var)
        ):
            if a.no_nan:
                return NONNEG_NO_NAN, ("nnan",)
            return TOP, ()
        # Distinct operands: prevent `0.0 * Inf = NaN`!
        safe_nnan = (a.is_finite and b.is_finite) or (
            a.no_nan and b.no_nan and a.is_nonzero and b.is_nonzero
        )
        if safe_nnan:
            out_sign: FPSign = "nonneg" if (a.is_nonneg and b.is_nonneg) else "any"
            return FPState(True, False, out_sign), ("nnan",)
        return TOP, ()

    if op == "fadd":
        if a.no_nan and b.no_nan and a.is_nonneg and b.is_nonneg:
            out_sign = "pos" if (a.is_pos or b.is_pos) else "nonneg"
            return FPState(True, False, out_sign), ("nnan",)
        if a.is_finite and b.is_finite:
            return NO_NAN, ("nnan",)
        return TOP, ()

    if op == "fsub":
        if a.is_finite and b.is_finite:
            return NO_NAN, ("nnan",)
        return TOP, ()

    if op == "fdiv":
        # Prevent `0/0` (requires `b != 0`) and `Inf/Inf` (requires `a` finite or `b` finite).
        safe_nnan = (a.is_finite and b.no_nan and b.is_nonzero) or (
            a.is_nonneg and a.no_nan and b.is_pos and b.no_inf
        )
        if safe_nnan:
            out_sign = "nonneg" if (a.is_nonneg and b.is_pos) else "any"
            return FPState(True, False, out_sign), ("nnan",)
        return TOP, ()

    if op == "frem":
        safe_nnan = a.is_finite and b.no_nan and b.is_nonzero
        if safe_nnan:
            return FINITE, ("nnan",)
        return TOP, ()

    return TOP, ()


def _transfer_fp_unary(
    inst: FPUnaryInst, val_env: dict[str, FPState]
) -> tuple[FPState, tuple[str, ...]]:
    """Sound IEEE-754 transfer function for `fneg` (sign-bit flip; never overflows)."""
    a = _eval_operand(inst.val, val_env)
    out_sign: FPSign = "nonzero" if a.is_nonzero else "any"
    out_state = FPState(a.no_nan, a.no_inf, out_sign)
    flags: list[str] = []
    if a.no_nan:
        flags.append("nnan")
    if a.no_inf:
        flags.append("ninf")
    return out_state, tuple(flags)


def _transfer_fcmp(inst: FCmpInst, val_env: dict[str, FPState]) -> tuple[str, ...]:
    """Sound `nnan`/`ninf` conditions for `fcmp` (returns `i1`, never overflows)."""
    a = _eval_operand(inst.lhs, val_env)
    b = _eval_operand(inst.rhs, val_env)
    flags: list[str] = []
    if a.no_nan and b.no_nan:
        flags.append("nnan")
    if a.no_inf and b.no_inf:
        flags.append("ninf")
    return tuple(flags)


def _transfer_fp_intrinsic(
    inst: IntrinsicInst, val_env: dict[str, FPState]
) -> tuple[FPState, tuple[str, ...]]:
    """Sound IEEE-754 transfer function for recognized FP intrinsics."""
    name = inst.name
    if (
        name
        in (
            "fp_maxnum",
            "fp_minnum",
            "fp_maximum",
            "fp_minimum",
            "fp_maxnum_ftz",
            "fp_minnum_ftz",
        )
        and len(inst.args) == 2
    ):
        a = _eval_operand(inst.args[0], val_env)
        b = _eval_operand(inst.args[1], val_env)
        flags: list[str] = []
        if a.no_nan and b.no_nan:
            flags.append("nnan")
        if a.no_inf and b.no_inf:
            flags.append("ninf")
        out = join_fp_state(a, b)
        if name.endswith("_ftz"):
            # Under PTX FTZ, subnormals flush to +/-0.0, so `pos` -> `nonneg`
            # and `nonzero` -> `any`.
            ftz_sign: FPSign = (
                "nonneg" if out.sign == "pos" else ("any" if out.sign == "nonzero" else out.sign)
            )
            out = FPState(out.no_nan, out.no_inf, ftz_sign)
        return out, tuple(flags)

    if name in ("fp_reduce_fmax", "fp_reduce_fmin") and len(inst.args) == 1:
        a = _eval_operand(inst.args[0], val_env)
        flags = []
        if a.no_nan:
            flags.append("nnan")
        if a.no_inf:
            flags.append("ninf")
        return a, tuple(flags)

    if name in ("fp_fabs", "fp_fabs_ftz") and len(inst.args) == 1:
        a = _eval_operand(inst.args[0], val_env)
        if name == "fp_fabs_ftz":
            # Under PTX FTZ, subnormals flush to +0.0, so fabs_ftz is at most `nonneg`.
            out_sign: FPSign = "nonneg" if a.no_nan else "any"
        else:
            out_sign = "pos" if a.is_nonzero else ("nonneg" if a.no_nan else "any")
        flags = []
        if a.no_nan:
            flags.append("nnan")
        if a.no_inf:
            flags.append("ninf")
        return FPState(a.no_nan, a.no_inf, out_sign), tuple(flags)

    if name == "fp_sqrt" and len(inst.args) == 1:
        a = _eval_operand(inst.args[0], val_env)
        if a.no_nan and a.is_nonneg:
            out_sign = "pos" if a.is_pos else "nonneg"
            flags = ["nnan"]
            if a.no_inf:
                flags.append("ninf")
            return FPState(True, a.no_inf, out_sign), tuple(flags)
        return TOP, ()

    if name == "fp_sqrt_ftz" and len(inst.args) == 1:
        a = _eval_operand(inst.args[0], val_env)
        if a.no_nan and a.is_nonneg:
            # Under PTX FTZ (Flush-To-Zero), positive subnormals flush to +0.0 before sqrt,
            # so sqrt_ftz of a strictly positive value can be +0.0 (`nonneg`, never `pos`).
            flags = ["nnan"]
            if a.no_inf:
                flags.append("ninf")
            return FPState(True, a.no_inf, "nonneg"), tuple(flags)
        return TOP, ()

    if name in ("fp_fma", "fp_fma_ftz") and len(inst.args) == 3:
        a = _eval_operand(inst.args[0], val_env)
        b = _eval_operand(inst.args[1], val_env)
        c = _eval_operand(inst.args[2], val_env)
        if a.is_finite and b.is_finite and c.is_finite:
            if name == "fp_fma_ftz":
                # Under PTX FTZ, positive subnormals flush to +0.0, so fma_ftz
                # never produces strictly positive (`pos`), at most `nonneg`.
                out_sign = "nonneg" if (a.is_nonneg and b.is_nonneg and c.is_nonneg) else "any"
            else:
                out_sign = (
                    "pos"
                    if (a.is_nonneg and b.is_nonneg and c.is_pos)
                    else ("nonneg" if (a.is_nonneg and b.is_nonneg and c.is_nonneg) else "any")
                )
            return FPState(True, False, out_sign), ("nnan",)
        return TOP, ()

    if name == "fp_exp" and len(inst.args) == 1:
        a = _eval_operand(inst.args[0], val_env)
        if a.no_nan:
            # exp(-Inf) = +0.0, exp(+Inf) = +Inf, neither is NaN; can overflow to +Inf.
            return FPState(True, False, "nonneg"), ("nnan",)
        return TOP, ()

    if name == "fp_rsqrt_ftz" and len(inst.args) == 1:
        a = _eval_operand(inst.args[0], val_env)
        if a.no_nan and a.is_pos:
            # Under PTX FTZ (Flush-To-Zero), positive subnormals (0 < x < 2^-126) flush
            # to +0.0 before rsqrt, producing +Inf! NEVER emit `ninf` or set `no_inf=True`.
            if a.no_inf:
                return POS_NO_NAN, ("nnan",)
            return NONNEG_NO_NAN, ("nnan",)
        return TOP, ()

    if name == "fp_rsqrt" and len(inst.args) == 1:
        a = _eval_operand(inst.args[0], val_env)
        if a.no_nan and a.is_pos:
            # For all IEEE-754 formats (f16, bf16, f32, f64) without FTZ,
            # 1/sqrt(TRUE_MIN) < MAX, so rsqrt of any finite strictly-positive float is
            # strictly positive and finite.
            if a.no_inf:
                return POS_FINITE, ("nnan", "ninf")
            # rsqrt(+Inf) = 0.0 -> nonneg, no_nan, but input may be +Inf so no `ninf`.
            return NONNEG_NO_NAN, ("nnan",)
        return TOP, ()

    return TOP, ()


def _transfer_cast(
    inst: CastInst,
    val_env: dict[str, FPState],
    query_int_sign: IntSignQuery | None,
) -> FPState:
    if inst.op == "fpext":
        return _eval_operand(inst.val, val_env)
    if inst.op == "fptrunc":
        src = _eval_operand(inst.val, val_env)
        if not src.no_nan:
            return TOP
        # Narrowing can overflow to +-Inf and underflow positive values to 0.0.
        out_sign: FPSign = "nonneg" if src.is_nonneg else "any"
        return FPState(True, False, out_sign)
    if inst.op in ("sitofp", "uitofp"):
        is_unsigned = inst.op == "uitofp"
        is_pos = False
        is_nonneg = is_unsigned
        fits_half = False
        if inst.val.const_int is not None:
            cv = inst.val.const_int
            is_pos = cv > 0
            is_nonneg = cv >= 0
            fits_half = (0 <= cv <= 65504) if is_unsigned else (-65504 <= cv <= 65504)
        elif query_int_sign is not None:
            q_pos, q_nonneg, q_half = query_int_sign(inst.val, is_unsigned)
            is_pos = q_pos
            is_nonneg = is_unsigned or q_nonneg
            fits_half = q_half

        # `2^64 ~ 1.84e19 << FLT_MAX (3.4e38) / BF16_MAX (3.39e38)`,
        # so all i<=64 -> float / double / bfloat are finite. Only IEEE `half` (max 65504)
        # can overflow from integers! Fail closed (`src_bits = 128`) if `src_ty` is not `int`.
        src_bits = inst.src_ty.bits if inst.src_ty.kind == "int" else 128
        is_half = inst.dst_ty.bits == 16 and "half" in inst.dst_ty.raw
        is_finite = (src_bits <= 64) and (not is_half or fits_half)
        out_sign = "pos" if is_pos else ("nonneg" if is_nonneg else "any")
        return FPState(True, is_finite, out_sign)
    return TOP


# ---------------------------------------------------------------------------
# Function-Level Fixed-Point Analysis
# ---------------------------------------------------------------------------


def _compute_rpo(fn: VIRFunction) -> tuple[list[str], dict[str, list[str]]]:
    """Compute reverse postorder of reachable blocks and predecessor map."""
    if not fn.blocks:
        return [], {}
    bmap = fn.block_map()
    preds: dict[str, list[str]] = {b.label: [] for b in fn.blocks}
    visited: set[str] = set()
    postorder: list[str] = []

    def dfs(lbl: str) -> None:
        if lbl in visited or lbl not in bmap:
            return
        visited.add(lbl)
        term = bmap[lbl].terminator
        succs: list[str] = []
        if isinstance(term, BrTerm):
            succs = [term.target]
        elif isinstance(term, CondBrTerm):
            succs = [term.true_target, term.false_target]
        for s in succs:
            if s in bmap:
                preds[s].append(lbl)
                dfs(s)
        postorder.append(lbl)

    dfs(fn.blocks[0].label)
    postorder.reverse()
    return postorder, preds


def _join_env_dicts(a: dict[str, FPState], b: dict[str, FPState]) -> dict[str, FPState]:
    """Join two SSA/root -> FPState environments (missing key means TOP)."""
    out: dict[str, FPState] = {}
    for k in a.keys() & b.keys():
        j = join_fp_state(a[k], b[k])
        if j != TOP:
            out[k] = j
    return out


def _join_ptr_ty_dicts(
    a: dict[str, str], b: dict[str, str], active_roots: set[str] | frozenset[str]
) -> tuple[dict[str, str], set[str]]:
    """Join tracked scalar FP element types across predecessors.

    Returns `(merged_ty, conflicting_roots)` where any root accessed/stored with
    two different FP scalar widths on incoming paths is marked conflicting so
    its `ptr_env` entry is invalidated.
    """
    out: dict[str, str] = {}
    conflicts: set[str] = set()
    for k in active_roots:
        ta = a.get(k)
        tb = b.get(k)
        if ta is None and tb is None:
            continue
        if ta is None:
            assert tb is not None
            out[k] = tb
        elif tb is None or ta == tb:
            out[k] = ta
        else:
            conflicts.add(k)
    return out, conflicts


def analyze_function_fp(
    fn: VIRFunction,
    *,
    fn_display_name: str,
    disjoint_ptr_pairs: set[tuple[str, str]],
    callee_fp_requires: dict[str, list[FPRequiresSummary]],
    callee_written_params: dict[str, set[int] | None] | None = None,
    callee_fp_ensures: dict[str, FPEnsuresSummary] | None = None,
    failed_z3_call_sites: set[int] | None = None,
    gpu_launch_sites: dict[int, list[tuple[str, tuple[Operand, ...]]]] | None = None,
    query_int_sign: IntSignQuery | None = None,
    norm_loc: Callable[[SourceLoc | None], SourceLoc | None] | None = None,
    infer_return_ensures: bool = False,
) -> FPAnalysisResult:
    """Run sound IEEE-754 abstract interpretation on `fn`.

    Returns obligations (`prove_*`, `ensures_*`, and `call_requires`), `axiom_*` records,
    proven per-instruction `fp_fast_math_flags` (`ir_line -> ("nnan", ...)`), and
    verified interprocedural `fp_ensures` summary.
    """
    result = FPAnalysisResult()
    if not fn.blocks:
        return result

    param_to_idx: dict[str, int] = {
        normalize_local_ssa_name(p.name): idx for idx, p in enumerate(fn.params)
    }
    fn_norm_loc = norm_loc(fn.loc) if norm_loc else fn.loc
    mojo_param_names = extract_mojo_param_names(fn_norm_loc)
    param_ssa_to_mojo: dict[str, str] = {
        normalize_local_ssa_name(p.name): mojo_param_names[idx]
        for idx, p in enumerate(fn.params)
        if idx < len(mojo_param_names)
    }
    has_val_ensures = False
    ensured_param_ptrs: set[int] = set()
    ensured_ptr_roots: set[str] = set()
    saw_any_ensures = False

    bmap = fn.block_map()
    def_map = _build_def_map(fn)
    rpo, preds = _compute_rpo(fn)
    if not rpo:
        return result

    def _resolve_fp_var_name(op: Operand, *, is_ptr: bool, loc: SourceLoc | None) -> str | None:
        if op.var:
            if is_ptr:
                root = _trace_ptr_root(op.var, def_map)
                if root in param_ssa_to_mojo:
                    return param_ssa_to_mojo[root]
            else:
                ssa = normalize_local_ssa_name(op.var)
                if ssa in param_ssa_to_mojo:
                    return param_ssa_to_mojo[ssa]
                def_inst = def_map.get(ssa)
                if isinstance(def_inst, CastInst) and def_inst.op in ("fpext", "fptrunc"):
                    if def_inst.val.var:
                        inner = normalize_local_ssa_name(def_inst.val.var)
                        if inner in param_ssa_to_mojo:
                            return param_ssa_to_mojo[inner]
                elif isinstance(def_inst, UnknownInst):
                    m_ld = _FP_LOAD_PTR_RE.search(def_inst.raw)
                    if m_ld:
                        root = _trace_ptr_root(m_ld.group(1), def_map)
                        if root in param_ssa_to_mojo:
                            return param_ssa_to_mojo[root]
        snip = read_source_line(loc)
        if snip:
            m_sn = re.search(
                r"(?:prove|ensures)_(?:isfinite|positive|nonneg)\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
                snip,
            )
            if m_sn:
                return m_sn.group(1)
        return None

    # Entry-proven disjoint pairs (e.g., from `param_noalias`). Local
    # `requires_disjoint`/`axiom_disjoint` contracts are tracked flow-sensitively
    # inside `_step_block` and intersected across CFG join points so conditional
    # disjointness never leaks into sibling branches.
    entry_disjoint_set: set[tuple[str, str]] = set()
    for ra, rb in disjoint_ptr_pairs:
        if ra != rb:
            entry_disjoint_set.add((ra, rb))
            entry_disjoint_set.add((rb, ra))
    entry_disjoint = frozenset(entry_disjoint_set)

    def _step_block(
        blk: BasicBlock,
        in_val: dict[str, FPState],
        in_ptr: dict[str, FPState],
        in_ptr_ty: dict[str, str],
        in_disjoint: frozenset[tuple[str, str]],
        pred_out_val: dict[str, dict[str, FPState]],
        *,
        emit_outputs: bool,
    ) -> tuple[
        dict[str, FPState],
        dict[str, FPState],
        dict[str, str],
        frozenset[tuple[str, str]],
    ]:
        val_env = dict(in_val)
        ptr_env = dict(in_ptr)
        ptr_ty = dict(in_ptr_ty)
        disjoint_env = set(in_disjoint)
        splat_lane0: dict[str, FPState] = {}
        packed_int_loads: dict[str, tuple[str, FPState, str | None, int]] = {}
        packed_fp_bits: dict[str, tuple[FPState, str, int]] = {}

        def _are_disjoint(r1: str, r2: str) -> bool:
            return r1 != r2 and (r1, r2) in disjoint_env

        def _pin_packed_loads_ty(root: str, elem_ty: str) -> None:
            for k, (r, st, s_ty, bits) in list(packed_int_loads.items()):
                if r == root:
                    if s_ty is None:
                        packed_int_loads[k] = (r, st, elem_ty, bits)
                    elif s_ty != elem_ty:
                        packed_int_loads.pop(k, None)

        def _invalidate_ptr_root(root: str) -> None:
            cur_ty = ptr_ty.get(root)
            if cur_ty is not None:
                _pin_packed_loads_ty(root, cur_ty)
            ptr_env.pop(root, None)
            ptr_ty.pop(root, None)

        def _clear_ptr_env() -> None:
            for r, cur_ty in list(ptr_ty.items()):
                _pin_packed_loads_ty(r, cur_ty)
            ptr_env.clear()
            ptr_ty.clear()

        for inst in blk.instructions:
            if isinstance(inst, PtrContractInst):
                if (
                    inst.kind in ("requires_disjoint", "axiom_disjoint")
                    and inst.ptr_a.var
                    and inst.ptr_b is not None
                    and inst.ptr_b.var
                ):
                    ra = _trace_ptr_root(inst.ptr_a.var, def_map)
                    rb = _trace_ptr_root(inst.ptr_b.var, def_map)
                    if ra != rb:
                        disjoint_env.add((ra, rb))
                        disjoint_env.add((rb, ra))
                continue
            if isinstance(inst, PhiInst):
                if inst.ty.kind == "float":
                    states: list[FPState] = []
                    for op, pred_lbl in inst.incoming:
                        if pred_lbl not in pred_out_val:
                            continue
                        states.append(_eval_operand(op, pred_out_val[pred_lbl]))
                    if states:
                        merged = states[0]
                        for st in states[1:]:
                            merged = join_fp_state(merged, st)
                        if merged != TOP:
                            val_env[normalize_local_ssa_name(inst.dest)] = merged
                        else:
                            val_env.pop(normalize_local_ssa_name(inst.dest), None)
                continue

            if isinstance(inst, FPContractInst):
                role = fp_contract_role(inst.kind)
                req = fp_contract_req_kind(inst.kind)
                req_state = fp_state_for_req(req)
                loc = norm_loc(inst.loc) if norm_loc else inst.loc

                if role in ("requires", "axiom"):
                    if role == "axiom" and emit_outputs:
                        result.axioms.append(
                            (
                                inst.reason or inst.kind,
                                loc,
                                f"{inst.kind}({inst.val})",
                            )
                        )
                    if inst.is_ptr_elems:
                        if inst.val.var:
                            root = _trace_ptr_root(inst.val.var, def_map)
                            if inst.ptr_elem_ty is not None:
                                prev_ty = ptr_ty.get(root)
                                if prev_ty is not None and prev_ty != inst.ptr_elem_ty:
                                    _invalidate_ptr_root(root)
                                else:
                                    cur = ptr_env.get(root, TOP)
                                    ptr_env[root] = meet_fp_state(cur, req_state)
                                    ptr_ty[root] = inst.ptr_elem_ty
                                    _pin_packed_loads_ty(root, inst.ptr_elem_ty)
                            else:
                                cur = ptr_env.get(root, TOP)
                                ptr_env[root] = meet_fp_state(cur, req_state)
                    elif inst.val.var:
                        var = normalize_local_ssa_name(inst.val.var)
                        cur = val_env.get(var, TOP)
                        val_env[var] = meet_fp_state(cur, req_state)
                elif role in ("prove", "ensures") and emit_outputs:
                    nonlocal has_val_ensures, saw_any_ensures
                    if inst.is_ptr_elems:
                        ptr_root = _trace_ptr_root(inst.val.var, def_map) if inst.val.var else None
                        if ptr_root is not None:
                            cur_ty = ptr_ty.get(ptr_root)
                            if (
                                inst.ptr_elem_ty is not None
                                and cur_ty is not None
                                and cur_ty != inst.ptr_elem_ty
                            ):
                                actual = TOP
                            else:
                                actual = ptr_env.get(ptr_root, TOP)
                        else:
                            actual = TOP
                    else:
                        ptr_root = None
                        actual = _eval_operand(inst.val, val_env)
                    ok = fp_state_satisfies(actual, req_state)
                    ob_kind: Literal["prove", "ensures"] = (
                        "ensures" if role == "ensures" else "prove"
                    )
                    detail = (
                        f"{inst.kind}({inst.val}) proven"
                        if ok
                        else f"{inst.kind}({inst.val}) failed: "
                        f"abstract state {actual} does not satisfy {req}"
                    )
                    if ok:
                        fp_hint = None
                        fp_cands = ()
                    else:
                        var_name = _resolve_fp_var_name(inst.val, is_ptr=inst.is_ptr_elems, loc=loc)
                        target_lbl = f"`{var_name}`" if var_name else f"`{inst.val}`"
                        fp_hint = (
                            f"Floating-point value {target_lbl} could not be proven `{req}` "
                            f"(state: {actual}); add `requires_{req}({var_name or 'x'})` "
                            "or guard against NaN/Inf/sign before use."
                        )
                        fp_cands = build_candidate_preconditions(
                            status="FAILED",
                            kind=ob_kind,
                            detail=detail,
                            counterexample={},
                            source_snippet=read_source_line(loc),
                            fp_req_kind=req,
                            fp_var_name=var_name,
                        )
                    result.obligations.append(
                        ObligationResult(
                            kind=ob_kind,
                            function=fn_display_name,
                            loc=loc,
                            status="PROVEN" if ok else "FAILED",
                            detail=detail,
                            hint=fp_hint,
                            candidate_preconditions=fp_cands,
                        )
                    )
                    if role == "ensures":
                        saw_any_ensures = True
                        if not inst.is_ptr_elems:
                            has_val_ensures = True
                        elif ptr_root is not None:
                            ensured_ptr_roots.add(ptr_root)
                            p_idx = param_to_idx.get(ptr_root)
                            if p_idx is not None:
                                ensured_param_ptrs.add(p_idx)
                continue

            if isinstance(inst, ContractInst) and inst.kind in ("requires", "axiom"):
                for ssa_var, ref_st in _extract_fcmp_refinements(inst.cond, def_map):
                    var = normalize_local_ssa_name(ssa_var)
                    val_env[var] = meet_fp_state(val_env.get(var, TOP), ref_st)
                continue

            if isinstance(inst, FPBinOpInst):
                out_st, flags = _transfer_fp_binop(inst, val_env)
                dest = normalize_local_ssa_name(inst.dest)
                if out_st != TOP:
                    val_env[dest] = out_st
                else:
                    val_env.pop(dest, None)
                if emit_outputs and flags and inst.ir_line > 0:
                    result.fp_fast_math_flags[inst.ir_line] = flags
                continue

            if isinstance(inst, FPUnaryInst):
                out_st, flags = _transfer_fp_unary(inst, val_env)
                dest = normalize_local_ssa_name(inst.dest)
                if out_st != TOP:
                    val_env[dest] = out_st
                else:
                    val_env.pop(dest, None)
                if emit_outputs and flags and inst.ir_line > 0:
                    result.fp_fast_math_flags[inst.ir_line] = flags
                continue

            if isinstance(inst, FCmpInst):
                flags = _transfer_fcmp(inst, val_env)
                if emit_outputs and flags and inst.ir_line > 0:
                    result.fp_fast_math_flags[inst.ir_line] = flags
                continue

            if isinstance(inst, SelectInst):
                if inst.ty.kind == "float":
                    t_st = _eval_operand(inst.true_val, val_env)
                    f_st = _eval_operand(inst.false_val, val_env)
                    out_st = join_fp_state(t_st, f_st)
                    dest = normalize_local_ssa_name(inst.dest)
                    if out_st != TOP:
                        val_env[dest] = out_st
                    else:
                        val_env.pop(dest, None)
                    flags_list: list[str] = []
                    if t_st.no_nan and f_st.no_nan:
                        flags_list.append("nnan")
                    if t_st.no_inf and f_st.no_inf:
                        flags_list.append("ninf")
                    if emit_outputs and flags_list and inst.ir_line > 0:
                        result.fp_fast_math_flags[inst.ir_line] = tuple(flags_list)
                continue

            if isinstance(inst, CastInst):
                dest = normalize_local_ssa_name(inst.dest)
                if inst.op == "bitcast":
                    src_bits = _type_total_bits(inst.src_ty)
                    dst_bits = _type_total_bits(inst.dst_ty)
                    if src_bits is not None and dst_bits is not None and src_bits == dst_bits:
                        if inst.src_ty.kind == "float" and inst.dst_ty.kind != "float":
                            st = _eval_operand(inst.val, val_env)
                            elem_ty = _fp_scalar_elem_type(inst.src_ty.raw)
                            if elem_ty is not None:
                                packed_fp_bits[dest] = (st, elem_ty, dst_bits)
                            else:
                                packed_fp_bits.pop(dest, None)
                            packed_int_loads.pop(dest, None)
                        elif inst.src_ty.kind != "float" and inst.dst_ty.kind == "float":
                            dst_elem = _fp_scalar_elem_type(inst.dst_ty.raw)
                            out_st = TOP
                            if dst_elem is not None and inst.val.var is not None:
                                src_var = normalize_local_ssa_name(inst.val.var)
                                if src_var in packed_fp_bits:
                                    fp_st, fp_elem, fp_bits = packed_fp_bits[src_var]
                                    if fp_bits == dst_bits and fp_elem == dst_elem:
                                        out_st = fp_st
                                elif src_var in packed_int_loads:
                                    root, snap_st, snap_ty, load_bits = packed_int_loads[src_var]
                                    if load_bits == dst_bits:
                                        cur_ptr_ty = ptr_ty.get(root)
                                        if (snap_ty is not None and snap_ty != dst_elem) or (
                                            cur_ptr_ty is not None and cur_ptr_ty != dst_elem
                                        ):
                                            _invalidate_ptr_root(root)
                                            out_st = TOP
                                        else:
                                            if root in ptr_env:
                                                ptr_ty[root] = dst_elem
                                            _pin_packed_loads_ty(root, dst_elem)
                                            out_st = snap_st
                            if out_st != TOP:
                                val_env[dest] = out_st
                            else:
                                val_env.pop(dest, None)
                        elif inst.src_ty.kind == "float" and inst.dst_ty.kind == "float":
                            src_elem = _fp_scalar_elem_type(inst.src_ty.raw)
                            dst_elem = _fp_scalar_elem_type(inst.dst_ty.raw)
                            if src_elem is not None and src_elem == dst_elem:
                                out_st = _eval_operand(inst.val, val_env)
                            else:
                                out_st = TOP
                            if out_st != TOP:
                                val_env[dest] = out_st
                            else:
                                val_env.pop(dest, None)
                        else:
                            if inst.val.var is not None:
                                src_var = normalize_local_ssa_name(inst.val.var)
                                if (
                                    src_var in packed_fp_bits
                                    and packed_fp_bits[src_var][2] == dst_bits
                                ):
                                    packed_fp_bits[dest] = packed_fp_bits[src_var]
                                else:
                                    packed_fp_bits.pop(dest, None)
                                if (
                                    src_var in packed_int_loads
                                    and packed_int_loads[src_var][3] == dst_bits
                                ):
                                    packed_int_loads[dest] = packed_int_loads[src_var]
                                else:
                                    packed_int_loads.pop(dest, None)
                            else:
                                packed_fp_bits.pop(dest, None)
                                packed_int_loads.pop(dest, None)
                    else:
                        if inst.dst_ty.kind == "float":
                            val_env.pop(dest, None)
                        else:
                            packed_fp_bits.pop(dest, None)
                            packed_int_loads.pop(dest, None)
                    continue
                if inst.dst_ty.kind == "float":
                    out_st = _transfer_cast(inst, val_env, query_int_sign)
                    if out_st != TOP:
                        val_env[dest] = out_st
                    else:
                        val_env.pop(dest, None)
                continue

            if isinstance(inst, IntrinsicInst):
                if inst.name.startswith("fp_") and inst.name != "fp_is_fpclass":
                    out_st, flags = _transfer_fp_intrinsic(inst, val_env)
                    dest = normalize_local_ssa_name(inst.dest)
                    if out_st != TOP:
                        val_env[dest] = out_st
                    else:
                        val_env.pop(dest, None)
                    if emit_outputs and flags and inst.ir_line > 0:
                        result.fp_fast_math_flags[inst.ir_line] = flags
                continue

            if isinstance(inst, CallInst):
                # 1) Interprocedural float precondition checks (`call_requires`).
                #    Evaluate in both fixed-point and final passes so `fp_reqs_ok`
                #    gates `callee_fp_ensures` propagation monotonically.
                fp_reqs_ok = True
                fp_targets: list[tuple[str, tuple[Operand, ...]]] = (
                    list(gpu_launch_sites[id(inst)])
                    if (gpu_launch_sites is not None and id(inst) in gpu_launch_sites)
                    else [(inst.callee, inst.args)]
                )
                for target_callee, call_args in fp_targets:
                    if target_callee not in callee_fp_requires:
                        continue
                    loc = norm_loc(inst.loc) if norm_loc else inst.loc
                    for req_sum in callee_fp_requires[target_callee]:
                        if req_sum.param_idx < 0:
                            arg: Operand | None = None
                            arg_str = "<non-parameter expression>"
                            actual = TOP
                            ok = False
                            fp_reqs_ok = False
                        elif req_sum.param_idx >= len(call_args):
                            arg = None
                            arg_str = f"param#{req_sum.param_idx}"
                            actual = TOP
                            ok = False
                            fp_reqs_ok = False
                        else:
                            arg = call_args[req_sum.param_idx]
                            arg_str = (
                                f"{arg}#{'/'.join(str(i) for i in req_sum.field_path)}"
                                if req_sum.field_path
                                else str(arg)
                            )
                            if req_sum.is_ptr_elems:
                                if arg.var:
                                    caller_root = _trace_ptr_root(
                                        arg.var, def_map, initial_path=req_sum.field_path
                                    )
                                    caller_ty = ptr_ty.get(caller_root)
                                    if (
                                        req_sum.required_ptr_ty is not None
                                        and caller_ty is not None
                                        and caller_ty != req_sum.required_ptr_ty
                                    ):
                                        actual = TOP
                                    else:
                                        actual = ptr_env.get(caller_root, TOP)
                                else:
                                    actual = TOP
                            else:
                                actual = _eval_operand(arg, val_env)
                            ok = fp_state_satisfies(actual, req_sum.required_state)
                            if not ok:
                                fp_reqs_ok = False
                        if emit_outputs:
                            c_loc = norm_loc(req_sum.loc) if norm_loc else req_sum.loc
                            c_snip = read_source_line(c_loc) if c_loc is not None else None
                            if req_sum.param_idx < 0:
                                detail = (
                                    f"call to {target_callee}: {req_sum.label} on non-parameter "
                                    "expression cannot be verified at call site"
                                )
                            elif arg is None:
                                detail = (
                                    f"call to {target_callee}: {req_sum.label}({arg_str})"
                                    f" failed (missing argument at index {req_sum.param_idx})"
                                )
                            elif ok:
                                detail = (
                                    f"call to {target_callee}: {req_sum.label}({arg_str}) proven"
                                )
                            else:
                                detail = (
                                    f"call to {target_callee}: {req_sum.label}({arg_str})"
                                    f" failed (caller state {actual})"
                                )
                            if ok:
                                fp_call_hint = None
                                fp_call_cands = ()
                            else:
                                var_name = (
                                    _resolve_fp_var_name(arg, is_ptr=req_sum.is_ptr_elems, loc=None)
                                    if arg is not None
                                    else None
                                )
                                req_kind = fp_contract_req_kind(req_sum.label)
                                fp_call_hint = (
                                    f"Caller does not establish `{target_callee}` float "
                                    f"precondition `{req_sum.label}` (state: {actual}); "
                                    f"add `requires_{req_kind}({var_name or 'x'})` or guard "
                                    "before calling."
                                )
                                fp_call_cands = build_candidate_preconditions(
                                    status="FAILED",
                                    kind="call_requires",
                                    detail=detail,
                                    counterexample={},
                                    callee_name=target_callee,
                                    callee_snippet=c_snip,
                                    source_snippet=read_source_line(loc),
                                    fp_req_kind=req_kind,
                                    fp_var_name=var_name,
                                )
                            result.obligations.append(
                                ObligationResult(
                                    kind="call_requires",
                                    function=fn_display_name,
                                    loc=loc,
                                    status="PROVEN" if ok else "FAILED",
                                    detail=detail,
                                    callee_loc=c_loc,
                                    callee_snippet=c_snip,
                                    hint=fp_call_hint,
                                    candidate_preconditions=fp_call_cands,
                                )
                            )
                # 2) Aliasing soundness: a call that may mutate memory invalidates tracked
                #    pointer element states unless it is a known pure/read-only LLVM
                #    intrinsic or a memory intrinsic writing only to a proven-disjoint dst.
                if ptr_env:
                    if inst.callee.startswith(("llvm.memcpy.", "llvm.memmove.", "llvm.memset.")):
                        # Only arg 0 is written by memcpy/memmove/memset.
                        if inst.args and inst.args[0].ty.kind == "ptr" and inst.args[0].var:
                            dst_root = _trace_ptr_root(inst.args[0].var, def_map)
                            for root in list(ptr_env):
                                if not _are_disjoint(root, dst_root):
                                    _invalidate_ptr_root(root)
                        else:
                            _clear_ptr_env()
                    elif inst.callee.startswith("llvm.lifetime."):
                        if len(inst.args) >= 2 and inst.args[1].var:
                            dst_root = _trace_ptr_root(inst.args[1].var, def_map)
                            _invalidate_ptr_root(dst_root)
                    elif inst.callee.startswith(_PURE_LLVM_INTRINSIC_PREFIXES):
                        pass
                    elif (
                        callee_written_params is not None
                        and inst.callee in callee_written_params
                        and callee_written_params[inst.callee] is not None
                    ):
                        written_idxs = callee_written_params[inst.callee]
                        assert written_idxs is not None
                        for p_idx in written_idxs:
                            if p_idx < len(inst.args):
                                arg = inst.args[p_idx]
                                if arg.ty.kind == "ptr" and arg.var:
                                    dst_root = _trace_ptr_root(arg.var, def_map)
                                    for root in list(ptr_env):
                                        if not _are_disjoint(root, dst_root):
                                            _invalidate_ptr_root(root)
                                else:
                                    _clear_ptr_env()
                                    break
                            else:
                                _clear_ptr_env()
                                break
                    else:
                        # Any other call (including calls taking struct/Span args or
                        # opaque 0-arg mutators) may mutate aliased/escaped memory.
                        _clear_ptr_env()

                # 3) Interprocedural verified FP postcondition propagation (`callee_fp_ensures`).
                #    Applied strictly AFTER Step 2 write-param invalidation and gated on
                #    callee verification (enforced by caller passing only verified summaries),
                #    satisfied FP `call_requires`, AND satisfied Z3 `call_requires`.
                ens_sum = callee_fp_ensures.get(inst.callee) if callee_fp_ensures else None
                z3_reqs_ok = failed_z3_call_sites is None or id(inst) not in failed_z3_call_sites
                if ens_sum is not None and fp_reqs_ok and z3_reqs_ok:
                    if inst.dest is not None and ens_sum.return_val_state != TOP:
                        dest = normalize_local_ssa_name(inst.dest)
                        val_env[dest] = meet_fp_state(
                            val_env.get(dest, TOP), ens_sum.return_val_state
                        )
                    if inst.dest is not None and ens_sum.return_ptr_state != TOP:
                        dest = normalize_local_ssa_name(inst.dest)
                        prev_ret_ty = ptr_ty.get(dest)
                        if (
                            ens_sum.return_ptr_ty is not None
                            and prev_ret_ty is not None
                            and prev_ret_ty != ens_sum.return_ptr_ty
                        ):
                            _invalidate_ptr_root(dest)
                        else:
                            ptr_env[dest] = meet_fp_state(
                                ptr_env.get(dest, TOP), ens_sum.return_ptr_state
                            )
                            if ens_sum.return_ptr_ty is not None:
                                ptr_ty[dest] = ens_sum.return_ptr_ty
                                _pin_packed_loads_ty(dest, ens_sum.return_ptr_ty)
                    for p_idx, p_state, p_ty in ens_sum.param_ptr_ensures:
                        if p_idx < len(inst.args):
                            arg_var = inst.args[p_idx].var
                            if arg_var:
                                root = _trace_ptr_root(arg_var, def_map)
                                prev_ty = ptr_ty.get(root)
                                if p_ty is not None and prev_ty is not None and prev_ty != p_ty:
                                    _invalidate_ptr_root(root)
                                else:
                                    ptr_env[root] = meet_fp_state(ptr_env.get(root, TOP), p_state)
                                    if p_ty is not None:
                                        ptr_ty[root] = p_ty
                                        _pin_packed_loads_ty(root, p_ty)
                continue

            if isinstance(inst, UnknownInst):
                rhs = _strip_lhs(inst.raw)
                # Float load: inherit tracked pointer-element state if base root is tracked
                # and scalar FP width matches any prior FP access/store on this root.
                if inst.dest is not None and inst.ty.kind == "float" and rhs.startswith("load"):
                    m_ld = _FP_LOAD_PTR_RE.search(rhs)
                    if m_ld is not None:
                        root = _trace_ptr_root(m_ld.group(1), def_map)
                        dest = normalize_local_ssa_name(inst.dest)
                        if root in ptr_env:
                            ld_elem_ty = _fp_scalar_elem_type(inst.ty.raw)
                            prev_ty = ptr_ty.get(root)
                            if ld_elem_ty is None or (
                                prev_ty is not None and prev_ty != ld_elem_ty
                            ):
                                # Mixed-width FP type-punning: fail closed.
                                _invalidate_ptr_root(root)
                                val_env.pop(dest, None)
                            else:
                                ptr_ty[root] = ld_elem_ty
                                _pin_packed_loads_ty(root, ld_elem_ty)
                                st = ptr_env[root]
                                if st != TOP:
                                    val_env[dest] = st
                                else:
                                    val_env.pop(dest, None)
                        else:
                            val_env.pop(dest, None)
                    continue

                # Packed integer load (`i16`/`i32`/`i64`/`i128`/`<N x iM>`) from a tracked
                # FP pointer root: snapshot state at load time for subsequent `bitcast`.
                if inst.dest is not None and inst.ty.kind != "float" and rhs.startswith("load"):
                    load_bits = _type_total_bits(inst.ty)
                    m_ld = _FP_LOAD_PTR_RE.search(rhs)
                    dest = normalize_local_ssa_name(inst.dest)
                    if load_bits is not None and m_ld is not None:
                        root = _trace_ptr_root(m_ld.group(1), def_map)
                        if root in ptr_env and ptr_env[root] != TOP:
                            packed_int_loads[dest] = (
                                root,
                                ptr_env[root],
                                ptr_ty.get(root),
                                load_bits,
                            )
                        else:
                            packed_int_loads.pop(dest, None)
                    else:
                        packed_int_loads.pop(dest, None)
                    packed_fp_bits.pop(dest, None)
                    continue

                # SIMD splat / extractelement propagation (sound lane tracking).
                if inst.dest is not None:
                    m_ins = _INSERTELEMENT_LANE0_RE.match(rhs)
                    if m_ins is not None:
                        elem_s = m_ins.group(1).strip()
                        if elem_s.startswith("%"):
                            elem_st = val_env.get(normalize_local_ssa_name(elem_s), TOP)
                        else:
                            fv = _parse_float_literal(elem_s)
                            elem_st = fp_state_from_const(fv) if fv is not None else TOP
                        if elem_st != TOP:
                            splat_lane0[normalize_local_ssa_name(inst.dest)] = elem_st
                        continue
                    m_shuf = _SHUFFLE_SPLAT0_RE.match(rhs)
                    if m_shuf is not None:
                        src_v = normalize_local_ssa_name(m_shuf.group(1))
                        st = splat_lane0.get(src_v, val_env.get(src_v, TOP))
                        if st != TOP:
                            val_env[normalize_local_ssa_name(inst.dest)] = st
                        continue
                    m_ext = _EXTRACTELEMENT_RE.match(rhs)
                    if m_ext is not None:
                        src_v = normalize_local_ssa_name(m_ext.group(1))
                        st = val_env.get(src_v, TOP)
                        if st != TOP:
                            val_env[normalize_local_ssa_name(inst.dest)] = st
                        continue

                # Any store: invalidate possibly-aliasing tracked pointer roots!
                if "store " in rhs or rhs.startswith("store "):
                    m_fp_st = _STORE_RE.search(rhs)
                    if m_fp_st is not None:
                        st_elem_ty = _fp_scalar_elem_type(m_fp_st.group(1))
                        val_raw, dst_ssa = m_fp_st.group(2).strip(), m_fp_st.group(3)
                        dst_root = _trace_ptr_root(dst_ssa, def_map)
                        if val_raw.startswith("%"):
                            stored_st = val_env.get(normalize_local_ssa_name(val_raw), TOP)
                        else:
                            fv = _parse_float_literal(val_raw)
                            stored_st = fp_state_from_const(fv) if fv is not None else TOP
                        for root in list(ptr_env):
                            if not _are_disjoint(root, dst_root):
                                prev_ty = ptr_ty.get(root)
                                if st_elem_ty is None or (
                                    prev_ty is not None and prev_ty != st_elem_ty
                                ):
                                    # Mixed-width FP store type-punning: invalidate `ptr_env`.
                                    if st_elem_ty is not None:
                                        _pin_packed_loads_ty(root, st_elem_ty)
                                    _invalidate_ptr_root(root)
                                else:
                                    merged = join_fp_state(ptr_env[root], stored_st)
                                    if merged == TOP:
                                        _pin_packed_loads_ty(root, st_elem_ty)
                                        _invalidate_ptr_root(root)
                                    else:
                                        ptr_env[root] = merged
                                        ptr_ty[root] = st_elem_ty
                                        _pin_packed_loads_ty(root, st_elem_ty)
                    else:
                        m_pk_st = _PACKED_INT_STORE_RE.search(rhs)
                        pk_info: tuple[FPState, str, int] | None = None
                        if m_pk_st is not None:
                            pk_ty_bits = _raw_int_type_bits(m_pk_st.group(1))
                            pk_val_var = normalize_local_ssa_name(m_pk_st.group(2))
                            cand = packed_fp_bits.get(pk_val_var)
                            if (
                                cand is not None
                                and pk_ty_bits is not None
                                and cand[2] == pk_ty_bits
                            ):
                                pk_info = cand
                        if m_pk_st is not None and pk_info is not None:
                            stored_st, st_elem_ty, _pk_bits = pk_info
                            dst_root = _trace_ptr_root(m_pk_st.group(3), def_map)
                            for root in list(ptr_env):
                                if not _are_disjoint(root, dst_root):
                                    prev_ty = ptr_ty.get(root)
                                    if prev_ty is not None and prev_ty != st_elem_ty:
                                        _pin_packed_loads_ty(root, st_elem_ty)
                                        _invalidate_ptr_root(root)
                                    else:
                                        merged = join_fp_state(ptr_env[root], stored_st)
                                        if merged == TOP:
                                            _pin_packed_loads_ty(root, st_elem_ty)
                                            _invalidate_ptr_root(root)
                                        else:
                                            ptr_env[root] = merged
                                            ptr_ty[root] = st_elem_ty
                                            _pin_packed_loads_ty(root, st_elem_ty)
                        else:
                            m_any_st = _ANY_STORE_PTR_RE.search(rhs)
                            if m_any_st is not None:
                                dst_root = _trace_ptr_root(m_any_st.group(1), def_map)
                                for root in list(ptr_env):
                                    if not _are_disjoint(root, dst_root):
                                        _invalidate_ptr_root(root)
                            else:
                                # Unparsed store: conservatively invalidate all tracked pointers.
                                _clear_ptr_env()
                    continue

                # Indirect calls, invoke, callbr, or atomic RMW/cmpxchg can mutate aliased memory.
                if ptr_env and (
                    "call " in rhs
                    or "invoke " in rhs
                    or "callbr " in rhs
                    or rhs.startswith(("atomicrmw ", "cmpxchg "))
                ):
                    _clear_ptr_env()
                    continue

        return val_env, ptr_env, ptr_ty, frozenset(disjoint_env)

    # Fixed-point iteration over reachable blocks in RPO order.
    # Because the lattice height is finite (<= 4 per SSA value/root), this converges rapidly.
    block_out_val: dict[str, dict[str, FPState]] = {}
    block_out_ptr: dict[str, dict[str, FPState]] = {}
    block_out_ptr_ty: dict[str, dict[str, str]] = {}
    block_out_disjoint: dict[str, frozenset[tuple[str, str]]] = {}
    max_iters = max(12, len(rpo) * 4)

    def _merge_preds(
        lbl: str,
    ) -> tuple[
        dict[str, FPState],
        dict[str, FPState],
        dict[str, str],
        frozenset[tuple[str, str]],
    ]:
        reach_preds = [p for p in preds[lbl] if p in block_out_val]
        if not reach_preds:
            return {}, {}, {}, entry_disjoint
        in_val = dict(block_out_val[reach_preds[0]])
        in_ptr = dict(block_out_ptr[reach_preds[0]])
        in_ptr_ty = dict(block_out_ptr_ty[reach_preds[0]])
        in_disjoint = block_out_disjoint[reach_preds[0]]
        for p in reach_preds[1:]:
            in_val = _join_env_dicts(in_val, block_out_val[p])
            in_ptr = _join_env_dicts(in_ptr, block_out_ptr[p])
            in_ptr_ty, conflicts = _join_ptr_ty_dicts(
                in_ptr_ty, block_out_ptr_ty[p], set(in_ptr.keys())
            )
            for c_root in conflicts:
                in_ptr.pop(c_root, None)
                in_ptr_ty.pop(c_root, None)
            in_disjoint = in_disjoint & block_out_disjoint[p]
        return in_val, in_ptr, in_ptr_ty, in_disjoint

    converged = False
    for _ in range(max_iters):
        changed = False
        for lbl in rpo:
            blk = bmap[lbl]
            in_val, in_ptr, in_ptr_ty, in_disjoint = _merge_preds(lbl)
            out_val, out_ptr, out_ptr_ty, out_disjoint = _step_block(
                blk, in_val, in_ptr, in_ptr_ty, in_disjoint, block_out_val, emit_outputs=False
            )
            if (
                block_out_val.get(lbl) != out_val
                or block_out_ptr.get(lbl) != out_ptr
                or block_out_ptr_ty.get(lbl) != out_ptr_ty
                or block_out_disjoint.get(lbl) != out_disjoint
            ):
                block_out_val[lbl] = out_val
                block_out_ptr[lbl] = out_ptr
                block_out_ptr_ty[lbl] = out_ptr_ty
                block_out_disjoint[lbl] = out_disjoint
                changed = True
        if not changed:
            converged = True
            break

    if not converged:
        # Fail closed: never emit `fp_fast_math_flags` or `PROVEN` obligations from an
        # unconverged abstract state; surface axioms and mark obligations `UNKNOWN`.
        for lbl in rpo:
            blk = bmap[lbl]
            for inst in blk.instructions:
                if isinstance(inst, FPContractInst):
                    role = fp_contract_role(inst.kind)
                    loc = norm_loc(inst.loc) if norm_loc else inst.loc
                    if role == "axiom":
                        result.axioms.append(
                            (inst.reason or inst.kind, loc, f"{inst.kind}({inst.val})")
                        )
                    elif role in ("prove", "ensures"):
                        ob_kind_u: Literal["prove", "ensures"] = (
                            "ensures" if role == "ensures" else "prove"
                        )
                        req_u = fp_contract_req_kind(inst.kind)
                        var_u = _resolve_fp_var_name(inst.val, is_ptr=inst.is_ptr_elems, loc=loc)
                        detail_u = (
                            f"{inst.kind}({inst.val}) unknown: "
                            "FP abstract interpretation did not converge"
                        )
                        result.obligations.append(
                            ObligationResult(
                                kind=ob_kind_u,
                                function=fn_display_name,
                                loc=loc,
                                status="UNKNOWN",
                                detail=detail_u,
                                unknown_reason="fp_non_convergence",
                                hint=(
                                    "Floating-point abstract interpretation exceeded its "
                                    "fixed-point iteration limit; add explicit "
                                    f"`requires_{req_u}({var_u or 'x'})` or simplify loop "
                                    "float control flow."
                                ),
                                candidate_preconditions=build_candidate_preconditions(
                                    status="UNKNOWN",
                                    kind=ob_kind_u,
                                    detail=detail_u,
                                    counterexample={},
                                    unknown_reason="fp_non_convergence",
                                    source_snippet=read_source_line(loc),
                                    fp_req_kind=req_u,
                                    fp_var_name=var_u,
                                ),
                            )
                        )
                elif isinstance(inst, CallInst):
                    fp_targets_u: list[tuple[str, tuple[Operand, ...]]] = (
                        list(gpu_launch_sites[id(inst)])
                        if (gpu_launch_sites is not None and id(inst) in gpu_launch_sites)
                        else [(inst.callee, inst.args)]
                    )
                    for target_callee, call_args in fp_targets_u:
                        if target_callee not in callee_fp_requires:
                            continue
                        loc = norm_loc(inst.loc) if norm_loc else inst.loc
                        for req_sum in callee_fp_requires[target_callee]:
                            if req_sum.param_idx < 0:
                                arg_u: Operand | None = None
                                arg_u_str = "<non-parameter expression>"
                            elif req_sum.param_idx >= len(call_args):
                                arg_u = None
                                arg_u_str = f"param#{req_sum.param_idx}"
                            else:
                                arg_u = call_args[req_sum.param_idx]
                                arg_u_str = str(arg_u)
                            c_loc_u = norm_loc(req_sum.loc) if norm_loc else req_sum.loc
                            c_snip_u = read_source_line(c_loc_u) if c_loc_u is not None else None
                            req_k_u = fp_contract_req_kind(req_sum.label)
                            var_cu = (
                                _resolve_fp_var_name(arg_u, is_ptr=req_sum.is_ptr_elems, loc=None)
                                if arg_u is not None
                                else None
                            )
                            detail_cu = (
                                f"call to {target_callee}: {req_sum.label}({arg_u_str}) unknown "
                                "(FP abstract interpretation did not converge)"
                            )
                            result.obligations.append(
                                ObligationResult(
                                    kind="call_requires",
                                    function=fn_display_name,
                                    loc=loc,
                                    status="UNKNOWN",
                                    detail=detail_cu,
                                    callee_loc=c_loc_u,
                                    callee_snippet=c_snip_u,
                                    unknown_reason="fp_non_convergence",
                                    hint=(
                                        f"FP abstract interpretation did not converge before "
                                        f"calling `{target_callee}`; add explicit "
                                        f"`requires_{req_k_u}({var_cu or 'x'})`."
                                    ),
                                    candidate_preconditions=build_candidate_preconditions(
                                        status="UNKNOWN",
                                        kind="call_requires",
                                        detail=detail_cu,
                                        counterexample={},
                                        unknown_reason="fp_non_convergence",
                                        callee_name=target_callee,
                                        callee_snippet=c_snip_u,
                                        source_snippet=read_source_line(loc),
                                        fp_req_kind=req_k_u,
                                        fp_var_name=var_cu,
                                    ),
                                )
                            )
        return result

    # Final pass on converged fixed-point state to emit obligations, axioms, and FMF flags.
    for lbl in rpo:
        blk = bmap[lbl]
        in_val, in_ptr, in_ptr_ty, in_disjoint = _merge_preds(lbl)
        _step_block(blk, in_val, in_ptr, in_ptr_ty, in_disjoint, block_out_val, emit_outputs=True)

    # Extract verified interprocedural FP postcondition summary by joining across
    # EVERY reachable `RetTerm` block (fail-closed if any return path lacks the fact
    # or any FP obligation in `fn` failed).
    if (saw_any_ensures or infer_return_ensures) and all(
        ob.status == "PROVEN" for ob in result.obligations
    ):
        ret_blocks = [lbl for lbl in rpo if isinstance(bmap[lbl].terminator, RetTerm)]
        if ret_blocks:
            ret_val_state: FPState = TOP
            if (has_val_ensures or infer_return_ensures) and fn.ret_ty.kind == "float":
                val_states: list[FPState] = []
                for lbl in ret_blocks:
                    term = bmap[lbl].terminator
                    assert isinstance(term, RetTerm)
                    if term.val is None:
                        val_states.append(TOP)
                    else:
                        val_states.append(_eval_operand(term.val, block_out_val.get(lbl, {})))
                if val_states:
                    merged_v = val_states[0]
                    for st in val_states[1:]:
                        merged_v = join_fp_state(merged_v, st)
                    ret_val_state = merged_v

            ret_ptr_state: FPState = TOP
            ret_ptr_ty: str | None = None
            if ensured_ptr_roots and fn.ret_ty.kind in ("ptr", "struct"):
                ptr_states: list[FPState] = []
                ptr_tys: set[str | None] = set()
                for lbl in ret_blocks:
                    term = bmap[lbl].terminator
                    assert isinstance(term, RetTerm)
                    if term.val is None or not term.val.var:
                        ptr_states.append(TOP)
                        ptr_tys.add(None)
                        continue
                    r_root = _trace_ptr_root(term.val.var, def_map)
                    if r_root not in ensured_ptr_roots:
                        ptr_states.append(TOP)
                        ptr_tys.add(None)
                        continue
                    ptr_states.append(block_out_ptr.get(lbl, {}).get(r_root, TOP))
                    ptr_tys.add(block_out_ptr_ty.get(lbl, {}).get(r_root))
                if ptr_states:
                    merged_p = ptr_states[0]
                    for st in ptr_states[1:]:
                        merged_p = join_fp_state(merged_p, st)
                    ret_ptr_state = merged_p
                    if len(ptr_tys) == 1:
                        ret_ptr_ty = next(iter(ptr_tys))

            param_ens_list: list[tuple[int, FPState, str | None]] = []
            for p_idx in sorted(ensured_param_ptrs):
                p_name = normalize_local_ssa_name(fn.params[p_idx].name)
                p_states = [block_out_ptr.get(lbl, {}).get(p_name, TOP) for lbl in ret_blocks]
                if not p_states:
                    continue
                merged_pp = p_states[0]
                for st in p_states[1:]:
                    merged_pp = join_fp_state(merged_pp, st)
                if merged_pp == TOP:
                    continue
                p_tys = {block_out_ptr_ty.get(lbl, {}).get(p_name) for lbl in ret_blocks}
                p_ty_out = next(iter(p_tys)) if len(p_tys) == 1 else None
                param_ens_list.append((p_idx, merged_pp, p_ty_out))

            if ret_val_state != TOP or ret_ptr_state != TOP or param_ens_list:
                result.fp_ensures = FPEnsuresSummary(
                    return_val_state=ret_val_state,
                    return_ptr_state=ret_ptr_state,
                    return_ptr_ty=ret_ptr_ty,
                    param_ptr_ensures=tuple(param_ens_list),
                )

    return result
