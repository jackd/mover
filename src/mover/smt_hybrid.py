"""Sound overflow-guarded `BitVec(64) -> Int` fallback solver for nonlinear index math.

Why this exists:
Z3's `BitVec(64)` solver bit-blasts 64x64 symbolic multiplication (e.g., 2D/3D
tensor offsets `row * stride + col`) into tens of thousands of SAT clauses and
frequently times out (>3s). Z3's nonlinear integer solver (`Int` / `nia`) solves
the same algebraic inequalities in ~20ms.

Soundness guarantee:
We ONLY accept an `Int` proof if Z3 FIRST proves that EVERY translated 64-bit
arithmetic operation (`add`, `sub`, `mul`, `neg`) in both the assumptions and
the goal stays strictly within signed 64-bit bounds `[-2^63, 2^63 - 1]` under
the assumptions. When no operation can overflow, two's-complement `BitVec(64)`
arithmetic is mathematically identical to `Int` arithmetic on every valid input.
Any unsupported bitvector op (arbitrary shifts, bit-twiddling, mixed bitwidths,
unsigned comparisons) causes the translator to bail out conservatively (`None`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, cast

import z3

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


class _UnsupportedExpr(Exception):
    """Raised when a Z3 BitVec expression cannot be soundly translated to Int."""


@dataclass
class _IntTranslator:
    var_map: dict[str, z3.ArithRef] = field(default_factory=dict)
    bool_map: dict[str, z3.BoolRef] = field(default_factory=dict)
    range_bounds: list[z3.BoolRef] = field(default_factory=list)
    overflow_checks: list[z3.BoolRef] = field(default_factory=list)

    def _add_overflow_check(self, expr: z3.ArithRef) -> z3.ArithRef:
        self.overflow_checks.append(cast(z3.BoolRef, z3.And(expr >= INT64_MIN, expr <= INT64_MAX)))
        return expr

    def translate_bool(self, expr: z3.ExprRef) -> z3.BoolRef:
        if z3.is_true(expr):
            return z3.BoolVal(True)
        if z3.is_false(expr):
            return z3.BoolVal(False)
        if not z3.is_bool(expr):
            raise _UnsupportedExpr(f"Expected Bool, got {expr.sort()}")

        kind = expr.decl().kind()
        if kind == z3.Z3_OP_UNINTERPRETED and expr.num_args() == 0:
            name = expr.decl().name()
            if name not in self.bool_map:
                self.bool_map[name] = z3.Bool(f"int_{name}")
            return self.bool_map[name]

        if kind == z3.Z3_OP_NOT:
            return cast(z3.BoolRef, z3.Not(self.translate_bool(expr.arg(0))))
        if kind == z3.Z3_OP_AND:
            return cast(z3.BoolRef, z3.And(*(self.translate_bool(c) for c in expr.children())))
        if kind == z3.Z3_OP_OR:
            return cast(z3.BoolRef, z3.Or(*(self.translate_bool(c) for c in expr.children())))
        if kind == z3.Z3_OP_IMPLIES:
            return cast(
                z3.BoolRef,
                z3.Implies(self.translate_bool(expr.arg(0)), self.translate_bool(expr.arg(1))),
            )
        if kind == z3.Z3_OP_XOR:
            return cast(
                z3.BoolRef,
                z3.Xor(self.translate_bool(expr.arg(0)), self.translate_bool(expr.arg(1))),
            )
        if kind == z3.Z3_OP_ITE:
            return cast(
                z3.BoolRef,
                z3.If(
                    self.translate_bool(expr.arg(0)),
                    self.translate_bool(expr.arg(1)),
                    self.translate_bool(expr.arg(2)),
                ),
            )

        if kind in (z3.Z3_OP_EQ, z3.Z3_OP_DISTINCT):
            a0, a1 = expr.arg(0), expr.arg(1)
            if z3.is_bool(a0) and z3.is_bool(a1):
                t0, t1 = self.translate_bool(a0), self.translate_bool(a1)
            else:
                t0, t1 = self.translate_int(a0), self.translate_int(a1)
            return cast(z3.BoolRef, t0 == t1 if kind == z3.Z3_OP_EQ else t0 != t1)

        if kind in (z3.Z3_OP_SLEQ, z3.Z3_OP_SLT, z3.Z3_OP_SGEQ, z3.Z3_OP_SGT):
            t0 = self.translate_int(expr.arg(0))
            t1 = self.translate_int(expr.arg(1))
            if kind == z3.Z3_OP_SLEQ:
                return cast(z3.BoolRef, t0 <= t1)
            if kind == z3.Z3_OP_SLT:
                return cast(z3.BoolRef, t0 < t1)
            if kind == z3.Z3_OP_SGEQ:
                return cast(z3.BoolRef, t0 >= t1)
            return cast(z3.BoolRef, t0 > t1)

        raise _UnsupportedExpr(f"Unsupported bool op kind={kind}: {expr}")

    def translate_int(self, expr: z3.ExprRef) -> z3.ArithRef:
        if not z3.is_bv(expr) or cast(z3.BitVecRef, expr).size() != 64:
            raise _UnsupportedExpr(f"Only 64-bit BitVec supported, got {expr.sort()}")

        if z3.is_bv_value(expr):
            return z3.IntVal(cast(z3.BitVecNumRef, expr).as_signed_long())

        kind = expr.decl().kind()
        if kind == z3.Z3_OP_UNINTERPRETED and expr.num_args() == 0:
            name = expr.decl().name()
            if name not in self.var_map:
                iv = z3.Int(f"int_{name}")
                self.var_map[name] = iv
                self.range_bounds.append(cast(z3.BoolRef, z3.And(iv >= INT64_MIN, iv <= INT64_MAX)))
            return self.var_map[name]

        # Narrow unsigned zero-extension of an uninterpreted BV leaf (e.g., GPU
        # 32-bit `tid.x`/`ctaid.x`/`ntid.x`/`nctaid.x` zext'd to 64-bit Int).
        # Z3 represents `ZeroExt(k, x)` as `Concat(BitVecVal(0, k), x)`.
        inner_zext: z3.ExprRef | None = None
        if kind == z3.Z3_OP_ZERO_EXT and expr.num_args() == 1:
            inner_zext = expr.arg(0)
        elif (
            kind == z3.Z3_OP_CONCAT
            and expr.num_args() == 2
            and z3.is_bv_value(expr.arg(0))
            and cast(z3.BitVecNumRef, expr.arg(0)).as_long() == 0
        ):
            inner_zext = expr.arg(1)
        if (
            inner_zext is not None
            and z3.is_bv(inner_zext)
            and inner_zext.decl().kind() == z3.Z3_OP_UNINTERPRETED
            and inner_zext.num_args() == 0
        ):
            w = cast(z3.BitVecRef, inner_zext).size()
            if 1 <= w <= 63:
                key = f"zext{w}_{inner_zext.decl().name()}"
                if key not in self.var_map:
                    iv = z3.Int(f"int_{key}")
                    self.var_map[key] = iv
                    upper = (1 << w) - 1
                    self.range_bounds.append(cast(z3.BoolRef, z3.And(iv >= 0, iv <= upper)))
                return self.var_map[key]

        if kind == z3.Z3_OP_BADD:
            res = self.translate_int(expr.arg(0)) + self.translate_int(expr.arg(1))
            return self._add_overflow_check(res)

        if kind == z3.Z3_OP_BSUB:
            res = self.translate_int(expr.arg(0)) - self.translate_int(expr.arg(1))
            return self._add_overflow_check(res)

        if kind == z3.Z3_OP_BMUL:
            res = self.translate_int(expr.arg(0)) * self.translate_int(expr.arg(1))
            return self._add_overflow_check(res)

        if kind == z3.Z3_OP_BNEG:
            res = -self.translate_int(expr.arg(0))
            return self._add_overflow_check(res)

        if kind == z3.Z3_OP_ITE:
            return cast(
                z3.ArithRef,
                z3.If(
                    self.translate_bool(expr.arg(0)),
                    self.translate_int(expr.arg(1)),
                    self.translate_int(expr.arg(2)),
                ),
            )

        # Exact constant left-shift: `x << k` equals `x * 2^k` whenever `x * 2^k`
        # stays within signed 64-bit bounds `[INT64_MIN, INT64_MAX]`.
        if kind == z3.Z3_OP_BSHL:
            lhs, rhs = expr.arg(0), expr.arg(1)
            if z3.is_bv_value(rhs):
                shift = cast(z3.BitVecNumRef, rhs).as_signed_long()
                if 0 <= shift <= 62:
                    res = self.translate_int(lhs) * (1 << shift)
                    return self._add_overflow_check(res)

        # Safe constant power-of-2 bitmask: `x & (2^k - 1)` when `x >= 0` equals `x % 2^k`.
        if kind == z3.Z3_OP_BAND:
            lhs, rhs = expr.arg(0), expr.arg(1)
            if z3.is_bv_value(rhs):
                mask = cast(z3.BitVecNumRef, rhs).as_signed_long()
                if mask > 0 and ((mask + 1) & mask) == 0:
                    x_int = self.translate_int(lhs)
                    # Require x >= 0 as a side-condition so unsigned bitmask == Int modulo!
                    self.overflow_checks.append(cast(z3.BoolRef, x_int >= 0))
                    return cast(z3.ArithRef, x_int % (mask + 1))

        # Exact signed division / remainder by a positive constant when dividend >= 0:
        # for x in [0, INT64_MAX] and c in [1, INT64_MAX], trunc-toward-zero BV64
        # `sdiv`/`srem` equals Euclidean Z3 Int `/` and `%` with zero overflow!
        if kind in (z3.Z3_OP_BSDIV, z3.Z3_OP_BSREM):
            lhs, rhs = expr.arg(0), expr.arg(1)
            if z3.is_bv_value(rhs):
                divisor = cast(z3.BitVecNumRef, rhs).as_signed_long()
                if 1 <= divisor <= INT64_MAX:
                    x_int = self.translate_int(lhs)
                    self.overflow_checks.append(cast(z3.BoolRef, x_int >= 0))
                    if kind == z3.Z3_OP_BSDIV:
                        return cast(z3.ArithRef, x_int / divisor)
                    return cast(z3.ArithRef, x_int % divisor)

        # Exact right-shift by constant `0 <= k <= 62` when `x >= 0`:
        # for non-negative signed 64-bit `x`, both `ashr(x, k)` and `lshr(x, k)`
        # equal floor division `x / 2^k` in Z3 Int!
        if kind in (z3.Z3_OP_BASHR, z3.Z3_OP_BLSHR):
            lhs, rhs = expr.arg(0), expr.arg(1)
            if z3.is_bv_value(rhs):
                shift = cast(z3.BitVecNumRef, rhs).as_signed_long()
                if 0 <= shift <= 62:
                    x_int = self.translate_int(lhs)
                    self.overflow_checks.append(cast(z3.BoolRef, x_int >= 0))
                    return cast(z3.ArithRef, x_int / (1 << shift))

        raise _UnsupportedExpr(f"Unsupported BV64 op kind={kind}: {expr}")


def _has_bv_arith(expr: z3.ExprRef) -> bool:
    """Return True if `expr` contains any potentially-overflowing BV arithmetic op."""
    kind = expr.decl().kind()
    if kind in (
        z3.Z3_OP_BADD,
        z3.Z3_OP_BSUB,
        z3.Z3_OP_BMUL,
        z3.Z3_OP_BNEG,
        z3.Z3_OP_BAND,
        z3.Z3_OP_BSHL,
        z3.Z3_OP_BSDIV,
        z3.Z3_OP_BSREM,
        z3.Z3_OP_BASHR,
        z3.Z3_OP_BLSHR,
    ):
        return True
    return any(_has_bv_arith(child) for child in expr.children())


def try_prove_bv_via_guarded_int(
    assumptions: list[z3.BoolRef],
    goal: z3.BoolRef,
    named_inputs: dict[str, z3.ExprRef | z3.BoolRef],
    *,
    timeout_ms: int = 3000,
) -> tuple[Literal["PROVEN", "FAILED", "UNKNOWN"], dict[str, int]]:
    """Attempt a sound overflow-guarded Int proof when BitVec(64) returns `unknown`.

    Soundness (non-circular overflow check):
    Step 1 proves that EVERY arithmetic sub-expression in both `assumptions` and
    `goal` stays strictly within `[INT64_MIN, INT64_MAX]` using ONLY arithmetic-free
    atomic assumptions (such as `0 <= rows <= 1_000_000`). This avoids circularly
    using a potentially-wrapped assumption like `rows * stride <= cap` to prove its
    own non-overflow.
    """
    # Separate atomic (overflow-free) assumptions from compound assumptions first,
    # keeping each compound assumption paired with its own local overflow checks.
    tr = _IntTranslator()
    atom_int_assumptions: list[z3.BoolRef] = []
    compound_assumptions: list[tuple[z3.BoolRef, list[z3.BoolRef]]] = []
    dropped_any_assumption = False

    flat_assumptions: list[z3.ExprRef] = []
    stack: list[z3.ExprRef] = list(assumptions)
    while stack:
        cur = stack.pop()
        if cur.decl().kind() == z3.Z3_OP_AND:
            stack.extend(cur.children())
        else:
            flat_assumptions.append(cur)

    for a in flat_assumptions:
        saved_vars = dict(tr.var_map)
        saved_bools = dict(tr.bool_map)
        saved_ranges = len(tr.range_bounds)
        saved_ovfs = len(tr.overflow_checks)
        try:
            ia = tr.translate_bool(a)
        except _UnsupportedExpr:
            tr.var_map = saved_vars
            tr.bool_map = saved_bools
            del tr.range_bounds[saved_ranges:]
            del tr.overflow_checks[saved_ovfs:]
            dropped_any_assumption = True
            continue
        local_ovfs = list(tr.overflow_checks[saved_ovfs:])
        del tr.overflow_checks[saved_ovfs:]
        if not _has_bv_arith(a) and not local_ovfs:
            atom_int_assumptions.append(ia)
        else:
            compound_assumptions.append((ia, local_ovfs))

    goal_ovf_start = len(tr.overflow_checks)
    try:
        int_goal = tr.translate_bool(goal)
    except _UnsupportedExpr:
        return "UNKNOWN", {}
    goal_ovfs = list(tr.overflow_checks[goal_ovf_start:])

    base: list[z3.BoolRef] = [*tr.range_bounds, *atom_int_assumptions]

    def _provably_no_overflow(assump_base: list[z3.BoolRef], checks: list[z3.BoolRef]) -> bool:
        if not checks:
            return True
        s_ovf = z3.Solver()
        s_ovf.set("timeout", timeout_ms)
        for c in assump_base:
            s_ovf.add(c)
        s_ovf.add(z3.Not(z3.And(*checks)))
        return s_ovf.check() == z3.unsat

    # Step 1a: Stratified non-circular fixed-point promotion of compound assumptions.
    # Inductive soundness:
    #   - Base (k=0): `base` has only arithmetic-free formulas, so BV64 == Int identically.
    #   - Step (k->k+1): If `base` proves all arithmetic sub-expressions of a compound
    #     assumption `a` stay in [INT64_MIN, INT64_MAX], then `a` cannot wrap in BV64 on
    #     any input satisfying `base`, so `a` holds in Int too and can be promoted into `base`.
    #   - A circular assumption (e.g. unbounded `rows * stride <= cap`) can never prove
    #     its own non-overflow and is soundly dropped.
    remaining = list(compound_assumptions)
    max_strata = 8
    for _ in range(max_strata):
        if not remaining:
            break
        promoted_any = False
        next_remaining: list[tuple[z3.BoolRef, list[z3.BoolRef]]] = []
        for ia, local_ovfs in remaining:
            if _provably_no_overflow(base, local_ovfs):
                base.append(ia)
                promoted_any = True
            else:
                next_remaining.append((ia, local_ovfs))
        remaining = next_remaining
        if not promoted_any:
            break

    if remaining:
        dropped_any_assumption = True

    # Step 1b: Goal's own arithmetic MUST be provably overflow-free under `base`!
    if not _provably_no_overflow(base, goal_ovfs):
        return "UNKNOWN", {}

    # Step 2: Now that every kept assumption in `base` and the goal are mathematically
    # overflow-free, prove the goal in Int!
    s_goal = z3.Solver()
    s_goal.set("timeout", timeout_ms)
    for c in base:
        s_goal.add(c)
    s_goal.add(z3.Not(int_goal))
    res = s_goal.check()
    if res == z3.unsat:
        return "PROVEN", {}
    if res == z3.sat and not dropped_any_assumption:
        model = s_goal.model()
        ce: dict[str, int] = {}
        for display_name, sym in named_inputs.items():
            if sym.num_args() == 0:
                sym_name = sym.decl().name()
                if sym_name in tr.var_map:
                    val = model.evaluate(tr.var_map[sym_name], model_completion=True)
                    if z3.is_int_value(val):
                        ce[display_name] = cast(z3.IntNumRef, val).as_long()
        return "FAILED", ce
    return "UNKNOWN", {}
