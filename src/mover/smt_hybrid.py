"""Sound overflow-guarded `BitVec(64) -> Int` fallback solver for nonlinear index math.

Why this exists:
Z3's `BitVec(64)` solver bit-blasts 64x64 symbolic multiplication and division
(e.g., 2D/3D tensor offsets `row * stride + col`, flat-index decode `idx / cols`,
`idx % cols`) into tens of thousands of SAT clauses and frequently times out (>3s).
Z3's nonlinear integer solver (`Int` / `nia`) solves the same algebraic inequalities
in ~10-20ms.

Soundness guarantee:
We ONLY accept an `Int` proof if Z3 FIRST proves (non-circularly!) that EVERY
translated 64-bit arithmetic, unsigned-comparison, shift, mask, and division/modulo
operation in both the promoted assumptions and the goal stays strictly within its
exact two's-complement isomorphism domain (`[INT64_MIN, INT64_MAX]`, `>= 0` for
unsigned comparisons/shifts/masks, and `dividend >= 0, divisor >= 1` for `sdiv`/
`udiv`/`srem`/`urem`). When any guard or operator cannot be translated or proven
overflow-free, the solver bails out conservatively with `"UNKNOWN"` and a structured
`unknown_reason`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, cast

import z3

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

HybridStatus = Literal["PROVEN", "FAILED", "UNKNOWN"]
UnknownReason = Literal[
    "overflow_unguarded",
    "unsupported_int_op",
    "dropped_compound_assumption",
    "solver_timeout",
]


class _UnsupportedExpr(Exception):
    """Raised when a Z3 BitVec expression cannot be soundly translated to Int."""


@dataclass
class _IntTranslator:
    var_map: dict[tuple[int, str], z3.ArithRef] = field(default_factory=dict)
    bool_map: dict[str, z3.BoolRef] = field(default_factory=dict)
    range_bounds: list[z3.BoolRef] = field(default_factory=list)
    overflow_checks: list[z3.BoolRef] = field(default_factory=list)

    def _add_overflow_check(self, expr: z3.ArithRef) -> z3.ArithRef:
        self.overflow_checks.append(cast(z3.BoolRef, z3.And(expr >= INT64_MIN, expr <= INT64_MAX)))
        return expr

    def _translate_unsigned_cmp(self, kind: int, a0: z3.ExprRef, a1: z3.ExprRef) -> z3.BoolRef:
        """Translate 64-bit unsigned comparisons using upper-bound non-negativity.

        Every `t = self.translate_int(e)` satisfies `INT64_MIN <= t <= INT64_MAX` once
        `e`'s own recursive arithmetic overflow checks hold (`t == signed64(e)`).
        Whenever the upper-bound operand lies in `[0, INT64_MAX]` (or constant `2^63` for
        strict `ULT`/`UGT`), any two's-complement negative lower operand has
        `unsigned64 >= 2^63 > upper`, making both the BV unsigned comparison and
        `(0 <= t_lower <=/< t_upper)` identically `False`! Thus:
        - `ULE(a, b)` requires only `t_b >= 0` and translates to `0 <= t_a <= t_b`.
        - `ULT(a, b)` requires only `t_b >= 0` (or `b == 2^63`) and translates to `0 <= t_a < t_b`.
        - `UGE(a, b)` requires only `t_a >= 0` and translates to `0 <= t_b <= t_a`.
        - `UGT(a, b)` requires only `t_a >= 0` (or `a == 2^63`) and translates to `0 <= t_b < t_a`.
        """
        if not (
            z3.is_bv(a0)
            and z3.is_bv(a1)
            and cast(z3.BitVecRef, a0).size() == 64
            and cast(z3.BitVecRef, a1).size() == 64
        ):
            raise _UnsupportedExpr(f"Expected 64-bit BitVec operands in unsigned cmp: {a0}, {a1}")

        if kind == z3.Z3_OP_ULEQ and z3.is_bv_value(a1):
            c_u = cast(z3.BitVecNumRef, a1).as_long()
            if 0 <= c_u <= INT64_MAX:
                t0 = self.translate_int(a0)
                return cast(z3.BoolRef, z3.And(t0 >= 0, t0 <= z3.IntVal(c_u)))
        elif kind == z3.Z3_OP_UGEQ and z3.is_bv_value(a0):
            c_u = cast(z3.BitVecNumRef, a0).as_long()
            if 0 <= c_u <= INT64_MAX:
                t1 = self.translate_int(a1)
                return cast(z3.BoolRef, z3.And(t1 >= 0, t1 <= z3.IntVal(c_u)))
        elif kind == z3.Z3_OP_ULT and z3.is_bv_value(a1):
            c_u = cast(z3.BitVecNumRef, a1).as_long()
            if 0 <= c_u <= INT64_MAX + 1:
                t0 = self.translate_int(a0)
                return cast(z3.BoolRef, z3.And(t0 >= 0, t0 < z3.IntVal(c_u)))
        elif kind == z3.Z3_OP_UGT and z3.is_bv_value(a0):
            c_u = cast(z3.BitVecNumRef, a0).as_long()
            if 0 <= c_u <= INT64_MAX + 1:
                t1 = self.translate_int(a1)
                return cast(z3.BoolRef, z3.And(t1 >= 0, t1 < z3.IntVal(c_u)))

        t0 = self.translate_int(a0)
        t1 = self.translate_int(a1)
        if kind == z3.Z3_OP_ULEQ:
            self.overflow_checks.append(cast(z3.BoolRef, t1 >= 0))
            return cast(z3.BoolRef, z3.And(t0 >= 0, t0 <= t1))
        if kind == z3.Z3_OP_ULT:
            self.overflow_checks.append(cast(z3.BoolRef, t1 >= 0))
            return cast(z3.BoolRef, z3.And(t0 >= 0, t0 < t1))
        if kind == z3.Z3_OP_UGEQ:
            self.overflow_checks.append(cast(z3.BoolRef, t0 >= 0))
            return cast(z3.BoolRef, z3.And(t1 >= 0, t1 <= t0))
        self.overflow_checks.append(cast(z3.BoolRef, t0 >= 0))
        return cast(z3.BoolRef, z3.And(t1 >= 0, t1 < t0))

    def _try_translate_negated_unsigned_cmp(self, inner: z3.ExprRef) -> z3.BoolRef | None:
        if inner.num_args() != 2:
            return None
        neg_unsigned_map = {
            z3.Z3_OP_UGT: z3.Z3_OP_ULEQ,
            z3.Z3_OP_UGEQ: z3.Z3_OP_ULT,
            z3.Z3_OP_ULT: z3.Z3_OP_UGEQ,
            z3.Z3_OP_ULEQ: z3.Z3_OP_UGT,
        }
        mapped_kind = neg_unsigned_map.get(inner.decl().kind())
        if mapped_kind is None:
            return None
        a0, a1 = inner.arg(0), inner.arg(1)
        if not (
            z3.is_bv(a0)
            and z3.is_bv(a1)
            and cast(z3.BitVecRef, a0).size() == 64
            and cast(z3.BitVecRef, a1).size() == 64
        ):
            return None
        return self._translate_unsigned_cmp(mapped_kind, a0, a1)

    def translate_bool(self, expr: z3.ExprRef) -> z3.BoolRef:
        if z3.is_true(expr):
            return z3.BoolVal(True)
        if z3.is_false(expr):
            return z3.BoolVal(False)
        if not z3.is_bool(expr):
            raise _UnsupportedExpr(f"Expected Bool, got {expr.sort()}")

        kind = expr.decl().kind()
        nargs = expr.num_args()
        if kind == z3.Z3_OP_UNINTERPRETED and nargs == 0:
            name = expr.decl().name()
            if name not in self.bool_map:
                self.bool_map[name] = z3.Bool(f"bool_{name}")
            return self.bool_map[name]

        if kind == z3.Z3_OP_NOT:
            if nargs != 1:
                raise _UnsupportedExpr(f"Invalid NOT arity {nargs}: {expr}")
            bounded = self._try_translate_negated_unsigned_cmp(expr.arg(0))
            if bounded is not None:
                return bounded
            return cast(z3.BoolRef, z3.Not(self.translate_bool(expr.arg(0))))
        if kind == z3.Z3_OP_AND:
            if nargs == 0:
                return z3.BoolVal(True)
            return cast(z3.BoolRef, z3.And(*(self.translate_bool(c) for c in expr.children())))
        if kind == z3.Z3_OP_OR:
            if nargs == 0:
                return z3.BoolVal(False)
            return cast(z3.BoolRef, z3.Or(*(self.translate_bool(c) for c in expr.children())))
        if kind == z3.Z3_OP_IMPLIES:
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid IMPLIES arity {nargs}: {expr}")
            return cast(
                z3.BoolRef,
                z3.Implies(self.translate_bool(expr.arg(0)), self.translate_bool(expr.arg(1))),
            )
        if kind == z3.Z3_OP_XOR:
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid XOR arity {nargs}: {expr}")
            if z3.is_true(expr.arg(1)):
                bounded = self._try_translate_negated_unsigned_cmp(expr.arg(0))
                if bounded is not None:
                    return bounded
            elif z3.is_true(expr.arg(0)):
                bounded = self._try_translate_negated_unsigned_cmp(expr.arg(1))
                if bounded is not None:
                    return bounded
            return cast(
                z3.BoolRef,
                z3.Xor(self.translate_bool(expr.arg(0)), self.translate_bool(expr.arg(1))),
            )
        if kind == z3.Z3_OP_ITE:
            if nargs != 3:
                raise _UnsupportedExpr(f"Invalid Bool ITE arity {nargs}: {expr}")
            return cast(
                z3.BoolRef,
                z3.If(
                    self.translate_bool(expr.arg(0)),
                    self.translate_bool(expr.arg(1)),
                    self.translate_bool(expr.arg(2)),
                ),
            )

        if kind == z3.Z3_OP_DISTINCT:
            if nargs < 2:
                raise _UnsupportedExpr(f"Invalid DISTINCT arity {nargs}: {expr}")
            if nargs > 2:
                children = expr.children()
                if all(z3.is_bool(c) for c in children):
                    return cast(
                        z3.BoolRef,
                        z3.Distinct(*(self.translate_bool(c) for c in children)),
                    )
                return cast(
                    z3.BoolRef,
                    z3.Distinct(*(self.translate_int(c) for c in children)),
                )

        if kind in (z3.Z3_OP_EQ, z3.Z3_OP_DISTINCT):
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid binary EQ/DISTINCT arity {nargs}: {expr}")
            a0, a1 = expr.arg(0), expr.arg(1)
            if z3.is_bool(a0) and z3.is_bool(a1):
                if kind == z3.Z3_OP_EQ and z3.is_false(a1):
                    bounded = self._try_translate_negated_unsigned_cmp(a0)
                    if bounded is not None:
                        return bounded
                elif kind == z3.Z3_OP_EQ and z3.is_false(a0):
                    bounded = self._try_translate_negated_unsigned_cmp(a1)
                    if bounded is not None:
                        return bounded
                t0, t1 = self.translate_bool(a0), self.translate_bool(a1)
            elif not z3.is_bool(a0) and not z3.is_bool(a1):
                t0, t1 = self.translate_int(a0), self.translate_int(a1)
            else:
                raise _UnsupportedExpr(f"Mismatched EQ/DISTINCT operand sorts: {expr}")
            return cast(z3.BoolRef, t0 == t1 if kind == z3.Z3_OP_EQ else t0 != t1)

        if kind in (z3.Z3_OP_SLEQ, z3.Z3_OP_SLT, z3.Z3_OP_SGEQ, z3.Z3_OP_SGT):
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid signed comparison arity {nargs}: {expr}")
            t0 = self.translate_int(expr.arg(0))
            t1 = self.translate_int(expr.arg(1))
            if kind == z3.Z3_OP_SLEQ:
                return cast(z3.BoolRef, t0 <= t1)
            if kind == z3.Z3_OP_SLT:
                return cast(z3.BoolRef, t0 < t1)
            if kind == z3.Z3_OP_SGEQ:
                return cast(z3.BoolRef, t0 >= t1)
            return cast(z3.BoolRef, t0 > t1)

        if kind in (z3.Z3_OP_ULEQ, z3.Z3_OP_ULT, z3.Z3_OP_UGEQ, z3.Z3_OP_UGT):
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid unsigned comparison arity {nargs}: {expr}")
            return self._translate_unsigned_cmp(kind, expr.arg(0), expr.arg(1))

        raise _UnsupportedExpr(f"Unsupported bool op kind={kind}: {expr}")

    def translate_int(self, expr: z3.ExprRef) -> z3.ArithRef:
        if not z3.is_bv(expr) or cast(z3.BitVecRef, expr).size() != 64:
            raise _UnsupportedExpr(f"Only 64-bit BitVec supported, got {expr.sort()}")

        if z3.is_bv_value(expr):
            return z3.IntVal(cast(z3.BitVecNumRef, expr).as_signed_long())

        kind = expr.decl().kind()
        nargs = expr.num_args()
        if kind == z3.Z3_OP_UNINTERPRETED and nargs == 0:
            name = expr.decl().name()
            key = (64, name)
            if key not in self.var_map:
                iv = z3.Int(f"int64_{name}")
                self.var_map[key] = iv
                self.range_bounds.append(cast(z3.BoolRef, z3.And(iv >= INT64_MIN, iv <= INT64_MAX)))
            return self.var_map[key]

        # Narrow unsigned zero-extension of an uninterpreted BV leaf (e.g., GPU
        # 32-bit `tid.x`/`ctaid.x`/`ntid.x`/`nctaid.x` zext'd to 64-bit Int).
        # Z3 represents `ZeroExt(k, x)` as `Concat(BitVecVal(0, k), x)`.
        inner_zext: z3.ExprRef | None = None
        if kind == z3.Z3_OP_ZERO_EXT and nargs == 1:
            inner_zext = expr.arg(0)
        elif (
            kind == z3.Z3_OP_CONCAT
            and nargs == 2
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
                inner_name = inner_zext.decl().name()
                key = (w, inner_name)
                if key not in self.var_map:
                    iv = z3.Int(f"int_zext{w}_{inner_name}")
                    self.var_map[key] = iv
                    upper = (1 << w) - 1
                    self.range_bounds.append(cast(z3.BoolRef, z3.And(iv >= 0, iv <= upper)))
                    paired_sext = self.var_map.get((-w, inner_name))
                    if paired_sext is not None:
                        self.range_bounds.append(
                            cast(
                                z3.BoolRef,
                                iv == z3.If(paired_sext >= 0, paired_sext, paired_sext + (1 << w)),
                            )
                        )
                return self.var_map[key]

        # Narrow signed sign-extension of an uninterpreted BV leaf (e.g., GPU
        # 32-bit `ntid.x`/`nctaid.x` or `Int32` sext'd to 64-bit Int).
        if kind == z3.Z3_OP_SIGN_EXT and nargs == 1:
            inner_sext = expr.arg(0)
            if (
                z3.is_bv(inner_sext)
                and inner_sext.decl().kind() == z3.Z3_OP_UNINTERPRETED
                and inner_sext.num_args() == 0
            ):
                w = cast(z3.BitVecRef, inner_sext).size()
                if 1 <= w <= 63:
                    inner_name = inner_sext.decl().name()
                    key = (-w, inner_name)
                    if key not in self.var_map:
                        iv = z3.Int(f"int_sext{w}_{inner_name}")
                        self.var_map[key] = iv
                        lo_s = -(1 << (w - 1))
                        hi_s = (1 << (w - 1)) - 1
                        self.range_bounds.append(cast(z3.BoolRef, z3.And(iv >= lo_s, iv <= hi_s)))
                        paired_zext = self.var_map.get((w, inner_name))
                        if paired_zext is not None:
                            self.range_bounds.append(
                                cast(
                                    z3.BoolRef,
                                    paired_zext == z3.If(iv >= 0, iv, iv + (1 << w)),
                                )
                            )
                    return self.var_map[key]

        if kind == z3.Z3_OP_BADD:
            if nargs < 2:
                raise _UnsupportedExpr(f"Invalid BADD arity {nargs}: {expr}")
            children = expr.children()
            acc = self.translate_int(children[0])
            for child in children[1:]:
                acc = cast(z3.ArithRef, acc + self.translate_int(child))
                self._add_overflow_check(acc)
            return acc

        if kind == z3.Z3_OP_BSUB:
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid BSUB arity {nargs}: {expr}")
            res = self.translate_int(expr.arg(0)) - self.translate_int(expr.arg(1))
            return self._add_overflow_check(res)

        if kind == z3.Z3_OP_BMUL:
            if nargs < 2:
                raise _UnsupportedExpr(f"Invalid BMUL arity {nargs}: {expr}")
            children = expr.children()
            acc = self.translate_int(children[0])
            for child in children[1:]:
                acc = cast(z3.ArithRef, acc * self.translate_int(child))
                self._add_overflow_check(acc)
            return acc

        if kind == z3.Z3_OP_BNEG:
            if nargs != 1:
                raise _UnsupportedExpr(f"Invalid BNEG arity {nargs}: {expr}")
            res = -self.translate_int(expr.arg(0))
            return self._add_overflow_check(res)

        if kind == z3.Z3_OP_ITE:
            if nargs != 3:
                raise _UnsupportedExpr(f"Invalid BV ITE arity {nargs}: {expr}")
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
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid BSHL arity {nargs}: {expr}")
            lhs, rhs = expr.arg(0), expr.arg(1)
            if z3.is_bv_value(rhs):
                shift = cast(z3.BitVecNumRef, rhs).as_signed_long()
                if 0 <= shift <= 62:
                    res = self.translate_int(lhs) * (1 << shift)
                    return self._add_overflow_check(res)

        # Safe constant power-of-2 bitmask: `x & (2^k - 1)` when `x >= 0` equals `x % 2^k`.
        if kind == z3.Z3_OP_BAND:
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid BAND arity {nargs}: {expr}")
            lhs, rhs = expr.arg(0), expr.arg(1)
            if z3.is_bv_value(rhs):
                mask = cast(z3.BitVecNumRef, rhs).as_signed_long()
                if mask > 0 and ((mask + 1) & mask) == 0:
                    x_int = self.translate_int(lhs)
                    # Require x >= 0 as a side-condition so unsigned bitmask == Int modulo!
                    self.overflow_checks.append(cast(z3.BoolRef, x_int >= 0))
                    return cast(z3.ArithRef, x_int % (mask + 1))

        # Exact signed & unsigned division / remainder when dividend >= 0 and divisor >= 1:
        # for x in [0, INT64_MAX] and y in [1, INT64_MAX], two's-complement BV64
        # `sdiv`/`udiv` and `srem`/`urem` equal Euclidean Z3 Int `/` and `%` with zero overflow!
        if kind in (z3.Z3_OP_BSDIV, z3.Z3_OP_BUDIV, z3.Z3_OP_BSREM, z3.Z3_OP_BUREM):
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid div/rem arity {nargs}: {expr}")
            lhs, rhs = expr.arg(0), expr.arg(1)
            x_int = self.translate_int(lhs)
            self.overflow_checks.append(cast(z3.BoolRef, x_int >= 0))
            if z3.is_bv_value(rhs):
                divisor = cast(z3.BitVecNumRef, rhs).as_signed_long()
                if 1 <= divisor <= INT64_MAX:
                    if kind in (z3.Z3_OP_BSDIV, z3.Z3_OP_BUDIV):
                        return cast(z3.ArithRef, x_int / divisor)
                    return cast(z3.ArithRef, x_int % divisor)
            y_int = self.translate_int(rhs)
            self.overflow_checks.append(cast(z3.BoolRef, y_int >= 1))
            if kind in (z3.Z3_OP_BSDIV, z3.Z3_OP_BUDIV):
                return cast(z3.ArithRef, x_int / y_int)
            return cast(z3.ArithRef, x_int % y_int)

        # Exact right-shift by constant `0 <= k <= 62` when `x >= 0`:
        # for non-negative signed 64-bit `x`, both `ashr(x, k)` and `lshr(x, k)`
        # equal floor division `x / 2^k` in Z3 Int.
        # For `k == 63` (sign-bit extraction, emitted by Mojo's `a // b` floor-div
        # adjustment `(a ^ b) >> 63`), two's-complement `ashr(v, 63) == If(v < 0, -1, 0)`
        # and `lshr(v, 63) == If(v < 0, 1, 0)` hold identically for ALL 64-bit values!
        if kind in (z3.Z3_OP_BASHR, z3.Z3_OP_BLSHR):
            if nargs != 2:
                raise _UnsupportedExpr(f"Invalid right-shift arity {nargs}: {expr}")
            lhs, rhs = expr.arg(0), expr.arg(1)
            if z3.is_bv_value(rhs):
                shift = cast(z3.BitVecNumRef, rhs).as_signed_long()
                if 0 <= shift <= 62:
                    x_int = self.translate_int(lhs)
                    self.overflow_checks.append(cast(z3.BoolRef, x_int >= 0))
                    return cast(z3.ArithRef, x_int / (1 << shift))
                if shift == 63:
                    is_neg = self._translate_sign_bit_is_neg(lhs)
                    neg_one_or_one = -1 if kind == z3.Z3_OP_BASHR else 1
                    return cast(z3.ArithRef, z3.If(is_neg, neg_one_or_one, 0))

        raise _UnsupportedExpr(f"Unsupported BV64 op kind={kind}: {expr}")

    def _translate_sign_bit_is_neg(self, expr: z3.ExprRef) -> z3.BoolRef:
        """Translate `signed64(expr) < 0` (bit 63 == 1), decomposing top-level `BXOR`."""
        if not z3.is_bv(expr) or cast(z3.BitVecRef, expr).size() != 64:
            raise _UnsupportedExpr(f"Only 64-bit BitVec supported, got {expr.sort()}")
        if expr.decl().kind() == z3.Z3_OP_BXOR and expr.num_args() >= 2:
            children = expr.children()
            acc = self._translate_sign_bit_is_neg(children[0])
            for child in children[1:]:
                acc = cast(z3.BoolRef, z3.Xor(acc, self._translate_sign_bit_is_neg(child)))
            return acc
        return cast(z3.BoolRef, self.translate_int(expr) < 0)


def _has_bv_arith(expr: z3.ExprRef) -> bool:
    """Return True if `expr` contains any potentially-overflowing or sign-guarded BV op."""
    kind = expr.decl().kind()
    if kind in (
        z3.Z3_OP_BADD,
        z3.Z3_OP_BSUB,
        z3.Z3_OP_BMUL,
        z3.Z3_OP_BNEG,
        z3.Z3_OP_BAND,
        z3.Z3_OP_BSHL,
        z3.Z3_OP_BSDIV,
        z3.Z3_OP_BUDIV,
        z3.Z3_OP_BSREM,
        z3.Z3_OP_BUREM,
        z3.Z3_OP_BASHR,
        z3.Z3_OP_BLSHR,
        z3.Z3_OP_ULT,
        z3.Z3_OP_ULEQ,
        z3.Z3_OP_UGT,
        z3.Z3_OP_UGEQ,
    ):
        return True
    return any(_has_bv_arith(child) for child in expr.children())


def try_prove_bv_via_guarded_int_detailed(
    assumptions: list[z3.BoolRef],
    goal: z3.BoolRef,
    named_inputs: dict[str, z3.ExprRef | z3.BoolRef] | None = None,
    *,
    timeout_ms: int = 3000,
    counterexample_out: dict[str, int] | None = None,
    unsigned_inputs: set[str] | None = None,
) -> tuple[HybridStatus, UnknownReason | None]:
    """Attempt a sound overflow-guarded Int proof, returning `(verdict, unknown_reason)`.

    `unknown_reason` is `None` when `verdict` is `"PROVEN"` or `"FAILED"`, and one of:
    - `"overflow_unguarded"`
    - `"unsupported_int_op"`
    - `"dropped_compound_assumption"`
    - `"solver_timeout"`
    when `verdict == "UNKNOWN"`.
    """
    tr = _IntTranslator()
    atom_int_assumptions: list[z3.BoolRef] = []
    compound_assumptions: list[tuple[z3.BoolRef, list[z3.BoolRef]]] = []
    dropped_unsupported = False

    flat_assumptions: list[z3.ExprRef] = []
    seen_assump_ids: set[int] = set()
    stack: list[z3.ExprRef] = list(reversed(assumptions))
    while stack:
        cur = stack.pop()
        if cur.decl().kind() == z3.Z3_OP_AND:
            stack.extend(reversed(cur.children()))
        else:
            aid = cur.get_id()
            if aid not in seen_assump_ids:
                seen_assump_ids.add(aid)
                flat_assumptions.append(cur)

    def _dedup_bools(items: list[z3.BoolRef]) -> list[z3.BoolRef]:
        out: list[z3.BoolRef] = []
        seen: set[int] = set()
        for item in items:
            iid = item.get_id()
            if iid not in seen:
                seen.add(iid)
                out.append(item)
        return out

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
            dropped_unsupported = True
            continue
        local_ovfs = _dedup_bools(list(tr.overflow_checks[saved_ovfs:]))
        del tr.overflow_checks[saved_ovfs:]
        if not _has_bv_arith(a) and not local_ovfs:
            atom_int_assumptions.append(ia)
        else:
            compound_assumptions.append((ia, local_ovfs))

    goal_ovf_start = len(tr.overflow_checks)
    try:
        int_goal = tr.translate_bool(goal)
    except _UnsupportedExpr:
        return "UNKNOWN", "unsupported_int_op"
    goal_ovfs = _dedup_bools(list(tr.overflow_checks[goal_ovf_start:]))

    base: list[z3.BoolRef] = _dedup_bools([*tr.range_bounds, *atom_int_assumptions])
    base_ids: set[int] = {c.get_id() for c in base}
    proven_ovf_ids: set[int] = set()

    def _check_no_overflow(
        assump_base: list[z3.BoolRef],
        checks: list[z3.BoolRef],
    ) -> Literal["ok", "overflow", "timeout"]:
        pending = [c for c in checks if c.get_id() not in proven_ovf_ids]
        if not pending:
            return "ok"
        s_ovf = z3.Solver()
        s_ovf.set("timeout", timeout_ms)
        for c in assump_base:
            s_ovf.add(c)
        s_ovf.add(z3.Not(z3.And(*pending)))
        r = s_ovf.check()
        if r == z3.unsat:
            for c in pending:
                proven_ovf_ids.add(c.get_id())
            return "ok"
        if r == z3.sat:
            return "overflow"
        return "timeout"

    # Step 1a: Stratified non-circular fixed-point promotion of compound assumptions.
    remaining = list(compound_assumptions)
    last_statuses: list[Literal["overflow", "timeout"]] = []
    max_strata = 8
    for _ in range(max_strata):
        if not remaining:
            last_statuses = []
            break
        promoted_any = False
        next_remaining: list[tuple[z3.BoolRef, list[z3.BoolRef]]] = []
        pass_statuses: list[Literal["overflow", "timeout"]] = []
        for ia, local_ovfs in remaining:
            chk = _check_no_overflow(base, local_ovfs)
            if chk == "ok":
                if ia.get_id() not in base_ids:
                    base_ids.add(ia.get_id())
                    base.append(ia)
                promoted_any = True
            else:
                next_remaining.append((ia, local_ovfs))
                pass_statuses.append(chk)
        remaining = next_remaining
        last_statuses = pass_statuses
        if not promoted_any:
            break

    dropped_compound_overflow = any(st == "overflow" for st in last_statuses)
    dropped_compound_timeout = any(st == "timeout" for st in last_statuses)

    # Step 1b: Goal's own arithmetic/sign guards MUST hold under `base`!
    goal_chk = _check_no_overflow(base, goal_ovfs)
    if goal_chk == "timeout":
        return "UNKNOWN", "solver_timeout"
    if goal_chk == "overflow":
        if dropped_compound_timeout and not dropped_compound_overflow:
            return "UNKNOWN", "solver_timeout"
        return "UNKNOWN", "overflow_unguarded"

    # Step 2: Every kept assumption in `base` and `int_goal` are provably overflow-free.
    s_goal = z3.Solver()
    s_goal.set("timeout", timeout_ms)
    for c in base:
        s_goal.add(c)
    s_goal.add(z3.Not(int_goal))
    res = s_goal.check()
    if res == z3.unsat:
        return "PROVEN", None
    if res == z3.unknown:
        return "UNKNOWN", "solver_timeout"

    # `res == z3.sat`
    if not (dropped_unsupported or dropped_compound_overflow or dropped_compound_timeout):
        if counterexample_out is not None and named_inputs:
            # Each entry: `(display_name, target_var, width, var_is_signed_narrow, decode_unsigned)`
            resolved_vars: list[tuple[str, z3.ArithRef, int, bool, bool]] = []
            resolved_bools: list[tuple[str, z3.BoolRef]] = []
            unsigned_set = unsigned_inputs or set()
            for display_name, sym in named_inputs.items():
                if z3.is_bv(sym):
                    leaf_sym: z3.ExprRef | None = None
                    sym_was_zext = False
                    skind = sym.decl().kind()
                    if skind == z3.Z3_OP_UNINTERPRETED and sym.num_args() == 0:
                        leaf_sym = sym
                    elif skind == z3.Z3_OP_ZERO_EXT and sym.num_args() == 1:
                        leaf_sym = sym.arg(0)
                        sym_was_zext = True
                    elif skind == z3.Z3_OP_SIGN_EXT and sym.num_args() == 1:
                        leaf_sym = sym.arg(0)
                    elif (
                        skind == z3.Z3_OP_CONCAT
                        and sym.num_args() == 2
                        and z3.is_bv_value(sym.arg(0))
                        and cast(z3.BitVecNumRef, sym.arg(0)).as_long() == 0
                    ):
                        leaf_sym = sym.arg(1)
                        sym_was_zext = True
                    if (
                        leaf_sym is not None
                        and z3.is_bv(leaf_sym)
                        and leaf_sym.decl().kind() == z3.Z3_OP_UNINTERPRETED
                        and leaf_sym.num_args() == 0
                    ):
                        w = cast(z3.BitVecRef, leaf_sym).size()
                        lname = leaf_sym.decl().name()
                        if w == 64:
                            target_var = tr.var_map.get((64, lname))
                            if target_var is not None:
                                resolved_vars.append((display_name, target_var, 64, False, False))
                        elif 1 <= w <= 63:
                            zext_var = tr.var_map.get((w, lname))
                            sext_var = tr.var_map.get((-w, lname))
                            want_unsigned = (
                                display_name in unsigned_set
                                or sym_was_zext
                                or (zext_var is not None and sext_var is None)
                            )
                            if want_unsigned and zext_var is not None:
                                resolved_vars.append((display_name, zext_var, w, False, True))
                            elif sext_var is not None:
                                resolved_vars.append(
                                    (display_name, sext_var, w, True, want_unsigned)
                                )
                            elif zext_var is not None:
                                resolved_vars.append((display_name, zext_var, w, False, False))
                elif (
                    z3.is_bool(sym)
                    and sym.decl().kind() == z3.Z3_OP_UNINTERPRETED
                    and sym.num_args() == 0
                ):
                    target_bool = tr.bool_map.get(sym.decl().name())
                    if target_bool is not None:
                        resolved_bools.append((display_name, target_bool))

            def _extract_model_ce(m: z3.ModelRef) -> dict[str, int]:
                extracted: dict[str, int] = {}
                for dname, tvar, w, is_sext, dec_u in resolved_vars:
                    val = m.evaluate(tvar, model_completion=True)
                    if z3.is_int_value(val):
                        ival = cast(z3.IntNumRef, val).as_long()
                        if w < 64:
                            if is_sext and dec_u and ival < 0:
                                ival += 1 << w
                            elif (not is_sext) and (not dec_u) and ival >= (1 << (w - 1)):
                                ival -= 1 << w
                        extracted[dname] = ival
                for dname, tbool in resolved_bools:
                    bval = m.evaluate(tbool, model_completion=True)
                    if z3.is_true(bval):
                        extracted[dname] = 1
                    elif z3.is_false(bval):
                        extracted[dname] = 0
                return extracted

            def _var_box_bounds(
                dname: str, w: int, is_sext: bool, dec_u: bool, box_lo: int, box_hi: int
            ) -> tuple[int, int]:
                clamp_nonneg = dname.startswith(("addr(", "len(")) or (w < 64 and dec_u)
                raw_lo = max(0, box_lo) if clamp_nonneg else box_lo
                if w < 64:
                    if is_sext:
                        min_d = -(1 << (w - 1))
                        max_d = (1 << (w - 1)) - 1
                    else:
                        min_d = 0
                        max_d = (1 << w) - 1
                else:
                    min_d = INT64_MIN
                    max_d = INT64_MAX
                return max(raw_lo, min_d), min(box_hi, max_d)

            best_ce = _extract_model_ce(s_goal.model())
            if resolved_vars and any(v != 0 for v in best_ce.values()):
                for box_lo, box_hi, box_ms in (
                    (0, 0, 15),
                    (0, 1, 15),
                    (-2, 8, 25),
                    (-16, 64, 50),
                ):
                    if all(
                        lo_b <= best_ce.get(dname, 0) <= hi_b
                        for dname, _tv, w, is_sext, dec_u in resolved_vars
                        for lo_b, hi_b in (
                            _var_box_bounds(dname, w, is_sext, dec_u, box_lo, box_hi),
                        )
                    ):
                        break
                    s_goal.push()
                    s_goal.set("timeout", min(timeout_ms, box_ms))
                    for dname, tvar, w, is_sext, dec_u in resolved_vars:
                        lo_b, hi_b = _var_box_bounds(dname, w, is_sext, dec_u, box_lo, box_hi)
                        if lo_b <= hi_b:
                            s_goal.add(tvar >= lo_b, tvar <= hi_b)
                    if s_goal.check() == z3.sat:
                        best_ce = _extract_model_ce(s_goal.model())
                        s_goal.pop()
                        break
                    s_goal.pop()
            counterexample_out.update(best_ce)
        return "FAILED", None

    if dropped_compound_overflow:
        return "UNKNOWN", "dropped_compound_assumption"
    if dropped_unsupported:
        return "UNKNOWN", "unsupported_int_op"
    return "UNKNOWN", "solver_timeout"


def try_prove_bv_via_guarded_int(
    assumptions: list[z3.BoolRef],
    goal: z3.BoolRef,
    named_inputs: dict[str, z3.ExprRef | z3.BoolRef] | None = None,
    *,
    timeout_ms: int = 3000,
) -> tuple[HybridStatus, dict[str, int]]:
    """Backwards-compatible wrapper returning `(status, counterexample)`."""
    ce: dict[str, int] = {}
    status, _ = try_prove_bv_via_guarded_int_detailed(
        assumptions,
        goal,
        named_inputs,
        timeout_ms=timeout_ms,
        counterexample_out=ce,
    )
    return status, ce
