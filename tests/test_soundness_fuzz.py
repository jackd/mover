"""Differential & adversarial soundness fuzz tests for `smt_hybrid.py`.

Core invariant tested:
  If `try_prove_bv_via_guarded_int` / `try_prove_bv_via_guarded_int_detailed` returns
  `"PROVEN"`, then NO 64-bit two's-complement assignment to the variables can satisfy
  `assumptions` while falsifying `goal`.
  If it returns `"FAILED"` with counterexample `ce`, then `ce` MUST be a genuine
  64-bit two's-complement counterexample satisfying `assumptions` and falsifying `goal`.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import cast

import pytest
import z3

from mover.smt_hybrid import (
    INT64_MAX,
    INT64_MIN,
    UnknownReason,
    try_prove_bv_via_guarded_int,
    try_prove_bv_via_guarded_int_detailed,
)

_MASK64 = (1 << 64) - 1
_SIGN64 = 1 << 63


def _to_s64(v: int) -> int:
    v &= _MASK64
    return v - (1 << 64) if (v & _SIGN64) else v


def _to_u64(v: int) -> int:
    return v & _MASK64


def _bv_sdiv(a: int, b: int) -> int:
    # Two's-complement trunc-toward-zero signed 64-bit division.
    if b == 0:
        return -1 if a >= 0 else 1
    if a == INT64_MIN and b == -1:
        return INT64_MIN
    q = abs(a) // abs(b)
    return _to_s64(-q if (a < 0) ^ (b < 0) else q)


def _bv_srem(a: int, b: int) -> int:
    if b == 0:
        return a
    if a == INT64_MIN and b == -1:
        return 0
    r = abs(a) % abs(b)
    return _to_s64(-r if a < 0 else r)


def _bv_udiv(a: int, b: int) -> int:
    ua, ub = _to_u64(a), _to_u64(b)
    if ub == 0:
        return -1
    return _to_s64(ua // ub)


def _bv_urem(a: int, b: int) -> int:
    ua, ub = _to_u64(a), _to_u64(b)
    if ub == 0:
        return _to_s64(ua)
    return _to_s64(ua % ub)


def _bv_ult(a: int, b: int) -> bool:
    return _to_u64(a) < _to_u64(b)


def _bv_ule(a: int, b: int) -> bool:
    return _to_u64(a) <= _to_u64(b)


def _bv_ugt(a: int, b: int) -> bool:
    return _to_u64(a) > _to_u64(b)


def _bv_uge(a: int, b: int) -> bool:
    return _to_u64(a) >= _to_u64(b)


def _bv_lshr(a: int, k: int) -> int:
    return _to_s64((a & _MASK64) >> k)


def _bv_ashr(a: int, k: int) -> int:
    return _to_s64(a >> k)


def _bv_shl(a: int, k: int) -> int:
    return _to_s64(a << k)


def test_adversarial_sign_and_overflow_traps_never_falsely_prove() -> None:
    x, y = z3.BitVecs("x y", 64)

    traps: list[tuple[str, list[z3.BoolRef], z3.BoolRef]] = [
        # Negative sdiv: (-7) sdiv 4 == -1 in BV64, whereas (-7) / 4 == -2 in Z3 Int!
        (
            "neg_sdiv_differs_from_euclidean",
            [x >= -100, x <= 100],
            cast(z3.BoolRef, (x / z3.BitVecVal(4, 64)) * 4 <= x),
        ),
        # Negative srem: (-7) srem 4 == -3 < 0 in BV64, whereas (-7) % 4 == 1 >= 0 in Z3 Int!
        (
            "neg_srem_nonneg_is_false",
            [x >= -100, x <= 100],
            cast(z3.BoolRef, z3.SRem(x, z3.BitVecVal(4, 64)) >= 0),
        ),
        # Negative lshr: (-1) lshr 1 == INT64_MAX > 0, whereas (-1) / 2 == -1 in Int!
        (
            "neg_lshr_differs_from_div2",
            [x >= -10, x <= 10],
            cast(z3.BoolRef, z3.LShR(x, z3.BitVecVal(1, 64)) <= x),
        ),
        # Unbounded shift wrap:
        (
            "unbounded_shl_wraps",
            [x >= 0],
            cast(z3.BoolRef, (x << z3.BitVecVal(1, 64)) >= x),
        ),
        # INT64_MIN negation wraps to INT64_MIN (< 0)!
        (
            "int64_min_negation_wraps",
            [x <= 0],
            cast(z3.BoolRef, -x >= 0),
        ),
        # INT64_MAX + 1 wraps to INT64_MIN!
        (
            "int64_max_add1_wraps",
            [x >= 0],
            cast(z3.BoolRef, x + 1 > x),
        ),
        # Circular assumption: `x * y >= 0` MUST NOT prove `x * y` doesn't overflow!
        (
            "circular_mul_assumption",
            [x >= 0, y >= 0, x * y >= 0, x * y <= 100],
            cast(z3.BoolRef, (x * y) + 1 > 0),
        ),
    ]

    for name, assumptions, goal in traps:
        status, _ = try_prove_bv_via_guarded_int(assumptions, goal, {"x": x, "y": y})
        assert status != "PROVEN", f"UNSOUND FALSE PROOF on trap `{name}`!"


def test_adversarial_unsigned_and_symbolic_div_traps_match_bv64_ground_truth() -> None:
    x, y, d = z3.BitVecs("x y d", 64)

    # 1) When the symbolic upper bound IS provably non-negative (`0 <= upper <= INT64_MAX`),
    # `ULE(a, b) <=> (0 <= a <= b)` / `ULT(a, b) <=> (0 <= a < b)` is an exact `<=>`
    # equivalence over all 2^64 bitvectors, so sign-flip wraparound is EXACTLY refuted
    # (`"FAILED"`) with a concrete negative counterexample verified in BV64!
    exact_refutation_traps: list[tuple[str, list[z3.BoolRef], z3.BoolRef, str]] = [
        (
            "neg_lhs_ult_sign_flip",
            [x >= -10, x <= 4, y == 5],
            cast(z3.BoolRef, z3.ULT(x, y)),
            "x",
        ),
        (
            "neg_rhs_ugt_sign_flip",
            [x == 5, y >= -10, y <= 4],
            cast(z3.BoolRef, z3.UGT(x, y)),
            "y",
        ),
        (
            "neg_lhs_ule_sign_flip",
            [x >= -1, x <= 1, y == 1],
            cast(z3.BoolRef, z3.ULE(x, y)),
            "x",
        ),
        (
            "neg_rhs_uge_sign_flip",
            [x == 1, y >= -1, y <= 1],
            cast(z3.BoolRef, z3.UGE(x, y)),
            "y",
        ),
    ]
    for rname, rassumps, rgoal, neg_var in exact_refutation_traps:
        ce_ref: dict[str, int] = {}
        r_verdict, r_reason = try_prove_bv_via_guarded_int_detailed(
            rassumps,
            rgoal,
            {"x": x, "y": y},
            counterexample_out=ce_ref,
        )
        assert (r_verdict, r_reason) == ("FAILED", None), f"Expected exact FAILED on `{rname}`"
        assert ce_ref[neg_var] < 0
        s_ref = z3.Solver()
        s_ref.add(
            *rassumps,
            z3.Not(rgoal),
            x == z3.BitVecVal(ce_ref["x"], 64),
            y == z3.BitVecVal(ce_ref["y"], 64),
        )
        assert s_ref.check() == z3.sat

    # 2) Unguarded upper-bound / overflow / division traps MUST conservatively return `"UNKNOWN"`.
    traps: list[
        tuple[str, list[z3.BoolRef], z3.BoolRef, UnknownReason, list[z3.BoolRef] | None]
    ] = [
        (
            "neg_upper_ult_unguarded",
            [x >= 0, x <= 4, y >= -1, y <= 5],
            cast(z3.BoolRef, z3.ULT(x, y)),
            "overflow_unguarded",
            None,
        ),
        (
            "neg_upper_ugt_unguarded",
            [x >= -1, x <= 5, y >= 0, y <= 4],
            cast(z3.BoolRef, z3.UGT(x, y)),
            "overflow_unguarded",
            None,
        ),
        (
            "neg_upper_ule_unguarded",
            [x >= 0, x <= 1, y >= -1, y <= 1],
            cast(z3.BoolRef, z3.ULE(x, y)),
            "overflow_unguarded",
            None,
        ),
        (
            "neg_upper_uge_unguarded",
            [x >= -1, x <= 1, y >= 0, y <= 1],
            cast(z3.BoolRef, z3.UGE(x, y)),
            "overflow_unguarded",
            None,
        ),
        # Circular `ULT(x, y)` in assumptions without `y >= 0`: satisfied at `x = 0, y = -1`,
        # where signed `x < y` (`0 < -1`) is FALSE!
        (
            "circular_ult_assumption_without_nonneg_rhs",
            [x >= 0, z3.ULT(x, y)],
            cast(z3.BoolRef, x < y),
            "dropped_compound_assumption",
            None,
        ),
        # `ULT(x, -1)` in assumptions holds for `x = 0` in BV64 (`0 < 2^64 - 1`).
        # If promoted to `x < -1` with `x >= 0`, `base` would become inconsistent (`UNSAT`)
        # and falsely prove `x > 100`!
        (
            "ult_neg_const_assumption_must_not_create_false_unsat",
            [x >= 0, x <= 10, z3.ULT(x, z3.BitVecVal(-1, 64))],
            cast(z3.BoolRef, x > 100),
            "dropped_compound_assumption",
            None,
        ),
        # Negative dividend symbolic `srem`: `SRem(-8, 3) == -2 < 0` in BV64!
        (
            "neg_dividend_symbolic_srem",
            [x >= -8, x <= 8, d >= 1, d <= 4],
            cast(z3.BoolRef, z3.SRem(x, d) >= 0),
            "overflow_unguarded",
            None,
        ),
        # Negative dividend `udiv`: `UDiv(-2, 2) == 2^63 - 1 > 10` in BV64!
        (
            "neg_dividend_udiv_wrap",
            [x >= -10, x <= 10, d == 2],
            cast(z3.BoolRef, z3.UDiv(x, d) <= 10),
            "overflow_unguarded",
            None,
        ),
        # `INT64_MIN sdiv -1` wraps to `INT64_MIN < 0` in BV64!
        (
            "int64_min_div_neg1_overflow",
            [x <= 0, d == -1],
            cast(z3.BoolRef, (x / d) >= 0),
            "overflow_unguarded",
            None,
        ),
        # Symbolic division by zero: `5 sdiv 0 == -1 < 0` and `UDiv(5, 0) == -1 < 0` in BV64!
        (
            "symbolic_sdiv_by_zero",
            [x == 5, d >= 0, d <= 10],
            cast(z3.BoolRef, (x / d) >= 0),
            "overflow_unguarded",
            None,
        ),
        (
            "symbolic_udiv_by_zero",
            [x == 5, d >= 0, d <= 10],
            cast(z3.BoolRef, z3.UDiv(x, d) >= 0),
            "overflow_unguarded",
            None,
        ),
        # Symbolic `urem` with negative divisor: `URem(6, -1) == 6`, which is NOT `< -1` signed!
        (
            "symbolic_urem_neg_divisor",
            [x == 6, d >= -2, d <= 10, d != 0],
            cast(z3.BoolRef, z3.URem(x, d) < d),
            "overflow_unguarded",
            None,
        ),
        # 64-bit multiplication wrap inside `UGT` and `UDiv`: `(2^32) * (2^32) == 0` mod 2^64!
        # Supply the concrete `(2^32, 2^32)` witness ONLY to `s_bv` so the BV64 ground-truth
        # falsifiability sanity check runs in <1ms without bit-blasting a 64x64 SAT multiplier,
        # while passing the pure symbolic `assumptions` to `try_prove_bv_via_guarded_int_detailed`.
        (
            "mul_wrap_inside_ugt",
            [x >= (1 << 32), y >= (1 << 32)],
            cast(z3.BoolRef, z3.UGT(x * y, z3.BitVecVal(0, 64))),
            "overflow_unguarded",
            [x == (1 << 32), y == (1 << 32)],
        ),
        (
            "mul_wrap_inside_udiv",
            [x >= (1 << 32), y >= (1 << 32)],
            cast(z3.BoolRef, z3.UDiv(x * y, z3.BitVecVal(2, 64)) >= 1),
            "overflow_unguarded",
            [x == (1 << 32), y == (1 << 32)],
        ),
    ]

    for name, assumptions, goal, expected_reason, bv_witness in traps:
        # First confirm Z3 BitVec(64) ground truth really has a counterexample (`sat`).
        s_bv = z3.Solver()
        s_bv.set("timeout", 1000)
        for a in assumptions:
            s_bv.add(a)
        if bv_witness is not None:
            for w in bv_witness:
                s_bv.add(w)
        s_bv.add(z3.Not(goal))
        assert s_bv.check() == z3.sat, f"Trap `{name}` should be falsifiable in BV64!"

        verdict, reason = try_prove_bv_via_guarded_int_detailed(
            assumptions,
            goal,
            {"x": x, "y": y, "d": d},
        )
        assert verdict != "PROVEN", f"UNSOUND FALSE PROOF on trap `{name}`!"
        assert verdict == "UNKNOWN", f"Expected UNKNOWN on trap `{name}`, got {verdict}"
        assert reason == expected_reason, (
            f"Trap `{name}` expected reason {expected_reason!r}, got {reason!r}"
        )


def test_nonneg_sdiv_srem_and_shifts_prove_with_2d_nonlinear_index() -> None:
    # RoPE / packed-pair pattern: `half = d sdiv 2`, `rem = d srem 2`,
    # `row * stride + half * 2 + rem == row * stride + d < cap`.
    r, d, rows, stride, cap = z3.BitVecs("r d rows stride cap", 64)
    half = d / z3.BitVecVal(2, 64)
    rem = z3.SRem(d, z3.BitVecVal(2, 64))
    shifted = z3.LShR(d, z3.BitVecVal(1, 64))
    assumptions = cast(
        list[z3.BoolRef],
        [
            rows >= 0,
            rows <= 4096,
            stride >= 0,
            stride <= 4096,
            rows * stride <= cap,
            cap <= 1_000_000_000,
            r >= 0,
            r < rows,
            d >= 0,
            d < stride,
        ],
    )
    goal = cast(
        z3.BoolRef,
        z3.And(
            half == shifted,
            r * stride + half * 2 + rem == r * stride + d,
            r * stride + half * 2 + rem < cap,
        ),
    )
    status, ce = try_prove_bv_via_guarded_int(assumptions, goal, {})
    assert status == "PROVEN"
    assert ce == {}


def test_sign_guarded_unsigned_cmp_and_symbolic_div_rem_prove_and_refute() -> None:
    # 1) Nonlinear 2D flat-index decode with symbolic divisor `cols` + unsigned comparisons.
    idx, rows, cols = z3.BitVecs("idx rows cols", 64)
    assumptions = cast(
        list[z3.BoolRef],
        [
            rows >= 1,
            rows <= 4096,
            cols >= 1,
            cols <= 4096,
            idx >= 0,
            z3.ULT(idx, rows * cols),
        ],
    )
    s_row = idx / cols
    u_row = z3.UDiv(idx, cols)
    s_col = z3.SRem(idx, cols)
    u_col = z3.URem(idx, cols)
    goal = cast(
        z3.BoolRef,
        z3.And(
            s_row == u_row,
            s_col == u_col,
            z3.UGE(u_row, z3.BitVecVal(0, 64)),
            z3.ULT(u_row, rows),
            z3.ULE(u_col, cols - 1),
            z3.UGT(cols, u_col),
            u_row * cols + u_col == idx,
        ),
    )
    verdict, reason = try_prove_bv_via_guarded_int_detailed(assumptions, goal)
    assert verdict == "PROVEN"
    assert reason is None

    # 2) GPU `ZeroExt(32, tid)` + symbolic ceiling division `grid == (n + blk - 1) / blk`.
    tid32, blk32 = z3.BitVecs("tid32 blk32", 32)
    tid = z3.ZeroExt(32, tid32)
    blk = z3.ZeroExt(32, blk32)
    n, grid = z3.BitVecs("n grid", 64)
    ceil_assumptions = cast(
        list[z3.BoolRef],
        [
            n >= 1,
            n <= 1_000_000,
            blk >= 32,
            blk <= 1024,
            z3.ULT(tid, blk),
            grid == z3.UDiv(n + blk - 1, blk),
        ],
    )
    ceil_goal = cast(z3.BoolRef, z3.And(grid * blk >= n, grid >= 1))
    v2, r2 = try_prove_bv_via_guarded_int_detailed(ceil_assumptions, ceil_goal)
    assert v2 == "PROVEN"
    assert r2 is None

    # 3) Off-by-one symbolic division refutation -> `"FAILED"` with concrete counterexample.
    bad_goal = cast(z3.BoolRef, z3.UDiv(idx, cols) < rows - 1)
    ce: dict[str, int] = {}
    v3, r3 = try_prove_bv_via_guarded_int_detailed(
        assumptions,
        bad_goal,
        {"idx": idx, "rows": rows, "cols": cols},
        counterexample_out=ce,
    )
    assert v3 == "FAILED"
    assert r3 is None
    assert 1 <= ce["rows"] <= 4096
    assert 1 <= ce["cols"] <= 4096
    assert _bv_ult(ce["idx"], _to_s64(ce["rows"] * ce["cols"]))
    assert not (_bv_udiv(ce["idx"], ce["cols"]) < ce["rows"] - 1)


def test_unknown_reason_classifications_cover_all_four_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y = z3.BitVecs("x y", 64)

    # 1) `overflow_unguarded`: `x + y > x` without upper bounds on `x, y`.
    v, r = try_prove_bv_via_guarded_int_detailed(
        [x >= 0, y >= 1],
        cast(z3.BoolRef, x + y > x),
    )
    assert (v, r) == ("UNKNOWN", "overflow_unguarded")

    # 2a) `unsupported_int_op` in goal (`BXOR` is not supported in Int translator).
    v, r = try_prove_bv_via_guarded_int_detailed(
        [x >= 0, x <= 10],
        cast(z3.BoolRef, (x ^ z3.BitVecVal(1, 64)) >= 0),
    )
    assert (v, r) == ("UNKNOWN", "unsupported_int_op")

    # 2b) `unsupported_int_op` in dropped assumption (`(x ^ 3) == 0` dropped).
    v, r = try_prove_bv_via_guarded_int_detailed(
        [x >= 0, x <= 10, (x ^ z3.BitVecVal(3, 64)) == 0],
        cast(z3.BoolRef, x == 3),
    )
    assert (v, r) == ("UNKNOWN", "unsupported_int_op")

    # 3) `dropped_compound_assumption`: `x + y == 10` unguarded in assumptions, goal `x <= 10` safe.
    v, r = try_prove_bv_via_guarded_int_detailed(
        [y >= 0, x + y == 10],
        cast(z3.BoolRef, x <= 10),
    )
    assert (v, r) == ("UNKNOWN", "dropped_compound_assumption")

    # 4) `solver_timeout`: deterministic monkeypatch returning `z3.unknown` in Step 1b & Step 2.
    monkeypatch.setattr(z3.Solver, "check", lambda self, *args: z3.unknown)
    v_to1, r_to1 = try_prove_bv_via_guarded_int_detailed(
        [x >= 0, x <= 10],
        cast(z3.BoolRef, x + 1 <= 11),
    )
    assert (v_to1, r_to1) == ("UNKNOWN", "solver_timeout")

    v_to2, r_to2 = try_prove_bv_via_guarded_int_detailed(
        [x >= 0, x <= 10],
        cast(z3.BoolRef, x <= 10),
    )
    assert (v_to2, r_to2) == ("UNKNOWN", "solver_timeout")


def test_randomized_differential_soundness_fuzz() -> None:
    """Fuzz 150 random 64-bit formulas (with unsigned cmps & symbolic div/rem) vs BV64 & Python."""
    rng = random.Random(20261223)
    bv_a, bv_b = z3.BitVecs("a b", 64)

    # Boundary values that aggressively trigger signed/unsigned 64-bit wrapping & div-by-zero.
    edge_vals = [
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -7,
        15,
        16,
        1024,
        -1024,
        (1 << 31) - 1,
        1 << 31,
        -(1 << 31),
        (1 << 32),
        (1 << 62),
        INT64_MAX - 1,
        INT64_MAX,
        INT64_MIN + 1,
        INT64_MIN,
    ]
    sample_pairs = [(u, v) for u in edge_vals for v in edge_vals]

    ExprPair = tuple[z3.BitVecRef, Callable[[int, int], int]]

    def gen_expr(depth: int) -> ExprPair:
        if depth == 0 or rng.random() < 0.35:
            choice = rng.randrange(4)
            if choice == 0:
                return bv_a, lambda a, b: a
            if choice == 1:
                return bv_b, lambda a, b: b
            c = rng.choice([0, 1, -1, 2, 3, 4, 7, 8, 16, 100])
            return z3.BitVecVal(c, 64), (lambda val: lambda a, b: val)(c)

        op = rng.choice(
            [
                "add",
                "variadic_add",
                "sub",
                "mul",
                "variadic_mul",
                "neg",
                "shl",
                "band",
                "sdiv_const",
                "srem_const",
                "sdiv_sym",
                "udiv_sym",
                "srem_sym",
                "urem_sym",
                "ashr",
                "lshr",
                "sign_xor_ashr63",
            ]
        )
        e1, f1 = gen_expr(depth - 1)
        if op == "neg":
            return cast(z3.BitVecRef, -e1), (lambda g: lambda a, b: _to_s64(-g(a, b)))(f1)
        if op == "shl":
            k = rng.choice([0, 1, 2, 3, 4])
            return (
                cast(z3.BitVecRef, e1 << z3.BitVecVal(k, 64)),
                (lambda g, kk: lambda a, b: _bv_shl(g(a, b), kk))(f1, k),
            )
        if op == "band":
            m = rng.choice([1, 3, 7, 15])
            return (
                cast(z3.BitVecRef, e1 & z3.BitVecVal(m, 64)),
                (lambda g, mm: lambda a, b: _to_s64(g(a, b) & mm))(f1, m),
            )
        if op == "sdiv_const":
            d = rng.choice([1, 2, 3, 4, 8])
            return (
                cast(z3.BitVecRef, e1 / z3.BitVecVal(d, 64)),
                (lambda g, dd: lambda a, b: _bv_sdiv(g(a, b), dd))(f1, d),
            )
        if op == "srem_const":
            d = rng.choice([1, 2, 3, 4, 8])
            return (
                cast(z3.BitVecRef, z3.SRem(e1, z3.BitVecVal(d, 64))),
                (lambda g, dd: lambda a, b: _bv_srem(g(a, b), dd))(f1, d),
            )
        if op == "ashr":
            k = rng.choice([0, 1, 2, 3, 63])
            return (
                cast(z3.BitVecRef, e1 >> z3.BitVecVal(k, 64)),
                (lambda g, kk: lambda a, b: _bv_ashr(g(a, b), kk))(f1, k),
            )
        if op == "lshr":
            k = rng.choice([0, 1, 2, 3, 63])
            return (
                cast(z3.BitVecRef, z3.LShR(e1, z3.BitVecVal(k, 64))),
                (lambda g, kk: lambda a, b: _bv_lshr(g(a, b), kk))(f1, k),
            )

        e2, f2 = gen_expr(depth - 1)
        if op == "sign_xor_ashr63":
            return (
                cast(z3.BitVecRef, (e1 ^ e2) >> z3.BitVecVal(63, 64)),
                (lambda g1, g2: lambda a, b: _bv_ashr(_to_s64(g1(a, b) ^ g2(a, b)), 63))(f1, f2),
            )
        if op == "sdiv_sym":
            return (
                cast(z3.BitVecRef, e1 / e2),
                (lambda g1, g2: lambda a, b: _bv_sdiv(g1(a, b), g2(a, b)))(f1, f2),
            )
        if op == "udiv_sym":
            return (
                cast(z3.BitVecRef, z3.UDiv(e1, e2)),
                (lambda g1, g2: lambda a, b: _bv_udiv(g1(a, b), g2(a, b)))(f1, f2),
            )
        if op == "srem_sym":
            return (
                cast(z3.BitVecRef, z3.SRem(e1, e2)),
                (lambda g1, g2: lambda a, b: _bv_srem(g1(a, b), g2(a, b)))(f1, f2),
            )
        if op == "urem_sym":
            return (
                cast(z3.BitVecRef, z3.URem(e1, e2)),
                (lambda g1, g2: lambda a, b: _bv_urem(g1(a, b), g2(a, b)))(f1, f2),
            )
        if op == "add":
            return (
                cast(z3.BitVecRef, e1 + e2),
                (lambda g1, g2: lambda a, b: _to_s64(g1(a, b) + g2(a, b)))(f1, f2),
            )
        if op == "variadic_add":
            e3, f3 = gen_expr(0)
            return (
                cast(z3.BitVecRef, z3.simplify(e1 + e2 + e3)),
                (lambda g1, g2, g3: lambda a, b: _to_s64(g1(a, b) + g2(a, b) + g3(a, b)))(
                    f1, f2, f3
                ),
            )
        if op == "sub":
            return (
                cast(z3.BitVecRef, e1 - e2),
                (lambda g1, g2: lambda a, b: _to_s64(g1(a, b) - g2(a, b)))(f1, f2),
            )
        if op == "variadic_mul":
            e3, f3 = gen_expr(0)
            return (
                cast(z3.BitVecRef, z3.simplify(e1 * e2 * e3)),
                (lambda g1, g2, g3: lambda a, b: _to_s64(g1(a, b) * g2(a, b) * g3(a, b)))(
                    f1, f2, f3
                ),
            )
        return (
            cast(z3.BitVecRef, e1 * e2),
            (lambda g1, g2: lambda a, b: _to_s64(g1(a, b) * g2(a, b)))(f1, f2),
        )

    def gen_cmp() -> tuple[z3.BoolRef, Callable[[int, int], bool]]:
        e1, f1 = gen_expr(2)
        e2, f2 = gen_expr(1)
        pred = rng.choice(["le", "lt", "ge", "gt", "ule", "ult", "uge", "ugt", "eq"])
        if pred == "le":
            return cast(z3.BoolRef, e1 <= e2), (lambda g1, g2: lambda a, b: g1(a, b) <= g2(a, b))(
                f1, f2
            )
        if pred == "lt":
            return cast(z3.BoolRef, e1 < e2), (lambda g1, g2: lambda a, b: g1(a, b) < g2(a, b))(
                f1, f2
            )
        if pred == "ge":
            return cast(z3.BoolRef, e1 >= e2), (lambda g1, g2: lambda a, b: g1(a, b) >= g2(a, b))(
                f1, f2
            )
        if pred == "gt":
            return cast(z3.BoolRef, e1 > e2), (lambda g1, g2: lambda a, b: g1(a, b) > g2(a, b))(
                f1, f2
            )
        if pred == "ule":
            return cast(z3.BoolRef, z3.ULE(e1, e2)), (
                lambda g1, g2: lambda a, b: _bv_ule(g1(a, b), g2(a, b))
            )(f1, f2)
        if pred == "ult":
            return cast(z3.BoolRef, z3.ULT(e1, e2)), (
                lambda g1, g2: lambda a, b: _bv_ult(g1(a, b), g2(a, b))
            )(f1, f2)
        if pred == "uge":
            return cast(z3.BoolRef, z3.UGE(e1, e2)), (
                lambda g1, g2: lambda a, b: _bv_uge(g1(a, b), g2(a, b))
            )(f1, f2)
        if pred == "ugt":
            return cast(z3.BoolRef, z3.UGT(e1, e2)), (
                lambda g1, g2: lambda a, b: _bv_ugt(g1(a, b), g2(a, b))
            )(f1, f2)
        return cast(z3.BoolRef, e1 == e2), (lambda g1, g2: lambda a, b: g1(a, b) == g2(a, b))(
            f1, f2
        )

    proven_count = 0
    failed_count = 0

    for trial in range(150):
        assump_z3: list[z3.BoolRef] = []
        assump_py: list[Callable[[int, int], bool]] = []

        # Half the trials include bounded atomic ranges; half leave vars unbounded!
        if trial % 2 == 0:
            lo_a, hi_a = rng.choice([(0, 1000), (1, 256), (-50, 50), (0, 65536)])
            lo_b, hi_b = rng.choice([(1, 256), (0, 1000), (-50, 50), (0, 65536)])
            assump_z3.extend(
                cast(list[z3.BoolRef], [bv_a >= lo_a, bv_a <= hi_a, bv_b >= lo_b, bv_b <= hi_b])
            )
            assump_py.append(
                (lambda la, ha, lb, hb: lambda a, b: la <= a <= ha and lb <= b <= hb)(
                    lo_a, hi_a, lo_b, hi_b
                )
            )
        if rng.random() < 0.6:
            az, ap = gen_cmp()
            assump_z3.append(az)
            assump_py.append(ap)

        goal_z3, goal_py = gen_cmp()
        ce: dict[str, int] = {}
        verdict, reason = try_prove_bv_via_guarded_int_detailed(
            assump_z3,
            goal_z3,
            {"a": bv_a, "b": bv_b},
            timeout_ms=1000,
            counterexample_out=ce,
        )
        wrap_status, wrap_ce = try_prove_bv_via_guarded_int(
            assump_z3,
            goal_z3,
            {"a": bv_a, "b": bv_b},
            timeout_ms=1000,
        )
        assert wrap_status == verdict
        if verdict == "UNKNOWN":
            assert reason in (
                "overflow_unguarded",
                "unsupported_int_op",
                "dropped_compound_assumption",
                "solver_timeout",
            )
        else:
            assert reason is None

        if verdict == "PROVEN":
            proven_count += 1
            for ua, ub in sample_pairs:
                if all(fn(ua, ub) for fn in assump_py):
                    assert goal_py(ua, ub), (
                        f"UNSOUND FALSE PROOF on trial {trial}: a={ua}, b={ub}, "
                        f"assumptions={assump_z3}, goal={goal_z3}"
                    )
            # Differential check against full Z3 BitVec(64) solver!
            s_bv = z3.Solver()
            s_bv.set("timeout", 250)
            for a in assump_z3:
                s_bv.add(a)
            s_bv.add(z3.Not(goal_z3))
            assert s_bv.check() != z3.sat, (
                f"Z3 BitVec(64) found counterexample on PROVEN trial {trial}: "
                f"assumptions={assump_z3}, goal={goal_z3}, model={s_bv.model()}"
            )
        elif verdict == "FAILED" and "a" in ce and "b" in ce:
            failed_count += 1
            assert wrap_ce != {}
            ca, cb = ce["a"], ce["b"]
            assert INT64_MIN <= ca <= INT64_MAX and INT64_MIN <= cb <= INT64_MAX
            assert all(fn(ca, cb) for fn in assump_py), (
                f"Spurious counterexample violates assumptions on trial {trial}: {ce}"
            )
            assert not goal_py(ca, cb), (
                f"Spurious counterexample satisfies goal on trial {trial}: {ce}"
            )
            s_bv = z3.Solver()
            s_bv.set("timeout", 250)
            for a in assump_z3:
                s_bv.add(a)
            s_bv.add(z3.Not(goal_z3))
            assert s_bv.check() != z3.unsat, (
                f"Z3 BitVec(64) proved UNSAT on FAILED trial {trial}: {ce}"
            )

    assert proven_count >= 5
    assert failed_count >= 5


def test_variadic_badd_bmul_band_and_bool_arity_soundness() -> None:
    a, b, c = z3.BitVecs("a b c", 64)

    # 1) Variadic `z3.simplify(a + b + c)` false goal (`1 + 2 + 100 == 3`) MUST refute!
    simpl_add = cast(z3.BitVecRef, z3.simplify(a + b + c))
    assert simpl_add.num_args() == 3
    v1, r1 = try_prove_bv_via_guarded_int_detailed(
        [a == 1, b == 2, c == 100],
        cast(z3.BoolRef, simpl_add == 3),
    )
    assert v1 == "FAILED"
    assert r1 is None

    # True bounded variadic `z3.simplify(a + b + c)` goal proves cleanly.
    v1_ok, r1_ok = try_prove_bv_via_guarded_int_detailed(
        [a >= 0, a <= 100, b >= 0, b <= 100, c >= 0, c <= 100],
        cast(z3.BoolRef, simpl_add <= 300),
    )
    assert (v1_ok, r1_ok) == ("PROVEN", None)

    # Intermediate binary-step overflow on `z3.simplify(a + b + c)` (`INT64_MAX + 10 + (-20)`)
    # is caught by per-step `_add_overflow_check(acc)` -> `("UNKNOWN", "overflow_unguarded")`.
    v1_ovf, r1_ovf = try_prove_bv_via_guarded_int_detailed(
        [a == INT64_MAX, b == 10, c == -20],
        cast(z3.BoolRef, simpl_add == INT64_MAX - 10),
    )
    assert (v1_ovf, r1_ovf) == ("UNKNOWN", "overflow_unguarded")

    # 2) Variadic `z3.simplify(a * b * c)` false goal (`2 * 3 * 10 == 6`) MUST refute!
    simpl_mul = cast(z3.BitVecRef, z3.simplify(a * b * c))
    assert simpl_mul.num_args() == 3
    v2, r2 = try_prove_bv_via_guarded_int_detailed(
        [a == 2, b == 3, c == 10],
        cast(z3.BoolRef, simpl_mul == 6),
    )
    assert v2 == "FAILED"
    assert r2 is None

    # True bounded variadic `z3.simplify(a * b * c)` (3D tensor index) proves cleanly.
    v2_ok, r2_ok = try_prove_bv_via_guarded_int_detailed(
        [a >= 1, a <= 64, b >= 1, b <= 64, c >= 1, c <= 64],
        cast(z3.BoolRef, z3.And(simpl_mul >= 1, simpl_mul <= 64 * 64 * 64)),
    )
    assert (v2_ok, r2_ok) == ("PROVEN", None)

    # Intermediate product overflow on `z3.simplify(a * b * c)` (`2^32 * 2^32 * 0`)
    # is rejected at the first binary step -> `("UNKNOWN", "overflow_unguarded")`.
    v2_ovf, r2_ovf = try_prove_bv_via_guarded_int_detailed(
        [a == (1 << 32), b == (1 << 32), c == 0],
        cast(z3.BoolRef, simpl_mul == 0),
    )
    assert (v2_ovf, r2_ovf) == ("UNKNOWN", "overflow_unguarded")

    # 3) Variadic SMT-LIB2 `(bvand a (_ bv15 64) c)` (`(7 & 15 & 0) == 7`) MUST NOT prove!
    smt_band = cast(
        z3.BoolRef,
        z3.parse_smt2_string(
            "(declare-const a (_ BitVec 64)) (declare-const c (_ BitVec 64)) "
            "(assert (= (bvand a (_ bv15 64) c) (_ bv7 64)))"
        )[0],
    )
    sa = cast(z3.BitVecRef, smt_band.arg(0).arg(0))
    sc = cast(z3.BitVecRef, smt_band.arg(0).arg(2))
    v3, r3 = try_prove_bv_via_guarded_int_detailed(
        [sa == 7, sc == 0],
        smt_band,
    )
    assert v3 != "PROVEN"
    assert (v3, r3) == ("UNKNOWN", "unsupported_int_op")


def test_var_map_width_name_keying_and_bool_bv_counterexample_separation() -> None:
    # 1) 64-bit `BitVec("zext32_tid", 64)` MUST NOT collide with `ZeroExt(32, BitVec("tid", 32))`!
    v64 = z3.BitVec("zext32_tid", 64)
    tid32 = z3.BitVec("tid", 32)
    ce1: dict[str, int] = {}
    verdict, reason = try_prove_bv_via_guarded_int_detailed(
        [],
        cast(z3.BoolRef, v64 == z3.ZeroExt(32, tid32)),
        {"v64": v64, "tid32": tid32},
        counterexample_out=ce1,
    )
    assert verdict == "FAILED"
    assert reason is None
    assert ce1["v64"] != ce1["tid32"]

    # Distinct narrow widths `ZeroExt(61, BitVec("2_tid", 3))` vs `ZeroExt(32, BitVec("tid", 32))`
    # also stay completely disjoint.
    narrow3 = z3.BitVec("2_tid", 3)
    v_narrow, _ = try_prove_bv_via_guarded_int_detailed(
        [],
        cast(z3.BoolRef, z3.ZeroExt(61, narrow3) == z3.ZeroExt(32, tid32)),
    )
    assert v_narrow == "FAILED"

    # 2) Same-named `Bool("x")`, `BitVec("x", 64)`, and `BitVec("x", 32)` in `named_inputs`
    # extract their own distinct counterexample values (`1`/`0` for Bool, int for each BV width).
    bx = z3.Bool("x")
    vx64 = z3.BitVec("x", 64)
    vx32 = z3.BitVec("x", 32)
    ce2: dict[str, int] = {}
    v_ce, r_ce = try_prove_bv_via_guarded_int_detailed(
        [bx, vx64 == 5, z3.ZeroExt(32, vx32) == 7],
        cast(z3.BoolRef, vx64 == 6),
        {"vx64": vx64, "vx32": vx32, "bx": bx},
        counterexample_out=ce2,
    )
    assert (v_ce, r_ce) == ("FAILED", None)
    assert ce2["vx64"] == 5
    assert ce2["vx32"] == 7
    assert ce2["bx"] == 1


def test_pure_uint64_constant_upper_bound_self_promotion_and_traps() -> None:
    u, d, a, b, x = z3.BitVecs("u d a b x", 64)

    # 1) Pure-UInt64 division/modulo & nonlinear multiply with ZERO signed assumptions
    # (independent of assumption ordering!).
    for assumps in (
        [
            z3.ULE(u, z3.BitVecVal(1_000_000_000, 64)),
            z3.UGE(d, z3.BitVecVal(1, 64)),
            z3.ULE(d, z3.BitVecVal(65536, 64)),
        ],
        [
            z3.UGE(d, z3.BitVecVal(1, 64)),
            z3.ULE(d, z3.BitVecVal(65536, 64)),
            z3.ULE(u, z3.BitVecVal(1_000_000_000, 64)),
        ],
    ):
        for goal in (
            cast(z3.BoolRef, z3.UDiv(u, d) * d + z3.URem(u, d) == u),
            z3.ULT(z3.URem(u, d), d),
            z3.ULE(u * d, z3.BitVecVal(65_536_000_000_000, 64)),
            cast(z3.BoolRef, z3.And(u >= 0, d >= 1)),
        ):
            verdict, reason = try_prove_bv_via_guarded_int_detailed(assumps, goal)
            assert (verdict, reason) == ("PROVEN", None)

    # 2) Exact boundary `C == 2^63` (`INT64_MAX + 1`) on `ULT(u, 2^63)` / `UGT(2^63, u)`
    # and `C == INT64_MAX` on `ULE(u, INT64_MAX)` / `UGE(INT64_MAX, u)`, plus negated forms.
    c_2p63 = z3.BitVecVal(1 << 63, 64)
    c_imax = z3.BitVecVal(INT64_MAX, 64)
    c_1024 = z3.BitVecVal(1024, 64)
    full_nonneg = cast(z3.BoolRef, z3.And(u >= 0, u <= INT64_MAX))
    for boundary_assump in (
        z3.ULT(u, c_2p63),
        z3.UGT(c_2p63, u),
        z3.ULE(u, c_imax),
        z3.UGE(c_imax, u),
        cast(z3.BoolRef, z3.Not(z3.UGE(u, c_2p63))),
        cast(z3.BoolRef, z3.Not(z3.UGT(u, c_imax))),
        cast(z3.BoolRef, z3.Xor(z3.UGE(u, c_2p63), z3.BoolVal(True))),
        cast(z3.BoolRef, z3.Not(z3.ULE(c_2p63, u))),
        cast(z3.BoolRef, z3.Not(z3.ULT(c_imax, u))),
    ):
        v_b, r_b = try_prove_bv_via_guarded_int_detailed([boundary_assump], full_nonneg)
        assert (v_b, r_b) == ("PROVEN", None)

    for small_assump in (
        z3.UGE(c_1024, u),
        cast(z3.BoolRef, z3.Not(z3.UGT(u, c_1024))),
        cast(z3.BoolRef, z3.Xor(z3.UGT(u, c_1024), z3.BoolVal(True))),
    ):
        v_s, r_s = try_prove_bv_via_guarded_int_detailed(
            [small_assump], cast(z3.BoolRef, z3.And(u >= 0, u <= 1024))
        )
        assert (v_s, r_s) == ("PROVEN", None)

    # `ULT(u, 0)` under `[]` refutes cleanly.
    v_z, r_z = try_prove_bv_via_guarded_int_detailed([], z3.ULT(u, z3.BitVecVal(0, 64)))
    assert (v_z, r_z) == ("FAILED", None)

    # 3) Adversarial soundness traps (MUST NEVER return "PROVEN"!).
    c_2p63_p1 = z3.BitVecVal((1 << 63) + 1, 64)
    for trap_assumps, false_goal in (
        # `C == 2^63 > INT64_MAX` on `ULE`: `u = INT64_MIN` (`u64 = 2^63`) satisfies `ULE(u, 2^63)`!
        ([cast(z3.BoolRef, u == INT64_MIN), z3.ULE(u, c_2p63)], cast(z3.BoolRef, u >= 0)),
        ([cast(z3.BoolRef, u == INT64_MIN), z3.UGE(c_2p63, u)], cast(z3.BoolRef, u >= 0)),
        (
            [cast(z3.BoolRef, u == INT64_MIN), cast(z3.BoolRef, z3.Not(z3.UGT(u, c_2p63)))],
            cast(z3.BoolRef, u >= 0),
        ),
        # `C == 2^63 + 1` on `ULT`: `u = INT64_MIN` (`u64 = 2^63`) satisfies `ULT(u, 2^63 + 1)`!
        ([cast(z3.BoolRef, u == INT64_MIN), z3.ULT(u, c_2p63_p1)], cast(z3.BoolRef, u >= 0)),
        ([cast(z3.BoolRef, u == INT64_MIN), z3.UGT(c_2p63_p1, u)], cast(z3.BoolRef, u >= 0)),
        (
            [cast(z3.BoolRef, u == INT64_MIN), cast(z3.BoolRef, z3.Not(z3.UGE(u, c_2p63_p1)))],
            cast(z3.BoolRef, u >= 0),
        ),
        # Compound addition wrap trap: `INT64_MIN + (INT64_MIN + 10) == 10 (mod 2^64)`!
        (
            [
                cast(z3.BoolRef, a == INT64_MIN),
                cast(z3.BoolRef, b == INT64_MIN + 10),
                z3.ULE(a + b, z3.BitVecVal(100, 64)),
            ],
            cast(z3.BoolRef, a >= 0),
        ),
    ):
        # Confirm trap is genuinely satisfiable in ground-truth BV64!
        s_bv = z3.Solver()
        s_bv.add(*trap_assumps, z3.Not(false_goal))
        assert s_bv.check() == z3.sat
        vt, rt = try_prove_bv_via_guarded_int_detailed(trap_assumps, false_goal)
        assert vt != "PROVEN"
        assert (vt, rt) == ("UNKNOWN", "dropped_compound_assumption")

    # Negative `Int` cast to `UInt64` wraparound refutes with small negative counterexample!
    ce_neg: dict[str, int] = {}
    v_neg, r_neg = try_prove_bv_via_guarded_int_detailed(
        [cast(z3.BoolRef, x >= -10), cast(z3.BoolRef, x <= 4)],
        z3.ULT(x, z3.BitVecVal(5, 64)),
        {"x": x},
        counterexample_out=ce_neg,
    )
    assert (v_neg, r_neg) == ("FAILED", None)
    assert -10 <= ce_neg["x"] < 0


def test_pure_uint64_differential_soundness_fuzz() -> None:
    rng = random.Random(20261223)
    u, v = z3.BitVecs("u v", 64)
    consts = [
        0,
        1,
        2,
        15,
        16,
        1024,
        65536,
        INT64_MAX - 1,
        INT64_MAX,
        1 << 63,
        (1 << 63) + 1,
        (1 << 64) - 1,
    ]

    def rand_atom() -> z3.BoolRef:
        c = z3.BitVecVal(rng.choice(consts), 64)
        var = rng.choice((u, v, u + v))
        kind = rng.randint(0, 7)
        if kind == 0:
            return z3.ULE(var, c)
        if kind == 1:
            return z3.ULT(var, c)
        if kind == 2:
            return z3.UGE(c, var)
        if kind == 3:
            return z3.UGT(c, var)
        if kind == 4:
            return z3.UGE(var, c)
        if kind == 5:
            return cast(z3.BoolRef, z3.Not(z3.UGT(var, c)))
        if kind == 6:
            return cast(z3.BoolRef, z3.Not(z3.UGE(var, c)))
        return z3.ULE(u, v)

    for _trial in range(80):
        assumps = [rand_atom() for _ in range(rng.randint(1, 3))]
        goal = rand_atom()
        ce: dict[str, int] = {}
        verdict, reason = try_prove_bv_via_guarded_int_detailed(
            assumps, goal, {"u": u, "v": v}, timeout_ms=500, counterexample_out=ce
        )
        if verdict == "PROVEN":
            assert reason is None
            s_gt = z3.Solver()
            s_gt.set("timeout", 2000)
            s_gt.add(*assumps, z3.Not(goal))
            assert s_gt.check() == z3.unsat
        elif verdict == "FAILED":
            assert reason is None
            s_chk = z3.Solver()
            s_chk.add(
                *assumps,
                z3.Not(goal),
                u == z3.BitVecVal(ce["u"], 64),
                v == z3.BitVecVal(ce["v"], 64),
            )
            assert s_chk.check() == z3.sat
        else:
            assert reason in (
                "overflow_unguarded",
                "unsupported_int_op",
                "dropped_compound_assumption",
                "solver_timeout",
            )


def test_symbolic_chained_uint64_upper_bound_promotion_and_sign_ext_narrow_leaves() -> None:
    u_rows, u_cols, u_row, u_col = z3.BitVecs("u_rows u_cols u_row u_col", 64)
    one64 = z3.BitVecVal(1, 64)
    cap64 = z3.BitVecVal(65536, 64)

    # 1) Chained symbolic pure-UInt64 2D flat-index proof (`T1-F4-01`):
    # `u_rows <= 65536`, `u_cols >= 1`, `u_cols <= 65536`, `u_row < u_rows`, `u_col <= u_cols - 1`
    # -> `u_row * u_cols + u_col < u_rows * u_cols` (`PROVEN` with zero signed assumptions!).
    flat_goal = z3.ULT(u_row * u_cols + u_col, u_rows * u_cols)
    for chained_assumps in (
        [
            z3.ULE(u_rows, cap64),
            z3.UGE(u_cols, one64),
            z3.ULE(u_cols, cap64),
            z3.ULT(u_row, u_rows),
            z3.ULE(u_col, u_cols - one64),
        ],
        # Also test strict `u_col < u_cols` (where `u_col < u_cols` implies `u_cols >= 1`!)
        [
            z3.ULE(u_rows, cap64),
            z3.ULE(u_cols, cap64),
            z3.ULT(u_row, u_rows),
            z3.ULT(u_col, u_cols),
        ],
        # Negated symbolic unsigned comparisons (`Not`, `Xor(..., True)`, `Eq(..., False)`)
        [
            cast(z3.BoolRef, z3.Not(z3.UGT(u_rows, cap64))),
            cast(z3.BoolRef, z3.Not(z3.UGT(u_cols, cap64))),
            cast(z3.BoolRef, z3.Xor(z3.UGE(u_row, u_rows), z3.BoolVal(True))),
            cast(z3.BoolRef, z3.UGE(u_col, u_cols) == z3.BoolVal(False)),
        ],
    ):
        v_ch, r_ch = try_prove_bv_via_guarded_int_detailed(chained_assumps, flat_goal)
        assert (v_ch, r_ch) == ("PROVEN", None)

    # Soundness trap: WITHOUT `u_cols >= 1`, `u_cols == 0` wraps `u_cols - 1` to `UINT64_MAX`,
    # making `u_rows=1, u_cols=0, u_row=0, u_col=5` satisfy `u_col <= u_cols - 1` while
    # falsifying `0*0 + 5 < 1*0`! Must NEVER return `"PROVEN"`.
    underflow_assumps = [
        z3.ULE(u_rows, cap64),
        z3.ULE(u_cols, cap64),
        z3.ULT(u_row, u_rows),
        z3.ULE(u_col, u_cols - one64),
    ]
    v_uf, r_uf = try_prove_bv_via_guarded_int_detailed(underflow_assumps, flat_goal)
    assert (v_uf, r_uf) == ("UNKNOWN", "overflow_unguarded")
    v_uf2, r_uf2 = try_prove_bv_via_guarded_int_detailed(
        underflow_assumps, cast(z3.BoolRef, u_col <= cap64)
    )
    assert (v_uf2, r_uf2) == ("UNKNOWN", "dropped_compound_assumption")

    # 2) Differential fuzzing over symbolic `ULE`/`ULT`/`UGE`/`UGT` + negations + arithmetic.
    rng = random.Random(20261224)
    a, b, c = z3.BitVecs("a b c", 64)
    pool_consts = [0, 1, 2, 16, 1024, 65536, INT64_MAX, 1 << 63, (1 << 64) - 1]

    def rand_term() -> z3.BitVecRef:
        pick = rng.randint(0, 6)
        if pick <= 2:
            return (a, b, c)[pick]
        if pick == 3:
            return z3.BitVecVal(rng.choice(pool_consts), 64)
        if pick == 4:
            return a + b
        if pick == 5:
            return b - z3.BitVecVal(1, 64)
        return a * b

    def rand_sym_ucmp() -> z3.BoolRef:
        lhs, rhs = rand_term(), rand_term()
        op = rng.randint(0, 6)
        if op == 0:
            return z3.ULE(lhs, rhs)
        if op == 1:
            return z3.ULT(lhs, rhs)
        if op == 2:
            return z3.UGE(lhs, rhs)
        if op == 3:
            return z3.UGT(lhs, rhs)
        if op == 4:
            return cast(z3.BoolRef, z3.Not(z3.UGT(lhs, rhs)))
        if op == 5:
            return cast(z3.BoolRef, z3.Xor(z3.UGE(lhs, rhs), z3.BoolVal(True)))
        return cast(z3.BoolRef, z3.ULT(lhs, rhs) == z3.BoolVal(False))

    for _ in range(100):
        f_assumps = [rand_sym_ucmp() for _ in range(rng.randint(1, 4))]
        f_goal = rand_sym_ucmp()
        f_ce: dict[str, int] = {}
        fv, fr = try_prove_bv_via_guarded_int_detailed(
            f_assumps, f_goal, {"a": a, "b": b, "c": c}, timeout_ms=400, counterexample_out=f_ce
        )
        if fv == "PROVEN":
            assert fr is None
            s_gt = z3.Solver()
            s_gt.set("timeout", 2000)
            s_gt.add(*f_assumps, z3.Not(f_goal))
            assert s_gt.check() == z3.unsat
        elif fv == "FAILED":
            assert fr is None
            s_chk = z3.Solver()
            s_chk.add(
                *f_assumps,
                z3.Not(f_goal),
                a == z3.BitVecVal(f_ce["a"], 64),
                b == z3.BitVecVal(f_ce["b"], 64),
                c == z3.BitVecVal(f_ce["c"], 64),
            )
            assert s_chk.check() == z3.sat

    # 3) `Z3_OP_SIGN_EXT` narrow-leaf translation (GPU `SignExt(32, ntid.x)` / `nctaid.x`
    # + `ZeroExt(32, tid.x)` / `ctaid.x` AND exact `SignExt`/`ZeroExt` bijection on same leaf!).
    tid32, ctaid32, ntid32, nctaid32 = z3.BitVecs("tid_x ctaid_x ntid_x nctaid_x", 32)
    tid64 = z3.ZeroExt(32, tid32)
    bid64 = z3.ZeroExt(32, ctaid32)
    bdim64 = z3.SignExt(32, ntid32)
    gdim64 = z3.SignExt(32, nctaid32)
    gpu_assumps = [
        cast(z3.BoolRef, bdim64 >= 1),
        cast(z3.BoolRef, bdim64 <= 1024),
        cast(z3.BoolRef, gdim64 >= 1),
        cast(z3.BoolRef, gdim64 <= 65535),
        cast(z3.BoolRef, tid64 < bdim64),
        cast(z3.BoolRef, bid64 < gdim64),
    ]
    v_gpu, r_gpu = try_prove_bv_via_guarded_int_detailed(
        gpu_assumps,
        cast(z3.BoolRef, bid64 * bdim64 + tid64 < gdim64 * bdim64),
    )
    assert (v_gpu, r_gpu) == ("PROVEN", None)

    # Exact 1-to-1 bijection when the SAME 32-bit leaf appears in BOTH `SignExt` and `ZeroExt`:
    # `SignExt(32, x32) == -1` MUST force `ZeroExt(32, x32) == 4294967295` (never decoupled!).
    x32 = z3.BitVec("shared_x32", 32)
    v_bij, r_bij = try_prove_bv_via_guarded_int_detailed(
        [cast(z3.BoolRef, z3.SignExt(32, x32) == -1)],
        cast(z3.BoolRef, z3.ZeroExt(32, x32) == 4294967295),
    )
    assert (v_bij, r_bij) == ("PROVEN", None)

    ce_sext: dict[str, int] = {}
    v_sx, r_sx = try_prove_bv_via_guarded_int_detailed(
        [cast(z3.BoolRef, z3.SignExt(32, x32) <= -5)],
        cast(z3.BoolRef, z3.SignExt(32, x32) >= 0),
        {"x32": x32},
        counterexample_out=ce_sext,
    )
    assert (v_sx, r_sx) == ("FAILED", None)
    assert ce_sext["x32"] <= -5
