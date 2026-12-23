"""Differential & adversarial soundness fuzz tests for `smt_hybrid.py`.

Core invariant tested:
  If `try_prove_bv_via_guarded_int(assumptions, goal)` returns `"PROVEN"`, then
  NO 64-bit two's-complement assignment to the variables can satisfy `assumptions`
  while falsifying `goal`.
  If it returns `"FAILED"` with counterexample `ce`, then `ce` MUST be a genuine
  64-bit two's-complement counterexample satisfying `assumptions` and falsifying `goal`.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import cast

import z3

from mover.smt_hybrid import INT64_MAX, INT64_MIN, try_prove_bv_via_guarded_int

_MASK64 = (1 << 64) - 1
_SIGN64 = 1 << 63


def _to_s64(v: int) -> int:
    v &= _MASK64
    return v - (1 << 64) if (v & _SIGN64) else v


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


def test_randomized_differential_soundness_fuzz() -> None:
    """Fuzz 120 random 64-bit formulas and check every PROVEN/FAILED against concrete BV64."""
    rng = random.Random(20261223)
    bv_a, bv_b = z3.BitVecs("a b", 64)

    # Boundary values that aggressively trigger signed 64-bit wrapping.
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

        op = rng.choice(["add", "sub", "mul", "neg", "shl", "band", "sdiv", "srem", "ashr", "lshr"])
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
        if op == "sdiv":
            d = rng.choice([1, 2, 3, 4, 8])
            return (
                cast(z3.BitVecRef, e1 / z3.BitVecVal(d, 64)),
                (lambda g, dd: lambda a, b: _bv_sdiv(g(a, b), dd))(f1, d),
            )
        if op == "srem":
            d = rng.choice([1, 2, 3, 4, 8])
            return (
                cast(z3.BitVecRef, z3.SRem(e1, z3.BitVecVal(d, 64))),
                (lambda g, dd: lambda a, b: _bv_srem(g(a, b), dd))(f1, d),
            )
        if op == "ashr":
            k = rng.choice([0, 1, 2, 3])
            return (
                cast(z3.BitVecRef, e1 >> z3.BitVecVal(k, 64)),
                (lambda g, kk: lambda a, b: _bv_ashr(g(a, b), kk))(f1, k),
            )
        if op == "lshr":
            k = rng.choice([0, 1, 2, 3])
            return (
                cast(z3.BitVecRef, z3.LShR(e1, z3.BitVecVal(k, 64))),
                (lambda g, kk: lambda a, b: _bv_lshr(g(a, b), kk))(f1, k),
            )

        e2, f2 = gen_expr(depth - 1)
        if op == "add":
            return (
                cast(z3.BitVecRef, e1 + e2),
                (lambda g1, g2: lambda a, b: _to_s64(g1(a, b) + g2(a, b)))(f1, f2),
            )
        if op == "sub":
            return (
                cast(z3.BitVecRef, e1 - e2),
                (lambda g1, g2: lambda a, b: _to_s64(g1(a, b) - g2(a, b)))(f1, f2),
            )
        return (
            cast(z3.BitVecRef, e1 * e2),
            (lambda g1, g2: lambda a, b: _to_s64(g1(a, b) * g2(a, b)))(f1, f2),
        )

    def gen_cmp() -> tuple[z3.BoolRef, Callable[[int, int], bool]]:
        e1, f1 = gen_expr(2)
        e2, f2 = gen_expr(1)
        pred = rng.choice(["le", "lt", "ge", "gt", "eq"])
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
        return cast(z3.BoolRef, e1 == e2), (lambda g1, g2: lambda a, b: g1(a, b) == g2(a, b))(
            f1, f2
        )

    proven_count = 0
    failed_count = 0

    for trial in range(120):
        assump_z3: list[z3.BoolRef] = []
        assump_py: list[Callable[[int, int], bool]] = []

        # Half the trials include bounded non-negative atomic ranges; half leave vars unbounded!
        if trial % 2 == 0:
            lo_a, hi_a = rng.choice([(0, 1000), (-50, 50), (0, 65536)])
            lo_b, hi_b = rng.choice([(0, 1000), (-50, 50), (0, 65536)])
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
        status, ce = try_prove_bv_via_guarded_int(
            assump_z3, goal_z3, {"a": bv_a, "b": bv_b}, timeout_ms=250
        )

        if status == "PROVEN":
            proven_count += 1
            for ua, ub in sample_pairs:
                if all(fn(ua, ub) for fn in assump_py):
                    assert goal_py(ua, ub), (
                        f"UNSOUND FALSE PROOF on trial {trial}: a={ua}, b={ub}, "
                        f"assumptions={assump_z3}, goal={goal_z3}"
                    )
        elif status == "FAILED" and "a" in ce and "b" in ce:
            failed_count += 1
            ca, cb = ce["a"], ce["b"]
            assert INT64_MIN <= ca <= INT64_MAX and INT64_MIN <= cb <= INT64_MAX
            assert all(fn(ca, cb) for fn in assump_py), (
                f"Spurious counterexample violates assumptions on trial {trial}: {ce}"
            )
            assert not goal_py(ca, cb), (
                f"Spurious counterexample satisfies goal on trial {trial}: {ce}"
            )

    # Confirm the fuzz suite actually exercised both PROVEN and FAILED branches!
    assert proven_count >= 5
    assert failed_count >= 5
