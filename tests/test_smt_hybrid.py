"""Soundness and performance tests for the hybrid BitVec64 -> overflow-guarded Int solver."""

from __future__ import annotations

import time
from typing import cast

import z3

from mover.smt_hybrid import try_prove_bv_via_guarded_int


def test_2d_tensor_index_bounds_proved_fast_with_overflow_guard() -> None:
    row, col, rows, cols, stride, cap = z3.BitVecs("row col rows cols stride cap", 64)
    assumptions = cast(
        list[z3.BoolRef],
        [
            rows >= 0,
            cols >= 0,
            stride >= cols,
            rows <= 1_000_000,
            stride <= 1_000_000,
            rows * stride <= cap,
            cap <= (1 << 60),
            row >= 0,
            row < rows,
            col >= 0,
            col < cols,
        ],
    )
    goal = cast(z3.BoolRef, z3.And(row * stride + col >= 0, row * stride + col < cap))
    t0 = time.perf_counter()
    status, ce = try_prove_bv_via_guarded_int(
        assumptions, goal, {"row": row, "col": col, "rows": rows, "cols": cols}
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert status == "PROVEN"
    assert ce == {}
    assert elapsed_ms < 1000.0


def test_unbounded_mul_overflow_is_conservatively_rejected() -> None:
    # Without upper bounds on rows/stride, `rows * stride` can overflow signed 64-bit!
    # The overflow-guarded Int fallback MUST refuse to claim PROVEN!
    row, col, rows, cols, stride, cap = z3.BitVecs("row col rows cols stride cap", 64)
    assumptions = cast(
        list[z3.BoolRef],
        [
            rows >= 0,
            cols >= 0,
            stride >= cols,
            rows * stride <= cap,
            row >= 0,
            row < rows,
            col >= 0,
            col < cols,
        ],
    )
    goal = cast(z3.BoolRef, z3.And(row * stride + col >= 0, row * stride + col < cap))
    status, _ = try_prove_bv_via_guarded_int(assumptions, goal, {})
    assert status == "UNKNOWN"


def test_off_by_one_2d_index_returns_real_counterexample() -> None:
    row, col, rows, cols, stride, cap = z3.BitVecs("row col rows cols stride cap", 64)
    assumptions = cast(
        list[z3.BoolRef],
        [
            rows >= 0,
            cols >= 0,
            stride >= cols,
            rows <= 1024,
            stride <= 1024,
            rows * stride <= cap,
            cap <= (1 << 40),
            row >= 0,
            row < rows,
            col >= 0,
            col <= cols,  # Bug: col == cols can exceed row*stride + col < cap on last row!
        ],
    )
    goal = cast(z3.BoolRef, row * stride + col < cap)
    status, ce = try_prove_bv_via_guarded_int(
        assumptions, goal, {"row": row, "col": col, "rows": rows, "cols": cols, "cap": cap}
    )
    assert status == "FAILED"
    assert ce["col"] == ce["cols"]
