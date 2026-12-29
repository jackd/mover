"""Unit, CLI, and 6-tile empirical kill-switch tests for `mover synth-swizzle` (F33)."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest

from mover.synth_swizzle import AccessPattern, synthesize_swizzle

_KILL_SWITCH_TILES: list[tuple[int, int, str, int, AccessPattern]] = [
    (32, 64, "float32", 4, "row"),
    (64, 64, "bfloat16", 8, "row_col"),
    (32, 128, "float8", 16, "row_col"),
    (32, 32, "float32", 1, "row_col"),
    (32, 96, "bfloat16", 8, "row_col"),
    (32, 80, "float32", 4, "row_col"),
]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mover.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_synth_swizzle_six_tile_kill_switch_under_10s() -> None:
    """Empirical kill-switch: all 6 benchmark tiles synthesize & Z3-prove in < 10s total."""
    total_ms = 0.0
    for rows, cols, dtype, width, access in _KILL_SWITCH_TILES:
        res = synthesize_swizzle(
            rows=rows,
            cols=cols,
            dtype=dtype,
            width=width,
            access=access,
        )
        assert res.ok, f"Tile {rows}x{cols} {dtype} w={width} {access} failed: {res}"
        assert res.z3_verified is True
        assert res.status == "ok"
        assert res.pad_elems >= 0
        assert res.smem_overhead_pct >= 0.0
        assert res.mojo_expr
        # mojo_expr must reference ONLY `row` and `col` (no external helper or `stride` var).
        idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", res.mojo_expr))
        assert idents <= {"row", "col"}, f"Unexpected identifiers in mojo_expr: {idents}"
        total_ms += res.elapsed_ms

    assert total_ms < 10_000.0, f"6-tile kill-switch exceeded 10s budget: {total_ms:.1f}ms"


def test_synth_swizzle_row_padding_fallback_for_non_pow2_cols() -> None:
    """When stride needs padding for 16B alignment (cols=38 f32), minimal padding succeeds."""
    res = synthesize_swizzle(
        rows=32,
        cols=38,
        dtype="float32",
        width=1,
        access="row_col",
    )
    assert res.ok
    assert res.z3_verified is True
    assert res.kind in ("row_pad", "cute_swizzle_pad")
    assert res.pad_elems > 0
    assert res.smem_overhead_pct > 0.0


def test_synth_swizzle_cli_json_schema_and_default_row_col() -> None:
    """CLI defaults `--access` to `row_col` and emits the exact JSON schema."""
    proc = _run_cli(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "64",
        "--dtype",
        "bfloat16",
        "--width",
        "8",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    required_keys = {
        "status",
        "ok",
        "kind",
        "params",
        "pad_elems",
        "smem_overhead_pct",
        "mojo_expr",
        "z3_verified",
        "elapsed_ms",
        "contract_comment",
    }
    assert required_keys <= set(data.keys())
    assert data["ok"] is True
    assert data["z3_verified"] is True
    assert data["status"] == "ok"
    assert data["kind"] == "cute_swizzle"
    assert data["pad_elems"] == 0
    assert data["contract_comment"] == "# @prove_bank_conflict_free[16](p)"


def test_synth_swizzle_cli_invalid_args_exit_2_no_traceback() -> None:
    """Invalid CLI parameters exit 2 with structured JSON error and no traceback."""
    proc_zero = _run_cli(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "64",
        "--dtype",
        "bfloat16",
        "--width",
        "0",
        "--json",
    )
    assert proc_zero.returncode == 2
    assert "Traceback" not in proc_zero.stderr
    err = json.loads(proc_zero.stdout)
    assert err["ok"] is False
    assert err["error"]["type"] == "ValueError"

    proc_dtype = _run_cli(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "64",
        "--dtype",
        "invalid_dtype",
        "--width",
        "4",
        "--json",
    )
    assert proc_dtype.returncode == 2
    assert "Traceback" not in proc_dtype.stderr


def test_synth_swizzle_unsat_exits_1() -> None:
    """Impossible layout (width > cols) returns status=unsat and CLI exit code 1."""
    proc = _run_cli(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "4",
        "--dtype",
        "float32",
        "--width",
        "8",
        "--json",
    )
    assert proc.returncode == 1
    data = json.loads(proc.stdout)
    assert data["ok"] is False
    assert data["z3_verified"] is False
    assert data["status"] == "unsat"


@pytest.mark.parametrize("bad_banks", [0, 3, 24])
def test_synth_swizzle_rejects_non_pow2_banks(bad_banks: int) -> None:
    with pytest.raises(ValueError, match="power of two"):
        synthesize_swizzle(
            rows=32,
            cols=64,
            dtype="float32",
            width=4,
            num_banks=bad_banks,
        )


@pytest.mark.parametrize("bad_width", [0, -2, 3, 6])
def test_synth_swizzle_rejects_non_pow2_width(bad_width: int) -> None:
    with pytest.raises(ValueError, match="power of two"):
        synthesize_swizzle(
            rows=32,
            cols=64,
            dtype="float32",
            width=bad_width,
        )

    proc = _run_cli(
        "synth-swizzle",
        "--rows",
        "32",
        "--cols",
        "64",
        "--dtype",
        "float32",
        "--width",
        str(bad_width),
        "--json",
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    err = json.loads(proc.stdout)
    assert err["ok"] is False
    assert err["error"]["type"] == "ValueError"
    assert "power of two" in err["error"]["message"]
