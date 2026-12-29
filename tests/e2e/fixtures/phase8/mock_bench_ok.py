"""Deterministic offline mock `--bench-cmd` script for Phase 8 `mover tune` E2E tests.

Validates the staged `manifest.json` contract from `PROJECT.md § Interface Contracts 8.2`
and emits wrapped timing JSON with `ptxas` register/spill metadata.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def _validate_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file does not exist: {manifest_path}")
    data: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Manifest must be a JSON object, got {type(data).__name__}")
    for key in ("source_file", "target_accelerator", "variants"):
        if key not in data:
            raise ValueError(f"Manifest missing required key {key!r}")
    variants = data["variants"]
    if not isinstance(variants, list) or not variants:
        raise ValueError("Manifest 'variants' must be a non-empty list")
    for var in variants:
        if not isinstance(var, dict):
            raise ValueError(f"Manifest variant must be dict, got {type(var).__name__}")
        for vkey in (
            "name",
            "strategy",
            "loop_unroll",
            "ptx_paths",
            "cubin_paths",
            "entry_symbols",
        ):
            if vkey not in var:
                raise ValueError(f"Manifest variant missing key {vkey!r}: {var}")
        ptx_paths = var["ptx_paths"]
        if not isinstance(ptx_paths, list) or not ptx_paths:
            raise ValueError(f"Variant {var['name']!r} has empty ptx_paths")
        for ptx_str in ptx_paths:
            ptx_file = Path(str(ptx_str))
            if not ptx_file.is_file() or ptx_file.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Variant {var['name']!r} missing or empty PTX artifact: {ptx_file}"
                )
    return data


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]

    sentinel = os.environ.get("MOVER_MOCK_SENTINEL")
    if sentinel:
        Path(sentinel).write_text("invoked\n", encoding="utf-8")

    manifest_str = args[0] if args else os.environ.get("MOVER_TUNE_MANIFEST", "")
    if not manifest_str:
        print("mock_bench_ok: missing MOVER_TUNE_MANIFEST or manifest arg", file=sys.stderr)
        return 2

    manifest = _validate_manifest(Path(manifest_str))

    timings_table: dict[str, dict[str, Any]] = {
        "native_assume": {
            "latency_us": 25.0,
            "max_abs_diff": 0.0,
            "regs": 32,
            "spill_bytes": 0,
            "stack_bytes": 0,
        },
        "lower_auto": {
            "latency_us": 16.0,
            "max_abs_diff": 0.0,
            "regs": 28,
            "spill_bytes": 0,
            "stack_bytes": 0,
        },
        "lower_unroll_2": {
            "latency_us": 12.5,
            "max_abs_diff": 0.0,
            "regs": 26,
            "spill_bytes": 0,
            "stack_bytes": 0,
        },
        "lower_unroll_4": {
            "latency_us": 14.0,
            "max_abs_diff": 0.0,
            "regs": 34,
            "spill_bytes": 0,
            "stack_bytes": 0,
        },
        "lower_disable": {
            "latency_us": 22.0,
            "max_abs_diff": 0.0,
            "regs": 24,
            "spill_bytes": 0,
            "stack_bytes": 0,
        },
    }

    variant_results: dict[str, dict[str, Any]] = {}
    for var in manifest["variants"]:
        name = str(var["name"])
        variant_results[name] = timings_table.get(
            name,
            {
                "latency_us": 20.0,
                "max_abs_diff": 0.0,
                "regs": 30,
                "spill_bytes": 0,
                "stack_bytes": 0,
            },
        )

    payload: dict[str, Any] = {
        "gpu_name": "Mock-GPU-L4",
        "target_accelerator": manifest["target_accelerator"],
        "variants": variant_results,
    }
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
