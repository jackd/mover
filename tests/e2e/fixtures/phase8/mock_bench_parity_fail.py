"""Deterministic offline mock `--bench-cmd` script simulating parity & latency failures."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mock parity/latency failure benchmark script.")
    parser.add_argument(
        "--mode",
        choices=("partial", "all", "bad_latency"),
        default="partial",
        help="Failure mode to simulate.",
    )
    parser.add_argument("manifest", nargs="?", default=None, help="Optional manifest.json path.")
    parsed = parser.parse_args(argv)

    manifest_str = parsed.manifest or os.environ.get("MOVER_TUNE_MANIFEST", "")
    if not manifest_str:
        print("mock_bench_parity_fail: missing manifest path", file=sys.stderr)
        return 2
    manifest_path = Path(manifest_str)
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    variants = manifest.get("variants", [])
    names = [str(v["name"]) for v in variants if isinstance(v, dict) and "name" in v]

    results: dict[str, dict[str, Any]] = {}
    if parsed.mode == "partial":
        # Fastest variant fails default tolerance (max_abs_diff = 0.05 > 0.0),
        # while slower variants pass (max_abs_diff = 0.0).
        fastest = "lower_unroll_2" if "lower_unroll_2" in names else names[-1]
        for idx, name in enumerate(names):
            if name == fastest:
                results[name] = {
                    "latency_us": 10.0,
                    "max_abs_diff": 0.05,
                    "regs": 26,
                    "spill_bytes": 0,
                    "stack_bytes": 0,
                }
            elif name == "native_assume":
                results[name] = {
                    "latency_us": 25.0,
                    "max_abs_diff": 0.0,
                    "regs": 32,
                    "spill_bytes": 0,
                    "stack_bytes": 0,
                }
            else:
                results[name] = {
                    "latency_us": 18.0 + float(idx),
                    "max_abs_diff": 0.0,
                    "regs": 28,
                    "spill_bytes": 0,
                    "stack_bytes": 0,
                }
    elif parsed.mode == "all":
        for idx, name in enumerate(names):
            results[name] = {
                "latency_us": 15.0 + float(idx),
                "max_abs_diff": 0.25,
                "regs": 30,
                "spill_bytes": 0,
                "stack_bytes": 0,
            }
    else:
        for idx, name in enumerate(names):
            results[name] = {
                "latency_us": -1.0 if idx == 0 else 20.0,
                "max_abs_diff": 0.0,
            }

    print(json.dumps({"gpu_name": "Mock-GPU-L4", "variants": results}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
