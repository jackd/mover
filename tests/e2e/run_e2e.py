"""Unified fail-closed E2E test runner for `mover` (`tests/e2e/`).

Usage:
    TMPDIR=/home/antigravity/jackd/mover/tmp uv run --no-sync \
        python tests/e2e/run_e2e.py --collect-only
    TMPDIR=/home/antigravity/jackd/mover/tmp uv run --no-sync python tests/e2e/run_e2e.py --tier 1
    TMPDIR=/home/antigravity/jackd/mover/tmp uv run --no-sync python tests/e2e/run_e2e.py --tier all
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
REPO_TMP: Path = REPO_ROOT / "tmp"

TIER_CONFIG: dict[str, tuple[list[str], int]] = {
    "1": (
        [
            "tests/e2e/test_tier1_features.py",
            "tests/e2e/test_tier1_phase6_7.py",
            "tests/e2e/test_tier1_phase8.py",
        ],
        136,
    ),
    "2": (
        [
            "tests/e2e/test_tier2_boundaries.py",
            "tests/e2e/test_tier2_phase6_7.py",
            "tests/e2e/test_tier2_phase8.py",
        ],
        128,
    ),
    "3": (
        [
            "tests/e2e/test_tier3_combinations.py",
            "tests/e2e/test_tier3_phase6_7.py",
            "tests/e2e/test_tier3_phase8.py",
        ],
        31,
    ),
    "4": (
        [
            "tests/e2e/test_tier4_workloads.py",
            "tests/e2e/test_tier4_phase6_7.py",
            "tests/e2e/test_tier4_phase8.py",
        ],
        17,
    ),
    "all": (
        [
            "tests/e2e/test_tier1_features.py",
            "tests/e2e/test_tier1_phase6_7.py",
            "tests/e2e/test_tier1_phase8.py",
            "tests/e2e/test_tier2_boundaries.py",
            "tests/e2e/test_tier2_phase6_7.py",
            "tests/e2e/test_tier2_phase8.py",
            "tests/e2e/test_tier3_combinations.py",
            "tests/e2e/test_tier3_phase6_7.py",
            "tests/e2e/test_tier3_phase8.py",
            "tests/e2e/test_tier4_workloads.py",
            "tests/e2e/test_tier4_phase6_7.py",
            "tests/e2e/test_tier4_phase8.py",
        ],
        314,
    ),
}


def _has_keyword_filter(passthrough: Sequence[str]) -> bool:
    return any(arg == "-k" or arg.startswith("-k") for arg in passthrough)


def _default_workers() -> str:
    # `mojo build` is internally multi-threaded; running cpu_count // 2 workers
    # avoids thread oversubscription on 4-core VMs while still saturating cores.
    cpus = os.cpu_count() or 1
    return str(max(1, min(cpus // 2, 4)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified opaque-box E2E test runner for mover (Tiers 1-4)."
    )
    parser.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "all"),
        default="all",
        help="Select E2E tier to execute (default: all).",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Collect tests and validate minimum tier thresholds without running compilers.",
    )
    parser.add_argument(
        "-n",
        "--workers",
        default=None,
        help=(
            "Number of pytest-xdist parallel workers (e.g. '2', 'auto', or '0'/'1' for serial). "
            "Defaults to max(1, min(cpu_count // 2, 4)) when running tests; "
            "disabled for --collect-only."
        ),
    )
    args, passthrough = parser.parse_known_args(argv)

    tier_files, default_min = TIER_CONFIG[args.tier]
    min_collected = 1 if _has_keyword_filter(passthrough) else default_min

    REPO_TMP.mkdir(parents=True, exist_ok=True)
    raw_tmp = tempfile.mkdtemp(prefix="run_e2e_", dir=str(REPO_TMP))
    os.chmod(raw_tmp, 0o700)
    run_tmp = Path(raw_tmp)

    try:
        stats_file = run_tmp / "stats.json"
        basetemp = run_tmp / "pytest_tmp"

        env = dict(os.environ)
        env["TMPDIR"] = str(REPO_TMP)
        env["MOVER_E2E_STATS_FILE"] = str(stats_file)

        cmd = [
            sys.executable,
            "-m",
            "pytest",
            f"--basetemp={basetemp}",
            *tier_files,
        ]
        if args.collect_only:
            cmd.append("--collect-only")
        else:
            workers = args.workers if args.workers is not None else _default_workers()
            if workers not in ("0", "1"):
                cmd.extend(["-n", workers, "--dist", "worksteal"])
        cmd.extend(passthrough)

        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)

        if not stats_file.exists():
            print(
                f"run_e2e error: pytest did not emit stats file at {stats_file} "
                f"(rc={proc.returncode})",
                file=sys.stderr,
            )
            return 1

        stats = json.loads(stats_file.read_text(encoding="utf-8"))
        collected = int(stats.get("collected", 0))
        passed = int(stats.get("passed", 0))
        failed = int(stats.get("failed", 0))
        errors = int(stats.get("error", 0))
        skipped = int(stats.get("skipped", 0))
        xfailed = int(stats.get("xfailed", 0))
        xpassed = int(stats.get("xpassed", 0))

        if collected < min_collected:
            print(
                f"run_e2e error: tier={args.tier} collected {collected} tests, "
                f"below required minimum {min_collected}.",
                file=sys.stderr,
            )
            return 1

        if args.collect_only:
            if proc.returncode != 0:
                print(
                    f"run_e2e error: --collect-only exited with {proc.returncode}.",
                    file=sys.stderr,
                )
                return 1
            print(
                f"run_e2e collect-only OK: tier={args.tier} collected={collected} "
                f"(min_required={min_collected})"
            )
            return 0

        all_clean = (
            proc.returncode == 0
            and failed == 0
            and errors == 0
            and skipped == 0
            and xfailed == 0
            and xpassed == 0
            and passed == collected
        )
        if not all_clean:
            print(
                f"run_e2e FAILED (tier={args.tier}): rc={proc.returncode} "
                f"collected={collected} passed={passed} failed={failed} "
                f"error={errors} skipped={skipped} xfailed={xfailed} xpassed={xpassed}",
                file=sys.stderr,
            )
            return 1

        print(
            f"run_e2e PASSED (tier={args.tier}): {passed}/{collected} tests passed "
            f"(0 failed, 0 errors, 0 skipped)."
        )
        return 0
    finally:
        shutil.rmtree(run_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
