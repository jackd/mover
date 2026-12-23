"""Unified benchmark harness for verified `mover` NN kernel suites.

Runs `mover verify`, `mover diff` (MOVER_MODE=off vs MOVER_MODE=assume assembly),
and median wall-clock timing comparisons for all verified Mojo kernel suites,
checking bit-exact numerical agreement between baseline and verified builds.

Usage:
    uv run python benchmarks/run_all.py
    uv run python benchmarks/run_all.py --json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from mover.diff import diff_verified
from mover.pipeline import build_verified, default_mojo_include_dir, find_mojo_binary

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / ".mover-cache" / "bench_runner"

_TIME_LINE_RE = re.compile(
    r"^TIME_US\s+([a-zA-Z0-9_]+)=\s*([0-9.eE+-]+)\s+chk=\s*([0-9.eE+-]+)\s*$"
)


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    path: Path
    # Maps benchmark TIME_US key -> kernel function display_name in `mover diff`
    kernels: dict[str, str]


SUITES: tuple[SuiteSpec, ...] = (
    SuiteSpec(
        name="nn_kernels",
        path=REPO_ROOT / "benchmarks" / "nn_kernels" / "nn_kernels.mojo",
        kernels={
            "rmsnorm": "rmsnorm_kernel",
            "softmax": "softmax_kernel",
            "rope": "rope_kernel",
            "matmul": "matmul_kernel",
        },
    ),
    SuiteSpec(
        name="tile_attention_swiglu",
        path=REPO_ROOT / "benchmarks" / "nn_kernels" / "tile_attention_swiglu.mojo",
        kernels={
            "swiglu": "swiglu_fused_kernel",
            "mha_qk": "mha_qk_scores_kernel",
        },
    ),
)


@dataclass(frozen=True)
class KernelBenchRow:
    suite: str
    kernel: str
    function: str
    base_insns: int
    verified_insns: int
    insn_delta_pct: float
    base_branches: int
    verified_branches: int
    base_us: float
    verified_us: float
    speedup: float
    checksum_match: bool


def _parse_timings(stdout: str) -> dict[str, tuple[float, str]]:
    out: dict[str, tuple[float, str]] = {}
    for line in stdout.splitlines():
        m = _TIME_LINE_RE.match(line.strip())
        if m:
            out[m.group(1)] = (float(m.group(2)), m.group(3))
    return out


def _run_suite(
    spec: SuiteSpec, *, opt_level: int = 3
) -> tuple[dict[str, int], list[KernelBenchRow]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mojo = find_mojo_binary()
    inc = default_mojo_include_dir()

    diff_rep = diff_verified(spec.path, opt_level=opt_level, cache_dir=CACHE_DIR)
    if not diff_rep.verification.ok:
        raise RuntimeError(
            f"Verification failed for {spec.path}:\n{diff_rep.verification.format_text()}"
        )

    diff_by_fn = {r.display_name: r for r in diff_rep.rows}

    off_bin = CACHE_DIR / f"{spec.name}_off"
    ver_bin = CACHE_DIR / f"{spec.name}_verified"

    subprocess.run(
        [
            str(mojo),
            "build",
            f"-O{opt_level}",
            "-I",
            str(inc),
            "-D",
            "MOVER_MODE=off",
            str(spec.path),
            "-o",
            str(off_bin),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    b_rep = build_verified(spec.path, ver_bin, emit="exe", opt_level=opt_level, cache_dir=CACHE_DIR)
    if not b_rep.ok:
        raise RuntimeError(f"Verified build failed for {spec.path}")

    off_run = subprocess.run([str(off_bin)], check=True, capture_output=True, text=True)
    ver_run = subprocess.run([str(ver_bin)], check=True, capture_output=True, text=True)

    off_times = _parse_timings(off_run.stdout)
    ver_times = _parse_timings(ver_run.stdout)

    rows: list[KernelBenchRow] = []
    for key, fn_name in spec.kernels.items():
        if key not in off_times or key not in ver_times:
            raise RuntimeError(f"Missing TIME_US entry for `{key}` in {spec.name}")
        off_us, off_chk = off_times[key]
        ver_us, ver_chk = ver_times[key]
        asm_row = diff_by_fn.get(fn_name)
        rows.append(
            KernelBenchRow(
                suite=spec.name,
                kernel=key,
                function=fn_name,
                base_insns=asm_row.base_insns if asm_row else 0,
                verified_insns=asm_row.verified_insns if asm_row else 0,
                insn_delta_pct=round(asm_row.insn_delta_pct, 1) if asm_row else 0.0,
                base_branches=asm_row.base_branches if asm_row else 0,
                verified_branches=asm_row.verified_branches if asm_row else 0,
                base_us=off_us,
                verified_us=ver_us,
                speedup=round(off_us / ver_us, 2) if ver_us > 0 else 0.0,
                checksum_match=(off_chk == ver_chk),
            )
        )

    summary = {
        "proven": diff_rep.verification.proven_count,
        "axioms": len(diff_rep.verification.axioms),
        "warnings": len(diff_rep.verification.warnings),
    }
    return summary, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all verified `mover` NN kernel benchmarks.")
    parser.add_argument("-O", "--opt-level", type=int, default=3)
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args(argv)

    all_rows: list[KernelBenchRow] = []
    suite_summaries: dict[str, dict[str, int]] = {}
    for spec in SUITES:
        summary, rows = _run_suite(spec, opt_level=args.opt_level)
        suite_summaries[spec.name] = summary
        all_rows.extend(rows)

    if any(not r.checksum_match for r in all_rows):
        print("ERROR: checksum mismatch between baseline and verified build!", file=sys.stderr)
        return 1

    if args.as_json:
        print(
            json.dumps(
                {
                    "suites": suite_summaries,
                    "kernels": [asdict(r) for r in all_rows],
                },
                indent=2,
            )
        )
        return 0

    print("# mover Verified NN Kernel Benchmark Summary (`-O3`)\n")
    for sname, ssum in suite_summaries.items():
        print(
            f"- `{sname}`: {ssum['proven']} obligations proven, "
            f"{ssum['axioms']} audited axioms, {ssum['warnings']} warnings"
        )
    print("")
    print(
        "| Kernel | Insns (Off -> Verified) | Delta | Branches "
        "| Time Off (us) | Time Verified (us) | Speedup | Checksum |"
    )
    print("| :--- | :---: | :---: | :---: | ---: | ---: | :---: | :---: |")
    for r in all_rows:
        chk = "OK" if r.checksum_match else "MISMATCH"
        print(
            f"| `{r.kernel}` (`{r.function}`) | {r.base_insns} -> {r.verified_insns} | "
            f"{r.insn_delta_pct:+.1f}% | {r.base_branches} -> {r.verified_branches} | "
            f"{r.base_us:.1f} | {r.verified_us:.1f} | **{r.speedup:.2f}x** | {chk} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
