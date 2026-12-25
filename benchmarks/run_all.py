"""Unified 3-way CPU benchmark harness for verified `mover` NN and MAX kernel suites.

Runs `mover verify`, 3-way `mover diff --lower` (`Off` vs `Assume` vs Phase 2A `Lower`),
and interleaved median wall-clock timing comparisons across all 3 native executables
(`Off`, `Assume`, `Lower --emit exe`), verifying numerical parity across every kernel.

Usage:
    uv run python benchmarks/run_all.py
    uv run python benchmarks/run_all.py --suite max_cpu_kernels --suite max_swiglu_fused
    uv run python benchmarks/run_all.py --rounds 3 --json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from mover.diff import diff_verified
from mover.ir_lower import IRLoweringError
from mover.pipeline import (
    build_verified,
    default_mojo_include_dir,
    find_mojo_binary,
    lower_verified,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / ".mover-cache" / "bench_runner"

_TIME_LINE_RE = re.compile(
    r"^TIME_US\s+([a-zA-Z0-9_]+)=\s*([0-9.eE+-]+)\s+chk=\s*([0-9.eE+-]+)\s*$"
)


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    path: Path
    # Maps benchmark output key -> kernel function display_name in `mover diff`
    kernels: dict[str, str]
    desugar_comments: bool = False
    output_format: Literal["time_us", "ns_3col"] = "time_us"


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
    SuiteSpec(
        name="max_cpu_kernels",
        path=REPO_ROOT / "benchmarks" / "max_kernels" / "max_cpu_kernels.mojo",
        kernels={
            "max_rms_norm_cpu": "max_rms_norm_cpu",
            "max_softmax_step3_cpu": "max_softmax_step3_cpu",
            "max_rope_apply_cpu": "max_rope_apply_cpu",
            "max_gather_checked_cpu": "max_gather_checked_cpu",
        },
        desugar_comments=True,
        output_format="ns_3col",
    ),
    SuiteSpec(
        name="max_swiglu_fused",
        path=REPO_ROOT / "benchmarks" / "max_kernels" / "max_swiglu_fused.mojo",
        kernels={
            "max_swiglu_fused": "max_swiglu_fused",
        },
        desugar_comments=True,
        output_format="ns_3col",
    ),
)


@dataclass(frozen=True)
class KernelBenchRow:
    suite: str
    kernel: str
    function: str
    base_insns: int
    verified_insns: int
    lower_insns: int | None
    insn_delta_assume_pct: float
    insn_delta_lower_pct: float | None
    base_branches: int
    verified_branches: int
    lower_branches: int | None
    base_calls: int
    verified_calls: int
    lower_calls: int | None
    base_us: float
    verified_us: float
    lower_us: float | None
    speedup_assume: float
    speedup_lower: float | None
    checksum_match: bool


def _parse_timings(
    stdout: str, output_format: Literal["time_us", "ns_3col"]
) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if output_format == "time_us":
            m = _TIME_LINE_RE.match(line)
            if m:
                out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
        else:
            parts = line.split()
            if len(parts) == 3:
                try:
                    out[parts[0]] = (float(parts[1]) / 1000.0, float(parts[2]))
                except ValueError:
                    continue
    return out


def _checksums_match(a: float, b: float, c: float | None) -> bool:
    ok_ab = math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)
    if c is None:
        return ok_ab
    return ok_ab and math.isclose(a, c, rel_tol=1e-5, abs_tol=1e-5)


def _run_suite(
    spec: SuiteSpec, *, opt_level: int = 3, rounds: int = 3
) -> tuple[dict[str, object], list[KernelBenchRow]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mojo = find_mojo_binary()
    inc = default_mojo_include_dir()

    lower_supported = True
    try:
        diff_rep = diff_verified(
            spec.path,
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            desugar_comments=spec.desugar_comments,
            include_lower=True,
        )
    except IRLoweringError:
        lower_supported = False
        diff_rep = diff_verified(
            spec.path,
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            desugar_comments=spec.desugar_comments,
            include_lower=False,
        )

    if not diff_rep.verification.ok:
        raise RuntimeError(
            f"Verification failed for {spec.path}:\n{diff_rep.verification.format_text()}"
        )

    diff_by_fn = {r.display_name: r for r in diff_rep.rows}

    off_bin = CACHE_DIR / f"{spec.name}_off"
    assume_bin = CACHE_DIR / f"{spec.name}_assume"
    lower_bin = CACHE_DIR / f"{spec.name}_lower"

    off_cmd = [str(mojo), "build", f"-O{opt_level}"]
    if not spec.desugar_comments:
        off_cmd.extend(["-I", str(inc), "-D", "MOVER_MODE=off"])
    off_cmd.extend([str(spec.path), "-o", str(off_bin)])
    subprocess.run(off_cmd, check=True, capture_output=True, text=True)

    b_rep = build_verified(
        spec.path,
        assume_bin,
        emit="exe",
        opt_level=opt_level,
        cache_dir=CACHE_DIR,
        desugar_comments=spec.desugar_comments,
    )
    if not b_rep.ok:
        raise RuntimeError(f"Verified build failed for {spec.path}")

    l_rep = None
    if lower_supported:
        try:
            l_rep = lower_verified(
                spec.path,
                lower_bin,
                emit="exe",
                opt_level=opt_level,
                cache_dir=CACHE_DIR,
                desugar_comments=spec.desugar_comments,
            )
            if not l_rep.verification.ok:
                raise RuntimeError(f"Phase 2A lower build failed for {spec.path}")
        except IRLoweringError:
            lower_supported = False
            l_rep = None

    off_samples: dict[str, list[float]] = {k: [] for k in spec.kernels}
    assume_samples: dict[str, list[float]] = {k: [] for k in spec.kernels}
    lower_samples: dict[str, list[float]] = {k: [] for k in spec.kernels}
    off_chk: dict[str, float] = {}
    assume_chk: dict[str, float] = {}
    lower_chk: dict[str, float] = {}

    run_targets: list[tuple[Path, dict[str, list[float]], dict[str, float]]] = [
        (off_bin, off_samples, off_chk),
        (assume_bin, assume_samples, assume_chk),
    ]
    if lower_supported:
        run_targets.append((lower_bin, lower_samples, lower_chk))

    for _ in range(max(1, rounds)):
        for bin_path, samples_map, chk_map in run_targets:
            proc = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
            parsed = _parse_timings(proc.stdout, spec.output_format)
            for key in spec.kernels:
                if key not in parsed:
                    raise RuntimeError(
                        f"Missing timing entry for `{key}` in {spec.name} ({bin_path.name})"
                    )
                samples_map[key].append(parsed[key][0])
                chk_map[key] = parsed[key][1]

    rows: list[KernelBenchRow] = []
    for key, fn_name in spec.kernels.items():
        off_us = statistics.median(off_samples[key])
        assume_us = statistics.median(assume_samples[key])
        low_us = statistics.median(lower_samples[key]) if lower_supported else None
        asm_row = diff_by_fn.get(fn_name)
        base_insns = asm_row.base_insns if asm_row else 0
        ver_insns = asm_row.verified_insns if asm_row else 0
        low_insns = (
            asm_row.lower_insns
            if (lower_supported and asm_row and asm_row.lower_insns is not None)
            else None
        )
        delta_assume = round(asm_row.insn_delta_pct, 1) if asm_row else 0.0
        delta_lower = (
            round(((low_insns - base_insns) / base_insns) * 100.0, 1)
            if (low_insns is not None and base_insns)
            else None
        )
        rows.append(
            KernelBenchRow(
                suite=spec.name,
                kernel=key,
                function=fn_name,
                base_insns=base_insns,
                verified_insns=ver_insns,
                lower_insns=low_insns,
                insn_delta_assume_pct=delta_assume,
                insn_delta_lower_pct=delta_lower,
                base_branches=asm_row.base_branches if asm_row else 0,
                verified_branches=asm_row.verified_branches if asm_row else 0,
                lower_branches=(
                    asm_row.lower_branches
                    if (lower_supported and asm_row and asm_row.lower_branches is not None)
                    else None
                ),
                base_calls=asm_row.base_calls if asm_row else 0,
                verified_calls=asm_row.verified_calls if asm_row else 0,
                lower_calls=(
                    asm_row.lower_calls
                    if (lower_supported and asm_row and asm_row.lower_calls is not None)
                    else None
                ),
                base_us=round(off_us, 1),
                verified_us=round(assume_us, 1),
                lower_us=round(low_us, 1) if low_us is not None else None,
                speedup_assume=round(off_us / assume_us, 2) if assume_us > 0 else 0.0,
                speedup_lower=(
                    round(off_us / low_us, 2) if (low_us is not None and low_us > 0) else None
                ),
                checksum_match=_checksums_match(
                    off_chk[key],
                    assume_chk[key],
                    lower_chk[key] if lower_supported else None,
                ),
            )
        )

    lower_stats_dict: dict[str, int] | None = None
    if l_rep is not None:
        st = l_rep.stats
        lower_stats_dict = {
            "functions_lowered": st.functions_lowered,
            "param_ranges_added": st.param_ranges_added,
            "return_ranges_added": st.return_ranges_added,
            "param_aligns_added": st.param_aligns_added,
            "mem_aligns_upgraded": st.mem_aligns_upgraded,
            "branches_folded": st.branches_folded,
            "div_rem_rewrites_applied": st.div_rem_rewrites_applied,
            "noalias_params_added": st.noalias_params_added,
            "alias_scopes_added": st.alias_scopes_added,
        }
    summary: dict[str, object] = {
        "proven": diff_rep.verification.proven_count,
        "axioms": len(diff_rep.verification.axioms),
        "warnings": len(diff_rep.verification.warnings),
        "lower_supported": lower_supported,
        "lower_stats": lower_stats_dict,
    }
    return summary, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run 3-way (Off / Assume / Lower --emit exe) CPU benchmarks "
            "for verified `mover` suites."
        )
    )
    parser.add_argument("-O", "--opt-level", type=int, default=3)
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Interleaved A/B/C execution rounds per suite (default: 3).",
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=[s.name for s in SUITES],
        help="Run only the named suite(s); repeatable.",
    )
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args(argv)

    selected = [s for s in SUITES if not args.suite or s.name in args.suite]

    all_rows: list[KernelBenchRow] = []
    suite_summaries: dict[str, dict[str, object]] = {}
    for spec in selected:
        summary, rows = _run_suite(spec, opt_level=args.opt_level, rounds=args.rounds)
        suite_summaries[spec.name] = summary
        all_rows.extend(rows)

    if any(not r.checksum_match for r in all_rows):
        print(
            "ERROR: checksum mismatch across Off / Assume / Lower executables!",
            file=sys.stderr,
        )
        return 1

    if args.as_json:
        print(
            json.dumps(
                {
                    "opt_level": args.opt_level,
                    "rounds": args.rounds,
                    "suites": suite_summaries,
                    "kernels": [asdict(r) for r in all_rows],
                },
                indent=2,
            )
        )
        return 0

    print(
        f"# mover 3-Way Verified CPU Benchmark Summary "
        f"(`-O{args.opt_level}`, {args.rounds} interleaved rounds)\n"
    )
    for sname, ssum in suite_summaries.items():
        print(
            f"- `{sname}`: {ssum['proven']} obligations proven, "
            f"{ssum['axioms']} audited axioms, {ssum['warnings']} warnings"
        )
    print("")
    print(
        "| Kernel | Insns (Off -> Assume -> Lower) | Calls (Off -> Assume -> Lower) "
        "| Off (us) | Assume (us) | Lower (us) | Speedup (Assume / Lower) | Checksum |"
    )
    print("| :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |")
    for r in all_rows:
        chk = "OK" if r.checksum_match else "MISMATCH"
        low_insns_s = str(r.lower_insns) if r.lower_insns is not None else "n/a"
        low_calls_s = str(r.lower_calls) if r.lower_calls is not None else "n/a"
        low_us_s = f"{r.lower_us:.1f}" if r.lower_us is not None else "n/a"
        sp_low_s = f"**{r.speedup_lower:.2f}x**" if r.speedup_lower is not None else "n/a"
        print(
            f"| `{r.kernel}` (`{r.function}`) | "
            f"{r.base_insns} -> {r.verified_insns} -> {low_insns_s} | "
            f"{r.base_calls} -> {r.verified_calls} -> {low_calls_s} | "
            f"{r.base_us:.1f} | {r.verified_us:.1f} | {low_us_s} | "
            f"{r.speedup_assume:.2f}x / {sp_low_s} | {chk} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
