"""Unified NVIDIA GPU verification, PTX/ptxas register analysis, and benchmark runner.

Run on an NVIDIA GPU host (e.g., A100 `sm_80`, L4 `sm_89`, H100 `sm_90`) with `max` installed:
    uv run python benchmarks/gpu_kernels/run_gpu_benchmarks.py
    uv run python benchmarks/gpu_kernels/run_gpu_benchmarks.py --json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from mover.diff import diff_verified
from mover.pipeline import build_verified, default_mojo_include_dir, find_mojo_binary

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".mover-cache" / "gpu_bench_runner"

_TIME_LINE_RE = re.compile(
    r"^TIME_US\s+([a-zA-Z0-9_]+)=\s*([0-9.eE+-]+)\s+chk=\s*([0-9.eE+-]+)\s*$"
)
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")


@dataclass(frozen=True)
class GpuSuiteSpec:
    name: str
    path: Path
    # Maps TIME_US key -> Mojo kernel display_name
    kernels: dict[str, str]


SUITES: tuple[GpuSuiteSpec, ...] = (
    GpuSuiteSpec(
        name="gpu_phase0_hints",
        path=REPO_ROOT / "benchmarks" / "gpu_kernels" / "gpu_phase0_hints.mojo",
        kernels={
            "gpu_div_mod_const": "gpu_div_mod_const",
            "gpu_runtime_pow2": "gpu_runtime_pow2",
            "gpu_vec4_tail": "gpu_vec4_tail",
            "gpu_align16_vec4": "gpu_align16_vec4",
            "gpu_disjoint_hoist": "gpu_disjoint_hoist",
            "gpu_disjoint_store_hoist": "gpu_disjoint_store_hoist",
            "gpu_bounds_checked": "gpu_bounds_checked",
        },
    ),
    GpuSuiteSpec(
        name="gpu_nn_kernels",
        path=REPO_ROOT / "benchmarks" / "gpu_kernels" / "gpu_nn_kernels.mojo",
        kernels={
            "gpu_rmsnorm": "gpu_rmsnorm_kernel",
            "gpu_softmax": "gpu_softmax_kernel",
            "gpu_rope": "gpu_rope_kernel",
            "gpu_matmul": "gpu_matmul_kernel",
            "gpu_swiglu": "gpu_swiglu_kernel",
            "gpu_mha_qk": "gpu_mha_qk_kernel",
        },
    ),
)


@dataclass(frozen=True)
class PtxasStats:
    regs: int | None
    spill_stores: int
    spill_loads: int
    v4_ops: int
    scalar_global_ops: int


@dataclass(frozen=True)
class GpuKernelBenchRow:
    suite: str
    kernel: str
    function: str
    base_insns: int
    verified_insns: int
    insn_delta_pct: float
    base_divs: int
    verified_divs: int
    base_branches: int
    verified_branches: int
    base_v4: int
    verified_v4: int
    base_regs: int | None
    verified_regs: int | None
    base_spills: int
    verified_spills: int
    base_us: float | None
    verified_us: float | None
    speedup: float | None
    checksum_match: bool | None


def detect_gpu_target() -> tuple[str, str]:
    """Return `(gpu_name, sm_arch)` via `nvidia-smi`."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "CPU-only (no nvidia-smi)", "sm_80"
    proc = subprocess.run(
        [smi, "--query-gpu=name,compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return "Unknown GPU", "sm_80"
    first = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    name = parts[0]
    cap = parts[1].replace(".", "") if len(parts) > 1 else "80"
    return name, f"sm_{cap}"


def find_ptxas() -> str | None:
    for cand in (shutil.which("ptxas"), "/usr/local/cuda/bin/ptxas"):
        if cand and Path(cand).exists():
            return cand
    return None


_PTX_TARGET_RE = re.compile(r"^\.target\s+([A-Za-z0-9_]+)", re.MULTILINE)


def analyze_ptx_file(ptx_path: Path, sm_arch: str, ptxas_bin: str | None) -> PtxasStats:
    text = ptx_path.read_text(encoding="utf-8")
    v4_ops = text.count("ld.global.v4") + text.count("st.global.v4")
    scalar_global_ops = text.count("ld.global.b32") + text.count("st.global.b32")
    regs: int | None = None
    spill_stores = 0
    spill_loads = 0
    if ptxas_bin:
        m_tgt = _PTX_TARGET_RE.search(text)
        ptxas_arch = m_tgt.group(1) if m_tgt else sm_arch
        out_cubin = ptx_path.with_suffix(".cubin")
        proc = subprocess.run(
            [
                ptxas_bin,
                "--verbose",
                f"--gpu-name={ptxas_arch}",
                str(ptx_path),
                "-o",
                str(out_cubin),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        out_cubin.unlink(missing_ok=True)
        combined = f"{proc.stdout}\n{proc.stderr}"
        m_reg = _PTXAS_REGS_RE.search(combined)
        if m_reg:
            regs = int(m_reg.group(1))
        m_sp = _PTXAS_SPILL_RE.search(combined)
        if m_sp:
            spill_stores = int(m_sp.group(1))
            spill_loads = int(m_sp.group(2))
    return PtxasStats(
        regs=regs,
        spill_stores=spill_stores,
        spill_loads=spill_loads,
        v4_ops=v4_ops,
        scalar_global_ops=scalar_global_ops,
    )


def _parse_timings(stdout: str) -> dict[str, tuple[float, str]]:
    out: dict[str, tuple[float, str]] = {}
    for line in stdout.splitlines():
        m = _TIME_LINE_RE.match(line.strip())
        if m:
            out[m.group(1)] = (float(m.group(2)), m.group(3))
    return out


def _find_ptx_sidecar(prefix_glob: str, linkage_name: str) -> Path | None:
    for p in sorted(CACHE_DIR.glob(prefix_glob)):
        if linkage_name in p.name:
            return p
    return None


def _run_suite(
    spec: GpuSuiteSpec,
    *,
    sm_arch: str,
    opt_level: int = 3,
    run_hardware: bool = True,
    ptxas_bin: str | None = None,
) -> tuple[dict[str, int], list[GpuKernelBenchRow]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mojo = find_mojo_binary()
    inc = default_mojo_include_dir()

    diff_rep = diff_verified(
        spec.path,
        opt_level=opt_level,
        cache_dir=CACHE_DIR,
        target_accelerator=sm_arch,
    )
    if not diff_rep.verification.passes_policy(deny_warnings=True):
        raise RuntimeError(
            f"Verification/warning policy failed for {spec.path}:\n"
            f"{diff_rep.verification.format_text(deny_warnings=True)}"
        )

    diff_by_fn = {r.display_name: r for r in diff_rep.rows}
    fn_syms = diff_rep.verification.function_symbols

    off_times: dict[str, tuple[float, str]] = {}
    ver_times: dict[str, tuple[float, str]] = {}
    if run_hardware:
        off_bin = CACHE_DIR / f"{spec.name}_{sm_arch}_off"
        ver_bin = CACHE_DIR / f"{spec.name}_{sm_arch}_verified"
        subprocess.run(
            [
                str(mojo),
                "build",
                f"-O{opt_level}",
                "--target-accelerator",
                sm_arch,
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
        b_rep = build_verified(
            spec.path,
            ver_bin,
            emit="exe",
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            deny_warnings=True,
            target_accelerator=sm_arch,
        )
        if not b_rep.passes_policy(deny_warnings=True):
            raise RuntimeError(f"Verified build failed for {spec.path}")

        off_run = subprocess.run([str(off_bin)], check=True, capture_output=True, text=True)
        ver_run = subprocess.run([str(ver_bin)], check=True, capture_output=True, text=True)
        off_times = _parse_timings(off_run.stdout)
        ver_times = _parse_timings(ver_run.stdout)

    rows: list[GpuKernelBenchRow] = []
    for key, fn_name in spec.kernels.items():
        asm_row = diff_by_fn.get(fn_name)
        linkage = fn_syms.get(fn_name, fn_name)
        off_ptx = _find_ptx_sidecar(f"{spec.path.stem}_*.off_*.ptx", linkage)
        ver_ptx = _find_ptx_sidecar(f"{spec.path.stem}_*.assume_*.ptx", linkage)
        base_s = (
            analyze_ptx_file(off_ptx, sm_arch, ptxas_bin)
            if off_ptx
            else PtxasStats(None, 0, 0, 0, 0)
        )
        ver_s = (
            analyze_ptx_file(ver_ptx, sm_arch, ptxas_bin)
            if ver_ptx
            else PtxasStats(None, 0, 0, 0, 0)
        )

        off_us: float | None = None
        ver_us: float | None = None
        speedup: float | None = None
        chk_match: bool | None = None
        if run_hardware:
            if key not in off_times or key not in ver_times:
                raise RuntimeError(f"Missing TIME_US entry for `{key}` in {spec.name}")
            off_us, off_chk = off_times[key]
            ver_us, ver_chk = ver_times[key]
            speedup = round(off_us / ver_us, 2) if ver_us > 0 else 0.0
            # Allow tiny FP rounding tolerance if FMA/order differs, while reporting exact match
            try:
                chk_match = abs(float(off_chk) - float(ver_chk)) <= 1e-4 * max(
                    1.0, abs(float(off_chk))
                )
            except ValueError:
                chk_match = off_chk == ver_chk

        rows.append(
            GpuKernelBenchRow(
                suite=spec.name,
                kernel=key,
                function=fn_name,
                base_insns=asm_row.base_insns if asm_row else 0,
                verified_insns=asm_row.verified_insns if asm_row else 0,
                insn_delta_pct=round(asm_row.insn_delta_pct, 1) if asm_row else 0.0,
                base_divs=asm_row.base_divs if asm_row else 0,
                verified_divs=asm_row.verified_divs if asm_row else 0,
                base_branches=asm_row.base_branches if asm_row else 0,
                verified_branches=asm_row.verified_branches if asm_row else 0,
                base_v4=base_s.v4_ops,
                verified_v4=ver_s.v4_ops,
                base_regs=base_s.regs,
                verified_regs=ver_s.regs,
                base_spills=base_s.spill_stores + base_s.spill_loads,
                verified_spills=ver_s.spill_stores + ver_s.spill_loads,
                base_us=off_us,
                verified_us=ver_us,
                speedup=speedup,
                checksum_match=chk_match,
            )
        )

    summary = {
        "proven": diff_rep.verification.proven_count,
        "axioms": len(diff_rep.verification.axioms),
        "warnings": len(diff_rep.verification.warnings),
    }
    return summary, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run verified NVIDIA GPU kernel benchmarks.")
    parser.add_argument(
        "--arch", default=None, help="Override SM target (e.g. sm_80, sm_89, sm_90)"
    )
    parser.add_argument("-O", "--opt-level", type=int, default=3)
    parser.add_argument(
        "--ptx-only", action="store_true", help="Skip GPU execution (PTX/ptxas only)"
    )
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args(argv)

    gpu_name, detected_sm = detect_gpu_target()
    sm_arch = args.arch or detected_sm
    ptxas_bin = find_ptxas()
    run_hw = (not args.ptx_only) and (shutil.which("nvidia-smi") is not None)

    all_rows: list[GpuKernelBenchRow] = []
    suite_summaries: dict[str, dict[str, int]] = {}
    for spec in SUITES:
        summary, rows = _run_suite(
            spec,
            sm_arch=sm_arch,
            opt_level=args.opt_level,
            run_hardware=run_hw,
            ptxas_bin=ptxas_bin,
        )
        suite_summaries[spec.name] = summary
        all_rows.extend(rows)

    if run_hw and any(r.checksum_match is False for r in all_rows):
        print("ERROR: checksum mismatch between baseline and verified GPU builds!", file=sys.stderr)
        return 1

    if args.as_json:
        print(
            json.dumps(
                {
                    "gpu": gpu_name,
                    "sm_arch": sm_arch,
                    "ptxas": ptxas_bin,
                    "suites": suite_summaries,
                    "kernels": [asdict(r) for r in all_rows],
                },
                indent=2,
            )
        )
        return 0

    print(
        f"# mover Verified NVIDIA GPU Benchmark Summary ({gpu_name}, `{sm_arch}`, "
        f"`-O{args.opt_level}`)\n"
    )
    for sname, ssum in suite_summaries.items():
        print(
            f"- `{sname}`: {ssum['proven']} obligations proven, "
            f"{ssum['axioms']} audited axioms, {ssum['warnings']} warnings"
        )
    print("")
    print(
        "| Kernel | PTX Insns (Off -> Verified) | Delta | Divs | `v4` Ops | SASS Regs | "
        "Time Off (us) | Time Verified (us) | Speedup | Checksum |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |")
    for r in all_rows:
        regs_s = (
            f"{r.base_regs} -> {r.verified_regs}"
            if r.base_regs is not None and r.verified_regs is not None
            else "n/a"
        )
        t_off = f"{r.base_us:.1f}" if r.base_us is not None else "n/a"
        t_ver = f"{r.verified_us:.1f}" if r.verified_us is not None else "n/a"
        sp_s = f"**{r.speedup:.2f}x**" if r.speedup is not None else "n/a"
        chk = "OK" if r.checksum_match else ("MISMATCH" if r.checksum_match is False else "n/a")
        print(
            f"| `{r.kernel}` | {r.base_insns} -> {r.verified_insns} | {r.insn_delta_pct:+.1f}% | "
            f"{r.base_divs} -> {r.verified_divs} | {r.base_v4} -> {r.verified_v4} | {regs_s} | "
            f"{t_off} | {t_ver} | {sp_s} | {chk} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
