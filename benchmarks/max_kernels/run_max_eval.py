"""Unified evaluation harness for real upstream MAX kernels (`modular/modular @ 342bd6a4`).

Runs end-to-end:
  1. `mover verify --comments` + 3-way `mover diff --comments --lower` on CPU MAX suites
     (`max_cpu_kernels.mojo` and zero-axiom `max_swiglu_fused.mojo`).
  2. Live 3-way CPU benchmarks: stock upstream `mojo build -O3` (`Off`) vs.
     `mover build --comments -O3` (`Assume`) vs. `mover lower --comments --emit exe -O3` (`Lower`),
     checking numerical parity across all 3 binaries.
  3. 3-way `sm_80` GPU PTX diff (`Off` vs `Assume` vs `Lower`) across all 4 upstream MAX GPU
     kernels (`max_gpu_rmsnorm`, `max_gpu_softmax`, `max_gpu_rope`, `max_gpu_gather`).
"""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
from pathlib import Path

from mover.diff import diff_verified
from mover.pipeline import build_verified, find_mojo_binary, lower_verified

ROOT = Path(__file__).resolve().parents[2]
MAX_DIR = Path(__file__).resolve().parent
CACHE = ROOT / ".mover-cache" / "max_eval"


def _run_bench_exe(exe: Path) -> dict[str, tuple[int, float]]:
    proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    out: dict[str, tuple[int, float]] = {}
    for line in proc.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) == 3:
            out[parts[0]] = (int(parts[1]), float(parts[2]))
    return out


def _eval_cpu_file(cpu_src: Path, kernels: tuple[str, ...]) -> int:
    print(f"\n=== CPU MAX Suite: `{cpu_src.name}` (3-Way Verify, Diff & Live Benchmark) ===")
    cpu_diff = diff_verified(
        cpu_src,
        opt_level=3,
        desugar_comments=True,
        cache_dir=CACHE,
        include_lower=True,
    )
    if not cpu_diff.verification.ok:
        print(cpu_diff.verification.format_text(), file=sys.stderr)
        return 1
    print(cpu_diff.format_markdown())

    mojo_bin = find_mojo_binary()
    stem = cpu_src.stem
    off_exe = CACHE / f"{stem}_off"
    assume_exe = CACHE / f"{stem}_assume"
    lower_exe = CACHE / f"{stem}_lower"

    subprocess.run(
        [str(mojo_bin), "build", "-O3", str(cpu_src), "-o", str(off_exe)],
        check=True,
    )
    ver_rep = build_verified(
        cpu_src,
        assume_exe,
        emit="exe",
        opt_level=3,
        desugar_comments=True,
        cache_dir=CACHE,
    )
    if not ver_rep.ok:
        print(ver_rep.format_text(), file=sys.stderr)
        return 1

    low_rep = lower_verified(
        cpu_src,
        lower_exe,
        emit="exe",
        opt_level=3,
        desugar_comments=True,
        cache_dir=CACHE,
    )
    if not low_rep.verification.ok:
        print(low_rep.verification.format_text(), file=sys.stderr)
        return 1

    st = low_rep.stats
    print(
        f"\nPhase 2A CPU Lowering: functions={st.functions_lowered}, "
        f"param/ret ranges={st.param_ranges_added}/{st.return_ranges_added}, "
        f"param aligns={st.param_aligns_added}, mem align upgrades={st.mem_aligns_upgraded}, "
        f"branches folded={st.branches_folded}, div/rem rewrites={st.div_rem_rewrites_applied}, "
        f"noalias={st.noalias_params_added}, alias scopes={st.alias_scopes_added}"
    )

    off_samples: dict[str, list[int]] = {k: [] for k in kernels}
    assume_samples: dict[str, list[int]] = {k: [] for k in kernels}
    lower_samples: dict[str, list[int]] = {k: [] for k in kernels}
    off_chk: dict[str, float] = {}
    assume_chk: dict[str, float] = {}
    lower_chk: dict[str, float] = {}

    for _ in range(3):
        off_run = _run_bench_exe(off_exe)
        assume_run = _run_bench_exe(assume_exe)
        lower_run = _run_bench_exe(lower_exe)
        for k in kernels:
            off_samples[k].append(off_run[k][0])
            assume_samples[k].append(assume_run[k][0])
            lower_samples[k].append(lower_run[k][0])
            off_chk[k] = off_run[k][1]
            assume_chk[k] = assume_run[k][1]
            lower_chk[k] = lower_run[k][1]

    print(
        "\n| Kernel | Off (us) | Assume (us) | Lower (us) | Speedup (Assume / Lower) | Checksum |"
    )
    print("| :--- | ---: | ---: | ---: | :---: | :---: |")
    for k in kernels:
        t_off = statistics.median(off_samples[k])
        t_assume = statistics.median(assume_samples[k])
        t_lower = statistics.median(lower_samples[k])
        sp_a = t_off / t_assume if t_assume > 0 else 0.0
        sp_l = t_off / t_lower if t_lower > 0 else 0.0
        ok = math.isclose(off_chk[k], assume_chk[k], rel_tol=1e-5, abs_tol=1e-5) and math.isclose(
            off_chk[k], lower_chk[k], rel_tol=1e-5, abs_tol=1e-5
        )
        print(
            f"| `{k}` | {t_off / 1000.0:.1f} | {t_assume / 1000.0:.1f} | {t_lower / 1000.0:.1f} | "
            f"{sp_a:.2f}x / **{sp_l:.2f}x** | {'EXACT' if ok else 'DIFF'} |"
        )
        if not ok:
            return 1
    return 0


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    rc = _eval_cpu_file(
        MAX_DIR / "max_cpu_kernels.mojo",
        (
            "max_rms_norm_cpu",
            "max_softmax_step3_cpu",
            "max_rope_apply_cpu",
            "max_gather_checked_cpu",
        ),
    )
    if rc != 0:
        return rc

    rc = _eval_cpu_file(
        MAX_DIR / "max_swiglu_fused.mojo",
        ("max_swiglu_fused",),
    )
    if rc != 0:
        return rc

    print("\n=== GPU Upstream MAX Kernels (`sm_80`, 3-Way PTX Diff) ===")
    for gpu_name in (
        "max_gpu_rmsnorm.mojo",
        "max_gpu_softmax.mojo",
        "max_gpu_rope.mojo",
        "max_gpu_gather.mojo",
    ):
        gpu_src = MAX_DIR / gpu_name
        gpu_diff = diff_verified(
            gpu_src,
            opt_level=3,
            desugar_comments=True,
            target_accelerator="sm_80",
            cache_dir=CACHE,
            include_lower=True,
        )
        if not gpu_diff.verification.ok:
            print(gpu_diff.verification.format_text(), file=sys.stderr)
            return 1
        print(f"\n#### `{gpu_name}`")
        print(gpu_diff.format_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
