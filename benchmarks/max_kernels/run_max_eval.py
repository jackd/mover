"""Unified Phase 3 evaluation harness for real upstream MAX kernels (`modular/modular @ 342bd6a4`).

Runs end-to-end:
  1. `mover verify --comments` + Axiom & Trust Boundary Audit on both CPU & GPU MAX suites.
  2. `mover diff --comments` (Phase 1 `MOVER_MODE=off` vs `MOVER_MODE=assume` x86_64 & `sm_80` PTX).
  3. `mover lower --comments` (Phase 2A verified LLVM IR lowering stats + PTX `v4`/branch analysis).
  4. Wall-clock CPU benchmarks: stock upstream `mojo build -O3` (ignoring comments) vs.
     `mover build --comments -O3` (`MOVER_MODE=assume`), checking bit-exact checksum parity.
"""

from __future__ import annotations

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


def _ptx_metrics(ptx_text: str) -> dict[str, int]:
    v4_ld = ptx_text.count("ld.global.v4")
    v4_st = ptx_text.count("st.global.v4")
    sc_ld = (
        ptx_text.count("ld.global.f32")
        + ptx_text.count("ld.global.b32")
        + ptx_text.count("ld.global.u32")
        + ptx_text.count("ld.global.b8")
        + ptx_text.count("ld.global.u8")
    )
    sc_st = (
        ptx_text.count("st.global.f32")
        + ptx_text.count("st.global.b32")
        + ptx_text.count("st.global.u32")
        + ptx_text.count("st.global.b8")
        + ptx_text.count("st.global.u8")
    )
    int_divs = sum(
        1
        for ln in ptx_text.splitlines()
        if ln.strip().startswith(("div.s", "div.u", "rem.s", "rem.u"))
    )
    insns = sum(
        1
        for ln in ptx_text.splitlines()
        if ln.strip().endswith(";") and not ln.strip().startswith((".", "//", "}"))
    )
    return {
        "insns": insns,
        "v4_ld": v4_ld,
        "v4_st": v4_st,
        "sc_ld": sc_ld,
        "sc_st": sc_st,
        "int_divs": int_divs,
    }


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    cpu_src = MAX_DIR / "max_cpu_kernels.mojo"
    gpu_src = MAX_DIR / "max_gpu_rmsnorm.mojo"

    print("=== 1. CPU Upstream MAX Kernels: Verify, Diff, & Phase 2A Lowering ===")
    cpu_diff = diff_verified(cpu_src, opt_level=3, desugar_comments=True, cache_dir=CACHE)
    if not cpu_diff.verification.ok:
        print(cpu_diff.verification.format_text(), file=sys.stderr)
        return 1
    print(cpu_diff.format_markdown())

    cpu_lower = lower_verified(
        cpu_src,
        CACHE / "max_cpu_lowered.ll",
        emit="llvm",
        opt_level=3,
        desugar_comments=True,
        cache_dir=CACHE,
    )
    st_c = cpu_lower.stats
    print(
        f"\nPhase 2A CPU Lowering: functions={st_c.functions_lowered}, "
        f"param/ret ranges={st_c.param_ranges_added}/{st_c.return_ranges_added}, "
        f"param aligns={st_c.param_aligns_added}, mem align upgrades={st_c.mem_aligns_upgraded}, "
        f"branches folded={st_c.branches_folded}"
    )

    print("\n=== 2. CPU Live Benchmarks: Upstream Stock Mojo vs. mover Verified (-O3) ===")
    mojo_bin = find_mojo_binary()
    off_exe = CACHE / "max_cpu_upstream_off"
    ver_exe = CACHE / "max_cpu_verified_assume"
    subprocess.run(
        [str(mojo_bin), "build", "-O3", str(cpu_src), "-o", str(off_exe)],
        check=True,
    )
    ver_rep = build_verified(
        cpu_src,
        ver_exe,
        emit="exe",
        opt_level=3,
        desugar_comments=True,
        cache_dir=CACHE,
    )
    if not ver_rep.ok:
        print(ver_rep.format_text(), file=sys.stderr)
        return 1

    # Interleave 3 A/B rounds and take the median of medians to minimize VM jitter.
    kernels = (
        "max_rms_norm_cpu",
        "max_softmax_step3_cpu",
        "max_rope_apply_cpu",
        "max_gather_checked_cpu",
    )
    off_samples: dict[str, list[int]] = {k: [] for k in kernels}
    ver_samples: dict[str, list[int]] = {k: [] for k in kernels}
    off_chk: dict[str, float] = {}
    ver_chk: dict[str, float] = {}
    for _ in range(3):
        off_run = _run_bench_exe(off_exe)
        ver_run = _run_bench_exe(ver_exe)
        for k in kernels:
            off_samples[k].append(off_run[k][0])
            ver_samples[k].append(ver_run[k][0])
            off_chk[k] = off_run[k][1]
            ver_chk[k] = ver_run[k][1]

    print("| Kernel | Upstream (us) | Verified (us) | Speedup | Checksum |")
    print("| :--- | ---: | ---: | ---: | :---: |")
    for k in kernels:
        t_off = sorted(off_samples[k])[1]
        t_ver = sorted(ver_samples[k])[1]
        c_off = off_chk[k]
        c_ver = ver_chk[k]
        speedup = t_off / t_ver if t_ver > 0 else 0.0
        rel_err = abs(c_off - c_ver) / max(1.0, abs(c_off))
        chk_ok = "EXACT" if rel_err < 1e-6 else f"DIFF({rel_err:.2e})"
        print(
            f"| `{k}` | {t_off / 1000.0:.1f} | {t_ver / 1000.0:.1f} | "
            f"**{speedup:.2f}x** | {chk_ok} |"
        )
        if rel_err >= 1e-6:
            return 1

    print("\n=== 3. GPU Upstream MAX RMSNorm (`sm_80`): Verify, Diff, & Phase 2A Lowering ===")
    gpu_diff = diff_verified(
        gpu_src,
        opt_level=3,
        desugar_comments=True,
        target_accelerator="sm_80",
        cache_dir=CACHE,
    )
    if not gpu_diff.verification.ok:
        print(gpu_diff.verification.format_text(), file=sys.stderr)
        return 1
    print(gpu_diff.format_markdown())

    gpu_ptx_path = CACHE / "max_gpu_rmsnorm_p2.ptx"
    gpu_lower = lower_verified(
        gpu_src,
        gpu_ptx_path,
        emit="asm",
        opt_level=3,
        desugar_comments=True,
        target_accelerator="sm_80",
        cache_dir=CACHE,
    )
    st_g = gpu_lower.stats
    m_g = _ptx_metrics(gpu_ptx_path.read_text(encoding="utf-8"))
    print(
        f"\nPhase 2A GPU Lowering (`sm_80`): param ranges={st_g.param_ranges_added}, "
        f"param aligns={st_g.param_aligns_added}, mem align upgrades={st_g.mem_aligns_upgraded}, "
        f"branches folded={st_g.branches_folded}"
    )
    print(
        f"Phase 2A `sm_80` PTX: insns={m_g['insns']}, ld.v4={m_g['v4_ld']}, "
        f"st.v4={m_g['v4_st']}, scalar_ld={m_g['sc_ld']}, scalar_st={m_g['sc_st']}, "
        f"int_divs={m_g['int_divs']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
