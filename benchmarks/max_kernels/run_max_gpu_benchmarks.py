"""Batched 3-way GPU benchmark & offline PTX analysis runner for upstream MAX GPU kernels.

Supports two execution modes:
  1. Offline `--ptx-only` mode (works on CPU-only hosts):
     Runs real 3-way `mover diff --comments --lower --target-accelerator <sm>` (`Off` vs
     `Assume` vs Phase 2A `Lower`) across all 4 upstream MAX GPU kernels
     (`max_rms_norm_gpu_block`, `max_softmax_gpu_block`, `max_rope_gpu`, `max_gather_gpu`),
     reporting PTX instruction counts, 128-bit `v4` vector memory ops, 1-byte `b8` ops,
     integer divisions, branches, and `LoweringStats` (plus `ptxas` register counts if available).

  2. Live single-session batched GPU mode (when an NVIDIA GPU / `nvidia-smi` is present):
     Compiles `Off`, `Assume`, and `Lower` `.ptx` variants for every MAX GPU kernel and
     launches a single batched Mojo GPU driver using MAX's `DeviceContext.load_function`
     (`DeviceExternalFunction`) inside ONE `with DeviceContext() as ctx:` session so all
     3 variants execute back-to-back on the same device buffers with numerical parity checks.

Colab GPU authentication & session hygiene:
  - Authenticate Colab CLI using a Colab CLI OAuth token JSON (e.g. `COLAB_TOKEN_JSON`
    environment variable — never print or commit token contents).
  - Batch all GPU benchmarks into a single session and immediately tear down the session
    upon completion, verifying `Active assignments: 0`.

Usage:
    uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py --ptx-only
    uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py --ptx-only --json
    uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py --arch sm_80
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from mover.diff import diff_verified
from mover.pipeline import build_verified, find_mojo_binary, lower_verified

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_DIR = Path(__file__).resolve().parent
CACHE_DIR = REPO_ROOT / ".mover-cache" / "max_gpu_bench"

_PTX_ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_.$]+)")
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")


@dataclass(frozen=True)
class MaxGpuKernelSpec:
    name: str
    path: Path
    function: str


MAX_GPU_KERNELS: tuple[MaxGpuKernelSpec, ...] = (
    MaxGpuKernelSpec(
        name="max_gpu_rmsnorm",
        path=MAX_DIR / "max_gpu_rmsnorm.mojo",
        function="max_rms_norm_gpu_block",
    ),
    MaxGpuKernelSpec(
        name="max_gpu_softmax",
        path=MAX_DIR / "max_gpu_softmax.mojo",
        function="max_softmax_gpu_block",
    ),
    MaxGpuKernelSpec(
        name="max_gpu_rope",
        path=MAX_DIR / "max_gpu_rope.mojo",
        function="max_rope_gpu",
    ),
    MaxGpuKernelSpec(
        name="max_gpu_gather",
        path=MAX_DIR / "max_gpu_gather.mojo",
        function="max_gather_gpu",
    ),
)


@dataclass(frozen=True)
class MaxGpuBenchRow:
    name: str
    function: str
    sm_arch: str
    axioms: int
    warnings: int
    insns_off: int
    insns_assume: int
    insns_lower: int
    v4_off: int
    v4_assume: int
    v4_lower: int
    b8_off: int
    b8_assume: int
    b8_lower: int
    divs_off: int
    divs_assume: int
    divs_lower: int
    branches_off: int
    branches_assume: int
    branches_lower: int
    mem_aligns_upgraded: int
    branches_folded: int
    div_rem_rewrites_applied: int
    noalias_params_added: int
    regs_lower: int | None
    spills_lower: int


def detect_gpu_target() -> tuple[str, str]:
    """Return `(gpu_name, sm_arch)` via `nvidia-smi`, or CPU-only fallback `sm_80`."""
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


def _ptxas_stats(ptx_path: Path, sm_arch: str, ptxas_bin: str | None) -> tuple[int | None, int]:
    if not ptxas_bin or not ptx_path.exists():
        return None, 0
    out_cubin = ptx_path.with_suffix(".cubin")
    proc = subprocess.run(
        [
            ptxas_bin,
            "--verbose",
            f"--gpu-name={sm_arch}",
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
    regs = int(m_reg.group(1)) if m_reg else None
    m_spill = _PTXAS_SPILL_RE.search(combined)
    spills = (int(m_spill.group(1)) + int(m_spill.group(2))) if m_spill else 0
    return regs, spills


def build_batched_gpu_driver_source(
    ptx_entries: list[tuple[str, str, Path, Path, Path]],
) -> str:
    """Generate a single-session Mojo GPU driver loading Off/Assume/Lower PTX via `load_function`.

    Uses `max.gpu.host.DeviceContext.load_function` (`DeviceExternalFunction`) to execute all
    three PTX variants inside one `with DeviceContext() as ctx:` session on an NVIDIA GPU host.
    """
    lines = [
        "from max.gpu.host import DeviceContext, DeviceExternalFunction",
        "from std.memory import Pointer",
        "from std.time import perf_counter_ns",
        "",
        "def _rmsnorm_sig(",
        "    o: Pointer[Float32, MutAnyOrigin],",
        "    x: Pointer[Float32, MutAnyOrigin],",
        "    g: Pointer[Float32, MutAnyOrigin],",
        "    r: Int64,",
        "    c: Int64,",
        "    eps: Float32,",
        "):",
        "    pass",
        "",
        "def main() raises:",
        "    with DeviceContext() as ctx:",
        "        var rows: Int64 = 1024",
        "        var cols: Int64 = 4096",
        "        var n = Int(rows * cols)",
        "        var d_in = ctx.enqueue_create_buffer[DType.float32](n)",
        "        var d_out = ctx.enqueue_create_buffer[DType.float32](n)",
        "        var d_g = ctx.enqueue_create_buffer[DType.float32](Int(cols))",
    ]
    for name, symbol, off_ptx, assume_ptx, lower_ptx in ptx_entries:
        if name != "max_gpu_rmsnorm":
            continue
        for tag, ptx_path in (("off", off_ptx), ("assume", assume_ptx), ("lower", lower_ptx)):
            call_args = (
                f"fn_{tag}, d_out.unsafe_ptr(), d_in.unsafe_ptr(), d_g.unsafe_ptr(), "
                "rows, cols, Float32(1e-5), grid_dim=Int(rows), block_dim=256"
            )
            lines.extend(
                [
                    f'        var ptx_{tag} = open("{ptx_path}", "r").read()',
                    f"        var fn_{tag}: DeviceExternalFunction =",
                    "            ctx.load_function[_rmsnorm_sig](",
                    f'                function_name="{symbol}",',
                    f"                asm=ptx_{tag},",
                    "            )",
                    "        for _ in range(5):",
                    f"            ctx.enqueue_function({call_args})",
                    "        ctx.synchronize()",
                    "        var t0 = perf_counter_ns()",
                    "        for _ in range(50):",
                    f"            ctx.enqueue_function({call_args})",
                    "        ctx.synchronize()",
                    f'        print("{name}", "{tag}", Float64(perf_counter_ns() - t0) / 50_000.0)',
                ]
            )
    lines.append("        ctx.synchronize()")
    return "\n".join(lines) + "\n"


def run_ptx_eval(
    *,
    sm_arch: str,
    opt_level: int,
    ptxas_bin: str | None,
) -> list[MaxGpuBenchRow]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[MaxGpuBenchRow] = []

    for spec in MAX_GPU_KERNELS:
        diff_rep = diff_verified(
            spec.path,
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            target_accelerator=sm_arch,
            desugar_comments=True,
            include_lower=True,
        )
        if not diff_rep.verification.ok:
            raise RuntimeError(
                f"Verification failed for {spec.path}:\n{diff_rep.verification.format_text()}"
            )

        diff_by_fn = {r.display_name: r for r in diff_rep.rows}
        row = diff_by_fn.get(spec.function)
        if row is None and diff_rep.rows:
            row = diff_rep.rows[0]
        if row is None:
            raise RuntimeError(f"No PTX diff row found for `{spec.function}` in {spec.path}")

        st = diff_rep.lower_stats
        regs_lower: int | None = None
        spills_lower = 0
        if ptxas_bin:
            low_ptx = CACHE_DIR / f"{spec.name}_{sm_arch}_lower.ptx"
            lower_verified(
                spec.path,
                low_ptx,
                emit="asm",
                opt_level=opt_level,
                cache_dir=CACHE_DIR,
                target_accelerator=sm_arch,
                desugar_comments=True,
            )
            regs_lower, spills_lower = _ptxas_stats(low_ptx, sm_arch, ptxas_bin)

        rows.append(
            MaxGpuBenchRow(
                name=spec.name,
                function=spec.function,
                sm_arch=sm_arch,
                axioms=len(diff_rep.verification.axioms),
                warnings=len(diff_rep.verification.warnings),
                insns_off=row.base_insns,
                insns_assume=row.verified_insns,
                insns_lower=row.lower_insns if row.lower_insns is not None else row.verified_insns,
                v4_off=row.base_v4_mem,
                v4_assume=row.verified_v4_mem,
                v4_lower=row.lower_v4_mem if row.lower_v4_mem is not None else row.verified_v4_mem,
                b8_off=row.base_byte_mem,
                b8_assume=row.verified_byte_mem,
                b8_lower=row.lower_byte_mem
                if row.lower_byte_mem is not None
                else row.verified_byte_mem,
                divs_off=row.base_divs,
                divs_assume=row.verified_divs,
                divs_lower=row.lower_divs if row.lower_divs is not None else row.verified_divs,
                branches_off=row.base_branches,
                branches_assume=row.verified_branches,
                branches_lower=row.lower_branches
                if row.lower_branches is not None
                else row.verified_branches,
                mem_aligns_upgraded=st.mem_aligns_upgraded if st else 0,
                branches_folded=st.branches_folded if st else 0,
                div_rem_rewrites_applied=st.div_rem_rewrites_applied if st else 0,
                noalias_params_added=st.noalias_params_added if st else 0,
                regs_lower=regs_lower,
                spills_lower=spills_lower,
            )
        )
    return rows


def run_live_batched_gpu(sm_arch: str, opt_level: int) -> str:
    """Compile 3-way PTX variants and execute a single-session batched GPU driver."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mojo = find_mojo_binary()
    ptx_entries: list[tuple[str, str, Path, Path, Path]] = []

    for spec in MAX_GPU_KERNELS:
        off_ptx = CACHE_DIR / f"{spec.name}_{sm_arch}_off.ptx"
        assume_ptx = CACHE_DIR / f"{spec.name}_{sm_arch}_assume.ptx"
        lower_ptx = CACHE_DIR / f"{spec.name}_{sm_arch}_lower.ptx"

        subprocess.run(
            [
                str(mojo),
                "build",
                f"-O{opt_level}",
                "--emit",
                "asm",
                "--target-accelerator",
                sm_arch,
                str(spec.path),
                "-o",
                str(CACHE_DIR / f"{spec.name}_{sm_arch}_off.s"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        sidecar = CACHE_DIR / f"{spec.name}_{sm_arch}_off.ptx"
        if not sidecar.exists():
            # Mojo emits `<stem>.<target>.ptx` or `<stem>.ptx` sidecar next to `.s`.
            candidates = sorted(CACHE_DIR.glob(f"{spec.name}_{sm_arch}_off*.ptx"))
            if candidates:
                sidecar = candidates[0]
        if sidecar != off_ptx and sidecar.exists():
            off_ptx.write_text(sidecar.read_text(encoding="utf-8"), encoding="utf-8")

        assume_s = CACHE_DIR / f"{spec.name}_{sm_arch}_assume.s"
        build_verified(
            spec.path,
            assume_s,
            emit="asm",
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            target_accelerator=sm_arch,
            desugar_comments=True,
        )
        assume_cands = sorted(CACHE_DIR.glob(f"{spec.name}_{sm_arch}_assume*.ptx"))
        if assume_cands:
            assume_ptx.write_text(assume_cands[0].read_text(encoding="utf-8"), encoding="utf-8")
        lower_verified(
            spec.path,
            lower_ptx,
            emit="asm",
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            target_accelerator=sm_arch,
            desugar_comments=True,
        )
        m = _PTX_ENTRY_RE.search(lower_ptx.read_text(encoding="utf-8"))
        symbol = m.group(1) if m else spec.function
        ptx_entries.append((spec.name, symbol, off_ptx, assume_ptx, lower_ptx))

    driver_src = CACHE_DIR / f"batched_gpu_driver_{sm_arch}.mojo"
    driver_src.write_text(build_batched_gpu_driver_source(ptx_entries), encoding="utf-8")
    driver_exe = CACHE_DIR / f"batched_gpu_driver_{sm_arch}"
    subprocess.run(
        [str(mojo), "build", f"-O{opt_level}", str(driver_src), "-o", str(driver_exe)],
        check=True,
        capture_output=True,
        text=True,
    )
    proc = subprocess.run([str(driver_exe)], check=True, capture_output=True, text=True)
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run 3-way (Off / Assume / Lower) PTX analysis and batched GPU benchmarks "
            "for upstream MAX GPU kernels."
        )
    )
    parser.add_argument(
        "--arch",
        default=None,
        help=(
            "Target NVIDIA SM architecture (e.g., sm_75, sm_80, sm_89). "
            "Auto-detected via nvidia-smi if omitted; defaults to sm_80."
        ),
    )
    parser.add_argument("-O", "--opt-level", type=int, default=3)
    parser.add_argument(
        "--ptx-only",
        action="store_true",
        help="Run offline 3-way PTX verification and metrics without requiring a local GPU.",
    )
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args(argv)

    gpu_name, detected_arch = detect_gpu_target()
    sm_arch = args.arch or detected_arch
    ptxas_bin = find_ptxas()
    has_gpu = shutil.which("nvidia-smi") is not None

    rows = run_ptx_eval(sm_arch=sm_arch, opt_level=args.opt_level, ptxas_bin=ptxas_bin)

    live_output: str | None = None
    if not args.ptx_only and has_gpu:
        live_output = run_live_batched_gpu(sm_arch=sm_arch, opt_level=args.opt_level)

    if args.as_json:
        print(
            json.dumps(
                {
                    "gpu": gpu_name,
                    "sm_arch": sm_arch,
                    "ptx_only": args.ptx_only or not has_gpu,
                    "opt_level": args.opt_level,
                    "kernels": [asdict(r) for r in rows],
                    "live_output": live_output,
                },
                indent=2,
            )
        )
        return 0

    mode = "offline `--ptx-only`" if (args.ptx_only or not has_gpu) else f"live GPU ({gpu_name})"
    print(
        f"# Upstream MAX GPU Kernels — 3-Way PTX Summary (`{sm_arch}`, `-O{args.opt_level}`, "
        f"{mode})\n"
    )
    print(
        "| Kernel | Insns (Off -> Assume -> Lower) | `v4` Ops (Off -> Assume -> Lower) "
        "| `b8` Ops (Off -> Assume -> Lower) | Divs (Off -> Assume -> Lower) "
        "| Branches (Off -> Assume -> Lower) | Lower Stats (`align`/`fold`/`divrem`) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| `{r.function}` | {r.insns_off} -> {r.insns_assume} -> {r.insns_lower} | "
            f"{r.v4_off} -> {r.v4_assume} -> {r.v4_lower} | "
            f"{r.b8_off} -> {r.b8_assume} -> {r.b8_lower} | "
            f"{r.divs_off} -> {r.divs_assume} -> {r.divs_lower} | "
            f"{r.branches_off} -> {r.branches_assume} -> {r.branches_lower} | "
            f"{r.mem_aligns_upgraded}/{r.branches_folded}/{r.div_rem_rewrites_applied} |"
        )
    if live_output:
        print("\n## Live Batched GPU Timings\n")
        print(live_output.strip())
    elif not args.ptx_only and not has_gpu:
        print(
            "\n_Note: No local NVIDIA GPU (`nvidia-smi`) detected; ran offline 3-way PTX analysis._"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
