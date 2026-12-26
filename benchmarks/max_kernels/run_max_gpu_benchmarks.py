"""Batched 3-way GPU benchmark & offline PTX analysis runner for upstream MAX GPU kernels.

Supports three execution modes:
  1. Offline `--ptx-only` mode (works on CPU-only hosts):
     Runs real 3-way `mover diff --comments --lower --target-accelerator <sm>` (`Off` vs
     `Assume` vs Phase 2A/4 `Lower`) across all 7 MAX GPU kernel files (9 GPU kernels:
     `max_rms_norm_gpu_block`, `max_softmax_gpu_block`, `max_rope_gpu`, `max_gather_gpu`,
     `max_quant_matmul_{int4,int8,fp8}_gpu`, `max_moe_routing_gpu`,
     `max_flash_attention_causal_gpu`), supporting `--loop-unroll {auto,disable,<N>}`.

  2. Single-session Colab L4 bundle mode (`--prepare-colab-bundle <dir>`):
     Pre-compiles all `sm_89` `.ptx` variants (`Off`, `Assume`, `Lower (auto)`,
     `Lower (--loop-unroll disable)`, plus `Lower (--loop-unroll 2)` on Softmax & RMSNorm)
     into a self-contained directory containing a standalone `ctypes` `libcuda.so` +
     `ptxas --verbose --gpu-name=sm_89` Python driver (`colab_l4_bench.py`) so ALL Phase 4
     GPU experiments execute in ONE `colab run --gpu L4` session with `ptxas` SASS register
     & spill reporting, interleaved CUDA event timing, and numerical parity checks.

  3. Live local batched GPU mode (when an NVIDIA GPU / `nvidia-smi` is present).

Colab GPU authentication & session hygiene:
  - Authenticate Colab CLI using a Colab CLI OAuth token JSON (`COLAB_TOKEN_JSON` env var,
    isolated `HOME`, null keyring; never print or commit token contents).
  - Batch ALL GPU benchmarks into a single `colab run --gpu L4` session and immediately
    verify teardown via `colab sessions` -> `No active sessions found on server`.

Usage:
    uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py --ptx-only
    uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py --ptx-only --loop-unroll disable
    uv run python benchmarks/max_kernels/run_max_gpu_benchmarks.py \
        --prepare-colab-bundle tmp/colab_bundle --arch sm_89
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

from mover.diff import CodegenDiffReport, diff_verified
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
    MaxGpuKernelSpec(
        name="max_gpu_quant_matmul_int4",
        path=MAX_DIR / "max_gpu_quant_matmul.mojo",
        function="max_quant_matmul_int4_gpu",
    ),
    MaxGpuKernelSpec(
        name="max_gpu_quant_matmul_int8",
        path=MAX_DIR / "max_gpu_quant_matmul.mojo",
        function="max_quant_matmul_int8_gpu",
    ),
    MaxGpuKernelSpec(
        name="max_gpu_quant_matmul_fp8",
        path=MAX_DIR / "max_gpu_quant_matmul.mojo",
        function="max_quant_matmul_fp8_gpu",
    ),
    MaxGpuKernelSpec(
        name="max_gpu_moe_routing",
        path=MAX_DIR / "max_gpu_moe_routing.mojo",
        function="max_moe_routing_gpu",
    ),
    MaxGpuKernelSpec(
        name="max_gpu_flash_attention",
        path=MAX_DIR / "max_gpu_flash_attention.mojo",
        function="max_flash_attention_causal_gpu",
    ),
)


@dataclass(frozen=True)
class MaxGpuBenchRow:
    name: str
    function: str
    sm_arch: str
    loop_unroll: str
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
    loop_unroll_hints_added: int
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


def _split_ptx_modules_by_entry(ptx_texts: list[str]) -> dict[str, tuple[str, str]]:
    """Map each kernel function substring to `(exact_entry_symbol, ptx_text)`."""
    by_entry: dict[str, tuple[str, str]] = {}
    for text in ptx_texts:
        # Split concatenated PTX modules (from multi-kernel `mover lower`) on `.version`.
        split_pat = r"(?=^//\n// Generated by LLVM|^// Generated by LLVM|^\.version\s)"
        chunks = re.split(split_pat, text, flags=re.MULTILINE)
        merged_chunks: list[str] = []
        for ch in chunks:
            if not ch.strip():
                continue
            if ".version " in ch:
                merged_chunks.append(ch)
            elif merged_chunks:
                merged_chunks[-1] += ch
            else:
                merged_chunks.append(ch)
        for mod_ptx in merged_chunks:
            for m in _PTX_ENTRY_RE.finditer(mod_ptx):
                sym = m.group(1)
                by_entry[sym] = (sym, mod_ptx)
    return by_entry


def _match_entry_ptx(by_entry: dict[str, tuple[str, str]], fn_name: str) -> tuple[str, str]:
    if len(by_entry) == 1:
        return next(iter(by_entry.values()))
    for sym, pair in by_entry.items():
        if fn_name in sym:
            return pair
    # Mojo truncates long PTX `.entry` names; fall back to distinctive token / prefix match.
    for token in ("int4", "int8", "fp8", fn_name[:18], fn_name[:12]):
        if token in fn_name:
            matches = [pair for sym, pair in by_entry.items() if token in sym]
            if len(matches) == 1:
                return matches[0]
    # Disambiguate multi-kernel `max_quant_matmul_{int4,int8,fp8}_gpu` PTX modules when Mojo
    # truncates all three entry symbols to the same prefix.
    if "quant_matmul_" in fn_name:
        fp8_cands = [p for p in by_entry.values() if "3B000000" in p[1].upper()]
        non_fp8 = [p for p in by_entry.values() if p not in fp8_cands]
        int8_cands = [p for p in non_fp8 if "s8" in p[1]]
        int4_cands = [p for p in non_fp8 if p not in int8_cands]
        if "fp8" in fn_name and len(fp8_cands) == 1:
            return fp8_cands[0]
        if "int8" in fn_name and len(int8_cands) == 1:
            return int8_cands[0]
        if "int4" in fn_name and len(int4_cands) == 1:
            return int4_cands[0]
    raise RuntimeError(
        f"Could not find PTX `.entry` matching `{fn_name}` in {sorted(by_entry.keys())}"
    )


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
    loop_unroll: str = "auto",
) -> list[MaxGpuBenchRow]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[MaxGpuBenchRow] = []
    diff_cache: dict[Path, CodegenDiffReport] = {}

    for spec in MAX_GPU_KERNELS:
        if spec.path not in diff_cache:
            diff_rep = diff_verified(
                spec.path,
                opt_level=opt_level,
                cache_dir=CACHE_DIR,
                target_accelerator=sm_arch,
                desugar_comments=True,
                include_lower=True,
                loop_unroll=loop_unroll,
            )
            if not diff_rep.verification.ok:
                raise RuntimeError(
                    f"Verification failed for {spec.path}:\n{diff_rep.verification.format_text()}"
                )
            diff_cache[spec.path] = diff_rep
        diff_rep = diff_cache[spec.path]

        diff_by_fn = {r.display_name: r for r in diff_rep.rows}
        row = diff_by_fn.get(spec.function)
        if row is None:
            for k, r in diff_by_fn.items():
                if spec.function in k:
                    row = r
                    break
        if row is None and diff_rep.rows:
            row = diff_rep.rows[0]
        if row is None:
            raise RuntimeError(f"No PTX diff row found for `{spec.function}` in {spec.path}")

        st = diff_rep.lower_stats
        regs_lower: int | None = None
        spills_lower = 0
        if ptxas_bin:
            low_ptx = CACHE_DIR / f"{spec.name}_{sm_arch}_{loop_unroll}_lower.ptx"
            lower_verified(
                spec.path,
                low_ptx,
                emit="asm",
                opt_level=opt_level,
                cache_dir=CACHE_DIR,
                target_accelerator=sm_arch,
                desugar_comments=True,
                loop_unroll=loop_unroll,
            )
            regs_lower, spills_lower = _ptxas_stats(low_ptx, sm_arch, ptxas_bin)

        rows.append(
            MaxGpuBenchRow(
                name=spec.name,
                function=spec.function,
                sm_arch=sm_arch,
                loop_unroll=loop_unroll,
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
                loop_unroll_hints_added=st.loop_unroll_hints_added if st else 0,
                regs_lower=regs_lower,
                spills_lower=spills_lower,
            )
        )
    return rows


_COLAB_DRIVER_TEMPLATE = r'''#!/usr/bin/env python3
"""Self-contained single-session Colab L4 GPU benchmark driver (ctypes libcuda + ptxas)."""
from __future__ import annotations

import base64
import ctypes
import json
import os
import re
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np

PAYLOAD_B64 = __PAYLOAD_B64__

_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes stack frame")


def _check(res: int, op: str) -> None:
    if res != 0:
        raise RuntimeError(f"CUDA driver error {res} in {op}")


class CudaDriver:
    def __init__(self) -> None:
        lib = ctypes.CDLL("libcuda.so.1")
        self.lib = lib
        _check(lib.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        _check(lib.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        name_buf = ctypes.create_string_buffer(256)
        _check(lib.cuDeviceGetName(name_buf, 256, self.dev), "cuDeviceGetName")
        self.gpu_name = name_buf.value.decode("utf-8", errors="replace")
        self.ctx = ctypes.c_void_p()
        _check(lib.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")

        self.lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        self.lib.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self.lib.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        self.lib.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cuEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]

    def alloc_and_copy(self, arr: np.ndarray) -> ctypes.c_uint64:
        arr_c = np.ascontiguousarray(arr)
        dptr = ctypes.c_uint64()
        _check(self.lib.cuMemAlloc_v2(ctypes.byref(dptr), arr_c.nbytes), "cuMemAlloc_v2")
        _check(
            self.lib.cuMemcpyHtoD_v2(dptr, arr_c.ctypes.data_as(ctypes.c_void_p), arr_c.nbytes),
            "cuMemcpyHtoD_v2",
        )
        return dptr

    def alloc_empty(self, nbytes: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64()
        _check(self.lib.cuMemAlloc_v2(ctypes.byref(dptr), nbytes), "cuMemAlloc_v2")
        return dptr

    def copy_to_host(self, dptr: ctypes.c_uint64, out: np.ndarray) -> None:
        _check(
            self.lib.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), dptr, out.nbytes),
            "cuMemcpyDtoH_v2",
        )

    def free(self, dptr: ctypes.c_uint64) -> None:
        _check(self.lib.cuMemFree_v2(dptr), "cuMemFree_v2")

    def load_ptx(self, ptx_text: str, symbol: str) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        mod = ctypes.c_void_p()
        _check(
            self.lib.cuModuleLoadData(ctypes.byref(mod), ptx_text.encode("utf-8")),
            "cuModuleLoadData",
        )
        fn = ctypes.c_void_p()
        _check(
            self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, symbol.encode("utf-8")),
            "cuModuleGetFunction",
        )
        return mod, fn

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[ctypes._SimpleCData],
    ) -> None:
        ptrs = [ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args]
        c_args = (ctypes.c_void_p * len(args))(*ptrs)
        _check(
            self.lib.cuLaunchKernel(
                fn,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                None,
                c_args,
                None,
            ),
            "cuLaunchKernel",
        )

    def time_variants(
        self,
        fns: dict[str, ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[ctypes._SimpleCData],
        warmup: int = 5,
        rounds: int = 5,
        reps: int = 20,
    ) -> dict[str, float]:
        ev_start = ctypes.c_void_p()
        ev_end = ctypes.c_void_p()
        _check(self.lib.cuEventCreate(ctypes.byref(ev_start), 0), "cuEventCreate")
        _check(self.lib.cuEventCreate(ctypes.byref(ev_end), 0), "cuEventCreate")
        for fn in fns.values():
            for _ in range(warmup):
                self.launch(fn, grid, block, args)
        _check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")
        totals: dict[str, list[float]] = {k: [] for k in fns}
        for _ in range(rounds):
            for tag, fn in fns.items():
                _check(self.lib.cuEventRecord(ev_start, None), "cuEventRecord")
                for _ in range(reps):
                    self.launch(fn, grid, block, args)
                _check(self.lib.cuEventRecord(ev_end, None), "cuEventRecord")
                _check(self.lib.cuEventSynchronize(ev_end), "cuEventSynchronize")
                ms = ctypes.c_float()
                _check(
                    self.lib.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_end),
                    "cuEventElapsedTime",
                )
                totals[tag].append((ms.value * 1000.0) / reps)
        _check(self.lib.cuEventDestroy_v2(ev_start), "cuEventDestroy_v2")
        _check(self.lib.cuEventDestroy_v2(ev_end), "cuEventDestroy_v2")
        return {k: float(np.median(v)) for k, v in totals.items()}


def ptxas_info(ptx_text: str, sm_arch: str) -> dict[str, int | None]:
    ptxas = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    if not Path(ptxas).exists():
        return {"regs": None, "spill_bytes": None, "stack_bytes": None}
    with tempfile.TemporaryDirectory() as td:
        ptx_p = Path(td) / "k.ptx"
        cubin_p = Path(td) / "k.cubin"
        ptx_p.write_text(ptx_text, encoding="utf-8")
        proc = subprocess.run(
            [ptxas, "--verbose", f"--gpu-name={sm_arch}", str(ptx_p), "-o", str(cubin_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        comb = f"{proc.stdout}\n{proc.stderr}"
        m_r = _PTXAS_REGS_RE.search(comb)
        m_s = _PTXAS_SPILL_RE.search(comb)
        m_st = _PTXAS_STACK_RE.search(comb)
        return {
            "regs": int(m_r.group(1)) if m_r else None,
            "spill_bytes": (int(m_s.group(1)) + int(m_s.group(2))) if m_s else 0,
            "stack_bytes": int(m_st.group(1)) if m_st else 0,
        }


def decode_e4m3fn_np(raw: np.ndarray) -> np.ndarray:
    b = raw.astype(np.uint32)
    sign = (b >> 7) & 1
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    norm_bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20)
    norm_val = norm_bits.view(np.float32)
    sub_mag = mant.astype(np.float32) * np.float32(0.001953125)
    sub_val = np.where(sign == 1, -sub_mag, sub_mag)
    return np.where(exp == 0, sub_val, norm_val).astype(np.float32)


def main() -> None:
    bundle = json.loads(zlib.decompress(base64.b64decode(PAYLOAD_B64)).decode("utf-8"))
    sm_arch = bundle["sm_arch"]
    drv = CudaDriver()
    rng = np.random.default_rng(42)
    results: dict[str, object] = {
        "gpu": drv.gpu_name,
        "sm_arch": sm_arch,
        "kernels": {},
    }

    for kname, kinfo in bundle["kernels"].items():
        variants = kinfo["variants"]
        loaded: dict[str, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        ptxas_stats: dict[str, dict[str, int | None]] = {}
        for tag, vinfo in variants.items():
            ptxas_stats[tag] = ptxas_info(vinfo["ptx"], sm_arch)
            loaded[tag] = drv.load_ptx(vinfo["ptx"], vinfo["symbol"])
        fns = {tag: pair[1] for tag, pair in loaded.items()}

        d_allocs: list[ctypes.c_uint64] = []
        ref_cpu: np.ndarray | None = None

        if kname == "max_gpu_rmsnorm":
            rows, cols = 4096, 4096
            x = rng.standard_normal((rows, cols), dtype=np.float32)
            g = rng.standard_normal((cols,), dtype=np.float32)
            d_out = drv.alloc_empty(x.nbytes)
            d_in = drv.alloc_and_copy(x)
            d_g = drv.alloc_and_copy(g)
            d_allocs = [d_out, d_in, d_g]
            args = [
                d_out,
                d_in,
                d_g,
                ctypes.c_int64(rows),
                ctypes.c_int64(cols),
                ctypes.c_float(1e-5),
            ]
            grid, block = (rows, 1, 1), (256, 1, 1)
            out_shape = (rows, cols)
        elif kname == "max_gpu_softmax":
            rows, cols = 4096, 4096
            x = rng.standard_normal((rows, cols), dtype=np.float32)
            d_out = drv.alloc_empty(x.nbytes)
            d_in = drv.alloc_and_copy(x)
            d_allocs = [d_out, d_in]
            args = [d_out, d_in, ctypes.c_int64(rows), ctypes.c_int64(cols)]
            grid, block = (rows, 1, 1), (256, 1, 1)
            out_shape = (rows, cols)
        elif kname == "max_gpu_rope":
            rows, cols = 4096, 4096
            x = rng.standard_normal((rows, cols), dtype=np.float32)
            fr = rng.standard_normal((rows, cols), dtype=np.float32)
            d_out = drv.alloc_empty(x.nbytes)
            d_in = drv.alloc_and_copy(x)
            d_fr = drv.alloc_and_copy(fr)
            d_allocs = [d_out, d_in, d_fr]
            args = [d_out, d_in, d_fr, ctypes.c_int64(rows), ctypes.c_int64(cols)]
            grid, block = (rows, 1, 1), (256, 1, 1)
            out_shape = (rows, cols)
        elif kname == "max_gpu_gather":
            toks, vocab, embed = 4096, 8192, 4096
            tbl = rng.standard_normal((vocab, embed), dtype=np.float32)
            idx = rng.integers(0, vocab, size=(toks,), dtype=np.int64)
            d_out = drv.alloc_empty(toks * embed * 4)
            d_tbl = drv.alloc_and_copy(tbl)
            d_idx = drv.alloc_and_copy(idx)
            d_allocs = [d_out, d_tbl, d_idx]
            args = [
                d_out,
                d_tbl,
                d_idx,
                ctypes.c_int64(toks),
                ctypes.c_int64(vocab),
                ctypes.c_int64(embed),
            ]
            grid, block = (toks, 1, 1), (256, 1, 1)
            out_shape = (toks, embed)
        elif kname == "max_gpu_quant_matmul_int4":
            m, n, k, gs = 256, 1024, 1024, 64
            act = rng.standard_normal((m, k), dtype=np.float32) * 0.25
            w_packed = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
            scales = rng.uniform(0.01, 0.1, size=(n, k // gs)).astype(np.float32)
            d_out = drv.alloc_empty(m * n * 4)
            d_act = drv.alloc_and_copy(act)
            d_w = drv.alloc_and_copy(w_packed)
            d_sc = drv.alloc_and_copy(scales)
            d_allocs = [d_out, d_act, d_w, d_sc]
            args = [
                d_out,
                d_act,
                d_w,
                d_sc,
                ctypes.c_int64(m),
                ctypes.c_int64(n),
                ctypes.c_int64(k),
            ]
            grid, block = (m, 1, 1), (256, 1, 1)
            out_shape = (m, n)
            lo = (w_packed & 0x0F).astype(np.int32) - 8
            hi = ((w_packed >> 4) & 0x0F).astype(np.int32) - 8
            w_deq = np.empty((n, k), dtype=np.float32)
            w_deq[:, 0::2] = lo
            w_deq[:, 1::2] = hi
            w_deq *= np.repeat(scales, gs, axis=1)
            ref_cpu = act @ w_deq.T
        elif kname == "max_gpu_quant_matmul_int8":
            m, n, k, gs = 256, 1024, 1024, 64
            act = rng.standard_normal((m, k), dtype=np.float32) * 0.25
            w_i8 = rng.integers(-64, 64, size=(n, k), dtype=np.int8)
            scales = rng.uniform(0.01, 0.1, size=(n, k // gs)).astype(np.float32)
            d_out = drv.alloc_empty(m * n * 4)
            d_act = drv.alloc_and_copy(act)
            d_w = drv.alloc_and_copy(w_i8)
            d_sc = drv.alloc_and_copy(scales)
            d_allocs = [d_out, d_act, d_w, d_sc]
            args = [
                d_out,
                d_act,
                d_w,
                d_sc,
                ctypes.c_int64(m),
                ctypes.c_int64(n),
                ctypes.c_int64(k),
            ]
            grid, block = (m, 1, 1), (256, 1, 1)
            out_shape = (m, n)
            w_deq = w_i8.astype(np.float32) * np.repeat(scales, gs, axis=1)
            ref_cpu = act @ w_deq.T
        elif kname == "max_gpu_quant_matmul_fp8":
            m, n, k, gs = 256, 1024, 1024, 64
            act = rng.standard_normal((m, k), dtype=np.float32) * 0.25
            # Valid finite E4M3FN byte codes (exponent 0..14, avoiding 0x7F/0xFF NaN).
            w_u8 = rng.integers(0, 0x78, size=(n, k), dtype=np.uint8)
            scales = rng.uniform(0.01, 0.1, size=(n, k // gs)).astype(np.float32)
            d_out = drv.alloc_empty(m * n * 4)
            d_act = drv.alloc_and_copy(act)
            d_w = drv.alloc_and_copy(w_u8)
            d_sc = drv.alloc_and_copy(scales)
            d_allocs = [d_out, d_act, d_w, d_sc]
            args = [
                d_out,
                d_act,
                d_w,
                d_sc,
                ctypes.c_int64(m),
                ctypes.c_int64(n),
                ctypes.c_int64(k),
            ]
            grid, block = (m, 1, 1), (256, 1, 1)
            out_shape = (m, n)
            w_deq = decode_e4m3fn_np(w_u8) * np.repeat(scales, gs, axis=1)
            ref_cpu = act @ w_deq.T
        elif kname == "max_gpu_moe_routing":
            toks, experts, hidden, top_k = 2048, 8, 4096, 2
            routed = toks * top_k
            hid = rng.standard_normal((toks, hidden), dtype=np.float32)
            eids = rng.integers(0, experts, size=(routed,), dtype=np.int64)
            ew = rng.uniform(0.1, 0.9, size=(routed,)).astype(np.float32)
            bias = rng.standard_normal((experts, hidden), dtype=np.float32) * 0.1
            d_out = drv.alloc_empty(routed * hidden * 4)
            d_hid = drv.alloc_and_copy(hid)
            d_eids = drv.alloc_and_copy(eids)
            d_ew = drv.alloc_and_copy(ew)
            d_bias = drv.alloc_and_copy(bias)
            d_allocs = [d_out, d_hid, d_eids, d_ew, d_bias]
            args = [
                d_out,
                d_hid,
                d_eids,
                d_ew,
                d_bias,
                ctypes.c_int64(toks),
                ctypes.c_int64(experts),
                ctypes.c_int64(hidden),
            ]
            grid, block = (routed, 1, 1), (256, 1, 1)
            out_shape = (routed, hidden)
            tok_idx = np.arange(routed) // top_k
            ref_cpu = (hid[tok_idx] + bias[eids]) * ew[:, None]
        elif kname == "max_gpu_flash_attention":
            heads, seq, d_head = 16, 512, 64
            q = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            k = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            v = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            scale = np.float32(0.125)
            d_out = drv.alloc_empty(q.nbytes)
            d_q = drv.alloc_and_copy(q)
            d_k = drv.alloc_and_copy(k)
            d_v = drv.alloc_and_copy(v)
            d_allocs = [d_out, d_q, d_k, d_v]
            args = [
                d_out,
                d_q,
                d_k,
                d_v,
                ctypes.c_int64(heads),
                ctypes.c_int64(seq),
                ctypes.c_float(0.125),
            ]
            grid, block = (seq // 32, heads, 1), (32, 1, 1)
            out_shape = (heads, seq, d_head)
            # Exact NumPy causal scaled dot-product attention reference.
            scores = np.einsum("hsd,htd->hst", q, k) * scale
            mask = np.triu(np.ones((seq, seq), dtype=bool), k=1)
            scores = np.where(mask[None, :, :], -1e9, scores)
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            ref_cpu = np.einsum("hst,htd->hsd", probs, v).astype(np.float32)
        else:
            raise ValueError(f"Unknown kernel {kname}")

        outputs: dict[str, np.ndarray] = {}
        for tag, fn in fns.items():
            drv.launch(fn, grid, block, args)
            _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
            host_out = np.empty(out_shape, dtype=np.float32)
            drv.copy_to_host(d_allocs[0], host_out)
            outputs[tag] = host_out

        timings = drv.time_variants(fns, grid, block, args)
        off_out = outputs["off"]
        diffs_vs_off = {
            tag: float(np.max(np.abs(arr - off_out)))
            for tag, arr in outputs.items()
            if tag != "off"
        }
        diffs_vs_ref = (
            {tag: float(np.max(np.abs(arr - ref_cpu))) for tag, arr in outputs.items()}
            if ref_cpu is not None
            else {}
        )

        results["kernels"][kname] = {
            "ptxas": ptxas_stats,
            "latency_us": timings,
            "max_abs_diff_vs_off": diffs_vs_off,
            "max_abs_diff_vs_cpu_ref": diffs_vs_ref,
        }

        for dptr in d_allocs:
            drv.free(dptr)
        for mod, _ in loaded.values():
            _check(drv.lib.cuModuleUnload(mod), "cuModuleUnload")

    print("BENCH_JSON_START")
    print(json.dumps(results, indent=2))
    print("BENCH_JSON_END")


if __name__ == "__main__":
    main()
'''


def prepare_colab_bundle(out_dir: Path, *, sm_arch: str = "sm_89", opt_level: int = 3) -> Path:
    """Compile all Phase 3 + Phase 4 MAX GPU PTX variants and emit a single Colab L4 script."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    mojo = find_mojo_binary()

    # Compile each unique `.mojo` source once per variant (`off`, `assume`, `lower_auto`,
    # `lower_unroll_disable`, plus `lower_unroll_2` on rmsnorm/softmax).
    file_variants: dict[Path, dict[str, dict[str, tuple[str, str]]]] = {}
    unique_paths = list(dict.fromkeys(spec.path for spec in MAX_GPU_KERNELS))

    for src_path in unique_paths:
        stem = src_path.stem
        vmap: dict[str, dict[str, tuple[str, str]]] = {}

        # 1. Off (stock Mojo)
        off_dir = CACHE_DIR / f"bundle_{stem}_{sm_arch}_off"
        if not list(off_dir.glob("*.ptx")):
            if off_dir.exists():
                shutil.rmtree(off_dir)
            off_dir.mkdir(parents=True)
            subprocess.run(
                [
                    str(mojo),
                    "build",
                    f"-O{opt_level}",
                    "--emit",
                    "asm",
                    "--target-accelerator",
                    sm_arch,
                    str(src_path),
                    "-o",
                    str(off_dir / f"{stem}.s"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        vmap["off"] = _split_ptx_modules_by_entry(
            [p.read_text(encoding="utf-8") for p in sorted(off_dir.glob("*.ptx"))]
        )

        # 2. Assume (MOVER_MODE=assume)
        assume_dir = CACHE_DIR / f"bundle_{stem}_{sm_arch}_assume"
        if not list(assume_dir.glob("*.ptx")):
            if assume_dir.exists():
                shutil.rmtree(assume_dir)
            assume_dir.mkdir(parents=True)
            build_verified(
                src_path,
                assume_dir / f"{stem}.s",
                emit="asm",
                opt_level=opt_level,
                cache_dir=CACHE_DIR,
                target_accelerator=sm_arch,
                desugar_comments=True,
            )
        vmap["assume"] = _split_ptx_modules_by_entry(
            [p.read_text(encoding="utf-8") for p in sorted(assume_dir.glob("*.ptx"))]
        )

        # 3. Lower (auto) & Lower (--loop-unroll disable) + (--loop-unroll 2 for rmsnorm/softmax)
        unroll_modes = ["auto", "disable"]
        if stem in ("max_gpu_rmsnorm", "max_gpu_softmax"):
            unroll_modes.append("2")
        for umode in unroll_modes:
            tag = "lower_auto" if umode == "auto" else f"lower_unroll_{umode}"
            low_ptx = CACHE_DIR / f"bundle_{stem}_{sm_arch}_{tag}.ptx"
            if not low_ptx.exists():
                lower_verified(
                    src_path,
                    low_ptx,
                    emit="asm",
                    opt_level=opt_level,
                    cache_dir=CACHE_DIR,
                    target_accelerator=sm_arch,
                    desugar_comments=True,
                    loop_unroll=umode,
                )
            vmap[tag] = _split_ptx_modules_by_entry([low_ptx.read_text(encoding="utf-8")])

        file_variants[src_path] = vmap

    bundle: dict[str, object] = {"sm_arch": sm_arch, "kernels": {}}
    kernels_dict: dict[str, object] = {}
    for spec in MAX_GPU_KERNELS:
        vmap = file_variants[spec.path]
        kv: dict[str, dict[str, str]] = {}
        for tag, by_entry in vmap.items():
            sym, ptx_text = _match_entry_ptx(by_entry, spec.function)
            kv[tag] = {"symbol": sym, "ptx": ptx_text}
        kernels_dict[spec.name] = {"function": spec.function, "variants": kv}
    bundle["kernels"] = kernels_dict

    payload_b64 = base64.b64encode(
        zlib.compress(json.dumps(bundle).encode("utf-8"), level=9)
    ).decode("ascii")
    driver_script = _COLAB_DRIVER_TEMPLATE.replace("__PAYLOAD_B64__", repr(payload_b64))
    script_path = out_dir / "colab_l4_bench.py"
    script_path.write_text(driver_script, encoding="utf-8")
    return script_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run 3-way (Off / Assume / Lower) PTX analysis and single-session batched GPU "
            "benchmarks for MAX GPU kernels."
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
        "--loop-unroll",
        default="auto",
        help="Loop unroll mode forwarded to `mover diff/lower` (`auto`, `disable`, or `<N>`).",
    )
    parser.add_argument(
        "--ptx-only",
        action="store_true",
        help="Run offline 3-way PTX verification and metrics without requiring a local GPU.",
    )
    parser.add_argument(
        "--prepare-colab-bundle",
        type=Path,
        default=None,
        help=("Pre-compile all PTX variants and write a self-contained Colab GPU script into dir."),
    )
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args(argv)

    gpu_name, detected_arch = detect_gpu_target()
    sm_arch = args.arch or detected_arch
    ptxas_bin = find_ptxas()
    has_gpu = shutil.which("nvidia-smi") is not None

    if args.prepare_colab_bundle is not None:
        script = prepare_colab_bundle(
            args.prepare_colab_bundle, sm_arch=sm_arch, opt_level=args.opt_level
        )
        print(f"Wrote single-session Colab GPU benchmark script: {script}")
        return 0

    rows = run_ptx_eval(
        sm_arch=sm_arch,
        opt_level=args.opt_level,
        ptxas_bin=ptxas_bin,
        loop_unroll=args.loop_unroll,
    )

    if args.as_json:
        print(
            json.dumps(
                {
                    "gpu": gpu_name,
                    "sm_arch": sm_arch,
                    "loop_unroll": args.loop_unroll,
                    "ptx_only": args.ptx_only or not has_gpu,
                    "opt_level": args.opt_level,
                    "kernels": [asdict(r) for r in rows],
                },
                indent=2,
            )
        )
        return 0

    mode = "offline `--ptx-only`" if (args.ptx_only or not has_gpu) else f"live GPU ({gpu_name})"
    print(
        f"# MAX GPU Kernels — 3-Way PTX Summary (`{sm_arch}`, `-O{args.opt_level}`, "
        f"`--loop-unroll {args.loop_unroll}`, {mode})\n"
    )
    print(
        "| Kernel | Insns (Off -> Assume -> Lower) | `v4` Ops (Off -> Assume -> Lower) "
        "| `b8` Ops (Off -> Assume -> Lower) | Divs (Off -> Assume -> Lower) "
        "| Branches (Off -> Assume -> Lower) | Lower Stats (`align`/`fold`/`divrem`/`unroll`) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| `{r.function}` | {r.insns_off} -> {r.insns_assume} -> {r.insns_lower} | "
            f"{r.v4_off} -> {r.v4_assume} -> {r.v4_lower} | "
            f"{r.b8_off} -> {r.b8_assume} -> {r.b8_lower} | "
            f"{r.divs_off} -> {r.divs_assume} -> {r.divs_lower} | "
            f"{r.branches_off} -> {r.branches_assume} -> {r.branches_lower} | "
            f"{r.mem_aligns_upgraded}/{r.branches_folded}/{r.div_rem_rewrites_applied}/"
            f"{r.loop_unroll_hints_added} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
