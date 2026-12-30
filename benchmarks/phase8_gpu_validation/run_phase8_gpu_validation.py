"""Single-session batched Colab GPU validation for Phase 8 (8.1, 8.2, 8.3, 8.4).

Compiles PTX locally and packs all 4 Phase 8.4 GPU benchmark suites into ONE
self-contained `ctypes libcuda.so.1` + `ptxas --verbose` Colab driver script:

  - Part A (Phase 6C `bf16`/`fp8` on modern `sm_80+`): 5 patched production MAX
    kernels (`benchmarks/upstream_max_audit/patched/01..05_*.mojo`) x 3 variants
    (`off`, `assume`, `lower_auto`) = 15 cubins, compared against Tesla T4 `sm_75`.
  - Part B (Phase 8.1 Host-Side Multi-Versioning): 3 dynamic-shape MAX GPU kernels
    (`max_gpu_rmsnorm`, `max_gpu_softmax`, `max_gpu_rope`) comparing unmodified
    `orig`, Phase 7.2 `--dispatch=device`, and Phase 8.1 `--dispatch=host`
    (`<kernel>_aligned` + `<kernel>_fallback`) on aligned (`4096x4096`) and odd
    (`4096x4095`) shapes.
  - Part C (Phase 8.2 Live Empirical `mover tune --bench`): all 9 MAX GPU kernels
    (`benchmarks/max_kernels/max_gpu_*.mojo`) x 5 variants = 45 cubins, feeding
    live GPU timings directly into `tune_file(..., bench_results=...)`.
  - Part D (Ampere/Hopper Swizzle & Ping-Pong Shared Memory):
    1. `max_gpu_flash_attention` (`off` vs `assume` vs `lower_auto` with Z3-proven
       `tid & 7` XOR swizzle + `prove_bank_conflict_free[16]`).
    2. Self-contained 2-stage ping-pong + XOR-swizzled shared-memory microbenchmark
       (`part_d_ping_pong_swizzle_gpu`) proving `requires_aligned[16]`,
       `prove_aligned[128]`, `prove_disjoint_slices`, `prove_tma_swizzle_box[128]`,
       `prove_bank_conflict_free[16]`, and `prove_race_free()` with 0 axioms.

During `--score-raw`, also runs offline Phase 8.3 `audit_file(..., ptx_scan=True,
include_imports=True)` across the 5 unpatched Phase 6A harnesses to verify direct
reproduction of the Phase 6A opportunity matrix with zero ad-hoc scripts.

Usage:
    uv run python benchmarks/phase8_gpu_validation/run_phase8_gpu_validation.py \\
        --prepare tmp/phase8_driver.py --arch sm_80
    uv run python benchmarks/phase8_gpu_validation/run_phase8_gpu_validation.py \\
        --score-raw tmp/phase8_raw.txt \\
        --output benchmarks/phase8_gpu_validation/results_phase8_gpu.json
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mover.audit import audit_directory
from mover.diff import parse_ptx_functions
from mover.multiversion import multiversion_file
from mover.pipeline import (
    build_verified,
    default_mojo_include_dir,
    find_mojo_binary,
    lower_verified,
    verify_file,
)
from mover.tune import (
    DEFAULT_TUNE_VARIANTS,
    TuneVariantMetrics,
    estimate_sm_occupancy_pct,
    rank_tune_variants,
    tune_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_DIR = REPO_ROOT / "benchmarks" / "max_kernels"
AUDIT_DIR = REPO_ROOT / "benchmarks" / "upstream_max_audit"
PATCHED_DIR = AUDIT_DIR / "patched"
PHASE6C_BASELINE_PATH = AUDIT_DIR / "phase6c_gpu_results.json"
PHASE7_BASELINE_PATH = REPO_ROOT / "benchmarks" / "phase7_moonshots" / "results_phase7_gpu.json"
CACHE_DIR = REPO_ROOT / ".mover-cache" / "phase8_gpu_val"
RESULTS_PATH = Path(__file__).resolve().parent / "results_phase8_gpu.json"

_PTX_ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_.$]+)")
_PTX_LOCAL_MEM_RE = re.compile(
    r"^\s*(?:@!?%p\d+\s+)?(?:ld|st)(?:\.[a-z0-9_]+)*\.local(?:\.[a-z0-9_]+)*\b"
)
_PTX_REG_DECL_RE = re.compile(
    r"^\s*\.reg\s+\.(?:pred|b\d+|u\d+|s\d+|f\d+)\s+%[A-Za-z0-9_$]+<(\d+)>\s*;"
)


@dataclass(frozen=True)
class PatchedKernelSpec:
    name: str
    path: Path
    function: str
    family: str
    upstream_ref: str
    expected_axioms: int


PART_A_KERNELS: tuple[PatchedKernelSpec, ...] = (
    PatchedKernelSpec(
        name="01_rope_ragged_patched",
        path=PATCHED_DIR / "01_rope_ragged_patched.mojo",
        function="rope_ragged_patched",
        family="Family 5 (RoPE)",
        upstream_ref="nn/rope.mojo",
        expected_axioms=0,
    ),
    PatchedKernelSpec(
        name="02_kv_cache_gather_patched",
        path=PATCHED_DIR / "02_kv_cache_gather_patched.mojo",
        function="kv_cache_gather_ragged_patched",
        family="Family 1 (KV-Cache)",
        upstream_ref="nn/kv_cache_gather.mojo",
        expected_axioms=0,
    ),
    PatchedKernelSpec(
        name="03_scaled_fp8_quant_patched",
        path=PATCHED_DIR / "03_scaled_fp8_quant_patched.mojo",
        function="scaled_fp8_quant_patched",
        family="Family 3 (Quant/FP8)",
        upstream_ref="linalg/fp8_quantization.mojo",
        expected_axioms=1,
    ),
    PatchedKernelSpec(
        name="04_softmax_split_partial_patched",
        path=PATCHED_DIR / "04_softmax_split_partial_patched.mojo",
        function="softmax_split_partial_patched",
        family="Family 4 (Softmax)",
        upstream_ref="nn/softmax.mojo",
        expected_axioms=1,
    ),
    PatchedKernelSpec(
        name="05_topk_bitonic_patched",
        path=PATCHED_DIR / "05_topk_bitonic_patched.mojo",
        function="topk_bitonic_patched",
        family="Family 2 (MoE/TopK)",
        upstream_ref="nn/topk_per_row.mojo",
        expected_axioms=1,
    ),
)

PART_B_KERNELS: tuple[tuple[str, Path, str], ...] = (
    ("max_gpu_rmsnorm", MAX_DIR / "max_gpu_rmsnorm.mojo", "max_rms_norm_gpu_block"),
    ("max_gpu_softmax", MAX_DIR / "max_gpu_softmax.mojo", "max_softmax_gpu_block"),
    ("max_gpu_rope", MAX_DIR / "max_gpu_rope.mojo", "max_rope_gpu"),
)

PART_C_KERNELS: tuple[tuple[str, Path, str], ...] = (
    ("max_gpu_rmsnorm", MAX_DIR / "max_gpu_rmsnorm.mojo", "max_rms_norm_gpu_block"),
    ("max_gpu_softmax", MAX_DIR / "max_gpu_softmax.mojo", "max_softmax_gpu_block"),
    ("max_gpu_rope", MAX_DIR / "max_gpu_rope.mojo", "max_rope_gpu"),
    ("max_gpu_gather", MAX_DIR / "max_gpu_gather.mojo", "max_gather_gpu"),
    (
        "max_gpu_quant_matmul_int4",
        MAX_DIR / "max_gpu_quant_matmul.mojo",
        "max_quant_matmul_int4_gpu",
    ),
    (
        "max_gpu_quant_matmul_int8",
        MAX_DIR / "max_gpu_quant_matmul.mojo",
        "max_quant_matmul_int8_gpu",
    ),
    (
        "max_gpu_quant_matmul_fp8",
        MAX_DIR / "max_gpu_quant_matmul.mojo",
        "max_quant_matmul_fp8_gpu",
    ),
    ("max_gpu_moe_routing", MAX_DIR / "max_gpu_moe_routing.mojo", "max_moe_routing_gpu"),
    (
        "max_gpu_flash_attention",
        MAX_DIR / "max_gpu_flash_attention.mojo",
        "max_flash_attention_causal_gpu",
    ),
)

PHASE6A_HARNESSES: tuple[Path, ...] = (
    AUDIT_DIR / "01_kv_cache_flash_attention.mojo",
    AUDIT_DIR / "02_moe_routing_gather.mojo",
    AUDIT_DIR / "03_quant_dequant_matmul.mojo",
    AUDIT_DIR / "04_rmsnorm_softmax.mojo",
    AUDIT_DIR / "05_rope.mojo",
)

PART_D_PING_PONG_MOJO = """from std.memory import Pointer, stack_allocation
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from mover import (
    gpu_launch_bounds,
    prove_aligned,
    prove_bank_conflict_free,
    prove_disjoint_slices,
    prove_race_free,
    prove_tma_swizzle_box,
    requires,
    requires_aligned,
    requires_disjoint,
    verified_load,
    verified_store,
)


def part_d_ping_pong_swizzle_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    num_blocks_arg: Int64,
    num_stages_arg: Int64,
):
    comptime STAGE_ELEMS = 1024  # 32 rows x 32 cols of Float32 = 4096 B per stage
    comptime ROW_ELEMS = 32
    comptime SIMD_W = 4
    comptime VECS_PER_ROW = 8

    var num_blocks = Int(num_blocks_arg)
    var num_stages = Int(num_stages_arg)

    requires_aligned[16](out_ptr)
    requires_aligned[16](in_ptr)
    requires_disjoint(out_ptr, in_ptr)

    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    gpu_launch_bounds(tid, bid, bdim, gdim)
    requires(
        bdim == 32
        and num_blocks > 0
        and num_blocks <= 4096
        and gdim == num_blocks
        and num_stages >= 2
        and num_stages <= 32
    )

    var smem = stack_allocation[
        2 * STAGE_ELEMS, Float32, alignment=128, address_space=AddressSpace.shared
    ]()
    var acc_reg = stack_allocation[ROW_ELEMS, Float32, alignment=16]()
    for c in range(VECS_PER_ROW):
        acc_reg.unsafe_store[width=SIMD_W, alignment=16](
            c * SIMD_W, SIMD[DType.float32, SIMD_W](0.0)
        )

    var bank_swz_w = tid & 7

    for k in range(num_stages):
        var stage = k & 1
        var next_stage = (k + 1) & 1
        var s_cur = smem.unsafe_offset(stage * STAGE_ELEMS)
        var s_nxt = smem.unsafe_offset(next_stage * STAGE_ELEMS)

        prove_aligned[128](s_cur)
        prove_aligned[128](s_nxt)
        prove_disjoint_slices(s_cur, STAGE_ELEMS, s_nxt, STAGE_ELEMS)
        prove_tma_swizzle_box[128](s_cur, 32, 32, 4)

        var stage_base = (bid * num_stages + k) * STAGE_ELEMS + tid * ROW_ELEMS
        for c in range(VECS_PER_ROW):
            var g_ptr = in_ptr.unsafe_offset(stage_base + c * SIMD_W)
            var v = verified_load[SIMD_W, 16](g_ptr)
            var swz_col = (c ^ bank_swz_w) * SIMD_W
            var s_wptr = s_cur.unsafe_offset(tid * ROW_ELEMS + swz_col)
            prove_bank_conflict_free[16](s_wptr)
            verified_store[SIMD_W, 16](s_wptr, 0, v)

        barrier()

        var src_row = (tid + k) & 31
        var bank_swz_r = src_row & 7
        for c in range(VECS_PER_ROW):
            var swz_col_r = (c ^ bank_swz_r) * SIMD_W
            var s_rptr = s_cur.unsafe_offset(src_row * ROW_ELEMS + swz_col_r)
            prove_bank_conflict_free[16](s_rptr)
            var sv = verified_load[SIMD_W, 16](s_rptr)
            var cur = acc_reg.unsafe_load[width=SIMD_W, alignment=16](c * SIMD_W)
            acc_reg.unsafe_store[width=SIMD_W, alignment=16](c * SIMD_W, cur + sv)

        barrier()

    var out_base = (bid * 32 + tid) * ROW_ELEMS
    for c in range(VECS_PER_ROW):
        var o_ptr = out_ptr.unsafe_offset(out_base + c * SIMD_W)
        var res = acc_reg.unsafe_load[width=SIMD_W, alignment=16](c * SIMD_W)
        verified_store[SIMD_W, 16](o_ptr, 0, res)

    prove_race_free()


def main() raises:
    var num_blocks = 1024
    var num_stages = 8
    with DeviceContext() as ctx:
        var d_in = ctx.enqueue_create_buffer[DType.float32](num_blocks * num_stages * 1024)
        var d_out = ctx.enqueue_create_buffer[DType.float32](num_blocks * 1024)
        ctx.enqueue_function[part_d_ping_pong_swizzle_gpu](
            d_out.unsafe_ptr(),
            d_in.unsafe_ptr(),
            Int64(num_blocks),
            Int64(num_stages),
            grid_dim=num_blocks,
            block_dim=32,
        )
        ctx.synchronize()
"""


def _split_ptx_modules_by_entry(ptx_texts: list[str]) -> dict[str, tuple[str, str]]:
    """Map each `.entry` symbol in `ptx_texts` to `(symbol, ptx_module_text)`."""
    by_entry: dict[str, tuple[str, str]] = {}
    for text in ptx_texts:
        split_pat = r"(?=^//\n// Generated by LLVM|^// Generated by LLVM|^\.version\s)"
        chunks = re.split(split_pat, text, flags=re.MULTILINE)
        merged: list[str] = []
        for ch in chunks:
            if not ch.strip():
                continue
            if ".version " in ch:
                merged.append(ch)
            elif merged:
                merged[-1] += ch
            else:
                merged.append(ch)
        for mod_ptx in merged:
            for m in _PTX_ENTRY_RE.finditer(mod_ptx):
                sym = m.group(1)
                by_entry[sym] = (sym, mod_ptx)
    return by_entry


def _find_entry(by_entry: dict[str, tuple[str, str]], fn_sub: str) -> tuple[str, str]:
    if len(by_entry) == 1:
        return next(iter(by_entry.values()))
    for sym, pair in by_entry.items():
        if fn_sub in sym:
            return pair
    for token in ("int4", "int8", "fp8", fn_sub[:18], fn_sub[:12], fn_sub[:8]):
        if token and token in fn_sub:
            matches = [pair for sym, pair in by_entry.items() if token in sym]
            if len(matches) == 1:
                return matches[0]
    if "quant_matmul_" in fn_sub:
        fp8_cands = [p for p in by_entry.values() if "3B000000" in p[1].upper()]
        non_fp8 = [p for p in by_entry.values() if p not in fp8_cands]
        int8_cands = [p for p in non_fp8 if "s8" in p[1]]
        int4_cands = [p for p in non_fp8 if p not in int8_cands]
        if "fp8" in fn_sub and len(fp8_cands) == 1:
            return fp8_cands[0]
        if "int8" in fn_sub and len(int8_cands) == 1:
            return int8_cands[0]
        if "int4" in fn_sub and len(int4_cands) == 1:
            return int4_cands[0]
    raise KeyError(f"Kernel entry matching {fn_sub!r} not found in {sorted(by_entry.keys())}")


def _offline_ptx_metrics(ptx_text: str) -> dict[str, int]:
    fn_map = parse_ptx_functions(ptx_text)
    insns = sum(m.insns for m in fn_map.values())
    v4 = sum(m.v4_mem_insns for m in fn_map.values())
    b8 = sum(m.byte_mem_insns for m in fn_map.values())
    divs = sum(m.div_insns for m in fn_map.values())
    branches = sum(m.branch_insns for m in fn_map.values())
    calls = sum(m.call_insns for m in fn_map.values())
    local_mem = sum(1 for ln in ptx_text.splitlines() if _PTX_LOCAL_MEM_RE.match(ln))
    reg_decls = 0
    for ln in ptx_text.splitlines():
        m = _PTX_REG_DECL_RE.match(ln)
        if m:
            reg_decls += int(m.group(1))
    return {
        "ptx_insns": insns,
        "v4_mem_insns": v4,
        "b8_mem_insns": b8,
        "div_insns": divs,
        "branch_insns": branches,
        "call_insns": calls,
        "local_mem_insns": local_mem,
        "ptx_reg_decls": reg_decls,
    }


def _compile_mojo_asm(
    src_path: Path,
    out_dir: Path,
    *,
    sm_arch: str,
    opt_level: int = 3,
    extra_args: list[str] | None = None,
) -> dict[str, tuple[str, str]]:
    mojo = find_mojo_binary()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(mojo),
        "build",
        f"-O{opt_level}",
        "--emit",
        "asm",
        "--target-accelerator",
        sm_arch,
        "-I",
        str(default_mojo_include_dir()),
        *(extra_args or []),
        str(src_path),
        "-o",
        str(out_dir / f"{src_path.stem}.s"),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    ptx_texts = [p.read_text(encoding="utf-8") for p in sorted(out_dir.glob("*.ptx"))]
    return _split_ptx_modules_by_entry(ptx_texts)


def _compile_three_variants(
    src_path: Path,
    fn_name: str,
    *,
    cache_prefix: str,
    sm_arch: str,
    opt_level: int,
    desugar_comments: bool,
) -> dict[str, tuple[str, str]]:
    """Compile `off`, `assume`, and `lower_auto` PTX for a single kernel file."""
    src_hash = f"{zlib.crc32(src_path.read_bytes()) & 0xFFFFFFFF:08x}"
    stem = src_path.stem
    out: dict[str, tuple[str, str]] = {}

    # 1. off (stock mojo build -O3, MOVER_MODE=off)
    off_dir = CACHE_DIR / f"{cache_prefix}_{stem}_{src_hash}_{sm_arch}_O{opt_level}_off"
    if not list(off_dir.glob("*.ptx")):
        extra = None if desugar_comments else ["-D", "MOVER_MODE=off"]
        _compile_mojo_asm(src_path, off_dir, sm_arch=sm_arch, opt_level=opt_level, extra_args=extra)
    off_entries = _split_ptx_modules_by_entry(
        [p.read_text(encoding="utf-8") for p in sorted(off_dir.glob("*.ptx"))]
    )
    out["off"] = _find_entry(off_entries, fn_name)

    # 2. assume (mover build -O3)
    assume_dir = CACHE_DIR / f"{cache_prefix}_{stem}_{src_hash}_{sm_arch}_O{opt_level}_assume"
    if not list(assume_dir.glob("*.ptx")):
        if assume_dir.exists():
            shutil.rmtree(assume_dir)
        assume_dir.mkdir(parents=True)
        rep = build_verified(
            src_path,
            assume_dir / f"{stem}.s",
            emit="asm",
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            target_accelerator=sm_arch,
            desugar_comments=desugar_comments,
        )
        if not rep.ok:
            raise RuntimeError(f"build_verified failed on {src_path}: {rep.format_text()}")
    assume_entries = _split_ptx_modules_by_entry(
        [p.read_text(encoding="utf-8") for p in sorted(assume_dir.glob("*.ptx"))]
    )
    out["assume"] = _find_entry(assume_entries, fn_name)

    # 3. lower_auto (mover lower -O3 --loop-unroll auto)
    low_ptx = CACHE_DIR / f"{cache_prefix}_{stem}_{src_hash}_{sm_arch}_O{opt_level}_lower_auto.ptx"
    if not low_ptx.exists():
        lrep = lower_verified(
            src_path,
            low_ptx,
            emit="asm",
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            target_accelerator=sm_arch,
            desugar_comments=desugar_comments,
            loop_unroll="auto",
        )
        if not lrep.verification.ok:
            raise RuntimeError(
                f"lower_verified failed on {src_path}: {lrep.verification.format_text()}"
            )
    low_entries = _split_ptx_modules_by_entry([low_ptx.read_text(encoding="utf-8")])
    out["lower_auto"] = _find_entry(low_entries, fn_name)

    return out


_COLAB_DRIVER_TEMPLATE = r'''"""Single-session Colab GPU driver for Phase 8 (Parts A, B, C, D)."""

from __future__ import annotations

import base64
import ctypes
import json
import re
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np

PAYLOAD_B64 = __PAYLOAD_B64__

_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_STORES_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores")
_PTXAS_SPILL_LOADS_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+loads")
_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")


def _check(res: int, op: str) -> None:
    if res != 0:
        raise RuntimeError(f"CUDA driver error {res} in {op}")


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def decode_e4m3fn_np(arr_u8: np.ndarray) -> np.ndarray:
    u = arr_u8.astype(np.uint32)
    sign = np.where((u >> 7) != 0, -1.0, 1.0).astype(np.float32)
    exp = (u >> 3) & 0xF
    mant = (u & 0x7).astype(np.float32)
    sub = sign * (mant / 8.0) * (2.0**-6)
    norm = sign * (1.0 + mant / 8.0) * np.ldexp(np.ones_like(mant), exp.astype(np.int32) - 7)
    out = np.where(exp == 0, sub, norm)
    return np.where((exp == 15) & (mant == 7), np.nan, out).astype(np.float32)


def detect_tool_versions() -> dict[str, str]:
    info: dict[str, str] = {}
    ptxas = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    if Path(ptxas).exists():
        p = subprocess.run([ptxas, "--version"], capture_output=True, text=True, check=False)
        if p.returncode == 0:
            lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
            info["ptxas_version"] = " | ".join(lines[-2:]) if lines else ""
    smi = shutil.which("nvidia-smi")
    if smi:
        p = subprocess.run(
            [
                smi,
                "--query-gpu=name,driver_version,compute_cap,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            info["nvidia_smi"] = p.stdout.strip().splitlines()[0].strip()
    return info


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

        maj = ctypes.c_int()
        minor = ctypes.c_int()
        _check(lib.cuDeviceGetAttribute(ctypes.byref(maj), 75, self.dev), "cuDeviceGetAttr(75)")
        _check(lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, self.dev), "cuDeviceGetAttr(76)")
        self.sm_arch = f"sm_{maj.value}{minor.value}"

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
        rounds: int = 7,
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
        return {"regs": None, "spill_bytes": 0, "stack_bytes": 0}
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
        sp_s = sum(int(m.group(1)) for m in _PTXAS_SPILL_STORES_RE.finditer(comb))
        sp_l = sum(int(m.group(1)) for m in _PTXAS_SPILL_LOADS_RE.finditer(comb))
        st = sum(int(m.group(1)) for m in _PTXAS_STACK_RE.finditer(comb))
        return {
            "regs": int(m_r.group(1)) if m_r else None,
            "spill_bytes": sp_s + sp_l,
            "stack_bytes": st,
        }


def run_part_b_shape(
    drv: CudaDriver,
    kname: str,
    fns: dict[str, ctypes.c_void_p],
    rows: int,
    cols: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    d_allocs: list[ctypes.c_uint64] = []
    if kname == "max_gpu_rmsnorm":
        x = rng.standard_normal((rows, cols), dtype=np.float32)
        g = rng.standard_normal((cols,), dtype=np.float32)
        d_out = drv.alloc_empty(x.nbytes)
        d_in = drv.alloc_and_copy(x)
        d_g = drv.alloc_and_copy(g)
        d_allocs = [d_out, d_in, d_g]
        args = [
            d_out, d_in, d_g,
            ctypes.c_int64(rows), ctypes.c_int64(cols), ctypes.c_float(1e-5),
        ]
    elif kname == "max_gpu_softmax":
        x = rng.standard_normal((rows, cols), dtype=np.float32)
        d_out = drv.alloc_empty(x.nbytes)
        d_in = drv.alloc_and_copy(x)
        d_allocs = [d_out, d_in]
        args = [d_out, d_in, ctypes.c_int64(rows), ctypes.c_int64(cols)]
    elif kname == "max_gpu_rope":
        x = rng.standard_normal((rows, cols), dtype=np.float32)
        fr = rng.standard_normal((rows, cols), dtype=np.float32)
        d_out = drv.alloc_empty(x.nbytes)
        d_in = drv.alloc_and_copy(x)
        d_fr = drv.alloc_and_copy(fr)
        d_allocs = [d_out, d_in, d_fr]
        args = [d_out, d_in, d_fr, ctypes.c_int64(rows), ctypes.c_int64(cols)]
    else:
        raise ValueError(kname)

    grid, block = (rows, 1, 1), (256, 1, 1)
    outputs: dict[str, np.ndarray] = {}
    for tag, fn in fns.items():
        drv.launch(fn, grid, block, args)
        _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
        host_out = np.empty((rows, cols), dtype=np.float32)
        drv.copy_to_host(d_allocs[0], host_out)
        outputs[tag] = host_out

    timings = drv.time_variants(fns, grid, block, args, warmup=5, rounds=7, reps=15)
    diffs = {
        tag: float(np.max(np.abs(arr - outputs["orig"])))
        for tag, arr in outputs.items()
        if tag != "orig"
    }
    for dptr in d_allocs:
        drv.free(dptr)
    return {"latency_us": timings, "max_abs_diff_vs_orig": diffs}


def main() -> None:
    bundle = json.loads(zlib.decompress(base64.b64decode(PAYLOAD_B64)).decode("utf-8"))
    drv = CudaDriver()
    gpu_sm = drv.sm_arch
    rng = np.random.default_rng(42)

    results: dict[str, object] = {
        "gpu": drv.gpu_name,
        "gpu_sm_arch": gpu_sm,
        "compiled_ptx_arch": bundle["sm_arch"],
        "tool_versions": detect_tool_versions(),
        "timing_protocol": {
            "part_a": {"warmup": 5, "rounds": 7, "reps": 25, "interleaved": True, "stat": "median"},
            "part_b": {"warmup": 5, "rounds": 7, "reps": 15, "interleaved": True, "stat": "median"},
            "part_c": {"warmup": 5, "rounds": 5, "reps": 15, "interleaved": True, "stat": "median"},
            "part_d": {"warmup": 5, "rounds": 7, "reps": 25, "interleaved": True, "stat": "median"},
        },
        "part_a_phase6c": {},
        "part_b_multiversion_host": {},
        "part_c_tune": {},
        "part_d_swizzle_pingpong": {},
    }

    # --- Part A: Phase 6C bf16/fp8 patched MAX kernels (5 x 3 = 15 cubins) ---
    for kname, kinfo in bundle["part_a"].items():
        loaded: dict[str, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        ptxas_stats: dict[str, dict[str, int | None]] = {}
        for tag, vinfo in kinfo["variants"].items():
            ptxas_stats[tag] = ptxas_info(vinfo["ptx"], gpu_sm)
            loaded[tag] = drv.load_ptx(vinfo["ptx"], vinfo["symbol"])
        fns = {tag: pair[1] for tag, pair in loaded.items()}
        d_allocs: list[ctypes.c_uint64] = []
        parity: dict[str, dict[str, float]] = {}

        if kname == "01_rope_ragged_patched":
            total_tokens, num_batches, num_heads, head_dim = 2048, 8, 32, 128
            x_f32 = rng.standard_normal((total_tokens, num_heads, head_dim)).astype(np.float32)
            x_bf16 = f32_to_bf16_u16(x_f32)
            x_dec = bf16_u16_to_f32(x_bf16)
            angles = rng.uniform(-np.pi, np.pi, size=(total_tokens, head_dim // 2)).astype(
                np.float32
            )
            freqs = np.empty((total_tokens, head_dim), dtype=np.float32)
            freqs[:, 0::2] = np.cos(angles)
            freqs[:, 1::2] = np.sin(angles)
            row_offsets = np.arange(
                0, total_tokens + 1, total_tokens // num_batches, dtype=np.uint32
            )
            start_pos = (np.arange(num_batches, dtype=np.uint32) * 16).astype(np.uint32)

            seq_pos = np.empty(total_tokens, dtype=np.int64)
            for b in range(num_batches):
                lo_t, hi_t = int(row_offsets[b]), int(row_offsets[b + 1])
                seq_pos[lo_t:hi_t] = int(start_pos[b]) + np.arange(hi_t - lo_t)
            f_tok = freqs[seq_pos][:, None, :]
            x_re, x_im = x_dec[..., 0::2], x_dec[..., 1::2]
            f_re, f_im = f_tok[..., 0::2], f_tok[..., 1::2]
            ref = np.empty_like(x_dec)
            ref[..., 0::2] = x_re * f_re - x_im * f_im
            ref[..., 1::2] = x_re * f_im + x_im * f_re
            ref_bf16_f32 = bf16_u16_to_f32(f32_to_bf16_u16(ref))

            d_out = drv.alloc_empty(x_bf16.nbytes)
            d_x = drv.alloc_and_copy(x_bf16)
            d_freqs = drv.alloc_and_copy(freqs)
            d_offsets = drv.alloc_and_copy(row_offsets)
            d_start = drv.alloc_and_copy(start_pos)
            d_allocs = [d_out, d_x, d_freqs, d_offsets, d_start]
            args = [
                d_out, d_x, d_freqs, d_offsets, d_start,
                ctypes.c_int64(total_tokens),
                ctypes.c_int64(num_batches),
                ctypes.c_int64(num_heads),
                ctypes.c_int64(head_dim),
            ]
            grid, block = (total_tokens, 1, 1), (256, 1, 1)
            lat = drv.time_variants(fns, grid, block, args, warmup=5, rounds=7, reps=25)
            outs_f32: dict[str, np.ndarray] = {}
            for tag, fn in fns.items():
                drv.launch(fn, grid, block, args)
                _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
                h = np.empty_like(x_bf16)
                drv.copy_to_host(d_out, h)
                outs_f32[tag] = bf16_u16_to_f32(h)
            for tag, arr in outs_f32.items():
                parity[tag] = {
                    "max_abs_diff_vs_off": float(np.max(np.abs(arr - outs_f32["off"]))),
                    "max_abs_diff_vs_ref": float(np.max(np.abs(arr - ref_bf16_f32))),
                }

        elif kname == "02_kv_cache_gather_patched":
            num_rows, num_slots, num_batches, lut_cols, head_dim = 4096, 8, 8, 16, 128
            page_size, num_blocks = 16, 128
            blocks_bf16 = f32_to_bf16_u16(
                rng.standard_normal((num_blocks * page_size, head_dim)).astype(np.float32)
            )
            slots = rng.integers(
                0, lut_cols * page_size, size=(num_rows, num_slots), dtype=np.int32
            )
            row_offsets = np.arange(0, num_rows + 1, num_rows // num_batches, dtype=np.uint32)
            lut = rng.integers(0, num_blocks, size=(num_batches, lut_cols), dtype=np.uint32)

            batch_for_row = np.empty(num_rows, dtype=np.int64)
            for b in range(num_batches):
                batch_for_row[int(row_offsets[b]) : int(row_offsets[b + 1])] = b
            page_idx = slots // page_size
            in_page = slots % page_size
            phys_block = lut[batch_for_row[:, None], page_idx]
            ref_u16 = blocks_bf16[phys_block * page_size + in_page]
            ref_f32 = bf16_u16_to_f32(ref_u16)

            d_out = drv.alloc_empty(ref_u16.nbytes)
            d_blocks = drv.alloc_and_copy(blocks_bf16)
            d_slots = drv.alloc_and_copy(slots)
            d_offsets = drv.alloc_and_copy(row_offsets)
            d_lut = drv.alloc_and_copy(lut)
            d_allocs = [d_out, d_blocks, d_slots, d_offsets, d_lut]
            args = [
                d_out, d_blocks, d_slots, d_offsets, d_lut,
                ctypes.c_int64(num_rows),
                ctypes.c_int64(num_slots),
                ctypes.c_int64(num_batches),
                ctypes.c_int64(lut_cols),
                ctypes.c_int64(head_dim),
            ]
            grid, block = (num_rows, 1, 1), (128, 1, 1)
            lat = drv.time_variants(fns, grid, block, args, warmup=5, rounds=7, reps=25)
            outs_u16: dict[str, np.ndarray] = {}
            for tag, fn in fns.items():
                drv.launch(fn, grid, block, args)
                _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
                h = np.empty_like(ref_u16)
                drv.copy_to_host(d_out, h)
                outs_u16[tag] = h
            off_f32 = bf16_u16_to_f32(outs_u16["off"])
            for tag, arr in outs_u16.items():
                arr_f32 = bf16_u16_to_f32(arr)
                parity[tag] = {
                    "max_abs_diff_vs_off": float(np.max(np.abs(arr_f32 - off_f32))),
                    "max_abs_diff_vs_ref": float(np.max(np.abs(arr_f32 - ref_f32))),
                }

        elif kname == "03_scaled_fp8_quant_patched":
            rows, cols, scale = 4096, 4096, 0.5
            x_f32 = rng.uniform(-10.0, 10.0, size=(rows, cols)).astype(np.float32)
            x_bf16 = f32_to_bf16_u16(x_f32)
            ref_clamped = np.clip(bf16_u16_to_f32(x_bf16) / np.float32(scale), -448.0, 448.0)

            d_out = drv.alloc_empty(rows * cols)
            d_in = drv.alloc_and_copy(x_bf16)
            d_allocs = [d_out, d_in]
            args = [
                d_out, d_in,
                ctypes.c_float(scale),
                ctypes.c_int64(rows),
                ctypes.c_int64(cols),
            ]
            grid, block = ((rows * cols) // (256 * 8), 1, 1), (256, 1, 1)
            lat = drv.time_variants(fns, grid, block, args, warmup=5, rounds=7, reps=25)
            outs_u8: dict[str, np.ndarray] = {}
            for tag, fn in fns.items():
                drv.launch(fn, grid, block, args)
                _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
                h = np.empty((rows, cols), dtype=np.uint8)
                drv.copy_to_host(d_out, h)
                outs_u8[tag] = h
            off_dec = decode_e4m3fn_np(outs_u8["off"])
            for tag, arr in outs_u8.items():
                dec = decode_e4m3fn_np(arr)
                parity[tag] = {
                    "max_abs_diff_vs_off": float(np.max(np.abs(dec - off_dec))),
                    "max_abs_diff_vs_ref": float(np.max(np.abs(dec - ref_clamped))),
                }

        elif kname == "04_softmax_split_partial_patched":
            num_rows, row_size, num_splits, temp = 4096, 4096, 4, 1.0
            total_pairs = num_rows * num_splits
            x_bf16 = f32_to_bf16_u16(
                rng.standard_normal((num_rows, row_size)).astype(np.float32)
            )
            x_dec = bf16_u16_to_f32(x_bf16).reshape(num_rows, num_splits, row_size // num_splits)
            ref_max = x_dec.max(axis=-1).reshape(-1)
            scaled_diff = (x_dec - ref_max.reshape(num_rows, num_splits, 1)) / np.float32(temp)
            ref_sum = np.exp(scaled_diff).sum(axis=-1).reshape(-1)

            d_pmax = drv.alloc_empty(total_pairs * 4)
            d_psum = drv.alloc_empty(total_pairs * 4)
            d_in = drv.alloc_and_copy(x_bf16)
            d_allocs = [d_pmax, d_psum, d_in]
            args = [
                d_pmax, d_psum, d_in,
                ctypes.c_float(temp),
                ctypes.c_int64(num_rows),
                ctypes.c_int64(row_size),
                ctypes.c_int64(num_splits),
            ]
            grid, block = (total_pairs, 1, 1), (256, 1, 1)
            lat = drv.time_variants(fns, grid, block, args, warmup=5, rounds=7, reps=25)
            outs_pair: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for tag, fn in fns.items():
                drv.launch(fn, grid, block, args)
                _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
                hm = np.empty(total_pairs, dtype=np.float32)
                hs = np.empty(total_pairs, dtype=np.float32)
                drv.copy_to_host(d_pmax, hm)
                drv.copy_to_host(d_psum, hs)
                outs_pair[tag] = (hm, hs)
            off_m, off_s = outs_pair["off"]
            for tag, (hm, hs) in outs_pair.items():
                dm_off = np.max(np.abs(hm - off_m))
                ds_off = np.max(np.abs(hs - off_s))
                dm_ref = np.max(np.abs(hm - ref_max))
                ds_ref = np.max(np.abs(hs - ref_sum))
                parity[tag] = {
                    "max_abs_diff_vs_off": float(max(dm_off, ds_off)),
                    "max_abs_diff_vs_ref": float(max(dm_ref, ds_ref)),
                }

        elif kname == "05_topk_bitonic_patched":
            num_rows, row_size, top_k = 4096, 4096, 32
            scores = rng.standard_normal((num_rows, row_size)).astype(np.float32)
            per_thread_max = scores.reshape(num_rows, 4, 256, 4).max(axis=(1, 3))
            ref_vals = np.sort(per_thread_max, axis=-1)[:, ::-1][:, :top_k]

            d_vals = drv.alloc_empty(num_rows * top_k * 4)
            d_idxs = drv.alloc_empty(num_rows * top_k * 4)
            d_scores = drv.alloc_and_copy(scores)
            d_allocs = [d_vals, d_idxs, d_scores]
            args = [
                d_vals, d_idxs, d_scores,
                ctypes.c_int64(num_rows),
                ctypes.c_int64(row_size),
            ]
            grid, block = (num_rows, 1, 1), (256, 1, 1)
            lat = drv.time_variants(fns, grid, block, args, warmup=5, rounds=7, reps=25)
            outs_tk: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for tag, fn in fns.items():
                drv.launch(fn, grid, block, args)
                _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
                hv = np.empty((num_rows, top_k), dtype=np.float32)
                hi = np.empty((num_rows, top_k), dtype=np.int32)
                drv.copy_to_host(d_vals, hv)
                drv.copy_to_host(d_idxs, hi)
                outs_tk[tag] = (hv, hi)
            off_v, _ = outs_tk["off"]
            row_idx_grid = np.arange(num_rows)[:, None]
            for tag, (hv, hi) in outs_tk.items():
                idx_check = float(np.max(np.abs(scores[row_idx_grid, hi] - hv)))
                parity[tag] = {
                    "max_abs_diff_vs_off": float(np.max(np.abs(hv - off_v))),
                    "max_abs_diff_vs_ref": float(max(np.max(np.abs(hv - ref_vals)), idx_check)),
                }
        else:
            raise RuntimeError(f"Unknown Part A kernel: {kname}")

        for dptr in d_allocs:
            drv.free(dptr)
        for mod, _ in loaded.values():
            _check(drv.lib.cuModuleUnload(mod), "cuModuleUnload")

        off_us = lat["off"]
        vsummary: dict[str, object] = {}
        for tag in kinfo["variants"]:
            vsummary[tag] = {
                "median_us": round(lat[tag], 3),
                "speedup_vs_off": round(off_us / lat[tag], 4) if lat[tag] > 0 else 0.0,
                "ptxas": ptxas_stats[tag],
                **parity[tag],
            }
        results["part_a_phase6c"][kname] = {
            "family": kinfo["family"],
            "upstream_ref": kinfo["upstream_ref"],
            "variants": vsummary,
        }

    # --- Part B: Phase 8.1 Host-Side Multi-Versioning (orig vs device vs host) ---
    for kname, kinfo in bundle["part_b"].items():
        loaded = {}
        ptxas_stats = {}
        for tag, vinfo in kinfo["variants"].items():
            ptxas_stats[tag] = ptxas_info(vinfo["ptx"], gpu_sm)
            loaded[tag] = drv.load_ptx(vinfo["ptx"], vinfo["symbol"])

        fns_aligned = {
            "orig": loaded["orig"][1],
            "mv_device": loaded["mv_device"][1],
            "mv_host": loaded["mv_host_aligned"][1],
        }
        fns_odd = {
            "orig": loaded["orig"][1],
            "mv_device": loaded["mv_device"][1],
            "mv_host": loaded["mv_host_fallback"][1],
        }

        aligned = run_part_b_shape(drv, kname, fns_aligned, 4096, 4096, rng)
        odd = run_part_b_shape(drv, kname, fns_odd, 4096, 4095, rng)

        results["part_b_multiversion_host"][kname] = {
            "device_guard": kinfo["device_guard"],
            "host_guard": kinfo["host_guard"],
            "ptxas": ptxas_stats,
            "aligned_4096x4096": aligned,
            "odd_4096x4095": odd,
        }
        for mod, _ in loaded.values():
            _check(drv.lib.cuModuleUnload(mod), "cuModuleUnload")

    # --- Part C: Phase 8.2 Live Empirical mover tune (9 kernels x 5 variants = 45 cubins) ---
    for kname, kinfo in bundle["part_c"].items():
        loaded = {}
        ptxas_stats = {}
        for tag, vinfo in kinfo["variants"].items():
            ptxas_stats[tag] = ptxas_info(vinfo["ptx"], gpu_sm)
            loaded[tag] = drv.load_ptx(vinfo["ptx"], vinfo["symbol"])
        fns = {tag: pair[1] for tag, pair in loaded.items()}

        d_allocs = []
        if kname == "max_gpu_rmsnorm":
            rows, cols = 4096, 4096
            x = rng.standard_normal((rows, cols), dtype=np.float32)
            g = rng.standard_normal((cols,), dtype=np.float32)
            d_out = drv.alloc_empty(x.nbytes)
            d_in = drv.alloc_and_copy(x)
            d_g = drv.alloc_and_copy(g)
            d_allocs = [d_out, d_in, d_g]
            args = [
                d_out, d_in, d_g,
                ctypes.c_int64(rows), ctypes.c_int64(cols), ctypes.c_float(1e-5),
            ]
            grid, block, out_shape = (rows, 1, 1), (256, 1, 1), (rows, cols)
        elif kname == "max_gpu_softmax":
            rows, cols = 4096, 4096
            x = rng.standard_normal((rows, cols), dtype=np.float32)
            d_out = drv.alloc_empty(x.nbytes)
            d_in = drv.alloc_and_copy(x)
            d_allocs = [d_out, d_in]
            args = [d_out, d_in, ctypes.c_int64(rows), ctypes.c_int64(cols)]
            grid, block, out_shape = (rows, 1, 1), (256, 1, 1), (rows, cols)
        elif kname == "max_gpu_rope":
            rows, cols = 4096, 4096
            x = rng.standard_normal((rows, cols), dtype=np.float32)
            fr = rng.standard_normal((rows, cols), dtype=np.float32)
            d_out = drv.alloc_empty(x.nbytes)
            d_in = drv.alloc_and_copy(x)
            d_fr = drv.alloc_and_copy(fr)
            d_allocs = [d_out, d_in, d_fr]
            args = [d_out, d_in, d_fr, ctypes.c_int64(rows), ctypes.c_int64(cols)]
            grid, block, out_shape = (rows, 1, 1), (256, 1, 1), (rows, cols)
        elif kname == "max_gpu_gather":
            toks, vocab, embed = 4096, 8192, 4096
            tbl = rng.standard_normal((vocab, embed), dtype=np.float32)
            idx = rng.integers(0, vocab, size=(toks,), dtype=np.int64)
            d_out = drv.alloc_empty(toks * embed * 4)
            d_tbl = drv.alloc_and_copy(tbl)
            d_idx = drv.alloc_and_copy(idx)
            d_allocs = [d_out, d_tbl, d_idx]
            args = [
                d_out, d_tbl, d_idx,
                ctypes.c_int64(toks), ctypes.c_int64(vocab), ctypes.c_int64(embed),
            ]
            grid, block, out_shape = (toks, 1, 1), (256, 1, 1), (toks, embed)
        elif kname == "max_gpu_quant_matmul_int4":
            m, n, k, gs = 256, 1024, 1024, 64
            act = rng.standard_normal((m, k), dtype=np.float32) * 0.25
            w_p = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
            sc = rng.uniform(0.01, 0.1, size=(n, k // gs)).astype(np.float32)
            d_out = drv.alloc_empty(m * n * 4)
            d_act = drv.alloc_and_copy(act)
            d_w = drv.alloc_and_copy(w_p)
            d_sc = drv.alloc_and_copy(sc)
            d_allocs = [d_out, d_act, d_w, d_sc]
            args = [
                d_out, d_act, d_w, d_sc,
                ctypes.c_int64(m), ctypes.c_int64(n), ctypes.c_int64(k),
            ]
            grid, block, out_shape = (m, 1, 1), (256, 1, 1), (m, n)
        elif kname == "max_gpu_quant_matmul_int8":
            m, n, k, gs = 256, 1024, 1024, 64
            act = rng.standard_normal((m, k), dtype=np.float32) * 0.25
            w_i8 = rng.integers(-64, 64, size=(n, k), dtype=np.int8)
            sc = rng.uniform(0.01, 0.1, size=(n, k // gs)).astype(np.float32)
            d_out = drv.alloc_empty(m * n * 4)
            d_act = drv.alloc_and_copy(act)
            d_w = drv.alloc_and_copy(w_i8)
            d_sc = drv.alloc_and_copy(sc)
            d_allocs = [d_out, d_act, d_w, d_sc]
            args = [
                d_out, d_act, d_w, d_sc,
                ctypes.c_int64(m), ctypes.c_int64(n), ctypes.c_int64(k),
            ]
            grid, block, out_shape = (m, 1, 1), (256, 1, 1), (m, n)
        elif kname == "max_gpu_quant_matmul_fp8":
            m, n, k, gs = 256, 1024, 1024, 64
            act = rng.standard_normal((m, k), dtype=np.float32) * 0.25
            w_u8 = rng.integers(0, 0x78, size=(n, k), dtype=np.uint8)
            sc = rng.uniform(0.01, 0.1, size=(n, k // gs)).astype(np.float32)
            d_out = drv.alloc_empty(m * n * 4)
            d_act = drv.alloc_and_copy(act)
            d_w = drv.alloc_and_copy(w_u8)
            d_sc = drv.alloc_and_copy(sc)
            d_allocs = [d_out, d_act, d_w, d_sc]
            args = [
                d_out, d_act, d_w, d_sc,
                ctypes.c_int64(m), ctypes.c_int64(n), ctypes.c_int64(k),
            ]
            grid, block, out_shape = (m, 1, 1), (256, 1, 1), (m, n)
        elif kname == "max_gpu_moe_routing":
            toks, experts, hidden, top_k = 2048, 8, 4096, 2
            routed = toks * top_k
            hid = rng.standard_normal((toks, hidden), dtype=np.float32)
            eids = rng.integers(0, experts, size=(routed,), dtype=np.int64)
            ew = rng.uniform(0.1, 0.9, size=(routed,)).astype(np.float32)
            bias = rng.standard_normal((experts, hidden), dtype=np.float32) * 0.1
            d_out = drv.alloc_empty(routed * hidden * 4)
            d_hid, d_eids = drv.alloc_and_copy(hid), drv.alloc_and_copy(eids)
            d_ew, d_bias = drv.alloc_and_copy(ew), drv.alloc_and_copy(bias)
            d_allocs = [d_out, d_hid, d_eids, d_ew, d_bias]
            args = [
                d_out, d_hid, d_eids, d_ew, d_bias,
                ctypes.c_int64(toks), ctypes.c_int64(experts), ctypes.c_int64(hidden),
            ]
            grid, block, out_shape = (routed, 1, 1), (256, 1, 1), (routed, hidden)
        elif kname == "max_gpu_flash_attention":
            heads, seq, d_head = 16, 512, 64
            q = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            k = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            v = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            d_out = drv.alloc_empty(q.nbytes)
            d_q, d_k, d_v = drv.alloc_and_copy(q), drv.alloc_and_copy(k), drv.alloc_and_copy(v)
            d_allocs = [d_out, d_q, d_k, d_v]
            args = [
                d_out, d_q, d_k, d_v,
                ctypes.c_int64(heads), ctypes.c_int64(seq), ctypes.c_float(0.125),
            ]
            grid, block, out_shape = (seq // 32, heads, 1), (32, 1, 1), (heads, seq, d_head)
        else:
            raise ValueError(kname)

        outputs_c: dict[str, np.ndarray] = {}
        for tag, fn in fns.items():
            drv.launch(fn, grid, block, args)
            _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
            host_out = np.empty(out_shape, dtype=np.float32)
            drv.copy_to_host(d_allocs[0], host_out)
            outputs_c[tag] = host_out

        timings = drv.time_variants(fns, grid, block, args, warmup=5, rounds=5, reps=15)
        ref_out = outputs_c["native_assume"]
        diffs = {
            tag: float(np.max(np.abs(arr - ref_out)))
            for tag, arr in outputs_c.items()
            if tag != "native_assume"
        }

        results["part_c_tune"][kname] = {
            "ptxas": ptxas_stats,
            "latency_us": timings,
            "max_abs_diff_vs_native": diffs,
            "offline_ptx": kinfo["offline_ptx"],
        }
        for dptr in d_allocs:
            drv.free(dptr)
        for mod, _ in loaded.values():
            _check(drv.lib.cuModuleUnload(mod), "cuModuleUnload")

    # --- Part D: Ampere/Hopper Swizzle & 2-Stage Ping-Pong Shared Memory ---
    for kname, kinfo in bundle["part_d"].items():
        loaded = {}
        ptxas_stats = {}
        for tag, vinfo in kinfo["variants"].items():
            ptxas_stats[tag] = ptxas_info(vinfo["ptx"], gpu_sm)
            loaded[tag] = drv.load_ptx(vinfo["ptx"], vinfo["symbol"])
        fns = {tag: pair[1] for tag, pair in loaded.items()}
        d_allocs = []
        parity_d: dict[str, dict[str, float]] = {}

        if kname == "max_gpu_flash_attention":
            heads, seq, d_head = 16, 512, 64
            q = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            k = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            v = rng.standard_normal((heads, seq, d_head), dtype=np.float32) * 0.5
            d_out = drv.alloc_empty(q.nbytes)
            d_q, d_k, d_v = drv.alloc_and_copy(q), drv.alloc_and_copy(k), drv.alloc_and_copy(v)
            d_allocs = [d_out, d_q, d_k, d_v]
            args = [
                d_out, d_q, d_k, d_v,
                ctypes.c_int64(heads), ctypes.c_int64(seq), ctypes.c_float(0.125),
            ]
            grid, block = (seq // 32, heads, 1), (32, 1, 1)
            lat = drv.time_variants(fns, grid, block, args, warmup=5, rounds=7, reps=25)
            outs_fa: dict[str, np.ndarray] = {}
            for tag, fn in fns.items():
                drv.launch(fn, grid, block, args)
                _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
                h = np.empty((heads, seq, d_head), dtype=np.float32)
                drv.copy_to_host(d_out, h)
                outs_fa[tag] = h
            for tag, arr in outs_fa.items():
                parity_d[tag] = {
                    "max_abs_diff_vs_off": float(np.max(np.abs(arr - outs_fa["off"]))),
                }

        elif kname == "part_d_ping_pong_swizzle_gpu":
            num_blocks, num_stages = 1024, 8
            inp = rng.integers(-4, 5, size=(num_blocks, num_stages, 32, 32)).astype(np.float32)
            ref_pp = np.zeros((num_blocks, 32, 32), dtype=np.float32)
            tids = np.arange(32)
            for st in range(num_stages):
                ref_pp += inp[:, st, (tids + st) & 31, :]

            d_out = drv.alloc_empty(ref_pp.nbytes)
            d_in = drv.alloc_and_copy(inp)
            d_allocs = [d_out, d_in]
            args = [
                d_out, d_in,
                ctypes.c_int64(num_blocks),
                ctypes.c_int64(num_stages),
            ]
            grid, block = (num_blocks, 1, 1), (32, 1, 1)
            lat = drv.time_variants(fns, grid, block, args, warmup=5, rounds=7, reps=25)
            outs_pp: dict[str, np.ndarray] = {}
            for tag, fn in fns.items():
                drv.launch(fn, grid, block, args)
                _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
                h = np.empty((num_blocks, 32, 32), dtype=np.float32)
                drv.copy_to_host(d_out, h)
                outs_pp[tag] = h
            for tag, arr in outs_pp.items():
                parity_d[tag] = {
                    "max_abs_diff_vs_off": float(np.max(np.abs(arr - outs_pp["off"]))),
                    "max_abs_diff_vs_ref": float(np.max(np.abs(arr - ref_pp))),
                }
        else:
            raise ValueError(kname)

        for dptr in d_allocs:
            drv.free(dptr)
        for mod, _ in loaded.values():
            _check(drv.lib.cuModuleUnload(mod), "cuModuleUnload")

        off_us = lat["off"]
        vsummary_d: dict[str, object] = {}
        for tag in kinfo["variants"]:
            vsummary_d[tag] = {
                "median_us": round(lat[tag], 3),
                "speedup_vs_off": round(off_us / lat[tag], 4) if lat[tag] > 0 else 0.0,
                "ptxas": ptxas_stats[tag],
                **parity_d[tag],
            }
        results["part_d_swizzle_pingpong"][kname] = {
            "verification": kinfo["verification"],
            "variants": vsummary_d,
        }

    print("PHASE8_GPU_JSON_START")
    print(json.dumps(results, indent=2))
    print("PHASE8_GPU_JSON_END")


if __name__ == "__main__":
    main()
'''


def prepare_colab_driver(
    driver_out: Path,
    *,
    sm_arch: str = "sm_80",
    opt_level: int = 3,
) -> Path:
    """Compile all Parts A, B, C, D PTX locally and emit ONE Colab GPU driver script."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    driver_out.parent.mkdir(parents=True, exist_ok=True)

    # --- Part A: Phase 6C bf16/fp8 patched MAX kernels (5 x 3 = 15 cubins) ---
    part_a_bundle: dict[str, Any] = {}
    for spec in PART_A_KERNELS:
        print(f"[Part A] Compiling {spec.name} ({sm_arch})...", flush=True)
        vmap = _compile_three_variants(
            spec.path,
            spec.function,
            cache_prefix="part_a",
            sm_arch=sm_arch,
            opt_level=opt_level,
            desugar_comments=True,
        )
        part_a_bundle[spec.name] = {
            "family": spec.family,
            "upstream_ref": spec.upstream_ref,
            "variants": {tag: {"symbol": sym, "ptx": ptx} for tag, (sym, ptx) in vmap.items()},
        }

    # --- Part B: Phase 8.1 Host-Side Multi-Versioning (orig vs device vs host) ---
    part_b_bundle: dict[str, Any] = {}
    for kname, src_path, fn_sub in PART_B_KERNELS:
        print(f"[Part B] Synthesizing & compiling {kname} ({sm_arch})...", flush=True)
        raw_lines = [
            ln
            for ln in src_path.read_text(encoding="utf-8").splitlines()
            if not re.match(r"^\s*#\s*@", ln)
        ]
        k_cache = CACHE_DIR / f"part_b_{kname}_{sm_arch}"
        k_cache.mkdir(parents=True, exist_ok=True)
        unann_path = k_cache / "u.mojo"
        unann_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

        mv_dev_path = k_cache / "d.mojo"
        mv_host_path = k_cache / "h.mojo"
        guards_path = k_cache / "guards.json"

        orig_dir = k_cache / "orig"
        dev_dir = k_cache / "dev"
        host_dir = k_cache / "host"

        if (
            guards_path.exists()
            and list(orig_dir.glob("*.ptx"))
            and list(dev_dir.glob("*.ptx"))
            and list(host_dir.glob("*.ptx"))
        ):
            gdata = json.loads(guards_path.read_text(encoding="utf-8"))
            dev_guard = str(gdata["device_guard"])
            host_guard = str(gdata["host_guard"])
            aligned_name = str(gdata["aligned_name"])
            fallback_name = str(gdata["fallback_name"])
            orig_map = _split_ptx_modules_by_entry(
                [p.read_text(encoding="utf-8") for p in sorted(orig_dir.glob("*.ptx"))]
            )
            dev_map = _split_ptx_modules_by_entry(
                [p.read_text(encoding="utf-8") for p in sorted(dev_dir.glob("*.ptx"))]
            )
            host_map = _split_ptx_modules_by_entry(
                [p.read_text(encoding="utf-8") for p in sorted(host_dir.glob("*.ptx"))]
            )
        else:
            dev_rep = multiversion_file(
                unann_path,
                output=mv_dev_path,
                target_accelerator=sm_arch,
                dry_run=False,
                cache_dir=CACHE_DIR,
                dispatch="device",
            )
            if not dev_rep.ok:
                raise RuntimeError(
                    f"multiversion_file(device) failed on {kname}: {dev_rep.failure_reason}"
                )

            host_rep = multiversion_file(
                unann_path,
                output=mv_host_path,
                target_accelerator=sm_arch,
                dry_run=False,
                cache_dir=CACHE_DIR,
                dispatch="host",
            )
            if not host_rep.ok:
                raise RuntimeError(
                    f"multiversion_file(host) failed on {kname}: {host_rep.failure_reason}"
                )
            fn_info = host_rep.functions[0]
            dev_guard = dev_rep.guard
            host_guard = host_rep.guard
            aligned_name = fn_info.aligned_name or f"{fn_sub}_aligned"
            fallback_name = fn_info.fallback_name or f"{fn_sub}_fallback"
            guards_path.write_text(
                json.dumps(
                    {
                        "device_guard": dev_guard,
                        "host_guard": host_guard,
                        "aligned_name": aligned_name,
                        "fallback_name": fallback_name,
                    }
                ),
                encoding="utf-8",
            )

            orig_map = _compile_mojo_asm(unann_path, orig_dir, sm_arch=sm_arch, opt_level=opt_level)
            dev_map = _compile_mojo_asm(
                mv_dev_path,
                dev_dir,
                sm_arch=sm_arch,
                opt_level=opt_level,
                extra_args=["-D", "MOVER_MODE=assume"],
            )
            host_map = _compile_mojo_asm(
                mv_host_path,
                host_dir,
                sm_arch=sm_arch,
                opt_level=opt_level,
                extra_args=["-D", "MOVER_MODE=assume"],
            )

        orig_sym, orig_ptx = _find_entry(orig_map, fn_sub)
        dev_sym, dev_ptx = _find_entry(dev_map, fn_sub)

        # Match aligned vs fallback robustly even if Mojo truncates long PTX entry names
        al_cands = [p for s, p in host_map.items() if "align" in s]
        fb_cands = [p for s, p in host_map.items() if "fallb" in s]
        if len(al_cands) == 1 and len(fb_cands) == 1:
            host_al_sym, host_al_ptx = al_cands[0]
            host_fb_sym, host_fb_ptx = fb_cands[0]
        elif len(host_map) == 2:
            # Identify fallback by exact body match to orig_ptx (ignoring .entry symbol name)
            def _norm_ptx(txt: str) -> str:
                return _PTX_ENTRY_RE.sub(".visible .entry __SYM__", txt)

            orig_norm = _norm_ptx(orig_ptx)
            pairs = list(host_map.values())
            if _norm_ptx(pairs[0][1]) == orig_norm:
                host_fb_sym, host_fb_ptx = pairs[0]
                host_al_sym, host_al_ptx = pairs[1]
            elif _norm_ptx(pairs[1][1]) == orig_norm:
                host_fb_sym, host_fb_ptx = pairs[1]
                host_al_sym, host_al_ptx = pairs[0]
            else:
                # Fallback heuristic: aligned has more v4_mem_insns / fewer b8_mem_insns
                m0 = _offline_ptx_metrics(pairs[0][1])
                m1 = _offline_ptx_metrics(pairs[1][1])
                if (m0["v4_mem_insns"], -m0["b8_mem_insns"]) >= (
                    m1["v4_mem_insns"],
                    -m1["b8_mem_insns"],
                ):
                    host_al_sym, host_al_ptx = pairs[0]
                    host_fb_sym, host_fb_ptx = pairs[1]
                else:
                    host_al_sym, host_al_ptx = pairs[1]
                    host_fb_sym, host_fb_ptx = pairs[0]
        else:
            host_al_sym, host_al_ptx = _find_entry(host_map, aligned_name)
            host_fb_sym, host_fb_ptx = _find_entry(host_map, fallback_name)

        part_b_bundle[kname] = {
            "device_guard": dev_guard,
            "host_guard": host_guard,
            "variants": {
                "orig": {"symbol": orig_sym, "ptx": orig_ptx},
                "mv_device": {"symbol": dev_sym, "ptx": dev_ptx},
                "mv_host_aligned": {"symbol": host_al_sym, "ptx": host_al_ptx},
                "mv_host_fallback": {"symbol": host_fb_sym, "ptx": host_fb_ptx},
            },
        }

    # --- Part C: Phase 8.2 Live Empirical mover tune (9 kernels x 5 variants = 45 cubins) ---
    unique_paths = list(dict.fromkeys(p for _, p, _ in PART_C_KERNELS))
    file_variants: dict[Path, dict[str, dict[str, tuple[str, str]]]] = {}

    for src_path in unique_paths:
        print(f"[Part C] Compiling 5 tune variants for {src_path.name} ({sm_arch})...", flush=True)
        stem = src_path.stem
        vmap_c: dict[str, dict[str, tuple[str, str]]] = {}

        assume_dir = CACHE_DIR / f"part_c_{stem}_{sm_arch}_native_assume"
        if not list(assume_dir.glob("*.ptx")):
            if assume_dir.exists():
                shutil.rmtree(assume_dir)
            assume_dir.mkdir(parents=True)
            rep = build_verified(
                src_path,
                assume_dir / f"{stem}.s",
                emit="asm",
                opt_level=opt_level,
                cache_dir=CACHE_DIR,
                target_accelerator=sm_arch,
                desugar_comments=True,
            )
            if not rep.ok:
                raise RuntimeError(f"build_verified failed on {src_path}")
        vmap_c["native_assume"] = _split_ptx_modules_by_entry(
            [p.read_text(encoding="utf-8") for p in sorted(assume_dir.glob("*.ptx"))]
        )

        for var_name, unroll_arg in (
            ("lower_auto", "auto"),
            ("lower_unroll_disable", "disable"),
            ("lower_unroll_2", "2"),
            ("lower_unroll_4", "4"),
        ):
            low_ptx = CACHE_DIR / f"part_c_{stem}_{sm_arch}_{var_name}.ptx"
            if not low_ptx.exists():
                lrep = lower_verified(
                    src_path,
                    low_ptx,
                    emit="asm",
                    opt_level=opt_level,
                    cache_dir=CACHE_DIR,
                    target_accelerator=sm_arch,
                    desugar_comments=True,
                    loop_unroll=unroll_arg,
                )
                if not lrep.verification.ok:
                    raise RuntimeError(f"lower_verified failed on {src_path} ({var_name})")
            vmap_c[var_name] = _split_ptx_modules_by_entry([low_ptx.read_text(encoding="utf-8")])

        file_variants[src_path] = vmap_c

    part_c_bundle: dict[str, Any] = {}
    for kname, src_path, fn_sub in PART_C_KERNELS:
        vmap_c = file_variants[src_path]
        variants_payload: dict[str, dict[str, str]] = {}
        offline_ptx: dict[str, dict[str, int]] = {}
        canonical_sym, _ = _find_entry(vmap_c["native_assume"], fn_sub)
        for var_name in DEFAULT_TUNE_VARIANTS:
            by_entry = vmap_c[var_name]
            if canonical_sym in by_entry:
                sym, ptx_text = by_entry[canonical_sym]
            else:
                sym, ptx_text = _find_entry(by_entry, fn_sub)
            variants_payload[var_name] = {"symbol": sym, "ptx": ptx_text}
            offline_ptx[var_name] = _offline_ptx_metrics(ptx_text)
        part_c_bundle[kname] = {
            "variants": variants_payload,
            "offline_ptx": offline_ptx,
        }

    # --- Part D: Ampere/Hopper Swizzle & Ping-Pong Shared Memory ---
    part_d_bundle: dict[str, Any] = {}

    # D.1: max_gpu_flash_attention (off vs assume vs lower_auto)
    fa_path = MAX_DIR / "max_gpu_flash_attention.mojo"
    print(f"[Part D] Verifying & compiling max_gpu_flash_attention ({sm_arch})...", flush=True)
    fa_vrep = verify_file(
        fa_path,
        cache_dir=CACHE_DIR,
        target_accelerator=sm_arch,
        desugar_comments=True,
    )
    if not fa_vrep.ok or fa_vrep.warnings:
        raise RuntimeError(f"max_gpu_flash_attention verify failed: {fa_vrep.format_text()}")
    fa_vmap = _compile_three_variants(
        fa_path,
        "max_flash_attention_causal_gpu",
        cache_prefix="part_d_fa",
        sm_arch=sm_arch,
        opt_level=opt_level,
        desugar_comments=True,
    )
    part_d_bundle["max_gpu_flash_attention"] = {
        "verification": {
            "ok": fa_vrep.ok,
            "proven": fa_vrep.proven_count,
            "failed": fa_vrep.failed_count,
            "axioms": len(fa_vrep.axioms),
            "warnings": len(fa_vrep.warnings),
        },
        "variants": {tag: {"symbol": sym, "ptx": ptx} for tag, (sym, ptx) in fa_vmap.items()},
    }

    # D.2: part_d_ping_pong_swizzle_gpu (self-contained pure-Mojo 2-stage ping-pong + XOR swizzle)
    pp_path = CACHE_DIR / "part_d_ping_pong_swizzle.mojo"
    pp_path.write_text(PART_D_PING_PONG_MOJO, encoding="utf-8")
    print(f"[Part D] Verifying & compiling part_d_ping_pong_swizzle_gpu ({sm_arch})...", flush=True)
    pp_vrep = verify_file(
        pp_path,
        cache_dir=CACHE_DIR,
        target_accelerator=sm_arch,
        desugar_comments=False,
    )
    if not pp_vrep.ok or len(pp_vrep.axioms) > 1 or pp_vrep.warnings:
        raise RuntimeError(
            f"part_d_ping_pong_swizzle_gpu strict verify failed "
            f"(axioms={len(pp_vrep.axioms)}, warnings={len(pp_vrep.warnings)}): "
            f"{pp_vrep.format_text()}"
        )
    pp_vmap = _compile_three_variants(
        pp_path,
        "part_d_ping_pong_swizzle_gpu",
        cache_prefix="part_d_pp",
        sm_arch=sm_arch,
        opt_level=opt_level,
        desugar_comments=False,
    )
    part_d_bundle["part_d_ping_pong_swizzle_gpu"] = {
        "verification": {
            "ok": pp_vrep.ok,
            "proven": pp_vrep.proven_count,
            "failed": pp_vrep.failed_count,
            "axioms": len(pp_vrep.axioms),
            "warnings": len(pp_vrep.warnings),
        },
        "variants": {tag: {"symbol": sym, "ptx": ptx} for tag, (sym, ptx) in pp_vmap.items()},
    }

    bundle = {
        "sm_arch": sm_arch,
        "part_a": part_a_bundle,
        "part_b": part_b_bundle,
        "part_c": part_c_bundle,
        "part_d": part_d_bundle,
    }
    compressed = zlib.compress(json.dumps(bundle).encode("utf-8"), level=9)
    b64_payload = base64.b64encode(compressed).decode("ascii")
    driver_code = _COLAB_DRIVER_TEMPLATE.replace("__PAYLOAD_B64__", repr(b64_payload))
    driver_out.write_text(driver_code, encoding="utf-8")
    return driver_out


def _scan_one_harness_worker(args: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    harness_str, target_arch = args
    harness = Path(harness_str)
    print(f"[Phase 8.3 Audit] Scanning {harness.name} ({target_arch})...", flush=True)
    rep = audit_directory(
        harness,
        target_accelerator=target_arch,
        ptx_scan=True,
        include_imports=True,
        include_suggest=False,
        cache_dir=CACHE_DIR,
    )
    return harness.name, rep.to_dict()


def _tune_one_kernel_worker(args: tuple[str, str, str, str]) -> tuple[str, dict[str, Any]]:
    kname, src_str, gpu_sm, bench_json_str = args
    print(f"[Part C] Running real tune_file(--bench-results) on {kname}...", flush=True)
    rep = tune_file(
        Path(src_str),
        target_accelerator=gpu_sm,
        desugar_comments=True,
        bench_results=Path(bench_json_str),
        max_abs_diff_tol=0.0,
        cache_dir=CACHE_DIR,
    )
    return kname, {
        "ok": rep.ok,
        "selection_mode": rep.selection_mode,
        "bench_backend": rep.bench_backend,
        "verify_passes": rep.verify_passes,
        "recommended": rep.recommended,
        "pareto_frontier": rep.pareto_frontier,
    }


def _run_phase8_3_offline_audit(target_arch: str) -> dict[str, Any]:
    """Reproduce Phase 6A's 5-harness opportunity matrix via Phase 8.3 `audit_file`."""
    per_file: list[dict[str, Any]] = []
    all_opps: list[dict[str, Any]] = []
    totals: dict[str, int] = {
        "kernels_scanned": 0,
        "total_ptx_insns": 0,
        "div_rem_total": 0,
        "div_s64": 0,
        "rem_s64": 0,
        "b8_loads": 0,
        "b8_stores": 0,
        "b8_mem_total": 0,
        "v4_loads": 0,
        "v4_stores": 0,
        "v4_mem_total": 0,
        "nan_guards": 0,
        "branches": 0,
        "barriers": 0,
        "smem_ops": 0,
        "local_mem_insns": 0,
        "spill_bytes_total": 0,
        "stack_bytes_total": 0,
        "skipped_oversized_sidecars_total": 0,
    }

    work = [(str(h), target_arch) for h in PHASE6A_HARNESSES]
    with ProcessPoolExecutor(max_workers=2) as pool:
        scanned = list(pool.map(_scan_one_harness_worker, work))

    for harness_name, d in scanned:
        ps = d.get("ptx_summary", {})
        for key in totals:
            totals[key] += int(ps.get(key, 0) or 0)
        opps = d.get("ptx_opportunities", [])
        all_opps.extend(opps)
        per_file.append(
            {
                "file": harness_name,
                "ptx_summary": ps,
                "top_kernel": opps[0]["kernel_name"] if opps else None,
                "top_score": opps[0]["opportunity_score"] if opps else 0.0,
            }
        )

    all_opps.sort(key=lambda o: float(o.get("opportunity_score", 0.0)), reverse=True)
    for idx, opp in enumerate(all_opps, start=1):
        opp["rank"] = idx

    return {
        "target_accelerator": target_arch,
        "harnesses_scanned": len(PHASE6A_HARNESSES),
        "aggregate_ptx_summary": totals,
        "per_file": per_file,
        "top_10_opportunities": all_opps[:10],
    }


def score_raw_gpu_results(
    raw: dict[str, Any],
    *,
    colab_log: list[dict[str, Any]] | None = None,
    audit_arch: str = "sm_80",
) -> dict[str, Any]:
    """Score raw Colab GPU JSON, run live Phase 8.2 `tune_file`, and Phase 8.3 audit."""
    gpu_sm = str(raw.get("gpu_sm_arch", "sm_75"))
    gpu_name = str(raw.get("gpu", "unknown"))

    # Load prior T4 baselines if present
    p6c_base = (
        json.loads(PHASE6C_BASELINE_PATH.read_text(encoding="utf-8"))
        if PHASE6C_BASELINE_PATH.exists()
        else {}
    )
    p7_base = (
        json.loads(PHASE7_BASELINE_PATH.read_text(encoding="utf-8"))
        if PHASE7_BASELINE_PATH.exists()
        else {}
    )

    # --- Part A: Phase 6C bf16/fp8 vs Tesla T4 sm_75 ---
    part_a_scored: dict[str, Any] = {}
    p6c_kernels_base = p6c_base.get("kernels", {})
    for kname, kdata in raw["part_a_phase6c"].items():
        variants_scored: dict[str, Any] = {}
        for vtag, vinfo in kdata["variants"].items():
            regs = vinfo["ptxas"]["regs"]
            occ = estimate_sm_occupancy_pct(regs, gpu_sm) if regs is not None else None
            variants_scored[vtag] = {
                **vinfo,
                "occupancy_pct": occ,
            }
        t4_k = p6c_kernels_base.get(kname, {}).get("variants", {})
        t4_comp = None
        if t4_k:
            t4_comp = {
                "t4_off_us": t4_k["off"]["median_us"],
                "t4_assume_us": t4_k["assume"]["median_us"],
                "t4_assume_speedup": t4_k["assume"]["speedup_vs_off"],
                "t4_lower_auto_us": t4_k["lower_auto"]["median_us"],
                "t4_lower_auto_speedup": t4_k["lower_auto"]["speedup_vs_off"],
            }
        part_a_scored[kname] = {
            "family": kdata["family"],
            "upstream_ref": kdata["upstream_ref"],
            "variants": variants_scored,
            "t4_sm75_baseline": t4_comp,
        }

    # --- Part B: Phase 8.1 Host-Side Multi-Versioning ---
    part_b_scored: dict[str, Any] = {}
    p7_mv_base = p7_base.get("part_a_multiversion", {})
    host_all_pass = True
    for kname, kdata in raw["part_b_multiversion_host"].items():
        ptxas = kdata["ptxas"]
        regs_orig = ptxas["orig"]["regs"]
        regs_dev = ptxas["mv_device"]["regs"]
        regs_host_al = ptxas["mv_host_aligned"]["regs"]
        regs_host_fb = ptxas["mv_host_fallback"]["regs"]

        def _pct_inc(new_r: int | None, base_r: int | None) -> float:
            if base_r and new_r is not None:
                return round(((new_r - base_r) / base_r) * 100.0, 2)
            return 0.0

        occ = {
            tag: (
                estimate_sm_occupancy_pct(info["regs"], gpu_sm)
                if info["regs"] is not None
                else None
            )
            for tag, info in ptxas.items()
        }

        al_lat = kdata["aligned_4096x4096"]["latency_us"]
        odd_lat = kdata["odd_4096x4095"]["latency_us"]
        al_orig = float(al_lat["orig"])
        al_dev = float(al_lat["mv_device"])
        al_host = float(al_lat["mv_host"])
        odd_orig = float(odd_lat["orig"])
        odd_dev = float(odd_lat["mv_device"])
        odd_host = float(odd_lat["mv_host"])

        al_sp_dev = round(al_orig / al_dev, 3) if al_dev > 0 else 0.0
        al_sp_host = round(al_orig / al_host, 3) if al_host > 0 else 0.0
        odd_oh_dev = round(((odd_dev - odd_orig) / odd_orig) * 100.0, 2) if odd_orig > 0 else 0.0
        odd_oh_host = round(((odd_host - odd_orig) / odd_orig) * 100.0, 2) if odd_orig > 0 else 0.0

        fb_reg_inc = _pct_inc(regs_host_fb, regs_orig)
        spills_host_fb = int(ptxas["mv_host_fallback"].get("spill_bytes") or 0)
        spills_host_al = int(ptxas["mv_host_aligned"].get("spill_bytes") or 0)
        host_diff_al = float(kdata["aligned_4096x4096"]["max_abs_diff_vs_orig"]["mv_host"])
        host_diff_odd = float(kdata["odd_4096x4095"]["max_abs_diff_vs_orig"]["mv_host"])
        host_pass = (
            fb_reg_inc == 0.0
            and spills_host_fb == 0
            and spills_host_al == 0
            and al_sp_host > 1.0
            and odd_oh_host <= 2.0
            and host_diff_al == 0.0
            and host_diff_odd == 0.0
        )
        if not host_pass:
            host_all_pass = False

        t4_mv = p7_mv_base.get(kname)
        t4_mv_summary = None
        if t4_mv:
            t4_mv_summary = {
                "t4_device_aligned_speedup": t4_mv.get("aligned_speedup"),
                "t4_device_odd_overhead_pct": t4_mv.get("odd_overhead_pct"),
                "t4_device_kill_switch_pass": t4_mv.get("kill_switch_pass"),
            }

        part_b_scored[kname] = {
            **kdata,
            "occupancy_pct": occ,
            "reg_increase_pct": {
                "mv_device": _pct_inc(regs_dev, regs_orig),
                "mv_host_aligned": _pct_inc(regs_host_al, regs_orig),
                "mv_host_fallback": fb_reg_inc,
            },
            "aligned_speedup": {"mv_device": al_sp_dev, "mv_host": al_sp_host},
            "odd_overhead_pct": {"mv_device": odd_oh_dev, "mv_host": odd_oh_host},
            "host_dispatch_pass": host_pass,
            "t4_phase7_device_baseline": t4_mv_summary,
        }

    # --- Part C: Phase 8.2 Live Empirical `mover tune --bench-results` ---
    kernel_path_map = {kname: src_path for kname, src_path, _ in PART_C_KERNELS}
    part_c_scored: dict[str, Any] = {}
    empirical_hits_2pct = 0
    static_hits_ptxas_5pct = 0
    static_hits_offline_5pct = 0
    total_c = len(raw["part_c_tune"])
    p7_tune_base = p7_base.get("part_b_tune", {})

    with tempfile.TemporaryDirectory() as td:
        bench_paths: dict[str, Path] = {}
        for kname, kdata in raw["part_c_tune"].items():
            lat: dict[str, float] = kdata["latency_us"]
            # Build real --bench-results JSON envelope for `tune_file`
            bench_variants: dict[str, Any] = {}
            for var_name in DEFAULT_TUNE_VARIANTS:
                ptxas_m = kdata["ptxas"][var_name]
                diff_v = (
                    0.0
                    if var_name == "native_assume"
                    else float(kdata["max_abs_diff_vs_native"][var_name])
                )
                bench_variants[var_name] = {
                    "latency_us": float(lat[var_name]),
                    "max_abs_diff": diff_v,
                    "regs": ptxas_m["regs"],
                    "spill_bytes": int(ptxas_m.get("spill_bytes") or 0),
                    "stack_bytes": int(ptxas_m.get("stack_bytes") or 0),
                }
            bench_payload = {
                "gpu_name": gpu_name,
                "gpu_sm_arch": gpu_sm,
                "variants": bench_variants,
            }
            bench_json_path = Path(td) / f"{kname}_bench.json"
            bench_json_path.write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")
            bench_paths[kname] = bench_json_path

        tune_work = [
            (kname, str(kernel_path_map[kname]), gpu_sm, str(bench_paths[kname]))
            for kname in raw["part_c_tune"]
        ]
        with ProcessPoolExecutor(max_workers=3) as pool:
            tune_reports = dict(pool.map(_tune_one_kernel_worker, tune_work))

        for kname, kdata in raw["part_c_tune"].items():
            lat = kdata["latency_us"]
            winner = min(lat, key=lambda k: lat[k])
            winner_us = lat[winner]
            tune_rep = tune_reports[kname]
            if not tune_rep["ok"] or tune_rep["selection_mode"] != "empirical":
                raise RuntimeError(
                    f"tune_file empirical failed on {kname}: "
                    f"ok={tune_rep['ok']}, mode={tune_rep['selection_mode']}"
                )
            emp_pick = tune_rep["recommended"]
            assert emp_pick is not None
            emp_ratio = lat[emp_pick] / winner_us if winner_us > 0 else 1.0
            emp_within_2 = emp_ratio <= 1.02
            if emp_within_2:
                empirical_hits_2pct += 1

            # Also compute static advisory pick (with ptxas and offline-only) for contrast
            with_ptxas_vars: list[TuneVariantMetrics] = []
            offline_vars: list[TuneVariantMetrics] = []
            for var_name in DEFAULT_TUNE_VARIANTS:
                off_m = kdata["offline_ptx"][var_name]
                ptxas_m = kdata["ptxas"][var_name]
                regs = ptxas_m["regs"]
                occ_v = estimate_sm_occupancy_pct(regs, gpu_sm) if regs is not None else None
                strat = "native_assume" if var_name == "native_assume" else "lower"
                unroll = (
                    None
                    if var_name == "native_assume"
                    else var_name.replace("lower_", "").replace("unroll_", "")
                )
                with_ptxas_vars.append(
                    TuneVariantMetrics(
                        name=var_name,
                        strategy=strat,
                        loop_unroll=unroll,
                        ptx_insns=off_m["ptx_insns"],
                        v4_mem_insns=off_m["v4_mem_insns"],
                        b8_mem_insns=off_m["b8_mem_insns"],
                        div_insns=off_m["div_insns"],
                        branch_insns=off_m["branch_insns"],
                        call_insns=off_m["call_insns"],
                        local_mem_insns=off_m["local_mem_insns"],
                        ptx_reg_decls=off_m["ptx_reg_decls"],
                        regs=regs,
                        spill_bytes=int(ptxas_m.get("spill_bytes") or 0),
                        stack_bytes=int(ptxas_m.get("stack_bytes") or 0),
                        occupancy_pct=occ_v,
                    )
                )
                offline_vars.append(
                    TuneVariantMetrics(
                        name=var_name,
                        strategy=strat,
                        loop_unroll=unroll,
                        ptx_insns=off_m["ptx_insns"],
                        v4_mem_insns=off_m["v4_mem_insns"],
                        b8_mem_insns=off_m["b8_mem_insns"],
                        div_insns=off_m["div_insns"],
                        branch_insns=off_m["branch_insns"],
                        call_insns=off_m["call_insns"],
                        local_mem_insns=off_m["local_mem_insns"],
                        ptx_reg_decls=off_m["ptx_reg_decls"],
                    )
                )

            _, frontier_ptxas, pick_ptxas = rank_tune_variants(with_ptxas_vars)
            _, frontier_off, pick_off = rank_tune_variants(offline_vars)
            assert pick_ptxas is not None and pick_off is not None
            ratio_ptxas = lat[pick_ptxas] / winner_us if winner_us > 0 else 1.0
            ratio_off = lat[pick_off] / winner_us if winner_us > 0 else 1.0
            if ratio_ptxas <= 1.05:
                static_hits_ptxas_5pct += 1
            if ratio_off <= 1.05:
                static_hits_offline_5pct += 1

            t4_t = p7_tune_base.get(kname)
            part_c_scored[kname] = {
                **kdata,
                "empirical_winner": winner,
                "empirical_winner_us": round(winner_us, 3),
                "tune_empirical": {
                    "ok": tune_rep["ok"],
                    "selection_mode": tune_rep["selection_mode"],
                    "bench_backend": tune_rep["bench_backend"],
                    "verify_passes": tune_rep["verify_passes"],
                    "recommended": emp_pick,
                    "recommended_us": round(lat[emp_pick], 3),
                    "ratio_to_optimal": round(emp_ratio, 4),
                    "within_2pct_optimal": emp_within_2,
                    "pareto_frontier": tune_rep["pareto_frontier"],
                },
                "static_advisory_ptxas": {
                    "pick": pick_ptxas,
                    "pick_us": round(lat[pick_ptxas], 3),
                    "ratio_to_optimal": round(ratio_ptxas, 4),
                    "within_5pct_optimal": ratio_ptxas <= 1.05,
                    "pareto_frontier": frontier_ptxas,
                },
                "static_advisory_offline": {
                    "pick": pick_off,
                    "pick_us": round(lat[pick_off], 3),
                    "ratio_to_optimal": round(ratio_off, 4),
                    "within_5pct_optimal": ratio_off <= 1.05,
                    "pareto_frontier": frontier_off,
                },
                "t4_phase7_baseline": (
                    {
                        "t4_winner": t4_t.get("empirical_winner"),
                        "t4_winner_us": t4_t.get("empirical_winner_us"),
                        "t4_static_pick_ptxas": t4_t.get("static_pick_ptxas"),
                        "t4_within_5pct_ptxas": t4_t.get("within_5pct_ptxas"),
                    }
                    if t4_t
                    else None
                ),
            }

    # --- Part D: Ampere/Hopper Swizzle & Ping-Pong Shared Memory ---
    part_d_scored: dict[str, Any] = {}
    for kname, kdata in raw["part_d_swizzle_pingpong"].items():
        variants_d: dict[str, Any] = {}
        for vtag, vinfo in kdata["variants"].items():
            regs = vinfo["ptxas"]["regs"]
            occ_d = estimate_sm_occupancy_pct(regs, gpu_sm) if regs is not None else None
            variants_d[vtag] = {
                **vinfo,
                "occupancy_pct": occ_d,
            }
        part_d_scored[kname] = {
            "verification": kdata["verification"],
            "variants": variants_d,
        }

    # --- Offline Phase 8.3 Audit Reproduction ---
    phase8_3_audit = _run_phase8_3_offline_audit(audit_arch)

    return {
        "gpu": gpu_name,
        "gpu_sm_arch": gpu_sm,
        "compiled_ptx_arch": raw["compiled_ptx_arch"],
        "tool_versions": raw.get("tool_versions", {}),
        "timing_protocol": raw.get("timing_protocol", {}),
        "colab_attempt_log": colab_log or [],
        "summary": {
            "part_b_host_multiversion_all_pass": host_all_pass,
            "part_b_host_passed_count": sum(
                1 for v in part_b_scored.values() if v["host_dispatch_pass"]
            ),
            "part_b_total_count": len(part_b_scored),
            "part_c_empirical_hits_2pct": empirical_hits_2pct,
            "part_c_static_hits_ptxas_5pct": static_hits_ptxas_5pct,
            "part_c_static_hits_offline_5pct": static_hits_offline_5pct,
            "part_c_total_kernels": total_c,
            "phase8_3_kernels_scanned": phase8_3_audit["aggregate_ptx_summary"]["kernels_scanned"],
        },
        "part_a_phase6c": part_a_scored,
        "part_b_multiversion_host": part_b_scored,
        "part_c_tune": part_c_scored,
        "part_d_swizzle_pingpong": part_d_scored,
        "phase8_3_offline_audit": phase8_3_audit,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 8 single-session batched Colab GPU validation runner."
    )
    parser.add_argument(
        "--prepare",
        type=Path,
        default=None,
        help="Compile all 4 parts locally and emit self-contained Colab driver script.",
    )
    parser.add_argument(
        "--arch",
        default="sm_80",
        help="Target SM architecture for local PTX compilation (default: sm_80).",
    )
    parser.add_argument(
        "--score-raw",
        type=Path,
        default=None,
        help="Score raw Colab GPU JSON (or stdout log with PHASE8_GPU_JSON markers).",
    )
    parser.add_argument(
        "--colab-log",
        type=Path,
        default=None,
        help="Optional JSON file containing Colab GPU attempt/fallback log.",
    )
    parser.add_argument(
        "--audit-arch",
        default="sm_80",
        help="Target SM architecture for offline Phase 8.3 audit reproduction (default: sm_80).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_PATH,
        help="Output path for scored auditable JSON.",
    )
    args = parser.parse_args(argv)

    if args.prepare is not None:
        out = prepare_colab_driver(args.prepare, sm_arch=args.arch)
        print(f"Wrote Colab GPU driver: {out} ({out.stat().st_size:,} bytes)")
        return 0

    if args.score_raw is not None:
        text = args.score_raw.read_text(encoding="utf-8")
        if "PHASE8_GPU_JSON_START" in text:
            text = text.split("PHASE8_GPU_JSON_START", 1)[1].split("PHASE8_GPU_JSON_END", 1)[0]
        raw = json.loads(text)
        colab_log = (
            json.loads(args.colab_log.read_text(encoding="utf-8"))
            if args.colab_log and args.colab_log.exists()
            else None
        )
        scored = score_raw_gpu_results(raw, colab_log=colab_log, audit_arch=args.audit_arch)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote scored Phase 8 GPU results: {args.output}")
        print(json.dumps(scored["summary"], indent=2))
        return 0

    parser.error("Specify either --prepare <driver.py> or --score-raw <raw.json>")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
