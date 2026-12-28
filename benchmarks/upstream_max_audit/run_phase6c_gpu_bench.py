"""Phase 6C Batched GPU Benchmark & Offline PTX Runner for Patched Production MAX Kernels.

Evaluates the 5 minimal-diff `# @...` patched production MAX kernels in
`benchmarks/upstream_max_audit/patched/` across 3 compilation modes:
  1. `off` — stock `mojo build -O3` (`# @...` comments ignored)
  2. `assume` — `mover build --comments -O3` (verified `@llvm.assume` / `nnan`/`ninf`)
  3. `lower_auto` — `mover lower --comments -O3` (Phase 2A + Phase 6B verified IR lowering)

Supports:
  - `--ptx-only`: Runs `mover verify --comments --deny-warnings` + 3-way `mover diff --lower`
    + PTX metrics (`count_ptx_instructions` from `scan_opportunities.py`) offline on CPU-only hosts.
  - `--prepare-colab-bundle <dir>`: Pre-compiles `off`, `assume`, and `lower_auto` PTX for all 5
    kernels locally (`sm_75` is forward-compatible on both Colab T4 and L4) and emits a single
    self-contained `colab_phase6c_bench.py` driver that auto-detects the live GPU compute
    capability for `ptxas --verbose --gpu-name=<detected_sm>`, measures interleaved CUDA event
    latencies, and verifies exact NumPy numerical parity.
  - `--json`: Emits machine-parseable JSON for `--ptx-only`.

Usage:
    uv run python benchmarks/upstream_max_audit/run_phase6c_gpu_bench.py --ptx-only --arch sm_75
    uv run python benchmarks/upstream_max_audit/run_phase6c_gpu_bench.py \
        --ptx-only --arch sm_75 --json
    uv run python benchmarks/upstream_max_audit/run_phase6c_gpu_bench.py \
        --prepare-colab-bundle tmp/phase6c_bundle --arch sm_75
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mover.pipeline import build_verified, find_mojo_binary, lower_verified, verify_file

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
PATCHED_DIR = AUDIT_DIR / "patched"
CACHE_DIR = REPO_ROOT / ".mover-cache" / "phase6c_gpu_bench"

_PTX_ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_.$]+)")


@dataclass(frozen=True)
class PatchedKernelSpec:
    name: str
    path: Path
    function: str
    family: str
    upstream_ref: str
    expected_axioms: int


PATCHED_KERNELS: tuple[PatchedKernelSpec, ...] = (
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


@dataclass(frozen=True)
class Phase6CPtxRow:
    name: str
    function: str
    family: str
    upstream_ref: str
    sm_arch: str
    obligations_proven: int
    obligations_failed: int
    obligations_unknown: int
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
    nan_guards_off: int
    nan_guards_assume: int
    nan_guards_lower: int
    branches_off: int
    branches_assume: int
    branches_lower: int
    mem_aligns_upgraded: int
    branches_folded: int
    div_rem_rewrites_applied: int
    noalias_params_added: int


def _load_scanner() -> Any:
    scanner_path = AUDIT_DIR / "scan_opportunities.py"
    spec = importlib.util.spec_from_file_location("scan_opportunities", scanner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {scanner_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scan_opportunities"] = mod
    spec.loader.exec_module(mod)
    return mod


def _split_ptx_modules_by_entry(ptx_texts: list[str]) -> dict[str, tuple[str, str]]:
    """Map each `.entry` symbol to `(exact_entry_symbol, ptx_text)`."""
    by_entry: dict[str, tuple[str, str]] = {}
    for text in ptx_texts:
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
    for prefix_len in (18, 12, 8):
        pref = fn_name[:prefix_len]
        matches = [pair for sym, pair in by_entry.items() if pref in sym]
        if len(matches) == 1:
            return matches[0]
    raise RuntimeError(
        f"Could not find PTX `.entry` matching `{fn_name}` in {sorted(by_entry.keys())}"
    )


def _compile_three_variants(
    spec: PatchedKernelSpec,
    *,
    sm_arch: str,
    opt_level: int,
) -> tuple[dict[str, tuple[str, str]], dict[str, int]]:
    """Compile `off`, `assume`, and `lower_auto` PTX for a single patched kernel."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mojo = find_mojo_binary()
    stem = spec.path.stem
    src_bytes = spec.path.read_bytes()
    src_hash = f"{zlib.crc32(src_bytes) & 0xFFFFFFFF:08x}"
    out: dict[str, tuple[str, str]] = {}

    # 1. Off (stock mojo build -O3)
    off_dir = CACHE_DIR / f"{stem}_{src_hash}_{sm_arch}_O{opt_level}_off"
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
                str(spec.path),
                "-o",
                str(off_dir / f"{stem}.s"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    off_entries = _split_ptx_modules_by_entry(
        [p.read_text(encoding="utf-8") for p in sorted(off_dir.glob("*.ptx"))]
    )
    out["off"] = _match_entry_ptx(off_entries, spec.function)

    # 2. Assume (mover build --comments -O3)
    assume_dir = CACHE_DIR / f"{stem}_{src_hash}_{sm_arch}_O{opt_level}_assume"
    if not list(assume_dir.glob("*.ptx")):
        if assume_dir.exists():
            shutil.rmtree(assume_dir)
        assume_dir.mkdir(parents=True)
        build_verified(
            spec.path,
            assume_dir / f"{stem}.s",
            emit="asm",
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            target_accelerator=sm_arch,
            desugar_comments=True,
        )
    assume_entries = _split_ptx_modules_by_entry(
        [p.read_text(encoding="utf-8") for p in sorted(assume_dir.glob("*.ptx"))]
    )
    out["assume"] = _match_entry_ptx(assume_entries, spec.function)

    # 3. Lower (mover lower --comments -O3)
    low_ptx = CACHE_DIR / f"{stem}_{src_hash}_{sm_arch}_O{opt_level}_lower_auto.ptx"
    stats_path = CACHE_DIR / f"{stem}_{src_hash}_{sm_arch}_O{opt_level}_lower_auto.stats.json"
    if not low_ptx.exists() or not stats_path.exists():
        low_res = lower_verified(
            spec.path,
            low_ptx,
            emit="asm",
            opt_level=opt_level,
            cache_dir=CACHE_DIR,
            target_accelerator=sm_arch,
            desugar_comments=True,
            loop_unroll="auto",
        )
        st = low_res.stats
        lower_stats = {
            "mem_aligns_upgraded": st.mem_aligns_upgraded,
            "branches_folded": st.branches_folded,
            "div_rem_rewrites_applied": st.div_rem_rewrites_applied,
            "noalias_params_added": st.noalias_params_added,
        }
        stats_path.write_text(json.dumps(lower_stats), encoding="utf-8")
    else:
        lower_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    low_entries = _split_ptx_modules_by_entry([low_ptx.read_text(encoding="utf-8")])
    out["lower_auto"] = _match_entry_ptx(low_entries, spec.function)

    return out, lower_stats


def run_ptx_eval(*, sm_arch: str = "sm_75", opt_level: int = 3) -> list[Phase6CPtxRow]:
    """Verify all 5 patched kernels and collect 3-way PTX metrics offline."""
    scanner = _load_scanner()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[Phase6CPtxRow] = []

    for spec in PATCHED_KERNELS:
        vrep = verify_file(
            spec.path,
            cache_dir=CACHE_DIR,
            target_accelerator=sm_arch,
            desugar_comments=True,
        )
        if not vrep.ok or vrep.warnings:
            raise RuntimeError(
                f"Verification failed for {spec.name}: "
                f"proven={vrep.proven_count}, failed={vrep.failed_count}, "
                f"unknown={vrep.unknown_count}, warnings={len(vrep.warnings)}"
            )
        variants, lower_stats = _compile_three_variants(spec, sm_arch=sm_arch, opt_level=opt_level)
        m_off = scanner.count_ptx_instructions(variants["off"][1])
        m_ass = scanner.count_ptx_instructions(variants["assume"][1])
        m_low = scanner.count_ptx_instructions(variants["lower_auto"][1])

        rows.append(
            Phase6CPtxRow(
                name=spec.name,
                function=spec.function,
                family=spec.family,
                upstream_ref=spec.upstream_ref,
                sm_arch=sm_arch,
                obligations_proven=vrep.proven_count,
                obligations_failed=vrep.failed_count,
                obligations_unknown=vrep.unknown_count,
                axioms=len(vrep.axioms),
                warnings=len(vrep.warnings),
                insns_off=m_off.total_ptx_insns,
                insns_assume=m_ass.total_ptx_insns,
                insns_lower=m_low.total_ptx_insns,
                v4_off=m_off.v4_loads + m_off.v4_stores,
                v4_assume=m_ass.v4_loads + m_ass.v4_stores,
                v4_lower=m_low.v4_loads + m_low.v4_stores,
                b8_off=m_off.b8_loads + m_off.b8_stores,
                b8_assume=m_ass.b8_loads + m_ass.b8_stores,
                b8_lower=m_low.b8_loads + m_low.b8_stores,
                divs_off=m_off.div_rem_total,
                divs_assume=m_ass.div_rem_total,
                divs_lower=m_low.div_rem_total,
                nan_guards_off=m_off.nan_guards,
                nan_guards_assume=m_ass.nan_guards,
                nan_guards_lower=m_low.nan_guards,
                branches_off=m_off.branches,
                branches_assume=m_ass.branches,
                branches_lower=m_low.branches,
                mem_aligns_upgraded=lower_stats["mem_aligns_upgraded"],
                branches_folded=lower_stats["branches_folded"],
                div_rem_rewrites_applied=lower_stats["div_rem_rewrites_applied"],
                noalias_params_added=lower_stats["noalias_params_added"],
            )
        )
    return rows


_COLAB_DRIVER_TEMPLATE = r'''#!/usr/bin/env python3
"""Self-contained single-session Colab GPU benchmark driver (Phase 6C, libcuda + ptxas)."""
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
_PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes stack frame")


def _check(res: int, op: str) -> None:
    if res != 0:
        raise RuntimeError(f"CUDA driver error {res} in {op}")


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u32 = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return (u32 >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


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

        # Auto-detect live compute capability via cuDeviceGetAttribute (75=MAJOR, 76=MINOR).
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        rc_maj = lib.cuDeviceGetAttribute(ctypes.byref(major), 75, self.dev)
        rc_min = lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, self.dev)
        if rc_maj == 0 and rc_min == 0 and major.value > 0:
            self.detected_sm = f"sm_{major.value}{minor.value}"
        else:
            self.detected_sm = self._detect_sm_via_smi()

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

    @staticmethod
    def _detect_sm_via_smi() -> str:
        smi = shutil.which("nvidia-smi")
        if smi:
            proc = subprocess.run(
                [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                cap = proc.stdout.strip().splitlines()[0].strip().replace(".", "")
                return f"sm_{cap}"
        return "sm_75"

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
        reps: int = 25,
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


def main() -> None:
    bundle = json.loads(zlib.decompress(base64.b64decode(PAYLOAD_B64)).decode("utf-8"))
    ptx_target_sm = bundle["sm_arch"]
    drv = CudaDriver()
    live_sm = drv.detected_sm
    rng = np.random.default_rng(42)
    results: dict[str, object] = {
        "gpu": drv.gpu_name,
        "ptx_target_sm": ptx_target_sm,
        "detected_gpu_sm": live_sm,
        "kernels": {},
    }

    for kname, kinfo in bundle["kernels"].items():
        variants = kinfo["variants"]
        loaded: dict[str, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        ptxas_stats: dict[str, dict[str, int | None]] = {}
        for tag, vinfo in variants.items():
            ptxas_stats[tag] = ptxas_info(vinfo["ptx"], live_sm)
            loaded[tag] = drv.load_ptx(vinfo["ptx"], vinfo["symbol"])
        fns = {tag: pair[1] for tag, pair in loaded.items()}

        d_allocs: list[ctypes.c_uint64] = []
        parity: dict[str, dict[str, float]] = {}

        if kname == "01_rope_ragged_patched":
            total_tokens, num_batches, num_heads, head_dim = 2048, 8, 32, 128
            x_f32 = rng.standard_normal((total_tokens, num_heads, head_dim)).astype(np.float32)
            x_bf16 = f32_to_bf16_u16(x_f32)
            x_dec = bf16_u16_to_f32(x_bf16)
            angles = rng.uniform(
                -np.pi, np.pi, size=(total_tokens, head_dim // 2)
            ).astype(np.float32)
            freqs = np.empty((total_tokens, head_dim), dtype=np.float32)
            freqs[:, 0::2] = np.cos(angles)
            freqs[:, 1::2] = np.sin(angles)
            row_offsets = np.arange(
                0, total_tokens + 1, total_tokens // num_batches, dtype=np.uint32
            )
            start_pos = (np.arange(num_batches, dtype=np.uint32) * 16).astype(np.uint32)

            # NumPy reference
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
            lat = drv.time_variants(fns, grid, block, args)

            outs: dict[str, np.ndarray] = {}
            for tag, fn in fns.items():
                drv.launch(fn, grid, block, args)
                _check(drv.lib.cuCtxSynchronize(), "cuCtxSynchronize")
                h = np.empty_like(x_bf16)
                drv.copy_to_host(d_out, h)
                outs[tag] = bf16_u16_to_f32(h)
            for tag, arr in outs.items():
                parity[tag] = {
                    "max_abs_diff_vs_off": float(np.max(np.abs(arr - outs["off"]))),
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

            # NumPy reference
            batch_for_row = np.empty(num_rows, dtype=np.int64)
            for b in range(num_batches):
                batch_for_row[int(row_offsets[b]):int(row_offsets[b + 1])] = b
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
            lat = drv.time_variants(fns, grid, block, args)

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
            lat = drv.time_variants(fns, grid, block, args)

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
            x_bf16 = f32_to_bf16_u16(rng.standard_normal((num_rows, row_size)).astype(np.float32))
            x_dec = bf16_u16_to_f32(x_bf16).reshape(num_rows, num_splits, row_size // num_splits)
            ref_max = x_dec.max(axis=-1).reshape(-1)
            scaled_diff = (
                x_dec - ref_max.reshape(num_rows, num_splits, 1)
            ) / np.float32(temp)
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
            lat = drv.time_variants(fns, grid, block, args)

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
            # Per-thread strided max over (4 iters, 256 threads, 4 lanes), top-32 descending.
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
            lat = drv.time_variants(fns, grid, block, args)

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
            raise RuntimeError(f"Unknown kernel: {kname}")

        for dptr in d_allocs:
            drv.free(dptr)
        for mod, _fn in loaded.values():
            _check(drv.lib.cuModuleUnload(mod), "cuModuleUnload")

        off_us = lat["off"]
        variant_summary: dict[str, object] = {}
        for tag in variants:
            variant_summary[tag] = {
                "median_us": round(lat[tag], 3),
                "speedup_vs_off": round(off_us / lat[tag], 4) if lat[tag] > 0 else 0.0,
                "ptxas": ptxas_stats[tag],
                "parity": parity[tag],
            }
        results["kernels"][kname] = {
            "function": kinfo["function"],
            "family": kinfo["family"],
            "upstream_ref": kinfo["upstream_ref"],
            "variants": variant_summary,
        }

    print("BENCH_JSON_START")
    print(json.dumps(results, indent=2))
    print("BENCH_JSON_END")


if __name__ == "__main__":
    main()
'''


def prepare_colab_bundle(out_dir: Path, *, sm_arch: str = "sm_75", opt_level: int = 3) -> Path:
    """Pre-compile `off`/`assume`/`lower_auto` PTX for all 5 kernels and write Colab driver."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kernels_dict: dict[str, object] = {}

    for spec in PATCHED_KERNELS:
        variants, _stats = _compile_three_variants(spec, sm_arch=sm_arch, opt_level=opt_level)
        kernels_dict[spec.name] = {
            "function": spec.function,
            "family": spec.family,
            "upstream_ref": spec.upstream_ref,
            "variants": {
                tag: {"symbol": sym, "ptx": ptx_text} for tag, (sym, ptx_text) in variants.items()
            },
        }

    bundle: dict[str, object] = {"sm_arch": sm_arch, "kernels": kernels_dict}
    payload_b64 = base64.b64encode(
        zlib.compress(json.dumps(bundle).encode("utf-8"), level=9)
    ).decode("ascii")
    driver_script = _COLAB_DRIVER_TEMPLATE.replace("__PAYLOAD_B64__", repr(payload_b64))
    script_path = out_dir / "colab_phase6c_bench.py"
    script_path.write_text(driver_script, encoding="utf-8")
    return script_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 6C offline 3-way PTX evaluator and single-session Colab GPU bundler for "
            "the 5 minimal-diff patched production MAX kernels."
        )
    )
    parser.add_argument(
        "--arch",
        default="sm_75",
        choices=("sm_75", "sm_80", "sm_89"),
        help="Target NVIDIA SM architecture for PTX emission (default: sm_75, T4/L4 compatible).",
    )
    parser.add_argument("-O", "--opt-level", type=int, default=3)
    parser.add_argument(
        "--ptx-only",
        action="store_true",
        help="Run offline verification and 3-way PTX analysis without requiring a GPU.",
    )
    parser.add_argument(
        "--prepare-colab-bundle",
        type=Path,
        default=None,
        help="Pre-compile all PTX variants and write a standalone Colab GPU script into dir.",
    )
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args(argv)

    if args.prepare_colab_bundle is not None:
        script = prepare_colab_bundle(
            args.prepare_colab_bundle, sm_arch=args.arch, opt_level=args.opt_level
        )
        print(f"Wrote single-session Colab GPU benchmark script: {script}")
        return 0

    rows = run_ptx_eval(sm_arch=args.arch, opt_level=args.opt_level)

    if args.as_json:
        print(
            json.dumps(
                {
                    "sm_arch": args.arch,
                    "opt_level": args.opt_level,
                    "ptx_only": True,
                    "kernels": [asdict(r) for r in rows],
                },
                indent=2,
            )
        )
        return 0

    print(
        f"# Phase 6C Patched Production MAX Kernels — 3-Way PTX Summary (`{args.arch}`, "
        f"`-O{args.opt_level}`)\n"
    )
    print(
        "| Kernel | Family | Proven/Axioms | Insns (Off -> Assume -> Lower) "
        "| `v4` (Off -> Assume -> Lower) | `b8` (Off -> Assume -> Lower) "
        "| Divs (Off -> Assume -> Lower) | NaN (Off -> Assume -> Lower) |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| `{r.function}` | {r.family} | {r.obligations_proven} / {r.axioms} | "
            f"{r.insns_off} -> {r.insns_assume} -> {r.insns_lower} | "
            f"{r.v4_off} -> {r.v4_assume} -> {r.v4_lower} | "
            f"{r.b8_off} -> {r.b8_assume} -> {r.b8_lower} | "
            f"{r.divs_off} -> {r.divs_assume} -> {r.divs_lower} | "
            f"{r.nan_guards_off} -> {r.nan_guards_assume} -> {r.nan_guards_lower} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
