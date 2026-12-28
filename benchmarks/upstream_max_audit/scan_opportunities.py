#!/usr/bin/env python3
"""Phase 6A PTX Missed-Opportunity Scanner for Verbatim Production MAX Kernels.

Compiles the 5 verbatim production MAX GPU kernel family harnesses in
`benchmarks/upstream_max_audit/` to both `-g1` NVPTX LLVM IR (`.nvptx.ll`) and
`-O3` NVPTX PTX (`.ptx`), counts missed-optimization instruction patterns in PTX,
probes `mover suggest` / `mover audit` and direct `.nvptx.ll` sidecar analysis,
records IR/prover/`opt-22` friction for Phase 6B, and ranks top Phase 6C targets.

CLI:
    uv run python benchmarks/upstream_max_audit/scan_opportunities.py \
        [--arch sm_75|sm_80|sm_89] [--json] [--output-md <path>] \
        [--no-write-md] [--timeout-ms 5000] [--max-suggest-kernels-per-family 6]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mover.llvm_parser import parse_llvm_ir
from mover.pipeline import find_mojo_binary
from mover.prover import verify_module
from mover.suggest import suggest_contracts_for_module

AUDIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUDIT_DIR.parents[1]
DEFAULT_OUTPUT_MD = AUDIT_DIR / "OPPORTUNITY_MATRIX.md"


@dataclass(frozen=True)
class FamilySpec:
    """Metadata for a verbatim production MAX GPU kernel family harness."""

    family_id: str
    family_name: str
    harness_filename: str
    max_modules: tuple[str, ...]
    serving_shape: str


FAMILY_SPECS: tuple[FamilySpec, ...] = (
    FamilySpec(
        family_id="family_1_kv_cache_flash_attention",
        family_name="Paged/Ragged KV-Cache & FlashAttention",
        harness_filename="01_kv_cache_flash_attention.mojo",
        max_modules=(
            "nn.attention.gpu.mha.flash_attention",
            "nn.kv_cache_gather.kv_cache_gather_rows_ragged",
            "kv_cache.types.PagedKVCacheCollection",
        ),
        serving_shape="bfloat16, nqh=32, nkvh=8/1, head_dim=128, page_size=128/16",
    ),
    FamilySpec(
        family_id="family_2_moe_routing_gather",
        family_name="MoE Top-K Routing, Token Permutation & Gather",
        harness_filename="02_moe_routing_gather.mojo",
        max_modules=(
            "nn.moe.moe_create_indices",
            "nn.moe.moe_finalize",
            "nn.topk_per_row.topk_per_row_gpu",
            "nn.gather_scatter.gather",
        ),
        serving_shape="bfloat16/float32, hidden=4096, top_k=2, num_experts=8",
    ),
    FamilySpec(
        family_id="family_3_quant_dequant_matmul",
        family_name="Quantized Dequantization & Group-Wise MatMul",
        harness_filename="03_quant_dequant_matmul.mojo",
        max_modules=(
            "quantization.qmatmul_gpu.matmul_gpu_qint4",
            "linalg.fp8_quantization.quantize_static_scaled_fp8",
            "linalg.mxfp4_dequant.dequant_mxfp4",
        ),
        serving_shape="bfloat16/uint8/fp8/mxfp4, hidden=4096, group_size=128",
    ),
    FamilySpec(
        family_id="family_4_rmsnorm_softmax",
        family_name="Production RMSNorm & Softmax",
        harness_filename="04_rmsnorm_softmax.mojo",
        max_modules=(
            "nn.normalization.rms_norm_gpu",
            "nn.softmax._softmax_gpu",
        ),
        serving_shape="bfloat16, rows=128, cols=4096",
    ),
    FamilySpec(
        family_id="family_5_rope",
        family_name="Production RoPE & Fused QK-Norm-RoPE",
        harness_filename="05_rope.mojo",
        max_modules=(
            "nn.rope.rope_ragged",
            "nn.head_rms_norm_rope.qk_norm_rope_store",
        ),
        serving_shape="bfloat16/float32, n_q=32, n_kv=8, head_dim=128/64, page_size=128",
    ),
)

# ---------------------------------------------------------------------------
# PTX instruction regexes (applied after stripping comments & predicate prefix)
# ---------------------------------------------------------------------------
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_PREDICATE_PREFIX_RE = re.compile(r"^@!?%p\d+\s+")
_LABEL_RE = re.compile(r"^[A-Za-z0-9_.$]+:\s*$")
_MNEMONIC_START_RE = re.compile(r"^[a-z][a-z0-9_.]*\b")
_PTX_ENTRY_RE = re.compile(r"\.entry\s+([A-Za-z0-9_.$]+)\s*\(")

_DIV_REM_RE = re.compile(r"^(div|rem)\.(s64|u64|s32|u32)\b")
_B8_LOAD_RE = re.compile(
    r"^ld(?!\.(?:[^\s]*\.)?param\b)(?!\.(?:[^\s]*\.)?v[24]\b)(?:\.[a-z0-9_]+)*\.(?:b8|u8|s8)\b"
)
_B8_STORE_RE = re.compile(
    r"^st(?!\.(?:[^\s]*\.)?param\b)(?!\.(?:[^\s]*\.)?v[24]\b)(?:\.[a-z0-9_]+)*\.(?:b8|u8|s8)\b"
)
_V4_LOAD_RE = re.compile(r"^ld(?:\.[a-z0-9_]+)*\.v4(?:\.[a-z0-9_]+)*\b")
_V4_STORE_RE = re.compile(r"^st(?:\.[a-z0-9_]+)*\.v4(?:\.[a-z0-9_]+)*\b")
_NAN_GUARD_SETP_RE = re.compile(
    r"^setp\.(?:nan|num|(?:eq|ne|lt|le|gt|ge)u)(?:\.ftz)?\.(?:f16|bf16|f32|f64|f16x2|bf16x2)\b"
)
_NAN_GUARD_TESTP_RE = re.compile(r"^testp\.(?:finite|infinite|number|notanumber)\.(?:f32|f64)\b")
_NAN_GUARD_MINMAX_RE = re.compile(
    r"^(?:min|max)(?:\.ftz)?\.NaN\.(?:f16|bf16|f32|f64|f16x2|bf16x2)\b"
)
_BRANCH_RE = re.compile(r"^bra(?:\.uni)?\b")
_BARRIER_RE = re.compile(r"^bar(?:rier)?\.sync\b")
_SMEM_OP_RE = re.compile(r"^(?:ld|st|atom)(?:\.[a-z0-9_]+)*\.shared(?:\.[a-z0-9_]+)*\b")

# LLVM IR opt-22 / Phase 6B friction probes
_LLVM_F0X_LITERAL_RE = re.compile(r"\bf0x[0-9A-Fa-f]{8}\b")
_LLVM_INF_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]inf(?![A-Za-z0-9_])")
_LLVM_BFLOAT_HALF_BITCAST_RE = re.compile(r"\bbitcast\b[^\n]*\b(?:bfloat|half)\b")
_LLVM_I128_RE = re.compile(r"\bi128\b")


@dataclass
class PTXMetrics:
    """Missed-optimization and structural instruction counts from PTX."""

    div_s64: int = 0
    rem_s64: int = 0
    div_u64: int = 0
    rem_u64: int = 0
    div_s32: int = 0
    rem_s32: int = 0
    div_u32: int = 0
    rem_u32: int = 0
    div_rem_total: int = 0
    b8_loads: int = 0
    b8_stores: int = 0
    v4_loads: int = 0
    v4_stores: int = 0
    nan_guards: int = 0
    branches: int = 0
    barriers: int = 0
    smem_ops: int = 0
    total_ptx_insns: int = 0

    def add(self, other: PTXMetrics) -> None:
        """Accumulate counts from another `PTXMetrics` instance."""
        self.div_s64 += other.div_s64
        self.rem_s64 += other.rem_s64
        self.div_u64 += other.div_u64
        self.rem_u64 += other.rem_u64
        self.div_s32 += other.div_s32
        self.rem_s32 += other.rem_s32
        self.div_u32 += other.div_u32
        self.rem_u32 += other.rem_u32
        self.div_rem_total += other.div_rem_total
        self.b8_loads += other.b8_loads
        self.b8_stores += other.b8_stores
        self.v4_loads += other.v4_loads
        self.v4_stores += other.v4_stores
        self.nan_guards += other.nan_guards
        self.branches += other.branches
        self.barriers += other.barriers
        self.smem_ops += other.smem_ops
        self.total_ptx_insns += other.total_ptx_insns


def count_ptx_instructions(ptx_text: str) -> PTXMetrics:
    """Count PTX instructions and missed-optimization patterns accurately.

    Strips block/line comments, ignores directives/labels/braces, strips
    optional predicate prefixes (`@%p1` / `@!%p2`), and excludes `.param`
    from `b8_loads`/`b8_stores` so kernel argument loads like `ld.param.b8`
    are not miscounted as unaligned byte memory operations.
    """
    cleaned = _BLOCK_COMMENT_RE.sub("", ptx_text)
    metrics = PTXMetrics()

    for raw_line in cleaned.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith(".") or line in ("{", "}", "(", ")", ");"):
            continue
        if _LABEL_RE.match(line):
            continue
        # Strip optional predicate prefix: @%p0 / @!%p12
        stmt = _PREDICATE_PREFIX_RE.sub("", line).strip()
        if not stmt or stmt.startswith(".") or stmt in ("{", "}", "(", ")", ");"):
            continue
        # Must look like a PTX instruction (mnemonic followed by operands or ';')
        if not _MNEMONIC_START_RE.match(stmt):
            continue
        if ";" not in stmt and not stmt.startswith("bra"):
            # Skip multi-line directive continuations or non-instruction tokens
            continue

        metrics.total_ptx_insns += 1

        div_match = _DIV_REM_RE.match(stmt)
        if div_match is not None:
            op, ty = div_match.group(1), div_match.group(2)
            attr = f"{op}_{ty}"
            setattr(metrics, attr, getattr(metrics, attr) + 1)
            metrics.div_rem_total += 1

        if _B8_LOAD_RE.match(stmt):
            metrics.b8_loads += 1
        if _B8_STORE_RE.match(stmt):
            metrics.b8_stores += 1
        if _V4_LOAD_RE.match(stmt):
            metrics.v4_loads += 1
        if _V4_STORE_RE.match(stmt):
            metrics.v4_stores += 1
        if (
            _NAN_GUARD_SETP_RE.match(stmt)
            or _NAN_GUARD_TESTP_RE.match(stmt)
            or _NAN_GUARD_MINMAX_RE.match(stmt)
        ):
            metrics.nan_guards += 1
        if _BRANCH_RE.match(stmt):
            metrics.branches += 1
        if _BARRIER_RE.match(stmt):
            metrics.barriers += 1
        if _SMEM_OP_RE.match(stmt):
            metrics.smem_ops += 1

    return metrics


def extract_ptx_entry_name(ptx_text: str, fallback: str) -> str:
    """Return the first `.entry <name>` symbol in a PTX sidecar."""
    match = _PTX_ENTRY_RE.search(ptx_text)
    return match.group(1) if match else fallback


def compute_opportunity_score(
    metrics: PTXMetrics,
    suggestions: list[dict[str, Any]] | None = None,
) -> tuple[float, list[str]]:
    """Compute a transparent, reproducible missed-optimization score and tags."""
    score = (
        metrics.div_s64 * 12.0
        + metrics.rem_s64 * 12.0
        + (metrics.div_u64 + metrics.rem_u64) * 8.0
        + (metrics.div_s32 + metrics.rem_s32) * 6.0
        + (metrics.div_u32 + metrics.rem_u32) * 4.0
        + (metrics.b8_loads + metrics.b8_stores) * 5.0
        + metrics.nan_guards * 2.0
        + min(metrics.branches, 200) * 0.25
        + min(metrics.smem_ops, 200) * 0.1
        + metrics.barriers * 1.5
    )

    tags: list[str] = []
    if metrics.div_s64 + metrics.rem_s64 > 0:
        tags.append("div_rem_s64")
    elif metrics.div_rem_total > 0:
        tags.append("div_rem_32_or_u64")
    if metrics.b8_loads + metrics.b8_stores > 0:
        tags.append("b8_mem_widening")
    if metrics.nan_guards >= 4:
        tags.append("nan_guard_fast_math")
    if metrics.smem_ops >= 8 and metrics.barriers >= 1:
        tags.append("smem_bank_or_race")

    if suggestions:
        high = sum(1 for s in suggestions if s.get("impact") == "high")
        med = sum(1 for s in suggestions if s.get("impact") == "medium")
        low = sum(1 for s in suggestions if s.get("impact") == "low")
        score += high * 15.0 + med * 8.0 + low * 3.0
        if high > 0:
            tags.append("mover_suggest_high")
        elif med > 0:
            tags.append("mover_suggest_medium")

    return round(score, 2), tags


@dataclass
class KernelReport:
    """Per-kernel scan results combining PTX metrics and optional IR/suggest."""

    family_id: str
    kernel_name: str
    ptx_filename: str
    ll_filename: str | None
    ptx_bytes: int
    ll_bytes: int
    ptx_metrics: PTXMetrics
    opportunity_score: float = 0.0
    opportunity_tags: list[str] = field(default_factory=list)
    suggest_analyzed: bool = False
    suggest_count: int = 0
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    already_proven_summary: dict[str, int] = field(default_factory=dict)
    ir_opt22_issues: list[str] = field(default_factory=list)
    ir_prover_error: str | None = None


MAX_SIDECAR_IR_BYTES = 500_000
CLI_PROBE_TIMEOUT_SECONDS = 25.0
SIDECAR_WALL_TIMEOUT_SECONDS = 8.0


def _analyze_sidecar_in_process(ll_path: Path, timeout_ms: int) -> dict[str, Any]:
    """Run parse_llvm_ir -> verify_module -> suggest_contracts_for_module on one `.nvptx.ll`."""
    ir_text = ll_path.read_text(encoding="utf-8", errors="ignore")
    vir = parse_llvm_ir(ir_text, target_source=None)
    v_rep = verify_module(vir, timeout_ms=timeout_ms, collect_facts=True)
    s_rep = suggest_contracts_for_module(
        vir,
        source_file=str(ll_path.name),
        timeout_ms=timeout_ms,
        report=v_rep,
    )
    return s_rep.to_dict()


def _analyze_sidecar_ll_bounded(
    ll_path: Path,
    *,
    timeout_ms: int,
    wall_timeout_s: float = SIDECAR_WALL_TIMEOUT_SECONDS,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Analyze a `.nvptx.ll` sidecar in an isolated child process with a hard wall timeout.

    Returns `(suggest_dict, error_message, timed_out)`.
    """
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_analyze-sidecar",
        str(ll_path),
        "--timeout-ms",
        str(timeout_ms),
    ]
    try:
        proc = _run_cmd(cmd, REPO_ROOT, timeout=wall_timeout_s)
    except subprocess.TimeoutExpired:
        return (
            None,
            f"Z3/suggest wall-clock timeout exceeded ({wall_timeout_s:.0f}s)",
            True,
        )
    if proc.returncode != 0:
        err_lines = (proc.stderr or proc.stdout).strip().splitlines()
        msg = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
        return None, msg, False
    try:
        return json.loads(proc.stdout), None, False
    except json.JSONDecodeError as exc:
        return None, f"JSONDecodeError: {exc}", False


def _run_cmd(
    cmd: list[str],
    cwd: Path,
    *,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _match_sidecar_ll(
    ptx_path: Path,
    harness_stem: str,
    ll_by_slug: dict[str, Path],
) -> Path | None:
    """Match `<stem>_<slug>.ptx` to `<stem>_<slug>.nvptx.ll` (or `.ll`)."""
    prefix = f"{harness_stem}_"
    stem = ptx_path.stem
    slug = stem[len(prefix) :] if stem.startswith(prefix) else stem
    if slug in ll_by_slug:
        return ll_by_slug[slug]
    # Fallback: match by shared prefix (hashes can occasionally differ between -g1 and -O3)
    base = slug.rsplit("_", 1)[0] if "_" in slug else slug
    for ll_slug, ll_path in ll_by_slug.items():
        if ll_slug.startswith(base):
            return ll_path
    return None


def _probe_ir_compat(ir_text: str) -> dict[str, int]:
    """Detect LLVM 22 `opt-22` / Phase 6B IR compatibility patterns."""
    return {
        "f0x_hex_float_literals": len(_LLVM_F0X_LITERAL_RE.findall(ir_text)),
        "bare_inf_literals": len(_LLVM_INF_LITERAL_RE.findall(ir_text)),
        "bf16_fp16_bitcasts": len(_LLVM_BFLOAT_HALF_BITCAST_RE.findall(ir_text)),
        "i128_occurrences": len(_LLVM_I128_RE.findall(ir_text)),
    }


def _probe_cli_suggest_and_audit(
    harness_path: Path,
    arch: str,
    timeout_ms: int,
    ptx_kernel_count: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Run CLI `mover suggest --json` and `mover audit --json`, recording friction."""
    friction: list[dict[str, Any]] = []
    probe_timeout_ms = min(timeout_ms, 1500)

    suggest_cmd = [
        sys.executable,
        "-m",
        "mover.cli",
        "suggest",
        "--json",
        "--target-accelerator",
        arch,
        "--timeout-ms",
        str(probe_timeout_ms),
        str(harness_path),
    ]
    suggest_cli: dict[str, Any] = {}
    try:
        s_proc = _run_cmd(suggest_cmd, REPO_ROOT, timeout=CLI_PROBE_TIMEOUT_SECONDS)
        suggest_cli["returncode"] = s_proc.returncode
        if s_proc.returncode == 0:
            try:
                payload = json.loads(s_proc.stdout)
                scanned = int(payload.get("functions_scanned", 0))
                suggest_cli["functions_scanned"] = scanned
                suggest_cli["suggestions_count"] = len(payload.get("suggestions", []))
                if scanned < ptx_kernel_count:
                    friction.append(
                        {
                            "kind": "cli_suggest_imported_gpu_kernels_filtered",
                            "harness": harness_path.name,
                            "detail": (
                                f"CLI `mover suggest` scanned {scanned} function(s) vs "
                                f"{ptx_kernel_count} emitted GPU PTX kernels because imported "
                                "MAX `.nvptx.ll` sidecars have `!DIFile` pointing to "
                                "`max/kernels/src/...` rather than the harness path; direct "
                                "`.nvptx.ll` analysis with `target_source=None` is required."
                            ),
                        }
                    )
            except json.JSONDecodeError as exc:
                suggest_cli["error"] = f"invalid JSON: {exc}"
                friction.append(
                    {
                        "kind": "cli_suggest_json_error",
                        "harness": harness_path.name,
                        "detail": str(exc),
                    }
                )
        else:
            err_line = (s_proc.stderr or s_proc.stdout).strip().splitlines()[-1:]
            msg = err_line[0] if err_line else f"exit code {s_proc.returncode}"
            suggest_cli["error"] = msg
            friction.append(
                {
                    "kind": "cli_suggest_failure",
                    "harness": harness_path.name,
                    "detail": msg,
                }
            )
    except subprocess.TimeoutExpired:
        suggest_cli = {
            "returncode": -1,
            "error": f"timed out after {CLI_PROBE_TIMEOUT_SECONDS:.0f}s",
        }
        friction.append(
            {
                "kind": "cli_suggest_timeout",
                "harness": harness_path.name,
                "detail": (
                    f"CLI `mover suggest` exceeded {CLI_PROBE_TIMEOUT_SECONDS:.0f}s "
                    "on multi-kernel verbatim MAX harness."
                ),
            }
        )

    audit_cmd = [
        sys.executable,
        "-m",
        "mover.cli",
        "audit",
        "--json",
        "--no-cache",
        "--no-suggest",
        "--target-accelerator",
        arch,
        "--timeout-ms",
        str(probe_timeout_ms),
        str(harness_path),
    ]
    audit_cli: dict[str, Any] = {}
    try:
        a_proc = _run_cmd(audit_cmd, REPO_ROOT, timeout=CLI_PROBE_TIMEOUT_SECONDS)
        audit_cli["returncode"] = a_proc.returncode
        try:
            a_payload = json.loads(a_proc.stdout)
            audit_cli["ok"] = a_payload.get("ok", False)
            audit_cli["files_errored"] = a_payload.get("files_errored", 0)
            audit_cli["functions_checked"] = a_payload.get("functions_checked", 0)
            files = a_payload.get("files", [])
            if files and files[0].get("error"):
                audit_cli["error"] = files[0]["error"]
                friction.append(
                    {
                        "kind": "cli_audit_error",
                        "harness": harness_path.name,
                        "detail": str(files[0]["error"]),
                    }
                )
        except json.JSONDecodeError:
            err_lines = (a_proc.stderr or a_proc.stdout).strip().splitlines()
            msg = err_lines[-1] if err_lines else f"exit code {a_proc.returncode}"
            audit_cli["error"] = msg
            friction.append(
                {
                    "kind": "cli_audit_crash",
                    "harness": harness_path.name,
                    "detail": msg,
                }
            )
    except subprocess.TimeoutExpired:
        audit_cli = {
            "returncode": -1,
            "error": f"timed out after {CLI_PROBE_TIMEOUT_SECONDS:.0f}s",
        }
        friction.append(
            {
                "kind": "cli_audit_timeout",
                "harness": harness_path.name,
                "detail": (
                    f"CLI `mover audit` exceeded {CLI_PROBE_TIMEOUT_SECONDS:.0f}s "
                    "on multi-kernel verbatim MAX harness."
                ),
            }
        )

    return suggest_cli, audit_cli, friction


def scan_family(
    spec: FamilySpec,
    *,
    arch: str,
    mojo_bin: Path,
    timeout_ms: int,
    max_suggest_kernels: int,
    run_cli_probes: bool = True,
) -> tuple[dict[str, Any], list[KernelReport], list[dict[str, Any]]]:
    """Compile and scan a single verbatim production MAX kernel family."""
    harness_path = AUDIT_DIR / spec.harness_filename
    if not harness_path.is_file():
        raise FileNotFoundError(f"Missing harness: {harness_path}")

    friction: list[dict[str, Any]] = []
    kernel_reports: list[KernelReport] = []
    family_totals = PTXMetrics()

    with tempfile.TemporaryDirectory(prefix=f"mover_6a_{spec.family_id}_") as td:
        td_path = Path(td)
        ll_out = td_path / f"{harness_path.stem}.ll"
        s_out = td_path / f"{harness_path.stem}.s"

        llvm_cmd = [
            str(mojo_bin),
            "build",
            "--emit",
            "llvm",
            "-g1",
            "--target-accelerator",
            arch,
            str(harness_path),
            "-o",
            str(ll_out),
        ]
        asm_cmd = [
            str(mojo_bin),
            "build",
            "-O3",
            "--emit",
            "asm",
            "--target-accelerator",
            arch,
            str(harness_path),
            "-o",
            str(s_out),
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_llvm = pool.submit(_run_cmd, llvm_cmd, REPO_ROOT)
            f_asm = pool.submit(_run_cmd, asm_cmd, REPO_ROOT)
            llvm_proc = f_llvm.result()
            asm_proc = f_asm.result()

        if llvm_proc.returncode != 0:
            raise RuntimeError(
                f"LLVM compile failed for {harness_path.name} (rc={llvm_proc.returncode}): "
                f"{llvm_proc.stderr[-800:]}"
            )
        if asm_proc.returncode != 0:
            raise RuntimeError(
                f"ASM/PTX compile failed for {harness_path.name} (rc={asm_proc.returncode}): "
                f"{asm_proc.stderr[-800:]}"
            )

        ll_sidecars = sorted(p for p in td_path.glob(f"{harness_path.stem}_*.ll") if p != ll_out)
        ptx_sidecars = sorted(td_path.glob(f"{harness_path.stem}_*.ptx"))

        # Map `.nvptx.ll` sidecars by slug (strip `<stem>_` and `.nvptx`)
        ll_by_slug: dict[str, Path] = {}
        nvptx_verified_count = 0
        opt22_f0x_kernels: list[str] = []
        opt22_inf_kernels: list[str] = []
        bf16_bitcast_kernels = 0
        i128_kernels = 0

        for ll_path in ll_sidecars:
            ir_text = ll_path.read_text(encoding="utf-8", errors="ignore")
            if "nvptx64-nvidia-cuda" in ir_text[:4096]:
                nvptx_verified_count += 1
            slug = ll_path.name.removeprefix(f"{harness_path.stem}_")
            slug = slug.removesuffix(".nvptx.ll").removesuffix(".ll")
            ll_by_slug[slug] = ll_path

            compat = _probe_ir_compat(ir_text)
            if compat["f0x_hex_float_literals"] > 0:
                opt22_f0x_kernels.append(f"{slug} ({compat['f0x_hex_float_literals']}x f0x)")
            if compat["bare_inf_literals"] > 0:
                opt22_inf_kernels.append(f"{slug} ({compat['bare_inf_literals']}x +/-inf)")
            if compat["bf16_fp16_bitcasts"] > 0:
                bf16_bitcast_kernels += 1
            if compat["i128_occurrences"] > 0:
                i128_kernels += 1

        if opt22_f0x_kernels:
            friction.append(
                {
                    "kind": "opt22_f0x_hex_float_literal",
                    "harness": harness_path.name,
                    "count": len(opt22_f0x_kernels),
                    "detail": (
                        "Mojo's bundled LLVM emits LLVM 23 `f0x<8-hex>` float literals "
                        "rejected by `opt-22`/`llc-22`; examples: "
                        + ", ".join(opt22_f0x_kernels[:4])
                    ),
                }
            )
        if opt22_inf_kernels:
            friction.append(
                {
                    "kind": "opt22_bare_inf_literal",
                    "harness": harness_path.name,
                    "count": len(opt22_inf_kernels),
                    "detail": (
                        "Modular LLVM emits bare `-inf`/`+inf` float literals rejected "
                        "by `opt-22` until normalized; examples: "
                        + ", ".join(opt22_inf_kernels[:4])
                    ),
                }
            )
        if bf16_bitcast_kernels > 0 or i128_kernels > 0:
            friction.append(
                {
                    "kind": "phase6b_ir_patterns_observed",
                    "harness": harness_path.name,
                    "detail": (
                        f"Observed {bf16_bitcast_kernels}/{len(ll_sidecars)} kernels with "
                        f"bf16/fp16 bitcasts and {i128_kernels}/{len(ll_sidecars)} with "
                        f"`i128` vector/packed types."
                    ),
                }
            )

        # Parse every PTX sidecar
        matched_ll_map: dict[str, Path | None] = {}
        for ptx_path in ptx_sidecars:
            ptx_text = ptx_path.read_text(encoding="utf-8", errors="ignore")
            metrics = count_ptx_instructions(ptx_text)
            family_totals.add(metrics)

            entry_name = extract_ptx_entry_name(ptx_text, ptx_path.stem)
            ll_match = _match_sidecar_ll(ptx_path, harness_path.stem, ll_by_slug)
            matched_ll_map[ptx_path.name] = ll_match

            ir_issues: list[str] = []
            ll_bytes = 0
            if ll_match is not None and ll_match.is_file():
                ll_bytes = ll_match.stat().st_size
                ir_text = ll_match.read_text(encoding="utf-8", errors="ignore")
                compat = _probe_ir_compat(ir_text)
                if compat["f0x_hex_float_literals"] > 0:
                    ir_issues.append(f"f0x_hex_float({compat['f0x_hex_float_literals']})")
                if compat["bare_inf_literals"] > 0:
                    ir_issues.append(f"bare_inf({compat['bare_inf_literals']})")

            score, tags = compute_opportunity_score(metrics)
            kernel_reports.append(
                KernelReport(
                    family_id=spec.family_id,
                    kernel_name=entry_name,
                    ptx_filename=ptx_path.name,
                    ll_filename=ll_match.name if ll_match else None,
                    ptx_bytes=ptx_path.stat().st_size,
                    ll_bytes=ll_bytes,
                    ptx_metrics=metrics,
                    opportunity_score=score,
                    opportunity_tags=tags,
                    ir_opt22_issues=ir_issues,
                )
            )

        # Direct `.nvptx.ll` sidecar analysis via `parse_llvm_ir(..., target_source=None)`
        # on top-N diverse kernels within the Z3 IR size budget
        ordered_candidates = sorted(
            kernel_reports,
            key=lambda k: (k.opportunity_score, k.ptx_metrics.total_ptx_insns),
            reverse=True,
        )
        oversized_skipped: list[str] = []
        eligible: list[KernelReport] = []
        for krep in ordered_candidates:
            if krep.ll_bytes > MAX_SIDECAR_IR_BYTES:
                oversized_skipped.append(f"{krep.kernel_name} ({krep.ll_bytes:,} B)")
                continue
            eligible.append(krep)

        if oversized_skipped:
            friction.append(
                {
                    "kind": "sidecar_ir_exceeds_z3_size_budget",
                    "harness": harness_path.name,
                    "count": len(oversized_skipped),
                    "detail": (
                        f"Skipped direct Z3 sidecar analysis for {len(oversized_skipped)} "
                        f"kernel(s) exceeding {MAX_SIDECAR_IR_BYTES:,} B unoptimized IR: "
                        + ", ".join(oversized_skipped[:4])
                    ),
                }
            )

        # Diversify by kernel prefix (first 3 underscore-separated tokens) first
        ranked_for_suggest: list[KernelReport] = []
        seen_prefixes: set[str] = set()
        for krep in eligible:
            if len(ranked_for_suggest) >= max_suggest_kernels:
                break
            prefix = "_".join(krep.kernel_name.split("_")[:3])
            if prefix not in seen_prefixes:
                ranked_for_suggest.append(krep)
                seen_prefixes.add(prefix)
        for krep in eligible:
            if len(ranked_for_suggest) >= max_suggest_kernels:
                break
            if krep not in ranked_for_suggest:
                ranked_for_suggest.append(krep)

        sidecar_timeout_ms = min(timeout_ms, 1000)
        jobs: list[tuple[KernelReport, Path]] = []
        for krep in ranked_for_suggest:
            ll_path = matched_ll_map.get(krep.ptx_filename)
            if ll_path is not None and ll_path.is_file():
                jobs.append((krep, ll_path))

        if jobs:
            with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
                futures = [
                    (
                        krep,
                        pool.submit(
                            _analyze_sidecar_ll_bounded,
                            ll_path,
                            timeout_ms=sidecar_timeout_ms,
                            wall_timeout_s=SIDECAR_WALL_TIMEOUT_SECONDS,
                        ),
                    )
                    for krep, ll_path in jobs
                ]
                for krep, fut in futures:
                    s_dict, err_msg, timed_out = fut.result()
                    if s_dict is not None:
                        krep.suggest_analyzed = True
                        krep.suggestions = list(s_dict.get("suggestions", []))
                        krep.suggest_count = len(krep.suggestions)
                        krep.already_proven_summary = dict(s_dict.get("already_proven_summary", {}))
                        krep.opportunity_score, krep.opportunity_tags = compute_opportunity_score(
                            krep.ptx_metrics, krep.suggestions
                        )
                    elif err_msg is not None:
                        krep.ir_prover_error = err_msg
                        friction.append(
                            {
                                "kind": (
                                    "sidecar_z3_wall_timeout"
                                    if timed_out
                                    else "sidecar_ir_prover_exception"
                                ),
                                "harness": harness_path.name,
                                "kernel": krep.kernel_name,
                                "detail": err_msg,
                            }
                        )

    suggest_cli: dict[str, Any] = {}
    audit_cli: dict[str, Any] = {}
    if run_cli_probes:
        suggest_cli, audit_cli, cli_friction = _probe_cli_suggest_and_audit(
            harness_path,
            arch=arch,
            timeout_ms=timeout_ms,
            ptx_kernel_count=len(ptx_sidecars),
        )
        friction.extend(cli_friction)

    kernel_reports.sort(
        key=lambda k: (k.opportunity_score, k.ptx_metrics.total_ptx_insns),
        reverse=True,
    )

    total_suggestions = sum(k.suggest_count for k in kernel_reports)
    family_score = (
        round(
            sum(k.opportunity_score for k in kernel_reports[:5])
            / max(1, min(len(kernel_reports), 5)),
            2,
        )
        if kernel_reports
        else 0.0
    )

    family_summary: dict[str, Any] = {
        "family_id": spec.family_id,
        "family_name": spec.family_name,
        "harness": str(harness_path.relative_to(REPO_ROOT)),
        "max_modules": list(spec.max_modules),
        "serving_shape": spec.serving_shape,
        "nvptx_ll_count": len(ll_sidecars),
        "nvptx_triple_verified_count": nvptx_verified_count,
        "ptx_kernel_count": len(ptx_sidecars),
        "ptx_totals": asdict(family_totals),
        "mean_top5_opportunity_score": family_score,
        "sidecar_suggestions_total": total_suggestions,
        "cli_suggest_probe": suggest_cli,
        "cli_audit_probe": audit_cli,
        "kernels": [
            {
                "kernel_name": k.kernel_name,
                "ptx_filename": k.ptx_filename,
                "ll_filename": k.ll_filename,
                "ptx_bytes": k.ptx_bytes,
                "ll_bytes": k.ll_bytes,
                "ptx_metrics": asdict(k.ptx_metrics),
                "opportunity_score": k.opportunity_score,
                "opportunity_tags": k.opportunity_tags,
                "suggest_analyzed": k.suggest_analyzed,
                "suggest_count": k.suggest_count,
                "suggestions": k.suggestions,
                "already_proven_summary": k.already_proven_summary,
                "ir_opt22_issues": k.ir_opt22_issues,
                "ir_prover_error": k.ir_prover_error,
            }
            for k in kernel_reports
        ],
    }
    return family_summary, kernel_reports, friction


def _select_top_opportunities(
    all_kernels: list[KernelReport],
    family_names: dict[str, str],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Rank top concrete Phase 6C targets (diversified across families)."""
    ordered = sorted(
        all_kernels,
        key=lambda k: (k.opportunity_score, k.ptx_metrics.total_ptx_insns),
        reverse=True,
    )
    selected: list[KernelReport] = []
    seen_families: dict[str, int] = {}

    # First pass: at most 1 top kernel per family so all major families are represented
    for k in ordered:
        if len(selected) >= limit:
            break
        if seen_families.get(k.family_id, 0) >= 1:
            continue
        selected.append(k)
        seen_families[k.family_id] = 1

    # Second pass: fill remaining slots if needed
    for k in ordered:
        if len(selected) >= limit:
            break
        if k not in selected:
            selected.append(k)

    results: list[dict[str, Any]] = []
    for rank, k in enumerate(selected, start=1):
        m = k.ptx_metrics
        rationale_parts: list[str] = []
        if m.div_s64 + m.rem_s64 > 0:
            rationale_parts.append(
                f"{m.div_s64} `div.s64` + {m.rem_s64} `rem.s64` "
                "(non-negative index contracts -> shift/udiv)"
            )
        elif m.div_rem_total > 0:
            rationale_parts.append(
                f"{m.div_rem_total} integer div/rem ops (strength-reduction candidate)"
            )
        if m.b8_loads + m.b8_stores > 0:
            rationale_parts.append(
                f"{m.b8_loads} `b8` loads + {m.b8_stores} `b8` stores "
                "(alignment/vector-widening candidate)"
            )
        if m.nan_guards > 0:
            rationale_parts.append(
                f"{m.nan_guards} NaN/inf-guard `setp`/`testp`/`min.NaN`/`max.NaN` ops "
                "(`requires_isfinite` -> `nnan`/`ninf`)"
            )
        if m.smem_ops > 0 and m.barriers > 0:
            rationale_parts.append(
                f"{m.smem_ops} shared-mem ops + {m.barriers} barriers "
                "(bank-conflict/race-freedom surface)"
            )
        if k.suggest_count > 0:
            rationale_parts.append(
                f"{k.suggest_count} direct `mover suggest` contract recommendation(s)"
            )

        results.append(
            {
                "rank": rank,
                "family_id": k.family_id,
                "family_name": family_names[k.family_id],
                "kernel_name": k.kernel_name,
                "opportunity_score": k.opportunity_score,
                "opportunity_tags": k.opportunity_tags,
                "ptx_metrics": asdict(m),
                "suggest_count": k.suggest_count,
                "top_suggestions": [
                    {
                        "category": s.get("category"),
                        "impact": s.get("impact"),
                        "contract_comment": s.get("contract_comment"),
                        "reason": s.get("reason"),
                    }
                    for s in k.suggestions[:3]
                ],
                "rationale": "; ".join(rationale_parts)
                if rationale_parts
                else "High PTX instruction density",
            }
        )
    return results


def render_opportunity_matrix_md(report: dict[str, Any]) -> str:
    """Render a concise, readable Markdown Production Opportunity Matrix."""
    lines: list[str] = [
        "# Phase 6A — Verbatim Production MAX GPU Kernel Opportunity Matrix",
        "",
        f"- **Target architecture:** `{report['arch']}`",
        f"- **Mojo/MAX toolchain:** `{report['mojo_version']}`",
        f"- **Kernel families scanned:** `{len(report['families'])}`",
        f"- **Total NVPTX `.nvptx.ll` kernels emitted:** `{report['totals']['nvptx_ll_count']}`",
        f"- **Total `-O3` `.ptx` kernels scanned:** `{report['totals']['ptx_kernel_count']}`",
        f"- **Total PTX instructions scanned:** `{report['totals']['total_ptx_insns']:,}`",
        "",
        "## 1. Family-Level PTX Opportunity Summary",
        "",
        (
            "| Family | Harness | Kernels (PTX) | Total PTX Insns | `div/rem` (`s64`) "
            "| `b8` ld/st | `v4` ld/st | NaN Guards | Branches | Barriers "
            "| Shared Ops | Sidecar Suggests |"
        ),
        (
            "| :--- | :--- | :---: | ---: | :---: | :---: | :---: "
            "| ---: | ---: | ---: | ---: | :---: |"
        ),
    ]

    for fam in report["families"]:
        t = fam["ptx_totals"]
        s64_dr = t["div_s64"] + t["rem_s64"]
        b8_total = t["b8_loads"] + t["b8_stores"]
        v4_total = t["v4_loads"] + t["v4_stores"]
        lines.append(
            f"| {fam['family_name']} | `{Path(fam['harness']).name}` | "
            f"{fam['ptx_kernel_count']} | {t['total_ptx_insns']:,} | "
            f"{t['div_rem_total']} ({s64_dr}) | {b8_total} | {v4_total} | "
            f"{t['nan_guards']} | {t['branches']} | {t['barriers']} | "
            f"{t['smem_ops']} | {fam['sidecar_suggestions_total']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Top Ranked Phase 6C Optimization & Verification Targets",
            "",
            (
                "| Rank | Family | Kernel | Score | `div/rem` (`s64`) "
                "| `b8` ld/st | `v4` ld/st | NaN Guards | Shared/Bar | Suggests | Rationale |"
            ),
            "| :---: | :--- | :--- | ---: | :---: | :---: | :---: | ---: | :---: | :---: | :--- |",
        ]
    )

    for opp in report["top_opportunities"]:
        m = opp["ptx_metrics"]
        s64_dr = m["div_s64"] + m["rem_s64"]
        b8_total = m["b8_loads"] + m["b8_stores"]
        v4_total = m["v4_loads"] + m["v4_stores"]
        short_name = (
            opp["kernel_name"] if len(opp["kernel_name"]) <= 48 else opp["kernel_name"][:45] + "..."
        )
        lines.append(
            f"| {opp['rank']} | {opp['family_name']} | `{short_name}` | "
            f"{opp['opportunity_score']:.1f} | {m['div_rem_total']} ({s64_dr}) | "
            f"{b8_total} | {v4_total} | {m['nan_guards']} | "
            f"{m['smem_ops']}/{m['barriers']} | {opp['suggest_count']} | "
            f"{opp['rationale']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Family Top Kernels & `mover suggest` Findings",
            "",
        ]
    )

    for fam in report["families"]:
        lines.append(f"### {fam['family_name']} (`{Path(fam['harness']).name}`)")
        lines.append(f"- **MAX modules:** {', '.join(f'`{m}`' for m in fam['max_modules'])}")
        lines.append(f"- **Serving shape:** {fam['serving_shape']}")
        lines.append(
            f"- **Sidecars:** {fam['nvptx_triple_verified_count']}/{fam['nvptx_ll_count']} "
            f"verified `nvptx64-nvidia-cuda` `.nvptx.ll`, {fam['ptx_kernel_count']} `-O3` `.ptx`"
        )
        lines.append("")
        lines.append(
            "| Kernel | PTX Insns | Score | `div/rem` | `b8` ld/st "
            "| `v4` ld/st | NaN | Shared/Bar | Suggests |"
        )
        lines.append("| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |")
        for k in fam["kernels"][:5]:
            m = k["ptx_metrics"]
            lines.append(
                f"| `{k['kernel_name']}` | {m['total_ptx_insns']:,} | "
                f"{k['opportunity_score']:.1f} | {m['div_rem_total']} | "
                f"{m['b8_loads'] + m['b8_stores']} | {m['v4_loads'] + m['v4_stores']} | "
                f"{m['nan_guards']} | {m['smem_ops']}/{m['barriers']} | {k['suggest_count']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. IR, Prover & `opt-22` Friction Recorded for Phase 6B",
            "",
        ]
    )
    if report["ir_prover_friction"]:
        for idx, item in enumerate(report["ir_prover_friction"], start=1):
            harness = item.get("harness", "global")
            kernel = f" / `{item['kernel']}`" if item.get("kernel") else ""
            lines.append(f"{idx}. **`{item['kind']}`** (`{harness}`{kernel}): {item['detail']}")
    else:
        lines.append("No IR/prover friction items recorded.")

    lines.append("")
    return "\n".join(lines)


def run_scan(
    *,
    arch: str = "sm_80",
    timeout_ms: int = 5000,
    max_suggest_kernels_per_family: int = 6,
    run_cli_probes: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 6A scan across all 5 verbatim MAX families."""
    mojo_bin = find_mojo_binary()
    ver_proc = _run_cmd([str(mojo_bin), "--version"], REPO_ROOT)
    mojo_version = ver_proc.stdout.strip() if ver_proc.returncode == 0 else "unknown"

    families_out: list[dict[str, Any]] = []
    all_kernels: list[KernelReport] = []
    all_friction: list[dict[str, Any]] = []
    family_names: dict[str, str] = {}

    for spec in FAMILY_SPECS:
        family_names[spec.family_id] = spec.family_name

    def _run_spec(
        spec: FamilySpec,
    ) -> tuple[dict[str, Any], list[KernelReport], list[dict[str, Any]]]:
        return scan_family(
            spec,
            arch=arch,
            mojo_bin=mojo_bin,
            timeout_ms=timeout_ms,
            max_suggest_kernels=max_suggest_kernels_per_family,
            run_cli_probes=run_cli_probes,
        )

    max_workers = min(3, max(1, len(FAMILY_SPECS)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_run_spec, FAMILY_SPECS))

    for fam_summary, kernels, friction in results:
        families_out.append(fam_summary)
        all_kernels.extend(kernels)
        all_friction.extend(friction)

    top_opportunities = _select_top_opportunities(all_kernels, family_names, limit=5)

    totals = {
        "nvptx_ll_count": sum(f["nvptx_ll_count"] for f in families_out),
        "ptx_kernel_count": sum(f["ptx_kernel_count"] for f in families_out),
        "total_ptx_insns": sum(f["ptx_totals"]["total_ptx_insns"] for f in families_out),
        "div_rem_total": sum(f["ptx_totals"]["div_rem_total"] for f in families_out),
        "b8_mem_total": sum(
            f["ptx_totals"]["b8_loads"] + f["ptx_totals"]["b8_stores"] for f in families_out
        ),
        "v4_mem_total": sum(
            f["ptx_totals"]["v4_loads"] + f["ptx_totals"]["v4_stores"] for f in families_out
        ),
        "nan_guards_total": sum(f["ptx_totals"]["nan_guards"] for f in families_out),
        "sidecar_suggestions_total": sum(f["sidecar_suggestions_total"] for f in families_out),
    }

    return {
        "arch": arch,
        "mojo_version": mojo_version,
        "totals": totals,
        "families": families_out,
        "top_opportunities": top_opportunities,
        "ir_prover_friction": all_friction,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 6A PTX Missed-Opportunity Scanner for verbatim production MAX GPU kernels."
        )
    )
    parser.add_argument(
        "--arch",
        default="sm_80",
        choices=("sm_75", "sm_80", "sm_89"),
        help="Target NVIDIA SM architecture (default: sm_80).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout (no extra log lines).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_OUTPUT_MD,
        help=f"Output Markdown matrix path (default: {DEFAULT_OUTPUT_MD}).",
    )
    parser.add_argument(
        "--no-write-md",
        action="store_true",
        help="Do not write the Markdown opportunity matrix file.",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=5000,
        help="Per-kernel Z3 verification timeout in milliseconds (default: 5000).",
    )
    parser.add_argument(
        "--max-suggest-kernels-per-family",
        type=int,
        default=4,
        help="Max top PTX kernels per family to run direct `.nvptx.ll` suggest on (default: 4).",
    )
    parser.add_argument(
        "--_analyze-sidecar",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args._analyze_sidecar is not None:
        result = _analyze_sidecar_in_process(args._analyze_sidecar, timeout_ms=args.timeout_ms)
        print(json.dumps(result))
        return 0

    report = run_scan(
        arch=args.arch,
        timeout_ms=args.timeout_ms,
        max_suggest_kernels_per_family=args.max_suggest_kernels_per_family,
    )

    md_text = render_opportunity_matrix_md(report)
    if not args.no_write_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
