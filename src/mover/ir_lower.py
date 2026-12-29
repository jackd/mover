"""Phase 2A: Verified LLVM IR Lowering Pass (ADR-0006).

Consumes Z3-proven `ProvenModuleFacts` from `mover.prover` (ONLY after all
verification obligations pass!) and rewrites Mojo's unoptimized LLVM IR
(`mojo build --emit llvm -g1`) to solve the three empirical compiler gaps
identified in Phases 0-1.75:

1. **Gap 1 — Pure `@no_inline` helper LICM/DCE preservation:**
   Pure value-returning helpers receive pure LLVM signature attributes
   (`range(iN lo, hi)`, `align A`, `nonnull`) and have all `__mover_*` marker
   calls stripped cleanly with ZERO `@llvm.assume` calls, preserving LLVM
   `memory(none)` so callers keep dead-call elimination and LICM.
2. **Gap 2 — Automatic per-instruction `align` promotion on loads/stores:**
   Z3-proven 16-byte (or 8/32/64-byte) aligned `load`/`store` instructions
   have `, align 4` upgraded directly to `, align 16` — unlocking coalesced
   NVPTX `ld.global.v4.b32` / `st.global.v4.b32` without manual `prove_aligned`.
3. **Gap 3 — Direct proven-branch folding without divergent `@llvm.assume`:**
   Non-loop-header `br i1 %cond, label %t, label %f` branches proven constant
   across all reachable executions are rewritten to `br i1 true/false, ...`
   so LLVM's `SimplifyCFG` eliminates redundant bounds checks with zero
   warp-divergence hazards.

Every lowered IR module is structurally verified by `opt-22 -passes=verify`
before running `opt-22 -O<N>` and `llc-22`.
"""

from __future__ import annotations

import functools
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from mover.llvm_parser import _DEFINE_RE, _extract_callee_name, _split_top_level
from mover.prover import ProvenFunctionFacts, ProvenModuleFacts


class IRLoweringError(RuntimeError):
    """Raised when verified LLVM IR lowering, verification, or LLVM codegen fails."""


@dataclass
class LoweringStats:
    """Summary counters for transformations applied by the verified IR lowering pass."""

    functions_lowered: int = 0
    param_ranges_added: int = 0
    return_ranges_added: int = 0
    param_aligns_added: int = 0
    param_nonnulls_added: int = 0
    mem_aligns_upgraded: int = 0
    branches_folded: int = 0
    pure_fn_assumes_stripped: int = 0
    divergent_assumes_suppressed: int = 0
    uniform_assumes_emitted: int = 0
    operand_bundles_emitted: int = 0
    div_rem_rewrites_applied: int = 0
    noalias_params_added: int = 0
    alias_scopes_added: int = 0
    loop_unroll_hints_added: int = 0
    fp_fast_math_added: int = 0

    def merge(self, other: LoweringStats) -> None:
        self.functions_lowered += other.functions_lowered
        self.param_ranges_added += other.param_ranges_added
        self.return_ranges_added += other.return_ranges_added
        self.param_aligns_added += other.param_aligns_added
        self.param_nonnulls_added += other.param_nonnulls_added
        self.mem_aligns_upgraded += other.mem_aligns_upgraded
        self.branches_folded += other.branches_folded
        self.pure_fn_assumes_stripped += other.pure_fn_assumes_stripped
        self.divergent_assumes_suppressed += other.divergent_assumes_suppressed
        self.uniform_assumes_emitted += other.uniform_assumes_emitted
        self.operand_bundles_emitted += other.operand_bundles_emitted
        self.div_rem_rewrites_applied += other.div_rem_rewrites_applied
        self.noalias_params_added += other.noalias_params_added
        self.alias_scopes_added += other.alias_scopes_added
        self.loop_unroll_hints_added += other.loop_unroll_hints_added
        self.fp_fast_math_added += other.fp_fast_math_added


@dataclass
class LowerIRResult:
    """Result of rewriting a single LLVM IR module."""

    ir_text: str
    stats: LoweringStats = field(default_factory=LoweringStats)


# ---------------------------------------------------------------------------
# Modular LLVM 22 -> Upstream LLVM 22 Literal Normalization
# ---------------------------------------------------------------------------

_FLOAT_DEC_RE = re.compile(r"\bfloat\s+([-+]?\d+\.\d+e[-+]?\d+)\b")
_HALF_DEC_RE = re.compile(r"\bhalf\s+([-+]?\d+\.\d+e[-+]?\d+)\b")
_BFLOAT_DEC_RE = re.compile(r"\bbfloat\s+([-+]?\d+\.\d+e[-+]?\d+)\b")
_FLOAT_F0X_RE = re.compile(r"\bf0x([0-9A-Fa-f]{8})\b")


def _normalize_float32_literal(match: re.Match[str]) -> str:
    raw = match.group(1)
    try:
        d_val = float(raw)
        f32_val = struct.unpack(">f", struct.pack(">f", d_val))[0]
    except (OverflowError, ValueError):
        return match.group(0)
    if d_val == f32_val:
        return match.group(0)
    bits = struct.unpack(">Q", struct.pack(">d", f32_val))[0]
    return f"float 0x{bits:016X}"


def _normalize_half_literal(match: re.Match[str]) -> str:
    raw = match.group(1)
    try:
        d_val = float(raw)
        packed = struct.pack(">e", d_val)
        f16_val = struct.unpack(">e", packed)[0]
    except (OverflowError, ValueError):
        return match.group(0)
    if d_val == f16_val:
        return match.group(0)
    bits = struct.unpack(">H", packed)[0]
    return f"half 0xH{bits:04X}"


def _normalize_bfloat_literal(match: re.Match[str]) -> str:
    raw = match.group(1)
    try:
        d_val = float(raw)
        f32_bits = struct.unpack(">I", struct.pack(">f", d_val))[0]
    except (OverflowError, ValueError):
        return match.group(0)
    if (f32_bits & 0x7FFFFFFF) > 0x7F800000:
        bf16 = ((f32_bits >> 16) | 0x0040) & 0xFFFF
    else:
        rounding_bias = 0x7FFF + ((f32_bits >> 16) & 1)
        bf16 = ((f32_bits + rounding_bias) >> 16) & 0xFFFF
    bf_val = struct.unpack(">f", struct.pack(">I", bf16 << 16))[0]
    if d_val == bf_val:
        return match.group(0)
    return f"bfloat 0xR{bf16:04X}"


def _normalize_f0x_literal(match: re.Match[str]) -> str:
    f32_val = struct.unpack(">f", struct.pack(">I", int(match.group(1), 16)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", f32_val))[0]
    return f"0x{bits:016X}"


_UNTYPED_FP_SPECIAL_RE = re.compile(r"(?:^|(?<=[\s\[,(]))([+-](?:inf|qnan))(?=$|[\s,\])}])")
_LINE_FP_TYPE_RE = re.compile(r"\b(bfloat|half|float|double)\b")
_FP_SPECIAL_HEX: dict[str, dict[str, str]] = {
    "bfloat": {
        "+inf": "0xR7F80",
        "-inf": "0xRFF80",
        "+qnan": "0xR7FC0",
        "-qnan": "0xRFFC0",
    },
    "half": {
        "+inf": "0xH7C00",
        "-inf": "0xHFC00",
        "+qnan": "0xH7E00",
        "-qnan": "0xHFE00",
    },
    "float": {
        "+inf": "0x7FF0000000000000",
        "-inf": "0xFFF0000000000000",
        "+qnan": "0x7FF8000000000000",
        "-qnan": "0xFFF8000000000000",
    },
    "double": {
        "+inf": "0x7FF0000000000000",
        "-inf": "0xFFF0000000000000",
        "+qnan": "0x7FF8000000000000",
        "-qnan": "0xFFF8000000000000",
    },
}


def _normalize_untyped_fp_specials_line(line: str) -> str:
    """Replace bare `-inf`/`+inf`/`+qnan`/`-qnan` tokens on typed FP IR lines (e.g. `phi float`)."""
    if "inf" not in line and "qnan" not in line:
        return line
    # Split off trailing comment outside quotes so comments/strings are untouched.
    in_quotes = False
    code_end = len(line)
    for idx, ch in enumerate(line):
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == ";" and not in_quotes:
            code_end = idx
            break
    code_part = line[:code_end]
    m_ty = _LINE_FP_TYPE_RE.search(code_part)
    if m_ty is None:
        return line
    hex_map = _FP_SPECIAL_HEX[m_ty.group(1)]
    if '"' not in code_part:
        replaced = _UNTYPED_FP_SPECIAL_RE.sub(lambda m: hex_map[m.group(1)], code_part)
        return replaced + line[code_end:]
    # Only rewrite outside quoted string segments.
    segs = code_part.split('"')
    for i in range(0, len(segs), 2):
        segs[i] = _UNTYPED_FP_SPECIAL_RE.sub(lambda m: hex_map[m.group(1)], segs[i])
    return '"'.join(segs) + line[code_end:]


def normalize_llvm_ir_for_opt22(ir_text: str) -> str:
    """Normalize Modular's LLVM 22 float literal extensions for upstream `opt-22`/`llc-22`.

    Modular's bundled LLVM 22 prints `f0x<8-hex>`, non-exact decimal `float`/`half`/`bfloat`,
    `+inf`/`-inf`, and `+qnan`/`-qnan` literals; upstream LLVM 22 expects canonical hex encodings.
    """
    out = _FLOAT_DEC_RE.sub(_normalize_float32_literal, ir_text)
    out = _HALF_DEC_RE.sub(_normalize_half_literal, out)
    out = _BFLOAT_DEC_RE.sub(_normalize_bfloat_literal, out)
    out = _FLOAT_F0X_RE.sub(_normalize_f0x_literal, out)
    out = out.replace("bfloat +qnan", "bfloat 0xR7FC0")
    out = out.replace("bfloat -qnan", "bfloat 0xRFFC0")
    out = out.replace("bfloat +inf", "bfloat 0xR7F80")
    out = out.replace("bfloat -inf", "bfloat 0xRFF80")
    out = out.replace("half +qnan", "half 0xH7E00")
    out = out.replace("half -qnan", "half 0xHFE00")
    out = out.replace("half +inf", "half 0xH7C00")
    out = out.replace("half -inf", "half 0xHFC00")
    out = out.replace("float +qnan", "float 0x7FF8000000000000")
    out = out.replace("float -qnan", "float 0xFFF8000000000000")
    out = out.replace("float +inf", "float 0x7FF0000000000000")
    out = out.replace("float -inf", "float 0xFFF0000000000000")
    out = out.replace("double +qnan", "double 0x7FF8000000000000")
    out = out.replace("double -qnan", "double 0xFFF8000000000000")
    out = out.replace("double +inf", "double 0x7FF0000000000000")
    out = out.replace("double -inf", "double 0xFFF0000000000000")
    if "inf" in out or "qnan" in out:
        out = "\n".join(_normalize_untyped_fp_specials_line(ln) for ln in out.split("\n"))
    return out


# ---------------------------------------------------------------------------
# LLVM IR Rewriting Helpers
# ---------------------------------------------------------------------------

_MOVER_CALL_RE = re.compile(
    r"^(\s*)(?:(?:musttail|tail|notail)\s+)?call\s+void\s+"
    r'(@(?:"[^"]*"|__mover_[^\s(]+))\s*\((.*)\)\s*(?:#\d+)?(\s*,\s*!dbg\s*!\d+)?\s*$'
)
_MOVER_DECL_RE = re.compile(r'^\s*declare\s+void\s+@(?:"__mover_[^"]*"|__mover_[^\s(]+)\s*\(')
_ALIGN_TOKEN_RE = re.compile(r"(,\s*align\s+)\d+")
_NONATOMIC_MEM_INST_RE = re.compile(
    r"^\s*(?:(?:%\"[^\"]*\"|%[A-Za-z0-9_.$-]+)\s*=\s*)?load\s+(?!atomic\b)|^\s*store\s+(?!atomic\b)"
)


def _inject_mem_align(line: str, new_align: int) -> str | None:
    """Inject `, align <new_align>` into a non-atomic `load`/`store` lacking an align token."""
    if _NONATOMIC_MEM_INST_RE.match(line) is None:
        return None
    in_quotes = False
    depth = 0
    for i, ch in enumerate(line):
        if ch == '"':
            in_quotes = not in_quotes
            continue
        if in_quotes:
            continue
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch == ";":
                prefix = line[:i].rstrip()
                ws = line[len(prefix) : i]
                return f"{prefix}, align {new_align}{ws}{line[i:]}"
            if ch == "," and line[i + 1 :].lstrip().startswith("!"):
                prefix = line[:i].rstrip()
                return f"{prefix}, align {new_align}{line[i:]}"
    return f"{line.rstrip()}, align {new_align}"


_BR_COND_RE = re.compile(r"^(\s*br\s+i1\s+)([^\s,]+)(,\s*label\s+.*)$")
_BR_ANY_RE = re.compile(r"^\s*br\s+(?:label\s+|i1\s+)")
_MCPU_SYNTAX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_LOOP_UNROLL_INT_RE = re.compile(r"^[0-9]+$")
_TARGET_ATTR_RE = re.compile(r'\s*"(?:target-cpu|target-features|tune-cpu)"="[^"]*"')
_DIV_REM_RE = re.compile(
    r"^(\s*)(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+)\s*=\s*)(sdiv|srem)(\s+exact)?\s+"
    r"(i\d+)\s+([^,\s]+)\s*,\s*([^,\s]+)((?:\s*,\s*![^\n]*)?)\s*$"
)
_ICMP_ZERO_RE = re.compile(
    r"^\s*(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))\s*=\s*icmp\s+(eq|ne)\s+"
    r"i\d+\s+([^,\s]+)\s*,\s*([^,\s]+)"
)
_SELECT_NONZERO_RE = re.compile(
    r"^\s*(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))\s*=\s*select\s+i1\s+"
    r"(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))\s*,\s*"
    r"i\d+\s+([^,\s]+)\s*,\s*i\d+\s+([^,\s]+)"
)
_MUL_RE = re.compile(
    r"^\s*(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+))\s*=\s*mul(?:\s+(?:nuw|nsw))*\s+"
    r"(i\d+)\s+([^,\s]+)\s*,\s*([^,\s]+)"
)
_SUB_RE = re.compile(
    r"^(\s*)(%(?:\"[^\"]+\"|[A-Za-z0-9_.$-]+)\s*=\s*)sub(?:\s+(?:nuw|nsw))*\s+"
    r"(i\d+)\s+([^,\s]+)\s*,\s*([^,\s]+)((?:\s*,\s*![^\n]*)?)\s*$"
)
_MD_DEF_RE = re.compile(r"^\s*!(\d+)\s*=")
_ATTR_GROUP_RE = re.compile(r"^\s*attributes\s+#(\d+)\s*=\s*\{([^}]*)\}")
_TAIL_ATTR_REF_RE = re.compile(r"#(\d+)\b")
_MEM_OP_RE = re.compile(r"\b(?:load|store)\b")
_PARAM_VAR_RE = re.compile(r"(\s+%[A-Za-z0-9_.$-]+\s*)$")
_GPU_HW_AXIOM_HEX_PREFIX = "__mover_axiom_hex_4750552068617264776172652067756172616e74656573"


def _is_gpu_ir(ir_text: str) -> bool:
    return (
        "@llvm.nvvm." in ir_text
        or "@llvm.amdgcn." in ir_text
        or 'target triple = "nvptx' in ir_text
        or 'target triple = "amdgcn' in ir_text
    )


def validate_mcpu(mcpu: str | None) -> str | None:
    """Validate `--mcpu` syntax (fail-closed against empty, whitespace, or flag injection)."""
    if mcpu is None:
        return None
    if not isinstance(mcpu, str) or not _MCPU_SYNTAX_RE.fullmatch(mcpu) or mcpu.lower() == "help":
        raise ValueError(
            f"Invalid --mcpu value {mcpu!r}: "
            "expected 'native', 'generic', or a valid LLVM CPU name."
        )
    return mcpu


@functools.lru_cache(maxsize=4)
def _supported_host_cpus(llc_path: str) -> frozenset[str] | None:
    """Query `llc` for the recognized host target CPU names (cached per binary)."""
    ver = subprocess.run([llc_path, "--version"], capture_output=True, text=True, check=False)
    if ver.returncode != 0:
        return None
    m_triple = re.search(r"Default target:\s*(\S+)", ver.stdout + "\n" + ver.stderr)
    if not m_triple:
        return None
    triple = m_triple.group(1)
    hlp = subprocess.run(
        [llc_path, f"-mtriple={triple}", "-mcpu=help"],
        capture_output=True,
        text=True,
        check=False,
    )
    cpus: set[str] = set()
    for ln in (hlp.stdout + "\n" + hlp.stderr).splitlines():
        m_cpu = re.match(r"^\s{2,}([A-Za-z0-9._+-]+)\s+-\s+Select\b", ln)
        if m_cpu:
            cpus.add(m_cpu.group(1))
    if not cpus:
        return None
    cpus.update({"native", "generic"})
    return frozenset(cpus)


def validate_host_mcpu(mcpu: str | None) -> str | None:
    """Validate `--mcpu` both syntactically and against local LLVM host target CPUs."""
    checked = validate_mcpu(mcpu)
    if checked is None or checked in ("native", "generic"):
        return checked
    try:
        llc_path = str(find_llvm_tool("llc"))
    except IRLoweringError:
        return checked
    supported = _supported_host_cpus(llc_path)
    if supported is not None and checked not in supported:
        raise ValueError(
            f"Unrecognized host CPU for --mcpu={checked!r} (not supported by local LLVM target)."
        )
    return checked


def validate_loop_unroll(loop_unroll: str) -> str | int:
    """Validate `--loop-unroll` ('auto', 'disable', or base-10 positive integer >= 1)."""
    if not isinstance(loop_unroll, str):
        raise ValueError(
            f"Invalid --loop-unroll value {loop_unroll!r}: "
            "expected 'auto', 'disable', or a positive integer >= 1."
        )
    if loop_unroll in ("auto", "disable"):
        return loop_unroll
    if _LOOP_UNROLL_INT_RE.fullmatch(loop_unroll):
        val = int(loop_unroll)
        if val >= 1:
            return val
    raise ValueError(
        f"Invalid --loop-unroll value {loop_unroll!r}: "
        "expected 'auto', 'disable', or a positive integer >= 1."
    )


def _append_loop_md(line: str, loop_md_id: int) -> str:
    """Append `, !llvm.loop !<id>` to a branch terminator before any trailing `;` comment."""
    in_quotes = False
    comment_idx = -1
    for i, ch in enumerate(line):
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == ";" and not in_quotes:
            comment_idx = i
            break
    if comment_idx >= 0:
        code_part = line[:comment_idx].rstrip()
        comment_part = line[comment_idx:]
        return f"{code_part}, !llvm.loop !{loop_md_id} {comment_part}"
    return f"{line.rstrip()}, !llvm.loop !{loop_md_id}"


def _extract_arg_ssa(arg: str) -> str | None:
    m = _PARAM_VAR_RE.search(arg.rstrip())
    return m.group(1).strip() if m else None


def _extract_arg_int(arg: str) -> int | None:
    m = re.search(r"(-?\d+)\s*$", arg.strip())
    return int(m.group(1)) if m else None


def _insert_param_attrs(param_str: str, attrs: list[str]) -> str:
    """Attach LLVM parameter attributes cleanly onto a single `define` parameter."""
    if not attrs:
        return param_str
    attr_blob = " ".join(attrs)
    m_var = _PARAM_VAR_RE.search(param_str)
    if m_var:
        return f"{param_str[: m_var.start()]} {attr_blob}{m_var.group(1)}"
    return f"{param_str.rstrip()} {attr_blob}"


def _rewrite_define_header(
    line: str,
    fn_facts: ProvenFunctionFacts,
    stats: LoweringStats,
) -> str:
    """Attach proven `range(...)`, `align`, and `nonnull` attributes onto a `define` line."""
    m_def = _DEFINE_RE.match(line)
    if not m_def:
        return line

    # 1) Rewrite parameter list with proven param ranges, alignments, nonnull, and noalias.
    params_start, params_end = m_def.span(3)
    raw_params = m_def.group(3)
    if raw_params.strip() and (
        fn_facts.param_ranges
        or fn_facts.param_align
        or fn_facts.param_nonnull
        or fn_facts.param_noalias
    ):
        parts = _split_top_level(raw_params)
        new_parts: list[str] = []
        for idx, p_str in enumerate(parts):
            updated = p_str.strip()
            add_attrs: list[str] = []

            if idx in fn_facts.param_ranges and "range(" not in updated:
                bits, lo, hi_excl = fn_facts.param_ranges[idx]
                add_attrs.append(f"range(i{bits} {lo}, {hi_excl})")
                stats.param_ranges_added += 1

            if idx in fn_facts.param_align:
                align = fn_facts.param_align[idx]
                m_existing = re.search(r"\balign\s+(\d+)\b", updated)
                if m_existing:
                    if int(m_existing.group(1)) < align:
                        updated = re.sub(r"\balign\s+\d+\b", f"align {align}", updated, count=1)
                        stats.param_aligns_added += 1
                else:
                    add_attrs.append(f"align {align}")
                    stats.param_aligns_added += 1

            if idx in fn_facts.param_nonnull and not re.search(r"\bnonnull\b", updated):
                add_attrs.append("nonnull")
                stats.param_nonnulls_added += 1

            if idx in fn_facts.param_noalias and not re.search(r"\bnoalias\b", updated):
                add_attrs.append("noalias")
                stats.noalias_params_added += 1

            updated = _insert_param_attrs(updated, add_attrs)
            new_parts.append(updated)

        line = f"{line[:params_start]}{', '.join(new_parts)}{line[params_end:]}"

    # 2) Attach proven return `range(...)` attribute (return attrs precede the return type).
    if fn_facts.return_range is not None:
        m_def2 = _DEFINE_RE.match(line)
        if m_def2:
            ret_start, ret_end = m_def2.span(1)
            ret_str = m_def2.group(1)
            bits, lo, hi_excl = fn_facts.return_range
            if "range(" not in ret_str and re.search(rf"\bi{bits}\b", ret_str):
                new_ret = re.sub(
                    rf"\bi{bits}\b",
                    f"range(i{bits} {lo}, {hi_excl}) i{bits}",
                    ret_str,
                    count=1,
                )
                line = f"{line[:ret_start]}{new_ret}{line[ret_end:]}"
                stats.return_ranges_added += 1

    return line


def _rewrite_mover_marker_call(
    line: str,
    *,
    ir_line: int,
    fn_facts: ProvenFunctionFacts | None,
    stats: LoweringStats,
    param_name_to_idx: dict[str, int] | None = None,
    is_gpu_module: bool = False,
) -> tuple[str | None, bool]:
    """Rewrite or delete a `call void @__mover_*(...)` line.

    Returns `(replacement_line_or_None, used_llvm_assume)`.
    """
    m = _MOVER_CALL_RE.match(line)
    if not m:
        return line, False

    indent = m.group(1)
    callee = _extract_callee_name(m.group(2))
    raw_args = m.group(3).strip()
    dbg_suffix = m.group(4) or ""

    if not callee.startswith("__mover_"):
        return line, False

    # Pure value-returning helpers: emit ZERO `@llvm.assume` calls so LLVM preserves
    # `memory(none)` and callers retain dead-call elimination & LICM!
    if fn_facts is not None and fn_facts.is_pure_value_fn:
        stats.pure_fn_assumes_stripped += 1
        return None, False

    # Suppress warp-divergent `@llvm.assume` hints on GPU kernels.
    if fn_facts is not None and ir_line in fn_facts.divergent_ir_lines:
        stats.divergent_assumes_suppressed += 1
        return None, False

    # Non-assume markers (divergence tags, postconditions, loop invariants, slice hints,
    # float value/buffer contracts lowered via per-instruction FMF, and GPU hardware
    # coordinate axioms whose ranges already live on sreg intrinsics).
    if callee in (
        "__mover_divergent",
        "__mover_ensures",
        "__mover_invariant",
        "__mover_unreachable",
        "__mover_prove_noassume",
    ) or callee.startswith(
        (
            _GPU_HW_AXIOM_HEX_PREFIX,
            "__mover_prove_aligned_noassume",
            "__mover_ensures_aligned",
            "__mover_ensures_disjoint",
            "__mover_requires_disjoint_slices",
            "__mover_prove_disjoint_slices",
            "__mover_prove_bank_conflict_free",
            "__mover_prove_race_free",
            "__mover_prove_mma_fragment_layout",
            "__mover_prove_tma_swizzle_box",
            "__mover_requires_isfinite",
            "__mover_prove_isfinite",
            "__mover_ensures_isfinite",
            "__mover_axiom_isfinite",
            "__mover_requires_positive",
            "__mover_prove_positive",
            "__mover_ensures_positive",
            "__mover_axiom_positive",
            "__mover_requires_nonneg",
            "__mover_prove_nonneg",
            "__mover_ensures_nonneg",
            "__mover_axiom_nonneg",
        )
    ):
        return None, False

    args = [a.strip() for a in _split_top_level(raw_args)] if raw_args else []
    p_map = param_name_to_idx or {}

    # Scalar boolean contracts -> `@llvm.assume(i1 %cond)`, except when direct
    # per-instruction `div_rem_rewrites` already lowered the contract without assumes
    # (keeping `@llvm.assume` alive would preserve dead precondition `sdiv`/`ctpop` code
    # and prevent `udiv exact` from surviving CSE).
    if (
        callee in ("__mover_requires", "__mover_prove") or callee.startswith("__mover_axiom")
    ) and not callee.startswith(
        (
            "__mover_axiom_aligned",
            "__mover_axiom_nonnull",
            "__mover_axiom_disjoint",
        )
    ):
        if (
            not is_gpu_module
            and fn_facts is not None
            and fn_facts.div_rem_rewrites
            and callee in ("__mover_requires", "__mover_prove")
        ):
            return None, False
        if len(args) == 1:
            stats.uniform_assumes_emitted += 1
            return f"{indent}call void @llvm.assume({args[0]}){dbg_suffix}", True
        return None, False

    # Pointer alignment contracts -> `@llvm.assume(i1 true) [ "align"(ptr %p, i64 A) ]`
    # On host modules, skip if the parameter already carries an equal-or-stronger `align` attr.
    if (
        callee in ("__mover_requires_aligned", "__mover_prove_aligned")
        or callee.startswith("__mover_requires_aligned_as")
        or callee.startswith("__mover_prove_aligned_as")
        or callee.startswith("__mover_axiom_aligned")
    ) and len(args) == 2:
        if not is_gpu_module and fn_facts is not None:
            p_ssa = _extract_arg_ssa(args[0])
            align_val = _extract_arg_int(args[1])
            if (
                p_ssa is not None
                and align_val is not None
                and p_ssa in p_map
                and fn_facts.param_align.get(p_map[p_ssa], 0) >= align_val
            ):
                return None, False
        stats.operand_bundles_emitted += 1
        return (
            f'{indent}call void @llvm.assume(i1 true) [ "align"({args[0]}, {args[1]}) ]'
            f"{dbg_suffix}",
            True,
        )

    # Pointer disjointness -> `@llvm.assume(i1 true) [ "separate_storage"(ptr %a, ptr %b) ]`
    # On host modules, skip if both parameters already carry `noalias` on the function header.
    if (
        callee in ("__mover_requires_disjoint", "__mover_prove_disjoint")
        or callee.startswith("__mover_axiom_disjoint")
    ) and len(args) == 2:
        if not is_gpu_module and fn_facts is not None:
            a_ssa = _extract_arg_ssa(args[0])
            b_ssa = _extract_arg_ssa(args[1])
            if (
                a_ssa is not None
                and b_ssa is not None
                and a_ssa in p_map
                and b_ssa in p_map
                and p_map[a_ssa] in fn_facts.param_noalias
                and p_map[b_ssa] in fn_facts.param_noalias
            ):
                return None, False
        stats.operand_bundles_emitted += 1
        return (
            f'{indent}call void @llvm.assume(i1 true) [ "separate_storage"({args[0]}, {args[1]}) ]'
            f"{dbg_suffix}",
            True,
        )

    # Pointer non-null contracts -> `@llvm.assume(i1 true) [ "nonnull"(ptr %p) ]`
    # On host modules, skip if the parameter already carries `nonnull` on the function header.
    if (
        callee in ("__mover_requires_nonnull", "__mover_prove_nonnull")
        or callee.startswith("__mover_axiom_nonnull")
    ) and len(args) == 1:
        if not is_gpu_module and fn_facts is not None:
            p_ssa = _extract_arg_ssa(args[0])
            if p_ssa is not None and p_ssa in p_map and p_map[p_ssa] in fn_facts.param_nonnull:
                return None, False
        stats.operand_bundles_emitted += 1
        return (
            f'{indent}call void @llvm.assume(i1 true) [ "nonnull"({args[0]}) ]{dbg_suffix}',
            True,
        )

    # Any unknown `__mover_*` marker is stripped safely.
    return None, False


_FMF_TOKENS_PATTERN = r"(?:(?:nnan|ninf|nsz|arcp|contract|afn|reassoc|fast)\s+)*"
_FP_OP_FMF_RE = re.compile(
    rf"^(\s*(?:%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+)\s*=\s*)?(?:fadd|fsub|fmul|fdiv|frem|fneg|fcmp)\s+)"
    rf"({_FMF_TOKENS_PATTERN})(.+)$"
)
_FP_SELECT_FMF_RE = re.compile(
    rf"^(\s*(?:%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+)\s*=\s*)?select\s+)"
    rf"({_FMF_TOKENS_PATTERN})"
    rf"(i1\s+[^,]+,\s*(?:half|bfloat|float|double|<\s*\d+\s*x\s*(?:half|bfloat|float|double)\s*>)\s+.+)$"
)
_FP_CALL_FMF_RE = re.compile(
    rf"^(\s*(?:%(?:\"[^\"]*\"|[A-Za-z0-9_.$-]+)\s*=\s*)?"
    rf"(?:(?:tail|musttail|notail)\s+)?call\s+)"
    rf"({_FMF_TOKENS_PATTERN})"
    rf"((?:half|bfloat|float|double|<\s*\d+\s*x\s*(?:half|bfloat|float|double)\s*>)\s+@.+)$"
)


def _inject_fp_fast_math_flags(line: str, flags: tuple[str, ...]) -> tuple[str, bool]:
    """Attach proven `nnan`/`ninf` fast-math flags to a single LLVM FP instruction line."""
    wanted = [f for f in ("nnan", "ninf") if f in flags]
    if not wanted:
        return line, False

    m = _FP_OP_FMF_RE.match(line) or _FP_SELECT_FMF_RE.match(line) or _FP_CALL_FMF_RE.match(line)
    if m is None:
        return line, False

    prefix, existing_raw, rest = m.groups()
    existing = existing_raw.split()
    if "fast" in existing:
        return line, False

    missing = [f for f in wanted if f not in existing]
    if not missing:
        return line, False

    combined = [*missing, *existing]
    return f"{prefix}{' '.join(combined)} {rest}", True


def _attach_no_builtin_memcpy(
    line: str,
    *,
    attr_groups: dict[int, str],
    cloned_groups: dict[int | None, int],
    new_attr_lines: list[str],
    next_attr_id: list[int],
) -> str:
    """Attach `"no-builtin-memcpy"` to a lowered function without mutating shared `#N` groups."""
    m_def = _DEFINE_RE.match(line)
    if not m_def:
        return line

    tail_start = m_def.end(3) + 1
    head = line[:tail_start]
    tail = line[tail_start:]

    m_ref = _TAIL_ATTR_REF_RE.search(tail)
    if m_ref is not None:
        orig_id = int(m_ref.group(1))
        orig_body = attr_groups.get(orig_id, "")
        if '"no-builtin-memcpy"' in orig_body:
            return line
        new_id = cloned_groups.get(orig_id)
        if new_id is None:
            new_id = next_attr_id[0]
            next_attr_id[0] += 1
            body_stripped = orig_body.strip()
            new_body = (
                f'{body_stripped} "no-builtin-memcpy"' if body_stripped else '"no-builtin-memcpy"'
            )
            new_attr_lines.append(f"attributes #{new_id} = {{ {new_body} }}")
            cloned_groups[orig_id] = new_id
        new_tail = f"{tail[: m_ref.start()]}#{new_id}{tail[m_ref.end() :]}"
        return f"{head}{new_tail}"

    # Function header has no `#N` attribute group yet; allocate/reuse a standalone group.
    new_id = cloned_groups.get(None)
    if new_id is None:
        new_id = next_attr_id[0]
        next_attr_id[0] += 1
        new_attr_lines.append(f'attributes #{new_id} = {{ "no-builtin-memcpy" }}')
        cloned_groups[None] = new_id

    m_meta = re.search(r"\s+![A-Za-z0-9_.-]+", tail)
    if m_meta is not None:
        insert_pos = m_meta.start()
        new_tail = f"{tail[:insert_pos]} #{new_id}{tail[insert_pos:]}"
    else:
        brace_idx = tail.rfind("{")
        if brace_idx >= 0:
            before_brace = tail[:brace_idx].rstrip()
            new_tail = f"{before_brace} #{new_id} {tail[brace_idx:]}"
        else:
            new_tail = f"{tail} #{new_id}"
    return f"{head}{new_tail}"


def lower_llvm_ir(
    ir_text: str,
    facts: ProvenModuleFacts,
    *,
    mcpu: str | None = "native",
    loop_unroll: str = "auto",
) -> LowerIRResult:
    """Apply verified Z3-proven facts to raw LLVM IR and normalize float literals for LLVM 22."""
    validate_mcpu(mcpu)
    unroll_mode = validate_loop_unroll(loop_unroll)
    lines = ir_text.splitlines()
    out_lines: list[str | None] = list(lines)
    stats = LoweringStats()
    needs_llvm_assume = False
    is_gpu_module = _is_gpu_ir(ir_text)
    has_llvm_assume_decl = any("@llvm.assume(" in ln and ln.startswith("declare ") for ln in lines)
    needed_cttz_types: set[str] = set()
    fresh_id = 0

    def _fresh_ssa(prefix: str) -> str:
        nonlocal fresh_id
        while True:
            cand = f"%_mv_{prefix}_{fresh_id}"
            fresh_id += 1
            if cand not in ir_text:
                return cand

    # Pre-scan existing attribute groups and metadata IDs so all new IDs are collision-free.
    # When `--mcpu` is explicitly overridden on a host module (non-None, non-"native"), strip
    # Mojo's pinned `"target-cpu"`, `"target-features"`, and `"tune-cpu"` attributes so the
    # CLI `-mcpu=<X>` flag takes effect in `opt-22`/`llc-22`. Never touch GPU target attrs.
    strip_target_attrs = (not is_gpu_module) and (mcpu is not None) and (mcpu != "native")
    attr_groups: dict[int, str] = {}
    for ln_idx, ln in enumerate(lines):
        m_attr = _ATTR_GROUP_RE.match(ln)
        if m_attr:
            gid = int(m_attr.group(1))
            body = m_attr.group(2)
            if strip_target_attrs and _TARGET_ATTR_RE.search(body):
                cleaned_body = " ".join(_TARGET_ATTR_RE.sub("", body).split())
                rewritten_body = (
                    f'{cleaned_body} "target-cpu"="{mcpu}"'
                    if cleaned_body
                    else f'"target-cpu"="{mcpu}"'
                )
                trailing = ln[m_attr.end() :]
                out_lines[ln_idx] = f"attributes #{gid} = {{ {rewritten_body} }}{trailing}"
                body = rewritten_body
            attr_groups[gid] = body
    next_attr_id = [max(attr_groups, default=-1) + 1]
    cloned_no_memcpy_groups: dict[int | None, int] = {}
    new_attr_lines: list[str] = []

    next_md_id = (
        max((int(m.group(1)) for ln in lines if (m := _MD_DEF_RE.match(ln))), default=-1) + 1
    )
    new_md_lines: list[str] = []
    scope_list_cache: dict[tuple[int, ...], int] = {}
    scope_seq = 0

    def _alloc_md_id() -> int:
        nonlocal next_md_id
        mid = next_md_id
        next_md_id += 1
        return mid

    def _get_or_create_scope_list(scope_ids: tuple[int, ...]) -> int:
        cached = scope_list_cache.get(scope_ids)
        if cached is not None:
            return cached
        lid = _alloc_md_id()
        elems = ", ".join(f"!{sid}" for sid in scope_ids)
        new_md_lines.append(f"!{lid} = !{{{elems}}}")
        scope_list_cache[scope_ids] = lid
        return lid

    cur_fn_facts: ProvenFunctionFacts | None = None
    in_define = False
    fn_param_name_to_idx: dict[str, int] = {}
    fn_icmp_zero: dict[str, tuple[str, str]] = {}
    fn_select_nonzero: dict[str, str] = {}
    fn_alias_scopes: dict[int, list[int]] = {}
    fn_noalias_scopes: dict[int, list[int]] = {}
    fn_scope_attached: set[int] = set()
    fn_line_to_scope_idx: dict[int, set[int]] = {}

    for idx, line in enumerate(lines):
        ir_line = idx + 1  # 1-indexed line number matching `parse_llvm_ir`

        if not in_define:
            if line.startswith("define "):
                m_def = _DEFINE_RE.match(line)
                if m_def:
                    in_define = True
                    fn_param_name_to_idx = {}
                    fn_icmp_zero = {}
                    fn_select_nonzero = {}
                    raw_params = m_def.group(3).strip()
                    if raw_params:
                        for p_idx, p_str in enumerate(_split_top_level(raw_params)):
                            p_ssa = _extract_arg_ssa(p_str)
                            if p_ssa is not None:
                                fn_param_name_to_idx[p_ssa] = p_idx
                    linkage_name = _extract_callee_name(m_def.group(2))
                    fn_facts = facts.functions.get(linkage_name)
                    # Guard against cross-file line collisions by checking define_line if recorded.
                    if fn_facts is not None and (
                        fn_facts.ir_define_line == 0 or fn_facts.ir_define_line == ir_line
                    ):
                        cur_fn_facts = fn_facts
                        stats.functions_lowered += 1
                        rewritten_def = _rewrite_define_header(line, fn_facts, stats)
                        rewritten_def = _attach_no_builtin_memcpy(
                            rewritten_def,
                            attr_groups=attr_groups,
                            cloned_groups=cloned_no_memcpy_groups,
                            new_attr_lines=new_attr_lines,
                            next_attr_id=next_attr_id,
                        )
                        out_lines[idx] = rewritten_def

                        fn_alias_scopes = {}
                        fn_noalias_scopes = {}
                        fn_scope_attached = set()
                        fn_line_to_scope_idx = {}
                        for sc_idx, sc in enumerate(fn_facts.disjoint_slice_scopes):
                            d_id = _alloc_md_id()
                            s0_id = _alloc_md_id()
                            s1_id = _alloc_md_id()
                            new_md_lines.append(
                                f'!{d_id} = distinct !{{!{d_id}, !"mover.disjoint.{scope_seq}"}}'
                            )
                            new_md_lines.append(
                                f'!{s0_id} = distinct !{{!{s0_id}, !{d_id}, !"lhs"}}'
                            )
                            new_md_lines.append(
                                f'!{s1_id} = distinct !{{!{s1_id}, !{d_id}, !"rhs"}}'
                            )
                            scope_seq += 1
                            for ln_no in sc.lhs_LoadStoreLines:
                                fn_alias_scopes.setdefault(ln_no, []).append(s0_id)
                                fn_noalias_scopes.setdefault(ln_no, []).append(s1_id)
                                fn_line_to_scope_idx.setdefault(ln_no, set()).add(sc_idx)
                            for ln_no in sc.rhs_LoadStoreLines:
                                fn_alias_scopes.setdefault(ln_no, []).append(s1_id)
                                fn_noalias_scopes.setdefault(ln_no, []).append(s0_id)
                                fn_line_to_scope_idx.setdefault(ln_no, set()).add(sc_idx)
                    else:
                        cur_fn_facts = None
            elif _MOVER_DECL_RE.match(line):
                out_lines[idx] = None
            continue

        # Inside a `define ... { ... }` body:
        if line.startswith("}"):
            if cur_fn_facts is not None and fn_scope_attached:
                stats.alias_scopes_added += len(fn_scope_attached)
            in_define = False
            cur_fn_facts = None
            fn_alias_scopes = {}
            fn_noalias_scopes = {}
            fn_scope_attached = set()
            fn_line_to_scope_idx = {}
            continue

        # 1) Strip / lower `__mover_*` marker calls.
        if "@__mover_" in line:
            repl, used_assume = _rewrite_mover_marker_call(
                line,
                ir_line=ir_line,
                fn_facts=cur_fn_facts,
                stats=stats,
                param_name_to_idx=fn_param_name_to_idx,
                is_gpu_module=is_gpu_module,
            )
            out_lines[idx] = repl
            if used_assume:
                needs_llvm_assume = True
            continue

        if cur_fn_facts is None:
            continue

        m_icmp = _ICMP_ZERO_RE.match(line)
        if m_icmp is not None:
            icmp_dest, icmp_pred, icmp_a, icmp_b = m_icmp.groups()
            if icmp_a == "0" and icmp_b.startswith("%"):
                fn_icmp_zero[icmp_dest] = (icmp_pred, icmp_b)
            elif icmp_b == "0" and icmp_a.startswith("%"):
                fn_icmp_zero[icmp_dest] = (icmp_pred, icmp_a)

        m_sel = _SELECT_NONZERO_RE.match(line)
        if m_sel is not None:
            sel_dest, sel_cond, sel_true, sel_false = m_sel.groups()
            cmp_info = fn_icmp_zero.get(sel_cond)
            if cmp_info is not None:
                cmp_pred, cmp_d = cmp_info
                if (cmp_pred == "eq" and sel_true == "1" and sel_false == cmp_d) or (
                    cmp_pred == "ne" and sel_false == "1" and sel_true == cmp_d
                ):
                    fn_select_nonzero[sel_dest] = cmp_d

        # 2) Gap 2: Upgrade proven `load`/`store` alignments directly on instructions.
        if ir_line in cur_fn_facts.mem_align_upgrades:
            new_align = cur_fn_facts.mem_align_upgrades[ir_line]
            rewritten, count = _ALIGN_TOKEN_RE.subn(rf"\g<1>{new_align}", line, count=1)
            if count == 1:
                out_lines[idx] = rewritten
                stats.mem_aligns_upgraded += 1
            else:
                injected = _inject_mem_align(line, new_align)
                if injected is not None:
                    out_lines[idx] = injected
                    stats.mem_aligns_upgraded += 1

        # 2b) Attach `!alias.scope` / `!noalias` metadata for proven disjoint slice scopes.
        if ir_line in fn_alias_scopes or ir_line in fn_noalias_scopes:
            cur_line = out_lines[idx]
            if (
                cur_line is not None
                and _MEM_OP_RE.search(cur_line)
                and "!alias.scope" not in cur_line
                and "!noalias" not in cur_line
            ):
                suffix_parts: list[str] = []
                if ir_line in fn_alias_scopes:
                    as_list_id = _get_or_create_scope_list(tuple(fn_alias_scopes[ir_line]))
                    suffix_parts.append(f", !alias.scope !{as_list_id}")
                if ir_line in fn_noalias_scopes:
                    na_list_id = _get_or_create_scope_list(tuple(fn_noalias_scopes[ir_line]))
                    suffix_parts.append(f", !noalias !{na_list_id}")
                if suffix_parts:
                    out_lines[idx] = f"{cur_line.rstrip()}{''.join(suffix_parts)}"
                    fn_scope_attached.update(fn_line_to_scope_idx.get(ir_line, ()))

        # 3) Gap 3: Directly fold proven constant branches (`br i1 %c` -> `br i1 true/false`).
        if ir_line in cur_fn_facts.branch_folds:
            const_lit = "true" if cur_fn_facts.branch_folds[ir_line] else "false"
            m_br = _BR_COND_RE.match(line)
            if m_br:
                out_lines[idx] = f"{m_br.group(1)}{const_lit}{m_br.group(3)}"
                stats.branches_folded += 1
                continue

        # 3b) F12: Attach `!llvm.loop.unroll.*` metadata to natural-loop backedges.
        if unroll_mode != "auto" and ir_line in cur_fn_facts.loop_backedge_lines:
            cur_line = out_lines[idx]
            if cur_line is not None and _BR_ANY_RE.match(cur_line) and "!llvm.loop" not in cur_line:
                loop_id = _alloc_md_id()
                unroll_id = _alloc_md_id()
                new_md_lines.append(f"!{loop_id} = distinct !{{!{loop_id}, !{unroll_id}}}")
                if unroll_mode == "disable":
                    new_md_lines.append(f'!{unroll_id} = !{{!"llvm.loop.unroll.disable"}}')
                else:
                    new_md_lines.append(
                        f'!{unroll_id} = !{{!"llvm.loop.unroll.count", i32 {unroll_mode}}}'
                    )
                out_lines[idx] = _append_loop_md(cur_line, loop_id)
                stats.loop_unroll_hints_added += 1

        # 4) F7: Direct per-instruction `sdiv`/`srem` rewrites (0 `@llvm.assume` calls).
        if ir_line in cur_fn_facts.div_rem_rewrites:
            fact = cur_fn_facts.div_rem_rewrites[ir_line]
            m_div = _DIV_REM_RE.match(line)
            if m_div is not None and m_div.group(3) == fact.op and fact.nonneg_operands:
                indent, lhs_assign, op, orig_exact, int_ty, lhs_op, rhs_op, trailing_meta = (
                    m_div.groups()
                )
                exact_kw = " exact" if (op == "sdiv" and (orig_exact or fact.exact_div)) else ""
                if op == "sdiv":
                    if fact.const_pow2_shift is not None:
                        out_lines[idx] = (
                            f"{indent}{lhs_assign}lshr{exact_kw} "
                            f"{int_ty} {lhs_op}, {fact.const_pow2_shift}{trailing_meta}"
                        )
                    elif fact.dynamic_pow2_divisor:
                        needed_cttz_types.add(int_ty)
                        sh = _fresh_ssa("cttz")
                        out_lines[idx] = (
                            f"{indent}{sh} = call {int_ty} @llvm.cttz.{int_ty}"
                            f"({int_ty} {rhs_op}, i1 true){trailing_meta}\n"
                            f"{indent}{lhs_assign}lshr{exact_kw} "
                            f"{int_ty} {lhs_op}, {sh}{trailing_meta}"
                        )
                    else:
                        out_lines[idx] = (
                            f"{indent}{lhs_assign}udiv{exact_kw} "
                            f"{int_ty} {lhs_op}, {rhs_op}{trailing_meta}"
                        )

                    # Mojo lowers `y % d` (`Int.__mod__`) as
                    # `q = sdiv y, d_safe; p = mul q, d; r = sub y, p`. When `y >= 0` and `d`
                    # is proven pow2, lower `r = sub y, p` directly to `and y, d-1` so LLVM
                    # eliminates the redundant multiply/shift and emits bitwise `and`.
                    if (
                        fact.const_pow2_shift is not None or fact.dynamic_pow2_divisor
                    ) and idx + 2 < len(lines):
                        q_ssa = lhs_assign.split("=", 1)[0].strip()
                        m_mul = _MUL_RE.match(lines[idx + 1])
                        m_sub = _SUB_RE.match(lines[idx + 2])
                        if m_mul is not None and m_sub is not None:
                            mul_dest, mul_ty, mul_a, mul_b = m_mul.groups()
                            sub_indent, sub_assign, sub_ty, sub_a, sub_b, sub_meta = m_sub.groups()
                            allowed_d = {rhs_op}
                            if fact.select_divisor_nonzero and rhs_op in fn_select_nonzero:
                                allowed_d.add(fn_select_nonzero[rhs_op])
                            mul_matches = mul_ty == int_ty and (
                                (mul_a == q_ssa and mul_b in allowed_d)
                                or (mul_b == q_ssa and mul_a in allowed_d)
                            )
                            if (
                                mul_matches
                                and sub_ty == int_ty
                                and sub_a == lhs_op
                                and sub_b == mul_dest
                            ):
                                if fact.const_pow2_shift is not None:
                                    mask = (1 << fact.const_pow2_shift) - 1
                                    out_lines[idx + 2] = (
                                        f"{sub_indent}{sub_assign}and {int_ty} {lhs_op}, "
                                        f"{mask}{sub_meta}"
                                    )
                                else:
                                    mask_var = _fresh_ssa("mask")
                                    mask_line = (
                                        f"{sub_indent}{mask_var} = add {int_ty} "
                                        f"{rhs_op}, -1{sub_meta}"
                                    )
                                    out_lines[idx + 2] = (
                                        f"{mask_line}\n"
                                        f"{sub_indent}{sub_assign}and {int_ty} {lhs_op}, "
                                        f"{mask_var}{sub_meta}"
                                    )
                else:
                    if fact.const_pow2_shift is not None:
                        mask = (1 << fact.const_pow2_shift) - 1
                        out_lines[idx] = (
                            f"{indent}{lhs_assign}and {int_ty} {lhs_op}, {mask}{trailing_meta}"
                        )
                    elif fact.dynamic_pow2_divisor:
                        mask_var = _fresh_ssa("mask")
                        out_lines[idx] = (
                            f"{indent}{mask_var} = add {int_ty} {rhs_op}, -1{trailing_meta}\n"
                            f"{indent}{lhs_assign}and {int_ty} {lhs_op}, {mask_var}{trailing_meta}"
                        )
                    else:
                        out_lines[idx] = (
                            f"{indent}{lhs_assign}urem {int_ty} {lhs_op}, {rhs_op}{trailing_meta}"
                        )
                stats.div_rem_rewrites_applied += 1

        # 5) F13: Attach proven per-instruction `nnan`/`ninf` fast-math flags.
        if ir_line in cur_fn_facts.fp_fast_math_flags:
            cur_line = out_lines[idx]
            if cur_line is not None:
                rewritten_fp, changed = _inject_fp_fast_math_flags(
                    cur_line, cur_fn_facts.fp_fast_math_flags[ir_line]
                )
                if changed:
                    out_lines[idx] = rewritten_fp
                    stats.fp_fast_math_added += 1

    final_lines = [ln for ln in out_lines if ln is not None]

    # Insert intrinsic declarations (`@llvm.assume`, `@llvm.cttz.iN`) before attributes/metadata.
    decl_inserts: list[str] = []
    if needs_llvm_assume and not has_llvm_assume_decl:
        decl_inserts.append("declare void @llvm.assume(i1 noundef)")
    for ty in sorted(needed_cttz_types):
        if not any(f"@llvm.cttz.{ty}(" in ln and ln.startswith("declare ") for ln in lines):
            decl_inserts.append(f"declare {ty} @llvm.cttz.{ty}({ty}, i1 immarg)")

    if decl_inserts:
        insert_at = len(final_lines)
        for i, ln in enumerate(final_lines):
            if ln.startswith(("attributes #", "!llvm.", "!0 =")):
                insert_at = i
                break
        for offset, decl in enumerate(decl_inserts):
            final_lines.insert(insert_at + offset, decl)
        final_lines.insert(insert_at + len(decl_inserts), "")

    # Insert cloned `attributes #... = { ... "no-builtin-memcpy" }` before metadata lines.
    if new_attr_lines:
        attr_insert_at = len(final_lines)
        for i, ln in enumerate(final_lines):
            if ln.startswith(("!llvm.", "!0 =")) or _MD_DEF_RE.match(ln):
                attr_insert_at = i
                break
        for offset, attr_ln in enumerate(new_attr_lines):
            final_lines.insert(attr_insert_at + offset, attr_ln)

    # Append newly allocated `!alias.scope` / `!noalias` metadata nodes at module end.
    if new_md_lines:
        final_lines.extend(new_md_lines)

    lowered_text = "\n".join(final_lines) + "\n"
    lowered_text = normalize_llvm_ir_for_opt22(lowered_text)
    return LowerIRResult(ir_text=lowered_text, stats=stats)


# ---------------------------------------------------------------------------
# LLVM 22 Verification, Optimization, and Codegen Drivers
# ---------------------------------------------------------------------------


def find_llvm_tool(tool: str) -> Path:
    """Locate `opt-22` / `llc-22` (falling back to unversioned `opt` / `llc`)."""
    for candidate in (f"{tool}-22", tool):
        found = shutil.which(candidate)
        if found:
            return Path(found)
    raise IRLoweringError(
        f"Could not locate LLVM `{tool}-22` (or `{tool}`) in PATH; install `llvm-22`."
    )


def find_clang_binary() -> Path:
    """Locate a C compiler driver (`clang-22`, `clang`, or `cc`) for linking."""
    for candidate in ("clang-22", "clang", "cc"):
        found = shutil.which(candidate)
        if found:
            return Path(found)
    raise IRLoweringError(
        "Could not locate `clang` (or `clang-22` / `cc`) in PATH for native linking."
    )


def verify_llvm_ir_syntax(ir_text: str) -> None:
    """Run `opt-22 -passes=verify -disable-output` on `ir_text`, raising on any error."""
    opt_bin = find_llvm_tool("opt")
    proc = subprocess.run(
        [str(opt_bin), "-passes=verify", "-disable-output"],
        input=ir_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or "opt verify failed"
        raise IRLoweringError(f"LLVM IR verifier rejected lowered IR:\n{err}")


def optimize_llvm_ir(
    ir_text: str,
    *,
    opt_level: int = 3,
    mcpu: str | None = "native",
) -> str:
    """Run `opt-22 -O<opt_level> -S` on structurally verified LLVM IR."""
    validate_mcpu(mcpu)
    opt_bin = find_llvm_tool("opt")
    cmd = [str(opt_bin), f"-O{opt_level}", "-S"]
    if mcpu is not None and not _is_gpu_ir(ir_text):
        cmd.append(f"-mcpu={mcpu}")
    proc = subprocess.run(
        cmd,
        input=ir_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if "not a recognized processor" in proc.stderr.lower():
        raise IRLoweringError(
            f"LLVM opt -O{opt_level} rejected --mcpu={mcpu!r}:\n{proc.stderr.strip()}"
        )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or "opt optimization failed"
        raise IRLoweringError(f"LLVM opt -O{opt_level} failed:\n{err}")
    return proc.stdout


def _uses_nvptx_short_ptr(ir_text: str) -> bool:
    """Return True if the module's NVPTX datalayout declares 32-bit shared/local pointers."""
    for ln in ir_text.splitlines()[:25]:
        if ln.startswith("target datalayout ="):
            return "p3:32:32" in ln or "p5:32:32" in ln
    return False


def compile_llvm_ir_to_asm(
    ir_text: str,
    *,
    opt_level: int = 3,
    target_accelerator: str | None = None,
    mcpu: str | None = "native",
) -> str:
    """Run `llc-22` on optimized LLVM IR to emit host assembly or NVPTX PTX."""
    if not target_accelerator:
        validate_mcpu(mcpu)
    llc_bin = find_llvm_tool("llc")
    cmd = [str(llc_bin), f"-O{opt_level}"]
    if target_accelerator:
        if target_accelerator.startswith("gfx"):
            cmd.extend(["-march=amdgcn", f"-mcpu={target_accelerator}"])
        else:
            cmd.extend(["-march=nvptx64", f"-mcpu={target_accelerator}"])
            if _uses_nvptx_short_ptr(ir_text):
                cmd.append("-nvptx-short-ptr")
    elif mcpu is not None:
        cmd.append(f"-mcpu={mcpu}")
    proc = subprocess.run(
        cmd,
        input=ir_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if "not a recognized processor" in proc.stderr.lower():
        eff = target_accelerator or mcpu
        raise IRLoweringError(f"LLVM llc rejected target CPU {eff!r}:\n{proc.stderr.strip()}")
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or "llc codegen failed"
        raise IRLoweringError(f"LLVM llc codegen failed:\n{err}")
    return proc.stdout


def compile_llvm_ir_to_object(
    ir_text: str,
    output: Path,
    *,
    opt_level: int = 3,
    mcpu: str | None = "native",
) -> Path:
    """Run `llc-22 -filetype=obj -relocation-model=pic` on optimized LLVM IR."""
    validate_mcpu(mcpu)
    llc_bin = find_llvm_tool("llc")
    cmd = [
        str(llc_bin),
        f"-O{opt_level}",
        "-filetype=obj",
        "-relocation-model=pic",
        "-o",
        str(output),
    ]
    if mcpu is not None:
        cmd.append(f"-mcpu={mcpu}")
    proc = subprocess.run(
        cmd,
        input=ir_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if "not a recognized processor" in proc.stderr.lower():
        output.unlink(missing_ok=True)
        raise IRLoweringError(
            f"LLVM llc object emission rejected --mcpu={mcpu!r}:\n{proc.stderr.strip()}"
        )
    if proc.returncode != 0:
        output.unlink(missing_ok=True)
        err = proc.stderr.strip() or proc.stdout.strip() or "llc object emission failed"
        raise IRLoweringError(f"LLVM llc object emission failed:\n{err}")
    return output


def link_object_with_mojo_rt(
    obj_path: Path,
    output: Path,
    *,
    lib_dir: Path,
    shared: bool = False,
) -> Path:
    """Link a PIC object file against Modular's `libKGENCompilerRTShared` runtime."""
    clang_bin = find_clang_binary()
    cmd = [str(clang_bin)]
    if shared:
        cmd.append("-shared")
    cmd.extend(
        [
            str(obj_path),
            f"-L{lib_dir}",
            f"-Wl,-rpath,{lib_dir}",
            "-lKGENCompilerRTShared",
            "-lm",
            "-lpthread",
            "-ldl",
            "-o",
            str(output),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        output.unlink(missing_ok=True)
        err = proc.stderr.strip() or proc.stdout.strip() or "native link failed"
        raise IRLoweringError(f"Native link against Mojo runtime failed:\n{err}")
    return output
