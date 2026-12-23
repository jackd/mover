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

Every lowered IR module is structurally verified by `opt-20 -passes=verify`
before running `opt-20 -O<N>` and `llc-20`.
"""

from __future__ import annotations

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


@dataclass
class LowerIRResult:
    """Result of rewriting a single LLVM IR module."""

    ir_text: str
    stats: LoweringStats = field(default_factory=LoweringStats)


# ---------------------------------------------------------------------------
# LLVM 22 -> LLVM 20 Compatibility Shim
# ---------------------------------------------------------------------------

_LIFETIME_CALL_RE = re.compile(r"(call\s+void\s+@llvm\.lifetime\.(?:start|end)\.p0)\(\s*ptr\s+")
_LIFETIME_DECL_RE = re.compile(
    r"(declare\s+void\s+@llvm\.lifetime\.(?:start|end)\.p0)\(\s*ptr([^)]*)\)"
)
_CAPTURES_OTHER_RE = re.compile(r"\bcaptures\([^)]*\)\s*")
_FLOAT_DEC_RE = re.compile(r"\bfloat\s+([-+]?\d+\.\d+e[-+]?\d+)\b")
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


def _normalize_f0x_literal(match: re.Match[str]) -> str:
    f32_val = struct.unpack(">f", struct.pack(">I", int(match.group(1), 16)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", f32_val))[0]
    return f"0x{bits:016X}"


def downgrade_llvm_ir_for_opt20(ir_text: str) -> str:
    """Translate Mojo 1.3.0 (LLVM 22) IR syntax extensions to LLVM 20.

    Empirically verified against both host x86_64 `.ll` and all 13 GPU
    `.nvptx.ll` benchmark kernels emitted by `mojo 1.3.0 --emit llvm -g1`:
      1. Strip `nocreateundeforpoison` (added in LLVM 21).
      2. Rewrite `captures(none)` -> `nocapture` (and drop other `captures(...)`).
      3. Rewrite 1-arg `@llvm.lifetime.{start,end}.p0(ptr ...)` to LLVM 20's
         2-arg `(i64 -1, ptr ...)` / `(i64 immarg, ptr ...)`.
      4. Convert non-exact decimal `float` constants and LLVM 22 `f0x<8-hex>`
         literals to LLVM 20's canonical `0x<16-hex>` double-encoded float32 literal.
    """
    out = ir_text.replace(" nocreateundeforpoison", "")
    out = out.replace("captures(none)", "nocapture")
    out = _CAPTURES_OTHER_RE.sub("", out)
    out = _LIFETIME_CALL_RE.sub(r"\1(i64 -1, ptr ", out)
    out = _LIFETIME_DECL_RE.sub(r"\1(i64 immarg, ptr\2)", out)
    out = _FLOAT_DEC_RE.sub(_normalize_float32_literal, out)
    out = _FLOAT_F0X_RE.sub(_normalize_f0x_literal, out)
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
_BR_COND_RE = re.compile(r"^(\s*br\s+i1\s+)([^\s,]+)(,\s*label\s+.*)$")
_PARAM_VAR_RE = re.compile(r"(\s+%[A-Za-z0-9_.$-]+\s*)$")
_GPU_HW_AXIOM_HEX_PREFIX = "__mover_axiom_hex_4750552068617264776172652067756172616e74656573"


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

    # 1) Rewrite parameter list with proven param ranges, alignments, and nonnull.
    params_start, params_end = m_def.span(3)
    raw_params = m_def.group(3)
    if raw_params.strip() and (
        fn_facts.param_ranges or fn_facts.param_align or fn_facts.param_nonnull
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
    # and GPU hardware coordinate axioms whose ranges already live on sreg intrinsics).
    if callee in (
        "__mover_divergent",
        "__mover_ensures",
        "__mover_invariant",
        "__mover_requires_disjoint_slices",
        "__mover_prove_disjoint_slices",
    ) or callee.startswith(_GPU_HW_AXIOM_HEX_PREFIX):
        return None, False

    args = [a.strip() for a in _split_top_level(raw_args)] if raw_args else []

    # Scalar boolean contracts -> `@llvm.assume(i1 %cond)`
    if (
        callee in ("__mover_requires", "__mover_prove") or callee.startswith("__mover_axiom")
    ) and not callee.startswith(
        (
            "__mover_axiom_aligned",
            "__mover_axiom_nonnull",
            "__mover_axiom_disjoint",
        )
    ):
        if len(args) == 1:
            stats.uniform_assumes_emitted += 1
            return f"{indent}call void @llvm.assume({args[0]}){dbg_suffix}", True
        return None, False

    # Pointer alignment contracts -> `@llvm.assume(i1 true) [ "align"(ptr %p, i64 A) ]`
    if (
        callee in ("__mover_requires_aligned", "__mover_prove_aligned")
        or callee.startswith("__mover_axiom_aligned")
    ) and len(args) == 2:
        stats.operand_bundles_emitted += 1
        return (
            f'{indent}call void @llvm.assume(i1 true) [ "align"({args[0]}, {args[1]}) ]'
            f"{dbg_suffix}",
            True,
        )

    # Pointer disjointness -> `@llvm.assume(i1 true) [ "separate_storage"(ptr %a, ptr %b) ]`
    if (
        callee in ("__mover_requires_disjoint", "__mover_prove_disjoint")
        or callee.startswith("__mover_axiom_disjoint")
    ) and len(args) == 2:
        stats.operand_bundles_emitted += 1
        return (
            f'{indent}call void @llvm.assume(i1 true) [ "separate_storage"({args[0]}, {args[1]}) ]'
            f"{dbg_suffix}",
            True,
        )

    # Pointer non-null contracts -> `@llvm.assume(i1 true) [ "nonnull"(ptr %p) ]`
    if (
        callee in ("__mover_requires_nonnull", "__mover_prove_nonnull")
        or callee.startswith("__mover_axiom_nonnull")
    ) and len(args) == 1:
        stats.operand_bundles_emitted += 1
        return (
            f'{indent}call void @llvm.assume(i1 true) [ "nonnull"({args[0]}) ]{dbg_suffix}',
            True,
        )

    # Any unknown `__mover_*` marker is stripped safely.
    return None, False


def lower_llvm_ir(ir_text: str, facts: ProvenModuleFacts) -> LowerIRResult:
    """Apply verified Z3-proven facts to raw LLVM IR and translate syntax for LLVM 20."""
    lines = ir_text.splitlines()
    out_lines: list[str | None] = list(lines)
    stats = LoweringStats()
    needs_llvm_assume = False
    has_llvm_assume_decl = any("@llvm.assume(" in ln and ln.startswith("declare ") for ln in lines)

    cur_fn_facts: ProvenFunctionFacts | None = None
    in_define = False

    for idx, line in enumerate(lines):
        ir_line = idx + 1  # 1-indexed line number matching `parse_llvm_ir`

        if not in_define:
            if line.startswith("define "):
                m_def = _DEFINE_RE.match(line)
                if m_def:
                    in_define = True
                    linkage_name = _extract_callee_name(m_def.group(2))
                    fn_facts = facts.functions.get(linkage_name)
                    # Guard against cross-file line collisions by checking define_line if recorded.
                    if fn_facts is not None and (
                        fn_facts.ir_define_line == 0 or fn_facts.ir_define_line == ir_line
                    ):
                        cur_fn_facts = fn_facts
                        stats.functions_lowered += 1
                        out_lines[idx] = _rewrite_define_header(line, fn_facts, stats)
                    else:
                        cur_fn_facts = None
            elif _MOVER_DECL_RE.match(line):
                out_lines[idx] = None
            continue

        # Inside a `define ... { ... }` body:
        if line.startswith("}"):
            in_define = False
            cur_fn_facts = None
            continue

        # 1) Strip / lower `__mover_*` marker calls.
        if "@__mover_" in line:
            repl, used_assume = _rewrite_mover_marker_call(
                line, ir_line=ir_line, fn_facts=cur_fn_facts, stats=stats
            )
            out_lines[idx] = repl
            if used_assume:
                needs_llvm_assume = True
            continue

        if cur_fn_facts is None:
            continue

        # 2) Gap 2: Upgrade proven `load`/`store` alignments directly on instructions.
        if ir_line in cur_fn_facts.mem_align_upgrades:
            new_align = cur_fn_facts.mem_align_upgrades[ir_line]
            rewritten, count = _ALIGN_TOKEN_RE.subn(rf"\g<1>{new_align}", line, count=1)
            if count == 1:
                out_lines[idx] = rewritten
                stats.mem_aligns_upgraded += 1
            continue

        # 3) Gap 3: Directly fold proven constant branches (`br i1 %c` -> `br i1 true/false`).
        if ir_line in cur_fn_facts.branch_folds:
            const_lit = "true" if cur_fn_facts.branch_folds[ir_line] else "false"
            m_br = _BR_COND_RE.match(line)
            if m_br:
                out_lines[idx] = f"{m_br.group(1)}{const_lit}{m_br.group(3)}"
                stats.branches_folded += 1

    final_lines = [ln for ln in out_lines if ln is not None]

    # Insert `declare void @llvm.assume(i1 noundef)` if we emitted any assume call.
    if needs_llvm_assume and not has_llvm_assume_decl:
        insert_at = len(final_lines)
        for i, ln in enumerate(final_lines):
            if ln.startswith(("attributes #", "!llvm.", "!0 =")):
                insert_at = i
                break
        final_lines.insert(insert_at, "declare void @llvm.assume(i1 noundef)")
        final_lines.insert(insert_at + 1, "")

    lowered_text = "\n".join(final_lines) + "\n"
    lowered_text = downgrade_llvm_ir_for_opt20(lowered_text)
    return LowerIRResult(ir_text=lowered_text, stats=stats)


# ---------------------------------------------------------------------------
# LLVM 20 Verification, Optimization, and Codegen Drivers
# ---------------------------------------------------------------------------


def find_llvm_tool(tool: str) -> Path:
    """Locate `opt-20` / `llc-20` (falling back to unversioned `opt` / `llc`)."""
    for candidate in (f"{tool}-20", tool):
        found = shutil.which(candidate)
        if found:
            return Path(found)
    raise FileNotFoundError(
        f"Could not locate LLVM `{tool}-20` (or `{tool}`) in PATH; install `llvm-20`."
    )


def verify_llvm_ir_syntax(ir_text: str) -> None:
    """Run `opt-20 -passes=verify -disable-output` on `ir_text`, raising on any error."""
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


def optimize_llvm_ir(ir_text: str, *, opt_level: int = 3) -> str:
    """Run `opt-20 -O<opt_level> -S` on structurally verified LLVM IR."""
    opt_bin = find_llvm_tool("opt")
    proc = subprocess.run(
        [str(opt_bin), f"-O{opt_level}", "-S"],
        input=ir_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or "opt optimization failed"
        raise IRLoweringError(f"LLVM opt -O{opt_level} failed:\n{err}")
    return proc.stdout


def compile_llvm_ir_to_asm(
    ir_text: str,
    *,
    opt_level: int = 3,
    target_accelerator: str | None = None,
) -> str:
    """Run `llc-20` on optimized LLVM IR to emit host assembly or NVPTX PTX."""
    llc_bin = find_llvm_tool("llc")
    cmd = [str(llc_bin), f"-O{opt_level}"]
    if target_accelerator:
        cmd.extend(["-march=nvptx64", f"-mcpu={target_accelerator}"])
    proc = subprocess.run(
        cmd,
        input=ir_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or "llc codegen failed"
        raise IRLoweringError(f"LLVM llc codegen failed:\n{err}")
    return proc.stdout
