"""Static compiler-hint hazard lints beyond GPU warp divergence.

Currently implements:
- `PURE_FN_ASSUME`: Detects pure / read-only non-inlined value-returning functions
  that emit `@llvm.assume` hints. Empirically measured on Mojo 1.3.0 / LLVM 20:
  adding `@llvm.assume` degrades a pure function from `memory(none)` to
  `memory(inaccessiblemem: write)`, preventing LLVM from dead-call-eliminating
  or speculatively hoisting calls in callers. Marking small pure helpers
  `@always_inline` (or hoisting the contract into the caller) avoids this hazard.
"""

from __future__ import annotations

import re

from mover.divergence import DivergenceWarning
from mover.vir import (
    CallInst,
    ContractInst,
    PtrContractInst,
    UnknownInst,
    VIRFunction,
)

_SSA_ASSIGN_PREFIX_RE = re.compile(r'^%(?:"[^"]+"|[^\s=]+)\s*=\s*')

_IMPURE_RAW_PREFIXES = (
    "store ",
    "atomicrmw ",
    "cmpxchg ",
    "fence ",
    "va_arg ",
    "landingpad ",
    "catchpad ",
    "cleanuppad ",
    "load volatile ",
    "load atomic ",
)

_UNKNOWN_CALL_OR_INVOKE_RE = re.compile(r"(?:^|\s)(?:call|invoke|callbr)\s")

_IMPURE_MEM_INTRINSICS = (
    "llvm.memcpy",
    "llvm.memmove",
    "llvm.memset",
)

_PURE_INTRINSIC_PREFIXES = (
    "llvm.smax.",
    "llvm.smin.",
    "llvm.umax.",
    "llvm.umin.",
    "llvm.abs.",
    "llvm.ctlz.",
    "llvm.cttz.",
    "llvm.ctpop.",
    "llvm.fshl.",
    "llvm.fshr.",
    "llvm.bitreverse.",
    "llvm.bswap.",
)


def _is_pure_callee(callee: str) -> bool:
    return callee.startswith(_PURE_INTRINSIC_PREFIXES)


def is_pure_value_function(fn: VIRFunction) -> bool:
    """Return True if `fn` is a pure/read-only value-returning user function.

    Such functions qualify for LLVM `memory(none)` / `memory(read)` inference if no
    `@llvm.assume` calls are emitted inside their body.
    """
    if not fn.is_user_defined or not fn.blocks:
        return False
    if fn.display_name in ("main", "__mojo_main_prototype"):
        return False
    if fn.ret_ty.kind == "void":
        return False

    for blk in fn.blocks:
        for inst in blk.instructions:
            if isinstance(inst, UnknownInst):
                raw = _SSA_ASSIGN_PREFIX_RE.sub("", inst.raw.strip(), count=1).lstrip()
                if raw.startswith(_IMPURE_RAW_PREFIXES):
                    return False
                if any(tok in raw for tok in _IMPURE_MEM_INTRINSICS):
                    return False
                if _UNKNOWN_CALL_OR_INVOKE_RE.search(raw):
                    return False
            elif isinstance(inst, CallInst) and not _is_pure_callee(inst.callee):
                return False
    return True


def analyze_pure_fn_assumes(fn: VIRFunction) -> list[DivergenceWarning]:
    """Warn if a pure/read-only non-inlined function emits `@llvm.assume` hints."""
    if not is_pure_value_function(fn):
        return []

    first_assume_inst: ContractInst | PtrContractInst | None = None

    for blk in fn.blocks:
        for inst in blk.instructions:
            if isinstance(inst, ContractInst):
                if inst.kind == "unreachable" or not inst.emits_assume:
                    continue
                if first_assume_inst is None:
                    first_assume_inst = inst
            elif isinstance(inst, PtrContractInst):
                if not inst.emits_assume or inst.kind in (
                    "ensures_aligned",
                    "ensures_disjoint",
                    "requires_disjoint_slices",
                    "prove_disjoint_slices",
                    "prove_bank_conflict_free",
                    "prove_race_free",
                    "prove_mma_fragment_layout",
                    "prove_tma_swizzle_box",
                ):
                    continue
                if first_assume_inst is None:
                    first_assume_inst = inst

    if first_assume_inst is None:
        return []

    return [
        DivergenceWarning(
            function=fn.display_name,
            loc=first_assume_inst.loc or fn.loc,
            kind=first_assume_inst.kind,
            code="PURE_FN_ASSUME",
            reason=(
                f"`mover.{first_assume_inst.kind}` inside pure non-inlined function "
                f"`{fn.display_name}` degrades LLVM `memory(none)` to "
                "`memory(inaccessiblemem: write)`, blocking caller DCE/speculation; "
                "consider `@always_inline` or hoisting the hint into callers"
            ),
        )
    ]
