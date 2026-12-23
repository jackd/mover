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

from mover.divergence import DivergenceWarning
from mover.vir import (
    CallInst,
    ContractInst,
    PtrContractInst,
    UnknownInst,
    VIRFunction,
)

_IMPURE_RAW_PREFIXES = (
    "store ",
    "atomicrmw ",
    "cmpxchg ",
    "fence ",
)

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


def analyze_pure_fn_assumes(fn: VIRFunction) -> list[DivergenceWarning]:
    """Warn if a pure/read-only non-inlined function emits `@llvm.assume` hints."""
    if not fn.is_user_defined or not fn.blocks:
        return []
    if fn.display_name in ("main", "__mojo_main_prototype"):
        return []
    if fn.ret_ty.kind == "void":
        return []

    first_assume_inst: ContractInst | PtrContractInst | None = None

    for blk in fn.blocks:
        for inst in blk.instructions:
            if isinstance(inst, UnknownInst):
                raw = inst.raw.strip()
                if raw.startswith(_IMPURE_RAW_PREFIXES):
                    return []
                if any(tok in raw for tok in _IMPURE_MEM_INTRINSICS):
                    return []
            elif isinstance(inst, CallInst):
                if not _is_pure_callee(inst.callee):
                    return []
            elif isinstance(inst, ContractInst):
                if first_assume_inst is None:
                    first_assume_inst = inst
            elif isinstance(inst, PtrContractInst):
                if inst.kind in ("requires_disjoint_slices", "prove_disjoint_slices"):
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
