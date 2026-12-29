"""Verification IR (VIR) — solver-friendly SSA representation decoupled from LLVM/MLIR.

Phase 1 populates VIR from unoptimized Mojo LLVM IR (`mojo build --emit llvm -g1`).
Phase 2 can populate the exact same VIR directly from MLIR (`kgen`/`pop`/`llvm`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class SourceLoc:
    """Source location mapped back to a Mojo file and line."""

    file: str
    line: int
    column: int = 0

    def format(self) -> str:
        if self.column > 0:
            return f"{self.file}:{self.line}:{self.column}"
        return f"{self.file}:{self.line}"


ObligationStatus = Literal["PROVEN", "FAILED", "UNKNOWN"]
ObligationKind = Literal[
    "prove",
    "ensures",
    "call_requires",
    "invariant_entry",
    "invariant_step",
    "loop_unsupported",
    "divergent_barrier",
]


CandidatePreconditionCategory = Literal[
    "bounds",
    "overflow",
    "alignment",
    "nonnull",
    "disjointness",
    "div_mod",
    "float",
    "callee_precondition",
    "bank_conflict",
    "loop",
]


@dataclass(frozen=True)
class CandidatePrecondition:
    """Structured, machine-actionable missing precondition (never an axiom)."""

    contract_mojo: str
    contract_comment: str
    category: CandidatePreconditionCategory
    confidence: Literal["high", "medium", "low"]
    rationale: str


@dataclass(frozen=True)
class ObligationResult:
    """Verification outcome for a single proof obligation (aliased as `ProofObligation`)."""

    kind: ObligationKind
    function: str
    loc: SourceLoc | None
    status: ObligationStatus
    detail: str
    counterexample: dict[str, int] = field(default_factory=dict)
    callee_loc: SourceLoc | None = None
    callee_snippet: str | None = None
    unknown_reason: str | None = None
    hint: str | None = None
    candidate_preconditions: tuple[CandidatePrecondition, ...] = ()


ProofObligation = ObligationResult


@dataclass(frozen=True)
class VIRType:
    """Simplified value type relevant to scalar/index/float verification."""

    kind: Literal["int", "float", "ptr", "struct", "void", "other"]
    bits: int = 64  # Bit width for int (1..64) or float (16, 32, 64)
    fields: tuple[VIRType, ...] = ()  # Only meaningful when kind == "struct"
    raw: str = ""
    vec_lanes: int = 1  # > 1 for SIMD vector types (e.g. `<4 x float>`)


I1_TYPE = VIRType(kind="int", bits=1)
I64_TYPE = VIRType(kind="int", bits=64)
PTR_TYPE = VIRType(kind="ptr", bits=64)
VOID_TYPE = VIRType(kind="void", bits=0)
OTHER_TYPE = VIRType(kind="other", bits=0)


@dataclass(frozen=True)
class Operand:
    """Either an SSA value name (e.g. '%2') or an integer/bool/float constant."""

    var: str | None = None
    const_int: int | None = None
    const_float: float | None = None
    ty: VIRType = I64_TYPE

    @property
    def is_const(self) -> bool:
        return self.const_int is not None or self.const_float is not None

    def __str__(self) -> str:
        if self.const_int is not None:
            return str(self.const_int)
        if self.const_float is not None:
            return str(self.const_float)
        return self.var or "<undef>"


@dataclass(frozen=True)
class PhiInst:
    dest: str
    ty: VIRType
    incoming: tuple[tuple[Operand, str], ...]  # (operand, predecessor_block_label)
    loc: SourceLoc | None = None


@dataclass(frozen=True)
class BinOpInst:
    dest: str
    op: str  # add, sub, mul, sdiv, udiv, srem, urem, and, or, xor, shl, lshr, ashr
    ty: VIRType
    lhs: Operand
    rhs: Operand
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class ICmpInst:
    dest: str
    pred: str  # eq, ne, slt, sle, sgt, sge, ult, ule, ugt, uge
    ty: VIRType  # operand int type
    lhs: Operand
    rhs: Operand
    loc: SourceLoc | None = None


@dataclass(frozen=True)
class SelectInst:
    dest: str
    ty: VIRType
    cond: Operand
    true_val: Operand
    false_val: Operand
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class CastInst:
    dest: str
    op: str  # zext, sext, trunc, ptrtoint, inttoptr, addrspacecast, bitcast
    src_ty: VIRType
    dst_ty: VIRType
    val: Operand
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class ExtractValueInst:
    dest: str
    ty: VIRType
    agg: Operand
    indices: tuple[int, ...]
    loc: SourceLoc | None = None


@dataclass(frozen=True)
class InsertValueInst:
    dest: str
    agg_ty: VIRType
    agg: Operand
    val: Operand
    indices: tuple[int, ...]
    loc: SourceLoc | None = None


@dataclass(frozen=True)
class IntrinsicInst:
    dest: str
    name: str  # smax, smin, umax, umin, abs, fp_sqrt, fp_maxnum, ...
    ty: VIRType
    args: tuple[Operand, ...]
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class FPBinOpInst:
    """Floating-point binary instruction (`fadd`, `fsub`, `fmul`, `fdiv`, `frem`)."""

    dest: str
    op: str
    ty: VIRType
    lhs: Operand
    rhs: Operand
    fast_math_flags: tuple[str, ...] = ()
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class FPUnaryInst:
    """Floating-point unary instruction (`fneg`)."""

    dest: str
    op: str
    ty: VIRType
    val: Operand
    fast_math_flags: tuple[str, ...] = ()
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class FCmpInst:
    """Floating-point comparison instruction (`fcmp <pred> <ty> <lhs>, <rhs>`)."""

    dest: str
    pred: str
    ty: VIRType
    lhs: Operand
    rhs: Operand
    fast_math_flags: tuple[str, ...] = ()
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class FPContractInst:
    """A `mover` floating-point contract marker (`isfinite`, `positive`, `nonneg`)."""

    kind: Literal[
        "requires_isfinite",
        "prove_isfinite",
        "axiom_isfinite",
        "ensures_isfinite",
        "requires_positive",
        "prove_positive",
        "axiom_positive",
        "ensures_positive",
        "requires_nonneg",
        "prove_nonneg",
        "axiom_nonneg",
        "ensures_nonneg",
    ]
    val: Operand
    is_ptr_elems: bool = False
    reason: str = ""
    loc: SourceLoc | None = None
    ir_line: int = 0
    ptr_elem_ty: str | None = None


@dataclass(frozen=True)
class GepInst:
    """Pointer offset arithmetic (`getelementptr <elem_ty>, ptr <base>, i64 <index>`)."""

    dest: str
    base: Operand
    elem_bytes: int
    index: Operand
    loc: SourceLoc | None = None


@dataclass(frozen=True)
class PtrContractInst:
    """A `mover` pointer contract marker (aligned, nonnull, disjoint, slices, bank_conflict)."""

    kind: Literal[
        "requires_aligned",
        "prove_aligned",
        "axiom_aligned",
        "ensures_aligned",
        "requires_nonnull",
        "prove_nonnull",
        "axiom_nonnull",
        "requires_disjoint",
        "prove_disjoint",
        "axiom_disjoint",
        "ensures_disjoint",
        "requires_disjoint_slices",
        "prove_disjoint_slices",
        "prove_bank_conflict_free",
        "prove_race_free",
        "prove_mma_fragment_layout",
        "prove_tma_swizzle_box",
    ]
    ptr_a: Operand
    ptr_b: Operand | None = None  # Used by *_disjoint / *_disjoint_slices / mma / tma
    len_a: Operand | None = None  # Used by *_disjoint_slices / mma / tma
    len_b: Operand | None = None  # Used by *_disjoint_slices / mma / tma
    elem_bytes_a: int = 1  # Used by *_disjoint_slices
    elem_bytes_b: int = 1  # Used by *_disjoint_slices
    align: int = 0  # Used by *_aligned / prove_tma_swizzle_box (swizzle_bytes)
    access_bytes: int = 4  # Used by prove_bank_conflict_free
    num_banks: int = 32  # Used by prove_bank_conflict_free
    warp_size: int = 32  # Used by prove_bank_conflict_free
    reason: str = ""
    loc: SourceLoc | None = None
    ir_line: int = 0
    emits_assume: bool = True


@dataclass(frozen=True)
class DivergentMarkInst:
    """Marks an SSA value as thread-divergent across a GPU warp/wavefront."""

    val: Operand
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class ContractInst:
    """A `mover` contract marker call."""

    kind: Literal["requires", "ensures", "prove", "invariant", "axiom", "unreachable"]
    cond: Operand
    reason: str = ""
    loc: SourceLoc | None = None
    ir_line: int = 0
    emits_assume: bool = True


@dataclass(frozen=True)
class CallInst:
    """Call to another (non-marker, non-recognized-intrinsic) function."""

    dest: str | None
    ret_ty: VIRType
    callee: str
    args: tuple[Operand, ...]
    loc: SourceLoc | None = None


@dataclass(frozen=True)
class UnknownInst:
    """Conservative placeholder for any unsupported IR op (produces fresh symbolic value)."""

    dest: str | None
    ty: VIRType
    raw: str
    loc: SourceLoc | None = None
    ir_line: int = 0


Instruction = (
    PhiInst
    | BinOpInst
    | ICmpInst
    | SelectInst
    | CastInst
    | ExtractValueInst
    | InsertValueInst
    | GepInst
    | IntrinsicInst
    | FPBinOpInst
    | FPUnaryInst
    | FCmpInst
    | FPContractInst
    | DivergentMarkInst
    | ContractInst
    | PtrContractInst
    | CallInst
    | UnknownInst
)


@dataclass(frozen=True)
class BrTerm:
    target: str
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class CondBrTerm:
    cond: Operand
    true_target: str
    false_target: str
    loc: SourceLoc | None = None
    ir_line: int = 0


@dataclass(frozen=True)
class RetTerm:
    val: Operand | None = None
    loc: SourceLoc | None = None


@dataclass(frozen=True)
class UnreachableTerm:
    loc: SourceLoc | None = None


Terminator = BrTerm | CondBrTerm | RetTerm | UnreachableTerm


@dataclass
class BasicBlock:
    label: str
    instructions: list[Instruction] = field(default_factory=list)
    terminator: Terminator | None = None


@dataclass(frozen=True)
class Param:
    name: str
    ty: VIRType


@dataclass
class VIRFunction:
    name: str  # Full mangled / linkage name
    display_name: str  # Short Mojo function name from !DISubprogram or demangling
    params: list[Param]
    ret_ty: VIRType
    blocks: list[BasicBlock]
    loc: SourceLoc | None = None
    is_user_defined: bool = False
    is_gpu_kernel: bool = False
    ir_define_line: int = 0
    ir_end_line: int = 0

    def block_map(self) -> dict[str, BasicBlock]:
        return {b.label: b for b in self.blocks}


@dataclass
class VIRModule:
    source_file: str
    functions: dict[str, VIRFunction] = field(default_factory=dict)
    global_aligns: dict[str, int] = field(default_factory=dict)
    shared_globals: frozenset[str] = frozenset()
    external_shared_globals: frozenset[str] = frozenset()
    global_strings: dict[str, str] = field(default_factory=dict)
