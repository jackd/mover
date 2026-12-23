"""Runtime contract primitives for mover.

Controlled at compile time via `-D MOVER_MODE=<mode>`:
  - `off` (default): zero-cost no-op
  - `debug_assert`: lowers contracts to runtime `debug_assert` checks
  - `verify`: lowers contracts to `external_call` marker instructions preserved
    intact in `mojo build --emit llvm -g1` for static verification by `mover verify`
  - `assume`: lowers scalar contracts to `std.sys.intrinsics.assume` and pointer
    contracts directly to LLVM operand bundles (`align`, `separate_storage`,
    `nonnull`) via MLIR `llvm.intr.assume` (intended to be invoked only
    by `mover build` after `mover verify` succeeds)
"""

from std.ffi import external_call
from std.memory import Pointer
from std.sys.defines import get_defined_string
from std.sys.info import size_of
from std.sys.intrinsics import assume

comptime _MOVER_MODE = get_defined_string["MOVER_MODE", "off"]()


def _ptx_safe_axiom_symbol(prefix: String, reason: String) -> String:
    """Encode `reason` as lowercase hex so external_call symbols are valid in PTX/NVPTX."""
    comptime HEX = "0123456789abcdef"
    var out = prefix
    var bytes = reason.as_bytes()
    for i in range(len(bytes)):
        var b = Int(bytes[i])
        var hi = (b >> 4) & 0xF
        var lo = b & 0xF
        out += String(HEX[byte = hi : hi + 1])
        out += String(HEX[byte = lo : lo + 1])
    return out


# ---------------------------------------------------------------------------
# Internal MLIR LLVM operand-bundle helpers (zero ptrtoint overhead!)
# ---------------------------------------------------------------------------


@always_inline
def _to_llvm_ptr[T: AnyType, origin: Origin](p: Pointer[T, origin]) -> __mlir_type.`!llvm.ptr`:
    return __mlir_op.`builtin.unrealized_conversion_cast`[
        _type=__mlir_type.`!llvm.ptr`
    ](__mlir_op.`lit.ref.to_pointer`(p._mlir_value))


@always_inline
def _emit_llvm_assume_align[
    align: Int, T: AnyType, origin: Origin
](p: Pointer[T, origin]):
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    var raw = _to_llvm_ptr(p)
    var ctrue = __mlir_op.`llvm.mlir.constant`[
        _type=__mlir_type.i1, value=__mlir_attr.true
    ]()
    var calign = __mlir_op.`pop.cast_to_builtin`[_type=__mlir_type.i32](
        Int32(align)._mlir_value
    )
    __mlir_op.`llvm.intr.assume`[
        op_bundle_tags=__mlir_attr.`["align"]`,
        op_bundle_sizes=__mlir_attr.`array<i32: 2>`,
    ](ctrue, raw, calign)


@always_inline
def _emit_llvm_assume_nonnull[
    T: AnyType, origin: Origin
](p: Pointer[T, origin]):
    var raw = _to_llvm_ptr(p)
    var ctrue = __mlir_op.`llvm.mlir.constant`[
        _type=__mlir_type.i1, value=__mlir_attr.true
    ]()
    __mlir_op.`llvm.intr.assume`[
        op_bundle_tags=__mlir_attr.`["nonnull"]`,
        op_bundle_sizes=__mlir_attr.`array<i32: 1>`,
    ](ctrue, raw)


@always_inline
def _emit_llvm_assume_separate[
    T1: AnyType, o1: Origin, T2: AnyType, o2: Origin
](p1: Pointer[T1, o1], p2: Pointer[T2, o2]):
    var r1 = _to_llvm_ptr(p1)
    var r2 = _to_llvm_ptr(p2)
    var ctrue = __mlir_op.`llvm.mlir.constant`[
        _type=__mlir_type.i1, value=__mlir_attr.true
    ]()
    __mlir_op.`llvm.intr.assume`[
        op_bundle_tags=__mlir_attr.`["separate_storage"]`,
        op_bundle_sizes=__mlir_attr.`array<i32: 2>`,
    ](ctrue, r1, r2)


# ---------------------------------------------------------------------------
# Scalar / Boolean Contracts
# ---------------------------------------------------------------------------


@always_inline
def requires(cond: Bool):
    """Declare a runtime precondition that all callers must statically prove."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_requires", NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.requires violated")


@always_inline
def ensures(cond: Bool):
    """Declare a runtime postcondition that the enclosing function must prove."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_ensures", NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.ensures violated")


@always_inline
def ensuring[T: Movable](var value: T, cond: Bool) -> T:
    """Assert a postcondition on a return value and return the value."""
    ensures(cond)
    return value^


@always_inline
def prove(cond: Bool):
    """Assert a fact that must be statically proved at this program point."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove", NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.prove violated")


@always_inline
def invariant(cond: Bool):
    """Declare a loop invariant checked on entry and preserved per iteration."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_invariant", NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.invariant violated")


@always_inline
def axiom[reason: StringLiteral](cond: Bool):
    """Declare an explicit, audited trust-boundary assumption (unproved)."""
    comptime if _MOVER_MODE == "verify":
        comptime sym = _ptx_safe_axiom_symbol("__mover_axiom_hex_", String(reason))
        external_call[sym, NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.axiom violated")


# ---------------------------------------------------------------------------
# Pointer Alignment Contracts (lowered to LLVM `["align"(ptr, A)]` bundles)
# ---------------------------------------------------------------------------


@always_inline
def requires_aligned[
    align: Int, T: AnyType, origin: Origin
](p: Pointer[T, origin]):
    """Precondition: pointer `p` is aligned to `align` bytes."""
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_requires_aligned", NoneType](p, Int64(align))
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_align[align](p)
    elif _MOVER_MODE == "debug_assert":
        debug_assert((Int(p) & (align - 1)) == 0, "mover.requires_aligned violated")


@always_inline
def requires_aligned[
    align: Int, T: AnyType, origin: Origin
](s: Span[T, origin]):
    """Precondition: underlying pointer of Span `s` is aligned to `align` bytes."""
    requires_aligned[align](s.unsafe_ptr())


@always_inline
def prove_aligned[
    align: Int, T: AnyType, origin: Origin
](p: Pointer[T, origin]):
    """Obligation: prove pointer `p` is aligned to `align` bytes at this point."""
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_aligned", NoneType](p, Int64(align))
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_align[align](p)
    elif _MOVER_MODE == "debug_assert":
        debug_assert((Int(p) & (align - 1)) == 0, "mover.prove_aligned violated")


@always_inline
def axiom_aligned[
    align: Int, reason: StringLiteral, T: AnyType, origin: Origin
](p: Pointer[T, origin]):
    """Audited trust-boundary axiom: pointer `p` is aligned to `align` bytes."""
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        comptime sym = _ptx_safe_axiom_symbol(
            "__mover_axiom_aligned_hex_", String(reason)
        )
        external_call[sym, NoneType](p, Int64(align))
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_align[align](p)
    elif _MOVER_MODE == "debug_assert":
        debug_assert((Int(p) & (align - 1)) == 0, "mover.axiom_aligned violated")


@always_inline
def axiom_aligned[
    align: Int,
    reason: StringLiteral,
    T: AnyType,
    origin: Origin,
](s: Span[T, origin]):
    """Audited trust-boundary axiom: Span `s` base pointer is aligned to `align` bytes."""
    axiom_aligned[align, reason](s.unsafe_ptr())


# ---------------------------------------------------------------------------
# Pointer Non-Null Contracts (lowered to LLVM `["nonnull"(ptr)]` bundles)
# ---------------------------------------------------------------------------


@always_inline
def requires_nonnull[T: AnyType, origin: Origin](p: Pointer[T, origin]):
    """Precondition: pointer `p` is non-null."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_requires_nonnull", NoneType](p)
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_nonnull(p)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(Int(p) != 0, "mover.requires_nonnull violated")


@always_inline
def prove_nonnull[T: AnyType, origin: Origin](p: Pointer[T, origin]):
    """Obligation: prove pointer `p` is non-null."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_nonnull", NoneType](p)
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_nonnull(p)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(Int(p) != 0, "mover.prove_nonnull violated")


@always_inline
def axiom_nonnull[
    reason: StringLiteral, T: AnyType, origin: Origin
](p: Pointer[T, origin]):
    """Audited trust-boundary axiom: pointer `p` is non-null."""
    comptime if _MOVER_MODE == "verify":
        comptime sym = _ptx_safe_axiom_symbol(
            "__mover_axiom_nonnull_hex_", String(reason)
        )
        external_call[sym, NoneType](p)
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_nonnull(p)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(Int(p) != 0, "mover.axiom_nonnull violated")


# ---------------------------------------------------------------------------
# Pointer Disjointness Contracts (lowered to LLVM `["separate_storage"]`)
# ---------------------------------------------------------------------------


@always_inline
def requires_disjoint[
    T1: AnyType, o1: Origin, T2: AnyType, o2: Origin
](p1: Pointer[T1, o1], p2: Pointer[T2, o2]):
    """Precondition: `p1` and `p2` point to separate, non-aliasing storage."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_requires_disjoint", NoneType](p1, p2)
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_separate(p1, p2)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(Int(p1) != Int(p2), "mover.requires_disjoint violated")


@always_inline
def requires_disjoint[
    T1: AnyType,
    o1: Origin,
    T2: AnyType,
    o2: Origin,
](s1: Span[T1, o1], s2: Span[T2, o2]):
    """Precondition: Spans `s1` and `s2` refer to separate storage allocations."""
    requires_disjoint(s1.unsafe_ptr(), s2.unsafe_ptr())


@always_inline
def prove_disjoint[
    T1: AnyType, o1: Origin, T2: AnyType, o2: Origin
](p1: Pointer[T1, o1], p2: Pointer[T2, o2]):
    """Obligation: prove `p1` and `p2` point to separate storage."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_disjoint", NoneType](p1, p2)
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_separate(p1, p2)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(Int(p1) != Int(p2), "mover.prove_disjoint violated")


@always_inline
def axiom_disjoint[
    reason: StringLiteral, T1: AnyType, o1: Origin, T2: AnyType, o2: Origin
](p1: Pointer[T1, o1], p2: Pointer[T2, o2]):
    """Audited trust-boundary axiom: `p1` and `p2` point to separate storage."""
    comptime if _MOVER_MODE == "verify":
        comptime sym = _ptx_safe_axiom_symbol(
            "__mover_axiom_disjoint_hex_", String(reason)
        )
        external_call[sym, NoneType](p1, p2)
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_separate(p1, p2)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(Int(p1) != Int(p2), "mover.axiom_disjoint violated")


@always_inline
def axiom_disjoint[
    reason: StringLiteral,
    T1: AnyType,
    o1: Origin,
    T2: AnyType,
    o2: Origin,
](s1: Span[T1, o1], s2: Span[T2, o2]):
    """Audited trust-boundary axiom: Spans `s1` and `s2` point to separate storage."""
    axiom_disjoint[reason](s1.unsafe_ptr(), s2.unsafe_ptr())


# ---------------------------------------------------------------------------
# Sub-Slice / Interval Disjointness Contracts (safe even within ONE allocation!)
#
# Unlike `separate_storage` (which in LLVM requires two distinct allocations),
# `disjoint_slices` proves that two byte intervals [p1, p1 + len1 * sz1) and
# [p2, p2 + len2 * sz2) do not overlap—enabling zero-axiom verification of
# split-buffer patterns like SwiGLU (gate = buf[0:d], up = buf[d:2*d]) or
# distinct rows of the same matrix!
# ---------------------------------------------------------------------------


@always_inline
def requires_disjoint_slices[
    T1: AnyType,
    o1: Origin,
    T2: AnyType,
    o2: Origin,
](s1: Span[T1, o1], s2: Span[T2, o2]):
    """Precondition: Spans `s1` and `s2` cover non-overlapping memory intervals."""
    comptime sz1 = size_of[T1]()
    comptime sz2 = size_of[T2]()
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_requires_disjoint_slices", NoneType](
            s1.unsafe_ptr(),
            Int64(len(s1)),
            Int64(sz1),
            s2.unsafe_ptr(),
            Int64(len(s2)),
            Int64(sz2),
        )
    elif _MOVER_MODE == "debug_assert":
        var a0 = UInt(Int(s1.unsafe_ptr()))
        var a1 = a0 + UInt(len(s1) * sz1)
        var b0 = UInt(Int(s2.unsafe_ptr()))
        var b1 = b0 + UInt(len(s2) * sz2)
        debug_assert(
            len(s1) == 0 or len(s2) == 0 or a1 <= b0 or b1 <= a0,
            "mover.requires_disjoint_slices violated",
        )


@always_inline
def prove_disjoint_slices[
    T1: AnyType,
    o1: Origin,
    T2: AnyType,
    o2: Origin,
](s1: Span[T1, o1], s2: Span[T2, o2]):
    """Obligation: prove Spans `s1` and `s2` cover non-overlapping memory intervals."""
    comptime sz1 = size_of[T1]()
    comptime sz2 = size_of[T2]()
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_disjoint_slices", NoneType](
            s1.unsafe_ptr(),
            Int64(len(s1)),
            Int64(sz1),
            s2.unsafe_ptr(),
            Int64(len(s2)),
            Int64(sz2),
        )
    elif _MOVER_MODE == "debug_assert":
        var a0 = UInt(Int(s1.unsafe_ptr()))
        var a1 = a0 + UInt(len(s1) * sz1)
        var b0 = UInt(Int(s2.unsafe_ptr()))
        var b1 = b0 + UInt(len(s2) * sz2)
        debug_assert(
            len(s1) == 0 or len(s2) == 0 or a1 <= b0 or b1 <= a0,
            "mover.prove_disjoint_slices violated",
        )
