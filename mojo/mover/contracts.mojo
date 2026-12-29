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
from std.memory import AddressSpace, Pointer
from std.os import abort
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
def _to_llvm_ptr[
    T: AnyType, origin: Origin, address_space: AddressSpace = AddressSpace.generic
](p: Pointer[T, origin, address_space=address_space]) -> __mlir_type.`!llvm.ptr`:
    return __mlir_op.`builtin.unrealized_conversion_cast`[
        _type=__mlir_type.`!llvm.ptr`
    ](__mlir_op.`lit.ref.to_pointer`(p._mlir_value))


@always_inline
def _emit_llvm_assume_align[
    align: Int,
    T: AnyType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[T, origin, address_space=address_space]):
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if address_space == AddressSpace.generic:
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
def _addrspace_sym[base: String, addr_space: AddressSpace]() -> String:
    comptime if addr_space == AddressSpace.generic:
        return base
    elif addr_space == AddressSpace.global:
        return base + "_as1"
    elif addr_space == AddressSpace.shared:
        return base + "_as3"
    elif addr_space == AddressSpace.constant:
        return base + "_as4"
    elif addr_space == AddressSpace.local:
        return base + "_as5"
    else:
        return base + "_as_other"


@always_inline
def _addrspace_pair_sym[
    base: String, as1: AddressSpace, as2: AddressSpace
]() -> String:
    comptime if as1 == AddressSpace.generic and as2 == AddressSpace.generic:
        return base
    return _addrspace_sym[base, as1]() + _addrspace_sym["", as2]()


@always_inline
def requires_aligned[
    align: Int,
    T: AnyType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[T, origin, address_space=address_space]):
    """Precondition: pointer `p` is aligned to `align` bytes."""
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_sym["__mover_requires_aligned", address_space]()
        external_call[sym, NoneType](p, Int64(align))
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_align[align](p)
    elif _MOVER_MODE == "debug_assert":
        comptime if address_space == AddressSpace.generic:
            debug_assert(
                (Int(p) & (align - 1)) == 0, "mover.requires_aligned violated"
            )


@always_inline
def requires_aligned[
    align: Int, T: AnyType, origin: Origin
](s: Span[T, origin]):
    """Precondition: underlying pointer of Span `s` is aligned to `align` bytes."""
    requires_aligned[align](s.unsafe_ptr())


@always_inline
def prove_aligned[
    align: Int,
    T: AnyType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[T, origin, address_space=address_space]):
    """Obligation: prove pointer `p` is aligned to `align` bytes at this point."""
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_sym["__mover_prove_aligned", address_space]()
        external_call[sym, NoneType](p, Int64(align))
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_align[align](p)
    elif _MOVER_MODE == "debug_assert":
        comptime if address_space == AddressSpace.generic:
            debug_assert(
                (Int(p) & (align - 1)) == 0, "mover.prove_aligned violated"
            )


@always_inline
def ensures_aligned[
    align: Int,
    T: AnyType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[T, origin, address_space=address_space]):
    """Postcondition: pointer `p` is aligned to `align` bytes."""
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_sym["__mover_ensures_aligned", address_space]()
        external_call[sym, NoneType](p, Int64(align))
    elif _MOVER_MODE == "debug_assert":
        comptime if address_space == AddressSpace.generic:
            debug_assert(
                (Int(p) & (align - 1)) == 0, "mover.ensures_aligned violated"
            )


@always_inline
def ensures_aligned[
    align: Int, T: AnyType, origin: Origin
](s: Span[T, origin]):
    """Postcondition: underlying pointer of Span `s` is aligned to `align` bytes."""
    ensures_aligned[align](s.unsafe_ptr())


@always_inline
def axiom_aligned[
    align: Int,
    reason: StringLiteral,
    T: AnyType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[T, origin, address_space=address_space]):
    """Audited trust-boundary axiom: pointer `p` is aligned to `align` bytes."""
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        comptime base = _addrspace_sym["__mover_axiom_aligned", address_space]()
        comptime sym = _ptx_safe_axiom_symbol(base + "_hex_", String(reason))
        external_call[sym, NoneType](p, Int64(align))
    elif _MOVER_MODE == "assume":
        _emit_llvm_assume_align[align](p)
    elif _MOVER_MODE == "debug_assert":
        comptime if address_space == AddressSpace.generic:
            debug_assert(
                (Int(p) & (align - 1)) == 0, "mover.axiom_aligned violated"
            )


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
def ensures_disjoint[
    T1: AnyType,
    o1: Origin,
    T2: AnyType,
    o2: Origin,
    as1: AddressSpace = AddressSpace.generic,
    as2: AddressSpace = AddressSpace.generic,
](
    p1: Pointer[T1, o1, address_space=as1],
    p2: Pointer[T2, o2, address_space=as2],
):
    """Postcondition: `p1` and `p2` point to separate, non-aliasing storage."""
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_pair_sym["__mover_ensures_disjoint", as1, as2]()
        external_call[sym, NoneType](p1, p2)
    elif _MOVER_MODE == "debug_assert":
        comptime if as1 == AddressSpace.generic and as2 == AddressSpace.generic:
            debug_assert(Int(p1) != Int(p2), "mover.ensures_disjoint violated")


@always_inline
def ensures_disjoint[
    T1: AnyType, o1: Origin, T2: AnyType, o2: Origin
](s1: Span[T1, o1], s2: Span[T2, o2]):
    """Postcondition: Spans `s1` and `s2` refer to separate storage allocations."""
    ensures_disjoint(s1.unsafe_ptr(), s2.unsafe_ptr())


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


@always_inline
def requires_disjoint_slices[
    T1: AnyType,
    o1: Origin,
    as1: AddressSpace,
    T2: AnyType,
    o2: Origin,
    as2: AddressSpace,
](
    p1: Pointer[T1, o1, address_space=as1],
    len1: Int,
    p2: Pointer[T2, o2, address_space=as2],
    len2: Int,
):
    """Precondition: pointer intervals `[p1, p1 + len1)` and `[p2, p2 + len2)` do not overlap."""
    comptime sz1 = size_of[T1]()
    comptime sz2 = size_of[T2]()
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_pair_sym[
            "__mover_requires_disjoint_slices", as1, as2
        ]()
        external_call[sym, NoneType](
            p1,
            Int64(len1),
            Int64(sz1),
            p2,
            Int64(len2),
            Int64(sz2),
        )
    elif _MOVER_MODE == "debug_assert":
        comptime if as1 == AddressSpace.generic and as2 == AddressSpace.generic:
            var a0 = UInt(Int(p1))
            var a1 = a0 + UInt(len1 * sz1)
            var b0 = UInt(Int(p2))
            var b1 = b0 + UInt(len2 * sz2)
            debug_assert(
                len1 == 0 or len2 == 0 or a1 <= b0 or b1 <= a0,
                "mover.requires_disjoint_slices violated",
            )


@always_inline
def prove_disjoint_slices[
    T1: AnyType,
    o1: Origin,
    as1: AddressSpace,
    T2: AnyType,
    o2: Origin,
    as2: AddressSpace,
](
    p1: Pointer[T1, o1, address_space=as1],
    len1: Int,
    p2: Pointer[T2, o2, address_space=as2],
    len2: Int,
):
    """Obligation: prove pointer intervals `[p1, p1 + len1)` and `[p2, p2 + len2)` do not overlap."""
    comptime sz1 = size_of[T1]()
    comptime sz2 = size_of[T2]()
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_pair_sym[
            "__mover_prove_disjoint_slices", as1, as2
        ]()
        external_call[sym, NoneType](
            p1,
            Int64(len1),
            Int64(sz1),
            p2,
            Int64(len2),
            Int64(sz2),
        )
    elif _MOVER_MODE == "debug_assert":
        comptime if as1 == AddressSpace.generic and as2 == AddressSpace.generic:
            var a0 = UInt(Int(p1))
            var a1 = a0 + UInt(len1 * sz1)
            var b0 = UInt(Int(p2))
            var b1 = b0 + UInt(len2 * sz2)
            debug_assert(
                len1 == 0 or len2 == 0 or a1 <= b0 or b1 <= a0,
                "mover.prove_disjoint_slices violated",
            )


# ---------------------------------------------------------------------------
# GPU Shared-Memory Bank-Conflict Verification
# ---------------------------------------------------------------------------


@always_inline
def prove_bank_conflict_free[
    T: AnyType,
    origin: Origin,
    address_space: AddressSpace,
    //,
    access_bytes: Int = 4,
    num_banks: Int = 32,
    warp_size: Int = 32,
](p: Pointer[T, origin, address_space=address_space]):
    """Obligation: prove pointer `p` is bank-conflict-free across threads in a warp."""
    comptime assert (
        access_bytes > 0 and (access_bytes & (access_bytes - 1)) == 0
    ), "access_bytes must be a positive power of two"
    comptime assert (
        num_banks > 0 and (num_banks & (num_banks - 1)) == 0
    ), "num_banks must be a positive power of two"
    comptime assert (
        warp_size > 0 and (warp_size & (warp_size - 1)) == 0
    ), "warp_size must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_sym[
            "__mover_prove_bank_conflict_free", address_space
        ]()
        external_call[sym, NoneType](
            p, Int64(access_bytes), Int64(num_banks), Int64(warp_size)
        )


# ---------------------------------------------------------------------------
# GPU Shared-Memory Race-Freedom & Tensor-Core / TMA Layout Verification
# ---------------------------------------------------------------------------


@always_inline
def prove_race_free():
    """Obligation: prove all shared-memory accesses in this GPU kernel are race-free."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_race_free", NoneType]()


@always_inline
def prove_mma_fragment_layout[
    shape: StringLiteral,
    operand: StringLiteral,
](lane_id: Int, reg_idx: Int, row: Int, col: Int):
    """Obligation: prove MMA fragment `(row, col)` matches NVIDIA PTX ISA layout."""
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            "__mover_prove_mma_fragment_layout__"
            + String(shape)
            + "__"
            + String(operand)
        )
        external_call[sym, NoneType](
            Int64(lane_id), Int64(reg_idx), Int64(row), Int64(col)
        )


@always_inline
def prove_tma_swizzle_box[
    T: AnyType,
    origin: Origin,
    address_space: AddressSpace,
    //,
    swizzle_bytes: Int = 128,
](
    base_ptr: Pointer[T, origin, address_space=address_space],
    box_rows: Int,
    box_cols: Int,
    elem_bytes: Int,
):
    """Obligation: prove TMA swizzle-box base alignment and row byte-width invariants."""
    comptime assert (
        swizzle_bytes == 32 or swizzle_bytes == 64 or swizzle_bytes == 128
    ), "swizzle_bytes must be 32, 64, or 128"
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_sym[
            "__mover_prove_tma_swizzle_box", address_space
        ]()
        external_call[sym, NoneType](
            base_ptr,
            Int64(swizzle_bytes),
            Int64(box_rows),
            Int64(box_cols),
            Int64(elem_bytes),
        )


# ---------------------------------------------------------------------------
# Floating-Point Value & Buffer Contracts (lowered to per-instruction `nnan`/`ninf`)
# ---------------------------------------------------------------------------


def _fp_simd_suffix[dtype: DType, width: Int]() -> String:
    """PTX-safe mangled suffix `__<dtype>_<width>` to avoid external_call signature collisions."""
    return "__" + String(dtype) + "_" + String(width)


@always_inline
def requires_isfinite(x: SIMD):
    """Precondition: floating-point value/vector `x` is finite (not NaN, not +/-Inf)."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.requires_isfinite requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_requires_isfinite" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert((x - x).eq(0).reduce_and(), "mover.requires_isfinite violated")


@always_inline
def requires_isfinite[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Precondition: floating-point elements loaded through `p` are finite."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.requires_isfinite requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_requires_isfinite_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def requires_isfinite[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Precondition: floating-point elements in Span `s` are finite."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.requires_isfinite requires a Span of a floating-point Scalar type"
    requires_isfinite(s.unsafe_ptr())


@always_inline
def prove_isfinite(x: SIMD):
    """Obligation: prove floating-point value/vector `x` is finite."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.prove_isfinite requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_prove_isfinite" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert((x - x).eq(0).reduce_and(), "mover.prove_isfinite violated")


@always_inline
def prove_isfinite[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Obligation: prove floating-point elements loaded through `p` are finite."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.prove_isfinite requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_prove_isfinite_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def prove_isfinite[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Obligation: prove floating-point elements in Span `s` are finite."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.prove_isfinite requires a Span of a floating-point Scalar type"
    prove_isfinite(s.unsafe_ptr())


@always_inline
def ensures_isfinite(x: SIMD):
    """Postcondition: floating-point value/vector `x` is finite (not NaN, not +/-Inf)."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.ensures_isfinite requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_ensures_isfinite" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert((x - x).eq(0).reduce_and(), "mover.ensures_isfinite violated")


@always_inline
def ensures_isfinite[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Postcondition: floating-point elements loaded through `p` are finite."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.ensures_isfinite requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_ensures_isfinite_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def ensures_isfinite[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Postcondition: floating-point elements in Span `s` are finite."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.ensures_isfinite requires a Span of a floating-point Scalar type"
    ensures_isfinite(s.unsafe_ptr())


@always_inline
def axiom_isfinite[reason: StringLiteral](x: SIMD):
    """Audited trust-boundary axiom: floating-point value/vector `x` is finite."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.axiom_isfinite requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _ptx_safe_axiom_symbol("__mover_axiom_isfinite_hex_", String(reason))
            + _fp_simd_suffix[x.dtype, x.length]()
        )
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert((x - x).eq(0).reduce_and(), "mover.axiom_isfinite violated")


@always_inline
def axiom_isfinite[
    reason: StringLiteral,
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Audited trust-boundary axiom: floating-point elements loaded through `p` are finite."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.axiom_isfinite requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime base = _addrspace_sym[
            "__mover_axiom_isfinite_ptr", address_space
        ]()
        comptime sym = (
            _ptx_safe_axiom_symbol(base + "_hex_", String(reason))
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def axiom_isfinite[
    reason: StringLiteral, dtype: DType, origin: Origin
](s: Span[Scalar[dtype], origin]):
    """Audited trust-boundary axiom: floating-point elements in Span `s` are finite."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.axiom_isfinite requires a Span of a floating-point Scalar type"
    axiom_isfinite[reason](s.unsafe_ptr())


@always_inline
def requires_positive(x: SIMD):
    """Precondition: floating-point value/vector `x` is finite and strictly > 0.0."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.requires_positive requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_requires_positive" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            ((x - x).eq(0) & x.gt(0)).reduce_and(), "mover.requires_positive violated"
        )


@always_inline
def requires_positive[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Precondition: floating-point elements loaded through `p` are finite and > 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.requires_positive requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_requires_positive_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def requires_positive[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Precondition: floating-point elements in Span `s` are finite and > 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.requires_positive requires a Span of a floating-point Scalar type"
    requires_positive(s.unsafe_ptr())


@always_inline
def prove_positive(x: SIMD):
    """Obligation: prove floating-point value/vector `x` is finite and strictly > 0.0."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.prove_positive requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_prove_positive" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            ((x - x).eq(0) & x.gt(0)).reduce_and(), "mover.prove_positive violated"
        )


@always_inline
def prove_positive[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Obligation: prove floating-point elements loaded through `p` are finite and > 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.prove_positive requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_prove_positive_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def prove_positive[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Obligation: prove floating-point elements in Span `s` are finite and > 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.prove_positive requires a Span of a floating-point Scalar type"
    prove_positive(s.unsafe_ptr())


@always_inline
def ensures_positive(x: SIMD):
    """Postcondition: floating-point value/vector `x` is finite and strictly > 0.0."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.ensures_positive requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_ensures_positive" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            ((x - x).eq(0) & x.gt(0)).reduce_and(), "mover.ensures_positive violated"
        )


@always_inline
def ensures_positive[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Postcondition: floating-point elements loaded through `p` are finite and > 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.ensures_positive requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_ensures_positive_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def ensures_positive[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Postcondition: floating-point elements in Span `s` are finite and > 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.ensures_positive requires a Span of a floating-point Scalar type"
    ensures_positive(s.unsafe_ptr())


@always_inline
def axiom_positive[reason: StringLiteral](x: SIMD):
    """Audited trust-boundary axiom: floating-point value/vector `x` is finite and > 0.0."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.axiom_positive requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _ptx_safe_axiom_symbol("__mover_axiom_positive_hex_", String(reason))
            + _fp_simd_suffix[x.dtype, x.length]()
        )
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            ((x - x).eq(0) & x.gt(0)).reduce_and(), "mover.axiom_positive violated"
        )


@always_inline
def axiom_positive[
    reason: StringLiteral,
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Audited trust-boundary axiom: floating-point elements through `p` are finite and > 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.axiom_positive requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime base = _addrspace_sym[
            "__mover_axiom_positive_ptr", address_space
        ]()
        comptime sym = (
            _ptx_safe_axiom_symbol(base + "_hex_", String(reason))
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def axiom_positive[
    reason: StringLiteral, dtype: DType, origin: Origin
](s: Span[Scalar[dtype], origin]):
    """Audited trust-boundary axiom: floating-point elements in Span `s` are finite and > 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.axiom_positive requires a Span of a floating-point Scalar type"
    axiom_positive[reason](s.unsafe_ptr())


@always_inline
def requires_nonneg(x: SIMD):
    """Precondition: floating-point value/vector `x` is finite and >= 0.0."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.requires_nonneg requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_requires_nonneg" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            ((x - x).eq(0) & x.ge(0)).reduce_and(), "mover.requires_nonneg violated"
        )


@always_inline
def requires_nonneg[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Precondition: floating-point elements loaded through `p` are finite and >= 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.requires_nonneg requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_requires_nonneg_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def requires_nonneg[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Precondition: floating-point elements in Span `s` are finite and >= 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.requires_nonneg requires a Span of a floating-point Scalar type"
    requires_nonneg(s.unsafe_ptr())


@always_inline
def prove_nonneg(x: SIMD):
    """Obligation: prove floating-point value/vector `x` is finite and >= 0.0."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.prove_nonneg requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_prove_nonneg" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            ((x - x).eq(0) & x.ge(0)).reduce_and(), "mover.prove_nonneg violated"
        )


@always_inline
def prove_nonneg[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Obligation: prove floating-point elements loaded through `p` are finite and >= 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.prove_nonneg requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_prove_nonneg_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def prove_nonneg[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Obligation: prove floating-point elements in Span `s` are finite and >= 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.prove_nonneg requires a Span of a floating-point Scalar type"
    prove_nonneg(s.unsafe_ptr())


@always_inline
def ensures_nonneg(x: SIMD):
    """Postcondition: floating-point value/vector `x` is finite and >= 0.0."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.ensures_nonneg requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = "__mover_ensures_nonneg" + _fp_simd_suffix[x.dtype, x.length]()
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            ((x - x).eq(0) & x.ge(0)).reduce_and(), "mover.ensures_nonneg violated"
        )


@always_inline
def ensures_nonneg[
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Postcondition: floating-point elements loaded through `p` are finite and >= 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.ensures_nonneg requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _addrspace_sym["__mover_ensures_nonneg_ptr", address_space]()
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def ensures_nonneg[dtype: DType, origin: Origin](s: Span[Scalar[dtype], origin]):
    """Postcondition: floating-point elements in Span `s` are finite and >= 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.ensures_nonneg requires a Span of a floating-point Scalar type"
    ensures_nonneg(s.unsafe_ptr())


@always_inline
def axiom_nonneg[reason: StringLiteral](x: SIMD):
    """Audited trust-boundary axiom: floating-point value/vector `x` is finite and >= 0.0."""
    comptime assert (
        x.dtype.is_floating_point()
    ), "mover.axiom_nonneg requires a floating-point SIMD/Scalar value"
    comptime if _MOVER_MODE == "verify":
        comptime sym = (
            _ptx_safe_axiom_symbol("__mover_axiom_nonneg_hex_", String(reason))
            + _fp_simd_suffix[x.dtype, x.length]()
        )
        external_call[sym, NoneType](x)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            ((x - x).eq(0) & x.ge(0)).reduce_and(), "mover.axiom_nonneg violated"
        )


@always_inline
def axiom_nonneg[
    reason: StringLiteral,
    dtype: DType,
    origin: Origin,
    address_space: AddressSpace = AddressSpace.generic,
](p: Pointer[Scalar[dtype], origin, address_space=address_space]):
    """Audited trust-boundary axiom: floating-point elements through `p` are finite and >= 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.axiom_nonneg requires a pointer to a floating-point Scalar type"
    comptime if _MOVER_MODE == "verify":
        comptime base = _addrspace_sym[
            "__mover_axiom_nonneg_ptr", address_space
        ]()
        comptime sym = (
            _ptx_safe_axiom_symbol(base + "_hex_", String(reason))
            + _fp_simd_suffix[dtype, 1]()
        )
        external_call[sym, NoneType](p)


@always_inline
def axiom_nonneg[
    reason: StringLiteral, dtype: DType, origin: Origin
](s: Span[Scalar[dtype], origin]):
    """Audited trust-boundary axiom: floating-point elements in Span `s` are finite and >= 0.0."""
    comptime assert (
        dtype.is_floating_point()
    ), "mover.axiom_nonneg requires a Span of a floating-point Scalar type"
    axiom_nonneg[reason](s.unsafe_ptr())


# ---------------------------------------------------------------------------
# Verified Mojo-Level Intrinsics (Z3-proven in `verify`, native in `assume`)
# ---------------------------------------------------------------------------
#
# These intrinsics pair a Z3-verified proof obligation (in `MOVER_MODE=verify`)
# with direct native Mojo lowering (in `MOVER_MODE=assume`), allowing kernels
# to run through stock `mojo build -O3` (retaining 100% of Modular's in-tree
# MLIR/KGEN GPU compiler pipeline) with zero unproven assumptions in `off` mode.


@always_inline
def _log2_pow2[n: Int]() -> Int:
    var v = n
    var s = 0
    while v > 1:
        v >>= 1
        s += 1
    return s


@always_inline
def _prove_aligned_sym[addr_space: AddressSpace]() -> String:
    return _addrspace_sym["__mover_prove_aligned", addr_space]()


@always_inline
def verified_load[
    width: Int,
    align: Int = 16,
    dtype: DType = DType.float32,
    origin: Origin = ImmAnyOrigin,
    address_space: AddressSpace = AddressSpace.generic,
](
    p: Pointer[Scalar[dtype], origin, address_space=address_space],
    offset: Int = 0,
) -> SIMD[dtype, width]:
    """Load `SIMD[dtype, width]` with Z3-proven `align`-byte alignment.

    - `off`: safe unaligned load (`alignment=1`)
    - `debug_assert`: runtime alignment check (on generic pointers) + aligned load
    - `verify`: emits `prove_aligned[align](p + offset)` for Z3 + unaligned load
    - `assume`: native `unsafe_load[width=width, alignment=align](offset)`
    """
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_sym[
            "__mover_prove_aligned_noassume", address_space
        ]()
        external_call[sym, NoneType](p.unsafe_offset(offset), Int64(align))
        return p.unsafe_load[width=width, alignment=1](offset)
    elif _MOVER_MODE == "assume":
        return p.unsafe_load[width=width, alignment=align](offset)
    elif _MOVER_MODE == "debug_assert":
        comptime if address_space == AddressSpace.generic:
            debug_assert(
                (Int(p.unsafe_offset(offset)) & (align - 1)) == 0,
                "mover.verified_load alignment violated",
            )
        return p.unsafe_load[width=width, alignment=align](offset)
    else:
        return p.unsafe_load[width=width, alignment=1](offset)


@always_inline
def verified_store[
    width: Int,
    align: Int = 16,
    dtype: DType = DType.float32,
    origin: MutOrigin = MutAnyOrigin,
    address_space: AddressSpace = AddressSpace.generic,
](
    p: Pointer[Scalar[dtype], origin, address_space=address_space],
    offset: Int,
    val: SIMD[dtype, width],
):
    """Store `SIMD[dtype, width]` with Z3-proven `align`-byte alignment.

    - `off`: safe unaligned store (`alignment=1`)
    - `debug_assert`: runtime alignment check (on generic pointers) + aligned store
    - `verify`: emits `prove_aligned[align](p + offset)` for Z3 + unaligned store
    - `assume`: native `unsafe_store[width=width, alignment=align](offset, val)`
    """
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        comptime sym = _addrspace_sym[
            "__mover_prove_aligned_noassume", address_space
        ]()
        external_call[sym, NoneType](p.unsafe_offset(offset), Int64(align))
        p.unsafe_store[width=width, alignment=1](offset, val)
    elif _MOVER_MODE == "assume":
        p.unsafe_store[width=width, alignment=align](offset, val)
    elif _MOVER_MODE == "debug_assert":
        comptime if address_space == AddressSpace.generic:
            debug_assert(
                (Int(p.unsafe_offset(offset)) & (align - 1)) == 0,
                "mover.verified_store alignment violated",
            )
        p.unsafe_store[width=width, alignment=align](offset, val)
    else:
        p.unsafe_store[width=width, alignment=1](offset, val)


@always_inline
def verified_div_pow2[divisor: Int](x: Int) -> Int:
    """Divide `x` by compile-time power-of-two `divisor` with Z3-proven `x >= 0`.

    - `off`: exact Mojo floor division (`x // divisor`)
    - `debug_assert`: runtime `x >= 0` check + single-cycle right shift
    - `verify`: emits `prove(x >= 0)` for Z3 + `x // divisor`
    - `assume`: native `x >> log2(divisor)` (eliminates `sdiv` in `mojo build -O3`)
    """
    comptime assert (
        divisor > 0 and (divisor & (divisor - 1)) == 0
    ), "divisor must be a positive power of two"
    comptime shift = _log2_pow2[divisor]()
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_noassume", NoneType](x >= 0)
        return x >> shift
    elif _MOVER_MODE == "assume":
        return x >> shift
    elif _MOVER_MODE == "debug_assert":
        debug_assert(x >= 0, "mover.verified_div_pow2 requires x >= 0")
        return x >> shift
    else:
        return x // divisor


@always_inline
def verified_mod_pow2[divisor: Int](x: Int) -> Int:
    """Compute `x % divisor` for power-of-two `divisor` with Z3-proven `x >= 0`.

    - `off`: exact Mojo floor modulo (`x % divisor`)
    - `debug_assert`: runtime `x >= 0` check + single-cycle bitmask
    - `verify`: emits `prove(x >= 0)` for Z3 + `x & (divisor - 1)`
    - `assume`: native `x & (divisor - 1)` (eliminates `srem` in `mojo build -O3`)
    """
    comptime assert (
        divisor > 0 and (divisor & (divisor - 1)) == 0
    ), "divisor must be a positive power of two"
    comptime mask = divisor - 1
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_noassume", NoneType](x >= 0)
        return x & mask
    elif _MOVER_MODE == "assume":
        return x & mask
    elif _MOVER_MODE == "debug_assert":
        debug_assert(x >= 0, "mover.verified_mod_pow2 requires x >= 0")
        return x & mask
    else:
        return x % divisor


@always_inline
def verified_unreachable():
    """Assert that this program point is statically unreachable.

    - `off`: safe trap/abort (`std.os.abort`, lowers to PTX `trap; exit;` on GPU)
    - `debug_assert`: runtime `debug_assert(False, ...)`
    - `verify`: emits `__mover_unreachable` marker (PROVEN if path-UNSAT, FAILED with counterexample if reachable)
    - `assume`: lowers to `assume(False)` so LLVM eliminates the dead branch completely
    """
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_unreachable", NoneType]()
    elif _MOVER_MODE == "assume":
        assume(False)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(False, "mover.verified_unreachable reached")
    else:
        abort("mover.verified_unreachable reached")


@always_inline
def verified_inbounds_load[
    T: Copyable, origin: Origin
](s: Span[T, origin], idx: Int) -> T:
    """Bounds-verified scalar load from `Span[T, origin]` at index `idx`."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_noassume", NoneType](
            idx >= 0 and idx < len(s)
        )
        return s.unsafe_get(idx).copy()
    elif _MOVER_MODE == "assume":
        return s.unsafe_get(idx).copy()
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            idx >= 0 and idx < len(s), "mover.verified_inbounds_load out of bounds"
        )
        return s.unsafe_get(idx).copy()
    else:
        if idx < 0 or idx >= len(s):
            abort("mover.verified_inbounds_load out of bounds")
        return s.unsafe_get(idx).copy()


@always_inline
def verified_inbounds_load[
    width: Int,
    align: Int = 1,
    dtype: DType = DType.float32,
    origin: Origin = ImmAnyOrigin,
](s: Span[Scalar[dtype], origin], idx: Int) -> SIMD[dtype, width]:
    """Bounds- and optionally alignment-verified SIMD load from `Span[Scalar[dtype]]`."""
    comptime assert width > 0, "SIMD width must be positive"
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_noassume", NoneType](
            idx >= 0 and len(s) >= width and idx <= len(s) - width
        )
        comptime if align > 1:
            external_call["__mover_prove_aligned_noassume", NoneType](
                s.unsafe_ptr().unsafe_offset(idx), Int64(align)
            )
        return s.unsafe_ptr().unsafe_load[width=width, alignment=1](idx)
    elif _MOVER_MODE == "assume":
        return s.unsafe_ptr().unsafe_load[width=width, alignment=align](idx)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            idx >= 0 and len(s) >= width and idx <= len(s) - width,
            "mover.verified_inbounds_load out of bounds",
        )
        comptime if align > 1:
            debug_assert(
                (Int(s.unsafe_ptr().unsafe_offset(idx)) & (align - 1)) == 0,
                "mover.verified_inbounds_load alignment violated",
            )
        return s.unsafe_ptr().unsafe_load[width=width, alignment=align](idx)
    else:
        if idx < 0 or len(s) < width or idx > len(s) - width:
            abort("mover.verified_inbounds_load out of bounds")
        return s.unsafe_ptr().unsafe_load[width=width, alignment=1](idx)


@always_inline
def verified_inbounds_load[
    width: Int = 1,
    align: Int = 1,
    dtype: DType = DType.float32,
    origin: Origin = ImmAnyOrigin,
    address_space: AddressSpace = AddressSpace.generic,
](
    p: Pointer[Scalar[dtype], origin, address_space=address_space],
    length: Int,
    idx: Int,
) -> SIMD[dtype, width]:
    """Bounds- and optionally alignment-verified load from `(Pointer, length, idx)`."""
    comptime assert width > 0, "SIMD width must be positive"
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_noassume", NoneType](
            idx >= 0 and length >= width and idx <= length - width
        )
        comptime if align > 1:
            comptime sym = _addrspace_sym[
                "__mover_prove_aligned_noassume", address_space
            ]()
            external_call[sym, NoneType](p.unsafe_offset(idx), Int64(align))
        return p.unsafe_load[width=width, alignment=1](idx)
    elif _MOVER_MODE == "assume":
        return p.unsafe_load[width=width, alignment=align](idx)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            idx >= 0 and length >= width and idx <= length - width,
            "mover.verified_inbounds_load out of bounds",
        )
        comptime if align > 1 and address_space == AddressSpace.generic:
            debug_assert(
                (Int(p.unsafe_offset(idx)) & (align - 1)) == 0,
                "mover.verified_inbounds_load alignment violated",
            )
        return p.unsafe_load[width=width, alignment=align](idx)
    else:
        if idx < 0 or length < width or idx > length - width:
            abort("mover.verified_inbounds_load out of bounds")
        return p.unsafe_load[width=width, alignment=1](idx)


@always_inline
def verified_inbounds_store[
    T: Copyable & Deinitable, origin: MutOrigin
](s: Span[T, origin], idx: Int, val: T):
    """Bounds-verified scalar store into `Span[T, origin]` at index `idx`."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_noassume", NoneType](
            idx >= 0 and idx < len(s)
        )
        s.unsafe_get(idx) = val.copy()
    elif _MOVER_MODE == "assume":
        s.unsafe_get(idx) = val.copy()
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            idx >= 0 and idx < len(s),
            "mover.verified_inbounds_store out of bounds",
        )
        s.unsafe_get(idx) = val.copy()
    else:
        if idx < 0 or idx >= len(s):
            abort("mover.verified_inbounds_store out of bounds")
        s.unsafe_get(idx) = val.copy()


@always_inline
def verified_inbounds_store[
    width: Int,
    align: Int = 1,
    dtype: DType = DType.float32,
    origin: MutOrigin = MutAnyOrigin,
](s: Span[Scalar[dtype], origin], idx: Int, val: SIMD[dtype, width]):
    """Bounds- and optionally alignment-verified SIMD store into `Span[Scalar[dtype]]`."""
    comptime assert width > 0, "SIMD width must be positive"
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_noassume", NoneType](
            idx >= 0 and len(s) >= width and idx <= len(s) - width
        )
        comptime if align > 1:
            external_call["__mover_prove_aligned_noassume", NoneType](
                s.unsafe_ptr().unsafe_offset(idx), Int64(align)
            )
        s.unsafe_ptr().unsafe_store[width=width, alignment=1](idx, val)
    elif _MOVER_MODE == "assume":
        s.unsafe_ptr().unsafe_store[width=width, alignment=align](idx, val)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            idx >= 0 and len(s) >= width and idx <= len(s) - width,
            "mover.verified_inbounds_store out of bounds",
        )
        comptime if align > 1:
            debug_assert(
                (Int(s.unsafe_ptr().unsafe_offset(idx)) & (align - 1)) == 0,
                "mover.verified_inbounds_store alignment violated",
            )
        s.unsafe_ptr().unsafe_store[width=width, alignment=align](idx, val)
    else:
        if idx < 0 or len(s) < width or idx > len(s) - width:
            abort("mover.verified_inbounds_store out of bounds")
        s.unsafe_ptr().unsafe_store[width=width, alignment=1](idx, val)


@always_inline
def verified_inbounds_store[
    width: Int = 1,
    align: Int = 1,
    dtype: DType = DType.float32,
    origin: MutOrigin = MutAnyOrigin,
    address_space: AddressSpace = AddressSpace.generic,
](
    p: Pointer[Scalar[dtype], origin, address_space=address_space],
    length: Int,
    idx: Int,
    val: SIMD[dtype, width],
):
    """Bounds- and optionally alignment-verified store into `(Pointer, length, idx, val)`."""
    comptime assert width > 0, "SIMD width must be positive"
    comptime assert (
        align > 0 and (align & (align - 1)) == 0
    ), "alignment must be a positive power of two"
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove_noassume", NoneType](
            idx >= 0 and length >= width and idx <= length - width
        )
        comptime if align > 1:
            comptime sym = _addrspace_sym[
                "__mover_prove_aligned_noassume", address_space
            ]()
            external_call[sym, NoneType](p.unsafe_offset(idx), Int64(align))
        p.unsafe_store[width=width, alignment=1](idx, val)
    elif _MOVER_MODE == "assume":
        p.unsafe_store[width=width, alignment=align](idx, val)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(
            idx >= 0 and length >= width and idx <= length - width,
            "mover.verified_inbounds_store out of bounds",
        )
        comptime if align > 1 and address_space == AddressSpace.generic:
            debug_assert(
                (Int(p.unsafe_offset(idx)) & (align - 1)) == 0,
                "mover.verified_inbounds_store alignment violated",
            )
        p.unsafe_store[width=width, alignment=align](idx, val)
    else:
        if idx < 0 or length < width or idx > length - width:
            abort("mover.verified_inbounds_store out of bounds")
        p.unsafe_store[width=width, alignment=1](idx, val)
