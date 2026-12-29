"""Verified shared-memory swizzle & padding layout synthesizer (Phase 7, Moonshot 7.1).

Synthesizes bank-conflict-free, aligned, bijective shared-memory layouts for GPU
tiles using finite verified template search over CuTe-style ``Swizzle<B, M, S>``
XOR permutations and minimal row padding, backed by Z3 ``QF_BV`` proofs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import z3

DTYPE_BYTES: dict[str, int] = {
    "float32": 4,
    "bfloat16": 2,
    "float16": 2,
    "float8": 1,
    "int8": 1,
}

AccessPattern = Literal["row", "col", "row_col"]


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@dataclass(frozen=True)
class SwizzleResult:
    """Result of shared-memory swizzle/padding synthesis."""

    status: Literal["ok", "unsat"]
    kind: Literal["identity", "cute_swizzle", "row_pad", "cute_swizzle_pad", "none"]
    params: dict[str, int]
    pad_elems: int
    smem_overhead_pct: float
    mojo_expr: str
    z3_verified: bool
    elapsed_ms: float
    contract_comment: str

    @property
    def ok(self) -> bool:
        return self.z3_verified and self.status == "ok"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "ok": self.ok,
            "kind": self.kind,
            "params": dict(self.params),
            "pad_elems": self.pad_elems,
            "smem_overhead_pct": self.smem_overhead_pct,
            "mojo_expr": self.mojo_expr,
            "z3_verified": self.z3_verified,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "contract_comment": self.contract_comment,
        }

    def format_text(self) -> str:
        if not self.ok:
            return (
                f"mover synth-swizzle: NO CONFLICT-FREE LAYOUT FOUND "
                f"(status={self.status}, elapsed={self.elapsed_ms:.1f} ms)"
            )
        lines = [
            f"mover synth-swizzle: PROVEN ({self.kind})",
            f"  params:   {self.params}",
            f"  pad:      {self.pad_elems} elems ({self.smem_overhead_pct:.2f}% smem overhead)",
            f"  mojo:     var idx = {self.mojo_expr}",
            f"  contract: {self.contract_comment}",
            f"  verified: Z3 QF_BV ({self.elapsed_ms:.1f} ms)",
        ]
        return "\n".join(lines)


def _format_mojo_expr(stride: int, b_bits: int, m_shift: int, r_shift: int) -> str:
    """Format a pure Mojo ``Int`` expression using ONLY ``row`` and ``col``."""
    if b_bits == 0:
        return f"row * {stride} + col"
    b_mask = (1 << b_bits) - 1
    row_bits = f"(row & {b_mask})" if r_shift == 0 else f"((row >> {r_shift}) & {b_mask})"
    swz = row_bits if m_shift == 0 else f"({row_bits} << {m_shift})"
    return f"row * {stride} + (col ^ {swz})"


def _idx_bv(
    row: z3.BitVecRef,
    col: z3.BitVecRef,
    stride: int,
    b_bits: int,
    m_shift: int,
    r_shift: int,
    bv_bits: int,
) -> z3.BitVecRef:
    stride_bv = z3.BitVecVal(stride, bv_bits)
    if b_bits == 0:
        return row * stride_bv + col
    b_mask = z3.BitVecVal((1 << b_bits) - 1, bv_bits)
    shifted_row = row if r_shift == 0 else z3.LShR(row, z3.BitVecVal(r_shift, bv_bits))
    masked_row = shifted_row & b_mask
    swz = masked_row if m_shift == 0 else (masked_row << z3.BitVecVal(m_shift, bv_bits))
    return row * stride_bv + (col ^ swz)


def _bank_collision_expr(
    addr1: z3.BitVecRef,
    addr2: z3.BitVecRef,
    access_bytes: int,
    num_banks: int,
    bv_bits: int,
) -> z3.BoolRef:
    """Exact 2-thread shared-memory bank collision predicate matching ``prover.py``."""
    two = z3.BitVecVal(2, bv_bits)
    bank_mask = z3.BitVecVal(num_banks - 1, bv_bits)
    base1 = z3.LShR(addr1, two)
    base2 = z3.LShR(addr2, two)
    words = max(1, (access_bytes + 3) // 4)
    banks1: list[z3.BitVecRef] = [
        (base1 + z3.BitVecVal(w, bv_bits)) & bank_mask for w in range(words)
    ]
    banks2: list[z3.BitVecRef] = [
        (base2 + z3.BitVecVal(w, bv_bits)) & bank_mask for w in range(words)
    ]
    if access_bytes > 1:
        end1 = z3.LShR(addr1 + z3.BitVecVal(access_bytes - 1, bv_bits), two) & bank_mask
        end2 = z3.LShR(addr2 + z3.BitVecVal(access_bytes - 1, bv_bits), two) & bank_mask
        banks1.append(end1)
        banks2.append(end2)
    return z3.Or([b1 == b2 for b1 in banks1 for b2 in banks2])


def _quick_conflict_check(
    rows: int,
    cols: int,
    stride: int,
    elem_bytes: int,
    width: int,
    access: AccessPattern,
    num_banks: int,
    warp_size: int,
    b_bits: int,
    m_shift: int,
    r_shift: int,
) -> bool:
    """Fast concrete pre-filter (milliseconds) before running the full Z3 QF_BV proof.

    Soundness relies strictly on ``_z3_verify_candidate``; this helper only rejects
    obviously conflicting candidates early so the search finishes in milliseconds.
    """
    access_bytes = width * elem_bytes
    group_size = min(warp_size, max(1, (num_banks * 4) // access_bytes))
    words = max(1, (access_bytes + 3) // 4)
    bank_mask = num_banks - 1
    b_mask = (1 << b_bits) - 1 if b_bits > 0 else 0

    def _eval_idx(r: int, c: int) -> int:
        if b_bits == 0:
            return r * stride + c
        return r * stride + (c ^ (((r >> r_shift) & b_mask) << m_shift))

    if access in ("col", "row_col"):
        limit_r = min(rows, group_size)
        for c_sample in (0, width) if width < cols else (0,):
            seen: set[int] = set()
            for r in range(limit_r):
                idx = _eval_idx(r, c_sample)
                if idx < 0 or idx >= rows * stride:
                    return False
                base_b = (idx * elem_bytes) >> 2
                for w in range(words):
                    b = (base_b + w) & bank_mask
                    if b in seen:
                        return False
                    seen.add(b)

    if access in ("row", "row_col"):
        max_t = min(group_size, cols // width)
        for r_sample in range(min(rows, 8)):
            seen = set()
            for t in range(max_t):
                c = t * width
                idx = _eval_idx(r_sample, c)
                if idx < 0 or idx >= rows * stride:
                    return False
                base_b = (idx * elem_bytes) >> 2
                for w in range(words):
                    b = (base_b + w) & bank_mask
                    if b in seen:
                        return False
                    seen.add(b)
    return True


def _z3_verify_candidate(
    *,
    rows: int,
    cols: int,
    stride: int,
    elem_bytes: int,
    width: int,
    access: AccessPattern,
    num_banks: int,
    warp_size: int,
    align_bytes: int,
    b_bits: int,
    m_shift: int,
    r_shift: int,
    timeout_ms: int = 2000,
) -> bool:
    """Formally prove a candidate layout in Z3 ``QF_BV``.

    Checks all four properties:
      1. In-bounds (``0 <= idx(r, c) < rows * stride``) and bijectivity on
         ``[0, rows) x [0, cols)``.
      2. Row-stride ``align_bytes`` alignment and per-access vector alignment.
      3. Row-access bank-conflict freedom (when ``access in ("row", "row_col")``).
      4. Column-access bank-conflict freedom (when ``access in ("col", "row_col")``).
    """
    access_bytes = width * elem_bytes
    if (stride * elem_bytes) % align_bytes != 0:
        return False

    total_elems = rows * stride
    max_byte_addr = (total_elems + width) * elem_bytes
    bv_bits = 32 if max_byte_addr < (1 << 28) else 64

    rows_bv = z3.BitVecVal(rows, bv_bits)
    cols_bv = z3.BitVecVal(cols, bv_bits)
    total_bv = z3.BitVecVal(total_elems, bv_bits)
    elem_bv = z3.BitVecVal(elem_bytes, bv_bits)
    width_bv = z3.BitVecVal(width, bv_bits)
    zero_bv = z3.BitVecVal(0, bv_bits)

    def _new_solver() -> z3.Solver:
        s = z3.SolverFor("QF_BV")
        s.set("timeout", timeout_ms)
        return s

    # 1. In-bounds + per-access alignment
    r = z3.BitVec("r", bv_bits)
    c = z3.BitVec("c", bv_bits)
    idx_rc = _idx_bv(r, c, stride, b_bits, m_shift, r_shift, bv_bits)

    s_bounds = _new_solver()
    s_bounds.add(z3.ULT(r, rows_bv), z3.ULT(c, cols_bv))
    s_bounds.add(z3.UGE(idx_rc, total_bv))
    if s_bounds.check() != z3.unsat:
        return False

    eff_align = min(align_bytes, access_bytes)
    if eff_align > 1:
        s_align = _new_solver()
        s_align.add(z3.ULT(r, rows_bv), z3.ULT(c, cols_bv))
        if width > 1:
            s_align.add(z3.URem(c, width_bv) == zero_bv)
        s_align.add(((idx_rc * elem_bv) & z3.BitVecVal(eff_align - 1, bv_bits)) != zero_bv)
        if s_align.check() != z3.unsat:
            return False

    # 2. Bijectivity on [0, rows) x [0, cols)
    r1 = z3.BitVec("r1", bv_bits)
    c1 = z3.BitVec("c1", bv_bits)
    r2 = z3.BitVec("r2", bv_bits)
    c2 = z3.BitVec("c2", bv_bits)
    idx1 = _idx_bv(r1, c1, stride, b_bits, m_shift, r_shift, bv_bits)
    idx2 = _idx_bv(r2, c2, stride, b_bits, m_shift, r_shift, bv_bits)
    s_bij = _new_solver()
    s_bij.add(
        z3.ULT(r1, rows_bv),
        z3.ULT(c1, cols_bv),
        z3.ULT(r2, rows_bv),
        z3.ULT(c2, cols_bv),
        z3.Or(r1 != r2, c1 != c2),
        idx1 == idx2,
    )
    if s_bij.check() != z3.unsat:
        return False

    group_size = min(warp_size, max(1, (num_banks * 4) // access_bytes))
    group_is_pow2 = _is_pow2(group_size)
    group_shift = (group_size - 1).bit_length() if group_size > 1 else 0
    warp_bv = z3.BitVecVal(warp_size, bv_bits)
    group_bv = z3.BitVecVal(group_size, bv_bits)
    group_shift_bv = z3.BitVecVal(group_shift, bv_bits)

    # 3. Row-access bank-conflict freedom
    if access in ("row", "row_col"):
        t1 = z3.BitVec("rt1", bv_bits)
        t2 = z3.BitVec("rt2", bv_bits)
        base_c = z3.BitVec("base_c", bv_bits)
        c_t1 = base_c + t1 * width_bv
        c_t2 = base_c + t2 * width_bv
        a1 = _idx_bv(r, c_t1, stride, b_bits, m_shift, r_shift, bv_bits) * elem_bv
        a2 = _idx_bv(r, c_t2, stride, b_bits, m_shift, r_shift, bv_bits) * elem_bv
        same_row_grp = (
            z3.LShR(t1, group_shift_bv) == z3.LShR(t2, group_shift_bv)
            if group_is_pow2
            else z3.UDiv(t1, group_bv) == z3.UDiv(t2, group_bv)
        )
        s_row = _new_solver()
        s_row.add(
            z3.ULT(r, rows_bv),
            z3.ULT(base_c, cols_bv),
            z3.ULT(t1, t2),
            z3.ULT(t2, warp_bv),
            same_row_grp,
            z3.UGE(c_t1, base_c),
            z3.UGE(c_t2, base_c),
            z3.ULE(c_t1 + width_bv, cols_bv),
            z3.ULE(c_t2 + width_bv, cols_bv),
        )
        if width > 1:
            s_row.add(z3.URem(base_c, width_bv) == zero_bv)
        s_row.add(_bank_collision_expr(a1, a2, access_bytes, num_banks, bv_bits))
        if s_row.check() != z3.unsat:
            return False

    # 4. Column-access bank-conflict freedom
    if access in ("col", "row_col"):
        t1 = z3.BitVec("ct1", bv_bits)
        t2 = z3.BitVec("ct2", bv_bits)
        base_r = z3.BitVec("base_r", bv_bits)
        r_t1 = base_r + t1
        r_t2 = base_r + t2
        a1 = _idx_bv(r_t1, c, stride, b_bits, m_shift, r_shift, bv_bits) * elem_bv
        a2 = _idx_bv(r_t2, c, stride, b_bits, m_shift, r_shift, bv_bits) * elem_bv
        same_col_grp = (
            z3.LShR(t1, group_shift_bv) == z3.LShR(t2, group_shift_bv)
            if group_is_pow2
            else z3.UDiv(t1, group_bv) == z3.UDiv(t2, group_bv)
        )
        s_col = _new_solver()
        s_col.add(
            z3.ULT(c, cols_bv),
            z3.ULT(base_r, rows_bv),
            z3.ULT(t1, t2),
            z3.ULT(t2, warp_bv),
            same_col_grp,
            z3.UGE(r_t1, base_r),
            z3.UGE(r_t2, base_r),
            z3.ULT(r_t1, rows_bv),
            z3.ULT(r_t2, rows_bv),
        )
        if group_size > 1:
            if group_is_pow2:
                s_col.add((base_r & z3.BitVecVal(group_size - 1, bv_bits)) == zero_bv)
            else:
                s_col.add(z3.URem(base_r, group_bv) == zero_bv)
        if width > 1:
            s_col.add(z3.URem(c, width_bv) == zero_bv)
        s_col.add(_bank_collision_expr(a1, a2, access_bytes, num_banks, bv_bits))
        if s_col.check() != z3.unsat:
            return False

    return True


def synthesize_swizzle(
    *,
    rows: int,
    cols: int,
    dtype: str,
    width: int,
    access: AccessPattern = "row_col",
    num_banks: int = 32,
    warp_size: int = 32,
    align_bytes: int = 16,
    timeout_ms: int = 2000,
) -> SwizzleResult:
    """Synthesize and formally verify a bank-conflict-free shared-memory layout.

    Raises ``ValueError`` on invalid parameters so the CLI exits with status ``2``.
    Returns a ``SwizzleResult`` with ``z3_verified=True`` (status ``"ok"``) on
    success, or ``z3_verified=False`` (status ``"unsat"``) if no conflict-free
    layout exists within the bounded template space.
    """
    t0 = time.perf_counter()

    if dtype not in DTYPE_BYTES:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; expected one of {sorted(DTYPE_BYTES.keys())}"
        )
    if access not in ("row", "col", "row_col"):
        raise ValueError(
            f"Unsupported access pattern {access!r}; expected 'row', 'col', or 'row_col'"
        )
    if rows <= 0:
        raise ValueError(f"--rows must be positive, got {rows}")
    if cols <= 0:
        raise ValueError(f"--cols must be positive, got {cols}")
    if not _is_pow2(width):
        raise ValueError(f"--width must be a positive power of two, got {width}")
    if not _is_pow2(num_banks):
        raise ValueError(f"--num-banks must be a positive power of two, got {num_banks}")
    if not _is_pow2(warp_size):
        raise ValueError(f"--warp-size must be a positive power of two, got {warp_size}")
    if not _is_pow2(align_bytes):
        raise ValueError(f"--align-bytes must be a positive power of two, got {align_bytes}")

    elem_bytes = DTYPE_BYTES[dtype]
    access_bytes = width * elem_bytes
    contract_comment = f"# @prove_bank_conflict_free[{access_bytes}](p)"

    if width > cols:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SwizzleResult(
            status="unsat",
            kind="none",
            params={},
            pad_elems=0,
            smem_overhead_pct=0.0,
            mojo_expr="",
            z3_verified=False,
            elapsed_ms=elapsed_ms,
            contract_comment=contract_comment,
        )

    # Minimum bit-shift for XOR swizzle so vector accesses stay aligned.
    eff_align = min(align_bytes, access_bytes)
    min_align_elems = max(1, eff_align // elem_bytes)
    min_m_shift = 0
    while (1 << min_m_shift) < min_align_elems or (_is_pow2(width) and (1 << min_m_shift) < width):
        min_m_shift += 1

    # Candidate row-padding values ordered by minimum smem overhead.
    align_stride_elems = max(1, align_bytes // elem_bytes)
    rem = cols % align_stride_elems
    first_pad = 0 if rem == 0 else (align_stride_elems - rem)
    max_pad = max(32, (num_banks * 4) // elem_bytes)
    pad_candidates: list[int] = []
    p_val = first_pad
    while p_val <= max_pad:
        pad_candidates.append(p_val)
        p_val += align_stride_elems

    max_b_bits = min(6, num_banks.bit_length())

    for pad_elems in pad_candidates:
        stride = cols + pad_elems
        # Candidate list at this padding level: identity/row_pad first, then CuTe XOR.
        level_candidates: list[tuple[int, int, int]] = [(0, 0, 0)]
        for b_bits in range(1, max_b_bits + 1):
            for m_shift in range(min_m_shift, min_m_shift + 5):
                block_span = 1 << (b_bits + m_shift)
                if block_span > stride or (stride % block_span) != 0:
                    continue
                for r_shift in range(0, 6):
                    level_candidates.append((b_bits, m_shift, r_shift))

        for b_bits, m_shift, r_shift in level_candidates:
            if not _quick_conflict_check(
                rows=rows,
                cols=cols,
                stride=stride,
                elem_bytes=elem_bytes,
                width=width,
                access=access,
                num_banks=num_banks,
                warp_size=warp_size,
                b_bits=b_bits,
                m_shift=m_shift,
                r_shift=r_shift,
            ):
                continue
            if _z3_verify_candidate(
                rows=rows,
                cols=cols,
                stride=stride,
                elem_bytes=elem_bytes,
                width=width,
                access=access,
                num_banks=num_banks,
                warp_size=warp_size,
                align_bytes=align_bytes,
                b_bits=b_bits,
                m_shift=m_shift,
                r_shift=r_shift,
                timeout_ms=timeout_ms,
            ):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if b_bits == 0 and pad_elems == 0:
                    kind: Literal[
                        "identity", "cute_swizzle", "row_pad", "cute_swizzle_pad", "none"
                    ] = "identity"
                    params: dict[str, int] = {"stride": stride}
                elif b_bits > 0 and pad_elems == 0:
                    kind = "cute_swizzle"
                    params = {
                        "B": b_bits,
                        "M": m_shift,
                        "S": r_shift,
                        "stride": stride,
                    }
                elif b_bits == 0 and pad_elems > 0:
                    kind = "row_pad"
                    params = {"pad_elems": pad_elems, "stride": stride}
                else:
                    kind = "cute_swizzle_pad"
                    params = {
                        "B": b_bits,
                        "M": m_shift,
                        "S": r_shift,
                        "pad_elems": pad_elems,
                        "stride": stride,
                    }
                return SwizzleResult(
                    status="ok",
                    kind=kind,
                    params=params,
                    pad_elems=pad_elems,
                    smem_overhead_pct=round(100.0 * pad_elems / cols, 2),
                    mojo_expr=_format_mojo_expr(stride, b_bits, m_shift, r_shift),
                    z3_verified=True,
                    elapsed_ms=elapsed_ms,
                    contract_comment=contract_comment,
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SwizzleResult(
        status="unsat",
        kind="none",
        params={},
        pad_elems=0,
        smem_overhead_pct=0.0,
        mojo_expr="",
        z3_verified=False,
        elapsed_ms=elapsed_ms,
        contract_comment=contract_comment,
    )
