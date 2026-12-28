"""Tests for F25: Interprocedural Pointer & Floating-Point Summaries.

Covers `ensures_aligned`, `ensures_disjoint`, `ensures_isfinite`,
`ensures_positive`, and `ensures_nonneg` across `@no_inline` helper boundaries
in both pure-Mojo and `--comments` modes (body-level & signature-level `result`),
downstream LLVM lowering (`align 16`, `nnan ninf`), and negative soundness tests.
"""

from __future__ import annotations

from pathlib import Path

from mover.pipeline import lower_verified, verify_file


def test_interproc_pointer_ensures_aligned_disjoint_and_lower(tmp_path: Path) -> None:
    """Verified pointer/Span `ensures_aligned` & `ensures_disjoint` propagate to caller & IR."""
    src = """\
from std.memory import Pointer, stack_allocation
from mover import (
    ensures_aligned,
    ensures_disjoint,
    prove_aligned,
    prove_disjoint,
    requires,
    requires_aligned,
    requires_disjoint,
    verified_load,
)

@no_inline
def advance_aligned_ptr(
    p: Pointer[Float32, MutAnyOrigin],
    k: Int,
) -> Pointer[Float32, MutAnyOrigin]:
    requires(k >= 0 and k <= 64)
    requires_aligned[16](p)
    var out = p.unsafe_offset(k * 4)
    ensures_aligned[16](out)
    return out

@no_inline
def advance_aligned_span(
    s: Span[Float32, MutAnyOrigin],
    k: Int,
) -> Span[Float32, MutAnyOrigin]:
    requires(k >= 0 and k * 4 <= len(s))
    requires_aligned[16](s)
    var out = Span[Float32, MutAnyOrigin](
        unsafe_ptr=s.unsafe_ptr().unsafe_offset(k * 4),
        length=len(s) - k * 4,
    )
    ensures_aligned[16](out)
    return out

@no_inline
def select_disjoint_ptr(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
) -> Pointer[Float32, MutAnyOrigin]:
    requires_disjoint(a, b)
    var out = a.unsafe_offset(4)
    ensures_disjoint(out, b)
    return out

@no_inline
def caller_no_local_align(
    p: Pointer[Float32, MutAnyOrigin],
) -> Float32:
    requires_aligned[16](p)
    var q = advance_aligned_ptr(p, 2)
    return q.unsafe_load[width=4, alignment=1](0)[0]

@no_inline
def caller_proves_all(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    s: Span[Float32, MutAnyOrigin],
) -> Float32:
    requires_aligned[16](a)
    requires_aligned[16](s)
    requires_disjoint(a, b)
    requires(len(s) >= 16)
    var pa = advance_aligned_ptr(a, 1)
    prove_aligned[16](pa)
    var v = verified_load[4, 16](pa, 0)
    var sp = advance_aligned_span(s, 1)
    prove_aligned[16](sp.unsafe_ptr())
    var dp = select_disjoint_ptr(a, b)
    prove_disjoint(dp, b)
    return v[0]

def main():
    var a = stack_allocation[16, Float32, alignment=16]()
    var b = stack_allocation[16, Float32, alignment=16]()
    requires_aligned[16](a)
    requires_aligned[16](b)
    requires_disjoint(a, b)
    var s = Span[Float32, MutAnyOrigin](unsafe_ptr=a, length=16)
    _ = caller_no_local_align(a)
    _ = caller_proves_all(a, b, s)
"""
    p = tmp_path / "interproc_ptr.mojo"
    p.write_text(src, encoding="utf-8")

    rep = verify_file(p)
    assert rep.ok, f"Expected interprocedural pointer summaries to pass, got: {rep.obligations}"
    assert any(
        ob.kind == "ensures" and "ensures_aligned" in ob.detail and ob.status == "PROVEN"
        for ob in rep.obligations
    )
    assert any(
        ob.kind == "ensures" and "ensures_disjoint" in ob.detail and ob.status == "PROVEN"
        for ob in rep.obligations
    )

    # Lowering: caller_no_local_align must get `align 16` on its vector load and strip markers.
    out_ll = tmp_path / "interproc_ptr.ll"
    lower_res = lower_verified(p, out_ll, emit="llvm")
    assert lower_res.verification.ok
    ll_text = out_ll.read_text(encoding="utf-8")
    assert "__mover_ensures_aligned" not in ll_text
    assert "__mover_ensures_disjoint" not in ll_text
    assert "align 16" in ll_text


def test_interproc_fp_ensures_return_and_mutated_ptr_and_lower(tmp_path: Path) -> None:
    """Verified FP `ensures_*` propagate for returns & mutated buffers + `nnan`/`ninf`."""
    src = """\
from std.memory import Pointer, stack_allocation
from mover import (
    ensures_isfinite,
    ensures_nonneg,
    ensures_positive,
    prove_isfinite,
    prove_nonneg,
    prove_positive,
    requires,
    requires_isfinite,
)

@no_inline
def make_positive(n: Int) -> Float32:
    requires(n > 0)
    var y = Float32(n)
    ensures_positive(y)
    return y

@no_inline
def make_nonneg(x: Float32) -> Float32:
    requires_isfinite(x)
    var y = abs(x)
    ensures_nonneg(y)
    return y

@no_inline
def fill_finite_inplace(out_ptr: Pointer[Float32, MutAnyOrigin], x: Float32):
    requires_isfinite(out_ptr)
    requires_isfinite(x)
    out_ptr[0] = x
    ensures_isfinite(out_ptr)

@no_inline
def caller_fp(
    buf: Pointer[Float32, MutAnyOrigin],
    x: Float32,
    n: Int,
) -> Float32:
    requires_isfinite(buf)
    requires_isfinite(x)
    requires(n > 0)
    var pos = make_positive(n)
    prove_positive(pos)
    var nn = make_nonneg(x)
    prove_nonneg(nn)
    fill_finite_inplace(buf, x)
    prove_isfinite(buf)
    var loaded = buf[0]
    return (loaded / pos) + nn

def main():
    var buf = stack_allocation[4, Float32]()
    requires_isfinite(buf)
    print(caller_fp(buf, Float32(3.0), 4))
"""
    p = tmp_path / "interproc_fp.mojo"
    p.write_text(src, encoding="utf-8")

    rep = verify_file(p)
    assert rep.ok, f"Expected interprocedural FP summaries to pass, got: {rep.obligations}"
    assert any(
        ob.kind == "ensures" and "ensures_positive" in ob.detail and ob.status == "PROVEN"
        for ob in rep.obligations
    )
    assert any(
        ob.kind == "ensures" and "ensures_nonneg" in ob.detail and ob.status == "PROVEN"
        for ob in rep.obligations
    )
    assert any(
        ob.kind == "ensures" and "ensures_isfinite" in ob.detail and ob.status == "PROVEN"
        for ob in rep.obligations
    )

    # Lowering: `caller_fp`'s `fdiv` on `(loaded + nn) / pos` must receive `nnan`!
    out_ll = tmp_path / "interproc_fp.ll"
    lower_res = lower_verified(p, out_ll, emit="llvm", opt_level=0)
    assert lower_res.verification.ok
    assert lower_res.stats.fp_fast_math_added >= 1
    ll_text = out_ll.read_text(encoding="utf-8")
    assert "__mover_ensures_positive" not in ll_text
    assert "__mover_ensures_nonneg" not in ll_text
    assert "__mover_ensures_isfinite" not in ll_text
    assert "fdiv nnan" in ll_text


def test_interproc_ensures_comments_signature_and_body_level(tmp_path: Path) -> None:
    """`--comments` supports signature `# @ensures_*(result)` and body void `# @ensures_*(out)`."""
    src = """\
from std.memory import Pointer, stack_allocation

# @requires(k >= 0 and k <= 16)
# @requires_aligned[16](p)
# @ensures_aligned[16](result)
@no_inline
def offset_ptr(
    p: Pointer[Float32, MutAnyOrigin],
    k: Int,
) -> Pointer[Float32, MutAnyOrigin]:
    return p.unsafe_offset(k * 4)

# @requires_disjoint(a, b)
# @ensures_disjoint(result, b)
@no_inline
def bump_disjoint(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
) -> Pointer[Float32, MutAnyOrigin]:
    return a.unsafe_offset(4)

# @requires(n > 0)
# @ensures_positive(result)
@no_inline
def pos_from_int(n: Int) -> Float32:
    return Float32(n)

# @requires_isfinite(out_ptr)
# @requires_isfinite(x)
@no_inline
def write_finite_void(out_ptr: Pointer[Float32, MutAnyOrigin], x: Float32):
    out_ptr[0] = x
    # @ensures_isfinite(out_ptr)

# @requires_aligned[16](a)
# @requires_disjoint(a, b)
# @requires_isfinite(a)
# @requires_isfinite(x)
# @requires(n > 0)
@no_inline
def caller_comments(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    x: Float32,
    n: Int,
) -> Float32:
    var p = offset_ptr(a, 1)
    # @prove_aligned[16](p)
    var q = bump_disjoint(a, b)
    # @prove_disjoint(q, b)
    var y = pos_from_int(n)
    # @prove_positive(y)
    write_finite_void(a, x)
    # @prove_isfinite(a)
    return a[0] / y

def main():
    var a = stack_allocation[16, Float32, alignment=16]()
    var b = stack_allocation[16, Float32, alignment=16]()
    # @requires_aligned[16](a)
    # @requires_disjoint(a, b)
    # @requires_isfinite(a)
    _ = caller_comments(a, b, Float32(2.0), 4)
"""
    p = tmp_path / "interproc_comments.mojo"
    p.write_text(src, encoding="utf-8")

    rep = verify_file(p, desugar_comments=True)
    assert rep.ok, f"Expected --comments interproc summaries to pass, got: {rep.obligations}"
    assert rep.proven_count >= 8


def test_interproc_ensures_soundness_negative_controls(tmp_path: Path) -> None:
    """Fail-closed: unproven callee `ensures_*` or unsatisfied `requires_*` are never trusted."""
    # 1. Unproven callee `ensures_aligned` fails in callee AND is NOT trusted in caller.
    unproven_align_src = """\
from std.memory import Pointer, stack_allocation
from mover import ensures_aligned, prove_aligned, requires_aligned

@no_inline
def bad_align_helper(p: Pointer[Float32, MutAnyOrigin]) -> Pointer[Float32, MutAnyOrigin]:
    requires_aligned[16](p)
    var out = p.unsafe_offset(1)  # +4 bytes -> NOT 16B aligned!
    ensures_aligned[16](out)
    return out

@no_inline
def caller_align(p: Pointer[Float32, MutAnyOrigin]):
    requires_aligned[16](p)
    var q = bad_align_helper(p)
    prove_aligned[16](q)

def main():
    var a = stack_allocation[8, Float32, alignment=16]()
    requires_aligned[16](a)
    caller_align(a)
"""
    p1 = tmp_path / "neg_unproven_align.mojo"
    p1.write_text(unproven_align_src, encoding="utf-8")
    r1 = verify_file(p1)
    assert not r1.ok
    assert any(
        ob.kind == "ensures" and ob.status == "FAILED" and "bad_align_helper" in ob.function
        for ob in r1.obligations
    )
    assert any(
        ob.kind == "prove" and ob.status == "FAILED" and "caller_align" in ob.function
        for ob in r1.obligations
    ), f"Caller must NOT trust unproven callee ensures_aligned! Obligations: {r1.obligations}"

    # 2. Unproven callee `ensures_isfinite` fails in callee AND is NOT trusted in caller.
    unproven_fp_src = """\
from mover import ensures_isfinite, prove_isfinite

@no_inline
def bad_fp_helper(x: Float32) -> Float32:
    ensures_isfinite(x)
    return x

@no_inline
def caller_fp_bad(x: Float32):
    var y = bad_fp_helper(x)
    prove_isfinite(y)

def main():
    caller_fp_bad(Float32(1.0))
"""
    p2 = tmp_path / "neg_unproven_fp.mojo"
    p2.write_text(unproven_fp_src, encoding="utf-8")
    r2 = verify_file(p2)
    assert not r2.ok
    assert any(
        ob.kind == "ensures" and ob.status == "FAILED" and "bad_fp_helper" in ob.function
        for ob in r2.obligations
    )
    assert any(
        ob.kind == "prove" and ob.status == "FAILED" and "caller_fp_bad" in ob.function
        for ob in r2.obligations
    ), f"Caller must NOT trust unproven callee ensures_isfinite! Obligations: {r2.obligations}"

    # 3. Cross-domain gating: callee has verified Z3 `requires(n > 0)` + verified FP
    #    `ensures_positive`, but caller violates Z3 `requires(n > 0)` -> MUST NOT trust FP ensures.
    cross_domain_src = """\
from mover import ensures_positive, prove_positive, requires

@no_inline
def guarded_positive(n: Int) -> Float32:
    requires(n > 0)
    var y = Float32(1.0)
    ensures_positive(y)
    return y

@no_inline
def bad_caller_z3(n: Int):
    var y = guarded_positive(n)
    prove_positive(y)

def main():
    bad_caller_z3(-1)
"""
    p3 = tmp_path / "neg_cross_domain.mojo"
    p3.write_text(cross_domain_src, encoding="utf-8")
    r3 = verify_file(p3)
    assert not r3.ok
    assert any(
        ob.kind == "call_requires" and ob.status == "FAILED" and "bad_caller_z3" in ob.function
        for ob in r3.obligations
    )
    assert any(
        ob.kind == "prove" and ob.status == "FAILED" and "bad_caller_z3" in ob.function
        for ob in r3.obligations
    ), (
        "Caller violating Z3 requires must NOT trust callee FP ensures! "
        f"Obligations: {r3.obligations}"
    )

    # 4. Unsatisfied FP `requires_isfinite` in caller MUST NOT trust callee's `ensures_positive`.
    unsat_fp_req_src = """\
from mover import ensures_positive, prove_positive, requires_isfinite

@no_inline
def pos_from_finite(x: Float32) -> Float32:
    requires_isfinite(x)
    var y = x * x + Float32(1.0)
    ensures_positive(y)
    return y

@no_inline
def bad_caller_fp(x: Float32):
    var y = pos_from_finite(x)
    prove_positive(y)

def main():
    bad_caller_fp(Float32(1.0))
"""
    p4 = tmp_path / "neg_unsat_fp_req.mojo"
    p4.write_text(unsat_fp_req_src, encoding="utf-8")
    r4 = verify_file(p4)
    assert not r4.ok
    assert any(
        ob.kind == "call_requires" and ob.status == "FAILED" and "bad_caller_fp" in ob.function
        for ob in r4.obligations
    )
    assert any(
        ob.kind == "prove" and ob.status == "FAILED" and "bad_caller_fp" in ob.function
        for ob in r4.obligations
    ), (
        "Caller violating FP requires must NOT trust callee FP ensures! "
        f"Obligations: {r4.obligations}"
    )

    # 5. Multi-return callee where one branch returns unverified float -> caller gets no FINITE.
    multi_ret_src = """\
from mover import ensures_isfinite, prove_isfinite

@no_inline
def partial_finite(flag: Bool, x: Float32) -> Float32:
    if flag:
        var c = Float32(1.0)
        ensures_isfinite(c)
        return c
    return x

@no_inline
def caller_multi_ret(flag: Bool, x: Float32):
    var y = partial_finite(flag, x)
    prove_isfinite(y)

def main():
    caller_multi_ret(True, Float32(1.0))
"""
    p5 = tmp_path / "neg_multi_ret.mojo"
    p5.write_text(multi_ret_src, encoding="utf-8")
    r5 = verify_file(p5)
    assert not r5.ok
    assert any(
        ob.kind == "prove" and ob.status == "FAILED" and "caller_multi_ret" in ob.function
        for ob in r5.obligations
    ), (
        "Multi-return with unverified branch must NOT propagate FINITE! "
        f"Obligations: {r5.obligations}"
    )
