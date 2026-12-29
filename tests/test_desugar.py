"""Unit and integration tests for structured-comment desugaring & toolchain discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from mover.desugar import desugar_mojo_source, find_unparsed_comment_directives
from mover.pipeline import (
    find_modular_lib_dir,
    find_mojo_binary,
    lower_verified,
    verify_file,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_toolchain_symlink_safe_discovery() -> None:
    mojo_bin = find_mojo_binary()
    assert mojo_bin.is_file()
    lib_dir = find_modular_lib_dir()
    assert lib_dir.is_dir()
    assert any(
        (lib_dir / name).is_file()
        for name in ("libKGENCompilerRTShared.so", "libKGENCompilerRTShared.dylib")
    )


def test_desugar_signature_requires_ensures_and_inline_axiom() -> None:
    src = '''"""Doc."""

# @requires x >= 0
# @ensures result >= 0
@no_inline
def f(x: Int) -> Int:
    # @axiom("non-neg") x >= 0
    return x // 4
'''
    res = desugar_mojo_source(src)
    assert res.directive_count == 3
    assert "from mover import" in res.source
    assert "    requires(x >= 0)" in res.source
    assert '    axiom["non-neg"](x >= 0)' in res.source
    assert "    var __mover_result = x // 4" in res.source
    assert "    ensures(__mover_result >= 0)" in res.source
    assert "    return __mover_result" in res.source


def test_desugar_all_eighteen_directives_both_axioms_and_snippets() -> None:
    src = """# @requires (a > 0) and (b > 0)
# Regular comment between contract and def
# @requires_aligned[16](p1)
# @requires_nonnull(p1)
# @requires_disjoint(p1, p2)
# @requires_disjoint_slices(s1, s2)
# @ensures(result >= 0)
@no_inline
def kernel(a: Int, b: Int, p1: Int, p2: Int, s1: Int, s2: Int, tid: Int, bid: Int) -> Int:
    # @gpu_launch_bounds(tid, bid, 128, 64)
    # @mark_divergent(tid)
    # @axiom["bracket_reason"](a < 1024)
    # @axiom("paren_reason") (b < 1024) and (b >= 1)
    # @axiom_aligned[16, "aligned_alloc"](p2)
    # @axiom_nonnull["nonnull_alloc"](p2)
    # @axiom_disjoint["disjoint_alloc"](p1, p2)
    # @invariant(a >= 0)
    # @prove (a + b) > 1
    # @prove_aligned[16](p1)
    # @prove_nonnull(p1)
    # @prove_disjoint(p1, p2)
    # @prove_disjoint_slices(s1, s2)
    return a + b
"""
    res = desugar_mojo_source(src, source_name="all_directives.mojo")
    assert res.directive_count == 19

    first_line = res.source.splitlines()[0]
    for sym in (
        "axiom",
        "axiom_aligned",
        "axiom_disjoint",
        "axiom_nonnull",
        "ensures",
        "ensuring",
        "gpu_launch_bounds",
        "invariant",
        "mark_divergent",
        "prove",
        "prove_aligned",
        "prove_disjoint",
        "prove_disjoint_slices",
        "prove_nonnull",
        "requires",
        "requires_aligned",
        "requires_disjoint",
        "requires_disjoint_slices",
        "requires_nonnull",
    ):
        assert sym in first_line

    assert "    requires((a > 0) and (b > 0))" in res.source
    assert "    requires_aligned[16](p1)" in res.source
    assert "    requires_nonnull(p1)" in res.source
    assert "    requires_disjoint(p1, p2)" in res.source
    assert "    requires_disjoint_slices(s1, s2)" in res.source
    assert "    gpu_launch_bounds(tid, bid, 128, 64)" in res.source
    assert "    mark_divergent(tid)" in res.source
    assert '    axiom["bracket_reason"](a < 1024)' in res.source
    assert '    axiom["paren_reason"]((b < 1024) and (b >= 1))' in res.source
    assert '    axiom_aligned[16, "aligned_alloc"](p2)' in res.source
    assert '    axiom_nonnull["nonnull_alloc"](p2)' in res.source
    assert '    axiom_disjoint["disjoint_alloc"](p1, p2)' in res.source
    assert "    invariant(a >= 0)" in res.source
    assert "    prove((a + b) > 1)" in res.source
    assert "    prove_aligned[16](p1)" in res.source
    assert "    prove_nonnull(p1)" in res.source
    assert "    prove_disjoint(p1, p2)" in res.source
    assert "    prove_disjoint_slices(s1, s2)" in res.source
    assert "    ensures(__mover_result >= 0)" in res.source

    # Standalone 1-line snippet compatibility (no following `def`/`fn`)
    snip = desugar_mojo_source("# @prove_disjoint_slices(a, b)\n")
    assert snip.directive_count == 1
    assert "prove_disjoint_slices(a, b)" in snip.source


def test_desugar_ignores_docstrings_prose_and_commented_mojo_decorators() -> None:
    src = '''"""
Module docstring with prose examples:
# @requires(unclosed
# @totally_unknown_directive(x)
"""

# Regular prose mentioning @requires in the middle of a comment
# @always_inline
# @always_inline("nodebug")
# @no_inline
# @parameter
# @fieldwise_init
# @value
# @register_passable("trivial")
# @trivial_register_passable
# @explicit_destroy
# @implicitly_copyable
# @implicit
# @export
# @compiler.register("custom_op")
# @staticmethod
# @deprecated("old")
# @__allow_legacy_any_origin_fields
def clean_fn(x: Int) -> Int:
    \'\'\'
    # @bad_inside_single_quote_docstring(
    \'\'\'
    return x
'''
    res = desugar_mojo_source(src, source_name="clean.mojo")
    assert res.directive_count == 0
    assert find_unparsed_comment_directives(src) == []


@pytest.mark.parametrize(
    ("bad_line",),
    [
        ("# @require(x > 0)",),
        ("# @ensure(result > 0)",),
        ("# @aligned[16](p)",),
        ("# @assume(x > 0)",),
        ("# @Requires(x > 0)",),
        ("# @unknown_contract(x)",),
        ('# @axiom_disjoint_slices["r"](a, b)',),
        ("# @",),
        ("# @(x > 0)",),
        ("# @requires",),
        ("# @requires()",),
        ("# @requires(x > 0",),
        ("# @requires x > 0)",),
        ("# @requires(x > 0) trailing_garbage",),
        ("# @requires x = 0",),
        ("# @requires(x = 0)",),
        ("# @requires(x > 0, y > 0)",),
        ("# @requires[16](x > 0)",),
        ("# @ensures",),
        ("# @axiom",),
        ('# @axiom("unclosed) x > 0',),
        ('# @axiom("reason")',),
        ("# @axiom(x > 0)",),
        ('# @axiom["reason"]',),
        ('# @axiom["reason"](x > 0) trailing',),
        ("# @requires_aligned(p)",),
        ("# @requires_aligned[3](p)",),
        ("# @requires_aligned[0](p)",),
        ("# @requires_aligned[16](p, q)",),
        ("# @axiom_aligned[16](p)",),
        ("# @axiom_nonnull(p)",),
        ("# @requires_disjoint(p1)",),
        ("# @prove_disjoint_slices(s1, s2, s3)",),
        ("# @gpu_launch_bounds(a, b, c)",),
    ],
)
def test_desugar_fail_closed_raises_value_error_with_source_and_line(bad_line: str) -> None:
    src = f"""def ok_fn(x: Int) -> Int:
    return x

{bad_line}
def target_fn(x: Int) -> Int:
    return x
"""
    with pytest.raises(ValueError) as exc_info:
        desugar_mojo_source(src, source_name="bad_kernel.mojo")
    assert "bad_kernel.mojo:4" in str(exc_info.value)


def test_unparsed_comment_contracts_warning_and_preserved_columns(tmp_path: Path) -> None:
    valid_src = FIXTURES / "comment_contracts_valid.mojo"
    unparsed = find_unparsed_comment_directives(valid_src.read_text(encoding="utf-8"))
    assert [ln for ln, _ in unparsed] == [4, 5, 13, 15]

    # Forgotten `--comments` on `verify_file`: must warn and fail `--deny-warnings`.
    rep_no_flag = verify_file(
        valid_src,
        desugar_comments=False,
        cache_dir=tmp_path / "cache_no_flag",
    )
    assert any(
        w.kind == "UNPARSED_COMMENT_CONTRACTS" and w.code == "UNPARSED_COMMENT_CONTRACTS"
        for w in rep_no_flag.warnings
    )
    assert "[WARN: UNPARSED_COMMENT_CONTRACTS]" in rep_no_flag.format_text()
    assert not rep_no_flag.passes_policy(deny_warnings=True)

    # Forgotten `--comments` on `lower_verified` with `deny_warnings=True`: must refuse output.
    out_ll = tmp_path / "should_not_emit.ll"
    lower_rep = lower_verified(
        valid_src,
        out_ll,
        emit="llvm",
        desugar_comments=False,
        deny_warnings=True,
        cache_dir=tmp_path / "cache_lower_no_flag",
    )
    assert any(w.code == "UNPARSED_COMMENT_CONTRACTS" for w in lower_rep.verification.warnings)
    assert lower_rep.output_paths == []
    assert not out_ll.exists()

    # `--comments` enabled on buggy file: remapped failure location must preserve non-zero column!
    bug_src = FIXTURES / "comment_contracts_bug.mojo"
    rep_bug = verify_file(
        bug_src,
        desugar_comments=True,
        cache_dir=tmp_path / "cache_bug",
    )
    assert not rep_bug.ok
    failed_obs = [ob for ob in rep_bug.obligations if ob.status == "FAILED"]
    assert len(failed_obs) == 1
    fail_loc = failed_obs[0].loc
    assert fail_loc is not None
    assert fail_loc.file == str(bug_src.resolve())
    assert fail_loc.line == 14
    assert fail_loc.column > 0
    assert "^" in rep_bug.format_text()


def test_find_modular_lib_dir_path_fallback_and_missing_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import shutil
    import sys

    # Empty venv with `<sys.prefix>/lib/python3.12/site-packages` (no libKGENCompilerRTShared).
    fake_venv = tmp_path / "empty_venv"
    (fake_venv / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(fake_venv))
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    # 1) Fallback to `shutil.which("mojo")` SDK `<sdk>/lib/libKGENCompilerRTShared.so`.
    path_sdk = tmp_path / "path_sdk"
    (path_sdk / "bin").mkdir(parents=True)
    (path_sdk / "lib").mkdir(parents=True)
    mojo_exe = path_sdk / "bin" / "mojo"
    mojo_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    (path_sdk / "lib" / "libKGENCompilerRTShared.so").write_bytes(b"\x7fELF")
    monkeypatch.setattr(shutil, "which", lambda cmd: str(mojo_exe) if cmd == "mojo" else None)

    assert find_modular_lib_dir() == (path_sdk / "lib").resolve()

    # 2) When neither `sys.prefix`, `modular` spec, nor `PATH` has `libKGENCompilerRTShared`,
    # `find_modular_lib_dir()` MUST raise `FileNotFoundError` (never returning `<venv>/lib`).
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    with pytest.raises(FileNotFoundError):
        find_modular_lib_dir()

    # 3) Even if `PATH` has a `mojo` whose sibling `lib/` exists without `libKGENCompilerRTShared`,
    # `find_modular_lib_dir()` still raises `FileNotFoundError`.
    incomplete_sdk = tmp_path / "incomplete_sdk"
    (incomplete_sdk / "bin").mkdir(parents=True)
    (incomplete_sdk / "lib").mkdir(parents=True)
    inc_mojo = incomplete_sdk / "bin" / "mojo"
    inc_mojo.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda cmd: str(inc_mojo) if cmd == "mojo" else None)
    with pytest.raises(FileNotFoundError):
        find_modular_lib_dir()


def test_def_header_trailing_comment_does_not_swallow_body_contracts(tmp_path: Path) -> None:
    src = """# @requires(x > 10)
@no_inline
def bypassed(x: Int) -> Int:  # standard trailing comment on def header!
    # @prove(x > 999999)
    if x < 0:
        return 0
    return x

def main():
    _ = bypassed(15)
"""
    res = desugar_mojo_source(src, source_name="trailing_hdr.mojo")
    lines = res.source.splitlines()
    def_idx = next(idx for idx, ln in enumerate(lines) if ln.startswith("def bypassed"))
    assert lines[def_idx + 1] == "    requires(x > 10)"
    assert lines[def_idx + 2] == "    prove(x > 999999)"

    mojo_file = tmp_path / "trailing_hdr.mojo"
    mojo_file.write_text(src, encoding="utf-8")
    rep = verify_file(mojo_file, desugar_comments=True, cache_dir=tmp_path / "cache")
    assert not rep.ok
    assert rep.failed_count == 1


def test_ensures_rejects_void_functions_and_bare_returns() -> None:
    void_src = """# @requires(x > 0)
# @ensures(result > 999999)
@no_inline
def void_fn(x: Int):
    var y = x + 1
    _ = y
"""
    with pytest.raises(ValueError, match=r"void\.mojo:2:.*@ensures"):
        desugar_mojo_source(void_src, source_name="void.mojo")

    # Value-returning `-> Int` signature missing a value `return` still fails closed.
    missing_ret_src = """# @ensures(x > 0)
def bad_val_fn(x: Int) -> Int:
    var y = x + 1
    _ = y
"""
    with pytest.raises(ValueError, match=r"missing_ret\.mojo:1:.*@ensures"):
        desugar_mojo_source(missing_ret_src, source_name="missing_ret.mojo")

    # Nested helper returning a value must NOT satisfy outer void `# @ensures(result...)`.
    void_with_nested = """# @ensures(result > 999999)
def void_outer(x: Int):
    def inner() -> Int:
        return 1
    _ = inner()
"""
    with pytest.raises(ValueError, match=r"nested_void\.mojo:1:.*@ensures"):
        desugar_mojo_source(void_with_nested, source_name="nested_void.mojo")

    bare_ret_comment_src = """# @ensures(result > 0)
def early_void(x: Int):
    if x < 0:
        return  # early exit
"""
    with pytest.raises(ValueError, match=r"bare\.mojo:4:.*bare 'return'"):
        desugar_mojo_source(bare_ret_comment_src, source_name="bare.mojo")

    inline_bare_ret_src = """# @ensures(result > 0)
def inline_void(x: Int):
    if x < 0: return  # early exit
"""
    with pytest.raises(ValueError, match=r"inl_bare\.mojo:3:.*bare 'return'"):
        desugar_mojo_source(inline_bare_ret_src, source_name="inl_bare.mojo")


def test_desugar_void_out_param_ensures_move_only_return_and_sibling_import(
    tmp_path: Path,
) -> None:
    """Void `result`-free `@ensures*` instruments bare returns & fallthrough, `return xs^`
    preserves transfer sigils, and `--comments` resolves sibling local `.mojo` imports.
    """
    # 1) Void function fallthrough + early bare `return` + nested `def inner() -> Int`
    #    must check `result`-free `# @ensures(...)` on every exit path (non-vacuous FAILED).
    bad_void_src = """# @requires(x >= 0)
# @ensures(x > 999999)
@no_inline
def early_void(x: Int):
    def inner() -> Int:
        return 1
    _ = inner()
    if x == 0:
        return  # early exit must NOT bypass @ensures!
    var y = x + 1
    _ = y

def main():
    early_void(0)
"""
    bad_void_file = tmp_path / "bad_void_ensures.mojo"
    bad_void_file.write_text(bad_void_src, encoding="utf-8")
    rep_bad_void = verify_file(
        bad_void_file, desugar_comments=True, cache_dir=tmp_path / "cache_bad_void"
    )
    assert not rep_bad_void.ok
    assert rep_bad_void.failed_count >= 1

    # 2) Combined positive module:
    #    - sibling local `.mojo` import under `--comments` (no manual `-I` flag),
    #    - void out-buffer `# @ensures_isfinite(out_p)` across early bare `return` + fallthrough,
    #    - strictly move-only `OwnedVal(Movable)` return `return box^` with `# @ensures(...)`.
    helper_file = tmp_path / "sibling_helper.mojo"
    helper_file.write_text(
        "@always_inline\ndef finite_const() -> Float32:\n    return Float32(2.5)\n",
        encoding="utf-8",
    )
    good_src = """from std.memory import Pointer
from sibling_helper import finite_const

@fieldwise_init
struct OwnedVal(Movable):
    var v: Int

# @requires_isfinite(out_p)
# @ensures_isfinite(out_p)
@no_inline
def write_out[origin: MutOrigin](out_p: Pointer[Float32, origin], flag: Int):
    if flag == 0:
        out_p[] = Float32(1.0)
        return
    out_p[] = finite_const()

# @requires(x > 0)
# @ensures(result.v > 0)
@no_inline
def make_owned_val(x: Int) -> OwnedVal:
    var box = OwnedVal(x)
    return box^

def main():
    var v = Float32(0.5)
    var p = Pointer(to=v)
    # @axiom_isfinite["stack scalar init"](p)
    write_out(p, 1)
    # @prove_isfinite(p)
    var owned = make_owned_val(4)
    # @prove(owned.v > 0)
"""
    good_file = tmp_path / "good_void_and_move.mojo"
    good_file.write_text(good_src, encoding="utf-8")
    rep_good = verify_file(good_file, desugar_comments=True, cache_dir=tmp_path / "cache_good_void")
    assert rep_good.ok, rep_good.format_text()
    assert rep_good.proven_count >= 4


def test_ensures_enforces_inline_if_return_and_multiline_commented_returns(
    tmp_path: Path,
) -> None:
    # 1) Single-line `if x < 50: return x` MUST NOT bypass `# @ensures(result > 100)`.
    bad_inline_src = """# @ensures(result > 100)
@no_inline
def bad_abs(x: Int) -> Int:
    if x < 50: return x
    return 200

def main():
    _ = bad_abs(-5)
"""
    bad_file = tmp_path / "bad_inline_ensures.mojo"
    bad_file.write_text(bad_inline_src, encoding="utf-8")
    rep_bad = verify_file(bad_file, desugar_comments=True, cache_dir=tmp_path / "cache_bad")
    assert not rep_bad.ok
    assert rep_bad.failed_count == 1

    # 2) Valid multiline `return (\n...\n)` and `return expr  # comment` verify cleanly.
    good_ret_src = """# @requires(x >= 0 and x <= 1000)
# @ensures(result >= 1)
@no_inline
def multi_ret(x: Int) -> Int:
    if x == 0: return 1  # inline branch return with comment
    return (
        x + 1  # mid-expression comment
    )  # closing comment

def main():
    _ = multi_ret(10)
"""
    good_file = tmp_path / "good_multi_ret.mojo"
    good_file.write_text(good_ret_src, encoding="utf-8")
    rep_good = verify_file(good_file, desugar_comments=True, cache_dir=tmp_path / "cache_good")
    assert rep_good.ok, rep_good.format_text()
    assert rep_good.proven_count >= 2


def test_desugar_valid_mojo_upstream_max_edge_cases(tmp_path: Path) -> None:
    # Leading `#` license header WITHOUT module docstring keeps import on line 1 (index 0).
    no_doc = "# ===--- License ---===\ndef f(x: Int) -> Int:\n    # @prove(x == x)\n    return x\n"
    res_no_doc = desugar_mojo_source(no_doc)
    assert res_no_doc.source.splitlines()[0].startswith("from mover import ")

    # Combined upstream-MAX style module exercising:
    # (a) leading `# ===--- Copyright ...` before `"""Module docstring."""`,
    # (b) struct `.result` field + `"result"` string literal in `# @ensures`,
    # (c) multiline `@always_inline(\n"nodebug"\n)` decorator after `# @requires`/`# @ensures`,
    # (d) Mojo pointer dereference `p[]` in `# @requires(p[] > 0)` and `# @prove(p[] >= 1)`.
    mojo_src = '''# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
# ===----------------------------------------------------------------------=== #

"""Upstream-style module docstring after license comments."""

from std.memory import Pointer


@fieldwise_init
struct Box(Copyable, Movable):
    var result: Int


# @requires(x > box.result)
# @ensures(result > box.result)
@always_inline(
    "nodebug"
)
def shifted_box(box: Box, x: Int) -> Int:
    return x + 1


# @requires(val > 0)
@no_inline
def deref_check(val: Int) -> Int:
    var local_val = val
    var p = Pointer(to=local_val)
    # @prove(p[] >= 1)
    return p[]


def main():
    var b = Box(10)
    var s = shifted_box(b, 20)
    # @prove(s > 10)
    _ = deref_check(s)
'''
    res = desugar_mojo_source(mojo_src, source_name="upstream_edge.mojo")
    out_lines = res.source.splitlines()
    doc_idx = out_lines.index('"""Upstream-style module docstring after license comments."""')
    import_idx = next(i for i, ln in enumerate(out_lines) if ln.startswith("from mover import "))
    assert import_idx == doc_idx + 1
    assert "ensures(__mover_result > box.result)" in res.source
    assert "prove(p[] >= 1)" in res.source

    mojo_file = tmp_path / "upstream_edge.mojo"
    mojo_file.write_text(mojo_src, encoding="utf-8")
    rep = verify_file(mojo_file, desugar_comments=True, cache_dir=tmp_path / "cache_upstream")
    assert rep.ok, rep.format_text()
    assert rep.failed_count == 0
    assert rep.unknown_count == 0
    assert rep.proven_count >= 3


def test_dedented_multiline_expr_and_backslash_never_bypass_ensures(tmp_path: Path) -> None:
    mojo_src = """# @ensures(result > 100)
@no_inline
def bypass_paren(x: Int) -> Int:
    if x > 100:
        return x
    var pad = (
0
    )
    return x + pad

# @ensures(result > 100)
@no_inline
def bypass_backslash(x: Int) -> Int:
    if x > 100:
        return x
    var pad = 1 + \\
0
    return x + pad

def main():
    _ = bypass_paren(-50)
    _ = bypass_backslash(-50)
"""
    res = desugar_mojo_source(mojo_src, source_name="bypass_cont.mojo")
    assert res.source.count("ensures(__mover_result > 100)") == 4

    mojo_file = tmp_path / "bypass_cont.mojo"
    mojo_file.write_text(mojo_src, encoding="utf-8")
    rep = verify_file(mojo_file, desugar_comments=True, cache_dir=tmp_path / "cache_cont")
    assert not rep.ok
    assert rep.failed_count == 2

    # Valid `# @ensures` where dedented `(\n0\n)` appears BEFORE the first `return` must not crash.
    before_first_ret = """# @ensures(result > 0)
def valid_dedent_before_ret(x: Int) -> Int:
    var pad = (
0
    )
    return x + pad + 1
"""
    res_before = desugar_mojo_source(before_first_ret, source_name="before_ret.mojo")
    assert "ensures(__mover_result > 0)" in res_before.source

    # Compound / continued inline `return` on continuation lines must still fail closed.
    for bad_name, bad_src in (
        (
            "paren_semi_ret.mojo",
            "# @ensures(result > 100)\n"
            "def f(x: Int) -> Int:\n"
            "    var p = (\n"
            "        0\n"
            "    ); return x + p\n",
        ),
        (
            "multiline_if_inl_ret.mojo",
            "# @ensures(result > 100)\n"
            "def f(x: Int) -> Int:\n"
            "    if (\n"
            "        x < 50\n"
            "    ): return x\n"
            "    return 200\n",
        ),
        (
            "bs_if_ret.mojo",
            "# @ensures(result > 100)\n"
            "def f(x: Int) -> Int:\n"
            "    if x < 50: \\\n"
            "        return x\n"
            "    return 200\n",
        ),
    ):
        with pytest.raises(ValueError, match=rf"{bad_name}:\d+:"):
            desugar_mojo_source(bad_src, source_name=bad_name)


@pytest.mark.parametrize(
    ("case_name", "expected_line", "src"),
    [
        (
            "hdr_prove.mojo",
            3,
            "def hdr_swallow(\n    x: Int,\n    # @prove(x > 999999)\n) -> Int:\n    return x\n",
        ),
        (
            "hdr_bogus.mojo",
            3,
            "def hdr_swallow(\n    x: Int,\n    # @bogus_directive(123)\n) -> Int:\n    return x\n",
        ),
        (
            "ret_ens_prove.mojo",
            4,
            "# @ensures(result > 0)\n"
            "def ret_swallow(x: Int) -> Int:\n"
            "    return (\n"
            "        # @prove(x > 999999)\n"
            "        1\n"
            "    )\n",
        ),
        (
            "ret_ens_bogus.mojo",
            4,
            "# @ensures(result > 0)\n"
            "def ret_swallow(x: Int) -> Int:\n"
            "    return (\n"
            "        # @bogus_directive(123)\n"
            "        1\n"
            "    )\n",
        ),
        (
            "ret_no_ens_prove.mojo",
            3,
            "def ret_plain(x: Int) -> Int:\n"
            "    return (\n"
            "        # @prove(x > 999999)\n"
            "        1\n"
            "    )\n",
        ),
        (
            "dec_prove.mojo",
            2,
            "@always_inline(\n"
            "    # @prove(x > 0)\n"
            '    "nodebug"\n'
            ")\n"
            "def dec_fn(x: Int) -> Int:\n"
            "    return x\n",
        ),
        (
            "expr_paren_prove.mojo",
            3,
            "def expr_fn(x: Int) -> Int:\n"
            "    var y = (\n"
            "        # @prove(x > 999999)\n"
            "        x + 1\n"
            "    )\n"
            "    return y\n",
        ),
        (
            "expr_bs_anon.mojo",
            3,
            "def bs_fn(x: Int) -> Int:\n    var y = x + \\\n        # @\n        1\n    return y\n",
        ),
    ],
)
def test_embedded_directives_in_headers_returns_decorators_and_exprs_fail_closed(
    case_name: str,
    expected_line: int,
    src: str,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        desugar_mojo_source(src, source_name=case_name)
    assert f"{case_name}:{expected_line}:" in str(exc_info.value)

    # Commented-out Mojo decorator in signature & `# @prove` in triple-quoted string stay valid.
    ok_src = '''# @ensures(result == "ok\\n# @prove(0 > 1)")
def ok_fn(
    x: Int,
    # @parameter
) -> String:
    return """ok
# @prove(0 > 1)"""
'''
    res_ok = desugar_mojo_source(ok_src, source_name="ok_triple.mojo")
    assert res_ok.directive_count == 1


def test_body_only_directives_stay_in_enclosing_fn_and_reject_top_level_sig_attachment(
    tmp_path: Path,
) -> None:
    mojo_src = """@no_inline
def outer_dead(x: Int) -> Int:
    var y = x + 1
    # @prove(0 > 1)

    def dead_helper(z: Int) -> Int:
        return z

    return y

@no_inline
def outer_shadow(x: Int) -> Int:
    # @requires(x > 1000000)
    # @prove(x > 999999)
    def helper(x: Int) -> Int:
        return x

    return helper(2000000) + x

def main():
    _ = outer_dead(5)
    _ = outer_shadow(-5)
"""
    res = desugar_mojo_source(mojo_src, source_name="nested_prove.mojo")
    out_lines = res.source.splitlines()
    dead_def_idx = next(i for i, ln in enumerate(out_lines) if "def dead_helper" in ln)
    prove_zero_idx = next(i for i, ln in enumerate(out_lines) if "prove(0 > 1)" in ln)
    assert prove_zero_idx < dead_def_idx

    helper_def_idx = next(i for i, ln in enumerate(out_lines) if "def helper(" in ln)
    prove_shadow_idx = next(i for i, ln in enumerate(out_lines) if "prove(x > 999999)" in ln)
    req_helper_idx = next(i for i, ln in enumerate(out_lines) if "requires(x > 1000000)" in ln)
    assert prove_shadow_idx < helper_def_idx < req_helper_idx

    mojo_file = tmp_path / "nested_prove.mojo"
    mojo_file.write_text(mojo_src, encoding="utf-8")
    rep = verify_file(mojo_file, desugar_comments=True, cache_dir=tmp_path / "cache_nested_prove")
    assert not rep.ok
    assert rep.failed_count == 2

    # Top-level or post-decorator body-only directives before `def`/`fn` must fail closed.
    for bad_name, bad_line, bad_src in (
        ("top_prove.mojo", 1, "# @prove(x > 0)\ndef foo(x: Int) -> Int:\n    return x\n"),
        ("top_inv.mojo", 1, "# @invariant(x > 0)\ndef foo(x: Int) -> Int:\n    return x\n"),
        (
            "dec_body_dir.mojo",
            3,
            "def outer(x: Int) -> Int:\n"
            "    @parameter\n"
            "    # @prove(x > 0)\n"
            "    def inner() -> Int:\n"
            "        return x\n"
            "    return inner()\n",
        ),
    ):
        with pytest.raises(ValueError) as exc_info:
            desugar_mojo_source(bad_src, source_name=bad_name)
        assert f"{bad_name}:{bad_line}:" in str(exc_info.value)


def test_docstring_mixed_delimiters_and_post_close_return_tail() -> None:
    valid_mixed_doc = '''# @ensures(result > 0)
def doc_delim_ok(x: Int) -> Int:
    """Multiline docstring start
    mentions \'\'\' and return 0 inside valid docstring."""
    \'\'\'Second multiline string
    mentions """ and return -1 inside single-quote docstring.\'\'\'
    return 1
'''
    res = desugar_mojo_source(valid_mixed_doc, source_name="mixed_doc.mojo")
    assert res.directive_count == 1
    assert "ensures(__mover_result > 0)" in res.source

    bad_post_doc_return = '''# @ensures(result > 0)
def doc_inline_ret(x: Int) -> Int:
    """Multiline docstring
    closing with inline return"""; return 0
'''
    with pytest.raises(ValueError, match=r"post_doc\.mojo:4:.*inline 'return' after docstring"):
        desugar_mojo_source(bad_post_doc_return, source_name="post_doc.mojo")


def test_pure_tab_indented_functions_compile_and_verify_in_mojo(tmp_path: Path) -> None:
    tab_good_src = (
        "# @requires(x > 10)\n"
        "# @ensures(result > 10)\n"
        "@no_inline\n"
        "def tab_good(x: Int) -> Int:\n"
        "\tif x > 100: return x\n"
        "\t# @requires(y > 0)\n"
        "\tdef tab_inner(y: Int) -> Int:\n"
        "\t\t# @prove(y >= 1)\n"
        "\t\treturn y\n"
        "\tif x > 50:\n"
        "\t\treturn tab_inner(x)\n"
        "\treturn x + 1\n\n"
        "def main():\n"
        "\t_ = tab_good(20)\n"
    )
    res_good = desugar_mojo_source(tab_good_src, source_name="tab_good.mojo")
    assert "\trequires(x > 10)" in res_good.source
    assert "\t\trequires(y > 0)" in res_good.source
    assert "\t\tvar __mover_result = x" in res_good.source

    good_file = tmp_path / "tab_good.mojo"
    good_file.write_text(tab_good_src, encoding="utf-8")
    rep_good = verify_file(good_file, desugar_comments=True, cache_dir=tmp_path / "cache_tab_good")
    assert rep_good.ok, rep_good.format_text()
    assert rep_good.proven_count >= 4

    tab_bad_src = (
        "# @ensures(result > 100)\n"
        "@no_inline\n"
        "def tab_bad(x: Int) -> Int:\n"
        "\tif x > 100:\n"
        "\t\treturn x\n"
        "\treturn x\n\n"
        "def main():\n"
        "\t_ = tab_bad(5)\n"
    )
    bad_file = tmp_path / "tab_bad.mojo"
    bad_file.write_text(tab_bad_src, encoding="utf-8")
    rep_bad = verify_file(bad_file, desugar_comments=True, cache_dir=tmp_path / "cache_tab_bad")
    assert not rep_bad.ok
    assert rep_bad.failed_count == 1


def test_desugar_float_directives_and_validation() -> None:
    """F13 float directives (`isfinite`/`positive`/`nonneg`) desugar cleanly and fail closed."""
    src = (
        "# @requires_isfinite(x)\n"
        "# @requires_positive(eps)\n"
        "# @requires_nonneg(s)\n"
        "def f(x: Float32, eps: Float32, s: Float32) -> Float32:\n"
        "    # @prove_isfinite(x)\n"
        "    # @prove_positive(eps)\n"
        "    # @prove_nonneg(s)\n"
        '    # @axiom_isfinite["host finite"](x)\n'
        '    # @axiom_positive["host positive"](eps)\n'
        '    # @axiom_nonneg["host nonneg"](s)\n'
        "    return x + eps + s\n"
    )
    res = desugar_mojo_source(src, source_name="fp_dirs.mojo")
    assert res.directive_count == 9
    header = res.source.splitlines()[0]
    for sym in (
        "requires_isfinite",
        "prove_isfinite",
        "axiom_isfinite",
        "requires_positive",
        "prove_positive",
        "axiom_positive",
        "requires_nonneg",
        "prove_nonneg",
        "axiom_nonneg",
    ):
        assert sym in header
    assert "    requires_isfinite(x)" in res.source
    assert "    requires_positive(eps)" in res.source
    assert "    requires_nonneg(s)" in res.source
    assert "    prove_isfinite(x)" in res.source
    assert '    axiom_isfinite["host finite"](x)' in res.source
    assert '    axiom_positive["host positive"](eps)' in res.source
    assert '    axiom_nonneg["host nonneg"](s)' in res.source

    # Fail closed on missing axiom reason or wrong arity.
    with pytest.raises(ValueError, match="axiom_isfinite"):
        desugar_mojo_source(
            "def g(x: Float32):\n    # @axiom_isfinite(x)\n    pass\n",
            source_name="bad_fp_ax.mojo",
        )
    with pytest.raises(ValueError, match="requires_isfinite"):
        desugar_mojo_source(
            "def g(x: Float32):\n    # @requires_isfinite[16](x)\n    pass\n",
            source_name="bad_fp_req.mojo",
        )
