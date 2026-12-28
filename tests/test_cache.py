"""Unit and integration tests for F26: Function-Level Incremental Z3 Cache."""

from __future__ import annotations

import json
from pathlib import Path

from mover.cache import VerificationCache
from mover.pipeline import verify_file
from mover.prover import verify_module
from mover.vir import (
    I1_TYPE,
    I64_TYPE,
    PTR_TYPE,
    VOID_TYPE,
    BasicBlock,
    CallInst,
    ContractInst,
    ICmpInst,
    Operand,
    Param,
    RetTerm,
    SourceLoc,
    VIRFunction,
    VIRModule,
)


def _make_simple_mod(source_file: str, *, line_shift: int = 0, ir_shift: int = 0) -> VIRModule:
    fn = VIRFunction(
        name="foo",
        display_name="foo",
        params=[Param("%n", I64_TYPE)],
        ret_ty=I64_TYPE,
        loc=SourceLoc(source_file, 10 + line_shift, 1),
        is_user_defined=True,
        ir_define_line=100 + ir_shift,
        ir_end_line=115 + ir_shift,
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    ICmpInst(
                        dest="%c1",
                        pred="sge",
                        ty=I64_TYPE,
                        lhs=Operand(var="%n", ty=I64_TYPE),
                        rhs=Operand(const_int=0, ty=I64_TYPE),
                        loc=SourceLoc(source_file, 11 + line_shift, 5),
                    ),
                    ContractInst(
                        kind="requires",
                        cond=Operand(var="%c1", ty=I1_TYPE),
                        loc=SourceLoc(source_file, 11 + line_shift, 5),
                        ir_line=104 + ir_shift,
                    ),
                    ContractInst(
                        kind="axiom",
                        cond=Operand(const_int=1, ty=I1_TYPE),
                        reason="test trust boundary",
                        loc=SourceLoc(source_file, 12 + line_shift, 5),
                        ir_line=106 + ir_shift,
                    ),
                    ContractInst(
                        kind="prove",
                        cond=Operand(var="%c1", ty=I1_TYPE),
                        loc=SourceLoc(source_file, 13 + line_shift, 5),
                        ir_line=108 + ir_shift,
                    ),
                ],
                terminator=RetTerm(
                    val=Operand(var="%n", ty=I64_TYPE),
                    loc=SourceLoc(source_file, 14 + line_shift, 5),
                ),
            )
        ],
    )
    return VIRModule(source_file=source_file, functions={"foo": fn})


def test_cache_miss_then_hit_identical_report(tmp_path: Path) -> None:
    cache = VerificationCache(tmp_path / "cdir")
    mod = _make_simple_mod(str(tmp_path / "mod.mojo"))

    r1 = verify_module(mod, collect_facts=True, cache=cache)
    assert r1.ok
    assert r1.cache_stats.enabled is True
    assert r1.cache_stats.hits == 0
    assert r1.cache_stats.misses == 1
    cache_files = list((tmp_path / "cdir" / "z3_cache" / "v1").rglob("*.json"))
    assert len(cache_files) == 1

    r2 = verify_module(mod, collect_facts=True, cache=cache)
    assert r2.ok
    assert r2.cache_stats.enabled is True
    assert r2.cache_stats.hits == 1
    assert r2.cache_stats.misses == 0
    assert r2.obligations == r1.obligations
    assert r2.axioms == r1.axioms
    assert r2.entrypoint_preconditions == r1.entrypoint_preconditions
    assert r1.proven_facts is not None and r2.proven_facts is not None
    assert r2.proven_facts.functions == r1.proven_facts.functions


def test_cache_line_shift_remaps_source_and_ir_lines(tmp_path: Path) -> None:
    cache = VerificationCache(tmp_path / "cdir")
    src = str(tmp_path / "shift.mojo")
    mod1 = _make_simple_mod(src, line_shift=0, ir_shift=0)
    mod2 = _make_simple_mod(src, line_shift=7, ir_shift=40)

    r1 = verify_module(mod1, collect_facts=True, cache=cache)
    assert r1.cache_stats.misses == 1 and r1.cache_stats.hits == 0

    r2 = verify_module(mod2, collect_facts=True, cache=cache)
    assert r2.cache_stats.hits == 1 and r2.cache_stats.misses == 0
    assert r1.obligations[0].loc is not None and r2.obligations[0].loc is not None
    assert r2.obligations[0].loc.line == r1.obligations[0].loc.line + 7
    assert r1.axioms[0].loc is not None and r2.axioms[0].loc is not None
    assert r2.axioms[0].loc.line == r1.axioms[0].loc.line + 7
    assert r1.proven_facts is not None and r2.proven_facts is not None
    ff1 = r1.proven_facts.functions["foo"]
    ff2 = r2.proven_facts.functions["foo"]
    assert ff2.ir_define_line == ff1.ir_define_line + 40
    assert ff2.ir_end_line == ff1.ir_end_line + 40


def test_cache_collect_facts_isolation(tmp_path: Path) -> None:
    cache = VerificationCache(tmp_path / "cdir")
    mod = _make_simple_mod(str(tmp_path / "iso.mojo"))

    r1 = verify_module(mod, collect_facts=False, cache=cache)
    assert r1.proven_facts is None
    assert r1.cache_stats.misses == 1

    r2 = verify_module(mod, collect_facts=True, cache=cache)
    assert r2.cache_stats.misses == 1 and r2.cache_stats.hits == 0
    assert r2.proven_facts is not None and "foo" in r2.proven_facts.functions


def test_cache_corrupt_json_fail_closed_and_self_heals(tmp_path: Path) -> None:
    cache = VerificationCache(tmp_path / "cdir")
    mod = _make_simple_mod(str(tmp_path / "corrupt.mojo"))

    r1 = verify_module(mod, cache=cache)
    assert r1.ok and r1.cache_stats.misses == 1

    cache_files = list((tmp_path / "cdir" / "z3_cache" / "v1").rglob("*.json"))
    assert len(cache_files) == 1
    cache_files[0].write_text("{truncated bad json", encoding="utf-8")

    # Must fail-closed (miss), recompute cleanly, and self-heal.
    r2 = verify_module(mod, cache=cache)
    assert r2.ok and r2.cache_stats.misses == 1 and r2.cache_stats.hits == 0

    # Wrong schema version must also fail-closed and self-heal.
    data = json.loads(cache_files[0].read_text(encoding="utf-8"))
    data["schema_version"] = 999
    cache_files[0].write_text(json.dumps(data), encoding="utf-8")
    r3 = verify_module(mod, cache=cache)
    assert r3.ok and r3.cache_stats.misses == 1 and r3.cache_stats.hits == 0

    # 4th run hits the healed cache!
    r4 = verify_module(mod, cache=cache)
    assert r4.ok and r4.cache_stats.hits == 1 and r4.cache_stats.misses == 0


def test_cache_disabled_writes_nothing(tmp_path: Path) -> None:
    src = tmp_path / "nocache.mojo"
    src.write_text(
        """from mover import prove, requires

@export
def f(n: Int) -> Int:
    requires(n >= 0)
    prove(n >= 0)
    return n
""",
        encoding="utf-8",
    )
    cdir = tmp_path / "cdir"
    r = verify_file(src, cache_dir=cdir, use_cache=False)
    assert r.ok
    assert r.cache_stats.enabled is False
    assert r.cache_stats.hits == 0
    assert r.cache_stats.misses == 0
    assert not (cdir / "z3_cache").exists()


def test_cache_callee_mutation_invalidates_caller_and_replays_fp_ensures(tmp_path: Path) -> None:
    src = tmp_path / "interproc.mojo"
    cdir = tmp_path / "cdir"

    src.write_text(
        """from std.math import sqrt
from mover import ensures_positive, prove_positive, requires, requires_positive

@no_inline
def make_pos(x: Float32, n: Int) -> Float32:
    requires(n >= 0)
    requires_positive(x)
    var y = sqrt(x)
    ensures_positive(y)
    return y

@export
def caller(a: Float32, n: Int) -> Float32:
    requires(n >= 0)
    requires_positive(a)
    var b = make_pos(a, n)
    prove_positive(b)
    return b
""",
        encoding="utf-8",
    )
    r1 = verify_file(src, cache_dir=cdir, use_cache=True)
    assert r1.ok
    assert r1.cache_stats.misses >= 2 and r1.cache_stats.hits == 0
    # Callee `make_pos` was called by `caller`, so only `caller` is an entrypoint precondition.
    assert [ep.function for ep in r1.entrypoint_preconditions] == ["caller"]

    # Second identical run hits for both functions and replays `_called_functions`.
    r2 = verify_file(src, cache_dir=cdir, use_cache=True)
    assert r2.ok
    assert r2.cache_stats.hits >= 2 and r2.cache_stats.misses == 0
    assert [ep.function for ep in r2.entrypoint_preconditions] == ["caller"]

    # Edit only `caller` -> `make_pos` hits cache (replaying `fp_ensures`) while `caller` misses!
    src.write_text(
        """from std.math import sqrt
from mover import ensures_positive, prove_positive, requires, requires_positive

@no_inline
def make_pos(x: Float32, n: Int) -> Float32:
    requires(n >= 0)
    requires_positive(x)
    var y = sqrt(x)
    ensures_positive(y)
    return y

@export
def caller(a: Float32, n: Int) -> Float32:
    requires(n >= 0)
    requires_positive(a)
    var b = make_pos(a, n)
    var c = sqrt(b)
    prove_positive(c)
    return c
""",
        encoding="utf-8",
    )
    r3 = verify_file(src, cache_dir=cdir, use_cache=True)
    assert r3.ok
    assert r3.cache_stats.hits >= 1 and r3.cache_stats.misses >= 1

    # Break `make_pos` postcondition -> MUST invalidate textually unchanged `caller`!
    src.write_text(
        """from std.math import sqrt
from mover import ensures_positive, prove_positive, requires, requires_positive

@no_inline
def make_pos(x: Float32, n: Int) -> Float32:
    requires(n >= 0)
    requires_positive(x)
    var y = x - Float32(10.0)
    ensures_positive(y)
    return y

@export
def caller(a: Float32, n: Int) -> Float32:
    requires(n >= 0)
    requires_positive(a)
    var b = make_pos(a, n)
    var c = sqrt(b)
    prove_positive(c)
    return c
""",
        encoding="utf-8",
    )
    r4 = verify_file(src, cache_dir=cdir, use_cache=True)
    assert not r4.ok
    assert r4.cache_stats.hits == 0


def test_cache_host_gpu_launch_invalidation_and_replay(tmp_path: Path) -> None:
    cache = VerificationCache(tmp_path / "cdir")
    src = str(tmp_path / "gpu_host.mojo")

    def _build_host_gpu_mod(*, kernel_req_bound: int, str_val: str) -> VIRModule:
        kernel = VIRFunction(
            name="my_gpu_kernel",
            display_name="my_gpu_kernel",
            params=[Param("%n", I64_TYPE)],
            ret_ty=VOID_TYPE,
            loc=SourceLoc(src, 1, 1),
            is_user_defined=True,
            is_gpu_kernel=True,
            blocks=[
                BasicBlock(
                    label="entry",
                    instructions=[
                        ICmpInst(
                            dest="%c",
                            pred="sge",
                            ty=I64_TYPE,
                            lhs=Operand(var="%n", ty=I64_TYPE),
                            rhs=Operand(const_int=kernel_req_bound, ty=I64_TYPE),
                            loc=SourceLoc(src, 2, 5),
                        ),
                        ContractInst(
                            kind="requires",
                            cond=Operand(var="%c", ty=I1_TYPE),
                            loc=SourceLoc(src, 2, 5),
                        ),
                    ],
                    terminator=RetTerm(loc=SourceLoc(src, 3, 5)),
                )
            ],
        )
        host = VIRFunction(
            name="launch_host",
            display_name="launch_host",
            params=[],
            ret_ty=VOID_TYPE,
            loc=SourceLoc(src, 10, 1),
            is_user_defined=True,
            blocks=[
                BasicBlock(
                    label="entry",
                    instructions=[
                        CallInst(
                            dest="%h",
                            ret_ty=PTR_TYPE,
                            callee="_load_function",
                            args=(Operand(var="@.str.kern", ty=PTR_TYPE),),
                            loc=SourceLoc(src, 11, 5),
                        ),
                    ],
                    terminator=RetTerm(loc=SourceLoc(src, 12, 5)),
                )
            ],
        )
        return VIRModule(
            source_file=src,
            functions={"my_gpu_kernel": kernel, "launch_host": host},
            global_strings={"@.str.kern": str_val},
        )

    m1 = _build_host_gpu_mod(kernel_req_bound=0, str_val="my_gpu_kernel")
    r1 = verify_module(m1, cache=cache)
    assert r1.cache_stats.misses == 2 and r1.cache_stats.hits == 0

    r2 = verify_module(m1, cache=cache)
    assert r2.cache_stats.hits == 2 and r2.cache_stats.misses == 0

    # Changing kernel `requires` bound invalidates kernel (and host if resolved).
    m2 = _build_host_gpu_mod(kernel_req_bound=4, str_val="my_gpu_kernel")
    r3 = verify_module(m2, cache=cache)
    assert r3.cache_stats.misses >= 1

    # Changing `global_strings` invalidates host!
    m3 = _build_host_gpu_mod(kernel_req_bound=4, str_val="other_kernel")
    r4 = verify_module(m3, cache=cache)
    assert r4.cache_stats.misses >= 1


def test_cache_mutual_recursion_terminates(tmp_path: Path) -> None:
    cache = VerificationCache(tmp_path / "cdir")
    src = str(tmp_path / "rec.mojo")
    fn_a = VIRFunction(
        name="fn_a",
        display_name="fn_a",
        params=[Param("%n", I64_TYPE)],
        ret_ty=I64_TYPE,
        loc=SourceLoc(src, 1, 1),
        is_user_defined=True,
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    CallInst(
                        dest="%r",
                        ret_ty=I64_TYPE,
                        callee="fn_b",
                        args=(Operand(var="%n", ty=I64_TYPE),),
                        loc=SourceLoc(src, 2, 5),
                    )
                ],
                terminator=RetTerm(val=Operand(var="%r", ty=I64_TYPE)),
            )
        ],
    )
    fn_b = VIRFunction(
        name="fn_b",
        display_name="fn_b",
        params=[Param("%n", I64_TYPE)],
        ret_ty=I64_TYPE,
        loc=SourceLoc(src, 5, 1),
        is_user_defined=True,
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    CallInst(
                        dest="%r",
                        ret_ty=I64_TYPE,
                        callee="fn_a",
                        args=(Operand(var="%n", ty=I64_TYPE),),
                        loc=SourceLoc(src, 6, 5),
                    )
                ],
                terminator=RetTerm(val=Operand(var="%r", ty=I64_TYPE)),
            )
        ],
    )
    mod = VIRModule(source_file=src, functions={"fn_a": fn_a, "fn_b": fn_b})
    r1 = verify_module(mod, cache=cache)
    assert r1.ok and r1.cache_stats.misses == 2
    r2 = verify_module(mod, cache=cache)
    assert r2.ok and r2.cache_stats.hits == 2 and r2.cache_stats.misses == 0


def test_cache_comments_preserves_cache_stats(tmp_path: Path) -> None:
    src = tmp_path / "comment_cache.mojo"
    src.write_text(
        """@export
def add_one(n: Int) -> Int:
    # @requires(n >= 0 and n <= 1000)
    # @prove(n + 1 > 0)
    return n + 1
""",
        encoding="utf-8",
    )
    cdir = tmp_path / "cdir"
    r1 = verify_file(src, cache_dir=cdir, desugar_comments=True, use_cache=True)
    assert r1.ok
    assert r1.cache_stats.enabled is True
    assert r1.cache_stats.misses >= 1 and r1.cache_stats.hits == 0

    r2 = verify_file(src, cache_dir=cdir, desugar_comments=True, use_cache=True)
    assert r2.ok
    assert r2.cache_stats.enabled is True
    assert r2.cache_stats.hits >= 1 and r2.cache_stats.misses == 0
