"""Tier 2 F3 & F7 soundness controls: all obligations pass, but weak preconditions forbid unsound rewrites."""

from std.ffi import external_call
from std.memory import Pointer
from mover import requires


@export("impure_extern_callee")
@no_inline
def impure_extern_callee(x: Int) abi("C") -> Int:
    requires(x >= 0 and x <= 1000)
    var pid = Int(external_call["getpid", Int32]())
    return x + pid


@export("caller_keeps_impure_call")
@no_inline
def caller_keeps_impure_call(x: Int) abi("C") -> Int:
    requires(x >= 0 and x <= 1000)
    var ignored = impure_extern_callee(x)
    _ = ignored
    return x + 1


@export("fn_neg_possible_sdiv")
@no_inline
def fn_neg_possible_sdiv(
    sink: Pointer[Int64, MutAnyOrigin],
    x: Int,
    d: Int,
) abi("C") -> Int:
    requires(d > 0 and d <= 4096)
    var q = x // d
    sink.unsafe_store(0, Int64(q))
    return q


@export("fn_non_exact_udiv")
@no_inline
def fn_non_exact_udiv(
    sink: Pointer[Int64, MutAnyOrigin],
    x: Int,
    d: Int,
) abi("C") -> Int:
    requires(x >= 0 and x <= 1_000_000 and d > 0 and d <= 4096)
    var q = x // d
    sink.unsafe_store(0, Int64(q))
    return q


@export("fn_non_pow2_udiv")
@no_inline
def fn_non_pow2_udiv(
    sink: Pointer[Int64, MutAnyOrigin],
    x: Int,
    d: Int,
) abi("C") -> Int:
    requires(x >= 0 and x <= 1_000_000 and d >= 3 and d <= 4096)
    var q = x // d
    sink.unsafe_store(0, Int64(q))
    return q


@export("fn_aliasing_allowed_ptrs")
@no_inline
def fn_aliasing_allowed_ptrs(
    p1: Pointer[Float32, MutAnyOrigin],
    p2: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C"):
    requires(n >= 1 and n <= 1024)
    p1.unsafe_store(0, p2.unsafe_load(0) + Float32(1.0))
