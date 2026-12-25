"""Tier 1 F6 fixture: human- & agent-readable counterexamples, minimization, INT64_MAX tag, callee location & hint."""

from std.memory import Pointer
from mover import prove, prove_aligned, requires


@no_inline
def fn_cx_span_struct(buf: Span[Float32, MutAnyOrigin]) -> Int:
    prove(len(buf) > 0)
    prove_aligned[16](buf.unsafe_ptr())
    return len(buf)


@no_inline
def fn_cx_loop_var_name(
    p: Pointer[Float32, MutAnyOrigin],
    n: Int,
):
    requires(n >= 1 and n <= 64)
    for col_idx in range(n):
        prove(col_idx < n - 1)
        p.unsafe_store(col_idx, Float32(1.0))


@export("fn_cx_minimized_small")
@no_inline
def fn_cx_minimized_small(x: Int, y: Int) abi("C") -> Int:
    requires(x >= 0 and y >= 0)
    prove(x + y < 10)
    return x + y


@export("fn_cx_int64_max_overflow")
@no_inline
def fn_cx_int64_max_overflow(x: Int) abi("C") -> Int:
    requires(x > 0)
    prove(x + 1 > 0)
    return x + 1


@no_inline
def callee_strict_req(
    p: Pointer[Int64, MutAnyOrigin],
    k: Int,
) -> Int:
    requires(k >= 16 and k <= 1024 and k % 16 == 0)
    p.unsafe_store(0, Int64(k))
    return k


@no_inline
def caller_violates_req(
    p: Pointer[Int64, MutAnyOrigin],
    m: Int,
) -> Int:
    requires(m >= 0 and m <= 64)
    return callee_strict_req(p, m)


def main():
    var a = List[Float32](length=16, fill=Float32(1.0))
    var s = List[Int64](length=4, fill=Int64(0))
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=a.unsafe_ptr(), length=16)
    _ = fn_cx_span_struct(sp)
    fn_cx_loop_var_name(a.unsafe_ptr(), 8)
    _ = fn_cx_minimized_small(1, 2)
    _ = fn_cx_int64_max_overflow(5)
    _ = caller_violates_req(s.unsafe_ptr(), 16)
