"""Tier 2 F2 & Tier 3 C03 fixture: remapped comment diagnostic line/column preservation & Span callee loc."""

from std.memory import Pointer


@no_inline
def fn_indented_comment_prove_bug(
    sink: Pointer[Int64, MutAnyOrigin],
    x: Int,
) -> Int:
    # @requires(x >= 0 and x <= 100)
    # @prove(x > 10)
    sink.unsafe_store(0, Int64(x))
    return x


@no_inline
def callee_req_span_comment(s: Span[Float32, MutAnyOrigin]) -> Int:
    # @requires(len(s) >= 16)
    return len(s)


@no_inline
def caller_bad_span_comment(s: Span[Float32, MutAnyOrigin]) -> Int:
    return callee_req_span_comment(s)


def main():
    var s = List[Int64](length=4, fill=Int64(0))
    var f = List[Float32](length=32, fill=Float32(1.0))
    _ = fn_indented_comment_prove_bug(s.unsafe_ptr(), 20)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=f.unsafe_ptr(), length=32)
    _ = caller_bad_span_comment(sp)
