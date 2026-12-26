"""Zero-dependency unannotated Mojo fixture for F14 `mover suggest` contract discovery."""

from std.memory import Pointer


@no_inline
def fn_suggest_vec_add(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    out_p: Pointer[Float32, MutAnyOrigin],
    n: Int,
) -> Int:
    for i in range(n):
        var va = a.unsafe_load(i)
        var vb = b.unsafe_load(i)
        out_p.unsafe_store(i, va + vb)
    return n


@no_inline
def fn_suggest_div_loop(
    out_p: Pointer[Int64, MutAnyOrigin],
    n: Int,
    stride: Int,
) -> Int:
    var acc = 0
    for i in range(n):
        if i >= 0 and i < n:
            var q = i // stride
            var r = i % stride
            acc += q + r
    out_p.unsafe_store(0, Int64(acc))
    return acc


@no_inline
def fn_suggest_fp_scale(
    a: Pointer[Float32, MutAnyOrigin],
    out_p: Pointer[Float32, MutAnyOrigin],
    n: Int,
    scale: Float32,
) -> Int:
    for i in range(n):
        var v = a.unsafe_load(i) * scale + Float32(0.5)
        out_p.unsafe_store(i, v)
    return n


def main():
    var a = List[Float32](length=16, fill=Float32(1.0))
    var b = List[Float32](length=16, fill=Float32(2.0))
    var out_f = List[Float32](length=16, fill=Float32(0.0))
    var out_i = List[Int64](length=4, fill=Int64(0))
    var r1 = fn_suggest_vec_add(a.unsafe_ptr(), b.unsafe_ptr(), out_f.unsafe_ptr(), 16)
    var r2 = fn_suggest_div_loop(out_i.unsafe_ptr(), 16, 4)
    var r3 = fn_suggest_fp_scale(a.unsafe_ptr(), out_f.unsafe_ptr(), 16, Float32(0.5))
    print("T1_F14_OK", r1 + r2 + r3)
