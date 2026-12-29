"""Phase 8 fixture: CPU-only kernel without GPU imports or enqueue_function."""

from std.memory import Pointer, stack_allocation


def p8_cpu_scale(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int,
):
    for i in range(n):
        var v = in_ptr.unsafe_load(i)
        out_ptr.unsafe_store(i, v * Float32(2.0))


def main():
    var a = stack_allocation[16, Float32]()
    var b = stack_allocation[16, Float32]()
    for i in range(16):
        a.unsafe_store(i, Float32(i))
    p8_cpu_scale(b, a, 16)
