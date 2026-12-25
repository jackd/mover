"""Tier 1 F9 & Tier 3 C08 fixture: 3-way `mover diff --lower` CPU workbench (Pitfall 4 calls + dynamic pow2 div)."""

from std.memory import Pointer
from mover import (
    axiom_aligned,
    axiom_disjoint,
    ensures,
    invariant,
    prove,
    requires,
    requires_aligned,
    requires_disjoint,
)


@export("kernel_pitfall4_copy")
@no_inline
def kernel_pitfall4_copy(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C") -> Int:
    requires(n >= 0 and n <= 4096 and n % 16 == 0)
    requires_aligned[16](dst)
    requires_aligned[16](src)
    requires_disjoint(dst, src)
    for i in range(n):
        invariant(i >= 0 and i <= n)
        prove(i >= 0 and i < n)
        dst.unsafe_store(i, src.unsafe_load(i))
    return n


@export("kernel_dyn_pow2_index")
@no_inline
def kernel_dyn_pow2_index(
    out_p: Pointer[Int64, MutAnyOrigin],
    n: Int,
    d: Int,
) abi("C") -> Int:
    requires(
        n >= 0
        and n <= 4096
        and d > 0
        and d <= 1024
        and (d & (d - 1)) == 0
    )
    var acc = 0
    for i in range(n):
        invariant(i >= 0 and i <= n and acc >= 0)
        var q = i // d
        var r = i % d
        var cell = q * 7 + r
        out_p.unsafe_store(i, Int64(cell))
        if acc < 1_000_000:
            acc += 1
    ensures(acc >= 0)
    return acc


def main():
    var a = List[Float32](length=32, fill=Float32(0.0))
    var b = List[Float32](length=32, fill=Float32(5.0))
    var out_i = List[Int64](length=32, fill=Int64(0))
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var pi = out_i.unsafe_ptr()
    axiom_aligned[16, "host List allocator 16B alignment"](pa)
    axiom_aligned[16, "host List allocator 16B alignment"](pb)
    axiom_disjoint["distinct host List buffers"](pa, pb)
    _ = kernel_pitfall4_copy(pa, pb, 32)
    var c = kernel_dyn_pow2_index(pi, 32, 8)
    print("T1_F9_DIFF_OK", Int(a[0]), Int(out_i[9]), c)
