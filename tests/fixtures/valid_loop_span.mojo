from mover import invariant, prove, requires


@no_inline
def sum_indices_checked(dst: Span[Float32, MutAnyOrigin], n: Int) -> Int:
    requires(n >= 0 and n <= len(dst))
    var acc = 0
    for i in range(n):
        invariant(i >= 0 and i < n)
        prove(i >= 0 and i < len(dst))
        acc += i
    return acc


@no_inline
def sum_indices_auto_inv(dst: Span[Float32, MutAnyOrigin], n: Int) -> Int:
    requires(n >= 0 and n <= len(dst))
    var acc = 0
    for i in range(n):
        prove(i >= 0 and i < len(dst))
        acc += i
    return acc


def main():
    var xs = List[Float32](length=8, fill=1.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=xs.unsafe_ptr(), length=8)
    print(sum_indices_checked(sp, 8), sum_indices_auto_inv(sp, 8))
