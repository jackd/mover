from mover import prove, requires


@no_inline
def buggy_off_by_one(dst: Span[Float32, MutAnyOrigin], n: Int) -> Int:
    # Bug: n can equal len(dst) + 1 (off-by-one)!
    requires(n >= 0 and n <= len(dst) + 1)
    var acc = 0
    for i in range(n):
        prove(i >= 0 and i < len(dst))
        acc += i
    return acc


def main():
    var xs = List[Float32](length=4, fill=1.0)
    var sp = Span[Float32, MutAnyOrigin](unsafe_ptr=xs.unsafe_ptr(), length=4)
    print(buggy_off_by_one(sp, 4))
