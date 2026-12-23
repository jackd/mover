"""Interprocedural `ensures` export from a loop-bearing helper to its caller."""

from mover import ensures, invariant, prove, requires


@no_inline
def count_positive(xs: Span[Int, MutAnyOrigin], n: Int) -> Int:
    requires(n >= 0 and n <= len(xs))
    var count = 0
    for i in range(n):
        invariant(count >= 0 and count <= i)
        if xs[i] > 0:
            count += 1
    ensures(count >= 0 and count <= n)
    return count


@no_inline
def write_prefix_count(xs: Span[Int, MutAnyOrigin], n: Int) -> Int:
    if n < 0 or n > len(xs):
        return 0
    var k = count_positive(xs, n)
    # Proven purely from `count_positive`'s exported loop-function `ensures`!
    prove(k >= 0 and k <= len(xs))
    return k


def main():
    var xs = List[Int](capacity=4)
    xs.append(1)
    xs.append(-2)
    xs.append(3)
    xs.append(4)
    var sp = Span[Int, MutAnyOrigin](unsafe_ptr=xs.unsafe_ptr(), length=4)
    print(write_prefix_count(sp, 4))
