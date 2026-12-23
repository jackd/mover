"""Negative soundness fixture: loop-body-only invariant must NOT leak after loop exit."""

from mover import invariant, prove, requires


@no_inline
def f(n: Int) -> Int:
    requires(n >= 0)
    var last = 0
    for i in range(n):
        invariant(i < n)
        last = i
    # `i < n` holds only inside the loop body, NOT at exit when n == 0!
    prove(last < n)
    return last


def main():
    print(f(0))
