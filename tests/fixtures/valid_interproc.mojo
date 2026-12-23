from mover import axiom, ensuring, prove, requires


@no_inline
def div4_nonneg(x: Int) -> Int:
    requires(x >= 0)
    var q = x // 4
    return ensuring(q, q >= 0)


@no_inline
def guarded_caller(n: Int) -> Int:
    if n < 0:
        return 0
    var r = div4_nonneg(n)
    prove(r >= 0)
    return r


@no_inline
def axiom_caller(n: Int) -> Int:
    axiom["external tensor shape is non-negative"](n >= 0)
    return div4_nonneg(n)


def main():
    print(guarded_caller(16), axiom_caller(32))
