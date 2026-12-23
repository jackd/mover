from mover import prove, requires


@no_inline
def buggy_overflow(x: Int) -> Int:
    requires(x > 0)
    # Soundness test: x = INT64_MAX overflows to INT64_MIN < 0!
    var y = x + 1
    prove(y > 0)
    return y


def main():
    print(buggy_overflow(10))
