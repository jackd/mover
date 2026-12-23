from mover import requires


@no_inline
def needs_positive(x: Int) -> Int:
    requires(x > 0)
    return 100 // x


@no_inline
def buggy_caller(n: Int) -> Int:
    # Bug: allows n == 0 through!
    if n < 0:
        return 0
    return needs_positive(n)


def main():
    print(buggy_caller(5))
