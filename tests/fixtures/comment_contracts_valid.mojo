"""Zero-dependency structured-comment Mojo file (compiles untouched with stock mojo)."""


# @requires x >= 0
# @ensures result >= 0
@no_inline
def div4_commented(x: Int) -> Int:
    return x // 4


@no_inline
def caller_commented(n: Int) -> Int:
    # @axiom("caller guarantees non-negative input") n >= 0
    var r = div4_commented(n)
    # @prove r >= 0
    return r


def main():
    print(caller_commented(28))
