from mover import ensuring, requires


@no_inline
def buggy_ensures(x: Int) -> Int:
    requires(x >= 0)
    var y = x - 1
    # Bug: when x == 0, y == -1 violates y >= 0!
    return ensuring(y, y >= 0)


def main():
    print(buggy_ensures(1))
