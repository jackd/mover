"""Zero-dependency structured-comment Mojo file with an intentional contract bug."""


# @requires x > 0
@no_inline
def needs_pos_commented(x: Int) -> Int:
    return 100 // x


@no_inline
def buggy_commented_caller(n: Int) -> Int:
    if n < 0:
        return 0
    return needs_pos_commented(n)


def main():
    print(buggy_commented_caller(5))
