"""Phase 2A fixture for Gap 1: pure @no_inline helper preserving LLVM `memory(none)`.

Under Phase 1 `MOVER_MODE=assume`, `requires(x >= 0)` inside `pure_div4` emits
`@llvm.assume`, degrading LLVM `memory(none)` to `memory(inaccessiblemem: write)`
and preventing `caller_dce` from deleting the unused call (and blocking LICM in
`caller_licm`).

Under Phase 2A `mover lower`, `requires(x >= 0)` lowers purely to the parameter
attribute `range(i64 0, -9223372036854775808)` with ZERO `@llvm.assume` calls:
  - `pure_div4` retains `memory(none)` AND compiles `x // 4` to a logical shift.
  - `caller_dce` eliminates the dead call to `pure_div4` completely.
  - `caller_licm` hoists the loop-invariant `pure_div4(x)` call out of the loop.
"""

from mover import ensures, requires


@export
@no_inline
def pure_div4(x: Int) abi("C") -> Int:
    requires(x >= 0)
    var q = x // 4
    ensures(q >= 0)
    return q


@export
@no_inline
def caller_dce(x: Int) abi("C") -> Int:
    requires(x >= 0)
    var unused = pure_div4(x)
    _ = unused
    return x + 1


@export
@no_inline
def caller_licm(x: Int, n: Int) abi("C") -> Int:
    requires(x >= 0 and n >= 0)
    var acc: Int = 0
    for _ in range(n):
        acc += pure_div4(x)
    return acc


def main():
    var a = caller_dce(40)
    var b = caller_licm(40, 8)
    print(a + b)
