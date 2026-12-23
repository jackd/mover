"""Runtime contract primitives for mover.

Controlled at compile time via `-D MOVER_MODE=<mode>`:
  - `off` (default): zero-cost no-op
  - `debug_assert`: lowers contracts to runtime `debug_assert` checks
  - `verify`: lowers contracts to `external_call` marker instructions preserved
    intact (with their boolean condition SSA values!) in `mojo build --emit llvm -g1`
  - `assume`: lowers contracts to `std.sys.intrinsics.assume` (intended to be
    invoked only by `mover build` after `mover verify` succeeds)
"""

from std.sys.defines import get_defined_string
from std.ffi import external_call
from std.sys.intrinsics import assume

comptime _MOVER_MODE = get_defined_string["MOVER_MODE", "off"]()


@always_inline
def requires(cond: Bool):
    """Declare a runtime precondition that all callers must statically prove."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_requires", NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.requires violated")


@always_inline
def ensures(cond: Bool):
    """Declare a runtime postcondition that the enclosing function must prove."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_ensures", NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.ensures violated")


@always_inline
def ensuring[T: Movable](var value: T, cond: Bool) -> T:
    """Assert a postcondition on a return value and return the value."""
    ensures(cond)
    return value^


@always_inline
def prove(cond: Bool):
    """Assert a fact that must be statically proved at this program point."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_prove", NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.prove violated")


@always_inline
def invariant(cond: Bool):
    """Declare a loop invariant checked on entry and preserved per iteration."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_invariant", NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.invariant violated")


@always_inline
def axiom[reason: StringLiteral](cond: Bool):
    """Declare an explicit, audited trust-boundary assumption (unproved)."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_axiom::" + reason, NoneType](cond)
    elif _MOVER_MODE == "assume":
        assume(cond)
    elif _MOVER_MODE == "debug_assert":
        debug_assert(cond, "mover.axiom violated")
