"""Tier 1 F1/F8 & Tier 4 W06 fixture: C-ABI export + native `--emit {llvm,asm,object,obj,shared-lib,exe}`."""

from mover import ensures, prove


@export("mover_c_affine")
@no_inline
def mover_c_affine(x: Int64, d: Int64) abi("C") -> Int64:
    var xi = Int(x)
    var di = Int(d)
    if xi < 0 or xi > 1_000_000 or di <= 0 or di > 4096 or (di & (di - 1)) != 0:
        return Int64(0)
    prove(xi >= 0 and di > 0 and (di & (di - 1)) == 0)
    var q = xi // di
    var r = xi % di
    ensures(q >= 0 and r >= 0 and r < di)
    return Int64(q * 3 + r)


def main():
    var v = mover_c_affine(Int64(112), Int64(8))
    print("MOVER_EXE_OK", v)
