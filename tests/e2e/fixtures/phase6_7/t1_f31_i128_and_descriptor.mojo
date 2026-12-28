"""Tier 1 F31 fixture: 128B/16B i128 alignment upgrades, multi-level descriptor GEP & pure helper."""

from std.memory import Pointer


struct InnerView[origin: MutOrigin](Copyable, Movable):
    var base: Pointer[Float32, Self.origin]
    var stride: Int

    def __init__(out self, base: Pointer[Float32, Self.origin], stride: Int):
        self.base = base
        self.stride = stride


struct TileDescriptor[origin: MutOrigin](Copyable, Movable):
    var view: InnerView[Self.origin]
    var rows: Int

    def __init__(out self, base: Pointer[Float32, Self.origin], stride: Int, rows: Int):
        self.view = InnerView[Self.origin](base, stride)
        self.rows = rows


@always_inline
def _pure_row_ptr[
    origin: MutOrigin
](desc: TileDescriptor[origin], row: Int) -> Pointer[Float32, origin]:
    return desc.view.base.unsafe_offset(row * desc.view.stride)


@export("fn_i128_aligned_load_store")
@no_inline
def fn_i128_aligned_load_store(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
) abi("C") -> Int:
    # @requires(n >= 4 and n <= 256 and n % 4 == 0)
    # @requires_aligned[128](dst)
    # @requires_aligned[128](src)
    # @requires_disjoint(dst, src)
    # @prove_aligned[128](dst)
    # @prove_aligned[128](src)
    var v0 = src.unsafe_load[width=4](0)
    dst.unsafe_store[width=4](0, v0 + SIMD[DType.float32, 4](Float32(1.0)))
    return n


@export("fn_nested_descriptor_pure_helper")
@no_inline
def fn_nested_descriptor_pure_helper(
    base: Pointer[Float32, MutAnyOrigin],
    row: Int,
) abi("C") -> Float32:
    # @requires(row >= 0 and row < 8)
    # @requires_aligned[16](base)
    var desc = TileDescriptor(base, 4, 8)
    var rp = _pure_row_ptr(desc, row)
    # @prove_aligned[16](rp)
    return rp.unsafe_load(0)


def main():
    var a = List[Float32](length=64, fill=Float32(2.0))
    var b = List[Float32](length=64, fill=Float32(0.0))
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    # @axiom_aligned[128, "host src aligned"](pa)
    # @axiom_aligned[128, "host dst aligned"](pb)
    # @axiom_disjoint["distinct host buffers"](pb, pa)
    _ = fn_i128_aligned_load_store(pb, pa, 16)
    _ = fn_nested_descriptor_pure_helper(pa, 2)
