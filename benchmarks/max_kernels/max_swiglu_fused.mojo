"""Upstream MAX-style Fused SwiGLU (`layout.TileTensor`, zero-axiom sub-slice split).

Standalone CPU kernel using real MAX `layout.TileTensor` and `layout.Coord`,
annotated ONLY with zero-dependency `# @...` structured comments (`--comments`):
  - Zero `# @axiom` annotations and zero unverified entrypoint preconditions
    when verified whole-file (`mover verify --comments --forbid-axioms --deny-warnings`).
  - Proves `gate` and `up` sub-slices inside the SAME `fused_ptr` buffer are
    disjoint per row via `# @prove_disjoint_slices(gate, up)`.
"""

from std.math import exp
from std.memory import Pointer
from std.time import perf_counter_ns
from layout import Coord, TileTensor, row_major


@no_inline
def max_swiglu_fused(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    fused_ptr: Pointer[Float32, MutAnyOrigin],
    rows: Int,
    d: Int,
    stride: Int,
):
    comptime simd_width = 4
    # @requires(rows > 0 and rows <= 65536 and d > 0 and d <= 32768 and d % simd_width == 0 and stride >= 2 * d and stride <= 65536 and stride % simd_width == 0)

    var fused = TileTensor(fused_ptr, row_major(Coord(rows, stride)))
    var out = TileTensor(out_ptr, row_major(Coord(rows, d)))
    var n_vecs = d // simd_width

    for r in range(rows):
        var row_off = r * stride
        var gate = Span[Float32, MutAnyOrigin](
            unsafe_ptr=fused_ptr.unsafe_offset(row_off),
            length=d,
        )
        var up = Span[Float32, MutAnyOrigin](
            unsafe_ptr=fused_ptr.unsafe_offset(row_off + d),
            length=d,
        )
        # Zero-axiom proof that gate and up sub-slices inside the SAME buffer don't overlap.
        # @prove_disjoint_slices(gate, up)

        for vi in range(n_vecs):
            var c = vi * simd_width
            var g = fused.load[width=simd_width, alignment=1]((r, c))
            var u = fused.load[width=simd_width, alignment=1]((r, d + c))
            var silu_g = g / (SIMD[DType.float32, simd_width](1.0) + exp(-g))
            out.store[width=simd_width, alignment=1]((r, c), silu_g * u)


def median_ns(mut samples: List[Int]) -> Int:
    for i in range(1, len(samples)):
        var key = samples[i]
        var j = i - 1
        while j >= 0 and samples[j] > key:
            samples[j + 1] = samples[j]
            j -= 1
        samples[j + 1] = key
    return samples[len(samples) // 2]


def main():
    comptime TRIALS = 9
    var rows = 256
    var d = 1024
    var stride = 2048
    var fused_buf = List[Float32](length=rows * stride, fill=Float32(0.0))
    var out_buf = List[Float32](length=rows * d, fill=Float32(0.0))
    for i in range(rows * stride):
        fused_buf[i] = Float32((i % 101) - 50) * Float32(0.015625)

    var out_p = out_buf.unsafe_ptr()
    var fused_p = fused_buf.unsafe_ptr()

    for _ in range(3):
        max_swiglu_fused(out_p, fused_p, rows, d, stride)

    var samples = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(5):
            max_swiglu_fused(out_p, fused_p, rows, d, stride)
        samples.append(Int(perf_counter_ns() - t0) // 5)

    var chk: Float64 = 0.0
    for i in range(0, rows * d, 131):
        chk += Float64(out_buf[i])
    print("max_swiglu_fused", median_ns(samples), chk)
