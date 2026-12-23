"""Verified neural-network kernel benchmark suite (RMSNorm, Softmax, RoPE, Tiled MatMul).

Compile the exact same source in two modes to measure real impact of verified hints:
  Baseline:  mojo build -O3 -I mojo -D MOVER_MODE=off benchmarks/nn_kernels/nn_kernels.mojo
  Verified:  mover build -O3 benchmarks/nn_kernels/nn_kernels.mojo -o tmp/nn_verified
"""

from std.algorithm import vectorize
from std.compile import compile_info
from std.math import cos, exp, sin, sqrt
from std.time import perf_counter_ns

from mover import (
    axiom,
    axiom_aligned,
    axiom_disjoint,
    prove,
    requires,
    requires_aligned,
    requires_disjoint,
)


# ---------------------------------------------------------------------------
# Kernel 1: RMSNorm  (y[r, c] = x[r, c] * rsqrt(mean(x[r, :]^2) + eps) * w[c])
# ---------------------------------------------------------------------------
@no_inline
def rmsnorm_kernel(
    dst: Span[Float32, MutAnyOrigin],
    x: Span[Float32, MutAnyOrigin],
    weight: Span[Float32, MutAnyOrigin],
    rows: Int,
    hidden: Int,
    eps: Float32,
):
    requires(
        rows >= 0
        and hidden > 0
        and hidden % 4 == 0
        and rows <= 1_000_000
        and hidden <= 1_000_000
        and rows * hidden <= len(dst)
        and rows * hidden <= len(x)
        and hidden <= len(weight)
        and len(dst) <= 1_000_000_000_000
        and len(x) <= 1_000_000_000_000
    )
    requires_aligned[16](dst)
    requires_aligned[16](x)
    requires_aligned[16](weight)
    requires_disjoint(dst, x)
    requires_disjoint(dst, weight)

    var inv_h = Float32(1.0) / Float32(hidden)
    for r in range(rows):
        var row_off = r * hidden
        var sq_sum: Float32 = 0.0
        for c in range(hidden):
            var idx = row_off + c
            prove(idx >= 0 and idx < len(x))
            var v = x[idx]
            sq_sum += v * v
        var scale = Float32(1.0) / sqrt(sq_sum * inv_h + eps)
        for c in range(hidden):
            var idx = row_off + c
            prove(idx >= 0 and idx < len(dst) and idx < len(x) and c < len(weight))
            dst[idx] = x[idx] * scale * weight[c]


# ---------------------------------------------------------------------------
# Kernel 2: Numerically Stable Row Softmax (3-pass over dynamic [rows, cols])
# ---------------------------------------------------------------------------
@no_inline
def softmax_kernel(
    dst: Span[Float32, MutAnyOrigin],
    x: Span[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
):
    requires(
        rows >= 0
        and cols > 0
        and rows <= 1_000_000
        and cols <= 1_000_000
        and rows * cols <= len(dst)
        and rows * cols <= len(x)
        and len(dst) <= 1_000_000_000_000
        and len(x) <= 1_000_000_000_000
    )
    requires_disjoint(dst, x)

    for r in range(rows):
        var base = r * cols
        prove(base >= 0 and base < len(x))
        var max_v = x[base]
        for c in range(cols):
            var idx = base + c
            prove(idx >= 0 and idx < len(x))
            var v = x[idx]
            if v > max_v:
                max_v = v
        var sum_e: Float32 = 0.0
        for c in range(cols):
            var idx = base + c
            prove(idx >= 0 and idx < len(dst) and idx < len(x))
            var e = exp(x[idx] - max_v)
            dst[idx] = e
            sum_e += e
        var inv_sum = Float32(1.0) / sum_e
        for c in range(cols):
            var idx = base + c
            prove(idx >= 0 and idx < len(dst))
            dst[idx] = dst[idx] * inv_sum


# ---------------------------------------------------------------------------
# Kernel 3: Rotary Position Embeddings (RoPE) over flattened [tokens, head_dim]
#           with runtime power-of-2 head_dim and paired half-dim rotation
# ---------------------------------------------------------------------------
@no_inline
def rope_kernel(
    dst: Span[Float32, MutAnyOrigin],
    x: Span[Float32, MutAnyOrigin],
    cos_tab: Span[Float32, MutAnyOrigin],
    sin_tab: Span[Float32, MutAnyOrigin],
    n_tokens: Int,
    head_dim: Int,
):
    requires(
        n_tokens >= 0
        and head_dim >= 2
        and head_dim % 2 == 0
        and (head_dim & (head_dim - 1)) == 0
        and n_tokens <= 1_000_000
        and head_dim <= 4096
        and n_tokens * head_dim <= len(dst)
        and n_tokens * head_dim <= len(x)
        and len(cos_tab) >= 0
        and len(cos_tab) <= 1_000_000
        and len(sin_tab) >= 0
        and len(sin_tab) <= 1_000_000
        and head_dim <= len(cos_tab) * 2
        and head_dim <= len(sin_tab) * 2
        and len(dst) <= 1_000_000_000_000
        and len(x) <= 1_000_000_000_000
    )
    requires_disjoint(dst, x)

    var half = head_dim // 2
    for t in range(n_tokens):
        var base = t * head_dim
        for d in range(half):
            var i0 = base + d
            var i1 = base + d + half
            prove(
                i0 >= 0
                and i0 < len(x)
                and i1 >= 0
                and i1 < len(x)
                and i0 < len(dst)
                and i1 < len(dst)
                and d >= 0
                and d < len(cos_tab)
                and d < len(sin_tab)
            )
            var x0 = x[i0]
            var x1 = x[i1]
            var cv = cos_tab[d]
            var sv = sin_tab[d]
            dst[i0] = x0 * cv - x1 * sv
            dst[i1] = x0 * sv + x1 * cv


# ---------------------------------------------------------------------------
# Kernel 4: 2D Coordinate-Unpacking GEMM / Linear Projection (`C = A @ B`)
#           with checked Span indexing & disjointness hints
# ---------------------------------------------------------------------------
@no_inline
def matmul_kernel(
    c_buf: Span[Float32, MutAnyOrigin],
    a_buf: Span[Float32, MutAnyOrigin],
    b_buf: Span[Float32, MutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    requires(
        m >= 0
        and n >= 0
        and k >= 0
        and m <= 65536
        and n <= 65536
        and k <= 65536
        and m * n <= len(c_buf)
        and m * k <= len(a_buf)
        and k * n <= len(b_buf)
        and len(c_buf) <= 1_000_000_000_000
        and len(a_buf) <= 1_000_000_000_000
        and len(b_buf) <= 1_000_000_000_000
    )
    requires_disjoint(c_buf, a_buf)
    requires_disjoint(c_buf, b_buf)

    for row in range(m):
        var c_row = row * n
        var a_row = row * k
        for col in range(n):
            var acc: Float32 = 0.0
            for kk in range(k):
                var a_idx = a_row + kk
                var b_idx = kk * n + col
                prove(a_idx >= 0 and a_idx < len(a_buf) and b_idx >= 0 and b_idx < len(b_buf))
                acc += a_buf[a_idx] * b_buf[b_idx]
            var c_idx = c_row + col
            prove(c_idx >= 0 and c_idx < len(c_buf))
            c_buf[c_idx] = acc


# ---------------------------------------------------------------------------
# Verified Launchers (explicit runtime guards + audited allocator axioms)
# ---------------------------------------------------------------------------
@no_inline
def launch_rmsnorm(
    dst: Span[Float32, MutAnyOrigin],
    x: Span[Float32, MutAnyOrigin],
    w: Span[Float32, MutAnyOrigin],
    rows: Int,
    hidden: Int,
):
    if (
        rows < 0
        or hidden <= 0
        or hidden % 4 != 0
        or rows > 1_000_000
        or hidden > 1_000_000
        or rows * hidden > len(dst)
        or rows * hidden > len(x)
        or hidden > len(w)
        or len(dst) > 1_000_000_000_000
        or len(x) > 1_000_000_000_000
    ):
        return
    axiom_aligned[16, "runtime tensor allocator aligns buffers to 16B"](dst)
    axiom_aligned[16, "runtime tensor allocator aligns buffers to 16B"](x)
    axiom_aligned[16, "runtime tensor allocator aligns buffers to 16B"](w)
    axiom_disjoint["graph runtime guarantees distinct dst/x tensors"](dst, x)
    axiom_disjoint["graph runtime guarantees distinct dst/weight tensors"](dst, w)
    rmsnorm_kernel(dst, x, w, rows, hidden, Float32(1e-5))


@no_inline
def launch_softmax(
    dst: Span[Float32, MutAnyOrigin],
    x: Span[Float32, MutAnyOrigin],
    rows: Int,
    cols: Int,
):
    if (
        rows < 0
        or cols <= 0
        or rows > 1_000_000
        or cols > 1_000_000
        or rows * cols > len(dst)
        or rows * cols > len(x)
        or len(dst) > 1_000_000_000_000
        or len(x) > 1_000_000_000_000
    ):
        return
    axiom_disjoint["graph runtime guarantees distinct dst/x tensors"](dst, x)
    softmax_kernel(dst, x, rows, cols)


@no_inline
def launch_rope(
    dst: Span[Float32, MutAnyOrigin],
    x: Span[Float32, MutAnyOrigin],
    cos_tab: Span[Float32, MutAnyOrigin],
    sin_tab: Span[Float32, MutAnyOrigin],
    n_tokens: Int,
    head_dim: Int,
):
    if (
        n_tokens < 0
        or head_dim < 2
        or head_dim % 2 != 0
        or (head_dim & (head_dim - 1)) != 0
        or n_tokens > 1_000_000
        or head_dim > 4096
        or n_tokens * head_dim > len(dst)
        or n_tokens * head_dim > len(x)
        or len(cos_tab) < 0
        or len(cos_tab) > 1_000_000
        or len(sin_tab) < 0
        or len(sin_tab) > 1_000_000
        or head_dim > len(cos_tab) * 2
        or head_dim > len(sin_tab) * 2
        or len(dst) > 1_000_000_000_000
        or len(x) > 1_000_000_000_000
    ):
        return
    axiom_disjoint["graph runtime guarantees distinct dst/x tensors"](dst, x)
    rope_kernel(dst, x, cos_tab, sin_tab, n_tokens, head_dim)


@no_inline
def launch_matmul(
    c_buf: Span[Float32, MutAnyOrigin],
    a_buf: Span[Float32, MutAnyOrigin],
    b_buf: Span[Float32, MutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    if (
        m < 0
        or n < 0
        or k < 0
        or m > 65536
        or n > 65536
        or k > 65536
        or m * n > len(c_buf)
        or m * k > len(a_buf)
        or k * n > len(b_buf)
        or len(c_buf) > 1_000_000_000_000
        or len(a_buf) > 1_000_000_000_000
        or len(b_buf) > 1_000_000_000_000
    ):
        return
    axiom_disjoint["graph runtime guarantees distinct C/A tensors"](c_buf, a_buf)
    axiom_disjoint["graph runtime guarantees distinct C/B tensors"](c_buf, b_buf)
    matmul_kernel(c_buf, a_buf, b_buf, m, n, k)


# ---------------------------------------------------------------------------
# Benchmark Driver
# ---------------------------------------------------------------------------
def count_asm_instructions(asm: String) -> Int:
    var count = 0
    for line_slice in asm.split("\n"):
        var s = line_slice.strip()
        if s.byte_length() == 0:
            continue
        if s.startswith(".") or s.startswith(";") or s.startswith("//"):
            continue
        if s.endswith(":"):
            continue
        count += 1
    return count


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
    print(
        "ASM_INSNS",
        "rmsnorm=",
        count_asm_instructions(String(compile_info[rmsnorm_kernel, emission_kind="asm"]())),
        "softmax=",
        count_asm_instructions(String(compile_info[softmax_kernel, emission_kind="asm"]())),
        "rope=",
        count_asm_instructions(String(compile_info[rope_kernel, emission_kind="asm"]())),
        "matmul=",
        count_asm_instructions(String(compile_info[matmul_kernel, emission_kind="asm"]())),
    )

    comptime TRIALS = 11

    # --- RMSNorm & Softmax buffers: [256, 512] ---
    var rows = 256
    var hidden = 512
    var total = rows * hidden
    var x = List[Float32](capacity=total)
    var dst = List[Float32](capacity=total)
    var w = List[Float32](capacity=hidden)
    for i in range(total):
        x.append(Float32((i % 29) - 14) * 0.05)
        dst.append(0.0)
    for i in range(hidden):
        w.append(Float32(1.0) + Float32(i % 7) * 0.01)

    var x_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=x.unsafe_ptr(), length=total)
    var dst_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=dst.unsafe_ptr(), length=total)
    var w_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=w.unsafe_ptr(), length=hidden)

    var s_rms = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(100):
            launch_rmsnorm(dst_sp, x_sp, w_sp, rows, hidden)
        s_rms.append(perf_counter_ns() - t0)
    print("TIME_US rmsnorm=", Float64(median_ns(s_rms)) / 1e3, "chk=", dst[17])

    var s_sm = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(40):
            launch_softmax(dst_sp, x_sp, rows, hidden)
        s_sm.append(perf_counter_ns() - t0)
    print("TIME_US softmax=", Float64(median_ns(s_sm)) / 1e3, "chk=", dst[17])

    # --- RoPE buffers: [1024, 128] ---
    var n_tok = 1024
    var hdim = 128
    var half = hdim // 2
    var cos_tab = List[Float32](capacity=half)
    var sin_tab = List[Float32](capacity=half)
    for d in range(half):
        var theta = Float32(d) * 0.01
        cos_tab.append(cos(theta))
        sin_tab.append(sin(theta))
    var cos_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=cos_tab.unsafe_ptr(), length=half)
    var sin_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=sin_tab.unsafe_ptr(), length=half)

    var s_rope = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(100):
            launch_rope(dst_sp, x_sp, cos_sp, sin_sp, n_tok, hdim)
        s_rope.append(perf_counter_ns() - t0)
    print("TIME_US rope=", Float64(median_ns(s_rope)) / 1e3, "chk=", dst[17])

    # --- MatMul buffers: [64, 64] = [64, 128] @ [128, 64] ---
    var m = 64
    var n = 64
    var k = 128
    var a_buf = List[Float32](capacity=m * k)
    var b_buf = List[Float32](capacity=k * n)
    var c_buf = List[Float32](capacity=m * n)
    for i in range(m * k):
        a_buf.append(Float32(i % 13) * 0.05)
    for i in range(k * n):
        b_buf.append(Float32(i % 11) * 0.05)
    for _ in range(m * n):
        c_buf.append(0.0)
    var a_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=a_buf.unsafe_ptr(), length=m * k)
    var b_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=b_buf.unsafe_ptr(), length=k * n)
    var c_sp = Span[Float32, MutAnyOrigin](unsafe_ptr=c_buf.unsafe_ptr(), length=m * n)

    var s_mm = List[Int]()
    for _ in range(TRIALS):
        var t0 = perf_counter_ns()
        for _ in range(40):
            launch_matmul(c_sp, a_sp, b_sp, m, n, k)
        s_mm.append(perf_counter_ns() - t0)
    print("TIME_US matmul=", Float64(median_ns(s_mm)) / 1e3, "chk=", c_buf[17])
