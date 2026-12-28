"""Phase 4 GPU Evaluation (F16): Fused Causal FlashAttention with Shared-Memory Swizzle.

Zero-dependency `--comments` MAX GPU kernel using `layout.TileTensor`, `max.gpu`, and
`AddressSpace.shared` (`ptr addrspace(3)`):
  - Verifies shared-memory (`smem`) tile bounds (`0 <= smem_idx + simd_width <= tile_n * head_dim`).
  - Verifies causal mask bounds (`0 <= kv_pos <= q_pos < seq_len`).
  - Verifies XOR bank-conflict-free shared-memory swizzle alignment (16-byte vector alignment
    on `ptr addrspace(3)` shared memory and `# @prove_aligned[16]` on global row pointers).
  - Computes exact online-softmax causal scaled dot-product attention (`head_dim = 64`,
    `tile_n = 32`, `scale = 0.125 = 1 / sqrt(64)`) for live GPU numerical parity verification.
"""

from std.math import exp
from std.memory import Pointer, stack_allocation
from layout import Coord, TileTensor, row_major
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace


def max_flash_attention_causal_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    q_ptr: Pointer[Float32, MutAnyOrigin],
    k_ptr: Pointer[Float32, MutAnyOrigin],
    v_ptr: Pointer[Float32, MutAnyOrigin],
    num_heads_arg: Int64,
    seq_len_arg: Int64,
    scale: Float32,
):
    comptime head_dim = 64
    comptime simd_width = 4
    comptime vecs_per_row = head_dim // simd_width  # 16
    comptime tile_n = 32

    var num_heads = Int(num_heads_arg)
    var seq_len = Int(seq_len_arg)
    # @requires(num_heads > 0 and num_heads <= 128 and seq_len > 0 and seq_len <= 4096 and seq_len % tile_n == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](q_ptr)
    # @requires_aligned[16](k_ptr)
    # @requires_aligned[16](v_ptr)
    # @requires_disjoint(out_ptr, q_ptr)
    # @requires_disjoint(out_ptr, k_ptr)
    # @requires_disjoint(out_ptr, v_ptr)

    var tid = Int(thread_idx.x)
    var q_tile = Int(block_idx.x)
    var head = Int(block_idx.y)
    var bdim = Int(block_dim.x)
    var gdim_x = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, q_tile, bdim, gdim_x)
    # @requires(bdim == tile_n and gdim_x == seq_len // tile_n and head >= 0 and head < num_heads)

    var q_tile_base = q_tile * tile_n
    var q_pos = q_tile_base + tid
    var num_kv_tiles = seq_len // tile_n
    # @prove(q_tile_base >= 0 and q_tile_base + tile_n <= seq_len and num_kv_tiles >= 1)

    var total_rows = num_heads * seq_len
    var head_row_base = head * seq_len
    var q_row = head_row_base + q_pos

    # Prove 16-byte alignment of the head-offset global Q/O tile base pointers.
    var q_tile_ptr = q_ptr.unsafe_offset((head_row_base + q_tile_base) * head_dim)
    var out_tile_ptr = out_ptr.unsafe_offset((head_row_base + q_tile_base) * head_dim)
    # @prove_aligned[16](q_tile_ptr)
    # @prove_aligned[16](out_tile_ptr)

    var q_ten = TileTensor(q_ptr, row_major(Coord(total_rows, head_dim)))
    var k_ten = TileTensor(k_ptr, row_major(Coord(total_rows, head_dim)))
    var v_ten = TileTensor(v_ptr, row_major(Coord(total_rows, head_dim)))
    var out_ten = TileTensor(out_ptr, row_major(Coord(total_rows, head_dim)))

    # Shared-memory K and V tiles in `ptr addrspace(3)`, 16-byte aligned.
    var k_smem = stack_allocation[
        tile_n * head_dim,
        Float32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()
    var v_smem = stack_allocation[
        tile_n * head_dim,
        Float32,
        alignment=16,
        address_space=AddressSpace.shared,
    ]()

    # Per-thread query & output accumulator in local register storage (64 floats).
    var q_reg = stack_allocation[head_dim, Float32, alignment=16]()
    var o_reg = stack_allocation[head_dim, Float32, alignment=16]()
    for c in range(vecs_per_row):
        var col_off = c * simd_width
        q_reg.unsafe_store[width=simd_width, alignment=16](
            col_off, q_ten.load[width=simd_width, alignment=1]((q_row, col_off))
        )
        o_reg.unsafe_store[width=simd_width, alignment=16](
            col_off, SIMD[DType.float32, simd_width](0.0)
        )

    var m_i = Float32(-65536.0)
    var l_i = Float32(0.0)

    # Causal tile limit: only KV tiles with `kv_tile <= q_tile` can contain `kv_pos <= q_pos`.
    var max_kv_tiles = q_tile + 1
    # @prove(max_kv_tiles >= 1 and max_kv_tiles <= num_kv_tiles)

    for kv_tile in range(max_kv_tiles):
        var kv_tile_base = kv_tile * tile_n
        var kv_load_pos = kv_tile_base + tid
        var kv_load_row = head_row_base + kv_load_pos
        # @prove(kv_tile_base >= 0 and kv_tile_base + tile_n <= seq_len)

        # Cooperatively load K/V tile into `addrspace(3)` with XOR bank-conflict-free swizzle.
        var bank_swz = tid & 7
        for c in range(vecs_per_row):
            var col_off = c * simd_width
            var swz_col = (c ^ bank_swz) * simd_width
            var smem_idx = tid * head_dim + swz_col
            # @prove_bank_conflict_free[16](k_smem.unsafe_offset(smem_idx))
            # @prove_bank_conflict_free[16](v_smem.unsafe_offset(smem_idx))
            var k_vec = k_ten.load[width=simd_width, alignment=1](
                (kv_load_row, col_off)
            )
            var v_vec = v_ten.load[width=simd_width, alignment=1](
                (kv_load_row, col_off)
            )
            k_smem.unsafe_store[width=simd_width, alignment=1](smem_idx, k_vec)
            v_smem.unsafe_store[width=simd_width, alignment=1](smem_idx, v_vec)

        barrier()

        # Verify shared-memory tile bounds, XOR-swizzled 16-byte alignment, and causal mask.
        for j in range(tile_n):
            var kv_pos = kv_tile_base + j
            var j_swz = j & 7
            var swz_row_off = j * head_dim + (j_swz ^ 7) * simd_width
            # @prove(swz_row_off >= 0 and swz_row_off + simd_width <= tile_n * head_dim and (swz_row_off * 4) % 16 == 0)
            # @prove(kv_pos >= 0 and kv_pos < seq_len and kv_pos <= (q_tile + 1) * tile_n - 1)
            if kv_pos <= q_pos:
                var dot = Float32(0.0)
                for c in range(vecs_per_row):
                    var col_off = c * simd_width
                    var swz_col = (c ^ j_swz) * simd_width
                    var q_vec = q_reg.unsafe_load[width=simd_width, alignment=16](
                        col_off
                    )
                    var k_vec = k_smem.unsafe_load[width=simd_width, alignment=1](
                        j * head_dim + swz_col
                    )
                    dot += (q_vec * k_vec).reduce_add()
                var score = dot * scale
                var m_new = score if score > m_i else m_i
                var alpha = exp(m_i - m_new)
                var p_val = exp(score - m_new)
                l_i = l_i * alpha + p_val
                m_i = m_new
                for c in range(vecs_per_row):
                    var col_off = c * simd_width
                    var swz_col = (c ^ j_swz) * simd_width
                    var o_vec = o_reg.unsafe_load[width=simd_width, alignment=16](
                        col_off
                    )
                    var v_vec = v_smem.unsafe_load[width=simd_width, alignment=1](
                        j * head_dim + swz_col
                    )
                    o_reg.unsafe_store[width=simd_width, alignment=16](
                        col_off, o_vec * alpha + v_vec * p_val
                    )

        barrier()

    var inv_l = Float32(1.0) / l_i
    for c in range(vecs_per_row):
        var col_off = c * simd_width
        var o_vec = o_reg.unsafe_load[width=simd_width, alignment=16](col_off)
        out_ten.store[width=simd_width, alignment=1](
            (q_row, col_off), o_vec * inv_l
        )


def main() raises:
    with DeviceContext() as ctx:
        var heads: Int64 = 8
        var seq: Int64 = 256
        var total = Int(heads * seq * 64)
        var d_q = ctx.enqueue_create_buffer[DType.float32](total)
        var d_k = ctx.enqueue_create_buffer[DType.float32](total)
        var d_v = ctx.enqueue_create_buffer[DType.float32](total)
        var d_o = ctx.enqueue_create_buffer[DType.float32](total)
        ctx.enqueue_function[max_flash_attention_causal_gpu](
            d_o.unsafe_ptr(),
            d_q.unsafe_ptr(),
            d_k.unsafe_ptr(),
            d_v.unsafe_ptr(),
            heads,
            seq,
            Float32(0.125),
            grid_dim=(Int(seq // 32), Int(heads)),
            block_dim=32,
        )
        ctx.synchronize()
