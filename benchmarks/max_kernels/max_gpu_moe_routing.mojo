"""Phase 4 GPU Evaluation (F15): Mixture-of-Experts (MoE) Top-K Routing Kernel in MAX Mojo.

Zero-dependency `--comments` MAX GPU kernel using `layout.TileTensor` and `max.gpu`:
  - Maps each `(token, k_slot)` routing entry (`flat_idx // top_k`, `flat_idx % top_k`)
    to its selected expert using an explicitly audited `# @axiom` trust boundary
    (`0 <= expert_id < num_experts`).
  - Proves `token_idx`, `k_slot`, and `expert_id` bounds, rewrites `flat_idx // top_k`
    and `flat_idx % top_k` to bit-shifts/masks, folds inner bounds checks, and upgrades
    `alignment=1` vector loads/stores to `align 16` (`ld.global.v4.f32` / `st.global.v4.f32`).
"""

from std.math import ceildiv
from std.memory import Pointer
from layout import Coord, TileTensor, row_major
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext


def max_moe_routing_gpu(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    hidden_ptr: Pointer[Float32, MutAnyOrigin],
    expert_ids_ptr: Pointer[Int64, MutAnyOrigin],
    expert_weights_ptr: Pointer[Float32, MutAnyOrigin],
    expert_bias_ptr: Pointer[Float32, MutAnyOrigin],
    num_tokens_arg: Int64,
    num_experts_arg: Int64,
    hidden_dim_arg: Int64,
):
    comptime top_k = 2
    comptime simd_width = 4
    comptime block_size = 256

    var num_tokens = Int(num_tokens_arg)
    var num_experts = Int(num_experts_arg)
    var hidden_dim = Int(hidden_dim_arg)
    # @requires(num_tokens > 0 and num_tokens <= 16384 and num_experts > 0 and num_experts <= 256 and hidden_dim > 0 and hidden_dim <= 8192 and hidden_dim % (block_size * simd_width) == 0)
    # @requires_aligned[16](out_ptr)
    # @requires_aligned[16](hidden_ptr)
    # @requires_aligned[16](expert_bias_ptr)
    # @requires_disjoint(out_ptr, hidden_ptr)
    # @requires_disjoint(out_ptr, expert_bias_ptr)

    var tid = Int(thread_idx.x)
    var flat_idx = Int(block_idx.x)
    var bdim = Int(block_dim.x)
    var gdim = Int(grid_dim.x)
    # @gpu_launch_bounds(tid, flat_idx, bdim, gdim)
    # @requires(bdim == block_size and gdim == num_tokens * top_k)

    var token_idx = flat_idx // top_k
    var k_slot = flat_idx % top_k
    # @prove(token_idx >= 0 and token_idx < num_tokens and k_slot >= 0 and k_slot < top_k)

    var expert_id = Int(expert_ids_ptr.unsafe_load(flat_idx))
    var gate_w = expert_weights_ptr.unsafe_load(flat_idx)
    # @axiom("MoE top-k router gate enforces 0 <= expert_id < num_experts") expert_id >= 0 and expert_id < num_experts
    # @prove(expert_id >= 0 and expert_id < num_experts)

    var hidden = TileTensor(hidden_ptr, row_major(Coord(num_tokens, hidden_dim)))
    var expert_bias = TileTensor(
        expert_bias_ptr, row_major(Coord(num_experts, hidden_dim))
    )
    var out = TileTensor(
        out_ptr, row_major(Coord(num_tokens * top_k, hidden_dim))
    )

    if expert_id >= 0 and expert_id < num_experts:
        var iters = ceildiv(hidden_dim // simd_width, bdim)
        for x in range(iters):
            var offset = x * bdim * simd_width + tid * simd_width
            if offset < hidden_dim:
                var h_vec = hidden.load[width=simd_width, alignment=1](
                    (token_idx, offset)
                )
                var b_vec = expert_bias.load[width=simd_width, alignment=1](
                    (expert_id, offset)
                )
                out.store[width=simd_width, alignment=1](
                    (flat_idx, offset), (h_vec + b_vec) * gate_w
                )


def main() raises:
    with DeviceContext() as ctx:
        var toks: Int64 = 512
        var experts: Int64 = 8
        var hidden: Int64 = 2048
        var routed = toks * 2
        var d_hidden = ctx.enqueue_create_buffer[DType.float32](
            Int(toks * hidden)
        )
        var d_out = ctx.enqueue_create_buffer[DType.float32](
            Int(routed * hidden)
        )
        var d_eids = ctx.enqueue_create_buffer[DType.int64](Int(routed))
        var d_ew = ctx.enqueue_create_buffer[DType.float32](Int(routed))
        var d_bias = ctx.enqueue_create_buffer[DType.float32](
            Int(experts * hidden)
        )
        ctx.enqueue_function[max_moe_routing_gpu](
            d_out.unsafe_ptr(),
            d_hidden.unsafe_ptr(),
            d_eids.unsafe_ptr(),
            d_ew.unsafe_ptr(),
            d_bias.unsafe_ptr(),
            toks,
            experts,
            hidden,
            grid_dim=Int(routed),
            block_dim=256,
        )
        ctx.synchronize()
