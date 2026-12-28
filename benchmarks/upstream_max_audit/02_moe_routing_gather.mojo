"""Verbatim production MAX Family 2 harness: MoE Top-K Routing, Permutation & Gather.

Instantiates verbatim MAX 26.8.0 GPU kernels directly from installed `.mojoc`
packages:
- `nn.moe.moe_create_indices`
- `nn.moe.moe_finalize`
- `nn.topk_per_row.topk_per_row_gpu`
- `nn.gather_scatter.gather[axis=0]`
"""

from layout import Coord, Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.gather_scatter import gather
from nn.moe import moe_create_indices, moe_finalize
from nn.topk_per_row import topk_per_row_gpu


def _run_moe_indices_and_finalize(ctx: DeviceContext) raises:
    comptime dtype = DType.bfloat16
    comptime hidden = 4096
    comptime top_k = 2
    comptime num_experts = 8

    var num_tokens = 128
    var total_assignments = num_tokens * top_k

    var d_order = ctx.enqueue_create_buffer[DType.uint32](total_assignments)
    var d_starts = ctx.enqueue_create_buffer[DType.uint32](num_experts + 1)
    var d_restore = ctx.enqueue_create_buffer[DType.uint32](total_assignments)
    var d_eids = ctx.enqueue_create_buffer[DType.int32](num_experts)
    var d_stats = ctx.enqueue_create_buffer[DType.uint32](2)
    var d_topk_ids = ctx.enqueue_create_buffer[DType.int32](total_assignments)

    var order = TileTensor(
        d_order.unsafe_ptr(), row_major(Coord(total_assignments))
    )
    var starts = TileTensor(
        d_starts.unsafe_ptr(), row_major(Coord(num_experts + 1))
    )
    var restore = TileTensor(
        d_restore.unsafe_ptr(), row_major(Coord(total_assignments))
    )
    var eids = TileTensor(
        d_eids.unsafe_ptr(), row_major(Coord(num_experts))
    )
    var stats = TileTensor(d_stats.unsafe_ptr(), row_major(Coord(Idx[2])))
    var topk_ids = TileTensor(
        d_topk_ids.unsafe_ptr(), row_major(Coord(total_assignments))
    )

    moe_create_indices(order, starts, restore, eids, stats, topk_ids, ctx)

    var d_out = ctx.enqueue_create_buffer[dtype](num_tokens * hidden)
    var d_down = ctx.enqueue_create_buffer[dtype](total_assignments * hidden)
    var d_weights = ctx.enqueue_create_buffer[DType.float32](total_assignments)

    var out = TileTensor(
        d_out.unsafe_ptr(), row_major(Coord(num_tokens, Idx[hidden]))
    )
    var down = TileTensor(
        d_down.unsafe_ptr(),
        row_major(Coord(total_assignments, Idx[hidden])),
    )
    var weights = TileTensor(
        d_weights.unsafe_ptr(),
        row_major(Coord(num_tokens, Idx[top_k])),
    )
    moe_finalize(out, down, restore, weights, ctx)


def _run_topk_and_gather(ctx: DeviceContext) raises:
    comptime dtype = DType.bfloat16
    comptime hidden = 4096
    comptime top_k = 2
    comptime num_experts = 8

    var num_tokens = 128

    var d_scores = ctx.enqueue_create_buffer[DType.float32](
        num_tokens * num_experts
    )
    var d_k = ctx.enqueue_create_buffer[DType.int64](num_tokens)
    var d_vals = ctx.enqueue_create_buffer[DType.float32](num_tokens * top_k)
    var d_idxs = ctx.enqueue_create_buffer[DType.int64](num_tokens * top_k)

    topk_per_row_gpu(
        ctx,
        d_scores.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmAnyOrigin](),
        d_k.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmAnyOrigin](),
        d_vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        d_idxs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        num_tokens,
        num_experts,
        top_k,
    )

    var d_in = ctx.enqueue_create_buffer[dtype](num_tokens * hidden)
    var d_gather_idx = ctx.enqueue_create_buffer[DType.int32](
        num_tokens * top_k
    )
    var d_gather_out = ctx.enqueue_create_buffer[dtype](
        num_tokens * top_k * hidden
    )

    var inp = TileTensor(
        d_in.unsafe_ptr(), row_major(Coord(num_tokens, Idx[hidden]))
    )
    var gidx = TileTensor(
        d_gather_idx.unsafe_ptr(),
        row_major(Coord(num_tokens * top_k)),
    )
    var gout = TileTensor(
        d_gather_out.unsafe_ptr(),
        row_major(Coord(num_tokens * top_k, Idx[hidden])),
    )
    gather[axis=0](gout, inp, gidx, context=ctx)


def main() raises:
    with DeviceContext() as ctx:
        _run_moe_indices_and_finalize(ctx)
        _run_topk_and_gather(ctx)
        ctx.synchronize()
