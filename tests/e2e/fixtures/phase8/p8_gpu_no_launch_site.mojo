"""Phase 8 negative fixture: GPU kernel with NO DeviceContext.enqueue_function launch site."""

from std.memory import Pointer
from max.gpu import block_dim, block_idx, thread_idx


def p8_orphan_gpu_kernel(
    out_ptr: Pointer[Float32, MutAnyOrigin],
    in_ptr: Pointer[Float32, MutAnyOrigin],
    n_arg: Int64,
    scale: Float32,
):
    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    var bid = Int(block_idx.x)
    var n = Int(n_arg)
    var idx = bid * bdim + tid
    if idx < n:
        var v = in_ptr.unsafe_load(idx)
        out_ptr.unsafe_store(idx, v * scale)


def main():
    pass
