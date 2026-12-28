"""GPU kernel launch-coordinate bounds and warp-divergence markers for mover.

Allows GPU kernels (NVPTX, AMDGPU, Metal, or CPU-simulated SPMD tests) to:
1. Declare hardware-guaranteed thread/block coordinate ranges via audited
   `gpu_launch_bounds(tid, bid, bdim, gdim)`.
2. Tag per-thread values with `mark_divergent(v)` so `mover verify` warns
   whenever an `assume`-emitting contract is placed under divergent control
   flow or depends on a thread-divergent value (preventing NVPTX/AMDGPU
   StructurizeCFG & uniformity hazards).
"""

from std.ffi import external_call
from std.sys.defines import get_defined_string

from .contracts import (
    axiom,
    prove_mma_fragment_layout,
    prove_race_free,
    prove_tma_swizzle_box,
)

comptime _MOVER_MODE = get_defined_string["MOVER_MODE", "off"]()


@always_inline
def mark_divergent(val: Int):
    """Tag an integer value as thread-divergent across a GPU warp/wavefront."""
    comptime if _MOVER_MODE == "verify":
        external_call["__mover_divergent", NoneType](val)


@always_inline
def gpu_launch_bounds(
    tid: Int,
    bid: Int,
    bdim: Int,
    gdim: Int,
):
    """Declare standard GPU SPMD launch-coordinate bounds (audited hardware axiom).

    Establishes:
      - 1 <= bdim <= 1024
      - 1 <= gdim <= 2_147_483_647
      - 0 <= tid < bdim  (and tags `tid` as warp-divergent!)
      - 0 <= bid < gdim
    """
    mark_divergent(tid)
    axiom["GPU hardware guarantees 0 <= thread_idx < block_dim <= 1024 and 0 <= block_idx < grid_dim"](
        bdim >= 1
        and bdim <= 1024
        and gdim >= 1
        and gdim <= 2_147_483_647
        and tid >= 0
        and tid < bdim
        and bid >= 0
        and bid < gdim
    )
