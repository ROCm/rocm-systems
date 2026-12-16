# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

# -----------------------------------------------------------------------------
# benchmark_gfx1103.py
#
# Benchmarking class for gfx1103 (Phoenix / Hawk Point / RDNA3 iGPU).
#
# -----------------------------------------------------------------------------

from . import benchmark_gfx1100


# =============================================================================
# Bench_gfx1103 Class
# =============================================================================
class Bench_gfx1103(benchmark_gfx1100.Bench_gfx1100):
    """Hawk Point uses the same RDNA3 cache + VALU kernels as other Navi 3 parts."""

    # Phoenix reports ~2 MiB L2; keep the L2-resident working set below capacity.
    L2_WORKING_SET_BYTES = 1536 * 1024
    CACHE_WORKGROUPS_PER_CU = 256

    def workgroups_per_parallel_unit(self) -> int:
        return 256
