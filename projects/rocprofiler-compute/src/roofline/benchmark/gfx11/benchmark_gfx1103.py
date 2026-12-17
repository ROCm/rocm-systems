# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

# -----------------------------------------------------------------------------
# benchmark_gfx1103.py
#
# Benchmarking class for gfx1103 (RDNA3 Ryzen APU).
#
# -----------------------------------------------------------------------------

from . import benchmark_gfx1100


# =============================================================================
# Bench_gfx1103 Class
# =============================================================================
class Bench_gfx1103(benchmark_gfx1100.Bench_gfx1100):
    """Ryzen APUs use the same RDNA3 cache + VALU kernels as Navi 3 dGPUs."""

    # gfx1103 reports ~2 MiB L2; keep the L2-resident working set below capacity.
    L2_WORKING_SET_BYTES = 1536 * 1024
    CACHE_WORKGROUPS_PER_CU = 256

    def workgroups_per_parallel_unit(self) -> int:
        return 256
