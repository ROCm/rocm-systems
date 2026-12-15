# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

# -----------------------------------------------------------------------------
# benchmark_gfx1102.py
#
# Benchmarking class for gfx1102 (Navi 33 / RDNA3 dGPU).
#
# -----------------------------------------------------------------------------

from . import benchmark_gfx1100


# =============================================================================
# Bench_gfx1102 Class
# =============================================================================
class Bench_gfx1102(benchmark_gfx1100.Bench_gfx1100):
    """Navi 33 runs the same RDNA3 dGPU benchmark kernels as Navi 31."""
