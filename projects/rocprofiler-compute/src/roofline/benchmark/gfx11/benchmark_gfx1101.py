# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

# -----------------------------------------------------------------------------
# benchmark_gfx1101.py
#
# Benchmarking class for gfx1101 (Navi 32 / RDNA3 dGPU).
#
# -----------------------------------------------------------------------------

from . import benchmark_gfx1100


# =============================================================================
# Bench_gfx1101 Class
# =============================================================================
class Bench_gfx1101(benchmark_gfx1100.Bench_gfx1100):
    """Navi 32 runs the same RDNA3 dGPU benchmark kernels as Navi 31."""
