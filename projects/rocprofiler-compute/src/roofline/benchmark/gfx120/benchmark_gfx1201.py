# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Roofline benchmarks for gfx1201."""

from . import benchmark_gfx120_base


class Bench_gfx1201(benchmark_gfx120_base.Bench_gfx120):
    """Run the shared gfx120 benchmark kernels."""
