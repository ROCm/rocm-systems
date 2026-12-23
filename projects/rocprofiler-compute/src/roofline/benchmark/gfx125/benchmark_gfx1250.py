# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Roofline benchmarks for gfx1250."""

from . import benchmark_gfx125_base


class Bench_gfx1250(benchmark_gfx125_base.Bench_gfx125):
    """Run the shared gfx125 benchmark kernels."""
