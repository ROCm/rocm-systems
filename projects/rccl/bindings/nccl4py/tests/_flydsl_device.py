# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Device helpers shared by the FlyDSL GPU tests (import after their importorskip)."""

from __future__ import annotations

import flydsl.expr as fx

from nccl.core.device.flydsl import _bitcode, ops

import _flydsl_bitcode_checks


def have_symbols(symbols):
    """``_flydsl_bitcode_checks.have_symbols`` on the package's bitcode."""
    return _flydsl_bitcode_checks.have_symbols(_bitcode, symbols)


def store_i32(addr, idx, val):
    """Store ``val`` as int32 word ``idx`` of the buffer at ``addr``."""
    ptr = ops.as_global_ptr(fx.Uint64(addr) + fx.Uint64(fx.Uint32(idx)) * 4)
    fx.generic_store(ptr, fx.Int32(val),
                     memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope="one-as")
