# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Device helpers shared by the FlyDSL GPU tests (import after their importorskip)."""

from __future__ import annotations

import os

import flydsl.expr as fx

from nccl.core.device.flydsl import _bitcode, ops


def have_symbols(symbols):
    """True if the bitcode defines every symbol, for a module's skip gates.

    ``_bitcode.has_symbols`` is False for any unusable bitcode. That is the
    right answer when none was asked for, but with ``$RCCL_DEVICE_BC`` set, a
    mistyped path or a missing ``llvm-dis`` would skip every test: raise then.
    """
    if os.environ.get("RCCL_DEVICE_BC"):
        return _bitcode.exported_symbols().issuperset(symbols)
    return _bitcode.has_symbols(symbols)


def store_i32(addr, idx, val):
    """Store ``val`` as int32 word ``idx`` of the buffer at ``addr``."""
    ptr = ops.as_global_ptr(fx.Uint64(addr) + fx.Uint64(fx.Uint32(idx)) * 4)
    fx.generic_store(ptr, fx.Int32(val),
                     memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope="one-as")
