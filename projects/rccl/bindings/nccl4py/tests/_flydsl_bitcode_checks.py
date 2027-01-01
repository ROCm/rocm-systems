# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Bitcode checks shared by the FlyDSL GPU tests and their CPU tests.

Imports no FlyDSL: each check takes the ``_bitcode`` module, which the GPU
tests import from the package and the CPU tests load by path.
"""

from __future__ import annotations

import os
import re


def have_symbols(bitcode, symbols):
    """True if the bitcode defines every symbol, for a module's skip gates.

    ``bitcode.has_symbols`` is False for any unusable bitcode. That is the
    right answer when none was asked for, but with ``$RCCL_DEVICE_BC`` set, a
    mistyped path or a missing ``llvm-dis`` would skip every test: raise then.
    """
    if os.environ.get("RCCL_DEVICE_BC"):
        return bitcode.exported_symbols().issuperset(symbols)
    return bitcode.has_symbols(symbols)


def nonscalar_shims(bitcode, ir):
    """The ``_P``/``_X`` defines in ``ir``, and those with a non-scalar parameter.

    A by-value struct can print as a named struct, an array (``[2 x i32]``), a
    literal struct, packed or not, or a ``byval`` pointer. ``_check_slim_ir``
    looks for the first only.
    """
    shims = [d for d in bitcode._DEFINE_RE.findall(ir) if re.search(r"@\w+_[PX]\(", d)]
    scalar = re.compile(r"(i\d+|ptr|half|bfloat|float|double)\b(?!.*\bbyval\()")
    return shims, [d for d in shims
                   if not all(scalar.match(p) for p in bitcode._params(d) if p)]
