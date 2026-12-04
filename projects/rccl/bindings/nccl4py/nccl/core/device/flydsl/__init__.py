# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""FlyDSL bindings for the RCCL device API.

Lets a ``@flyc.kernel`` call RCCL device-API operations in-kernel by linking
``librccl_device.bc``, so FlyDSL/AITER fused kernels can use RCCL instead of
bypassing it.

Scope is sections [A] and [B] of ``bindings/ir/nccl_device_wrapper.h``:
peer pointers and cooperative groups.  The barrier-session, ReduceCopy and
Multimem families are **not** bound -- they take ``ncclCoopAny`` by value,
which no scalar FFI can express; see ``_ops.py`` for the full reasoning.

.. warning::

    Experimental and unstable, with no semantic-versioning guarantee.

    Requires ``librccl_device.bc``, which RCCL does **not** build by default
    (``-DEMIT_LLVM_IR=ON``) and which no ROCm wheel ships.  Point
    ``$RCCL_DEVICE_BC`` at it.

    The bitcode cannot be used as built -- this package slims it first, and
    that step is mandatory rather than an optimization.  See
    ``_bitcode.slim_bitcode``.
"""

try:
    import flydsl  # noqa: F401
except ImportError as e:
    raise ImportError(
        "nccl.core.device.flydsl requires the flydsl package.\n"
        "    pip install flydsl numpy torch\n"
        "Note: the flydsl wheel declares no dependencies but imports both "
        "numpy and torch at import time, and its wheels are per-CPython "
        "version -- match your interpreter."
    ) from e

from . import _bitcode, _ops, ops
from ._bitcode import RcclBitcodeError, check_abi, find_bitcode, slim_bitcode
from ._ops import COOP_ANY_BYTES, RCCL_DEVICE_FUNCTIONS, SYMBOLS
from .ops import as_global_ptr, bitcode_path, recombine, split_pointer

__all__ = [
    "ops",
    "RcclBitcodeError",
    "find_bitcode",
    "check_abi",
    "slim_bitcode",
    "bitcode_path",
    "RCCL_DEVICE_FUNCTIONS",
    "SYMBOLS",
    "COOP_ANY_BYTES",
    "recombine",
    "split_pointer",
    "as_global_ptr",
]
