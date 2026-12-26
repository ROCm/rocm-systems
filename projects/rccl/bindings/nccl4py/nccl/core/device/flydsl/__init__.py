# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""FlyDSL bindings for the RCCL device API.

Lets a ``@flyc.kernel`` call RCCL device-API operations in-kernel by linking
``librccl_device.bc``, so FlyDSL/AITER fused kernels can use RCCL instead of
bypassing it.

Binds peer pointers, cooperative groups, ``ncclDevComm`` accessors, resource
buffers, the LSA, GIN and hybrid barrier sessions, and GIN put, put_value,
signal, wait, flush and counters; and, experimentally, armed puts on gfx1250
(``gin_armed_*``, with channels from :class:`ArmedChannel` and groups from
:class:`ArmedGroup`).  Where the C API takes ``ncclCoopAny``,
a team or a handle by value, the binding goes through the pointer-taking
shims in ``bindings/ir``.  The ReduceCopy family is not bound; see
``_ops.py``.

.. warning::

    Experimental and unstable, with no semantic-versioning guarantee.

    Requires ``librccl_device.bc``, which RCCL does **not** build by default
    (``-DNCCL_EMIT_LLVM_IR=ON``) and which no ROCm wheel ships.  Point
    ``$RCCL_DEVICE_BC`` at it, or at the directory holding the per-arch
    ``librccl_device.<chip>.bc`` files (``-DBITCODE_LIB_ARCHS=...``); the one
    for FlyDSL's target chip is picked.

    The bitcode cannot be used as built -- this package slims it first, and
    that step is mandatory rather than an optimization.  See
    ``_bitcode.slim_bitcode``.

GIN backends are chosen per device communicator at run time, but the device code
only dispatches over those compiled into the bitcode: proxy always, Anvil
SDMA when RCCL is built with ``-DENABLE_ROCSHMEM_GIN=ON``.  Call
:func:`check_gin_backend` with the communicator and the requirements its
device communicator was created with before launching a GIN kernel; a
backend missing from the bitcode is undefined behavior on the device, not an
error.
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
from ._armed import ArmedChannel, ArmedGroup
from ._bitcode import (
    RcclBitcodeError,
    bitcode_gin_backend_mask,
    check_abi,
    check_gin_backend,
    check_target,
    find_bitcode,
    slim_bitcode,
)
from ._ops import COOP_ANY_BYTES, RCCL_DEVICE_FUNCTIONS, SYMBOLS
from .ops import as_global_ptr, bitcode_path, recombine, split_pointer

__all__ = [
    "ops",
    "ArmedChannel",
    "ArmedGroup",
    "RcclBitcodeError",
    "find_bitcode",
    "check_abi",
    "check_target",
    "check_gin_backend",
    "bitcode_gin_backend_mask",
    "slim_bitcode",
    "bitcode_path",
    "RCCL_DEVICE_FUNCTIONS",
    "SYMBOLS",
    "COOP_ANY_BYTES",
    "recombine",
    "split_pointer",
    "as_global_ptr",
]
