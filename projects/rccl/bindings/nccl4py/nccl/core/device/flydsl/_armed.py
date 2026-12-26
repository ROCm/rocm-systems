# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Host side of the experimental armed puts: create and destroy armed channels.

An armed channel is an SDMA queue of its own from this rank to one peer, on
the GIN Anvil SDMA backend of a gfx1250 GPU.  A kernel posts puts on it ahead
of time with ``ops.gin_armed_post`` and sends each with ``ops.gin_armed_send``,
a single store; the peer waits with ``ops.gin_wait_signal`` as for any put.
The rules are in RCCL's ``nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h``.

``ncclGinAnvilArmedChannelCreate`` and ``ncclGinAnvilArmedChannelDestroy`` are
RCCL-only and not in ``nccl.h``, so the generated bindings do not carry them.
They are called through ctypes on the librccl nccl4py loaded: its loader opens
librccl with ``RTLD_GLOBAL``, so once a communicator exists the two symbols
resolve from the process's global scope.

.. warning:: Experimental, like the C API it wraps.
"""

from __future__ import annotations

import ctypes

from nccl.bindings import nccl as _nccl_bindings

__all__ = ["ArmedChannel"]

_lib = None


def _rccl():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(None)     # the process's global scope
        try:
            create = lib.ncclGinAnvilArmedChannelCreate
            destroy = lib.ncclGinAnvilArmedChannelDestroy
        except AttributeError:
            raise RuntimeError(
                "the loaded librccl has no ncclGinAnvilArmedChannelCreate: it predates armed "
                "puts, or no communicator has been created yet") from None
        create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                           ctypes.POINTER(ctypes.c_void_p)]
        create.restype = ctypes.c_int
        destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        destroy.restype = ctypes.c_int
        _lib = lib
    return _lib


class ArmedChannel:
    """An armed channel from this rank to world rank ``peer`` on ``comm``.

    Pass :attr:`ptr` to a kernel (split with ``ops.split_pointer``).  Needs a
    gfx1250 GPU and the GIN Anvil SDMA backend active on ``comm``; otherwise
    creation raises ``NCCLError`` (``InvalidUsage``), as it does once the
    process holds ``RCCL_GIN_ARMED_MAX_QUEUES`` SDMA queues on the GPU.
    ``depth`` 0 takes RCCL's default; it bounds the puts posted and not yet
    complete.  Not collective.  Close it, or leave the ``with`` block, before
    the communicator is destroyed and while no kernel uses it.
    """

    def __init__(self, comm, peer: int, depth: int = 0):
        out = ctypes.c_void_p()
        _nccl_bindings.check_status(
            _rccl().ncclGinAnvilArmedChannelCreate(comm.ptr, peer, depth, ctypes.byref(out)))
        self._comm, self._ptr, self.peer = comm, out.value, peer

    @property
    def ptr(self) -> int:
        """Device address of the channel, the ``channel`` argument of the ops."""
        if not self._ptr:
            raise ValueError("armed channel is closed")
        return self._ptr

    def close(self) -> None:
        """Release any put still posted, wait for the queue to drain, and free it."""
        if self._ptr:
            ptr, self._ptr = self._ptr, None
            rc = _rccl().ncclGinAnvilArmedChannelDestroy(self._comm.ptr, ptr)
            _nccl_bindings.check_status(rc)

    def __enter__(self) -> "ArmedChannel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
