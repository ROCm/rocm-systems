# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Host side of the experimental armed puts: create and destroy armed channels and groups.

An armed channel is an SDMA queue of its own from this rank to one peer, on
the GIN Anvil SDMA backend of a gfx1250 GPU.  A kernel posts puts on it ahead
of time with ``ops.gin_armed_post`` and sends each with ``ops.gin_armed_send``,
a single store; the peer waits with ``ops.gin_wait_signal`` as for any put.
``ops.gin_armed_send_many`` sends on several channels with one fence.  An
armed group is a set of channels, one per peer, that share one trigger word:
``ops.gin_armed_group_send`` sends the next put on every member with one
store.  The rules are in RCCL's
``nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h``.

``ncclGinAnvilArmed{Channel,Group}{Create,Destroy}`` are RCCL-only and not in
``nccl.h``, so the generated bindings do not carry them.  They are called
through ctypes on the librccl nccl4py loaded: its loader opens librccl with
``RTLD_GLOBAL``, so once a communicator exists the symbols resolve from the
process's global scope.

.. warning:: Experimental, like the C API it wraps.
"""

from __future__ import annotations

import ctypes

from nccl.bindings import nccl as _nccl_bindings

__all__ = ["ArmedChannel", "ArmedGroup"]

_lib = None


def _rccl():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(None)     # the process's global scope
        try:
            create = lib.ncclGinAnvilArmedChannelCreate
            destroy = lib.ncclGinAnvilArmedChannelDestroy
            group_create = lib.ncclGinAnvilArmedGroupCreate
            group_destroy = lib.ncclGinAnvilArmedGroupDestroy
        except AttributeError:
            raise RuntimeError(
                "the loaded librccl has no ncclGinAnvilArmedChannelCreate or GroupCreate: it "
                "predates armed puts, or no communicator has been created yet") from None
        create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                           ctypes.POINTER(ctypes.c_void_p)]
        group_create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                 ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        for fn in (destroy, group_destroy):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        for fn in (create, destroy, group_create, group_destroy):
            fn.restype = ctypes.c_int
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


class ArmedGroup:
    """An armed group from this rank to the world ranks ``peers``, on ``comm``.

    Member ``i`` is a channel to ``peers[i]``; a kernel gets it with
    ``ops.gin_armed_group_channel(group, i)``, posts on it with
    ``ops.gin_armed_post`` as on any channel, and sends a round (the next put
    on every member) with ``ops.gin_armed_group_send``.  Members cannot be
    sent one by one.  Pass :attr:`ptr` to a kernel.  ``peers`` are 1 to 8
    distinct ranks other than this one; ``depth`` is per member.  Creation
    raises ``NCCLError`` (``InvalidUsage``) where :class:`ArmedChannel` would,
    for any member; each member takes one SDMA queue.  Not collective.  Close
    it, or leave the ``with`` block, before the communicator is destroyed and
    while no kernel uses it.
    """

    def __init__(self, comm, peers, depth: int = 0):
        peers = [int(p) for p in peers]
        arr = (ctypes.c_int * len(peers))(*peers)
        out = ctypes.c_void_p()
        _nccl_bindings.check_status(
            _rccl().ncclGinAnvilArmedGroupCreate(comm.ptr, len(peers), arr, depth,
                                                 ctypes.byref(out)))
        self._comm, self._ptr, self.peers = comm, out.value, peers

    @property
    def ptr(self) -> int:
        """Device address of the group, the ``group`` argument of the ops."""
        if not self._ptr:
            raise ValueError("armed group is closed")
        return self._ptr

    def close(self) -> None:
        """Release any put still posted on a member, wait for the queues to drain, and free
        the group and its channels."""
        if self._ptr:
            ptr, self._ptr = self._ptr, None
            rc = _rccl().ncclGinAnvilArmedGroupDestroy(self._comm.ptr, ptr)
            _nccl_bindings.check_status(rc)

    def __enter__(self) -> "ArmedGroup":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
