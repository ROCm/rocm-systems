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
through ctypes, resolved in the librccl nccl4py loaded (not whichever librccl
comes first in the process), so they take that library's ``ncclComm_t``.

Channels and groups belong to their communicator: ``Communicator.destroy`` and
``abort`` close them, before its windows and device communicators, since
closing one releases every put still posted on it.

.. warning:: Experimental, like the C API it wraps.
"""

from __future__ import annotations

import ctypes
import os

from nccl.bindings import nccl as _nccl_bindings

__all__ = ["ArmedChannel", "ArmedGroup"]

_lib = None


def _rccl():
    """The librccl nccl4py loaded, with the four host functions typed."""
    global _lib
    if _lib is None:
        path = _nccl_bindings.get_library_path()
        # RTLD_NOLOAD: the library nccl4py already has open, never a second copy.
        lib = (ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_NOW) if path
               else ctypes.CDLL(None))
        try:
            create = lib.ncclGinAnvilArmedChannelCreate
            destroy = lib.ncclGinAnvilArmedChannelDestroy
            group_create = lib.ncclGinAnvilArmedGroupCreate
            group_destroy = lib.ncclGinAnvilArmedGroupDestroy
        except AttributeError:
            raise RuntimeError(
                f"librccl ({path or 'process scope'}) has no ncclGinAnvilArmedChannelCreate or "
                "GroupCreate: it predates armed puts") from None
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


class _Armed:
    """A channel or group: its device address, its communicator, and closing it."""

    _destroy = ""
    _what = ""

    def _adopt(self, comm, ptr):
        self._comm, self._ptr = comm, ptr
        # First in the communicator's resources, so destroy/abort close it
        # before the windows and device communicators its puts point into.
        resources = getattr(comm, "_resources", None)
        if resources is not None:
            resources.insert(0, self)

    @property
    def ptr(self) -> int:
        """Device address, the argument the ops take."""
        if not self._ptr:
            raise ValueError(f"armed {self._what} is closed")
        return self._ptr

    def close(self) -> None:
        """Release any put still posted, wait for the queue(s) to drain, and free it.
        Idempotent."""
        if self._ptr:
            ptr, self._ptr = self._ptr, None
            rc = getattr(_rccl(), self._destroy)(self._comm.ptr, ptr)
            _nccl_bindings.check_status(rc)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ArmedChannel(_Armed):
    """An armed channel from this rank to world rank ``peer`` on ``comm``.

    Pass :attr:`ptr` to a kernel (split with ``ops.split_pointer``).  Needs a
    gfx1250 GPU and the GIN Anvil SDMA backend active on ``comm``; otherwise
    creation raises ``NCCLError`` (``InvalidUsage``), as it does once the
    process holds ``RCCL_GIN_ARMED_MAX_QUEUES`` SDMA queues on the GPU.
    ``depth`` 0 takes RCCL's default; it bounds the puts posted and not yet
    complete.  Not collective.  Close it, or leave the ``with`` block, while no
    kernel uses it; destroying the communicator closes it too.
    """

    _destroy = "ncclGinAnvilArmedChannelDestroy"
    _what = "channel"

    def __init__(self, comm, peer: int, depth: int = 0):
        out = ctypes.c_void_p()
        _nccl_bindings.check_status(
            _rccl().ncclGinAnvilArmedChannelCreate(comm.ptr, peer, depth, ctypes.byref(out)))
        self.peer = peer
        self._adopt(comm, out.value)


class ArmedGroup(_Armed):
    """An armed group from this rank to the world ranks ``peers``, on ``comm``.

    Member ``i`` is a channel to ``peers[i]``; a kernel gets it with
    ``ops.gin_armed_group_channel(group, i)``, posts on it with
    ``ops.gin_armed_post`` as on any channel, and sends a round (the next put
    on every member) with ``ops.gin_armed_group_send``.  Members cannot be
    sent one by one.  Pass :attr:`ptr` to a kernel.  ``peers`` are 1 to 8
    distinct ranks other than this one; ``depth`` is per member.  Creation
    raises ``NCCLError`` (``InvalidUsage``) where :class:`ArmedChannel` would,
    for any member; each member takes one SDMA queue.  Not collective.  Close
    it, or leave the ``with`` block, while no kernel uses it; destroying the
    communicator closes it too.
    """

    _destroy = "ncclGinAnvilArmedGroupDestroy"
    _what = "group"

    def __init__(self, comm, peers, depth: int = 0):
        peers = [int(p) for p in peers]
        arr = (ctypes.c_int * len(peers))(*peers)
        out = ctypes.c_void_p()
        _nccl_bindings.check_status(
            _rccl().ncclGinAnvilArmedGroupCreate(comm.ptr, len(peers), arr, depth,
                                                 ctypes.byref(out)))
        self.peers = peers
        self._adopt(comm, out.value)
