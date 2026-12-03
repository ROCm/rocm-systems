# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check every collective's config binding and RCCL algorithm validation.

An unknown algorithm falls back when unforced and is rejected when forced.
A spy verifies the selected binding while forwarding both calls to RCCL.
The GPU smoke harness runs this module with a built nccl4py wheel::

    NCCL_LIBRARY=/path/to/librccl.so python3 -m pytest tests/test_coll_config.py
"""

import ctypes

import pytest

import nccl.core as nccl
from nccl._hip_compat.cuda_core_shim._hip import check_hip, hip as shim_hip
from nccl.bindings import NCCLError, Result, get_library_path
from nccl.bindings import nccl as lowpp

# Method, positional arguments after (sendbuf, recvbuf), and config binding.
_COLLECTIVES = [
    ("allreduce", (nccl.SUM,), "all_reduce_config"),
    ("broadcast", (0,), "broadcast_config"),
    ("reduce", (nccl.SUM, 0), "reduce_config"),
    ("allgather", (), "all_gather_config"),
    ("reduce_scatter", (nccl.SUM,), "reduce_scatter_config"),
    ("alltoall", (), "allto_all_config"),
    ("gather", (0,), "gather_config"),
    ("scatter", (0,), "scatter_config"),
]
_NBYTES = 64


def _hip_int_out(fn):
    """hip-python's ``(status, value)`` convention for ``hipError_t f(int*)``."""

    def call():
        value = ctypes.c_int()
        return fn(ctypes.byref(value)), value.value

    return call


@pytest.fixture(scope="module")
def one_rank_comm():
    with pytest.MonkeyPatch.context() as mp:
        if not hasattr(shim_hip, "hipGetDeviceCount"):  # optional minimal HIP module
            # dlsym on librccl's handle also searches the HIP runtime it links.
            hip_rt = ctypes.CDLL(get_library_path())
            for name in ("hipGetDeviceCount", "hipGetDevice"):
                mp.setattr(shim_hip, name, _hip_int_out(getattr(hip_rt, name)), raising=False)
            mp.setattr(shim_hip, "hipSetDevice", hip_rt.hipSetDevice, raising=False)
            mp.setattr(shim_hip, "hipDeviceSynchronize", hip_rt.hipDeviceSynchronize, raising=False)
        status, ndev = shim_hip.hipGetDeviceCount()
        if int(status) != 0 or ndev == 0:
            pytest.skip("no GPU visible")
        comm = nccl.Communicator.init(nranks=1, rank=0, unique_id=nccl.get_unique_id())
        try:
            yield comm
        finally:
            comm.destroy()


@pytest.fixture(scope="module")
def buffers(one_rank_comm):
    send = nccl.mem_alloc(_NBYTES)
    try:
        recv = nccl.mem_alloc(_NBYTES)
        try:
            yield send, recv
        finally:
            nccl.mem_free(recv)
    finally:
        nccl.mem_free(send)


@pytest.mark.parametrize("method, args", [(m, a) for m, a, _ in _COLLECTIVES])
def test_control_collective_without_config(one_rank_comm, buffers, method, args):
    getattr(one_rank_comm, method)(*buffers, *args)
    check_hip(shim_hip.hipDeviceSynchronize())


@pytest.mark.parametrize("method, args, binding", _COLLECTIVES)
def test_collective_config_reaches_rccl(one_rank_comm, buffers, monkeypatch, method, args, binding):
    coll_config = getattr(nccl, "NCCLCollConfig", None)
    assert coll_config is not None, "nccl.core has no NCCLCollConfig"
    call = getattr(one_rank_comm, method)
    send, recv = buffers
    original = getattr(lowpp, binding)
    forwarded = []

    def record_config(*call_args):
        cfg = lowpp.CollConfig.from_ptr(call_args[-1])
        forwarded.append((cfg.alg_selection, cfg.force_alg_selection))
        return original(*call_args)

    monkeypatch.setattr(lowpp, binding, record_config)

    # RCCL ignores vendor options; they ride along to show the chain is accepted.
    vendor = (nccl.VendorOption(vendor_id=0x5CC1, option_id=1, int_value=1),)
    fallback = coll_config(
        alg_selection="no_such_alg", force_alg_selection=False, vendor_options=vendor
    )
    call(send, recv, *args, config=fallback)
    check_hip(shim_hip.hipDeviceSynchronize())
    with pytest.raises(NCCLError) as err:
        call(send, recv, *args, config=coll_config(alg_selection="no_such_alg"))
    assert err.value.status == Result.InvalidArgument
    assert forwarded == [("no_such_alg", 0), ("no_such_alg", 1)]
