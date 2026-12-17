# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check every collective's config binding and RCCL algorithm validation.

An unknown algorithm falls back when unforced and is rejected when forced.
A spy verifies the selected binding while forwarding both calls to RCCL.
The launch completion event is checked from its handle resolution to RCCL
recording it on the collective's stream; the resolution tests need no GPU.
The GPU smoke harness runs this module with a built nccl4py wheel::

    NCCL_LIBRARY=/path/to/librccl.so python3 -m pytest tests/test_coll_config.py
"""

import ctypes
import time

import pytest

import nccl.core as nccl
from nccl._hip_compat.cuda_core_shim._hip import check_hip, hip as shim_hip
from nccl.bindings import NCCLError, Result, get_library_path
from nccl.bindings import nccl as lowpp
from nccl.core.buffer import NcclBuffer
from nccl.core.communicator import _materialize_coll_config
from nccl.core.cuda import Event, get_event_ptr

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


_HIP_ERROR_NOT_READY = 600
_HIP_EVENT_DISABLE_TIMING = 0x2  # launch completion events must have timing disabled
_HIP_STREAM_NON_BLOCKING = 0x1
_HOLD_LIMIT_S = 30.0
_HOST_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


def _hip_rt():
    """The HIP runtime through librccl's handle, so no hip-python event or stream API is needed."""
    hip_rt = ctypes.CDLL(get_library_path())
    for name in (
        "hipEventCreateWithFlags",
        "hipEventDestroy",
        "hipEventQuery",
        "hipEventRecord",
        "hipEventSynchronize",
        "hipLaunchHostFunc",
        "hipStreamCreateWithFlags",
        "hipStreamDestroy",
        "hipStreamSynchronize",
    ):
        getattr(hip_rt, name).restype = ctypes.c_int
    hip_rt.hipEventCreateWithFlags.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint)
    hip_rt.hipStreamCreateWithFlags.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint)
    hip_rt.hipEventRecord.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    hip_rt.hipLaunchHostFunc.argtypes = (ctypes.c_void_p, _HOST_FN, ctypes.c_void_p)
    for name in ("hipEventDestroy", "hipEventQuery", "hipEventSynchronize"):
        getattr(hip_rt, name).argtypes = (ctypes.c_void_p,)
    for name in ("hipStreamDestroy", "hipStreamSynchronize"):
        getattr(hip_rt, name).argtypes = (ctypes.c_void_p,)
    return hip_rt


class _HipEvent:
    """A timing-disabled HIP event, destroyed on exit."""

    def __enter__(self):
        self.rt = _hip_rt()
        out = ctypes.c_void_p()
        assert self.rt.hipEventCreateWithFlags(ctypes.byref(out), _HIP_EVENT_DISABLE_TIMING) == 0
        self.handle = out.value
        return self

    def query(self):
        return self.rt.hipEventQuery(self.handle)

    def __exit__(self, *exc):
        self.rt.hipEventDestroy(self.handle)


class _HeldStream:
    """A non-blocking stream that a host function holds until release() or exit."""

    def __enter__(self):
        self.rt = _hip_rt()
        out = ctypes.c_void_p()
        assert self.rt.hipStreamCreateWithFlags(ctypes.byref(out), _HIP_STREAM_NON_BLOCKING) == 0
        self.handle = out.value
        self._open = False
        self._hold_fn = _HOST_FN(self._hold)  # referenced until the stream drains
        return self

    def _hold(self, _):
        deadline = time.monotonic() + _HOLD_LIMIT_S
        while not self._open and time.monotonic() < deadline:
            time.sleep(0.001)

    def hold(self):
        self._open = False
        assert self.rt.hipLaunchHostFunc(self.handle, self._hold_fn, None) == 0

    def release(self):
        self._open = True
        assert self.rt.hipStreamSynchronize(self.handle) == 0

    def __exit__(self, *exc):
        self._open = True
        self.rt.hipStreamSynchronize(self.handle)
        self.rt.hipStreamDestroy(self.handle)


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
        forwarded.append(
            (cfg.alg_selection, cfg.force_alg_selection, cfg.launch_completion_event_handle)
        )
        return original(*call_args)

    monkeypatch.setattr(lowpp, binding, record_config)

    # RCCL ignores vendor options; they ride along to show the chain is accepted.
    vendor = (nccl.VendorOption(vendor_id=0x5CC1, option_id=1, int_value=1),)
    with _HipEvent() as event:
        fallback = coll_config(
            alg_selection="no_such_alg",
            force_alg_selection=False,
            vendor_options=vendor,
            launch_completion_event=Event.from_handle(event.handle),
        )
        call(send, recv, *args, config=fallback)
        check_hip(shim_hip.hipDeviceSynchronize())
        with pytest.raises(NCCLError) as err:
            call(send, recv, *args, config=coll_config(alg_selection="no_such_alg"))
        assert err.value.status == Result.InvalidArgument
        # The event's handle rides along in the first call; the second call has none.
        assert forwarded == [("no_such_alg", 0, event.handle), ("no_such_alg", 1, 0)]


# --- Launch completion event -------------------------------------------------


@pytest.mark.parametrize("spec, handle", [(None, 0), (0xBEEF, 0xBEEF), (1 << 47, 1 << 47)])
def test_get_event_ptr_resolves_none_and_raw_handles(spec, handle):
    assert get_event_ptr(spec) == handle


@pytest.mark.parametrize("spec", [True, False, 1.0, "0xbeef", object(), [0xBEEF]])
def test_get_event_ptr_rejects_non_event_types(spec):
    # bool is an int subclass, so True must not pass as handle 1 nor False reach the null check.
    with pytest.raises(TypeError):
        get_event_ptr(spec)


def test_get_event_ptr_rejects_a_null_raw_handle():
    with pytest.raises(ValueError):
        get_event_ptr(0)


def test_get_event_ptr_rejects_an_event_without_a_handle():
    # A borrowed null handle reads like a closed Event; test_shim_surface.py closes a real one.
    with pytest.raises(RuntimeError):
        get_event_ptr(Event.from_handle(0))


def test_launch_completion_event_is_exported_and_unset_by_default():
    from nccl.core.typing import NcclEventSpec

    assert "NcclEventSpec" in nccl.__all__
    assert nccl.NcclEventSpec is NcclEventSpec
    assert nccl.NCCLCollConfig().launch_completion_event is None
    assert lowpp.CollConfig().launch_completion_event_handle == 0
    cfg, _ = _materialize_coll_config(nccl.NCCLCollConfig())
    assert cfg.launch_completion_event_handle == 0


def test_low_level_launch_completion_event_handle_round_trips():
    cfg = lowpp.CollConfig()
    for handle in (0xDEADBEEF000, 1 << 47, 0):
        cfg.launch_completion_event_handle = handle
        # Read back through a second view of the same struct, not the setter's object.
        assert lowpp.CollConfig.from_ptr(cfg.ptr).launch_completion_event_handle == handle


@pytest.mark.parametrize("make_spec", [int, Event.from_handle], ids=["int", "Event"])
def test_launch_completion_event_reaches_the_low_level_config(make_spec):
    config = nccl.NCCLCollConfig(launch_completion_event=make_spec(0xFEED000))
    cfg, _ = _materialize_coll_config(config)
    assert cfg.launch_completion_event_handle == 0xFEED000
    # The field is mutable; each materialization reads its current value.
    config.launch_completion_event = None
    cfg, _ = _materialize_coll_config(config)
    assert cfg.launch_completion_event_handle == 0


@pytest.mark.parametrize("spec, error", [(0, ValueError), (True, TypeError), (0.5, TypeError)])
def test_invalid_launch_completion_event_fails_before_rccl(spec, error):
    with pytest.raises(error):
        _materialize_coll_config(nccl.NCCLCollConfig(launch_completion_event=spec))


def _pre_mul_sum_allreduce(comm, buffers, **kwargs):
    # One rank runs a kernel only for PreMulSum; SUM is a copy, and RCCL records no event for it.
    send, recv = buffers
    op = comm.create_pre_mul_sum(1, NcclBuffer(send).dtype)
    try:
        comm.allreduce(send, recv, op, **kwargs)
    finally:
        op.close()


@pytest.mark.parametrize("as_event", [False, True], ids=["int", "Event"])
def test_launch_completion_event_is_recorded_on_the_collective_stream(
    one_rank_comm, buffers, as_event
):
    with _HipEvent() as event, _HeldStream() as stream:
        _pre_mul_sum_allreduce(one_rank_comm, buffers, stream=stream.handle)  # loads the kernel
        stream.release()
        assert event.query() == 0, "an event never recorded reports complete"
        stream.hold()
        spec = Event.from_handle(event.handle) if as_event else event.handle
        config = nccl.NCCLCollConfig(launch_completion_event=spec)
        _pre_mul_sum_allreduce(one_rank_comm, buffers, stream=stream.handle, config=config)
        assert event.query() == _HIP_ERROR_NOT_READY, (
            "RCCL did not record the event behind the hold"
        )
        stream.release()
        assert event.rt.hipEventSynchronize(event.handle) == 0
        assert event.query() == 0


def test_control_test_recorded_event_stays_pending_behind_the_hold(one_rank_comm, buffers):
    with _HipEvent() as event, _HeldStream() as stream:
        stream.hold()
        _pre_mul_sum_allreduce(one_rank_comm, buffers, stream=stream.handle)
        assert event.query() == 0
        assert event.rt.hipEventRecord(event.handle, stream.handle) == 0
        assert event.query() == _HIP_ERROR_NOT_READY
        stream.release()
        assert event.query() == 0


def test_second_launch_completion_event_in_a_group_is_invalid_usage(one_rank_comm, buffers):
    # A fresh communicator, so the rejected group cannot leak into the module's shared one.
    comm = nccl.Communicator.init(nranks=1, rank=0, unique_id=nccl.get_unique_id())
    try:
        with _HipEvent() as first, _HipEvent() as second:
            with pytest.raises(NCCLError) as err, nccl.group():
                for event in (first, second):
                    config = nccl.NCCLCollConfig(launch_completion_event=event.handle)
                    _pre_mul_sum_allreduce(comm, buffers, config=config)
            assert err.value.status == Result.InvalidUsage
            check_hip(shim_hip.hipDeviceSynchronize())
    finally:
        comm.destroy()
