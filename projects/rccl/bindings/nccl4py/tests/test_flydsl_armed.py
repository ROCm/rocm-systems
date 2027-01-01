# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""CPU-only tests for the armed-put host helpers (``flydsl._armed``).

``ArmedChannel`` and ``ArmedGroup`` call four RCCL-only functions through
ctypes.  Off gfx1250 every call is refused before RCCL reads its arguments
closely, so a wrong argument order or a double destroy would pass the GPU
tests there.  These tests replace the library with recording fakes.

``_armed.py`` is loaded by path with a stand-in ``nccl.bindings.nccl``, so
neither the compiled bindings nor ROCm is needed.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

_ARMED_PY = (Path(__file__).resolve().parents[1] / "nccl" / "core" / "device" / "flydsl"
             / "_armed.py")
_LIB_PATH = "/opt/test/lib/librccl.so.1"


class _FakeError(RuntimeError):
    pass


def _check_status(rc):
    if rc != 0:
        raise _FakeError(rc)


@pytest.fixture
def armed(monkeypatch):
    bindings = types.ModuleType("nccl.bindings")
    fake = types.ModuleType("nccl.bindings.nccl")
    fake.check_status = _check_status
    fake.get_library_path = lambda: _LIB_PATH
    bindings.nccl = fake
    monkeypatch.setitem(sys.modules, "nccl", types.ModuleType("nccl"))
    monkeypatch.setitem(sys.modules, "nccl.bindings", bindings)
    monkeypatch.setitem(sys.modules, "nccl.bindings.nccl", fake)
    spec = importlib.util.spec_from_file_location("_armed_ut", _ARMED_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Lib:
    """Recording stand-ins for the four RCCL functions."""

    def __init__(self, rc=0):
        self.rc, self.calls, self.next_ptr = rc, [], 0x1000

    def _out(self, out):
        out._obj.value = self.next_ptr
        self.next_ptr += 0x100

    def ncclGinAnvilArmedChannelCreate(self, comm, peer, depth, out):
        self.calls.append(("create", comm, peer, depth))
        if self.rc == 0:
            self._out(out)
        return self.rc

    def ncclGinAnvilArmedGroupCreate(self, comm, n, peers, depth, out):
        self.calls.append(("group_create", comm, n, list(peers[:n]), depth))
        if self.rc == 0:
            self._out(out)
        return self.rc

    def ncclGinAnvilArmedChannelDestroy(self, comm, ptr):
        self.calls.append(("destroy", comm, ptr))
        return 0

    def ncclGinAnvilArmedGroupDestroy(self, comm, ptr):
        self.calls.append(("group_destroy", comm, ptr))
        return 0


class _Comm:
    def __init__(self, resources):
        self.ptr, self._resources = 0xC0, resources


def test_channel_arguments_registration_and_close(armed, monkeypatch):
    lib = _Lib()
    monkeypatch.setattr(armed, "_lib", lib)
    window = object()
    comm = _Comm([window])
    ch = armed.ArmedChannel(comm, peer=3, depth=64)
    assert lib.calls == [("create", 0xC0, 3, 64)]
    assert ch.ptr == 0x1000 and ch.peer == 3
    # First in the resources, so Communicator.destroy closes it before the window.
    assert comm._resources == [ch, window]
    ch.close()
    ch.close()
    assert lib.calls[1:] == [("destroy", 0xC0, 0x1000)]
    with pytest.raises(ValueError, match="channel is closed"):
        ch.ptr


def test_group_arguments_and_context_manager(armed, monkeypatch):
    lib = _Lib()
    monkeypatch.setattr(armed, "_lib", lib)
    comm = _Comm([])
    with armed.ArmedGroup(comm, (2, 3, 0), depth=128) as g:
        assert g.ptr == 0x1000 and g.peers == [2, 3, 0]
        assert comm._resources == [g]
    assert lib.calls == [("group_create", 0xC0, 3, [2, 3, 0], 128),
                         ("group_destroy", 0xC0, 0x1000)]
    with pytest.raises(ValueError, match="group is closed"):
        g.ptr


@pytest.mark.parametrize("cls, args", [("ArmedChannel", (1,)), ("ArmedGroup", ((1, 2),))])
def test_refused_creation_raises_and_registers_nothing(armed, monkeypatch, cls, args):
    monkeypatch.setattr(armed, "_lib", _Lib(rc=5))
    comm = _Comm([])
    with pytest.raises(_FakeError):
        getattr(armed, cls)(comm, *args)
    assert comm._resources == []


def test_comm_without_resources(armed, monkeypatch):
    """A bare communicator object (no resource list) still works; nothing to register with."""
    lib = _Lib()
    monkeypatch.setattr(armed, "_lib", lib)
    comm = types.SimpleNamespace(ptr=0xC0)
    armed.ArmedChannel(comm, 1).close()
    assert [c[0] for c in lib.calls] == ["create", "destroy"]


def test_loads_the_library_nccl4py_opened(armed, monkeypatch):
    """The functions come from nccl4py's librccl (RTLD_NOLOAD: never a second copy), and a
    librccl without them raises RuntimeError naming it."""
    opened = []

    def cdll(path, mode=0):
        opened.append((path, mode))
        return types.SimpleNamespace()    # no armed functions

    monkeypatch.setattr(armed.ctypes, "CDLL", cdll)
    with pytest.raises(RuntimeError, match=_LIB_PATH):
        armed._rccl()
    assert opened == [(_LIB_PATH, os.RTLD_NOLOAD | os.RTLD_NOW)]
    assert armed._lib is None


def test_argtypes(armed, monkeypatch):
    """The ctypes prototypes match RCCL's (gin_anvil_armed.cc)."""
    funcs = {name: types.SimpleNamespace() for name in (
        "ncclGinAnvilArmedChannelCreate", "ncclGinAnvilArmedChannelDestroy",
        "ncclGinAnvilArmedGroupCreate", "ncclGinAnvilArmedGroupDestroy")}
    monkeypatch.setattr(armed.ctypes, "CDLL",
                        lambda path, mode=0: types.SimpleNamespace(**funcs))
    armed._rccl()
    p = ctypes.POINTER(ctypes.c_void_p)
    assert funcs["ncclGinAnvilArmedChannelCreate"].argtypes == [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, p]
    assert funcs["ncclGinAnvilArmedGroupCreate"].argtypes == [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, p]
    for name in ("ncclGinAnvilArmedChannelDestroy", "ncclGinAnvilArmedGroupDestroy"):
        assert funcs[name].argtypes == [ctypes.c_void_p, ctypes.c_void_p]
    assert all(f.restype is ctypes.c_int for f in funcs.values())
