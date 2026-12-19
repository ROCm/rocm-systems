# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""CPU-only tests for how ``flydsl.ops`` binds a table row.

``bitcode_path()`` slims to the table symbols the bitcode defines and drops
the rest.  Binding a dropped symbol must raise rather than link an undefined
symbol, which MLIR's ModuleToObject aborts on with no diagnostic.

``ops.py`` and its siblings are loaded by path as a stand-in package, and the
two FlyDSL entry points are stubbed, so neither flydsl nor ROCm is needed.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

_PKG_DIR = Path(__file__).resolve().parents[1] / "nccl" / "core" / "device" / "flydsl"
_PKG = "_rccl_flydsl_ops_ut"


@pytest.fixture
def slimmed():
    """The symbol list of each ``_bitcode.resolve`` call."""
    return []


@pytest.fixture
def ops(monkeypatch, tmp_path, slimmed):
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = [str(_PKG_DIR)]
    monkeypatch.setitem(sys.modules, _PKG, pkg)
    mod = importlib.import_module(f"{_PKG}.ops")

    def resolve(symbols, **kw):
        slimmed.append(list(symbols))
        return tmp_path / "slim.bc"

    monkeypatch.setattr(mod._bitcode, "resolve", resolve)
    yield mod
    for name in [n for n in sys.modules if n.startswith(f"{_PKG}.")]:
        del sys.modules[name]


def _bitcode_defines(monkeypatch, ops, symbols):
    monkeypatch.setattr(
        ops._bitcode, "exported_symbols", lambda bc=None: frozenset(symbols)
    )


@pytest.fixture
def linked(monkeypatch):
    """Stub flydsl's ffi/link_extern and record what gets linked."""
    calls = []
    stubs = {
        "flydsl": {},
        "flydsl.compiler": {},
        "flydsl.compiler.extern_link": {
            "link_extern": lambda fn, bitcode_path: calls.append((fn, bitcode_path))
            or fn,
        },
        "flydsl.expr": {},
        "flydsl.expr.extern": {"ffi": lambda sym, args, ret: (sym, tuple(args), ret)},
    }
    for name, attrs in stubs.items():
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_bind_refuses_symbol_missing_from_bitcode(ops, monkeypatch, linked, slimmed):
    _bitcode_defines(monkeypatch, ops, set(ops.SYMBOLS) - {"ncclDevComm_Rank"})
    with pytest.raises(ops._bitcode.RcclBitcodeError, match="ncclDevComm_Rank"):
        _ = ops.devcomm_rank
    assert not linked
    # Asking the slimmer to keep an absent symbol fails every op, not just this one.
    assert len(slimmed) == 1 and "ncclDevComm_Rank" not in slimmed[0]


def test_bind_links_symbol_present_in_bitcode(
    ops, monkeypatch, linked, slimmed, tmp_path
):
    _bitcode_defines(monkeypatch, ops, set(ops.SYMBOLS) - {"ncclDevComm_Rank"})
    assert ops.devcomm_nranks == ("ncclDevComm_NRanks", ("uint64",), "int32")
    assert slimmed == [[s for s in ops.SYMBOLS if s != "ncclDevComm_Rank"]]
    assert linked == [
        (("ncclDevComm_NRanks", ("uint64",), "int32"), str(tmp_path / "slim.bc"))
    ]
