# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""CPU-only tests for bitcode resolution and slimming in ``_bitcode.py``.

``_bitcode.py`` is loaded by path, as in the other flydsl tests.  The text
checks need no tools; ``test_slim_*`` needs ``llvm-as``, ``llvm-dis`` and
``opt`` from ``$ROCM_PATH`` or ``$PATH`` and skips without them.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

_BITCODE_PY = (Path(__file__).resolve().parents[1]
               / "nccl" / "core" / "device" / "flydsl" / "_bitcode.py")


def _load():
    spec = importlib.util.spec_from_file_location("_rccl_bitcode_slim_ut", _BITCODE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load()


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

@pytest.fixture
def rccl_home_bc(monkeypatch, tmp_path):
    bc = tmp_path / "home" / "lib" / "librccl_device.bc"
    bc.parent.mkdir(parents=True)
    bc.write_bytes(b"")
    monkeypatch.setenv("RCCL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("RCCL_DEVICE_BC", raising=False)
    return bc


def test_explicit_bitcode_wins(monkeypatch, tmp_path, rccl_home_bc):
    explicit = tmp_path / "mine.bc"
    explicit.write_bytes(b"")
    monkeypatch.setenv("RCCL_DEVICE_BC", str(explicit))
    assert B.find_bitcode() == explicit
    monkeypatch.delenv("RCCL_DEVICE_BC")
    assert B.find_bitcode() == rccl_home_bc


def test_installed_bitcode_is_found_under_lib_rccl(monkeypatch, tmp_path, rccl_home_bc):
    rccl_home_bc.unlink()
    installed = tmp_path / "rocm" / "lib" / "rccl" / "librccl_device.bc"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    assert B.find_bitcode() == installed
    # Under one root, the installed location wins over a build tree's lib/.
    (tmp_path / "rocm" / "lib" / "librccl_device.bc").write_bytes(b"")
    assert B.find_bitcode() == installed


def test_missing_explicit_bitcode_raises(monkeypatch, tmp_path, rccl_home_bc):
    # $RCCL_HOME has a bitcode; it must not be picked silently instead.
    monkeypatch.setenv("RCCL_DEVICE_BC", str(tmp_path / "missing.bc"))
    with pytest.raises(B.RcclBitcodeError, match=r"\$RCCL_DEVICE_BC .* not a file"):
        B.find_bitcode()


# ---------------------------------------------------------------------------
# Text checks behind _verify_slim
# ---------------------------------------------------------------------------

# 2.32 parameters carry captures(none) and initializes((0, 8)), whose
# parentheses must not end the parameter list early.
_PTR = "ptr addrspace(1) noundef captures(none) initializes((0, 8)) %a"
_STRUCT = '%"struct.ncclCoopAny::Storage" %s'
_BYVAL = f"define hidden void @f({_PTR}, {_STRUCT}, <4 x i32> %v) #0 {{\n  ret void\n}}\n"
_PTR_ONLY = f"define hidden void @g({_PTR}) #0 {{\n  ret void\n}}\n"


def test_params_balances_attribute_parens():
    params = B._params(B._DEFINE_RE.findall(_BYVAL)[0])
    assert params == [_PTR, _STRUCT, "<4 x i32> %v"]


def test_check_slim_ir_rejects_struct_by_value():
    with pytest.raises(B.RcclBitcodeError, match="struct-by-value"):
        B._check_slim_ir(_BYVAL, ["f"])


def test_check_slim_ir_accepts_pointer_params_and_reports_missing_symbols():
    B._check_slim_ir(_PTR_ONLY, ["g"])
    with pytest.raises(B.RcclBitcodeError, match="dropped requested symbols: h"):
        B._check_slim_ir(_PTR_ONLY, ["g", "h"])


def test_strip_retain_pins():
    text = ('@llvm.used = appending global [1 x ptr] [ptr @f], section "llvm.metadata"\n'
            '@llvm.compiler.used = appending global [1 x ptr] [ptr @f], section "llvm.metadata"\n'
            "@kept = global i32 0\n"
            'attributes #0 = { nounwind "retain" }\n')
    out = B._strip_retain_pins(text)
    assert "@llvm.used" not in out and "@llvm.compiler.used" not in out
    assert "@kept = global i32 0" in out
    assert '"retain"' not in out and "nounwind" in out


# ---------------------------------------------------------------------------
# End-to-end slimming (skips without the tools)
# ---------------------------------------------------------------------------

# @drop takes a struct by value and is pinned by @llvm.used, like the
# NCCL_IR_EXPORT thunks: it is only dead-stripped once the pin is gone.
_PINNED = """\
%struct.S = type { [16 x i8] }

@llvm.used = appending global [2 x ptr] [ptr @keep, ptr @drop], section "llvm.metadata"

declare void @llvm.amdgcn.global.store.b128(ptr addrspace(1) writeonly, <4 x i32>, metadata)

define void @keep(ptr addrspace(1) %p, <4 x i32> %v) {
  call void @llvm.amdgcn.global.store.b128(ptr addrspace(1) %p, <4 x i32> %v, metadata !0)
  ret void
}

define void @drop(%struct.S %s) {
  ret void
}

!0 = !{!""}
"""


def _tool(name):
    try:
        path = B._llvm_tool(name)
    except B.RcclBitcodeError:
        pytest.skip(f"{name} not found under $ROCM_PATH or on $PATH")
    res = subprocess.run([path, "--version"], capture_output=True, text=True)
    ver = re.search(r"LLVM version (\d+)", res.stdout)
    if not ver or int(ver.group(1)) < 15:
        pytest.skip(f"{path} predates opaque pointers")
    return path


@pytest.fixture
def pinned_bc(tmp_path):
    llvm_as = _tool("llvm-as")
    _tool("llvm-dis")
    _tool("opt")
    ll = tmp_path / "pinned.ll"
    ll.write_text(_PINNED)
    bc = tmp_path / "pinned.bc"
    subprocess.run([llvm_as, str(ll), "-o", str(bc)], check=True)
    return bc


def test_slim_strips_pins_then_dead_strips(pinned_bc, monkeypatch):
    monkeypatch.setenv("RCCL_DEVICE_BC", str(pinned_bc))
    monkeypatch.delenv(B.B128_STORE_ENV, raising=False)
    atomic_bc = B.resolve(["keep"], check=False)
    atomic_ir = B._disassemble(atomic_bc)
    assert "@keep(" in atomic_ir and "@drop" not in atomic_ir
    assert "store atomic" in atomic_ir and "!nontemporal" not in atomic_ir

    nt_bc = B.resolve(["keep"], check=False, store_mode="nontemporal")
    assert nt_bc != atomic_bc
    nt_ir = B._disassemble(nt_bc)
    assert "!nontemporal" in nt_ir and "store atomic" not in nt_ir


def test_slim_writes_each_requested_out(pinned_bc, tmp_path):
    outs = [tmp_path / "out" / "a.bc", tmp_path / "out" / "b.bc"]
    outs[0].parent.mkdir()
    for out in outs:
        assert B.slim_bitcode(pinned_bc, ["keep"], out=out) == out
        assert out.is_file()
    assert sorted(p.name for p in outs[0].parent.iterdir()) == ["a.bc", "b.bc"]
