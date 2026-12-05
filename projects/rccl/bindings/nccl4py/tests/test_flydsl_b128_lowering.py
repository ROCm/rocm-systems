# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""IR-level tests for ``_bitcode._lower_b128`` (D8 workaround, D10 fix).

CPU only: no GPU, no flydsl, no RCCL build.  ``_bitcode.py`` is loaded by
file path so that neither ``nccl`` (compiled bindings) nor the package
``__init__`` (which requires flydsl) has to import.

What is pinned here:

* The GIN request (GFD) stores are lowered to two system-scope relaxed
  ``store atomic i64`` by default -- RCCL's own ``storeGfdChunk`` fallback in
  ``gin_proxy.h``.  A ``!nontemporal`` store can sit in L2 until kernel exit,
  so a kernel that posts a GIN request and then waits for the reply hangs
  (D10).  The default must never silently regress to that.
* ``nontemporal`` is still reachable, but only by explicit opt-in.
* The lowered IR is valid LLVM (``llvm-as``) and, when an AMDGPU-capable
  ``llc`` is present, codegens to ``global_store_dwordx2 ... sc0 sc1``
  rather than ``global_store_dwordx4 ... nt``.

The two tool-dependent tests skip when the tools are missing; everything
else is pure text.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_BITCODE_PY = (Path(__file__).resolve().parents[1]
               / "nccl" / "core" / "device" / "flydsl" / "_bitcode.py")


def _load_bitcode_module():
    spec = importlib.util.spec_from_file_location("_rccl_bitcode_ut", _BITCODE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load_bitcode_module()

# Shapes copied from llvm-dis of librccl_device.bc at 14c0221 (RCCL 2.32.7):
#   call void @llvm.amdgcn.global.store.b128(ptr addrspace(1) %233,
#                                           <4 x i32> %232, metadata !4779)
#   !4779 = !{!""}
# The declare is kept parseable by older llvm-as (no captures(none)).
_MODULE = """\
target triple = "amdgcn-amd-amdhsa"

declare void @llvm.amdgcn.global.store.b128(ptr addrspace(1) writeonly, <4 x i32>, metadata) #0
declare <4 x i32> @llvm.amdgcn.global.load.b128(ptr addrspace(1) readonly, metadata) #0

define void @storeGfdChunk_like(ptr addrspace(1) %q, <4 x i32> %c0, <4 x i32> %c1) {
  %q1 = getelementptr inbounds i8, ptr addrspace(1) %q, i64 16
  call void @llvm.amdgcn.global.store.b128(ptr addrspace(1) %q, <4 x i32> %c0, metadata !0)
  tail call void @llvm.amdgcn.global.store.b128(ptr addrspace(1) noundef %q1, <4 x i32> noundef %c1, metadata !0)
  ret void
}

define <4 x i32> @ll_load_like(ptr addrspace(1) %src) {
  %v = call <4 x i32> @llvm.amdgcn.global.load.b128(ptr addrspace(1) %src, metadata !0)
  ret <4 x i32> %v
}

attributes #0 = { nounwind }

!0 = !{!""}
"""

_ANY_B128 = re.compile(r"@llvm\.amdgcn\.global\.(?:load|store)\.b128\(")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(B.B128_STORE_ENV, raising=False)


# ---------------------------------------------------------------------------
# Mode selection
# ---------------------------------------------------------------------------

def test_default_mode_is_atomic():
    assert B.b128_store_mode() == "atomic"


@pytest.mark.parametrize("raw, want", [
    ("atomic", "atomic"), ("ATOMIC", "atomic"),
    ("nontemporal", "nontemporal"), ("nt", "nontemporal"),
])
def test_env_override(monkeypatch, raw, want):
    monkeypatch.setenv(B.B128_STORE_ENV, raw)
    assert B.b128_store_mode() == want


def test_explicit_arg_beats_env(monkeypatch):
    monkeypatch.setenv(B.B128_STORE_ENV, "nontemporal")
    assert B.b128_store_mode("atomic") == "atomic"


def test_unknown_mode_raises():
    with pytest.raises(B.RcclBitcodeError, match="unknown b128 store lowering"):
        B.b128_store_mode("volatile")


# ---------------------------------------------------------------------------
# Default (atomic) lowering
# ---------------------------------------------------------------------------

def test_default_lowering_is_two_system_scope_relaxed_u64_stores():
    out = B._lower_b128(_MODULE)  # no mode argument: the default path

    assert not _ANY_B128.search(out), "b128 intrinsic survived lowering"
    stores = re.findall(r"^\s*store atomic i64 (\S+), ptr addrspace\(1\) (\S+) (\S+)", out, re.M)
    # 2 source b128 stores -> 4 qword stores.
    assert len(stores) == 4, out
    # monotonic == relaxed; no `syncscope(...)` == system scope, as in
    # __scoped_atomic_store_n(..., __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM).
    assert all(order == "monotonic," for _, _, order in stores), stores
    assert "syncscope(" not in out
    # Store targets are base and base+8 of each chunk.
    assert re.search(r"getelementptr inbounds i8, ptr addrspace\(1\) %q, i64 8", out)
    assert re.search(r"getelementptr inbounds i8, ptr addrspace\(1\) %q1, i64 8", out)
    # The GFD stores must NOT be nontemporal (D10).
    gfd_fn = out[out.index("@storeGfdChunk_like"):out.index("@ll_load_like")]
    assert "!nontemporal" not in gfd_fn
    assert "store <4 x i32>" not in gfd_fn


def test_atomic_temporaries_are_unique():
    out = B._lower_b128(_MODULE)
    defs = re.findall(r"^\s*(%__rccl_b128_\w+) =", out, re.M)
    assert len(defs) == len(set(defs)) and defs


def test_loads_stay_nontemporal_in_both_modes():
    for mode in B.B128_STORE_MODES:
        out = B._lower_b128(_MODULE, mode)
        assert re.search(
            r"%v = load <4 x i32>, ptr addrspace\(1\) %src, align 16, !nontemporal !(\d+)", out
        ), mode
        assert re.search(r"^!\d+ = !\{i32 1\}$", out, re.M), mode


def test_declarations_dropped_once_unused():
    out = B._lower_b128(_MODULE)
    assert "declare void @llvm.amdgcn.global.store.b128" not in out
    assert "declare <4 x i32> @llvm.amdgcn.global.load.b128" not in out


def test_no_b128_is_identity():
    text = "define void @f() {\n  ret void\n}\n"
    assert B._lower_b128(text) == text


def test_unrecognised_form_is_left_for_verify_slim():
    # A constant vector operand does not match the pattern; it must survive
    # untouched so _verify_slim rejects it, rather than being half-rewritten.
    text = ("define void @f(ptr addrspace(1) %p) {\n"
            "  call void @llvm.amdgcn.global.store.b128(ptr addrspace(1) %p, "
            "<4 x i32> zeroinitializer, metadata !0)\n  ret void\n}\n!0 = !{!\"\"}\n")
    out = B._lower_b128(text)
    assert _ANY_B128.search(out)


# ---------------------------------------------------------------------------
# Opt-in nontemporal lowering (kept for A/B only)
# ---------------------------------------------------------------------------

def test_nontemporal_is_opt_in_only(monkeypatch):
    out = B._lower_b128(_MODULE, "nontemporal")
    assert "store atomic" not in out
    assert len(re.findall(r"store <4 x i32> %c[01], ptr addrspace\(1\) %q1?, align 16, !nontemporal", out)) == 2

    monkeypatch.setenv(B.B128_STORE_ENV, "nt")
    assert "store atomic" not in B._lower_b128(_MODULE)


# ---------------------------------------------------------------------------
# Tool-backed checks (skip without the tools)
# ---------------------------------------------------------------------------

def _find_tool(base):
    for name in (base, *(f"{base}-{v}" for v in range(22, 16, -1))):
        p = shutil.which(name)
        if p:
            return p
    return None


@pytest.mark.parametrize("mode", ["atomic", "nontemporal"])
def test_lowered_ir_assembles(tmp_path, mode):
    llvm_as = _find_tool("llvm-as")
    if not llvm_as:
        pytest.skip("llvm-as not found")
    ll = tmp_path / "m.ll"
    ll.write_text(B._lower_b128(_MODULE, mode))
    res = subprocess.run([llvm_as, str(ll), "-o", str(tmp_path / "m.bc")],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_atomic_codegen_is_system_scope_dwordx2(tmp_path):
    llc = _find_tool("llc")
    if not llc:
        pytest.skip("llc not found")
    ll = tmp_path / "m.ll"
    ll.write_text(B._lower_b128(_MODULE))
    res = subprocess.run([llc, "-mtriple=amdgcn-amd-amdhsa", "-mcpu=gfx942",
                          str(ll), "-o", "-"], capture_output=True, text=True)
    if res.returncode != 0 and "gfx942" in res.stderr:
        pytest.skip("llc has no gfx942 target")
    assert res.returncode == 0, res.stderr
    gfd = res.stdout[res.stdout.index("storeGfdChunk_like:"):]
    gfd = gfd[:gfd.index("s_setpc_b64")]
    stores = re.findall(r"global_store_\w+[^\n]*", gfd)
    assert len(stores) == 4, stores
    assert all(s.startswith("global_store_dwordx2") and "sc0 sc1" in s for s in stores), stores
    assert not any(" nt" in s for s in stores), stores
