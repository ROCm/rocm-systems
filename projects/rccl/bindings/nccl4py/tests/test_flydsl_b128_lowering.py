# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""IR-level tests for ``_bitcode._lower_b128``.

CPU only: no GPU, no flydsl, no RCCL build.  ``_bitcode.py`` is loaded by
file path so that neither ``nccl`` (compiled bindings) nor the package
``__init__`` (which requires flydsl) has to import.

What is pinned here, for both the AMD-only ``llvm.amdgcn.global.*.b128`` and
the upstream ``llvm.amdgcn.av.*.b128`` intrinsics:

* The GIN request (GFD) stores are lowered to two system-scope relaxed
  ``store atomic i64`` by default -- RCCL's own ``storeGfdChunk`` fallback in
  ``gin_proxy.h``.  A ``!nontemporal`` store can sit in L2 until kernel exit,
  so a kernel that posts a GIN request and then waits for the reply hangs.
  The default must never silently regress to that.
* ``nontemporal`` is still reachable, but only by explicit opt-in.
* Loads are lowered to two system-scope relaxed ``load atomic i64`` in both
  modes, so a polling loop cannot hoist them.
* The lowered IR is valid LLVM (``llvm-as``) and, when an AMDGPU-capable
  ``llc`` is present, codegens to ``global_{store,load}_dwordx2 ... sc0 sc1``
  rather than ``global_store_dwordx4 ... nt``.

The tool-dependent tests skip when ``_bitcode._llvm_tool`` cannot find the
tools; everything else is pure text.
"""

from __future__ import annotations

import importlib.util
import re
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

# Shapes copied from llvm-dis of librccl_device.bc (RCCL 2.32.7) and of the
# av builtins built by ROCm 10.1's clang for gfx950:
#   call void @llvm.amdgcn.global.store.b128(ptr addrspace(1) %233,
#                                           <4 x i32> %232, metadata !4779)
#   tail call void @llvm.amdgcn.av.store.b128.p1(ptr addrspace(1) %0, <4 x i32> %1, metadata !10)
#   !4779 = !{!""}
# The second store names agent scope, which must still be lowered at system scope.
# The declares are kept parseable by older llvm-as (no captures(none)).
_TEMPLATE = """\
target triple = "amdgcn-amd-amdhsa"

declare void @STORE_B128(ptr addrspace(1) writeonly, <4 x i32>, metadata) #0
declare <4 x i32> @LOAD_B128(ptr addrspace(1) readonly, metadata) #0

define void @storeGfdChunk_like(ptr addrspace(1) %q, <4 x i32> %c0, <4 x i32> %c1) {
  %q1 = getelementptr inbounds i8, ptr addrspace(1) %q, i64 16
  call void @STORE_B128(ptr addrspace(1) %q, <4 x i32> %c0, metadata !0)
  tail call void @STORE_B128(ptr addrspace(1) noundef %q1, <4 x i32> noundef %c1, metadata !1)
  ret void
}

define <4 x i32> @ll_load_like(ptr addrspace(1) %src) {
  %v = call <4 x i32> @LOAD_B128(ptr addrspace(1) %src, metadata !0)
  ret <4 x i32> %v
}

attributes #0 = { nounwind }

!0 = !{!""}
!1 = !{!"agent"}
"""

_INTRINSICS = {
    "global": ("llvm.amdgcn.global.store.b128", "llvm.amdgcn.global.load.b128"),
    "av": ("llvm.amdgcn.av.store.b128.p1", "llvm.amdgcn.av.load.b128.p1"),
}


def _module(kind):
    store, load = _INTRINSICS[kind]
    return _TEMPLATE.replace("@STORE_B128", "@" + store).replace("@LOAD_B128", "@" + load)


@pytest.fixture(params=sorted(_INTRINSICS))
def module(request):
    return _module(request.param)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(B.B128_STORE_ENV, raising=False)


def _defs(ir):
    return dict(re.findall(r"^\s*(%[\w.]+) = (.*)$", ir, re.M))


def _addr(defs, ptr):
    """(root pointer, byte offset) of ``ptr``, following i8 GEPs."""
    off = 0
    while m := re.fullmatch(r"getelementptr inbounds i8, ptr addrspace\(1\) (%[\w.]+), i64 (\d+)",
                            defs.get(ptr, "")):
        ptr, off = m.group(1), off + int(m.group(2))
    return ptr, off


def _function(ir, name):
    return re.search(rf"^define [^\n]*@{name}\(.*?^\}}", ir, re.S | re.M).group(0)


_STORE_HALF = r"^\s*store atomic i64 (%[\w.]+), ptr addrspace\(1\) (%[\w.]+) (\S+), align 8$"
_EXTRACT = r"extractelement <2 x i64> (%[\w.]+), i64 ([01])"
_INSERT = r"insertelement <2 x i64> (\S+), i64 (%[\w.]+), i64 ([01])"
_LOAD_HALF = r"load atomic i64, ptr addrspace\(1\) (%[\w.]+) monotonic, align 8"


def _atomic_stores(ir):
    """{(source vector, qword index): (root pointer, byte offset)} of every lowered store half."""
    defs, got = _defs(ir), {}
    for val, ptr, order in re.findall(_STORE_HALF, ir, re.M):
        assert order == "monotonic", order
        vec, idx = re.fullmatch(_EXTRACT, defs[val]).groups()
        src = re.fullmatch(r"bitcast <4 x i32> (%[\w.]+) to <2 x i64>", defs[vec]).group(1)
        got[(src, int(idx))] = _addr(defs, ptr)
    return got


def _atomic_load(ir, dst):
    """{qword index: (root pointer, byte offset)} of the halves that build ``dst``."""
    defs, got = _defs(ir), {}
    vec = re.fullmatch(r"bitcast <2 x i64> (%[\w.]+) to <4 x i32>", defs[dst]).group(1)
    while m := re.fullmatch(_INSERT, defs.get(vec, "")):
        vec, half, idx = m.groups()
        got[int(idx)] = _addr(defs, re.fullmatch(_LOAD_HALF, defs[half]).group(1))
    return got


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

def test_default_lowering_is_two_system_scope_relaxed_u64_stores(module):
    out = B._lower_b128(module)  # no mode argument: the default path

    assert not B._B128_CALL_RE.search(out), "b128 intrinsic survived lowering"
    # Each qword of each source vector lands at its own 8 bytes of the chunk:
    # %c0 at %q+0 / %q+8, %c1 at %q1 (= %q+16) / %q1+8.
    assert _atomic_stores(out) == {
        ("%c0", 0): ("%q", 0), ("%c0", 1): ("%q", 8),
        ("%c1", 0): ("%q", 16), ("%c1", 1): ("%q", 24),
    }, out
    # No `syncscope(...)` == system scope, as in
    # __scoped_atomic_store_n(..., __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM),
    # including for the call that named agent scope.
    assert "syncscope(" not in out
    gfd_fn = _function(out, "storeGfdChunk_like")
    assert "!nontemporal" not in gfd_fn
    assert "store <4 x i32>" not in gfd_fn


def test_atomic_temporaries_are_unique(module):
    out = B._lower_b128(module)
    defs = re.findall(r"^\s*(%__rccl_b128_\w+) =", out, re.M)
    assert len(defs) == len(set(defs)) and defs


@pytest.mark.parametrize("mode", B.B128_STORE_MODES)
def test_loads_are_two_system_scope_relaxed_u64_loads(module, mode):
    out = B._lower_b128(module, mode)
    assert _atomic_load(out, "%v") == {0: ("%src", 0), 1: ("%src", 8)}, out
    ld_fn = _function(out, "ll_load_like")
    assert "!nontemporal" not in ld_fn and "syncscope(" not in ld_fn


def test_declarations_dropped_once_unused(module):
    out = B._lower_b128(module)
    assert not B._B128_DECL_RE.search(out), out
    assert ".b128" not in out


def test_no_b128_is_identity():
    text = "define void @f() {\n  ret void\n}\n"
    assert B._lower_b128(text) == text


@pytest.mark.parametrize("kind", sorted(_INTRINSICS))
def test_unrecognised_form_is_left_for_verify_slim(kind):
    # A global as the pointer operand does not match the pattern; the call must
    # survive untouched so _verify_slim rejects it, rather than being half-rewritten.
    text = ("@g = addrspace(1) global <4 x i32> zeroinitializer\n"
            "define void @f(<4 x i32> %v) {\n"
            f"  call void @{_INTRINSICS[kind][0]}(ptr addrspace(1) @g, "
            "<4 x i32> %v, metadata !0)\n  ret void\n}\n!0 = !{!\"\"}\n")
    out = B._lower_b128(text)
    assert B._B128_CALL_RE.search(out)
    with pytest.raises(B.RcclBitcodeError, match="did not recognise"):
        B._check_slim_ir(out, ["f"])


# Once the library's loops unroll, a GFD chunk whose fields are all known folds
# to a constant vector (seen in ncclBarrierSessionSync and ncclGinFlush), in
# each of llvm-dis's three spellings.
_CONST_TEMPLATE = """\
target triple = "amdgcn-amd-amdhsa"

declare void @STORE_B128(ptr addrspace(1) writeonly, <4 x i32>, metadata) #0

define void @gfd_consts(ptr addrspace(1) %q) {
  %q1 = getelementptr inbounds i8, ptr addrspace(1) %q, i64 16
  %q2 = getelementptr inbounds i8, ptr addrspace(1) %q, i64 32
  call void @STORE_B128(ptr addrspace(1) %q, <4 x i32> <i32 103, i32 0, i32 -1, i32 -1>, metadata !0)
  tail call void @STORE_B128(ptr addrspace(1) %q1, <4 x i32> splat (i32 -1), metadata !0)
  call void @STORE_B128(ptr addrspace(1) noundef %q2, <4 x i32> noundef zeroinitializer, metadata !1)
  ret void
}

attributes #0 = { nounwind }

!0 = !{!""}
!1 = !{!"agent"}
"""


def _const_module(kind):
    return _CONST_TEMPLATE.replace("@STORE_B128", "@" + _INTRINSICS[kind][0])


@pytest.fixture(params=sorted(_INTRINSICS))
def const_module(request):
    return _const_module(request.param)


def test_constant_vectors_lower_to_u64_constant_stores(const_module):
    out = B._lower_b128(const_module)
    assert not B._B128_CALL_RE.search(out), out
    defs = _defs(out)
    got = {}
    for val, ptr, order in re.findall(
            r"^\s*store atomic i64 (-?\d+), ptr addrspace\(1\) (%[\w.]+) (\S+), align 8$", out, re.M):
        assert order == "monotonic", order
        got[_addr(defs, ptr)] = int(val)
    # bitcast <4 x i32> to <2 x i64> is little endian: qword 0 = lane0 | lane1 << 32.
    assert got == {("%q", 0): 103, ("%q", 8): -1,
                   ("%q", 16): -1, ("%q", 24): -1,
                   ("%q", 32): 0, ("%q", 40): 0}, out
    assert "syncscope(" not in out and "bitcast" not in out and "splat" not in out


def test_constant_vectors_nontemporal_are_explicit_vectors(const_module):
    out = B._lower_b128(const_module, "nontemporal")
    assert not B._B128_CALL_RE.search(out), out
    stores = re.findall(r"store <4 x i32> (<[^>]*>), ptr addrspace\(1\) (%[\w.]+), align 16, !nontemporal", out)
    assert stores == [("<i32 103, i32 0, i32 -1, i32 -1>", "%q"),
                      ("<i32 -1, i32 -1, i32 -1, i32 -1>", "%q1"),
                      ("<i32 0, i32 0, i32 0, i32 0>", "%q2")], out


# ---------------------------------------------------------------------------
# Opt-in nontemporal lowering (kept for A/B only)
# ---------------------------------------------------------------------------

def test_nontemporal_is_opt_in_only(monkeypatch, module):
    out = B._lower_b128(module, "nontemporal")
    assert "store atomic" not in out
    assert len(re.findall(r"store <4 x i32> %c[01], ptr addrspace\(1\) %q1?, align 16, !nontemporal", out)) == 2

    monkeypatch.setenv(B.B128_STORE_ENV, "nt")
    assert "store atomic" not in B._lower_b128(module)


# ---------------------------------------------------------------------------
# Tool-backed checks (skip without the tools)
# ---------------------------------------------------------------------------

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


@pytest.mark.parametrize("mode", B.B128_STORE_MODES)
@pytest.mark.parametrize("consts", [False, True], ids=["ssa", "const"])
@pytest.mark.parametrize("kind", sorted(_INTRINSICS))
def test_lowered_ir_assembles(tmp_path, kind, mode, consts):
    llvm_as = _tool("llvm-as")
    ll = tmp_path / "m.ll"
    ll.write_text(B._lower_b128(_const_module(kind) if consts else _module(kind), mode))
    res = subprocess.run([llvm_as, str(ll), "-o", str(tmp_path / "m.bc")],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def _asm_body(asm, fn):
    body = asm[asm.index(f"{fn}:"):]
    return body[:body.index("s_setpc_b64")]


def test_atomic_codegen_is_system_scope_dwordx2(tmp_path, module):
    llc = _tool("llc")
    ll = tmp_path / "m.ll"
    ll.write_text(B._lower_b128(module))
    res = subprocess.run([llc, "-mtriple=amdgcn-amd-amdhsa", "-mcpu=gfx942",
                          str(ll), "-o", "-"], capture_output=True, text=True)
    # An llc without gfx942 may only warn that it "is not a recognized processor" and exit 0.
    unknown_cpu = "is not a recognized processor" in res.stderr
    if unknown_cpu or (res.returncode != 0 and "gfx942" in res.stderr):
        pytest.skip("llc has no gfx942 target")
    assert res.returncode == 0, res.stderr
    stores = re.findall(r"global_store_\w+[^\n]*", _asm_body(res.stdout, "storeGfdChunk_like"))
    assert len(stores) == 4, stores
    assert all(s.startswith("global_store_dwordx2") and "sc0 sc1" in s for s in stores), stores
    assert not any(" nt" in s for s in stores), stores
    loads = re.findall(r"global_load_\w+[^\n]*", _asm_body(res.stdout, "ll_load_like"))
    assert len(loads) == 2, loads
    assert all(s.startswith("global_load_dwordx2") and "sc0 sc1" in s for s in loads), loads
