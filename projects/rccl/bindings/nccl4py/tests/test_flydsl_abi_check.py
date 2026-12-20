# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""CPU-only tests for the FlyDSL side of the ABI (code object version) check.

FlyDSL 0.5.5 moved ``abi=`` out of the ``rocdl-attach-target{...}`` pipeline
fragment and into the ``#rocdl.target<..., abi = "600">`` attribute returned
by ``gpu_module_targets(compile_hints=...)``.  The binding only read the
pipeline, so on 0.5.5 ``flydsl_code_object_version()`` raised "no
rocdl-attach-target fragment with an abi= setting" and every kernel link
failed before compiling.

The fake backends below reproduce the two real layouts verbatim (strings
taken from flydsl/compiler/backends/rocm.py in the 0.5.0 and 0.5.5 wheels),
so no flydsl install is needed.  ``_bitcode.py`` is loaded by path.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_BITCODE_PY = (Path(__file__).resolve().parents[1]
               / "nccl" / "core" / "device" / "flydsl" / "_bitcode.py")


def _load():
    spec = importlib.util.spec_from_file_location("_rccl_bitcode_abi_ut", _BITCODE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load()


class Backend050:
    """FlyDSL 0.5.0: abi in the pipeline; gpu_module_targets() takes no args, returns []."""

    def pipeline_fragments(self, *, compile_hints):
        return [
            "fly-rewrite-func-signature",
            'rocdl-attach-target{O=2 abi=600 chip=gfx950 correct-sqrt=true daz=false '
            'fast=false features="" finite-only=false module="" triple=amdgcn-amd-amdhsa '
            'unsafe-math=false wave64=true}',
            'gpu-module-to-binary{format=fatbin opts=""}',
        ]

    def gpu_module_targets(self):
        return []


class Backend055:
    """FlyDSL 0.5.5: no rocdl-attach-target; abi only in the #rocdl.target attribute."""

    def pipeline_fragments(self, *, compile_hints):
        return ["fly-rewrite-func-signature", "convert-fly-to-rocdl",
                'gpu-module-to-binary{format=fatbin opts=""}']

    def gpu_module_targets(self, *, compile_hints, link_libs=()):
        return ['#rocdl.target<O = 2, triple = "amdgcn-amd-amdhsa", chip = "gfx950", abi = "600">']


class BackendNeither:
    def pipeline_fragments(self, *, compile_hints):
        return ["convert-fly-to-rocdl"]

    def gpu_module_targets(self, *, compile_hints, link_libs=()):
        return ['#rocdl.target<O = 2, chip = "gfx950">']


class BackendOther:
    """Hypothetical future cov, to prove the value is read, not assumed."""

    def pipeline_fragments(self, *, compile_hints):
        return []

    def gpu_module_targets(self, *, compile_hints, link_libs=()):
        return ['#rocdl.target<O = 3, chip = "gfx950", abi = "500", flags = {fast}>']


@pytest.mark.parametrize("backend, want", [
    (Backend050(), 600),
    (Backend055(), 600),
    (BackendOther(), 500),
])
def test_abi_found_in_either_location(backend, want):
    cov, _ = B._abi_from_backend(backend)
    assert cov == want


def test_abi_missing_reports_where_it_looked():
    cov, searched = B._abi_from_backend(BackendNeither())
    assert cov is None
    assert any("gpu_module_targets" in s for s in searched)
    assert any("pipeline_fragments" in s for s in searched)


def _install_fake_flydsl(monkeypatch, backend):
    backends = types.ModuleType("flydsl.compiler.backends")
    backends.get_backend = lambda: backend  # type: ignore[attr-defined]
    for name, mod in {
        "flydsl": types.ModuleType("flydsl"),
        "flydsl.compiler": types.ModuleType("flydsl.compiler"),
        "flydsl.compiler.backends": backends,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.mark.parametrize("backend", [Backend050(), Backend055()])
def test_flydsl_code_object_version_both_layouts(monkeypatch, backend):
    _install_fake_flydsl(monkeypatch, backend)
    assert B.flydsl_code_object_version() == 600


def test_flydsl_code_object_version_raises_when_absent(monkeypatch):
    _install_fake_flydsl(monkeypatch, BackendNeither())
    with pytest.raises(B.RcclBitcodeError, match="code object version"):
        B.flydsl_code_object_version()


# Module-flag shape from llvm-dis of librccl_device.bc.
_COV600_IR = ('!llvm.module.flags = !{!0}\n'
              '!0 = !{i32 1, !"amdhsa_code_object_version", i32 600}\n')


def test_bitcode_code_object_version_reads_module_flag(monkeypatch):
    monkeypatch.setattr(B, "_disassemble", lambda bc: _COV600_IR)
    assert B.bitcode_code_object_version("x.bc") == 600


def test_bitcode_without_cov_flag_raises(monkeypatch):
    monkeypatch.setattr(B, "_disassemble", lambda bc: "!llvm.module.flags = !{}\n")
    with pytest.raises(B.RcclBitcodeError, match="no amdhsa_code_object_version"):
        B.bitcode_code_object_version("x.bc")


def test_check_abi_mismatch_still_raises(monkeypatch):
    _install_fake_flydsl(monkeypatch, BackendOther())
    monkeypatch.setattr(B, "_disassemble", lambda bc: _COV600_IR)
    with pytest.raises(B.RcclBitcodeError, match="mismatch"):
        B.check_abi("x.bc")
    assert B.check_abi("x.bc", strict=False) == (600, 500)


def test_resolve_checks_abi_before_slimming(monkeypatch, tmp_path):
    # resolve() is the binding's entry point and the only place it checks the cov.
    slimmed = []
    monkeypatch.setattr(B, "find_bitcode", lambda: tmp_path / "librccl_device.bc")
    monkeypatch.setattr(B, "_disassemble", lambda bc: _COV600_IR)
    monkeypatch.setattr(
        B, "slim_bitcode", lambda bc, syms, **kw: slimmed.append(syms) or tmp_path / "slim.bc")
    _install_fake_flydsl(monkeypatch, BackendOther())
    with pytest.raises(B.RcclBitcodeError, match="mismatch"):
        B.resolve(["ncclCoopSize"])
    assert not slimmed
    _install_fake_flydsl(monkeypatch, Backend055())
    assert B.resolve(["ncclCoopSize"]) == tmp_path / "slim.bc"
    assert slimmed == [["ncclCoopSize"]]
