# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""CPU-only tests for the ABI (code object version) and target-chip checks.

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
    monkeypatch.setattr(B, "find_bitcode", lambda chip=None: tmp_path / "librccl_device.bc")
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


# --------------------------------------------------------------------------
# Target chip: the bitcode is built for one BITCODE_LIB_ARCH, and a bitcode
# for another chip links cleanly into the kernel.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("backend, want", [(Backend050(), "gfx950"), (Backend055(), "gfx950")])
def test_chip_found_in_either_location(backend, want):
    assert B._chip_from_backend(backend)[0] == want


class BackendStrict050(Backend050):
    def pipeline_fragments(self, *, compile_hints):
        return ['rocdl-attach-target{O=2 abi=600 chip=gfx1250-strict triple=amdgcn-amd-amdhsa}']


class BackendStrict055(Backend055):
    def gpu_module_targets(self, *, compile_hints, link_libs=()):
        return ['#rocdl.target<O = 2, chip = "gfx1250-strict", features = "+wavefrontsize32">']


@pytest.mark.parametrize("backend", [BackendStrict050(), BackendStrict055()])
def test_chip_keeps_its_suffix(backend):
    assert B._chip_from_backend(backend)[0] == "gfx1250-strict"


def test_flydsl_target_chip_is_none_without_flydsl(monkeypatch):
    # The submodules too: an import finds a cached dotted name before it
    # looks at the parent, and an earlier test may have imported FlyDSL.
    for name in ("flydsl", "flydsl.compiler", "flydsl.compiler.backends"):
        monkeypatch.setitem(sys.modules, name, None)
    assert B.flydsl_target_chip() is None


def test_flydsl_target_chip_reads_the_backend(monkeypatch):
    _install_fake_flydsl(monkeypatch, BackendStrict055())
    assert B.flydsl_target_chip() == "gfx1250-strict"


def test_target_cpu_is_read_from_the_ir(monkeypatch):
    ir = 'attributes #0 = { "amdgpu-flat-work-group-size"="1,1024" "target-cpu"="gfx942" }\n'
    monkeypatch.setattr(B, "_disassemble", lambda bc: ir)
    assert B.bitcode_target_chip("x.bc") == "gfx942"


@pytest.mark.parametrize("cpu", ["gfx1250-strict", "gfx9-4-generic"])
def test_target_cpu_keeps_its_suffix(monkeypatch, cpu):
    ir = f'attributes #0 = {{ "target-cpu"="{cpu}" "target-features"="+wavefrontsize32" }}\n'
    monkeypatch.setattr(B, "_disassemble", lambda bc: ir)
    assert B.bitcode_target_chip("x.bc") == cpu


def test_flydsl_target_chip_is_none_when_the_backend_cannot_say(monkeypatch):
    # FlyDSL is installed but get_backend() fails, as on a node with no GPU.
    class NoGpu:
        def __init__(self):
            raise RuntimeError("no AMD GPU found")

    _install_fake_flydsl(monkeypatch, None)
    monkeypatch.setattr(sys.modules["flydsl.compiler.backends"], "get_backend", NoGpu)
    assert B.flydsl_target_chip() is None


def test_target_mismatch_raises(monkeypatch):
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: "gfx950")
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: None)
    with pytest.raises(B.RcclBitcodeError,
                       match=r"built for gfx950.*compiles\s+for gfx942(.|\n)*BITCODE_LIB_ARCHS?=gfx942") as e:
        B.check_target("x.bc", "gfx942")
    # The target came from chip=, not from FlyDSL, so there is no detection to override.
    assert "FLYDSL_GPU_ARCH" not in str(e.value)
    assert B.check_target("x.bc", "gfx942", strict=False) == ("gfx950", "gfx942")


def test_base_chip_bitcode_is_refused_for_a_suffixed_chip(monkeypatch):
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: "gfx1250")
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: None)
    with pytest.raises(B.RcclBitcodeError, match="built for gfx1250"):
        B.check_target("x.bc", "gfx1250-strict")


def test_mismatch_with_flydsl_names_both_fixes(monkeypatch):
    # A pip ROCm toolchain makes FlyDSL detect plain gfx1250 on gfx1250-strict
    # hardware. There the bitcode is right and FlyDSL's chip is wrong, so
    # rebuilding the bitcode cannot be the only fix offered.
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: "gfx1250-strict")
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: "gfx1250")
    with pytest.raises(B.RcclBitcodeError, match="target mismatch") as e:
        B.check_target("x.bc")
    assert "-DBITCODE_LIB_ARCHS=gfx1250)" in str(e.value)
    assert "FLYDSL_GPU_ARCH=gfx1250-strict" in str(e.value)


def test_generic_bitcode_is_refused_for_a_concrete_chip(monkeypatch):
    # Chips are compared as names; a generic family is not matched to its members.
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: "gfx9-4-generic")
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: "gfx942")
    with pytest.raises(B.RcclBitcodeError, match="built for gfx9-4-generic"):
        B.check_target("x.bc")


@pytest.mark.parametrize("bc_chip, chip", [("gfx942", "gfx942"), (None, "gfx942"), ("gfx950", None)])
def test_target_match_or_unknown_passes(monkeypatch, bc_chip, chip):
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: bc_chip)
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: None)
    assert B.check_target("x.bc", chip) == (bc_chip, chip)


def test_chip_that_disagrees_with_flydsl_raises(monkeypatch):
    # FlyDSL compiles for its own chip whatever chip= says, so a gfx942
    # bitcode must not pass because the caller named gfx942 on a gfx950 node.
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: "gfx942")
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: "gfx950")
    with pytest.raises(B.RcclBitcodeError,
                       match="chip=gfx942 disagrees(.|\n)*gfx950(.|\n)*FLYDSL_GPU_ARCH=gfx942"):
        B.check_target("x.bc", "gfx942")
    # Agreeing with FlyDSL, or left to it, the bitcode is what is compared.
    with pytest.raises(B.RcclBitcodeError, match="target mismatch"):
        B.check_target("x.bc", "gfx950")
    with pytest.raises(B.RcclBitcodeError, match="target mismatch"):
        B.check_target("x.bc")
    # Without raising, it still reports the chip FlyDSL builds for, so the mismatch shows.
    assert B.check_target("x.bc", "gfx942", strict=False) == ("gfx942", "gfx950")


def _ir(cpu):
    return _COV600_IR + f'attributes #0 = {{ "target-cpu"="{cpu}" }}\n'


def test_resolve_checks_the_target_before_slimming(monkeypatch, tmp_path):
    # A gfx950 bitcode on a gfx942 node: the cov matches, the chip does not.
    slimmed, disassembled = [], []
    ir = {"cpu": "gfx950"}
    monkeypatch.setattr(B, "find_bitcode", lambda chip=None: tmp_path / "librccl_device.bc")
    monkeypatch.setattr(B, "_disassemble", lambda bc: disassembled.append(bc) or _ir(ir["cpu"]))
    monkeypatch.setattr(
        B, "slim_bitcode", lambda bc, syms, **kw: slimmed.append(syms) or tmp_path / "slim.bc")
    _install_fake_flydsl(monkeypatch, Backend055())  # cov 600 on gfx950
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: None)
    with pytest.raises(B.RcclBitcodeError, match="target mismatch"):
        B.resolve(["ncclCoopSize"], chip="gfx942")
    # Without chip=, FlyDSL's chip (gfx950 here) is the one compared.
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: "gfx950")
    ir["cpu"] = "gfx942"
    with pytest.raises(B.RcclBitcodeError, match="target mismatch"):
        B.resolve(["ncclCoopSize"])
    with pytest.raises(B.RcclBitcodeError, match="disagrees"):
        B.resolve(["ncclCoopSize"], chip="gfx942")
    assert not slimmed
    assert B.resolve(["ncclCoopSize"], check=False) == tmp_path / "slim.bc"
    ir["cpu"] = "gfx950"
    disassembled.clear()
    assert B.resolve(["ncclCoopSize"]) == tmp_path / "slim.bc"
    assert len(disassembled) == 1  # one llvm-dis run serves both checks


class BackendAbiOnly(Backend055):
    """A FlyDSL that states abi= but moved chip= somewhere this does not read."""

    def gpu_module_targets(self, *, compile_hints, link_libs=()):
        return ['#rocdl.target<O = 2, triple = "amdgcn-amd-amdhsa", abi = "600">']


def test_resolve_refuses_a_flydsl_without_a_chip(monkeypatch, tmp_path):
    # check_abi passed, so FlyDSL is there and its target was read; a missing
    # chip is a layout change, and the target check must not silently pass.
    slimmed = []
    monkeypatch.setattr(B, "find_bitcode", lambda chip=None: tmp_path / "librccl_device.bc")
    monkeypatch.setattr(B, "_disassemble", lambda bc: _ir("gfx950"))
    monkeypatch.setattr(
        B, "slim_bitcode", lambda bc, syms, **kw: slimmed.append(syms) or tmp_path / "slim.bc")
    _install_fake_flydsl(monkeypatch, BackendAbiOnly())
    with pytest.raises(B.RcclBitcodeError, match="no target chip(.|\n)*chip="):
        B.resolve(["ncclCoopSize"])
    assert not slimmed
    # chip= names the target instead, and the bitcode is compared with it.
    with pytest.raises(B.RcclBitcodeError, match="target mismatch"):
        B.resolve(["ncclCoopSize"], chip="gfx942")
    assert B.resolve(["ncclCoopSize"], chip="gfx950") == tmp_path / "slim.bc"
    assert B.resolve(["ncclCoopSize"], check=False) == tmp_path / "slim.bc"
