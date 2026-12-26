# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""CPU-only tests for per-arch bitcode selection and the GIN backend guard.

One FlyDSL program runs on several MI systems (gfx942, gfx950, gfx1250), and
the device code differs per architecture, so ``find_bitcode`` picks
``librccl_device.<chip>.bc`` for FlyDSL's target chip and ``check_target``
refuses a bitcode built for another chip.  The GIN backend is chosen per
device communicator at run time, but the device code only dispatches over the
backends compiled in (a missing one is ``__builtin_unreachable``), so
``check_gin_backend`` compares the device communicator's GIN type with the
bitcode's ``ncclGin_BackendMaskAll``.

No flydsl, ROCm or GPU is needed: ``_bitcode.py`` is loaded by path and the
llvm-dis readers are replaced where a bitcode would be read.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest

_NCCL4PY = Path(__file__).resolve().parents[1]
_BITCODE_PY = _NCCL4PY / "nccl" / "core" / "device" / "flydsl" / "_bitcode.py"
_TYPING_PY = _NCCL4PY / "nccl" / "core" / "typing.py"
_CORE_H = _NCCL4PY.parents[1] / "src" / "include" / "nccl_device" / "core.h"


def _load():
    spec = importlib.util.spec_from_file_location("_rccl_bitcode_select_ut", _BITCODE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load()


# --------------------------------------------------------------------------
# find_bitcode: per-arch name first, build and install trees
# --------------------------------------------------------------------------

@pytest.fixture
def no_bc_env(monkeypatch):
    for var in ("RCCL_DEVICE_BC", "RCCL_HOME", "ROCM_PATH"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"BC")
    return path


def test_directory_prefers_the_chip_bitcode(no_bc_env, tmp_path):
    _touch(tmp_path / "librccl_device.bc")
    want = _touch(tmp_path / "librccl_device.gfx942.bc")
    _touch(tmp_path / "librccl_device.gfx950.bc")
    no_bc_env.setenv("RCCL_DEVICE_BC", str(tmp_path))
    assert B.find_bitcode("gfx942") == want


def test_directory_falls_back_to_plain_name(no_bc_env, tmp_path):
    want = _touch(tmp_path / "librccl_device.bc")
    no_bc_env.setenv("RCCL_DEVICE_BC", str(tmp_path))
    assert B.find_bitcode("gfx1250") == want


def test_explicit_file_wins_whatever_the_chip(no_bc_env, tmp_path):
    want = _touch(tmp_path / "custom.bc")
    _touch(tmp_path / "home" / "lib" / "librccl_device.gfx950.bc")
    no_bc_env.setenv("RCCL_DEVICE_BC", str(want))
    no_bc_env.setenv("RCCL_HOME", str(tmp_path / "home"))
    assert B.find_bitcode("gfx950") == want


@pytest.mark.parametrize("explicit", ["missing.bc", "emptydir"])
def test_explicit_path_that_resolves_to_nothing_raises(no_bc_env, tmp_path, explicit):
    (tmp_path / "emptydir").mkdir()
    _touch(tmp_path / "home" / "lib" / "librccl_device.gfx950.bc")
    no_bc_env.setenv("RCCL_DEVICE_BC", str(tmp_path / explicit))
    no_bc_env.setenv("RCCL_HOME", str(tmp_path / "home"))
    with pytest.raises(B.RcclBitcodeError, match=r"RCCL_DEVICE_BC is set"):
        B.find_bitcode("gfx950")


def test_suffixed_chip_picks_its_own_bitcode(no_bc_env, tmp_path):
    _touch(tmp_path / "librccl_device.gfx1250.bc")
    want = _touch(tmp_path / "librccl_device.gfx1250-strict.bc")
    no_bc_env.setenv("RCCL_DEVICE_BC", str(tmp_path))
    assert B.find_bitcode("gfx1250-strict") == want


def test_suffixed_chip_never_takes_the_base_chip_bitcode(no_bc_env, tmp_path):
    _touch(tmp_path / "librccl_device.gfx1250.bc")
    want = _touch(tmp_path / "librccl_device.bc")
    no_bc_env.setenv("RCCL_DEVICE_BC", str(tmp_path))
    assert B.find_bitcode("gfx1250-strict") == want


def test_install_tree_lib_rccl_is_searched(no_bc_env, tmp_path):
    want = _touch(tmp_path / "lib" / "rccl" / "librccl_device.gfx950.bc")
    no_bc_env.setenv("ROCM_PATH", str(tmp_path))
    assert B.find_bitcode("gfx950") == want


def test_chip_bitcode_beats_plain_name_in_the_same_root(no_bc_env, tmp_path):
    _touch(tmp_path / "lib" / "librccl_device.bc")
    want = _touch(tmp_path / "lib" / "rccl" / "librccl_device.gfx942.bc")
    no_bc_env.setenv("RCCL_HOME", str(tmp_path))
    assert B.find_bitcode("gfx942") == want


def test_missing_bitcode_names_the_chip_and_the_build(no_bc_env, tmp_path):
    no_bc_env.setenv("RCCL_HOME", str(tmp_path))
    with pytest.raises(B.RcclBitcodeError) as err:
        B.find_bitcode("gfx1250")
    msg = str(err.value)
    assert "for gfx1250" in msg
    assert "librccl_device.gfx1250.bc" in msg
    assert "BITCODE_LIB_ARCHS" in msg and "ENABLE_ROCSHMEM_GIN" in msg


def test_chip_defaults_to_flydsl_target(no_bc_env, tmp_path, monkeypatch):
    want = _touch(tmp_path / "librccl_device.gfx950.bc")
    _touch(tmp_path / "librccl_device.bc")
    no_bc_env.setenv("RCCL_DEVICE_BC", str(tmp_path))
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: "gfx950")
    assert B.find_bitcode() == want


# --------------------------------------------------------------------------
# FlyDSL's target chip (same two layouts as the abi= check)
# --------------------------------------------------------------------------

class Backend050:
    def pipeline_fragments(self, *, compile_hints):
        return ['rocdl-attach-target{O=2 abi=600 chip=gfx942 correct-sqrt=true '
                'triple=amdgcn-amd-amdhsa wave64=true}']

    def gpu_module_targets(self):
        return []


class Backend055:
    def pipeline_fragments(self, *, compile_hints):
        return ["convert-fly-to-rocdl"]

    def gpu_module_targets(self, *, compile_hints, link_libs=()):
        return ['#rocdl.target<O = 2, triple = "amdgcn-amd-amdhsa", chip = "gfx1250", abi = "600">']


@pytest.mark.parametrize("backend, want", [(Backend050(), "gfx942"), (Backend055(), "gfx1250")])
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


def test_abi_reader_still_returns_int():
    assert B._abi_from_backend(Backend055())[0] == 600


def test_flydsl_target_chip_is_none_without_flydsl(monkeypatch):
    # The submodules too: an import finds a cached dotted name before it
    # looks at the parent, and an earlier test may have imported FlyDSL.
    for name in ("flydsl", "flydsl.compiler", "flydsl.compiler.backends"):
        monkeypatch.setitem(sys.modules, name, None)
    assert B.flydsl_target_chip() is None


def test_flydsl_target_chip_reads_the_backend(monkeypatch):
    backends = types.ModuleType("flydsl.compiler.backends")
    backends.get_backend = lambda: Backend055()  # type: ignore[attr-defined]
    for name, mod in {"flydsl": types.ModuleType("flydsl"),
                      "flydsl.compiler": types.ModuleType("flydsl.compiler"),
                      "flydsl.compiler.backends": backends}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    assert B.flydsl_target_chip() == "gfx1250"


# --------------------------------------------------------------------------
# check_target
# --------------------------------------------------------------------------

def test_target_cpu_is_read_from_the_ir(monkeypatch):
    ir = 'attributes #0 = { "amdgpu-flat-work-group-size"="1,1024" "target-cpu"="gfx942" }\n'
    monkeypatch.setattr(B, "_disassemble", lambda bc: ir)
    assert B.bitcode_target_chip("x.bc") == "gfx942"


@pytest.mark.parametrize("cpu", ["gfx1250-strict", "gfx9-4-generic"])
def test_target_cpu_keeps_its_suffix(monkeypatch, cpu):
    ir = f'attributes #0 = {{ "target-cpu"="{cpu}" "target-features"="+wavefrontsize32" }}\n'
    monkeypatch.setattr(B, "_disassemble", lambda bc: ir)
    assert B.bitcode_target_chip("x.bc") == cpu


def test_base_chip_bitcode_is_refused_for_a_suffixed_chip(monkeypatch):
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: "gfx1250")
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: None)
    with pytest.raises(B.RcclBitcodeError, match="built for gfx1250"):
        B.check_target("x.bc", "gfx1250-strict")


def test_target_mismatch_raises(monkeypatch):
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: "gfx950")
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: None)
    with pytest.raises(B.RcclBitcodeError, match="built for gfx950.*compiles\\s+for gfx942"):
        B.check_target("x.bc", "gfx942")
    assert B.check_target("x.bc", "gfx942", strict=False) == ("gfx950", "gfx942")


@pytest.mark.parametrize("bc_chip, chip", [("gfx942", "gfx942"), (None, "gfx942"), ("gfx950", None)])
def test_target_match_or_unknown_passes(monkeypatch, bc_chip, chip):
    monkeypatch.setattr(B, "bitcode_target_chip", lambda bc: bc_chip)
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: None)
    assert B.check_target("x.bc", chip) == (bc_chip, chip)


def test_resolve_checks_the_target_of_the_chosen_file(no_bc_env, tmp_path, monkeypatch):
    _touch(tmp_path / "librccl_device.bc")
    no_bc_env.setenv("RCCL_DEVICE_BC", str(tmp_path))
    # resolve() disassembles the chosen file once and checks that IR.
    monkeypatch.setattr(B, "_disassemble", lambda bc: 'attributes #0 = { "target-cpu"="gfx950" }\n')
    monkeypatch.setattr(B, "check_abi", lambda bc, **kw: (600, 600))
    monkeypatch.setattr(B, "flydsl_target_chip", lambda: None)
    with pytest.raises(B.RcclBitcodeError, match="target mismatch"):
        B.resolve(["ncclCoopSize"], chip="gfx942")


# --------------------------------------------------------------------------
# GIN backend mask and guard
# --------------------------------------------------------------------------

PROXY, ANVIL_SDMA = 2, 7
PROXY_ONLY = 1 << PROXY
PROXY_AND_SDMA = PROXY_ONLY | 1 << ANVIL_SDMA


@pytest.mark.parametrize("body", ["  ret i32 132\n", "entry:\n  ret i32 132\n"])
def test_mask_is_read_from_the_ir(body):
    ir = ("define i32 @other() {\n  ret i32 1\n}\n"
          "define dso_local noundef i32 @ncclGin_BackendMaskAll() local_unnamed_addr #3 {\n"
          + body + "}\n")
    assert B._gin_mask_from_ir(ir) == PROXY_AND_SDMA


def test_mask_absent_or_not_constant():
    assert B._gin_mask_from_ir("define i32 @ncclCoopSize(ptr %0) {\n  ret i32 1\n}\n") is None
    ir = "define i32 @ncclGin_BackendMaskAll() {\n  %1 = load i32, ptr @m\n  ret i32 %1\n}\n"
    assert B._gin_mask_from_ir(ir) is None


def test_mask_reader_raises_on_old_bitcode(monkeypatch):
    monkeypatch.setattr(B, "_disassemble", lambda bc: "")
    with pytest.raises(B.RcclBitcodeError, match="ncclGin_BackendMaskAll"):
        B.bitcode_gin_backend_mask("old.bc")


def test_sdma_comm_against_proxy_only_bitcode_raises(monkeypatch):
    monkeypatch.setattr(B, "bitcode_gin_backend_mask", lambda bc: PROXY_ONLY)
    with pytest.raises(B.RcclBitcodeError) as err:
        B.check_gin_backend(ANVIL_SDMA, "x.bc")
    msg = str(err.value)
    assert "ANVIL_SDMA (7)" in msg and "compiled: PROXY" in msg
    assert "ENABLE_ROCSHMEM_GIN=ON" in msg


@pytest.mark.parametrize("gin", [PROXY, ANVIL_SDMA])
def test_compiled_backends_pass(monkeypatch, gin):
    monkeypatch.setattr(B, "bitcode_gin_backend_mask", lambda bc: PROXY_AND_SDMA)
    assert B.check_gin_backend(gin, "x.bc") == gin


def test_no_gin_passes_without_reading_a_bitcode(monkeypatch):
    def boom(bc):
        raise AssertionError("bitcode read for a communicator without GIN")
    monkeypatch.setattr(B, "bitcode_gin_backend_mask", boom)
    assert B.check_gin_backend(0) == 0


ROCSHMEM_GDA = 6


def test_dev_comm_request_wins_over_the_default(monkeypatch):
    # RCCL_GIN_TYPE_LIST=6,7: SDMA is backends[0], but a device communicator
    # that asks for GDA runs on GDA, which the bitcode never compiles.
    monkeypatch.setattr(B, "bitcode_gin_backend_mask", lambda bc: PROXY_AND_SDMA)
    comm = types.SimpleNamespace(gin_type=ANVIL_SDMA, railed_gin_type=ANVIL_SDMA)
    assert B.check_gin_backend(comm, "x.bc") == ANVIL_SDMA
    with pytest.raises(B.RcclBitcodeError, match=r"ROCSHMEM_GDA \(6\)"):
        B.check_gin_backend(comm, "x.bc", requirements=types.SimpleNamespace(gin_type=ROCSHMEM_GDA))
    with pytest.raises(B.RcclBitcodeError, match=r"ROCSHMEM_GDA \(6\)"):
        B.check_gin_backend(PROXY, "x.bc", requirements=types.SimpleNamespace(gin_type=ROCSHMEM_GDA))


@pytest.mark.parametrize("requested", [None, 0])
def test_unset_request_falls_back_to_railed_type(monkeypatch, requested):
    # A rail-only communicator reports gin_type NONE, yet its device
    # communicators still run on backends[0], which railed_gin_type reports.
    monkeypatch.setattr(B, "bitcode_gin_backend_mask", lambda bc: PROXY_ONLY)
    comm = types.SimpleNamespace(gin_type=0, railed_gin_type=ANVIL_SDMA)
    reqs = types.SimpleNamespace(gin_type=requested)
    for kwargs in ({}, {"requirements": reqs}):
        with pytest.raises(B.RcclBitcodeError, match=r"ANVIL_SDMA \(7\)"):
            B.check_gin_backend(comm, "x.bc", **kwargs)
    monkeypatch.setattr(B, "bitcode_gin_backend_mask", lambda bc: PROXY_AND_SDMA)
    assert B.check_gin_backend(comm, "x.bc", requirements=reqs) == ANVIL_SDMA


# --------------------------------------------------------------------------
# GIN type values: one source of truth, ncclGinType_t in core.h
# --------------------------------------------------------------------------

def _core_h_gin_types() -> dict[str, int]:
    text = _CORE_H.read_text()
    return {m.group(1): int(m.group(2))
            for m in re.finditer(r"NCCL_GIN_TYPE_([A-Z_]+)\s*=\s*(\d+)", text)}


def _ncclgintype_members() -> dict[str, int]:
    tree = ast.parse(_TYPING_PY.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NcclGinType")
    return {t.id: n.value.value for n in cls.body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name)}


def test_ncclgintype_mirrors_core_h():
    assert _ncclgintype_members() == _core_h_gin_types()


def test_backend_names_mirror_core_h():
    want = {v: k for k, v in _core_h_gin_types().items() if v}
    assert B.GIN_BACKEND_NAMES == want
