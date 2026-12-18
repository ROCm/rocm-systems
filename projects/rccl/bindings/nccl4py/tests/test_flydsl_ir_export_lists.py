# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Drift guard for the bitcode's public surface (CPU only, text level).

``librccl_device.bc`` exports exactly the names passed to
``opt -internalize-public-api-list``.  That list is hand-maintained twice
(``bindings/ir/CMakeLists.txt`` and the standalone ``bindings/ir/Makefile``)
and has to match the ``NCCL_IR_EXPORT`` definitions in
``nccl_device_wrapper{,__impl}.h``.  A name missing from a list is silently
internalized and dead-stripped.  The two lists agreed at the 14c0221 base;
the shim commit on this branch then extended only the CMake copy, so the
Makefile lacked all 50 ``_P``/``_X`` shims.  This test would have caught that.

The upstream by-value barrier-session thunks stay public (develop's
``test_barrier_session_exports`` requires it).  FlyDSL cannot call them: its
FFI is scalar-only and AMDGPU codegen has no lowering for a struct parameter.
The binding table therefore binds only the ``_P`` shims, and ``slim_bitcode``
internalizes everything else before FlyDSL links the module.

Also checks that every symbol the FlyDSL binding table binds is public,
except the one known gap (D5: ``ncclLocalReduceSumCopy_F32_P`` has no
definition in the wrapper).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve()
_N4P = _HERE.parents[1]
_IR = _N4P.parent / "ir"
_OPS_PY = _N4P / "nccl" / "core" / "device" / "flydsl" / "_ops.py"

pytestmark = pytest.mark.skipif(
    not (_IR / "CMakeLists.txt").is_file(),
    reason="bindings/ir not present next to nccl4py (installed package?)",
)

#: Bound by the FlyDSL table but not defined by the wrapper yet (D5).
KNOWN_UNDEFINED_BINDINGS = {"ncclLocalReduceSumCopy_F32_P"}

#: Upstream barrier-session thunks that take ncclCoopAny / handles by value.
BY_VALUE_BARRIER_THUNKS = {
    "ncclLsaBarrierSessionInit", "ncclLsaBarrierSessionArrive",
    "ncclLsaBarrierSessionWait", "ncclLsaBarrierSessionSync",
    "ncclGinBarrierSessionInit", "ncclGinBarrierSessionInitAllContexts",
    "ncclGinBarrierSessionSync", "ncclBarrierSessionInit", "ncclBarrierSessionSync",
}


def _strip_cmake_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def _cmake_list(text: str, var: str) -> list[str]:
    # Strip comments first: group comments may contain parentheses.
    text = _strip_cmake_comments(text)
    m = re.search(rf"set\({var}\s+([^)]*)\)", text)
    assert m, var
    return m.group(1).split()


def _cmake_public_api() -> list[str]:
    text = (_IR / "CMakeLists.txt").read_text()
    names = _cmake_list(text, "RCCL_DEVICE_BC_PUBLIC_API")
    all_t = _cmake_list(text, "RCCL_IR_ALL_TYPES")
    mm_t = _cmake_list(text, "RCCL_IR_MULTIMEM_TYPES")
    for ops, types in ((r"foreach\(_op ([^)]*)\)\s*foreach\(_ty \$\{RCCL_IR_ALL_TYPES\}\)", all_t),
                       (r"foreach\(_op ([^)]*)\)\s*foreach\(_ty \$\{RCCL_IR_MULTIMEM_TYPES\}\)", mm_t)):
        m = re.search(ops, text)
        assert m
        names += [f"{op}_{t}" for op in m.group(1).split() for t in types]
    return names


def _make_public_api() -> list[str]:
    make = shutil.which("make")
    if make:
        res = subprocess.run(
            [make, "-s", "-C", str(_IR), "-f", "Makefile", "NCCL_EMIT_LLVM_IR=1",
             "--eval", "__print_api: ; @echo $(RCCL_DEVICE_BC_PUBLIC_API)", "__print_api"],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().split(",")
    pytest.skip("make unavailable or could not evaluate the Makefile")


def _exported_definitions() -> set[str]:
    text = ((_IR / "nccl_device_wrapper.h").read_text()
            + (_IR / "nccl_device_wrapper__impl.h").read_text())
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"^\s*#\s*define[^\n]*(?:\\\n[^\n]*)*", "", text, flags=re.M)
    return set(re.findall(r"\bNCCL_IR_EXPORT\b\s+(?:[\w:]+[\s*]+)*?\**(\w+)\s*\(", text))


def _ops_symbols() -> tuple[str, ...]:
    spec = importlib.util.spec_from_file_location("_rccl_ops_ut", _OPS_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SYMBOLS


def test_cmake_list_has_no_duplicates():
    names = _cmake_public_api()
    dup = sorted({n for n in names if names.count(n) > 1})
    assert not dup, dup


def test_cmake_and_makefile_lists_agree():
    cm, mk = set(_cmake_public_api()), set(_make_public_api())
    assert cm == mk, {"only_cmake": sorted(cm - mk), "only_makefile": sorted(mk - cm)}


def test_every_listed_name_is_an_export():
    missing = sorted(set(_cmake_public_api()) - _exported_definitions())
    assert not missing, f"listed but not NCCL_IR_EXPORT (would be absent): {missing}"


def test_every_export_is_listed():
    unlisted = sorted(_exported_definitions() - set(_cmake_public_api()))
    # FP8 thunks are compiled only on some targets and are not listed.
    unlisted = [n for n in unlisted if not re.search(r"_F8E[45]M[23]$", n)]
    assert not unlisted, f"NCCL_IR_EXPORT but internalized away: {unlisted}"


def test_by_value_barrier_thunks_stay_public():
    missing = sorted(BY_VALUE_BARRIER_THUNKS - set(_cmake_public_api()))
    assert not missing, missing


def test_flydsl_table_binds_no_by_value_thunk():
    bound = sorted(BY_VALUE_BARRIER_THUNKS & set(_ops_symbols()))
    assert not bound, bound


def test_flydsl_table_symbols_are_public():
    public = set(_cmake_public_api())
    missing = sorted(set(_ops_symbols()) - public - KNOWN_UNDEFINED_BINDINGS)
    assert not missing, missing


CUDA_ONLY_MULTIMEM_RESOURCE_POINTERS = {
    "ncclGetResourceBufferMultimemPointer_X",
    "ncclGetResourceBufferLsaMultimemPointer_X",
}


def test_cuda_only_multimem_resource_pointers_stay_out():
    # core.h builds ncclGetResourceBuffer{,Lsa}MultimemPointer on CUDA only
    # (no AMD target has multimem), so shims over them cannot compile for HIP.
    present = CUDA_ONLY_MULTIMEM_RESOURCE_POINTERS & (
        set(_cmake_public_api()) | set(_make_public_api())
        | _exported_definitions() | set(_ops_symbols()))
    assert not present, sorted(present)


def test_known_gap_is_still_a_gap():
    # When D5 is fixed (shim defined and listed), drop it from
    # KNOWN_UNDEFINED_BINDINGS so the guard covers it again.
    assert not (KNOWN_UNDEFINED_BINDINGS & set(_cmake_public_api()))
