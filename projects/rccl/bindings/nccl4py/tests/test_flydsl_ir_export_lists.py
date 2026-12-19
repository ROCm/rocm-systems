# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Drift guard for the bitcode's public surface (CPU only, text level).

``NCCL_IR_EXPORT`` is what makes ``librccl_device.bc`` export a name: its
``used, retain`` keeps the thunk through ``opt``'s internalize pass.  The list
passed to ``opt -internalize-public-api-list`` records that surface.  It is
hand-maintained twice (``bindings/ir/CMakeLists.txt`` and the standalone
``bindings/ir/Makefile``) and has to match the ``NCCL_IR_EXPORT`` names in
``nccl_device_wrapper{,__impl}.h`` that ``nccl_device_wrapper__impl.h``
defines.  A name missing from a list is still exported, but unrecorded; a name
declared but never defined is not exported at all.

The upstream by-value barrier-session thunks stay public (develop's
``test_barrier_session_exports`` requires it).  FlyDSL cannot call them: its
FFI is scalar-only and AMDGPU codegen has no lowering for a struct parameter.
The binding table therefore binds only the ``_P`` shims, and ``slim_bitcode``
internalizes everything else before FlyDSL links the module.

Also checks that every symbol the FlyDSL binding table binds is public and
that each row's argument and return widths match the C definition.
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
    if not make:
        pytest.skip("make unavailable")
    res = subprocess.run(
        [make, "-s", "-C", str(_IR), "-f", "Makefile", "NCCL_EMIT_LLVM_IR=1",
         "--eval", "__print_api: ; @echo $(RCCL_DEVICE_BC_PUBLIC_API)", "__print_api"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0 and res.stdout.strip(), (
        f"could not evaluate RCCL_DEVICE_BC_PUBLIC_API in bindings/ir/Makefile: {res.stderr[-2000:]}")
    return res.stdout.strip().split(",")


def _strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _strip_defines(text: str) -> str:
    return re.sub(r"^\s*#\s*define[^\n]*(?:\\\n[^\n]*)*", "", text, flags=re.M)


def _export_declarations() -> set[str]:
    """Names marked ``NCCL_IR_EXPORT`` in either header, declared or defined."""
    text = ((_IR / "nccl_device_wrapper.h").read_text()
            + (_IR / "nccl_device_wrapper__impl.h").read_text())
    text = _strip_defines(_strip_c_comments(text))
    return set(re.findall(r"\bNCCL_IR_EXPORT\b\s+(?:[\w:]+[\s*]+)*?\**(\w+)\s*\(", text))


def _is_defined():
    """Predicate: does ``nccl_device_wrapper__impl.h``, the bitcode's only
    source, give the name a body?  Either directly, or through a
    ``NCCL_IR_DEFINE_<op>(suffix, type)`` macro that pastes ``<op>_<suffix>``."""
    text = _strip_c_comments((_IR / "nccl_device_wrapper__impl.h").read_text())
    families = set(re.findall(r"\b(\w+)_##suffix\s*\(", text))
    bodies = set(re.findall(r"\b(\w+)\s*\([^()]*\)\s*\{", _strip_defines(text)))
    return lambda name: name in bodies or name.rsplit("_", 1)[0] in families


def _exported_definitions() -> set[str]:
    """``NCCL_IR_EXPORT`` names that the bitcode also defines.  A declaration
    alone in nccl_device_wrapper.h exports nothing."""
    defined = _is_defined()
    return {n for n in _export_declarations() if defined(n)}


def _ops_module():
    spec = importlib.util.spec_from_file_location("_rccl_ops_ut", _OPS_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ops_symbols() -> tuple[str, ...]:
    return _ops_module().SYMBOLS


def _prototypes() -> dict[str, tuple[str, str]]:
    """``{name: (return type, parameter list)}`` of every C-linkage definition."""
    text = ((_IR / "nccl_device_wrapper.h").read_text()
            + (_IR / "nccl_device_wrapper__impl.h").read_text())
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"^\s*#\s*define[^\n]*(?:\\\n[^\n]*)*", "", text, flags=re.M)
    defs = re.findall(
        r"\bNCCL_IR_(?:EXPORT|EXTERN_C)\b(?:\s+NCCL_DEVICE_INLINE\b)?"
        r"\s+([\w:\s*]+?)\s*\b(\w+)\s*\(([^()]*)\)\s*\{", text)
    return {name: (" ".join(ret.split()), params) for ret, name, params in defs}


#: Register widths at the call boundary on AMD.  ncclTeam is passed flattened
#: to its three ints (see _ops.py); any other aggregate is unbindable.
_C_WIDTHS = {
    "void": [],
    "int": [32], "unsigned int": [32], "int32_t": [32], "uint32_t": [32],
    "size_t": [64], "unsigned long long": [64], "uint64_t": [64],
    "ncclWindow_t": [64], "ncclCoopMask_t": [64],
    "ncclTeam": [32, 32, 32],
}
_FFI_WIDTHS = {"void": [], "int32": [32], "uint32": [32], "float32": [32],
               "int64": [64], "uint64": [64], "float64": [64]}


def _c_widths(decl: str, named: bool) -> list[int] | None:
    if "*" in decl or "&" in decl:
        return [64]
    words = [w for w in decl.split() if w != "const"]
    if named:
        words = words[:-1]
    return _C_WIDTHS.get(" ".join(words))


def _c_signature(ret: str, params: str) -> tuple[list[int] | None, list[int] | None]:
    args: list[int] = []
    for p in filter(None, (p.strip() for p in params.split(","))):
        w = _c_widths(p, named=True)
        if w is None:
            return _c_widths(ret, named=False), None
        args += w
    return _c_widths(ret, named=False), args


def test_cmake_list_has_no_duplicates():
    names = _cmake_public_api()
    dup = sorted({n for n in names if names.count(n) > 1})
    assert not dup, dup


def test_cmake_and_makefile_lists_agree():
    cm, mk = set(_cmake_public_api()), set(_make_public_api())
    assert cm == mk, {"only_cmake": sorted(cm - mk), "only_makefile": sorted(mk - cm)}


def test_every_export_declaration_is_defined():
    defined = _is_defined()
    undefined = sorted(n for n in _export_declarations() if not defined(n))
    assert not undefined, f"NCCL_IR_EXPORT declared but never defined in nccl_device_wrapper__impl.h: {undefined}"


def test_every_listed_name_is_an_export():
    missing = sorted(set(_cmake_public_api()) - _exported_definitions())
    assert not missing, f"listed but not NCCL_IR_EXPORT (would be absent): {missing}"


def test_every_export_is_listed():
    unlisted = sorted(_exported_definitions() - set(_cmake_public_api()))
    # FP8 thunks are compiled only on some targets and are not listed.
    unlisted = [n for n in unlisted if not re.search(r"_F8E[45]M[23]$", n)]
    assert not unlisted, f"NCCL_IR_EXPORT but not in the public API lists: {unlisted}"


def test_by_value_barrier_thunks_stay_public():
    missing = sorted(BY_VALUE_BARRIER_THUNKS - set(_cmake_public_api()))
    assert not missing, missing


def test_flydsl_table_binds_no_by_value_thunk():
    bound = sorted(BY_VALUE_BARRIER_THUNKS & set(_ops_symbols()))
    assert not bound, bound


def test_flydsl_table_symbols_are_public():
    public = set(_cmake_public_api())
    missing = sorted(set(_ops_symbols()) - public)
    assert not missing, missing


def test_flydsl_table_matches_prototypes():
    # A row whose arg list drifts from its shim still links; it just passes
    # arguments in the wrong registers.
    protos = _prototypes()
    bad = {}
    for name, spec in _ops_module().RCCL_DEVICE_FUNCTIONS.items():
        sym = spec["symbol"]
        if sym not in protos:
            bad[name] = f"no definition of {sym} in bindings/ir"
            continue
        c_ret, c_args = _c_signature(*protos[sym])
        if c_ret is None or c_args is None:
            bad[name] = f"{sym}{protos[sym]} has a parameter or return type with no scalar width"
            continue
        row = (_FFI_WIDTHS[spec["ret"]], [w for a in spec["args"] for w in _FFI_WIDTHS[a]])
        if row != (c_ret, c_args):
            bad[name] = f"table (ret, args) widths {row} != {sym} {(c_ret, c_args)}"
    assert not bad, bad


MULTIMEM_POINTER_SHIMS = {
    "ncclGetMultimemPointer_P",
    "ncclGetLsaMultimemPointer_X",
    "ncclGetResourceBufferMultimemPointer_X",
    "ncclGetResourceBufferLsaMultimemPointer_X",
}


def test_multimem_pointer_shims_stay_out():
    # No AMD target has multimem: these would return an unmapped multicast
    # address, and core.h builds the resource-buffer ones on CUDA only.
    present = MULTIMEM_POINTER_SHIMS & (
        set(_cmake_public_api()) | set(_make_public_api())
        | _export_declarations() | set(_ops_symbols()))
    assert not present, sorted(present)


#: Enums with no fixed underlying type: casting an out-of-range int to one is
#: undefined behaviour, so FFI ints go through ncclIrOrder / ncclIrScope /
#: ncclIrSignalOp instead.
UNFIXED_ENUM_CASTS = re.compile(
    r"\(\s*(?:cuda::memory_order|cuda::thread_scope|ncclGinSignalOp_t)\s*\)")


def test_shims_do_not_cast_ints_to_unfixed_enums():
    for name in ("nccl_device_wrapper.h", "nccl_device_wrapper__impl.h"):
        text = (_IR / name).read_text()
        text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
        text = re.sub(r"//[^\n]*", "", text)
        casts = [text.count("\n", 0, m.start()) + 1 for m in UNFIXED_ENUM_CASTS.finditer(text)]
        assert not casts, f"{name}: unchecked enum casts on lines {casts}"

