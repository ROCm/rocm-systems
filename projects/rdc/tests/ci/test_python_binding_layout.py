"""
The Python binding against rdc.h
================================
rdc_bootstrap.py repeats rdc.h's structures, field IDs, enums and limits by hand,
and RDC writes whole C structures through the pointers that Python passes. A
program compiled against rdc.h prints the compiler's sizes, offsets and values,
and the tests compare the binding with them. No GPU needed; needs a C++ compiler.
"""

import ctypes
import enum
import importlib
import os
import shlex
import shutil
import subprocess
import sys

import pytest

# The binding's names for rdc.h types that rdc.h names otherwise.
C_TYPE = {"rdc_anonymous_0": "rdc_field_value_data"}

# Names that earlier releases of the binding gave CPU fields, and the rdc.h field each is.
FIELD_ALIASES = {
    "RDC_FI_CPU_COUNT": "RDC_FI_CPU_SKT_COUNT",
    "RDC_FI_CPU_SOCKET_COUNT": "RDC_FI_CPU_SKT_COUNT",
    "RDC_FI_CPU_CORES_PER_SOCKET": "RDC_FI_CPU_CORES_PER_SKT",
    "RDC_FI_CPU_SOCKET_ENERGY": "RDC_FI_CPU_SKT_ENERGY",
    "RDC_FI_CPU_SOCKET_ACTIVE_FREQ_LIMIT": "RDC_FI_CPU_SKT_ACTIVE_FREQ_LIMIT",
    "RDC_FI_CPU_SOCKET_FREQ_LIMIT_SRC": "RDC_FI_CPU_SKT_FREQ_LIMIT_SRC",
    "RDC_FI_CPU_SOCKET_FREQ_RANGE_MAX": "RDC_FI_CPU_SKT_FREQ_RANGE_MAX",
    "RDC_FI_CPU_SOCKET_FREQ_RANGE_MIN": "RDC_FI_CPU_SKT_FREQ_RANGE_MIN",
    "RDC_FI_CPU_SOCKET_C0_RESIDENCY": "RDC_FI_CPU_SKT_C0_RESIDENCY",
    "RDC_FI_CPU_SOCKET_LCLK_DPM_LEVEL": "RDC_FI_CPU_SKT_LCLK_DPM_LEVEL",
}

# The binding's own enum, which rdc.h does not have.
BINDING_ONLY = {"rdc_metric_type_t"}


@pytest.fixture(scope="module")
def binding(python_binding_dir):
    sys.path.insert(0, python_binding_dir)
    try:
        return importlib.import_module("rdc_bootstrap")
    finally:
        sys.path.pop(0)


def _own(binding, base):
    """The binding's classes derived from `base`, by name."""
    return {
        name: cls
        for name, cls in vars(binding).items()
        if isinstance(cls, type) and issubclass(cls, base) and cls.__module__ == binding.__name__
    }


def _structures(binding):
    return _own(binding, (ctypes.Structure, ctypes.Union))


def _constants(binding):
    """{name: value} of the binding's enums, other than rdc_field_t, and limits."""
    values = {}
    for cls in _own(binding, enum.Enum).values():
        values.update((m.name, m.value) for m in cls)
    for name, cls in _own(binding, ctypes.c_int).items():
        if name != "rdc_field_t" and name not in BINDING_ONLY:
            values.update(
                (k, v) for k, v in vars(cls).items() if k.isupper() and isinstance(v, int)
            )
    values.update(
        (k, v)
        for k, v in vars(binding).items()
        if k.isupper() and type(v) is int and k not in vars(ctypes)  # not ctypes' RTLD_*
    )
    return values


@pytest.fixture(scope="module")
def rdc_h(binding, python_binding_dir, tmp_path_factory):
    """{(kind, name): numbers} that a program compiled against rdc.h prints: kind S is a
    structure's size, M a member's offset and size, E an enum value or limit, F a field ID."""
    source = os.path.dirname(os.path.realpath(python_binding_dir))
    if not os.path.isfile(os.path.join(source, "include", "rdc", "rdc.h")):
        pytest.skip(f"no include/rdc/rdc.h in {source}")
    compiler = shlex.split(os.environ.get("CXX", "")) or [
        shutil.which("c++") or shutil.which("g++")
    ]
    if not compiler[0]:
        pytest.skip("no C++ compiler")
    lines = ["#include <cstddef>", "#include <cstdio>", '#include "rdc/rdc.h"', "int main() {"]
    for name, cls in _structures(binding).items():
        c = C_TYPE.get(name, name)
        lines.append(f'std::printf("S {name} %zu\\n", sizeof({c}));')
        for member, *_ in cls._fields_:
            lines.append(
                f'std::printf("M {name}.{member} %zu %zu\\n", offsetof({c}, {member}), sizeof({c}::{member}));'
            )
    for name in _constants(binding):
        lines.append(f'std::printf("E {name} %lld\\n", static_cast<long long>({name}));')
    # Every field in RDC's field table, which has each rdc_field_t value but the *_FIRST and *_LAST aliases.
    lines.append(
        '#define FLD_DESC_ENT(ID, D, L, S) std::printf("F %s %lld\\n", #ID, static_cast<long long>(ID));'
    )
    lines += ['#include "common/rdc_field.data"', "}"]
    work = tmp_path_factory.mktemp("rdc_h")
    (work / "rdc_h.cc").write_text("\n".join(lines) + "\n")
    env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}  # the sanitizer job's runtime
    built = subprocess.run(
        compiler + ["-I", os.path.join(source, "include"), "-I", source, "rdc_h.cc", "-o", "rdc_h"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    out = subprocess.run(
        [str(work / "rdc_h")], env=env, capture_output=True, text=True, check=True
    ).stdout
    found = {}
    for line in out.splitlines():
        kind, name, *values = line.split()
        found[kind, name] = tuple(int(v) for v in values)
    return found


def test_structures_have_rdc_h_layout(binding, rdc_h):
    # A member that the binding lacks makes the structure shorter than RDC writes, or
    # moves the members after it.
    wrong = []
    for name, cls in _structures(binding).items():
        if ctypes.sizeof(cls) != rdc_h["S", name][0]:
            wrong.append(f"sizeof({name}) is {ctypes.sizeof(cls)}, in rdc.h {rdc_h['S', name][0]}")
        for member, *_ in cls._fields_:
            got = (getattr(cls, member).offset, getattr(cls, member).size)
            if got != rdc_h["M", f"{name}.{member}"]:
                wrong.append(
                    f"{name}.{member} (offset, size) is {got}, in rdc.h {rdc_h['M', f'{name}.{member}']}"
                )
    assert not wrong, "\n".join(wrong)


def test_field_ids_are_rdc_h_ids(binding, rdc_h):
    c = {name: v[0] for (kind, name), v in rdc_h.items() if kind == "F"}
    py = {k: v for k, v in vars(binding.rdc_field_t).items() if k.isupper() and isinstance(v, int)}
    wrong = [f"{name} is missing" for name in sorted(c.keys() - py.keys())]
    for name, value in sorted(py.items()):
        is_name = FIELD_ALIASES.get(name, name)
        if is_name not in c:
            wrong.append(f"{name} is no field of rdc.h")
        elif value != c[is_name]:
            wrong.append(f"{name} is {value}, in rdc.h {c[is_name]}")
    assert not wrong, "\n".join(wrong)


def test_enums_and_limits_have_rdc_h_values(binding, rdc_h):
    wrong = [
        f"{name} is {value}, in rdc.h {rdc_h['E', name][0]}"
        for name, value in sorted(_constants(binding).items())
        if value != rdc_h["E", name][0]
    ]
    assert not wrong, "\n".join(wrong)
