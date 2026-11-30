# *************************************************************************
#  * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#  *
#  * See LICENSE.txt for license information
#  ************************************************************************
"""The version nccl4py's generated bindings record matches librccl.

The nccl4py bindings are generated against one NCCL release and record it in
each file's header and in ``_version_span`` (``nccl.__version__``). That
version must be the one ``ncclGetVersion()`` of the librccl they ship with
reports, which ``makefiles/version.mk`` sets; NCCL 2.32.7-1 moved both to
2.32.7. Stdlib only: runs under pytest or as
``python3 -I test_nccl4py_version_stamp.py [control|feature]`` (exit 0 pass,
1 fail, 77 skip).
"""

import ctypes
import os
import re
import sys

RCCL_DIR = os.environ.get(
    "RCCL_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
)
RCCL_BUILD = os.environ.get("RCCL_BUILD", os.path.join(RCCL_DIR, "build", "release"))
ROCM_PATH = os.environ.get("ROCM_PATH", "/opt/rocm")
BINDINGS = os.path.join(RCCL_DIR, "bindings", "nccl4py", "nccl", "bindings")
GENERATED = (
    "_internal/nccl.pxd",
    "_internal/nccl_linux.pyx",
    "cynccl.pxd",
    "cynccl.pyx",
    "nccl.pxd",
    "nccl.pyx",
)
# NCCL 2.32.7-1 (makefiles/version.mk), as NCCL_VERSION_CODE.
MIN_VERSION_CODE = 23207


class Skip(Exception):
    pass


def _code(version):
    major, minor, patch = (int(x) for x in version.split("."))
    return major * 10000 + minor * 100 + patch


def binding_versions():
    """{file: version} for every generated header, plus _version_span."""
    found = {}
    for rel in GENERATED:
        with open(os.path.join(BINDINGS, rel)) as f:
            text = f.read()
        m = re.search(r"automatically generated with version (\d+\.\d+\.\d+)\.", text)
        assert m, f"{rel}: no 'generated with version' header"
        found[rel] = m.group(1)
        if rel == "nccl.pyx":
            m = re.search(r'^_version_span = "with version (\d+\.\d+\.\d+)"$', text, re.M)
            assert m, "nccl.pyx: no _version_span"
            found["nccl.pyx:_version_span"] = m.group(1)
    return found


def library_version_code():
    lib = os.environ.get("NCCL_LIBRARY")
    candidates = [lib] if lib else [
        os.path.join(RCCL_BUILD, "librccl.so"),
        os.path.join(ROCM_PATH, "lib", "librccl.so"),
    ]
    path = next((p for p in candidates if p and os.path.isfile(p)), None)
    if path is None:
        raise Skip(f"librccl.so not found (RCCL_BUILD={RCCL_BUILD}; set NCCL_LIBRARY)")
    version = ctypes.c_int(0)
    assert ctypes.CDLL(path).ncclGetVersion(ctypes.byref(version)) == 0, path
    return version.value


def check_control():
    """Every generated file records one version, the one librccl reports."""
    versions = binding_versions()
    assert len(set(versions.values())) == 1, f"generated bindings disagree: {versions}"
    lib = library_version_code()
    assert _code(versions["nccl.pyx"]) == lib, f"bindings {versions['nccl.pyx']} != ncclGetVersion() {lib}"


def check_feature():
    """Bindings and librccl both carry at least the NCCL 2.32.7 version stamp."""
    check_control()
    versions = binding_versions()
    lib = library_version_code()
    assert lib >= MIN_VERSION_CODE, f"ncclGetVersion() {lib} < {MIN_VERSION_CODE}"
    for rel, v in versions.items():
        assert _code(v) >= MIN_VERSION_CODE, f"{rel} records {v} < 2.32.7"


def _pytest_wrap(check):
    def test():
        import pytest

        try:
            check()
        except Skip as e:
            pytest.skip(str(e))

    return test


test_bindings_version_matches_library = _pytest_wrap(check_control)
test_bindings_version_is_nccl_2_32_7 = _pytest_wrap(check_feature)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "feature"
    try:
        {"control": check_control, "feature": check_feature}[which]()
    except Skip as e:
        print(f"SKIP: {e}")
        sys.exit(77)
    except AssertionError as e:
        print(f"FAIL: {e}")
        sys.exit(1)
    except Exception as e:  # loader or parse trouble proves nothing either way
        print(f"ERROR: {e!r}")
        sys.exit(2)
    print(f"PASS: {which}")
