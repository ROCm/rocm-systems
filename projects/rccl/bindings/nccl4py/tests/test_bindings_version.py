# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The nccl4py bindings track the NCCL release RCCL implements (AICOMRCCL-3197).

The bindings stamp ``version`` in every versioned struct with the NCCL version
they were generated for, and RCCL gates fields on it: ``ncclCommQueryProperties``
fills the 2.31 ``ncclCommProperties_t`` fields (``commHash`` ..
``devCommRuntimeVersionSize``) only for ``version >= 2.31.0``.

Run through ``bindings_pytest.sh`` or the ``test/nccl4py`` build-smoke harness
(``CPU_SMOKE_TESTS`` and ``GPU_SMOKE_TESTS``); the query tests need one GPU and
skip without one.
"""

import ctypes
import os

import pytest

from nccl.bindings import nccl as bindings


def _stamped_structs():
    """Every bindings struct whose constructor fills NCCL's size/magic/version header."""
    structs = (c for c in vars(bindings).values() if isinstance(c, type) and hasattr(c, "magic"))
    return [cls for cls in structs if hasattr(cls, "version") and cls().magic]


@pytest.fixture(scope="module")
def queried_properties():
    """CommProperties of a one-rank communicator, queried through the bindings."""
    lib = os.environ.get("NCCL_LIBRARY")
    if not lib:
        pytest.skip("NCCL_LIBRARY is not set")
    ndev = ctypes.c_int()
    # dlsym on librccl's handle also searches the HIP runtime it links.
    if ctypes.CDLL(lib).hipGetDeviceCount(ctypes.byref(ndev)) != 0 or ndev.value == 0:
        pytest.skip("no GPU visible")
    comm = bindings.comm_init_all(1, [0])[0]
    try:
        return bindings.comm_query_properties(comm)
    finally:
        bindings.comm_destroy(comm)


def test_control_query_fills_rank(queried_properties):
    loaded, under_test = bindings.get_library_path(), os.environ["NCCL_LIBRARY"]
    # Like dlopen, the loader searches the library path for a name without a slash.
    if "/" in under_test:
        assert os.path.realpath(loaded) == os.path.realpath(under_test), (loaded, under_test)
    else:
        assert os.path.basename(loaded) == under_test, (loaded, under_test)
    assert (queried_properties.rank, queried_properties.n_ranks) == (0, 1)


def test_pod_version_stamp_matches_library_release():
    lib = bindings.get_version()
    stamps = {cls.__name__: cls().version for cls in _stamped_structs()}
    # A struct the loop misses goes unchecked, so it must find at least these.
    assert {"Config", "SimInfo", "CommProperties", "DevCommRequirements"} <= stamps.keys(), stamps
    # RCCL gates a release's fields on NCCL_VERSION(X, Y, 0) and rejects newer stamps.
    outside = {name: stamp for name, stamp in stamps.items() if not lib - lib % 100 <= stamp <= lib}
    assert not outside, f"RCCL implements {lib}, stamps outside its release: {outside}"
    assert set(stamps.values()) == {bindings.__version_code__}, stamps


def test_query_fills_nccl_2_31_fields(queried_properties):
    # RCCL reports sizeof(ncclDevComm_t) only to callers stamped >= 2.31.0, and
    # the regenerated DevComm mirror must have the same size.
    assert queried_properties.dev_comm_runtime_version_size == bindings.dev_comm_dtype.itemsize
