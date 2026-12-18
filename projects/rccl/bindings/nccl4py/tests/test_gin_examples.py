# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Section [F]: GIN put + signal on real GPUs, once per backend.

Runs ``examples/flydsl/01_gin_put_signal.py`` in a subprocess: it spawns one
process per GPU, and the GIN backend is fixed at communicator init by
``NCCL_GIN_TYPE``, so it cannot share this interpreter. A backend the
bitcode does not compile in is skipped, as is a source tree without the
examples (an installed wheel).
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

from nccl.core.device import flydsl as rccl_fly  # noqa: E402

EXAMPLE = os.path.join(os.path.dirname(__file__), *[os.pardir] * 5,
                       "examples", "flydsl", "01_gin_put_signal.py")
GIN_TYPES = {"proxy": 2, "sdma": 7}

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs"),
    pytest.mark.skipif(not os.path.exists(EXAMPLE), reason="examples/flydsl not present"),
]


@pytest.mark.parametrize("backend", sorted(GIN_TYPES))
def test_gin_put_signal(backend):
    if not rccl_fly.bitcode_gin_backend_mask() & (1 << GIN_TYPES[backend]):
        pytest.skip(f"bitcode has no {backend} GIN backend")
    nranks = min(8, torch.cuda.device_count())
    r = subprocess.run([sys.executable, EXAMPLE, "--backends", backend, "--nranks", str(nranks)],
                       cwd=os.path.dirname(EXAMPLE), capture_output=True, text=True, timeout=1800)
    if "SKIP:" in r.stdout:
        pytest.skip(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 0, f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
