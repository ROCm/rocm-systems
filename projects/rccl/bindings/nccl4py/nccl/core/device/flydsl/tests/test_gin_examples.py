# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Section [F]: the GIN examples on real GPUs, once per backend.

Runs ``examples/flydsl/01_gin_put_signal.py`` (put + signal) and
``03_gin_barrier_ops.py`` (barrier, put_value, counters, skew, a short
soak) in a subprocess: each spawns one process per GPU, and the GIN
backend is fixed at communicator init by ``NCCL_GIN_TYPE``, so it cannot
share this interpreter. A backend the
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

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), *[os.pardir] * 5, "examples", "flydsl")
EXAMPLES = {"01_gin_put_signal.py": [], "03_gin_barrier_ops.py": ["--soak-rounds", "50"]}
GIN_TYPES = {"proxy": 2, "sdma": 7}

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs"),
    pytest.mark.skipif(not os.path.isdir(EXAMPLES_DIR), reason="examples/flydsl not present"),
]


@pytest.mark.parametrize("example", sorted(EXAMPLES))
@pytest.mark.parametrize("backend", sorted(GIN_TYPES))
def test_gin_example(backend, example):
    if not rccl_fly.bitcode_gin_backend_mask() & (1 << GIN_TYPES[backend]):
        pytest.skip(f"bitcode has no {backend} GIN backend")
    nranks = min(8, torch.cuda.device_count())
    cmd = [sys.executable, os.path.join(EXAMPLES_DIR, example), "--backends", backend,
           "--nranks", str(nranks), *EXAMPLES[example]]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=1800)
    if "SKIP:" in r.stdout:
        pytest.skip(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 0, f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
