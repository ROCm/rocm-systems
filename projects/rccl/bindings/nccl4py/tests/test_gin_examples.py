# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""GIN examples 01 and 03 per backend, and 04 across both, each in a subprocess since the GIN
backend environment is read at init."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

from nccl.core import NcclGinType  # noqa: E402
from nccl.core.device import flydsl as rccl_fly  # noqa: E402

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "examples", "flydsl")
EXAMPLES = {"01_gin_put_signal.py": [], "03_gin_barrier_ops.py": ["--soak-rounds", "50"]}
GIN_TYPES = {"proxy": NcclGinType.PROXY, "sdma": NcclGinType.ANVIL_SDMA}
# Below the subprocess timeout, so the example's own launcher kills its ranks on a hang.
EXAMPLE_TIMEOUT_S = 1500

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs"),
    pytest.mark.skipif(not os.path.isdir(EXAMPLES_DIR), reason="examples/flydsl not present"),
]


@pytest.mark.parametrize("example", sorted(EXAMPLES))
@pytest.mark.parametrize("backend", sorted(GIN_TYPES))
def test_gin_example(backend, example):
    try:
        mask = rccl_fly.bitcode_gin_backend_mask()
    except rccl_fly.RcclBitcodeError as exc:
        pytest.skip(str(exc))
    if not mask & (1 << int(GIN_TYPES[backend])):
        pytest.skip(f"bitcode has no {backend} GIN backend")
    nranks = min(8, torch.cuda.device_count())
    # --require: a backend compiled into the bitcode has to come up.
    cmd = [sys.executable, os.path.join(EXAMPLES_DIR, example), "--backends", backend,
           "--nranks", str(nranks), "--require", "--timeout", str(EXAMPLE_TIMEOUT_S), *EXAMPLES[example]]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=EXAMPLE_TIMEOUT_S + 300)
    assert r.returncode == 0, f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 GPUs")
def test_two_level_allreduce():
    """Example 04 on one node split into two emulated hosts: proxy across them, SDMA inside each."""
    try:
        mask = rccl_fly.bitcode_gin_backend_mask()
    except rccl_fly.RcclBitcodeError as exc:
        pytest.skip(str(exc))
    for backend, gin_type in GIN_TYPES.items():
        if not mask & (1 << int(gin_type)):
            pytest.skip(f"bitcode has no {backend} GIN backend")
    nranks = 8 if torch.cuda.device_count() >= 8 else 4
    cmd = [sys.executable, os.path.join(EXAMPLES_DIR, "04_gin_two_level_allreduce.py"),
           "--nranks", str(nranks), "--fake-hosts", "2", "--soak-rounds", "50",
           "--require", "--timeout", str(EXAMPLE_TIMEOUT_S)]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=EXAMPLE_TIMEOUT_S + 300)
    assert r.returncode == 0, f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
