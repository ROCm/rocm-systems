# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""GIN examples 01 and 03 per backend, and 04 across both, each in a subprocess since the GIN
backend environment is read at init."""

from __future__ import annotations

import importlib.util
import json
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


TWO_LEVEL = os.path.join(EXAMPLES_DIR, "04_gin_two_level_allreduce.py")


def _require_proxy_and_sdma():
    try:
        mask = rccl_fly.bitcode_gin_backend_mask()
    except rccl_fly.RcclBitcodeError as exc:
        pytest.skip(str(exc))
    for backend, gin_type in GIN_TYPES.items():
        if not mask & (1 << int(gin_type)):
            pytest.skip(f"bitcode has no {backend} GIN backend")


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 GPUs")
def test_two_level_allreduce():
    """Example 04 on one node split into two emulated hosts: proxy across them, SDMA inside each."""
    _require_proxy_and_sdma()
    nranks = 8 if torch.cuda.device_count() >= 8 else 4
    cmd = [sys.executable, TWO_LEVEL,
           "--nranks", str(nranks), "--fake-hosts", "2", "--soak-rounds", "50",
           "--require", "--timeout", str(EXAMPLE_TIMEOUT_S)]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300)
    assert r.returncode == 0, f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


def test_two_level_rejects_too_many_hosts():
    """Nine hosts of two would alias the per-CTA signal ids; the example refuses before init."""
    cmd = [sys.executable, TWO_LEVEL, "--nranks", "18", "--local", "2", "--timeout", "120"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "needs 2 to 8 hosts" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


@pytest.mark.parametrize("missing", sorted(GIN_TYPES))
def test_two_level_checks_bitcode_first(missing, monkeypatch):
    """A bitcode without proxy or SDMA stops TwoLevelRank before it creates a communicator."""
    from nccl.core.device.flydsl import _bitcode
    mask = sum(1 << int(t) for b, t in GIN_TYPES.items() if b != missing)
    monkeypatch.setattr(_bitcode, "find_bitcode", lambda: "fake.bc")
    monkeypatch.setattr(_bitcode, "bitcode_gin_backend_mask", lambda bc=None: mask)
    monkeypatch.syspath_prepend(EXAMPLES_DIR)
    spec = importlib.util.spec_from_file_location("two_level", TWO_LEVEL)
    two_level = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(two_level)
    with pytest.raises(rccl_fly.RcclBitcodeError, match="is not compiled"):
        two_level.TwoLevelRank(0, 4, 2, None, 4096)


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires 8 GPUs")
def test_two_level_two_launchers(tmp_path):
    """Two launchers on one node stand in for two nodes (4 emulated hosts of 2 ranks): the unique
    id goes through --uid-file, only node 0 writes --out, and node 0 removes the uid file."""
    _require_proxy_and_sdma()
    uid = tmp_path / "uid"
    # Files, not pipes: a pipe drained after the other launcher's can fill and stall that node.
    logs = [tmp_path / f"node{n}.log" for n in range(2)]
    procs = []
    for n in range(2):
        with open(logs[n], "w") as f:
            procs.append(subprocess.Popen(
                [sys.executable, TWO_LEVEL, "--nranks", "8", "--nodes", "2", "--node-rank", str(n),
                 "--fake-hosts", "2", "--uid-file", str(uid), "--sizes", "4096,1048576",
                 "--soak-rounds", "10", "--require", "--timeout", str(EXAMPLE_TIMEOUT_S),
                 "--out", str(tmp_path / f"node{n}.json")],
                cwd=EXAMPLES_DIR, stdout=f, stderr=subprocess.STDOUT))
    try:
        for p in procs:
            p.wait(timeout=EXAMPLE_TIMEOUT_S + 300)
    finally:
        for p in procs:
            p.kill()
    log = "\n".join(f"== node {n}\n{logs[n].read_text()[-6000:]}" for n in range(2))
    assert [p.returncode for p in procs] == [0, 0], log
    info = json.loads((tmp_path / "node0.json").read_text())["info"]
    assert (info["host"], info["local_rank"]) == (0, 0), log
    assert not (tmp_path / "node1.json").exists(), "node 1 wrote --out"
    assert not uid.exists(), "node 0 left the uid file behind"


def test_share_unique_id_file(tmp_path, monkeypatch):
    """Node 0 never writes the id through a symlink planted at its temporary path, the file is
    mode 0600, and another node reads the same id back."""
    monkeypatch.syspath_prepend(EXAMPLES_DIR)
    import gin_harness
    uid, victim = tmp_path / "uid", tmp_path / "victim"
    planted = tmp_path / f"uid.{os.getpid()}.tmp"
    planted.symlink_to(victim)
    with pytest.raises(FileExistsError):
        gin_harness._share_unique_id(2, 0, str(uid), 1)
    assert not victim.exists() and not uid.exists()
    planted.unlink()
    published = gin_harness._share_unique_id(2, 0, str(uid), 1)
    assert uid.stat().st_mode & 0o777 == 0o600
    assert bytes(gin_harness._share_unique_id(2, 1, str(uid), 1)) == bytes(published)


def test_two_level_refuses_existing_uid_file(tmp_path):
    """A uid file left by an earlier run must not be reused: node 0 stops instead of overwriting
    it, since another node may already have read the stale id."""
    uid = tmp_path / "uid"
    uid.write_bytes(b"stale")
    cmd = [sys.executable, TWO_LEVEL, "--nranks", "8", "--nodes", "2", "--node-rank", "0",
           "--fake-hosts", "2", "--uid-file", str(uid), "--timeout", "60"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 and "exists, perhaps from an earlier run" in r.stderr, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
    assert uid.read_bytes() == b"stale"
