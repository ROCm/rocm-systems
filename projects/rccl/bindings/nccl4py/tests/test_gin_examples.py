# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""GIN examples 01, 03 and 07 per backend and with GIN_HOST_OPS=1, 04 and 08 across both, 02 over
two launchers and 05's pair checks, each in a subprocess since the GIN backend environment is read
at init; and the harness's GIN_HOST_OPS switch and the launchers' rendezvous."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

from nccl.core import NcclGinType  # noqa: E402
from nccl.core.device import flydsl as rccl_fly  # noqa: E402

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "examples", "flydsl")
EXAMPLES = {"01_gin_put_signal.py": [], "03_gin_barrier_ops.py": ["--soak-rounds", "50"],
            "07_gin_allgather.py": ["--max", str(1 << 20)]}
GIN_TYPES = {"proxy": NcclGinType.PROXY, "sdma": NcclGinType.ANVIL_SDMA}
# Below the subprocess timeout, so the example's own launcher kills its ranks on a hang.
EXAMPLE_TIMEOUT_S = 1500

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs"),
    pytest.mark.skipif(not os.path.isdir(EXAMPLES_DIR), reason="examples/flydsl not present"),
]


def _run_example(backend, example, args=None, env=None):
    try:
        mask = rccl_fly.bitcode_gin_backend_mask()
    except rccl_fly.RcclBitcodeError as exc:
        pytest.skip(str(exc))
    if not mask & (1 << int(GIN_TYPES[backend])):
        pytest.skip(f"bitcode has no {backend} GIN backend")
    nranks = min(8, torch.cuda.device_count())
    # --require: a backend compiled into the bitcode has to come up.
    cmd = [sys.executable, os.path.join(EXAMPLES_DIR, example), "--backends", backend,
           "--nranks", str(nranks), "--require", "--timeout", str(EXAMPLE_TIMEOUT_S),
           *(EXAMPLES[example] if args is None else args)]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


@pytest.mark.parametrize("example", sorted(EXAMPLES))
@pytest.mark.parametrize("backend", sorted(GIN_TYPES))
def test_gin_example(backend, example):
    _run_example(backend, example)


@pytest.mark.parametrize("backend", sorted(GIN_TYPES))
def test_gin_allgather_out_of_place(backend):
    _run_example(backend, "07_gin_allgather.py",
                 args=["--out-of-place", *EXAMPLES["07_gin_allgather.py"]])


@pytest.mark.parametrize("example", sorted(EXAMPLES))
def test_gin_example_host_ops(example):
    """01, 03 and 07 over proxy with GIN_HOST_OPS=1: GinRank builds its buffers and patterns on the
    host, and every check compares host copies (a GPU tensor compared with a host pattern
    raises). 03 soaks 5 rounds, not 50: each round copies its buffers through the host."""
    args = ["--soak-rounds", "5"] if example.startswith("03") else EXAMPLES[example]
    _run_example("proxy", example, args=args, env={"GIN_HOST_OPS": "1"})


@pytest.mark.parametrize("value, on", [("1", True), ("0", False), (None, False)])
def test_host_ops_env(value, on, monkeypatch):
    """GIN_HOST_OPS=1 moves the harness's tensors to the host. The host-ops runs check only the
    exit code, which a mode stuck off would also pass, so load a fresh harness under each value."""
    if value is None:
        monkeypatch.delenv("GIN_HOST_OPS", raising=False)
    else:
        monkeypatch.setenv("GIN_HOST_OPS", value)
    monkeypatch.syspath_prepend(EXAMPLES_DIR)
    # A copy under another name, so the gin_harness other tests import keeps its mode.
    spec = importlib.util.spec_from_file_location(
        "gin_harness_host_ops", os.path.join(EXAMPLES_DIR, "gin_harness.py"))
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    gpu = torch.device("cuda", 0)
    assert h.HOST_OPS is on
    assert h.work_device(gpu) == (torch.device("cpu") if on else gpu)
    if on:
        assert h.pattern(0, 8, gpu).device.type == "cpu"
        t = torch.ones(8, dtype=torch.uint8)
        h.zero_(t)
        assert int(t.count_nonzero()) == 0


TWO_LEVEL = os.path.join(EXAMPLES_DIR, "04_gin_two_level_allreduce.py")


def _require_gin_backends(*backends):
    try:
        mask = rccl_fly.bitcode_gin_backend_mask()
    except rccl_fly.RcclBitcodeError as exc:
        pytest.skip(str(exc))
    for backend in backends:
        if not mask & (1 << int(GIN_TYPES[backend])):
            pytest.skip(f"bitcode has no {backend} GIN backend")


def _require_proxy_and_sdma():
    _require_gin_backends("proxy", "sdma")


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


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 GPUs")
def test_two_level_host_ops():
    """Example 04 with GIN_HOST_OPS=1, the mode for GPUs torch has no kernels for: tensors are
    built and checked on the CPU and only copied to and from the GPU."""
    _require_proxy_and_sdma()
    cmd = [sys.executable, TWO_LEVEL, "--nranks", "4", "--fake-hosts", "2",
           "--sizes", "4096,1048576", "--soak-rounds", "10", "--bench", "5", "--require",
           "--timeout", str(EXAMPLE_TIMEOUT_S)]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300, env=dict(os.environ, GIN_HOST_OPS="1"))
    assert r.returncode == 0, f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 GPUs")
@pytest.mark.parametrize("cross", ["proxy", "sdma"])
def test_two_level_pod_emulation(cross):
    """Example 04 with --local and no NCCL_HOSTID, as on a fabric pod: the world LSA team spans
    the node, so the layout check takes its whole-hosts branch, and stage 2 runs over ``cross``."""
    _require_proxy_and_sdma()
    cmd = [sys.executable, TWO_LEVEL, "--nranks", "4", "--local", "2", "--cross", cross,
           "--sizes", "4096,1048576", "--soak-rounds", "10", "--timeout", str(EXAMPLE_TIMEOUT_S)]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300)
    if r.returncode == 0 and "SKIP:" in r.stdout:
        pytest.skip(r.stdout.split("SKIP:", 1)[1].strip().splitlines()[0])
    assert r.returncode == 0 and "PASS: two-level allreduce" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


def test_two_level_rejects_too_many_hosts():
    """Nineteen hosts of two would alias the per-CTA signal ids; the example refuses before init."""
    cmd = [sys.executable, TWO_LEVEL, "--nranks", "38", "--local", "2", "--timeout", "120"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "needs 2 to 18 hosts" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


def _load_example(path, monkeypatch):
    monkeypatch.syspath_prepend(EXAMPLES_DIR)
    spec = importlib.util.spec_from_file_location("two_level", path)
    two_level = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(two_level)
    return two_level


def _example_without_backend(path, missing, monkeypatch):
    """The example at ``path`` as a module, with a bitcode that lacks the ``missing`` backend."""
    from nccl.core.device.flydsl import _bitcode
    mask = sum(1 << int(t) for b, t in GIN_TYPES.items() if b != missing)
    monkeypatch.setattr(_bitcode, "find_bitcode", lambda: "fake.bc")
    monkeypatch.setattr(_bitcode, "bitcode_gin_backend_mask", lambda bc=None: mask)
    return _load_example(path, monkeypatch)


@pytest.mark.parametrize("missing", sorted(GIN_TYPES))
def test_two_level_checks_bitcode_first(missing, monkeypatch):
    """A bitcode without proxy or SDMA stops TwoLevelRank before it creates a communicator."""
    two_level = _example_without_backend(TWO_LEVEL, missing, monkeypatch)
    with pytest.raises(rccl_fly.RcclBitcodeError, match="is not compiled"):
        two_level.TwoLevelRank(0, 4, 2, None, 4096, barrier=None)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_launchers(tmp_path, cmds, envs):
    """Run one launcher per command, as the nodes of one run; return their exit codes and logs."""
    # Files, not pipes: a pipe drained after the other launcher's can fill and stall that node.
    logs = [tmp_path / f"node{n}.log" for n in range(len(cmds))]
    procs = []
    for cmd, env, path in zip(cmds, envs, logs):
        with open(path, "w") as f:
            procs.append(subprocess.Popen(cmd, cwd=EXAMPLES_DIR, stdout=f, stderr=subprocess.STDOUT,
                                          env=env))
    try:
        for p in procs:
            p.wait(timeout=EXAMPLE_TIMEOUT_S + 300)
    finally:
        for p in procs:
            p.kill()
    return [p.returncode for p in procs], [path.read_text() for path in logs]


def _report(logs):
    return "\n".join(f"== node {n}\n{log[-6000:]}" for n, log in enumerate(logs))


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires 8 GPUs")
def test_two_level_two_launchers(tmp_path):
    """Two launchers on one node stand in for two nodes (4 emulated hosts of 2 ranks): they meet
    at node 0's --rendezvous, and only node 0 writes --out."""
    _require_proxy_and_sdma()
    rendezvous = f"127.0.0.1:{_free_port()}"
    cmds = [[sys.executable, TWO_LEVEL, "--nranks", "8", "--nodes", "2", "--node-rank", str(n),
             "--fake-hosts", "2", "--rendezvous", rendezvous, "--sizes", "4096,1048576",
             "--soak-rounds", "10", "--require", "--timeout", str(EXAMPLE_TIMEOUT_S),
             "--out", str(tmp_path / f"node{n}.json")] for n in range(2)]
    codes, logs = _run_launchers(tmp_path, cmds, [None, None])
    assert codes == [0, 0], _report(logs)
    info = json.loads((tmp_path / "node0.json").read_text())["info"]
    assert (info["host"], info["local_rank"]) == (0, 0), _report(logs)
    assert not (tmp_path / "node1.json").exists(), "node 1 wrote --out"


TWO_LEVEL_AG = os.path.join(EXAMPLES_DIR, "08_gin_two_level_allgather.py")


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 GPUs")
@pytest.mark.parametrize("layout", ["halves", "pairs", "fake-hosts-proxy",
                                    "halves-host-ops", "one-step", "one-step-local",
                                    "one-step-sdma", "one-step-store"])
def test_two_level_allgather(layout, tmp_path):
    """Example 08 on one node. In two steps: two hosts of half the GPUs and hosts of two, both
    levels on SDMA (--local, no NCCL_HOSTID); two emulated hosts whose rail crosses the NIC over
    proxy; and the halves with GIN_HOST_OPS=1. In one step, which --steps auto picks: no layout
    option, --local, which one step ignores, and each --copy. The banner and --out report the
    layout that ran."""
    nranks = 8 if torch.cuda.device_count() >= 8 else 4
    if layout == "pairs" and nranks == 4:
        pytest.skip("with 4 ranks, hosts of two are the halves")
    args, env = {
        "halves": (["--local", str(nranks // 2), "--steps", "2"], {}),
        "pairs": (["--local", "2", "--steps", "2"], {}),
        "fake-hosts-proxy": (["--fake-hosts", "2", "--cross", "proxy"], {}),
        "halves-host-ops": (["--local", str(nranks // 2), "--steps", "2", "--max", str(1 << 16)],
                            {"GIN_HOST_OPS": "1"}),
        "one-step": ([], {}),
        "one-step-local": (["--local", str(nranks // 2)], {}),
        "one-step-sdma": (["--copy", "sdma"], {}),
        "one-step-store": (["--copy", "store"], {}),
    }[layout]
    _require_gin_backends(*(("proxy", "sdma") if "proxy" in args else ("sdma",)))
    cmd = [sys.executable, TWO_LEVEL_AG, "--nranks", str(nranks), "--max", str(1 << 20),
           *args, "--require", "--timeout", str(EXAMPLE_TIMEOUT_S),
           "--out", str(tmp_path / "out.json")]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300, env=dict(os.environ, **env))
    assert r.returncode == 0 and "PASS: two-level all-gather" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
    steps = 1 if layout.startswith("one-step") else 2
    local = nranks if steps == 1 else 2 if layout == "pairs" else nranks // 2
    hosts = "one host" if steps == 1 else f"{nranks // local} hosts"
    assert f"{nranks} ranks, {hosts} of {local}, " in r.stdout, r.stdout[-6000:]
    assert f"{steps} step(s) =====" in r.stdout, r.stdout[-6000:]
    out = json.loads((tmp_path / "out.json").read_text())
    assert (out["hosts"], out["local"], out["steps"]) == (nranks // local, local, steps)
    copies = {r["copy"] for r in out["results"]}
    if layout in ("one-step-sdma", "one-step-store"):
        assert copies == {layout.rpartition("-")[2]}
    elif steps == 2:
        assert copies == {"sdma"}
    if steps == 1:
        assert {r["blocks"] for r in out["results"] if r["copy"] == "sdma"} <= {1}


def test_two_level_allgather_needs_two_hosts():
    """Two steps with one host of every rank have no rail; 08 refuses them before init."""
    cmd = [sys.executable, TWO_LEVEL_AG, "--nranks", "4", "--local", "4", "--steps", "2",
           "--timeout", "120"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "two steps need 2 or more hosts" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


def test_two_level_allgather_needs_two_ranks():
    """One rank has nobody to gather from, in one step either; 08 refuses it before init."""
    cmd = [sys.executable, TWO_LEVEL_AG, "--nranks", "1", "--timeout", "120"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "needs 2 or more ranks" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


def test_two_level_allgather_one_step_needs_sdma():
    """One step reaches the other hosts over SDMA only; 08 refuses it with a proxy rail."""
    cmd = [sys.executable, TWO_LEVEL_AG, "--nranks", "4", "--local", "2", "--steps", "1",
           "--cross", "proxy", "--timeout", "120"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "needs --cross sdma" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


def test_two_level_allgather_store_needs_one_step():
    """Stores have no second step; 08 refuses them in two."""
    cmd = [sys.executable, TWO_LEVEL_AG, "--nranks", "4", "--local", "2", "--steps", "2",
           "--copy", "store", "--timeout", "120"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "--copy store needs one step" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


def test_two_level_allgather_auto_steps(monkeypatch):
    """--steps auto takes one step up to 16 ranks over SDMA, two with more ranks or over proxy."""
    ag = _load_example(TWO_LEVEL_AG, monkeypatch)
    assert [ag.steps_for("auto", n, "sdma") for n in (2, 8, 16, 20, 32)] == [1, 1, 1, 2, 2]
    assert ag.steps_for("auto", 8, "proxy") == 2
    assert [ag.steps_for(s, n, "sdma") for s, n in (("1", 32), ("2", 8))] == [1, 2]


def test_two_level_allgather_store_shape(monkeypatch):
    """Every chunk is a whole number of the loop's rounds: a partial unrolled round would store
    past the chunk. At most STORE_MAX_BLOCKS CTAs, which the flags and times are sized for."""
    ag = _load_example(TWO_LEVEL_AG, monkeypatch)
    for nranks in range(2, ag.STORE_MAX_RANKS + 1):
        for size in (1 << i for i in range(3, 31)):
            chunks, vec, unroll = ag.store_shape(size, nranks)
            assert size % chunks == 0 and size // chunks % vec == 0
            assert size // chunks % (ag.STORE_THREADS * unroll * vec) == 0 or unroll == 1
            assert unroll == max(ag.STORE_UNROLLS) or size // chunks < 32 * 1024
            assert chunks * (nranks - 1) <= ag.STORE_MAX_BLOCKS


def test_two_level_allgather_store_below(monkeypatch):
    """--copy auto stores below STORE_BELOW up to 8 ranks, and below half of it with 16."""
    ag = _load_example(TWO_LEVEL_AG, monkeypatch)
    for arch, below in ag.STORE_BELOW.items():
        for nranks, limit in ((2, below), (8, below), (16, below // 2)):
            assert [ag.copy_for("auto", s, 1, arch, True, nranks) for s in (limit // 2, limit)] == \
                ["store", "sdma"]


def test_two_level_allgather_store_rank_limit(monkeypatch, capsys):
    """One chunk for 65 peers is more CTAs than the store kernel's times hold: auto puts instead,
    and --copy store is refused before any rank starts."""
    ag = _load_example(TWO_LEVEL_AG, monkeypatch)
    most = ag.STORE_MAX_RANKS
    assert ag.store_shape(8, most)[0] * (most - 1) == ag.STORE_MAX_BLOCKS
    for arch in ag.STORE_BELOW:
        assert [ag.copy_for("auto", 8, 1, arch, True, n) for n in (most, most + 1)] == \
            ["store", "sdma"]
    # Stubbed, or main without its check would start every rank on this node.
    monkeypatch.setattr(ag, "run_ranks", lambda *a, **k: pytest.fail("ranks were started"))
    monkeypatch.setattr(sys, "argv", [TWO_LEVEL_AG, "--nranks", str(most + 1), "--steps", "1",
                                      "--copy", "store"])
    assert ag.main() == 1 and f"at most {most} ranks" in capsys.readouterr().out


def test_two_level_allgather_rejects_uneven_fake_hosts():
    """Three hosts do not divide 8 ranks; 08 refuses rather than run 4 hosts of 2."""
    cmd = [sys.executable, TWO_LEVEL_AG, "--nranks", "8", "--fake-hosts", "3", "--timeout", "120"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "--fake-hosts 3 does not divide" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


@pytest.mark.parametrize("missing", sorted(GIN_TYPES))
def test_two_level_allgather_checks_bitcode_first(missing, monkeypatch):
    """The same for 08's TwoLevelRank, which needs both backends with the rail over proxy."""
    two_level = _example_without_backend(TWO_LEVEL_AG, missing, monkeypatch)
    with pytest.raises(rccl_fly.RcclBitcodeError, match="is not compiled"):
        two_level.TwoLevelRank(0, 4, 2, None, 4096, cross="proxy", max_blocks=1)


PINGPONG = os.path.join(EXAMPLES_DIR, "02_gin_pingpong.py")


def test_pingpong_two_launchers(tmp_path):
    """02 over two launchers that NCCL_HOSTID makes two hosts, one rank each: proxy runs and only
    node 0 prints the table; lsa, whose peer is outside the LSA team, reports itself unavailable
    instead of storing through a peer pointer it does not have."""
    try:
        mask = rccl_fly.bitcode_gin_backend_mask()
    except rccl_fly.RcclBitcodeError as exc:
        pytest.skip(str(exc))
    if not mask & (1 << int(GIN_TYPES["proxy"])):
        pytest.skip("bitcode has no proxy GIN backend")
    rendezvous = f"127.0.0.1:{_free_port()}"
    cmds = [[sys.executable, PINGPONG, "--backends", "proxy,lsa", "--nodes", "2",
             "--node-rank", str(n), "--rendezvous", rendezvous, "--sizes", "8,4096",
             "--lat-budget", "65536", "--bw-budget", "65536", "--timeout", str(EXAMPLE_TIMEOUT_S),
             "--out", str(tmp_path / f"node{n}.json")]
            for n in range(2)]
    envs = [dict(os.environ, NCCL_HOSTID=f"pingpong-node-{n}") for n in range(2)]
    codes, logs = _run_launchers(tmp_path, cmds, envs)
    assert codes == [0, 0], _report(logs)
    assert "proxy lat (us)" in logs[0], _report(logs)
    assert "| size" not in logs[1], "node 1 printed the table"
    assert "proxy" in json.loads((tmp_path / "node0.json").read_text())["results"], _report(logs)
    assert not (tmp_path / "node1.json").exists(), "node 1 wrote --out"
    for log in logs:
        assert "lsa needs both ranks in one LSA team" in log, _report(logs)


VPOD_PAIR = os.path.join(EXAMPLES_DIR, "05_gin_vpod_pair.py")
VPOD_PAIR_QUICK = ["--sizes", "8,4096,1048576", "--lat-budget", "1048576",
                   "--bw-budget", "16777216", "--timeout", str(EXAMPLE_TIMEOUT_S)]


def test_vpod_pair_same_host():
    """05 on two GPUs of one node: default paths (store, load, sdma), data and signal checks."""
    _require_gin_backends("sdma")
    cmd = [sys.executable, VPOD_PAIR, "--same-host", "--paths", "store,load,sdma",
           "--require", *VPOD_PAIR_QUICK]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300)
    assert r.returncode == 0 and "PASS: vPOD pair" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
    assert "store one-way (us)" in r.stdout and "sdma (GB/s)" in r.stdout, r.stdout[-6000:]


def test_vpod_pair_same_host_proxy():
    """05 on two GPUs of one node with proxy too: both GIN device communicators on one
    communicator, data and signal checks."""
    _require_proxy_and_sdma()
    cmd = [sys.executable, VPOD_PAIR, "--same-host", "--paths", "store,load,sdma,proxy",
           "--require", *VPOD_PAIR_QUICK]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300)
    assert r.returncode == 0 and "PASS: vPOD pair" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
    assert "store one-way (us)" in r.stdout and "proxy (GB/s)" in r.stdout, r.stdout[-6000:]


def test_vpod_pair_refuses_one_host():
    """Without --same-host, 05 refuses a single launcher before it starts any rank."""
    r = subprocess.run([sys.executable, VPOD_PAIR, "--timeout", "120"], cwd=EXAMPLES_DIR,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 1 and "start one per host" in r.stdout, \
        f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


def test_vpod_pair_two_launchers_one_host(tmp_path):
    """Two launchers on one host, no NCCL_HOSTID: both ranks see the same host and fail."""
    _require_gin_backends("sdma")
    rendezvous = f"127.0.0.1:{_free_port()}"
    cmds = [[sys.executable, VPOD_PAIR, "--nodes", "2", "--node-rank", str(n),
             "--rendezvous", rendezvous, *VPOD_PAIR_QUICK] for n in range(2)]
    codes, logs = _run_launchers(tmp_path, cmds, [None, None])
    assert codes == [1, 1], _report(logs)
    for log in logs:
        assert "both GPUs are on host" in log, _report(logs)


VPOD_POD_OPT_INS = ("RCCL_GIN_ANVIL_FABRIC_POD", "RCCL_GIN_ANVIL_FABRIC_MEM")


def _vpod_pair_launchers(tmp_path, extra, envs):
    """05 over two launchers with --out per node, the fabric opt-ins left to the launcher."""
    rendezvous = f"127.0.0.1:{_free_port()}"
    cmds = [[sys.executable, VPOD_PAIR, "--nodes", "2", "--node-rank", str(n),
             "--rendezvous", rendezvous, "--out", str(tmp_path / f"node{n}.json"), *extra,
             *VPOD_PAIR_QUICK] for n in range(2)]
    base = {k: v for k, v in os.environ.items() if k not in VPOD_POD_OPT_INS}
    return _run_launchers(tmp_path, cmds, [dict(base, **e) for e in envs])


def _check_vpod_pair_success(tmp_path, codes, logs):
    """Node 0 prints the table and writes --out, recording the fabric opt-ins the launcher set
    by default; node 1 returns once its rank passed and writes nothing."""
    assert codes == [0, 0], _report(logs)
    assert "store one-way (us)" in logs[0] and "\nPASS: vPOD pair\n" in logs[0], _report(logs)
    assert "PASS: vPOD pair (node 0 prints the results)" in logs[1], _report(logs)
    assert "one-way (us)" not in logs[1], "node 1 printed the table"
    out = json.loads((tmp_path / "node0.json").read_text())
    assert sorted(out["results"]["rows"]) == ["load", "sdma", "store"], _report(logs)
    assert {k: out["meta"]["env"].get(k) for k in VPOD_POD_OPT_INS} == \
        dict.fromkeys(VPOD_POD_OPT_INS, "1"), out["meta"]["env"]
    assert not (tmp_path / "node1.json").exists(), "node 1 wrote --out"


def test_vpod_pair_two_launchers(tmp_path):
    """05's two-launcher success path, on any node: two launchers on one host with --same-host,
    one rank each."""
    _require_gin_backends("sdma")
    codes, logs = _vpod_pair_launchers(tmp_path, ["--same-host", "--require"], [{}, {}])
    _check_vpod_pair_success(tmp_path, codes, logs)


def test_vpod_pair_two_launchers_fabric(tmp_path):
    """The same over two hosts that NCCL_HOSTID makes of this node, with MNNVL left on: on an
    MI450 fabric node they stay in one LSA team and the pair runs; elsewhere 05 skips."""
    _require_gin_backends("sdma")
    envs = [{"NCCL_HOSTID": f"vpod-pair-fabric-node-{n}"} for n in range(2)]
    codes, logs = _vpod_pair_launchers(tmp_path, [], envs)
    if codes == [0, 0] and all("SKIP:" in log and "are not in one LSA team" in log
                               for log in logs):
        pytest.skip("no fabric between the two hosts: " +
                    logs[0].split("SKIP:", 1)[1].strip().splitlines()[0])
    _check_vpod_pair_success(tmp_path, codes, logs)


def test_vpod_pair_outside_one_vpod(tmp_path):
    """Two launchers that NCCL_HOSTID makes two hosts without a fabric between them: no LSA
    team spans the pair, so 05 skips; with --require it fails. On an MI450 fabric node MNNVL
    would still join the two hosts in one LSA team, so it is turned off; IB is too, so the
    "hosts" reach each other over local sockets whatever state this node's NICs are in."""
    _require_gin_backends("sdma")
    rendezvous = f"127.0.0.1:{_free_port()}"
    envs = [dict(os.environ, NCCL_HOSTID=f"vpod-pair-node-{n}", NCCL_MNNVL_ENABLE="0",
                 NCCL_IB_DISABLE="1") for n in range(2)]
    for require, want_code in (([], 0), (["--require"], 1)):
        cmds = [[sys.executable, VPOD_PAIR, "--nodes", "2", "--node-rank", str(n),
                 "--rendezvous", rendezvous, *require, *VPOD_PAIR_QUICK] for n in range(2)]
        codes, logs = _run_launchers(tmp_path, cmds, envs)
        assert codes == [want_code] * 2, _report(logs)
        for log in logs:
            assert "are not in one LSA team" in log, _report(logs)
            assert ("SKIP:" in log) == (not require), _report(logs)
        rendezvous = f"127.0.0.1:{_free_port()}"


def _harness(monkeypatch):
    monkeypatch.syspath_prepend(EXAMPLES_DIR)
    import gin_harness
    return gin_harness


def _rank_1_dies(rank, nranks, uid, backend, barrier):
    if rank == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    barrier.wait()


def _rank_1_dies_in_barrier(rank, nranks, uid, backend, barrier):
    if rank == 1:
        threading.Timer(1, os.kill, (os.getpid(), signal.SIGKILL)).start()
    else:
        time.sleep(3)
    barrier.wait()
    return "done"


RUN_RANKS_ENV = ("NCCL_GIN_TYPE", "NCCL_CUMEM_ENABLE")


def _run_ranks_harness(monkeypatch):
    """The harness, with the variables run_ranks sets restored after the test."""
    for var in RUN_RANKS_ENV:
        value = os.environ.get(var)
        # delenv alone records nothing to restore when the variable is unset.
        monkeypatch.setenv(var, value or "")
        if value is None:
            monkeypatch.delenv(var)
    return _harness(monkeypatch)


@pytest.mark.parametrize("value", [None, "0"])
def test_run_ranks_env_is_restored(value):
    """What run_ranks sets does not outlive the test, whether or not it was set before."""
    want = dict.fromkeys(RUN_RANKS_ENV, value)
    with pytest.MonkeyPatch.context() as outer:
        for var in RUN_RANKS_ENV:
            outer.setenv(var, value or "")
            if value is None:
                outer.delenv(var)
        with pytest.MonkeyPatch.context() as inner:
            _run_ranks_harness(inner)
            assert {var: os.environ.get(var) for var in RUN_RANKS_ENV} == want
            os.environ.update(dict.fromkeys(RUN_RANKS_ENV, "1"))
        assert {var: os.environ.get(var) for var in RUN_RANKS_ENV} == want


def test_run_ranks_reports_a_dead_rank(monkeypatch):
    """A rank killed by a signal is reported at once and its barrier is aborted."""
    h = _run_ranks_harness(monkeypatch)
    start = time.monotonic()
    results = h.run_ranks(_rank_1_dies, 2, None, timeout=300)
    assert time.monotonic() - start < 60, results
    assert results[1] == ("error", "rank 1: killed by SIGKILL before reporting a result")
    assert results[0][0] == "error" and "BrokenBarrierError" in results[0][1], results


def test_run_ranks_returns_when_a_rank_dies_in_the_barrier(monkeypatch):
    """Rank 1 is killed asleep in barrier.wait(), so aborting that barrier waits for a wake-up
    that never comes and keeps its lock; rank 0, which reaches the barrier later, is killed
    well before the timeout and run_ranks returns both results."""
    h = _run_ranks_harness(monkeypatch)
    results = {}
    start = time.monotonic()
    t = threading.Thread(target=lambda: results.update(
        h.run_ranks(_rank_1_dies_in_barrier, 2, None, timeout=120)), daemon=True)
    t.start()
    t.join(180)
    assert not t.is_alive(), "run_ranks is stuck aborting the barrier"
    assert time.monotonic() - start < 60, results
    assert results[1] == ("error", "rank 1: killed by SIGKILL before reporting a result")
    assert results[0] == ("error", "rank 0: killed, its barrier is stuck on dead rank 1")


def _parked(server, table, key):
    """Requests ``server`` holds under ``key`` of ``table`` (its uid_waiters or rounds)."""
    with server.lock:
        return len(table.get(key, []))


def _wait_until(cond, what, timeout=30):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def test_rendezvous_unique_ids_and_barrier(monkeypatch):
    """Node 0's rendezvous: a unique id asked for before it is published arrives once it is, each
    run keeps its own id, a barrier round releases only when every node has asked, and a
    malformed request does not stop the service."""
    h = _harness(monkeypatch)
    port = _free_port()
    addr = f"127.0.0.1:{port}"
    server = h._Rendezvous(port, nodes=3)
    server.start()

    early = {}
    t = threading.Thread(target=lambda: early.update(uid=h._request(addr, "UID 1", 30)))
    t.start()
    _wait_until(lambda: _parked(server, server.uid_waiters, 1) == 1, "the early UID request")
    server.publish(0, b"run-0")
    with socket.create_connection(("127.0.0.1", port)) as junk:
        junk.sendall(b"HELLO there\n")
    server.publish(1, b"run-1")
    t.join(30)
    assert early.get("uid") == b"run-1"
    assert h._request(addr, "UID 0", 30) == b"run-0"

    got = []
    waiters = [threading.Thread(target=lambda: got.append(h._request(addr, "BAR 0 0", 30)))
               for _ in range(2)]
    for w in waiters:
        w.start()
    _wait_until(lambda: _parked(server, server.rounds, (0, 0)) == 2, "two parked BAR requests")
    assert got == [], "a barrier round released before every node arrived"
    assert h._request(addr, "BAR 0 0", 30) == b"GO"
    for w in waiters:
        w.join(30)
    assert got == [b"GO", b"GO"]


def test_nodes_barrier(monkeypatch):
    """Two nodes of two ranks through NodesBarrier: only each node's first rank asks the
    rendezvous, once per round, and no rank passes a round before all four have arrived."""
    h = _harness(monkeypatch)
    port = _free_port()
    addr = f"127.0.0.1:{port}"
    server = h._Rendezvous(port, nodes=2)
    server.start()
    sent, request = [], h._request

    def counting_request(a, line, timeout):
        sent.append(line)
        return request(a, line, timeout)

    monkeypatch.setattr(h, "_request", counting_request)
    passed = []

    def rank(barrier, rounds=2):
        for i in range(rounds):
            barrier.wait()
            passed.append(i)

    def node():
        local = threading.Barrier(2)
        return [threading.Thread(target=rank, args=(h.NodesBarrier(local, addr, 5, r == 0, 30),))
                for r in range(2)]

    node0, node1 = node(), node()
    for t in node0:
        t.start()
    _wait_until(lambda: _parked(server, server.rounds, (5, 0)) == 1, "node 0's BAR request")
    assert passed == [], "node 0 passed round 0 before node 1 arrived"
    for t in node1:
        t.start()
    for t in node0 + node1:
        t.join(30)
    assert not any(t.is_alive() for t in node0 + node1), "a rank is stuck in the barrier"
    assert passed == [0] * 4 + [1] * 4
    assert sorted(sent) == ["BAR 5 0"] * 2 + ["BAR 5 1"] * 2


def test_nodes_barrier_abort(monkeypatch):
    """A rank that fails on node 1 releases node 0, whose leader is parked at the rendezvous,
    with BrokenBarrierError rather than leaving it there until --timeout; later rounds of that
    run are refused, and other runs are not affected."""
    h = _harness(monkeypatch)
    port = _free_port()
    addr = f"127.0.0.1:{port}"
    server = h._Rendezvous(port, nodes=2)
    server.start()
    outcome = {}

    def rank(name, barrier):
        try:
            barrier.wait()
            outcome[name] = "passed"
        except threading.BrokenBarrierError:
            outcome[name] = "broken"

    local0, local1 = threading.Barrier(2), threading.Barrier(2)
    node0 = [threading.Thread(target=rank,
                              args=(f"n0r{r}", h.NodesBarrier(local0, addr, 5, r == 0, 60)))
             for r in range(2)]
    for t in node0:
        t.start()
    _wait_until(lambda: _parked(server, server.rounds, (5, 0)) == 1, "node 0's BAR request")
    n1r0 = threading.Thread(target=rank, args=("n1r0", h.NodesBarrier(local1, addr, 5, True, 60)))
    n1r0.start()
    start = time.monotonic()
    h.NodesBarrier(local1, addr, 5, False, 60).abort()   # node 1's second rank fails
    for t in node0 + [n1r0]:
        t.join(30)
    assert not any(t.is_alive() for t in node0 + [n1r0]), "a rank is stuck in the barrier"
    assert outcome == {"n0r0": "broken", "n0r1": "broken", "n1r0": "broken"}
    assert time.monotonic() - start < 20, "node 0 was released only by its own timeout"
    assert h._request(addr, "BAR 5 1", 30) == b"ABORT"
    assert _parked(server, server.rounds, (5, 1)) == 0

    got = []
    other = threading.Thread(target=lambda: got.append(h._request(addr, "BAR 6 0", 30)))
    other.start()
    _wait_until(lambda: _parked(server, server.rounds, (6, 0)) == 1, "the other run's BAR")
    assert h._request(addr, "BAR 6 0", 30) == b"GO"
    other.join(30)
    assert got == [b"GO"]


def test_nodes_barrier_abort_reaches_other_nodes_first(monkeypatch):
    """A node's barrier whose abort blocks (a rank died asleep in it) does not keep the ABORT
    from the other nodes."""
    h = _harness(monkeypatch)
    port = _free_port()
    addr = f"127.0.0.1:{port}"
    server = h._Rendezvous(port, nodes=2)
    server.start()
    stuck = threading.Event()

    class StuckLocal:
        def abort(self):
            stuck.wait()

    threading.Thread(target=h.NodesBarrier(StuckLocal(), addr, 5, False, 60).abort,
                     daemon=True).start()
    try:
        assert h._request(addr, "BAR 5 0", 10) == b"ABORT"
    finally:
        stuck.set()
