# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""GIN examples 01 and 03 per backend and with GIN_HOST_OPS=1, 04 across both, 02 over two
launchers, the armed puts in 02 and 06 (and their refusals), and 05's pair checks, each in a
subprocess since the GIN backend environment is read at init; and the harness's GIN_HOST_OPS
switch and the launchers' rendezvous."""

from __future__ import annotations

import importlib.util
import json
import os
import re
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
EXAMPLES = {"01_gin_put_signal.py": [], "03_gin_barrier_ops.py": ["--soak-rounds", "50"]}
GIN_TYPES = {"proxy": NcclGinType.PROXY, "sdma": NcclGinType.ANVIL_SDMA}
# Below the subprocess timeout, so the example's own launcher kills its ranks on a hang.
EXAMPLE_TIMEOUT_S = 1500

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs"),
    pytest.mark.skipif(not os.path.isdir(EXAMPLES_DIR), reason="examples/flydsl not present"),
]


def _run_example(backend, example, args=None, env=None):
    _require_gin_backends(backend)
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


@pytest.mark.parametrize("example", sorted(EXAMPLES))
def test_gin_example_host_ops(example):
    """01 and 03 over proxy with GIN_HOST_OPS=1: GinRank builds its buffers and patterns on the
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


PINGPONG = os.path.join(EXAMPLES_DIR, "02_gin_pingpong.py")


def test_pingpong_two_launchers(tmp_path):
    """02 over two launchers that NCCL_HOSTID makes two hosts, one rank each: proxy runs and only
    node 0 prints the table; lsa, whose peer is outside the LSA team, reports itself unavailable
    instead of storing through a peer pointer it does not have."""
    _require_gin_backends("proxy")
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


def _gfx1250():
    """Armed puts run here (gfx1250 or gfx1250-strict); elsewhere RCCL refuses them."""
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0].startswith("gfx1250")


def _section(stdout, name):
    """The lines one ``== name`` block of 02 or 06 printed, up to the next block."""
    return stdout.split(f"== {name}", 1)[-1].split("\n== ", 1)[0]


def _assert_refused(stdout, name, nranks, refusal, log):
    part = _section(stdout, name)   # RCCL's banner may come first
    for rank in range(nranks):
        assert f"[rank {rank}] UNAVAILABLE" in part, log
    # RCCL's arch refusal; a bad argument from the ctypes helpers would be InvalidArgument.
    assert refusal in part and "InvalidUsage" in part, log


def test_pingpong_armed(tmp_path):
    """02's armed column next to sdma: on gfx1250 both run, with their data and signal checks
    passing; elsewhere RCCL refuses the armed channel and 02 reports armed unavailable."""
    _require_gin_backends("sdma")
    out = tmp_path / "armed.json"
    cmd = [sys.executable, PINGPONG, "--backends", "sdma,armed", "--sizes", "8,4096,1048576",
           "--lat-budget", "1048576", "--bw-budget", "16777216",
           "--timeout", str(EXAMPLE_TIMEOUT_S), "--out", str(out)]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300)
    log = f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
    assert r.returncode == 0, log
    results = json.loads(out.read_text())["results"]
    if _gfx1250():
        assert "armed lat (us)" in r.stdout and "UNAVAILABLE" not in r.stdout, log
        assert [row["bytes"] for row in results["armed"]["rows"]] == [8, 4096, 1048576], log
    else:
        _assert_refused(r.stdout, "armed", 2, "no armed channel", log)
        assert "sdma lat (us)" in r.stdout and "armed lat (us)" not in r.stdout, log
    # The exit code also covers these; check that they ran.
    for backend, res in results.items():
        assert res["signals_ok"] is True and res["bad_sizes"] == [], (backend, log)


ARMED_EXCHANGE = os.path.join(EXAMPLES_DIR, "06_gin_armed_exchange.py")


def test_armed_exchange(tmp_path):
    """06 on up to 4 GPUs: gin.put, armed send per channel, SendMany and a group, each with its
    per-destination data check, signal check and armed return-value check. On gfx1250 it needs
    3 GPUs, so that SendMany and the group have more than one channel. Off gfx1250 put runs and
    the three armed methods report themselves unavailable on every rank, with RCCL's refusal."""
    _require_gin_backends("sdma")
    nranks = min(4, torch.cuda.device_count())
    if _gfx1250() and nranks < 3:
        pytest.skip("on gfx1250 needs 3 GPUs: with one peer SendMany and a group have one channel")
    out = tmp_path / "exchange.json"
    cmd = [sys.executable, ARMED_EXCHANGE, "--nranks", str(nranks), "--sizes", "8,4096,1048576",
           "--warmup", "10", "--iters", "200", "--timeout", str(EXAMPLE_TIMEOUT_S),
           "--out", str(out)]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True,
                       timeout=EXAMPLE_TIMEOUT_S + 300)
    log = f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
    assert r.returncode == 0, log
    results = json.loads(out.read_text())["results"]
    if _gfx1250():
        assert "UNAVAILABLE" not in r.stdout, log
        assert sorted(results) == ["group", "many", "put", "send"], log
        for rows in (res["rows"] for res in results.values()):
            assert [row["bytes"] for row in rows] == [8, 4096, 1048576], log
    else:
        assert list(results) == ["put"], log
        for method in ("send", "many", "group"):
            refusal = "no armed group" if method == "group" else "no armed channel"
            _assert_refused(r.stdout, method, nranks, refusal, log)
    # The exit code also covers these; check that they ran (rank 0's results).
    for method, res in results.items():
        assert res["signals_ok"] is True and res["bad"] == [] and res["misses"] == 0, \
            (method, log)


def test_armed_exchange_refuses_large_puts():
    """An armed put is at most 128 MiB, and RCCL refuses a larger post, which would leave every
    rank waiting for it: 06 reports the armed method unavailable on every rank instead, before it
    creates a communicator."""
    cmd = [sys.executable, ARMED_EXCHANGE, "--methods", "send", "--nranks", "2",
           "--sizes", str((128 << 20) + 8), "--timeout", "300"]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600)
    log = f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
    assert r.returncode == 0, log
    for rank in (0, 1):
        assert f"[rank {rank}] UNAVAILABLE" in r.stdout, log
    assert "armed puts are at most 128 MiB" in r.stdout, log


@pytest.mark.skipif(torch.cuda.device_count() < 3, reason="requires 3 GPUs")
def test_armed_exchange_partial_refusal():
    """06 when RCCL refuses a rank's second armed channel after its first opened: every rank
    reports itself unavailable, closes the channel it holds, and the run ends cleanly. The queue
    cap counts the backend's own SDMA queues too, so raise it from 1 until a rank gets its first
    channel and not its second; 06 reports how many were open at the refusal."""
    _require_gin_backends("sdma")
    if not _gfx1250():
        pytest.skip("RCCL refuses armed channels off gfx1250 before it checks the queue cap")

    for cap in range(1, 33):
        cmd = [sys.executable, ARMED_EXCHANGE, "--methods", "send", "--nranks", "3",
               "--sizes", "8", "--warmup", "1", "--iters", "10", "--timeout", "300"]
        r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, RCCL_GIN_ARMED_MAX_QUEUES=str(cap)))
        log = f"cap {cap}\n{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
        assert r.returncode == 0, log
        opened = set(re.findall(r"(\d+) of 2 armed channels were open", r.stdout))
        assert opened, f"no channel refused, so the cap never fell between the two: {log}"
        if opened != {"0"}:
            break
    else:
        pytest.fail(f"every cap up to 32 refused the first armed channel: {log}")
    assert "1" in opened, log   # a channel was open when the next was refused
    for rank in range(3):
        assert f"[rank {rank}] UNAVAILABLE" in r.stdout, log


# argv: example module, ranks, the rank to refuse, rank_main's own arguments as JSON.
_REFUSE_ONE_RANK = """
import importlib, json, sys
import gin_harness as h
example, nranks, refused, kwargs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
res = h.run_ranks(importlib.import_module(example).rank_main, nranks, "armed", timeout=120,
                  rank_env=lambda r: {"RCCL_GIN_ARMED_MAX_QUEUES": "1"} if r == refused else {},
                  **json.loads(kwargs))
print("RESULT " + json.dumps({r: [s, str(v)] for r, (s, v) in res.items()}))
"""

_ONE_REFUSED_ARGS = {
    "02_gin_pingpong": dict(sizes=[8], lat_budget=8192, bw_budget=8192),
    "06_gin_armed_exchange": dict(method="send", sizes=[8], warmup=1, iters=10),
}


@pytest.mark.parametrize("refused", [0, 1])
@pytest.mark.parametrize("example", sorted(_ONE_REFUSED_ARGS))
def test_armed_one_rank_refused(example, refused):
    """RCCL refuses one rank its armed channel and gives the other rank one: the refused rank
    reports itself unavailable and the other stops at the barrier, both well before the timeout."""
    _require_gin_backends("sdma")
    if not _gfx1250():
        pytest.skip("RCCL refuses armed channels on every rank off gfx1250")
    cmd = [sys.executable, "-c", _REFUSE_ONE_RANK, example, "2", str(refused),
           json.dumps(_ONE_REFUSED_ARGS[example])]
    r = subprocess.run(cmd, cwd=EXAMPLES_DIR, capture_output=True, text=True, timeout=300)
    log = f"{r.stdout[-6000:]}\n{r.stderr[-6000:]}"
    line = re.search(r"^RESULT (.*)$", r.stdout, re.M)
    assert r.returncode == 0 and line, log
    res = json.loads(line[1])
    status, msg = res[str(refused)]
    assert status == "unavailable" and "no armed channel" in msg, log
    status, msg = res[str(1 - refused)]
    assert status == "error" and "BrokenBarrierError" in msg, log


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


def test_worker_unavailable_releases_the_barrier(monkeypatch):
    """A rank whose backend RCCL refuses alone (e.g. no free SDMA queue) reports itself
    unavailable and breaks the barrier, so the other ranks stop waiting at it instead of
    sitting there until --timeout."""
    h = _harness(monkeypatch)
    barrier = threading.Barrier(2)
    results = []

    class Queue:
        def put(self, item):
            results.append(item)

    def refused(rank, nranks, uid, backend, barrier):
        raise h.GinUnavailable(f"rank {rank}: no armed channel")

    waiter = threading.Thread(target=lambda: results.append(_wait_broken(barrier)))
    waiter.start()
    h._worker(refused, 1, 2, None, "armed", barrier, Queue(), {}, {})
    waiter.join(30)
    assert not waiter.is_alive(), "the other rank is still waiting at the barrier"
    assert (1, "unavailable", "rank 1: no armed channel") in results
    assert "broken" in results


@pytest.mark.parametrize("example", sorted(_ONE_REFUSED_ARGS))
def test_refused_rank_does_not_wait_for_the_others(example, monkeypatch):
    """A rank refused its armed channel gives back what it holds and leaves. It must not call
    GinRank.close(): comm.destroy() there waits for ranks that RCCL may not have refused, and
    they are waiting at the barrier for this one."""
    h = _harness(monkeypatch)
    calls = []

    class RefusedRank:
        gin = True

        def __init__(self, *args):
            pass

        def exchange_peers(self):
            return [1]

        def open_armed(self, peer):
            raise h.GinUnavailable("no armed channel")

        def close_armed(self):
            calls.append("close_armed")

        def close(self):
            calls.append("close")

    module = importlib.import_module(example)
    monkeypatch.setattr(module, "GinRank", RefusedRank)
    with pytest.raises(h.GinUnavailable):
        module.rank_main(0, 2, None, "armed", threading.Barrier(2), **_ONE_REFUSED_ARGS[example])
    assert calls == ["close_armed"]


def _wait_broken(barrier):
    try:
        barrier.wait(timeout=60)
        return "passed"
    except threading.BrokenBarrierError:
        return "broken"
