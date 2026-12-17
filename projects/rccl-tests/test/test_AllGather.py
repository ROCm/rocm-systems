#################################################################################
# Copyright (C) 2019 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

import os
import re
import shlex
import subprocess
import functools
import itertools
import math

import pytest

from .gin_sdma_harness import (
    GiB,
    MiB,
    detect_ngpus,
    env_int,
    gin_env_xflags,
    gin_hang_msg,
    gin_perf_argv,
    launch_mpi_shell,
    mpi_launch_prefix,
    run_with_conn_gate_retry,
)

try:
    _detected_ngpus = detect_ngpus()
except RuntimeError:
    _detected_ngpus = 0
ngpus = max(1, _detected_ngpus)
log_ngpus = int(math.log2(ngpus))

nthreads = ["1"]
nprocs = ["2"]
ngpus_single = [str(2**x) for x in range(log_ngpus+1)]
ngpus_mpi = ["1","2"]
byte_range = [("4", "128M")]
op = ["sum", "prod", "min", "max"]
step_factor = ["2"]
datatype = ["int8", "uint8", "int32", "uint32", "int64", "uint64", "half", "float", "double"]
memory_type = ["coarse","fine", "host"]

path = os.path.dirname(os.path.abspath(__file__))
executable = path + "/../build/all_gather_perf"

@pytest.mark.parametrize("nthreads, ngpus_single, byte_range, op, step_factor, datatype, memory_type",
    itertools.product(nthreads, ngpus_single, byte_range, op, step_factor, datatype, memory_type))
def test_AllGatherSingleProcess(nthreads, ngpus_single, byte_range, op, step_factor, datatype, memory_type):
    try:
        args = [executable,
                "-t", nthreads,
                "-g", ngpus_single,
                "-b", byte_range[0],
                "-e", byte_range[1],
                "-o", op,
                "-f", step_factor,
                "-d", datatype,
                "-Y", memory_type]
        if memory_type == "fine":
            args.insert(0, "HSA_FORCE_FINE_GRAIN_PCIE=1")
        args_str = " ".join(args)
        rccl_test = subprocess.run(args_str, stdout=subprocess.PIPE, universal_newlines=True, shell=True)  # nosec B602 # args are this test's parameters
    except subprocess.CalledProcessError as err:
        print(rccl_test.stdout)
        pytest.fail("AllGather test error(s) detected.")

    assert rccl_test.returncode == 0


# ---------------------------------------------------------------------------
# GIN-SDMA AllGather multi-segment regression tests (parity with the >1 GiB
# SDMA hang fix validated for AllToAll in test_AllToAll.py / PR #9927).
#
# These drive the real GinHybridAllGatherKernel (deviceImpl 3, NCCL_GIN_TYPE=7)
# at per-rank chunk sizes that cross the two single-descriptor limits the
# 128 MiB SDMA copy clamp guards. That clamp lives in the Anvil-SDMA backend
# Put (ncclGinApi_Put<NCCL_NET_DEVICE_GIN_ANVIL_SDMA>), which segments every
# gin.put() into <=128 MiB SDMA copies with the completion signal carried only
# on the FINAL segment. Correctness of the single-final-signal scheme relies on
# every segment of a message serializing on one in-order SDMA queue; the backend
# forces a single SDMA channel (numChannels==1, NCCL_GIN_ANVIL_SDMA_NUM_CHANNELS
# is ignored), so this holds structurally. The AllGather kernel just calls plain
# gin.put(), so it inherits the segmentation + single-channel guarantee.
#
# For AllGather, -e is the TOTAL gathered size and each rank contributes
# total/NP bytes, so the per-rank gin.put() to every peer is total/NP:
#
#   1. per-rank > 128 MiB -- exercises the multi-segment put loop.
#   2. per-rank >   1 GiB -- more than the 30-bit (1 GiB) single-copy count
#                            bound would allow unsegmented; each 128 MiB segment
#                            stays well under it, so a stale/truncated tail here
#                            would surface as a data-check failure.
#   3. 4 GiB total        -- multi-segment completion guard; a subprocess timeout
#                            turns a reintroduced SDMA hang into a test failure
#                            instead of stalling the runner forever.
#
# Exact-integer datatypes are used so a truncated or stale tail cannot be masked
# by floating-point tolerance; the perf binary's built-in data check (-c 1) sets
# a non-zero exit code on any wrong element. The SDMA (large) tier is forced for
# every size via NCCL_GIN_ANVIL_SDMA_THRESHOLD=0.
#
# These require an 8x MI355X (or similar) node, an MPI launcher, and a
# GIN-SDMA-capable RCCL build, so they are skipped unless RCCL_TESTS_GIN_SDMA_AG
# is set. Configuration mirrors test_AllToAll.py:
#   RCCL_TESTS_AG_NP         MPI ranks (default: detected GPU count)
#   RCCL_TESTS_MPI_LAUNCHER  launcher binary (default: mpirun)
#   RCCL_TESTS_MPI_OPTS      extra launcher opts (e.g. --allow-run-as-root -mca ...)
#   RCCL_TESTS_AG_XENV       extra "-x K=V" env the backend needs on this cluster
#   RCCL_TESTS_AG_EXE        path to all_gather_perf (default: ../build/all_gather_perf)
#   RCCL_TESTS_AG_CTAS       device CTA count (-V) (default: 8)
#   RCCL_TESTS_AG_TIMEOUT_S  per-run hang timeout in seconds (default: 900)
#   RCCL_TESTS_AG_CONN_RETRIES  re-launches on the intermittent gfx950 cuMem-VMM
#                            connectivity-gate abort (default: 5); a genuine data
#                            check mismatch is never retried.
#
# Verified on 8x MI355X (ROCm 7.13, NCCL_GIN_TYPE=7, force-single-channel):
# 256/512 MiB per-rank (2/4 segments) and 2 GiB total all pass with #wrong=0,
# no hang (busbw ~421-427 GB/s).

_ag_enabled = os.environ.get("RCCL_TESTS_GIN_SDMA_AG", "") not in ("", "0", "false", "False")

AG_NP = env_int("RCCL_TESTS_AG_NP", 0) or (
    detect_ngpus() if _ag_enabled else _detected_ngpus
)
AG_LAUNCHER = os.environ.get("RCCL_TESTS_MPI_LAUNCHER", "mpirun")
AG_CTAS = os.environ.get("RCCL_TESTS_AG_CTAS", "8")
AG_TIMEOUT_S = env_int("RCCL_TESTS_AG_TIMEOUT_S", 900)
AG_CONN_RETRIES = env_int("RCCL_TESTS_AG_CONN_RETRIES", 5)
AG_MPI_OPTS = shlex.split(os.environ.get("RCCL_TESTS_MPI_OPTS", ""))
AG_XENV = shlex.split(os.environ.get("RCCL_TESTS_AG_XENV", ""))
AG_EXE = os.environ.get(
    "RCCL_TESTS_AG_EXE", os.path.join(path, "..", "build", "all_gather_perf"))

_ag_skip = pytest.mark.skipif(
    not _ag_enabled,
    reason="GIN-SDMA AllGather tests are opt-in; set RCCL_TESTS_GIN_SDMA_AG=1 on "
           "a GIN-SDMA-capable (e.g. 8x MI355X) node to enable.")


_AG_DEVTIME_TIER_RE = re.compile(r"#\[ag-devtime\].*tier\s+(LL128|LL|LSA|SDMA)\b", re.I)
# The tier and launched grid of each --device_timing=1 line (LL128 lines are host-timed).
_AG_DEVTIME_CTAS_RE = re.compile(r"#\[ag-devtime\].*tier\s+(\S+)\s+ctas\s+(\d+)")


def _launch_ag_gin_sdma(request, total_bytes, dtype, force_sdma_tier=True, device_timing=False,
                        ll_max_bytes=None, ll128_max_bytes=None, max_ctas=None, nthreads=1,
                        min_total_bytes=None):
    """Launch all_gather_perf -D 3 once at a fixed TOTAL gathered size.

    nthreads > 1 runs AG_NP / nthreads processes of nthreads host threads (-t), without
    -p 1, so only host thread 0 of each process creates the devComms. min_total_bytes
    sweeps from that size up to total_bytes, doubling. device_timing is the -B mode
    (True is 1)."""
    size = str(int(total_bytes))
    gin_kv = ["NCCL_GIN_ENABLE=1", "NCCL_GIN_TYPE=7"] + AG_XENV
    if force_sdma_tier:
        gin_kv += [
            "NCCL_GIN_ANVIL_SDMA_THRESHOLD=0",
            "NCCL_GIN_ANVIL_SDMA_THRESHOLD_ALLGATHER=0",
        ]
    if ll_max_bytes is not None:
        gin_kv += ["NCCL_GIN_ANVIL_ALLGATHER_LL_MAX_BYTES={}".format(int(ll_max_bytes))]
    if ll128_max_bytes is not None:
        gin_kv += ["NCCL_GIN_ANVIL_ALLGATHER_LL128_MAX_BYTES={}".format(int(ll128_max_bytes))]
    if max_ctas is not None:
        gin_kv += ["NCCL_GIN_ANVIL_ALLGATHER_MAX_CTAS={}".format(int(max_ctas))]

    extra = ["-A", "1"]
    if nthreads > 1:
        extra += ["-t", str(nthreads)]
    args = (
        mpi_launch_prefix(request, AG_LAUNCHER, AG_NP // nthreads, AG_MPI_OPTS)
        + gin_env_xflags(gin_kv)
        + gin_perf_argv(AG_EXE, size, dtype, AG_CTAS, extra=extra)
    )
    if min_total_bytes is not None:
        args[args.index("-b") + 1] = str(int(min_total_bytes))
    if device_timing:
        args += ["-B", str(int(device_timing))]
    cmd = " ".join(shlex.quote(a) for a in args)
    hang_msg = gin_hang_msg(
        "AllGather",
        AG_TIMEOUT_S,
        size,
        dtype,
        "{} MiB/rank".format(total_bytes // AG_NP // MiB),
    )
    return launch_mpi_shell(cmd, AG_TIMEOUT_S, hang_msg)


def _run_ag_gin_sdma(request, total_bytes, dtype, **launch_kw):
    if AG_NP < 2:
        pytest.skip("need >= 2 ranks/GPUs for GIN-SDMA AllGather")
    return run_with_conn_gate_retry(
        lambda: _launch_ag_gin_sdma(request, total_bytes, dtype, **launch_kw),
        AG_CONN_RETRIES,
    )


# (items 1 + 2) Multi-segment loop and the 1 GiB single-copy boundary. per_rank
# is each rank's contribution (the gin.put() to every peer); total = per_rank*NP.
@_ag_skip
@pytest.mark.parametrize("per_rank_mib", [256, 2048])  # 256 MiB (2 seg), 2 GiB (16 seg)
@pytest.mark.parametrize("dtype", ["int32", "int64", "uint8"])
def test_AllGatherGinSdmaLargeSegmented(request, per_rank_mib, dtype):
    total = per_rank_mib * MiB * AG_NP
    rc, _ = _run_ag_gin_sdma(request, total, dtype)
    assert rc == 0, "AllGather data check failed (nonzero exit) at {} MiB/rank, dtype={}".format(
        per_rank_mib, dtype)


# (item 3) 4 GiB-total completion guard. At 8 ranks this is 512 MiB/rank -- distinct
# from the 256 MiB/rank parametrized case above; a reintroduced hang trips the timeout.
@_ag_skip
def test_AllGatherGinSdma4GiBTotalHangGuard(request):
    rc, _ = _run_ag_gin_sdma(request, 4 * GiB, "int32")
    assert rc == 0, "AllGather 4 GiB-total data check failed (nonzero exit)"


def _check_ag_tiers(request, cases, ll_max_bytes, nthreads=1):
    # The LL128 tier has no device-timing kernel, so these probes keep it off; on gfx1250
    # its default cap would otherwise take the sizes above the LL cap.
    for total, expect_tier in cases:
        rc, out = _run_ag_gin_sdma(
            request, total, "int8", force_sdma_tier=False, device_timing=True,
            ll_max_bytes=ll_max_bytes, ll128_max_bytes=0, nthreads=nthreads)
        assert rc == 0, "AllGather tier crossover failed at total={} bytes".format(total)
        m = _AG_DEVTIME_TIER_RE.search(out or "")
        assert m, "missing #[ag-devtime] tier line at total={} bytes".format(total)
        assert m.group(1).upper() == expect_tier, (
            "expected tier {} at total={} bytes, got {} in:\n{}".format(
                expect_tier, total, m.group(1), (out or "")[-1500:]))


# Default-threshold tier crossover (compiled 32 KiB/rank): 16 KiB/rank -> LSA,
# 64 KiB/rank -> SDMA. Does not force threshold=0 so the compiled default applies.
# LL is off so the probes hit the LSA/SDMA crossover on every arch (gfx1250
# would otherwise take both sizes in LL).
@_ag_skip
def test_AllGatherGinSdmaTierCrossover(request):
    _check_ag_tiers(request, [
        (AG_NP * 16 * 1024, "LSA"),   # 16 KiB/rank <= 32 KiB default
        (AG_NP * 64 * 1024, "SDMA"),  # 64 KiB/rank > 32 KiB default
    ], ll_max_bytes=0)


# LL tier with a 16 KiB/rank cap set through the env (any arch): up to the cap
# -> LL, above it the LSA/SDMA choice is unchanged.
@_ag_skip
def test_AllGatherGinSdmaLLTier(request):
    _check_ag_tiers(request, [
        (AG_NP * 1024, "LL"),         # 1 KiB/rank
        (AG_NP * 16 * 1024, "LL"),    # 16 KiB/rank == cap
        (AG_NP * 32 * 1024, "LSA"),   # above the cap, <= 32 KiB default
        (AG_NP * 64 * 1024, "SDMA"),  # > 32 KiB default
    ], ll_max_bytes=16 * 1024)


# -t 2 without -p 1: the second host thread's ranks must take thread 0's LL buffer and
# cap. Without the buffer they pick the LSA tier while thread 0's ranks wait in LL and
# the ranks hang; with the cap still agreed by MIN, every rank silently drops to LSA,
# which the tier line catches. 1 and 16 KiB/rank take LL under the 16 KiB cap.
@_ag_skip
def test_AllGatherGinSdmaLLThreads(request):
    if AG_NP % 2:
        pytest.skip("-t 2 needs an even rank count")
    _check_ag_tiers(request, [
        (AG_NP * 1024, "LL"),         # 1 KiB/rank
        (AG_NP * 16 * 1024, "LL"),    # 16 KiB/rank == cap
        (AG_NP * 32 * 1024, "LSA"),   # above the cap, <= 32 KiB default
    ], ll_max_bytes=16 * 1024, nthreads=2)


# -A 1 row: size count type redop root <out-of-place and in-place timings> algo proto channels
_AG_PROTO_ROW_RE = re.compile(r"^\s*(\d+)\s+\d+\s+\S+\s+\S+\s+-?\d+\s[^\n]*?\sT-\S+\s+(\S+)\s+N/A", re.M)


@functools.lru_cache(maxsize=None)
def _on_gfx1250():
    try:
        out = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return re.search(r"\bgfx1250\b", out) is not None


# The LL128 tier stores its lines with the gfx1250 cooperative atomic access.
_ll128_skip = pytest.mark.skipif(not (_ag_enabled and _on_gfx1250()),
                                 reason="AllGather LL128 tier runs only on gfx1250, with the GIN AG tests on")

# Epoch cells of the LL128 staging buffer at the end of a run. Only the LL128 kernel
# writes them, every cell each launch, so both equal the run's LL128 launches.
_AG_LL128_EPOCHS_RE = re.compile(r"#\[ag-ll128\] epoch cells min (\d+) max (\d+)")


def _check_ll128_epochs(out, launched, what):
    m = _AG_LL128_EPOCHS_RE.search(out or "")
    assert m, "missing #[ag-ll128] epoch line {}".format(what)
    lo, hi = int(m.group(1)), int(m.group(2))
    if launched:
        assert 0 < lo == hi, "LL128 epoch cells min {} max {} {}: expected equal and above 0".format(lo, hi, what)
    else:
        assert hi == 0, "LL128 epoch cells reached {} {}: expected no LL128 launch".format(hi, what)


# LL128 tier with a 1 MiB/rank cap set through the env, read from the -A 1 proto
# column: up to the LL cap -> LL, then LL128 up to its cap (ahead of the LSA tier),
# then GIN puts. The epoch cells show whether the LL128 kernel itself ran. With -t 2 (no -p 1) the other host threads must take thread 0's LL128
# staging buffer and cap, or every rank drops out of LL128. That case stops below the
# GIN-put tier, which -D 3 -t 2 breaks independently of LL128.
@_ag_skip
@_ll128_skip
@pytest.mark.parametrize("nthreads", [1, 2])
def test_AllGatherGinSdmaLL128Tier(request, nthreads):
    cases = [
        (AG_NP * 16 * 1024, "LL"),      # 16 KiB/rank == LL cap
        (AG_NP * 32 * 1024, "LL128"),
        (AG_NP * MiB, "LL128"),         # 1 MiB/rank == LL128 cap
        (AG_NP * 2 * MiB, "GIN"),
    ]
    if nthreads > 1:
        if AG_NP % nthreads:
            pytest.skip("-t {} needs a rank count divisible by {}".format(nthreads, nthreads))
        cases = cases[:-1]
    for total, expect in cases:
        rc, out = _run_ag_gin_sdma(request, total, "int8", force_sdma_tier=False, ll_max_bytes=16 * 1024,
                                   ll128_max_bytes=MiB, nthreads=nthreads)
        assert rc == 0, "AllGather LL128 tier probe failed at total={} bytes".format(total)
        protos = {int(s): p for s, p in _AG_PROTO_ROW_RE.findall(out or "")}
        assert protos.get(total) == expect, (
            "expected proto {} at total={} bytes, got {} in:\n{}".format(
                expect, total, protos.get(total), (out or "")[-1500:]))
        _check_ll128_epochs(out, expect == "LL128", "at total={} bytes".format(total))


# An LL128 cap below the LL cap without LL128 (64 KiB per rank on gfx1250) leaves the LL
# cap whole, so no size LL would give up falls through to the GIN-put tier; with -t 2 the
# other host threads must take thread 0's two LL caps.
@_ag_skip
@_ll128_skip
@pytest.mark.parametrize("nthreads", [1, 2])
def test_AllGatherGinSdmaLL128LowCapKeepsLL(request, nthreads):
    cases = [
        (AG_NP * 48 * 1024, "LL"),
        (AG_NP * 64 * 1024, "LL"),
        (AG_NP * 128 * 1024, "GIN"),
    ]
    if nthreads > 1:
        if AG_NP % nthreads:
            pytest.skip("-t {} needs a rank count divisible by {}".format(nthreads, nthreads))
        cases = cases[:-1]
    for total, expect in cases:
        rc, out = _run_ag_gin_sdma(request, total, "int8", force_sdma_tier=False, ll128_max_bytes=16 * 1024,
                                   nthreads=nthreads)
        assert rc == 0, "AllGather low LL128 cap probe failed at total={} bytes".format(total)
        protos = {int(s): p for s, p in _AG_PROTO_ROW_RE.findall(out or "")}
        assert protos.get(total) == expect, (
            "expected proto {} at total={} bytes, got {} in:\n{}".format(
                expect, total, protos.get(total), (out or "")[-1500:]))
        _check_ll128_epochs(out, False, "at total={} bytes".format(total))


# LL128 data check with LL off: a chunk below one 1920-byte slice, a partial last
# slice, and the 8 MiB default cap, exact-integer types.
@_ag_skip
@_ll128_skip
@pytest.mark.parametrize("per_rank_bytes", [16, 1936, 81936, 8 * MiB])
@pytest.mark.parametrize("dtype", ["int32", "uint8"])
def test_AllGatherGinSdmaLL128DataCheck(request, per_rank_bytes, dtype):
    rc, _ = _run_ag_gin_sdma(request, per_rank_bytes * AG_NP, dtype, force_sdma_tier=False,
                             ll_max_bytes=0, ll128_max_bytes=8 * MiB)
    assert rc == 0, "AllGather LL128 data check failed at {} B/rank, dtype={}".format(per_rank_bytes, dtype)


# LL128 data check over a 16 B to 8 MiB/rank sweep with LL off, so the grid shrinks
# after the warmup at the largest size and then grows with every size: every epoch cell
# must carry the last launch's epoch whatever the next grid.
@_ag_skip
@_ll128_skip
@pytest.mark.parametrize("dtype", ["int32", "uint8"])
def test_AllGatherGinSdmaLL128SweepDataCheck(request, dtype):
    rc, out = _run_ag_gin_sdma(request, 8 * MiB * AG_NP, dtype, force_sdma_tier=False, ll_max_bytes=0,
                               ll128_max_bytes=8 * MiB, min_total_bytes=16 * AG_NP)
    assert rc == 0, "AllGather LL128 sweep data check failed, dtype={}".format(dtype)
    _check_ll128_epochs(out, True, "after the sweep")


# CTA budget data check: every tier the defaults pick (LL, LL128 on gfx1250, then the
# LSA or GIN-put tier) on 1 CTA and on fewer CTAs than ranks. The --device_timing=1 line
# reports the grid each tier launched.
@_ag_skip
@pytest.mark.parametrize("per_rank_bytes", [4096, MiB + 16, 32 * MiB])
@pytest.mark.parametrize("max_ctas", [1, 3])
def test_AllGatherGinSdmaMaxCtasDataCheck(request, per_rank_bytes, max_ctas):
    rc, out = _run_ag_gin_sdma(request, per_rank_bytes * AG_NP, "int32", force_sdma_tier=False,
                               device_timing=True, max_ctas=max_ctas)
    assert rc == 0, "AllGather data check failed at {} B/rank with at most {} CTAs".format(per_rank_bytes, max_ctas)
    m = _AG_DEVTIME_CTAS_RE.search(out or "")
    assert m, "missing #[ag-devtime] line at {} B/rank".format(per_rank_bytes)
    assert int(m.group(2)) <= max_ctas, "tier {} launched {} CTAs at {} B/rank with at most {}".format(
        m.group(1), m.group(2), per_rank_bytes, max_ctas)
    if per_rank_bytes == MiB + 16 and _on_gfx1250():
        assert m.group(1) == "LL128", "expected the LL128 tier at {} B/rank, got {}".format(
            per_rank_bytes, m.group(1))


# -A 1 row: size, the out-of-place time, and the proto column.
_AG_OOP_TIME_ROW_RE = re.compile(r"^\s*(\d+)\s+\d+\s+\S+\s+\S+\s+-?\d+\s+(\S+)\s[^\n]*?\sT-\S+\s+(\S+)\s+N/A", re.M)
_AG_LL128_HOSTTIME_RE = re.compile(r"#\[ag-devtime\] size\s+(\d+) B\s+tier LL128\s.*\shosttime\s")


# --device_timing=2 has no device-time kernel for LL128, so its sizes report the
# production launches on the host clock: every LL128 row carries an out-of-place time,
# and a hosttime line marks it.
@_ag_skip
@_ll128_skip
def test_AllGatherGinSdmaLL128DeviceTimingHostTime(request):
    rc, out = _run_ag_gin_sdma(request, MiB * AG_NP, "int32", force_sdma_tier=False, ll_max_bytes=0,
                               ll128_max_bytes=MiB, min_total_bytes=4096 * AG_NP, device_timing=2)
    assert rc == 0, "AllGather LL128 run under --device_timing=2 failed"
    text = out or ""
    assert "no in-kernel device-time" not in text, "an LL128 size had no time:\n{}".format(text[-2000:])
    rows = {int(s): (t, p) for s, t, p in _AG_OOP_TIME_ROW_RE.findall(text)}
    marked = {int(s) for s in _AG_LL128_HOSTTIME_RE.findall(text)}
    total = 4096 * AG_NP
    while total <= MiB * AG_NP:
        assert total in rows, "missing the row at total={} bytes in:\n{}".format(total, text[-2000:])
        t, proto = rows[total]
        assert proto == "LL128", "expected proto LL128 at total={} bytes, got {}".format(total, proto)
        try:
            us = float(t)
        except ValueError:
            us = 0.0
        assert us > 0.0, "out-of-place time {} at total={} bytes".format(t, total)
        assert total in marked, "missing the LL128 hosttime line at total={} bytes".format(total)
        total *= 2


@pytest.mark.parametrize("nthreads, nprocs, ngpus_mpi, byte_range, op, step_factor, datatype",
    itertools.product(nthreads, nprocs, ngpus_mpi, byte_range, op, step_factor, datatype))
def test_AllGatherMPI(request, nthreads, nprocs, ngpus_mpi, byte_range, op, step_factor, datatype):
    try:
        mpi_hostfile = request.config.getoption('--hostfile')
        if not mpi_hostfile:
            args = ["mpirun -np", nprocs,
                    executable,
                    "-p 1",
                    "-t", nthreads,
                    "-g", ngpus_mpi,
                    "-b", byte_range[0],
                    "-e", byte_range[1],
                    "-o", op,
                    "-f", step_factor,
                    "-d", datatype]
        else:
            args = ["mpirun -np", nprocs,
                    "-host", mpi_hostfile,
                    executable,
                    "-p 1",
                    "-t", nthreads,
                    "-g", ngpus_mpi,
                    "-b", byte_range[0],
                    "-e", byte_range[1],
                    "-o", op,
                    "-f", step_factor,
                    "-d", datatype]
        args_str = " ".join(args)
        print(args_str)
        rccl_test = subprocess.run(args_str, universal_newlines=True, shell=True)  # nosec B602 # args are this test's parameters and --hostfile
    except subprocess.CalledProcessError as err:
        print(rccl_test.stdout)
        pytest.fail("AllGather test error(s) detected.")

    assert rccl_test.returncode == 0
