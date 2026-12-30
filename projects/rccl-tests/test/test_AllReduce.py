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

import csv
import os
import subprocess
import itertools
import math

import pytest

ngpus = 0
if os.environ.get('ROCR_VISIBLE_DEVICES') is not None:
    ngpus = len(os.environ['ROCR_VISIBLE_DEVICES'].split(","))
elif os.environ.get('HIP_VISIBLE_DEVICES') is not None:
    ngpus = len(os.environ['HIP_VISIBLE_DEVICES'].split(","))
else:
    ngpus = int(subprocess.check_output("rocminfo | grep \"Device Type:.\s*.GPU\" | wc -l",shell=True))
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
executable = path + "/../build/all_reduce_perf"

@pytest.mark.parametrize("nthreads, ngpus_single, byte_range, op, step_factor, datatype, memory_type",
    itertools.product(nthreads, ngpus_single, byte_range, op, step_factor, datatype, memory_type))
def test_AllReduceSingleProcess(nthreads, ngpus_single, byte_range, op, step_factor, datatype, memory_type):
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
        rccl_test = subprocess.run(args_str, stdout=subprocess.PIPE, universal_newlines=True, shell=True)
    except subprocess.CalledProcessError as err:
        print(rccl_test.stdout)
        pytest.fail("AllReduce test error(s) detected.")

    assert rccl_test.returncode == 0

# With cuMem enabled, freeing a buffer with a call other than the one that allocated it
# crashes at teardown. Not parametrized over memory types: precheckin runs
# pytest -k "not host and not fine", which would deselect those parameter ids.
def test_AllReduceMemoryTypeTeardown():
    failures = []
    for memory_type in ["coarse", "fine", "host", "managed"]:
        env = dict(os.environ, NCCL_CUMEM_ENABLE="1")
        if memory_type == "fine":
            env["HSA_FORCE_FINE_GRAIN_PCIE"] = "1"
        args = [executable, "-g", "1", "-b", "8", "-e", "64K", "-f", "8", "-Y", memory_type]
        rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True, env=env)
        if rccl_test.returncode != 0:
            print(rccl_test.stdout)
            failures.append("-Y %s: exit code %d" % (memory_type, rccl_test.returncode))

    assert not failures, "; ".join(failures)

@pytest.mark.parametrize("nthreads, nprocs, ngpus_mpi, byte_range, op, step_factor, datatype",
    itertools.product(nthreads, nprocs, ngpus_mpi, byte_range, op, step_factor, datatype))
def test_AllReduceMPI(request, nthreads, nprocs, ngpus_mpi, byte_range, op, step_factor, datatype):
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
        rccl_test = subprocess.run(args_str, universal_newlines=True, shell=True)
    except subprocess.CalledProcessError as err:
        print(rccl_test.stdout)
        pytest.fail("AllReduce test error(s) detected.")

    assert rccl_test.returncode == 0

# --timer 0/1/2; the exit status covers datacheck errors.
@pytest.mark.parametrize("timer, blocking", itertools.product(["0", "1", "2"], ["0", "1"]))
def test_AllReduceTimer(timer, blocking):
    args = [executable, "-g", ngpus_single[-1], "-b", "4K", "-e", "1M", "-f", "16", "-n", "5",
            "-z", blocking, "-c", "1", "--timer", timer]
    rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert rccl_test.returncode == 0, rccl_test.stdout

@pytest.mark.parametrize("timer", ["3", "-1", "abc", "1x", "4294967297"])
def test_AllReduceTimerRejectsInvalidMode(timer):
    rccl_test = subprocess.run([executable, "-g", "1", "--timer", timer], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True)
    assert rccl_test.returncode != 0

# Diagnostics end to end: every thread's BenchTime calls land in the per-rank CSV with the timer mode used.
@pytest.mark.skipif(ngpus < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("timer", ["0", "1", "2"])
def test_AllReduceTimingDiag(tmp_path, timer):
    env = dict(os.environ, RCCL_TESTS_TIMING_DIAG=str(tmp_path))
    args = [executable, "-t", "2", "-g", "1", "-b", "4K", "-e", "1M", "-f", "16", "-n", "5", "--timer", timer]
    rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                               env=env)
    assert rccl_test.returncode == 0, rccl_test.stdout
    lines = (tmp_path / "rank0000.csv").read_text().splitlines()
    rows = list(csv.DictReader(lines[1:]))
    # 3 sizes x (out-of-place + in-place) per thread
    assert sorted(r["thread"] for r in rows) == ["0"] * 6 + ["1"] * 6
    assert all(r["timer"] == timer for r in rows)
    # Lead-in modes (1, 2) record a lead-in duration; GPU-event mode 1 records an event time; else -1.
    lead_in, gpu_events = timer in ("1", "2"), timer == "1"
    assert all((float(r["leadinUs"]) >= 0) == lead_in for r in rows)
    assert all((float(r["gpuPerOpUs"]) > 0) == gpu_events for r in rows)

# Graph mode replays after its own barrier, so diagnostics stay off and write nothing.
def test_AllReduceTimingDiagOffWithGraph(tmp_path):
    env = dict(os.environ, RCCL_TESTS_TIMING_DIAG=str(tmp_path))
    args = [executable, "-g", "1", "-b", "4K", "-e", "4K", "-n", "5", "-G", "1"]
    rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                               env=env)
    assert rccl_test.returncode == 0, rccl_test.stdout
    assert not list(tmp_path.iterdir())

# Without --timer the default is mode 2, and it falls back to the host timer under -z 3.
@pytest.mark.parametrize("extra, expected", [([], "2"), (["-z", "3"], "0")])
def test_AllReduceTimerDefault(tmp_path, extra, expected):
    env = dict(os.environ, RCCL_TESTS_TIMING_DIAG=str(tmp_path))
    args = [executable, "-g", "1", "-b", "4K", "-e", "4K", "-n", "5"] + extra
    rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                               env=env)
    assert rccl_test.returncode == 0, rccl_test.stdout
    rows = list(csv.DictReader((tmp_path / "rank0000.csv").read_text().splitlines()[1:]))
    assert rows and all(r["timer"] == expected for r in rows)

# Incompatible flags (-z 3 here) fall back to the host timer, and the CSV records the mode actually used.
def test_AllReduceTimerFallback(tmp_path):
    env = dict(os.environ, RCCL_TESTS_TIMING_DIAG=str(tmp_path))
    args = [executable, "-g", "1", "-b", "4K", "-e", "4K", "-n", "5", "-z", "3", "--timer", "2"]
    rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                               env=env)
    assert rccl_test.returncode == 0, rccl_test.stdout
    rows = list(csv.DictReader((tmp_path / "rank0000.csv").read_text().splitlines()[1:]))
    assert rows and all(r["timer"] == "0" for r in rows)

# -C 1 prints host CPU time, so GPU-event modes fall back to the host timer; mode 2 is kept.
@pytest.mark.parametrize("timer, expected", [("1", "0"), ("2", "2")])
def test_AllReduceTimerWithCputime(tmp_path, timer, expected):
    env = dict(os.environ, RCCL_TESTS_TIMING_DIAG=str(tmp_path))
    args = [executable, "-g", "1", "-b", "4K", "-e", "4K", "-n", "5", "-C", "1", "--timer", timer]
    rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                               env=env)
    assert rccl_test.returncode == 0, rccl_test.stdout
    rows = list(csv.DictReader((tmp_path / "rank0000.csv").read_text().splitlines()[1:]))
    assert rows and all(r["timer"] == expected for r in rows)

# --timer 1/2: a rank delayed after the barrier is waited for inside the lead-in, not the measured interval.
# Two threads in one process (no mpirun), so CI runs it; thread 0 is comm rank 0 and is delayed.
@pytest.mark.skipif(ngpus < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("timer", ["1", "2"])
def test_AllReduceLeadInAbsorbsLateRank(tmp_path, timer):
    delay_us = 20000
    env = dict(os.environ, RCCL_TESTS_TIMING_DIAG=str(tmp_path), RCCL_TESTS_INJECT_RANK="0",
               RCCL_TESTS_INJECT_DELAY_US=str(delay_us))
    args = [executable, "-t", "2", "-g", "1", "-b", "4K", "-e", "4K", "-n", "1", "--timer", timer]
    rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                               env=env)
    assert rccl_test.returncode == 0, rccl_test.stdout
    rows = list(csv.DictReader((tmp_path / "rank0000.csv").read_text().splitlines()[1:]))
    late = [r for r in rows if r["thread"] == "0"]
    peer = [r for r in rows if r["thread"] == "1"]
    assert late and peer
    assert all(float(r["injectNs"]) >= delay_us * 1000 for r in late)
    for r in peer:
        assert float(r["injectNs"]) == 0
        assert float(r["leadinUs"]) >= 0.8 * delay_us  # thread 1 waited for thread 0 in the lead-in
        assert float(r["reportedUs"]) < 0.1 * delay_us  # and the delay is not in the reported latency

# Same check across processes.
@pytest.mark.skipif(ngpus < 2, reason="needs 2 GPUs")
def test_AllReduceMPITimer2AbsorbsLateRank(tmp_path):
    delay_us = 20000
    # Env via the launcher's own environment (local ranks inherit it): MPICH's mpiexec has no -x.
    env = dict(os.environ, RCCL_TESTS_TIMING_DIAG=str(tmp_path), RCCL_TESTS_INJECT_RANK="0",
               RCCL_TESTS_INJECT_DELAY_US=str(delay_us))
    args = ["mpirun", "-np", "2", executable, "-g", "1", "-b", "4K", "-e", "4K", "-n", "1", "--timer", "2"]
    rccl_test = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                               env=env)
    assert rccl_test.returncode == 0, rccl_test.stdout
    rows = list(csv.DictReader((tmp_path / "rank0001.csv").read_text().splitlines()[1:]))
    assert rows
    for r in rows:
        assert float(r["leadinUs"]) >= 0.8 * delay_us  # rank 1 waited for rank 0 in the lead-in
        assert float(r["reportedUs"]) < 0.1 * delay_us  # and the delay is not in the reported latency
