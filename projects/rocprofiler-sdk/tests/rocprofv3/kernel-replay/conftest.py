# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import json
import os
import sqlite3

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--json-input",
        action="store",
        required=True,
        help="rocprofv3 results JSON produced by a --replay-mode kernel --kernel-replay-beta-enabled run",
    )
    parser.addoption(
        "--rocpd-input",
        action="store",
        default=None,
        help="rocpd database written by the same run as --json-input",
    )
    parser.addoption(
        "--passes",
        action="store",
        type=int,
        required=True,
        help="expected number of replay passes per dispatch (number of --pmc groups)",
    )
    parser.addoption(
        "--common-counters",
        action="store",
        nargs="+",
        default=["SQ_WAVES", "SQ_INSTS_VALU"],
        help="counters shared by every --pmc group; each one the agent implements must be "
        "constant across a kernel's passes. A counter that is zero for every dispatch is "
        "skipped only when every replayed agent is gfx1200 or gfx1201, or gfx1250 for "
        "SQ_INSTS_VALU",
    )
    parser.addoption(
        "--expected-dispatch-count",
        action="store",
        type=int,
        default=None,
        help="optional exact number of logical dispatches expected in the counter records",
    )
    parser.addoption(
        "--selected-kernel",
        action="store",
        default=None,
        help="part of the kernel name whose launches --selected-launches counts",
    )
    parser.addoption(
        "--selected-launches",
        action="store",
        nargs="+",
        type=int,
        default=None,
        help="1-based launches of --selected-kernel, among those in the kernel trace, that the kernel filters must select",
    )
    parser.addoption(
        "--thread-trace",
        action="store_true",
        default=False,
        help="the run used --att, so each profiled dispatch runs one extra pass that "
        "collects exactly one thread trace and no counter row",
    )
    parser.addoption(
        "--expected-counters",
        action="store",
        nargs="+",
        default=None,
        help="union of the counters across the run's groups (defaults to the five-group set)",
    )
    parser.addoption(
        "--expected-pass-counts",
        action="store",
        default=None,
        help="comma-separated number of passes per dispatch, in dispatch_id order, for runs "
        "where some dispatches are not replayed and so carry fewer passes",
    )
    parser.addoption(
        "--expected-pass-counts-file",
        action="store",
        default=None,
        help="file containing comma-separated per-dispatch pass counts for capability-dependent launches",
    )
    parser.addoption("--n-elems", type=int, default=1048576)
    parser.addoption("--baseline-json", help="optional 1-pass baseline JSON for scaling")
    parser.addoption("--max-scaling-ratio", type=float, default=10.0)


def pytest_generate_tests(metafunc):
    if "common_counter" in metafunc.fixturenames:
        metafunc.parametrize(
            "common_counter", metafunc.config.getoption("--common-counters")
        )


@pytest.fixture
def json_data(request):
    path = request.config.getoption("--json-input")
    assert os.path.isfile(path), f"missing JSON input: {path}"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def rocpd_db(request):
    path = request.config.getoption("--rocpd-input")
    if path is None:
        pytest.skip("no --rocpd-input given")
    assert os.path.isfile(path), f"missing rocpd input: {path}"
    connection = sqlite3.connect(path)
    yield connection
    connection.close()


@pytest.fixture
def expected_passes(request):
    return request.config.getoption("--passes")


@pytest.fixture
def expected_dispatch_count(request):
    return request.config.getoption("--expected-dispatch-count")


@pytest.fixture
def expect_thread_trace(request):
    return request.config.getoption("--thread-trace")


@pytest.fixture
def expected_counters(request):
    return request.config.getoption("--expected-counters")


@pytest.fixture
def expected_pass_counts(request):
    raw = request.config.getoption("--expected-pass-counts")
    path = request.config.getoption("--expected-pass-counts-file")
    assert (
        raw is None or path is None
    ), "specify pass counts directly or by file, not both"
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    if raw is None:
        return None
    counts = [int(field) for field in raw.split(",") if field.strip() != ""]
    assert counts and all(count > 0 for count in counts), "expected positive pass counts"
    return counts


@pytest.fixture
def common_counters(request):
    return list(request.config.getoption("--common-counters"))


@pytest.fixture
def selected_kernel(request):
    return request.config.getoption("--selected-kernel")


@pytest.fixture
def selected_launches(request):
    return request.config.getoption("--selected-launches")
