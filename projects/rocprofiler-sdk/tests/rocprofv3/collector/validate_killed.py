#!/usr/bin/env python3

# MIT License
#
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""rocprofv3 --collector on an application killed inside HIP calls.

hip-killed-in-call kills itself (SIGKILL) while each of its threads waits in
hipStreamSynchronize. The calls made before are written; the calls that never returned are
left out of the output, and a warning counts them.
"""

import re
import sys

import pytest


def test_calls_that_returned_are_written(collector):
    assert len(collector) == 1, [p.pid for p in collector]
    _, rows = collector[0].csv_rows("hip_api_trace.csv")
    functions = {row["Function"] for row in rows}
    for name in ("hipGetDevice", "hipDeviceGetAttribute", "hipStreamCreate"):
        assert name in functions, sorted(functions)


def test_calls_that_never_returned_are_left_out(collector):
    _, rows = collector[0].csv_rows("hip_api_trace.csv")
    synchronize = [row for row in rows if row["Function"] == "hipStreamSynchronize"]
    assert synchronize == []
    # No call is written with no duration, which is how an unfinished call looked before.
    zero = [row for row in rows if row["Start_Timestamp"] == row["End_Timestamp"]]
    assert zero == []


def test_warning_counts_them(collector_output, request):
    threads = request.config.getoption("--killed-threads")
    match = re.search(
        r"warning: (\d+) calls had not returned when tracing stopped.*: (.*)",
        collector_output,
    )
    assert match, collector_output
    assert int(match.group(1)) == threads
    assert f"hipStreamSynchronize ({threads})" in match.group(2)


if __name__ == "__main__":
    exit_code = pytest.main(["-x", __file__] + sys.argv[1:])
    sys.exit(exit_code)
