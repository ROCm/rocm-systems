#!/usr/bin/env python3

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
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Validate --pmc SQ_WAVES --collection-period: counters only inside collection windows."""

import sys
import pytest


def test_pmc_counters_collected(json_data):
    """PMC counter records must exist in the output."""
    data = json_data["rocprofiler-sdk-tool"]
    counter_data = data["callback_records"]["counter_collection"]

    assert len(counter_data) > 0, "no PMC counter records collected"

    for record in counter_data:
        dispatch_info = record["dispatch_data"]["dispatch_info"]
        assert dispatch_info["agent_id"]["handle"] > 0
        assert dispatch_info["queue_id"]["handle"] > 0
        assert dispatch_info["dispatch_id"] > 0
        assert len(record["records"]) > 0, "counter record has no samples"


def test_pmc_collection_period_dispatch_ids(json_data):
    """Every PMC counter dispatch must have a corresponding kernel dispatch record.
    With collection periods active, the counter context is deferred and started/stopped
    in sync with the tracing context. A counter dispatch without a matching kernel trace
    would mean the counter context was active outside the collection window."""

    data = json_data["rocprofiler-sdk-tool"]
    counter_data = data["callback_records"]["counter_collection"]
    kernel_dispatches = data["buffer_records"].get("kernel_dispatch", [])

    assert len(counter_data) > 0, "no PMC counter records collected"
    assert len(kernel_dispatches) > 0, "no kernel dispatch records collected"

    traced_dispatch_ids = {
        trace["dispatch_info"]["dispatch_id"] for trace in kernel_dispatches
    }

    unmatched = []
    for record in counter_data:
        dispatch_id = record["dispatch_data"]["dispatch_info"]["dispatch_id"]
        if dispatch_id not in traced_dispatch_ids:
            unmatched.append(dispatch_id)

    print(
        f"PMC dispatches: {len(counter_data)} total, "
        f"kernel traces: {len(traced_dispatch_ids)} unique, "
        f"unmatched: {len(unmatched)}"
    )

    assert len(unmatched) == 0, (
        f"PMC counter collection should only be active during collection periods, "
        f"but found {len(unmatched)} counter dispatch(es) with no matching kernel "
        f"trace: {unmatched[:10]}"
    )


if __name__ == "__main__":
    exit_code = pytest.main(["-x", __file__] + sys.argv[1:])
    sys.exit(exit_code)
