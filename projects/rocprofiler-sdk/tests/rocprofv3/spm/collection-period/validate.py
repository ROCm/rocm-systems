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

import sys
import pytest


def _find_table_or_view(conn, base_name):
    for typ in ("view", "table"):
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = ? AND name LIKE ?",
            (typ, f"{base_name}%"),
        ).fetchone()
        if row:
            return row[0]
    return None


def test_spm_json_basic(spm_json_data):
    """Basic structural validation of SPM JSON output with collection periods."""
    data = spm_json_data["rocprofiler-sdk-tool"]
    spm_data = data["callback_records"]["spm_counter_collection"]

    assert len(spm_data) > 0, "no SPM records found"

    for spm_record in spm_data:
        dispatch_data = spm_record["dispatch_data"]
        dispatch_info = dispatch_data["dispatch_info"]

        assert dispatch_info["agent_id"]["handle"] > 0
        assert dispatch_info["queue_id"]["handle"] > 0
        assert dispatch_info["dispatch_id"] > 0
        assert len(spm_record["records"]) > 0, "SPM record has no counter samples"


def test_spm_rocpd_collection_period_evt_ids(rocpd_data):
    """SPM records collected during collection periods must all have valid event ids."""

    sample_table = _find_table_or_view(rocpd_data, "rocpd_sample")
    assert sample_table is not None, "rocpd_sample table not found"

    rows = rocpd_data.execute(
        f"SELECT id, event_id, timestamp FROM {sample_table}"
    ).fetchall()

    assert len(rows) > 0, "no SPM samples in rocpd"

    null_evt_rows = [r for r in rows if r[1] == 0]
    valid_evt_rows = [r for r in rows if r[1] != 0]

    print(
        f"SPM samples: {len(rows)} total, "
        f"{len(valid_evt_rows)} with valid evt_id, "
        f"{len(null_evt_rows)} with null evt_id"
    )

    assert (
        len(valid_evt_rows) > 0
    ), "expected SPM samples with valid event ids during collection windows"

    assert len(null_evt_rows) == 0, (
        f"SPM service should only be active during collection periods, "
        f"but found {len(null_evt_rows)} samples with null event ids"
    )


def test_spm_rocpd_counters_present(rocpd_data):
    """Verify SPM counter records exist in rocpd output."""

    pmc_table = _find_table_or_view(rocpd_data, "rocpd_info_pmc")
    pmc_event_table = _find_table_or_view(rocpd_data, "rocpd_pmc_event")

    assert pmc_table is not None, "rocpd_info_pmc table not found"
    assert pmc_event_table is not None, "rocpd_pmc_event table not found"

    count = rocpd_data.execute(f"SELECT COUNT(*) FROM {pmc_event_table}").fetchone()[0]

    assert count > 0, "no SPM counter events in rocpd"


if __name__ == "__main__":
    exit_code = pytest.main(["-x", __file__] + sys.argv[1:])
    sys.exit(exit_code)
