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

"""GPU-free unit tests for the range replay pass comparison script."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "show_range_passes.py"


def load_module():
    spec = importlib.util.spec_from_file_location("show_range_passes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


show = load_module()

COUNTER_IDS = {
    "SQ_WAVES": 1,
    "SQ_INSTS_VALU": 2,
    "GRBM_COUNT": 3,
    "FETCH_SIZE": 4,
    "WRITE_SIZE": 5,
}
KERNEL_IDS = {10: "saxpy", 11: "vecAdd"}


def _record(replay_pass, kernel_id, values):
    return {
        "replay_pass": replay_pass,
        "dispatch_data": {"dispatch_info": {"dispatch_id": 0, "kernel_id": kernel_id}},
        "records": [
            {"counter_id": {"handle": COUNTER_IDS[name]}, "value": value}
            for name, value in values.items()
        ],
    }


def _write(directory, records):
    document = {
        "rocprofiler-sdk-tool": [
            {
                "counters": [
                    {"id": {"handle": handle}, "name": name}
                    for name, handle in COUNTER_IDS.items()
                ],
                "kernel_symbols": [
                    {"kernel_id": kid, "formatted_kernel_name": name}
                    for kid, name in KERNEL_IDS.items()
                ],
                "callback_records": {"counter_collection": records},
            }
        ]
    }
    path = Path(directory) / "run_results.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _phase(pass_index, *, waves=1000.0, valu=800.0, fetch=64.0):
    return [
        _record(
            pass_index, 10, {"SQ_WAVES": waves, "SQ_INSTS_VALU": valu, "GRBM_COUNT": 90.0}
        ),
        _record(
            pass_index,
            11,
            {"SQ_WAVES": 500.0, "SQ_INSTS_VALU": 300.0, "FETCH_SIZE": fetch},
        ),
    ]


def _findings(records):
    with tempfile.TemporaryDirectory() as tmp:
        launches = show.load_launches(_write(tmp, records))
    by_pass = show.group_by_pass(launches)
    return show.check(by_pass), by_pass


class RangePassTests(unittest.TestCase):
    def test_matching_passes_report_no_findings(self):
        findings, by_pass = _findings(_phase(0) + _phase(1, fetch=64.0))
        self.assertEqual(findings, [])
        self.assertEqual(sorted(by_pass), [0, 1])

    def test_launch_is_matched_by_kernel_and_order_within_pass(self):
        records = _phase(0) + _phase(1)
        _, by_pass = _findings(records)
        matched = show.match_launches(by_pass)
        self.assertEqual(sorted(matched), [("saxpy", 0), ("vecAdd", 0)])
        self.assertEqual(sorted(matched[("saxpy", 0)]), [0, 1])

    def test_different_launch_counts_are_reported(self):
        records = _phase(0) + _phase(1) + [_record(1, 10, {"SQ_WAVES": 1000.0})]
        findings, _ = _findings(records)
        self.assertTrue(any("different numbers of kernels" in f for f in findings))

    def test_missing_launch_in_one_pass_is_reported(self):
        records = _phase(0) + [
            _record(1, 10, {"SQ_WAVES": 1000.0, "SQ_INSTS_VALU": 800.0})
        ]
        findings, _ = _findings(records)
        self.assertTrue(
            any("`vecAdd` launch 1 is missing from pass(es) [1]" in f for f in findings)
        )

    def test_instruction_counter_drift_is_flagged(self):
        findings, _ = _findings(_phase(0) + _phase(1, valu=1000.0))
        self.assertTrue(
            any("`SQ_INSTS_VALU` differs between passes" in f for f in findings)
        )

    def test_sq_waves_uses_absolute_tolerance(self):
        records = _phase(0, waves=16000.0) + _phase(1, waves=15000.0)
        findings, _ = _findings(records)
        self.assertTrue(any("`SQ_WAVES` differs" in f for f in findings))

    def test_no_shared_counter_is_reported_as_not_compared(self):
        records = [
            _record(0, 10, {"FETCH_SIZE": 64.0}),
            _record(1, 10, {"WRITE_SIZE": 64.0}),
        ]
        findings, _ = _findings(records)
        self.assertTrue(any("no counter is shared by every pass" in f for f in findings))

    def test_single_pass_is_reported(self):
        findings, _ = _findings(_phase(0))
        self.assertEqual(
            findings, ["Only one pass was recorded, so nothing was replayed or compared."]
        )

    def test_timing_counters_are_not_compared(self):
        records = [
            _record(0, 10, {"GRBM_COUNT": 90.0, "SQ_WAVES": 1000.0}),
            _record(1, 10, {"GRBM_COUNT": 9000.0, "SQ_WAVES": 1000.0}),
        ]
        findings, _ = _findings(records)
        self.assertEqual(findings, [])

    def test_main_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = _write(tmp, _phase(0) + _phase(1))
            out = Path(tmp) / "report.md"
            self.assertEqual(show.main([str(source), "-o", str(out)]), 0)
            self.assertIn("# Range replay passes", out.read_text(encoding="utf-8"))

    def test_main_rejects_non_rocprofv3_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            path.write_text("{}", encoding="utf-8")
            self.assertEqual(show.main([str(path)]), 1)


if __name__ == "__main__":
    unittest.main()
