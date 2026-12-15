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

"""GPU-free unit tests for the kernel replay analysis script."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_kernel_replay.py"


def load_module():
    spec = importlib.util.spec_from_file_location("analyze_kernel_replay", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


analyze = load_module()

COUNTER_IDS = {"SQ_WAVES": 1, "SQ_INSTS_VALU": 2, "GRBM_COUNT": 3, "FETCH_SIZE": 4}


def _record(dispatch_id, kernel_id, replay_pass, values):
    return {
        "replay_pass": replay_pass,
        "dispatch_data": {
            "dispatch_info": {"dispatch_id": dispatch_id, "kernel_id": kernel_id}
        },
        "records": [
            {"counter_id": {"handle": COUNTER_IDS[name]}, "value": value}
            for name, instances in values.items()
            for value in instances
        ],
    }


def _document(records):
    return {
        "rocprofiler-sdk-tool": [
            {
                "counters": [
                    {"id": {"handle": handle}, "name": name}
                    for name, handle in COUNTER_IDS.items()
                ],
                "kernel_symbols": [
                    {"kernel_id": 10, "formatted_kernel_name": "scale(float*)"},
                    {"kernel_id": 11, "formatted_kernel_name": "axpy(float*)"},
                ],
                "callback_records": {"counter_collection": records},
            }
        ]
    }


def _two_group_records(*, drift=False, skip_second_pass_for=()):
    """Two dispatches of ``scale`` and one of ``axpy`` from a two-group replay run."""
    records = []
    for dispatch_id, kernel_id in ((1, 10), (2, 10), (3, 11)):
        waves = 1000.0 if kernel_id == 10 else 500.0
        records.append(
            _record(
                dispatch_id,
                kernel_id,
                0,
                {
                    "SQ_WAVES": [waves / 2, waves / 2],
                    "SQ_INSTS_VALU": [800.0],
                    "GRBM_COUNT": [90.0],
                },
            )
        )
        if dispatch_id in skip_second_pass_for:
            continue
        second_valu = 800.0 * (1.5 if drift and dispatch_id == 1 else 1.0)
        records.append(
            _record(
                dispatch_id,
                kernel_id,
                1,
                {
                    "SQ_WAVES": [waves],
                    "SQ_INSTS_VALU": [second_valu],
                    "FETCH_SIZE": [64.0],
                },
            )
        )
    return records


def _write_json(directory, records, name="run_results.json"):
    path = Path(directory) / name
    path.write_text(json.dumps(_document(records)), encoding="utf-8")
    return path


def _report_for(path, **kwargs):
    report = analyze.parse_inputs([path])
    options = {"expected_passes": None, "kernel_filter": None, "top_n": 15}
    options.update(kwargs)
    return analyze.render_report(report, **options)


class JsonLoadingTests(unittest.TestCase):
    def test_passes_are_grouped_per_dispatch_and_instances_summed(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = analyze.parse_inputs([_write_json(tmp, _two_group_records())])
        self.assertEqual(len(report.dispatches), 3)
        first = report.dispatches[0]
        self.assertEqual(first.kernel, "scale(float*)")
        self.assertEqual(sorted(first.passes), [0, 1])
        self.assertEqual(first.passes[0]["SQ_WAVES"], 1000.0)
        self.assertEqual(first.passes[1]["FETCH_SIZE"], 64.0)

    def test_directory_input_finds_results_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_json(tmp, _two_group_records())
            report = analyze.parse_inputs([Path(tmp)])
        self.assertEqual(len(report.dispatches), 3)

    def test_non_rocprofv3_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze.parse_inputs([path])

    def test_missing_counter_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                analyze.parse_inputs([_write_json(tmp, [])])


class ReportTests(unittest.TestCase):
    def test_clean_run_reports_no_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, _two_group_records()), expected_passes=2)
        self.assertIn("Expected passes per dispatch: 2 (from --passes)", text)
        self.assertIn("Every dispatch ran all expected passes", text)
        self.assertNotIn("ran once without replay", text)
        self.assertIn("### `scale(float*)`", text)
        self.assertIn("| SQ_WAVES | 1,000 | - |", text)

    def test_counter_repeated_across_groups_is_averaged_not_summed(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, _two_group_records()))
        self.assertIn("| SQ_INSTS_VALU | 800 | - |", text)
        self.assertIn("| FETCH_SIZE | 64 | - |", text)

    def test_dispatch_that_ran_once_is_flagged(self):
        records = _two_group_records(skip_second_pass_for=(3,))
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, records), expected_passes=2)
        self.assertIn("Dispatches that ran once without replay: 1", text)
        self.assertIn("axpy(float*)", text)

    def test_replay_that_never_engaged_is_called_out(self):
        records = [r for r in _two_group_records() if r["replay_pass"] == 0]
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, records), expected_passes=2)
        self.assertIn("Replay did not engage", text)

    def test_single_group_run_is_not_reported_as_failure(self):
        records = [r for r in _two_group_records() if r["replay_pass"] == 0]
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, records))
        self.assertNotIn("Replay did not engage", text)
        self.assertIn("nothing was replayed", text)

    def test_pass_to_pass_drift_in_an_instruction_counter_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, _two_group_records(drift=True)))
        self.assertIn("Pass-to-pass drift in `SQ_INSTS_VALU` for `scale(float*)`", text)

    def test_timing_counters_are_not_flagged_for_drift(self):
        records = _two_group_records()
        records[1]["records"].append(
            {"counter_id": {"handle": COUNTER_IDS["GRBM_COUNT"]}, "value": 9000.0}
        )
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, records))
        self.assertNotIn("drift in `GRBM_COUNT`", text)

    def test_sq_waves_jitter_within_tolerance_is_accepted(self):
        records = _two_group_records()
        records[1]["records"][0]["value"] = 1004.0
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, records))
        self.assertNotIn("drift in `SQ_WAVES`", text)

    def test_sq_waves_uses_absolute_tolerance_only(self):
        records = _two_group_records()
        records[0]["records"] = [{"counter_id": {"handle": 1}, "value": 16000.0}]
        records[1]["records"][0]["value"] = 15000.0
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, records))
        self.assertIn("drift in `SQ_WAVES`", text)

    def test_disjoint_counter_groups_are_reported_as_unverified(self):
        records = _two_group_records()
        for record in records:
            if record["replay_pass"] == 1:
                record["records"] = [
                    r
                    for r in record["records"]
                    if r["counter_id"]["handle"] == COUNTER_IDS["FETCH_SIZE"]
                ]
            else:
                record["records"] = [
                    r
                    for r in record["records"]
                    if r["counter_id"]["handle"] != COUNTER_IDS["FETCH_SIZE"]
                    and r["counter_id"]["handle"] != COUNTER_IDS["SQ_WAVES"]
                ]
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, records), expected_passes=2)
        self.assertIn("Counter agreement not verified for 3 replayed dispatches", text)
        self.assertNotIn("Every dispatch ran all expected passes", text)

    def test_shared_counter_missing_from_one_of_three_passes_is_unverified(self):
        records = _two_group_records()
        third = [dict(r, replay_pass=2) for r in records if r["replay_pass"] == 1]
        for record in third:
            record["records"] = [
                r
                for r in record["records"]
                if r["counter_id"]["handle"] == COUNTER_IDS["FETCH_SIZE"]
            ]
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(_write_json(tmp, records + third), expected_passes=3)
        self.assertIn("Counter agreement not verified", text)

    def test_kernel_filter_limits_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = _report_for(
                _write_json(tmp, _two_group_records()), kernel_filter="axpy"
            )
        self.assertIn("### `axpy(float*)`", text)
        self.assertNotIn("### `scale(float*)`", text)


def _make_db(path, rows, *, with_replay_pass=True):
    conn = sqlite3.connect(path)
    columns = "pid, dispatch_id, name, counter_name, counter_value"
    if with_replay_pass:
        columns += ", replay_pass"
    conn.execute(f"CREATE TABLE base ({columns})")
    conn.executemany(
        f"INSERT INTO base VALUES ({','.join('?' * len(columns.split(',')))})", rows
    )
    conn.execute("CREATE VIEW pmc_events AS SELECT * FROM base")
    conn.commit()
    conn.close()


class DatabaseTests(unittest.TestCase):
    def test_json_and_database_of_the_same_run_are_loaded_once(self):
        rows = [
            (7, 1, "scale(float*)", "SQ_WAVES", 1000.0, 0),
            (7, 1, "scale(float*)", "SQ_WAVES", 1000.0, 1),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            _write_json(tmp, _two_group_records())
            _make_db(Path(tmp) / "run_results.db", rows)
            report = analyze.parse_inputs([Path(tmp)])
        self.assertEqual(len(report.dispatches), 3)
        self.assertEqual(len(report.sources), 1)
        self.assertTrue(report.sources[0].endswith(".json"))

    def test_database_is_used_when_no_json_of_the_same_run_exists(self):
        rows = [(7, 1, "scale", "SQ_WAVES", 1000.0, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            _make_db(Path(tmp) / "run_results.db", rows)
            _write_json(tmp, _two_group_records(), name="other_results.json")
            report = analyze.parse_inputs([Path(tmp)])
        self.assertEqual(len(report.sources), 2)

    def test_pmc_events_rows_group_by_dispatch_and_pass(self):
        rows = [
            (7, 1, "scale", "SQ_WAVES", 500.0, 0),
            (7, 1, "scale", "SQ_WAVES", 500.0, 0),
            (7, 1, "scale", "SQ_WAVES", 1000.0, 1),
            (7, 1, "scale", "FETCH_SIZE", 64.0, 1),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run_results.db"
            _make_db(path, rows)
            report = analyze.parse_inputs([path])
        (dispatch,) = report.dispatches
        self.assertEqual(dispatch.passes[0]["SQ_WAVES"], 1000.0)
        self.assertEqual(dispatch.passes[1]["SQ_WAVES"], 1000.0)
        self.assertEqual(sorted(dispatch.passes), [0, 1])

    def test_database_without_replay_pass_column_reads_as_single_pass(self):
        rows = [(7, 1, "scale", "SQ_WAVES", 1000.0)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run_results.db"
            _make_db(path, rows, with_replay_pass=False)
            report = analyze.parse_inputs([path])
        self.assertEqual(sorted(report.dispatches[0].passes), [0])

    def test_database_without_pmc_events_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty_results.db"
            sqlite3.connect(path).close()
            with self.assertRaises(ValueError):
                analyze.parse_inputs([path])


class CommandLineTests(unittest.TestCase):
    def test_main_writes_report_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = _write_json(tmp, _two_group_records())
            out = Path(tmp) / "report.md"
            self.assertEqual(
                analyze.main([str(source), "--passes", "2", "-o", str(out)]), 0
            )
            self.assertIn("# Kernel replay report", out.read_text(encoding="utf-8"))

    def test_main_reports_bad_input(self):
        self.assertEqual(analyze.main(["/nonexistent/run_results.json"]), 1)


if __name__ == "__main__":
    unittest.main()
