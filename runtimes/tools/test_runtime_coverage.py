# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Regression tests for the production line denominator and device selection."""

import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess

import runtime_coverage as coverage


class CoverageTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.source = self.root / "ddi/libhsa/src/api.rs"
        self.source.parent.mkdir(parents=True)
        self.source.write_text("\n" * 12)
        self.native = self.root / "native.lcov"
        self.unit = self.root / "test-1.lcov"

    def summarize(self):
        with contextlib.redirect_stdout(io.StringIO()):
            coverage.summarize(self.root, self.root)

    def test_shared_image_defines_denominator(self):
        self.native.write_text(
            f"SF:{self.source}\nDA:1,0\nDA:2,2,checksum\nDA:3,0\nDA:4,0\nDA:6,0\n"
            f"end_of_record\nSF:{self.source}\nDA:2,0\nend_of_record\n"
            f"SF:{self.root}-other/ddi/src/lib.rs\nDA:7,1\nend_of_record\n"
            f"SF:{self.root}/ddi/../external/lib.rs\nDA:8,1\nend_of_record\n"
            f"SF:{self.root}/ddi/foo.c\nDA:9,1\nend_of_record\n"
        )
        self.unit.write_text(
            f"SF:{self.source}\nDA:1,1\nDA:2,3\nDA:3,0\nDA:11,7\nend_of_record\n"
        )
        self.summarize()
        with (self.root / "files.csv").open() as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(
            rows[1:], [["ddi/libhsa/src/api.rs", "5", "1", "2", "3", "3-4 6"]]
        )
        with (self.root / "components.csv").open() as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(
            rows[1:], [["libhsa", "5", "1", "2", "3"], ["total", "5", "1", "2", "3"]]
        )

    def test_missing_or_empty_report_fails(self):
        self.native.write_text(f"SF:{self.source}\nDA:1,0\n")
        with self.assertRaisesRegex(ValueError, "No runtime hits"):
            self.summarize()
        self.native.write_text(f"SF:{self.source}\nDA:1,1\n")
        with self.assertRaisesRegex(ValueError, "Missing Rust"):
            self.summarize()
        self.unit.write_text("")
        with self.assertRaisesRegex(ValueError, "No runtime hits"):
            self.summarize()
        self.unit.write_text(f"SF:{self.source.with_name('stale.rs')}\nDA:1,1\n")
        with self.assertRaisesRegex(ValueError, "Missing source"):
            self.summarize()

    def test_missing_raw_profiles_fail(self):
        with self.assertRaisesRegex(ValueError, "No profiles"):
            coverage.export(Path("binary"), self.root, self.native)

    def test_zero_matching_tests_fail_even_if_libtest_succeeds(self):
        result = subprocess.CompletedProcess(
            [], 0, stdout="test result: ok. 0 passed; 0 failed;"
        )
        with patch.object(
            coverage, "run", return_value=result
        ), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Expected 1"):
                coverage.run_tests("binary", self.root, {}, 1)

    def test_device_and_storage_are_separate_opt_ins(self):
        self.assertEqual(coverage.device_cases(False, False), set())
        normal = coverage.device_cases(True, False)
        self.assertTrue(normal)
        self.assertNotIn(coverage.AIS_CASE, normal)
        self.assertEqual(
            coverage.device_cases(True, True), normal | {coverage.AIS_CASE}
        )


if __name__ == "__main__":
    unittest.main()
