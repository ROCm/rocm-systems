# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for summarize_build_warnings.py.

Run with:  python3 -m unittest discover -s projects/amdsmi/tests/amdsmi_build
"""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import summarize_build_warnings as sbw

SAMPLE = """\
[ 10%] Building CXX object src/foo.cc.o
/w/projects/amdsmi/src/foo.cc:42:7: warning: unused variable 'x' [-Wunused-variable]
   42 |   int x = 0;
/w/projects/amdsmi/src/foo.cc:42:7: warning: unused variable 'x' [-Wunused-variable]
/w/projects/amdsmi/src/bar.cc:9:1: warning: conversion from 'long' to 'int' may change value [-Wconversion]
/w/projects/amdsmi/src/bar.cc:9:1: note: declared here
/w/projects/amdsmi/src/baz.cc:3:5: warning: something without a flag
CMake Warning at CMakeLists.txt:10 (message):
  deprecated
"""


class ParseTest(unittest.TestCase):
    def test_parses_warnings_with_and_without_a_flag(self):
        found = sbw.parse_warnings(SAMPLE)
        self.assertEqual(len(found), 4)  # the repeated one counts twice here
        self.assertEqual(
            found[2],
            (
                "/w/projects/amdsmi/src/bar.cc",
                9,
                "conversion from 'long' to 'int' may change value",
                "-Wconversion",
            ),
        )
        self.assertEqual(found[3][3], sbw.NO_FLAG)

    def test_notes_and_other_lines_are_ignored(self):
        self.assertEqual(sbw.parse_warnings("a.cc:1:1: note: declared here\nBuilding...\n"), [])

    def test_short_path_strips_the_checkout_prefix(self):
        self.assertEqual(sbw.short_path("/w/projects/amdsmi/src/foo.cc"), "src/foo.cc")
        self.assertEqual(sbw.short_path("/usr/include/x.h"), "/usr/include/x.h")


class CollectAndRenderTest(unittest.TestCase):
    def make_log_dir(self, text):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        Path(d.name, "20260101T000000-make.log").write_text(text)
        return Path(d.name)

    def test_duplicates_are_counted_once(self):
        unique, cmake, n_logs = sbw.collect(self.make_log_dir(SAMPLE))
        self.assertEqual(len(unique), 3)
        self.assertEqual(cmake, 1)
        self.assertEqual(n_logs, 1)

    def test_report_has_counts_by_flag(self):
        unique, cmake, n_logs = sbw.collect(self.make_log_dir(SAMPLE))
        report = sbw.render("Ubuntu22", unique, cmake, n_logs, 25)
        self.assertIn("**3** unique compiler warnings, **1** CMake warnings", report)
        self.assertIn("| `-Wconversion` | 1 |", report)
        self.assertIn("`src/foo.cc:42`", report)

    def test_listing_is_capped(self):
        text = "".join(
            f"/w/projects/amdsmi/s{i}.cc:1:1: warning: w{i} [-Wall]\n" for i in range(40)
        )
        unique, cmake, n_logs = sbw.collect(self.make_log_dir(text))
        report = sbw.render("x", unique, cmake, n_logs, 5)
        self.assertEqual(report.count("- `s"), 5)

    def test_clean_build_and_missing_logs(self):
        unique, cmake, n_logs = sbw.collect(self.make_log_dir("all good\n"))
        self.assertIn("No compiler warnings.", sbw.render("x", unique, cmake, n_logs, 25))
        self.assertIn("No build logs were found.", sbw.render("x", {}, 0, 0, 25))
        self.assertEqual(sbw.collect(Path("/nonexistent-dir"))[2], 0)


class MainTest(unittest.TestCase):
    def test_always_exits_zero_and_writes_the_summary(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "t-make.log").write_text(SAMPLE)
            summary = Path(d, "summary.md")
            old = dict(os.environ)
            os.environ["GITHUB_STEP_SUMMARY"] = str(summary)
            os.environ["GITHUB_ACTIONS"] = "true"
            try:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = sbw.main(["--log-dir", d, "--os-label", "Ubuntu22"])
            finally:
                os.environ.clear()
                os.environ.update(old)
            self.assertEqual(rc, 0)
            self.assertIn("unique compiler warnings", summary.read_text())
            self.assertIn("::warning title=AMDSMI build warnings (Ubuntu22)::", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
