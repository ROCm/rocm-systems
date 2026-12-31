# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for rccl_coco_unwritten_results.py."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import rccl_coco_unwritten_results as unwritten

# Real console lines: Rich wraps at 80 columns with a 9-space hanging indent.
NOT_WRITTEN = [
    "WARNING  Results are not written to the server: auth/token: cannot reach        ",
    "         https://coco.amd.com: ConnectError. The run continues, and its results ",
    "         stay in /shared/scratch/coco.Ab12Cd/pr. Run `coco ingest` on that      ",
    "         directory later.                                                       ",
]
NO_LONGER = [
    "WARNING  Results are no longer written to the store: write/run-start: 409 the   ",
    "         payload version differs from the server's; update this checkout. The   ",
    "         run continues, and its results stay in /shared/scratch/coco.Ab12Cd/pr. ",
    "         Run `coco ingest` on that directory later.                             ",
]
CERT = [
    "WARNING  Results are not written to the server: auth/token: the certificate of  ",
    "         https://coco.amd.com expired on 2026-12-01; renew it on the server. The",
    "         run continues, and its results stay in                                 ",
    "         /apps/cvs_tests/actions-runner-2/_work/_temp/coco.6QsZjM/pr. Run `coco ",
    "         ingest` on that directory later.                                       ",
]
NOISE = ["INFO     running 3 tests"]
NOT_WRITTEN_REASON = (
    "Results are not written to the server: auth/token: cannot reach "
    "https://coco.amd.com: ConnectError."
)
NO_LONGER_REASON = (
    "Results are no longer written to the store: write/run-start: 409 the payload "
    "version differs from the server's; update this checkout."
)
CERT_REASON = (
    "Results are not written to the server: auth/token: the certificate of "
    "https://coco.amd.com expired on 2026-12-01; renew it on the server."
)


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def log(self, name, *blocks):
        path = self.tmp / name
        lines = [line for block in blocks for line in block]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return os.fspath(path)


class SearchTest(TempDirTest):
    def test_neither_warning(self):
        self.assertEqual(unwritten.find_reasons([self.log("a.log", NOISE)]), [])

    def test_not_written_alone_joins_wrapped_lines(self):
        got = unwritten.find_reasons([self.log("a.log", NOISE, NOT_WRITTEN, NOISE)])
        self.assertEqual(got, [NOT_WRITTEN_REASON])

    def test_certificate_reason_is_kept(self):
        self.assertEqual(
            unwritten.find_reasons([self.log("a.log", CERT)]), [CERT_REASON]
        )

    def test_no_longer_written_alone(self):
        got = unwritten.find_reasons([self.log("a.log", NO_LONGER)])
        self.assertEqual(got, [NO_LONGER_REASON])

    def test_adjacent_warnings_do_not_run_together(self):
        got = unwritten.find_reasons([self.log("a.log", NOT_WRITTEN, NO_LONGER)])
        self.assertEqual(got, [NOT_WRITTEN_REASON, NO_LONGER_REASON])

    def test_both_warnings_across_files(self):
        got = unwritten.find_reasons(
            [self.log("a.log", NO_LONGER), self.log("b.log", NOT_WRITTEN)]
        )
        self.assertEqual(got, [NOT_WRITTEN_REASON, NO_LONGER_REASON])

    def test_repeat_keeps_first_reason_and_missing_file_is_skipped(self):
        got = unwritten.find_reasons(
            [
                self.log("a.log", NOT_WRITTEN, CERT),
                os.fspath(self.tmp / "none.log"),
            ]
        )
        self.assertEqual(got, [NOT_WRITTEN_REASON])

    def test_no_run_continues_sentence_gives_whole_joined_text(self):
        got = unwritten.find_reasons([self.log("a.log", NOT_WRITTEN[:1])])
        self.assertEqual(
            got, ["Results are not written to the server: auth/token: cannot reach"]
        )


class MainTest(TempDirTest):
    def setUp(self):
        super().setUp()
        self.summary = self.tmp / "summary.md"

    def run_main(self, *blocks):
        env = {"GITHUB_STEP_SUMMARY": os.fspath(self.summary)}
        with mock.patch.dict(os.environ, env, clear=True):
            return unwritten.main([self.log("c.log", *blocks)])

    def test_neither_warning_writes_nothing_and_exits_0(self):
        self.assertEqual(self.run_main(NOISE), 0)
        self.assertFalse(self.summary.exists())

    def test_both_warnings_write_one_line_and_exit_0(self):
        self.assertEqual(self.run_main(NOT_WRITTEN, NO_LONGER), 0)
        text = self.summary.read_text(encoding="utf-8")
        self.assertEqual(len(text.strip().splitlines()), 1)
        self.assertIn(NOT_WRITTEN_REASON, text)
        self.assertIn(NO_LONGER_REASON, text)
        self.assertIn("Fix the cause, then re-run the job", text)
        self.assertNotIn("coco ingest", text)

    def test_unset_summary_variable_writes_nothing_and_exits_0(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(unwritten.main([self.log("c.log", NOT_WRITTEN)]), 0)
        self.assertFalse(self.summary.exists())

    def test_certificate_reason_reaches_summary(self):
        self.assertEqual(self.run_main(CERT), 0)
        self.assertIn("expired on 2026-12-01", self.summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
