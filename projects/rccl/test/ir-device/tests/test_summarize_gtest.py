# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""How the harness maps a GoogleTest run to a pytest outcome (no GPU needed)."""

from types import SimpleNamespace

import pytest

_RAN = "[==========] 1 test from 1 test suite ran. (5 ms total)\n"


def _summarize(summarize_gtest, tmp_path, text, returncode=0):
    log = tmp_path / "gtest.log"
    log.write_text(text)
    summarize_gtest(SimpleNamespace(returncode=returncode), str(log), "case")


def test_passed(summarize_gtest, tmp_path):
    _summarize(summarize_gtest, tmp_path, _RAN + "[  PASSED  ] 1 test.\n")


def test_all_skipped(summarize_gtest, tmp_path):
    with pytest.raises(pytest.skip.Exception, match="no GPU"):
        _summarize(summarize_gtest, tmp_path,
                   "a.cpp:1: Skipped\nno GPU\n\n" + _RAN
                   + "[  PASSED  ] 0 tests.\n[  SKIPPED ] 1 test, listed below:\n")


@pytest.mark.parametrize("text", [
    "[==========] 0 tests from 0 test suites ran. (0 ms total)\n[  PASSED  ] 0 tests.\n",
    "",
], ids=["filter_matches_nothing", "empty_log"])
def test_nothing_ran_fails(summarize_gtest, tmp_path, text):
    with pytest.raises(AssertionError, match="no test ran"):
        _summarize(summarize_gtest, tmp_path, text)


def test_nonzero_exit_fails(summarize_gtest, tmp_path):
    with pytest.raises(AssertionError, match="exit 1"):
        _summarize(summarize_gtest, tmp_path, _RAN + "[  PASSED  ] 1 test.\n", returncode=1)
