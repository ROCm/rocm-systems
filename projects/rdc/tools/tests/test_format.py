# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The format step: only the agent's lines are formatted, and their spelling is checked."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import s2
from conftest import REPO, edit, fmt_bin

from dme_sync import runner

pytestmark = pytest.mark.skipif(fmt_bin() is None, reason="set FMT_BIN to the formatter venv's bin")
CONFIG = REPO / "projects/rdc"


def changed(case, head):
    return [r for r in s2.ALLOWED if (case.base / r).read_bytes() != (head / r).read_bytes()]


def test_formats_only_the_agents_lines(s2_cases, tmp_path):
    case = s2_cases("energy")
    # An untidy base line the agent did not write must stay as it is.
    untidy = "    case RDC_FI_POWER_USAGE:   {\n"
    base = tmp_path / "base"
    s2.copy_tree(case.base, base)
    edit(base, s2.FETCHER, "    case RDC_FI_POWER_USAGE: {\n", untidy)
    head = case.fresh_head(tmp_path)
    edit(head, s2.FETCHER, "    case RDC_FI_POWER_USAGE: {\n", untidy)
    edit(
        head,
        s2.FETCHER,
        "      uint64_t energy_accumulator = 0;\n",
        "      uint64_t   energy_accumulator=0;   \n",
    )
    r = runner.Runner(base, head, Path(tempfile.mkdtemp(dir=tmp_path)))
    out = r.format_files(changed(case, head), fmt_bin(), CONFIG)
    assert isinstance(out, dict), out
    text = out[s2.FETCHER].decode()
    assert "      uint64_t energy_accumulator = 0;\n" in text
    assert untidy in text
    assert out[s2.UNIT_TEST] == (case.head / s2.UNIT_TEST).read_bytes()


def test_misspelled_added_lines_go_back_to_the_agent(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    typo = "reci" + "eve"  # built at run time, so the repository's spelling hook leaves it alone
    comment = "// The energy counter grows with time"
    edit(head, s2.UNIT_TEST, comment, f"{comment} ({typo})")
    r = runner.Runner(case.base, head, Path(tempfile.mkdtemp(dir=tmp_path)))
    out = r.format_files(changed(case, head), fmt_bin(), CONFIG)
    assert isinstance(out, str) and typo in out
