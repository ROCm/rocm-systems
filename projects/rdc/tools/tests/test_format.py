# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The format step: only the agent's lines are formatted, and their spelling is checked."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import s2
from conftest import ON_CI, REPO, edit, fmt_bin

from dme_sync import common as c
from dme_sync import runner, sandbox

pytestmark = pytest.mark.skipif(
    fmt_bin() is None and not ON_CI, reason="set FMT_BIN to the formatter venv's bin"
)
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


def test_a_file_that_is_not_utf8_goes_back_to_the_agent(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    p = head / s2.FETCHER
    p.write_bytes(
        p.read_bytes().replace(b"energy_accumulator = 0;", b"energy_accumulator = 0; // \xff", 1)
    )
    r = runner.Runner(case.base, head, Path(tempfile.mkdtemp(dir=tmp_path)))
    assert (
        r.format_files(changed(case, head), fmt_bin(), CONFIG)
        == "RdcMetricFetcherImpl.cc is not UTF-8"
    )


def test_a_missing_formatter_config_is_a_setup_error(s2_cases, tmp_path):
    case = s2_cases("energy")
    r = runner.Runner(case.base, case.head, Path(tempfile.mkdtemp(dir=tmp_path)))
    config = tmp_path / "cfg"
    config.mkdir()
    (config / ".codespellrc").write_text((CONFIG / ".codespellrc").read_text())
    with pytest.raises(
        c.StepError, match=r"formatter config missing: \.clang-format, pyproject\.toml"
    ):
        r.format_files(changed(case, case.head), fmt_bin(), config)


def test_an_earlier_rounds_edit_is_still_formatted(s2_cases, tmp_path):
    case = s2_cases("energy")
    canon = case.fresh_head(tmp_path)
    edit(
        canon,
        s2.FETCHER,
        "      uint64_t energy_accumulator = 0;\n",
        "      uint64_t   energy_accumulator=0;\n",
    )
    tree = tmp_path / "tree"
    s2.copy_tree(canon, tree)
    # The next round leaves every file alone: copy_back sees no change, the base still does.
    assert sandbox.copy_back(tree, canon) == []
    assert s2.FETCHER in sandbox.changed_from(case.base, canon)
    r = runner.Runner(case.base, canon, Path(tempfile.mkdtemp(dir=tmp_path)))
    out = r.format_files(sandbox.changed_from(case.base, canon), fmt_bin(), CONFIG)
    assert "      uint64_t energy_accumulator = 0;\n" in out[s2.FETCHER].decode()
