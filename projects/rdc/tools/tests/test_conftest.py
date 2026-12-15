# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The gh guard and the edit() helper of conftest.py."""

from __future__ import annotations

import os
import subprocess

import pytest
from conftest import edit


def test_the_tests_cannot_run_the_real_gh():
    p = subprocess.run(["gh", "api", "user"], capture_output=True, text=True, check=False)
    assert p.returncode != 0 and "may not run the real gh" in p.stderr
    assert not {"GH_TOKEN", "GITHUB_TOKEN"} & set(os.environ)
    assert os.listdir(os.environ["GH_CONFIG_DIR"]) == []


def test_edit_finds_an_anchor_whose_spaces_changed(tmp_path):
    (tmp_path / "f.cc").write_text("  a,     // x\n  bbbb,  // y\n")
    edit(tmp_path, "f.cc", "  a, // x\n", "  a, // x\n  c, // z\n")
    assert (tmp_path / "f.cc").read_text() == "  a,     // x\n  c, // z\n  bbbb,  // y\n"


def test_edit_refuses_an_anchor_that_two_texts_match(tmp_path):
    (tmp_path / "f.cc").write_text("a  b\na   b\n")
    with pytest.raises(AssertionError, match="matches 2 texts"):
        edit(tmp_path, "f.cc", "a b\n", "c\n")
    assert (tmp_path / "f.cc").read_text() == "a  b\na   b\n"


def test_edit_says_where_to_update_a_lost_anchor(tmp_path):
    (tmp_path / "f.cc").write_text("a\n")
    with pytest.raises(AssertionError, match="update the anchor in projects/rdc/tools/tests"):
        edit(tmp_path, "f.cc", "b\n", "c\n")
