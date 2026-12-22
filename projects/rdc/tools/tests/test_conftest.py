# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The gh guard and the edit() helper of conftest.py."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import edit

# Every token gh reads, written out here so that a name the guard drops fails a test.
TOKENS = ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN")


def test_the_tests_cannot_run_the_real_gh():
    p = subprocess.run(["gh", "api", "user"], capture_output=True, text=True, check=False)
    assert p.returncode != 0 and "may not run the real gh" in p.stderr
    assert not set(TOKENS) & set(os.environ)
    # The guard's own config directory, without a gh login in it.
    config = Path(os.environ["GH_CONFIG_DIR"])
    assert config.name.startswith("no_gh_config") and not (config / "hosts.yml").exists()


def test_the_guard_holds_on_a_machine_with_a_gh_login(tmp_path):
    """The test above in a session of its own, started as on a developer's machine: every
    token set, a gh login in GH_CONFIG_DIR, and a gh first on PATH that succeeds. Where the
    suite runs in CI, none of these is set."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text("#!/bin/sh\necho 'the gh of the developer ran'\n")
    (bin_dir / "gh").chmod(0o755)
    login = tmp_path / "gh_login"
    login.mkdir()
    (login / "hosts.yml").write_text("github.com:\n    oauth_token: not-a-token\n")
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    env.update(dict.fromkeys(TOKENS, "not-a-token"), GH_CONFIG_DIR=str(login))
    env.pop("PYTEST_ADDOPTS", None)  # the options of the session that runs this one
    test = f"{__file__}::test_the_tests_cannot_run_the_real_gh"
    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=120,
    )
    assert p.returncode == 0 and "1 passed" in p.stdout, p.stdout + p.stderr


def test_edit_finds_an_anchor_whose_spaces_changed(tmp_path):
    (tmp_path / "f.cc").write_text("  a,     // x\n  bbbb,  // y\n")
    edit(tmp_path, "f.cc", "  a, // x\n", "  a, // x\n  c, // z\n")
    assert (tmp_path / "f.cc").read_text() == "  a,     // x\n  c, // z\n  bbbb,  // y\n"


def test_edit_keeps_the_files_spaces_of_an_anchor_that_ends_the_new_text(tmp_path):
    (tmp_path / "f.cc").write_text("  a,     // x\n")
    edit(tmp_path, "f.cc", "  a, // x\n", "  c, // z\n  a, // x\n")
    assert (tmp_path / "f.cc").read_text() == "  c, // z\n  a,     // x\n"


def test_edit_leaves_the_anchor_as_written_where_the_added_text_repeats_it(tmp_path):
    (tmp_path / "f.cc").write_text("  a,     // x\n")
    edit(tmp_path, "f.cc", "  a, // x\n", "  a, // x\n  // was:  a, // x\n")
    assert (tmp_path / "f.cc").read_text() == "  a,     // x\n  // was:  a, // x\n"


def test_edit_refuses_a_new_text_with_the_anchor_only_inside_it(tmp_path):
    (tmp_path / "f.cc").write_text("  a,     // x\n")
    with pytest.raises(AssertionError, match="the anchor is inside the new text"):
        edit(tmp_path, "f.cc", "  a, // x\n", "  b,\n  a, // x\n  c,\n")
    assert (tmp_path / "f.cc").read_text() == "  a,     // x\n"


def test_edit_refuses_an_anchor_that_two_texts_match(tmp_path):
    (tmp_path / "f.cc").write_text("a  b\na   b\n")
    with pytest.raises(AssertionError, match="matches 2 texts"):
        edit(tmp_path, "f.cc", "a b\n", "c\n")
    assert (tmp_path / "f.cc").read_text() == "a  b\na   b\n"


def test_edit_says_where_to_update_a_lost_anchor(tmp_path):
    (tmp_path / "f.cc").write_text("a\n")
    with pytest.raises(AssertionError, match="update the anchor in projects/rdc/tools/tests"):
        edit(tmp_path, "f.cc", "b\n", "c\n")
