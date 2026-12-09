# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Tests for assemble-changelog.py, which folds changelog fragments."""

# Test functions are self-documenting by name; docstrings add noise.
# pylint: disable=missing-function-docstring

import os
import subprocess
from pathlib import Path

import pytest

# Like CHANGELOG.md, the changelog has a note above its first release, which
# nothing changes.
CHANGELOG = """\
# Changelog for hipFile

Recent changes may not be listed here. See [`changelog.d`](changelog.d/README.md).

## (Unreleased) hipFile 0.7.0

### Added

* Added an old thing.

### Fixed

* Fixed an old bug.

## hipFile 0.6.0 for ROCm 10.2.0

### Added

* Added a shipped thing.
"""

RELEASED = CHANGELOG.replace("(Unreleased) ", "")


def _header(version="0.7.0"):
    major, minor, patch = version.split(".")
    return (
        "#pragma once\n"
        f"#define HIPFILE_VERSION_MAJOR {major}\n"
        f"#define HIPFILE_VERSION_MINOR {minor}\n"
        f"#define HIPFILE_VERSION_PATCH {patch}\n"
    )


def _write_project(path, changelog=CHANGELOG, version="0.7.0"):
    """Write CHANGELOG.md and a hipfile.h that sets ``version`` in ``path``."""
    (path / "include").mkdir(parents=True, exist_ok=True)
    (path / "include" / "hipfile.h").write_text(_header(version), encoding="utf-8")
    (path / "CHANGELOG.md").write_text(changelog, encoding="utf-8")


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _commit(repo, files, message):
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)


def _repo(path, changelog=CHANGELOG):
    path.mkdir(exist_ok=True)
    _git(path, "init", "-b", "develop")
    _git(path, "config", "user.email", "hipfile-ci@example.com")
    _git(path, "config", "user.name", "hipFile CI")
    _git(path, "config", "commit.gpgsign", "false")
    _commit(
        path,
        {Path("CHANGELOG.md"): changelog, Path("include/hipfile.h"): _header()},
        "base",
    )
    return path


def _fragment(assemble, name, text):
    return assemble.Fragment(Path(name), assemble.fragment_section(name), text)


def _changelog(repo):
    return (repo / "CHANGELOG.md").read_text(encoding="utf-8")


def _fragment_names(repo):
    return sorted(path.name for path in (repo / "changelog.d").iterdir())


# ---------------------------------------------------------------------------
# fragment_section()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, section",
    [
        ("1-a.added.md", "Added"),
        ("1-a.changed.md", "Changed"),
        ("1-a.fixed.md", "Fixed"),
        ("1-a.removed.md", "Removed"),
        ("1-a.known.md", "Known issues"),
        ("v1.2.fixed.md", "Fixed"),
    ],
)
def test_each_suffix_selects_its_section(assemble, name, section):
    assert assemble.fragment_section(name) == section


@pytest.mark.parametrize(
    "name",
    ["1-a.resolved.md", "1-a.Added.md", "1-a.added.txt", "1-a.md", ".added.md"],
)
def test_other_names_select_no_section(assemble, name):
    assert assemble.fragment_section(name) is None


# ---------------------------------------------------------------------------
# merge()
# ---------------------------------------------------------------------------


def test_a_fragment_goes_to_the_end_of_its_section_in_the_newest_release(assemble):
    merged = assemble.merge(
        CHANGELOG, [_fragment(assemble, "1-a.added.md", "* Added a new thing.")]
    )
    assert (
        "### Added\n\n* Added an old thing.\n* Added a new thing.\n\n### Fixed"
        in merged
    )
    older = CHANGELOG[CHANGELOG.index("## hipFile 0.6.0") :]
    assert merged.endswith(older)
    assert merged.count("Added a new thing.") == 1


def test_fragments_keep_the_order_they_are_given_in(assemble):
    merged = assemble.merge(
        CHANGELOG,
        [
            _fragment(assemble, "2-b.fixed.md", "* B."),
            _fragment(assemble, "1-a.fixed.md", "* A."),
        ],
    )
    assert "* Fixed an old bug.\n* B.\n* A.\n\n## hipFile 0.6.0" in merged


def test_a_release_ready_newest_release_takes_entries(assemble):
    merged = assemble.merge(RELEASED, [_fragment(assemble, "1-a.added.md", "* A.")])
    assert merged == RELEASED.replace("old thing.\n", "old thing.\n* A.\n")


def test_a_changelog_with_no_release_is_an_error(assemble):
    with pytest.raises(ValueError, match="has no release to add entries to"):
        assemble.merge("# Changelog for hipFile\n", [])


def test_a_missing_section_is_created_in_the_standard_order(assemble):
    merged = assemble.merge(
        CHANGELOG,
        [
            _fragment(assemble, "1-a.known.md", "* Known."),
            _fragment(assemble, "2-b.changed.md", "* Changed."),
        ],
    )
    newest = merged.partition("## hipFile 0.6.0")[0]
    titles = [line for line in newest.splitlines() if line.startswith("### ")]
    assert titles == ["### Added", "### Changed", "### Fixed", "### Known issues"]
    assert "### Changed\n\n* Changed.\n\n### Fixed" in newest
    assert "### Known issues\n\n* Known.\n\n## hipFile 0.6.0" in merged


def test_an_empty_newest_release_gets_its_first_section(assemble):
    changelog = RELEASED.replace(
        "## hipFile 0.7.0", "## (Unreleased) hipFile 0.8.0\n\n## hipFile 0.7.0"
    )
    merged = assemble.merge(changelog, [_fragment(assemble, "1-a.fixed.md", "* A.")])
    assert merged == changelog.replace(
        "## hipFile 0.7.0", "### Fixed\n\n* A.\n\n## hipFile 0.7.0"
    )


def test_a_new_section_goes_before_a_section_it_does_not_know(assemble):
    changelog = CHANGELOG.replace("### Fixed", "### Optimized")
    merged = assemble.merge(changelog, [_fragment(assemble, "1-a.fixed.md", "* A.")])
    assert "### Fixed\n\n* A.\n\n### Optimized\n\n* Fixed an old bug." in merged


def test_a_multi_line_fragment_keeps_its_lines(assemble):
    merged = assemble.merge(
        CHANGELOG,
        [_fragment(assemble, "1-a.fixed.md", "* Fixed a bug.\n  It was bad.")],
    )
    assert "* Fixed an old bug.\n* Fixed a bug.\n  It was bad.\n\n## hipFile" in merged


@pytest.mark.parametrize("ending", ["", "\n", "\n\n"])
def test_a_newest_release_at_the_end_of_the_file_keeps_the_file_ending(
    assemble, ending
):
    changelog = CHANGELOG.partition("## hipFile 0.6.0")[0].rstrip("\n") + ending
    merged = assemble.merge(changelog, [_fragment(assemble, "1-a.fixed.md", "* A.")])
    assert merged == changelog.replace("bug.", "bug.\n* A.")


def test_a_new_section_at_the_end_of_the_file(assemble):
    changelog = CHANGELOG.partition("## hipFile 0.6.0")[0].rstrip("\n") + "\n"
    merged = assemble.merge(changelog, [_fragment(assemble, "1-a.known.md", "* K.")])
    assert merged == changelog + "\n### Known issues\n\n* K.\n"


def test_headings_keep_their_trailing_whitespace(assemble):
    changelog = CHANGELOG.replace("### Added", "### Added  ").replace(
        "### Fixed", "### Fixed\t"
    )
    merged = assemble.merge(
        changelog,
        [
            _fragment(assemble, "1-a.fixed.md", "* A."),
            _fragment(assemble, "2-k.known.md", "* K."),
        ],
    )
    assert merged == changelog.replace(
        "bug.\n", "bug.\n* A.\n\n### Known issues\n\n* K.\n"
    )


def test_only_the_fragment_lines_are_added_to_a_compact_section(assemble):
    changelog = CHANGELOG.replace("### Fixed\n\n", "### Fixed\n").replace(
        "thing.\n\n### Fixed", "thing.\n### Fixed"
    )
    merged = assemble.merge(changelog, [_fragment(assemble, "1-a.added.md", "* A.")])
    assert merged == changelog.replace("old thing.\n", "old thing.\n* A.\n\n")


@pytest.mark.parametrize("gap", ["", "\n"])
def test_an_empty_section_gets_blank_lines_around_its_entries(assemble, gap):
    changelog = CHANGELOG.replace(
        "### Fixed\n\n* Fixed an old bug.\n", f"### Fixed\n{gap}### Removed\n"
    )
    merged = assemble.merge(changelog, [_fragment(assemble, "1-a.fixed.md", "* A.")])
    assert merged == changelog.replace(f"### Fixed\n{gap}", "### Fixed\n\n* A.\n\n")


def test_merging_nothing_leaves_the_changelog_alone(assemble):
    assert assemble.merge(CHANGELOG, []) == CHANGELOG


# ---------------------------------------------------------------------------
# read_fragments()
# ---------------------------------------------------------------------------


def test_fragments_are_read_in_file_name_order_without_the_readme(assemble, tmp_path):
    _commit(
        _repo(tmp_path),
        {
            Path("changelog.d/2-b.added.md"): "* B.\n",
            Path("changelog.d/1-a.fixed.md"): "\n* A.\n\n",
            Path("changelog.d/README.md"): "How to write a fragment.\n",
        },
        "fragments",
    )
    fragments = assemble.read_fragments(tmp_path)
    assert [(f.path.name, f.section, f.text) for f in fragments] == [
        ("1-a.fixed.md", "Fixed", "* A."),
        ("2-b.added.md", "Added", "* B."),
    ]


def test_a_missing_fragment_directory_has_no_fragments(assemble, tmp_path):
    assert not assemble.read_fragments(tmp_path)


@pytest.mark.parametrize(
    "name, text, message",
    [
        ("1-a.resolved.md", "* A.\n", "1-a.resolved.md: name a fragment"),
        ("1-a.added.txt", "* A.\n", "1-a.added.txt: name a fragment"),
        ("1-a.added.md", "", "must start with a bullet"),
        ("1-a.added.md", "A.\n", "must start with a bullet"),
        ("1-a.added.md", "- A.\n", "must start with a bullet"),
        ("1-a.added.md", "* A.\n### Added\n* B.\n", "can't contain a heading"),
        ("1-a.added.md", "* A.\n# B\n", "can't contain a heading"),
        ("1-a.added.md", "* A.\n   ###### B\n", "can't contain a heading"),
        ("1-a.added.md", "* A.\n#\n", "can't contain a heading"),
        ("1-a.added.md", "* A.\n##\tB\n", "can't contain a heading"),
        ("1-a.added.md", "* A.\n  B\n  ---\n", "can't contain a heading"),
        ("1-a.added.md", "* A.\n  B\n  ==\n", "can't contain a heading"),
        ("1-a.added.md", "* A.\n  ```\n  code\n", "opened with ``` isn't closed"),
        ("1-a.added.md", "* ```bash\n  code\n", "opened with ``` isn't closed"),
        ("1-a.added.md", "* A.\n  ~~~\n  ```\n", "opened with ~~~ isn't closed"),
        ("1-a.added.md", "* A.\n  ````\n  ```\n", "opened with ```` isn't closed"),
        ("1-a.added.md", "* A.\n  ```\n  ``` x\n", "opened with ``` isn't closed"),
        ("1-a.added.md", "* A.\n```\n## B\n```\n", "indented under its bullet"),
        ("1-a.added.md", "* A.\n~~~\n  B\n  ~~~\n", "indented under its bullet"),
        ("1-a.added.md", "* A.\n  ```\n## B\n  ```\n", "indented under its bullet"),
        ("1-a.added.md", "* A.\n  ```\n  B\n```\n", "indented under its bullet"),
    ],
)
def test_a_bad_fragment_is_an_error(assemble, tmp_path, name, text, message):
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / name).write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        assemble.read_fragments(tmp_path)


@pytest.mark.parametrize(
    "text",
    [
        "* Fixed a bug.\n#11919 has the details.\n",
        "* Fixed `#include` lines.\n  #pragma once\n",
        "* A.\n    # Four spaces of indentation make this code, not a heading.\n",
        "* A.\n  ```bash\n  # A comment, not a heading.\n  ---\n  ```\n",
        "* ```\n  # x\n  ```\n",
        "* A.\n\n  ```\n  a\n\n  b\n  ```\n",
        "* A.\n  ~~~\n  ```\n  ~~~\n",
        "* A.\n  ```\n  ~~~\n  `````\n",
        "* Use ```code``` inline.\n  ```not a fence``` either.\n",
        "* A.\n  B - C\n  = D\n",
    ],
)
def test_a_fragment_without_headings_or_open_code_blocks_is_read(
    assemble, tmp_path, text
):
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "1-a.added.md").write_text(text, encoding="utf-8")
    assert [f.text for f in assemble.read_fragments(tmp_path)] == [text.strip()]


def test_a_fragment_that_is_not_utf8_is_an_error(assemble, tmp_path):
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "1-a.added.md").write_bytes(b"* A \xff byte.\n")
    with pytest.raises(ValueError, match="UTF-8"):
        assemble.read_fragments(tmp_path)


def test_a_symlinked_fragment_is_an_error(assemble, tmp_path):
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "1-a.added.md").symlink_to("../CHANGELOG.md")
    with pytest.raises(ValueError, match="1-a.added.md: a fragment must be a regular"):
        assemble.read_fragments(tmp_path)


def test_a_directory_in_the_fragment_directory_is_an_error(assemble, tmp_path):
    (tmp_path / "changelog.d" / "1-a.added.md").mkdir(parents=True)
    with pytest.raises(ValueError, match="1-a.added.md: a fragment must be a regular"):
        assemble.read_fragments(tmp_path)


# ---------------------------------------------------------------------------
# in_merge_order()
# ---------------------------------------------------------------------------


def _merge_ordered_names(assemble, repo):
    fragments = assemble.in_merge_order(repo, assemble.read_fragments(repo))
    return [fragment.path.name for fragment in fragments]


def test_fragments_are_sorted_in_the_order_commits_added_them(assemble, tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/9999-b.added.md"): "* B.\n"}, "merge #9999")
    _commit(repo, {Path("changelog.d/10000-a.added.md"): "* A.\n"}, "merge #10000")
    assert _merge_ordered_names(assemble, repo) == [
        "9999-b.added.md",
        "10000-a.added.md",
    ]


def test_editing_a_fragment_keeps_its_merge_order(assemble, tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/2-b.added.md"): "* B.\n"}, "merge #2")
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "merge #1")
    _commit(repo, {Path("changelog.d/2-b.added.md"): "* B, reworded.\n"}, "merge #3")
    assert _merge_ordered_names(assemble, repo) == ["2-b.added.md", "1-a.added.md"]


def test_a_reused_name_takes_the_merge_order_of_its_newest_addition(assemble, tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "merge #1")
    _git(repo, "rm", "-q", "changelog.d/1-a.added.md")
    _git(repo, "commit", "-m", "fold")
    _commit(repo, {Path("changelog.d/2-b.added.md"): "* B.\n"}, "merge #2")
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A again.\n"}, "merge #3")
    assert _merge_ordered_names(assemble, repo) == ["2-b.added.md", "1-a.added.md"]


def test_a_fragment_that_is_not_committed_comes_last(assemble, tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/2-b.added.md"): "* B.\n"}, "merge #2")
    (repo / "changelog.d" / "1-a.added.md").write_text("* A.\n", encoding="utf-8")
    assert _merge_ordered_names(assemble, repo) == ["2-b.added.md", "1-a.added.md"]


def test_a_fragment_that_is_not_committed_comes_after_a_reused_name(assemble, tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/3-a.added.md"): "* A.\n"}, "merge #3")
    _git(repo, "rm", "-q", "changelog.d/3-a.added.md")
    _git(repo, "commit", "-m", "fold")
    _commit(repo, {Path("changelog.d/2-b.added.md"): "* B.\n"}, "merge #2")
    _commit(repo, {Path("changelog.d/3-a.added.md"): "* A again.\n"}, "merge #4")
    (repo / "changelog.d" / "1-c.added.md").write_text("* C.\n", encoding="utf-8")
    assert _merge_ordered_names(assemble, repo) == [
        "2-b.added.md",
        "3-a.added.md",
        "1-c.added.md",
    ]


def test_the_merge_order_ignores_commits_outside_the_first_parent_line(
    assemble, tmp_path
):
    repo = _repo(tmp_path)
    _git(repo, "switch", "-q", "-c", "topic")
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "topic work")
    _git(repo, "switch", "-q", "develop")
    _commit(repo, {Path("changelog.d/2-b.added.md"): "* B.\n"}, "merge #2")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge topic", "topic")
    assert _merge_ordered_names(assemble, repo) == ["2-b.added.md", "1-a.added.md"]


def test_a_non_ascii_fragment_name_keeps_its_merge_order(assemble, tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/2-café.added.md"): "* First.\n"}, "merge #2")
    _commit(repo, {Path("changelog.d/1-b.added.md"): "* Second.\n"}, "merge #1")
    assert _merge_ordered_names(assemble, repo) == [
        "2-café.added.md",
        "1-b.added.md",
    ]


def test_a_non_utf8_fragment_name_keeps_its_merge_order(assemble, tmp_path):
    repo = _repo(tmp_path)
    name = os.fsdecode(b"2-caf\xe9.added.md")
    _commit(repo, {Path("changelog.d") / name: "* First.\n"}, "merge #2")
    _commit(repo, {Path("changelog.d/1-b.added.md"): "* Second.\n"}, "merge #1")
    assert _merge_ordered_names(assemble, repo) == [name, "1-b.added.md"]


def test_the_merge_order_in_a_subdirectory_of_the_repository(assemble, tmp_path):
    repo = _repo(tmp_path)
    project = Path("projects/hipfile")
    _commit(repo, {project / "CHANGELOG.md": CHANGELOG}, "project")
    _commit(repo, {project / "changelog.d/2-b.added.md": "* B.\n"}, "merge #2")
    _commit(repo, {Path("changelog.d/0-x.added.md"): "* X.\n"}, "other project")
    _commit(repo, {project / "changelog.d/1-a.added.md": "* A.\n"}, "merge #1")
    assert _merge_ordered_names(assemble, repo / project) == [
        "2-b.added.md",
        "1-a.added.md",
    ]


def test_a_shallow_clone_is_an_error(assemble, tmp_path):
    repo = _repo(tmp_path / "full")
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "merge #1")
    _commit(repo, {Path("changelog.d/2-b.added.md"): "* B.\n"}, "merge #2")
    _git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", "shallow")
    shallow = tmp_path / "shallow"
    with pytest.raises(ValueError, match="shallow"):
        assemble.in_merge_order(shallow, assemble.read_fragments(shallow))


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------


def test_main_folds_the_fragments_in_merge_order_and_deletes_them(assemble, tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/README.md"): "How to.\n"}, "docs")
    _commit(repo, {Path("changelog.d/9999-b.fixed.md"): "* B.\n"}, "merge #9999")
    _commit(repo, {Path("changelog.d/10000-a.fixed.md"): "* A.\n"}, "merge #10000")
    _commit(repo, {Path("changelog.d/5-c.removed.md"): "* C.\n"}, "merge #5")

    assert assemble.main(["--root", str(repo)]) == 0
    changelog = _changelog(repo)
    assert "* Fixed an old bug.\n* B.\n* A.\n\n### Removed\n\n* C.\n\n## hipFile" in (
        changelog
    )
    assert _fragment_names(repo) == ["README.md"]


def test_main_with_no_fragments_leaves_a_released_changelog_alone(
    assemble, tmp_path, capsys
):
    repo = _repo(tmp_path, RELEASED)
    (repo / "changelog.d").mkdir()
    assert assemble.main(["--root", str(repo)]) == 0
    assert _changelog(repo) == RELEASED
    assert "No changelog fragments" in capsys.readouterr().out


def test_main_leaves_everything_alone_when_a_fragment_is_bad(
    assemble, tmp_path, capsys
):
    repo = _repo(tmp_path)
    _commit(
        repo,
        {
            Path("changelog.d/1-a.added.md"): "* A.\n",
            Path("changelog.d/2-b.resolved.md"): "* B.\n",
        },
        "merge #2",
    )
    assert assemble.main(["--root", str(repo)]) == 1
    assert _changelog(repo) == CHANGELOG
    assert _fragment_names(repo) == ["1-a.added.md", "2-b.resolved.md"]
    assert "2-b.resolved.md" in capsys.readouterr().err


def test_main_leaves_everything_alone_when_the_newest_release_shipped(
    assemble, tmp_path, capsys
):
    repo = _repo(tmp_path, RELEASED)
    _commit(
        repo,
        {
            Path("changelog.d/1-a.added.md"): "* A.\n",
            Path("include/hipfile.h"): _header("0.8.0"),
        },
        "merge #1",
    )
    assert assemble.main(["--root", str(repo)]) == 1
    assert _changelog(repo) == RELEASED
    assert _fragment_names(repo) == ["1-a.added.md"]
    assert "There's no release to add entries to" in capsys.readouterr().err


def test_main_folds_into_a_release_ready_release(assemble, tmp_path):
    repo = _repo(tmp_path, RELEASED)
    _commit(repo, {Path("changelog.d/1-a.fixed.md"): "* A.\n"}, "merge #1")
    assert assemble.main(["--root", str(repo)]) == 0
    assert _changelog(repo) == RELEASED.replace("old bug.\n", "old bug.\n* A.\n")


def test_main_check_changes_nothing(assemble, tmp_path, capsys):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "merge #1")
    assert assemble.main(["--root", str(repo), "--check"]) == 0
    assert _changelog(repo) == CHANGELOG
    assert _fragment_names(repo) == ["1-a.added.md"]
    assert "1 changelog fragment(s) can be folded" in capsys.readouterr().out


def test_main_check_does_not_need_history(assemble, tmp_path):
    (tmp_path / "changelog.d").mkdir()
    _write_project(tmp_path)
    (tmp_path / "changelog.d" / "1-a.added.md").write_text("* A.\n", encoding="utf-8")
    assert assemble.main(["--root", str(tmp_path), "--check"]) == 0


@pytest.mark.parametrize(
    "changelog, name, version",
    [(CHANGELOG, "1-a.resolved.md", "0.7.0"), (RELEASED, "1-a.added.md", "0.8.0")],
)
def test_main_check_fails_when_the_fragments_cannot_be_folded(
    assemble, tmp_path, changelog, name, version
):
    (tmp_path / "changelog.d").mkdir()
    _write_project(tmp_path, changelog, version)
    (tmp_path / "changelog.d" / name).write_text("* A.\n", encoding="utf-8")
    assert assemble.main(["--root", str(tmp_path), "--check"]) == 1
    assert _changelog(tmp_path) == changelog


def test_main_reports_a_git_failure_without_a_traceback(
    assemble, tmp_path, capsys, monkeypatch
):
    # Stop git from finding a repository above tmp_path.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    (tmp_path / "changelog.d").mkdir()
    _write_project(tmp_path)
    (tmp_path / "changelog.d" / "1-a.added.md").write_text("* A.\n", encoding="utf-8")
    assert assemble.main(["--root", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    # Python 3.15 stopped quoting the command in CalledProcessError's message.
    assert err.startswith("error: Command ")
    assert "['git', " in err
    assert "not a git repository" in err
    assert _changelog(tmp_path) == CHANGELOG


@pytest.mark.parametrize("check", [[], ["--check"]])
def test_main_reports_a_missing_changelog_without_a_traceback(
    assemble, tmp_path, capsys, check
):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "merge #1")
    (repo / "CHANGELOG.md").unlink()
    assert assemble.main(["--root", str(repo), *check]) == 1
    assert "No such file or directory" in capsys.readouterr().err
    assert _fragment_names(repo) == ["1-a.added.md"]


def test_main_reports_a_failed_delete_without_a_traceback(
    assemble, tmp_path, capsys, monkeypatch
):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "merge #1")

    def fail_unlink(path, missing_ok=False):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    assert assemble.main(["--root", str(repo)]) == 1
    assert "Permission denied" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# stray_entries() and --verify
# ---------------------------------------------------------------------------


def _fold_on_branch(assemble, repo, branch):
    """Fold develop's fragments on a new branch, and go back to develop."""
    _git(repo, "switch", "-q", "-c", branch)
    assert assemble.main(["--root", str(repo)]) == 0
    _git(repo, "commit", "-q", "-a", "-m", "fold")
    _git(repo, "switch", "-q", "develop")


def _merge(repo, branch, method):
    """Merge ``branch`` into develop the way GitHub's merge ``method`` does."""
    if method == "squash":
        _git(repo, "merge", "-q", "--squash", branch)
        _git(repo, "commit", "-q", "-m", "docs(hipfile): Fold changelog fragments")
    elif method == "merge":
        _git(repo, "merge", "-q", "--no-ff", "-m", "Merge pull request #1", branch)
    else:
        _git(repo, "cherry-pick", branch)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


MERGE_METHODS = ["squash", "merge", "rebase"]


@pytest.mark.parametrize("method", MERGE_METHODS)
def test_a_fresh_fold_has_no_stray_entries(assemble, tmp_path, capsys, method):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n  More.\n"}, "merge #1")
    _commit(repo, {Path("changelog.d/2-k.known.md"): "* K.\n"}, "merge #2")
    _fold_on_branch(assemble, repo, "bot")
    commit = _merge(repo, "bot", method)
    assert not assemble.stray_entries(repo, commit)
    assert assemble.main(["--root", str(repo), "--verify", commit]) == 0
    assert "added only the entries" in capsys.readouterr().out


@pytest.mark.parametrize("method", MERGE_METHODS)
def test_a_fragment_deleted_after_the_fold_is_a_stray_entry(
    assemble, tmp_path, capsys, method
):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "merge #1")
    _commit(repo, {Path("changelog.d/2-w.fixed.md"): "* W.\n  More W.\n"}, "merge #2")
    _fold_on_branch(assemble, repo, "bot")
    _git(repo, "revert", "--no-edit", "HEAD")
    commit = _merge(repo, "bot", method)

    assert "* W." in _changelog(repo)
    assert assemble.stray_entries(repo, commit) == ["* W.", "  More W."]
    assert assemble.main(["--root", str(repo), "--verify", commit]) == 1
    err = capsys.readouterr().err
    assert "deleted no fragment that holds them" in err
    assert "* W.\n  More W.\n" in err


def test_verify_and_check_cannot_be_combined(assemble, tmp_path, capsys):
    with pytest.raises(SystemExit):
        assemble.main(["--root", str(tmp_path), "--check", "--verify", "HEAD"])
    assert "not allowed with" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# header_version() and check_changelog()
# ---------------------------------------------------------------------------


def test_the_header_version_comes_from_the_version_macros(assemble, tmp_path):
    _write_project(tmp_path, version="1.12.3")
    assert assemble.header_version(tmp_path) == (1, 12, 3)


@pytest.mark.parametrize(
    "header",
    [
        "#define HIPFILE_VERSION_MAJOR 0\n#define HIPFILE_VERSION_MINOR 7\n",
        "#define HIPFILE_VERSION_MAJOR 0\n#define HIPFILE_VERSION_MINOR 7\n"
        "#define HIPFILE_VERSION_PATCH x\n",
        "#define HIPFILE_VERSION_MAJOR 0\n#define HIPFILE_VERSION_MINOR 7\n"
        "// #define HIPFILE_VERSION_PATCH 0\n",
    ],
)
def test_a_header_without_a_numeric_version_is_an_error(assemble, tmp_path, header):
    (tmp_path / "include").mkdir()
    (tmp_path / "include" / "hipfile.h").write_text(header, encoding="utf-8")
    with pytest.raises(ValueError, match="HIPFILE_VERSION_PATCH isn't defined"):
        assemble.header_version(tmp_path)


@pytest.mark.parametrize(
    "heading",
    [
        "## (Unreleased) hipFile 0.7.0",
        "## (Unreleased) hipFile 0.7.0 ",
        "## hipFile 0.7.0 for ROCm 10.3.0",
        "## hipFile 0.7.0",
    ],
)
def test_a_newest_release_for_the_header_version_is_accepted(assemble, heading):
    changelog = CHANGELOG.replace("## (Unreleased) hipFile 0.7.0", heading)
    assemble.check_changelog(changelog, (0, 7, 0))


@pytest.mark.parametrize(
    "heading, version",
    [
        ("## (Unreleased) hipFile 0.8.0", (0, 7, 0)),
        ("## (Unreleased) hipFile 0.10.0", (0, 9, 0)),
        ("## hipFile 0.8.0 for ROCm 10.4.0", (0, 7, 0)),
    ],
)
def test_a_newest_release_ahead_of_the_header_is_an_error(assemble, heading, version):
    changelog = CHANGELOG.replace("## (Unreleased) hipFile 0.7.0", heading)
    with pytest.raises(ValueError) as error:
        assemble.check_changelog(changelog, version)
    assert "has to be for the version in include/hipfile.h" in str(error.value)


@pytest.mark.parametrize(
    "heading, version",
    [
        ("## (Unreleased) hipFile 0.7.0", (0, 8, 0)),
        ("## (Unreleased) hipFile 0.7.0", (0, 7, 1)),
        ("## (Unreleased) hipFile 0.9.0", (0, 10, 0)),
        ("## (Unreleased) hipFile 0.7.0 for ROCm 10.3.0", (1, 0, 0)),
    ],
)
def test_an_unreleased_release_behind_the_header_is_an_error(
    assemble, heading, version
):
    changelog = CHANGELOG.replace("## (Unreleased) hipFile 0.7.0", heading)
    wanted = "## (Unreleased) hipFile " + ".".join(str(part) for part in version)
    with pytest.raises(ValueError) as error:
        assemble.check_changelog(changelog, version)
    assert f"Change its heading to '{wanted}'." in str(error.value)


def test_a_shipped_release_behind_the_header_is_an_error(assemble):
    with pytest.raises(ValueError) as error:
        assemble.check_changelog(RELEASED, (0, 8, 0))
    assert str(error.value) == (
        "CHANGELOG.md: the newest release, '## hipFile 0.7.0', is for hipFile "
        "0.7.0, but include/hipfile.h sets version 0.8.0. There's no release to "
        "add entries to. Add '## (Unreleased) hipFile 0.8.0' above it, which "
        "the release workflow that starts the next version does."
    )


def test_an_unreleased_heading_without_a_version_is_an_error(assemble):
    changelog = CHANGELOG.replace(" hipFile 0.7.0", "", 1)
    with pytest.raises(ValueError, match="has to name its version"):
        assemble.check_changelog(changelog, (0, 7, 0))


def test_a_changelog_without_releases_is_an_error(assemble):
    with pytest.raises(ValueError, match="has no release. Add a '## \\(Unreleased\\)"):
        assemble.check_changelog("# Changelog for hipFile\n", (0, 7, 0))


def test_main_check_without_fragments_checks_the_changelog(assemble, tmp_path, capsys):
    _write_project(tmp_path, RELEASED, "0.8.0")
    assert assemble.main(["--root", str(tmp_path), "--check"]) == 1
    assert "There's no release to add entries to" in capsys.readouterr().err

    _write_project(tmp_path)
    assert assemble.main(["--root", str(tmp_path), "--check"]) == 0
    assert "0 changelog fragment(s) can be folded" in capsys.readouterr().out


def test_main_check_fails_when_the_header_is_ahead(assemble, tmp_path, capsys):
    _write_project(tmp_path, version="0.8.0")
    assert assemble.main(["--root", str(tmp_path), "--check"]) == 1
    assert "sets version 0.8.0. Change its heading" in capsys.readouterr().err


def test_main_does_not_fold_when_the_header_is_ahead(assemble, tmp_path, capsys):
    repo = _repo(tmp_path)
    _commit(
        repo,
        {
            Path("changelog.d/1-a.added.md"): "* A.\n",
            Path("include/hipfile.h"): _header("0.8.0"),
        },
        "merge #1",
    )
    assert assemble.main(["--root", str(repo)]) == 1
    assert _changelog(repo) == CHANGELOG
    assert _fragment_names(repo) == ["1-a.added.md"]
    assert "sets version 0.8.0. Change its heading" in capsys.readouterr().err


@pytest.mark.parametrize("check", [[], ["--check"]])
def test_main_reports_a_missing_header_without_a_traceback(
    assemble, tmp_path, capsys, check
):
    repo = _repo(tmp_path)
    _commit(repo, {Path("changelog.d/1-a.added.md"): "* A.\n"}, "merge #1")
    (repo / "include" / "hipfile.h").unlink()
    assert assemble.main(["--root", str(repo), *check]) == 1
    assert "hipfile.h" in capsys.readouterr().err
    assert _changelog(repo) == CHANGELOG


# ---------------------------------------------------------------------------
# new_entries() and --check-entries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "head",
    [
        # An edit to an entry.
        CHANGELOG.replace("an old bug.", "an old bug in hipFileRead()."),
        # A move to another section.
        CHANGELOG.replace("* Fixed an old bug.\n", "").replace(
            "old thing.\n", "old thing.\n* Fixed an old bug.\n"
        ),
        # A removal, as after a stray entry from a fold.
        CHANGELOG.replace("* Fixed an old bug.\n", ""),
        # More lines in an entry.
        CHANGELOG.replace("an old bug.\n", "an old bug.\n  More about it.\n"),
        # An entry added to a release that shipped.
        CHANGELOG.replace("shipped thing.\n", "shipped thing.\n* Forgotten.\n"),
        # A release cut, with an empty next release.
        CHANGELOG.replace("(Unreleased) hipFile 0.7.0", "hipFile 0.7.0").replace(
            "## hipFile 0.7.0", "## (Unreleased) hipFile 0.8.0\n\n## hipFile 0.7.0"
        ),
        # A release cut with no next release yet.
        RELEASED,
        # A newest release that doesn't name its version.
        CHANGELOG.replace(" hipFile 0.7.0", "", 1).replace("bug.\n", "bug.\n* New.\n"),
    ],
)
def test_changes_that_add_no_entries(assemble, head):
    assert not assemble.new_entries(CHANGELOG, head)


def test_a_new_entry_is_reported(assemble):
    head = CHANGELOG.replace("bug.\n", "bug.\n* A new bug.\n  More.\n")
    assert assemble.new_entries(CHANGELOG, head) == ["* A new bug."]


def test_an_entry_in_a_new_release_is_reported(assemble):
    head = RELEASED.replace(
        "## hipFile 0.7.0",
        "## (Unreleased) hipFile 0.8.0\n\n* New.\n\n## hipFile 0.7.0",
    )
    assert assemble.new_entries(RELEASED, head) == ["* New."]


def test_entries_are_reported_when_there_was_no_changelog(assemble):
    assert assemble.new_entries("", CHANGELOG) == [
        "* Added an old thing.",
        "* Fixed an old bug.",
    ]


def test_an_edit_and_a_new_entry_are_both_reported(assemble):
    head = CHANGELOG.replace("an old bug.\n", "an old bug!\n* New.\n")
    assert assemble.new_entries(CHANGELOG, head) == ["* Fixed an old bug!", "* New."]


def test_a_duplicated_entry_is_reported(assemble):
    head = CHANGELOG.replace("bug.\n", "bug.\n* Fixed an old bug.\n")
    assert assemble.new_entries(CHANGELOG, head) == ["* Fixed an old bug."]


def test_main_check_entries_fails_for_a_direct_edit(assemble, tmp_path, capsys):
    repo = _repo(tmp_path)
    (repo / "CHANGELOG.md").write_text(
        CHANGELOG.replace("bug.\n", "bug.\n* New.\n"), encoding="utf-8"
    )
    assert assemble.main(["--root", str(repo), "--check-entries", "HEAD"]) == 1
    err = capsys.readouterr().err
    assert "Put each in a fragment in changelog.d/ instead" in err
    assert err.endswith("These are the entries:\n* New.\n")


def test_main_check_entries_passes_for_a_fold_like_change(assemble, tmp_path, capsys):
    repo = _repo(tmp_path)
    (repo / "CHANGELOG.md").write_text(
        CHANGELOG.replace("old bug.", "old, old bug."), encoding="utf-8"
    )
    assert assemble.main(["--root", str(repo), "--check-entries", "HEAD"]) == 0
    assert "has no new entries" in capsys.readouterr().out


def test_main_check_entries_without_a_base_changelog(assemble, tmp_path):
    repo = _repo(tmp_path)
    _git(repo, "rm", "-q", "CHANGELOG.md")
    _git(repo, "commit", "-q", "-m", "no changelog")
    (repo / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    assert assemble.main(["--root", str(repo), "--check-entries", "HEAD"]) == 1


def test_main_check_entries_reports_a_bad_base_without_a_traceback(
    assemble, tmp_path, capsys
):
    repo = _repo(tmp_path)
    assert assemble.main(["--root", str(repo), "--check-entries", "nope"]) == 1
    assert capsys.readouterr().err.startswith("error: Command")


def test_a_new_entry_in_a_release_ready_release_is_reported(assemble):
    head = RELEASED.replace("bug.\n", "bug.\n* New.\n")
    assert assemble.new_entries(RELEASED, head) == ["* New."]
