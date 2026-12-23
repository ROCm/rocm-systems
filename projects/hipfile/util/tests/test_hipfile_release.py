# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Tests for hipfile-release.py, which takes hipFile from one release to the next."""

# Test functions are self-documenting by name; docstrings add noise.
# pylint: disable=missing-function-docstring

import subprocess

import pytest

# Like CHANGELOG.md, the changelog has a note above its first release, which
# nothing changes.
IN_DEVELOPMENT = """\
# Changelog for hipFile

Recent changes may not be listed here. See [`changelog.d`](changelog.d/README.md).

## (Unreleased) hipFile 0.7.0

### Added

* Added a thing.

### Fixed

* Fixed a bug.
  With more detail.

## hipFile 0.6.0 for ROCm 10.2.0

### Added

* Added a shipped thing.
"""

READY = IN_DEVELOPMENT.replace(
    "(Unreleased) hipFile 0.7.0", "hipFile 0.7.0 for ROCm 10.3.0"
)

PYPROJECT = """\
[project]
name = "hipfile"
version = "0.7.0.dev0"
requires-python = ">=3.10"
"""

PYTHON_CHANGELOG = """\
# Changelog

All notable changes to the hipFile Python bindings will be documented in this file.

## [0.7.0.dev0]

### Changed

- Something.
"""

BRANCH = "release/therock-10.3"


def _header(version):
    major, minor, patch = version.split(".")
    return (
        "#pragma once\n\n"
        f"#define HIPFILE_VERSION_MAJOR {major}\n"
        f"#define HIPFILE_VERSION_MINOR {minor}\n"
        f"#define HIPFILE_VERSION_PATCH {patch}\n"
    )


class Project:
    """A git repository laid out like hipFile's directory."""

    def __init__(self, path, changelog=IN_DEVELOPMENT, version="0.7.0"):
        self.path = path
        self.git("init", "-q", "-b", "develop")
        for key, value in (
            ("user.email", "hipfile-ci@example.com"),
            ("user.name", "hipFile CI"),
            ("commit.gpgsign", "false"),
        ):
            self.git("config", key, value)
        self.commit(
            "base",
            {
                "CHANGELOG.md": changelog,
                "include/hipfile.h": _header(version),
                "python/pyproject.toml": PYPROJECT,
                "python/CHANGELOG.md": PYTHON_CHANGELOG,
                "changelog.d/README.md": "How to write a fragment.\n",
            },
        )

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.path, check=True, capture_output=True, text=True
        ).stdout

    def commit(self, message, files=None):
        for name, text in (files or {}).items():
            target = self.path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)

    def read(self, name):
        return (self.path / name).read_text(encoding="utf-8")

    def fragments(self):
        return sorted(p.name for p in (self.path / "changelog.d").iterdir())


def _run(release, project, *args):
    return release.main(["--root", str(project.path), *args])


def _ready(release, project, rocm="10.3.0"):
    assert _run(release, project, "ready", "--rocm-version", rocm) == 0
    project.commit("ready")


def _fold(release, project):
    """Fold the fragments the way the bot does."""
    assert release.assemble.main(["--root", str(project.path)]) == 0
    project.commit("fold")


def _start(release, project, *args):
    return _run(
        release,
        project,
        "start",
        "--release-ref",
        BRANCH,
        "--next-version",
        "0.8.0",
        *args,
    )


@pytest.fixture(name="project")
def project_fixture(tmp_path):
    return Project(tmp_path)


# ---------------------------------------------------------------------------
# ready
# ---------------------------------------------------------------------------


def test_ready_renames_the_release_and_folds_the_fragments(release, project, capsys):
    project.commit("merge #2", {"changelog.d/2-b.fixed.md": "* B.\n"})
    project.commit("merge #1", {"changelog.d/1-a.fixed.md": "* A.\n"})
    assert _run(release, project, "ready", "--rocm-version", "10.3.0") == 0
    assert project.read("CHANGELOG.md") == READY.replace(
        "With more detail.\n", "With more detail.\n* B.\n* A.\n"
    )
    assert project.fragments() == ["README.md"]
    assert "is now `## hipFile 0.7.0 for ROCm 10.3.0`" in capsys.readouterr().out


def test_ready_can_run_again(release, project, capsys):
    _ready(release, project)
    assert _run(release, project, "ready", "--rocm-version", "10.3.0") == 0
    assert project.read("CHANGELOG.md") == READY
    assert "is already ready for release" in capsys.readouterr().out

    project.commit("merge #3", {"changelog.d/3-c.added.md": "* C.\n"})
    assert _run(release, project, "ready", "--rocm-version", "10.3.0") == 0
    assert project.read("CHANGELOG.md") == READY.replace(
        "a thing.\n", "a thing.\n* C.\n"
    )


def test_ready_can_change_the_rocm_version(release, project):
    _ready(release, project)
    assert _run(release, project, "ready", "--rocm-version", "10.4.0") == 0
    assert project.read("CHANGELOG.md") == READY.replace("10.3.0", "10.4.0")


def test_ready_writes_a_report(release, project, tmp_path):
    report = tmp_path / "report.md"
    args = ["--report", str(report), "ready", "--rocm-version", "10.3.0"]
    assert _run(release, project, *args) == 0
    assert report.read_text(encoding="utf-8").startswith("Marks hipFile 0.7.0 ready")


@pytest.mark.parametrize("rocm", ["10", "10.3.0-rc1", "ten"])
def test_ready_rejects_a_bad_rocm_version(release, project, capsys, rocm):
    assert _run(release, project, "ready", "--rocm-version", rocm) == 1
    assert "isn't a ROCm version" in capsys.readouterr().err
    assert project.read("CHANGELOG.md") == IN_DEVELOPMENT


def test_ready_needs_the_changelog_and_header_to_agree(release, project, capsys):
    project.commit("bump", {"include/hipfile.h": _header("0.8.0")})
    assert _run(release, project, "ready", "--rocm-version", "10.3.0") == 1
    assert "sets version 0.8.0" in capsys.readouterr().err
    assert project.read("CHANGELOG.md") == IN_DEVELOPMENT


# ---------------------------------------------------------------------------
# start
# ---------------------------------------------------------------------------


def _snap(project):
    project.git("branch", BRANCH)


def test_start_bumps_the_versions(release, project, capsys):
    _ready(release, project)
    _snap(project)
    capsys.readouterr()
    assert _start(release, project) == 0
    assert project.read("CHANGELOG.md") == READY.replace(
        "## hipFile 0.7.0", "## (Unreleased) hipFile 0.8.0\n\n## hipFile 0.7.0"
    )
    assert project.read("include/hipfile.h") == _header("0.8.0")
    assert project.read("python/pyproject.toml") == PYPROJECT.replace(
        "0.7.0.dev0", "0.8.0.dev0"
    )
    assert project.read("python/CHANGELOG.md") == PYTHON_CHANGELOG.replace(
        "## [0.7.0.dev0]", "## [0.8.0.dev0]\n\n## [0.7.0.dev0]"
    )
    out = capsys.readouterr().out
    assert out.startswith("Starts hipFile 0.8.0 on develop")
    assert "###" not in out


@pytest.mark.parametrize(
    "version", ["0.8.0.dev3", "0.8.0", "0.8.0rc1", "0.8.0b2.post1.dev0"]
)
def test_start_takes_the_python_version(release, project, version):
    _ready(release, project)
    _snap(project)
    assert _start(release, project, "--python-version", version) == 0
    assert f'version = "{version}"' in project.read("python/pyproject.toml")
    assert f"## [{version}]" in project.read("python/CHANGELOG.md")


def test_start_moves_entries_merged_after_the_snap(release, project, capsys):
    _ready(release, project)
    _snap(project)
    late = "* Late fix.\n  #11919 has the details.\n"
    project.commit("merge #9", {"changelog.d/9-late.fixed.md": late})
    _fold(release, project)
    assert _start(release, project) == 0
    assert project.read("CHANGELOG.md") == READY.replace(
        "## hipFile 0.7.0",
        "## (Unreleased) hipFile 0.8.0\n\n### Fixed\n\n" + late + "\n## hipFile 0.7.0",
    )
    out = capsys.readouterr().out
    assert "### Entries moved to the next version" in out
    assert late.strip() in out


def test_start_moves_an_entry_with_a_code_block_whole(release, project):
    _ready(release, project)
    _snap(project)
    late = "* Late fix.\n\n  ```bash\n  # A comment, not a heading.\n  make\n  ```\n"
    project.commit("merge #9", {"changelog.d/9-late.fixed.md": late})
    _fold(release, project)
    assert _start(release, project) == 0
    assert project.read("CHANGELOG.md") == READY.replace(
        "## hipFile 0.7.0",
        "## (Unreleased) hipFile 0.8.0\n\n### Fixed\n\n" + late + "\n## hipFile 0.7.0",
    )


def test_start_drops_a_section_that_moving_entries_empties(release, project):
    _ready(release, project)
    _snap(project)
    project.commit("merge #9", {"changelog.d/9-late.known.md": "* Known.\n"})
    _fold(release, project)
    assert _start(release, project) == 0
    assert project.read("CHANGELOG.md") == READY.replace(
        "## hipFile 0.7.0",
        "## (Unreleased) hipFile 0.8.0\n\n### Known issues\n\n* Known.\n\n"
        "## hipFile 0.7.0",
    )


def test_start_leaves_fragments_merged_after_the_snap(release, project):
    _ready(release, project)
    _snap(project)
    project.commit("merge #9", {"changelog.d/9-late.fixed.md": "* Late.\n"})
    assert _start(release, project) == 0
    assert project.fragments() == ["9-late.fixed.md", "README.md"]
    assert "Late" not in project.read("CHANGELOG.md")


def test_start_folds_fragments_the_branch_has_unfolded(release, project, capsys):
    _ready(release, project)
    project.commit("merge #5", {"changelog.d/5-shipped.added.md": "* Shipped.\n"})
    _snap(project)
    assert _start(release, project) == 0
    changelog = project.read("CHANGELOG.md")
    assert changelog == READY.replace("a thing.\n", "a thing.\n* Shipped.\n").replace(
        "## hipFile 0.7.0", "## (Unreleased) hipFile 0.8.0\n\n## hipFile 0.7.0"
    )
    assert project.fragments() == ["README.md"]
    out = capsys.readouterr().out
    assert f"### Entries that `{BRANCH}` has only as fragments" in out
    assert "cherry-pick" not in out
    assert "* Shipped." in out


def test_start_moves_an_entry_added_to_an_unfolded_fragment_after_the_snap(
    release, project, capsys
):
    _ready(release, project)
    project.commit("merge #5", {"changelog.d/5-shipped.added.md": "* Shipped.\n"})
    _snap(project)
    late = "* Let hipFileBatchIOSubmit() take more operations.\n"
    project.commit("edit #5", {"changelog.d/5-shipped.added.md": "* Shipped.\n" + late})
    capsys.readouterr()
    assert _start(release, project) == 0
    assert project.read("CHANGELOG.md") == READY.replace(
        "a thing.\n", "a thing.\n* Shipped.\n"
    ).replace(
        "## hipFile 0.7.0",
        "## (Unreleased) hipFile 0.8.0\n\n### Added\n\n" + late + "\n## hipFile 0.7.0",
    )
    assert project.fragments() == ["README.md"]
    out = capsys.readouterr().out
    assert "### Entries moved to the next version" in out
    assert "### Entries to check by hand" not in out
    moved, unfolded = out.split(f"### Entries that `{BRANCH}` has only as fragments")
    assert "* Shipped." not in moved
    assert "* Shipped." in unfolded
    assert late.strip() not in unfolded
    assert late.strip() in moved


def test_start_keeps_an_unfolded_fragment_reworded_after_the_snap(
    release, project, capsys
):
    _ready(release, project)
    project.commit("merge #5", {"changelog.d/5-shipped.added.md": "* Shipped.\n"})
    _snap(project)
    project.commit(
        "edit #5", {"changelog.d/5-shipped.added.md": "* Shipped, reworded.\n"}
    )
    capsys.readouterr()
    assert _start(release, project) == 0
    assert "a thing.\n* Shipped, reworded.\n\n### Fixed" in project.read("CHANGELOG.md")
    assert project.fragments() == ["README.md"]
    out = capsys.readouterr().out
    assert "### Entries moved" not in out
    assert "### Entries to check by hand" in out
    assert "  > * Shipped.\n" in out


def test_start_keeps_entries_the_branch_has_as_fragments(release, project, capsys):
    _ready(release, project)
    project.commit("merge #5", {"changelog.d/5-shipped.added.md": "* Shipped.\n"})
    _snap(project)
    _fold(release, project)
    assert _start(release, project) == 0
    assert "a thing.\n* Shipped.\n\n### Fixed" in project.read("CHANGELOG.md")
    out = capsys.readouterr().out
    assert f"### Entries that `{BRANCH}` has only as fragments" in out
    assert "### Entries moved" not in out


def test_start_keeps_an_entry_reworded_after_the_snap(release, project, capsys):
    _ready(release, project)
    _snap(project)
    reworded = READY.replace("* Fixed a bug.", "* Fixed a bug in the fallback path.")
    project.commit("reword", {"CHANGELOG.md": reworded})
    capsys.readouterr()
    assert _start(release, project) == 0
    assert project.read("CHANGELOG.md") == reworded.replace(
        "## hipFile 0.7.0", "## (Unreleased) hipFile 0.8.0\n\n## hipFile 0.7.0"
    )
    out = capsys.readouterr().out
    assert "### Entries to check by hand" in out
    assert "### Entries moved" not in out
    assert (
        "* Fixed a bug in the fallback path.\n  With more detail.\n\n"
        f"  On `{BRANCH}`:\n\n  > * Fixed a bug.\n  >   With more detail.\n"
    ) in out


def test_start_pairs_each_reworded_entry_with_its_original(release, project, capsys):
    other = "* Fixed hipFileRead() returning the wrong size.\n"
    project.commit("merge #4", {"changelog.d/4-read.fixed.md": other})
    _ready(release, project)
    _snap(project)
    reworded = (
        project.read("CHANGELOG.md")
        .replace("* Fixed a bug.", "* Fixed a bug in the fallback path.")
        .replace(other, "* Fixed `hipFileRead()` so it returns the right size.\n")
    )
    project.commit("reword", {"CHANGELOG.md": reworded})
    capsys.readouterr()
    assert _start(release, project) == 0
    out = capsys.readouterr().out
    assert "### Entries moved" not in out
    assert "path.\n  With more detail.\n\n  On" in out
    assert "  > * Fixed a bug.\n" in out
    assert "right size.\n\n  On" in out
    assert "  > * Fixed hipFileRead() returning the wrong size.\n" in out


def test_start_keeps_a_reworded_entry_the_branch_has_as_a_fragment(
    release, project, capsys
):
    _ready(release, project)
    project.commit("merge #5", {"changelog.d/5-shipped.added.md": "* Shipped.\n"})
    _snap(project)
    _fold(release, project)
    reworded = project.read("CHANGELOG.md").replace(
        "* Shipped.", "* Shipped, reworded."
    )
    project.commit("reword", {"CHANGELOG.md": reworded})
    capsys.readouterr()
    assert _start(release, project) == 0
    assert "a thing.\n* Shipped, reworded.\n\n### Fixed" in project.read("CHANGELOG.md")
    out = capsys.readouterr().out
    assert "### Entries to check by hand" in out
    assert "  > * Shipped.\n" in out


def test_start_moves_a_new_entry_unlike_any_on_the_branch(release, project, capsys):
    _ready(release, project)
    _snap(project)
    late = "* Stopped hipFileWrite() from hanging when the disk is full.\n"
    project.commit("merge #9", {"changelog.d/9-late.fixed.md": late})
    _fold(release, project)
    capsys.readouterr()
    assert _start(release, project) == 0
    assert project.read("CHANGELOG.md").startswith(
        READY[: READY.index("## hipFile 0.7.0")]
        + "## (Unreleased) hipFile 0.8.0\n\n### Fixed\n\n"
        + late
    )
    out = capsys.readouterr().out
    assert "### Entries moved to the next version" in out
    assert "### Entries to check by hand" not in out


def test_start_leaves_entries_in_other_sections_for_a_person(release, project, capsys):
    _ready(release, project)
    _snap(project)
    changelog = READY.replace(
        "## hipFile 0.6.0", "### Optimized\n\n* Faster.\n\n## hipFile 0.6.0"
    )
    project.commit("hand edit", {"CHANGELOG.md": changelog})
    assert _start(release, project) == 0
    assert "### Optimized\n\n* Faster.\n\n## hipFile 0.6.0" in project.read(
        "CHANGELOG.md"
    )
    out = capsys.readouterr().out
    assert "### Entries to check by hand" in out
    assert "* Faster." in out


def test_start_warns_when_the_snap_came_before_the_release_was_ready(
    release, project, capsys
):
    _snap(project)
    _ready(release, project)
    assert _start(release, project) == 0
    out = capsys.readouterr().out
    assert "### Warnings" in out
    assert f"`{BRANCH}` keeps that heading" in out
    assert "cherry-pick" not in out


def test_start_needs_the_release_to_be_ready(release, project, capsys):
    _snap(project)
    assert _start(release, project) == 1
    assert "Pass --rocm-version to mark it ready now" in capsys.readouterr().err
    assert project.read("include/hipfile.h") == _header("0.7.0")


def test_start_marks_the_release_ready_when_given_the_rocm_version(
    release, project, capsys
):
    _snap(project)
    assert _start(release, project, "--rocm-version", "10.3.0") == 0
    assert project.read("CHANGELOG.md") == READY.replace(
        "## hipFile 0.7.0", "## (Unreleased) hipFile 0.8.0\n\n## hipFile 0.7.0"
    )
    assert project.read("include/hipfile.h") == _header("0.8.0")
    out = capsys.readouterr().out
    assert "It also marks hipFile 0.7.0 ready for release" in out
    assert "### Warnings" in out
    assert f"`{BRANCH}` keeps that heading" in out


def test_start_rejects_a_bad_rocm_version(release, project, capsys):
    _snap(project)
    assert _start(release, project, "--rocm-version", "ten") == 1
    assert "isn't a ROCm version" in capsys.readouterr().err
    assert project.read("include/hipfile.h") == _header("0.7.0")


@pytest.mark.parametrize(
    "args, message",
    [
        (["--next-version", "0.7.0"], "has to be later than 0.7.0"),
        (["--next-version", "0.6.9"], "has to be later than 0.7.0"),
        (["--next-version", "1.0.0"], "Pass --allow-major"),
        (["--next-version", "0.8"], "isn't a version such as 0.8.0"),
        (
            ["--next-version", "0.8.0", "--python-version", "0.9.0.dev0"],
            "has to start with the next version, 0.8.0",
        ),
        (
            ["--next-version", "0.8.0", "--python-version", "0.8.1"],
            "has to start with the next version, 0.8.0",
        ),
    ],
)
def test_start_rejects_a_bad_next_version(release, project, capsys, args, message):
    _ready(release, project)
    _snap(project)
    assert _run(release, project, "start", "--release-ref", BRANCH, *args) == 1
    assert message in capsys.readouterr().err
    assert project.read("CHANGELOG.md") == READY


@pytest.mark.parametrize(
    "version",
    [
        "next",
        "0.8.0.devbanana",
        "0.8.0+",
        "0.8.0+local",
        "0.8.0-dev0",
        "0.8.0.dev01",
        "0.8.01",
        "0.8.0.0",
        "1!0.8.0",
    ],
)
def test_start_rejects_a_bad_python_version(release, project, capsys, version):
    _ready(release, project)
    _snap(project)
    assert _start(release, project, "--python-version", version) == 1
    assert "isn't a Python package version" in capsys.readouterr().err
    assert project.read("CHANGELOG.md") == READY
    assert project.read("python/pyproject.toml") == PYPROJECT


def test_start_allows_a_major_version_when_asked(release, project):
    _ready(release, project)
    _snap(project)
    args = [
        "start",
        "--release-ref",
        BRANCH,
        "--next-version",
        "1.0.0",
        "--allow-major",
    ]
    assert _run(release, project, *args) == 0
    assert project.read("include/hipfile.h") == _header("1.0.0")


def test_start_needs_the_release_branch_for_this_release(release, project, capsys):
    _ready(release, project)
    project.git("switch", "-q", "-c", BRANCH)
    project.commit("old", {"include/hipfile.h": _header("0.6.0")})
    project.git("switch", "-q", "develop")
    assert _start(release, project) == 1
    assert f"{BRANCH} is for hipFile 0.6.0, not 0.7.0" in capsys.readouterr().err


def test_start_reports_a_missing_release_branch(release, project, capsys):
    _ready(release, project)
    assert _start(release, project) == 1
    assert capsys.readouterr().err.startswith("error: Command")
    assert project.read("include/hipfile.h") == _header("0.7.0")


# ---------------------------------------------------------------------------
# Version files
# ---------------------------------------------------------------------------


def test_set_header_version_keeps_the_layout(release):
    header = "#define HIPFILE_VERSION_MAJOR  0\n#define HIPFILE_VERSION_MINOR\t7 \n"
    header += "#define HIPFILE_VERSION_PATCH 0\n// HIPFILE_VERSION_MINOR 7\n"
    assert release.set_header_version(header, (1, 12, 3)) == (
        "#define HIPFILE_VERSION_MAJOR  1\n#define HIPFILE_VERSION_MINOR\t12 \n"
        "#define HIPFILE_VERSION_PATCH 3\n// HIPFILE_VERSION_MINOR 7\n"
    )


def test_set_header_version_needs_each_macro_once(release):
    with pytest.raises(ValueError, match="HIPFILE_VERSION_PATCH isn't defined once"):
        release.set_header_version(
            _header("0.7.0") + "#define HIPFILE_VERSION_PATCH 1\n", (0, 8, 0)
        )


@pytest.mark.parametrize(
    "pyproject", ['[project]\nname = "x"\n', 'version = "1"\nversion = "2"\n']
)
def test_set_pyproject_version_needs_one_version(release, pyproject):
    with pytest.raises(ValueError, match="expected one line"):
        release.set_pyproject_version(pyproject, "0.8.0.dev0")


def test_add_python_release_to_a_changelog_without_releases(release):
    assert release.add_python_release("# Changelog\n", "0.8.0.dev0") == (
        "# Changelog\n## [0.8.0.dev0]\n\n"
    )
