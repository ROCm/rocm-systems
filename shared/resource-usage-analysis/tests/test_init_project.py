###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""init_project.sh: the files it writes into a project, and the GPU-target
CMake variable it finds in the project's CMake files."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import TOOLS

pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")

OUT = Path("tools") / "resource-usage-analysis"

# On PATH, else next to this Python: requirements-dev.txt's shellcheck-py
# puts it in the virtualenv's bin/, which is on PATH only while the
# virtualenv is activated.
SHELLCHECK = shutil.which("shellcheck") or shutil.which(
    "shellcheck", path=os.path.dirname(sys.executable)
)


def init(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(TOOLS / "init_project.sh"), str(project), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def gpu_target_vars(project: Path, reldir: Path = OUT) -> str:
    """RUA_GPU_TARGET_CMAKE_VARS as written into the project's profile."""
    profile = (project / reldir / "profile.sh").read_text()
    m = re.search(r'^RUA_GPU_TARGET_CMAKE_VARS="([^"]*)"$', profile, re.M)
    assert m, profile
    return m.group(1)


def test_writes_a_profile_a_build_config_and_a_wrapper(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    write(project / "CMakeLists.txt", "project(proj LANGUAGES CXX HIP)\n")
    p = init(project)
    assert p.returncode == 0, p.stderr
    assert "GPU target passed as: CMAKE_HIP_ARCHITECTURES" in p.stdout
    assert gpu_target_vars(project) == "CMAKE_HIP_ARCHITECTURES"
    for f in ("resource_usage_compare.sh", "build_configs/default"):
        assert os.access(project / OUT / f, os.X_OK), f
        # As hipFile's shell scripts must start (projects/hipfile/AGENTS.md).
        assert (project / OUT / f).read_text().startswith("#!/usr/bin/env bash\n"), f
    wrapper = (project / OUT / "resource_usage_compare.sh").read_text()
    assert 'project="$(cd "$here/../.." && pwd)"' in wrapper
    # Existing files are only replaced with --force.
    p = init(project, "--target", "kernels", "--target", "more_kernels")
    assert p.returncode != 0 and "exists (pass --force to overwrite)" in p.stderr
    p = init(project, "--force", "--target", "kernels", "--target", "more_kernels")
    assert p.returncode == 0, p.stderr
    config = (project / OUT / "build_configs" / "default").read_text()
    assert "\ntargets=(kernels more_kernels)\n" in config


@pytest.mark.skipif(not SHELLCHECK, reason="needs shellcheck")
def test_the_files_it_writes_pass_shellcheck(tmp_path: Path) -> None:
    # They start every project's profile, and some projects' CI runs
    # shellcheck over their shell scripts (hipFile's, on every *.sh).
    assert SHELLCHECK
    write(tmp_path / "CMakeLists.txt", "project(proj LANGUAGES CXX HIP)\n")
    p = init(tmp_path, "--target", "kernels")
    assert p.returncode == 0, p.stderr
    files = ("profile.sh", "resource_usage_compare.sh", "build_configs/default")
    p = subprocess.run(
        [SHELLCHECK, *(str(tmp_path / OUT / f) for f in files)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stdout


def test_another_location_gets_a_wrapper_that_finds_the_project(
    tmp_path: Path,
) -> None:
    project = tmp_path / "proj"
    write(project / "CMakeLists.txt", "project(proj LANGUAGES CXX HIP)\n")
    p = init(project, "--dir", "a/b/c")
    assert p.returncode == 0, p.stderr
    assert "is not a location the tool searches" in p.stderr
    wrapper = (project / "a" / "b" / "c" / "resource_usage_compare.sh").read_text()
    assert 'project="$(cd "$here/../../.." && pwd)"' in wrapper


@pytest.mark.parametrize(
    ("cmake", "expected"),
    [
        ("set(GPU_TARGETS gfx90a)\nproject(p LANGUAGES HIP)\n", "GPU_TARGETS"),
        ("project(p LANGUAGES CXX HIP)\n", "CMAKE_HIP_ARCHITECTURES"),
        ("enable_language( HIP)\n", "CMAKE_HIP_ARCHITECTURES"),
        ("set(AMDGPU_TARGETS gfx90a)\n", "AMDGPU_TARGETS"),
        ("project(p LANGUAGES CXX)\n", "GPU_TARGETS CMAKE_HIP_ARCHITECTURES"),
    ],
)
def test_finds_the_gpu_target_variable(
    tmp_path: Path, cmake: str, expected: str
) -> None:
    write(tmp_path / "CMakeLists.txt", cmake)
    p = init(tmp_path)
    assert p.returncode == 0, p.stderr
    assert gpu_target_vars(tmp_path) == expected
    nothing_found = "found no GPU-target variable" in p.stderr
    assert nothing_found == (expected == "GPU_TARGETS CMAKE_HIP_ARCHITECTURES")


def test_paths_with_spaces_and_quotes(tmp_path: Path) -> None:
    # A space in the project's path...
    project = tmp_path / "my proj"
    write(project / "CMakeLists.txt", "project(proj LANGUAGES CXX HIP)\n")
    p = init(project)
    assert p.returncode == 0, p.stderr
    assert gpu_target_vars(project) == "CMAKE_HIP_ARCHITECTURES"
    # ...and the wrapper it gets runs the tool on it.
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    p = subprocess.run(
        [str(project / OUT / "resource_usage_compare.sh"), "--list-configs"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "RUA_HOME": str(TOOLS)},
    )
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[1:] == ["  default"]

    # Quotes in the path of a CMake file.
    project = tmp_path / "proj"
    write(project / "CMakeLists.txt", "project(proj LANGUAGES CXX)\n")
    write(
        project / "cmake" / 'it\'s "here"' / "x.cmake", "set(AMDGPU_TARGETS gfx90a)\n"
    )
    p = init(project)
    assert p.returncode == 0, p.stderr
    assert gpu_target_vars(project) == "AMDGPU_TARGETS"


def test_build_trees_and_vendored_code_are_not_searched(tmp_path: Path) -> None:
    write(tmp_path / "CMakeLists.txt", "project(proj LANGUAGES CXX HIP)\n")
    for d in ("build", "build-release", "third_party", "third-party", "external"):
        write(tmp_path / d / "CMakeLists.txt", "set(GPU_TARGETS gfx90a)\n")
    p = init(tmp_path)
    assert p.returncode == 0, p.stderr
    assert gpu_target_vars(tmp_path) == "CMAKE_HIP_ARCHITECTURES"
