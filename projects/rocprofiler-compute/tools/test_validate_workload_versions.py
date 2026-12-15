# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for tools/validate_workload_versions.py.

Run from the project directory:
python3 -m pytest tools/test_validate_workload_versions.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import validate_workload_versions  # noqa: E402
from validate_workload_versions import (  # noqa: E402
    main,
    read_workload_versions,
    stale_workloads,
)


def write_workload(project_root: Path, name: str, version: str) -> Path:
    sysinfo_path = project_root / "tests" / "workloads" / name / "MI350" / "sysinfo.csv"
    sysinfo_path.parent.mkdir(parents=True)
    sysinfo_path.write_text(
        f"workload_path,version,gpu_arch\nworkloads/{name},{version},gfx950\n",
        encoding="utf-8",
    )
    return sysinfo_path


def test_stale_workloads_lists_other_versions_sorted():
    """stale_workloads() returns the workloads whose version differs, sorted."""
    workload_versions = {
        Path("b/sysinfo.csv"): "3.11.0",
        Path("c/sysinfo.csv"): "3.12.0",
        Path("a/sysinfo.csv"): "3",
    }

    assert stale_workloads(workload_versions, "3.12.0") == [
        Path("a/sysinfo.csv"),
        Path("b/sysinfo.csv"),
    ]


def test_read_workload_versions_reads_each_sysinfo(tmp_path):
    """read_workload_versions() reads the version of every stored workload."""
    vcopy = write_workload(tmp_path, "vcopy", "3.12.0")
    kernel = write_workload(tmp_path, "kernel", "3")

    versions = read_workload_versions(tmp_path / "tests" / "workloads")

    assert versions == {vcopy: "3.12.0", kernel: "3"}


def test_main_names_the_stale_workloads(tmp_path, monkeypatch, capsys):
    """The hook fails and names each workload that holds another version."""
    (tmp_path / "VERSION").write_text("3.12.0\n", encoding="utf-8")
    write_workload(tmp_path, "vcopy", "3.12.0")
    write_workload(tmp_path, "kernel", "3")
    monkeypatch.setattr(validate_workload_versions, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        validate_workload_versions, "WORKLOADS_DIR", tmp_path / "tests" / "workloads"
    )

    assert main() == 1
    assert capsys.readouterr().out == (
        "Set version to 3.12.0 in the sysinfo.csv of these stored workloads:\n"
        "  tests/workloads/kernel/MI350/sysinfo.csv\n"
    )
