#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Pre-commit hook: check that each stored test workload holds the version in VERSION.

Analyze warns when another version profiled a workload, so the stored workloads under
tests/workloads keep the current version in their sysinfo.csv.
"""

import csv
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKLOADS_DIR = PROJECT_ROOT / "tests" / "workloads"


def stale_workloads(workload_versions: Dict[Path, str], version: str) -> List[Path]:
    """Return the sysinfo.csv paths whose saved version is not version, sorted."""
    return sorted(
        path
        for path, saved_version in workload_versions.items()
        if saved_version != version
    )


def read_workload_versions(workloads_dir: Path) -> Dict[Path, str]:
    """Return the saved version of each workload under workloads_dir, by the path of
    its sysinfo.csv."""
    versions: Dict[Path, str] = {}
    for path in workloads_dir.rglob("sysinfo.csv"):
        with open(path, encoding="utf-8", newline="") as sysinfo_file:
            versions[path] = next(csv.DictReader(sysinfo_file))["version"]
    return versions


def main() -> int:
    version = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    stale = stale_workloads(read_workload_versions(WORKLOADS_DIR), version)
    if not stale:
        return 0
    print(f"Set version to {version} in the sysinfo.csv of these stored workloads:")
    for path in stale:
        print(f"  {path.relative_to(PROJECT_ROOT)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
