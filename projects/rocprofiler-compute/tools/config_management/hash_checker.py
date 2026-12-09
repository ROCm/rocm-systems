#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Pre-commit hook: check that the metric descriptions were synced after the last edit.

.config_hashes.json holds the MD5 hash of each metric library, metric view and metric
description file, and sync_metric_config.py writes it. A changed, new or removed file
means that someone edited it without running the sync.
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HASH_FILE = Path(__file__).resolve().parent / ".config_hashes.json"
# The files that the sync reads or writes.
HASHED_FILES = (
    "src/rocprof_compute_soc/metric_library/*/*.yaml",
    "src/rocprof_compute_soc/metric_views/*/*.yaml",
    "tools/config_management/metric_descriptions/*.yaml",
    "docs/data/metrics/*.yaml",
)


def file_hashes(project_root: Path) -> Dict[str, str]:
    """Return the MD5 hash of each hashed file, by its path in the project."""
    return {
        path.relative_to(project_root).as_posix(): hashlib.md5(
            path.read_bytes()
        ).hexdigest()
        for pattern in HASHED_FILES
        for path in sorted(project_root.glob(pattern))
    }


def main() -> int:
    """Return 1 and list the files whose hash differs from .config_hashes.json."""
    expected = json.loads(HASH_FILE.read_text(encoding="utf-8"))
    actual = file_hashes(PROJECT_ROOT)
    changed = sorted(
        path
        for path in expected.keys() | actual.keys()
        if expected.get(path) != actual.get(path)
    )
    if not changed:
        return 0
    print("These metric files changed without a sync:")
    for path in changed:
        print(f"  {path}")
    print(
        "Run python3 tools/config_management/sync_metric_config.py and stage the "
        "files it changes."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
