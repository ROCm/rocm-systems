#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Sync the metric descriptions and write the config hashes.

Run it after you edit the metric library, a metric view or an rst in
metric_descriptions/. It rewrites the staging and docs description files of every
arch, and writes .config_hashes.json for the hash-check pre-commit hook.
"""

import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS_DIR), str(TOOLS_DIR.parent / "src")]

from config_management.hash_checker import HASH_FILE, PROJECT_ROOT, file_hashes
from config_management.metric_description_manager import (
    DOCS_DIR,
    STAGING_DIR,
    sync_arch,
)

from rocprof_compute_soc.metric_library.loader import METRIC_LIBRARY_PARENT_ARCH


def main() -> int:
    """Sync every arch and write the hashes."""
    for arch in sorted(METRIC_LIBRARY_PARENT_ARCH):
        sync_arch(arch, STAGING_DIR, DOCS_DIR)
    HASH_FILE.write_text(
        json.dumps(file_hashes(PROJECT_ROOT), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
