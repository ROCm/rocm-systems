#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decide whether a pull request needs the RCCL host unit tests.

Emits ``rccl=true|false`` for the `changes` job in rccl-host-unit-tests.yml.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from ci_utils import get_modified_paths, matches_paths, set_github_output
from rccl_change_sets import RCCL_PATTERNS

# fnmatch patterns: `*` also spans `/`.
HOST_TEST_PATH_PATTERNS = [
    *RCCL_PATTERNS,
    ".github/workflows/rccl-host-unit-tests.yml",
    # projects/rccl/ci/scripts/tests check its suites, job and artifact names.
    ".github/workflows/therock-rccl-test-pytorch-distributed.yml",
    # The detector's own scripts are not listed: the `changes` job runs their
    # tests on every PR, and the host build does not exercise them.
]


def touches_host_tests(changed_files: Iterable[str]) -> bool:
    """Whether the host unit tests must run for this file list."""
    matched = sorted(
        f for f in changed_files if matches_paths([f], HOST_TEST_PATH_PATTERNS)
    )
    if matched:
        logging.info("Host-test paths touched (%d): %s", len(matched), matched[:10])
    return bool(matched)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Detect whether a PR needs the RCCL host unit tests."
    )
    parser.add_argument(
        "--base-ref",
        required=True,
        help="Reference to diff against, `HEAD^` for a PR merge commit.",
    )
    args = parser.parse_args(argv)

    changed_files = get_modified_paths(args.base_ref, no_renames=True)
    touched = touches_host_tests(changed_files)
    set_github_output({"rccl": "true" if touched else "false"})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
