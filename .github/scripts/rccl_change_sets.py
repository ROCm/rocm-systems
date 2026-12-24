# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared path criteria for RCCL CI gating.

Facts about changed paths only: no git, argparse or GITHUB_OUTPUT.
rccl_detect_coco_changes.py decides what to do with them.

All patterns are fnmatch: `*` also spans `/`. This is not the glob dialect of a
workflow's `paths:` block, where `*` stops at `/` and `**` spans it.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from ci_utils import matches_paths

RCCL_PATTERNS = ("projects/rccl/*",)

# Subset of get_changed_projects.py's SKIPPABLE_PATH_PATTERNS, duplicated rather
# than imported because that module pulls in pydantic.
DOC_PATTERNS = (
    "*.md",
    "*.rst",
    "projects/*/docs/*",
)


@dataclass(frozen=True)
class CoverageRule:
    """Paths that `workflow` already checks on PRs to `branches`.

    tests/rccl_change_sets_test.py needs covered and look-alike examples for
    every rule. It checks `workflow`'s trigger, not whether branch protection
    requires it.
    """

    name: str
    workflow: str
    branches: tuple[str, ...]
    patterns: tuple[str, ...]


COVERAGE_RULES = (
    # Builds and runs test/host standalone. TheRock Multi-Arch CI compiles the
    # in-tree BUILD_TESTS=ON build of test/host only when a PR also changes other
    # paths: .github/skip-ci-config.toml skips TheRock CI for these patterns.
    CoverageRule(
        name="host-only unit tests",
        workflow=".github/workflows/rccl-host-unit-tests.yml",
        branches=("develop",),
        patterns=(
            "projects/rccl/test/host/*",
            # CTest categories of the micro host binaries. Only the in-tree build of
            # test/host reads them, and a parse error there is a CMake warning. The
            # GPU suites' test_categories*.yaml do not match.
            "projects/rccl/test/test_categories_micro.yaml",
            "projects/rccl/test/test_categories_micro_*.yaml",
        ),
    ),
    # Runs the test_runner unit tests (tests/). Its configs are run by external
    # CI, e.g. math-ci precheckin runs ci-precheckin.json.
    CoverageRule(
        name="test runner",
        workflow=".github/workflows/rccl-host-unit-tests.yml",
        branches=("develop",),
        patterns=("projects/rccl/tools/scripts/test_runner/*",),
    ),
    # Runs projects/rccl/ci/scripts/tests. CoCo runs none of these scripts.
    CoverageRule(
        name="CI scripts",
        workflow=".github/workflows/rccl-host-unit-tests.yml",
        branches=("develop",),
        patterns=("projects/rccl/ci/scripts/*",),
    ),
)


def is_rccl(path: str) -> bool:
    return matches_paths([path], RCCL_PATTERNS)


def is_doc(path: str) -> bool:
    return matches_paths([path], DOC_PATTERNS)


def covered_elsewhere(path: str, base_branch: str) -> bool:
    """Whether a COVERAGE_RULES workflow already checks ``path`` on ``base_branch``."""
    return any(
        base_branch in rule.branches and matches_paths([path], rule.patterns)
        for rule in COVERAGE_RULES
    )
