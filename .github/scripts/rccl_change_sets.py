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

    `therock` marks a rule whose checks run in TheRock Multi-Arch CI. That
    workflow runs on every PR, and TheRock picks what to build and test from the
    diff, so the tests check instead that .github/skip-ci-config.toml does not
    skip TheRock for the rule's paths.
    """

    name: str
    workflow: str
    branches: tuple[str, ...]
    patterns: tuple[str, ...]
    therock: bool = False


COVERAGE_RULES = (
    # TheRock builds test/host in RCCL's BUILD_TESTS=ON build and runs the
    # packaged host binaries in its rccl-host job, on a CPU runner.
    CoverageRule(
        name="host-only unit tests",
        workflow=".github/workflows/therock-multi-arch-ci.yml",
        branches=("develop",),
        patterns=(
            "projects/rccl/test/host/*",
            # CTest categories of rccl-UnitTestsHostAll. Only the in-tree build of
            # test/host reads them. The GPU suites' test_categories*.yaml do not
            # match.
            "projects/rccl/test/test_categories_host_all.yaml",
        ),
        therock=True,
    ),
    # Runs the test_runner unit tests (tests/). Its configs are run by external
    # CI, e.g. math-ci precheckin runs ci-precheckin.json.
    CoverageRule(
        name="test runner",
        workflow=".github/workflows/rccl-host-unit-tests.yml",
        branches=("develop",),
        patterns=("projects/rccl/tools/scripts/test_runner/*",),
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
