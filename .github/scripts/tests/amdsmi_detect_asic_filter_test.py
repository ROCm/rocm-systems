# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AMDSMI_TEST_GFX picks the gtest exclude filter in detect_asic_filter.sh."""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TESTS = ROOT / "projects" / "amdsmi" / "tests" / "amd_smi_test"
WORKFLOW = ROOT / ".github" / "workflows" / "amdsmi-build.yml"

# Every architecture a runner carries an lstt-<gfx> label for, and so every one the CI may route to.
# Each needs its own entry in amdsmitst.exclude, even when it excludes nothing.
CI_TARGETS = ["gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100", "gfx1151", "gfx1201"]


def run_filter(gfx):
    """GTEST_EXCLUDE and the script's log after sourcing the filter with AMDSMI_TEST_GFX=gfx."""
    script = f"""
        cd {TESTS}
        source amdsmitst.exclude
        source detect_asic_filter.sh
        echo "GOT=$GTEST_EXCLUDE"
        echo "ALDEBARAN=${{FILTER[aldebaran]}}"
        echo "SIENNA=${{FILTER[sienna_cichlid]}}"
        echo "GLOBAL=${{BLACKLIST_ALL_ASICS}}"
    """
    env = {**os.environ, "AMDSMI_TEST_GFX": gfx}
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
    values = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    return values, done.stderr


@pytest.mark.parametrize(
    "gfx,expected",
    [("gfx90a", "ALDEBARAN"), ("gfx1030", "SIENNA")],
)
def test_a_target_with_its_own_filter_uses_it(gfx, expected):
    values, _ = run_filter(gfx)
    assert values["GOT"] == values[expected]
    assert values["GOT"] != values["GLOBAL"]


@pytest.mark.parametrize("gfx", CI_TARGETS)
def test_every_ci_target_has_its_own_entry(gfx):
    _, log = run_filter(gfx)
    assert "using device-specific blacklist" in log, (
        f"{gfx} has no FILTER entry in amdsmitst.exclude: add one, even if it excludes nothing"
    )


@pytest.mark.parametrize("gfx", ["gfx1100", "gfx1151", "gfx1201", "gfx950"])
def test_a_target_with_no_known_exclusions_excludes_only_the_global_list(gfx):
    values, _ = run_filter(gfx)
    assert values["GOT"] == values["GLOBAL"]


def test_the_workflow_only_routes_to_targets_with_an_entry():
    targets = set(re.findall(r"\bgfx:\s*(gfx[0-9a-f]+)", WORKFLOW.read_text()))
    assert targets, "no gfx targets found in the workflow matrix"
    assert targets <= set(CI_TARGETS), f"add a FILTER entry and list these: {targets - set(CI_TARGETS)}"
