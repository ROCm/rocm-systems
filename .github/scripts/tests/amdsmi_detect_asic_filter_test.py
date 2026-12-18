# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AMDSMI_TEST_GFX picks the gtest exclude filter in detect_asic_filter.sh."""

import os
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[3] / "projects" / "amdsmi" / "tests" / "amd_smi_test"


def exclude_for(gfx):
    """GTEST_EXCLUDE after sourcing the filter with AMDSMI_TEST_GFX=gfx, and the expected values."""
    script = f"""
        cd {TESTS}
        source amdsmitst.exclude
        source detect_asic_filter.sh 2>/dev/null
        echo "GOT=$GTEST_EXCLUDE"
        echo "ALDEBARAN=${{FILTER[aldebaran]}}"
        echo "SIENNA=${{FILTER[sienna_cichlid]}}"
        echo "GLOBAL=${{BLACKLIST_ALL_ASICS}}"
    """
    env = {**os.environ, "AMDSMI_TEST_GFX": gfx}
    out = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=True
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


@pytest.mark.parametrize(
    "gfx,expected",
    [("gfx90a", "ALDEBARAN"), ("gfx1030", "SIENNA")],
)
def test_a_target_with_its_own_filter_uses_it(gfx, expected):
    values = exclude_for(gfx)
    assert values["GOT"] == values[expected]
    assert values["GOT"] != values["GLOBAL"]


@pytest.mark.parametrize("gfx", ["gfx1100", "gfx1151", "gfx1201", "gfx950"])
def test_a_target_without_a_filter_uses_the_global_blacklist(gfx):
    values = exclude_for(gfx)
    assert values["GOT"] == values["GLOBAL"]
