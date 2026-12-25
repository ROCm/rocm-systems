# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AMDSMI_TEST_GFX picks the gtest exclude filter in detect_asic_filter.sh.

The detection that runs without AMDSMI_TEST_GFX reads the KFD topology, then amd-smi. A fake
amd-smi on PATH stands in for a host whose first GPU is a gfx90a. It is only reached when there
is no KFD topology, as on the hosted runner these tests run on, so the cases that need it are
skipped on a host with a GPU.
"""

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TESTS = ROOT / "projects" / "amdsmi" / "tests" / "amd_smi_test"
MATRIX_FILE = ROOT / ".github" / "amdsmi-ci" / "ci_matrix.json"
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")

# Every architecture a runner carries an lstt-<gfx> label for, and so every one the CI may route to
# (the gfx targets of .github/amdsmi-ci/ci_matrix.json are a subset).
# Each needs its own entry in amdsmitst.exclude, even when it excludes nothing.
CI_TARGETS = ["gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100", "gfx1151", "gfx1201"]


def host_has_kfd_gpu():
    if not KFD_NODES.is_dir():
        return False
    return any(
        "gfx_target_version" in (node / "properties").read_text()
        and "gfx_target_version 0\n" not in (node / "properties").read_text()
        for node in KFD_NODES.iterdir()
        if (node / "properties").is_file()
    )


needs_no_kfd = pytest.mark.skipif(
    host_has_kfd_gpu(), reason="the host's own GPU is detected before amd-smi"
)


def run_filter(tmp_path, gfx=None, detected_gfx=None, extra=""):
    """GTEST_EXCLUDE and the log after sourcing the filter.

    gfx sets AMDSMI_TEST_GFX; detected_gfx makes a fake amd-smi report that GPU first; extra is
    shell run after amdsmitst.exclude, to add a FILTER entry.
    """
    env = {k: v for k, v in os.environ.items() if k != "AMDSMI_TEST_GFX"}
    if gfx:
        env["AMDSMI_TEST_GFX"] = gfx
    if detected_gfx:
        fake = tmp_path / "bin" / "amd-smi"
        fake.parent.mkdir(exist_ok=True)
        fake.write_text(f'#!/bin/bash\necho "  TARGET_GRAPHICS_VERSION: {detected_gfx}"\n')
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        env["PATH"] = f"{fake.parent}:{env['PATH']}"
    script = f"""
        set -euo pipefail
        cd {TESTS}
        source amdsmitst.exclude
        {extra}
        source detect_asic_filter.sh
        echo "GOT=$GTEST_EXCLUDE"
        echo "ALDEBARAN=${{FILTER[aldebaran]}}"
        echo "SIENNA=${{FILTER[sienna_cichlid]}}"
        echo "GLOBAL=${{BLACKLIST_ALL_ASICS}}"
    """
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    values = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    return values, done.stderr


@pytest.mark.parametrize("gfx", CI_TARGETS)
def test_every_ci_target_has_its_own_entry(tmp_path, gfx):
    _, log = run_filter(tmp_path, gfx)
    assert "filter key" in log, (
        f"{gfx} has no FILTER entry in amdsmitst.exclude: add one, even if it excludes nothing"
    )


@pytest.mark.parametrize(
    "gfx,expected",
    [("gfx90a", "ALDEBARAN"), ("gfx1030", "SIENNA")],
)
def test_a_target_with_its_own_filter_uses_it(tmp_path, gfx, expected):
    values, _ = run_filter(tmp_path, gfx)
    assert values["GOT"] == values[expected]
    assert values["GOT"] != values["GLOBAL"]


def test_an_exclusion_keyed_by_gfx_target_version_applies(tmp_path):
    # The key style of ip-discovery GPUs: gfx1100 is gfx_target_version 110000.
    values, log = run_filter(tmp_path, "gfx1100", extra='FILTER[110000]="Suite.Case:"')
    assert "Suite.Case" in values["GOT"]
    assert "filter key 110000" in log


@pytest.mark.parametrize("gfx", ["gfx1100", "gfx1151", "gfx1201", "gfx950"])
def test_a_target_with_no_known_exclusions_excludes_only_the_global_list(tmp_path, gfx):
    values, log = run_filter(tmp_path, gfx)
    assert values["GOT"] == values["GLOBAL"]
    assert "no FILTER entry" not in log


@needs_no_kfd
def test_the_target_overrides_the_gpu_that_detection_finds_first(tmp_path):
    # A host whose first GPU is a gfx90a, running a job for gfx1100.
    values, log = run_filter(tmp_path, "gfx1100", detected_gfx="gfx90a")
    assert values["GOT"] != values["ALDEBARAN"]
    assert values["GOT"] == values["GLOBAL"]
    assert "overrides the detected ASIC (aldebaran)" in log


@needs_no_kfd
def test_a_target_without_a_filter_entry_ignores_the_detected_gpu(tmp_path):
    values, log = run_filter(tmp_path, "gfx1099", detected_gfx="gfx90a")
    assert values["GOT"] == values["GLOBAL"]
    assert "no FILTER entry, using the global list" in log


@needs_no_kfd
def test_without_the_variable_the_first_detected_gpu_decides(tmp_path):
    values, log = run_filter(tmp_path, detected_gfx="gfx90a")
    assert values["GOT"] == values["ALDEBARAN"]
    assert "overrides" not in log


def test_the_ci_matrix_only_routes_to_targets_with_an_entry():
    targets = set(json.loads(MATRIX_FILE.read_text())["gfx_targets"])
    assert targets, "no gfx targets in ci_matrix.json"
    assert targets <= set(CI_TARGETS), f"add a FILTER entry and list these: {targets - set(CI_TARGETS)}"
