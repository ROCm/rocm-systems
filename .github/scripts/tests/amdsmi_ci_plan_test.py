# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for amdsmi_ci_plan.py and the matrix file it reads."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
MATRIX_FILE = SCRIPTS.parent / "amdsmi-ci" / "ci_matrix.json"
spec = importlib.util.spec_from_file_location("amdsmi_ci_plan", SCRIPTS / "amdsmi_ci_plan.py")
ci_plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci_plan)

MATRIX = json.loads(MATRIX_FILE.read_text())
ALL_DISTROS = list(MATRIX["distros"])


def run(event="pull_request", labels=(), **kwargs):
    return ci_plan.plan(MATRIX, event, list(labels), **kwargs)


def pairs(result):
    return {(job["os"], job["gfx"]) for job in result["jobs"]}


def gfx_of(result):
    return {job["gfx"] for job in result["jobs"]}


def test_a_pull_request_runs_every_distro_once_on_the_default_targets():
    result = run()
    assert gfx_of(result) == {"gfx90a", "gfx1151"}
    assert sorted(job["os"] for job in result["jobs"]) == sorted(ALL_DISTROS)


def test_a_push_to_develop_plans_the_same_as_a_pull_request():
    assert pairs(run(event="push")) == pairs(run())


def test_a_gfx_label_adds_that_target_on_its_label_distros():
    result = run(labels=["ci:amdsmi-gfx1100"])
    assert pairs(result) - pairs(run()) == {("AlmaLinux8", "gfx1100")}


def test_a_label_for_a_default_target_adds_nothing():
    assert pairs(run(labels=["ci:amdsmi-gfx90a"])) == pairs(run())


def test_exactly_drops_the_default_targets():
    result = run(labels=["ci:amdsmi-exactly", "ci:amdsmi-gfx1201"])
    assert pairs(result) == {("Debian13", "gfx1201")}


def test_exactly_without_a_gfx_label_plans_nothing():
    result = run(labels=["ci:amdsmi-exactly"])
    assert result["jobs"] == [] and result["reason"]


def test_full_matrix_runs_every_distro_on_every_target():
    result = run(labels=["ci:amdsmi-full-matrix"])
    assert gfx_of(result) == set(MATRIX["gfx_targets"])
    assert len(result["jobs"]) == len(ALL_DISTROS) * len(MATRIX["gfx_targets"])


def test_skip_plans_nothing():
    result = run(labels=["ci:skip", "ci:amdsmi-gfx1100"])
    assert result["jobs"] == [] and "ci:skip" in result["reason"]


def test_a_label_that_is_not_a_ci_label_plans_nothing():
    result = run(labels=["project: amdsmi"], label_event="project: amdsmi")
    assert result["jobs"] == [] and "does not change CI" in result["reason"]


def test_a_ci_label_event_plans_the_jobs():
    result = run(labels=["ci:amdsmi-gfx908"], label_event="ci:amdsmi-gfx908")
    assert ("Ubuntu20", "gfx908") in pairs(result)


def test_an_unknown_gfx_label_is_ignored():
    assert pairs(run(labels=["ci:amdsmi-gfx999"])) == pairs(run())


def test_dispatch_without_inputs_plans_the_defaults():
    assert pairs(run(event="workflow_dispatch")) == pairs(run())


def test_dispatch_runs_only_the_requested_targets():
    result = run(event="workflow_dispatch", dispatch_gfx="gfx908, gfx1030")
    assert pairs(result) == {("Ubuntu20", "gfx908"), ("RHEL10", "gfx1030")}


def test_dispatch_full_shape_runs_every_distro_on_the_requested_targets():
    result = run(event="workflow_dispatch", dispatch_gfx="gfx908", dispatch_shape="full")
    assert pairs(result) == {(name, "gfx908") for name in ALL_DISTROS}


def test_dispatch_with_an_unknown_target_fails():
    with pytest.raises(ValueError, match="gfx999"):
        run(event="workflow_dispatch", dispatch_gfx="gfx999")


def test_a_shared_label_target_needs_the_shared_runner_label():
    result = run(labels=["ci:amdsmi-gfx1100"], runner_type="lstt_ci_runners")
    shared = {job["gfx"]: job["shared_label"] for job in result["jobs"]}
    assert shared["gfx90a"] == "lstt_ci_runners"
    assert shared["gfx1151"] == "lstt_ci_runners"
    assert shared["gfx1100"] == "lstt-ci-runner"


def test_without_a_runner_type_the_shared_label_falls_back():
    assert {job["shared_label"] for job in run()["jobs"]} == {"lstt-ci-runner"}


def test_a_job_carries_what_the_workflow_reads():
    job = next(j for j in run()["jobs"] if j["os"] == "Debian12")
    assert {"os", "gfx", "shared_label", "package_format", "arch_suffix", "image"} <= set(job)


# The matrix file itself.
def test_every_distro_runs_on_a_pull_request():
    covered = {n for t in MATRIX["gfx_targets"].values() for n in t["presubmit_distros"]}
    assert covered == set(ALL_DISTROS)


def test_targets_only_name_known_distros():
    for gfx, target in MATRIX["gfx_targets"].items():
        for key in ("presubmit_distros", "label_distros"):
            assert set(target[key]) <= set(ALL_DISTROS), f"{gfx} {key}"


def test_every_target_can_be_selected_by_a_label():
    for gfx, target in MATRIX["gfx_targets"].items():
        assert target["label_distros"], f"{gfx} has no label_distros"


# The script as the workflow runs it: environment in, GitHub outputs out.
def run_script(tmp_path, **env):
    out = tmp_path / "output"
    summary = tmp_path / "summary"
    full_env = {k: v for k, v in os.environ.items() if k not in env}
    full_env.update(env, GITHUB_OUTPUT=str(out), GITHUB_STEP_SUMMARY=str(summary))
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "amdsmi_ci_plan.py")], env=full_env, capture_output=True, text=True
    )
    return done, out.read_text() if out.exists() else "", summary.read_text() if summary.exists() else ""


def test_the_script_writes_the_matrix_and_has_jobs(tmp_path):
    done, out, summary = run_script(
        tmp_path, EVENT_NAME="pull_request", PR_LABELS='["ci:amdsmi-gfx1100", "project: amdsmi"]'
    )
    assert done.returncode == 0, done.stderr
    outputs = dict(line.split("=", 1) for line in out.splitlines())
    assert outputs["has_jobs"] == "true"
    assert {"os": "AlmaLinux8", "gfx": "gfx1100"}.items() <= {
        k: v for j in json.loads(outputs["matrix"])["include"] for k, v in j.items() if j["gfx"] == "gfx1100"
    }.items()
    assert "gfx1100" in summary


def test_the_script_plans_nothing_for_an_unrelated_label(tmp_path):
    done, out, summary = run_script(
        tmp_path,
        EVENT_NAME="pull_request",
        PR_LABELS='["project: amdsmi"]',
        LABEL_EVENT_NAME="project: amdsmi",
    )
    assert done.returncode == 0, done.stderr
    outputs = dict(line.split("=", 1) for line in out.splitlines())
    assert outputs["has_jobs"] == "false" and json.loads(outputs["matrix"]) == {"include": []}
    assert "does not change CI" in summary


def test_the_script_fails_on_an_unknown_dispatch_target(tmp_path):
    done, _, _ = run_script(tmp_path, EVENT_NAME="workflow_dispatch", DISPATCH_GFX="gfx999")
    assert done.returncode == 1 and "::error::" in done.stdout


# The label script creates the labels the plan reads.
def test_every_label_the_plan_reads_has_a_label_to_create():
    spec = importlib.util.spec_from_file_location(
        "configure_amdsmi_ci_labels", SCRIPTS / "configure_amdsmi_ci_labels.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    names = {label.name for label in script.labels()}
    assert {ci_plan.FULL_MATRIX_LABEL, ci_plan.EXACTLY_LABEL} <= names
    assert {ci_plan.LABEL_PREFIX + gfx for gfx in MATRIX["gfx_targets"]} <= names
    assert all(len(label.description) <= 100 for label in script.labels())  # GitHub's limit
