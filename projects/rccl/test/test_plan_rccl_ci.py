"""CI policy tests: exercise selection, dependency failures, and dispatch I/O."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci" / "scripts"))
import plan_rccl_ci as planner


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_default_nightly_suites(event):
    assert set(planner.select_suites(event)) == set(planner.SUITES)
    assert planner.families_for("auto", planner.select_suites(event)) == list(
        planner.FAMILIES
    )


@pytest.mark.parametrize("event", ["pull_request", "push", ""])
def test_presubmit_preserves_disabled_gpu_suites(event):
    assert planner.select_suites(event) == ["single-node", "rocprof"]
    assert (
        planner.runnable_suites("pull_request", "auto", "gfx950-dcgpu", "success", "")
        == []
    )


@pytest.mark.parametrize("suite", list(planner.SUITES))
def test_each_suite_is_independently_selectable(suite):
    selected = planner.select_suites("workflow_dispatch", suite)
    assert selected == [suite]
    assert planner.families_for(suite, selected) == [planner.SUITES[suite][0]]


def test_multiple_suites_select_both_families_without_duplicates():
    selection = "jax, accl-profiler,jax"
    selected = planner.select_suites("workflow_dispatch", selection)
    assert selected == ["jax", "accl-profiler"]
    assert planner.families_for(selection, selected) == list(planner.FAMILIES)


@pytest.mark.parametrize(
    "selection", ["", "unknown", "jax,", "auto,jax", "accl-profiler\nother=value"]
)
def test_invalid_selection_fails_closed(selection):
    with pytest.raises(ValueError):
        planner.select_suites("workflow_dispatch", selection)


@pytest.mark.parametrize(
    "build,artifact,expected",
    [
        ("success", "", ["accl-profiler"]),
        ("skipped", "123", ["accl-profiler"]),
        ("skipped", "", []),
        ("failure", "", []),
        ("failure", "123", []),
        ("cancelled", "123", []),
    ],
)
def test_build_dependency_and_reuse(build, artifact, expected):
    assert (
        planner.runnable_suites(
            "workflow_dispatch", "accl-profiler", "gfx950-dcgpu", build, artifact
        )
        == expected
    )


@pytest.mark.parametrize("event", ["push", "pull_request"])
@pytest.mark.parametrize(
    "files,expected",
    [
        (["projects/rccl/src/foo.cc"], True),
        ([".github/workflows/therock-rccl-ci-linux.yml"], True),
        (["projects/hip/foo.cc"], False),
        ([], False),
    ],
)
def test_change_gate(monkeypatch, event, files, expected):
    monkeypatch.setattr(planner, "changed_files", lambda: files)
    run, scope, _ = planner.plan(
        event, "smoke", datetime(2026, 10, 3, tzinfo=timezone.utc)
    )
    assert run is expected
    assert scope == "smoke"


@pytest.mark.parametrize(
    "event,day,requested,expected",
    [
        ("schedule", 3, "smoke", "all"),
        ("schedule", 2, "smoke", "smoke"),
        ("workflow_dispatch", 3, "smoke", "smoke"),
        ("workflow_dispatch", 2, "all", "all"),
    ],
)
def test_scope_policy(monkeypatch, event, day, requested, expected):
    monkeypatch.setattr(
        planner,
        "changed_files",
        lambda: pytest.fail("Manual/nightly must not diff HEAD^"),
    )
    assert planner.plan(event, requested, datetime(2026, 10, day, tzinfo=timezone.utc))[
        :2
    ] == (True, expected)


def test_cli_outputs_reusable_workflow_plan(tmp_path):
    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            planner.__file__,
            "--event-name",
            "workflow_dispatch",
            "--test-suites",
            "jax,accl-profiler",
            "--amdgpu-family",
            "gfx950-dcgpu",
            "--build-result",
            "skipped",
            "--artifact-run-id",
            "123",
        ],
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text().split("=", 1)[1]) == ["accl-profiler"]


def test_cli_outputs_focused_build_matrix(tmp_path):
    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            planner.__file__,
            "--event-name",
            "workflow_dispatch",
            "--test-suites",
            "accl-profiler",
        ],
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values == {
        "run_linux_ci": "true",
        "test_scope": "smoke",
        "amdgpu_families": '["gfx950-dcgpu"]',
        "test_suites": "accl-profiler",
    }


def test_cli_rejects_unknown_suite_before_writing_outputs(tmp_path):
    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            planner.__file__,
            "--event-name",
            "workflow_dispatch",
            "--test-suites",
            "unknown",
        ],
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert not output.exists()


@pytest.mark.parametrize(
    "changed,expected",
    [
        (["projects/rccl/contrib/nccl_m2n/src/foo.cu"], True),
        (["projects/rccl/bindings/nccl_m2n/setup.py"], True),
        # The Python lane builds this wheel, so a change here changes the run.
        (["projects/rccl/bindings/nccl4py/nccl/core/utils.py"], True),
        # Sibling bindings the lane never builds must not trigger it.
        (["projects/rccl/bindings/ir/foo.py"], False),
        # The RCCL surface nccl_m2n compiles against or calls.
        (["projects/rccl/src/nccl.h.in"], True),
        (["projects/rccl/src/include/nccl_device.h"], True),
        (["projects/rccl/src/include/nccl_device/impl/gin__funcs.h"], True),
        (["projects/rccl/src/include/gin/gin_host.h"], True),
        (["projects/rccl/src/gin/gin_host.cc"], True),
        (["projects/rccl/src/dev_runtime.cc"], True),
        # Reached only through librccl, so they must not trigger it.
        (["projects/rccl/src/transport/net_ib.cc"], False),
        (["projects/rccl/src/device/all_reduce.h"], False),
        (["projects/rccl/src/init.cc"], False),
        (["projects/rccl/src/include/comm.h"], False),
        (["projects/rccl/ci/scripts/test_nccl_m2n.py"], True),
        ([".github/workflows/therock-rccl-test-nccl-m2n.yml"], True),
        (["projects/rccl/src/transport.cc"], False),
        ([], False),
    ],
)
def test_nccl_m2n_gates_only_pull_requests_touching_its_own_code(changed, expected):
    selected = planner.select_suites("pull_request", "auto", changed)
    assert ("nccl-m2n" in selected) is expected
    if expected:
        # A gated pull request runs what its paths gate and nothing else.
        assert selected == ["nccl-m2n"]
    else:
        assert {"single-node", "rocprof"} <= set(selected)


def test_a_scheduled_run_still_gets_every_nightly_suite():
    assert set(planner.select_suites("schedule", "auto", [])) == set(planner.SUITES)


def test_presubmit_paths_name_only_known_suites():
    assert set(planner.PRESUBMIT_PATHS) <= set(planner.SUITES)
    for name in planner.PRESUBMIT_PATHS:
        assert planner.SUITES[name][1] is True


def test_presubmit_paths_match_the_workflow_filter():
    """The planner and the trigger must agree, or a run starts and selects nothing."""
    workflow = (
        Path(__file__).resolve().parents[3] / ".github/workflows/therock-rccl-ci.yml"
    )
    filters = yaml.safe_load(workflow.read_text())[True]["pull_request"]["paths"]
    planned = {p.rstrip("/") for p in planner.PRESUBMIT_PATHS["nccl-m2n"]}
    assert {f.removesuffix("/**") for f in filters} == planned


@pytest.mark.parametrize("path", sorted(planner.PRESUBMIT_PATHS["nccl-m2n"]))
def test_every_presubmit_path_exists(path):
    """A renamed path would silently stop gating, with nothing to notice it."""
    assert (Path(__file__).resolve().parents[3] / path).exists(), path


def test_main_on_a_pull_request_plans_only_the_gated_suite(tmp_path, monkeypatch):
    """Pins the changed_files wiring that select_suites alone does not cover."""
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(
        planner, "changed_files", lambda: ["projects/rccl/src/gin/gin_host.cc"]
    )
    monkeypatch.setattr(
        sys, "argv", ["plan", "--event-name", "pull_request", "--test-suites", "auto"]
    )
    planner.main()

    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values["test_suites"] == "nccl-m2n"
    # Narrowed to what the gated path needs, so no gfx94X build or suites.
    assert values["amdgpu_families"] == '["gfx950-dcgpu"]'


def test_main_on_a_pull_request_touching_nothing_gated_keeps_the_old_policy(
    tmp_path, monkeypatch
):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(planner, "changed_files", lambda: ["projects/rccl/src/init.cc"])
    monkeypatch.setattr(
        sys, "argv", ["plan", "--event-name", "pull_request", "--test-suites", "auto"]
    )
    planner.main()

    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert "nccl-m2n" not in values["test_suites"]


@pytest.mark.parametrize(
    "changed",
    [
        # NCCL_GIN_TYPE=2 selects the proxy backend these register and back.
        "projects/rccl/src/plugin/gin.cc",
        "projects/rccl/src/plugin/gin/gin_host_proxy.cc",
        "projects/rccl/src/plugin/rma.cc",
    ],
)
def test_the_proxy_gin_plugin_layer_gates_the_lane(changed):
    assert planner.select_suites("pull_request", "auto", [changed]) == ["nccl-m2n"]


@pytest.mark.parametrize(
    "changed",
    [
        "projects/rccl/ci/scripts/plan_rccl_ci.py",
        ".github/workflows/therock-rccl-ci.yml",
    ],
)
def test_the_gate_retests_itself_when_its_own_wiring_changes(changed):
    """Without this, a change to the selection or trigger ships unexercised."""
    assert planner.select_suites("pull_request", "auto", [changed]) == ["nccl-m2n"]
