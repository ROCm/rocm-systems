# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Integration tests for live attach/detach profiling."""

import contextlib
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

import common
import pandas as pd
import pytest

from tests.integration import common as integration_common
from tests.integration.common import (
    attach_detach_interval_msec_no_delay,
    config,
    num_kernels,
)
from utils.utils_common import find_native_artifacts

# Time the workload gets to start before the first attach
WORKLOAD_STARTUP_SECONDS = 5
PC_SAMPLING_EXTRA_STARTUP_SECONDS = 10
# A single pass set of every arch, with other counters than SINGLE_PASS_SET
OTHER_SINGLE_PASS_SET = "mem_thruput"


@pytest.fixture
def attach_workload(request):
    """Run a workload to attach to, and kill it after the test.

    With the param "shell", the workload is a shell that runs the GPU app.
    """
    # TODO: temp fix for sdk defautly disable attach/detach,
    # remove after it sets default to enable
    env = os.environ.copy()
    env["ROCP_TOOL_ATTACH"] = "1"
    command = config["app_hip_dynamic_shared"]
    if getattr(request, "param", "app") == "shell":
        # The second command keeps bash from replacing itself with the app.
        command = ["bash", "-c", f"{shlex.join(command)}; true"]
    process = subprocess.Popen(command, env=env, start_new_session=True)
    time.sleep(WORKLOAD_STARTUP_SECONDS)

    yield process

    # The process group also holds the children of the workload.
    print(f"[teardown] killing workload pid={process.pid}")
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    # Clean up any stale rocprof-attach processes to prevent interference
    # with subsequent tests.
    subprocess.run(["pkill", "-9", "-f", "rocprof-attach"], capture_output=True)


def attach_and_profile(profile_handler, process, workload_dir, options):
    """Profile process by attaching to it. Skip if attaching is not permitted."""
    code, stdout, stderr = profile_handler(
        config,
        workload_dir,
        [*options],
        check_success=False,
        capture_output=True,
        stream=True,
        roof=False,
        app_name="app_hip_dynamic_shared",
        attach_detach_para={
            "attach_pid": process.pid,
            "attach-duration-msec": attach_detach_interval_msec_no_delay,
        },
    )
    integration_common.skip_if_attach_not_permitted(stdout, stderr, workload_dir)
    return code, stdout, stderr


def check_dispatched_kernels_have_symbols(workload_dir):
    """Check that kernels ran and that each dispatched kernel has a kernel symbol."""
    artifacts = find_native_artifacts(Path(workload_dir))
    assert artifacts
    for artifact in artifacts:
        dispatches = pd.read_csv(artifact.dispatch)
        symbols = pd.read_csv(artifact.kernel_symbols)
        assert not dispatches.empty
        assert set(dispatches["kernel_id"]) <= set(symbols["kernel_id"])


def read_collected_counters(workload_dir):
    """Return the names of all counters in the workload."""
    return {
        name
        for artifact in find_native_artifacts(Path(workload_dir))
        for name in pd.read_csv(artifact.counters)["counter_name"]
    }


@pytest.mark.parametrize("attach_workload", ["app", "shell"], indirect=True)
def test_live_attach_detach_set(
    binary_handler_profile_rocprof_compute,
    attach_workload,
):
    """A second attach to the same process works like the first one."""
    # Live attachment cannot replay the workload for additional counter passes.
    options = ["--set", common.SINGLE_PASS_SET]

    for attach in ("first", "second"):
        workload_dir = common.get_output_dir(param_id=attach)

        code, _stdout, _stderr = attach_and_profile(
            binary_handler_profile_rocprof_compute,
            attach_workload,
            workload_dir,
            options,
        )

        assert code == 0
        integration_common.check_csv_files(workload_dir, 1, num_kernels)
        check_dispatched_kernels_have_symbols(workload_dir)
        if attach_workload.args[0] == "bash":
            # The kernels run in a child of the shell.
            artifacts = find_native_artifacts(Path(workload_dir))
            assert attach_workload.pid not in {artifact.pid for artifact in artifacts}
        common.clean_output_dir(config["cleanup"], workload_dir)


def test_live_reattach_with_another_set(
    binary_handler_profile_rocprof_compute,
    attach_workload,
):
    """A second attach collects its own counters, not the ones of the first."""
    counters = []
    for metric_set in (common.SINGLE_PASS_SET, OTHER_SINGLE_PASS_SET):
        workload_dir = common.get_output_dir(param_id=metric_set)
        code, _stdout, _stderr = attach_and_profile(
            binary_handler_profile_rocprof_compute,
            attach_workload,
            workload_dir,
            ["--set", metric_set],
        )

        assert code == 0
        counters.append(read_collected_counters(workload_dir))
        common.clean_output_dir(config["cleanup"], workload_dir)

    assert counters[1] - counters[0]


def test_live_reattach_with_pc_sampling_is_refused(
    binary_handler_profile_rocprof_compute,
    soc,
    attach_workload,
):
    """An attach that collected counters cannot be followed by PC sampling."""
    integration_common.skip_unsupported_pc_sampling_soc(soc, is_stochastic=True)
    first_dir = common.get_output_dir(param_id="first")
    second_dir = common.get_output_dir(param_id="second")

    code, _stdout, _stderr = attach_and_profile(
        binary_handler_profile_rocprof_compute,
        attach_workload,
        first_dir,
        ["--set", common.SINGLE_PASS_SET],
    )
    assert code == 0
    code, stdout, stderr = attach_and_profile(
        binary_handler_profile_rocprof_compute,
        attach_workload,
        second_dir,
        ["--experimental", "--pc-sampling"],
    )

    assert code != 0
    assert "If you attached to this process before" in f"{stdout}\n{stderr}"
    assert attach_workload.poll() is None
    common.clean_output_dir(config["cleanup"], first_dir)
    common.clean_output_dir(config["cleanup"], second_dir)


def test_live_attach_detach_iteration_multiplexing(
    binary_handler_profile_rocprof_compute,
    attach_workload,
):
    workload_dir = common.get_output_dir()

    code, _stdout, _stderr = attach_and_profile(
        binary_handler_profile_rocprof_compute,
        attach_workload,
        workload_dir,
        ["--iteration-multiplexing"],
    )

    assert code == 0
    integration_common.check_csv_files(workload_dir, 1, num_kernels)
    check_dispatched_kernels_have_symbols(workload_dir)
    common.clean_output_dir(config["cleanup"], workload_dir)


def test_live_attach_detach_pc_sampling(
    binary_handler_profile_rocprof_compute,
    soc,
    attach_workload,
):
    integration_common.skip_unsupported_pc_sampling_soc(soc, is_stochastic=True)
    workload_dir = common.get_output_dir()
    time.sleep(PC_SAMPLING_EXTRA_STARTUP_SECONDS)

    code, stdout, stderr = attach_and_profile(
        binary_handler_profile_rocprof_compute,
        attach_workload,
        workload_dir,
        ["--experimental", "--pc-sampling"],
    )

    integration_common.skip_if_pc_sampling_unsupported(stdout, stderr, workload_dir)
    assert code == 0
    assert list(Path(workload_dir).glob("pc_samples_pc_sampling_*.csv.gz"))
    check_dispatched_kernels_have_symbols(workload_dir)
    common.clean_output_dir(config["cleanup"], workload_dir)
