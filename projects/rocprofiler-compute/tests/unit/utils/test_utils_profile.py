# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for utils/utils_profile.py."""

import gzip
import os
import shutil
import stat
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest import mock

import pandas as pd
import pytest

import utils.utils_profile as utils_profile

FAKE_ARCH = "gfx_fake"
# Parsed sdk_config.yaml without counters
EMPTY_SDK_CONFIG = {"rocprofiler-sdk": {"counters": []}}

# Long-form rocpd counter CSV header used by the run_prof tests.
COUNTER_CSV_HEADER = (
    "PID,Dispatch_ID,Kernel_Name,Grid_Size,Workgroup_Size,LDS_Per_Workgroup,"
    "Start_Timestamp,End_Timestamp,Kernel_ID,Counter_Name,Counter_Value\n"
)

# Verbatim rocprofiler-sdk warning from a CI runner with outdated CP firmware.
OUTDATED_FIRMWARE_WARNING = (
    "Agent 2 (gfx942) has CP firmware version 180 which is below minimum "
    "required version 186. Reason: CP firmware below version 186 can cause "
    "device resets and VM Page Faults on MI3XX devices."
)

# Trailing (message, exit, exit_code) calls run_prof makes on each failure it
# diagnoses. The duplicate-ROCm hint is printed before the generic abort; the
# firmware message aborts on its own with the code the integration suite skips on.
DUPLICATE_ROCM_TAIL = [
    (utils_profile._DUPLICATE_ROCM_MESSAGE, False, 1),
    ("Profiling execution failed.", True, 1),
]
OUTDATED_FIRMWARE_TAIL = [
    (
        utils_profile._OUTDATED_FIRMWARE_MESSAGE,
        True,
        utils_profile.EXIT_CODE_OUTDATED_GPU_FIRMWARE,
    ),
]


# The /proc/<pid>/maps line of a process that loaded ROCm from /opt/rocm-9
TARGET_ATTACH_MAPS_LINE = (
    "7f20-7f30 r-xp 00000000 08:01 3 /opt/rocm-9/lib/librocprofiler-sdk-attach.so.1"
)
TARGET_NATIVE_TOOL = (
    "/opt/rocm-9/lib/rocprofiler-compute/librocprofiler-compute-tool.so"
)
TARGET_SDK_TOOL = "/opt/rocm-9/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so"
# A maps line of a process that has not loaded ROCm
NO_ROCM_MAPS_LINE = "7f10-7f20 r-xp 00000000 08:01 2 /usr/lib/libc.so.6"
# The attach and detach functions that attach libraries have had
TREE_API = ("rocattach_attach_tree", "rocattach_detach_tree")
SINGLE_PROCESS_API = ("rocattach_attach", "rocattach_detach")
LEGACY_API = ("attach", "detach")


SUBMODULE_DISCOVERY_PACKAGE = SimpleNamespace(__path__=["/fake/path"])
mock_submodules = [
    (None, "module_parse", False),
    (None, "module_request", False),
    (None, "module_error", False),
]

mock_submodules_single = [
    (None, "module_parser", False),
    (None, "module_request", False),
    (None, "module_error", False),
]

mock_submodules_multiple = [
    (None, "module_some_complex_name", False),
    (None, "module_another_test_case", False),
    (None, "module_simple", False),
]

mock_submodules_base = [
    (None, "module_base", False),
    (None, "module_parser", False),
    (None, "module_handler", False),
]

mock_submodules_no_underscore = [
    (None, "simplemodule", False),
    (None, "anothermodule", False),
]

mock_submodules_empty_parts = [
    (None, "module_", False),  # ends with underscore
    (None, "_module", False),  # leading underscore leaves "module"
    (None, "module__double", False),  # double underscore
]

mock_submodules_mixed = [
    (None, "module_base", False),  # Should be filtered out
    (None, "module_parser", False),  # Normal case
    (None, "module_test_case", False),  # Multiple underscores
    (None, "module_simple", False),  # Simple case
    (None, "module_another_base", False),  # Contains 'base' but not exactly 'base'
]

mock_submodules_large = [(None, f"module_test{i}", False) for i in range(100)]
expected_results_large = [f"test{i}" for i in range(100)]

mock_submodules_special = [
    (None, "module_test-case", False),
    (None, "module_test.case", False),
    (None, "module_test123", False),
]

mock_submodules_isolation = [(None, "module_test", False)]

mock_submodules_unicode = [
    (None, "module_tëst", False),
    (None, "module_测试", False),
    (None, "module_тест", False),
]


def stub_run_prof_deps(monkeypatch, counter_csv_body, warnings):
    """Run run_prof against a canned counter CSV instead of a real profiler."""
    monkeypatch.setattr("utils.utils_common._rocprof_cmd", "rocprofiler-sdk")
    monkeypatch.setattr(
        "utils.utils_profile.capture_subprocess_output",
        lambda *a, **k: (True, "success"),
    )
    monkeypatch.setattr("utils.utils_profile.parse_pmc_perf", lambda f: ["SQ_WAVES"])

    def fake_convert(db_paths, counter_csv, marker_csv, kernel_symbols_csv):
        assert counter_csv.endswith(".csv.gz"), counter_csv
        if counter_csv_body is not None:
            with gzip.open(counter_csv, "wt", encoding="utf-8") as f:
                f.write(counter_csv_body)

    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.convert_dbs_to_csv", fake_convert
    )
    monkeypatch.setattr("utils.utils_profile.console_debug", lambda *a, **k: None)
    monkeypatch.setattr(
        "utils.utils_profile.console_warning",
        lambda msg, *a, **k: warnings.append(str(msg)),
    )


def raise_system_exit(message):
    """Stand in for console_error that keeps the message on the exception."""
    raise SystemExit(message)


# =============================================================================
# RUN_PROF TESTS
# =============================================================================


def make_container_target(tmp_path, monkeypatch):
    """Create a fake /proc/42 for a process in a container. Return its root."""
    procfs_root = tmp_path / "proc"
    target_root = procfs_root / "42" / "root"
    (target_root / "tmp").mkdir(parents=True)
    monkeypatch.setattr(utils_profile, "PROCFS_ROOT", procfs_root)
    return target_root


def make_shared_root_target(tmp_path, monkeypatch):
    """Create a fake /proc/42 for a process with the same root directory as ours."""
    procfs_root = tmp_path / "proc"
    (procfs_root / "42").mkdir(parents=True)
    (procfs_root / "42" / "root").symlink_to("/")
    monkeypatch.setattr(utils_profile, "PROCFS_ROOT", procfs_root)


def write_target_maps(lines, pid=42):
    """Write /proc/<pid>/maps under the patched PROCFS_ROOT."""
    maps_path = utils_profile.PROCFS_ROOT / str(pid) / "maps"
    maps_path.parent.mkdir(parents=True, exist_ok=True)
    maps_path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_child_processes(pid, *child_pids):
    """List child_pids as the children of pid under the patched PROCFS_ROOT."""
    task_dir = utils_profile.PROCFS_ROOT / str(pid) / "task" / str(pid)
    task_dir.mkdir(parents=True)
    (task_dir / "children").write_text(
        "".join(f"{child_pid} " for child_pid in child_pids), encoding="utf-8"
    )


def write_target_sdk_tool(target_root):
    """Put the SDK tool into the ROCm of the fake target."""
    tool_path = target_root / TARGET_SDK_TOOL.lstrip("/")
    tool_path.parent.mkdir(parents=True)
    tool_path.touch()


def make_fake_attach_library(
    target_root,
    attach_status=0,
    on_detach=None,
    detach_status=0,
    apis=(SINGLE_PROCESS_API,),
):
    """Return a fake attach library with the functions of apis, and what it saw.

    On detach, it writes results.db to ROCPROF_OUTPUT_PATH inside target_root.
    Then it calls on_detach with the local path of that folder.
    """
    seen = {"calls": []}

    def make_attach(name):
        def attach(pid):
            seen["calls"].append(name)
            return attach_status

        return attach

    def make_detach(name):
        def detach(pid):
            seen["calls"].append(name)
            seen["output_path"] = os.environ["ROCPROF_OUTPUT_PATH"]
            local_output = target_root / seen["output_path"].lstrip("/")
            (local_output / "results.db").write_text("rows", encoding="utf-8")
            if on_detach is not None:
                on_detach(local_output)
            return detach_status

        return detach

    functions = {}
    for attach_name, detach_name in apis:
        functions[attach_name] = make_attach(attach_name)
        functions[detach_name] = make_detach(detach_name)
    return SimpleNamespace(**functions), seen


def run_attach(monkeypatch, attach_library, output_dir):
    """Run perform_attach_detach on process 42 with a fake attach library."""
    monkeypatch.setattr(utils_profile.ctypes, "CDLL", lambda _name: attach_library)
    monkeypatch.setattr(utils_profile, "console_log", lambda *a, **k: None)
    utils_profile.perform_attach_detach(
        {"ROCPROF_OUTPUT_PATH": str(output_dir), "ROCPROF_ATTACH_DURATION": "0"},
        {"ROCPROF_ATTACH_LIBRARY": "librocattach.so", "ROCPROF_ATTACH_PID": 42},
    )


def run_prof_attached_to_container(tmp_path, monkeypatch, fake_attach):
    """Run run_prof in attach mode on process 42 with fake_attach as the attach."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = str(tmp_path / "workload")
    profiler_options = {
        "ROCPROF_ATTACH_PID": 42,
        "ROCPROF_OUTPUT_PATH": workload_dir,
        "ROCPROF_COUNTER_COLLECTION": "1",
    }
    monkeypatch.setattr("utils.utils_common._rocprof_cmd", "rocprofiler-sdk")
    monkeypatch.setattr("utils.utils_profile.parse_pmc_perf", lambda f: ["SQ_WAVES"])
    monkeypatch.setattr("utils.utils_profile.perform_attach_detach", fake_attach)
    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.convert_dbs_to_csv", lambda *a, **k: None
    )
    monkeypatch.setattr("utils.utils_profile.console_debug", lambda *a, **k: None)
    monkeypatch.setattr("utils.utils_profile.console_log", lambda *a, **k: None)
    monkeypatch.setattr("utils.utils_profile.console_warning", lambda *a, **k: None)
    utils_profile.run_prof(
        str(fname), profiler_options, workload_dir, FAKE_ARCH, EMPTY_SDK_CONFIG
    )


def run_prof_attached_with_native_tool(tmp_path, monkeypatch, tool_files, warnings):
    """Run run_prof in attach mode on process 42, where the native tool writes
    tool_files. Return the workload directory."""
    make_container_target(tmp_path, monkeypatch)
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = tmp_path / "workload"
    output_path = workload_dir / "out" / "pmc_1"

    def fake_attach(new_env, options):
        for tool_file in tool_files:
            (output_path / f"42_{tool_file}.csv.gz").touch()

    stub_run_prof_deps(monkeypatch, None, warnings)
    monkeypatch.setattr(utils_profile, "perform_attach_detach", fake_attach)
    utils_profile.run_prof(
        str(fname),
        {
            "ROCPROF_ATTACH_PID": 42,
            "ROCPROF_OUTPUT_PATH": str(output_path),
            "ROCPROF_COUNTER_COLLECTION": "0",
        },
        str(workload_dir),
        FAKE_ARCH,
        EMPTY_SDK_CONFIG,
    )
    return workload_dir


def test_run_prof_success_rocprofiler_sdk(tmp_path, monkeypatch):
    """run_prof (rocprofiler-sdk backend) pops APP_CMD out of the options and
    runs it with the profiler-built environment, into which the resolved
    counters and absolute agent index have been merged."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = str(tmp_path / "workload")

    profiler_options = {
        "APP_CMD": ["./test_app"],
        "ROCPROF_OUTPUT_PATH": workload_dir,
        "ROCPROF_COUNTER_COLLECTION": "1",
        "ROCP_TOOL_LIBRARIES": "/opt/rocm/lib/rocprofiler-sdk/"
        "librocprofiler-sdk-tool.so",
    }

    captured = {}

    def fake_capture(app_cmd, new_env=None, profileMode=False):
        captured["app_cmd"] = app_cmd
        captured["env"] = new_env
        return (True, "success")

    monkeypatch.setattr("utils.utils_common._rocprof_cmd", "rocprofiler-sdk")
    monkeypatch.setattr("utils.utils_profile.capture_subprocess_output", fake_capture)
    monkeypatch.setattr("utils.utils_profile.parse_pmc_perf", lambda f: ["SQ_WAVES"])
    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.convert_dbs_to_csv", lambda *a, **k: None
    )
    monkeypatch.setattr("utils.utils_profile.console_debug", lambda *a, **k: None)
    monkeypatch.setattr("utils.utils_profile.console_warning", lambda *a, **k: None)

    utils_profile.run_prof(
        str(fname), profiler_options, workload_dir, FAKE_ARCH, EMPTY_SDK_CONFIG
    )

    assert captured["app_cmd"] == ["./test_app"]
    assert "APP_CMD" not in captured["env"]
    assert captured["env"]["ROCPROF_COUNTER_COLLECTION"] == "1"
    assert captured["env"]["ROCPROF_COUNTERS"] == "pmc: SQ_WAVES"
    assert captured["env"]["ROCPROF_AGENT_INDEX"] == "absolute"


def test_rocprofiler_sdk_env_log_excludes_user_env(tmp_path, monkeypatch):
    """run_prof must log only profiler-added env vars, never the user's full
    environment, to avoid leaking secrets into shared workload logs."""
    monkeypatch.setenv("LEAK_CANARY_TOKEN", "SHOULD_NOT_APPEAR")

    logs = []
    monkeypatch.setattr(
        "utils.utils_profile.console_debug",
        lambda msg, *a, **k: logs.append(str(msg)),
    )
    monkeypatch.setattr("utils.utils_common._rocprof_cmd", "rocprofiler-sdk")
    monkeypatch.setattr(
        "utils.utils_profile.capture_subprocess_output",
        lambda *a, **k: (True, "success"),
    )
    monkeypatch.setattr("utils.utils_profile.parse_pmc_perf", lambda f: ["SQ_WAVES"])
    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.convert_dbs_to_csv", lambda *a, **k: None
    )
    monkeypatch.setattr("utils.utils_profile.console_warning", lambda *a, **k: None)

    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = str(tmp_path / "workload")

    utils_profile.run_prof(
        str(fname),
        {
            "APP_CMD": ["./test_app"],
            "ROCPROF_OUTPUT_PATH": workload_dir,
            "ROCPROF_COUNTER_COLLECTION": "1",
        },
        workload_dir,
        FAKE_ARCH,
        EMPTY_SDK_CONFIG,
    )

    assert sum("env vars" in m for m in logs) >= 1
    env_log_lines = [m for m in logs if "env vars" in m]
    assert any("ROCPROF_COUNTER_COLLECTION" in m for m in env_log_lines)
    assert not any("SHOULD_NOT_APPEAR" in m for m in logs)


def test_run_prof_rocpd_skips_pid_without_native_csv(tmp_path, monkeypatch):
    """run_prof skips per-pid rocpd update when its native counter CSV is missing."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = tmp_path / "workload"

    # Child pids with no GPU work have a .db but no native counter CSV.
    pmc1 = workload_dir / "out" / "pmc_1"
    (pmc1 / "12345").mkdir(parents=True)
    (pmc1 / "12345" / "12345.db").touch()

    options = {
        "APP_CMD": ["./test_app"],
        "ROCPROF_OUTPUT_PATH": str(workload_dir),
        "ROCPROF_COUNTER_COLLECTION": "0",  # native tool collects, not SDK
        "ROCP_TOOL_LIBRARIES": "",
    }

    update_calls: list = []
    debug_msgs: List[str] = []

    monkeypatch.setattr("utils.utils_common._rocprof_cmd", "rocprofiler-sdk")
    monkeypatch.setattr(
        "utils.utils_profile.capture_subprocess_output",
        lambda *a, **k: (True, "success"),
    )
    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.update_rocpd_pmc_events",
        lambda *a, **k: update_calls.append(a),
    )
    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.convert_dbs_to_csv",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "utils.utils_profile.console_debug",
        lambda msg, *a, **k: debug_msgs.append(msg),
    )
    monkeypatch.setattr("utils.utils_profile.console_warning", lambda *a, **k: None)

    utils_profile.run_prof(
        str(fname), options, str(workload_dir), FAKE_ARCH, EMPTY_SDK_CONFIG
    )

    assert update_calls == []
    assert any("No native counter CSV for pid 12345" in m for m in debug_msgs)


@pytest.mark.parametrize(
    "counter_csv_body",
    [
        pytest.param(None, id="csv_never_written"),
        pytest.param(COUNTER_CSV_HEADER, id="header_only"),
    ],
)
@pytest.mark.parametrize("ml_api_trace_enabled", [False, True])
def test_run_prof_zero_kernels_writes_no_results_csv(
    tmp_path, monkeypatch, counter_csv_body, ml_api_trace_enabled
):
    """A workload that dispatches no GPU kernels must warn and leave no
    results_*.csv behind: a header-only file would look like real profiling data
    to analyze."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = tmp_path / "workload"
    (workload_dir / "out" / "pmc_1").mkdir(parents=True)

    warnings: List[str] = []
    stub_run_prof_deps(monkeypatch, counter_csv_body, warnings)

    utils_profile.run_prof(
        str(fname),
        {"APP_CMD": ["./test_app"], "ROCPROF_COUNTER_COLLECTION": "1"},
        str(workload_dir),
        FAKE_ARCH,
        EMPTY_SDK_CONFIG,
        ml_api_trace_enabled=ml_api_trace_enabled,
    )

    assert any("No GPU kernel data collected" in m for m in warnings)
    assert sorted(workload_dir.glob("results_*.csv.gz")) == []
    assert sorted(workload_dir.glob("ml_api_trace_*.csv.gz")) == []
    assert not (workload_dir / "out").exists()


@pytest.mark.parametrize(
    "tool_files, expect_warning",
    [
        pytest.param(
            ("native_counter_collection", "dispatch", "kernel_symbols", "agents"),
            False,
            id="with_counters",
        ),
        pytest.param(("kernel_symbols", "agents"), True, id="without_counters"),
    ],
)
def test_run_prof_attach_with_native_tool_checks_its_counters(
    tmp_path, monkeypatch, tool_files, expect_warning
):
    """An attach writes no rocpd database, so the native files tell whether any
    kernel data was collected."""
    warnings: List[str] = []

    workload_dir = run_prof_attached_with_native_tool(
        tmp_path, monkeypatch, tool_files, warnings
    )

    assert any("No GPU kernel data" in m for m in warnings) is expect_warning
    assert (workload_dir / "kernel_symbols_pmc_perf_test_42.csv.gz").is_file()
    assert not (workload_dir / "out").exists()


def test_run_prof_with_native_tool_copies_no_rocpd_ml_api_trace_inputs(
    tmp_path, monkeypatch
):
    """The native tool traced the ROCTX ranges, so the rocpd conversion has none to
    copy."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n", encoding="utf-8")
    workload_dir = tmp_path / "workload"
    (workload_dir / "out" / "pmc_1").mkdir(parents=True)
    stub_run_prof_deps(
        monkeypatch,
        COUNTER_CSV_HEADER + "100,77,kernel_a,256,64,0,10,20,9,SQ_WAVES,7\n",
        [],
    )

    utils_profile.run_prof(
        str(fname),
        {
            "APP_CMD": ["./test_app"],
            "ROCPROF_COUNTER_COLLECTION": "0",
            "ROCPROF_ML_API_TRACE": "1",
        },
        str(workload_dir),
        FAKE_ARCH,
        EMPTY_SDK_CONFIG,
        ml_api_trace_enabled=True,
    )

    assert (workload_dir / "results_pmc_perf_test.csv.gz").is_file()
    assert sorted(workload_dir.glob("ml_api_trace_*.csv.gz")) == []


@pytest.mark.parametrize("marker_available", [True, False])
def test_run_prof_ml_api_trace_retention_precedes_database_copy_and_cleanup(
    tmp_path, monkeypatch, marker_available
):
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n", encoding="utf-8")
    workload_dir = tmp_path / "workload"
    database = workload_dir / "out" / "pmc_1" / "100" / "100.db"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"raw-rocpd-database")
    counter_body = COUNTER_CSV_HEADER + (
        "100,77,kernel_a,256,64,0,10,20,9,SQ_WAVES,7\n"
    )
    marker_bytes = gzip.compress(
        b"Function,Thread_Id\nnn.Module.Linear.forward:train.py:19|torch,4\n",
        mtime=0,
    )
    stub_run_prof_deps(monkeypatch, counter_body, [])

    def write_converted_inputs(db_paths, counter_csv, marker_csv, kernel_symbols_csv):
        Path(counter_csv).write_bytes(gzip.compress(counter_body.encode(), mtime=0))
        if marker_available:
            Path(marker_csv).write_bytes(marker_bytes)

    monkeypatch.setattr(
        utils_profile.rocpd_data, "convert_dbs_to_csv", write_converted_inputs
    )

    outcome = nullcontext() if marker_available else pytest.raises(FileNotFoundError)
    with outcome:
        utils_profile.run_prof(
            str(fname),
            {"APP_CMD": ["./test_app"], "ROCPROF_COUNTER_COLLECTION": "1"},
            str(workload_dir),
            FAKE_ARCH,
            EMPTY_SDK_CONFIG,
            ml_api_trace_enabled=True,
            retain_rocpd_output=True,
        )

    results = workload_dir / "results_pmc_perf_test.csv.gz"
    retained_counter = (
        workload_dir / "ml_api_trace_pmc_perf_test_counter_collection.csv.gz"
    )
    retained_marker = (
        workload_dir / "ml_api_trace_pmc_perf_test_marker_api_trace.csv.gz"
    )
    assert retained_counter.read_bytes() == results.read_bytes()
    retained_database = workload_dir / "pmc_perf_test_100.db"
    if marker_available:
        assert retained_marker.read_bytes() == marker_bytes
        assert retained_database.read_bytes() == b"raw-rocpd-database"
        assert not (workload_dir / "out").exists()
    else:
        assert not retained_marker.exists()
        assert not retained_database.exists()
        assert database.read_bytes() == b"raw-rocpd-database"


def test_run_prof_relabels_dispatch_and_kernel_ids(tmp_path, monkeypatch):
    """run_prof renumbers Dispatch_ID per unique dispatch and Kernel_ID per
    unique kernel launch shape, and drops PID from the results CSV."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = tmp_path / "workload"
    (workload_dir / "out" / "pmc_1").mkdir(parents=True)

    # Two dispatches of the same kernel shape, plus a differently shaped kernel.
    body = COUNTER_CSV_HEADER + (
        "100,77,kernel_a,256,64,0,10,20,9,SQ_WAVES,1\n"
        "100,77,kernel_a,256,64,0,10,20,9,SQ_BUSY_CYCLES,2\n"
        "100,88,kernel_a,256,64,0,30,40,9,SQ_WAVES,3\n"
        "100,99,kernel_b,512,64,0,50,60,5,SQ_WAVES,4\n"
    )
    warnings: List[str] = []
    stub_run_prof_deps(monkeypatch, body, warnings)

    utils_profile.run_prof(
        str(fname),
        {"APP_CMD": ["./test_app"], "ROCPROF_COUNTER_COLLECTION": "1"},
        str(workload_dir),
        FAKE_ARCH,
        EMPTY_SDK_CONFIG,
    )

    results_csv = workload_dir / "results_pmc_perf_test.csv.gz"
    results = pd.read_csv(results_csv)
    assert "PID" not in results.columns
    # Dispatch_ID starts at 1 to match rocprofv3.
    assert results["Dispatch_ID"].tolist() == [1, 1, 2, 3]
    # Kernel_ID keys off launch shape, so both kernel_a dispatches share one.
    assert results["Kernel_ID"].tolist() == [0, 0, 0, 1]
    assert results["Counter_Value"].tolist() == [1, 2, 3, 4]


def test_run_prof_with_yaml_config(tmp_path, monkeypatch):
    """run_prof merges the counter_def_<suffix>.yaml sitting beside the pmc file
    into the rocprofiler-sdk counter definitions handed to the metrics-path
    builder."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    yaml_file = tmp_path / "counter_def_test.yaml"
    yaml_file.write_text("rocprofiler-sdk:\n  counters:\n    - TCC_HIT\n")
    workload_dir = str(tmp_path / "workload")

    captured_config = {}

    def fake_metrics_path(sdk_config, arch, parent_dir):
        captured_config["sdk_config"] = sdk_config
        return str(tmp_path / "metrics_path")

    monkeypatch.setattr("utils.utils_common._rocprof_cmd", "rocprofv3")
    monkeypatch.setattr(
        "utils.utils_profile.capture_subprocess_output",
        lambda *a, **k: (True, "success"),
    )
    monkeypatch.setattr(
        "utils.utils_profile.create_temp_rocprofiler_metrics_path", fake_metrics_path
    )
    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.convert_dbs_to_csv", lambda *a, **k: None
    )
    monkeypatch.setattr("utils.utils_profile.console_debug", lambda *a, **k: None)
    monkeypatch.setattr("utils.utils_profile.console_warning", lambda *a, **k: None)

    utils_profile.run_prof(
        str(fname), ["--arg"], workload_dir, FAKE_ARCH, EMPTY_SDK_CONFIG
    )

    merged_counters = captured_config["sdk_config"]["rocprofiler-sdk"]["counters"]
    assert "TCC_HIT" in merged_counters


@pytest.mark.parametrize(
    "rocprof_cmd, profiler_options",
    [
        ("rocprofv3", ["--arg"]),
        ("rocprofiler-sdk", {"APP_CMD": ["./test_app"]}),
    ],
    ids=["rocprofv3", "rocprofiler-sdk"],
)
def test_run_prof_failure_subprocess(
    tmp_path, monkeypatch, rocprof_cmd, profiler_options
):
    """
    Test run_prof when subprocess execution fails.

    Args:
        tmp_path (Path): Temporary directory for test files.
        monkeypatch (pytest.MonkeyPatch): Pytest fixture for patching.

    Returns:
        None: Asserts proper error handling on subprocess failure.
    """
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = str(tmp_path / "workload")

    monkeypatch.setattr("utils.utils_common._rocprof_cmd", rocprof_cmd)
    monkeypatch.setattr(
        "utils.utils_profile.capture_subprocess_output",
        lambda *a, **k: (False, "error output"),
    )
    monkeypatch.setattr("utils.utils_profile.console_debug", lambda *a, **k: None)

    errors = []

    def mock_console_error(msg, exit=True, exit_code=1):
        errors.append((msg, exit, exit_code))
        if exit:
            raise RuntimeError("console_error called")

    monkeypatch.setattr("utils.utils_profile.console_error", mock_console_error)

    with pytest.raises(RuntimeError, match="console_error called"):
        utils_profile.run_prof(
            str(fname), profiler_options, workload_dir, FAKE_ARCH, EMPTY_SDK_CONFIG
        )

    messages = [msg for msg, *_ in errors]
    assert utils_profile._DUPLICATE_ROCM_MESSAGE not in messages
    assert errors[-1] == ("Profiling execution failed.", True, 1)


@pytest.mark.parametrize(
    "abort_line, expected_tail",
    [
        ("Option 'spirv-expand-step' registered more than once!", DUPLICATE_ROCM_TAIL),
        (
            "ROCPROFILER_REGISTER_LIBRARY is already set to '/opt/rocm/lib/lib.so'",
            DUPLICATE_ROCM_TAIL,
        ),
        (OUTDATED_FIRMWARE_WARNING, OUTDATED_FIRMWARE_TAIL),
    ],
    ids=[
        "llvm-duplicate-option",
        "rocprofiler-register-conflict",
        "outdated-firmware",
    ],
)
@pytest.mark.parametrize(
    "rocprof_cmd, profiler_options",
    [
        ("rocprofv3", ["--arg"]),
        ("rocprofiler-sdk", {"APP_CMD": ["./test_app"]}),
    ],
    ids=["rocprofv3", "rocprofiler-sdk"],
)
def test_run_prof_failure_prints_diagnostic_message(
    tmp_path, monkeypatch, rocprof_cmd, profiler_options, abort_line, expected_tail
):
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = str(tmp_path / "workload")
    captured_output = "\n".join([
        f"[{rocprof_cmd}] tool initialization ::     0.146483 sec",
        "running vcopy",
        abort_line,
        "workload stderr",
    ])

    monkeypatch.setattr("utils.utils_common._rocprof_cmd", rocprof_cmd)
    monkeypatch.setattr(
        "utils.utils_profile.capture_subprocess_output",
        lambda *a, **k: (False, captured_output),
    )
    monkeypatch.setattr("utils.utils_profile.console_debug", lambda *a, **k: None)

    errors = []

    def mock_console_error(msg, exit=True, exit_code=1):
        errors.append((msg, exit, exit_code))
        if exit:
            raise RuntimeError("console_error called")

    monkeypatch.setattr("utils.utils_profile.console_error", mock_console_error)

    with pytest.raises(RuntimeError, match="console_error called"):
        utils_profile.run_prof(
            str(fname), profiler_options, workload_dir, FAKE_ARCH, EMPTY_SDK_CONFIG
        )

    # The raw failure output stays visible; the diagnosis follows it.
    assert (abort_line, False, 1) in errors
    assert errors[-len(expected_tail) :] == expected_tail


def test_run_prof_success_ignores_outdated_firmware_warning(tmp_path, monkeypatch):
    """The warning also shows up on runs that succeed, where it must stay quiet."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = str(tmp_path / "workload")

    monkeypatch.setattr("utils.utils_common._rocprof_cmd", "rocprofiler-sdk")
    monkeypatch.setattr(
        "utils.utils_profile.capture_subprocess_output",
        lambda *a, **k: (True, OUTDATED_FIRMWARE_WARNING),
    )
    monkeypatch.setattr("utils.utils_profile.parse_pmc_perf", lambda f: ["SQ_WAVES"])
    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.convert_dbs_to_csv", lambda *a, **k: None
    )
    monkeypatch.setattr("utils.utils_profile.console_debug", lambda *a, **k: None)
    monkeypatch.setattr("utils.utils_profile.console_warning", lambda *a, **k: None)

    errors = []
    monkeypatch.setattr(
        "utils.utils_profile.console_error",
        lambda msg, exit=True, exit_code=1: errors.append(msg),
    )

    utils_profile.run_prof(
        str(fname),
        {
            "APP_CMD": ["./test_app"],
            "ROCPROF_OUTPUT_PATH": workload_dir,
            "ROCPROF_COUNTER_COLLECTION": "1",
        },
        workload_dir,
        FAKE_ARCH,
        EMPTY_SDK_CONFIG,
    )

    assert errors == []


@pytest.mark.parametrize(
    ("sdk_config", "metrics_path"),
    [
        pytest.param(EMPTY_SDK_CONFIG, "/tmp/metrics_path", id="local_definitions"),
        pytest.param(None, None, id="sdk_definitions"),
    ],
)
def test_run_prof_rocprofv3_builds_command_and_env(
    tmp_path, monkeypatch, sdk_config, metrics_path
):
    """run_prof (rocprofv3 backend) assembles the command with an absolute agent
    index, the input file, and the passed-through options. It points the
    counter-definition env var at the local definitions, unless the GPU uses the
    counter definitions that rocprofiler-sdk ships."""
    fname = tmp_path / "pmc_perf_test.yaml"
    fname.write_text("jobs:\n  - pmc:\n    - SQ_WAVES\n")
    workload_dir = str(tmp_path / "workload")

    captured = {}

    def fake_capture(cmd, new_env=None, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = new_env
        return (True, "success")

    monkeypatch.delenv("ROCPROFILER_METRICS_PATH", raising=False)
    monkeypatch.setattr("utils.utils_common._rocprof_cmd", "rocprofv3")
    monkeypatch.setattr("utils.utils_profile.capture_subprocess_output", fake_capture)
    monkeypatch.setattr(
        "utils.utils_profile.create_temp_rocprofiler_metrics_path",
        lambda sdk_config, arch, parent_dir: str(tmp_path / "metrics_path"),
    )
    monkeypatch.setattr(
        "utils.utils_profile.rocpd_data.convert_dbs_to_csv", lambda *a, **k: None
    )
    monkeypatch.setattr("utils.utils_profile.console_debug", lambda *a, **k: None)
    monkeypatch.setattr("utils.utils_profile.console_warning", lambda *a, **k: None)

    utils_profile.run_prof(str(fname), ["--arg"], workload_dir, FAKE_ARCH, sdk_config)

    assert captured["cmd"] == [
        "rocprofv3",
        "-A",
        "absolute",
        "-i",
        str(fname),
        "--arg",
    ]
    assert captured["env"].get("ROCPROFILER_METRICS_PATH") == metrics_path


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules)
def test_get_submodules_basic_functionality(mock_walk, mock_import):
    """
    Test submodule listing with package discovery returning supplied names.

    Returns:
        None: Asserts function correctly processes the supplied submodule names.
    """

    result = utils_profile.get_submodules("test_package")

    assert isinstance(result, list)
    assert len(result) == 3
    expected = ["parse", "request", "error"]
    assert result == expected


def test_get_submodules_empty_package():
    """
    Test with a package that has no submodules.

    Returns:
        None: Asserts function returns empty list for packages without submodules.
    """
    mock_package = SimpleNamespace(__path__=["/fake/path"])

    with mock.patch("importlib.import_module", return_value=mock_package):
        with mock.patch.object(utils_profile.pkgutil, "walk_packages", return_value=[]):
            result = utils_profile.get_submodules("empty_package")

            assert isinstance(result, list)
            assert len(result) == 0


def test_get_submodules_package_not_found():
    """
    Test behavior when package doesn't exist.

    Returns:
        None: Asserts ModuleNotFoundError is raised for non-existent packages.
    """

    with pytest.raises(ModuleNotFoundError):
        utils_profile.get_submodules("nonexistent_package_12345")


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_single)
def test_get_submodules_name_processing_single_underscore(mock_walk, mock_import):
    """
    Test name processing with single underscore pattern.

    Returns:
        None: Asserts correct name processing for submodules with single underscore.
    """

    result = utils_profile.get_submodules("test_package")
    expected = ["parser", "request", "error"]
    assert result == expected


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_multiple)
def test_get_submodules_name_processing_multiple_underscores(mock_walk, mock_import):
    """
    Test name processing with multiple underscores in submodule names.

    Returns:
        None: Asserts correct name processing for complex underscore patterns.
    """

    result = utils_profile.get_submodules("test_package")
    expected = ["somecomplexname", "anothertestcase", "simple"]
    assert result == expected


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_base)
def test_get_submodules_base_module_filtered(mock_walk, mock_import):
    """
    Test that 'base' submodule is properly filtered out.

    Returns:
        None: Asserts 'base' submodules are excluded from results.
    """

    result = utils_profile.get_submodules("test_package")
    expected = ["parser", "handler"]
    assert result == expected
    assert "base" not in result


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_no_underscore)
def test_get_submodules_no_underscore_in_name(mock_walk, mock_import):
    """
    Test behavior with submodule names that don't follow the expected pattern.

    Returns:
        None: Asserts function handles names without underscores by raising IndexError.
    """

    with pytest.raises(IndexError):
        utils_profile.get_submodules("test_package")


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_empty_parts)
def test_get_submodules_empty_name_parts(mock_walk, mock_import):
    """
    Test behavior with empty name parts after splitting.

    Returns:
        None: Asserts function handles edge cases in name processing.
    """

    result = utils_profile.get_submodules("test_package")

    assert result == ["", "module", "double"]


def test_get_submodules_package_without_path_attribute():
    """
    Test behavior when package doesn't have __path__ attribute.

    Returns:
        None: Asserts AttributeError is raised for packages without __path__.
    """
    mock_package = SimpleNamespace()

    with mock.patch("importlib.import_module", return_value=mock_package):
        with pytest.raises(AttributeError):
            utils_profile.get_submodules("test_package")


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", side_effect=ImportError("Mock error"))
def test_get_submodules_pkgutil_walk_packages_exception(mock_walk, mock_import):
    """
    Test behavior when pkgutil.walk_packages raises an exception.

    Returns:
        None: Asserts exceptions from pkgutil.walk_packages are properly handled.
    """

    with pytest.raises(ImportError):
        utils_profile.get_submodules("test_package")


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_mixed)
def test_get_submodules_mixed_module_types(mock_walk, mock_import):
    """
    Test with a mix of different module types and names.

    Returns:
        None: Asserts function correctly processes various submodule patterns.
    """

    result = utils_profile.get_submodules("test_package")
    expected = ["parser", "testcase", "simple", "anotherbase"]
    assert result == expected
    assert "base" not in result


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_large)
def test_get_submodules_large_number_of_submodules(mock_walk, mock_import):
    """
    Test correctness with a large number of supplied submodule names.

    Returns:
        None: Asserts function handles large numbers of submodules correctly.
    """

    result = utils_profile.get_submodules("test_package")
    assert len(result) == 100
    assert result == expected_results_large


def test_get_submodules_string_input_validation():
    """
    Test input validation for package_name parameter.

    Returns:
        None: Asserts function handles invalid input types
        but may not validate properly.
    """

    with pytest.raises((TypeError, AttributeError)):
        utils_profile.get_submodules(None)

    with pytest.raises((TypeError, AttributeError)):
        utils_profile.get_submodules(123)

    with pytest.raises((TypeError, AttributeError)):
        utils_profile.get_submodules(["list", "input"])


def test_get_submodules_return_type_consistency():
    """
    Test that function always returns a list, even in edge cases.

    Returns:
        None: Asserts return type is always a list.
    """
    mock_package = SimpleNamespace(__path__=["/fake/path"])

    with mock.patch("importlib.import_module", return_value=mock_package):
        with mock.patch.object(utils_profile.pkgutil, "walk_packages", return_value=[]):
            result = utils_profile.get_submodules("test_package")
            assert isinstance(result, list)
            assert len(result) == 0

    mock_submodules = [(None, "module_base", False)]
    with mock.patch("importlib.import_module", return_value=mock_package):
        with mock.patch.object(
            utils_profile.pkgutil, "walk_packages", return_value=mock_submodules
        ):
            result = utils_profile.get_submodules("test_package")
            assert isinstance(result, list)
            assert len(result) == 0


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_special)
def test_get_submodules_special_characters_in_names(mock_walk, mock_import):
    """
    Test handling of special characters in submodule names.

    Returns:
        None: Asserts function processes special characters in names correctly.
    """

    result = utils_profile.get_submodules("test_package")
    expected = ["test-case", "test.case", "test123"]
    assert result == expected


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_isolation)
def test_get_submodules_imports_isolation(mock_walk, mock_import):
    """
    Test that existing importlib and pkgutil module entries remain unchanged.

    Returns:
        None: Asserts both existing sys.modules entries remain unchanged.
    """
    original_importlib = sys.modules.get("importlib")
    original_pkgutil = sys.modules.get("pkgutil")

    result = utils_profile.get_submodules("test_package")

    assert sys.modules.get("importlib") == original_importlib
    assert sys.modules.get("pkgutil") == original_pkgutil
    assert isinstance(result, list)
    assert result == ["test"]


@mock.patch("importlib.import_module", return_value=SUBMODULE_DISCOVERY_PACKAGE)
@mock.patch("pkgutil.walk_packages", return_value=mock_submodules_unicode)
def test_get_submodules_unicode_names(mock_walk, mock_import):
    """
    Test handling of Unicode characters in package and submodule names.

    Returns:
        None: Asserts function handles Unicode characters appropriately.
    """

    result = utils_profile.get_submodules("test_package")
    expected = ["tëst", "测试", "тест"]
    assert result == expected


@pytest.mark.misc
def test_file_lock_creates_world_rw_file(tmp_path):
    """A freshly created lock file must be world-rw (0o666) regardless of umask."""
    lock_file = tmp_path / "shared.lock"

    # Force a strict umask that would otherwise leave the file owner-only.
    old_umask = os.umask(0o077)
    try:
        with utils_profile.file_lock(lock_file):
            assert lock_file.exists()
    finally:
        os.umask(old_umask)

    file_mode = stat.S_IMODE(os.stat(lock_file).st_mode)
    assert file_mode == 0o666, (
        f"Lock file must be world-rw so any user can acquire it; got "
        f"{oct(file_mode)}. A non-0o666 lock file locks out other users."
    )


@pytest.mark.misc
def test_file_lock_does_not_change_process_umask(tmp_path, monkeypatch):
    """Lock creation must not change process-global umask."""

    def fail_if_called(_mask):
        raise AssertionError("file_lock must not call os.umask()")

    monkeypatch.setattr(utils_profile.os, "umask", fail_if_called)

    with utils_profile.file_lock(tmp_path / "shared.lock"):
        pass


@pytest.mark.misc
def test_file_lock_existing_file_owned_by_other_user(tmp_path, monkeypatch):
    """A lock file owned by another user (no write access) is still lockable."""

    lock_file = tmp_path / "shared.lock"
    # Pre-create the lock file (as if another user created it first).
    lock_file.touch()

    real_os_open = os.open
    opened_modes = []

    def fake_os_open(path, flags, *args):
        if flags & os.O_EXCL:
            # Let the create-only attempt fail naturally (file exists).
            return real_os_open(path, flags, *args)
        if flags & os.O_RDWR:
            opened_modes.append("rw")
            raise PermissionError(13, "Permission denied")
        opened_modes.append("ro")
        return real_os_open(path, flags, *args)

    monkeypatch.setattr(utils_profile.os, "open", fake_os_open)

    acquired = False
    with utils_profile.file_lock(lock_file):
        acquired = True

    assert acquired, "Lock must be acquired via read-only fallback"
    assert opened_modes == ["rw", "ro"], (
        "Should attempt read-write first, then fall back to read-only"
    )


@pytest.mark.misc
def test_file_lock_unopenable_file_raises(tmp_path, monkeypatch):
    """If the lock file cannot be opened at all, raise an actionable error."""

    lock_file = tmp_path / "shared.lock"
    lock_file.touch()

    real_os_open = os.open

    def fake_os_open(path, flags, *args):
        if flags & os.O_EXCL:
            # Let the create-only attempt fail naturally (file exists).
            return real_os_open(path, flags, *args)
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(utils_profile.os, "open", fake_os_open)

    with pytest.raises(RuntimeError, match="Cannot open lock file"):
        with utils_profile.file_lock(lock_file):
            pass


def test_keep_native_artifacts_keeps_the_agents_file(tmp_path):
    """The agents CSV is named like its siblings in the workload directory."""
    source_dir = tmp_path / "out"
    source_dir.mkdir()
    (source_dir / "1234_agents.csv.gz").write_bytes(b"")

    utils_profile.keep_native_artifacts(source_dir, tmp_path, "pmc_perf_0")

    assert (tmp_path / "agents_pmc_perf_0_1234.csv.gz").is_file()
    assert not (source_dir / "1234_agents.csv.gz").exists()


def test_keep_native_artifacts_keeps_the_markers_file(tmp_path):
    source_dir = tmp_path / "out"
    source_dir.mkdir()
    (source_dir / "1234_markers.csv.gz").write_bytes(b"")

    utils_profile.keep_native_artifacts(source_dir, tmp_path, "pmc_perf_0")

    assert (tmp_path / "markers_pmc_perf_0_1234.csv.gz").is_file()
    assert not (source_dir / "1234_markers.csv.gz").exists()


def test_keep_native_artifacts_keeps_the_pc_samples_file(tmp_path):
    """The PC samples file is moved and gets the pass name."""
    (tmp_path / "1234_pc_samples.csv.gz").write_bytes(b"")

    utils_profile.keep_native_artifacts(tmp_path, tmp_path, "pc_sampling")

    assert (tmp_path / "pc_samples_pc_sampling_1234.csv.gz").is_file()
    assert not (tmp_path / "1234_pc_samples.csv.gz").exists()


def test_write_counter_definitions_keeps_each_pass_separate(tmp_path, monkeypatch):
    """Each pass gets the shared definitions and only its own counter_def file."""
    shared_config = {"rocprofiler-sdk": {"counters": ["SHARED"]}}
    written = []

    def fake_metrics_path(sdk_config, arch, parent_dir):
        written.append(sdk_config["rocprofiler-sdk"]["counters"])
        return str(tmp_path)

    monkeypatch.setattr(
        utils_profile, "create_temp_rocprofiler_metrics_path", fake_metrics_path
    )
    for name in ("0", "1"):
        (tmp_path / f"counter_def_{name}.yaml").write_text(
            f"rocprofiler-sdk:\n  counters:\n    - PASS_{name}\n", encoding="utf-8"
        )
        utils_profile._write_counter_definitions(
            [str(tmp_path / f"pmc_perf_{name}.yaml")], {}, FAKE_ARCH, shared_config
        )

    assert written == [["SHARED", "PASS_0"], ["SHARED", "PASS_1"]]


def test_run_prof_live_attach_writes_counter_definitions_to_target_tmp(
    tmp_path, monkeypatch
):
    """In attach mode, run_prof writes the counter definitions to the /tmp of the
    target."""
    target_root = make_container_target(tmp_path, monkeypatch)
    seen = {}

    def fake_attach(new_env, options):
        seen["metrics_path"] = new_env["ROCPROFILER_METRICS_PATH"]
        local_metrics_path = target_root / seen["metrics_path"].lstrip("/")
        seen["config_written"] = (local_metrics_path / "config.yaml").is_file()

    run_prof_attached_to_container(tmp_path, monkeypatch, fake_attach)

    assert seen["metrics_path"].startswith("/tmp/rocprof_compute_sdk_config_")
    assert seen["config_written"]
    assert list((target_root / "tmp").iterdir()) == []


def test_run_prof_deletes_counter_definitions_when_attach_fails(tmp_path, monkeypatch):
    target_root = make_container_target(tmp_path, monkeypatch)

    def failing_attach(new_env, options):
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        run_prof_attached_to_container(tmp_path, monkeypatch, failing_attach)

    assert list((target_root / "tmp").iterdir()) == []


def test_perform_attach_detach_copies_output_from_container(tmp_path, monkeypatch):
    """Copy the output of a process in a container back from its /tmp."""
    target_root = make_container_target(tmp_path, monkeypatch)
    output_dir = tmp_path / "workload"
    output_dir.mkdir()
    attach_library, seen = make_fake_attach_library(target_root)

    run_attach(monkeypatch, attach_library, output_dir)

    assert seen["output_path"].startswith("/tmp/rocprof_compute_attach_42_")
    assert (output_dir / "results.db").read_text(encoding="utf-8") == "rows"
    assert list((target_root / "tmp").iterdir()) == []


def test_perform_attach_detach_deletes_container_folder_when_attach_fails(
    tmp_path, monkeypatch
):
    target_root = make_container_target(tmp_path, monkeypatch)
    output_dir = tmp_path / "workload"
    output_dir.mkdir()
    attach_library, _seen = make_fake_attach_library(target_root, attach_status=1)

    with pytest.raises(SystemExit):
        run_attach(monkeypatch, attach_library, output_dir)

    assert list((target_root / "tmp").iterdir()) == []
    assert list(output_dir.iterdir()) == []


def test_perform_attach_detach_errors_when_process_exits_before_copy(
    tmp_path, monkeypatch
):
    target_root = make_container_target(tmp_path, monkeypatch)
    output_dir = tmp_path / "workload"
    output_dir.mkdir()
    attach_library, _seen = make_fake_attach_library(
        target_root, on_detach=shutil.rmtree
    )

    with pytest.raises(SystemExit):
        run_attach(monkeypatch, attach_library, output_dir)

    assert list(output_dir.iterdir()) == []


def test_perform_attach_detach_writes_output_directly_for_shared_root(
    tmp_path, monkeypatch
):
    make_shared_root_target(tmp_path, monkeypatch)
    output_dir = tmp_path / "workload"
    output_dir.mkdir()
    attach_library, seen = make_fake_attach_library(Path("/"))

    run_attach(monkeypatch, attach_library, output_dir)

    assert seen["output_path"] == str(output_dir)
    assert (output_dir / "results.db").is_file()


@pytest.mark.parametrize(
    "apis, expected_calls",
    [
        pytest.param((LEGACY_API, SINGLE_PROCESS_API, TREE_API), TREE_API, id="tree"),
        pytest.param(
            (LEGACY_API, SINGLE_PROCESS_API), SINGLE_PROCESS_API, id="single_process"
        ),
        pytest.param((LEGACY_API,), LEGACY_API, id="legacy"),
    ],
)
def test_attach_uses_the_newest_functions_of_the_library(
    tmp_path, monkeypatch, apis, expected_calls
):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, seen = make_fake_attach_library(Path("/"), apis=apis)

    run_attach(monkeypatch, attach_library, tmp_path)

    assert tuple(seen["calls"]) == expected_calls


def test_attach_errors_when_the_library_has_no_attach_functions(tmp_path, monkeypatch):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, _seen = make_fake_attach_library(Path("/"), apis=())

    with pytest.raises(SystemExit):
        run_attach(monkeypatch, attach_library, tmp_path)


@pytest.mark.parametrize(
    "api",
    [TREE_API, SINGLE_PROCESS_API, LEGACY_API],
    ids=["tree", "single_process", "legacy"],
)
def test_refused_attach_asks_for_the_settings_of_the_first_attach(
    tmp_path, monkeypatch, api
):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, _seen = make_fake_attach_library(
        Path("/"), attach_status=1, apis=(api,)
    )
    monkeypatch.setattr(utils_profile, "console_error", raise_system_exit)

    message = f"{api[0]} returned 1.*kernel filters and PC sampling settings"
    with pytest.raises(SystemExit, match=message):
        run_attach(monkeypatch, attach_library, tmp_path)


def test_failed_tree_detach_warns_and_continues(tmp_path, monkeypatch):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, _seen = make_fake_attach_library(
        Path("/"), detach_status=1, apis=(TREE_API,)
    )
    warnings: List[str] = []
    monkeypatch.setattr(utils_profile, "console_warning", warnings.append)

    run_attach(monkeypatch, attach_library, tmp_path)

    assert "did not detach cleanly" in warnings[0]


@pytest.mark.parametrize(
    "api", [SINGLE_PROCESS_API, LEGACY_API], ids=["single_process", "legacy"]
)
def test_failed_detach_of_one_process_is_an_error(tmp_path, monkeypatch, api):
    make_shared_root_target(tmp_path, monkeypatch)
    attach_library, _seen = make_fake_attach_library(
        Path("/"), detach_status=1, apis=(api,)
    )
    monkeypatch.setattr(utils_profile, "console_error", raise_system_exit)

    with pytest.raises(SystemExit, match=f"{api[1]} returned 1"):
        run_attach(monkeypatch, attach_library, tmp_path)


def test_is_in_container_errors_when_the_process_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(utils_profile, "PROCFS_ROOT", tmp_path / "proc")

    with pytest.raises(SystemExit):
        utils_profile.is_in_container(42)


@pytest.mark.parametrize(
    "tool_content, expected_path",
    [
        pytest.param(
            b"\0rocprofiler_configure_attach\0",
            TARGET_NATIVE_TOOL,
            id="attach_capable",
        ),
        pytest.param(b"\0rocprofiler_configure\0", None, id="too_old"),
        pytest.param(None, None, id="missing"),
    ],
)
def test_find_attach_native_tool_library(
    tmp_path, monkeypatch, tool_content, expected_path
):
    """Only a native tool that exports rocprofiler_configure_attach is used."""
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([TARGET_ATTACH_MAPS_LINE])
    if tool_content is not None:
        tool_path = target_root / TARGET_NATIVE_TOOL.lstrip("/")
        tool_path.parent.mkdir(parents=True)
        tool_path.write_bytes(tool_content)

    assert utils_profile.find_attach_native_tool_library(42) == expected_path


def test_find_attach_tool_library_uses_target_rocm(tmp_path, monkeypatch):
    """Use the tool library next to the attach library that the process maps."""
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([
        "7f00-7f10 r-xp 00000000 08:01 1 "
        "/opt/old/lib/librocprofiler-sdk-attach.so.1 (deleted)",
        "7f10-7f20 r-xp 00000000 08:01 2 /usr/lib/libc.so.6",
        "7f20-7f30 r-xp 00000000 08:01 3 "
        "/opt/rocm-9/lib/librocprofiler-sdk-attach.so.1",
    ])
    for rocm_dir in ("opt/old/lib", "opt/rocm-9/lib"):
        tool_dir = target_root / rocm_dir / "rocprofiler-sdk"
        tool_dir.mkdir(parents=True)
        (tool_dir / "librocprofiler-sdk-tool.so.1").touch()

    assert utils_profile.find_attach_tool_library(42) == (
        "/opt/rocm-9/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so.1"
    )


def test_find_attach_tool_library_none_without_mapped_attach_library(
    tmp_path, monkeypatch
):
    make_container_target(tmp_path, monkeypatch)
    write_target_maps(["7f10-7f20 r-xp 00000000 08:01 2 /usr/lib/libc.so.6"])

    assert utils_profile.find_attach_tool_library(42) is None


def test_find_attach_tool_library_none_when_target_rocm_lacks_tool(
    tmp_path, monkeypatch
):
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([
        "7f20-7f30 r-xp 00000000 08:01 3 /opt/rocm-9/lib/librocprofiler-sdk-attach.so.1"
    ])
    (target_root / "opt/rocm-9/lib").mkdir(parents=True)

    assert utils_profile.find_attach_tool_library(42) is None


def test_find_attach_tool_library_searches_child_processes_breadth_first(
    tmp_path, monkeypatch
):
    """Child 44 is searched before grandchild 45, which loaded another ROCm."""
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([NO_ROCM_MAPS_LINE])
    write_child_processes(42, 43, 44)
    write_target_maps([NO_ROCM_MAPS_LINE], pid=43)
    write_child_processes(43, 45)
    write_target_maps([TARGET_ATTACH_MAPS_LINE], pid=44)
    write_target_maps(
        ["7f20-7f30 r-xp 00000000 08:01 3 /opt/old/lib/librocprofiler-sdk-attach.so.1"],
        pid=45,
    )
    write_target_sdk_tool(target_root)

    assert utils_profile.find_attach_tool_library(42) == TARGET_SDK_TOOL


def test_find_attach_tool_library_skips_a_child_that_exited(tmp_path, monkeypatch):
    target_root = make_container_target(tmp_path, monkeypatch)
    write_target_maps([NO_ROCM_MAPS_LINE])
    # Child 43 has no /proc folder, as after it exited.
    write_child_processes(42, 43, 44)
    write_target_maps([TARGET_ATTACH_MAPS_LINE], pid=44)
    write_target_sdk_tool(target_root)

    assert utils_profile.find_attach_tool_library(42) == TARGET_SDK_TOOL


def test_find_attach_tool_library_errors_when_maps_are_unreadable(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(utils_profile, "PROCFS_ROOT", tmp_path / "proc")

    with pytest.raises(SystemExit):
        utils_profile.find_attach_tool_library(42)
