# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import argparse
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import common
import pytest
import yaml

import utils.utils_profile as utils_profile
from ml_api_tracing.constants import KNOWN_ML_API_BACKENDS
from ml_api_tracing.profiling import orchestrator as ml_api_profile
from pc_sampling.pc_sampling_profile import PCSamplingLimits
from rocprof_compute_base import RocProfCompute
from rocprof_compute_profile.profiler_base import (
    RocProfCompute_Base,
    _partition_warning_messages,
)
from rocprof_compute_profile.profiler_rocprof_v3 import rocprof_v3_profiler
from rocprof_compute_profile.profiler_rocprofiler_sdk import rocprofiler_sdk_profiler
from utils.utils_common import PROFILE_OUTPUT_FORMAT
from utils.utils_exceptions import (
    ExecutableNotFoundError,
    NoScriptInCommandError,
    PythonScriptNotFoundError,
)

# The SoC whose arch sanitize() reads the metric views of for -b
GFX942_SOC = SimpleNamespace(get_arch=lambda: "gfx942")
# The tool libraries in the ROCm installation of the fake attach target
TARGET_SDK_TOOL = "/opt/rocm-9/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so"
TARGET_NATIVE_TOOL = (
    "/opt/rocm-9/lib/rocprofiler-compute/librocprofiler-compute-tool.so"
)


def make_attach_sdk_tool_path(tmp_path):
    """Fake our ROCm with the attach library. Return its SDK tool path."""
    lib_dir = tmp_path / "rocm" / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "librocprofiler-sdk-rocattach.so").touch()
    return str(lib_dir / "rocprofiler-sdk" / "librocprofiler-sdk-tool.so")


def make_attach_target(tmp_path, monkeypatch, native_tool_content=None):
    """Fake /proc/42 and the ROCm that the process loaded, with the SDK tool.

    It has the native tool too when native_tool_content is given.
    """
    procfs_root = tmp_path / "proc"
    target_root = procfs_root / "42" / "root"
    tool_files = {TARGET_SDK_TOOL: b""}
    if native_tool_content is not None:
        tool_files[TARGET_NATIVE_TOOL] = native_tool_content
    for tool_file, content in tool_files.items():
        tool_path = target_root / tool_file.lstrip("/")
        tool_path.parent.mkdir(parents=True)
        tool_path.write_bytes(content)
    (procfs_root / "42" / "maps").write_text(
        "7f20-7f30 r-xp 00000000 08:01 3 "
        "/opt/rocm-9/lib/librocprofiler-sdk-attach.so.1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("utils.utils_profile.PROCFS_ROOT", procfs_root)


class ConsoleErrorRecorder:
    """Stand in for console_error: keep the message and exit with status 1."""

    def __init__(self):
        self.messages = []

    def __call__(self, *argv, exit=True, exit_code=1):
        self.messages.append(str(argv[-1]))
        if exit:
            raise SystemExit(exit_code)


@pytest.fixture
def console_errors(monkeypatch):
    """Record the errors that sanitize reports instead of exiting the test run."""
    recorder = ConsoleErrorRecorder()
    monkeypatch.setattr("rocprof_compute_profile.profiler_base.console_error", recorder)
    monkeypatch.setattr("ml_api_tracing.profiling.orchestrator.console_error", recorder)
    return recorder


def _make_sanitize_args(remaining, trace_ml_api=None, **overrides):
    """Build a minimal argparse.Namespace for profiler_base unit tests.

    Defaults satisfy sanitize(); pass **overrides to set or replace fields the
    run_profiling() tests need (e.g. output_directory, no_native_tool, kernel,
    or a pre-joined remaining string).
    """
    defaults = dict(
        filter_blocks=[],
        set_selected=None,
        output_directory="/tmp/test_workload",
        no_native_tool=False,
        iteration_multiplexing=False,
        attach_pid=None,
        attach_duration_msec=None,
        remaining=["--"] + remaining,
        trace_ml_api=trace_ml_api,
        kernel_iteration_range=None,
        kernel=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _setup_test_files(tmp_path, remaining, setup):
    """Create temporary files and substitute placeholders in remaining."""
    if setup == "script":
        script = tmp_path / "good_script.py"
        script.write_text("print('ok')\n")
        return [s.replace("{script}", str(script)) for s in remaining]
    elif setup == "exec_script":
        script = tmp_path / "main.py"
        script.write_text("print('ok')\n")
        script.chmod(0o755)
        return [s.replace("{exec_script}", str(script)) for s in remaining]
    elif setup == "binary":
        binary = tmp_path / "my_binary"
        binary.write_text("#!/bin/sh\necho hello\n")
        binary.chmod(0o755)
        return [s.replace("{binary}", str(binary)) for s in remaining]
    return remaining


def run_pre_processing(
    tmp_path, selected_blocks, trace_ml_api=None, roofline_selected=True
):
    """Run pre_processing on a rocprofv3 profiler whose SoC selects the given blocks
    and answers roofline_selected().

    Returns the gen_sysinfo mock.
    """
    profiling_args = argparse.Namespace(
        attach_pid=None,
        filter_blocks=[],
        output_directory=str(tmp_path),
        remaining="./app",
        trace_ml_api=trace_ml_api,
    )
    mock_soc = Mock()
    mock_soc._mspec = SimpleNamespace()
    mock_soc.profiling_setup.return_value = selected_blocks
    mock_soc.roofline_selected.return_value = roofline_selected
    profiler = rocprof_v3_profiler(
        profiling_args, profiler_mode="rocprofv3", soc=mock_soc
    )
    with patch("rocprof_compute_profile.profiler_base.gen_sysinfo") as gen_sysinfo:
        profiler.pre_processing()
    return gen_sysinfo


@pytest.mark.parametrize(
    "gpu_arch, compute_partition, memory_partition, expected",
    [
        pytest.param("gfx942", "CPX", "NPS4", 2, id="both_partitions"),
        pytest.param("gfx942", "SPX", None, 1, id="memory_partition_missing"),
        pytest.param("gfx942", "SPX", "N/A", 1, id="memory_partition_na"),
        pytest.param("gfx90a", "N/A", "N/A", 0, id="cdna_without_partitions"),
        pytest.param("gfx1151", None, None, 0, id="rdna"),
    ],
)
def test_partition_warning_messages(
    gpu_arch, compute_partition, memory_partition, expected
):
    """Partition notices only apply to supported partitioned GPUs."""
    mspec = SimpleNamespace(
        gpu_arch=gpu_arch,
        gpu_model=None,
        compute_partition=compute_partition,
        memory_partition=memory_partition,
    )

    assert len(_partition_warning_messages(mspec)) == expected


# ---------------------------------------------------------------------------
# sanitize() with --trace-ml-api
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "remaining, expected_exception, setup",
    [
        # Should raise
        pytest.param(
            ["python3", "nonexistent_script_abc.py"],
            PythonScriptNotFoundError,
            None,
            id="missing_script",
        ),
        pytest.param(
            ["python3"],
            NoScriptInCommandError,
            None,
            id="bare_interpreter",
        ),
        pytest.param(
            ["python3", "-u", "-v"],
            NoScriptInCommandError,
            None,
            id="flags_only",
        ),
        pytest.param(
            ["python3", "-u", "nonexistent_script_abc.py"],
            PythonScriptNotFoundError,
            None,
            id="missing_script_after_flags",
        ),
        pytest.param(
            ["nonexistentpython3", "script.py"],
            ExecutableNotFoundError,
            None,
            id="nonexistent_executable",
        ),
        pytest.param(
            ["./no_such_binary"],
            ExecutableNotFoundError,
            None,
            id="nonexistent_binary",
        ),
        # Should not raise
        pytest.param(
            ["python3", "-c", "print(1)"],
            None,
            None,
            id="dash_c",
        ),
        pytest.param(
            ["python3", "-m", "json.tool", "--help"],
            None,
            None,
            id="dash_m",
        ),
        pytest.param(
            ["python3", "-u", "{script}"],
            None,
            "script",
            id="script_after_single_flag",
        ),
        pytest.param(
            ["python3", "-W", "ignore", "-u", "{script}"],
            None,
            "script",
            id="script_after_multi_flags",
        ),
        pytest.param(
            ["{exec_script}"],
            None,
            "exec_script",
            id="direct_py_script",
        ),
        pytest.param(
            ["{binary}"],
            None,
            "binary",
            id="non_python_binary",
        ),
    ],
)
def test_sanitize_trace_ml_api_torch(tmp_path, remaining, expected_exception, setup):
    """Unit test: sanitize() behavior with --trace-ml-api torch enabled."""
    remaining = _setup_test_files(tmp_path, remaining, setup)
    args = _make_sanitize_args(remaining, trace_ml_api=["torch"])
    profiler = RocProfCompute_Base(args, profiler_mode="rocprofiler-sdk", soc=None)
    if expected_exception:
        with pytest.raises(expected_exception):
            profiler.sanitize()
        assert args.trace_ml_api == ["torch"]
        assert args.remaining == remaining
    else:
        profiler.sanitize()


# ---------------------------------------------------------------------------
# sanitize() rejects ML API tracing flags for PC-sampling-only runs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "filter_blocks, raw_selection, expect_error",
    [
        pytest.param([], ["torch"], True, id="pc_only_torch_errors"),
        pytest.param([], [], True, id="pc_only_bare_errors"),
        pytest.param(
            [],
            ["triton", "torch", "triton"],
            True,
            id="pc_only_reordered_dedup_errors",
        ),
        pytest.param(["2"], ["torch"], False, id="mixed_trace_ml_api_preserved"),
        pytest.param([], None, False, id="pc_only_no_trace_flag"),
    ],
)
def test_sanitize_pc_sampling_only_rejects_ml_api_tracing(
    tmp_path,
    console_errors,
    filter_blocks,
    raw_selection,
    expect_error,
):
    """Reject PC-only tracing and allow it together with counter blocks."""
    remaining = _setup_test_files(tmp_path, ["{binary}"], "binary")
    args = _make_sanitize_args(
        remaining,
        trace_ml_api=raw_selection,
        filter_blocks=filter_blocks,
        pc_sampling=True,
        experimental=True,
    )
    profiler = RocProfCompute_Base(
        args, profiler_mode="rocprofiler-sdk", soc=GFX942_SOC
    )
    if expect_error:
        with pytest.raises(SystemExit) as error:
            profiler.sanitize()
        assert error.value.code == 1
        assert console_errors.messages[-1] == (
            "--trace-ml-api cannot be used with PC-sampling-only profiling, "
            "which does not collect counters. Remove --trace-ml-api or add "
            "a counter block."
        )
        assert args.remaining == ["--", *remaining]
    else:
        profiler.sanitize()


# ---------------------------------------------------------------------------
# sanitize() without --trace-ml-api
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "remaining, expected_exception, setup",
    [
        # Should raise
        pytest.param(
            ["python3"],
            NoScriptInCommandError,
            None,
            id="bare_interpreter",
        ),
        pytest.param(
            ["python3", "-u", "-v"],
            NoScriptInCommandError,
            None,
            id="flags_only",
        ),
        pytest.param(
            ["nonexistentpython3", "script.py"],
            ExecutableNotFoundError,
            None,
            id="nonexistent_executable",
        ),
        pytest.param(
            ["./no_such_binary"],
            ExecutableNotFoundError,
            None,
            id="nonexistent_binary",
        ),
        # Should not raise
        pytest.param(
            ["python3", "-c", "print(1)"],
            None,
            None,
            id="dash_c",
        ),
        pytest.param(
            ["python3", "-m", "json.tool", "--help"],
            None,
            None,
            id="dash_m",
        ),
        pytest.param(
            ["python3", "nonexistent_script_abc.py"],
            None,
            None,
            id="missing_script",
        ),
        pytest.param(
            ["python3", "-u", "nonexistent_script_abc.py"],
            None,
            None,
            id="missing_script_after_flags",
        ),
        pytest.param(
            ["python3", "-u", "{script}"],
            None,
            "script",
            id="script_after_single_flag",
        ),
        pytest.param(
            ["python3", "-W", "ignore", "-u", "{script}"],
            None,
            "script",
            id="script_after_multi_flags",
        ),
    ],
)
def test_sanitize_without_trace_ml_api(tmp_path, remaining, expected_exception, setup):
    """Unit test: sanitize() behavior without --trace-ml-api."""
    remaining = _setup_test_files(tmp_path, remaining, setup)
    args = _make_sanitize_args(remaining)
    profiler = RocProfCompute_Base(args, profiler_mode="rocprofiler-sdk", soc=None)
    if expected_exception:
        with pytest.raises(expected_exception):
            profiler.sanitize()
    else:
        profiler.sanitize()


# ---------------------------------------------------------------------------
# get_profiler_options(): live-attach library resolution with fallback
# ---------------------------------------------------------------------------
def test_attach_library_resolution_with_fallback():
    """Unit test: attach branch picks new lib first, falls back to old, errors if
    neither exists. resolve_rocm_library_path is mocked so the actual library
    locations are controlled by the test, independent of the configured tool path."""
    output_dir = Path(common.get_output_dir())
    output_dir.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(
        remaining="-- /bin/true",
        rocprofiler_sdk_tool_path="/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so",
        output_directory=str(output_dir),
        iteration_multiplexing=False,
        attach_pid=12345,
        attach_duration_msec=None,
        kernel=None,
        kernel_iteration_range=None,
        trace_ml_api=None,
    )
    profiler = rocprofiler_sdk_profiler(args, profiler_mode="rocprofiler-sdk", soc=None)
    resolve_target = (
        "rocprof_compute_profile.profiler_rocprofiler_sdk.resolve_rocm_library_path"
    )
    attach_tool_target = (
        "rocprof_compute_profile.profiler_rocprofiler_sdk.find_attach_tool_library"
    )
    new_lib = output_dir / "librocprofiler-sdk-rocattach.so"
    old_lib = output_dir / "librocprofv3-attach.so"

    # Case 1: new library present -> selected, fallback lookup never happens.
    new_lib.write_text("")
    with patch(attach_tool_target, return_value=args.rocprofiler_sdk_tool_path):
        with patch(
            resolve_target, side_effect=[str(new_lib), str(old_lib)]
        ) as mock_resolve:
            options = profiler.get_profiler_options()
    assert options["ROCPROF_ATTACH_LIBRARY"] == str(new_lib)
    assert options["ROCPROF_ATTACH_OUTPUT_GENERATION_SYNC"] == "1"
    assert mock_resolve.call_count == 1

    # Case 2: only old library present -> falls back to it.
    new_lib.unlink()
    old_lib.write_text("")
    with patch(attach_tool_target, return_value=args.rocprofiler_sdk_tool_path):
        with patch(
            resolve_target, side_effect=[str(new_lib), str(old_lib)]
        ) as mock_resolve:
            options = profiler.get_profiler_options()
    assert options["ROCPROF_ATTACH_LIBRARY"] == str(old_lib)
    assert options["ROCPROF_ATTACH_OUTPUT_GENERATION_SYNC"] == "1"
    assert mock_resolve.call_count == 2

    # Case 3: neither library present -> console_error exits the process.
    old_lib.unlink()
    with patch(attach_tool_target, return_value=args.rocprofiler_sdk_tool_path):
        with patch(resolve_target, side_effect=[str(new_lib), str(old_lib)]):
            with pytest.raises(SystemExit):
                profiler.get_profiler_options()

    common.clean_output_dir(True, str(output_dir))


@pytest.mark.parametrize(
    ("native_tool_path", "marker_trace_variable"),
    [
        ("/opt/rocm/lib/librocprofiler-compute-tool.so", "ROCPROF_ML_API_TRACE"),
        (None, "ROCPROF_MARKER_API_TRACE"),
    ],
)
def test_ml_api_trace_asks_one_tool_to_trace_roctx_ranges(
    tmp_path, monkeypatch, native_tool_path, marker_trace_variable
):
    """The native tool traces ROCTX ranges when it runs, the SDK tool otherwise."""
    args = argparse.Namespace(
        remaining="-- /bin/true",
        rocprofiler_sdk_tool_path="/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so",
        output_directory=str(tmp_path),
        iteration_multiplexing=False,
        attach_pid=None,
        kernel=None,
        kernel_iteration_range=None,
        trace_ml_api=["torch"],
    )
    monkeypatch.setattr(
        "rocprof_compute_profile.profiler_rocprofiler_sdk.resolve_rocm_library_path",
        lambda path: path,
    )
    profiler = rocprofiler_sdk_profiler(args, profiler_mode="rocprofiler-sdk", soc=None)

    options = profiler.get_profiler_options(native_tool_path=native_tool_path)

    marker_trace_variables = {
        name
        for name in ("ROCPROF_ML_API_TRACE", "ROCPROF_MARKER_API_TRACE")
        if name in options
    }
    assert marker_trace_variables == {marker_trace_variable}


def test_attach_tool_library_comes_from_target_rocm(tmp_path, monkeypatch):
    """Use the SDK tool library from the ROCm installation of the target."""
    target_tool = "/opt/rocm-9.9.9/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so"
    attach_library = tmp_path / "librocprofiler-sdk-rocattach.so"
    attach_library.touch()
    args = _make_sanitize_args(
        ["/bin/true"],
        rocprofiler_sdk_tool_path="/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so",
        output_directory=str(tmp_path),
        attach_pid=42,
        kokkos_trace=False,
    )
    args.remaining = "-- /bin/true"
    profiler = rocprofiler_sdk_profiler(args, profiler_mode="rocprofiler-sdk", soc=None)
    find_tool = Mock(return_value=target_tool)
    monkeypatch.setattr(
        "rocprof_compute_profile.profiler_rocprofiler_sdk.find_attach_tool_library",
        find_tool,
    )
    monkeypatch.setattr(
        "rocprof_compute_profile.profiler_rocprofiler_sdk.resolve_rocm_library_path",
        lambda _path: str(attach_library),
    )

    options = profiler.get_profiler_options()

    assert options["ROCPROF_ATTACH_TOOL_LIBRARY"] == target_tool
    find_tool.assert_called_once_with(42)


def test_attach_errors_when_target_rocm_has_no_tool_library(tmp_path, monkeypatch):
    """Stop before attaching when the ROCm of the target has no tool library."""
    args = _make_sanitize_args(
        ["/bin/true"],
        rocprofiler_sdk_tool_path="/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so",
        output_directory=str(tmp_path),
        attach_pid=42,
        kokkos_trace=False,
    )
    args.remaining = "-- /bin/true"
    profiler = rocprofiler_sdk_profiler(args, profiler_mode="rocprofiler-sdk", soc=None)
    monkeypatch.setattr(
        "rocprof_compute_profile.profiler_rocprofiler_sdk.find_attach_tool_library",
        lambda _pid: None,
    )

    with pytest.raises(SystemExit):
        profiler.get_profiler_options()


def test_sdk_profiler_options_preserve_ld_preload_and_set_env(tmp_path, monkeypatch):
    """get_profiler_options appends the profiler libs to the user's LD_PRELOAD
    and sets counter-collection mode from whether a native tool is present."""
    args = argparse.Namespace(
        remaining="my_app --flag",
        rocprofiler_sdk_tool_path="sdk_tool",
        output_directory=str(tmp_path / "workload"),
        iteration_multiplexing=False,
        attach_pid=None,
        attach_duration_msec=None,
        kernel=None,
        kernel_iteration_range=None,
        trace_ml_api=None,
    )
    profiler = rocprofiler_sdk_profiler(args, profiler_mode="rocprofiler-sdk", soc=None)

    # User LD_PRELOAD preserved first, profiler libs appended in order; a native
    # tool means the SDK does not collect counters itself.
    monkeypatch.setenv("LD_PRELOAD", "user_lib")
    options = profiler.get_profiler_options(native_tool_path="native_tool")
    assert options["LD_PRELOAD"] == "user_lib:sdk_tool:native_tool"
    assert options["ROCPROF_COUNTER_COLLECTION"] == "0"
    assert options["ROCPROF_KERNEL_TRACE"] == "1"
    assert options["ROCPROF_OUTPUT_FORMAT"] == PROFILE_OUTPUT_FORMAT
    assert options["ROCPROF_OUTPUT_PATH"] == f"{tmp_path / 'workload'}/out/pmc_1"
    assert options["APP_CMD"] == ["my_app", "--flag"]

    # No user LD_PRELOAD and no native tool: only the SDK lib, SDK collects.
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    options = profiler.get_profiler_options()
    assert options["LD_PRELOAD"] == "sdk_tool"
    assert options["ROCPROF_COUNTER_COLLECTION"] == "1"


@pytest.mark.parametrize(
    "profiler_class, profiler_mode",
    [
        pytest.param(rocprof_v3_profiler, "rocprofv3", id="rocprofv3"),
        pytest.param(rocprofiler_sdk_profiler, "rocprofiler-sdk", id="sdk"),
    ],
)
def test_ml_api_trace_enables_marker_tier_on_both_backends(
    tmp_path, monkeypatch, profiler_class, profiler_mode
):
    """--trace-ml-api uses marker trace on rocprofv3 and the SDK."""
    script = tmp_path / "workload.py"
    script.write_text("pass\n", encoding="utf-8")
    args = _make_sanitize_args(
        [sys.executable, str(script)],
        rocprofiler_sdk_tool_path="/opt/sdk/tool.so",
        output_directory=str(tmp_path / "workload"),
        trace_ml_api=["torch"],
    )
    monkeypatch.setattr(
        "rocprof_compute_profile.profiler_rocprofiler_sdk.resolve_rocm_library_path",
        lambda path: path,
    )

    profiler = profiler_class(args, profiler_mode=profiler_mode, soc=None)
    profiler.sanitize()

    options = profiler.get_profiler_options()
    if profiler_mode == "rocprofv3":
        assert "--marker-trace" in options
        assert "--kernel-trace" not in options
    else:
        assert options["ROCPROF_MARKER_API_TRACE"] == "1"
        assert "librocprofiler-sdk-roctx.so" in options["LD_PRELOAD"]


def test_rocprofv3_live_attach_uses_sync_output():
    """Unit test: rocprofv3 live attach requests synchronous output generation."""
    args = _make_sanitize_args(
        ["/bin/true"],
        attach_pid="12345",
        attach_duration_msec="500",
    )
    args.remaining = "-- /bin/true"
    profiler = rocprof_v3_profiler(args, profiler_mode="rocprofv3", soc=None)

    options = profiler.get_profiler_options()

    assert "--attach-sync-output" in options
    pid_idx = options.index("--pid")
    assert options[pid_idx + 1] == "12345"
    duration_idx = options.index("--attach-duration-msec")
    assert options[duration_idx + 1] == "500"
    assert "--" not in options


def test_kernel_iteration_range_translated_for_both_backends(tmp_path):
    """Both backends turn '3:5' into '3-5' and bracket the joined tokens."""
    args = _make_sanitize_args(
        ["/bin/true"],
        kernel_iteration_range=["1", "3:5"],
        output_directory=str(tmp_path),
        rocprofiler_sdk_tool_path="sdk_tool",
    )
    args.remaining = "-- /bin/true"

    v3_profiler = rocprof_v3_profiler(args, profiler_mode="rocprofv3", soc=None)
    v3_options = v3_profiler.get_profiler_options()
    range_idx = v3_options.index("--kernel-iteration-range")
    assert v3_options[range_idx + 1] == "[1,3-5]"

    sdk_profiler = rocprofiler_sdk_profiler(
        args, profiler_mode="rocprofiler-sdk", soc=None
    )
    sdk_options = sdk_profiler.get_profiler_options()
    assert sdk_options["ROCPROF_KERNEL_FILTER_RANGE"] == "[1,3-5]"


# ---------------------------------------------------------------------------
# get_pc_sampling_profiler_options(): sdk + v3 backends
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "native_tool_path, method, expected_options",
    [
        pytest.param(
            None,
            "host_trap",
            {
                "LD_PRELOAD": "/opt/sdk/tool.so",
                "ROCPROF_COUNTER_COLLECTION": "0",
                "ROCPROF_KERNEL_TRACE": "1",
                "ROCPROF_OUTPUT_FORMAT": "json",
                "ROCPROF_OUTPUT_FILE_NAME": "%pid%_ps_file",
                "ROCPROF_PC_SAMPLING_UNIT": "time",
            },
            id="sdk_tool",
        ),
        pytest.param(
            "/n/native.so",
            "stochastic",
            {"LD_PRELOAD": "/n/native.so"},
            id="native_tool_alone",
        ),
    ],
)
def test_sdk_pc_sampling_options(
    tmp_path, monkeypatch, native_tool_path, method, expected_options
):
    """PC sampling options set the PC sampling env. Only one tool can sample a
    GPU, so a given native tool is preloaded alone."""
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    args = _make_sanitize_args(
        ["/bin/true"],
        rocprofiler_sdk_tool_path="/opt/sdk/tool.so",
        output_directory=str(tmp_path),
        pc_sampling_method=method,
        pc_sampling_interval=1000,
    )
    args.remaining = "/bin/true"
    profiler = rocprofiler_sdk_profiler(args, profiler_mode="rocprofiler-sdk", soc=None)

    options = profiler.get_pc_sampling_profiler_options(
        native_tool_path=native_tool_path
    )

    assert options["ROCPROF_OUTPUT_PATH"] == str(tmp_path)
    assert options["ROCPROFILER_PC_SAMPLING_BETA_ENABLED"] == "1"
    assert options["ROCPROF_PC_SAMPLING_METHOD"] == method
    assert options["ROCPROF_PC_SAMPLING_INTERVAL"] == "1000"
    assert expected_options.items() <= options.items()


@pytest.mark.parametrize(
    "method, expected_unit, attach_pid, attach_duration_msec",
    [
        pytest.param("host_trap", "time", None, None, id="app_cmd"),
        pytest.param("stochastic", "cycles", "1234", "500", id="live_attach"),
    ],
)
def test_v3_pc_sampling_options(
    tmp_path, method, expected_unit, attach_pid, attach_duration_msec
):
    """v3 PC sampling options build the CLI flags and append either the -- app
    cmd or the live-attach flags."""
    args = _make_sanitize_args(
        ["./myapp", "arg1"],
        output_directory=str(tmp_path),
        pc_sampling_method=method,
        pc_sampling_interval=1000,
        attach_pid=attach_pid,
        attach_duration_msec=attach_duration_msec,
    )
    args.remaining = "./myapp arg1"
    profiler = rocprof_v3_profiler(args, profiler_mode="rocprofv3", soc=None)

    options = profiler.get_pc_sampling_profiler_options()

    assert "--kernel-trace" in options
    assert "--pc-sampling-beta-enabled" in options
    assert options[options.index("--pc-sampling-method") + 1] == method
    assert options[options.index("--pc-sampling-unit") + 1] == expected_unit
    assert options[options.index("--pc-sampling-interval") + 1] == "1000"
    assert options[options.index("-d") + 1] == str(tmp_path)
    assert options[options.index("-o") + 1] == "%pid%_ps_file"
    if attach_pid:
        assert "--attach-sync-output" in options
        assert options[options.index("--pid") + 1] == attach_pid
        assert options[options.index("--attach-duration-msec") + 1] == (
            attach_duration_msec
        )
        assert "--" not in options
    else:
        sep = options.index("--")
        assert options[sep:] == ["--", "./myapp", "arg1"]


# ---------------------------------------------------------------------------
# RocProfCompute.sanitize(): block 30 experimental-gating and --set
# ---------------------------------------------------------------------------
def _make_rpc_args(
    *,
    filter_blocks=None,
    filter_metrics=None,
    pc_sampling=False,
    pc_sampling_method="stochastic",
    pc_sampling_interval=None,
    membw_analysis=False,
    experimental=False,
    set_selected=None,
    mode="profile",
    list_stats=False,
    output_format="stdout",
) -> argparse.Namespace:
    """Build a minimal Namespace for sanitize() unit tests."""
    return argparse.Namespace(
        mode=mode,
        list_metrics=None,
        debug_list_metrics_gfx_id=None,
        list_sets=False,
        specs=False,
        filter_blocks=filter_blocks,
        filter_metrics=filter_metrics,
        pc_sampling=pc_sampling,
        pc_sampling_method=pc_sampling_method,
        pc_sampling_interval=pc_sampling_interval,
        membw_analysis=membw_analysis,
        experimental=experimental,
        set_selected=set_selected,
        bench_only=False,
        name="unit-test",
        output_directory="/tmp/unit-test",
        no_native_tool=False,
        iteration_multiplexing=False,
        attach_pid=None,
        attach_duration_msec=None,
        trace_ml_api=None,
        kernel_iteration_range=None,
        remaining=["--", "./myapp"],
        list_stats=list_stats,
        output_format=output_format,
        operator=None,
        list_operators=None,
    )


def _make_rpc_with_args(args: argparse.Namespace) -> RocProfCompute:
    """Construct a RocProfCompute without invoking __init__."""
    instance = RocProfCompute.__new__(RocProfCompute)
    # Name-mangled private attributes consumed by sanitize().
    instance._RocProfCompute__args = args
    instance._RocProfCompute__mode = args.mode
    return instance


def _make_profiler_with_args(args: argparse.Namespace) -> RocProfCompute_Base:
    """Construct a RocProfCompute_Base without invoking __init__."""
    instance = RocProfCompute_Base.__new__(RocProfCompute_Base)
    # Name-mangled private attribute consumed by sanitize().
    instance._RocProfCompute_Base__args = args
    instance._soc = GFX942_SOC
    return instance


def _fake_pc_sampling_limits(method: str, _sdk_tool_path=None) -> PCSamplingLimits:
    """Stub of the device query, using the limits a gfx950 reports."""
    return PCSamplingLimits(
        min_interval=256 if method == "stochastic" else 1,
        max_interval=1048576,
        interval_pow2=method == "stochastic",
    )


@pytest.mark.parametrize(
    "args, expect_error, expected_filter_blocks",
    [
        pytest.param(
            _make_rpc_args(
                pc_sampling=True,
                filter_blocks=[],
                set_selected="launch_stats",
            ),
            True,
            None,
            id="pc_sampling_with_set_errors",
        ),
        pytest.param(
            _make_rpc_args(filter_blocks=["30"]),
            True,
            None,
            id="block30_without_membw_analysis_errors",
        ),
        pytest.param(
            _make_rpc_args(filter_blocks=["30"], membw_analysis=True),
            True,
            None,
            id="membw_analysis_without_experimental_errors",
        ),
        pytest.param(
            _make_rpc_args(
                filter_blocks=["30"], membw_analysis=True, experimental=True
            ),
            False,
            ["30"],
            id="block30_with_membw_analysis_experimental_passes",
        ),
    ],
)
def test_sanitize_block_experimental_gating(
    args, expect_error, expected_filter_blocks, monkeypatch
):
    """Unit test: block 30 needs its experimental flags; --set rejects --pc-sampling."""
    # sanitize() resolves the workload binary; the gating runs before that.
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    instance = _make_profiler_with_args(args)
    if expect_error:
        with pytest.raises(SystemExit):
            instance.sanitize()
    else:
        instance.sanitize()
        assert args.filter_blocks == expected_filter_blocks


@pytest.mark.parametrize(
    "args, expected_filter_blocks",
    [
        pytest.param(
            _make_rpc_args(membw_analysis=True, experimental=True, filter_blocks=[]),
            [],
            id="membw_analysis_empty_filter_stays_empty",
        ),
        pytest.param(
            _make_rpc_args(
                pc_sampling=True,
                membw_analysis=True,
                experimental=True,
                filter_blocks=[],
            ),
            ["30"],
            id="membw_analysis_with_pc_sampling_only_adds_30",
        ),
        pytest.param(
            _make_rpc_args(filter_blocks=["3"], membw_analysis=True, experimental=True),
            ["3", "30"],
            id="membw_analysis_with_existing_blocks_appends_30",
        ),
        pytest.param(
            _make_rpc_args(
                filter_blocks=["3.1"], membw_analysis=True, experimental=True
            ),
            ["3.1", "30"],
            id="membw_analysis_with_sub_block_appends_30",
        ),
        pytest.param(
            _make_rpc_args(
                filter_blocks=["30.13"], membw_analysis=True, experimental=True
            ),
            ["30.13"],
            id="membw_analysis_with_block_30_sub_no_duplicate",
        ),
        pytest.param(
            _make_rpc_args(
                filter_blocks=["toy.stall"], membw_analysis=True, experimental=True
            ),
            ["toy.stall"],
            id="membw_analysis_with_block_30_metric_no_duplicate",
        ),
        pytest.param(
            _make_rpc_args(
                filter_blocks=["toy.hit"], membw_analysis=True, experimental=True
            ),
            ["toy.hit", "30"],
            id="membw_analysis_with_metric_block_30_also_shows_appends_30",
        ),
    ],
)
def test_sanitize_membw_analysis_injects_block_30(
    args, expected_filter_blocks, monkeypatch
):
    """--membw-analysis adds block 30 to filter_blocks unless a -b argument selects
    only block 30."""
    common.use_toy_views(monkeypatch)
    # sanitize() resolves the workload binary; the injection runs before that.
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    instance = _make_profiler_with_args(args)
    instance.sanitize()
    assert args.filter_blocks == expected_filter_blocks


# ---------------------------------------------------------------------------
# pre_processing(): memory-bandwidth configuration persistence
# ---------------------------------------------------------------------------
def test_pre_processing_persists_membw_analysis_config(
    tmp_path: Path,
) -> None:
    """Persist the memory-bandwidth flag and effective filter blocks."""
    effective_filter_blocks = ["30.13"]
    profiling_args = argparse.Namespace(
        attach_pid=None,
        experimental=True,
        filter_blocks=[],
        membw_analysis=True,
        output_directory=str(tmp_path),
        remaining="./app",
        trace_ml_api=None,
    )
    mock_soc = Mock()
    mock_soc._mspec = SimpleNamespace()
    mock_soc.profiling_setup.return_value = effective_filter_blocks
    profiler = rocprof_v3_profiler(
        profiling_args,
        profiler_mode="rocprofv3",
        soc=mock_soc,
    )

    with patch("rocprof_compute_profile.profiler_base.gen_sysinfo"):
        profiler.pre_processing()

    mock_soc.profiling_setup.assert_called_once_with()
    profiling_config = yaml.safe_load(
        (tmp_path / "profiling_config.yaml").read_text(encoding="utf-8")
    )
    assert profiling_config["membw_analysis"] is True
    assert profiling_config["filter_blocks"] == effective_filter_blocks


@pytest.mark.parametrize(
    ("roofline_selected", "skip_roof"),
    [(False, True), (True, False)],
    ids=["not_selected", "selected"],
)
def test_pre_processing_records_roofline_in_sysinfo_only_when_selected(
    tmp_path: Path, roofline_selected, skip_roof
) -> None:
    """sysinfo.csv lists roofline only when the SoC's selection runs the roofline
    benchmark (OmniSoC_Base.roofline_selected())."""
    gen_sysinfo = run_pre_processing(
        tmp_path, ["2"], roofline_selected=roofline_selected
    )
    assert gen_sysinfo.call_args.kwargs["skip_roof"] is skip_roof


@pytest.mark.parametrize(
    "perf_level, expect_warning",
    [
        pytest.param("AUTO", True, id="auto"),
        pytest.param("AmdSmiDevPerfLevel.AUTO", True, id="enum_repr"),
        pytest.param("STABLE_STD", False, id="stable_std"),
        pytest.param("AmdSmiDevPerfLevel.STABLE_PEAK", False, id="stable_peak"),
        pytest.param(None, False, id="unreadable_or_unaffected_arch"),
    ],
)
def test_pre_processing_pmc_power_gating_warning(
    tmp_path: Path, perf_level, expect_warning
) -> None:
    """Warn about perfmon gating only when the GPU profiled at AUTO."""
    profiling_args = argparse.Namespace(
        attach_pid=None,
        experimental=True,
        filter_blocks=[],
        membw_analysis=False,
        output_directory=str(tmp_path),
        remaining="./app",
        trace_ml_api=None,
    )
    mock_soc = Mock()
    mock_soc._mspec = SimpleNamespace(perf_level=perf_level)
    mock_soc.profiling_setup.return_value = []
    profiler = rocprof_v3_profiler(
        profiling_args,
        profiler_mode="rocprofv3",
        soc=mock_soc,
    )

    with patch("rocprof_compute_profile.profiler_base.gen_sysinfo"), patch(
        "rocprof_compute_profile.profiler_base.console_warning"
    ) as warning_mock:
        profiler.pre_processing()

    warnings = [str(call.args[0]) for call in warning_mock.call_args_list]
    gating_warnings = [message for message in warnings if "TCP_REQ" in message]
    assert bool(gating_warnings) is expect_warning


# ---------------------------------------------------------------------------
# run_profiling(): PC sampling gating / increment / delegation
# ---------------------------------------------------------------------------
def _make_run_profiling_profiler(
    tmp_path, filter_blocks, perfmon_files=0, pc_sampling=False
):
    """Build a RocProfCompute_Base ready to drive run_profiling() in isolation.

    Uses the rocprofv3 profiler mode so the native-tool path resolves to None
    without touching the filesystem, and seeds `perfmon_files` empty pmc_perf
    yaml files so total_runs reflects the counter-collection pass count.
    """
    if perfmon_files:
        perfmon_dir = Path(tmp_path) / "perfmon"
        perfmon_dir.mkdir(parents=True, exist_ok=True)
        for i in range(perfmon_files):
            (perfmon_dir / f"pmc_perf_{i}.yaml").write_text("")

    args = _make_sanitize_args(
        ["./app"],
        filter_blocks=filter_blocks,
        pc_sampling=pc_sampling,
        output_directory=str(tmp_path),
        no_native_tool=True,
    )
    # run_profiling() consumes remaining as the already-joined command string.
    args.remaining = "-- ./app"
    soc = SimpleNamespace(_mspec=SimpleNamespace(gpu_model="MI300"))
    profiler = RocProfCompute_Base(args, profiler_mode="rocprofv3", soc=soc)
    profiler._filter_blocks = filter_blocks
    return profiler


@pytest.mark.parametrize(
    "filter_blocks, perfmon_files, is_requested, ranks, "
    "expect_run, expect_skip_warning, expect_multirank_warning",
    [
        # --pc-sampling delegates to PCSamplingProfile.run() and suppresses
        # the skip warning.
        pytest.param(
            [],
            0,
            True,
            (None, None),
            True,
            False,
            False,
            id="delegates_when_requested",
        ),
        # --pc-sampling not given -> skip warning, run() never called.
        pytest.param(
            ["2"],
            1,
            False,
            (None, None),
            False,
            True,
            False,
            id="skips_when_not_requested",
        ),
        # Requested PC sampling adds a workload run, so 1 counter pass + 1 PC
        # sampling pass = 2 runs with >=2 ranks -> multi-rank warning.
        pytest.param(
            ["2"],
            1,
            True,
            ("0", 2),
            True,
            False,
            True,
            id="multirank_warns_with_pc_sampling",
        ),
        # Not requested -> only the single counter pass -> no multi-rank warning.
        pytest.param(
            ["2"],
            1,
            False,
            ("0", 2),
            False,
            True,
            False,
            id="multirank_silent_without_pc_sampling",
        ),
    ],
)
def test_run_profiling_pc_sampling_gating(
    tmp_path,
    monkeypatch,
    filter_blocks,
    perfmon_files,
    is_requested,
    ranks,
    expect_run,
    expect_skip_warning,
    expect_multirank_warning,
):
    """run_profiling() delegates to PCSamplingProfile.run() only when
    --pc-sampling is given, emits the skip warning otherwise, and counts a
    requested PC sampling pass as an extra workload run for the multi-rank
    warning."""
    profiler = _make_run_profiling_profiler(
        tmp_path, filter_blocks, perfmon_files=perfmon_files, pc_sampling=is_requested
    )
    base = "rocprof_compute_profile.profiler_base"

    mock_pc_cls = Mock()
    instance = mock_pc_cls.return_value
    instance.is_requested.return_value = is_requested
    mock_warning = Mock()

    monkeypatch.setattr(f"{base}.PCSamplingProfile", mock_pc_cls)
    monkeypatch.setattr(f"{base}.print_status", Mock())
    common.patch_console(
        monkeypatch, base, "log", "debug", "warning", warning=mock_warning
    )
    monkeypatch.setattr(f"{base}.get_job_rank_and_size", Mock(return_value=ranks))
    monkeypatch.setattr(RocProfCompute_Base, "profile", Mock(return_value=0.0))
    monkeypatch.setattr(
        RocProfCompute_Base,
        "get_pc_sampling_profiler_options",
        Mock(return_value=[]),
        raising=False,
    )

    profiler.run_profiling(version="1.0.0", prog="rocprof-compute")

    assert instance.run.called is expect_run

    skip_warned = any(
        "PC sampling data collection skipped" in str(call)
        for call in mock_warning.call_args_list
    )
    assert skip_warned is expect_skip_warning

    multirank_warned = any(
        "Multi-rank application detected" in str(call)
        for call in mock_warning.call_args_list
    )
    assert multirank_warned is expect_multirank_warning


@pytest.mark.parametrize(
    "method, interval, expect_error, expected_interval",
    [
        pytest.param("host_trap", None, False, 512, id="host_trap_unset_default"),
        pytest.param("stochastic", None, False, 1048576, id="stochastic_unset_default"),
        pytest.param("stochastic", 256, False, 256, id="stochastic_min_accepted"),
        pytest.param(
            "stochastic", 1048576, False, 1048576, id="stochastic_max_accepted"
        ),
        pytest.param("stochastic", 12345, True, None, id="stochastic_not_pow2"),
        pytest.param("stochastic", 128, True, None, id="stochastic_below_min"),
        pytest.param("stochastic", 67108864, True, None, id="stochastic_above_max"),
        pytest.param("host_trap", 100, False, 100, id="host_trap_positive_accepted"),
        pytest.param("host_trap", 2097152, True, None, id="host_trap_above_max"),
        pytest.param("host_trap", 0, True, None, id="host_trap_zero_rejected"),
        pytest.param("host_trap", -1, True, None, id="host_trap_negative_rejected"),
    ],
)
def test_sanitize_pc_sampling_interval(
    method, interval, expect_error, expected_interval, monkeypatch
):
    """Unit test: --pc-sampling-interval default and range validation.

    The device query is stubbed so the bounds do not depend on the host GPU.
    """
    monkeypatch.setattr(
        "rocprof_compute_base.pc_sampling_interval_limits",
        _fake_pc_sampling_limits,
    )
    args = _make_rpc_args(
        pc_sampling=True,
        experimental=True,
        filter_blocks=[],
        pc_sampling_method=method,
        pc_sampling_interval=interval,
    )
    instance = _make_rpc_with_args(args)
    if expect_error:
        with pytest.raises(SystemExit):
            instance.sanitize()
    else:
        instance.sanitize()
        assert args.pc_sampling_interval == expected_interval


def test_sanitize_pc_sampling_default_interval_out_of_range(monkeypatch):
    """The method default is validated too, not just a user-supplied value."""
    monkeypatch.setattr(
        "rocprof_compute_base.pc_sampling_interval_limits",
        lambda _method, _sdk_tool_path=None: PCSamplingLimits(
            min_interval=256, max_interval=65536, interval_pow2=True
        ),
    )
    args = _make_rpc_args(
        pc_sampling=True,
        experimental=True,
        filter_blocks=[],
        pc_sampling_method="stochastic",
        pc_sampling_interval=None,
    )
    instance = _make_rpc_with_args(args)

    with pytest.raises(SystemExit):
        instance.sanitize()


@pytest.mark.parametrize("interval", [None, 262144], ids=["default", "explicit"])
def test_sanitize_pc_sampling_method_unsupported(interval, monkeypatch):
    """A method no agent reports is rejected before the workload launches."""
    monkeypatch.setattr(
        "rocprof_compute_base.pc_sampling_interval_limits",
        lambda _method, _sdk_tool_path=None: None,
    )
    args = _make_rpc_args(
        pc_sampling=True,
        experimental=True,
        filter_blocks=[],
        pc_sampling_method="stochastic",
        pc_sampling_interval=interval,
    )
    instance = _make_rpc_with_args(args)

    with pytest.raises(SystemExit):
        instance.sanitize()


# ---------------------------------------------------------------------------
# run_profiling(): native_tool_path reaches get_pc_sampling_profiler_options
# ---------------------------------------------------------------------------
def _make_sdk_run_profiling_profiler(
    tmp_path,
    monkeypatch,
    *,
    filter_blocks,
    perfmon_files=0,
    rocm_version="7.0.0",
    profiler_mode="rocprofiler-sdk",
    no_native_tool=False,
    attach_pid=None,
    native_finder_raises=False,
    pc_sampling=True,
    iteration_multiplexing=False,
    in_container=False,
    profiler_class=RocProfCompute_Base,
):
    """Drive run_profiling() on the sdk native-tool path; returns (profiler, mocks)."""
    if perfmon_files:
        perfmon_dir = Path(tmp_path) / "perfmon"
        perfmon_dir.mkdir(parents=True, exist_ok=True)
        for i in range(perfmon_files):
            (perfmon_dir / f"pmc_perf_{i}.yaml").write_text("")

    args = _make_sanitize_args(
        ["./app"],
        filter_blocks=filter_blocks,
        pc_sampling=pc_sampling,
        output_directory=str(tmp_path),
        no_native_tool=no_native_tool,
        attach_pid=attach_pid,
        pc_sampling_method="host_trap",
        pc_sampling_interval=1000,
        iteration_multiplexing=iteration_multiplexing,
    )
    args.remaining = "-- ./app"
    soc = SimpleNamespace(
        _mspec=SimpleNamespace(gpu_model="MI300", rocm_version=rocm_version)
    )
    profiler = profiler_class(args, profiler_mode=profiler_mode, soc=soc)
    profiler._filter_blocks = filter_blocks

    base = "rocprof_compute_profile.profiler_base"
    monkeypatch.setattr(f"{base}.is_in_container", lambda _pid: in_container)

    mock_pc_cls = Mock()
    mock_pc_cls.return_value.is_requested.return_value = pc_sampling

    mock_finder_cls = Mock()
    finder_instance = mock_finder_cls.return_value
    if native_finder_raises:
        finder_instance.get_artifact_path.side_effect = RuntimeError("boom")
    else:
        finder_instance.get_artifact_path.return_value = "/n/native.so"

    mock_profile = Mock(return_value=0.0)

    monkeypatch.setattr(f"{base}.PCSamplingProfile", mock_pc_cls)
    monkeypatch.setattr(f"{base}.NativeToolFinder", mock_finder_cls)
    monkeypatch.setattr(f"{base}.print_status", Mock())
    monkeypatch.setattr(
        f"{base}.get_job_rank_and_size", Mock(return_value=(None, None))
    )
    consoles = common.patch_console(
        monkeypatch, base, "log", "debug", "warning", "error"
    )
    monkeypatch.setattr(RocProfCompute_Base, "profile", mock_profile)
    # Base get_profiler_options ignores native_tool_path kwarg passed in sdk mode.
    monkeypatch.setattr(
        RocProfCompute_Base,
        "get_profiler_options",
        lambda self, *a, **k: {},
    )
    mock_pc_options = Mock(return_value={})
    monkeypatch.setattr(
        RocProfCompute_Base,
        "get_pc_sampling_profiler_options",
        mock_pc_options,
        raising=False,
    )

    mocks = SimpleNamespace(
        pc_cls=mock_pc_cls,
        pc_options=mock_pc_options,
        finder_cls=mock_finder_cls,
        profile=mock_profile,
        console_error=consoles["error"],
    )
    return profiler, mocks


def _pc_native_tool_path(mock_pc_options):
    """native_tool_path passed to get_pc_sampling_profiler_options (or None)."""
    assert mock_pc_options.called, "get_pc_sampling_profiler_options was never called"
    return mock_pc_options.call_args.kwargs.get("native_tool_path")


@pytest.mark.parametrize(
    "kwargs, expect_native_path, expect_profile_called, expect_error",
    [
        # --pc-sampling without -b: native tool threaded, no counter pass.
        pytest.param(
            dict(filter_blocks=[], perfmon_files=0),
            True,
            False,
            None,
            id="pc_only_threads_path_no_counter_pass",
        ),
        # --pc-sampling with -b: native tool threaded and the counter pass runs.
        pytest.param(
            dict(filter_blocks=["2"], perfmon_files=1),
            True,
            True,
            None,
            id="mixed_threads_and_runs_counter_pass",
        ),
        # --no-native-tool: native tool not threaded.
        pytest.param(
            dict(filter_blocks=[], perfmon_files=0, no_native_tool=True),
            False,
            None,
            None,
            id="no_native_tool_threads_none",
        ),
        # ROCm major < 7: native tool not threaded.
        pytest.param(
            dict(filter_blocks=["2"], perfmon_files=1, rocm_version="6.4.0"),
            False,
            None,
            None,
            id="rocm_major_lt_7_threads_none",
        ),
        # rocprofv3 backend: native tool not threaded.
        pytest.param(
            dict(filter_blocks=["2"], perfmon_files=1, profiler_mode="rocprofv3"),
            False,
            None,
            None,
            id="rocprofv3_threads_none",
        ),
        # Native finder failure: console_error fires.
        pytest.param(
            dict(filter_blocks=["2"], perfmon_files=1, native_finder_raises=True),
            None,
            None,
            True,
            id="native_resolution_failure_errors",
        ),
    ],
)
def test_run_profiling_native_tool_path(
    tmp_path,
    monkeypatch,
    kwargs,
    expect_native_path,
    expect_profile_called,
    expect_error,
):
    """run_profiling() threads native_tool_path only on the supported sdk path,
    runs the counter pass for non-PC blocks, and errors on finder failure."""
    profiler, mocks = _make_sdk_run_profiling_profiler(tmp_path, monkeypatch, **kwargs)
    profiler.run_profiling(version="1.0.0", prog="rocprof-compute")

    if expect_native_path is not None:
        path = _pc_native_tool_path(mocks.pc_options)
        assert (path is not None) is expect_native_path
    if expect_profile_called is not None:
        assert mocks.profile.called is expect_profile_called
    if expect_error is not None:
        assert mocks.console_error.called is expect_error


@pytest.mark.parametrize(
    "in_container, no_native_tool, native_tool_content, expected_tool",
    [
        pytest.param(False, False, None, "/n/native.so", id="host"),
        pytest.param(
            True,
            False,
            b"rocprofiler_configure_attach",
            TARGET_NATIVE_TOOL,
            id="container",
        ),
        pytest.param(
            True,
            False,
            b"rocprofiler_configure",
            TARGET_SDK_TOOL,
            id="container_with_old_native_tool",
        ),
        pytest.param(
            True, False, None, TARGET_SDK_TOOL, id="container_without_native_tool"
        ),
        pytest.param(False, True, None, TARGET_SDK_TOOL, id="no_native_tool"),
    ],
)
def test_attach_loads_one_tool(
    tmp_path,
    monkeypatch,
    in_container,
    no_native_tool,
    native_tool_content,
    expected_tool,
):
    """An attach loads the native tool alone, or else the SDK tool of the target."""
    make_attach_target(tmp_path, monkeypatch, native_tool_content)
    find_sdk_tool = Mock(wraps=utils_profile.find_attach_tool_library)
    monkeypatch.setattr(
        "rocprof_compute_profile.profiler_rocprofiler_sdk.find_attach_tool_library",
        find_sdk_tool,
    )
    profiler, mocks = _make_sdk_run_profiling_profiler(
        tmp_path,
        monkeypatch,
        filter_blocks=["2"],
        perfmon_files=1,
        pc_sampling=False,
        attach_pid=42,
        no_native_tool=no_native_tool,
        in_container=in_container,
        profiler_class=rocprofiler_sdk_profiler,
    )
    profiler.get_args().rocprofiler_sdk_tool_path = make_attach_sdk_tool_path(tmp_path)

    profiler.run_profiling(version="1.0.0", prog="rocprof-compute")

    options = mocks.profile.call_args.args[1]
    assert options["ROCPROF_ATTACH_TOOL_LIBRARY"] == expected_tool
    assert find_sdk_tool.called is (expected_tool == TARGET_SDK_TOOL)


@pytest.mark.parametrize(
    "kwargs, expected_runs",
    [
        pytest.param(
            dict(filter_blocks=["2"], perfmon_files=3, pc_sampling=False),
            3,
            id="several_counter_passes",
        ),
        pytest.param(
            dict(filter_blocks=["2"], perfmon_files=1),
            2,
            id="counters_and_pc_sampling",
        ),
        pytest.param(
            dict(filter_blocks=["2"], perfmon_files=3, iteration_multiplexing=True),
            2,
            id="multiplexing_and_pc_sampling",
        ),
    ],
)
def test_attach_refuses_more_than_one_run(tmp_path, monkeypatch, kwargs, expected_runs):
    profiler, mocks = _make_sdk_run_profiling_profiler(
        tmp_path, monkeypatch, attach_pid=42, **kwargs
    )
    mocks.console_error.side_effect = SystemExit

    with pytest.raises(SystemExit):
        profiler.run_profiling(version="1.0.0", prog="rocprof-compute")

    assert f"needs {expected_runs} runs" in mocks.console_error.call_args.args[0]
    assert not mocks.profile.called


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(
            dict(filter_blocks=["2"], perfmon_files=1, pc_sampling=False),
            id="one_counter_pass",
        ),
        pytest.param(
            dict(
                filter_blocks=["2"],
                perfmon_files=3,
                pc_sampling=False,
                iteration_multiplexing=True,
            ),
            id="iteration_multiplexing",
        ),
        pytest.param(dict(filter_blocks=[]), id="pc_sampling_only"),
    ],
)
def test_attach_allows_a_single_run(tmp_path, monkeypatch, kwargs):
    profiler, mocks = _make_sdk_run_profiling_profiler(
        tmp_path, monkeypatch, attach_pid=42, **kwargs
    )
    mocks.console_error.side_effect = SystemExit

    profiler.run_profiling(version="1.0.0", prog="rocprof-compute")

    pc_sampling_runs = mocks.pc_cls.return_value.run.call_count
    assert mocks.profile.call_count + pc_sampling_runs == 1


@pytest.mark.parametrize(
    "attach_pid, kernel, kernel_iteration_range, expected_filters",
    [
        pytest.param(
            42,
            None,
            None,
            {
                "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX": "",
                "ROCPROF_KERNEL_FILTER_RANGE": "",
            },
            id="attach_without_filters",
        ),
        pytest.param(
            42,
            ["vecCopy", "transpose"],
            ["2"],
            {
                "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX": "vecCopy|transpose",
                "ROCPROF_KERNEL_FILTER_RANGE": "[2]",
            },
            id="attach_with_filters",
        ),
        pytest.param(None, None, None, {}, id="launch_without_filters"),
    ],
)
def test_sdk_kernel_filter_variables(
    tmp_path, attach_pid, kernel, kernel_iteration_range, expected_filters
):
    """An attach always sends both filters, so an earlier one does not stay."""
    args = _make_sanitize_args(
        ["/bin/true"],
        rocprofiler_sdk_tool_path=make_attach_sdk_tool_path(tmp_path),
        output_directory=str(tmp_path),
        attach_pid=attach_pid,
        kernel=kernel,
        kernel_iteration_range=kernel_iteration_range,
    )
    args.remaining = "/bin/true"
    profiler = rocprofiler_sdk_profiler(args, profiler_mode="rocprofiler-sdk", soc=None)

    options = profiler.get_profiler_options(native_tool_path="/n/native.so")

    assert {
        name: value
        for name, value in options.items()
        if name.startswith("ROCPROF_KERNEL_FILTER")
    } == expected_filters


@pytest.mark.parametrize(
    "native_tool_path, options_getter, expected_settings",
    [
        pytest.param(
            "/n/native.so",
            "get_profiler_options",
            {
                "ROCPROF_COUNTERS": "",
                "ROCPROF_ITERATION_MULTIPLEXING": "",
                "ROCPROF_PC_SAMPLING_METHOD": "",
                "ROCPROF_PC_SAMPLING_INTERVAL": "",
            },
            id="counters",
        ),
        pytest.param(
            "/n/native.so",
            "get_pc_sampling_profiler_options",
            {
                "ROCPROF_COUNTERS": "",
                "ROCPROF_ITERATION_MULTIPLEXING": "",
                "ROCPROF_PC_SAMPLING_METHOD": "stochastic",
                "ROCPROF_PC_SAMPLING_INTERVAL": "1000",
            },
            id="pc_sampling",
        ),
        pytest.param(None, "get_profiler_options", {}, id="sdk_tool"),
    ],
)
def test_sdk_attach_sends_unused_settings_empty(
    tmp_path, monkeypatch, native_tool_path, options_getter, expected_settings
):
    """Only the native tool gets empty values, and they replace no real value."""
    monkeypatch.setattr(
        "rocprof_compute_profile.profiler_rocprofiler_sdk.find_attach_tool_library",
        lambda _pid: "/opt/sdk/tool.so",
    )
    args = _make_sanitize_args(
        ["/bin/true"],
        rocprofiler_sdk_tool_path=make_attach_sdk_tool_path(tmp_path),
        output_directory=str(tmp_path),
        attach_pid=42,
        pc_sampling_method="stochastic",
        pc_sampling_interval=1000,
    )
    args.remaining = ""
    profiler = rocprofiler_sdk_profiler(args, profiler_mode="rocprofiler-sdk", soc=None)

    options = getattr(profiler, options_getter)(native_tool_path=native_tool_path)

    assert {
        name: value
        for name, value in options.items()
        if name == "ROCPROF_COUNTERS"
        or name.startswith(("ROCPROF_ITERATION", "ROCPROF_PC_SAMPLING"))
    } == expected_settings


@pytest.mark.parametrize(
    "trace_ml_api, expected_inject",
    [
        (["torch", "triton"], "--frameworks torch triton --"),
        (
            [],
            "--frameworks " + " ".join(sorted(KNOWN_ML_API_BACKENDS)) + " --",
        ),
    ],
)
def test_sanitize_trace_ml_api_injects_all_supported_backends(
    tmp_path, trace_ml_api, expected_inject
):
    """A named list injects those names. A bare --trace-ml-api injects every
    KNOWN_ML_API_BACKENDS entry."""
    remaining = _setup_test_files(tmp_path, [sys.executable, "{script}"], "script")
    args = _make_sanitize_args(remaining, trace_ml_api=list(trace_ml_api))
    profiler = RocProfCompute_Base(args, profiler_mode="rocprofiler-sdk", soc=None)
    profiler.sanitize()
    assert expected_inject in args.remaining


@pytest.mark.parametrize(
    "raw_selection",
    [
        pytest.param(["torch"], id="torch"),
        pytest.param(["triton"], id="triton"),
        pytest.param([], id="bare"),
    ],
)
def test_sanitize_rejects_ml_api_trace_with_attach_pid(tmp_path, raw_selection):
    remaining = _setup_test_files(tmp_path, [sys.executable, "{script}"], "script")
    args = _make_sanitize_args(remaining, attach_pid=12345, trace_ml_api=raw_selection)
    profiler = RocProfCompute_Base(args, profiler_mode="rocprofiler-sdk", soc=None)
    with pytest.raises(SystemExit):
        profiler.sanitize()


@pytest.mark.parametrize(
    "profiler_class, profiler_mode",
    [
        pytest.param(rocprof_v3_profiler, "rocprofv3", id="rocprofv3"),
        pytest.param(rocprofiler_sdk_profiler, "rocprofiler-sdk", id="sdk"),
    ],
)
@pytest.mark.parametrize(
    "raw_selection, expected_selection",
    [
        pytest.param(None, None, id="absent"),
        pytest.param([], list(KNOWN_ML_API_BACKENDS), id="bare"),
        pytest.param(["triton"], ["triton"], id="named"),
        pytest.param(
            ["triton", "torch", "triton"],
            ["triton", "torch"],
            id="first_seen_deduplication",
        ),
    ],
)
def test_pre_processing_saves_resolved_trace_ml_api_selection(
    tmp_path,
    monkeypatch,
    profiler_class,
    profiler_mode,
    raw_selection,
    expected_selection,
):
    script = tmp_path / "workload.py"
    script.write_text("pass\n", encoding="utf-8")
    args = _make_sanitize_args(
        [sys.executable, str(script)],
        trace_ml_api=raw_selection,
        output_directory=str(tmp_path),
    )
    soc = SimpleNamespace(
        _mspec=SimpleNamespace(),
        profiling_setup=lambda: ["2"],
        roofline_selected=lambda: False,
    )
    monkeypatch.setattr(
        "rocprof_compute_profile.profiler_base.gen_sysinfo", lambda **kwargs: None
    )
    profiler = profiler_class(args, profiler_mode, soc)

    profiler.sanitize()
    profiler.pre_processing()

    saved_config = yaml.safe_load(
        (tmp_path / "profiling_config.yaml").read_text(encoding="utf-8")
    )
    assert saved_config["trace_ml_api"] == expected_selection
    assert saved_config["filter_blocks"] == ["2"]


def test_sanitize_joins_injected_command_without_losing_arguments(tmp_path):
    script = tmp_path / "workload with spaces.py"
    script.write_text("pass\n", encoding="utf-8")
    interpreter = [sys.executable, "-u", "-W", "ignore", "-X", "dev"]
    command = [*interpreter, str(script), "two words", "--"]
    args = _make_sanitize_args(command, trace_ml_api=[])
    profiler = RocProfCompute_Base(args, "rocprofiler-sdk", None)

    profiler.sanitize()

    launcher = (
        Path(ml_api_profile.__file__).parent.parent / "inject_roctx" / "launch.py"
    )
    assert shlex.split(args.remaining) == [
        *interpreter,
        str(launcher),
        "--frameworks",
        *sorted(KNOWN_ML_API_BACKENDS),
        "--",
        *command[len(interpreter) :],
    ]
