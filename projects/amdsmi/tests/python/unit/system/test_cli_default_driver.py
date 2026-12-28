#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bare amd-smi driver version, package row and missing-driver tests."""

import importlib.util
import io
import json
import os
import sys
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from common.common import cli_search_order, find_cli_dir, stub_modules_at_import

# default.py imports the CLI's own exception module, so the CLI dir must be importable
_CLI_DIR = find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
if _CLI_DIR and _CLI_DIR not in sys.path:
    sys.path.append(_CLI_DIR)

_DRIVER_INFO = {
    "driver_name": "amdgpu",
    "driver_date": "2026/09/16 00:00",
    "driver_version": "6.19.14.31400000",
    "driver_kernel_version": "6.19.14",
    "amdgpu_driver_version": "31400000",
    "driver_build_version": "2370381",
    "driver_full_version": "6.19.14.31400000-2370381",
    "driver_package": "amdgpu-dkms",
}
_NO_PACKAGE = {
    "driver_build_version": "N/A",
    "driver_full_version": "6.19.14.31400000",
    "driver_package": "N/A",
}


# AMDSMI_STATUS_* values, as amdsmi_wrapper has them.
_NOT_SUPPORTED = 2
_RETRY = 9
_NO_PERM = 10
_STATUS_NAMES = {
    _NOT_SUPPORTED: "AMDSMI_STATUS_NOT_SUPPORTED",
    _RETRY: "AMDSMI_STATUS_RETRY",
    _NO_PERM: "AMDSMI_STATUS_NO_PERM",
}
# The exit code for failures with differing statuses (MIXED_DEVICE_ERRORS).
_MIXED_DEVICE_ERRORS = 204


class _LibraryError(Exception):
    def __init__(self, code: int = _NOT_SUPPORTED) -> None:
        super().__init__(code)
        self.code = code

    def get_error_code(self) -> int:
        return self.code

    def get_error_info(self, detailed: bool = True) -> str:
        name = _STATUS_NAMES[self.code]
        return f"{name} - details" if detailed else name


# A process as amdsmi_get_gpu_process_list() returns it.
_PROCESS = {
    "pid": 4242,
    "name": "app",
    "memory_usage": {"gtt_mem": 0, "vram_mem": 1024, "cpu_mem": 0},
    "mem": 1024,
    "sdma_usage": 0,
    "cu_occupancy": "N/A",
}


def _cli_file(relative_path: str) -> Path:
    return Path(_CLI_DIR or "") / relative_path


def _load_module(relative_path: str, module_name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, _cli_file(relative_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raise(*_args: object, **_kwargs: object) -> None:
    raise _LibraryError()


def _load_default_module(
    handles: tuple = ("gpu0",), process_list: object = _raise
) -> types.ModuleType:
    interface = types.SimpleNamespace(
        amdsmi_get_rocm_version=lambda: (True, "10.1.0"),
        amdsmi_get_processor_handles=lambda: list(handles),
        amdsmi_get_fw_info=_raise,
        amdsmi_get_gpu_vbios_info=_raise,
        amdsmi_get_gpu_metrics_info=_raise,
        amdsmi_get_gpu_memory_partition=_raise,
        amdsmi_get_gpu_accelerator_partition_profile=_raise,
        amdsmi_get_gpu_asic_info=_raise,
        amdsmi_get_gpu_device_bdf=_raise,
        amdsmi_get_gpu_enumeration_info=_raise,
        amdsmi_get_power_cap_info=_raise,
        amdsmi_get_gpu_memory_usage=_raise,
        amdsmi_get_gpu_memory_total=_raise,
        amdsmi_get_gpu_total_ecc_count=_raise,
        amdsmi_get_gpu_fan_speed=_raise,
        amdsmi_get_gpu_fan_speed_max=_raise,
        amdsmi_get_gpu_process_list=process_list,
        _NA_amdsmi_get_gpu_metrics_info=lambda: "N/A",
        amdsmi_wrapper=types.SimpleNamespace(AMDSMI_STATUS_NOT_SUPPORTED=_NOT_SUPPORTED),
    )
    amdsmi = types.ModuleType("amdsmi")
    amdsmi.amdsmi_interface = interface
    amdsmi.amdsmi_exception = types.SimpleNamespace(AmdSmiLibraryException=_LibraryError)
    version_metadata = types.ModuleType("_version")
    version_metadata.__version__ = "1.0.0"
    helpers_module = types.ModuleType("amdsmi_helpers")
    helpers_module.AMDSMIHelpers = type("AMDSMIHelpers", (), {})

    restore = stub_modules_at_import(
        {"amdsmi": amdsmi, "_version": version_metadata, "amdsmi_helpers": helpers_module}
    )
    try:
        return _load_module("subcommands/default.py", "default_driver_under_test")
    finally:
        restore()


def _run_default() -> dict:
    module = _load_default_module()
    commands = object.__new__(module.DefaultCommands)

    class _Logger:
        def is_json_format(self) -> bool:
            return True

        def is_csv_format(self) -> bool:
            return False

        def print_output(self) -> None:
            return None

    commands.logger = _Logger()
    commands.helpers = types.SimpleNamespace(
        is_amdgpu_initialized=lambda: True,
        check_required_groups=lambda: None,
        get_gpu_driver_info=lambda _gpu: _DRIVER_INFO,
        get_gpu_id_from_device_handle=lambda _gpu: 0,
        get_apu_memory_type_and_name=lambda _gpu, _gpu_id: (0, "VRAM"),
        is_split_compute_partition=lambda _gpu, _partition_id=None: False,
        convert_SI_unit=lambda value, _unit: value,
        convert_bytes_to_readable=lambda value: str(value),
        unit_format=lambda _logger, value, _unit: str(value),
    )
    commands.group_check_printed = True
    # The process list fails, with NOT_SUPPORTED; the redirect keeps any message
    # out of the test output.
    with redirect_stderr(io.StringIO()):
        commands.default(types.SimpleNamespace())
    return commands.logger.output


def _run_default_with_process_lists(process_lists: dict, logger: object = None) -> tuple:
    """Runs bare amd-smi over the GPUs named in `process_lists`, whose process list
    is the list given for each, or raises the _LibraryError given. Returns the
    output, what went to standard output and to standard error, and the exit code
    the CLI's real error collector resolves."""
    handles = tuple(process_lists)

    def process_list(handle: str) -> list:
        value = process_lists[handle]
        if isinstance(value, Exception):
            raise value
        return value

    module = _load_default_module(handles, process_list)
    exceptions = _load_module("amdsmi_cli_exceptions.py", "cli_exceptions_under_test")
    collector = exceptions.AmdSmiErrorCollector()
    commands = object.__new__(module.DefaultCommands)

    class _Logger:
        def is_json_format(self) -> bool:
            return True

        def is_csv_format(self) -> bool:
            return False

        def print_output(self) -> None:
            return None

    commands.logger = logger if logger is not None else _Logger()
    commands.helpers = types.SimpleNamespace(
        is_amdgpu_initialized=lambda: True,
        check_required_groups=lambda: None,
        get_gpu_driver_info=lambda _gpu: _DRIVER_INFO,
        get_gpu_id_from_device_handle=handles.index,
        get_apu_memory_type_and_name=lambda _gpu, _gpu_id: (0, "VRAM"),
        is_split_compute_partition=lambda _gpu, _partition_id=None: False,
        convert_SI_unit=lambda value, _unit: value,
        convert_bytes_to_readable=lambda value: str(value),
        unit_format=lambda _logger, value, _unit: str(value),
        error_collector=collector,
    )
    commands.group_check_printed = True
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        commands.default(types.SimpleNamespace())
    return (
        commands.logger.output,
        stdout.getvalue(),
        stderr.getvalue(),
        collector.resolve_exit_code(),
    )


def _real_logger(output_format: str) -> object:
    """The CLI's real logger, printing `output_format` to standard output."""
    helpers_module = types.ModuleType("amdsmi_helpers")
    helpers_module.AMDSMIHelpers = type("AMDSMIHelpers", (), {})
    restore = stub_modules_at_import({"amdsmi_helpers": helpers_module})
    try:
        module = _load_module("amdsmi_logger.py", f"{output_format}_logger_under_test")
    finally:
        restore()
    return module.AMDSMILogger(
        format=output_format, helpers=types.SimpleNamespace(os_info=lambda: "Linux Baremetal")
    )


def _json_logger() -> object:
    """The CLI's real logger, printing JSON to standard output."""
    return _real_logger("json")


def _table_logger() -> object:
    """The CLI's real logger, printing the default view's tables."""
    return _real_logger("human_readable")


class _CsvLogger:
    """Keeps what bare amd-smi hands to the CSV output."""

    def __init__(self) -> None:
        self.output = None
        self.multiple_device_output = None

    def is_json_format(self) -> bool:
        return False

    def is_csv_format(self) -> bool:
        return True

    def print_output(self, **_kwargs: object) -> None:
        return None


def _process_rows(stdout: str) -> list:
    """The rows of the process table that bare amd-smi printed."""
    lines = stdout.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("|  GPU      PID"))
    end = next(i for i in range(header + 2, len(lines)) if lines[i].startswith("+"))
    return lines[header + 2 : end]


def _table_row(text: str) -> str:
    """The process table row that holds `text`."""
    return f"|  {text:<76}|"


def _run_default_without_amdgpu(gpus_without_driver: list) -> dict:
    module = _load_default_module()
    commands = object.__new__(module.DefaultCommands)
    commands.logger = types.SimpleNamespace(format="human_readable", output={})
    commands.helpers = types.SimpleNamespace(
        is_amdgpu_initialized=lambda: False,
        get_devices_without_driver=lambda _driver: gpus_without_driver,
    )
    commands.group_check_printed = True
    commands.default(types.SimpleNamespace())
    return commands.logger.output


def _banner_lines(driver_info: object) -> list:
    """The version header the real logger prints for `driver_info`."""
    helpers_module = types.ModuleType("amdsmi_helpers")
    helpers_module.AMDSMIHelpers = type("AMDSMIHelpers", (), {})
    restore = stub_modules_at_import({"amdsmi_helpers": helpers_module})
    try:
        module = _load_module("amdsmi_logger.py", "logger_driver_under_test")
    finally:
        restore()
    logger = module.AMDSMILogger(helpers=types.SimpleNamespace(os_info=lambda: "Linux Baremetal"))
    payload = {
        "version_info": {
            "amd-smi": "27.2.0",
            "amdgpu version": driver_info,
            "kernel version": "6.8.0-124-generic",
            "fw pldm version": "N/A",
            "vbios version": "N/A",
            "rocm version": (True, "10.3.0"),
        },
        "gpu_info_list": [],
        "processes": [],
    }
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        logger.print_default_output(payload)
    return stdout.getvalue().splitlines()


def _row(lines: list, label: str) -> str:
    """The header row that starts with `label`, or "" when it was not printed."""
    return next((line for line in lines if line.startswith(f"| {label}")), "")


class TestDefaultDriverHeader(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _CLI_DIR:
            raise unittest.SkipTest("amd-smi CLI directory not found")
        for relative_path in ("subcommands/default.py", "amdsmi_logger.py"):
            if not _cli_file(relative_path).is_file():
                raise unittest.SkipTest(f"amd-smi CLI file not found: {_cli_file(relative_path)}")

    def test_default_payload_uses_driver_info(self) -> None:
        output = _run_default()
        self.assertEqual(output["version_info"]["amdgpu version"], _DRIVER_INFO)
        self.assertNotIn("amdgpu dkms version", output["version_info"])

    def test_banner_shows_build_and_package_row_below_the_version(self) -> None:
        lines = _banner_lines(_DRIVER_INFO)
        version_index = lines.index(_row(lines, "amdgpu Version:"))

        self.assertIn(" 6.19.14.31400000-2370381 ", lines[version_index])
        self.assertRegex(lines[version_index + 1], r"^\| amdgpu Package:    amdgpu-dkms +\|$")
        self.assertEqual(len(lines[version_index + 1]), len(lines[version_index]))
        self.assertTrue(lines[version_index + 2].startswith("| ROCm Version:"))

    def test_banner_shows_kmod_package(self) -> None:
        lines = _banner_lines(
            {
                **_DRIVER_INFO,
                "driver_full_version": "6.16.13-2412345",
                "driver_package": "amdgpu-kmod",
            }
        )

        self.assertIn(" 6.16.13-2412345 ", _row(lines, "amdgpu Version:"))
        self.assertRegex(_row(lines, "amdgpu Package:"), r"^\| amdgpu Package:    amdgpu-kmod +\|$")

    def test_banner_hides_package_row_without_a_package(self) -> None:
        lines = _banner_lines({**_DRIVER_INFO, **_NO_PACKAGE})

        self.assertIn(" 6.19.14.31400000 ", _row(lines, "amdgpu Version:"))
        self.assertEqual(_row(lines, "amdgpu Package:"), "")

    def test_banner_uses_os_kernel_when_the_module_has_no_version(self) -> None:
        lines = _banner_lines({**_DRIVER_INFO, **_NO_PACKAGE, "driver_full_version": "N/A"})

        self.assertEqual(_row(lines, "amdgpu Version:"), "")
        self.assertEqual(_row(lines, "amdgpu Package:"), "")
        self.assertIn(" 6.8.0-124-generic ", _row(lines, "OS kernel Version:"))

    def test_banner_uses_os_kernel_when_driver_info_is_unavailable(self) -> None:
        lines = _banner_lines("N/A")

        self.assertEqual(_row(lines, "amdgpu Version:"), "")
        self.assertEqual(_row(lines, "amdgpu Package:"), "")
        self.assertIn(" 6.8.0-124-generic ", _row(lines, "OS kernel Version:"))

    def test_a_failed_process_list_is_reported_and_sets_the_exit_code(self) -> None:
        output, _stdout, stderr, exit_code = _run_default_with_process_lists(
            {"gpu0": [_PROCESS], "gpu1": _LibraryError(_RETRY)}
        )

        self.assertIn("[AMDSMI_STATUS_RETRY] Unable to get the process list for GPU 1", stderr)
        self.assertNotIn("GPU 0", stderr)
        self.assertEqual([proc["pid"] for proc in output["processes"]], [_PROCESS["pid"]])
        self.assertEqual(exit_code, _RETRY)

    def test_no_perm_on_every_gpu_keeps_the_gpu_table(self) -> None:
        output, _stdout, stderr, exit_code = _run_default_with_process_lists(
            {"gpu0": _LibraryError(_NO_PERM), "gpu1": _LibraryError(_NO_PERM)}
        )

        self.assertEqual(len(output["gpu_info_list"]), 2)
        self.assertEqual(output["processes"], [])
        self.assertIn("[AMDSMI_STATUS_NO_PERM] Unable to get the process list for GPU 0", stderr)
        self.assertIn("[AMDSMI_STATUS_NO_PERM] Unable to get the process list for GPU 1", stderr)
        self.assertEqual(exit_code, _NO_PERM)

    def test_a_process_list_not_supported_is_only_in_the_table(self) -> None:
        _output, stdout, stderr, exit_code = _run_default_with_process_lists(
            {"gpu0": _LibraryError(_NOT_SUPPORTED)}, logger=_table_logger()
        )

        self.assertEqual(
            _process_rows(stdout),
            [_table_row("GPU 0: [AMDSMI_STATUS_NOT_SUPPORTED] Unable to get the process list")],
        )
        self.assertEqual(stderr, "")
        self.assertEqual(exit_code, 0)

    def test_a_failed_process_list_has_a_row_after_the_other_gpus_processes(self) -> None:
        _output, stdout, stderr, exit_code = _run_default_with_process_lists(
            {"gpu0": _LibraryError(_RETRY), "gpu1": [_PROCESS]}, logger=_table_logger()
        )

        rows = _process_rows(stdout)
        self.assertEqual(len(rows), 2)
        self.assertIn(" 4242 ", rows[0])
        self.assertEqual(
            rows[1], _table_row("GPU 0: [AMDSMI_STATUS_RETRY] Unable to get the process list")
        )
        header = next(line for line in stdout.splitlines() if line.startswith("|  GPU      PID"))
        self.assertEqual(len(rows[1]), len(header))
        self.assertEqual(rows[1].index("GPU"), header.index("GPU"))
        self.assertNotIn("No running processes found", stdout)
        self.assertEqual(stderr, "[AMDSMI_STATUS_RETRY] Unable to get the process list for GPU 0\n")
        self.assertEqual(exit_code, _RETRY)

    def test_every_failed_process_list_has_a_row_and_no_idle_message(self) -> None:
        _output, stdout, stderr, exit_code = _run_default_with_process_lists(
            {"gpu0": _LibraryError(_RETRY), "gpu1": _LibraryError(_NO_PERM)}, logger=_table_logger()
        )

        self.assertEqual(
            _process_rows(stdout),
            [
                _table_row("GPU 0: [AMDSMI_STATUS_RETRY] Unable to get the process list"),
                _table_row("GPU 1: [AMDSMI_STATUS_NO_PERM] Unable to get the process list"),
            ],
        )
        self.assertNotIn("No running processes found", stdout)
        self.assertNotIn("elevated permissions", stdout)
        self.assertEqual(stderr.count("Unable to get the process list for GPU"), 2)
        self.assertEqual(exit_code, _MIXED_DEVICE_ERRORS)

    def test_no_failed_process_list_keeps_the_idle_message(self) -> None:
        _output, stdout, stderr, exit_code = _run_default_with_process_lists(
            {"gpu0": [], "gpu1": []}, logger=_table_logger()
        )

        self.assertEqual(_process_rows(stdout), [_table_row("No running processes found")])
        self.assertEqual(stderr, "")
        self.assertEqual(exit_code, 0)

    def test_csv_output_gets_no_row_for_a_failed_process_list(self) -> None:
        logger = _CsvLogger()
        _run_default_with_process_lists({"gpu0": _LibraryError(_RETRY)}, logger=logger)

        self.assertEqual(
            set(logger.multiple_device_output), {"version_info", "gpu_info_list", "processes"}
        )
        self.assertEqual(logger.multiple_device_output["processes"], [])

    def test_json_output_stays_json_when_a_process_list_fails(self) -> None:
        _output, stdout, stderr, exit_code = _run_default_with_process_lists(
            {"gpu0": [_PROCESS], "gpu1": _LibraryError(_RETRY)}, logger=_json_logger()
        )

        printed = json.loads(stdout)
        self.assertIn("Unable to get the process list for GPU 1", stderr)
        self.assertNotIn("Unable to get the process list", stdout)
        self.assertEqual(set(printed[0]), {"version_info", "gpu_info_list", "processes"})
        self.assertEqual(exit_code, _RETRY)
        self.assertEqual(
            [(proc["gpu"], proc["pid"]) for proc in printed[0]["processes"]], [(0, _PROCESS["pid"])]
        )

    def test_missing_amdgpu_with_a_gpu_present_names_the_driver(self) -> None:
        with self.assertRaises(Exception) as ctx:
            _run_default_without_amdgpu(gpus_without_driver=["0001:01:00.0"])

        self.assertEqual(type(ctx.exception).__name__, "AmdSmiDriverNotLoadedException")
        self.assertIn("requires the amdgpu driver", str(ctx.exception))

    def test_missing_amdgpu_without_a_gpu_prints_nothing(self) -> None:
        self.assertEqual(_run_default_without_amdgpu(gpus_without_driver=[]), {})
