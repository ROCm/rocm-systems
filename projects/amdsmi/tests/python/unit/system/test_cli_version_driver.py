#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""amd-smi version driver field tests."""

import importlib.util
import io
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from common.common import cli_search_order, find_cli_dir, stub_modules_at_import

_CLI_DIR = find_cli_dir(*cli_search_order(str(Path(__file__).resolve().parent)))
_VERSION_PATH = Path(_CLI_DIR) / "subcommands" / "version.py" if _CLI_DIR else None

_DRIVER_INFO = {
    "driver_name": "amdgpu",
    "driver_date": "2026/09/16 00:00",
    "driver_version": "6.19.14.31400000",
    "driver_full_version": "6.19.14.31400000-2370381",
    "driver_package": "amdgpu-dkms",
}
_NO_PACKAGE_DRIVER_INFO = {
    **_DRIVER_INFO,
    "driver_full_version": "6.19.14.31400000",
    "driver_package": "N/A",
}


class _LibraryError(RuntimeError):
    def get_error_info(self) -> str:
        return "not supported"


class _Logger:
    def __init__(self, human_readable: bool = False) -> None:
        self.output = {}
        self.destination = "stdout"
        self._human_readable = human_readable

    def is_human_readable_format(self) -> bool:
        return self._human_readable

    def is_json_format(self) -> bool:
        return not self._human_readable

    def is_csv_format(self) -> bool:
        return False

    def print_output(self) -> None:
        return None


def _default_interface() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        amdsmi_get_lib_version=lambda: {"major": 27, "minor": 1, "release": 0},
        amdsmi_get_rocm_version=lambda: (True, "10.1.0"),
        amdsmi_get_processor_handles=lambda: ["gpu0"],
    )


def _load_version_module(interface: types.SimpleNamespace) -> types.ModuleType:
    amdsmi = types.ModuleType("amdsmi")
    amdsmi.amdsmi_interface = interface
    amdsmi.amdsmi_exception = types.SimpleNamespace(AmdSmiLibraryException=_LibraryError)
    version_metadata = types.ModuleType("_version")
    version_metadata.__version__ = "1.0.0"

    restore = stub_modules_at_import({"amdsmi": amdsmi, "_version": version_metadata})
    try:
        spec = importlib.util.spec_from_file_location("version_driver_under_test", _VERSION_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        restore()


def _run_version(
    gpu_version: bool = True, human_readable: bool = False, driver_info: object = None
) -> dict:
    return _run_version_with_interface(
        _default_interface(),
        gpu_version=gpu_version,
        human_readable=human_readable,
        driver_info=driver_info,
    )


def _run_version_with_interface(
    interface: types.SimpleNamespace,
    gpu_version: bool = True,
    human_readable: bool = False,
    driver_loaded: bool = True,
    all_drivers: bool = False,
    driver_info: object = None,
) -> dict:
    """`driver_info` is what the helper returns, or the exception it raises."""

    def get_gpu_driver_info(_gpu: object) -> dict:
        if isinstance(driver_info, Exception):
            raise driver_info
        return driver_info or _DRIVER_INFO

    module = _load_version_module(interface)
    commands = object.__new__(module.VersionCommands)
    commands.logger = _Logger(human_readable=human_readable)
    commands.helpers = types.SimpleNamespace(
        is_driver_loaded=lambda _driver: driver_loaded, get_gpu_driver_info=get_gpu_driver_info
    )
    commands.group_check_printed = True
    args = types.SimpleNamespace(
        gpu_version=gpu_version, cpu_version=all_drivers, nic_version=all_drivers
    )
    commands.version(args)
    return commands.logger.output


class TestVersionDriverOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if _VERSION_PATH is None or not _VERSION_PATH.is_file():
            raise unittest.SkipTest(f"amd-smi CLI version.py not found (looked in {_CLI_DIR})")

    def test_json_reports_full_driver_version_and_package(self) -> None:
        output = _run_version()
        self.assertEqual(output["amdgpu_version"], "6.19.14.31400000-2370381")
        self.assertEqual(output["amdgpu_package"], "amdgpu-dkms")

    def test_json_keeps_the_package_key_after_the_older_keys(self) -> None:
        output = _run_version(driver_info=_NO_PACKAGE_DRIVER_INFO)
        self.assertEqual(output["amdgpu_version"], "6.19.14.31400000")
        self.assertEqual(output["amdgpu_package"], "N/A")
        self.assertEqual(
            list(output),
            [
                "tool",
                "version",
                "amdsmi_library_version",
                "rocm_version",
                "amdgpu_version",
                "amd_hsmp_driver_version",
                "nic_driver_version",
                "amdgpu_package",
            ],
        )

    def test_human_readable_reports_full_driver_version_and_package(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            _run_version(human_readable=True)

        line = stdout.getvalue()
        self.assertIn(
            "| amdgpu version: 6.19.14.31400000-2370381 | amdgpu package: amdgpu-dkms\n", line
        )

    def test_human_readable_hides_package_without_a_package(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            _run_version(human_readable=True, driver_info=_NO_PACKAGE_DRIVER_INFO)

        line = stdout.getvalue()
        self.assertIn("| amdgpu version: 6.19.14.31400000\n", line)
        self.assertNotIn("amdgpu package", line)

    def test_gpu_fields_are_na_when_gpu_version_is_disabled(self) -> None:
        output = _run_version(gpu_version=False)
        self.assertEqual(output["amdgpu_version"], "N/A")
        self.assertEqual(output["amdgpu_package"], "N/A")

    def test_empty_gpu_list_reports_amdgpu_version_as_na(self) -> None:
        interface = _default_interface()
        interface.amdsmi_get_processor_handles = lambda: []

        output = _run_version_with_interface(interface)

        self.assertEqual(output["amdgpu_version"], "N/A")

    def test_unloaded_drivers_report_not_loaded(self) -> None:
        output = _run_version_with_interface(
            _default_interface(), driver_loaded=False, all_drivers=True
        )

        self.assertEqual(output["amdgpu_version"], "not loaded")
        self.assertEqual(output["amd_hsmp_driver_version"], "not loaded")
        self.assertEqual(output["nic_driver_version"], "not loaded")

    def test_driver_info_failure_reports_amdgpu_version_as_na(self) -> None:
        output = _run_version(driver_info=_LibraryError("not supported"))

        self.assertEqual(output["amdgpu_version"], "N/A")
        self.assertEqual(output["amdgpu_package"], "N/A")


def _nic(driver_version: str) -> dict:
    return {"DRIVER": {"NAME": "ionic", "VERSION": driver_version}}


def _run_nic_version(nic_infos: list) -> dict:
    """``amd-smi version --nic_version`` with one AI NIC per entry: the info its read returns, or
    the exception the read raises."""
    interface = _default_interface()

    def get_ainic_info(handle: int, detail: bool = False) -> dict:
        info = nic_infos[handle]
        if isinstance(info, Exception):
            raise info
        return info

    interface.amdsmi_get_ainic_info = get_ainic_info
    module = _load_version_module(interface)
    commands = object.__new__(module.VersionCommands)
    commands.logger = _Logger()
    commands.helpers = types.SimpleNamespace(
        is_driver_loaded=lambda driver: driver in ("amdgpu", "ionic"),
        get_ainic_handles=lambda: list(range(len(nic_infos))),
        get_gpu_driver_info=lambda _gpu: _DRIVER_INFO,
    )
    commands.group_check_printed = True
    args = types.SimpleNamespace(gpu_version=False, cpu_version=False, nic_version=True)
    commands.version(args)
    return commands.logger.output


class TestVersionNicDriver(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # These tests need no hardware, only the CLI file: without it they fail instead of skipping.
        if _VERSION_PATH is None or not _VERSION_PATH.is_file():
            raise FileNotFoundError(f"amd-smi CLI version.py not found (looked in {_CLI_DIR})")

    def test_lists_each_nic_driver_version(self) -> None:
        output = _run_nic_version([_nic("25.06.4.001"), _nic("25.06.4.002")])
        self.assertEqual(output["nic_driver_version"], "ionic.25.06.4.001, ionic.25.06.4.002")

    def test_a_failed_read_shows_on_its_own_nic(self) -> None:
        output = _run_nic_version([_LibraryError("not supported"), _nic("25.06.4.002")])
        self.assertEqual(output["nic_driver_version"], "not supported, ionic.25.06.4.002")

    def test_no_nic_reports_na(self) -> None:
        output = _run_nic_version([])
        self.assertEqual(output["nic_driver_version"], "N/A")


def _run_version_without_flags(loaded: set, hsmp_devices: list) -> dict:
    """``amd-smi version`` with no option: what it reports follows the drivers and the hardware."""
    module = _load_version_module(_default_interface())
    commands = object.__new__(module.VersionCommands)
    commands.logger = _Logger()
    commands.helpers = types.SimpleNamespace(
        is_driver_loaded=lambda driver: driver in loaded,
        is_amd_hsmp_initialized=lambda: False,
        get_devices_without_driver=lambda driver: hsmp_devices if driver == "hsmp_acpi" else [],
        get_ainic_handles=lambda: [],
        get_gpu_driver_info=lambda _gpu: _DRIVER_INFO,
    )
    commands.group_check_printed = True
    args = types.SimpleNamespace(gpu_version=None, cpu_version=None, nic_version=None)
    commands.version(args)
    return commands.logger.output


class TestVersionWithoutFlags(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if _VERSION_PATH is None or not _VERSION_PATH.is_file():
            raise unittest.SkipTest(f"amd-smi CLI version.py not found (looked in {_CLI_DIR})")

    def test_cpu_row_is_shown_when_its_hardware_lacks_the_driver(self) -> None:
        output = _run_version_without_flags({"amdgpu"}, hsmp_devices=["AMDI0097:00"])
        self.assertEqual(output["amd_hsmp_driver_version"], "not loaded")

    def test_cpu_row_is_left_out_without_cpu_hardware(self) -> None:
        output = _run_version_without_flags({"amdgpu"}, hsmp_devices=[])
        self.assertEqual(output["amd_hsmp_driver_version"], "N/A")

    def test_any_one_nic_driver_counts_as_loaded(self) -> None:
        for driver in ("ionic", "bnxt_en", "bng_en"):
            with self.subTest(driver=driver):
                output = _run_version_without_flags({"amdgpu", driver}, hsmp_devices=[])
                self.assertNotEqual(output["nic_driver_version"], "not loaded")

    def test_no_nic_driver_reports_not_loaded(self) -> None:
        output = _run_version_without_flags({"amdgpu"}, hsmp_devices=[])
        self.assertEqual(output["nic_driver_version"], "not loaded")
