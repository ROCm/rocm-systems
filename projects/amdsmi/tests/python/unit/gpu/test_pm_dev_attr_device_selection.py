#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for pm_dev_attr-based device selection in ``AMDSMIHelpers``.

Newer ASICs publish ``/sys/class/drm/card*/device/pm_dev_attr`` (bit 0 =
node power manager, bit 1 = baseboard/system metrics manager) instead of
hanging both roles off the OAM-0 device. These tests pin the CLI helper
behavior: pick the SYS_METRICS_MANAGER device for baseboard telemetry,
skip baseboard probes on devices that don't own it, and fall back to the
OAM-0 convention when pm_dev_attr is absent (older ASICs).
"""

import builtins
import enum
import io
import os
import sys
import unittest
from unittest import mock

from common.common import (
    add_class_cleanup,
    cli_search_order,
    fake_module,
    find_cli_dir,
    stub_modules,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLI_DIR = find_cli_dir(*cli_search_order(_THIS_DIR))
_HELPERS_SRC = os.path.join(_CLI_DIR, "amdsmi_helpers.py") if _CLI_DIR else ""

_CLI_MODULES = (
    "amdsmi",
    "amdsmi.amdsmi_interface",
    "amdsmi.amdsmi_exception",
    "amdsmi_init",
    "amdsmi_helpers",
    "amdsmi_cli_exceptions",
    "BDF",
)


class _FakeInitFlags:
    INIT_ALL_PROCESSORS = 0xFFFFFFFF
    INIT_AMD_GPUS = 1
    INIT_AMD_CPUS = 2
    INIT_AMD_NICS = 4


class _FakeClkType:
    SYS = "SYS"
    MEM = "MEM"
    DF = "DF"
    SOC = "SOC"
    DCEF = "DCEF"
    VCLK0 = "VCLK0"
    VCLK1 = "VCLK1"
    DCLK0 = "DCLK0"
    DCLK1 = "DCLK1"


class _FakeTemperatureMetric:
    CURRENT = "CURRENT"


class _FakeException(Exception):
    def __init__(self, *args):
        super().__init__("mock error")
        self.err_code = args[0] if args else None


# Only the BASEBOARD_* members get_base_board_temperatures() enumerates.
_FakeTemperatureType = enum.Enum(
    "AmdSmiTemperatureType",
    [
        "BASEBOARD_UBB_FPGA",
        "BASEBOARD_UBB_FRONT",
        "BASEBOARD_UBB_BACK",
        "BASEBOARD_UBB_OAM7",
        "BASEBOARD_UBB_IBC",
        "BASEBOARD_UBB_UFPGA",
        "BASEBOARD_UBB_OAM1",
        "BASEBOARD_OAM_0_1_HSC",
        "BASEBOARD_OAM_2_3_HSC",
        "BASEBOARD_OAM_4_5_HSC",
        "BASEBOARD_OAM_6_7_HSC",
        "BASEBOARD_UBB_FPGA_0V72_VR",
        "BASEBOARD_UBB_FPGA_3V3_VR",
        "BASEBOARD_RETIMER_0_1_2_3_1V2_VR",
        "BASEBOARD_RETIMER_4_5_6_7_1V2_VR",
        "BASEBOARD_RETIMER_0_1_0V9_VR",
        "BASEBOARD_RETIMER_4_5_0V9_VR",
        "BASEBOARD_RETIMER_2_3_0V9_VR",
        "BASEBOARD_RETIMER_6_7_0V9_VR",
        "BASEBOARD_OAM_0_1_2_3_3V3_VR",
        "BASEBOARD_OAM_4_5_6_7_3V3_VR",
        "BASEBOARD_IBC_HSC",
        "BASEBOARD_IBC",
        "BASEBOARD_AMC_THERMAL_FPGA_DX",
        "BASEBOARD_AMC_THERMAL_SENSOR_1",
        "BASEBOARD_AMC_THERMAL_SENSOR_2",
        "BASEBOARD_AMC_THERMAL_SENSOR_3",
        "BASEBOARD_AMC_THERMAL_SENSOR_4",
    ],
)


def _build_fake_amdsmi_modules():
    wrapper = fake_module(
        "amdsmi.amdsmi_wrapper",
        AMDSMI_STATUS_INVAL=1,
        AMDSMI_STATUS_UNEXPECTED_SIZE=2,
        AMDSMI_STATUS_UNEXPECTED_DATA=3,
        AMDSMI_STATUS_NOT_SUPPORTED=4,
        AMDSMI_STATUS_NOT_FOUND=5,
    )
    interface = fake_module(
        "amdsmi.amdsmi_interface",
        amdsmi_wrapper=wrapper,
        AmdSmiInitFlags=_FakeInitFlags,
        AmdSmiClkType=_FakeClkType,
        AmdSmiLibraryException=_FakeException,
        AmdSmiParameterException=_FakeException,
        AmdSmiTemperatureType=_FakeTemperatureType,
        AmdSmiTemperatureMetric=_FakeTemperatureMetric,
        AMDSMI_MAX_STRING_LENGTH=256,
        amdsmi_init=lambda _flag: None,
        amdsmi_shut_down=lambda: None,
        amdsmi_get_processor_handles=lambda: [],
    )
    exception = fake_module(
        "amdsmi.amdsmi_exception",
        AmdSmiLibraryException=_FakeException,
        AmdSmiParameterException=_FakeException,
    )
    amdsmi_pkg = fake_module("amdsmi", amdsmi_interface=interface, amdsmi_exception=exception)

    modules = {name: None for name in _CLI_MODULES}
    modules["amdsmi"] = amdsmi_pkg
    modules["amdsmi.amdsmi_interface"] = interface
    modules["amdsmi.amdsmi_exception"] = exception
    return modules, interface


def _sysfs_open(files):
    """A ``builtins.open`` stand-in serving pm_dev_attr contents from ``files``."""
    real_open = builtins.open

    def _open(path, *args, **kwargs):
        if str(path) in files:
            return io.StringIO(files[str(path)])
        if "/sys/class/drm/" in str(path):
            raise FileNotFoundError(path)
        return real_open(path, *args, **kwargs)

    return _open


class TestPmDevAttrDeviceSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(_HELPERS_SRC):
            raise unittest.SkipTest(f"amd-smi CLI amdsmi_helpers.py not found at {_HELPERS_SRC}")

        modules, cls.interface = _build_fake_amdsmi_modules()
        stub_modules(cls, modules)
        if _CLI_DIR not in sys.path:
            sys.path.insert(0, _CLI_DIR)
            add_class_cleanup(cls, sys.path.remove, _CLI_DIR)

        import amdsmi_helpers

        cls.helpers_cls = amdsmi_helpers.AMDSMIHelpers

    def setUp(self):
        # Bypass __init__: the methods under test touch no instance state.
        self.helpers = object.__new__(self.helpers_cls)

    def _set_devices(self, devices):
        """devices: {handle: (drm_card, oam_id)} wired into the fake interface."""
        self.interface.amdsmi_get_processor_handles = lambda: list(devices)
        self.interface.amdsmi_get_gpu_enumeration_info = lambda h: {
            "drm_card": devices[h][0],
            "oam_id": devices[h][1],
        }
        self.interface.amdsmi_get_gpu_asic_info = lambda h: {"oam_id": devices[h][1]}

    def test_get_pm_dev_attr_parses_hex_bitmask(self):
        self._set_devices({"dev0": (1, 0)})
        files = {"/sys/class/drm/card1/device/pm_dev_attr": "0x2\n"}
        with mock.patch("builtins.open", _sysfs_open(files)):
            self.assertEqual(self.helpers.get_pm_dev_attr("dev0"), 0x2)

    def test_get_pm_dev_attr_none_when_file_absent(self):
        self._set_devices({"dev0": (1, 0)})
        with mock.patch("builtins.open", _sysfs_open({})):
            self.assertIsNone(self.helpers.get_pm_dev_attr("dev0"))

    def test_get_pm_dev_attr_none_when_drm_card_unavailable(self):
        self._set_devices({"dev0": ("N/A", 0)})
        self.assertIsNone(self.helpers.get_pm_dev_attr("dev0"))

    def test_baseboard_handle_prefers_sys_metrics_manager_bit(self):
        # dev0 is the node manager (bit 0) and OAM 0; dev1 owns baseboard (bit 1).
        self._set_devices({"dev0": (1, 0), "dev1": (25, 3)})
        files = {
            "/sys/class/drm/card1/device/pm_dev_attr": "0x1\n",
            "/sys/class/drm/card25/device/pm_dev_attr": "0x2\n",
        }
        with mock.patch("builtins.open", _sysfs_open(files)):
            self.assertEqual(self.helpers.get_baseboard_device_handle(), "dev1")

    def test_baseboard_handle_raises_not_supported_when_no_device_owns_it(self):
        self._set_devices({"dev0": (1, 0)})
        files = {"/sys/class/drm/card1/device/pm_dev_attr": "0x1\n"}
        with mock.patch("builtins.open", _sysfs_open(files)):
            with self.assertRaises(_FakeException) as ctx:
                self.helpers.get_baseboard_device_handle()
        # Same code as amdsmi_get_node_handle() for "no device owns the role"
        self.assertEqual(
            ctx.exception.err_code, self.interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED
        )

    def test_baseboard_handle_falls_back_to_oam_0_without_pm_dev_attr(self):
        self._set_devices({"dev0": (0, 1), "dev1": (1, 0)})
        with mock.patch("builtins.open", _sysfs_open({})):
            self.assertEqual(self.helpers.get_baseboard_device_handle(), "dev1")

    def test_base_board_temperatures_skipped_on_non_owner_device(self):
        self._set_devices({"dev0": (1, 0)})
        files = {"/sys/class/drm/card1/device/pm_dev_attr": "0x1\n"}
        temp_metric = mock.Mock()
        self.interface.amdsmi_get_temp_metric = temp_metric
        with mock.patch("builtins.open", _sysfs_open(files)):
            result = self.helpers.get_base_board_temperatures("dev0", 0, logger=None)
        temp_metric.assert_not_called()
        self.assertTrue(result)
        self.assertTrue(all(value == "N/A" for value in result.values()))

    def test_base_board_temperatures_read_on_owner_device(self):
        # Inverse of the skip case: bit set -> sensor reads happen and values
        # flow through instead of a blanket N/A dict.
        self._set_devices({"dev0": (1, 0)})
        files = {"/sys/class/drm/card1/device/pm_dev_attr": "0x2\n"}
        self.interface.amdsmi_get_temp_metric = lambda handle, temp_type, metric: 45
        logger = mock.Mock()
        logger.is_json_format.return_value = False
        logger.is_csv_format.return_value = False
        logger.is_human_readable_format.return_value = True
        with mock.patch("builtins.open", _sysfs_open(files)):
            result = self.helpers.get_base_board_temperatures("dev0", 0, logger=logger)
        self.assertTrue(result)
        self.assertTrue(all(value == "45 \N{DEGREE SIGN}C" for value in result.values()))
