#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Column alignment of board temperatures in ``amd-smi monitor``.

Drives ``MonitorCommands.monitor`` with the C library and the helpers stubbed
and the real ``AMDSMILogger``, so the table is the one the CLI prints. The
header and the row are built in two places, ``monitor.py`` and
``amdsmi_logger.py``; each temperature must land under its own sensor's name.
"""

import argparse
import contextlib
import io
import os
import re
import types
import unittest

from common.common import (
    amdsmi_path,
    cli_search_order,
    fake_module,
    find_cli_dir,
    load_cli_module,
    stub_modules,
)

_CLI_DIR = find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
MONITOR_PATH = os.path.join(_CLI_DIR, "subcommands", "monitor.py") if _CLI_DIR else None
LOGGER_PATH = os.path.join(_CLI_DIR, "amdsmi_logger.py") if _CLI_DIR else None

# In the order the sensors are read, which is not alphabetical: a header sorted
# by name would put every value below under another sensor.
GPU_BOARD_TEMPS = {
    "NODE_RETIMER_X": "11",
    "NODE_OAM_X_IBC": "22",
    "VDDCR_VDD0": "33",
    "NODE_IBC_1": "44",
}
BASE_BOARD_TEMPS = {
    "UBB_FPGA": "55",
    "AMC_THERMAL_FPGA_DX": "66",
    "AMC_THERMAL_SENSOR_1": "77",
    "IBC": "88",
}


class _FakeLibraryException(Exception):
    def get_error_info(self):
        return "mock error"


class _FakeHelpers:
    def is_virtual_os(self):
        return False

    def check_required_groups(self):
        pass

    def get_gpu_id_from_device_handle(self, _handle):
        return 0

    def _get_metric_version_and_partition_info(self, *_args, **_kwargs):
        return {"partition_id": 0, "num_partition": "N/A"}

    def get_gpu_board_temperatures(self, *_args, **_kwargs):
        return dict(GPU_BOARD_TEMPS)

    def get_base_board_temperatures(self, *_args, **_kwargs):
        return dict(BASE_BOARD_TEMPS)


def _fake_modules():
    interface = fake_module(
        "amdsmi.amdsmi_interface",
        amdsmi_get_gpu_metrics_info=lambda _handle: {},
        _NA_amdsmi_get_gpu_metrics_info=lambda: {},
    )
    exception = fake_module("amdsmi.amdsmi_exception", AmdSmiLibraryException=_FakeLibraryException)
    helpers = types.ModuleType("amdsmi_helpers")
    helpers.AMDSMIHelpers = _FakeHelpers
    return {
        "amdsmi": fake_module("amdsmi", amdsmi_interface=interface, amdsmi_exception=exception),
        "amdsmi.amdsmi_interface": interface,
        "amdsmi.amdsmi_exception": exception,
        "amdsmi_helpers": helpers,
    }


def _monitor_args(**overrides):
    defaults = dict(
        gpu=object(),
        watch=False,
        watch_time=None,
        iterations=None,
        loglevel="INFO",
        power_usage=False,
        temperature=False,
        base_board_temps=False,
        gpu_board_temps=False,
        gfx=False,
        mem=False,
        encoder=False,
        decoder=False,
        ecc=False,
        vram_usage=False,
        pcie=False,
        process=False,
        violation=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestMonitorBoardTempColumns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MONITOR_PATH or not os.path.isfile(MONITOR_PATH):
            raise unittest.SkipTest(
                f"amd-smi CLI monitor.py not found (looked in {_CLI_DIR or amdsmi_path})"
            )
        stub_modules(cls, _fake_modules())
        cls.logger_module = load_cli_module("amdsmi_logger_under_test_monitor", LOGGER_PATH)
        cls.monitor_module = load_cli_module("monitor_under_test_board_temps", MONITOR_PATH)

    def _monitor_table(self, **board_args):
        """The header line and the single row ``amd-smi monitor`` prints."""
        helpers = _FakeHelpers()
        commands = object.__new__(self.monitor_module.MonitorCommands)
        commands.helpers = helpers
        commands.logger = self.logger_module.AMDSMILogger(helpers=helpers)
        commands.group_check_printed = True
        commands.device_handles = []

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            commands.monitor(_monitor_args(**board_args))

        lines = stdout.getvalue().splitlines()
        self.assertEqual(len(lines), 2, lines)
        return lines

    def _assert_columns(self, header, row, expected):
        """Columns are right-aligned: each value must end where its sensor's name ends."""
        for sensor, value in expected.items():
            table = f"{sensor}:\n{header}\n{row}"
            name = re.search(rf"(?<!\S){re.escape(sensor)}(?!\S)", header)
            self.assertIsNotNone(name, table)
            end = name.end()
            self.assertGreaterEqual(len(row), end, table)
            self.assertEqual(row[:end].split()[-1:], [value], table)
            self.assertTrue(row[:end].endswith(value), table)
            self.assertIn(row[end : end + 1], ("", " "), table)

    def test_gpu_board_values_sit_under_their_sensor(self):
        header, row = self._monitor_table(gpu_board_temps=True)

        self._assert_columns(header, row, GPU_BOARD_TEMPS)

    def test_base_board_values_sit_under_their_sensor(self):
        header, row = self._monitor_table(base_board_temps=True)

        self._assert_columns(header, row, BASE_BOARD_TEMPS)

    def test_both_boards_together(self):
        header, row = self._monitor_table(gpu_board_temps=True, base_board_temps=True)

        self._assert_columns(header, row, {**GPU_BOARD_TEMPS, **BASE_BOARD_TEMPS})
        self.assertEqual(header.split()[:2], ["GPU", "XCP"])
