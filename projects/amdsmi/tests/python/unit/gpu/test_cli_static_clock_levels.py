#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``amd-smi static --clock`` level listing.

A clock in deep sleep lists its sleep frequency ahead of its levels. That row is
not a level, so the listing must be the same asleep or awake and use the level
numbers ``amd-smi set --clk-level`` takes.

In CSV every clock needs its own level columns, whichever clocks are selected.
"""

import argparse
import contextlib
import csv
import io
import os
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
STATIC_PATH = os.path.join(_CLI_DIR, "subcommands", "static.py") if _CLI_DIR else None
LOGGER_PATH = os.path.join(_CLI_DIR, "amdsmi_logger.py") if _CLI_DIR else None

_MHZ = 1000000
_ASLEEP = {
    "has_deep_sleep": True,
    "num_supported": 3,
    "current": 0,
    "frequency": [249 * _MHZ, 250 * _MHZ, 2400 * _MHZ],
}
_AWAKE = {
    "has_deep_sleep": False,
    "num_supported": 2,
    "current": 0,
    "frequency": [250 * _MHZ, 2400 * _MHZ],
}
_ONE_LEVEL = {"has_deep_sleep": False, "num_supported": 1, "current": 0, "frequency": [1650 * _MHZ]}


class _FakeLibraryException(Exception):
    def get_error_info(self):
        return str(self)


class _FakeAMDSMIHelpers:
    class SI_Unit:
        MICRO = _MHZ


class _FakeLogger:
    def __init__(self, json_format):
        self.json_format = json_format
        self.store_gpu_json_output = []

    def is_json_format(self):
        return self.json_format

    def is_csv_format(self):
        return False

    def store_output(self, _gpu, _key, value):
        self.store_gpu_json_output.append(value)

    def print_output(self, **_kwargs):
        pass


class _FakeHelpers:
    convert_clock_type = {"sys": 0, "mem": 1, "dcef": 2}

    def handle_gpus(self, args, _logger, _func):
        return False, args.gpu

    def get_gpu_id_from_device_handle(self, _handle):
        return 0

    def os_info(self):
        return "mock-os"

    def is_linux(self):
        return True

    def is_baremetal(self):
        return False

    def is_virtual_os(self):
        return True

    def is_hypervisor(self):
        return False

    def convert_SI_unit(self, value, unit_in):
        return value // unit_in


class TestCliStaticClockLevels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not STATIC_PATH or not os.path.isfile(STATIC_PATH):
            raise unittest.SkipTest(
                f"amd-smi CLI static.py not found (looked in {_CLI_DIR or amdsmi_path})"
            )
        cls.interface = fake_module("amdsmi.amdsmi_interface")
        exception = fake_module(
            "amdsmi.amdsmi_exception", AmdSmiLibraryException=_FakeLibraryException
        )
        stub_modules(
            cls,
            {
                "amdsmi": fake_module(
                    "amdsmi", amdsmi_interface=cls.interface, amdsmi_exception=exception
                ),
                "amdsmi.amdsmi_interface": cls.interface,
                "amdsmi.amdsmi_exception": exception,
                "amdsmi_helpers": fake_module("amdsmi_helpers", AMDSMIHelpers=_FakeAMDSMIHelpers),
                "amdsmi_cli_exceptions": fake_module(
                    "amdsmi_cli_exceptions", AmdSmiInvalidParameterException=Exception
                ),
            },
        )
        cls.static_module = load_cli_module("static_clock_levels_under_test", STATIC_PATH)
        cls.logger_module = load_cli_module("logger_for_static_clock_levels", LOGGER_PATH)

    def _static_clock(self, logger, tables):
        """Run ``static --clock`` for the clocks in *tables*; a clock mapped to None is unsupported."""
        by_type = {_FakeHelpers.convert_clock_type[clk]: table for clk, table in tables.items()}

        def _get_clk_freq(_gpu, clk_type):
            if by_type[clk_type] is None:
                raise _FakeLibraryException("mock: clock not supported")
            return dict(by_type[clk_type])

        self.interface.amdsmi_get_clk_freq = _get_clk_freq
        commands = object.__new__(self.static_module.StaticCommands)
        commands.logger = logger
        commands.helpers = _FakeHelpers()
        commands.group_check_printed = True
        args = argparse.Namespace(
            gpu=object(),
            asic=False,
            bus=False,
            vbios=False,
            driver=False,
            ras=False,
            vram=False,
            cache=False,
            board=False,
            process_isolation=False,
            clock=list(tables),
            mem_carveout=False,
            partition=False,
            numa=False,
        )
        commands.static_gpu(args)

    def _sys_clock(self, table, json_format=False):
        logger = _FakeLogger(json_format)
        self._static_clock(logger, {"sys": table})
        return logger.store_gpu_json_output[0]["clock"]["sys"]

    def _csv(self, tables):
        """The header and the single data row ``static --clock --csv`` prints."""
        logger = self.logger_module.AMDSMILogger(format="csv", helpers=_FakeHelpers())
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self._static_clock(logger, tables)
        rows = list(csv.reader(io.StringIO(stdout.getvalue().strip())))
        self.assertEqual(len(rows), 2)
        return rows[0], rows[1]

    def test_sleep_row_is_not_listed_as_a_level(self):
        levels = {"Level 0": "250 MHz", "Level 1": "2400 MHz"}
        self.assertEqual(self._sys_clock(_ASLEEP)["frequency_levels"], levels)
        self.assertEqual(self._sys_clock(_AWAKE)["frequency_levels"], levels)

    def test_json_levels_leave_out_the_sleep_row(self):
        levels = {
            "Level 0": {"value": "250", "unit": "MHz"},
            "Level 1": {"value": "2400", "unit": "MHz"},
        }
        self.assertEqual(self._sys_clock(_ASLEEP, json_format=True)["frequency_levels"], levels)
        self.assertEqual(self._sys_clock(_AWAKE, json_format=True)["frequency_levels"], levels)

    def test_current_level_is_not_available_while_asleep(self):
        self.assertEqual(self._sys_clock(_ASLEEP)["current_level"], "N/A")
        self.assertEqual(self._sys_clock(_AWAKE)["current_level"], 0)

    def test_current_level_is_numbered_like_the_listed_levels(self):
        table = dict(_ASLEEP, current=2)
        clock = self._sys_clock(table)
        self.assertEqual(clock["current_level"], 1)
        self.assertEqual(clock["frequency_levels"]["Level 1"], "2400 MHz")

    def test_csv_gives_each_clock_its_own_level_columns(self):
        header, row = self._csv({"sys": _ASLEEP, "mem": _ONE_LEVEL, "dcef": None})
        self.assertEqual(
            header,
            [
                "gpu",
                "sys_current_level",
                "sys_level_0",
                "sys_level_1",
                "mem_current_level",
                "mem_level_0",
                "dcef",
            ],
        )
        self.assertEqual(row, ["0", "N/A", "250 MHz", "2400 MHz", "0", "1650 MHz", "N/A"])

    def test_csv_columns_are_named_the_same_for_a_single_clock(self):
        header, row = self._csv({"sys": _AWAKE})
        self.assertEqual(header, ["gpu", "sys_current_level", "sys_level_0", "sys_level_1"])
        self.assertEqual(row, ["0", "0", "250 MHz", "2400 MHz"])
