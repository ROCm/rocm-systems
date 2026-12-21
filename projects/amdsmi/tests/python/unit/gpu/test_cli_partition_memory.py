#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``amd-smi partition --memory``: the PENDING_PARTITION/PENDING_ACTION column wiring.

Drives ``PartitionCommands.partition(memory=True)`` with the library, logger and helpers
stubbed, so it runs without GPU hardware. ``static --partition`` has its own coverage
(test_cli_static_partition.py) for the same fields reached through a different command.
"""

import argparse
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
PARTITION_PATH = os.path.join(_CLI_DIR, "subcommands", "partition.py") if _CLI_DIR else None


class _FakeLibraryException(Exception):
    def get_error_info(self):
        return str(self)


class _FakeLogger:
    """Minimal ``self.logger`` stub for the ``--memory`` table/json path."""

    def __init__(self, fmt):
        self._fmt = fmt
        self.store_memory_partition_json_output = []
        self.multiple_device_output = None

    def is_json_format(self):
        return self._fmt == "json"

    def is_csv_format(self):
        return self._fmt == "csv"

    def combine_arrays_to_json(self):
        pass

    def print_output(self, *args, **kwargs):
        pass

    def clear_multiple_devices_output(self):
        pass


class _FakeHelpers:
    def __init__(self, memory_partition_config):
        self._memory_partition_config = memory_partition_config

    def check_required_groups(self):
        pass

    def get_gpu_id_from_device_handle(self, _handle):
        return 0


class TestCliPartitionMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PARTITION_PATH or not os.path.isfile(PARTITION_PATH):
            raise unittest.SkipTest(
                f"amd-smi CLI partition.py not found (looked in {_CLI_DIR or amdsmi_path})"
            )
        cls._memory_partition_config = {}

        def _get_memory_partition_config(_handle):
            value = cls._memory_partition_config
            if isinstance(value, Exception):
                raise value
            return value

        interface = fake_module(
            "amdsmi.amdsmi_interface",
            amdsmi_get_gpu_memory_partition_config=_get_memory_partition_config,
        )
        exception = fake_module(
            "amdsmi.amdsmi_exception", AmdSmiLibraryException=_FakeLibraryException
        )
        stub_modules(
            cls,
            {
                "amdsmi": fake_module(
                    "amdsmi", amdsmi_interface=interface, amdsmi_exception=exception
                ),
                "amdsmi.amdsmi_interface": interface,
                "amdsmi.amdsmi_exception": exception,
            },
        )
        cls.partition_module = load_cli_module("partition_memory_under_test", PARTITION_PATH)

    def _run_memory(self, fmt, memory_partition_config):
        self.__class__._memory_partition_config = memory_partition_config
        commands = object.__new__(self.partition_module.PartitionCommands)
        commands.logger = _FakeLogger(fmt)
        commands.helpers = _FakeHelpers(memory_partition_config)
        commands.group_check_printed = True
        args = argparse.Namespace(gpu=["gpu0"], current=False, memory=True, accelerator=False)

        commands.partition(args)

        if fmt == "json":
            return commands.logger.store_memory_partition_json_output[0]
        return commands.logger.multiple_device_output[0]

    def test_reports_pending_partition_and_action(self):
        config = {
            "partition_caps": ["NPS1", "NPS2"],
            "mp_mode": "NPS1",
            "pending_mp_mode": "NPS2",
            "pending_action": "SYSTEM_REBOOT",
        }
        row = self._run_memory("human", config)
        self.assertEqual(row["current_memory_partition"], "NPS1")
        self.assertEqual(row["pending_partition"], "NPS2")
        self.assertEqual(row["pending_action"], "SYSTEM_REBOOT")

    def test_no_pending_change_reports_none(self):
        config = {
            "partition_caps": ["NPS1", "NPS2"],
            "mp_mode": "NPS1",
            "pending_mp_mode": "NONE",
            "pending_action": "NONE",
        }
        row = self._run_memory("json", config)
        self.assertEqual(row["pending_partition"], "NONE")
        self.assertEqual(row["pending_action"], "NONE")

    def test_library_error_reports_na(self):
        row = self._run_memory("json", _FakeLibraryException("mock: pending state unavailable"))
        self.assertEqual(row["memory_partition_caps"], "N/A")
        self.assertEqual(row["current_memory_partition"], "N/A")
        self.assertEqual(row["pending_partition"], "N/A")
        self.assertEqual(row["pending_action"], "N/A")
