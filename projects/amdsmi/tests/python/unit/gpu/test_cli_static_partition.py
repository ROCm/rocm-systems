#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``amd-smi static --partition``: accelerator/memory partition, pending state, and partition ID.

Drives ``StaticCommands.static_gpu`` with the library, logger and helpers stubbed, so it runs
without GPU hardware.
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
STATIC_PATH = os.path.join(_CLI_DIR, "subcommands", "static.py") if _CLI_DIR else None

_ACCEL_PARTITION_PROFILE = {"partition_profile": {"profile_type": "SPX"}}
_KFD_INFO = {"current_partition_id": 0}


class _FakeLibraryException(Exception):
    def get_error_info(self):
        return str(self)


class _FakeLogger:
    """Captures the ``values`` payload ``static_gpu`` stores per GPU."""

    def __init__(self, fmt):
        self._fmt = fmt
        self.captured_values = None
        self.store_gpu_json_output = []

    def is_json_format(self):
        return self._fmt == "json"

    def is_csv_format(self):
        return self._fmt == "csv"

    def is_human_readable_format(self):
        return self._fmt == "human"

    def store_output(self, _gpu, key, value):
        if key == "values":
            self.captured_values = value

    def print_output(self, *args, **kwargs):
        pass

    def store_multiple_device_output(self):
        pass


class _FakeHelpers:
    def __init__(self, memory_partition_config):
        # What the real interface returns for amdsmi_get_gpu_memory_partition_config,
        # or the exception it raises.
        self._memory_partition_config = memory_partition_config

    def handle_gpus(self, args, _logger, _func):
        return False, args.gpu

    def get_gpu_id_from_device_handle(self, _handle):
        return 0

    def os_info(self):
        return "mock-os"

    def check_required_groups(self):
        pass

    def is_linux(self):
        return True

    def is_baremetal(self):
        return False

    def is_virtual_os(self):
        return True

    def is_hypervisor(self):
        return False


class TestCliStaticPartition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not STATIC_PATH or not os.path.isfile(STATIC_PATH):
            raise unittest.SkipTest(
                f"amd-smi CLI static.py not found (looked in {_CLI_DIR or amdsmi_path})"
            )
        cls._memory_partition_config = {}

        def _get_memory_partition_config(_handle):
            value = cls._memory_partition_config
            if isinstance(value, Exception):
                raise value
            return value

        interface = fake_module(
            "amdsmi.amdsmi_interface",
            amdsmi_get_gpu_device_bdf=lambda _handle: "0000:00:00.0",
            amdsmi_get_gpu_accelerator_partition_profile=lambda _handle: _ACCEL_PARTITION_PROFILE,
            amdsmi_get_gpu_memory_partition=lambda _handle: "NPS1",
            amdsmi_get_gpu_memory_partition_config=_get_memory_partition_config,
            amdsmi_get_gpu_accelerator_partition_mem_alloc_mode=lambda _handle: "DYNAMIC",
            amdsmi_get_gpu_kfd_info=lambda _handle: _KFD_INFO,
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
                "amdsmi_helpers": fake_module("amdsmi_helpers", AMDSMIHelpers=object),
                "amdsmi_cli_exceptions": fake_module(
                    "amdsmi_cli_exceptions",
                    AmdSmiInvalidParameterException=type(
                        "AmdSmiInvalidParameterException", (Exception,), {}
                    ),
                ),
            },
        )
        cls.static_module = load_cli_module("static_partition_under_test", STATIC_PATH)

    def _run_partition(self, fmt, memory_partition_config):
        self.__class__._memory_partition_config = memory_partition_config
        commands = object.__new__(self.static_module.StaticCommands)
        commands.logger = _FakeLogger(fmt)
        commands.helpers = _FakeHelpers(memory_partition_config)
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
            clock=False,
            mem_carveout=False,
            partition=True,
            numa=False,
        )

        commands.static_gpu(args)

        if fmt == "json":
            return commands.logger.store_gpu_json_output[-1]["partition"]
        return commands.logger.captured_values["partition"]

    def test_reports_pending_partition_and_action(self):
        config = {"pending_mp_mode": "NPS2", "pending_action": "SYSTEM_REBOOT"}
        partition = self._run_partition("human", config)
        self.assertEqual(partition["accelerator_partition"], "SPX")
        self.assertEqual(partition["memory_partition"], "NPS1")
        self.assertEqual(partition["pending_partition"], "NPS2")
        self.assertEqual(partition["pending_action"], "SYSTEM_REBOOT")
        self.assertEqual(partition["partition_id"], 0)

    def test_no_pending_change_reports_none(self):
        # amdsmi_interface.amdsmi_get_gpu_memory_partition_config() already renames the
        # underlying UNKNOWN enum to "NONE"; static.py just passes it through unchanged.
        config = {"pending_mp_mode": "NONE", "pending_action": "NONE"}
        partition = self._run_partition("json", config)
        self.assertEqual(partition["pending_partition"], "NONE")
        self.assertEqual(partition["pending_action"], "NONE")

    def test_library_error_reports_na(self):
        partition = self._run_partition(
            "json", _FakeLibraryException("mock: pending state unavailable")
        )
        self.assertEqual(partition["pending_partition"], "N/A")
        self.assertEqual(partition["pending_action"], "N/A")
        # Unrelated fields are unaffected by the pending-state query failing.
        self.assertEqual(partition["accelerator_partition"], "SPX")
        self.assertEqual(partition["memory_partition"], "NPS1")
