#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pending memory partition state in ``amd-smi partition --memory``, ``amd-smi static
--partition`` and ``amd-smi set --memory-partition``.

The C library is stubbed, and so are the helper methods that probe the host. The commands,
the per-GPU loop and the logger are the real ones, so every test reads what a user sees.
"""

import argparse
import copy
import io
import json
import os
import types
import unittest
from contextlib import redirect_stdout

from common.common import cli_search_order, fake_module, find_cli_dir, load_cli_module, stub_modules

_CLI_DIR = find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
PARTITION_PATH = os.path.join(_CLI_DIR, "subcommands", "partition.py") if _CLI_DIR else None
STATIC_PATH = os.path.join(_CLI_DIR, "subcommands", "static.py") if _CLI_DIR else None
SET_VALUE_PATH = os.path.join(_CLI_DIR, "subcommands", "set_value.py") if _CLI_DIR else None

_STATUS_INVAL = 1
_STATUS_NOT_SUPPORTED = 2
_STATUS_NO_PERM = 10
_STATUS_NAMES = {
    _STATUS_INVAL: "AMDSMI_STATUS_INVAL",
    _STATUS_NOT_SUPPORTED: "AMDSMI_STATUS_NOT_SUPPORTED",
    _STATUS_NO_PERM: "AMDSMI_STATUS_NO_PERM",
}
# Stand-ins for the AmdSmiMemoryPartitionType members, which `set` looks up by name.
_MODES = {"NPS1": 1, "NPS2": 2, "NPS4": 4, "NPS8": 8}


def _config(pending_mp_mode, pending_action):
    """What amdsmi_get_gpu_memory_partition_config() returns for a GPU in NPS1."""
    return {
        "partition_caps": ["NPS1", "NPS2"],
        "mp_mode": "NPS1",
        "pending_mp_mode": pending_mp_mode,
        "pending_action": pending_action,
    }


# Device handles, which are also the GPU IDs. Not 0: the CLI reads a falsy handle as "no
# device selected".
_RELOAD_GPU = 1
_REBOOT_GPU = 2
_OLD_DRIVER_GPU = 3
_NO_PARTITION_GPU = 4
_OLD_PACKAGE_GPU = 5

# What the library reports for each GPU before a test changes it. One missing from the table
# has no memory partitions: every call on it fails.
_CONFIGS = {
    _RELOAD_GPU: _config("NPS2", "DRIVER_RELOAD"),
    # The pending mode is one amd-smi has no name for.
    _REBOOT_GPU: _config("UNKNOWN", "SYSTEM_REBOOT"),
    # The driver does not report pending changes.
    _OLD_DRIVER_GPU: _config("UNKNOWN", "UNKNOWN"),
    # An older amdsmi package returns the dictionary without the pending keys.
    _OLD_PACKAGE_GPU: {"partition_caps": ["NPS1", "NPS2"], "mp_mode": "NPS1"},
}


class _LibraryError(Exception):
    def __init__(self, err_code=_STATUS_NOT_SUPPORTED):
        super().__init__(f"stub amdsmi error {err_code}")
        self.err_code = err_code

    def get_error_code(self):
        return self.err_code

    def get_error_info(self, detailed=True):
        return _STATUS_NAMES[self.err_code]


# The stubbed library: what it reports for each GPU now, what it reports once a GPU took a
# request (when a test says so), and the calls made.
_STATE = {}
_AFTER_REQUEST = {}
_CONFIG_READS = []
_MODE_READS = []
_SET_CALLS = []


def _memory_partition_config(handle):
    _CONFIG_READS.append(handle)
    if handle not in _STATE:
        raise _LibraryError()
    return dict(_STATE[handle])


def _memory_partition(handle):
    """The older getter of the current mode alone."""
    _MODE_READS.append(handle)
    if handle not in _STATE:
        raise _LibraryError()
    return _STATE[handle]["mp_mode"]


def _set_memory_partition_mode(handle, mode):
    _SET_CALLS.append((handle, mode))
    if handle not in _STATE:
        raise _LibraryError()
    if handle in _AFTER_REQUEST:
        _STATE[handle] = _AFTER_REQUEST[handle]


def _fake_amdsmi_modules():
    """Stub ``amdsmi`` package so the CLI modules import cleanly."""
    wrapper = fake_module(
        "amdsmi.amdsmi_wrapper",
        AMDSMI_STATUS_INVAL=_STATUS_INVAL,
        AMDSMI_STATUS_NOT_SUPPORTED=_STATUS_NOT_SUPPORTED,
        AMDSMI_STATUS_NO_PERM=_STATUS_NO_PERM,
        # amdsmi_helpers reads these while its class body runs.
        AMDSMI_STATUS_UNEXPECTED_SIZE=42,
        AMDSMI_STATUS_UNEXPECTED_DATA=43,
    )
    interface = fake_module(
        "amdsmi.amdsmi_interface",
        amdsmi_wrapper=wrapper,
        AmdSmiLibraryException=_LibraryError,
        # Constants set_value.py binds at import time; the values are irrelevant here.
        AMDSMI_MAX_PPT_LIMIT=0,
        AMDSMI_MAX_UTIL=100,
        AmdSmiMemoryPartitionType=_MODES,
        amdsmi_get_gpu_device_bdf=lambda _handle: "0000:00:00.0",
        amdsmi_get_gpu_memory_partition_config=_memory_partition_config,
        amdsmi_get_gpu_memory_partition=_memory_partition,
        amdsmi_set_gpu_memory_partition_mode=_set_memory_partition_mode,
        amdsmi_get_gpu_accelerator_partition_profile=lambda _handle: {
            "partition_profile": {"profile_type": "SPX"}
        },
        amdsmi_get_gpu_accelerator_partition_mem_alloc_mode=lambda _handle: "CAPPING",
        amdsmi_get_gpu_kfd_info=lambda _handle: {"current_partition_id": 0},
    )
    exception = fake_module("amdsmi.amdsmi_exception", AmdSmiLibraryException=_LibraryError)
    amdsmi_pkg = fake_module("amdsmi", amdsmi_interface=interface, amdsmi_exception=exception)
    modules = {
        "amdsmi": amdsmi_pkg,
        "amdsmi.amdsmi_interface": interface,
        "amdsmi.amdsmi_exception": exception,
        "amdsmi.amdsmi_wrapper": wrapper,
        # amdsmi_helpers star-imports amdsmi_init, whose import initializes the library.
        "amdsmi_init": fake_module(
            "amdsmi_init",
            AMDSMI_INIT_FLAG=0,
            AMD_VENDOR_ID=0x1002,
            amdsmi_interface=interface,
            amdsmi_exception=exception,
        ),
    }
    # Dropped so they are imported afresh against the stub amdsmi.
    for name in ("amdsmi_helpers", "amdsmi_logger", "amdsmi_cli_exceptions", "BDF"):
        modules[name] = None
    return interface, modules


class _Helpers:
    """The slice of ``AMDSMIHelpers`` the three commands and the logger reach for.

    The loop that turns one invocation into one call per GPU and the error bookkeeping are
    the real ones; what would probe the host is answered here.
    """

    def __init__(self, helpers_module, errors_module):
        self._real = helpers_module.AMDSMIHelpers
        self.error_collector = errors_module.AmdSmiErrorCollector()

    def handle_gpus(self, args, logger, subcommand):
        return self._real.handle_gpus(self, args, logger, subcommand)

    def run_device_subcommand(self, subcommand, args, **device_kwarg):
        return self._real.run_device_subcommand(self, subcommand, args, **device_kwarg)

    def store_device_error(self, logger, device, key, message, exception=None, code=None):
        return self._real.store_device_error(self, logger, device, key, message, exception, code)

    def increment_set_count(self):
        pass

    def get_set_count(self):
        # Not the first set, so the interactive confirmation is skipped.
        return 2

    def get_gpu_id_from_device_handle(self, device_handle):
        return device_handle

    def check_required_groups(self):
        pass

    def os_info(self):
        return ("linux", "x86_64")

    def is_linux(self):
        return True

    def is_baremetal(self):
        return True

    def is_virtual_os(self):
        return False

    def is_hypervisor(self):
        return False

    def is_amd_hsmp_initialized(self):
        return False

    def is_amdgpu_initialized(self):
        return True


class _CliTestBase(unittest.TestCase):
    """Loads one CLI subcommand module and the real logger against the stubbed library."""

    MODULE_PATH = None
    MODULE_NAME = None

    @classmethod
    def setUpClass(cls):
        if not cls.MODULE_PATH or not os.path.isfile(cls.MODULE_PATH):
            raise unittest.SkipTest(f"amd-smi CLI {cls.MODULE_NAME} not found in {_CLI_DIR}")
        cls.interface, modules = _fake_amdsmi_modules()
        stub_modules(cls, modules)
        cls.module = load_cli_module(cls.MODULE_NAME, cls.MODULE_PATH, _CLI_DIR)
        # Imported here, not at the top: they must bind to the stub amdsmi registered above.
        import amdsmi_cli_exceptions
        import amdsmi_helpers
        import amdsmi_logger

        cls.errors_module = amdsmi_cli_exceptions
        cls.helpers_module = amdsmi_helpers
        cls.logger_module = amdsmi_logger

    def setUp(self):
        _STATE.clear()
        _STATE.update(copy.deepcopy(_CONFIGS))
        _AFTER_REQUEST.clear()
        del _CONFIG_READS[:]
        del _MODE_READS[:]
        del _SET_CALLS[:]

    def _command(self, command_type, output_format):
        command = object.__new__(command_type)
        command.helpers = _Helpers(self.helpers_module, self.errors_module)
        command.logger = self.logger_module.AMDSMILogger(
            format=output_format, destination="stdout", helpers=command.helpers
        )
        command.group_check_printed = True
        return command


class TestPartitionMemoryPending(_CliTestBase):
    """``amd-smi partition --memory``."""

    MODULE_PATH = PARTITION_PATH
    MODULE_NAME = "partition_pending_under_test"

    def _run(self, output_format, gpus):
        command = self._command(self.module.PartitionCommands, output_format)
        args = argparse.Namespace(gpu=list(gpus), current=False, memory=True, accelerator=False)
        printed = io.StringIO()
        with redirect_stdout(printed):
            command.partition(args)
        return printed.getvalue()

    def test_table_has_a_pending_mode_and_action_column(self):
        lines = self._run("human_readable", [_RELOAD_GPU]).strip().splitlines()

        self.assertEqual(
            [line.split() for line in lines],
            [
                ["MEMORY_PARTITION:"],
                [
                    "GPU_ID",
                    "MEMORY_PARTITION_CAPS",
                    "CURRENT_MEMORY_PARTITION",
                    "PENDING_MEMORY_PARTITION",
                    "PENDING_ACTION",
                ],
                ["1", "NPS1,NPS2", "NPS1", "NPS2", "DRIVER_RELOAD"],
            ],
        )

    def test_each_gpu_shows_what_the_library_reports(self):
        gpus = [_RELOAD_GPU, _REBOOT_GPU, _OLD_DRIVER_GPU, _NO_PARTITION_GPU, _OLD_PACKAGE_GPU]
        rows = self._run("human_readable", gpus).strip().splitlines()[2:]

        self.assertEqual(
            [row.split() for row in rows],
            [
                ["1", "NPS1,NPS2", "NPS1", "NPS2", "DRIVER_RELOAD"],
                ["2", "NPS1,NPS2", "NPS1", "UNKNOWN", "SYSTEM_REBOOT"],
                ["3", "NPS1,NPS2", "NPS1", "UNKNOWN", "UNKNOWN"],
                ["4", "N/A", "N/A", "N/A", "N/A"],
                ["5", "NPS1,NPS2", "NPS1", "UNKNOWN", "UNKNOWN"],
            ],
        )

    def test_json_adds_the_pending_keys_to_each_gpu(self):
        document = json.loads(self._run("json", [_REBOOT_GPU, _NO_PARTITION_GPU]))

        self.assertEqual(
            document,
            {
                "memory_partition": [
                    {
                        "gpu_id": 2,
                        "memory_partition_caps": "NPS1,NPS2",
                        "current_memory_partition": "NPS1",
                        "pending_memory_partition": "UNKNOWN",
                        "pending_action": "SYSTEM_REBOOT",
                    },
                    {
                        "gpu_id": 4,
                        "memory_partition_caps": "N/A",
                        "current_memory_partition": "N/A",
                        "pending_memory_partition": "N/A",
                        "pending_action": "N/A",
                    },
                ]
            },
        )

    def test_csv_appends_the_pending_columns(self):
        lines = self._run("csv", [_RELOAD_GPU, _OLD_PACKAGE_GPU]).split()

        self.assertEqual(
            lines,
            [
                "gpu_id,memory_partition_caps,current_memory_partition,"
                "pending_memory_partition,pending_action",
                '1,"NPS1,NPS2",NPS1,NPS2,DRIVER_RELOAD',
                '5,"NPS1,NPS2",NPS1,UNKNOWN,UNKNOWN',
            ],
        )


class TestStaticPartitionPending(_CliTestBase):
    """``amd-smi static --partition``."""

    MODULE_PATH = STATIC_PATH
    MODULE_NAME = "static_pending_under_test"

    def _run(self, output_format, gpus):
        command = self._command(self.module.StaticCommands, output_format)
        command.device_handles = list(gpus)
        command.cpu_handles = []
        # NIC discovery probes the host; this invocation is about GPUs.
        command._static_nics = lambda *args, **kwargs: False
        flags = "asic bus vbios driver ras vram cache board process_isolation clock mem_carveout"
        flags += " limit soc_pstate xgmi_plpd profile power_stabilization numa cuid"
        selectors = dict.fromkeys(flags.split(), False)
        selectors.update(partition=True, gpu=None, cpu=None, nic=None)
        printed = io.StringIO()
        with redirect_stdout(printed):
            command.static(argparse.Namespace(**selectors))
        return printed.getvalue()

    def test_json_partition_block_ends_with_the_pending_keys(self):
        document = json.loads(self._run("json", [_RELOAD_GPU, _NO_PARTITION_GPU]))

        self.assertEqual(
            [gpu["partition"] for gpu in document["gpu_data"]],
            [
                {
                    "accelerator_partition": "SPX",
                    "memory_partition": "NPS1",
                    "partition_id": 0,
                    "compute_partition_mem_alloc_mode": "CAPPING",
                    "pending_memory_partition": "NPS2",
                    "pending_action": "DRIVER_RELOAD",
                },
                {
                    "accelerator_partition": "SPX",
                    "memory_partition": "N/A",
                    "partition_id": 0,
                    "compute_partition_mem_alloc_mode": "CAPPING",
                    "pending_memory_partition": "N/A",
                    "pending_action": "N/A",
                },
            ],
        )

    def test_human_readable_lists_the_pending_fields_last(self):
        printed = self._run("human_readable", [_REBOOT_GPU, _OLD_PACKAGE_GPU])

        self.assertEqual(
            [line.strip() for line in printed.splitlines() if line.strip()],
            [
                "GPU: 2",
                "PARTITION:",
                "ACCELERATOR_PARTITION: SPX",
                "MEMORY_PARTITION: NPS1",
                "PARTITION_ID: 0",
                "COMPUTE_PARTITION_MEM_ALLOC_MODE: CAPPING",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: SYSTEM_REBOOT",
                "GPU: 5",
                "PARTITION:",
                "ACCELERATOR_PARTITION: SPX",
                "MEMORY_PARTITION: NPS1",
                "PARTITION_ID: 0",
                "COMPUTE_PARTITION_MEM_ALLOC_MODE: CAPPING",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )

    def test_csv_keeps_the_existing_columns_in_place(self):
        lines = self._run("csv", [_RELOAD_GPU, _NO_PARTITION_GPU]).split()

        self.assertEqual(
            lines,
            [
                "gpu,accelerator_partition,memory_partition,partition_id,"
                "compute_partition_mem_alloc_mode,pending_memory_partition,pending_action",
                "1,SPX,NPS1,0,CAPPING,NPS2,DRIVER_RELOAD",
                "4,SPX,N/A,0,CAPPING,N/A,N/A",
            ],
        )

    def test_current_and_pending_mode_come_from_one_config_call(self):
        self._run("json", [_RELOAD_GPU])

        self.assertEqual(_CONFIG_READS, [_RELOAD_GPU])
        self.assertEqual(_MODE_READS, [])


class _SetArgs(types.SimpleNamespace):
    """``set`` arguments: any option not given here reads as None (not passed)."""

    def __getattr__(self, name):
        return None


class TestSetMemoryPartitionPending(_CliTestBase):
    """``amd-smi set --memory-partition``."""

    MODULE_PATH = SET_VALUE_PATH
    MODULE_NAME = "set_value_pending_under_test"

    def _run(self, output_format, gpus, mode):
        self.command = self._command(self.module.SetValueCommands, output_format)
        self.command.device_handles = list(gpus)
        printed = io.StringIO()
        with redirect_stdout(printed):
            self.command.set_gpu(_SetArgs(gpu=list(gpus), memory_partition=mode))
        return printed.getvalue()

    def _lines(self, gpus, mode):
        printed = self._run("human_readable", gpus, mode)
        return [line.strip() for line in printed.splitlines() if line.strip()]

    def test_request_shows_the_state_the_library_reports_after_it(self):
        _AFTER_REQUEST[_OLD_DRIVER_GPU] = _config("NPS2", "SYSTEM_REBOOT")

        self.assertEqual(
            self._lines([_OLD_DRIVER_GPU], "NPS2"),
            [
                "GPU: 3",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: NPS2",
                "PENDING_ACTION: SYSTEM_REBOOT",
            ],
        )
        self.assertEqual(_SET_CALLS, [(_OLD_DRIVER_GPU, _MODES["NPS2"])])

    def test_request_on_a_driver_that_does_not_report_shows_unknown(self):
        self.assertEqual(
            self._lines([_OLD_DRIVER_GPU], "NPS2"),
            [
                "GPU: 3",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )

    def test_request_for_the_active_mode_shows_a_change_that_stays_pending(self):
        # amdgpu drivers before the cancel fix keep the earlier request.
        self.assertEqual(
            self._lines([_RELOAD_GPU], "NPS1"),
            [
                "GPU: 1",
                "MEMORY_PARTITION: Memory partition is already NPS1",
                "PENDING_MEMORY_PARTITION: NPS2",
                "PENDING_ACTION: DRIVER_RELOAD",
            ],
        )
        self.assertEqual(_SET_CALLS, [(_RELOAD_GPU, _MODES["NPS1"])])

    def test_request_for_the_active_mode_shows_a_change_the_driver_dropped(self):
        # The driver stops reporting a change it cancelled.
        _AFTER_REQUEST[_RELOAD_GPU] = _config("UNKNOWN", "UNKNOWN")

        self.assertEqual(
            self._lines([_RELOAD_GPU], "NPS1"),
            [
                "GPU: 1",
                "MEMORY_PARTITION: Memory partition is already NPS1",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )

    def test_failed_request_keeps_the_record_shape(self):
        self.assertEqual(
            self._lines([_NO_PARTITION_GPU], "NPS2"),
            [
                "GPU: 4",
                "MEMORY_PARTITION: [AMDSMI_STATUS_NOT_SUPPORTED] Unable to set memory partition "
                "to NPS2",
                "PENDING_MEMORY_PARTITION: N/A",
                "PENDING_ACTION: N/A",
            ],
        )
        self.assertTrue(self.command.helpers.error_collector.has_errors)

    def test_each_gpu_of_one_run_shows_its_own_state(self):
        _AFTER_REQUEST[_OLD_DRIVER_GPU] = _config("NPS2", "DRIVER_RELOAD")

        self.assertEqual(
            self._lines([_OLD_DRIVER_GPU, _NO_PARTITION_GPU, _REBOOT_GPU], "NPS2"),
            [
                "GPU: 3",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: NPS2",
                "PENDING_ACTION: DRIVER_RELOAD",
                "GPU: 4",
                "MEMORY_PARTITION: [AMDSMI_STATUS_NOT_SUPPORTED] Unable to set memory partition "
                "to NPS2",
                "PENDING_MEMORY_PARTITION: N/A",
                "PENDING_ACTION: N/A",
                "GPU: 2",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: SYSTEM_REBOOT",
            ],
        )

    def test_json_record_adds_the_pending_keys(self):
        _AFTER_REQUEST[_OLD_DRIVER_GPU] = _config("NPS2", "DRIVER_RELOAD")

        self.assertEqual(
            json.loads(self._run("json", [_OLD_DRIVER_GPU], "NPS2")),
            [
                {
                    "gpu": 3,
                    "memory_partition": "Successfully requested memory partition NPS2",
                    "pending_memory_partition": "NPS2",
                    "pending_action": "DRIVER_RELOAD",
                }
            ],
        )

    def test_csv_gives_failed_and_successful_requests_the_same_columns(self):
        _AFTER_REQUEST[_OLD_DRIVER_GPU] = _config("NPS2", "DRIVER_RELOAD")

        # `set` prints one CSV table per GPU.
        tables = self._run("csv", [_OLD_DRIVER_GPU, _NO_PARTITION_GPU], "NPS2").split("\n\n")

        self.assertEqual(
            [table.splitlines() for table in tables if table.strip()],
            [
                [
                    "gpu,memory_partition,pending_memory_partition,pending_action",
                    "3,Successfully requested memory partition NPS2,NPS2,DRIVER_RELOAD",
                ],
                [
                    "gpu,memory_partition,pending_memory_partition,pending_action",
                    "4,[AMDSMI_STATUS_NOT_SUPPORTED] Unable to set memory partition to NPS2,N/A,N/A",
                ],
            ],
        )

    def test_state_unreadable_after_a_successful_request_is_unknown(self):
        # The request went through; only the read after it fails.
        reads = iter([_config("UNKNOWN", "UNKNOWN")])

        def _first_read_only(_handle):
            try:
                return next(reads)
            except StopIteration:
                raise _LibraryError() from None

        self.interface.amdsmi_get_gpu_memory_partition_config = _first_read_only
        self.addCleanup(
            setattr,
            self.interface,
            "amdsmi_get_gpu_memory_partition_config",
            _memory_partition_config,
        )

        self.assertEqual(
            self._lines([_OLD_DRIVER_GPU], "NPS2"),
            [
                "GPU: 3",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )
        self.assertFalse(self.command.helpers.error_collector.has_errors)

    def test_older_amdsmi_package_without_pending_keys_shows_unknown(self):
        self.assertEqual(
            self._lines([_OLD_PACKAGE_GPU], "NPS2"),
            [
                "GPU: 5",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )

    def _reject_requests_with(self, status):
        def _rejected(_handle, _mode):
            raise _LibraryError(status)

        self.interface.amdsmi_set_gpu_memory_partition_mode = _rejected
        self.addCleanup(
            setattr,
            self.interface,
            "amdsmi_set_gpu_memory_partition_mode",
            _set_memory_partition_mode,
        )

    def test_rejected_mode_keeps_the_record_shape(self):
        self._reject_requests_with(_STATUS_INVAL)

        self.assertEqual(
            self._lines([_RELOAD_GPU], "NPS8"),
            [
                "Valid Memory partition Modes: NPS1,NPS2",
                "GPU: 1",
                "MEMORY_PARTITION: [AMDSMI_STATUS_INVAL] Unable to set memory partition to NPS8",
                "PENDING_MEMORY_PARTITION: NPS2",
                "PENDING_ACTION: DRIVER_RELOAD",
            ],
        )

    def test_missing_privileges_keep_the_record_shape(self):
        self._reject_requests_with(_STATUS_NO_PERM)
        command = self._command(self.module.SetValueCommands, "human_readable")
        printed = io.StringIO()

        with redirect_stdout(printed), self.assertRaises(PermissionError):
            command.set_gpu(_SetArgs(gpu=[_RELOAD_GPU], memory_partition="NPS2"))

        self.assertEqual(
            [line.strip() for line in printed.getvalue().splitlines() if line.strip()],
            [
                "GPU: 1",
                "MEMORY_PARTITION: [AMDSMI_STATUS_NO_PERM] Command requires elevation",
                "PENDING_MEMORY_PARTITION: NPS2",
                "PENDING_ACTION: DRIVER_RELOAD",
            ],
        )
