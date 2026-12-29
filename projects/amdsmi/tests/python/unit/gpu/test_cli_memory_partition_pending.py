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
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from common.common import (
    add_class_cleanup,
    cli_search_order,
    fake_module,
    find_cli_dir,
    load_cli_module,
    stub_modules,
)

_CLI_DIR = find_cli_dir(*cli_search_order(str(Path(__file__).parent)))
_SUBCOMMANDS_DIR = Path(_CLI_DIR) / "subcommands" if _CLI_DIR else None
PARTITION_PATH = _SUBCOMMANDS_DIR / "partition.py" if _SUBCOMMANDS_DIR else None
STATIC_PATH = _SUBCOMMANDS_DIR / "static.py" if _SUBCOMMANDS_DIR else None
SET_VALUE_PATH = _SUBCOMMANDS_DIR / "set_value.py" if _SUBCOMMANDS_DIR else None

_STATUS_INVAL = 1
_STATUS_NOT_SUPPORTED = 2
_STATUS_NO_PERM = 10
_STATUS_BUSY = 30
_STATUS_NAMES = {
    _STATUS_INVAL: "AMDSMI_STATUS_INVAL",
    _STATUS_NOT_SUPPORTED: "AMDSMI_STATUS_NOT_SUPPORTED",
    _STATUS_NO_PERM: "AMDSMI_STATUS_NO_PERM",
    _STATUS_BUSY: "AMDSMI_STATUS_BUSY",
}
# Stand-ins for the AmdSmiMemoryPartitionType members, which `set` looks up by name.
_MODES = {"NPS1": 1, "NPS2": 2, "NPS4": 4, "NPS8": 8}


def _config(pending_mp_mode: str, pending_action: str, *, mp_mode: str = "NPS1") -> dict:
    """What amdsmi_get_gpu_memory_partition_config() returns."""
    return {
        "partition_caps": ["NPS1", "NPS2", "NPS4"],
        "mp_mode": mp_mode,
        "pending_mp_mode": pending_mp_mode,
        "pending_action": pending_action,
    }


# Device handles, which are also the GPU IDs. Not 0: the CLI reads a falsy handle as "no
# device selected".
_RELOAD_GPU = 1
_REBOOT_GPU = 2
_UNREPORTED_GPU = 3
_NO_PARTITION_GPU = 4
_OLD_PACKAGE_GPU = 5
_NPS4_GPU = 6

# What the library reports for each GPU unless a test says otherwise. One missing from the
# table has no memory partitions: every call on it fails.
_CONFIGS = {
    _RELOAD_GPU: _config("NPS2", "DRIVER_RELOAD"),
    # The pending mode is one amd-smi has no name for.
    _REBOOT_GPU: _config("UNKNOWN", "SYSTEM_REBOOT"),
    # The driver does not report pending changes.
    _UNREPORTED_GPU: _config("UNKNOWN", "UNKNOWN"),
    # An older amdsmi package returns the dictionary without the pending keys.
    _OLD_PACKAGE_GPU: {"partition_caps": ["NPS1", "NPS2", "NPS4"], "mp_mode": "NPS1"},
    _NPS4_GPU: _config("NPS2", "DRIVER_RELOAD", mp_mode="NPS4"),
}


class _LibraryError(Exception):
    def __init__(self, err_code: int = _STATUS_NOT_SUPPORTED) -> None:
        super().__init__(f"stub amdsmi error {err_code}")
        self.err_code = err_code

    def get_error_code(self) -> int:
        return self.err_code

    def get_error_info(self, detailed: bool = True) -> str:
        return _STATUS_NAMES[self.err_code]


# The stubbed library. _READS lists what the successive config reads of each GPU return: the
# last entry repeats, and None is a read that fails. _REQUEST_STATUS is the status a request
# on a GPU fails with. _CALLS records the memory partition reads and requests, in order.
_READS = {}
_REQUEST_STATUS = {}
_CALLS = []


def _memory_partition_config(handle: int) -> dict:
    _CALLS.append(("config", handle))
    reads = _READS.get(handle)
    if not reads:
        raise _LibraryError()
    config = reads.pop(0) if len(reads) > 1 else reads[0]
    if config is None:
        raise _LibraryError()
    return copy.deepcopy(config)


def _memory_partition(handle: int) -> str:
    """The older getter of the current mode alone."""
    _CALLS.append(("mode", handle))
    if handle not in _READS:
        raise _LibraryError()
    return _READS[handle][0]["mp_mode"]


def _set_memory_partition_mode(handle: int, mode: int) -> None:
    _CALLS.append(("set", handle, mode))
    if handle not in _READS:
        raise _LibraryError()
    if handle in _REQUEST_STATUS:
        raise _LibraryError(_REQUEST_STATUS[handle])


def _items(records: list) -> list:
    """The (key, value) pairs of each record in order, which dict equality ignores."""
    return [list(record.items()) for record in records]


def _fake_amdsmi_modules() -> dict:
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
    return modules


class _Helpers:
    """The slice of ``AMDSMIHelpers`` the three commands and the logger reach for.

    The loop that turns one invocation into one call per GPU and the error bookkeeping are
    the real ones; what would probe the host is answered here.
    """

    def __init__(self, helpers_module: types.ModuleType, errors_module: types.ModuleType) -> None:
        self._real = helpers_module.AMDSMIHelpers
        self.error_collector = errors_module.AmdSmiErrorCollector()

    def handle_gpus(self, *args: object, **kwargs: object) -> tuple:
        return self._real.handle_gpus(self, *args, **kwargs)

    def run_device_subcommand(self, *args: object, **kwargs: object) -> None:
        self._real.run_device_subcommand(self, *args, **kwargs)

    def store_device_error(self, *args: object, **kwargs: object) -> None:
        self._real.store_device_error(self, *args, **kwargs)

    def increment_set_count(self) -> None:
        pass

    def get_set_count(self) -> int:
        # Not the first set, so the interactive confirmation is skipped.
        return 2

    def get_gpu_id_from_device_handle(self, device_handle: int) -> int:
        return device_handle

    def os_info(self) -> str:
        return "Linux Baremetal"

    def is_linux(self) -> bool:
        return True

    def is_baremetal(self) -> bool:
        return True

    def is_hypervisor(self) -> bool:
        return False

    def is_amd_hsmp_initialized(self) -> bool:
        return False

    def is_amdgpu_initialized(self) -> bool:
        return True


class _CliTestBase(unittest.TestCase):
    """Loads one CLI subcommand module and the real logger against the stubbed library."""

    MODULE_PATH = None
    MODULE_NAME = None

    @classmethod
    def setUpClass(cls) -> None:
        if cls.MODULE_PATH is None or not cls.MODULE_PATH.is_file():
            raise unittest.SkipTest(f"amd-smi CLI {cls.MODULE_NAME} not found in {_CLI_DIR}")
        stub_modules(cls, _fake_amdsmi_modules())
        # The CLI modules import their siblings by bare name.
        if _CLI_DIR not in sys.path:
            sys.path.insert(0, _CLI_DIR)
            add_class_cleanup(cls, sys.path.remove, _CLI_DIR)
        cls.module = load_cli_module(cls.MODULE_NAME, str(cls.MODULE_PATH))
        # Imported here, not at the top: they must bind to the stub amdsmi registered above.
        import amdsmi_cli_exceptions
        import amdsmi_helpers
        import amdsmi_logger

        cls.errors_module = amdsmi_cli_exceptions
        cls.helpers_module = amdsmi_helpers
        cls.logger_module = amdsmi_logger

    def setUp(self) -> None:
        _READS.clear()
        _READS.update({gpu: [config] for gpu, config in _CONFIGS.items()})
        _REQUEST_STATUS.clear()
        del _CALLS[:]

    def _command(self, command_type: type, output_format: str):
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

    def _run(self, output_format: str, gpus: list) -> str:
        command = self._command(self.module.PartitionCommands, output_format)
        args = argparse.Namespace(gpu=list(gpus), current=False, memory=True, accelerator=False)
        printed = io.StringIO()
        with redirect_stdout(printed):
            command.partition(args)
        return printed.getvalue()

    def test_table_shows_what_the_library_reports_for_each_gpu(self) -> None:
        gpus = [
            _RELOAD_GPU,
            _REBOOT_GPU,
            _UNREPORTED_GPU,
            _NO_PARTITION_GPU,
            _OLD_PACKAGE_GPU,
            _NPS4_GPU,
        ]
        lines = self._run("human_readable", gpus).strip().splitlines()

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
                ["1", "NPS1,NPS2,NPS4", "NPS1", "NPS2", "DRIVER_RELOAD"],
                ["2", "NPS1,NPS2,NPS4", "NPS1", "UNKNOWN", "SYSTEM_REBOOT"],
                ["3", "NPS1,NPS2,NPS4", "NPS1", "UNKNOWN", "UNKNOWN"],
                ["4", "N/A", "N/A", "N/A", "N/A"],
                ["5", "NPS1,NPS2,NPS4", "NPS1", "UNKNOWN", "UNKNOWN"],
                ["6", "NPS1,NPS2,NPS4", "NPS4", "NPS2", "DRIVER_RELOAD"],
            ],
        )

    def test_json_appends_the_pending_keys_to_each_gpu(self) -> None:
        document = json.loads(self._run("json", [_REBOOT_GPU, _NO_PARTITION_GPU]))

        self.assertEqual(list(document), ["memory_partition"])
        self.assertEqual(
            _items(document["memory_partition"]),
            _items(
                [
                    {
                        "gpu_id": 2,
                        "memory_partition_caps": "NPS1,NPS2,NPS4",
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
            ),
        )

    def test_csv_appends_the_pending_columns(self) -> None:
        lines = self._run("csv", [_RELOAD_GPU, _OLD_PACKAGE_GPU]).split()

        self.assertEqual(
            lines,
            [
                "gpu_id,memory_partition_caps,current_memory_partition,"
                "pending_memory_partition,pending_action",
                '1,"NPS1,NPS2,NPS4",NPS1,NPS2,DRIVER_RELOAD',
                '5,"NPS1,NPS2,NPS4",NPS1,UNKNOWN,UNKNOWN',
            ],
        )


class TestStaticPartitionPending(_CliTestBase):
    """``amd-smi static --partition``."""

    MODULE_PATH = STATIC_PATH
    MODULE_NAME = "static_pending_under_test"

    def _run(self, output_format: str, gpus: list) -> str:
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

    def test_json_partition_block_ends_with_the_pending_keys(self) -> None:
        document = json.loads(self._run("json", [_NPS4_GPU, _NO_PARTITION_GPU]))

        self.assertEqual(
            _items([gpu["partition"] for gpu in document["gpu_data"]]),
            _items(
                [
                    {
                        "accelerator_partition": "SPX",
                        "memory_partition": "NPS4",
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
                ]
            ),
        )

    def test_human_readable_lists_the_pending_fields_last(self) -> None:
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

    def test_csv_keeps_the_existing_columns_in_place(self) -> None:
        lines = self._run("csv", [_NPS4_GPU, _NO_PARTITION_GPU]).split()

        self.assertEqual(
            lines,
            [
                "gpu,accelerator_partition,memory_partition,partition_id,"
                "compute_partition_mem_alloc_mode,pending_memory_partition,pending_action",
                "6,SPX,NPS4,0,CAPPING,NPS2,DRIVER_RELOAD",
                "4,SPX,N/A,0,CAPPING,N/A,N/A",
            ],
        )

    def test_current_and_pending_mode_come_from_one_config_call(self) -> None:
        self._run("json", [_RELOAD_GPU])

        self.assertEqual(_CALLS, [("config", _RELOAD_GPU)])


class _SetArgs(types.SimpleNamespace):
    """``set`` arguments: any option not given here reads as None (not passed)."""

    def __getattr__(self, name: str) -> None:
        return None


class TestSetMemoryPartitionPending(_CliTestBase):
    """``amd-smi set --memory-partition``."""

    MODULE_PATH = SET_VALUE_PATH
    MODULE_NAME = "set_value_pending_under_test"

    def _run(self, output_format: str, gpus: list, mode: str) -> str:
        self.command = self._command(self.module.SetValueCommands, output_format)
        self.command.device_handles = list(gpus)
        printed = io.StringIO()
        with redirect_stdout(printed):
            self.command.set_gpu(_SetArgs(gpu=list(gpus), memory_partition=mode))
        return printed.getvalue()

    def _lines(self, gpus: list, mode: str) -> list:
        printed = self._run("human_readable", gpus, mode)
        return [line.strip() for line in printed.splitlines() if line.strip()]

    def _assert_read_request_read(self, gpu: int, mode: str) -> None:
        """The record of a request must come from a read made after it."""
        self.assertEqual(_CALLS, [("config", gpu), ("set", gpu, _MODES[mode]), ("config", gpu)])

    def test_request_shows_the_state_the_library_reports_after_it(self) -> None:
        _READS[_UNREPORTED_GPU] = [_config("UNKNOWN", "UNKNOWN"), _config("NPS2", "SYSTEM_REBOOT")]

        self.assertEqual(
            self._lines([_UNREPORTED_GPU], "NPS2"),
            [
                "GPU: 3",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: NPS2",
                "PENDING_ACTION: SYSTEM_REBOOT",
            ],
        )
        self._assert_read_request_read(_UNREPORTED_GPU, "NPS2")

    def test_request_on_a_driver_that_does_not_report_shows_unknown(self) -> None:
        self.assertEqual(
            self._lines([_UNREPORTED_GPU], "NPS2"),
            [
                "GPU: 3",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )

    def test_request_for_the_active_mode_shows_a_change_that_stays_pending(self) -> None:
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
        self._assert_read_request_read(_RELOAD_GPU, "NPS1")

    def test_request_for_the_active_mode_shows_unknown_once_nothing_is_reported(self) -> None:
        # A driver that cancels the pending change stops reporting it.
        _READS[_RELOAD_GPU] = [_config("NPS2", "DRIVER_RELOAD"), _config("UNKNOWN", "UNKNOWN")]

        self.assertEqual(
            self._lines([_RELOAD_GPU], "NPS1"),
            [
                "GPU: 1",
                "MEMORY_PARTITION: Memory partition is already NPS1",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )

    def test_failed_request_keeps_the_record_shape(self) -> None:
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

    def test_each_gpu_of_one_run_shows_its_own_state(self) -> None:
        _READS[_UNREPORTED_GPU] = [_config("UNKNOWN", "UNKNOWN"), _config("NPS2", "DRIVER_RELOAD")]

        self.assertEqual(
            self._lines([_UNREPORTED_GPU, _NO_PARTITION_GPU, _REBOOT_GPU], "NPS2"),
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

    def test_json_record_ends_with_the_pending_keys(self) -> None:
        _READS[_UNREPORTED_GPU] = [_config("UNKNOWN", "UNKNOWN"), _config("NPS2", "DRIVER_RELOAD")]

        self.assertEqual(
            _items(json.loads(self._run("json", [_UNREPORTED_GPU], "NPS2"))),
            _items(
                [
                    {
                        "gpu": 3,
                        "memory_partition": "Successfully requested memory partition NPS2",
                        "pending_memory_partition": "NPS2",
                        "pending_action": "DRIVER_RELOAD",
                    }
                ]
            ),
        )

    def test_csv_gives_failed_and_successful_requests_the_same_columns(self) -> None:
        _READS[_UNREPORTED_GPU] = [_config("UNKNOWN", "UNKNOWN"), _config("NPS2", "DRIVER_RELOAD")]

        # `set` prints one CSV table per GPU.
        tables = self._run("csv", [_UNREPORTED_GPU, _NO_PARTITION_GPU], "NPS2").split("\n\n")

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

    def test_state_unreadable_after_a_successful_request_is_unknown(self) -> None:
        # The request went through; only the read after it fails. What was pending before the
        # request must not be shown as the state after it.
        _READS[_RELOAD_GPU] = [_config("NPS2", "DRIVER_RELOAD"), None]

        self.assertEqual(
            self._lines([_RELOAD_GPU], "NPS4"),
            [
                "GPU: 1",
                "MEMORY_PARTITION: Successfully requested memory partition NPS4",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )
        self._assert_read_request_read(_RELOAD_GPU, "NPS4")
        self.assertFalse(self.command.helpers.error_collector.has_errors)

    def test_older_amdsmi_package_without_pending_keys_shows_unknown(self) -> None:
        self.assertEqual(
            self._lines([_OLD_PACKAGE_GPU], "NPS2"),
            [
                "GPU: 5",
                "MEMORY_PARTITION: Successfully requested memory partition NPS2",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )

    def test_older_package_without_pending_keys_shows_unknown_after_refusal(self) -> None:
        _REQUEST_STATUS[_OLD_PACKAGE_GPU] = _STATUS_BUSY
        self.assertEqual(
            self._lines([_OLD_PACKAGE_GPU], "NPS2"),
            [
                "GPU: 5",
                "MEMORY_PARTITION: [AMDSMI_STATUS_BUSY] Unable to set memory partition to NPS2",
                "PENDING_MEMORY_PARTITION: UNKNOWN",
                "PENDING_ACTION: UNKNOWN",
            ],
        )

    def _refuse_request(self, status: int, *, readable_after: bool = True) -> None:
        """Make the request on the reload GPU fail; the read after it differs from the one before."""
        _REQUEST_STATUS[_RELOAD_GPU] = status
        after = _config("NPS4", "SYSTEM_REBOOT") if readable_after else None
        _READS[_RELOAD_GPU] = [_config("NPS2", "DRIVER_RELOAD"), after]

    def _lines_without_privileges(self) -> list:
        """What a request prints before the command raises for missing privileges."""
        command = self._command(self.module.SetValueCommands, "human_readable")
        printed = io.StringIO()
        with redirect_stdout(printed), self.assertRaises(PermissionError):
            command.set_gpu(_SetArgs(gpu=[_RELOAD_GPU], memory_partition="NPS2"))
        return [line.strip() for line in printed.getvalue().splitlines() if line.strip()]

    def test_rejected_mode_shows_the_state_read_after_the_request(self) -> None:
        self._refuse_request(_STATUS_INVAL)

        self.assertEqual(
            self._lines([_RELOAD_GPU], "NPS8"),
            [
                "Valid Memory partition Modes: NPS1,NPS2,NPS4",
                "GPU: 1",
                "MEMORY_PARTITION: [AMDSMI_STATUS_INVAL] Unable to set memory partition to NPS8",
                "PENDING_MEMORY_PARTITION: NPS4",
                "PENDING_ACTION: SYSTEM_REBOOT",
            ],
        )
        self._assert_read_request_read(_RELOAD_GPU, "NPS8")

    def test_rejected_mode_with_an_unreadable_state_shows_not_available(self) -> None:
        self._refuse_request(_STATUS_INVAL, readable_after=False)

        self.assertEqual(
            self._lines([_RELOAD_GPU], "NPS8"),
            [
                "Valid Memory partition Modes: NPS1,NPS2,NPS4",
                "GPU: 1",
                "MEMORY_PARTITION: [AMDSMI_STATUS_INVAL] Unable to set memory partition to NPS8",
                "PENDING_MEMORY_PARTITION: N/A",
                "PENDING_ACTION: N/A",
            ],
        )
        self._assert_read_request_read(_RELOAD_GPU, "NPS8")

    def test_refused_request_shows_the_state_read_after_the_request(self) -> None:
        self._refuse_request(_STATUS_BUSY)

        self.assertEqual(
            self._lines([_RELOAD_GPU], "NPS2"),
            [
                "GPU: 1",
                "MEMORY_PARTITION: [AMDSMI_STATUS_BUSY] Unable to set memory partition to NPS2",
                "PENDING_MEMORY_PARTITION: NPS4",
                "PENDING_ACTION: SYSTEM_REBOOT",
            ],
        )
        self._assert_read_request_read(_RELOAD_GPU, "NPS2")
        self.assertTrue(self.command.helpers.error_collector.has_errors)

    def test_missing_privileges_show_the_state_read_after_the_request(self) -> None:
        self._refuse_request(_STATUS_NO_PERM)

        self.assertEqual(
            self._lines_without_privileges(),
            [
                "GPU: 1",
                "MEMORY_PARTITION: [AMDSMI_STATUS_NO_PERM] Command requires elevation",
                "PENDING_MEMORY_PARTITION: NPS4",
                "PENDING_ACTION: SYSTEM_REBOOT",
            ],
        )
        self._assert_read_request_read(_RELOAD_GPU, "NPS2")

    def test_missing_privileges_with_an_unreadable_state_show_not_available(self) -> None:
        self._refuse_request(_STATUS_NO_PERM, readable_after=False)

        self.assertEqual(
            self._lines_without_privileges(),
            [
                "GPU: 1",
                "MEMORY_PARTITION: [AMDSMI_STATUS_NO_PERM] Command requires elevation",
                "PENDING_MEMORY_PARTITION: N/A",
                "PENDING_ACTION: N/A",
            ],
        )
        self._assert_read_request_read(_RELOAD_GPU, "NPS2")
