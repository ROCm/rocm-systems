#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Multi-GPU ``set``/``reset`` print one JSON/CSV document; ``set`` hints stay off stdout.

Drives the real ``set_gpu``/``reset`` handlers and the real ``AMDSMILogger`` over three
fake GPUs, with the compiled ``amdsmi`` package stubbed.
"""

import contextlib
import csv
import io
import json
import os
import types
import unittest

try:
    from common.common import (
        cli_search_order,
        fake_module,
        find_cli_dir,
        load_cli_module,
        stub_modules,
    )
except (ImportError, FileNotFoundError):  # pragma: no cover - harness/install unavailable
    cli_search_order = None
    find_cli_dir = None

_CLI_DIR = (
    find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
    if find_cli_dir and cli_search_order
    else None
)

# Distinct stand-ins; set_value.py and reset.py only compare against the wrapper constants.
_STATUS_INVAL = 1
_STATUS_NOT_SUPPORTED = 2
_STATUS_NO_PERM = 10
_GPUS = ["gpu0", "gpu1", "gpu2"]

_SET_OPTIONS = (
    "fan",
    "perf_level",
    "profile",
    "perf_determinism",
    "compute_partition",
    "memory_partition",
    "power_cap",
    "soc_pstate",
    "xgmi_plpd",
    "process_isolation",
    "clk_limit",
    "clk_level",
    "ptl_status",
    "ptl_format",
    "mem_carveout",
    "compute_partition_mem_alloc_mode",
    "power_stabilization_configure",
    "ampp_activate",
    "ampp_configure",
)
_RESET_OPTIONS = (
    "gpureset",
    "clocks",
    "fans",
    "profile",
    "xgmierr",
    "perf_determinism",
    "power_cap",
    "clean_local_data",
    "mem_carveout",
    "gtt",
)


class _FakeLibraryException(Exception):
    def __init__(self, err_code):
        super().__init__(f"status {err_code}")
        self._err_code = err_code

    def get_error_code(self):
        return self._err_code

    def get_error_info(self, detailed=True):
        return f"STATUS_{self._err_code}"


def _raise(code):
    def _call(*_args):
        raise _FakeLibraryException(code)

    return _call


def _fake_amdsmi():
    wrapper = fake_module(
        "amdsmi.amdsmi_wrapper",
        AMDSMI_STATUS_INVAL=_STATUS_INVAL,
        AMDSMI_STATUS_NOT_SUPPORTED=_STATUS_NOT_SUPPORTED,
        AMDSMI_STATUS_NO_PERM=_STATUS_NO_PERM,
        AMDSMI_STATUS_SETTING_UNAVAILABLE=99,
    )
    interface = fake_module(
        "amdsmi.amdsmi_interface",
        AMDSMI_MAX_PPT_LIMIT=0,
        AMDSMI_MAX_UTIL=100,
        amdsmi_wrapper=wrapper,
        AmdSmiDevPerfLevel={"AUTO": "AUTO", "LOW": "LOW", "HIGH": "HIGH"},
        AmdSmiMemoryPartitionType={"NPS1": "NPS1"},
        amdsmi_get_gpu_device_bdf=lambda handle: f"0000:0{handle[-1]}:00.0",
    )
    exception = fake_module("amdsmi.amdsmi_exception", AmdSmiLibraryException=_FakeLibraryException)
    package = fake_module("amdsmi", amdsmi_interface=interface, amdsmi_exception=exception)
    return {
        "amdsmi": package,
        "amdsmi.amdsmi_interface": interface,
        "amdsmi.amdsmi_exception": exception,
        "amdsmi.amdsmi_wrapper": wrapper,
        "amdsmi_helpers": fake_module(
            "amdsmi_helpers", AMDSMIHelpers=type("AMDSMIHelpers", (), {})
        ),
    }


class _ErrorCollector:
    def __init__(self):
        self.codes = []

    def record(self, code):
        self.codes.append(int(code))

    def record_library_error(self, code):
        self.codes.append(code)


class _Helpers:
    """Stands in for ``AMDSMIHelpers``; ``handle_gpus`` mirrors the real device loop."""

    def __init__(self):
        self.error_collector = _ErrorCollector()

    def check_required_groups(self):
        pass

    def is_baremetal(self):
        return True

    def get_gpu_id_from_device_handle(self, handle):
        return int(handle[len("gpu") :])

    def get_perf_levels(self):
        return (["AUTO", "LOW", "HIGH", "UNKNOWN"], "")

    def increment_set_count(self):
        pass

    def get_set_count(self):
        # Past the first set, so the interactive reload warning is not shown.
        return 2

    def store_device_error(self, logger, device, key, message, exception=None, code=None):
        logger.store_output(device, key, message)
        if exception is not None:
            self.error_collector.record_library_error(exception.get_error_code())
        else:
            self.error_collector.record(code)

    def handle_gpus(self, args, logger, subcommand):
        if isinstance(args.gpu, list):
            if len(args.gpu) > 1:
                for handle in args.gpu:
                    subcommand(args, multiple_devices=True, gpu=handle)
                logger.print_output(multiple_device_enabled=True)
                return True, args.gpu
            args.gpu = args.gpu[0]
        return False, args.gpu


def _args(options, gpu, **values):
    namespace = dict.fromkeys(options)
    namespace.update(values)
    return types.SimpleNamespace(gpu=gpu, **namespace)


class _HandlerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _CLI_DIR:
            raise unittest.SkipTest("amd-smi CLI not found in source or install")
        modules = _fake_amdsmi()
        stub_modules(cls, modules)
        cls.interface = modules["amdsmi.amdsmi_interface"]
        subcommands = os.path.join(_CLI_DIR, "subcommands")
        cls.logger_module = load_cli_module(
            "amdsmi_logger_under_test",
            os.path.join(_CLI_DIR, "amdsmi_logger.py"),
            sys_path_dir=_CLI_DIR,
        )
        cls.set_module = load_cli_module(
            "set_value_under_test", os.path.join(subcommands, "set_value.py"), sys_path_dir=_CLI_DIR
        )
        cls.reset_module = load_cli_module(
            "reset_under_test", os.path.join(subcommands, "reset.py"), sys_path_dir=_CLI_DIR
        )

    def _run(self, commands_cls, method, output_format, args, stdout=None):
        helpers = _Helpers()
        commands = commands_cls()
        commands.logger = self.logger_module.AMDSMILogger(
            format=output_format, destination="stdout", helpers=helpers
        )
        commands.helpers = helpers
        commands.group_check_printed = True
        commands.device_handles = list(_GPUS)
        stdout = io.StringIO() if stdout is None else stdout
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            getattr(commands, method)(args)
        return stdout.getvalue(), stderr.getvalue()

    def _set(self, output_format, gpu=None, stdout=None, **values):
        args = _args(_SET_OPTIONS, list(_GPUS) if gpu is None else gpu, **values)
        return self._run(
            self.set_module.SetValueCommands, "set_gpu", output_format, args, stdout=stdout
        )

    def _reset(self, output_format, **values):
        args = _args(_RESET_OPTIONS, list(_GPUS), **values)
        return self._run(self.reset_module.ResetCommands, "reset", output_format, args)


class TestMultiGpuSetOneDocument(_HandlerCase):
    def test_error_on_every_gpu_prints_one_json_array(self):
        self.interface.amdsmi_set_soc_pstate = _raise(_STATUS_NOT_SUPPORTED)
        stdout, _ = self._set("json", soc_pstate=99)
        self.assertEqual([entry["gpu"] for entry in json.loads(stdout)], [0, 1, 2])

    def test_error_on_every_gpu_prints_one_csv_table(self):
        self.interface.amdsmi_set_soc_pstate = _raise(_STATUS_NOT_SUPPORTED)
        stdout, _ = self._set("csv", soc_pstate=99)
        rows = [row for row in csv.reader(io.StringIO(stdout)) if row]
        self.assertEqual(rows[0][0], "gpu")
        self.assertEqual([row[0] for row in rows[1:]], ["0", "1", "2"])

    def test_success_on_every_gpu_prints_one_json_array(self):
        self.interface.amdsmi_set_gpu_perf_level = lambda _handle, _level: None
        stdout, _ = self._set("json", perf_level="AUTO")
        self.assertEqual([entry["gpu"] for entry in json.loads(stdout)], [0, 1, 2])

    def test_single_gpu_still_prints_its_result(self):
        self.interface.amdsmi_set_gpu_perf_level = lambda _handle, _level: None
        stdout, _ = self._set("json", gpu=["gpu0"], perf_level="AUTO")
        self.assertEqual([entry["gpu"] for entry in json.loads(stdout)], [0])

    def test_no_perm_aborts_without_printing_a_partial_document(self):
        self.interface.amdsmi_get_gpu_memory_partition_config = lambda _handle: {
            "partition_caps": ["NPS1"],
            "mp_mode": "NPS1",
        }
        self.interface.amdsmi_set_gpu_memory_partition_mode = _raise(_STATUS_NO_PERM)
        stdout = io.StringIO()
        with self.assertRaises(PermissionError):
            self._set("json", stdout=stdout, memory_partition="NPS1")
        self.assertEqual(stdout.getvalue(), "")


class TestMultiGpuResetOneDocument(_HandlerCase):
    def test_error_on_every_gpu_prints_one_json_array(self):
        self.interface.amdsmi_reset_gpu_fan = _raise(_STATUS_NOT_SUPPORTED)
        stdout, _ = self._reset("json", fans=True)
        self.assertEqual([entry["gpu"] for entry in json.loads(stdout)], [0, 1, 2])

    def test_error_on_every_gpu_prints_one_csv_table(self):
        self.interface.amdsmi_reset_gpu_fan = _raise(_STATUS_NOT_SUPPORTED)
        stdout, _ = self._reset("csv", fans=True)
        rows = [row for row in csv.reader(io.StringIO(stdout)) if row]
        self.assertEqual(rows[0][0], "gpu")
        self.assertEqual([row[0] for row in rows[1:]], ["0", "1", "2"])


class TestSetHints(_HandlerCase):
    def setUp(self):
        self.interface.amdsmi_set_soc_pstate = _raise(_STATUS_INVAL)
        self.interface.amdsmi_get_soc_pstate = lambda _handle: {
            "policies": [{"policy_id": 0, "policy_description": "default"}]
        }

    def test_human_readable_hint_goes_to_stderr_with_gpu_prefix(self):
        stdout, stderr = self._set("human_readable", soc_pstate=99)
        self.assertNotIn("Valid SOC P-State Policies", stdout)
        for gpu_id in (0, 1, 2):
            self.assertIn(f"GPU {gpu_id}: Valid SOC P-State Policies: [0: default]", stderr)

    def test_json_output_has_no_hint(self):
        stdout, stderr = self._set("json", soc_pstate=99)
        self.assertEqual(len(json.loads(stdout)), 3)
        self.assertNotIn("Valid SOC P-State Policies", stderr)

    def test_single_gpu_hint_is_prefixed(self):
        _, stderr = self._set("human_readable", gpu=["gpu0"], soc_pstate=99)
        self.assertIn("GPU 0: Valid SOC P-State Policies: [0: default]", stderr)
