#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Multi-GPU ``set``/``reset`` print one JSON/CSV document; ``set`` hints stay off stdout.

Drives the real ``set_value``/``reset`` handlers and the real ``AMDSMILogger`` over three
fake GPUs, with the compiled ``amdsmi`` package stubbed.
"""

import collections
import contextlib
import csv
import enum
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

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
_STATUS_SETTING_UNAVAILABLE = 3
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
)
_AmppConfigure = collections.namedtuple("_AmppConfigure", "file_path profile_name fields")
_ClkLevel = collections.namedtuple("_ClkLevel", "clk_type perf_levels")
_ClkLimit = collections.namedtuple("_ClkLimit", "clk_type lim_type val")
_PowerCap = collections.namedtuple("_PowerCap", "pwr_type watts")
_PowerStabilization = collections.namedtuple("_PowerStabilization", "tokens file_path")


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
    )
    interface = fake_module(
        "amdsmi.amdsmi_interface",
        AMDSMI_MAX_PPT_LIMIT=0,
        AMDSMI_MAX_UTIL=100,
        amdsmi_wrapper=wrapper,
        AmdSmiDevPerfLevel=enum.Enum("AmdSmiDevPerfLevel", "AUTO MANUAL"),
        AmdSmiClkType=enum.Enum("AmdSmiClkType", "SYS MEM PCIE DF SOC"),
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
            "amdsmi_helpers",
            AMDSMIHelpers=type(
                "AMDSMIHelpers",
                (),
                {
                    "is_valid_ampp_field_name": staticmethod(lambda name: isinstance(name, str)),
                    "parse_ampp_field_value": staticmethod(lambda value: value),
                },
            ),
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
    """Stands in for ``AMDSMIHelpers``. With several GPUs, ``handle_gpus`` calls the
    subcommand for each GPU with ``multiple_devices=True``, lets any exception propagate,
    and prints the logger output once at the end."""

    def __init__(self):
        self.error_collector = _ErrorCollector()

    def is_baremetal(self):
        return True

    def is_amdgpu_initialized(self):
        return True

    def is_amd_hsmp_initialized(self):
        return False

    def get_gpu_id_from_device_handle(self, handle):
        return int(handle[len("gpu") :])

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


class _PipedStdout(io.StringIO):
    """Block-buffered stdout sharing ``terminal`` with stderr, as with ``2>&1 | cat``:
    text reaches ``terminal`` only when flushed."""

    def __init__(self, terminal):
        super().__init__()
        self._terminal = terminal

    def flush(self):
        self._terminal.write(self.getvalue())
        self.seek(0)
        self.truncate()


_AMPP_SECTION = {
    "profiles": [{"name": "p0", "is_writable": True, "fields": [{"name": "f0", "value": 1}]}]
}


def _ampp_file(test, sections, key="ampp"):
    """Write an ``amd-smi static --json``-shaped replay file with one ``key`` section per GPU."""
    gpu_data = [{"gpu": gpu_id, key: section} for gpu_id, section in enumerate(sections)]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump({"gpu_data": gpu_data}, handle)
    test.addCleanup(os.unlink, handle.name)
    return handle.name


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
        cls.exceptions = sys.modules[cls.set_module.AmdSmiInvalidFilePathException.__module__]

    def _run(self, commands_cls, method, output_format, args, stdout=None, stderr=None):
        helpers = _Helpers()
        self.helpers = helpers
        commands = commands_cls()
        commands.logger = self.logger_module.AMDSMILogger(
            format=output_format, destination="stdout", helpers=helpers
        )
        commands.helpers = helpers
        commands.group_check_printed = True
        commands.device_handles = list(_GPUS)
        stdout = io.StringIO() if stdout is None else stdout
        stderr = io.StringIO() if stderr is None else stderr
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            getattr(commands, method)(args)
        return stdout.getvalue(), stderr.getvalue()

    def _set(self, output_format, gpu=None, stdout=None, stderr=None, **values):
        args = _args(_SET_OPTIONS, list(_GPUS) if gpu is None else gpu, **values)
        return self._run(
            self.set_module.SetValueCommands,
            "set_value",
            output_format,
            args,
            stdout=stdout,
            stderr=stderr,
        )

    def _reset(self, output_format, **values):
        args = _args(_RESET_OPTIONS, list(_GPUS), **values)
        return self._run(self.reset_module.ResetCommands, "reset", output_format, args)


class TestMultiGpuOneJsonDocument(_HandlerCase):
    def test_every_gpu_prints_one_json_array(self):
        ampp_file = _ampp_file(self, [_AMPP_SECTION] * len(_GPUS))
        not_supported = [_STATUS_NOT_SUPPORTED] * len(_GPUS)
        cases = (
            # (name, command, stubbed call, stub, option values, expected recorded codes)
            ("set soc_pstate error", self._set, "amdsmi_set_soc_pstate",
             _raise(_STATUS_NOT_SUPPORTED), {"soc_pstate": 99}, not_supported),
            ("set perf_level", self._set, "amdsmi_set_gpu_perf_level",
             lambda *_: None, {"perf_level": "AUTO"}, []),
            ("set perf_determinism", self._set, "amdsmi_set_gpu_perf_determinism_mode",
             lambda *_: None, {"perf_determinism": 1000}, []),
            ("set ampp_configure @file", self._set, "amdsmi_configure_ampp_profile",
             lambda *_: None, {"ampp_configure": _AmppConfigure(ampp_file, None, None)}, []),
            ("reset fans", self._reset, "amdsmi_reset_gpu_fan",
             lambda *_: None, {"fans": True}, []),
        )  # fmt: skip
        for name, command, call, stub, values, codes in cases:
            with self.subTest(name):
                setattr(self.interface, call, stub)
                stdout, _ = command("json", **values)
                self.assertEqual([entry["gpu"] for entry in json.loads(stdout)], [0, 1, 2])
                self.assertEqual(self.helpers.error_collector.codes, codes)


class TestMultiGpuSetOneDocument(_HandlerCase):
    def test_error_on_every_gpu_prints_one_csv_table(self):
        self.interface.amdsmi_set_soc_pstate = _raise(_STATUS_NOT_SUPPORTED)
        stdout, _ = self._set("csv", soc_pstate=99)
        rows = [row for row in csv.reader(io.StringIO(stdout)) if row]
        self.assertEqual(rows[0][0], "gpu")
        self.assertEqual([row[0] for row in rows[1:]], ["0", "1", "2"])
        self.assertEqual(self.helpers.error_collector.codes, [_STATUS_NOT_SUPPORTED] * 3)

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
        self.interface.AmdSmiAcceleratorPartitionMemAllocModeType = {"MODE0": 0}
        self.interface.amdsmi_set_gpu_accelerator_partition_mem_alloc_mode = _raise(_STATUS_NO_PERM)
        for values in ({"memory_partition": "NPS1"}, {"compute_partition_mem_alloc_mode": "MODE0"}):
            with self.subTest(**values):
                stdout = io.StringIO()
                with self.assertRaises(PermissionError):
                    self._set("json", stdout=stdout, **values)
                self.assertEqual(stdout.getvalue(), "")

    def test_bad_ampp_file_entry_aborts_before_any_gpu_is_written(self):
        # GPU 1 has no AMPP data; GPU 0 must not be written before that is found.
        ampp_file = _ampp_file(self, [_AMPP_SECTION, "N/A", _AMPP_SECTION])
        written = []
        self.interface.amdsmi_configure_ampp_profile = lambda handle, *_: written.append(handle)
        stdout = io.StringIO()
        with self.assertRaises(self.exceptions.AmdSmiInvalidFilePathException):
            self._set("json", stdout=stdout, ampp_configure=_AmppConfigure(ampp_file, None, None))
        self.assertEqual(written, [])
        self.assertEqual(stdout.getvalue(), "")


class TestMultiGpuResetOneDocument(_HandlerCase):
    def test_error_on_every_gpu_prints_one_json_array(self):
        self.interface.amdsmi_reset_gpu_fan = _raise(_STATUS_NOT_SUPPORTED)
        stdout, _ = self._reset("json", fans=True)
        self.assertEqual([entry["gpu"] for entry in json.loads(stdout)], [0, 1, 2])
        self.assertEqual(self.helpers.error_collector.codes, [_STATUS_NOT_SUPPORTED] * 3)

    def test_error_on_every_gpu_prints_one_csv_table(self):
        self.interface.amdsmi_reset_gpu_fan = _raise(_STATUS_NOT_SUPPORTED)
        stdout, _ = self._reset("csv", fans=True)
        rows = [row for row in csv.reader(io.StringIO(stdout)) if row]
        self.assertEqual(rows[0][0], "gpu")
        self.assertEqual([row[0] for row in rows[1:]], ["0", "1", "2"])
        self.assertEqual(self.helpers.error_collector.codes, [_STATUS_NOT_SUPPORTED] * 3)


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

    def test_hints_print_after_all_results(self):
        for gpu, gpu_ids in ((None, [0, 1, 2]), (["gpu0"], [0])):
            with self.subTest(gpu_ids=gpu_ids):
                terminal = io.StringIO()
                stdout = _PipedStdout(terminal)
                self._set("human_readable", gpu=gpu, stdout=stdout, stderr=terminal, soc_pstate=99)
                stdout.flush()  # what interpreter exit does
                lines = terminal.getvalue().splitlines()
                results = [i for i, line in enumerate(lines) if "Unable to set soc pstate" in line]
                hints = [i for i, line in enumerate(lines) if "Valid SOC P-State Policies" in line]
                self.assertEqual(len(results), len(gpu_ids))
                self.assertGreater(min(hints), max(results))
                self.assertEqual(
                    lines[min(hints) :],
                    [
                        f"GPU {gpu_id}: Valid SOC P-State Policies: [0: default]"
                        for gpu_id in gpu_ids
                    ],
                )

    def test_hints_print_on_a_host_with_amd_cpus(self):
        with mock.patch.object(_Helpers, "is_amd_hsmp_initialized", lambda _self: True):
            _, stderr = self._set("human_readable", cpu=None, core=None, soc_pstate=99)
        for gpu_id in (0, 1, 2):
            self.assertIn(f"GPU {gpu_id}: Valid SOC P-State Policies: [0: default]", stderr)

    def test_json_and_csv_output_have_no_hint(self):
        for output_format in ("json", "csv"):
            with self.subTest(output_format):
                stdout, stderr = self._set(output_format, soc_pstate=99)
                self.assertNotIn("Valid SOC P-State Policies", stdout + stderr)
                if output_format == "json":
                    self.assertEqual([entry["gpu"] for entry in json.loads(stdout)], [0, 1, 2])

    def test_each_gpu_hint_reports_its_own_valid_levels(self):
        self.interface.amdsmi_set_gpu_perf_level = lambda *_: None
        levels = {"gpu0": 2, "gpu1": 3, "gpu2": 4}
        self.interface.amdsmi_get_gpu_pci_bandwidth = lambda handle: {
            "transfer_rate": {"num_supported": levels[handle]}
        }
        _, stderr = self._set("human_readable", clk_level=_ClkLevel("pcie", [7]))
        for gpu_id in (0, 1, 2):
            self.assertIn(f"GPU {gpu_id}: Valid levels for pcie: 0-{gpu_id + 1}\n", stderr)
        invalid_value = int(self.exceptions.AmdSmiExitCode.INVALID_PARAMETER_VALUE)
        self.assertEqual(self.helpers.error_collector.codes, [invalid_value] * 3)

    def test_single_gpu_hint_is_prefixed(self):
        _, stderr = self._set("human_readable", gpu=["gpu0"], soc_pstate=99)
        self.assertIn("GPU 0: Valid SOC P-State Policies: [0: default]", stderr)


class TestEveryMultiGpuExitPrintsOneJsonDocument(_HandlerCase):
    """Each row reaches one per-GPU exit of ``set_gpu``/``reset`` on three GPUs."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        interface = cls.interface
        interface.amdsmi_wrapper.AMDSMI_STATUS_SETTING_UNAVAILABLE = _STATUS_SETTING_UNAVAILABLE
        interface.AmdSmiComputePartitionType = enum.Enum("AmdSmiComputePartitionType", "SPX")
        interface.AmdSmiAcceleratorPartitionMemAllocModeType = {"MODE0": 0}
        interface.AmdSmiPtlData = enum.Enum("AmdSmiPtlData", "I8 F16 BF16")
        interface.AmdSmiPowerProfilePresetMasks = enum.Enum(
            "AmdSmiPowerProfilePresetMasks", "BOOTUP_DEFAULT"
        )
        interface.AmdSmiPowerCapType = enum.Enum("AmdSmiPowerCapType", "AMDSMI_POWER_CAP_TYPE_PPT0")

    def _assert_one_document(self, cases):
        for name, command, calls, helpers, values, codes in cases:
            with self.subTest(name), contextlib.ExitStack() as stack:
                for call, stub in calls.items():
                    stack.enter_context(mock.patch.object(self.interface, call, stub, create=True))
                for method, stub in helpers.items():
                    stack.enter_context(mock.patch.object(_Helpers, method, stub, create=True))
                stdout, _ = command("json", **values)
                self.assertEqual([entry["gpu"] for entry in json.loads(stdout)], [0, 1, 2])
                self.assertEqual(self.helpers.error_collector.codes, codes)

    def test_set_exits(self):
        exit_codes = self.exceptions.AmdSmiExitCode
        invalid = [int(exit_codes.INVALID_PARAMETER_VALUE)] * 3
        unavailable = [int(exit_codes.DEVICE_INTERFACE_UNAVAILABLE)] * 3
        not_supported = [_STATUS_NOT_SUPPORTED] * 3
        ok = lambda *_: None  # noqa: E731
        fail = _raise(_STATUS_NOT_SUPPORTED)
        hwmon = {"detect_gpu_od": lambda *_: (False, None)}
        gpu_od = {"detect_gpu_od": lambda *_: (True, "/gpu_od")}
        profiles = {
            "get_power_profile_name_mapping": lambda *_: {"COMPUTE": 1},
            "parse_available_profiles": lambda *_: ["COMPUTE"],
        }
        presets = {"amdsmi_get_gpu_power_profile_presets": lambda *_: {"available_profiles": 1}}
        accelerator = {
            "get_accelerator_choices_types_indices": lambda *_: (
                [],
                {"profile_types": ["SPX"], "profile_indices": ["0"]},
            )
        }
        memory = {
            "amdsmi_get_gpu_memory_partition_config": lambda *_: {
                "partition_caps": ["NPS1", "NPS4"],
                "mp_mode": "NPS4",
            }
        }
        manual = {"amdsmi_set_gpu_perf_level": ok}
        pcie = {
            **manual,
            "amdsmi_get_gpu_pci_bandwidth": lambda *_: {"transfer_rate": {"num_supported": 2}},
        }
        sclk = {**manual, "amdsmi_get_clk_freq": lambda *_: {"num_supported": 2}}
        clock_info = {"amdsmi_get_clock_info": lambda *_: {"min_clk": 100, "max_clk": 200}}
        carveout = {
            "amdsmi_get_gpu_uma_carveout_info": lambda *_: {
                "options": [{"description": "small"}, {"description": "large"}],
                "current_index": 0,
            }
        }
        ampp_profiles = {
            "amdsmi_get_ampp_profiles": lambda *_: (None, [{"name": "p0", "is_writable": True}])
        }
        ptl = self.interface.AmdSmiPtlData
        stabilization = enum.Enum("AmdSmiPowerStabilizationParamId", "ENABLE")
        no_npm = {"is_npm_enabled": lambda *_: False}
        no_writable_ampp = _ampp_file(self, [{"profiles": []}] * 3)
        unsupported_stabilization = _ampp_file(self, ["N/A"] * 3, key="power_stabilization")
        empty_stabilization = _ampp_file(self, [{}] * 3, key="power_stabilization")
        inline_ampp = _AmppConfigure(None, "p0", [{"name": "f0", "value": 1}])
        cases = (
            # (name, command, interface stubs, helper stubs, option values, recorded codes)
            ("fan gpu_od range unreadable", self._set, {},
             {**gpu_od, "parse_gpu_od_fan_range": lambda *_: (None, None)},
             {"fan": (50, True)}, unavailable),
            ("fan gpu_od value out of range", self._set, {},
             {**gpu_od, "parse_gpu_od_fan_range": lambda *_: (0, 100)},
             {"fan": (500, False)}, invalid),
            ("fan hwmon value out of range", self._set, {}, hwmon, {"fan": (300, False)}, invalid),
            ("fan error", self._set, {"amdsmi_set_gpu_fan_speed": fail}, hwmon,
             {"fan": (50, True)}, not_supported),
            ("fan", self._set, {"amdsmi_set_gpu_fan_speed": ok}, hwmon, {"fan": (50, True)}, []),
            ("perf_level error", self._set, {"amdsmi_set_gpu_perf_level": fail},
             {"get_perf_levels": lambda *_: (["AUTO", "MANUAL", "UNKNOWN"],)},
             {"perf_level": "AUTO"}, not_supported),
            ("profile invalid", self._set, presets, profiles, {"profile": "bogus"}, invalid),
            ("profile error", self._set, {**presets, "amdsmi_set_gpu_power_profile": fail},
             profiles, {"profile": "compute"}, not_supported),
            ("profile", self._set, {"amdsmi_set_gpu_power_profile": ok}, profiles,
             {"profile": "compute"}, []),
            ("perf_determinism error", self._set, {"amdsmi_set_gpu_perf_determinism_mode": fail},
             {}, {"perf_determinism": 1000}, not_supported),
            ("compute_partition invalid", self._set, {}, accelerator,
             {"compute_partition": "BOGUS"}, invalid),
            ("compute_partition", self._set,
             {"amdsmi_set_gpu_accelerator_partition_profile": ok}, accelerator,
             {"compute_partition": "SPX"}, []),
            ("compute_partition error", self._set,
             {"amdsmi_set_gpu_accelerator_partition_profile": fail}, accelerator,
             {"compute_partition": "SPX"}, not_supported),
            ("memory_partition invalid", self._set,
             {**memory, "amdsmi_set_gpu_memory_partition_mode": _raise(_STATUS_INVAL)}, {},
             {"memory_partition": "NPS1"}, [_STATUS_INVAL] * 3),
            ("memory_partition error", self._set,
             {**memory, "amdsmi_set_gpu_memory_partition_mode": fail}, {},
             {"memory_partition": "NPS1"}, not_supported),
            ("memory_partition", self._set,
             {**memory, "amdsmi_set_gpu_memory_partition_mode": ok}, {},
             {"memory_partition": "NPS1"}, []),
            ("soc_pstate", self._set, {"amdsmi_set_soc_pstate": ok}, {}, {"soc_pstate": 1}, []),
            ("xgmi_plpd error", self._set, {"amdsmi_set_xgmi_plpd": fail}, {},
             {"xgmi_plpd": 1}, not_supported),
            ("xgmi_plpd", self._set, {"amdsmi_set_xgmi_plpd": ok}, {}, {"xgmi_plpd": 1}, []),
            ("clk_level manual error", self._set, {"amdsmi_set_gpu_perf_level": fail}, {},
             {"clk_level": _ClkLevel("pcie", [1])}, not_supported),
            ("clk_level pcie levels error", self._set,
             {**manual, "amdsmi_get_gpu_pci_bandwidth": fail}, {},
             {"clk_level": _ClkLevel("pcie", [1])}, not_supported),
            ("clk_level sclk levels error", self._set, {**manual, "amdsmi_get_clk_freq": fail}, {},
             {"clk_level": _ClkLevel("sclk", [1])}, not_supported),
            ("clk_level invalid level", self._set, pcie, {},
             {"clk_level": _ClkLevel("pcie", [7])}, invalid),
            ("clk_level pcie error", self._set, {**pcie, "amdsmi_set_gpu_pci_bandwidth": fail}, {},
             {"clk_level": _ClkLevel("pcie", [1])}, not_supported),
            ("clk_level sclk error", self._set, {**sclk, "amdsmi_set_clk_freq": fail},
             {"convert_clock_type": {}}, {"clk_level": _ClkLevel("sclk", [1])}, not_supported),
            ("clk_level", self._set, {**pcie, "amdsmi_set_gpu_pci_bandwidth": ok}, {},
             {"clk_level": _ClkLevel("pcie", [1])}, []),
            ("ptl_status error", self._set, {"amdsmi_set_gpu_ptl_state": fail}, {},
             {"ptl_status": 1}, not_supported),
            ("ptl_status", self._set, {"amdsmi_set_gpu_ptl_state": ok}, {}, {"ptl_status": 1}, []),
            ("ptl_format error", self._set, {"amdsmi_get_gpu_ptl_formats": fail}, {},
             {"ptl_format": (ptl.I8, ptl.BF16)}, not_supported),
            ("ptl_format", self._set,
             {"amdsmi_get_gpu_ptl_formats": lambda *_: (1, 2), "amdsmi_set_gpu_ptl_formats": ok},
             {}, {"ptl_format": (ptl.I8, ptl.BF16)}, []),
            ("power_cap", self._set, {},
             {"validate_and_set_power_cap": lambda *_: "Successfully set power cap"},
             {"power_cap": _PowerCap(None, 100)}, []),
            ("clk_limit invalid clock", self._set, {}, {},
             {"clk_limit": _ClkLimit("bogus", "max", 150)}, invalid),
            ("clk_limit out of bounds", self._set, clock_info, {},
             {"clk_limit": _ClkLimit("mclk", "min", 500)}, invalid),
            ("clk_limit info error", self._set, {"amdsmi_get_clock_info": fail}, {},
             {"clk_limit": _ClkLimit("mclk", "min", 150)}, not_supported),
            ("clk_limit error", self._set, {**clock_info, "amdsmi_set_gpu_clk_limit": fail}, {},
             {"clk_limit": _ClkLimit("mclk", "min", 150)}, not_supported),
            ("clk_limit", self._set, {**clock_info, "amdsmi_set_gpu_clk_limit": ok}, {},
             {"clk_limit": _ClkLimit("mclk", "min", 150)}, []),
            ("process_isolation error", self._set, {"amdsmi_get_gpu_process_isolation": fail},
             {}, {"process_isolation": 1}, not_supported),
            ("process_isolation", self._set,
             {"amdsmi_get_gpu_process_isolation": lambda *_: 0,
              "amdsmi_set_gpu_process_isolation": ok},
             {}, {"process_isolation": 1}, []),
            ("mem_carveout invalid index", self._set, carveout, {}, {"mem_carveout": 5}, invalid),
            ("mem_carveout already set", self._set, carveout, {}, {"mem_carveout": 0}, []),
            ("mem_carveout", self._set, {**carveout, "amdsmi_set_gpu_uma_carveout": ok},
             {"prompt_reboot": ok}, {"mem_carveout": 1}, []),
            ("mem_carveout error", self._set, {**carveout, "amdsmi_set_gpu_uma_carveout": fail},
             {}, {"mem_carveout": 1}, not_supported),
            ("ampp_activate", self._set, {"amdsmi_activate_ampp_profile": ok}, {},
             {"ampp_activate": "p0"}, []),
            ("ampp_activate error", self._set,
             {**ampp_profiles, "amdsmi_activate_ampp_profile": fail}, {},
             {"ampp_activate": "p0"}, not_supported),
            ("ampp_configure", self._set, {"amdsmi_configure_ampp_profile": ok}, {},
             {"ampp_configure": inline_ampp}, []),
            ("ampp_configure error", self._set,
             {**ampp_profiles, "amdsmi_configure_ampp_profile": fail}, {},
             {"ampp_configure": inline_ampp}, not_supported),
            ("ampp_configure @file without writable profiles", self._set, {}, {},
             {"ampp_configure": _AmppConfigure(no_writable_ampp, None, None)}, []),
            ("compute_partition_mem_alloc_mode invalid", self._set, {}, {},
             {"compute_partition_mem_alloc_mode": "BOGUS"}, invalid),
            ("compute_partition_mem_alloc_mode error", self._set,
             {"amdsmi_set_gpu_accelerator_partition_mem_alloc_mode": fail}, {},
             {"compute_partition_mem_alloc_mode": "MODE0"}, not_supported),
            ("compute_partition_mem_alloc_mode", self._set,
             {"amdsmi_set_gpu_accelerator_partition_mem_alloc_mode": ok}, {},
             {"compute_partition_mem_alloc_mode": "MODE0"}, []),
            ("power_stabilization_configure", self._set,
             {"amdsmi_set_power_stabilization_param": ok}, no_npm,
             {"power_stabilization_configure": _PowerStabilization(
                 [(stabilization.ENABLE, 1)], None)}, []),
            ("power_stabilization_configure @file N/A", self._set, {}, {},
             {"power_stabilization_configure": _PowerStabilization(
                 None, unsupported_stabilization)}, []),
            ("power_stabilization_configure @file without fields", self._set, {}, {},
             {"power_stabilization_configure": _PowerStabilization(
                 None, empty_stabilization)}, []),
        )  # fmt: skip
        self._assert_one_document(cases)

    def test_reset_exits(self):
        ok = lambda *_: None  # noqa: E731
        fail = _raise(_STATUS_NOT_SUPPORTED)
        not_supported = [_STATUS_NOT_SUPPORTED] * 3
        no_hive = {"amdsmi_get_xgmi_info": lambda *_: {"xgmi_hive_id": 0}}
        amd = {"device_has_ualink": lambda *_: False, "is_amd_device": lambda *_: True}
        not_amd = {**amd, "is_amd_device": lambda *_: False}
        not_found = [int(self.exceptions.AmdSmiExitCode.DEVICE_NOT_FOUND)] * 3
        cases = (
            # (name, command, interface stubs, helper stubs, option values, recorded codes)
            ("gpureset", self._reset, {**no_hive, "amdsmi_reset_gpu": ok}, amd,
             {"gpureset": True}, []),
            ("gpureset error", self._reset, {**no_hive, "amdsmi_reset_gpu": fail}, amd,
             {"gpureset": True}, not_supported),
            ("gpureset non-AMD GPU", self._reset, no_hive, not_amd, {"gpureset": True},
             not_found),
            ("clocks", self._reset,
             {"amdsmi_set_gpu_overdrive_level": ok, "amdsmi_set_gpu_perf_level": ok}, {},
             {"clocks": True}, []),
            ("profile", self._reset, {"amdsmi_set_gpu_power_profile": ok}, {},
             {"profile": True}, []),
            ("xgmierr error", self._reset, {"amdsmi_reset_gpu_xgmi_error": fail}, {},
             {"xgmierr": True}, not_supported),
            ("xgmierr", self._reset, {"amdsmi_reset_gpu_xgmi_error": ok}, {},
             {"xgmierr": True}, []),
            ("perf_determinism error", self._reset, {"amdsmi_set_gpu_perf_level": fail}, {},
             {"perf_determinism": True}, not_supported),
            ("perf_determinism", self._reset, {"amdsmi_set_gpu_perf_level": ok}, {},
             {"perf_determinism": True}, []),
            ("power_cap error", self._reset, {"amdsmi_get_supported_power_cap": fail}, {},
             {"power_cap": True}, not_supported),
            ("clean_local_data error", self._reset, {"amdsmi_clean_gpu_local_data": fail}, {},
             {"clean_local_data": True}, not_supported),
            ("clean_local_data", self._reset, {"amdsmi_clean_gpu_local_data": ok}, {},
             {"clean_local_data": True}, []),
        )  # fmt: skip
        self._assert_one_document(cases)
