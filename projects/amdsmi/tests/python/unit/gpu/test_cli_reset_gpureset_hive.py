#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mock-based unit tests for which GPUs ``amd-smi reset --gpureset`` resets.

A mode-1 reset of one GPU in an XGMI hive resets the whole hive, so the CLI
resets each XGMI hive once. UALink GPUs also report a shared hive ID but must
each be reset. These tests stub the C library so they run without GPU hardware.
"""

import os
import types
import unittest
from unittest import mock

# ``common.common`` bootstraps the real amdsmi package at import time, which fails
# on a stale or mismatched install. This suite fully stubs ``amdsmi``, so degrade
# gracefully: without the harness there is no resolver and the suite skips.
try:
    from common.common import (
        amdsmi_path,
        cli_search_order,
        find_cli_dir,
        load_cli_module,
        stub_modules,
    )
except (ImportError, FileNotFoundError):  # pragma: no cover - harness/install unavailable
    amdsmi_path = None
    cli_search_order = None
    find_cli_dir = None

_CLI_DIR = (
    find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
    if find_cli_dir and cli_search_order
    else None
)
RESET_PATH = os.path.join(_CLI_DIR, "subcommands", "reset.py") if _CLI_DIR else ""


class _FakeLibraryException(Exception):
    """Stand-in for ``amdsmi_exception.AmdSmiLibraryException``."""

    def get_error_code(self):
        return -1

    def get_error_info(self, detailed=True):
        return "mock error"


def _build_fake_amdsmi():
    """Build a stub ``amdsmi`` package so ``reset.py`` imports cleanly."""
    amdsmi_pkg = types.ModuleType("amdsmi")
    interface = types.ModuleType("amdsmi.amdsmi_interface")
    exception = types.ModuleType("amdsmi.amdsmi_exception")
    wrapper = types.ModuleType("amdsmi.amdsmi_wrapper")

    wrapper.AMDSMI_STATUS_NO_PERM = 4
    interface.amdsmi_wrapper = wrapper
    exception.AmdSmiLibraryException = _FakeLibraryException
    exception.AmdSmiException = Exception

    amdsmi_pkg.amdsmi_interface = interface
    amdsmi_pkg.amdsmi_exception = exception

    return {
        "amdsmi": amdsmi_pkg,
        "amdsmi.amdsmi_interface": interface,
        "amdsmi.amdsmi_exception": exception,
        "amdsmi.amdsmi_wrapper": wrapper,
    }


class _Args(types.SimpleNamespace):
    """``reset`` arguments: any option not given here reads as None (not passed)."""

    def __getattr__(self, name):
        return None


class _NullLogger:
    format = "human"

    def __init__(self):
        self.outputs = {}

    def store_output(self, device, key, value):
        self.outputs[device] = value

    def print_output(self, *args, **kwargs):
        pass

    def clear_multiple_devices_output(self):
        pass

    def store_multiple_device_output(self):
        pass


class _StubHelpers:
    """Minimal ``self.helpers`` stub for the bare-metal ``reset --gpureset`` path."""

    def check_required_groups(self):
        pass

    def handle_gpus(self, args, logger, func):
        # Mirrors AMDSMIHelpers.handle_gpus: recurse once per handle in a list.
        if isinstance(args.gpu, list):
            for handle in args.gpu:
                func(args, multiple_devices=True, gpu=handle)
            return (True, args.gpu)
        return (False, args.gpu)

    def is_baremetal(self):
        return True

    def is_amd_device(self, handle):
        return True

    def get_gpu_id_from_device_handle(self, handle):
        return 0


class TestResetGpuresetHiveGrouping(unittest.TestCase):
    """Drives the real ``reset --gpureset`` path with the library stubbed."""

    GPUS = ["gpu0", "gpu1", "gpu2", "gpu3"]

    @classmethod
    def setUpClass(cls):
        if not RESET_PATH or not os.path.isfile(RESET_PATH):
            raise unittest.SkipTest(
                f"amd-smi CLI reset.py not found (looked in {_CLI_DIR or amdsmi_path})"
            )
        modules = _build_fake_amdsmi()
        helpers_module = types.ModuleType("amdsmi_helpers")
        helpers_module.AMDSMIHelpers = object
        modules["amdsmi_helpers"] = helpers_module
        stub_modules(cls, modules)
        cls.interface = modules["amdsmi.amdsmi_interface"]
        cls.module = load_cli_module(
            "reset_gpureset_hive_under_test", RESET_PATH, sys_path_dir=_CLI_DIR
        )

    def _reset_all(self, hive_ids, fabric_types, gpu=None, answer="yes"):
        # fabric_types[gpu] is None when the fabric query is unsupported.
        def _fabric(handle):
            if fabric_types.get(handle) is None:
                raise _FakeLibraryException()
            return {"fabric_type": fabric_types[handle]}

        def _confirm(message):
            self.prompts.append(message)
            if answer != "yes":
                raise SystemExit(207)

        reset_calls = self.reset_calls = []
        self.prompts = []

        def _xgmi(handle):
            # A hive ID of None stands for a failed hive query.
            if hive_ids[handle] is None:
                raise _FakeLibraryException()
            return {"xgmi_hive_id": hive_ids[handle]}

        self.interface.amdsmi_get_xgmi_info = _xgmi
        self.interface.amdsmi_get_gpu_fabric_info = _fabric
        self.interface.amdsmi_reset_gpu = reset_calls.append

        cmd = self.module.ResetCommands()
        cmd.logger = self.logger = _NullLogger()
        cmd.helpers = _StubHelpers()
        cmd.helpers.device_has_ualink = lambda h: fabric_types.get(h) in {"UALINK", "UALOE"}
        cmd.helpers.get_gpu_id_from_device_handle = self.GPUS.index
        cmd.helpers.confirm_gpu_reset_warning = _confirm
        cmd.group_check_printed = True
        cmd.device_handles = list(self.GPUS)
        cmd.reset(_Args(gpureset=True, gpu=gpu))
        return reset_calls

    def test_ualink_gpus_sharing_hive_id_are_each_reset(self):
        hive_ids = dict.fromkeys(self.GPUS, 16)
        resets = self._reset_all(hive_ids, dict.fromkeys(self.GPUS, "UALINK"))
        self.assertEqual(resets, self.GPUS)

    def test_ualoe_gpus_sharing_hive_id_are_each_reset(self):
        hive_ids = dict.fromkeys(self.GPUS, 16)
        resets = self._reset_all(hive_ids, dict.fromkeys(self.GPUS, "UALOE"))
        self.assertEqual(resets, self.GPUS)

    def test_xgmi_hive_is_reset_once(self):
        hive_ids = dict.fromkeys(self.GPUS, 7)
        self.assertEqual(self._reset_all(hive_ids, {}), ["gpu0"])

    def test_unknown_fabric_type_keeps_hive_grouping(self):
        hive_ids = dict.fromkeys(self.GPUS, 7)
        resets = self._reset_all(hive_ids, dict.fromkeys(self.GPUS, "UNKNOWN"))
        self.assertEqual(resets, ["gpu0"])

    def test_gpus_without_hive_are_each_reset(self):
        hive_ids = {"gpu0": 7, "gpu1": 7, "gpu2": 0, "gpu3": 0}
        self.assertEqual(self._reset_all(hive_ids, {}), ["gpu0", "gpu2", "gpu3"])

    def test_xgmi_hive_reset_asks_once_and_names_reset_gpus(self):
        self._reset_all({"gpu0": 7, "gpu1": 7, "gpu2": 7, "gpu3": 0}, {})
        self.assertEqual(len(self.prompts), 1)
        self.assertIn(
            "Resetting GPU 0 also resets GPUs 1, 2 in the same XGMI hive", self.prompts[0]
        )
        self.assertEqual(
            self.logger.outputs["gpu0"], "Successfully reset GPU and GPUs 1, 2 in its XGMI hive"
        )
        self.assertEqual(self.logger.outputs["gpu3"], "Successfully reset GPU")

    def test_single_gpu_reset_warns_about_hive_peers(self):
        self._reset_all(dict.fromkeys(self.GPUS, 7), {}, gpu="gpu0")
        self.assertEqual(len(self.prompts), 1)
        self.assertIn("Resetting GPU 0 also resets GPUs 1, 2, 3", self.prompts[0])

    def test_ualink_gpu_sharing_hive_id_is_not_listed_as_peer(self):
        hive_ids = {"gpu0": 7, "gpu1": 7, "gpu2": 7, "gpu3": 0}
        self._reset_all(hive_ids, {"gpu2": "UALINK"}, gpu="gpu0")
        self.assertIn("Resetting GPU 0 also resets GPU 1 in", self.prompts[0])
        self.assertEqual(
            self.logger.outputs["gpu0"], "Successfully reset GPU and GPU 1 in its XGMI hive"
        )

    def test_declined_hive_reset_does_not_reset(self):
        with self.assertRaises(SystemExit):
            self._reset_all(dict.fromkeys(self.GPUS, 7), {}, gpu="gpu0", answer="no")
        self.assertEqual(self.reset_calls, [])

    def test_unreadable_hive_still_asks_and_decline_resets_nothing(self):
        hive_ids = {"gpu0": None, "gpu1": 0, "gpu2": 0, "gpu3": 0}
        with self.assertRaises(SystemExit):
            self._reset_all(hive_ids, {}, gpu="gpu0", answer="no")
        self.assertIn("Could not read XGMI hive information for GPU 0", self.prompts[0])
        self.assertEqual(self.reset_calls, [])

    def test_unreadable_hive_is_in_the_all_gpus_prompt(self):
        self._reset_all({"gpu0": 7, "gpu1": 7, "gpu2": None, "gpu3": 0}, {})
        self.assertEqual(len(self.prompts), 1)
        self.assertIn("Resetting GPU 0 also resets GPU 1 in", self.prompts[0])
        self.assertEqual(self.prompts[0].count("information for GPU 2,"), 1)

    def test_unreadable_peer_is_named_in_the_warning(self):
        self._reset_all({"gpu0": 7, "gpu1": 7, "gpu2": None, "gpu3": 0}, {}, gpu="gpu0")
        self.assertIn("Resetting GPU 0 also resets GPU 1 in", self.prompts[0])
        self.assertIn(
            "Could not read XGMI hive information for GPU 2, which may also be reset",
            self.prompts[0],
        )

    def test_success_message_matches_the_confirmed_gpus(self):
        test = self

        class _Gpu3LeavesAfterPrompt(dict):
            # GPU 3 drops out of the hive after the user has confirmed.
            def __getitem__(self, gpu):
                return 0 if gpu == "gpu3" and test.prompts else super().__getitem__(gpu)

        self._reset_all(_Gpu3LeavesAfterPrompt(dict.fromkeys(self.GPUS, 7)), {})
        self.assertIn("Resetting GPU 0 also resets GPUs 1, 2, 3 in", self.prompts[0])
        self.assertEqual(
            self.logger.outputs["gpu0"], "Successfully reset GPU and GPUs 1, 2, 3 in its XGMI hive"
        )

    def test_two_hives_get_one_combined_prompt(self):
        self._reset_all({"gpu0": 7, "gpu1": 7, "gpu2": 9, "gpu3": 9}, {})
        self.assertEqual(len(self.prompts), 1)
        self.assertIn("Resetting GPU 0 also resets GPU 1 in", self.prompts[0])
        self.assertIn("Resetting GPU 2 also resets GPU 3 in", self.prompts[0])
        self.assertEqual(self.reset_calls, ["gpu0", "gpu2"])

    def test_one_prompt_even_with_fresh_args_per_gpu(self):
        def _fresh_args_per_gpu(helpers, args, logger, func):
            # Like handle_gpus, but each per-GPU call gets new args with only the parsed options.
            if isinstance(args.gpu, list):
                for handle in args.gpu:
                    func(_Args(gpureset=args.gpureset), multiple_devices=True, gpu=handle)
                return (True, args.gpu)
            return (False, args.gpu)

        with mock.patch.object(_StubHelpers, "handle_gpus", _fresh_args_per_gpu):
            self._reset_all(dict.fromkeys(self.GPUS, 7), {})
        self.assertEqual(len(self.prompts), 1)
        self.assertEqual(self.reset_calls, ["gpu0"])

    def test_query_failing_after_a_reset_does_not_prompt_midway(self):
        test = self

        class _BusyAfterReset(dict):
            # Hive queries fail once any GPU has been reset, as on real hardware.
            def __getitem__(self, gpu):
                return None if test.reset_calls else super().__getitem__(gpu)

        self._reset_all(_BusyAfterReset(dict.fromkeys(self.GPUS, 0)), {})
        self.assertEqual(self.prompts, [])
        self.assertEqual(self.reset_calls, self.GPUS)

    def test_gpu_outside_hive_resets_without_prompt(self):
        self._reset_all(dict.fromkeys(self.GPUS, 0), {}, gpu="gpu0")
        self.assertEqual(self.prompts, [])
        self.assertEqual(self.reset_calls, ["gpu0"])

    def test_hive_without_other_gpus_resets_without_prompt(self):
        self._reset_all({"gpu0": 7, "gpu1": 0, "gpu2": 0, "gpu3": 0}, {})
        self.assertEqual(self.prompts, [])
