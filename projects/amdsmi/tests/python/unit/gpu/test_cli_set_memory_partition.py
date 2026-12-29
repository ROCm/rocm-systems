#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mock-based unit tests for the ``amd-smi set --memory-partition`` result message.

A memory partition change takes effect on the next driver reload. Asking for the
mode that is already current cancels a different mode set earlier. These tests
stub the C library so they run without GPU hardware, and check that the CLI tells
the user to reload only when the requested mode differs from the current one.
"""

import contextlib
import io
import json
import os
import types
import unittest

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
SET_VALUE_PATH = os.path.join(_CLI_DIR, "subcommands", "set_value.py") if _CLI_DIR else ""
LOGGER_PATH = os.path.join(_CLI_DIR, "amdsmi_logger.py") if _CLI_DIR else ""

# Stand-ins for AmdSmiMemoryPartitionType values; set_value.py looks modes up by name.
_MODES = {"NPS1": 1, "NPS2": 2, "NPS4": 4, "NPS8": 8}


class _FakeLibraryException(Exception):
    """Stand-in for ``amdsmi_exception.AmdSmiLibraryException``."""

    def get_error_code(self):
        return -1

    def get_error_info(self, detailed=True):
        return "mock error"


def _build_fake_amdsmi():
    """Build a stub ``amdsmi`` package so ``set_value.py`` imports cleanly."""
    amdsmi_pkg = types.ModuleType("amdsmi")
    interface = types.ModuleType("amdsmi.amdsmi_interface")
    exception = types.ModuleType("amdsmi.amdsmi_exception")
    wrapper = types.ModuleType("amdsmi.amdsmi_wrapper")

    # Constants set_value.py binds at import time; the values are irrelevant here.
    interface.AMDSMI_MAX_PPT_LIMIT = 0
    interface.AMDSMI_MAX_UTIL = 100
    wrapper.AMDSMI_STATUS_NO_PERM = 4
    wrapper.AMDSMI_STATUS_INVAL = 1
    interface.amdsmi_wrapper = wrapper
    interface.AmdSmiMemoryPartitionType = _MODES
    interface.amdsmi_get_gpu_device_bdf = lambda _handle: "0000:00:00.0"

    exception.AmdSmiLibraryException = _FakeLibraryException

    amdsmi_pkg.amdsmi_interface = interface
    amdsmi_pkg.amdsmi_exception = exception

    return {
        "amdsmi": amdsmi_pkg,
        "amdsmi.amdsmi_interface": interface,
        "amdsmi.amdsmi_exception": exception,
        "amdsmi.amdsmi_wrapper": wrapper,
    }


class _Args(types.SimpleNamespace):
    """``set`` arguments: any option not given here reads as None (not passed)."""

    def __getattr__(self, name):
        return None


class _RecordingLogger:
    """Minimal ``self.logger`` stub capturing ``store_output`` payloads."""

    def __init__(self, format="human_readable"):
        self.format = format
        self.outputs = []

    def is_json_format(self):
        return self.format == "json"

    def is_csv_format(self):
        return self.format == "csv"

    def is_human_readable_format(self):
        return self.format == "human_readable"

    def store_output(self, device, key, value):
        self.outputs.append((device, key, value))

    def print_output(self, *args, **kwargs):
        pass

    def clear_multiple_devices_output(self):
        pass

    def last_output(self, key):
        for _device, stored_key, value in reversed(self.outputs):
            if stored_key == key:
                return value
        return None


class _StubHelpers:
    """Minimal ``self.helpers`` stub for the bare-metal GPU ``set`` path."""

    def check_required_groups(self):
        pass

    def handle_gpus(self, args, logger, func):
        # Same contract as AMDSMIHelpers.handle_gpus: run each GPU of a list, else hand it back.
        if isinstance(args.gpu, list) and len(args.gpu) > 1:
            for handle in args.gpu:
                func(args, multiple_devices=True, gpu=handle)
            logger.print_output(multiple_device_enabled=True)
            return (True, args.gpu)
        return (False, args.gpu)

    def is_baremetal(self):
        return True

    def get_gpu_id_from_device_handle(self, handle):
        return 0

    def increment_set_count(self):
        pass

    def get_set_count(self):
        # Not the first set, so the interactive reload confirmation is skipped.
        return 2

    def confirm_changing_memory_partition_gpu_reload_warning(self):
        pass

    def store_device_error(self, logger, device, key, message, exception=None, code=None):
        logger.store_output(device, key, message)


class TestSetMemoryPartitionMessage(unittest.TestCase):
    """Drives the real ``set_gpu`` memory-partition branch with the library stubbed."""

    @classmethod
    def setUpClass(cls):
        if not SET_VALUE_PATH or not os.path.isfile(SET_VALUE_PATH):
            raise unittest.SkipTest(
                f"amd-smi CLI set_value.py not found (looked in {_CLI_DIR or amdsmi_path})"
            )
        modules = _build_fake_amdsmi()
        stub_modules(cls, modules)
        cls.interface = modules["amdsmi.amdsmi_interface"]
        cls.module = load_cli_module(
            "set_value_memory_partition_under_test", SET_VALUE_PATH, sys_path_dir=_CLI_DIR
        )
        cls.logger_module = load_cli_module(
            "amdsmi_logger_memory_partition_under_test", LOGGER_PATH, sys_path_dir=_CLI_DIR
        )

    def _set(
        self,
        requested,
        current_mode=None,
        post_set_pending_action="DRIVER_RELOAD",
        post_set_pending_mode="UNKNOWN",
        logger_format="human_readable",
    ):
        # current_mode=None makes the current-mode query fail, as on a GPU that
        # cannot report it. post_set_pending_action/post_set_pending_mode simulate
        # what the library returns after the set call; the defaults simulate every
        # driver today, which has no second current_memory_partition sysfs line.
        def _config(_handle):
            if current_mode is None:
                raise _FakeLibraryException()
            return {
                "partition_caps": ["NPS1", "NPS4"],
                "mp_mode": current_mode,
                "pending_mp_mode": post_set_pending_mode,
                "pending_action": post_set_pending_action,
            }

        set_calls = []
        self.interface.amdsmi_get_gpu_memory_partition_config = _config
        self.interface.amdsmi_set_gpu_memory_partition_mode = lambda _h, mode: set_calls.append(
            mode
        )

        logger = _RecordingLogger(format=logger_format)
        cmd = self.module.SetValueCommands()
        cmd.helpers = _StubHelpers()
        cmd.group_check_printed = True
        cmd.device_handles = ["gpu0"]
        cmd.memory_partition_pending_actions = {}
        cmd.logger = logger
        captured_stdout = io.StringIO()
        with contextlib.redirect_stdout(captured_stdout):
            cmd.set_gpu(_Args(gpu="gpu0", memory_partition=requested))
        return set_calls, logger.last_output("values"), captured_stdout.getvalue()

    def _set_all(self, pending_actions, logger_format="human_readable"):
        """One `set -M NPS4` run over a GPU per entry of pending_actions; returns its stdout."""
        handles = [f"gpu{index}" for index in range(len(pending_actions))]
        helpers = _StubHelpers()
        helpers.get_gpu_id_from_device_handle = handles.index
        self.interface.amdsmi_get_gpu_memory_partition_config = lambda handle: {
            "partition_caps": ["NPS1", "NPS4"],
            "mp_mode": "NPS1",
            "pending_mp_mode": "NPS4",
            "pending_action": pending_actions[handles.index(handle)],
        }
        self.interface.amdsmi_set_gpu_memory_partition_mode = lambda _handle, _mode: None
        cmd = self.module.SetValueCommands()
        cmd.helpers = helpers
        cmd.group_check_printed = True
        cmd.device_handles = handles
        cmd.memory_partition_pending_actions = {}
        cmd.logger = self.logger_module.AMDSMILogger(format=logger_format, helpers=helpers)
        captured_stdout = io.StringIO()
        with contextlib.redirect_stdout(captured_stdout):
            cmd.set_gpu(_Args(gpu=handles, memory_partition="NPS4"))
        return captured_stdout.getvalue()

    def test_current_mode_reports_cancel_without_reload_advice(self):
        # The request cancels a pending change, so there is nothing to reload.
        set_calls, values, stdout = self._set("NPS1", "NPS1")
        self.assertEqual(set_calls, [_MODES["NPS1"]])
        self.assertEqual(values["memory_partition"], "NPS1")
        self.assertEqual(values["pending_action"], "NONE")
        self.assertEqual(stdout, "")

    def test_current_mode_on_a_reporting_driver_shows_nothing_pending(self):
        set_calls, values, stdout = self._set(
            "NPS1", "NPS1", post_set_pending_action="NONE", post_set_pending_mode="NONE"
        )
        self.assertEqual(set_calls, [_MODES["NPS1"]])
        self.assertEqual(values["memory_partition"], "NPS1")
        self.assertEqual(values["pending_action"], "NONE")
        self.assertEqual(stdout, "")

    def test_current_mode_with_stale_pending_reports_it_honestly(self):
        # Older amdgpu drivers ignore a same-mode "cancel" request instead of
        # cancelling an earlier, different pending change (fixed upstream by
        # cda597b4) -- the earlier request is still the one pending, and amdsmi
        # must say so instead of claiming NONE just because the request matched
        # the active mode.
        set_calls, values, stdout = self._set(
            "NPS1", "NPS1", post_set_pending_action="DRIVER_RELOAD", post_set_pending_mode="NPS2"
        )
        self.assertEqual(set_calls, [_MODES["NPS1"]])
        self.assertEqual(values["memory_partition"], "NPS2 (pending)")
        self.assertEqual(values["pending_action"], "DRIVER_RELOAD")
        self.assertIn("modprobe -r amdgpu && sudo modprobe amdgpu", stdout)

    def test_different_mode_defaults_to_reload_advice(self):
        # The driver doesn't report pending state (true today): a reload applies
        # the change, and the requested mode stands in for the unreported one.
        set_calls, values, stdout = self._set("NPS4", "NPS1")
        self.assertEqual(set_calls, [_MODES["NPS4"]])
        self.assertEqual(values["memory_partition"], "NPS4 (pending)")
        self.assertEqual(values["pending_action"], "DRIVER_RELOAD")
        self.assertIn("modprobe -r amdgpu && sudo modprobe amdgpu", stdout)
        self.assertNotIn("Reboot the system", stdout)

    def test_unreadable_pending_state_keeps_reload_advice(self):
        set_calls, values, stdout = self._set(
            "NPS4", "NPS1", post_set_pending_action="UNKNOWN", post_set_pending_mode="UNKNOWN"
        )
        self.assertEqual(set_calls, [_MODES["NPS4"]])
        self.assertEqual(values["memory_partition"], "NPS4 (pending)")
        self.assertEqual(values["pending_action"], "DRIVER_RELOAD")
        self.assertIn("modprobe -r amdgpu && sudo modprobe amdgpu", stdout)

    def test_different_mode_uses_real_pending_action_when_driver_reports_one(self):
        set_calls, values, stdout = self._set(
            "NPS4", "NPS1", post_set_pending_action="SYSTEM_REBOOT", post_set_pending_mode="NPS4"
        )
        self.assertEqual(set_calls, [_MODES["NPS4"]])
        self.assertEqual(values["memory_partition"], "NPS4 (pending)")
        self.assertEqual(values["pending_action"], "SYSTEM_REBOOT")
        self.assertIn("Reboot the system to apply this change.", stdout)
        self.assertNotIn("modprobe", stdout)

    def test_unreadable_current_mode_keeps_reload_advice(self):
        set_calls, values, stdout = self._set("NPS1")
        self.assertEqual(set_calls, [_MODES["NPS1"]])
        self.assertEqual(values["memory_partition"], "NPS1 (pending)")
        self.assertEqual(values["pending_action"], "DRIVER_RELOAD")
        self.assertIn("modprobe -r amdgpu && sudo modprobe amdgpu", stdout)

    def test_multi_gpu_run_prompts_once_after_the_last_gpu(self):
        stdout = self._set_all(["DRIVER_RELOAD", "DRIVER_RELOAD"])
        self.assertEqual(stdout.count("Reload the driver to apply this change:"), 1)
        self.assertLess(stdout.index("GPU: 1"), stdout.index("Reload the driver"))
        self.assertTrue(stdout.rstrip().endswith("sudo modprobe -r amdgpu && sudo modprobe amdgpu"))

    def test_multi_gpu_run_with_both_actions_names_the_gpus(self):
        stdout = self._set_all(["DRIVER_RELOAD", "SYSTEM_REBOOT", "DRIVER_RELOAD"])
        self.assertLess(stdout.index("GPU: 2"), stdout.index("Reload the driver"))
        self.assertIn("Reload the driver to apply this change on GPU 0, 2:", stdout)
        self.assertIn("Reboot the system to apply this change on GPU 1.", stdout)

    def test_multi_gpu_run_in_json_has_no_prompt(self):
        stdout = self._set_all(["DRIVER_RELOAD", "SYSTEM_REBOOT"], logger_format="json")
        self.assertNotIn("apply this change", stdout)

    def test_json_format_mode_string_has_no_pending_suffix(self):
        # The "(pending)" annotation is a human-readable-table convenience;
        # json/csv must report a plain, machine-parseable mode string.
        _, values, stdout = self._set("NPS4", "NPS1", logger_format="json")
        self.assertEqual(values["memory_partition"], "NPS4")
        self.assertEqual(values["pending_action"], "DRIVER_RELOAD")
        self.assertEqual(stdout, "")

    def test_csv_format_mode_string_has_no_pending_suffix(self):
        _, values, stdout = self._set("NPS4", "NPS1", logger_format="csv")
        self.assertEqual(values["memory_partition"], "NPS4")
        self.assertEqual(values["pending_action"], "DRIVER_RELOAD")
        self.assertEqual(stdout, "")

    def test_json_format_system_reboot_has_no_extra_stdout(self):
        # The apply-instructions print is a human-readable convenience; a script
        # parsing --json must not see it mixed into stdout alongside the JSON.
        _, values, stdout = self._set(
            "NPS4",
            "NPS1",
            post_set_pending_action="SYSTEM_REBOOT",
            post_set_pending_mode="NPS4",
            logger_format="json",
        )
        self.assertEqual(values["pending_action"], "SYSTEM_REBOOT")
        self.assertEqual(stdout, "")

    def test_csv_format_system_reboot_has_no_extra_stdout(self):
        _, values, stdout = self._set(
            "NPS4",
            "NPS1",
            post_set_pending_action="SYSTEM_REBOOT",
            post_set_pending_mode="NPS4",
            logger_format="csv",
        )
        self.assertEqual(values["pending_action"], "SYSTEM_REBOOT")
        self.assertEqual(stdout, "")

    def test_failed_gpu_does_not_inherit_previous_gpus_pending_action(self):
        # The real logger reuses one record across a multi-GPU run.
        helpers = _StubHelpers()
        helpers.get_gpu_id_from_device_handle = {"gpu0": 0, "gpu1": 1}.get
        cmd = self.module.SetValueCommands()
        cmd.helpers = helpers
        cmd.group_check_printed = True
        cmd.device_handles = ["gpu0", "gpu1"]
        cmd.memory_partition_pending_actions = {}
        cmd.logger = self.logger_module.AMDSMILogger(format="json", helpers=helpers)
        self.interface.amdsmi_get_gpu_memory_partition_config = lambda _handle: {
            "partition_caps": ["NPS1", "NPS4"],
            "mp_mode": "NPS1",
            "pending_mp_mode": "UNKNOWN",
            "pending_action": "DRIVER_RELOAD",
        }

        def _set_mode(handle, _mode):
            if handle == "gpu1":
                raise _FakeLibraryException()

        self.interface.amdsmi_set_gpu_memory_partition_mode = _set_mode
        args = _Args(memory_partition="NPS4")
        records = []
        for gpu in ("gpu0", "gpu1"):
            captured_stdout = io.StringIO()
            with contextlib.redirect_stdout(captured_stdout):
                cmd.set_gpu(args, multiple_devices=True, gpu=gpu)
            records += json.loads(captured_stdout.getvalue())
        self.assertEqual(records[0]["pending_action"], "DRIVER_RELOAD")
        self.assertEqual(records[1]["gpu"], 1)
        self.assertIn("Unable to set memory partition", records[1]["memory_partition"])
        self.assertNotIn("pending_action", records[1])
