#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mock-based unit tests for ``amd-smi fabric --telemetry`` without IFoE access.

Fabric telemetry needs the root-only IFoE device, so a non-root user gets
AMDSMI_STATUS_NO_PERM from the library. Telemetry alone must report that the
command requires elevation instead of N/A; with topology also requested, the
telemetry stays N/A and the topology still prints. The C library is stubbed, so
no GPU is needed.
"""

import os
import types
import unittest

try:
    from common.common import cli_search_order, find_cli_dir, load_cli_module, stub_modules
except (ImportError, FileNotFoundError):  # pragma: no cover - harness/install unavailable
    cli_search_order = None
    find_cli_dir = None

_CLI_DIR = (
    find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
    if find_cli_dir and cli_search_order
    else None
)
FABRIC_PATH = os.path.join(_CLI_DIR, "subcommands", "fabric.py") if _CLI_DIR else ""

_STATUS_NOT_SUPPORTED = 2
_STATUS_NO_PERM = 10


class _FakeLibraryException(Exception):
    """Stand-in for ``amdsmi_exception.AmdSmiLibraryException``."""

    def __init__(self, err_code):
        super().__init__(err_code)
        self.err_code = err_code

    def get_error_code(self):
        return self.err_code

    def get_error_info(self, detailed=True):
        return f"status {self.err_code}"


def _build_fake_amdsmi():
    """Build a stub ``amdsmi`` package so ``fabric.py`` imports cleanly."""
    masks = {
        f"AMDSMI_FABRIC_TELEMETRY_CATEGORY_MASK_{name}": 1 << bit
        for bit, name in enumerate(
            ("UALOE", "SWITCH", "CRYPTO", "PFC", "NETPORT", "DERIVED_UALOE", "DERIVED_NETPORT")
        )
    }
    wrapper = types.ModuleType("amdsmi.amdsmi_wrapper")
    wrapper.AMDSMI_STATUS_NOT_SUPPORTED = _STATUS_NOT_SUPPORTED
    wrapper.AMDSMI_STATUS_NO_PERM = _STATUS_NO_PERM
    for name, value in masks.items():
        setattr(wrapper, name, value)

    interface = types.ModuleType("amdsmi.amdsmi_interface")
    interface.amdsmi_wrapper = wrapper
    exception = types.ModuleType("amdsmi.amdsmi_exception")
    exception.AmdSmiLibraryException = _FakeLibraryException

    amdsmi_pkg = types.ModuleType("amdsmi")
    amdsmi_pkg.amdsmi_interface = interface
    amdsmi_pkg.amdsmi_exception = exception
    return {
        "amdsmi": amdsmi_pkg,
        "amdsmi.amdsmi_interface": interface,
        "amdsmi.amdsmi_exception": exception,
        "amdsmi.amdsmi_wrapper": wrapper,
    }


class _JsonLogger:
    def __init__(self):
        self.outputs = {}

    def is_human_readable_format(self):
        return False

    def is_json_format(self):
        return True

    def is_csv_format(self):
        return False

    def store_output(self, device, key, value):
        self.outputs[device] = value

    def store_multiple_device_output(self):
        pass

    def print_output(self, *args, **kwargs):
        pass


class _StubHelpers:
    def handle_gpus(self, args, logger, func):
        return (False, args.gpu)

    def get_gpu_id_from_device_handle(self, handle):
        return 0


def _fabric_info():
    return {
        "bdf": "0000:05:00.1",
        "version": 1,
        "accelerator_id": 3,
        "fabric_type": "UALOE",
        "bandwidth": 900000,
        "latency": 100,
        "ppod_id": list(range(16)),
        "ppod_size": 72,
        "vpod_id": 68,
        "vpod_size": 4,
        "local_accelerators": [0, 1, 2, 3],
        "vpod_active_accelerators": [0, 1, 2, 3],
        "addr_mode": "PHYSICAL",
        "accel_state": "ACTIVE",
    }


class TestCliFabricTelemetryNoPerm(unittest.TestCase):
    """Drives the real ``fabric`` command with the library stubbed."""

    @classmethod
    def setUpClass(cls):
        if not FABRIC_PATH or not os.path.isfile(FABRIC_PATH):
            raise unittest.SkipTest(f"amd-smi CLI fabric.py not found (looked in {_CLI_DIR})")
        modules = _build_fake_amdsmi()
        stub_modules(cls, modules)
        cls.interface = modules["amdsmi.amdsmi_interface"]
        cls.module = load_cli_module(
            "fabric_telemetry_no_perm_under_test", FABRIC_PATH, sys_path_dir=_CLI_DIR
        )

    def _run(self, telemetry_status, topology):
        def _telemetry(handle, category_mask):
            raise _FakeLibraryException(telemetry_status)

        self.interface.amdsmi_get_fabric_telemetry_data = _telemetry
        self.interface.amdsmi_get_gpu_fabric_info = lambda handle: _fabric_info()
        self.interface.amdsmi_get_gpu_device_bdf = lambda handle: "0000:05:00.0"

        cmd = self.module.FabricCommands()
        cmd.logger = self.logger = _JsonLogger()
        cmd.helpers = _StubHelpers()
        cmd.device_handles = ["gpu0"]
        args = types.SimpleNamespace(gpu="gpu0", topology=topology, telemetry=True)
        cmd.fabric(args)
        return self.logger.outputs.get("gpu0")

    def test_telemetry_only_no_perm_requires_elevation(self):
        with self.assertRaises(PermissionError, msg="NO_PERM must not be reported as N/A"):
            self._run(_STATUS_NO_PERM, topology=False)

    def test_telemetry_only_not_supported_is_na(self):
        values = self._run(_STATUS_NOT_SUPPORTED, topology=False)
        self.assertEqual(values["fabric_telemetry"], "N/A")

    def test_topology_and_telemetry_no_perm_keeps_topology(self):
        values = self._run(_STATUS_NO_PERM, topology=True)
        self.assertEqual(values["fabric_telemetry"], "N/A")
        self.assertIsInstance(values["fabric_info"], dict, "topology must still print")
        self.assertEqual(values["fabric_info"]["vpod_id"], 68)


if __name__ == "__main__":
    unittest.main()
