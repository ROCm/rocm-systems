#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Card form factor names from amdsmi_get_pcie_info() and `amd-smi static --bus` (hardware-free)."""

import argparse
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from common.common import (
    amdsmi,
    cli_search_order,
    fake_module,
    find_cli_dir,
    load_cli_module,
    stub_modules,
)

_CLI_DIR = find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
STATIC_PATH = os.path.join(_CLI_DIR, "subcommands", "static.py") if _CLI_DIR else None


def _pcie_info_for(value: int) -> dict:
    """Return what amdsmi_get_pcie_info() reports when the library writes slot type `value`."""
    handle = amdsmi.amdsmi_wrapper.amdsmi_processor_handle()

    def _stub(_handle, info_ptr):
        info_ptr._obj.pcie_static.slot_type = value
        return 0

    with mock.patch.object(amdsmi.amdsmi_wrapper, "amdsmi_get_pcie_info", _stub):
        return amdsmi.amdsmi_interface.amdsmi_get_pcie_info(handle)


def _slot_type_for(value: int) -> str:
    """Return the slot type amdsmi_get_pcie_info() reports when the library writes `value`."""
    return _pcie_info_for(value)["pcie_static"]["slot_type"]


class TestPcieSlotType(unittest.TestCase):
    """The C library's form factor values, decoded by name."""

    def test_each_form_factor_value_has_its_name(self):
        for value, name in ((0, "PCIE"), (1, "OAM"), (2, "CEM"), (3, "UNKNOWN"), (4, "EAM")):
            with self.subTest(value=value):
                self.assertEqual(_slot_type_for(value), name)

    def test_eam_constant_is_the_c_value(self):
        self.assertEqual(amdsmi.amdsmi_wrapper.AMDSMI_CARD_FORM_FACTOR_EAM, 4)


class _StubLibraryException(Exception):
    """The library exception static.py catches when a stubbed call fails."""

    def get_error_code(self):
        return 1

    def get_error_info(self, detailed=True):
        return str(self)


class _FakeHelpers:
    """The slice of AMDSMIHelpers that `static --bus` and the logger use.

    The device loop and the unit formatting are the real ones.
    """

    def __init__(self, helpers_module):
        self._real = helpers_module.AMDSMIHelpers

    def handle_gpus(self, args, logger, subcommand):
        return self._real.handle_gpus(self, args, logger, subcommand)

    def run_device_subcommand(self, subcommand, args, **device_kwarg):
        return self._real.run_device_subcommand(self, subcommand, args, **device_kwarg)

    def unit_format(self, logger, value, unit):
        return self._real.unit_format(self, logger, value, unit)

    def get_gpu_id_from_device_handle(self, device_handle):
        return device_handle

    def os_info(self):
        return ("linux", "x86_64")

    def check_required_groups(self):
        pass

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


class TestStaticBusPrintsTheSlotType(unittest.TestCase):
    """`amd-smi static --bus` prints the form factor value the library writes.

    The real binding decodes the value; the real CLI and logger print it.
    """

    @classmethod
    def setUpClass(cls):
        if not STATIC_PATH or not os.path.isfile(STATIC_PATH):
            raise unittest.SkipTest(f"amd-smi CLI static.py not found (looked in {_CLI_DIR})")
        wrapper = fake_module(
            "amdsmi.amdsmi_wrapper",
            AMDSMI_STATUS_INVAL=1,
            AMDSMI_STATUS_NOT_SUPPORTED=2,
            AMDSMI_STATUS_NO_PERM=10,
            # amdsmi_helpers reads these while its class body runs.
            AMDSMI_STATUS_UNEXPECTED_SIZE=42,
            AMDSMI_STATUS_UNEXPECTED_DATA=43,
        )
        exception = fake_module(
            "amdsmi.amdsmi_exception", AmdSmiLibraryException=_StubLibraryException
        )
        cls.interface = fake_module(
            "amdsmi.amdsmi_interface",
            amdsmi_wrapper=wrapper,
            AmdSmiLibraryException=_StubLibraryException,
            amdsmi_get_gpu_device_bdf=lambda _handle: "0000:01:00.0",
            amdsmi_get_gpu_pci_bandwidth=lambda _handle: {
                "transfer_rate": {"num_supported": 0},
                "lanes": [],
            },
        )
        modules = {
            "amdsmi": fake_module(
                "amdsmi", amdsmi_interface=cls.interface, amdsmi_exception=exception
            ),
            "amdsmi.amdsmi_interface": cls.interface,
            "amdsmi.amdsmi_exception": exception,
            "amdsmi.amdsmi_wrapper": wrapper,
            # The real amdsmi_init initializes the library when imported.
            "amdsmi_init": fake_module(
                "amdsmi_init",
                AMDSMI_INIT_FLAG=0,
                AMD_VENDOR_ID=0x1002,
                amdsmi_interface=cls.interface,
                amdsmi_exception=exception,
            ),
        }
        # Imported afresh against the stubs, and put back when the class finishes.
        for name in ("amdsmi_helpers", "amdsmi_logger", "amdsmi_cli_exceptions", "BDF"):
            modules[name] = None
        stub_modules(cls, modules)
        try:
            cls.module = load_cli_module("static_slot_type_under_test", STATIC_PATH, _CLI_DIR)
            import amdsmi_helpers
            import amdsmi_logger
        except BaseException:
            # unittest skips tearDownClass when setUpClass raises; restore the stubs here.
            cls.tearDownClass()
            raise
        cls.helpers_module = amdsmi_helpers
        cls.logger_module = amdsmi_logger

    def _print(self, slot_type, output_format):
        """Run `amd-smi static --bus` on one GPU whose library writes `slot_type`."""
        self.interface.amdsmi_get_pcie_info = lambda _handle: _pcie_info_for(slot_type)
        helpers = _FakeHelpers(self.helpers_module)
        command = self.module.StaticCommands()
        command.helpers = helpers
        command.logger = self.logger_module.AMDSMILogger(
            format=output_format, destination="stdout", helpers=helpers
        )
        command.group_check_printed = True
        # Not 0: static_gpu treats a falsy device handle as "no device selected".
        command.device_handles = [1]
        command.cpu_handles = []
        # NIC discovery probes the host; this invocation is about one GPU.
        command._static_nics = lambda *args, **kwargs: False

        selectors = dict.fromkeys(
            (
                "asic",
                "bus",
                "vbios",
                "driver",
                "ras",
                "vram",
                "cache",
                "board",
                "process_isolation",
                "clock",
                "mem_carveout",
                "partition",
                "limit",
                "soc_pstate",
                "xgmi_plpd",
                "profile",
                "power_stabilization",
                "numa",
                "dfc_ucode",
                "fb_info",
                "num_vf",
                "cuid",
            ),
            False,
        )
        selectors.update(gpu=None, cpu=None, nic=None, bus=True)

        printed = io.StringIO()
        with redirect_stdout(printed):
            command.static(argparse.Namespace(**selectors))
        return printed.getvalue()

    def test_human_readable_output_names_the_slot_type(self):
        for value, name in ((4, "EAM"), (1, "OAM"), (3, "UNKNOWN")):
            with self.subTest(value=value):
                self.assertRegex(
                    self._print(value, "human_readable"), rf"(?m)^\s+SLOT_TYPE: {name}$"
                )

    def test_json_output_names_the_slot_type(self):
        for value, name in ((4, "EAM"), (1, "OAM"), (3, "UNKNOWN")):
            with self.subTest(value=value):
                document = json.loads(self._print(value, "json"))
                self.assertEqual(document["gpu_data"][0]["bus"]["slot_type"], name)
