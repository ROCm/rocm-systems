#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""``--ampp``/``--power-stabilization`` must not unconditionally suppress NIC output.

Covers a bug introduced alongside the AMPP readable-name feature:
``static()`` cleared ``args.nic`` whenever ``--ampp``/``--power-stabilization`` was set,
before ``_static_ainic()`` ever got a chance to look at ``--asic``/``--bus``/``--driver``/
``--numa``. That made ``amd-smi static --asic --ampp`` silently drop the NIC's ASIC block,
even though ``--nic 0 --ampp --asic`` (explicit ``--nic``) still printed it -- the implicit
and explicit paths disagreed. ``--cpu``/``--gpu`` keep the same unconditional-clear
behavior intentionally (out of scope for this bug); only the two new terms were removed.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from common.common import cli_search_order, fake_module, find_cli_dir, load_cli_module

_CLI_DIR = find_cli_dir(*cli_search_order(str(Path(__file__).resolve().parent)))
_SUBCOMMANDS = Path(_CLI_DIR) / "subcommands" if _CLI_DIR else None


def _amdsmi_stubs() -> dict:
    exception = fake_module("amdsmi.amdsmi_exception", AmdSmiLibraryException=Exception)
    interface = fake_module("amdsmi.amdsmi_interface", AMDSMI_MAX_RAIL_INDEX=0xFFFFFFFF)
    package = fake_module("amdsmi", amdsmi_exception=exception, amdsmi_interface=interface)
    return {
        "amdsmi": package,
        "amdsmi.amdsmi_exception": exception,
        "amdsmi.amdsmi_interface": interface,
        "amdsmi_helpers": fake_module("amdsmi_helpers", AMDSMIHelpers=object),
        "amdsmi_cli_exceptions": fake_module(
            "amdsmi_cli_exceptions", AmdSmiInvalidParameterException=Exception
        ),
    }


def _load_static() -> types.ModuleType:
    path = _SUBCOMMANDS / "static.py" if _SUBCOMMANDS else None
    with mock.patch.dict(sys.modules, _amdsmi_stubs()):
        return load_cli_module(
            "static_ampp_nic_filter", str(path) if path else None, sys_path_dir=_CLI_DIR
        )


def _command(static_module: types.ModuleType, **attributes) -> object:
    """Build a StaticCommands instance without its __init__, wired to mocks.

    Both CPU and GPU subsystem init report False, so static() never reaches
    static_cpu()/static_gpu() -- only the NIC-clearing condition under test and
    the final ``if args.nic: self._static_ainic(...)`` dispatch run.
    """

    class _Command(static_module.StaticCommands):
        def __init__(self) -> None:
            self.helpers = mock.Mock()
            self.helpers.is_ainic_initialized.return_value = True
            self.helpers.is_amd_hsmp_initialized.return_value = False
            self.helpers.is_amdgpu_initialized.return_value = False
            self.logger = mock.Mock()
            self.device_handles_ainics = [mock.Mock()]
            self._static_ainic = mock.Mock()

    command = _Command()
    for name, value in attributes.items():
        setattr(command, name, value)
    return command


class TestAmppDoesNotUnconditionallyClearImplicitNic(unittest.TestCase):
    def test_asic_and_ampp_still_reaches_nic_dispatch(self) -> None:
        static_module = _load_static()
        command = _command(static_module)
        args = types.SimpleNamespace(nic=None, cpu=None, gpu=None, asic=True, ampp=True)
        command.static(args)
        command._static_ainic.assert_called_once()
        self.assertTrue(args.nic)

    def test_bus_and_power_stabilization_still_reaches_nic_dispatch(self) -> None:
        static_module = _load_static()
        command = _command(static_module)
        args = types.SimpleNamespace(
            nic=None, cpu=None, gpu=None, bus=True, power_stabilization=True
        )
        command.static(args)
        command._static_ainic.assert_called_once()
        self.assertTrue(args.nic)

    def test_bare_ampp_with_no_other_filter_still_reaches_static_ainic(self) -> None:
        # static() itself no longer special-cases ampp/power_stabilization --
        # _static_ainic() (unchanged, real logic) is the one that decides to
        # print nothing for a bare --ampp. This test only pins that static()
        # still hands it the implicit NIC list rather than clearing it first.
        static_module = _load_static()
        command = _command(static_module)
        args = types.SimpleNamespace(nic=None, cpu=None, gpu=None, ampp=True)
        command.static(args)
        command._static_ainic.assert_called_once()
        self.assertTrue(args.nic)

    def test_cpu_still_unconditionally_clears_implicit_nic(self) -> None:
        # Pre-existing, out-of-scope behavior: --cpu/--gpu keep suppressing
        # NIC output unconditionally.
        static_module = _load_static()
        command = _command(static_module)
        args = types.SimpleNamespace(nic=None, cpu=True, gpu=None)
        command.static(args)
        command._static_ainic.assert_not_called()
        self.assertIsNone(args.nic)


class TestStaticAinicSkipsNicForGpuOnlyFlags(unittest.TestCase):
    """Runs the real ``_static_ainic()``; only the library and logger are faked."""

    def _run(self, **flags: bool) -> tuple:
        static_module = _load_static()

        class _Command(static_module.StaticCommands):
            def __init__(self) -> None:
                self.helpers = mock.Mock()
                self.helpers.handle_ainics.return_value = (False, "nic-handle")
                self.helpers.get_ainic_id_from_device_handle.return_value = 0
                self.logger = mock.Mock()
                self.logger.is_json_format.return_value = True
                self.logger.store_nic_json_output = []
                self.device_handles_ainics = ["nic-handle"]
                self._get_ainics_from_args = mock.Mock(return_value=["nic-handle"])

        command = _Command()
        static_module.amdsmi_interface.amdsmi_get_ainic_info = mock.Mock(
            return_value={"asic": {"vendor": "x"}, "bus": {"bdf": "y"}}
        )
        args = types.SimpleNamespace(nic="nic-handle", **flags)
        command._static_ainic(args)
        return command.logger.store_nic_json_output, static_module.amdsmi_interface

    def test_bare_ampp_emits_no_nic_record(self) -> None:
        records, interface = self._run(ampp=True)
        self.assertEqual(records, [])
        interface.amdsmi_get_ainic_info.assert_not_called()

    def test_bare_power_stabilization_emits_no_nic_record(self) -> None:
        records, _ = self._run(power_stabilization=True)
        self.assertEqual(records, [])

    def test_asic_with_ampp_still_emits_the_nic_asic_block(self) -> None:
        records, _ = self._run(asic=True, ampp=True)
        self.assertEqual(records, [{"nic": 0, "asic": {"vendor": "x"}}])
