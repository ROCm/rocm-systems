#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Card form factor names from amdsmi_get_pcie_info() (hardware-free)."""

import unittest
from unittest import mock

from common.common import amdsmi


def _slot_type_for(value: int) -> str:
    """Return the slot type amdsmi_get_pcie_info() reports when the library writes `value`."""
    handle = amdsmi.amdsmi_wrapper.amdsmi_processor_handle()

    def _stub(_handle, info_ptr):
        info_ptr._obj.pcie_static.slot_type = value
        return 0

    with mock.patch.object(amdsmi.amdsmi_wrapper, "amdsmi_get_pcie_info", _stub):
        return amdsmi.amdsmi_interface.amdsmi_get_pcie_info(handle)["pcie_static"]["slot_type"]


class TestPcieSlotType(unittest.TestCase):
    """The C library's form factor values, decoded by name."""

    def test_each_form_factor_value_has_its_name(self):
        for value, name in ((0, "PCIE"), (1, "OAM"), (2, "CEM"), (3, "UNKNOWN"), (4, "EAM")):
            with self.subTest(value=value):
                self.assertEqual(_slot_type_for(value), name)

    def test_eam_constant_is_the_c_value(self):
        self.assertEqual(amdsmi.amdsmi_wrapper.AMDSMI_CARD_FORM_FACTOR_EAM, 4)
