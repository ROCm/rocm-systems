#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""amdsmi_get_clock_info() reports clk_deep_sleep as a bool (hardware-free)."""

import unittest
from unittest import mock

from common.common import amdsmi


class TestClockInfoDeepSleep(unittest.TestCase):
    def _clk_deep_sleep(self, raw: int):
        def _fake_get_clock_info(_handle, _clk_type, info_ptr):
            info_ptr._obj.clk_deep_sleep = raw
            return amdsmi.amdsmi_wrapper.AMDSMI_STATUS_SUCCESS

        with mock.patch.object(
            amdsmi.amdsmi_wrapper, "amdsmi_get_clock_info", side_effect=_fake_get_clock_info
        ):
            info = amdsmi.amdsmi_get_clock_info(
                amdsmi.amdsmi_wrapper.amdsmi_processor_handle(), amdsmi.AmdSmiClkType.GFX
            )
        return info["clk_deep_sleep"]

    def test_in_deep_sleep_is_true(self):
        self.assertIs(self._clk_deep_sleep(1), True)

    def test_not_in_deep_sleep_is_false(self):
        self.assertIs(self._clk_deep_sleep(0), False)

    def test_unavailable_is_na(self):
        self.assertEqual(self._clk_deep_sleep(0xFF), "N/A")
