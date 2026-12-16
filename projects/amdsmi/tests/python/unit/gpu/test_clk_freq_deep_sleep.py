#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""amdsmi_get_clk_freq() Python wrapper unit tests (hardware-free)."""

import unittest
from unittest import mock

from common.common import amdsmi

MHZ = 1_000_000


class TestAmdSmiGetClkFreqDeepSleep(unittest.TestCase):
    def _get_clk_freq(self, has_deep_sleep, frequencies):
        wrapper = amdsmi.amdsmi_wrapper
        handle = wrapper.amdsmi_processor_handle(1)

        def _fill(_handle, _clk_type, freq_ref):
            freq = freq_ref._obj
            freq.has_deep_sleep = has_deep_sleep
            freq.num_supported = len(frequencies)
            freq.current = 0
            for index, hertz in enumerate(frequencies):
                freq.frequency[index] = hertz
            return wrapper.AMDSMI_STATUS_SUCCESS

        with mock.patch.object(wrapper, "amdsmi_get_clk_freq", side_effect=_fill):
            return amdsmi.amdsmi_get_clk_freq(handle, amdsmi.AmdSmiClkType.SYS)

    def test_deep_sleep_row_is_flagged(self):
        table = [249 * MHZ, 250 * MHZ, 2400 * MHZ]
        self.assertEqual(
            self._get_clk_freq(True, table),
            {"has_deep_sleep": True, "num_supported": 3, "current": 0, "frequency": table},
        )

    def test_table_without_deep_sleep_row(self):
        table = [250 * MHZ, 2400 * MHZ]
        self.assertEqual(
            self._get_clk_freq(False, table),
            {"has_deep_sleep": False, "num_supported": 2, "current": 0, "frequency": table},
        )
