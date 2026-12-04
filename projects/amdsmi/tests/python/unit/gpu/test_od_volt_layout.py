#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Overdrive voltage/frequency decoding (hardware-free).

The library fills the public amdsmi_od_volt_freq_data_t and
amdsmi_freq_volt_region_t layouts, so the stubs here write the wrapper's own
classes for those structs.
"""

import ctypes
import unittest
from unittest import mock

from common.common import amdsmi

_UINT64_MAX = 0xFFFFFFFFFFFFFFFF
_wrapper = amdsmi.amdsmi_wrapper


class TestOdVoltLayout(unittest.TestCase):
    """The wrapper's classes have the layout amdsmi.h gives these structs."""

    def test_sizes_and_offsets(self):
        # Six 32-byte ranges (two reserved words each), the 48-byte curve, then
        # num_regions and 4 bytes of tail padding.
        freq_data = _wrapper.amdsmi_od_volt_freq_data_t
        self.assertEqual(ctypes.sizeof(freq_data), 248)
        self.assertEqual(freq_data.curr_mclk_range.offset, 32)
        self.assertEqual(freq_data.sclk_freq_limits.offset, 96)
        self.assertEqual(freq_data.curve.offset, 192)
        self.assertEqual((freq_data.num_regions.offset, freq_data.num_regions.size), (240, 4))
        self.assertEqual(ctypes.sizeof(_wrapper.amdsmi_freq_volt_region_t), 64)


class TestOdVoltInfo(unittest.TestCase):
    """Each key reports its own field."""

    # Every field gets a value no other field has, the unreported fabric clock fields too, so
    # reading any field for another one fails.
    _RANGES = {
        "curr_sclk_range": (1, 2),
        "curr_mclk_range": (3, 4),
        "curr_fclk_range": (5, 6),
        "sclk_freq_limits": (7, 8),
        "mclk_freq_limits": (9, 10),
        "fclk_freq_limits": (11, 12),
    }
    _POINTS = [(13, 14), (15, 16), (17, 18)]
    _NUM_REGIONS = 19

    def _info(self, ranges):
        handle = _wrapper.amdsmi_processor_handle()

        def _stub(_handle, data_ptr):
            data = data_ptr._obj
            for name, (lower, upper) in ranges.items():
                getattr(data, name).lower_bound = lower
                getattr(data, name).upper_bound = upper
            for index, (frequency, voltage) in enumerate(self._POINTS):
                data.curve.vc_points[index].frequency = frequency
                data.curve.vc_points[index].voltage = voltage
            data.num_regions = self._NUM_REGIONS
            return 0

        with mock.patch.object(_wrapper, "amdsmi_get_gpu_od_volt_info", _stub):
            return amdsmi.amdsmi_interface.amdsmi_get_gpu_od_volt_info(handle)

    def test_each_field_reports_its_own_value(self):
        info = self._info(self._RANGES)
        for name in ("curr_sclk_range", "curr_mclk_range", "sclk_freq_limits", "mclk_freq_limits"):
            lower, upper = self._RANGES[name]
            self.assertEqual(info[name], {"lower_bound": lower, "upper_bound": upper}, name)
        self.assertEqual(
            info["curve.vc_points"],
            [{"frequency": frequency, "voltage": voltage} for frequency, voltage in self._POINTS],
        )
        self.assertEqual(info["num_regions"], self._NUM_REGIONS)

    def test_unavailable_clock_ranges_are_na(self):
        # rocm_smi leaves UINT64_MAX in a range the GPU does not report, such as OD_MCLK on MI350X.
        names = ("curr_sclk_range", "curr_mclk_range")
        for unavailable in (names[:1], names[1:], names):
            with self.subTest(unavailable=unavailable):
                ranges = dict(self._RANGES, **{n: (_UINT64_MAX, _UINT64_MAX) for n in unavailable})
                info = self._info(ranges)
                for name in names:
                    if name in unavailable:
                        want = {"lower_bound": "N/A", "upper_bound": "N/A"}
                    else:
                        want = {"lower_bound": ranges[name][0], "upper_bound": ranges[name][1]}
                    self.assertEqual(info[name], want, name)


class TestOdVoltCurveRegions(unittest.TestCase):
    """Records are read in order, and never past the buffer."""

    _WRITTEN = [((100, 200), (300, 400)), ((500, 600), (700, 800))]

    def _regions(self, reported_count):
        handle = _wrapper.amdsmi_processor_handle()

        def _stub(_handle, count_ptr, buffer):
            for region, (freq, volt) in zip(buffer, self._WRITTEN):
                region.freq_range.lower_bound, region.freq_range.upper_bound = freq
                region.volt_range.lower_bound, region.volt_range.upper_bound = volt
            count_ptr._obj.value = reported_count
            return 0

        with mock.patch.object(_wrapper, "amdsmi_get_gpu_od_volt_curve_regions", _stub):
            return amdsmi.amdsmi_interface.amdsmi_get_gpu_od_volt_curve_regions(
                handle, len(self._WRITTEN)
            )

    _EXPECTED = [
        {
            "freq_range": {"lower_bound": freq[0], "upper_bound": freq[1]},
            "volt_range": {"lower_bound": volt[0], "upper_bound": volt[1]},
        }
        for freq, volt in _WRITTEN
    ]

    def test_two_regions(self):
        self.assertEqual(self._regions(2), self._EXPECTED)

    def test_count_above_the_buffer_size(self):
        # A count above the buffer size reads only the records the buffer holds.
        self.assertEqual(self._regions(5), self._EXPECTED)
