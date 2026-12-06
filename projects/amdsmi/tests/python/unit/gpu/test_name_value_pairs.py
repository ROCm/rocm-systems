#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Name/value pair decoding unit tests (hardware-free).

Covers the buffer walk shared by amdsmi_get_gpu_pm_metrics_info() and
amdsmi_get_gpu_reg_table_info(). The library returns an array of the
amdsmi_name_value_t records declared in amdsmi.h, so the buffers here are
built the same way. What the library itself returns is checked by
tests/amd_smi_test/unit/gpu/name_value_info_test.cc.
"""

import ctypes
import importlib
import unittest
from unittest import mock

from common.common import amdsmi

_NameValue = amdsmi.amdsmi_wrapper.amdsmi_name_value_t
_utils = importlib.import_module(amdsmi.__name__ + ".amdsmi_interface_utils")
_FIXED = _utils._NAME_VALUE_RECORDS_SINCE


def _decode(pairs, version=_FIXED, record=_NameValue):
    """Decode *pairs* from a buffer of *record*s, as a library of *version* returns it."""
    buffer = (record * max(1, len(pairs)))()
    for i, (name, value) in enumerate(pairs):
        buffer[i].name = name.encode()
        buffer[i].value = value
    pointer = ctypes.cast(buffer, ctypes.POINTER(_NameValue))
    with mock.patch.object(_utils, "_library_version", return_value=version):
        return amdsmi.amdsmi_interface._get_name_value(ctypes.c_uint32(len(pairs)), pointer)


class TestAmdSmiNameValuePairs(unittest.TestCase):
    """Hardware-free unit tests for _get_name_value."""

    def test_record_layout_matches_amdsmi_h(self):
        # char name[AMDSMI_MAX_STRING_LENGTH] (256) followed by a uint64_t value.
        self.assertEqual(ctypes.sizeof(_NameValue), 264)
        self.assertEqual(_NameValue.value.offset, 256)

    def test_round_trip_preserves_all_pairs(self):
        pairs = [("clk_gfxclk", 1500), ("clk_socclk", 1100), ("temp_hotspot", 62)]
        self.assertEqual(_decode(pairs), [{"name": n, "value": v} for n, v in pairs])

    def test_full_pm_metrics_table_round_trips(self):
        # A table of 259 records.
        pairs = [("metric[%d]" % i, (i + 1) * 0x0101010101) for i in range(259)]
        self.assertEqual(_decode(pairs), [{"name": n, "value": v} for n, v in pairs])

    def test_max_length_name_round_trips(self):
        # rocm_smi names are at most 63 characters; the public field holds 255.
        pairs = [("a" * 63, 0xFFFFFFFFFFFFFFFF), ("b" * 255, 7), ("next", 8)]
        self.assertEqual(_decode(pairs), [{"name": n, "value": v} for n, v in pairs])

    def test_zero_count_returns_empty(self):
        self.assertEqual(_decode([]), [])

    def test_the_new_layout_starts_at_library_27_4(self):
        self.assertEqual(_FIXED, (27, 4))
        pairs = [("clk_gfxclk", 1500), ("b" * 255, 7)]
        for version in ((27, 4), (27, 5), (28, 0)):
            with self.subTest(version=version):
                self.assertEqual(
                    _decode(pairs, version), [{"name": n, "value": v} for n, v in pairs]
                )

    def test_older_library_records_use_the_old_layout(self):
        # Libraries before 27.4 return rocm_smi's 72-byte records under the same SONAME.
        pairs = [("clk_gfxclk", 1500), ("a" * 63, 0xFFFFFFFFFFFFFFFF), ("next", 8)]
        for version in ((27, 3), (27, 0), (26, 9)):
            with self.subTest(version=version):
                decoded = _decode(pairs, version, _utils._RsmiNameValue)
                self.assertEqual(decoded, [{"name": n, "value": v} for n, v in pairs])

    def test_library_without_a_version_uses_the_old_layout(self):
        pairs = [("clk_gfxclk", 1500), ("clk_socclk", 1100)]
        decoded = _decode(pairs, None, _utils._RsmiNameValue)
        self.assertEqual(decoded, [{"name": n, "value": v} for n, v in pairs])

    def test_old_record_layout_is_rsmi_name_value_t(self):
        # char name[64] followed by a uint64_t value.
        self.assertEqual(ctypes.sizeof(_utils._RsmiNameValue), 72)
        self.assertEqual(_utils._RsmiNameValue.value.offset, 64)

    def test_library_version_comes_from_the_loaded_library(self):
        expected = amdsmi.amdsmi_wrapper.amdsmi_version_t()
        self.assertEqual(amdsmi.amdsmi_wrapper.amdsmi_get_lib_version(ctypes.byref(expected)), 0)
        self.assertEqual(_utils._library_version(), (expected.major, expected.minor))

    def test_library_that_cannot_report_its_version_gives_none(self):
        with mock.patch.object(amdsmi.amdsmi_wrapper, "amdsmi_get_lib_version", return_value=1):
            self.assertIsNone(_utils._library_version())

    def test_this_build_reads_its_own_records(self):
        # No mock: the library this module was built with returns amdsmi_name_value_t records.
        module = amdsmi.amdsmi_wrapper._module_version()
        if module is not None and module != _utils._library_version():
            self.skipTest("the loaded library is not from this module's build")
        pairs = [("clk_gfxclk", 1500), ("clk_socclk", 1100)]
        buffer = (_NameValue * len(pairs))()
        for i, (name, value) in enumerate(pairs):
            buffer[i].name = name.encode()
            buffer[i].value = value
        pointer = ctypes.cast(buffer, ctypes.POINTER(_NameValue))
        decoded = amdsmi.amdsmi_interface._get_name_value(ctypes.c_uint32(len(pairs)), pointer)
        self.assertEqual(decoded, [{"name": n, "value": v} for n, v in pairs])
