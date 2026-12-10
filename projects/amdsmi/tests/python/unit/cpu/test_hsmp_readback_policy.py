#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the test-suite copy of the HSMP read-back policy (hardware-free).

The policy mirrors check_hsmp_proto_ver_ge7() in the library: protocol >= 7 and
Family 1Ah Model 50h-5Fh.
"""

import unittest

import common.common as common


class TestHsmpReadbackPolicy(unittest.TestCase):
    def test_supported_range(self):
        for model in (0x50, 0x5F):
            self.assertTrue(common.hsmp_readback_supported(7, 0x1A, model))
        self.assertTrue(common.hsmp_readback_supported(8, 0x1A, 0x55))

    def test_old_protocol_unsupported(self):
        self.assertFalse(common.hsmp_readback_supported(6, 0x1A, 0x50))

    def test_other_family_unsupported(self):
        self.assertFalse(common.hsmp_readback_supported(7, 0x19, 0x50))

    def test_model_outside_range_unsupported(self):
        for model in (0x4F, 0x60, 0x00):
            self.assertFalse(common.hsmp_readback_supported(7, 0x1A, model))
