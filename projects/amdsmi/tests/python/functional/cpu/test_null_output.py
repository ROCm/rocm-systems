#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU getters: a NULL output pointer returns AMDSMI_STATUS_INVAL instead of crashing."""

import unittest

import common.common as common
from common.common import amdsmi

_DISCOVERY_APIS = ("amdsmi_get_cpu_handles", "amdsmi_get_cpucore_handles")
_CORE_APIS = ("amdsmi_get_cpu_core_boostlimit", "amdsmi_get_cpu_core_current_freq_limit")
_SOCKET_APIS = ("amdsmi_get_cpu_ddr_bw", "amdsmi_get_cpu_model_name")
_SOCKET_ARG_APIS = (
    "amdsmi_get_cpu_dimm_temp_range_and_refresh_rate",
    "amdsmi_get_cpu_dimm_power_consumption",
    "amdsmi_get_cpu_dimm_thermal_sensor",
    "amdsmi_get_cpu_socket_lclk_dpm_level",
)


class TestCpuNullOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(hasattr(amdsmi.amdsmi_wrapper, n) for n in _DISCOVERY_APIS):
            raise unittest.SkipTest("CPU support not built (ENABLE_ESMI_LIB=OFF)")
        cls.common = common.Common(common.verbose)

    @classmethod
    def tearDownClass(cls):
        try:
            amdsmi.amdsmi_shut_down()
        except amdsmi.AmdSmiLibraryException:
            pass

    def setUp(self):
        self.common.amdsmi_smart_init()

    def tearDown(self):
        amdsmi.amdsmi_shut_down()

    def _assert_inval(self, name, handle, *args):
        func = getattr(amdsmi.amdsmi_wrapper, name)
        self.assertEqual(func(handle, *args, None), amdsmi.amdsmi_wrapper.AMDSMI_STATUS_INVAL, name)

    def test_null_output_core_getters(self):
        self.common.print_func_name("")
        cores = amdsmi.amdsmi_get_cpucore_handles()
        if not cores:
            self.skipTest("No CPU core handles")
        for name in _CORE_APIS:
            with self.subTest(api=name):
                self._assert_inval(name, cores[0])

    def test_null_output_socket_getters(self):
        self.common.print_func_name("")
        sockets = amdsmi.amdsmi_get_cpu_handles()["processor_handles"]
        if not sockets:
            self.skipTest("No CPU socket handles")
        for name in _SOCKET_APIS:
            with self.subTest(api=name):
                self._assert_inval(name, sockets[0])
        for name in _SOCKET_ARG_APIS:
            with self.subTest(api=name):
                self._assert_inval(name, sockets[0], 0)
