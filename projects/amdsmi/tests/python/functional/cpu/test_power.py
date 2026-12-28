#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU power: boostlimit set, socket power cap set."""

import unittest

import common.common as common
from common.common import amdsmi


class TestCpuPower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.common = common.Common(common.verbose)

    @classmethod
    def tearDownClass(cls):
        try:
            amdsmi.amdsmi_shut_down()
        except amdsmi.AmdSmiLibraryException:
            pass

    def setUp(self):
        self.raise_exception = None
        self.common.amdsmi_smart_init()
        self.common.save_cpu_state(self)
        self.common.processors = amdsmi.amdsmi_get_processor_handles()

    def tearDown(self):
        self.common.restore_cpu_state()
        amdsmi.amdsmi_shut_down()

    @staticmethod
    def _positive_int(value):
        if isinstance(value, bool) or not isinstance(value, int):
            return f"expected int, got {type(value).__name__}"
        return None if value > 0 else "expected a positive value"

    def test_cpu_core_boostlimit(self):
        self.common.print_func_name("")
        cores = self.common.cpu_handles("core")
        if not cores:
            return  # NOT_SUPPORTED was asserted by cpu_handles
        # One core is enough: every core goes through the same HSMP message.
        self.common.check_cpu_set_restore(
            "core_boostlimit",
            cores[0],
            amdsmi.amdsmi_get_cpu_core_boostlimit,
            amdsmi.amdsmi_set_cpu_core_boostlimit,
            # No invalid probe: the library does not range-check, so 0 is accepted.
            validate=self._positive_int,
        )

    # integration

    def test_cpu_socket_power_cap(self):
        self.common.print_func_name("")
        for i, cpu in enumerate(self.common.cpu_handles("socket")):
            cap_max = []
            with self.common.expect_status(
                f"\t### amdsmi_get_cpu_socket_power_cap_max(cpu={i}):",
                [amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED],
            ):
                cap_max.append(amdsmi.amdsmi_get_cpu_socket_power_cap_max(cpu))
            if not cap_max:
                continue
            limit = cap_max[0]

            def in_range(value, limit=limit):
                return self._positive_int(value) or (
                    None if value <= limit else f"{value} exceeds max {limit}"
                )

            self.common.check_cpu_set_restore(
                f"socket_power_cap(cpu={i})",
                cpu,
                amdsmi.amdsmi_get_cpu_socket_power_cap,
                amdsmi.amdsmi_set_cpu_socket_power_cap,
                # No invalid probe: max + 1 is accepted by the library and firmware.
                valid=limit,
                validate=in_range,
            )

    def test_cpu_socket_boostlimit(self):
        self.common.print_func_name("")
        sockets = self.common.cpu_handles("socket")
        cores = self.common.cpu_handles("core")
        if not sockets or not cores:
            return  # NOT_SUPPORTED was asserted by cpu_handles
        # No socket getter exists: write back the current limit of core 0 (on socket 0)
        # and check it by reading that core, so nothing is left changed.
        self.common.check_cpu_set_restore(
            "socket_boostlimit",
            sockets[0],
            lambda _socket: amdsmi.amdsmi_get_cpu_core_boostlimit(cores[0]),
            amdsmi.amdsmi_set_cpu_socket_boostlimit,
            validate=self._positive_int,
        )

    def test_get_cpu_pwr_svi_telemetry_all_rails(self):
        self.common.print_func_name("")
        self.common.Test_API_Per_GPU(
            amdsmi_get_cpu_pwr_svi_telemetry_all_rails=amdsmi.amdsmi_get_cpu_pwr_svi_telemetry_all_rails
        )
        return

    def test_get_cpu_socket_power(self):
        self.common.print_func_name("")
        self.common.Test_API_Per_GPU(amdsmi_get_cpu_socket_power=amdsmi.amdsmi_get_cpu_socket_power)
        return

    def test_get_cpu_socket_power_cap(self):
        self.common.print_func_name("")
        self.common.Test_API_Per_GPU(
            amdsmi_get_cpu_socket_power_cap=amdsmi.amdsmi_get_cpu_socket_power_cap
        )
        return

    def test_get_cpu_socket_power_cap_max(self):
        self.common.print_func_name("")
        self.common.Test_API_Per_GPU(
            amdsmi_get_cpu_socket_power_cap_max=amdsmi.amdsmi_get_cpu_socket_power_cap_max
        )
        return

    def test_set_cpu_pwr_efficiency_mode(self):
        self.common.print_func_name("")
        for i, cpu in enumerate(self.common.cpu_handles("socket")):
            # Only the mode is restored; util/ppt_limit are in/out arguments of the setter.
            for mode in (0, 1, 2):
                self.common.check_cpu_set_restore(
                    f"pwr_efficiency_mode(cpu={i})",
                    cpu,
                    lambda h: amdsmi.amdsmi_get_cpu_pwr_efficiency_mode(h)[0],
                    amdsmi.amdsmi_set_cpu_pwr_efficiency_mode,
                    invalid=255,
                    valid=mode,
                )
