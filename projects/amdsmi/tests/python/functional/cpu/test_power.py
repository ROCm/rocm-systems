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

    def _boost_target(self, socket):
        """A limit inside the socket's frequency range that differs from the current one."""
        try:
            rng = amdsmi.amdsmi_get_cpu_socket_freq_range(socket)
        except amdsmi.AmdSmiLibraryException as e:
            # HSMP protocols before 5 have boost limits but no frequency range message.
            if e.get_error_code() != amdsmi.AmdSmiStatus.NO_HSMP_MSG_SUP:
                raise
            self.skipTest("socket frequency range is not supported")
        fmax, fmin = (int(rng[k].split()[0]) for k in ("max_socket_freq", "min_socket_freq"))
        return lambda orig: fmax if orig != fmax else fmin

    def test_cpu_core_boostlimit(self):
        self.common.print_func_name("")
        sockets = self.common.cpu_handles("socket")
        cores = self.common.cpu_handles("core")
        if not sockets or not cores:
            return  # NOT_SUPPORTED was asserted by cpu_handles
        # One core is enough: every core goes through the same HSMP message.
        self.common.check_cpu_set_restore(
            "core_boostlimit",
            cores[0],
            amdsmi.amdsmi_get_cpu_core_boostlimit,
            amdsmi.amdsmi_set_cpu_core_boostlimit,
            valid=self._boost_target(sockets[0]),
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
                valid=lambda orig, limit=limit: limit if orig != limit else limit - 1000,
                validate=in_range,
            )

    def test_cpu_socket_boostlimit(self):
        self.common.print_func_name("")
        sockets = self.common.cpu_handles("socket")
        cores = self.common.cpu_handles("core")
        if not sockets or not cores:
            return  # NOT_SUPPORTED was asserted by cpu_handles
        # No socket getter exists: the state is the limit of every core on socket 0.
        # Cores are enumerated socket by socket.
        socket_cores = cores[: len(cores) // len(sockets)]

        def get(_socket):
            return tuple(amdsmi.amdsmi_get_cpu_core_boostlimit(c) for c in socket_cores)

        def set_(socket, limits):
            if len(set(limits)) == 1:
                amdsmi.amdsmi_set_cpu_socket_boostlimit(socket, limits[0])
            else:  # a saved original with per-core limits
                for core, limit in zip(socket_cores, limits):
                    amdsmi.amdsmi_set_cpu_core_boostlimit(core, limit)

        target = self._boost_target(sockets[0])
        self.common.check_cpu_set_restore(
            "socket_boostlimit",
            sockets[0],
            get,
            set_,
            valid=lambda orig: (target(orig[0]),) * len(orig),
            validate=lambda limits: next(
                (err for err in map(self._positive_int, limits) if err), None
            ),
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
        # Other CPUs echo the request on read-back, so a write there cannot be undone. That
        # includes the invalid probe: the library passes 255 to the firmware as mode 7.
        if not common._is_family_1ah_model_50h_5fh(self.common.cpu_family_model()):
            self.skipTest("the power efficiency mode cannot be read back on this CPU")

        def set_(handle, value):
            # util and ppt_limit only apply to modes 4 and 5; the rest use the defaults.
            amdsmi.amdsmi_set_cpu_pwr_efficiency_mode(
                handle, *(value if value[0] in (4, 5) else value[:1])
            )

        for i, cpu in enumerate(self.common.cpu_handles("socket")):
            for mode in (0, 1, 2):
                self.common.check_cpu_set_restore(
                    f"pwr_efficiency_mode(cpu={i})",
                    cpu,
                    amdsmi.amdsmi_get_cpu_pwr_efficiency_mode,
                    set_,
                    invalid=(255, 0, 0),
                    valid=(mode, 0, 0),
                    same=common._same_pwr_efficiency_mode,
                )
