#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU XGMI: link width get/set."""

import os
import unittest

import common.common as common
from common.common import amdsmi


class TestCpuXgmi(unittest.TestCase):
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
    def _different_xgmi_width(current):
        """A valid (min_width, max_width), 0 <= min <= max <= 2, that differs from *current*."""
        base = (current["min_width"], current["max_width"])
        return next(r for r in ((0, 2), (1, 2), (0, 1), (0, 0)) if r != base)

    def test_set_cpu_xgmi_width(self):
        self.common.print_func_name("")

        # Requires exclusive access to the host: run one runner per host. The
        # restore does not run on a kill or CI timeout, and two jobs on one socket
        # could record each other's temporary state as the original.

        # amdsmi_set_cpu_xgmi_width derives the socket index from the handle's
        # processor index and forwards it to ESMI; it does not validate that the
        # handle is a CPU. A GPU handle would reuse its index as a socket index and
        # reprogram a real socket's XGMI link width on a combined GPU + EPYC host,
        # so that sweep is intentionally omitted.
        correct_processor = [amdsmi.AmdSmiStatus.SUCCESS]
        # NO_PERM is only legitimate when /dev/hsmp really is not writable.
        if not os.access("/dev/hsmp", os.W_OK):
            correct_processor.append(amdsmi.AmdSmiStatus.NO_PERM)
        null_check = [amdsmi.AmdSmiStatus.INVAL]

        try:
            cpu_handles = amdsmi.amdsmi_get_cpu_handles()["processor_handles"]
        except amdsmi.AmdSmiLibraryException:
            cpu_handles = []
        self.common.print(f"\t### amdsmi_get_cpu_handles(): cpu_count={len(cpu_handles)}")
        if not cpu_handles:
            self.common.print("\tNo CPU sockets on machine, unable to test with valid cpu handles.")

        # The original widths are restored from setUp / tearDown via CPU_STATE_ENTRIES.
        read_accept = [amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED]
        if not os.access("/dev/hsmp", os.R_OK):
            read_accept.append(amdsmi.AmdSmiStatus.NO_PERM)
        # Same rule as test_get_cpu_xgmi_width: a single-socket host has no
        # socket-to-socket XGMI link, so the width read-back may return INVAL.
        if len(cpu_handles) == 1:
            read_accept.append(amdsmi.AmdSmiStatus.INVAL)
        any_written = False
        problems = []
        with self.common.status_sweep():
            # The null and None checks need no CPU socket: the native library rejects a
            # null handle (INVAL) and the Python wrapper rejects a non-handle type
            # before any native call, so both run on hosts with no CPU/HSMP driver.
            msg = "\t### amdsmi_set_cpu_xgmi_width(cpu=null handle):"
            null_handle = amdsmi.amdsmi_wrapper.amdsmi_processor_handle()
            with self.common.expect_status(msg, null_check):
                amdsmi.amdsmi_set_cpu_xgmi_width(null_handle, 0, 0)

            msg = "\t### amdsmi_set_cpu_xgmi_width(cpu=None):"
            with self.common.expect_status(msg, raises=amdsmi.AmdSmiParameterException):
                amdsmi.amdsmi_set_cpu_xgmi_width(None, 0, 0)

            for i, cpu in enumerate(cpu_handles):
                msg = f"\t### amdsmi_get_cpu_xgmi_width(cpu={i}) baseline:"
                current = None
                with self.common.expect_status(msg, read_accept):
                    current = amdsmi.amdsmi_get_cpu_xgmi_width(cpu)
                if current is None:
                    self.common.print(
                        f"\tcpu={i}: original XGMI width not readable, skipping set "
                        "since it could not be restored."
                    )
                    continue
                # A different width than the baseline, so the re-read can tell an
                # applied write from a no-op or rejected one.
                min_width, max_width = self._different_xgmi_width(current)
                msg = (
                    f"\t### amdsmi_set_cpu_xgmi_width(cpu={i}, "
                    f"min_width={min_width}, max_width={max_width}):"
                )
                wrote = False
                with self.common.expect_status(msg, correct_processor):
                    amdsmi.amdsmi_set_cpu_xgmi_width(cpu, min_width, max_width)
                    wrote = True
                if not wrote:
                    continue
                any_written = True
                msg = f"\t### amdsmi_get_cpu_xgmi_width(cpu={i}) after write:"
                actual = None
                with self.common.expect_status(msg, [amdsmi.AmdSmiStatus.SUCCESS]):
                    actual = amdsmi.amdsmi_get_cpu_xgmi_width(cpu)
                if actual is not None and actual != {
                    "min_width": min_width,
                    "max_width": max_width,
                }:
                    problems.append(
                        f"cpu={i}: xgmi width is {actual} after writing "
                        f"min_width={min_width}, max_width={max_width}"
                    )

        if problems:
            raise AssertionError("\n".join(problems))
        if not any_written:
            self.common.print("\tXGMI width: no socket written: original state not readable")

    def test_get_cpu_xgmi_width(self):
        self.common.print_func_name("")

        # NOT_SUPPORTED is accepted because the getter returns it on CPUs outside
        # its supported family/model, and the status is printed for every call so
        # the log records what was returned. A GPU handle must be rejected with INVAL.
        accept = [amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED]
        # NO_PERM is only legitimate when /dev/hsmp really is not readable.
        if not os.access("/dev/hsmp", os.R_OK):
            accept.append(amdsmi.AmdSmiStatus.NO_PERM)
        # A null (default-constructed) handle hits the C-layer null check -> INVAL.
        null_check = [amdsmi.AmdSmiStatus.INVAL]

        try:
            cpu_handles = amdsmi.amdsmi_get_cpu_handles()["processor_handles"]
        except amdsmi.AmdSmiLibraryException:
            cpu_handles = []
        self.common.print(f"\t### amdsmi_get_cpu_handles(): cpu_count={len(cpu_handles)}")
        if not cpu_handles:
            self.common.print("\tNo CPU sockets on machine, unable to test with valid cpu handles.")
        # A single-socket host has no socket-to-socket XGMI link, so INVAL is accepted
        # there, as in test_set_cpu_xgmi_width.
        if len(cpu_handles) == 1:
            accept.append(amdsmi.AmdSmiStatus.INVAL)

        # status_sweep() collects every expect_status failure in the test and
        # raises once at the end.
        values = []
        with self.common.status_sweep():
            # The null and None checks need no CPU socket: the native library rejects
            # a null handle (INVAL) and the Python wrapper rejects a non-handle type
            # before any native call, so both run on hosts with no CPU/HSMP driver.
            msg = "\t### amdsmi_get_cpu_xgmi_width(cpu=null handle):"
            null_handle = amdsmi.amdsmi_wrapper.amdsmi_processor_handle()
            with self.common.expect_status(msg, null_check):
                amdsmi.amdsmi_get_cpu_xgmi_width(null_handle)

            msg = "\t### amdsmi_get_cpu_xgmi_width(cpu=None):"
            with self.common.expect_status(msg, raises=amdsmi.AmdSmiParameterException):
                amdsmi.amdsmi_get_cpu_xgmi_width(None)

            self.common.expect_gpu_handles_rejected(
                "amdsmi_get_cpu_xgmi_width", amdsmi.amdsmi_get_cpu_xgmi_width
            )

            for i, cpu in enumerate(cpu_handles):
                msg = f"\t### amdsmi_get_cpu_xgmi_width(cpu={i}):"
                val = None
                with self.common.expect_status(msg, accept):
                    val = amdsmi.amdsmi_get_cpu_xgmi_width(cpu)
                if val is None:
                    continue  # not SUCCESS: the status is already printed
                self.common.print(f"\t    data: {val}")
                values.append((i, val))

        # A SUCCESS must also carry sane data; status alone would let
        # swapped or out-of-range min/max out-params pass. Per ESMI
        # (esmi_xgmi_width_get), the width is an encoded level in [0, 2]
        # with min <= max.
        problems = []
        for i, val in values:
            if not 0 <= val["min_width"] <= val["max_width"] <= 2:
                problems.append(
                    f"cpu={i}: xgmi widths must satisfy 0 <= min_width <= max_width <= 2: {val}"
                )
        if problems:
            raise AssertionError("\n".join(problems))
        return
