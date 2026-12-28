#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU P-state: APB, DF P-state range."""

import os
import unittest

import common.common as common
from common.common import amdsmi


class TestCpuPstate(unittest.TestCase):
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

    def _apb_call(self, msg, call):
        """Run an APB write under expect_status; True when it returned SUCCESS."""
        accept = [amdsmi.AmdSmiStatus.SUCCESS]
        if not os.access("/dev/hsmp", os.W_OK):
            accept.append(amdsmi.AmdSmiStatus.NO_PERM)
        ok = False
        with self.common.expect_status(msg, accept):
            call()
            ok = True
        return ok

    def _apb_write_roundtrip(self, name, write, expect, bad_handle_call):
        """Run an APB write on every CPU socket and re-read the status.

        `write(i, cpu, original)` issues the write through expect_status and returns
        True when it succeeded; `expect(original)` returns the status dict the socket
        must report afterwards. A socket whose original state cannot be read is not
        written, since it could not be restored. The original state is restored from
        setUp / tearDown via CPU_STATE_ENTRIES.

        `bad_handle_call(cpu, original)` is used for the null/None handle checks.
        """
        null_check = [amdsmi.AmdSmiStatus.INVAL]
        problems = []

        try:
            cpu_handles = amdsmi.amdsmi_get_cpu_handles()["processor_handles"]
        except amdsmi.AmdSmiLibraryException:
            cpu_handles = []
        if not cpu_handles:
            self.common.print("\tNo CPU sockets on machine, unable to test with valid cpu handles.")

        any_written = False
        read_accept = [amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED]
        if not os.access("/dev/hsmp", os.R_OK):
            read_accept.append(amdsmi.AmdSmiStatus.NO_PERM)
        with self.common.status_sweep():
            msg = f"\t### {name}(cpu=null handle):"
            null_handle = amdsmi.amdsmi_wrapper.amdsmi_processor_handle()
            with self.common.expect_status(msg, null_check):
                bad_handle_call(null_handle, {"apb_disabled": 0, "pstate": 0})

            msg = f"\t### {name}(cpu=None):"
            with self.common.expect_status(msg, raises=amdsmi.AmdSmiParameterException):
                bad_handle_call(None, {"apb_disabled": 0, "pstate": 0})

            for i, cpu in enumerate(cpu_handles):
                msg = f"\t### amdsmi_get_cpu_apb_status(cpu={i}) baseline:"
                original = None
                with self.common.expect_status(msg, read_accept):
                    original = amdsmi.amdsmi_get_cpu_apb_status(cpu)
                if original is None:
                    self.common.print(
                        f"\tcpu={i}: original APB state not readable, skipping {name} "
                        "since it could not be restored."
                    )
                    continue
                if not write(i, cpu, original):
                    continue
                any_written = True
                # The library maps some rejected writes to SUCCESS, so only the
                # re-read proves the write took effect.
                msg = f"\t### amdsmi_get_cpu_apb_status(cpu={i}) after {name}:"
                actual = None
                with self.common.expect_status(msg, [amdsmi.AmdSmiStatus.SUCCESS]):
                    actual = amdsmi.amdsmi_get_cpu_apb_status(cpu)
                if actual is None:
                    continue
                wanted = expect(original)
                if actual["apb_disabled"] != wanted["apb_disabled"]:
                    problems.append(f"cpu={i}: apb_disabled not updated after {name}")
                elif wanted["apb_disabled"] and actual["pstate"] != wanted["pstate"]:
                    problems.append(f"cpu={i}: pstate not updated after {name}")

        if problems:
            raise AssertionError("\n".join(problems))
        if not any_written:
            self.common.print(f"\t{name}: no socket written: original state not readable")

    def _apb_disable(self, i, cpu):
        msg = f"\t### amdsmi_cpu_apb_disable(cpu={i}, pstate=0):"
        return self._apb_call(msg, lambda: amdsmi.amdsmi_cpu_apb_disable(cpu, 0))

    def test_cpu_apb_disable(self):
        self.common.print_func_name("")
        self._apb_write_roundtrip(
            "amdsmi_cpu_apb_disable",
            lambda i, cpu, original: self._apb_disable(i, cpu),
            lambda original: {"apb_disabled": 1, "pstate": 0},
            lambda cpu, original: amdsmi.amdsmi_cpu_apb_disable(cpu, 0),
        )

    def test_cpu_apb_enable(self):
        self.common.print_func_name("")

        def enable(i, cpu, original):
            # APB is normally already enabled, so enabling it would be
            # indistinguishable from a no-op. Disable it first and confirm that
            # took effect, so the post-write re-read proves enable changed state.
            if not original["apb_disabled"]:
                if not self._apb_disable(i, cpu):
                    return False
                msg = f"\t### amdsmi_get_cpu_apb_status(cpu={i}) after precondition disable:"
                mid = None
                with self.common.expect_status(msg, [amdsmi.AmdSmiStatus.SUCCESS]):
                    mid = amdsmi.amdsmi_get_cpu_apb_status(cpu)
                if mid is None:
                    return False
                self.assertEqual(
                    mid["apb_disabled"], 1, "precondition: APB did not disable before enable"
                )
            msg = f"\t### amdsmi_cpu_apb_enable(cpu={i}):"
            return self._apb_call(msg, lambda: amdsmi.amdsmi_cpu_apb_enable(cpu))

        self._apb_write_roundtrip(
            "amdsmi_cpu_apb_enable",
            enable,
            lambda original: {"apb_disabled": 0, "pstate": original["pstate"]},
            lambda cpu, original: amdsmi.amdsmi_cpu_apb_enable(cpu),
        )

    def test_get_cpu_apb_status(self):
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

        # status_sweep() collects every expect_status failure in the test and
        # raises once at the end.
        values = []
        with self.common.status_sweep():
            # The null and None checks need no CPU socket: the native library rejects
            # a null handle (INVAL) and the Python wrapper rejects a non-handle type
            # before any native call, so both run on hosts with no CPU/HSMP driver.
            msg = "\t### amdsmi_get_cpu_apb_status(cpu=null handle):"
            null_handle = amdsmi.amdsmi_wrapper.amdsmi_processor_handle()
            with self.common.expect_status(msg, null_check):
                amdsmi.amdsmi_get_cpu_apb_status(null_handle)

            msg = "\t### amdsmi_get_cpu_apb_status(cpu=None):"
            with self.common.expect_status(msg, raises=amdsmi.AmdSmiParameterException):
                amdsmi.amdsmi_get_cpu_apb_status(None)

            self.common.expect_gpu_handles_rejected(
                "amdsmi_get_cpu_apb_status", amdsmi.amdsmi_get_cpu_apb_status
            )

            for i, cpu in enumerate(cpu_handles):
                msg = f"\t### amdsmi_get_cpu_apb_status(cpu={i}):"
                val = None
                with self.common.expect_status(msg, accept):
                    val = amdsmi.amdsmi_get_cpu_apb_status(cpu)
                if val is None:
                    continue  # not SUCCESS: the status is already printed
                self.common.print(f"\t    data: {val}")
                values.append((i, val))

        # A SUCCESS must also carry sane data; status alone would let
        # swapped or garbage out-params (e.g. apb_disabled == 7) pass.
        problems = []
        for i, val in values:
            if val["apb_disabled"] not in (0, 1):
                problems.append(f"cpu={i}: apb_disabled must be 0 or 1, got {val['apb_disabled']}")
            elif val["apb_disabled"] == 1 and not 0 <= val["pstate"] <= 7:
                problems.append(f"cpu={i}: pstate out of range [0, 7], got {val['pstate']}")
        if problems:
            raise AssertionError("\n".join(problems))
        return

    @staticmethod
    def _different_df_range(current):
        """A valid (min_pstate, max_pstate), 0 <= max <= min <= 2, that differs from *current*."""
        base = (current["min_pstate"], current["max_pstate"])
        return next(r for r in ((2, 0), (1, 0), (2, 1), (0, 0)) if r != base)

    def test_set_cpu_df_pstate_range(self):
        self.common.print_func_name("")

        # amdsmi_set_cpu_df_pstate_range derives the socket index from the handle's
        # processor index and forwards it to ESMI; it does not validate that the
        # handle is a CPU. A GPU handle would reuse its index as a socket index and
        # reprogram a real socket's DF P-state range on a combined GPU + EPYC host,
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

        # The original range is restored from setUp / tearDown via CPU_STATE_ENTRIES.
        read_accept = [amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED]
        if not os.access("/dev/hsmp", os.R_OK):
            read_accept.append(amdsmi.AmdSmiStatus.NO_PERM)
        any_written = False
        problems = []
        with self.common.status_sweep():
            # The null and None checks need no CPU socket: the native library rejects a
            # null handle (INVAL) and the Python wrapper rejects a non-handle type
            # before any native call, so both run on hosts with no CPU/HSMP driver.
            msg = "\t### amdsmi_set_cpu_df_pstate_range(cpu=null handle):"
            null_handle = amdsmi.amdsmi_wrapper.amdsmi_processor_handle()
            with self.common.expect_status(msg, null_check):
                amdsmi.amdsmi_set_cpu_df_pstate_range(null_handle, 0, 0)

            msg = "\t### amdsmi_set_cpu_df_pstate_range(cpu=None):"
            with self.common.expect_status(msg, raises=amdsmi.AmdSmiParameterException):
                amdsmi.amdsmi_set_cpu_df_pstate_range(None, 0, 0)

            for i, cpu in enumerate(cpu_handles):
                msg = f"\t### amdsmi_get_cpu_df_pstate_range(cpu={i}) baseline:"
                current = None
                with self.common.expect_status(msg, read_accept):
                    current = amdsmi.amdsmi_get_cpu_df_pstate_range(cpu)
                if current is None:
                    self.common.print(
                        f"\tcpu={i}: original DF P-state range not readable, skipping "
                        "set since it could not be restored."
                    )
                    continue
                # A different range than the baseline, so the re-read can tell an
                # applied write from a no-op or rejected one.
                min_pstate, max_pstate = self._different_df_range(current)
                msg = (
                    f"\t### amdsmi_set_cpu_df_pstate_range(cpu={i}, "
                    f"min_pstate={min_pstate}, max_pstate={max_pstate}):"
                )
                wrote = False
                with self.common.expect_status(msg, correct_processor):
                    amdsmi.amdsmi_set_cpu_df_pstate_range(cpu, min_pstate, max_pstate)
                    wrote = True
                if not wrote:
                    continue
                any_written = True
                msg = f"\t### amdsmi_get_cpu_df_pstate_range(cpu={i}) after write:"
                actual = None
                with self.common.expect_status(msg, [amdsmi.AmdSmiStatus.SUCCESS]):
                    actual = amdsmi.amdsmi_get_cpu_df_pstate_range(cpu)
                if actual is not None and actual != {
                    "min_pstate": min_pstate,
                    "max_pstate": max_pstate,
                }:
                    problems.append(
                        f"cpu={i}: df pstate range is {actual} after writing "
                        f"min_pstate={min_pstate}, max_pstate={max_pstate}"
                    )

        if problems:
            raise AssertionError("\n".join(problems))
        if not any_written:
            self.common.print("\tDF P-state range: no socket written: original state not readable")

    def test_get_cpu_df_pstate_range(self):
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

        # status_sweep() collects every expect_status failure in the test and
        # raises once at the end.
        values = []
        with self.common.status_sweep():
            # The null and None checks need no CPU socket: the native library rejects
            # a null handle (INVAL) and the Python wrapper rejects a non-handle type
            # before any native call, so both run on hosts with no CPU/HSMP driver.
            msg = "\t### amdsmi_get_cpu_df_pstate_range(cpu=null handle):"
            null_handle = amdsmi.amdsmi_wrapper.amdsmi_processor_handle()
            with self.common.expect_status(msg, null_check):
                amdsmi.amdsmi_get_cpu_df_pstate_range(null_handle)

            msg = "\t### amdsmi_get_cpu_df_pstate_range(cpu=None):"
            with self.common.expect_status(msg, raises=amdsmi.AmdSmiParameterException):
                amdsmi.amdsmi_get_cpu_df_pstate_range(None)

            self.common.expect_gpu_handles_rejected(
                "amdsmi_get_cpu_df_pstate_range", amdsmi.amdsmi_get_cpu_df_pstate_range
            )

            for i, cpu in enumerate(cpu_handles):
                msg = f"\t### amdsmi_get_cpu_df_pstate_range(cpu={i}):"
                val = None
                with self.common.expect_status(msg, accept):
                    val = amdsmi.amdsmi_get_cpu_df_pstate_range(cpu)
                if val is None:
                    continue  # not SUCCESS: the status is already printed
                self.common.print(f"\t    data: {val}")
                values.append((i, val))

        # A SUCCESS must also carry sane data; status alone would let
        # out-of-range P-states pass. Per ESMI (esmi_df_pstate_range_get/set), DF
        # P-states are in [0, 2] with P0 as the highest-performance state,
        # so the range is numerically inverted: max_pstate <= min_pstate
        # (e.g. a valid result is min_pstate=2, max_pstate=0).
        problems = []
        for i, val in values:
            if not 0 <= val["max_pstate"] <= val["min_pstate"] <= 2:
                problems.append(
                    f"cpu={i}: df P-states must satisfy 0 <= max_pstate <= min_pstate <= 2: {val}"
                )
        if problems:
            raise AssertionError("\n".join(problems))
        return
