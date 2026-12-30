#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU identity: family, model, handles, SMU firmware version, threads per core."""

import unittest

import common.common as common
from common.common import amdsmi


class TestCpuProcessorInfo(unittest.TestCase):
    def test_get_processor_info(self) -> None:
        try:
            amdsmi.amdsmi_init(amdsmi.AmdSmiInitFlags.INIT_AMD_CPUS)
            self.addCleanup(amdsmi.amdsmi_shut_down)
            sockets = amdsmi.amdsmi_get_cpu_handles()["processor_handles"]
            cores = amdsmi.amdsmi_get_cpucore_handles()
        except amdsmi.AmdSmiLibraryException as error:
            if error.get_error_code() in (
                amdsmi.AmdSmiStatus.NOT_SUPPORTED,
                amdsmi.AmdSmiStatus.DRIVER_NOT_LOADED,
            ):
                self.skipTest(str(error))
            raise

        if not sockets:
            self.skipTest("No E-SMI CPU sockets available")
        cores_per_socket, remainder = divmod(len(cores), len(sockets))
        self.assertGreater(cores_per_socket, 0)
        self.assertEqual(remainder, 0)
        for index, socket in enumerate(sockets):
            with self.subTest(socket=index):
                self.assertEqual(amdsmi.amdsmi_get_processor_info(socket), str(index))
        for index, core in enumerate(cores):
            socket_index, core_index = divmod(index, cores_per_socket)
            with self.subTest(socket=socket_index, core=core_index):
                self.assertEqual(amdsmi.amdsmi_get_processor_info(core), str(core_index))

        with self.assertRaises(amdsmi.AmdSmiParameterException):
            amdsmi.amdsmi_get_processor_info(None)


class TestCpuIdentity(unittest.TestCase):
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
        self.common.processors = amdsmi.amdsmi_get_processor_handles()

    def tearDown(self):
        amdsmi.amdsmi_shut_down()

    def test_first_online_core_on_cpu_socket(self):
        self.common.print_func_name("")

        if self.common.TODO_SKIP_FAIL:
            msg = "\tSkipping test_first_online_core_on_cpu_socket as it fails (IO Error)."
            self.common.print(msg)
            self.skipTest(msg)

        self.common.Test_API_Per_GPU(
            amdsmi_first_online_core_on_cpu_socket=amdsmi.amdsmi_first_online_core_on_cpu_socket
        )
        return

    def test_get_cpu_family(self):
        self.common.print_func_name("")

        if self.common.TODO_SKIP_FAIL:
            msg = "\tSkipping test_get_cpu_family as it fails (IO Error)."
            self.common.print(msg)
            self.skipTest(msg)

        self.common.Test_API(amdsmi_get_cpu_family=amdsmi.amdsmi_get_cpu_family)
        return

    def test_get_cpu_handles(self):
        self.common.print_func_name("")
        self.common.Test_API(amdsmi_get_cpu_handles=amdsmi.amdsmi_get_cpu_handles)
        return

    def test_get_cpu_model(self):
        self.common.print_func_name("")

        if self.common.TODO_SKIP_FAIL:
            msg = "\tSkipping test_get_cpu_model as it fails (IO Error)."
            self.common.print(msg)
            self.skipTest(msg)

        self.common.Test_API(amdsmi_get_cpu_model=amdsmi.amdsmi_get_cpu_model)
        return

    def test_get_cpu_smu_fw_version(self):
        self.common.print_func_name("")
        self.common.Test_API_Per_GPU(
            amdsmi_get_cpu_smu_fw_version=amdsmi.amdsmi_get_cpu_smu_fw_version
        )
        return

    def test_get_threads_per_core(self):
        self.common.print_func_name("")

        if self.common.TODO_SKIP_FAIL:
            msg = "\tSkipping test_get_threads_per_core as it fails (IO Error)."
            self.common.print(msg)
            self.skipTest(msg)

        self.common.Test_API(amdsmi_get_threads_per_core=amdsmi.amdsmi_get_threads_per_core)
        return
