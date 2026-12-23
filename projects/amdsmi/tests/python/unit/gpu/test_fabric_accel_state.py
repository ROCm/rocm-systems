#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fabric accelerator state names reported by amdsmi_get_gpu_fabric_info() (hardware-free)."""

import unittest
from unittest import mock

from common.common import amdsmi

wrapper = amdsmi.amdsmi_wrapper
interface = amdsmi.amdsmi_interface


def _accel_state_name(state: int) -> str:
    """Return the public accel_state for a stub library that reports ``state``."""
    handle = wrapper.amdsmi_processor_handle()

    def _stub(_handle, info_ptr):
        info_ptr._obj.fabric_info.v1.accel_state = state
        return wrapper.AMDSMI_STATUS_SUCCESS

    with mock.patch.object(wrapper, "amdsmi_get_gpu_fabric_info", _stub, create=True):
        return interface.amdsmi_get_gpu_fabric_info(handle)["accel_state"]


class TestFabricAccelStateName(unittest.TestCase):
    def test_states_are_reported_by_name(self):
        names = {
            # PPOD_CONFIGURED keeps the name it was released with.
            1: "CONFIGURED",
            6: "VPOD_CONFIGURED",
            # A state from a newer library must not be mistaken for a known one.
            99: "UNKNOWN",
        }
        for state, name in names.items():
            with self.subTest(state=state):
                self.assertEqual(_accel_state_name(state), name)
