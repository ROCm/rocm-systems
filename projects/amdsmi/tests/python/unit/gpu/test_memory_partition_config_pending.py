#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""amdsmi_interface.amdsmi_get_gpu_memory_partition_config()'s pending_mp_mode/pending_action
dict keys (hardware-free).

Every other test covering this feature stubs ``amdsmi_interface`` itself, bypassing the real
enum-to-string remapping in ``amdsmi_interface.py``. This drives the real function with only the
underlying C call stubbed, so a broken prefix strip or a wrong enum lookup would be caught here.
"""

import unittest
from unittest import mock

from common.common import amdsmi

wrapper = amdsmi.amdsmi_wrapper
interface = amdsmi.amdsmi_interface


def _memory_partition_config(pending_mp_mode: int, pending_action: int) -> dict:
    """Return the public dict for a library call reporting the given raw enum values."""
    handle = wrapper.amdsmi_processor_handle()

    def _stub(_handle, config):
        config.mp_mode = wrapper.AMDSMI_MEMORY_PARTITION_NPS1
        config.pending_mp_mode = pending_mp_mode
        config.pending_action = pending_action
        return wrapper.AMDSMI_STATUS_SUCCESS

    with mock.patch.object(wrapper, "amdsmi_get_gpu_memory_partition_config", _stub, create=True):
        return interface.amdsmi_get_gpu_memory_partition_config(handle)


class TestMemoryPartitionConfigPending(unittest.TestCase):
    def test_pending_mp_mode_reports_every_nps_value_by_name(self):
        # NPS4/NPS8 are the modes whose AMDSMI enum value differs from RSMI's (see
        # memory_partition_pending_config_test.cc) -- the prefix strip here is a second,
        # independent place the same wrong value could land unnoticed.
        modes = {
            # UNKNOWN is renamed to NONE for pending_mp_mode -- "nothing pending" should read
            # the same way pending_action's own NONE does, not reuse the generic UNKNOWN name.
            wrapper.AMDSMI_MEMORY_PARTITION_UNKNOWN: "NONE",
            wrapper.AMDSMI_MEMORY_PARTITION_NPS1: "NPS1",
            wrapper.AMDSMI_MEMORY_PARTITION_NPS2: "NPS2",
            wrapper.AMDSMI_MEMORY_PARTITION_NPS4: "NPS4",
            wrapper.AMDSMI_MEMORY_PARTITION_NPS8: "NPS8",
        }
        for value, name in modes.items():
            with self.subTest(pending_mp_mode=name):
                config = _memory_partition_config(
                    value, wrapper.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_NONE
                )
                self.assertEqual(config["pending_mp_mode"], name)

    def test_pending_action_reports_every_value_by_name(self):
        actions = {
            wrapper.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN: "UNKNOWN",
            wrapper.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_NONE: "NONE",
            wrapper.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD: "DRIVER_RELOAD",
            wrapper.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT: "SYSTEM_REBOOT",
        }
        for value, name in actions.items():
            with self.subTest(pending_action=name):
                config = _memory_partition_config(wrapper.AMDSMI_MEMORY_PARTITION_UNKNOWN, value)
                self.assertEqual(config["pending_action"], name)

    def test_unknown_pending_state_is_not_reported_as_none(self):
        # What an unreadable pending state yields: "nothing pending" must not be claimed for it.
        config = _memory_partition_config(
            wrapper.AMDSMI_MEMORY_PARTITION_UNKNOWN,
            wrapper.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN,
        )
        self.assertEqual(config["pending_mp_mode"], "UNKNOWN")
        self.assertEqual(config["pending_action"], "UNKNOWN")

    def test_driver_without_pending_state_reads_as_reload_of_an_unknown_mode(self):
        # `amd-smi set` tells this driver apart by the "UNKNOWN" mode.
        config = _memory_partition_config(
            wrapper.AMDSMI_MEMORY_PARTITION_UNKNOWN,
            wrapper.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD,
        )
        self.assertEqual(config["pending_mp_mode"], "UNKNOWN")
        self.assertEqual(config["pending_action"], "DRIVER_RELOAD")

    def test_unrecognized_raw_values_report_na_instead_of_raising(self):
        # A library newer than this Python build's wrapper could return a pending_mp_mode/
        # pending_action value with no entry in the enumvalues dict; CLI callers only catch
        # AmdSmiLibraryException, so a raw dict index here would surface as an unhandled
        # KeyError instead of a reportable N/A.
        config = _memory_partition_config(999, 999)
        self.assertEqual(config["pending_mp_mode"], "N/A")
        self.assertEqual(config["pending_action"], "N/A")
