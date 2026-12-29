#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pending memory partition fields of amdsmi_get_gpu_memory_partition_config() (hardware-free)."""

import unittest
from unittest import mock

from common.common import amdsmi

_WRAPPER = amdsmi.amdsmi_wrapper


def _config_with(*, mp_mode: int, pending_mp_mode: int, pending_action: int) -> dict:
    """Return the public dict for a library that fills the struct with these values."""
    handle = _WRAPPER.amdsmi_processor_handle()

    def _stub(
        _handle: _WRAPPER.amdsmi_processor_handle, config: _WRAPPER.amdsmi_memory_partition_config_t
    ) -> int:
        config.partition_caps.nps_flags.nps1_cap = 1
        config.partition_caps.nps_flags.nps2_cap = 1
        config.mp_mode = mp_mode
        config.pending_mp_mode = pending_mp_mode
        config.pending_action = pending_action
        return 0

    with mock.patch.object(_WRAPPER, "amdsmi_get_gpu_memory_partition_config", _stub):
        return amdsmi.amdsmi_interface.amdsmi_get_gpu_memory_partition_config(handle)


class TestMemoryPartitionConfigPending(unittest.TestCase):
    def _pending(self, pending_mp_mode: int, pending_action: int) -> tuple:
        config = _config_with(
            mp_mode=_WRAPPER.AMDSMI_MEMORY_PARTITION_NPS1,
            pending_mp_mode=pending_mp_mode,
            pending_action=pending_action,
        )
        return config["pending_mp_mode"], config["pending_action"]

    def test_pending_change_reports_its_mode_and_action(self) -> None:
        self.assertEqual(
            _config_with(
                mp_mode=_WRAPPER.AMDSMI_MEMORY_PARTITION_NPS1,
                pending_mp_mode=_WRAPPER.AMDSMI_MEMORY_PARTITION_NPS2,
                pending_action=_WRAPPER.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_DRIVER_RELOAD,
            ),
            {
                "partition_caps": ["NPS1", "NPS2"],
                "mp_mode": "NPS1",
                "num_numa_ranges": "N/A",
                "numa_range": "N/A",
                "pending_mp_mode": "NPS2",
                "pending_action": "DRIVER_RELOAD",
            },
        )

    def test_values_the_wrapper_cannot_name_read_unknown(self) -> None:
        # A newer library may report a mode or an action this wrapper predates.
        self.assertEqual(self._pending(3, 99), ("UNKNOWN", "UNKNOWN"))

    def test_active_mode_the_wrapper_cannot_name_reads_not_available(self) -> None:
        config = _config_with(
            mp_mode=3,
            pending_mp_mode=_WRAPPER.AMDSMI_MEMORY_PARTITION_NPS2,
            pending_action=_WRAPPER.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT,
        )

        self.assertEqual(
            (config["mp_mode"], config["pending_mp_mode"], config["pending_action"]),
            ("N/A", "NPS2", "SYSTEM_REBOOT"),
        )

    def test_each_value_is_named_on_its_own(self) -> None:
        unknown_mode = _WRAPPER.AMDSMI_MEMORY_PARTITION_UNKNOWN
        unknown_action = _WRAPPER.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_UNKNOWN
        nps2 = _WRAPPER.AMDSMI_MEMORY_PARTITION_NPS2
        reboot = _WRAPPER.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_SYSTEM_REBOOT
        none = _WRAPPER.AMDSMI_MEMORY_PARTITION_PENDING_ACTION_NONE
        for reported, expected in (
            ((unknown_mode, unknown_action), ("UNKNOWN", "UNKNOWN")),
            ((nps2, unknown_action), ("NPS2", "UNKNOWN")),
            ((unknown_mode, reboot), ("UNKNOWN", "SYSTEM_REBOOT")),
            ((unknown_mode, none), ("UNKNOWN", "NONE")),
            # A number the wrapper cannot name must not take the other value with it.
            ((3, reboot), ("UNKNOWN", "SYSTEM_REBOOT")),
            ((nps2, 99), ("NPS2", "UNKNOWN")),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(self._pending(*reported), expected)
