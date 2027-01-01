#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLI leaf test: firmware (and ucode) command."""

import json
from collections import Counter

from common.common import amdsmi

from cli.base import TestCliBase


class TestFirmware(TestCliBase):
    def test_csv_firmware_versions(self) -> None:
        for command in ("firmware", "ucode"):
            with self.subTest(command=command):
                base_cmd = f"amd-smi {command} --gpu all"
                entries = self.run_json(f"{base_cmd} --json")
                self.assert_gpu_ids([entry["gpu"] for entry in entries], f"{command} JSON")
                self.assertEqual(len(entries), len(self.list_data))
                supported = [
                    entry for entry in entries if entry["fw_list"] != "N/A" and entry["fw_list"]
                ]
                if not supported:
                    self.skipTest("No GPU firmware entries available")
                expected = Counter(
                    (int(entry["gpu"]), str(firmware["fw_id"]), str(firmware["fw_version"]))
                    for entry in supported
                    for firmware in entry["fw_list"]
                )
                if len(supported) != len(entries):
                    gpu_ids = " ".join(str(entry["gpu"]) for entry in supported)
                    base_cmd = f"amd-smi {command} --gpu {gpu_ids}"
                rows = self.run_csv(f"{base_cmd} --csv")
                actual = Counter((int(row["gpu"]), row["fw_id"], row["fw_version"]) for row in rows)
                self.assertEqual(actual, expected, f"{command}: CSV firmware differs from JSON")

    def test_pldm_bundle(self) -> None:
        cmd = "amd-smi firmware --json"
        rc, output, stderr = self.util.RunCmdSync(cmd)
        self.assertEqual(rc, self.PASS, f"{cmd}: {stderr}")
        entries = {entry["gpu"]: entry for entry in json.loads(output)}
        supported = 0
        self.common.amdsmi_smart_init()
        try:
            for gpu, processor in enumerate(amdsmi.amdsmi_get_processor_handles()):
                try:
                    firmware = amdsmi.amdsmi_get_fw_info(processor)["fw_list"]
                except amdsmi.AmdSmiLibraryException as exc:
                    if exc.err_code == amdsmi.AmdSmiStatus.NOT_SUPPORTED:
                        continue
                    raise
                for entry in firmware:
                    if entry["fw_name"].name == "AMDSMI_FW_ID_PLDM_BUNDLE":
                        supported += 1
                        reported = {
                            item["fw_id"]: item["fw_version"] for item in entries[gpu]["fw_list"]
                        }
                        self.assertIn("PLDM_BUNDLE", reported)
                        self.assertEqual(reported["PLDM_BUNDLE"], entry["fw_version"])
        finally:
            amdsmi.amdsmi_shut_down()
        if not supported:
            self.skipTest("no GPU reports PLDM_BUNDLE firmware")

    def test_command(self):
        self.common.print_func_name("")
        msg = f"{self.tab}### amd-smi firmware"
        self.common.print(msg)

        cmds = self.CreateCmds(
            "firmware", "Firmware Arguments:", "Device Arguments:", "Command Modifiers:", ""
        )
        self.RunCmds(cmds)
        cmds = self.CreateCmds(
            "ucode", "Firmware Arguments:", "Device Arguments:", "Command Modifiers:", ""
        )
        self.RunCmds(cmds)
        return
