#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLI leaf test: node command."""

import csv
import io

from cli.base import TestCliBase


class TestNode(TestCliBase):
    def test_power_management_short_option(self) -> None:
        cmd = "amd-smi node -p"
        entries = self.run_json(f"{cmd} --json")
        self.assertTrue(entries, cmd)
        rows = list(csv.DictReader(io.StringIO(self.run_ok(f"{cmd} --csv"))))
        self.assertEqual(len(rows), len(entries), cmd)
        for index, (entry, row) in enumerate(zip(entries, rows)):
            self.assertIn("power_management", entry["node"], cmd)
            self.assertEqual(row["node"], str(index), cmd)
            self.assertNotIn(None, row)
            self.assertNotIn(None, row.values())
            power = entry["node"]["power_management"]
            for key, value in power.items():
                self.assertIn(key, row, cmd)
                if key == "current_node_power":
                    continue
                if isinstance(value, dict):
                    value = value["value"]
                if isinstance(value, list):
                    value = ";".join(map(str, value))
                self.assertEqual(row[key], str(value), f"{cmd}: {key}")

    def test_command(self):
        self.common.print_func_name("")
        msg = f"{self.tab}### amd-smi node"
        self.common.print(msg)

        cmds = self.CreateCmds(
            "node", "Node arguments:", "Device Arguments:", "Command Modifiers:", ""
        )
        self.RunCmds(cmds)
        return
