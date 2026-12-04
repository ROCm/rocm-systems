#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLI leaf test: xgmi command."""

import csv
import io

from cli.base import TestCliBase


class TestXgmi(TestCliBase):
    def test_multiple_gpus_csv(self) -> None:
        if len(self.list_data) < 2:
            self.skipTest("requires at least two GPUs")
        selected = [entry["gpu"] for entry in self.list_data[:2]]
        cmd = f"amd-smi xgmi -g {' '.join(map(str, selected))}"
        data = self.run_json(f"{cmd} --json")
        sections = (data["xgmi_metric"][0], data["link_port_status"], data["link_status"])
        output = self.run_ok(f"{cmd} --csv")
        tables = output.strip().split("\n\n")
        self.assertTrue(output.strip(), cmd)
        self.assertEqual(len(tables), len(sections), cmd)
        for table, entries in zip(tables, sections):
            with self.subTest(header=table.splitlines()[0]):
                reader = csv.DictReader(io.StringIO(table))
                self.assertIn("gpu", reader.fieldnames)
                rows = list(reader)
                self.assertTrue(rows, cmd)
                self.assertTrue(all(None not in row and None not in row.values() for row in rows))
                json_bdfs = {int(entry["gpu"]): entry["bdf"] for entry in entries}
                csv_bdfs = {
                    int(row["gpu"][3:] if row["gpu"].startswith("GPU") else row["gpu"]): row["bdf"]
                    for row in rows
                }
                self.assertEqual(set(json_bdfs), set(selected), cmd)
                self.assertEqual(len(entries), len(selected), cmd)
                self.assertEqual(len(rows), len(selected), cmd)
                self.assertEqual(csv_bdfs, json_bdfs, cmd)

    def test_command(self):
        self.common.print_func_name("")
        msg = f"{self.tab}### amd-smi xgmi"
        self.common.print(msg)

        cmds = self.CreateCmds(
            "xgmi", "XGMI arguments:", "Device Arguments:", "Command Modifiers:", ""
        )
        self.RunCmds(cmds)
        return
