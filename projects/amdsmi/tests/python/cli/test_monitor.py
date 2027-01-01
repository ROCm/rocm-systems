#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLI leaf test: monitor command."""

import csv
import io
from collections import Counter

from cli.base import TestCliBase


class TestMonitor(TestCliBase):
    def test_monitor_json_csv(self) -> None:
        for arguments in ("", "-p -t -u -m -q"):
            with self.subTest(arguments=arguments):
                cmd = f"amd-smi monitor {arguments} --gpu all"
                entries = self.run_json(f"{cmd} --json")
                output = self.run_ok(f"{cmd} --csv")
                self.assertTrue(entries, cmd)
                self.assertTrue(output.strip(), cmd)
                tables = []
                for block in output.strip().split("\n\n"):
                    reader = csv.DictReader(io.StringIO(block))
                    rows = list(reader)
                    self.assertTrue(rows, cmd)
                    self.assertTrue(
                        all(None not in row and None not in row.values() for row in rows)
                    )
                    tables.append(rows)
                rows = tables[0]
                self.assert_gpu_ids([entry["gpu"] for entry in entries], f"{cmd} JSON")
                self.assert_gpu_ids([row["gpu"] for row in rows], f"{cmd} CSV")
                json_ids = Counter((str(entry["gpu"]), str(entry["xcp"])) for entry in entries)
                csv_ids = Counter((row["gpu"], row["xcp"]) for row in rows)
                self.assertEqual(csv_ids, json_ids, cmd)
                json_by_id = {(str(entry["gpu"]), str(entry["xcp"])): entry for entry in entries}
                for row in rows:
                    entry = json_by_id[(row["gpu"], row["xcp"])]
                    self.assertEqual(set(row), set(entry) - {"process_list"}, cmd)
                if arguments:
                    self.assertTrue(all("process_list" in entry for entry in entries), cmd)
                    self.assertEqual(len(tables), 2, cmd)
                    self.assert_gpu_ids([row["gpu"] for row in tables[1]], f"{cmd} process CSV")

    def test_requested_monitor_arguments(self) -> None:
        for arguments in ("", "-p -t -u -m -q -w 1 -i 2"):
            with self.subTest(arguments=arguments):
                cmd = f"amd-smi monitor {arguments}".strip()
                rc, output, stderr = self.util.RunCmdSync(cmd, time_out=30)
                self.assertEqual(rc, self.PASS, f"{cmd}: {stderr}")
                self.assertTrue(output.strip(), cmd)

    def test_command(self):
        self.common.print_func_name("")
        msg = f"{self.tab}### amd-smi monitor"
        self.common.print(msg)

        cmds = self.CreateCmds(
            "monitor",
            "Monitor Arguments:",
            "Device Arguments:",
            "Command Modifiers:",
            "Watch Arguments:",
        )
        self.RunCmds(cmds)
        return
