#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLI leaf test: reset command."""

from cli.base import TestCliBase


class TestReset(TestCliBase):
    def test_command(self):
        self.common.print_func_name("")
        msg = f"{self.tab}### amd-smi reset"
        self.common.print(msg)

        cmds = self.CreateCmds(
            "reset", "Reset Arguments:", "Device Arguments:", "Command Modifiers:", ""
        )
        self.RunCmds(cmds)
        return

    def test_one_document(self):
        """reset on every GPU prints one JSON or CSV document."""
        self.common.print_func_name("")
        self.common.print(f"{self.tab}### amd-smi reset (one document)")
        self._check_one_document("reset --fans")
