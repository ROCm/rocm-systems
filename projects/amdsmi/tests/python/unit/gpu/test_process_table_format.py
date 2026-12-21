#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the ``amd-smi`` default-output process-table formatting.

Loads the installed ``amdsmi_logger`` with its only non-stdlib dependency
(``amdsmi_helpers``) stubbed, so the column-alignment logic is exercised
without GPU hardware or the compiled ``amdsmi`` package. Pins the fix that
aligned the ``CU %``/``SDMA`` columns and dropped the redundant ``%`` suffix.
"""

import io
import os
import types
import unittest
from contextlib import redirect_stdout

from common.common import amdsmi_path, cli_search_order, find_cli_dir, load_cli_module, stub_modules

# Locate the CLI dir; cli_search_order() decides whether the install or this
# checkout wins. None -> setUpClass skips.
_CLI_DIR = find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
LOGGER_PATH = os.path.join(_CLI_DIR, "amdsmi_logger.py") if _CLI_DIR else None

# Fixed inner width of the default-output box (between the two '|' borders).
_BOX_INNER_WIDTH = 78


def _fake_helpers():
    """Build a stub ``amdsmi_helpers`` so ``amdsmi_logger`` imports cleanly."""
    module = types.ModuleType("amdsmi_helpers")
    module.AMDSMIHelpers = type("AMDSMIHelpers", (), {})
    return module


def _load_logger_module():
    return load_cli_module("amdsmi_logger_under_test", LOGGER_PATH)


def _process(name="python3", cu=None, sdma="0", gpu="0", pid="12345"):
    """Build a minimal process dict matching the default-output payload."""
    if cu is None:
        cu_occupancy = {"total_num_cu": "N/A", "current_cu": "N/A"}
    else:
        cu_occupancy = {"total_num_cu": 100, "current_cu": cu}
    return {
        "gpu": gpu,
        "pid": pid,
        "name": name,
        "gtt": "0",
        "vram": "0",
        "mem_usage": "0",
        "cu_occupancy": cu_occupancy,
        "sdma_usage": sdma,
    }


class TestProcessTableFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not LOGGER_PATH or not os.path.isfile(LOGGER_PATH):
            raise unittest.SkipTest(
                f"amd-smi CLI amdsmi_logger.py not found (looked in {_CLI_DIR or amdsmi_path})"
            )
        stub_modules(cls, {"amdsmi_helpers": _fake_helpers()})
        cls.logger = _load_logger_module()

    def _assert_boxed(self, line):
        self.assertTrue(line.startswith("|") and line.endswith("|"), line)
        self.assertEqual(len(line), _BOX_INNER_WIDTH + 2, f"line width {len(line)}: {line!r}")

    def test_header_fits_box(self):
        self._assert_boxed(self.logger.AMDSMILogger.PROCESS_TABLE_HEADER)

    def test_row_fits_box(self):
        row = self.logger.AMDSMILogger._format_process_row(_process())
        self._assert_boxed(row)

    def test_na_row_fits_box(self):
        row = self.logger.AMDSMILogger._format_process_row(_process(name="N/A"))
        self._assert_boxed(row)

    def test_cu_value_has_no_percent_suffix(self):
        # 12.5% must render as "12.5", not "12.5 %" (which overflowed the column).
        row = self.logger.AMDSMILogger._format_process_row(_process(cu=12.5))
        self.assertIn("12.5", row)
        self.assertNotIn("%", row)
        self._assert_boxed(row)

    def test_sdma_and_cu_columns_align_with_header(self):
        # Header labels must sit over the value fields. Locate the value column
        # spans from the format widths and confirm the header keyword sits there.
        header = self.logger.AMDSMILogger.PROCESS_TABLE_HEADER
        # Sentinels chosen to not collide with the fixed pid ("40002") elsewhere.
        row = self.logger.AMDSMILogger._format_process_row(
            _process(cu=99.9, sdma="765", pid="40002")
        )
        # CU value 99.9 and SDMA value 765 must both be present and sit at or
        # right of their respective header labels (right-justified in-column).
        self.assertIn("99.9", row)
        self.assertIn("765", row)
        self.assertLessEqual(header.index("CU %"), row.index("99.9"))
        self.assertLessEqual(header.index("SDMA"), row.index("765"))
        self._assert_boxed(row)

    def _default_output(self, processes, process_list_errors):
        """The lines that the default view prints."""
        payload = {
            "version_info": {
                "amd-smi": "1.0.0",
                "amdgpu version": "N/A",
                "kernel version": "6.8.0",
                "fw pldm version": "N/A",
                "vbios version": "N/A",
                "rocm version": (True, "10.3.0"),
            },
            "gpu_info_list": [],
            "processes": processes,
        }
        logger = self.logger.AMDSMILogger(helpers=types.SimpleNamespace(os_info=lambda: "Linux"))
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            logger.print_default_output(payload, process_list_errors)
        return stdout.getvalue().splitlines()

    def _process_rows(self, processes, process_list_errors):
        """The rows of the process table that the default view prints."""
        lines = self._default_output(processes, process_list_errors)
        header = lines.index(self.logger.AMDSMILogger.PROCESS_TABLE_HEADER)
        end = next(i for i in range(header + 2, len(lines)) if lines[i].startswith("+"))
        return lines[header + 2 : end]

    def test_failed_process_list_row_fits_box_after_the_processes(self):
        message = "[AMDSMI_STATUS_DIRECTORY_NOT_FOUND] Unable to get the process list"
        rows = self._process_rows([_process()], [(1, message)])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1], "|  " + f"GPU 1: {message}".ljust(76) + "|")
        for row in rows:
            self._assert_boxed(row)

    def test_failed_process_list_row_is_clipped_to_the_box(self):
        rows = self._process_rows([], [(12, "x" * 200)])
        self.assertEqual(rows, ["|  " + ("GPU 12: " + "x" * 200)[:76] + "|"])
        self._assert_boxed(rows[0])

    def test_failed_process_list_row_keeps_the_elevated_permission_note(self):
        message = "[AMDSMI_STATUS_RETRY] Unable to get the process list"
        lines = self._default_output([_process(name="N/A")], [(1, message)])
        self.assertIn("|  " + f"GPU 1: {message}".ljust(76) + "|", lines)
        self.assertEqual(lines[-1], "Process Name may require elevated permissions.")
