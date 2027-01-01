#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CSV column order when devices report different columns.

A column that only some rows have is added to the other rows as ``N/A``. The
added columns must keep the order they first appear in, so the header is the
same from run to run, for example on a host with two GPU models.
"""

import contextlib
import csv
import io
import os
import pathlib
import tempfile
import unittest

from common.common import cli_search_order, fake_module, find_cli_dir, load_cli_module, stub_modules

_CLI_DIR = find_cli_dir(*cli_search_order(os.path.dirname(os.path.abspath(__file__))))
LOGGER_PATH = os.path.join(_CLI_DIR, "amdsmi_logger.py") if _CLI_DIR else None

# Enough columns that set order cannot match by chance.
_ADDED = (
    ["df_current_level"]
    + [f"df_level_{level}" for level in range(8)]
    + ["dcef_current_level", "dcef_level_0", "dcef_level_1"]
)


def _added_values():
    return {name: str(index) for index, name in enumerate(_ADDED)}


def _device_rows():
    """Two devices; only the second one has the ``_ADDED`` columns."""
    first = {"gpu": 0, "sys_level_0": "500 MHz", "df": "N/A"}
    second = {"gpu": 1, "sys_level_0": "500 MHz"}
    second.update(_added_values())
    return [first, second]


def _tables(text):
    """The CSV tables in *text*, each as a list of rows; tables are separated by blank lines."""
    blocks = [block for block in text.replace("\r\n", "\n").split("\n\n") if block.strip()]
    return [list(csv.reader(io.StringIO(block.strip()))) for block in blocks]


class TestCliCsvColumnOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stub_modules(cls, {"amdsmi_helpers": fake_module("amdsmi_helpers", AMDSMIHelpers=object)})
        cls.logger_module = load_cli_module("logger_for_csv_column_order", LOGGER_PATH)

    def _logger(self, destination="stdout"):
        return self.logger_module.AMDSMILogger(
            format="csv", destination=destination, helpers=object()
        )

    def _assert_device_table(self, table):
        header, first, second = table
        self.assertEqual(header, ["gpu", "sys_level_0", "df"] + _ADDED)
        self.assertEqual(first, ["0", "500 MHz", "N/A"] + ["N/A"] * len(_ADDED))
        self.assertEqual(second, ["1", "500 MHz", "N/A"] + list(_added_values().values()))

    def test_added_columns_keep_their_order_on_stdout(self):
        logger = self._logger()
        logger.multiple_device_output = _device_rows()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            logger.print_output(multiple_device_enabled=True)
        (table,) = _tables(stdout.getvalue())
        self._assert_device_table(table)

    def test_added_columns_keep_their_order_in_a_watch_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "watch.csv"
            logger = self._logger(destination=path)
            logger.watch_output = _device_rows()
            logger.print_output(watching_output=True)
            (table,) = _tables(path.read_text(encoding="utf-8"))
        self._assert_device_table(table)

    def test_added_columns_keep_their_order_in_both_dual_tables(self):
        first = {"gpu": 0, "process_list": [{"process_info": {"name": "a"}}]}
        second = {"gpu": 1, "process_list": [{"process_info": dict(name="b", **_added_values())}]}
        second.update(_added_values())
        logger = self._logger()
        logger.multiple_device_output = [first, second]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            logger.print_output(multiple_device_enabled=True, dual_csv_output=True)
        primary, secondary = _tables(stdout.getvalue())
        self.assertEqual(primary[0], ["gpu"] + _ADDED)
        self.assertEqual(primary[1], ["0"] + ["N/A"] * len(_ADDED))
        self.assertEqual(secondary[0], ["gpu", "name"] + _ADDED)
        self.assertEqual(secondary[1], ["0", "a"] + ["N/A"] * len(_ADDED))
        self.assertEqual(secondary[2], ["1", "b"] + list(_added_values().values()))
