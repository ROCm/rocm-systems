#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Driver-free unit tests for the CLI tests' one-document check.

A multi-GPU ``set`` or ``reset`` with ``--json`` or ``--csv`` has to print one
document for all GPUs, not one per GPU. The fixtures are built the way the CLI
logger builds its output: ``json.dumps(..., indent=4)`` per document and a
``csv.DictWriter`` header and rows.
"""

import csv
import io
import json
import sys
import unittest

# cli.base appends the installed CLI dir to sys.path and imports amdsmi_cli_exceptions
# from it to load its exit codes. Restore both sys.path and the sys.modules entry for
# amdsmi_cli_exceptions once it has, so later test modules import CLI modules the same
# way they would without this module in the run. cli.base keeps its own reference.
_sys_path = list(sys.path)
_CLI_EXCEPTIONS = "amdsmi_cli_exceptions"
_had_cli_exceptions = _CLI_EXCEPTIONS in sys.modules
_cli_exceptions = sys.modules.get(_CLI_EXCEPTIONS)
try:
    # Import modules, not classes: a TestCase class in this module's namespace
    # would be collected by discovery and run against the real CLI.
    from cli import base as cli_base
finally:
    sys.path[:] = _sys_path
    if _had_cli_exceptions:
        sys.modules[_CLI_EXCEPTIONS] = _cli_exceptions
    else:
        sys.modules.pop(_CLI_EXCEPTIONS, None)

GPU_IDS = [0, 1, 2]
BANNER = "******WARNING******\nOut of spec\nDo you accept these terms? [y/n] "


def _entries(gpu_ids):
    return [{"gpu": gpu, "soc_pstate": "Invalid policy"} for gpu in gpu_ids]


def _json(gpu_ids):
    return json.dumps(_entries(gpu_ids), indent=4) + "\n"


def _csv(gpu_ids, rows=None):
    out = io.StringIO()
    writer = csv.DictWriter(out, ["gpu", "soc_pstate"])
    writer.writeheader()
    writer.writerows(rows if rows is not None else _entries(gpu_ids))
    return out.getvalue() + "\n"


def _check(text, output_format, gpu_ids=GPU_IDS):
    return cli_base._one_document_error(text, output_format, gpu_ids)


class TestOneDocumentErrorJson(unittest.TestCase):
    def test_one_array_with_every_gpu_passes(self):
        self.assertIsNone(_check(_json(GPU_IDS), "json"))

    def test_one_array_per_gpu_fails(self):
        text = "".join(_json([gpu]) for gpu in GPU_IDS)
        error = _check(text, "json")
        self.assertIn("not one JSON document", error)
        self.assertIn("Extra data", error)

    def test_banner_before_the_array_fails(self):
        self.assertIn("not one JSON document", _check(BANNER + _json(GPU_IDS), "json"))

    def test_missing_gpu_fails_and_names_the_ids(self):
        error = _check(_json([0, 1]), "json")
        self.assertIn("gpu ids [0, 1] in output, expected [0, 1, 2]", error)

    def test_gpus_out_of_order_fail(self):
        self.assertIn("gpu ids [0, 2, 1]", _check(_json([0, 2, 1]), "json"))

    def test_error_object_fails(self):
        text = json.dumps({"error": "AMDSMI_STATUS_INVAL"}, indent=4)
        self.assertIn("not a JSON list", _check(text, "json"))

    def test_entry_without_gpu_fails(self):
        text = json.dumps([{"gpu": 0}, {"gpu": 1}, {"soc_pstate": "x"}], indent=4)
        self.assertIn("gpu ids [0, 1, None]", _check(text, "json"))

    def test_failure_shows_the_start_of_the_output(self):
        text = "".join(_json([gpu]) for gpu in GPU_IDS)
        self.assertIn(repr(text[:300]), _check(text, "json"))


class TestOneDocumentErrorCsv(unittest.TestCase):
    def test_one_header_and_a_row_per_gpu_passes(self):
        self.assertIsNone(_check(_csv(GPU_IDS), "csv"))

    def test_one_table_per_gpu_fails(self):
        text = "".join(_csv([gpu]) for gpu in GPU_IDS)
        self.assertIn("3 CSV header rows, expected 1", _check(text, "csv"))

    def test_missing_row_fails(self):
        self.assertIn("2 CSV rows, expected 3", _check(_csv([0, 1]), "csv"))

    def test_wrong_gpu_column_fails(self):
        self.assertIn("gpu ids ['0', '1', '1'] in output", _check(_csv([0, 1, 1]), "csv"))

    def test_table_without_gpu_column_fails(self):
        text = "soc_pstate\nx\ny\nz\n"
        self.assertIn("no gpu column", _check(text, "csv"))

    def test_quoted_comma_and_newline_pass(self):
        rows = [{"gpu": 0, "soc_pstate": "a, b"}, {"gpu": 1, "soc_pstate": "line\nbreak"}]
        rows.append({"gpu": 2, "soc_pstate": 'say "hi"'})
        self.assertIsNone(_check(_csv(GPU_IDS, rows), "csv"))


class TestOneDocumentErrorEmpty(unittest.TestCase):
    def test_empty_output_fails(self):
        for output_format in ("json", "csv"):
            for text in ("", "\n  \n", None):
                with self.subTest(output_format=output_format, text=text):
                    self.assertEqual(_check(text, output_format), "no output")
