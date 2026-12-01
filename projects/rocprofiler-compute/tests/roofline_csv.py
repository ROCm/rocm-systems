# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Benchmark CSV assertions shared by roofline tests."""

import csv
import math
from pathlib import Path

from utils.mi_gpu_spec import mi_gpu_specs

DEVICE_COLUMN = "device"
ROOFLINE_CSV_NAME = "roofline.csv"


def assert_roofline_csv_results(workload_dir, gpu_arch, device_id):
    """Validate a benchmark CSV for the given gfx ID and integer device ID."""
    roofline_csv = Path(workload_dir) / ROOFLINE_CSV_NAME
    assert roofline_csv.is_file(), f"Expected {roofline_csv} to be created"
    with roofline_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        benchmark_rows = list(reader)
        fieldnames = reader.fieldnames

    assert_roofline_rows(fieldnames, benchmark_rows, gpu_arch, device_id)


def assert_roofline_rows(fieldnames, benchmark_rows, gpu_arch, device_id):
    """Check CSV structure against the selected device's specification.

    These checks validate output consistency, not hardware peak accuracy.
    """
    assert fieldnames is not None, "Missing benchmark CSV header"
    assert len(fieldnames) == len(set(fieldnames)), "Duplicate benchmark columns"
    assert DEVICE_COLUMN in fieldnames, "Missing device column"
    assert len(benchmark_rows) == 1, (
        f"Expected one benchmark row for device {device_id}, got {len(benchmark_rows)}"
    )
    benchmark_row = benchmark_rows[0]
    assert None not in benchmark_row, "Benchmark row has more fields than its header"
    assert benchmark_row[DEVICE_COLUMN] == str(device_id), (
        f"Expected device {device_id}, got {benchmark_row[DEVICE_COLUMN]!r}"
    )
    measured_columns = mi_gpu_specs.get_roofline_columns(gpu_arch)
    assert measured_columns, f"No supported benchmark columns for {gpu_arch}"
    missing_columns = measured_columns - benchmark_row.keys()
    assert not missing_columns, (
        f"Missing measured benchmark columns: {sorted(missing_columns)}"
    )
    _assert_roofline_values(benchmark_row, measured_columns)


def _assert_roofline_values(benchmark_row, measured_columns):
    """Check that values are finite, positive if measured, or zero if unsupported."""
    known_columns = mi_gpu_specs.get_all_roofline_columns()
    for column, text in benchmark_row.items():
        if column == DEVICE_COLUMN:
            continue
        assert column in known_columns, f"Unknown benchmark column: {column}"
        assert text is not None, f"Missing benchmark value for {column}"
        try:
            value = float(text)
        except ValueError as error:
            raise AssertionError(
                f"Invalid benchmark value for {column}: {text!r}"
            ) from error
        assert math.isfinite(value), f"{column} must be finite, got {value}"
        if column in measured_columns:
            assert value > 0, f"{column} must be positive, got {value}"
        else:
            assert value == 0, f"Unsupported {column} must be zero, got {value}"
