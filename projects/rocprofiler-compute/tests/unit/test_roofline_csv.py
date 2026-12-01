# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for benchmark CSV validation without GPU access."""

import csv
import re

import pytest

from tests.roofline_csv import (
    ROOFLINE_CSV_NAME,
    assert_roofline_csv_results,
    assert_roofline_rows,
)
from utils.mi_gpu_spec import mi_gpu_specs

SAMPLE_GPU_ARCH = "gfx1201"
MEASURED_VALUE = "2.5"
UNSUPPORTED_VALUE = "0.0"
MEASURED_COLUMN = min(mi_gpu_specs.get_roofline_columns(SAMPLE_GPU_ARCH))
UNSUPPORTED_COLUMN = min(
    mi_gpu_specs.get_all_roofline_columns()
    - mi_gpu_specs.get_roofline_columns(SAMPLE_GPU_ARCH)
)


@pytest.fixture
def benchmark_row():
    return build_benchmark_row(SAMPLE_GPU_ARCH, 0)


def build_benchmark_row(gpu_arch, device_id):
    measured_columns = mi_gpu_specs.get_roofline_columns(gpu_arch)
    return {
        "device": str(device_id),
        **{
            column: MEASURED_VALUE if column in measured_columns else UNSUPPORTED_VALUE
            for column in sorted(mi_gpu_specs.get_all_roofline_columns())
        },
    }


def write_benchmark_csv(csv_path, fieldnames, rows):
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("gpu_arch", mi_gpu_specs.get_roofline_archs())
def test_benchmark_results_accept_supported_architecture(gpu_arch):
    benchmark_row = build_benchmark_row(gpu_arch, 3)
    assert_roofline_rows(list(benchmark_row), [benchmark_row], gpu_arch, 3)


def test_benchmark_csv_accepts_valid_output(tmp_path, benchmark_row):
    write_benchmark_csv(
        tmp_path / ROOFLINE_CSV_NAME, list(benchmark_row), [benchmark_row]
    )
    assert_roofline_csv_results(tmp_path, SAMPLE_GPU_ARCH, 0)


def test_benchmark_csv_rejects_missing_file(tmp_path):
    with pytest.raises(AssertionError, match="Expected .*roofline.csv to be created"):
        assert_roofline_csv_results(tmp_path, SAMPLE_GPU_ARCH, 0)


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        pytest.param("", "Missing benchmark CSV header", id="empty-file"),
        pytest.param("device\n", "Expected one benchmark row", id="no-rows"),
        pytest.param(
            "device,device\n0,0\n", "Duplicate benchmark columns", id="duplicate"
        ),
        pytest.param("value\n1\n", "Missing device column", id="no-device"),
        pytest.param("device\n1\n", "Expected device 0", id="wrong-device"),
        pytest.param("device\n0\n", "Missing measured benchmark columns", id="missing"),
        pytest.param("device\n0\n0\n", "Expected one benchmark row", id="two-rows"),
    ],
)
def test_benchmark_csv_rejects_invalid_structure(tmp_path, csv_text, message):
    (tmp_path / ROOFLINE_CSV_NAME).write_text(csv_text, encoding="utf-8")
    with pytest.raises(AssertionError, match=message):
        assert_roofline_csv_results(tmp_path, SAMPLE_GPU_ARCH, 0)


@pytest.mark.parametrize(
    ("column_kind", "text", "message"),
    [
        pytest.param("measured", "0", "must be positive", id="zero"),
        pytest.param("measured", "-1", "must be positive", id="negative"),
        pytest.param("measured", "nan", "must be finite", id="nan"),
        pytest.param("measured", "inf", "must be finite", id="infinity"),
        pytest.param("measured", "invalid", "Invalid benchmark value", id="text"),
        pytest.param("measured", "", "Invalid benchmark value", id="empty"),
        pytest.param("unsupported", "1", "must be zero", id="unsupported"),
        pytest.param("unknown", "1", "Unknown benchmark column", id="unknown"),
    ],
)
def test_benchmark_csv_rejects_invalid_values(
    tmp_path, benchmark_row, column_kind, text, message
):
    column = {
        "measured": MEASURED_COLUMN,
        "unsupported": UNSUPPORTED_COLUMN,
        "unknown": "unknown",
    }[column_kind]
    benchmark_row[column] = text
    write_benchmark_csv(
        tmp_path / ROOFLINE_CSV_NAME, list(benchmark_row), [benchmark_row]
    )
    with pytest.raises(AssertionError, match=message) as failure:
        assert_roofline_csv_results(tmp_path, SAMPLE_GPU_ARCH, 0)
    assert re.search(re.escape(column), str(failure.value))


@pytest.mark.parametrize(
    ("extra_values", "message"),
    [
        pytest.param([], "Missing benchmark value", id="short-row"),
        pytest.param(["extra", "extra"], "more fields than its header", id="long-row"),
    ],
)
def test_benchmark_csv_rejects_wrong_row_width(
    tmp_path, benchmark_row, extra_values, message
):
    with (tmp_path / ROOFLINE_CSV_NAME).open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(list(benchmark_row))
        writer.writerow(list(benchmark_row.values())[:-1] + extra_values)
    with pytest.raises(AssertionError, match=message):
        assert_roofline_csv_results(tmp_path, SAMPLE_GPU_ARCH, 0)


def test_benchmark_csv_rejects_architecture_without_roofline(tmp_path, benchmark_row):
    write_benchmark_csv(
        tmp_path / ROOFLINE_CSV_NAME, list(benchmark_row), [benchmark_row]
    )
    with pytest.raises(AssertionError, match="No supported benchmark columns"):
        assert_roofline_csv_results(tmp_path, "gfx908", 0)
