# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Integration tests for Triton operator tracing during profiling."""

import csv
import sys
from pathlib import Path

import common
import pytest

from ml_api_tracing.marker_format import parse_marker_function
from tests.integration.common import config, require_triton
from utils import csv_compression

SILU_KERNEL_ARGS = (
    "(x_ptr=float32[512x2048], out_ptr=float32[512x2048], n=1048576, BLOCK_SIZE=1024)"
)


@pytest.fixture(scope="module")
def triton_trace_workload_state():
    state = {"dir": None, "profiled": False}
    yield state
    if state["dir"] is not None:
        common.clean_output_dir(config["cleanup"], state["dir"])


@pytest.fixture
def triton_trace_profiled_workload(
    triton_trace_workload_state,
    binary_handler_profile_rocprof_compute,
):
    require_triton(gpu=True)
    if not triton_trace_workload_state["profiled"]:
        workload_dir = common.get_output_dir(
            param_id=common.unique_output_param_id("triton_trace"),
        )
        triton_trace_workload_state["dir"] = workload_dir
        profile_config = dict(config)
        profile_config["triton_test_app"] = [
            sys.executable,
            *config["triton_test_app"][1:],
        ]
        returncode = binary_handler_profile_rocprof_compute(
            profile_config,
            workload_dir,
            [
                "--experimental",
                "--trace-ml-api",
                "triton",
                "--iteration-multiplexing",
            ],
            check_success=True,
            app_name="triton_test_app",
        )
        assert returncode == 0, "Profiling the triton application failed"
        triton_trace_workload_state["profiled"] = True
    return triton_trace_workload_state["dir"]


def test_triton_trace_profile_csvs(triton_trace_profiled_workload):
    workload_dir = triton_trace_profiled_workload
    # The native tool traces the ranges, so the SDK tool writes no marker trace.
    assert list(Path(workload_dir).glob("**/*marker_api_trace.csv.gz")) == []
    marker_files = sorted(Path(workload_dir).glob("markers_*.csv.gz"))
    assert marker_files, "No markers CSV from the native tool"
    functions = []
    for marker_file in marker_files:
        dispatch_file = marker_file.with_name(
            marker_file.name.replace("markers_", "dispatch_", 1)
        )
        assert dispatch_file.is_file(), f"Dispatch CSV not found for {marker_file}"
        with csv_compression.open_gzip_csv_read(marker_file) as f:
            for row in csv.DictReader(f):
                functions.append(row["message"])
    assert any("|triton" in fn for fn in functions)
    silu_markers = [
        marker
        for marker in map(parse_marker_function, functions)
        if marker["Operator_Name"].endswith(".silu_kernel")
    ]
    assert {marker["Operator_Name"] for marker in silu_markers} == {
        "triton.JITFunction.silu_kernel",
        "triton.CompiledKernel.silu_kernel",
    }
    for marker in silu_markers:
        assert marker["args"] == SILU_KERNEL_ARGS, (
            f"Incorrect silu_kernel arguments: {marker['args']}"
        )


def test_list_triton_operators_prints_call_tree(
    triton_trace_profiled_workload, binary_handler_analyze_rocprof_compute, capsys
):
    code = binary_handler_analyze_rocprof_compute([
        "--experimental",
        "analyze",
        "--list-operators",
        "triton",
        "--path",
        triton_trace_profiled_workload,
    ])
    assert code == 0
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert "Triton Operator Call Tree:" in out
    flattened = " ".join(out.split())
    assert "triton.JITFunction.matmul_kernel" in flattened
    assert "triton.CompiledKernel.matmul_kernel" in flattened
    assert "a_ptr=float32[" in flattened
    assert "grid=" not in flattened


def test_triton_operator_matmul_selects_kernels(
    triton_trace_profiled_workload, binary_handler_analyze_rocprof_compute, capsys
):
    code = binary_handler_analyze_rocprof_compute([
        "--experimental",
        "analyze",
        "--operator",
        "triton:*matmul*",
        "--path",
        triton_trace_profiled_workload,
    ])
    assert code == 0
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert "Matched Triton Operators:" in out
    assert "triton.JITFunction.matmul_kernel" in out
