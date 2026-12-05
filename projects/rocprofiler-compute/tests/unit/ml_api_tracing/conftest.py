# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Fixtures for the ML API tracing tests: trace inputs and the backend registry."""

import common
import pandas as pd
import pytest

from ml_api_tracing.inject_roctx import backend_contract
from utils import csv_compression


class FindSpecWithout:
    """Behave like find_spec but report one name as missing."""

    def __init__(self, absent_name, real_find_spec):
        self.absent_name = absent_name
        self.real_find_spec = real_find_spec

    def __call__(self, name, *args, **kwargs):
        if name == self.absent_name:
            return None
        return self.real_find_spec(name, *args, **kwargs)


TEST_GUID = "00000000-0000-0000-0000-000000000001"
TEST_GUID_OTHER = "00000000-0000-0000-0000-000000000002"
TEST_NATIVE_TOOL_PID = 100
LINEAR_FORWARD_WIRE = (
    "nn.Module.Linear.forward:simple_torch_code.py:19"
    "|seqNr=n/a|tid=n/a|ftid=n/a|scope=n/a|args=()|torch"
)


class UnreadableShape:
    dtype = "torch.float32"

    @property
    def shape(self):
        raise RuntimeError("shape is not available before initialization")


class UnreadableDtype:
    shape = (2, 3)

    @property
    def dtype(self):
        raise ValueError("dtype is unavailable")


@pytest.fixture
def find_spec_without():
    return FindSpecWithout


@pytest.fixture
def write_ml_api_pass():
    return build_write_ml_api_pass


@pytest.fixture
def linear_marker_row():
    return build_linear_marker_row


@pytest.fixture
def counter_row():
    return build_counter_row


@pytest.fixture
def guid():
    return TEST_GUID


@pytest.fixture
def other_guid():
    return TEST_GUID_OTHER


@pytest.fixture
def write_native_tool_ml_api_pass():
    return build_write_native_tool_ml_api_pass


@pytest.fixture
def native_tool_pid():
    return TEST_NATIVE_TOOL_PID


@pytest.fixture
def fresh_registry(monkeypatch):
    """Isolate the backend registry shared by the contract and installer tests."""
    monkeypatch.setattr(backend_contract, "_REGISTRY", {})
    return backend_contract


def build_write_ml_api_pass(workload_dir, pass_id, marker_rows, counter_rows):
    """Write one gzip marker/counter pair for process_ml_api_trace_output."""
    workload_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ml_api_trace_pmc_perf_{pass_id}"
    marker_path = csv_compression.compressed_name(
        workload_dir / f"{stem}_marker_api_trace.csv"
    )
    counter_path = csv_compression.compressed_name(
        workload_dir / f"{stem}_counter_collection.csv"
    )
    pd.DataFrame(marker_rows).to_csv(marker_path, index=False, compression="gzip")
    pd.DataFrame(counter_rows).to_csv(counter_path, index=False, compression="gzip")


def build_write_native_tool_ml_api_pass(workload_dir, fbase, dispatches, markers=None):
    """Write the CSVs that the native tool keeps for one process in one pass.

    dispatches are (dispatch_id, correlation_id, start, end), each with two
    counters. markers are (tid, correlation_id, start, end, message).
    """
    pid = TEST_NATIVE_TOOL_PID
    common.write_gzip_csv(
        workload_dir / f"counters_{fbase}_{pid}.csv.gz",
        "dispatch_id,counter_id,counter_name,counter_value\n"
        + "".join(
            f"{dispatch[0]},1,SQ_WAVES,4\n{dispatch[0]},2,SQ_BUSY_CYCLES,9\n"
            for dispatch in dispatches
        ),
    )
    common.write_gzip_csv(
        workload_dir / f"dispatch_{fbase}_{pid}.csv.gz",
        "dispatch_id,gpu_id,kernel_id,grid_size,workgroup_size,lds_per_workgroup,"
        "scratch_per_workitem,start_timestamp,end_timestamp,correlation_id\n"
        + "".join(
            f"{dispatch_id},0,7,256,64,0,0,{start},{end},{correlation_id}\n"
            for dispatch_id, correlation_id, start, end in dispatches
        ),
    )
    common.write_gzip_csv(
        workload_dir / f"kernel_symbols_{fbase}_{pid}.csv.gz",
        "kernel_id,kernel_name,kernel_short_name,arch_vgpr,accum_vgpr,sgpr\n"
        "7,kernel_a,kernel_a,8,0,16\n",
    )
    common.write_gzip_csv(
        workload_dir / f"agents_{fbase}_{pid}.csv.gz",
        'node_id,name,product_name\n0,"gfx942","AMD Instinct MI300X"\n',
    )
    if markers is None:
        return
    common.write_gzip_csv(
        workload_dir / f"markers_{fbase}_{pid}.csv.gz",
        "tid,correlation_id,start_timestamp,end_timestamp,message\n"
        + "".join(
            f'{tid},{correlation_id},{start},{end},"{message}"\n'
            for tid, correlation_id, start, end, message in markers
        ),
    )


def build_linear_marker_row(
    correlation_id, start, end, thread_id=1, function=None, guid=TEST_GUID
):
    return {
        "Function": LINEAR_FORWARD_WIRE if function is None else function,
        "Thread_Id": thread_id,
        "Correlation_ID": correlation_id,
        "GUID": guid,
        "Start_Timestamp": start,
        "End_Timestamp": end,
    }


def build_counter_row(
    correlation_id,
    kernel_name,
    start,
    end,
    dispatch_id=1,
    counter_name="SQ_WAVES",
    guid=TEST_GUID,
):
    return {
        "Correlation_ID": correlation_id,
        "GUID": guid,
        "Kernel_Name": kernel_name,
        "Dispatch_ID": dispatch_id,
        "Grid_Size": 256,
        "Workgroup_Size": 64,
        "LDS_Per_Workgroup": 0,
        "Start_Timestamp": start,
        "End_Timestamp": end,
        "Counter_Name": counter_name,
    }
