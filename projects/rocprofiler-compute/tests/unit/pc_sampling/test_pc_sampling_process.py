# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import gzip
import json
from pathlib import Path
from typing import List, Optional

import common
import pandas as pd
import pytest

from pc_sampling.pc_sampling_process import (
    DISPATCH_TRACE_COLUMNS,
    build_agent_to_gpu_map_from_json,
    load_pc_sample_records,
    load_pc_sampling_workload,
    pc_sampling_process_from_sdk_json,
    process_pc_sampling_kernel_traces,
)
from tests.unit.pc_sampling.sdk_results_json import (
    make_agent,
    make_dispatch,
    make_kernel_symbol,
    make_multiprocess_dispatch_tool_data,
    make_record,
    make_tool_data,
)

NATIVE_DISPATCH_HEADER = (
    "dispatch_id,gpu_id,pid,kernel_id,grid_size,workgroup_size,lds_per_workgroup,"
    "scratch_per_workitem,start_timestamp,end_timestamp,correlation_id"
)
NATIVE_KERNEL_SYMBOLS_HEADER = (
    "kernel_id,kernel_name,kernel_short_name,arch_vgpr,accum_vgpr,sgpr,"
    "code_object_id,mangled_name"
)
NATIVE_SAMPLES_HEADER = (
    "dispatch_id,code_object_id,code_object_offset,exec_mask,wave_issued,inst_type,"
    "stall_reason,wave_count"
)
WAITCNT = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_WAITCNT"
VALU = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_VALU"
LOAD_BASE = 0x7F0000000000
ONE_SAMPLE = [f"1,2,6704,255,0,{VALU},{WAITCNT},12"]


def write_gzip_csv(path: Path, header: str, rows: List[str]) -> None:
    """Write a gzip CSV the way the native tool does."""
    with gzip.open(path, "wt", encoding="utf-8") as csv_file:
        csv_file.write("\n".join([header, *rows]) + "\n")


def write_native_tool_process(
    directory: Path,
    pid: int,
    node_ids: List[int],
    dispatch_node_id: int,
    sample_rows: Optional[List[str]] = None,
) -> None:
    """Write the files the native tool's PC sampling pass leaves for one process.

    Kernel 7, vecCopy in code object 2, runs as dispatches 1 and 2.
    """
    write_gzip_csv(
        directory / f"dispatch_pc_sampling_{pid}.csv.gz",
        NATIVE_DISPATCH_HEADER,
        [
            f"2,{dispatch_node_id},{pid},7,1024,256,0,0,300,400,12",
            f"1,{dispatch_node_id},{pid},7,1024,256,0,0,100,200,11",
        ],
    )
    write_gzip_csv(
        directory / f"kernel_symbols_pc_sampling_{pid}.csv.gz",
        NATIVE_KERNEL_SYMBOLS_HEADER,
        ['7,"vecCopy(double*)","vecCopy",8,0,16,2,"_Z7vecCopyPd"'],
    )
    write_gzip_csv(
        directory / f"agents_pc_sampling_{pid}.csv.gz",
        "node_id,name,product_name",
        [f'{node_id},"gfx950","AMD Instinct MI355X"' for node_id in node_ids],
    )
    if sample_rows is not None:
        write_gzip_csv(
            directory / f"pc_samples_pc_sampling_{pid}.csv.gz",
            NATIVE_SAMPLES_HEADER,
            sample_rows,
        )


def write_sdk_results_json(directory: Path, pid: int) -> None:
    """Write the results JSON of the rocprofiler-sdk tool for one process."""
    results = {"rocprofiler-sdk-tool": [make_tool_data(pid=pid)]}
    (directory / f"{pid}_ps_file_results.json").write_text(
        json.dumps(results), encoding="utf-8"
    )


def processes_of(tool_data_records: List[dict]) -> list:
    """Build the processes of SDK results records that have no code object info."""
    return [
        pc_sampling_process_from_sdk_json(tool_data, [])
        for tool_data in tool_data_records
    ]


# ═══════════════════════════════════════════════════════════════
# load_pc_sample_records
# ═══════════════════════════════════════════════════════════════


def test_load_pc_sample_records_empty() -> None:
    """No samples yield an empty df that still carries the normalized columns."""
    df = load_pc_sample_records(make_tool_data())
    assert df.empty
    assert "kernel_id" in df.columns
    assert "stall_reason" in df.columns


@pytest.mark.parametrize("placement", ["stochastic", "host_trap", "mixed"])
def test_load_pc_sample_records_flattens_both_arrays(placement: str) -> None:
    """Both sample arrays are flattened; kernel_id resolved via dispatch."""
    s0 = make_record(5, 0x10, 0, dispatch_id=0)
    s1 = make_record(5, 0x20, 1, dispatch_id=1)
    if placement == "stochastic":
        kwargs = {"stochastic": [s0, s1]}
    elif placement == "host_trap":
        kwargs = {"host_trap": [s0, s1]}
    else:
        kwargs = {"stochastic": [s0], "host_trap": [s1]}
    tool_data = make_tool_data(
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 101)],
        **kwargs,
    )
    df = load_pc_sample_records(tool_data)
    assert len(df) == 2
    by_offset = dict(zip(df["code_object_offset"], df["kernel_id"]))
    assert by_offset[0x10] == 100
    assert by_offset[0x20] == 101


def test_load_pc_sample_records_missing_snapshot() -> None:
    """A record without a snapshot key yields a None stall_reason, not an error."""
    record = {
        "inst_index": 0,
        "record": {
            "pc": {"code_object_id": 1, "code_object_offset": 0x10},
            "dispatch_id": 0,
            "wave_issued": False,
        },
    }
    df = load_pc_sample_records(make_tool_data(stochastic=[record]))
    assert len(df) == 1
    assert df.iloc[0]["stall_reason"] is None


def test_load_pc_sample_records_skips_incomplete_pc() -> None:
    """Records missing code_object_id / offset / inst_index are skipped."""
    valid = make_record(1, 0x10, 0, dispatch_id=0)
    invalid = {
        "inst_index": 0,
        "record": {
            "pc": {"code_object_id": None, "code_object_offset": 0x10},
            "dispatch_id": 1,
            "wave_issued": True,
            "snapshot": {},
        },
    }
    df = load_pc_sample_records(make_tool_data(stochastic=[valid, invalid]))
    assert len(df) == 1


def test_load_pc_sample_records_unmapped_dispatch_kernel_id_none() -> None:
    """A dispatch_id absent from kernel_dispatch leaves kernel_id None."""
    df = load_pc_sample_records(
        make_tool_data(stochastic=[make_record(1, 0x10, 0, dispatch_id=99)])
    )
    assert df.iloc[0]["kernel_id"] is None


def test_load_pc_sample_records_missing_wave_measurements_are_none() -> None:
    """A record may omit either wave measurement without failing to normalize."""
    sample = make_record(1, 0x10, 0, dispatch_id=0)
    assert "exec_mask" not in sample["record"]
    assert "wave_cnt" not in sample["record"]

    records = load_pc_sample_records(make_tool_data(stochastic=[sample]))

    assert {"exec_mask", "wave_cnt"}.issubset(records.columns)
    assert pd.isna(records.iloc[0]["exec_mask"])
    assert pd.isna(records.iloc[0]["wave_cnt"])


def test_load_pc_sample_records_keeps_full_width_exec_mask() -> None:
    """A full wave64 mask survives normalization bit for bit."""
    all_ones_wave64 = 2**64 - 1
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(1, 0x10, 0, dispatch_id=0, exec_mask=all_ones_wave64),
                make_record(1, 0x10, 1, dispatch_id=0),
            ]
        )
    )

    assert records.iloc[0]["exec_mask"] == all_ones_wave64


# ═══════════════════════════════════════════════════════════════
# build_agent_to_gpu_map_from_json
# ═══════════════════════════════════════════════════════════════


def test_build_agent_to_gpu_map_single_gpu() -> None:
    """Map one GPU agent to GPU index 0, ignoring CPU agents."""
    agents = [
        make_agent(handle=10, node_id=1, agent_type=1),
        make_agent(handle=20, node_id=2, agent_type=2),
    ]
    assert build_agent_to_gpu_map_from_json(agents) == {20: 0}


def test_build_agent_to_gpu_map_two_gpus() -> None:
    """Assign sequential GPU indices to multiple GPU agents sorted by node_id."""
    agents = [
        make_agent(handle=10, node_id=1, agent_type=1),
        make_agent(handle=30, node_id=3, agent_type=2),
        make_agent(handle=20, node_id=2, agent_type=2),
    ]
    assert build_agent_to_gpu_map_from_json(agents) == {20: 0, 30: 1}


def test_build_agent_to_gpu_map_no_gpu_agents() -> None:
    """Return an empty map when no GPU agents are present."""
    agents = [
        make_agent(handle=10, node_id=1, agent_type=1),
        make_agent(handle=11, node_id=2, agent_type=1),
    ]
    assert build_agent_to_gpu_map_from_json(agents) == {}


def test_build_agent_to_gpu_map_empty() -> None:
    """Return an empty map when the agents list is empty."""
    assert build_agent_to_gpu_map_from_json([]) == {}


# ═══════════════════════════════════════════════════════════════
# process_pc_sampling_kernel_traces
# ═══════════════════════════════════════════════════════════════


def test_dispatch_trace_without_processes_warns_and_returns_empty(monkeypatch) -> None:
    """Return an empty DataFrame with the trace columns, and warn."""
    mock_warning = common.patch_console(
        monkeypatch, "pc_sampling.pc_sampling_process", "warning"
    )["warning"]

    df = process_pc_sampling_kernel_traces([])

    assert df.empty
    assert list(df.columns) == DISPATCH_TRACE_COLUMNS
    mock_warning.assert_called_once_with(
        "PC sampling results not found. Cannot build dispatch data."
    )


def test_dispatch_trace_with_agent_info() -> None:
    """Verify column selection, GPU mapping, kernel names, and timestamps."""
    tool_data = make_tool_data(
        kernel_symbols=[
            make_kernel_symbol(12, 2, "vecCopy"),
            make_kernel_symbol(13, 2, "vecAdd"),
            make_kernel_symbol(14, 2, "vecMul"),
        ],
        kernel_dispatch=[
            make_dispatch(
                1, 12, agent_handle=20, start=1981199661678356, end=1981199662835032
            ),
            make_dispatch(2, 13, agent_handle=30, start=2000, end=3000),
            make_dispatch(3, 14, agent_handle=99, start=4000, end=5000),
        ],
        agents=[
            make_agent(handle=10, node_id=1, agent_type=1),
            make_agent(handle=20, node_id=2, agent_type=2),
            make_agent(handle=30, node_id=3, agent_type=2),
        ],
        pid=42,
    )

    df = process_pc_sampling_kernel_traces(processes_of([tool_data]))

    # Correct shape and columns
    assert len(df) == 3
    assert list(df.columns) == DISPATCH_TRACE_COLUMNS

    # Multi-GPU mapping: handle 20 -> GPU 0, handle 30 -> GPU 1, unknown -> 0
    assert df["GPU_ID"].tolist() == [0, 1, 0]
    assert df["PID"].tolist() == [42, 42, 42]
    assert df["Kernel_Name"].tolist() == ["vecCopy", "vecAdd", "vecMul"]

    # Timestamps passed through unchanged
    assert df["Start_Timestamp"].iloc[0] == 1981199661678356
    assert df["End_Timestamp"].iloc[0] == 1981199662835032


def test_dispatch_trace_no_gpu_agents() -> None:
    """Default GPU_ID to 0 when no GPU agents are present."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(12, 2, "vecCopy")],
        kernel_dispatch=[make_dispatch(1, 12, agent_handle=99, start=1000, end=2000)],
        agents=[make_agent(handle=10, node_id=1, agent_type=1)],
    )
    df = process_pc_sampling_kernel_traces(processes_of([tool_data]))
    assert len(df) == 1
    assert df["GPU_ID"].iloc[0] == 0


def test_dispatch_trace_unmapped_kernel_id() -> None:
    """A dispatch whose kernel_id is absent from kernel_symbols maps to None."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(12, 2, "vecCopy")],
        kernel_dispatch=[make_dispatch(1, 999, agent_handle=20, start=1, end=2)],
        agents=[make_agent(handle=20, node_id=2, agent_type=2)],
    )
    df = process_pc_sampling_kernel_traces(processes_of([tool_data]))
    assert len(df) == 1
    assert df.iloc[0]["Kernel_Name"] is None


def test_dispatch_trace_renumbers_colliding_dispatch_ids() -> None:
    """Give every process's dispatch an id unique across the workload."""
    combined_trace = process_pc_sampling_kernel_traces(
        processes_of(make_multiprocess_dispatch_tool_data())
    )

    # Both records carry a process-local dispatch 0.
    assert combined_trace["Dispatch_Id"].tolist() == [1, 2, 3]
    assert combined_trace["PID"].tolist() == [101, 101, 202]
    assert combined_trace["Dispatch_Id"].is_unique


def test_dispatch_trace_preserves_single_process_ids() -> None:
    """Leave a lone process's dispatch ordering untouched."""
    single_record = make_multiprocess_dispatch_tool_data()[:1]

    combined_trace = process_pc_sampling_kernel_traces(processes_of(single_record))

    assert combined_trace["Dispatch_Id"].tolist() == [1, 2]


# ═══════════════════════════════════════════════════════════════
# Workloads from the native tool
# ═══════════════════════════════════════════════════════════════


def test_workload_prefers_the_files_of_the_native_tool(tmp_path) -> None:
    write_native_tool_process(
        tmp_path,
        100,
        node_ids=[4],
        dispatch_node_id=4,
        sample_rows=ONE_SAMPLE,
    )
    write_sdk_results_json(tmp_path, 200)

    workload = load_pc_sampling_workload(str(tmp_path), "stochastic")

    assert workload.method == "stochastic"
    assert [process.pid for process in workload.processes] == [100]


def test_workload_without_samples_from_the_native_tool_reads_the_sdk_json(
    tmp_path,
) -> None:
    write_native_tool_process(tmp_path, 100, node_ids=[4], dispatch_node_id=4)
    write_sdk_results_json(tmp_path, 200)

    workload = load_pc_sampling_workload(str(tmp_path), "stochastic")

    assert [process.pid for process in workload.processes] == [200]


def test_workload_without_files_of_the_native_tool_reads_the_sdk_json(
    tmp_path,
) -> None:
    write_sdk_results_json(tmp_path, 200)

    workload = load_pc_sampling_workload(str(tmp_path), "host_trap")

    assert [process.pid for process in workload.processes] == [200]


def test_native_tool_samples_take_the_kernel_of_their_dispatch(tmp_path) -> None:
    write_native_tool_process(
        tmp_path,
        100,
        node_ids=[4],
        dispatch_node_id=4,
        sample_rows=[
            f"1,2,6704,255,0,{VALU},{WAITCNT},12",
            f"9,2,6708,255,0,{VALU},{WAITCNT},12",
        ],
    )

    (process,) = load_pc_sampling_workload(str(tmp_path), "stochastic").processes

    assert process.samples["kernel_id"].iloc[0] == 7
    assert pd.isna(process.samples["kernel_id"].iloc[1])


def test_native_tool_stall_reason_is_dropped_for_an_issued_wave(tmp_path) -> None:
    write_native_tool_process(
        tmp_path,
        100,
        node_ids=[4],
        dispatch_node_id=4,
        sample_rows=[
            f"1,2,6704,255,1,{VALU},{WAITCNT},12",
            f"1,2,6708,255,0,{VALU},{WAITCNT},12",
        ],
    )

    (process,) = load_pc_sampling_workload(str(tmp_path), "stochastic").processes

    assert pd.isna(process.samples["stall_reason"].iloc[0])
    assert process.samples["stall_reason"].iloc[1] == WAITCNT


def test_native_tool_host_trap_sample_keeps_its_full_mask(tmp_path) -> None:
    write_native_tool_process(
        tmp_path,
        100,
        node_ids=[4],
        dispatch_node_id=4,
        sample_rows=["1,2,6704,18446744073709551615,,,,"],
    )

    (process,) = load_pc_sampling_workload(str(tmp_path), "host_trap").processes

    sample = process.samples.iloc[0]
    assert sample["exec_mask"] == 0xFFFFFFFFFFFFFFFF
    assert pd.isna(sample["wave_issued"])
    assert pd.isna(sample["wave_cnt"])


def test_native_tool_process_without_samples_keeps_its_dispatches(tmp_path) -> None:
    write_native_tool_process(
        tmp_path,
        100,
        node_ids=[4],
        dispatch_node_id=4,
        sample_rows=ONE_SAMPLE,
    )
    write_native_tool_process(tmp_path, 200, node_ids=[4], dispatch_node_id=4)

    processes = load_pc_sampling_workload(str(tmp_path), "stochastic").processes

    assert processes[1].samples.empty
    assert processes[1].dispatches["dispatch_id"].tolist() == [1, 2]


def test_native_tool_instructions_are_keyed_by_offset_from_the_load_base(
    tmp_path,
) -> None:
    write_native_tool_process(
        tmp_path, 100, node_ids=[4], dispatch_node_id=4, sample_rows=ONE_SAMPLE
    )
    code_obj_info = {
        "code_objects": [
            {
                "id": 2,
                "load_base": LOAD_BASE,
                "symbols": [
                    {
                        "name": "_Z7vecCopyPd",
                        "virtual_address": LOAD_BASE + 0x1A30,
                        "instructions": [
                            {
                                "name": "s_waitcnt vmcnt(0)",
                                "comment": "vcopy.cpp:42",
                                "virtual_address": LOAD_BASE + 0x1A30,
                            }
                        ],
                    }
                ],
            }
        ]
    }
    (tmp_path / "100_code_obj_info.json").write_text(
        json.dumps(code_obj_info), encoding="utf-8"
    )

    (process,) = load_pc_sampling_workload(str(tmp_path), "stochastic").processes

    assert process.load_bases == {2: LOAD_BASE}
    assert process.instructions == {(2, 0x1A30): ("s_waitcnt vmcnt(0)", "vcopy.cpp:42")}


def test_native_tool_gpu_ids_number_the_nodes_of_every_process(tmp_path) -> None:
    write_native_tool_process(
        tmp_path, 100, node_ids=[4, 5], dispatch_node_id=5, sample_rows=ONE_SAMPLE
    )
    write_native_tool_process(tmp_path, 200, node_ids=[4], dispatch_node_id=4)

    processes = load_pc_sampling_workload(str(tmp_path), "stochastic").processes

    gpu_ids = [process.dispatches["gpu_id"].unique().tolist() for process in processes]
    assert gpu_ids == [[1], [0]]


def test_native_tool_process_without_agents_is_skipped(tmp_path) -> None:
    write_native_tool_process(
        tmp_path, 100, node_ids=[4], dispatch_node_id=4, sample_rows=ONE_SAMPLE
    )
    write_native_tool_process(tmp_path, 200, node_ids=[4], dispatch_node_id=4)
    (tmp_path / "agents_pc_sampling_200.csv.gz").unlink()

    processes = load_pc_sampling_workload(str(tmp_path), "stochastic").processes

    assert [process.pid for process in processes] == [100]
