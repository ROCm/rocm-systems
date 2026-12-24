# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Load the PC samples of a workload in one shape for both producers.

The native tool writes CSV files and a code object info JSON for each process.
Without the native tool, the rocprofiler-sdk tool writes one results JSON for
each process. Analysis reads PcSamples and never needs to know the producer.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from pc_sampling.code_object_analysis import (
    CodeObjectDisassembly,
    load_code_object_disassemblies,
)
from pc_sampling.instruction_types import ExecutionPipeline
from utils.file_io import load_pc_sampling_results, read_profiling_csv
from utils.logger import console_warning
from utils.utils_analysis import find_native_artifacts, number_gpus_by_node
from utils.utils_common import NATIVE_PC_SAMPLING_FBASE

# The SDK names every instruction type and stall reason with these prefixes.
SDK_INSTRUCTION_TYPE_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_"
STALL_REASON_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_"

# The issue and stall bits of each execution pipeline of the SIMD of a
# stochastic sample. The columns are named after the fields of the SDK snapshot.
ISSUE_BIT_COLUMNS = {
    pipeline.value: f"arb_state_issue_{pipeline.value.lower()}"
    for pipeline in ExecutionPipeline
}
STALL_BIT_COLUMNS = {
    pipeline.value: f"arb_state_stall_{pipeline.value.lower()}"
    for pipeline in ExecutionPipeline
}

SAMPLE_COLUMNS = [
    "code_object_id",
    "code_object_offset",
    "dispatch_id",
    "kernel_id",
    "wave_issued",
    "exec_mask",
    "wave_count",
    "stall_reason",
    "sdk_instruction_type",
    *ISSUE_BIT_COLUMNS.values(),
    *STALL_BIT_COLUMNS.values(),
]

# A host trap sample leaves the stochastic columns empty, so they need types
# that hold a missing value. exec_mask uses all 64 bits.
SAMPLE_DTYPES = {
    "exec_mask": "UInt64",
    "wave_issued": "Int64",
    "wave_count": "Float64",
    "stall_reason": "string",
    "sdk_instruction_type": "string",
    **{column: "boolean" for column in ISSUE_BIT_COLUMNS.values()},
    **{column: "boolean" for column in STALL_BIT_COLUMNS.values()},
}

# The native tool names the SDK instruction type inst_type, after the field of
# the SDK record.
NATIVE_TOOL_SDK_INSTRUCTION_TYPE_COLUMN = "inst_type"

NATIVE_TOOL_SAMPLE_COLUMNS = [
    "dispatch_id",
    "code_object_id",
    "code_object_offset",
    "exec_mask",
    "wave_issued",
    NATIVE_TOOL_SDK_INSTRUCTION_TYPE_COLUMN,
    "stall_reason",
    "wave_count",
    *ISSUE_BIT_COLUMNS.values(),
    *STALL_BIT_COLUMNS.values(),
]

NATIVE_TOOL_SAMPLE_DTYPES = {
    (
        NATIVE_TOOL_SDK_INSTRUCTION_TYPE_COLUMN
        if column == "sdk_instruction_type"
        else column
    ): dtype
    for column, dtype in SAMPLE_DTYPES.items()
}

DISPATCH_COLUMNS = [
    "dispatch_id",
    "kernel_id",
    "gpu_id",
    "start_timestamp",
    "end_timestamp",
]

KERNEL_COLUMNS = [
    "kernel_id",
    "kernel_name",
    "kernel_short_name",
    "code_object_id",
    "mangled_name",
]

DISPATCH_TRACE_COLUMNS = [
    "Dispatch_Id",
    "PID",
    "Kernel_Name",
    "Start_Timestamp",
    "End_Timestamp",
    "GPU_ID",
]

_ROCPROFILER_AGENT_TYPE_GPU = 2


@dataclass(frozen=True)
class PcSamples:
    """The PC samples of one process and the tables that label them.

    samples has one row per sample, with the kernel_id of its dispatch.
    instructions maps (code_object_id, code_object_offset) to the instruction
    text and its source line.
    """

    pid: int
    samples: pd.DataFrame
    dispatches: pd.DataFrame
    kernels: pd.DataFrame
    load_bases: Dict[int, Optional[int]]
    instructions: Dict[Tuple[int, int], Tuple[Optional[str], Optional[str]]]
    disassemblies: List[CodeObjectDisassembly]


@dataclass(frozen=True)
class WorkloadPcSamples:
    """The PC samples of every process of a workload, and the GPU they ran on."""

    gpu_arch: str
    processes: List[PcSamples]


def load_pc_samples(workload_path: str, gpu_arch: str) -> WorkloadPcSamples:
    """Load the PC samples of every process in a workload.

    The files of the native tool are read when they hold samples. Otherwise the
    rocprofiler-sdk tool JSON is read. The two producers are never mixed.
    """
    disassemblies = load_code_object_disassemblies(workload_path)
    artifacts = [
        artifact
        for artifact in find_native_artifacts(Path(workload_path))
        if artifact.fbase == NATIVE_PC_SAMPLING_FBASE
    ]
    if not any(artifact.pc_samples is not None for artifact in artifacts):
        return WorkloadPcSamples(
            gpu_arch=gpu_arch,
            processes=[
                pc_samples_from_sdk_json(
                    tool_data,
                    disassemblies.get(int(tool_data["metadata"]["pid"]), []),
                )
                for tool_data in load_pc_sampling_results(workload_path)
            ],
        )

    # Number the GPUs over the agents of every process, so a GPU keeps one id.
    gpu_by_node = number_gpus_by_node(
        pd.concat(
            [read_profiling_csv(artifact.agents) for artifact in artifacts],
            ignore_index=True,
        )
    )
    processes = []
    for artifact in artifacts:
        # A process whose kernels caught no samples writes no samples file.
        samples = (
            read_profiling_csv(artifact.pc_samples, dtype=NATIVE_TOOL_SAMPLE_DTYPES)
            if artifact.pc_samples is not None
            else pd.DataFrame(columns=NATIVE_TOOL_SAMPLE_COLUMNS).astype(
                NATIVE_TOOL_SAMPLE_DTYPES
            )
        )
        processes.append(
            pc_samples_from_native_tool(
                artifact.pid,
                samples,
                read_profiling_csv(artifact.dispatch),
                read_profiling_csv(artifact.kernel_symbols),
                gpu_by_node,
                disassemblies.get(artifact.pid, []),
            )
        )
    return WorkloadPcSamples(gpu_arch=gpu_arch, processes=processes)


def pc_samples_from_native_tool(
    pid: int,
    samples: pd.DataFrame,
    dispatches: pd.DataFrame,
    kernels: pd.DataFrame,
    gpu_by_node: Dict[int, int],
    disassemblies: List[CodeObjectDisassembly],
) -> PcSamples:
    """Build the PC samples of one process from the tables of the native tool."""
    # The native tool writes dispatches as they complete. Sort them into launch
    # order, which is the order of their ids.
    dispatches = (
        dispatches[DISPATCH_COLUMNS]
        .assign(gpu_id=dispatches["gpu_id"].map(gpu_by_node))
        .sort_values("dispatch_id", kind="stable")
        .reset_index(drop=True)
    )
    kernel_by_dispatch = dict(zip(dispatches["dispatch_id"], dispatches["kernel_id"]))
    samples = samples.rename(
        columns={NATIVE_TOOL_SDK_INSTRUCTION_TYPE_COLUMN: "sdk_instruction_type"}
    ).assign(kernel_id=samples["dispatch_id"].map(kernel_by_dispatch))
    # A sample holds an offset from the load address of its code object. The
    # disassembly holds load addresses.
    instructions = {
        (
            disassembly.code_object_id,
            instruction.virtual_address - disassembly.load_base,
        ): (instruction.instruction, instruction.source)
        for disassembly in disassemblies
        if disassembly.load_base is not None
        for symbol in disassembly.symbols
        for instruction in symbol.instructions
    }
    return PcSamples(
        pid=pid,
        samples=_to_sample_frame(samples)[SAMPLE_COLUMNS],
        dispatches=dispatches,
        kernels=kernels[KERNEL_COLUMNS],
        load_bases={
            disassembly.code_object_id: disassembly.load_base
            for disassembly in disassemblies
        },
        instructions=instructions,
        disassemblies=disassemblies,
    )


def pc_samples_from_sdk_json(
    tool_data: Dict[str, Any], disassemblies: List[CodeObjectDisassembly]
) -> PcSamples:
    """Build the PC samples of one process from a rocprofiler-sdk tool record."""
    records = load_pc_sample_records(tool_data)
    return PcSamples(
        pid=int(tool_data["metadata"]["pid"]),
        samples=records[SAMPLE_COLUMNS],
        dispatches=_sdk_json_dispatches(tool_data),
        kernels=_sdk_json_kernels(tool_data),
        load_bases={
            code_object["code_object_id"]: code_object.get("load_base")
            for code_object in tool_data.get("code_objects", [])
        },
        instructions=_sdk_json_instructions(records, tool_data["strings"]),
        disassemblies=disassemblies,
    )


def load_pc_sample_records(tool_data: Dict[str, Any]) -> pd.DataFrame:
    """Flatten the PC sample arrays of the SDK JSON into one row per sample.

    inst_index points into the instruction and comment strings of the record.
    The SDK JSON has no issue and stall bits, so those columns stay empty.
    """
    buffer_records = tool_data["buffer_records"]
    samples = (
        buffer_records["pc_sample_stochastic"] + buffer_records["pc_sample_host_trap"]
    )
    # Take kernel_id from the dispatch, since kernels can share a code object.
    dispatch_to_kernel_id = {
        dispatch["dispatch_info"]["dispatch_id"]: dispatch["dispatch_info"]["kernel_id"]
        for dispatch in buffer_records["kernel_dispatch"]
    }

    rows = []
    for sample in samples:
        record = sample.get("record", {})
        pc_info = record.get("pc", {})
        code_object_id = pc_info.get("code_object_id")
        code_object_offset = pc_info.get("code_object_offset")
        inst_index = sample.get("inst_index")
        # Skip records without the keys needed to place and label the sample.
        if None in (code_object_id, code_object_offset, inst_index):
            continue
        dispatch_id = record.get("dispatch_id")
        rows.append({
            "inst_index": inst_index,
            "code_object_id": code_object_id,
            "code_object_offset": code_object_offset,
            "dispatch_id": dispatch_id,
            "kernel_id": dispatch_to_kernel_id.get(dispatch_id),
            "wave_issued": record.get("wave_issued"),
            "exec_mask": record.get("exec_mask"),
            "wave_count": record.get("wave_cnt"),
            "stall_reason": record.get("snapshot", {}).get("stall_reason"),
            "sdk_instruction_type": record.get("inst_type"),
        })

    records = pd.DataFrame(rows, columns=["inst_index", *SAMPLE_COLUMNS])
    # A column of integers and missing values becomes float64, which cannot
    # hold a 64-bit mask exactly. UInt64 keeps every bit.
    records["exec_mask"] = pd.array([row["exec_mask"] for row in rows], dtype="UInt64")
    return _to_sample_frame(records)


def build_agent_to_gpu_map_from_json(
    agents: List[Dict[str, Any]],
) -> Dict[int, int]:
    """Map the agent handles of the SDK JSON to GPU ids from 0, in node order."""
    gpu_agents = sorted(
        (agent for agent in agents if agent.get("type") == _ROCPROFILER_AGENT_TYPE_GPU),
        key=lambda agent: agent["node_id"],
    )
    return {agent["id"]["handle"]: index for index, agent in enumerate(gpu_agents)}


def process_pc_sampling_kernel_traces(
    pc_samples: List[PcSamples],
) -> pd.DataFrame:
    """Build one dispatch trace of every process, for a run without counters."""
    if not pc_samples:
        console_warning("PC sampling results not found. Cannot build dispatch data.")
        return pd.DataFrame(columns=DISPATCH_TRACE_COLUMNS)

    combined_trace = pd.concat(
        [_dispatch_trace(process_samples) for process_samples in pc_samples],
        ignore_index=True,
    )
    # Dispatch ids restart in every process. Number them over all processes.
    combined_trace["Dispatch_Id"] = range(1, len(combined_trace) + 1)
    return combined_trace


def _to_sample_frame(samples: pd.DataFrame) -> pd.DataFrame:
    """Give the samples of both producers the same types and values.

    Instruction types and stall reasons lose their SDK prefix. A stall reason is
    kept only for a wave that did not issue.
    """
    samples = samples.astype({**SAMPLE_DTYPES, "kernel_id": "Int64"})
    issued = samples["wave_issued"].eq(1).fillna(False)
    return samples.assign(
        sdk_instruction_type=samples["sdk_instruction_type"].str.removeprefix(
            SDK_INSTRUCTION_TYPE_PREFIX
        ),
        stall_reason=samples["stall_reason"]
        .str.removeprefix(STALL_REASON_PREFIX)
        .mask(issued),
    )


def _sdk_json_instructions(
    records: pd.DataFrame, strings: Dict[str, List[str]]
) -> Dict[Tuple[int, int], Tuple[Optional[str], Optional[str]]]:
    """Map each sampled offset to the instruction and comment at its inst_index."""
    instructions = strings["pc_sample_instructions"]
    comments = strings["pc_sample_comments"]
    sampled = records[
        ["code_object_id", "code_object_offset", "inst_index"]
    ].drop_duplicates()
    return {
        (int(code_object_id), int(code_object_offset)): (
            instructions[index] if 0 <= index < len(instructions) else None,
            comments[index] if 0 <= index < len(comments) else None,
        )
        for code_object_id, code_object_offset, index in sampled.itertuples(index=False)
    }


def _sdk_json_dispatches(tool_data: Dict[str, Any]) -> pd.DataFrame:
    """Read the dispatches of the SDK JSON, with GPU ids from 0."""
    agent_to_gpu = build_agent_to_gpu_map_from_json(tool_data["agents"])
    return pd.DataFrame(
        [
            {
                "dispatch_id": dispatch["dispatch_info"]["dispatch_id"],
                "kernel_id": dispatch["dispatch_info"]["kernel_id"],
                "gpu_id": agent_to_gpu.get(
                    dispatch["dispatch_info"]["agent_id"]["handle"], 0
                ),
                "start_timestamp": dispatch["start_timestamp"],
                "end_timestamp": dispatch["end_timestamp"],
            }
            for dispatch in tool_data["buffer_records"]["kernel_dispatch"]
        ],
        columns=DISPATCH_COLUMNS,
    )


def _sdk_json_kernels(tool_data: Dict[str, Any]) -> pd.DataFrame:
    """Read the kernel symbols of the SDK JSON in the columns of the native tool."""
    return pd.DataFrame(
        [
            {
                "kernel_id": symbol["kernel_id"],
                "kernel_name": symbol["formatted_kernel_name"],
                "kernel_short_name": symbol.get("truncated_kernel_name"),
                "code_object_id": symbol.get("code_object_id"),
                "mangled_name": symbol["kernel_name"].removesuffix(".kd"),
            }
            for symbol in tool_data.get("kernel_symbols", [])
        ],
        columns=KERNEL_COLUMNS,
    )


def _dispatch_trace(process_samples: PcSamples) -> pd.DataFrame:
    """Build the dispatch trace of one process."""
    kernel_names = dict(
        zip(
            process_samples.kernels["kernel_id"], process_samples.kernels["kernel_name"]
        )
    )
    dispatches = process_samples.dispatches
    return pd.DataFrame(
        {
            "Dispatch_Id": dispatches["dispatch_id"],
            "PID": process_samples.pid,
            "Kernel_Name": [
                kernel_names.get(kernel_id) for kernel_id in dispatches["kernel_id"]
            ],
            "Start_Timestamp": dispatches["start_timestamp"],
            "End_Timestamp": dispatches["end_timestamp"],
            "GPU_ID": dispatches["gpu_id"],
        },
        columns=DISPATCH_TRACE_COLUMNS,
    )
