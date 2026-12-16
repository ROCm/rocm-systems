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
from pc_sampling.sample_classifiers import SAMPLE_CLASSIFIER_BY_ARCH
from utils.file_io import load_pc_sampling_results, read_profiling_csv
from utils.logger import console_warning
from utils.utils_analysis import find_native_artifacts, number_gpus_by_node
from utils.utils_common import NATIVE_PC_SAMPLING_FBASE

PC_SAMPLING_NOT_ISSUE_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_"
PC_SAMPLING_INST_TYPE_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_"

# The issue and stall bits of the pipelines of the SIMD of a stochastic sample,
# named after the fields of the SDK snapshot
ARBITER_BIT_COLUMNS = [
    f"arb_state_{state}_{pipeline}"
    for state in ("issue", "stall")
    for pipeline in ("valu", "matrix", "lds", "scalar", "vmem_tex", "flat", "misc")
]

SAMPLE_COLUMNS = [
    "code_object_id",
    "code_object_offset",
    "dispatch_id",
    "kernel_id",
    "wave_issued",
    "exec_mask",
    "wave_cnt",
    "stall_reason",
    "inst_type",
    # The pipeline of the raw type of the sample
    "pipeline",
    *ARBITER_BIT_COLUMNS,
]

NATIVE_TOOL_SAMPLE_COLUMNS = [
    "dispatch_id",
    "code_object_id",
    "code_object_offset",
    "exec_mask",
    "wave_issued",
    "inst_type",
    "stall_reason",
    "wave_count",
    *ARBITER_BIT_COLUMNS,
]

# A host trap sample leaves the stochastic columns empty, so they need types
# that hold a missing value. exec_mask uses all 64 bits.
NATIVE_TOOL_SAMPLE_DTYPES = {
    "exec_mask": "UInt64",
    "wave_issued": "Int64",
    "wave_count": "Float64",
    "inst_type": "string",
    "stall_reason": "string",
    **{column: "boolean" for column in ARBITER_BIT_COLUMNS},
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


def load_pc_samples(workload_path: str, gpu_arch: Optional[str]) -> List[PcSamples]:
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
        return [
            pc_samples_from_sdk_json(
                tool_data, disassemblies.get(int(tool_data["metadata"]["pid"]), [])
            )
            for tool_data in load_pc_sampling_results(workload_path)
        ]

    # Number the GPUs over the agents of every process, so a GPU keeps one id.
    gpu_by_node = number_gpus_by_node(
        pd.concat(
            [read_profiling_csv(artifact.agents) for artifact in artifacts],
            ignore_index=True,
        )
    )
    pc_samples = []
    for artifact in artifacts:
        # A process whose kernels caught no samples writes no samples file.
        samples = (
            read_profiling_csv(artifact.pc_samples, dtype=NATIVE_TOOL_SAMPLE_DTYPES)
            if artifact.pc_samples is not None
            else pd.DataFrame(columns=NATIVE_TOOL_SAMPLE_COLUMNS)
        )
        pc_samples.append(
            pc_samples_from_native_tool(
                artifact.pid,
                samples,
                read_profiling_csv(artifact.dispatch),
                read_profiling_csv(artifact.kernel_symbols),
                gpu_by_node,
                disassemblies.get(artifact.pid, []),
                gpu_arch,
            )
        )
    return pc_samples


def pc_samples_from_native_tool(
    pid: int,
    samples: pd.DataFrame,
    dispatches: pd.DataFrame,
    kernels: pd.DataFrame,
    gpu_by_node: Dict[int, int],
    disassemblies: List[CodeObjectDisassembly],
    gpu_arch: Optional[str],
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
    samples = samples.rename(columns={"wave_count": "wave_cnt"})
    samples["kernel_id"] = (
        samples["dispatch_id"].map(kernel_by_dispatch).astype("Int64")
    )
    # A stall reason is valid only for a wave that did not issue.
    issued = samples["wave_issued"].eq(1).fillna(False).astype(bool)
    samples["stall_reason"] = samples["stall_reason"].mask(issued)
    samples["pipeline"] = map_raw_types_to_pipelines(samples["inst_type"], gpu_arch)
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
        samples=samples[SAMPLE_COLUMNS],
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
        # The SDK tool JSON gets no pipelines and has no arbiter bits.
        samples=records.reindex(columns=SAMPLE_COLUMNS),
        dispatches=_sdk_json_dispatches(tool_data),
        kernels=_sdk_json_kernels(tool_data),
        load_bases={
            code_object["code_object_id"]: code_object.get("load_base")
            for code_object in tool_data.get("code_objects", [])
        },
        instructions=_sdk_json_instructions(records, tool_data["strings"]),
        disassemblies=disassemblies,
    )


def map_raw_types_to_pipelines(
    inst_types: pd.Series, gpu_arch: Optional[str]
) -> pd.Series:
    """Map the raw type of each sample to the pipeline that runs it.

    A GPU without a sample classifier gets no pipelines. Raises ValueError for a
    raw type that the sample classifier of the GPU does not know.
    """
    classifier = SAMPLE_CLASSIFIER_BY_ARCH.get(gpu_arch)
    if classifier is None:
        return pd.Series(pd.NA, index=inst_types.index, dtype="string")

    raw_types = inst_types.str[len(PC_SAMPLING_INST_TYPE_PREFIX) :]
    unknown = raw_types.notna() & ~raw_types.isin(list(classifier.pipeline_by_raw_type))
    if unknown.any():
        raise ValueError(
            f"PC sampling: unknown instruction types on {gpu_arch}: "
            f"{sorted(raw_types[unknown].unique())}"
        )
    return raw_types.map(classifier.pipeline_by_raw_type).astype("string")


def load_pc_sample_records(tool_data: Dict[str, Any]) -> pd.DataFrame:
    """Flatten the PC sample arrays of the SDK JSON into one row per sample.

    inst_index points into the instruction and comment strings of the record.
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
            "wave_cnt": record.get("wave_cnt"),
            # A stall reason is valid only for a wave that did not issue.
            "stall_reason": (
                None
                if record.get("wave_issued")
                else record.get("snapshot", {}).get("stall_reason")
            ),
            "inst_type": record.get("inst_type"),
        })

    df = pd.DataFrame(rows, columns=["inst_index", *SAMPLE_COLUMNS])
    # A column of integers and missing values becomes float64, which cannot
    # hold a 64-bit mask exactly. UInt64 keeps every bit.
    df["exec_mask"] = pd.array([row["exec_mask"] for row in rows], dtype="UInt64")
    # Float64 keeps a missing wave_cnt missing. With object dtype, np.minimum
    # replaces it with the bound of 100.
    df["wave_cnt"] = df["wave_cnt"].astype("Float64")
    return df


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
