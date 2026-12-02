# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Load the PC sampling data of a workload into one shape for both producers.

The native tool writes CSV files and a code object info JSON for each process.
Without the native tool, the rocprofiler-sdk tool writes one results JSON for
each process. Analysis reads PcSamplingProcess records and never needs to know
which producer wrote them.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from pc_sampling.code_object_analysis import (
    CodeObjectDisassembly,
    load_code_object_disassemblies,
)
from utils.file_io import load_pc_sampling_results, read_profiling_csv
from utils.logger import console_warning
from utils.utils_analysis import (
    NativeArtifacts,
    find_native_artifacts,
    number_gpus_by_node,
)
from utils.utils_common import NATIVE_PC_SAMPLING_FBASE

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
]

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

# A host trap sample leaves the stochastic columns empty, so they need types
# that hold a missing value. exec_mask uses every bit of 64.
_NATIVE_TOOL_SAMPLE_DTYPES = {
    "exec_mask": "UInt64",
    "wave_issued": "Int64",
    "wave_count": "Float64",
    "inst_type": "string",
    "stall_reason": "string",
}

_ROCPROFILER_AGENT_TYPE_GPU = 2


@dataclass(frozen=True)
class PcSamplingProcess:
    """The PC sampling data of one profiled process.

    samples holds one row per sample, with the kernel_id of its dispatch.
    instructions maps (code_object_id, code_object_offset) to the instruction
    text and its source comment.
    """

    pid: int
    samples: pd.DataFrame
    dispatches: pd.DataFrame
    kernels: pd.DataFrame
    load_bases: Dict[int, Optional[int]]
    instructions: Dict[Tuple[int, int], Tuple[Optional[str], Optional[str]]]
    disassemblies: List[CodeObjectDisassembly]


@dataclass(frozen=True)
class PcSamplingWorkload:
    """The PC sampling method of a workload, and the data of each process."""

    method: Optional[str]
    processes: List[PcSamplingProcess]


def load_pc_sampling_workload(
    workload_path: str, method: Optional[str]
) -> PcSamplingWorkload:
    """Load the PC sampling data of every process in a workload.

    The files of the native tool are read when it wrote samples, and the SDK
    JSON otherwise. The two producers are never mixed.
    """
    disassemblies = load_code_object_disassemblies(workload_path)
    artifacts = [
        artifact
        for artifact in find_native_artifacts(Path(workload_path))
        if artifact.fbase == NATIVE_PC_SAMPLING_FBASE
    ]
    if any(artifact.pc_samples is not None for artifact in artifacts):
        processes = _load_native_tool_processes(artifacts, disassemblies)
    else:
        processes = [
            pc_sampling_process_from_sdk_json(
                tool_data, disassemblies.get(int(tool_data["metadata"]["pid"]), [])
            )
            for tool_data in load_pc_sampling_results(workload_path)
        ]
    return PcSamplingWorkload(method=method, processes=processes)


def pc_sampling_process_from_native_tool(
    artifact: NativeArtifacts,
    gpu_by_node: Dict[int, int],
    disassemblies: List[CodeObjectDisassembly],
) -> PcSamplingProcess:
    """Build one process from the files the native tool wrote for it.

    Dispatches are put in launch order and get GPU ids from 0. A process whose
    kernels caught no samples has no samples file.
    """
    dispatches = read_profiling_csv(artifact.dispatch)[DISPATCH_COLUMNS]
    # Rows arrive in completion order; the SDK numbers dispatches at launch.
    dispatches = (
        dispatches
        .assign(gpu_id=dispatches["gpu_id"].map(gpu_by_node))
        .sort_values("dispatch_id", kind="stable")
        .reset_index(drop=True)
    )
    samples = (
        read_native_tool_samples(artifact.pc_samples, dispatches)
        if artifact.pc_samples is not None
        else pd.DataFrame(columns=SAMPLE_COLUMNS)
    )
    return PcSamplingProcess(
        pid=artifact.pid,
        samples=samples,
        dispatches=dispatches,
        kernels=read_profiling_csv(artifact.kernel_symbols)[KERNEL_COLUMNS],
        load_bases={
            disassembly.code_object_id: disassembly.load_base
            for disassembly in disassemblies
        },
        instructions=_instructions_from_disassemblies(disassemblies),
        disassemblies=disassemblies,
    )


def read_native_tool_samples(
    samples_path: Path, dispatches: pd.DataFrame
) -> pd.DataFrame:
    """Read the samples of one process and give each the kernel of its dispatch."""
    samples = read_profiling_csv(samples_path, dtype=_NATIVE_TOOL_SAMPLE_DTYPES).rename(
        columns={"wave_count": "wave_cnt"}
    )
    kernel_by_dispatch = dict(zip(dispatches["dispatch_id"], dispatches["kernel_id"]))
    samples["kernel_id"] = (
        samples["dispatch_id"].map(kernel_by_dispatch).astype("Int64")
    )
    # The stall reason means something only for a wave that did not issue.
    issued = samples["wave_issued"].eq(1).fillna(False).astype(bool)
    samples["stall_reason"] = samples["stall_reason"].mask(issued)
    return samples[SAMPLE_COLUMNS]


def pc_sampling_process_from_sdk_json(
    tool_data: Dict[str, Any], disassemblies: List[CodeObjectDisassembly]
) -> PcSamplingProcess:
    """Build one process from a parsed rocprofiler-sdk tool results record."""
    records = load_pc_sample_records(tool_data)
    return PcSamplingProcess(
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

    inst_index indexes the instruction and comment strings of the same record.
    """
    buffer_records = tool_data["buffer_records"]
    samples = (
        buffer_records["pc_sample_stochastic"] + buffer_records["pc_sample_host_trap"]
    )
    # kernel_id via dispatch correlation so kernels sharing a code object are
    # attributed correctly.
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
            # The SDK stall reason is only valid when the wave did not issue.
            "stall_reason": (
                None
                if record.get("wave_issued")
                else record.get("snapshot", {}).get("stall_reason")
            ),
            "inst_type": record.get("inst_type"),
        })

    df = pd.DataFrame(rows, columns=["inst_index", *SAMPLE_COLUMNS])
    # A column holding both integers and missing values is inferred as float64,
    # which cannot hold a 64-bit mask exactly. UInt64 keeps every bit.
    df["exec_mask"] = pd.array([row["exec_mask"] for row in rows], dtype="UInt64")
    # When wave_cnt is always None, pandas leaves the column as object dtype,
    # and np.minimum on an object-dtype NaN silently replaces it with the
    # scalar bound (100.0) instead of preserving NaN. Float64 keeps the type
    # nullable and lets the ufunc propagate it correctly.
    df["wave_cnt"] = df["wave_cnt"].astype("Float64")
    return df


def build_agent_to_gpu_map_from_json(
    agents: List[Dict[str, Any]],
) -> Dict[int, int]:
    """
    Map agent ``id.handle`` values to 0-indexed GPU IDs.

    GPU agents are identified by the rocprofiler-sdk agent ``type`` enum
    value 2 in the ``agents`` array of ``<pid>_ps_file_results.json``.  They
    are sorted by ``node_id`` so that the first GPU agent maps to GPU 0,
    the second to GPU 1, etc.
    """
    gpu_agents = sorted(
        (agent for agent in agents if agent.get("type") == _ROCPROFILER_AGENT_TYPE_GPU),
        key=lambda agent: agent["node_id"],
    )
    return {agent["id"]["handle"]: index for index, agent in enumerate(gpu_agents)}


def process_pc_sampling_kernel_traces(
    processes: List[PcSamplingProcess],
) -> pd.DataFrame:
    """Build one dispatch trace of every process, for a run without counters."""
    if not processes:
        console_warning("PC sampling results not found. Cannot build dispatch data.")
        return pd.DataFrame(columns=DISPATCH_TRACE_COLUMNS)

    combined_trace = pd.concat(
        [_dispatch_trace(process) for process in processes], ignore_index=True
    )
    return _renumber_dispatch_ids_across_processes(combined_trace)


def _load_native_tool_processes(
    artifacts: List[NativeArtifacts],
    disassemblies: Dict[int, List[CodeObjectDisassembly]],
) -> List[PcSamplingProcess]:
    """Build every process of the PC sampling pass from the native tool's files.

    GPU ids number the node ids of every process, so a GPU keeps its id across
    processes.
    """
    agents = pd.concat(
        [read_profiling_csv(artifact.agents) for artifact in artifacts],
        ignore_index=True,
    )
    gpu_by_node = number_gpus_by_node(agents)
    return [
        pc_sampling_process_from_native_tool(
            artifact, gpu_by_node, disassemblies.get(artifact.pid, [])
        )
        for artifact in artifacts
    ]


def _instructions_from_disassemblies(
    disassemblies: List[CodeObjectDisassembly],
) -> Dict[Tuple[int, int], Tuple[Optional[str], Optional[str]]]:
    """Map each disassembled instruction to its text and source comment.

    Samples hold offsets from the load base, and the disassembly holds runtime
    addresses, so a code object without a load base cannot be matched.
    """
    return {
        (
            disassembly.code_object_id,
            instruction.virtual_address - disassembly.load_base,
        ): (instruction.instruction, instruction.source)
        for disassembly in disassemblies
        if disassembly.load_base is not None
        for symbol in disassembly.symbols
        for instruction in symbol.instructions
    }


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
    """Read the kernel symbols of the SDK JSON in the native tool's columns."""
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


def _dispatch_trace(process: PcSamplingProcess) -> pd.DataFrame:
    """Build the dispatch trace rows of one process."""
    kernel_names = dict(
        zip(process.kernels["kernel_id"], process.kernels["kernel_name"])
    )
    dispatches = process.dispatches
    return pd.DataFrame(
        {
            "Dispatch_Id": dispatches["dispatch_id"],
            "PID": process.pid,
            "Kernel_Name": [
                kernel_names.get(kernel_id) for kernel_id in dispatches["kernel_id"]
            ],
            "Start_Timestamp": dispatches["start_timestamp"],
            "End_Timestamp": dispatches["end_timestamp"],
            "GPU_ID": dispatches["gpu_id"],
        },
        columns=DISPATCH_TRACE_COLUMNS,
    )


def _renumber_dispatch_ids_across_processes(
    combined_trace: pd.DataFrame,
) -> pd.DataFrame:
    """Replace process-local dispatch ids with ids unique across processes.

    ``dispatch_info.dispatch_id`` restarts in every process, so a multi-process
    workload repeats the same id once per process. Counter profiling already
    folds ``PID`` into ``Dispatch_ID`` via ``utils_profile``'s
    ``GroupIdAssigner``, so both analyze paths agree on what a dispatch id means.
    """
    if combined_trace.empty:
        return combined_trace

    renumbered_trace = combined_trace.copy()
    renumbered_trace["Dispatch_Id"] = range(1, len(renumbered_trace) + 1)
    return renumbered_trace
