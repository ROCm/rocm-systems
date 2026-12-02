# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Builders of rocprofiler-sdk PC sampling results JSON for the unit tests."""

from typing import Dict, List, Optional


def make_record(
    code_object_id: int,
    offset: int,
    inst_index: int,
    dispatch_id: int,
    wave_issued: bool = True,
    stall_reason: Optional[str] = None,
    inst_type: Optional[str] = None,
    exec_mask: Optional[int] = None,
    wave_cnt: Optional[int] = None,
) -> dict:
    snapshot = {}
    if stall_reason is not None:
        snapshot["stall_reason"] = stall_reason
    record = {
        "pc": {
            "code_object_id": code_object_id,
            "code_object_offset": offset,
        },
        "dispatch_id": dispatch_id,
        "wave_issued": wave_issued,
        "snapshot": snapshot,
    }
    if inst_type is not None:
        record["inst_type"] = inst_type
    if exec_mask is not None:
        record["exec_mask"] = exec_mask
    if wave_cnt is not None:
        record["wave_cnt"] = wave_cnt
    return {"inst_index": inst_index, "record": record}


def make_host_trap_record(
    code_object_id: int,
    offset: int,
    inst_index: int,
    dispatch_id: int,
    exec_mask: Optional[int] = None,
    wave_cnt: Optional[int] = None,
) -> dict:
    """A host_trap sample: no wave_issued / snapshot (no issue/stall info)."""
    record = {
        "pc": {
            "code_object_id": code_object_id,
            "code_object_offset": offset,
        },
        "dispatch_id": dispatch_id,
    }
    if exec_mask is not None:
        record["exec_mask"] = exec_mask
    if wave_cnt is not None:
        record["wave_cnt"] = wave_cnt
    return {
        "inst_index": inst_index,
        "record": record,
    }


def make_dispatch(
    dispatch_id: int,
    kernel_id: int,
    agent_handle: int = 1,
    start: int = 0,
    end: int = 0,
) -> dict:
    """A kernel_dispatch buffer record mapping a dispatch to a kernel."""
    return {
        "start_timestamp": start,
        "end_timestamp": end,
        "dispatch_info": {
            "dispatch_id": dispatch_id,
            "kernel_id": kernel_id,
            "agent_id": {"handle": agent_handle},
        },
    }


def make_kernel_symbol(
    kernel_id: int,
    code_object_id: int,
    formatted_kernel_name: str,
) -> dict:
    """A kernel_symbols entry mapping kernel/code-object ids to a name."""
    return {
        "kernel_id": kernel_id,
        "code_object_id": code_object_id,
        "kernel_name": f"{formatted_kernel_name}.kd",
        "formatted_kernel_name": formatted_kernel_name,
        "truncated_kernel_name": formatted_kernel_name,
    }


def make_agent(handle: int, node_id: int, agent_type: int) -> dict:
    """An agents entry (type 1 == CPU, type 2 == GPU)."""
    return {"id": {"handle": handle}, "type": agent_type, "node_id": node_id}


def make_code_object(
    code_object_id: int,
    load_base: int = 0,
) -> dict:
    """A code_objects catalog entry carrying load_base."""
    return {"code_object_id": code_object_id, "load_base": load_base}


def make_tool_data(
    stochastic: Optional[list] = None,
    host_trap: Optional[list] = None,
    instructions: Optional[list] = None,
    comments: Optional[list] = None,
    kernel_symbols: Optional[list] = None,
    kernel_dispatch: Optional[list] = None,
    agents: Optional[list] = None,
    code_objects: Optional[list] = None,
    pid: Optional[int] = 42,
) -> dict:
    """Build a single ``rocprofiler-sdk-tool[0]`` dict for the analyze paths."""
    return {
        "metadata": {"pid": pid},
        "buffer_records": {
            "pc_sample_stochastic": stochastic if stochastic is not None else [],
            "pc_sample_host_trap": host_trap if host_trap is not None else [],
            "kernel_dispatch": kernel_dispatch if kernel_dispatch is not None else [],
        },
        "strings": {
            "pc_sample_instructions": (
                instructions if instructions is not None else []
            ),
            "pc_sample_comments": comments if comments is not None else [],
        },
        "kernel_symbols": kernel_symbols if kernel_symbols is not None else [],
        "agents": agents if agents is not None else [],
        "code_objects": code_objects if code_objects is not None else [],
    }


def make_multiprocess_dispatch_tool_data() -> List[Dict]:
    """Build colliding process-local dispatch IDs for one shared kernel."""
    first_tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[
            make_dispatch(0, 100, start=10, end=20),
            make_dispatch(1, 100, start=30, end=50),
        ],
        pid=101,
    )
    second_tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(200, 7, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 200, start=60, end=90)],
        pid=202,
    )
    return [first_tool_data, second_tool_data]
