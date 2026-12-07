# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from pc_sampling import pc_sampling_analysis
from pc_sampling.pc_samples_derived_stats.pc_sample_classifier import SampleClass
from pc_sampling.pc_samples_derived_stats.pc_sample_pipeline import Pipeline
from pc_sampling.pc_sampling_analysis import (
    add_sample_class,
    add_sample_pipeline,
    add_sample_weight,
    aggregate_instruction_lines,
    aggregate_pc_sample_records,
    detect_pc_sampling_method,
    enrich_with_metadata,
    load_aggregated_pc_sampling,
    load_pc_sample_records,
)
from rocprof_compute_analyze.analysis_db import db_analysis
from utils import schema
from utils.file_io import (
    build_agent_to_gpu_map_from_json,
    load_pc_sampling_results,
    process_pc_sampling_kernel_trace,
    process_pc_sampling_kernel_traces,
)
from utils.parser import (
    PMC_DISPATCH_INFO_TABLE_ID,
    PMC_KERNEL_TOP_TABLE_ID,
    load_non_mertrics_table,
    load_pc_sampling_data,
    load_table_data,
    nullify_unevaluated_metric_values,
)
from utils.utils_common import is_only_pc_sampling

PC_SAMPLING_WORKLOAD = "tests/workloads/vcopy_pc_sampling_only/MI350"
# The capture-host paths the fixture's instruction comments name.
VCOPY_SOURCE = "/app/projects/rocprofiler-compute/sample/vcopy.cpp"
HIP_RUNTIME_SOURCE = (
    "/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/include/hip/"
    "amd_detail/amd_hip_runtime.h"
)

PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_"
INST_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_"


@pytest.fixture(autouse=True)
def reset_wave_size_clamp_warning():
    """The capped-percentage warning fires once per process, so reset it."""
    pc_sampling_analysis.WAVE_SIZE_CLAMP_WARNED = False


HOST_TRAP_DISPLAY_COLUMNS = [
    "Kernel_Name",
    "count",
    "active_thread_percent",
]
STOCHASTIC_DISPLAY_COLUMNS = [
    "Kernel_Name",
    "count",
    "active_thread_percent",
    "issue_count",
    "stall_count",
    "wave_occupancy_percent",
    "stall_reason",
]


# ── Helpers for building synthetic JSON / records ────────────


def make_record(
    code_object_id: int,
    offset: int,
    inst_index: int,
    dispatch_id: int,
    wave_issued: bool = True,
    stall_reason: str | None = None,
    inst_type: str | None = None,
    exec_mask: int | None = None,
    wave_cnt: int | None = None,
    snapshot_fields: dict | None = None,
) -> dict:
    snapshot = dict(snapshot_fields or {})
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
    exec_mask: int | None = None,
    wave_cnt: int | None = None,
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
        "formatted_kernel_name": formatted_kernel_name,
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
    stochastic: list | None = None,
    host_trap: list | None = None,
    instructions: list | None = None,
    comments: list | None = None,
    kernel_symbols: list | None = None,
    kernel_dispatch: list | None = None,
    agents: list | None = None,
    code_objects: list | None = None,
    pid: int | None = 42,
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


def make_instruction_line_record(
    total_count: int,
    issue_count: int | None,
    stall_reasons: dict[str, int],
    active_thread_percent: float | None,
    wave_occupancy_percent: float | None,
) -> pc_sampling_analysis.InstructionLineRecord:
    """Build one aggregated instruction line with the given counts."""
    return pc_sampling_analysis.InstructionLineRecord(
        code_object_offset=0x10,
        kernel_name="k",
        instruction="v_mov",
        source="/s/a.cpp:1",
        total_count=total_count,
        issue_count=issue_count,
        stall_count=None if issue_count is None else total_count - issue_count,
        stall_reasons=stall_reasons,
        inst_types={},
        active_thread_percent=active_thread_percent,
        wave_occupancy_percent=wave_occupancy_percent,
    )


def write_results_json(path: Path, **kwargs) -> Path:
    """Write a results json wrapping a single tool record built from kwargs."""
    path.write_text(json.dumps({"rocprofiler-sdk-tool": [make_tool_data(**kwargs)]}))
    return path


def sample_tool_data_kwargs() -> dict:
    """Minimal populated tool-data kwargs with one kernel and one sample."""
    return {
        "stochastic": [make_record(5, 0x10, 0, dispatch_id=0, wave_issued=True)],
        "instructions": ["v_mov"],
        "comments": ["/s/a.cpp:1"],
        "kernel_symbols": [make_kernel_symbol(100, 5, "vecCopy")],
        "kernel_dispatch": [make_dispatch(0, 100)],
    }


def make_display_row_tool_data(
    method: str,
    code_object_id: int,
    kernel_name: str,
    instruction: str | None,
    source_line: str,
    pid: int,
    offset: int = 0x10,
    sample_count: int = 1,
) -> dict:
    """Build one process-scoped display row from caller-controlled metadata."""
    inst_index = 1 if instruction is None else 0
    instructions = ["unused"] if instruction is None else [instruction]
    comments = (
        ["/src/unused.cpp:0", source_line] if instruction is None else [source_line]
    )
    if method == "host_trap":
        samples = [
            make_host_trap_record(code_object_id, offset, inst_index, dispatch_id=0)
            for _ in range(sample_count)
        ]
    else:
        samples = [
            make_record(code_object_id, offset, inst_index, dispatch_id=0)
            for _ in range(sample_count)
        ]

    return make_tool_data(
        **{method: samples},
        instructions=instructions,
        comments=comments,
        kernel_symbols=[make_kernel_symbol(100, code_object_id, kernel_name)],
        kernel_dispatch=[make_dispatch(0, 100)],
        code_objects=[make_code_object(code_object_id)],
        pid=pid,
    )


def make_pc_sampling_workload(kernel_name: str = "vecCopy") -> schema.Workload:
    """Build a workload that selects *kernel_name* from the kernel-top table."""
    return schema.Workload(
        filter_kernel_ids=[0],
        dfs={PMC_KERNEL_TOP_TABLE_ID: pd.DataFrame({"Kernel_Name": [kernel_name]})},
    )


def make_multiprocess_dispatch_tool_data() -> list[dict]:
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


# ═══════════════════════════════════════════════════════════════
# is_only_pc_sampling
# ═══════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "filter_blocks, expected",
    [
        ([], False),
        (["21"], True),
        (["pc_sampling"], True),
        (["21", "pc_sampling"], True),
        (["21", "2"], False),
        (["2"], False),
    ],
)
def test_is_only_pc_sampling(filter_blocks: list[str], expected: bool) -> None:
    """True only when every requested block is PC sampling (21 / pc_sampling)."""
    assert is_only_pc_sampling(filter_blocks) is expected


@pytest.mark.parametrize(
    "filter_blocks, expected",
    [
        ([], False),
        (["21"], True),
        (["pc_sampling"], True),
        (["21", "pc_sampling"], True),
        (["21", "2"], True),
        (["2"], False),
    ],
)
def test_pc_sampling_collected(
    filter_blocks: list[str], expected: bool, tmp_path: Path
) -> None:
    """True when any collected block is PC sampling, including mixed runs."""
    instance = make_db_analysis(str(tmp_path))
    instance._profiling_config = {"filter_blocks": filter_blocks}
    assert instance.pc_sampling_collected() is expected


# ═══════════════════════════════════════════════════════════════
# detect_pc_sampling_method
# ═══════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "stochastic, host_trap, expected",
    [
        (None, None, None),
        ([make_record(1, 0x10, 0, dispatch_id=0)], None, "stochastic"),
        (None, [make_record(1, 0x10, 0, dispatch_id=0)], "host_trap"),
        (
            [make_record(1, 0x10, 0, dispatch_id=0)],
            [make_record(1, 0x10, 0, dispatch_id=0)],
            "stochastic",
        ),
    ],
)
def test_detect_pc_sampling_method(
    stochastic: list | None,
    host_trap: list | None,
    expected: str | None,
) -> None:
    """Detection prioritizes stochastic and returns None when no samples exist."""
    tool_data = make_tool_data(stochastic=stochastic, host_trap=host_trap)
    assert detect_pc_sampling_method(tool_data) == expected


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


def test_when_record_has_inst_type__loaded_inst_type_has_no_sdk_prefix() -> None:
    """The SDK enum prefix is removed, so inst_type reads VALU, FLAT, NO_INST."""
    record = make_record(5, 0x10, 0, dispatch_id=0, inst_type=f"{INST_PREFIX}VALU")
    df = load_pc_sample_records(make_tool_data(stochastic=[record]))
    assert df.iloc[0]["inst_type"] == "VALU"


def test_when_wave_did_not_issue__loaded_stall_reason_has_no_sdk_prefix() -> None:
    """The SDK enum prefix is removed, so stall_reason reads WAITCNT, OTHER_WAIT."""
    record = make_record(
        5, 0x10, 0, dispatch_id=0, wave_issued=False, stall_reason=f"{PREFIX}WAITCNT"
    )
    df = load_pc_sample_records(make_tool_data(stochastic=[record]))
    assert df.iloc[0]["stall_reason"] == "WAITCNT"


def test_when_record_has_no_inst_type__loaded_inst_type_is_none() -> None:
    """A missing inst_type stays None instead of failing on the prefix."""
    record = make_record(5, 0x10, 0, dispatch_id=0)
    df = load_pc_sample_records(make_tool_data(stochastic=[record]))
    assert df.iloc[0]["inst_type"] is None


@pytest.mark.parametrize(
    "pipe", ["valu", "matrix", "lds", "scalar", "vmem_tex", "flat", "misc"]
)
def test_when_record_has_arbiter_state__loaded_issue_and_stall_are_the_flags(
    pipe: str,
) -> None:
    """Each pipe's arbiter issue and stall bits load as issue_<pipe>/stall_<pipe>."""
    record = make_record(
        5,
        0x10,
        0,
        dispatch_id=0,
        snapshot_fields={f"arb_state_issue_{pipe}": 1, f"arb_state_stall_{pipe}": 0},
    )
    df = load_pc_sample_records(make_tool_data(stochastic=[record]))
    assert df[f"issue_{pipe}"].tolist() == [True]
    assert df[f"stall_{pipe}"].tolist() == [False]


def test_when_record_has_dual_issue_valu__loaded_dual_issue_valu_is_the_flag() -> None:
    """The dual-issue bit of the snapshot loads as dual_issue_valu."""
    record = make_record(
        5, 0x10, 0, dispatch_id=0, snapshot_fields={"dual_issue_valu": 1}
    )
    df = load_pc_sample_records(make_tool_data(stochastic=[record]))
    assert df["dual_issue_valu"].tolist() == [True]


def test_when_record_has_wave_issued_as_integer__loaded_wave_issued_is_boolean() -> (
    None
):
    """The SDK writes wave_issued as 0 or 1, but the column holds booleans."""
    issued = make_record(5, 0x10, 0, dispatch_id=0, wave_issued=1)
    not_issued = make_record(5, 0x20, 1, dispatch_id=0, wave_issued=0)
    df = load_pc_sample_records(make_tool_data(stochastic=[issued, not_issued]))
    assert df["wave_issued"].tolist() == [True, False]
    assert df["wave_issued"].dtype == "boolean"


def test_when_record_is_host_trap__loaded_arbiter_state_is_missing() -> None:
    """A host-trap sample has no snapshot, so its flags stay missing, not False."""
    record = make_host_trap_record(5, 0x10, 0, dispatch_id=0)
    df = load_pc_sample_records(make_tool_data(host_trap=[record]))
    assert df["issue_valu"].dtype == "boolean"
    assert df["issue_valu"].isna().all()
    assert df["wave_issued"].isna().all()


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
# aggregate_pc_sample_records
# ═══════════════════════════════════════════════════════════════


def test_aggregate_empty_records_returns_columns() -> None:
    """Aggregating an empty record df returns the expected (empty) columns."""
    empty = load_pc_sample_records(make_tool_data())
    result = aggregate_pc_sample_records(
        empty, group_by=["code_object_id", "code_object_offset"], sys_info={}
    )
    assert result.empty
    for column in ("count", "issue_count", "stall_count", "stall_reason"):
        assert column in result.columns
    # kernel_id / inst_index are carried since they are not group keys.
    assert "kernel_id" in result.columns
    assert "inst_index" in result.columns


def test_aggregate_counts_issued_and_stalled() -> None:
    """A mix of issued and stalled samples produces the documented counts."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    wave_issued=True,
                    stall_reason=f"{PREFIX}OTHER_WAIT",
                ),
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=1,
                    wave_issued=False,
                    stall_reason=f"{PREFIX}WAITCNT",
                ),
            ]
        )
    )
    result = aggregate_pc_sample_records(
        records, group_by=["code_object_id", "code_object_offset"], sys_info={}
    )
    row = result.iloc[0]
    assert row["count"] == 2
    assert row["issue_count"] == 1
    assert row["stall_count"] == 1
    assert row["stall_reason"] == {"WAITCNT": 1}


def test_aggregate_host_trap_counts_are_none() -> None:
    """Without wave_issued info, issued/stalled counts and reasons are None."""
    records = load_pc_sample_records(
        make_tool_data(host_trap=[make_host_trap_record(1, 0x10, 0, dispatch_id=0)])
    )
    result = aggregate_pc_sample_records(
        records, group_by=["code_object_id", "code_object_offset"], sys_info={}
    )
    row = result.iloc[0]
    assert row["count"] == 1
    assert row["issue_count"] is None
    assert row["stall_count"] is None
    assert row["stall_reason"] is None


def test_aggregate_unknown_stall_key_dropped() -> None:
    """A stall reason outside the canonical key set is dropped."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    wave_issued=False,
                    stall_reason=f"{PREFIX}NOT_A_REAL_KEY",
                )
            ]
        )
    )
    result = aggregate_pc_sample_records(
        records, group_by=["code_object_id", "code_object_offset"], sys_info={}
    )
    assert result.iloc[0]["stall_reason"] == {}


def test_aggregate_group_by_kernel_id_separates_shared_code_object() -> None:
    """Grouping by kernel_id keeps two kernels in one code object distinct."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(5, 0x10, 0, dispatch_id=0),
                make_record(5, 0x20, 1, dispatch_id=1),
            ],
            kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 101)],
        )
    )
    result = aggregate_pc_sample_records(
        records,
        group_by=["code_object_id", "code_object_offset", "kernel_id"],
        sys_info={},
    )
    assert len(result) == 2
    assert set(result["kernel_id"]) == {100, 101}


def test_aggregate_active_threads_reports_full_wave_for_all_ones_mask() -> None:
    """A fully-active wave64 reports 100 percent, the physical upper bound."""
    all_ones_wave64 = 2**64 - 1
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    exec_mask=all_ones_wave64,
                    wave_cnt=8,
                )
            ]
        )
    )

    result = aggregate_pc_sample_records(
        records,
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
    )

    assert bin(all_ones_wave64).count("1") == 64
    assert result.iloc[0]["active_thread_percent"] == 100.0


def test_aggregate_wave_means_include_every_sample_regardless_of_issue_state() -> None:
    """Wave measurements are independent of issue, stall, and instruction state."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    wave_issued=True,
                    inst_type=f"{INST_PREFIX}VALU",
                    exec_mask=0b1,
                    wave_cnt=2,
                ),
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    wave_issued=False,
                    stall_reason=f"{PREFIX}WAITCNT",
                    inst_type=f"{INST_PREFIX}VALU",
                    exec_mask=0b11,
                    wave_cnt=7,
                ),
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    wave_issued=True,
                    inst_type=f"{INST_PREFIX}NO_INST",
                    exec_mask=0b11111111,
                    wave_cnt=20,
                ),
            ]
        )
    )

    aggregated = aggregate_pc_sample_records(
        records,
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
    )
    row = aggregated.iloc[0]

    assert row["active_thread_percent"] == pytest.approx((11 / 3) / 64 * 100), (
        "active_thread_percent must include all samples; filtering by "
        "wave_issued, stall_reason, or inst_type is wrong"
    )
    assert row["wave_occupancy_percent"] == pytest.approx((29 / 3) / 32 * 100), (
        "wave_occupancy_percent must include all samples; filtering by "
        "wave_issued, stall_reason, or inst_type is wrong"
    )


@pytest.mark.parametrize(
    (
        "method",
        "exec_mask",
        "wave_cnt",
        "expected_active_thread_percent",
        "expected_wave_occupancy_percent",
    ),
    [
        pytest.param("host_trap", 0b1111, None, 6.25, None, id="host-mask-only"),
        pytest.param("stochastic", 0b11, 8, 3.125, 25.0, id="stochastic-both"),
        pytest.param("stochastic", None, None, None, None, id="stochastic-neither"),
    ],
)
def test_aggregate_wave_measurements_follow_field_presence_not_method(
    method: str,
    exec_mask: int | None,
    wave_cnt: int | None,
    expected_active_thread_percent: float | None,
    expected_wave_occupancy_percent: float | None,
) -> None:
    """Each sample contributes the measurements it carries, for either method."""
    if method == "host_trap":
        sample = make_host_trap_record(
            1,
            0x10,
            0,
            dispatch_id=0,
            exec_mask=exec_mask,
            wave_cnt=wave_cnt,
        )
    else:
        sample = make_record(
            1,
            0x10,
            0,
            dispatch_id=0,
            exec_mask=exec_mask,
            wave_cnt=wave_cnt,
        )
    tool_data = make_tool_data(**{method: [sample]})
    records = load_pc_sample_records(tool_data)

    aggregated = aggregate_pc_sample_records(
        records,
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
    )
    row = aggregated.iloc[0]

    if expected_active_thread_percent is None:
        assert pd.isna(row["active_thread_percent"])
    else:
        assert row["active_thread_percent"] == expected_active_thread_percent
    if expected_wave_occupancy_percent is None:
        assert pd.isna(row["wave_occupancy_percent"])
    else:
        assert row["wave_occupancy_percent"] == expected_wave_occupancy_percent


def test_aggregate_wave_measurements_exclude_missing_fields_independently() -> None:
    """Missing one field never prevents the other field from contributing."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(1, 0x10, 0, dispatch_id=0, exec_mask=0b1),
                make_record(1, 0x10, 0, dispatch_id=0, wave_cnt=16),
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    exec_mask=0b111,
                    wave_cnt=8,
                ),
            ]
        )
    )

    aggregated = aggregate_pc_sample_records(
        records,
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
    )
    row = aggregated.iloc[0]

    assert row["active_thread_percent"] == 3.125, (
        "exec_mask mean must use exactly the samples carrying exec_mask"
    )
    assert row["wave_occupancy_percent"] == 37.5, (
        "wave_cnt mean must use exactly the samples carrying wave_cnt"
    )


def test_aggregate_instruction_lines_sums_counts_and_weights_percentages() -> None:
    """Counts are summed, and each percentage is weighted by sample count.

    An instruction line without a percentage adds no weight, and a count that
    no instruction line has stays unknown.
    """
    totals = aggregate_instruction_lines([
        make_instruction_line_record(3, 1, {"WAITCNT": 2}, None, 50.0),
        make_instruction_line_record(5, 4, {"NONE": 1}, 80.0, 10.0),
    ])
    host_trap_totals = aggregate_instruction_lines([
        make_instruction_line_record(2, None, {}, 50.0, None)
    ])

    assert totals == pc_sampling_analysis.SampleCountsRecord(
        total_count=8,
        issue_count=5,
        stall_count=3,
        stall_reasons={"WAITCNT": 2, "NONE": 1},
        active_thread_percent=80.0,
        wave_occupancy_percent=(50.0 * 3 + 10.0 * 5) / 8,
    )
    assert (host_trap_totals.issue_count, host_trap_totals.stall_count) == (None, None)
    assert host_trap_totals.wave_occupancy_percent is None


def test_aggregate_wave_measurements_are_none_without_sys_info() -> None:
    """System information without the machine specs leaves both unknown."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    exec_mask=0b1111,
                    wave_cnt=8,
                )
            ]
        )
    )
    group_by = ["code_object_id", "code_object_offset"]

    result = aggregate_pc_sample_records(records, group_by=group_by, sys_info={})

    assert {
        "active_thread_percent",
        "wave_occupancy_percent",
    }.issubset(result.columns)
    assert pd.isna(result.iloc[0]["active_thread_percent"])
    assert pd.isna(result.iloc[0]["wave_occupancy_percent"])


@pytest.mark.parametrize(
    ("sys_info", "expected_active_thread_percent", "expected_wave_occupancy_percent"),
    [
        pytest.param(
            {"max_waves_per_cu": "32"},
            None,
            25.0,
            id="missing-wave-size",
        ),
        pytest.param(
            {"wave_size": "64"},
            6.25,
            None,
            id="missing-max-waves",
        ),
        pytest.param(
            {"wave_size": "", "max_waves_per_cu": "32"},
            None,
            25.0,
            id="blank-wave-size",
        ),
        pytest.param(
            {"wave_size": "many", "max_waves_per_cu": "32"},
            None,
            25.0,
            id="nonnumeric-wave-size",
        ),
        pytest.param(
            {"wave_size": "64", "max_waves_per_cu": ""},
            6.25,
            None,
            id="blank-max-waves",
        ),
        pytest.param(
            {"wave_size": "64", "max_waves_per_cu": "many"},
            6.25,
            None,
            id="nonnumeric-max-waves",
        ),
    ],
)
def test_aggregate_wave_measurements_require_usable_denominators(
    sys_info: dict[str, str],
    expected_active_thread_percent: float | None,
    expected_wave_occupancy_percent: float | None,
) -> None:
    """Each percentage is None unless its own denominator is usable."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(
                    1,
                    0x10,
                    0,
                    dispatch_id=0,
                    exec_mask=0b1111,
                    wave_cnt=8,
                )
            ]
        )
    )

    aggregated = aggregate_pc_sample_records(
        records,
        group_by=["code_object_id", "code_object_offset"],
        sys_info=sys_info,
    )
    row = aggregated.iloc[0]

    if expected_active_thread_percent is None:
        assert pd.isna(row["active_thread_percent"])
    else:
        assert row["active_thread_percent"] == expected_active_thread_percent
    if expected_wave_occupancy_percent is None:
        assert pd.isna(row["wave_occupancy_percent"])
    else:
        assert row["wave_occupancy_percent"] == expected_wave_occupancy_percent


def test_aggregate_caps_active_threads_at_a_full_wave() -> None:
    """A wave64 mask on a wave32 machine reports 100 percent, and warns."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(1, 0x10, 0, dispatch_id=0, exec_mask=2**64 - 1),
                make_record(1, 0x20, 1, dispatch_id=0, exec_mask=0b11),
            ]
        )
    )

    with patch("pc_sampling.pc_sampling_analysis.console_warning") as warning_mock:
        result = aggregate_pc_sample_records(
            records,
            group_by=["code_object_id", "code_object_offset"],
            sys_info={"wave_size": "32"},
        )

    by_offset = result.set_index("code_object_offset")["active_thread_percent"]
    assert by_offset[0x10] == 100.0
    assert by_offset[0x20] == 6.25
    warning_mock.assert_called_once()
    assert "capped at 100" in warning_mock.call_args.args[0]


def test_aggregate_warns_about_capping_only_once() -> None:
    """A second workload with the same mismatch does not repeat the warning."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[make_record(1, 0x10, 0, dispatch_id=0, exec_mask=2**64 - 1)]
        )
    )
    aggregate_pc_sample_records(
        records,
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "32"},
    )

    with patch("pc_sampling.pc_sampling_analysis.console_warning") as warning_mock:
        aggregate_pc_sample_records(
            records,
            group_by=["code_object_id", "code_object_offset"],
            sys_info={"wave_size": "32"},
        )

    warning_mock.assert_not_called()


def test_aggregate_caps_wave_occupancy_at_max_waves_per_cu() -> None:
    """wave_cnt exceeding max_waves_per_cu is capped at 100 percent."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[
                make_record(1, 0x10, 0, dispatch_id=0, exec_mask=0b1, wave_cnt=40),
                make_record(1, 0x20, 1, dispatch_id=0, exec_mask=0b1, wave_cnt=4),
            ]
        )
    )

    result = aggregate_pc_sample_records(
        records,
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
    )

    by_offset = result.set_index("code_object_offset")["wave_occupancy_percent"]
    assert by_offset[0x10] == 100.0
    assert by_offset[0x20] == pytest.approx(4 / 32 * 100)


def test_aggregate_does_not_warn_when_every_mask_fits() -> None:
    """A mask within the wave size stays silent."""
    records = load_pc_sample_records(
        make_tool_data(
            stochastic=[make_record(1, 0x10, 0, dispatch_id=0, exec_mask=0b11)]
        )
    )

    with patch("pc_sampling.pc_sampling_analysis.console_warning") as warning_mock:
        aggregate_pc_sample_records(
            records,
            group_by=["code_object_id", "code_object_offset"],
            sys_info={"wave_size": "64"},
        )

    warning_mock.assert_not_called()


# ═══════════════════════════════════════════════════════════════
# enrich_with_metadata
# ═══════════════════════════════════════════════════════════════


def make_aggregated_row(inst_index: int = 0, kernel_id: int = 100) -> pd.DataFrame:
    """A one-row aggregated df suitable for enrichment."""
    return pd.DataFrame([{"inst_index": inst_index, "kernel_id": kernel_id}])


def test_enrich_attach_subset_only_adds_requested_columns() -> None:
    """Only the requested attach columns are added."""
    tool_data = make_tool_data(
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
    )
    df = enrich_with_metadata(make_aggregated_row(), tool_data, attach={"instruction"})
    assert "instruction" in df.columns
    assert "source_line" not in df.columns
    assert "kernel_name" not in df.columns


def test_enrich_source_line_out_of_range_is_na() -> None:
    """An inst_index past the comment table yields the 'N/A' sentinel, not ''."""
    tool_data = make_tool_data(instructions=["v_mov"], comments=["/s/a.cpp:1"])
    df = enrich_with_metadata(
        make_aggregated_row(inst_index=5), tool_data, attach={"source_line"}
    )
    assert df.iloc[0]["source_line"] == "N/A"


def test_enrich_empty_source_line_is_na() -> None:
    """An empty comment string yields the 'N/A' sentinel, not ''."""
    tool_data = make_tool_data(instructions=["v_mov"], comments=[""])
    df = enrich_with_metadata(
        make_aggregated_row(inst_index=0), tool_data, attach={"source_line"}
    )
    assert df.iloc[0]["source_line"] == "N/A"


def test_enrich_kernel_name_unmapped_is_none() -> None:
    """A kernel_id absent from kernel_symbols maps to a None kernel_name."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
    )
    df = enrich_with_metadata(
        make_aggregated_row(kernel_id=999), tool_data, attach={"kernel_name"}
    )
    assert df.iloc[0]["kernel_name"] is None


# ═══════════════════════════════════════════════════════════════
# add_sample_weight
# ═══════════════════════════════════════════════════════════════


def load_records_with_wave_counts(*wave_counts: int | None) -> pd.DataFrame:
    """Load one stochastic sample per given wave count."""
    records = [
        make_record(5, 0x10 * index, index, dispatch_id=0, wave_cnt=wave_count)
        for index, wave_count in enumerate(wave_counts)
    ]
    return load_pc_sample_records(make_tool_data(stochastic=records))


def test_when_max_waves_per_cu_is_known__weight_is_wave_count_over_it() -> None:
    """A sample that saw 8 of 32 wave slots in use weighs 0.25."""
    records = load_records_with_wave_counts(8, 32)
    add_sample_weight(records, {"max_waves_per_cu": 32})
    assert records["weight"].tolist() == [0.25, 1.0]


def test_when_max_waves_per_cu_is_known__weight_is_a_nullable_float() -> None:
    """Float64 keeps a missing weight missing through later arithmetic."""
    records = load_records_with_wave_counts(8)
    add_sample_weight(records, {"max_waves_per_cu": 32})
    assert records["weight"].dtype == "Float64"


def test_when_max_waves_per_cu_is_a_string__it_is_read_as_a_number() -> None:
    """sysinfo.csv values can arrive as text."""
    records = load_records_with_wave_counts(8)
    add_sample_weight(records, {"max_waves_per_cu": "32"})
    assert records["weight"].tolist() == [0.25]


def test_when_weight_is_added__records_are_changed_in_place() -> None:
    """The weight is the only new column, and nothing is returned."""
    records = load_records_with_wave_counts(8)
    columns_before = list(records.columns)
    result = add_sample_weight(records, {"max_waves_per_cu": 32})
    assert result is None
    assert list(records.columns) == [*columns_before, "weight"]


@pytest.mark.parametrize(
    "sys_info", [{}, {"max_waves_per_cu": None}, {"max_waves_per_cu": "n/a"}]
)
def test_when_max_waves_per_cu_is_unknown__weights_are_missing(
    sys_info: dict,
) -> None:
    """An unknown spec leaves the weight unknown instead of failing."""
    records = load_records_with_wave_counts(8)
    add_sample_weight(records, sys_info)
    assert records["weight"].isna().all()


@pytest.mark.parametrize("max_waves_per_cu", [0, -1])
def test_when_max_waves_per_cu_is_not_positive__weights_are_missing(
    max_waves_per_cu: int,
) -> None:
    """A bad spec leaves the weight unknown instead of raising."""
    records = load_records_with_wave_counts(8)
    add_sample_weight(records, {"max_waves_per_cu": max_waves_per_cu})
    assert records["weight"].isna().all()


def test_when_wave_count_is_missing__weight_is_missing() -> None:
    """A sample without a wave count has no weight."""
    records = load_records_with_wave_counts(None, 8)
    add_sample_weight(records, {"max_waves_per_cu": 32})
    assert records["weight"].isna().tolist() == [True, False]


# ═══════════════════════════════════════════════════════════════
# add_sample_pipeline
# ═══════════════════════════════════════════════════════════════


def load_records_with_inst_types(
    *offsets_and_inst_types: tuple[int, str | None],
) -> pd.DataFrame:
    """Load one stochastic sample per (offset, instruction type name) pair."""
    records = [
        make_record(
            5,
            offset,
            index,
            dispatch_id=0,
            inst_type=None if name is None else f"{INST_PREFIX}{name}",
        )
        for index, (offset, name) in enumerate(offsets_and_inst_types)
    ]
    return load_pc_sample_records(make_tool_data(stochastic=records))


def test_when_instruction_type_is_valu__pipeline_is_valu() -> None:
    """The pipeline that runs the sampled instruction is added to each sample."""
    records = load_records_with_inst_types((0x10, "VALU"))
    add_sample_pipeline(records)
    assert records["pipeline"].tolist() == [Pipeline.VALU]


def test_when_sample_has_no_instruction__pipeline_is_taken_from_same_offset() -> None:
    """A NO_INST sample takes the pipeline of the real instruction at its offset."""
    records = load_records_with_inst_types((0x10, "NO_INST"), (0x10, "VALU"))
    add_sample_pipeline(records)
    assert records["pipeline"].tolist() == [Pipeline.VALU, Pipeline.VALU]


def test_when_no_sample_at_offset_has_instruction__pipeline_is_none() -> None:
    """An offset that only ever shows NO_INST is an internal instruction."""
    records = load_records_with_inst_types((0x10, "NO_INST"))
    add_sample_pipeline(records)
    assert records["pipeline"].tolist() == [Pipeline.NONE]


def test_when_instruction_type_is_missing__pipeline_is_missing() -> None:
    """A sample without an instruction type gets no pipeline, and no error."""
    records = load_records_with_inst_types((0x10, None), (0x20, "VALU"))
    add_sample_pipeline(records)
    assert records["pipeline"].isna().tolist() == [True, False]


def test_when_instruction_type_is_unknown__value_error_names_it() -> None:
    """A type with no pipeline stops the analysis instead of being skipped."""
    records = load_records_with_inst_types((0x10, "EXPORT"), (0x20, "VALU"))
    with pytest.raises(ValueError, match="EXPORT"):
        add_sample_pipeline(records)


def test_when_pipeline_is_added__records_are_changed_in_place() -> None:
    """The pipeline is the only new column, and nothing is returned."""
    records = load_records_with_inst_types((0x10, "VALU"))
    columns_before = list(records.columns)
    result = add_sample_pipeline(records)
    assert result is None
    assert list(records.columns) == [*columns_before, "pipeline"]


def test_when_there_are_no_records__pipeline_column_is_empty() -> None:
    """An empty frame, as a run without samples gives, passes through."""
    records = load_pc_sample_records(make_tool_data())
    add_sample_pipeline(records)
    assert records["pipeline"].empty


# ═══════════════════════════════════════════════════════════════
# add_sample_class
# ═══════════════════════════════════════════════════════════════

CDNA_PIPE_NAMES = ["valu", "matrix", "lds", "scalar", "vmem_tex", "flat", "misc"]


def make_arbiter_record(
    index: int,
    inst_type: str | None,
    issuing: tuple[str, ...] = (),
    stalled: tuple[str, ...] = (),
    stall_reason: str | None = None,
) -> dict:
    """A stochastic sample with the arbiter state of every pipe."""
    snapshot_fields = {"dual_issue_valu": 0}
    for pipe in CDNA_PIPE_NAMES:
        snapshot_fields[f"arb_state_issue_{pipe}"] = int(pipe in issuing)
        snapshot_fields[f"arb_state_stall_{pipe}"] = int(pipe in stalled)
    return make_record(
        5,
        0x10 * index,
        index,
        dispatch_id=0,
        wave_issued=False,
        stall_reason=None if stall_reason is None else f"{PREFIX}{stall_reason}",
        inst_type=None if inst_type is None else f"{INST_PREFIX}{inst_type}",
        snapshot_fields=snapshot_fields,
    )


def load_records_with_pipeline(
    stochastic: list[dict] | None = None, host_trap: list[dict] | None = None
) -> pd.DataFrame:
    """Load the given samples and add their pipeline, as the class step needs."""
    records = load_pc_sample_records(
        make_tool_data(stochastic=stochastic or [], host_trap=host_trap or [])
    )
    add_sample_pipeline(records)
    return records


def test_when_pipe_of_sample_issued_without_stall__sample_class_is_issued() -> None:
    """A sample whose pipe issued an instruction without stalling is issued."""
    records = load_records_with_pipeline(
        stochastic=[make_arbiter_record(0, "VALU", issuing=("valu",))]
    )
    add_sample_class(records)
    assert records["sample_class"].tolist() == [SampleClass.ISSUED]


def test_when_pipe_stalled_and_wave_lost_arbitration__class_is_indeterminate() -> None:
    """The stall cannot be blamed on a wave that lost arbitration."""
    records = load_records_with_pipeline(
        stochastic=[
            make_arbiter_record(
                0,
                "VALU",
                issuing=("valu",),
                stalled=("valu",),
                stall_reason="ARBITER_NOT_WIN",
            )
        ]
    )
    add_sample_class(records)
    assert records["sample_class"].tolist() == [SampleClass.INDETERMINATE]


def test_when_pipe_of_sample_did_not_issue__sample_class_is_latency() -> None:
    """Another pipe issuing does not help a sample whose own pipe did not."""
    records = load_records_with_pipeline(
        stochastic=[make_arbiter_record(0, "VALU", issuing=("scalar",))]
    )
    add_sample_class(records)
    assert records["sample_class"].tolist() == [SampleClass.LATENCY]


def test_when_sample_is_host_trap__sample_class_is_missing() -> None:
    """A host-trap sample has no arbiter state to classify."""
    records = load_records_with_pipeline(
        host_trap=[make_host_trap_record(5, 0x10, 0, dispatch_id=0)]
    )
    add_sample_class(records)
    assert records["sample_class"].isna().tolist() == [True]


def test_when_sample_has_no_arbiter_state__sample_class_is_missing() -> None:
    """A stochastic record without the arbiter fields cannot be classified."""
    record = make_record(
        5, 0x10, 0, dispatch_id=0, wave_issued=False, inst_type=f"{INST_PREFIX}VALU"
    )
    records = load_records_with_pipeline(stochastic=[record])
    add_sample_class(records)
    assert records["sample_class"].isna().tolist() == [True]


def test_when_sample_has_no_pipeline__sample_class_is_missing() -> None:
    """Without an instruction type there is no pipeline to read the state of."""
    records = load_records_with_pipeline(
        stochastic=[make_arbiter_record(0, None, issuing=("valu",))]
    )
    add_sample_class(records)
    assert records["sample_class"].isna().tolist() == [True]


def test_when_samples_are_mixed__each_sample_is_classified_on_its_own() -> None:
    """Host-trap samples stay unclassified without affecting the others."""
    records = load_records_with_pipeline(
        stochastic=[make_arbiter_record(1, "VALU", issuing=("valu",))],
        host_trap=[make_host_trap_record(5, 0x0, 0, dispatch_id=0)],
    )
    add_sample_class(records)
    classes = records.sort_values("code_object_offset")["sample_class"]
    assert classes.isna().tolist() == [True, False]
    assert classes.iloc[1] == SampleClass.ISSUED


def test_when_class_is_added__records_are_changed_in_place() -> None:
    """The class is the only new column, and nothing is returned."""
    records = load_records_with_pipeline(
        stochastic=[make_arbiter_record(0, "VALU", issuing=("valu",))]
    )
    columns_before = list(records.columns)
    result = add_sample_class(records)
    assert result is None
    assert list(records.columns) == [*columns_before, "sample_class"]


def test_when_there_are_no_records__sample_class_column_is_empty() -> None:
    """An empty frame, as a run without samples gives, passes through."""
    records = load_records_with_pipeline()
    add_sample_class(records)
    assert records["sample_class"].empty


# ═══════════════════════════════════════════════════════════════
# load_aggregated_pc_sampling
# ═══════════════════════════════════════════════════════════════


def test_load_aggregated_pc_sampling_happy_path() -> None:
    """The helper loads, aggregates, enriches and returns the code-object tree."""
    tool_data = make_tool_data(
        stochastic=[make_record(5, 0x10, 0, dispatch_id=0, wave_issued=True)],
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
        code_objects=[make_code_object(5)],
    )
    line = load_aggregated_pc_sampling(tool_data, {})[0].instruction_lines[0]
    assert line.total_count == 1
    assert line.instruction == "v_mov"
    assert line.source == "/s/a.cpp:1"
    assert line.kernel_name == "vecCopy"


@pytest.mark.parametrize("method", ["host_trap", "stochastic"])
def test_wave_measurements_reach_both_the_terminal_frame_and_the_database(
    method: str,
) -> None:
    """Both surfaces derive the same values from the same machine specs."""
    if method == "host_trap":
        sample = make_host_trap_record(
            5,
            0x10,
            0,
            dispatch_id=0,
            exec_mask=0b1111,
            wave_cnt=8,
        )
    else:
        sample = make_record(
            5,
            0x10,
            0,
            dispatch_id=0,
            exec_mask=0b1111,
            wave_cnt=8,
        )
    tool_data = make_tool_data(
        **{method: [sample]},
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
        code_objects=[make_code_object(5)],
    )

    sys_info = {"wave_size": "64", "max_waves_per_cu": "32"}
    workload = schema.Workload(sys_info=pd.DataFrame([sys_info]))

    display_frame = load_pc_sampling_data(workload, [tool_data])
    assert display_frame.iloc[0]["active_thread_percent"] == 6.25
    if method == "stochastic":
        assert display_frame.iloc[0]["wave_occupancy_percent"] == 25.0

    line = load_aggregated_pc_sampling(tool_data, sys_info)[0].instruction_lines[0]
    assert line.active_thread_percent == 6.25
    assert line.wave_occupancy_percent == 25.0


# ═══════════════════════════════════════════════════════════════
# load_pc_sampling_data
# ═══════════════════════════════════════════════════════════════


def setup_pc_sampling_data(
    method: str = "host_trap",
) -> dict:
    """Build tool data for filtered PC sampling tests.

    vecCopy (kernel_id 100) and vecAdd (kernel_id 101) share code object 5,
    so kernels are distinguished only by kernel_id via dispatch attribution.
    """
    samples = [
        make_record(5, 0x10, 0, dispatch_id=0),
        make_record(
            5,
            0x20,
            1,
            dispatch_id=1,
            wave_issued=False,
            stall_reason=f"{PREFIX}WAITCNT",
        ),
        make_record(5, 0x30, 2, dispatch_id=2),
    ]

    key = "host_trap" if method == "host_trap" else "stochastic"
    kwargs = {key: samples}
    return make_tool_data(
        instructions=["v_mov_b32", "s_waitcnt", "v_add_f32"],
        comments=[
            "/src/vcopy.cpp:42",
            "/src/vcopy.cpp:43",
            "/src/vadd.cpp:30",
        ],
        kernel_symbols=[
            make_kernel_symbol(100, 5, "vecCopy"),
            make_kernel_symbol(101, 5, "vecAdd"),
        ],
        kernel_dispatch=[
            make_dispatch(0, 100),
            make_dispatch(1, 100),
            make_dispatch(2, 101),
        ],
        **kwargs,
    )


@pytest.mark.parametrize("method", ["host_trap", "stochastic"])
def test_load_pc_sampling_data_filtered_schema_and_sort(method: str) -> None:
    """Column projection follows method; the kernel's rows combine into one."""
    expected_columns = (
        HOST_TRAP_DISPLAY_COLUMNS
        if method == "host_trap"
        else STOCHASTIC_DISPLAY_COLUMNS
    )
    tool_data = setup_pc_sampling_data(method=method)
    df = load_pc_sampling_data(make_pc_sampling_workload(), [tool_data])
    assert list(df.columns) == expected_columns
    assert df["Kernel_Name"].tolist() == ["vecCopy"]
    assert df["count"].tolist() == [2]


@pytest.mark.parametrize("num_rows, expected_rows", [(1, 1), (0, 2), (None, 2)])
def test_load_pc_sampling_data_num_rows_limit(
    num_rows: int | None,
    expected_rows: int,
) -> None:
    """num_rows caps the kernel rows after sorting; 0 or None keeps every row."""
    df = load_pc_sampling_data(
        schema.Workload(),
        [setup_pc_sampling_data()],
        num_rows=num_rows,
    )
    assert len(df) == expected_rows


def make_pc_sampling_guard_data(
    instructions: list | None,
    comments: list | None,
    indices: tuple[int, int] = (0, 1),
) -> dict:
    """Build tool data with caller-controlled instruction/comment tables."""
    samples = [
        make_record(5, 0x10, indices[0], dispatch_id=0),
        make_record(5, 0x20, indices[1], dispatch_id=1),
    ]
    return make_tool_data(
        host_trap=samples,
        instructions=instructions,
        comments=comments,
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 100)],
    )


@pytest.mark.parametrize(
    "instructions, comments, indices",
    [
        pytest.param(
            ["v_mov"],
            ["/s/a.cpp:1", "/s/a.cpp:2"],
            (0, 1),
            id="instructions_short",
        ),
        pytest.param(
            ["v_mov", "v_add"],
            ["/s/a.cpp:1"],
            (0, 1),
            id="comments_short",
        ),
        pytest.param(
            ["v_mov"],
            ["/s/a.cpp:1", "/s/a.cpp:2", "/s/a.cpp:3", "/s/a.cpp:4", "/s/a.cpp:5"],
            (3, 4),
            id="instructions_all_out_of_range",
        ),
    ],
)
def test_load_pc_sampling_data_filtered_out_of_range_index_guards(
    instructions: list | None,
    comments: list | None,
    indices: tuple[int, int],
) -> None:
    """An inst_index past a string table still counts toward its kernel row."""
    tool_data = make_pc_sampling_guard_data(instructions, comments, indices)
    df = load_pc_sampling_data(make_pc_sampling_workload(), [tool_data])
    assert df["count"].tolist() == [2]


@pytest.mark.parametrize(
    "instructions, comments",
    [
        pytest.param(None, ["/s/a.cpp:1", "/s/a.cpp:2"], id="empty_instructions"),
        pytest.param(["v_mov", "v_add"], None, id="empty_comments"),
    ],
)
def test_load_pc_sampling_data_filtered_empty_string_table_keeps_the_kernel(
    instructions: list | None,
    comments: list | None,
) -> None:
    """Count a kernel's samples even when an instruction or comment table is empty."""
    tool_data = make_pc_sampling_guard_data(instructions, comments)
    with patch("utils.parser.console_warning") as console_warning_mock:
        df = load_pc_sampling_data(make_pc_sampling_workload(), [tool_data])
    assert df["Kernel_Name"].tolist() == ["vecCopy"]
    assert df["count"].tolist() == [2]
    console_warning_mock.assert_not_called()


def test_load_pc_sampling_data_filtered_multi_dispatch_groupby() -> None:
    """Two dispatch IDs at one (code_object_id, offset) collapse to a summed row."""
    samples = [
        make_record(
            5,
            0x10,
            0,
            dispatch_id=0,
            wave_issued=False,
            stall_reason=f"{PREFIX}WAITCNT",
        ),
        make_record(
            5,
            0x10,
            1,
            dispatch_id=1,
            wave_issued=False,
            stall_reason=f"{PREFIX}ALU_DEPENDENCY",
        ),
    ]
    tool_data = make_tool_data(
        stochastic=samples,
        instructions=["v_mov", "v_add"],
        comments=["/s/a.cpp:1", "/s/a.cpp:2"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 100)],
    )
    df = load_pc_sampling_data(make_pc_sampling_workload(), [tool_data])
    assert len(df) == 1
    row = df.iloc[0]
    assert row["count"] == 2
    assert row["stall_count"] == 2
    assert row["issue_count"] == 0
    assert {reason for reason, _ in row["stall_reason"]} == {
        "WAITCNT",
        "ALU_DEPENDENCY",
    }


def test_load_pc_sampling_data_filtered_kernel_not_found() -> None:
    """
    Return an empty DataFrame when the requested kernel name
    is absent from the kernel symbols.
    """
    tool_data = setup_pc_sampling_data()
    df = load_pc_sampling_data(make_pc_sampling_workload("nonexistent"), [tool_data])
    assert df.empty


def test_load_pc_sampling_data_no_tool_data() -> None:
    """Return an empty DataFrame when no parsed tool data is provided."""
    df = load_pc_sampling_data(schema.Workload(), [])
    assert df.empty


@pytest.mark.parametrize("method", ["host_trap", "stochastic"])
def test_load_pc_sampling_data_combines_code_objects_within_one_record(
    method: str,
) -> None:
    """Two code objects under one kernel name combine into one kernel row."""
    if method == "host_trap":
        samples = [
            make_host_trap_record(5, 0x10, 0, dispatch_id=0),
            make_host_trap_record(5, 0x10, 0, dispatch_id=0),
            make_host_trap_record(7, 0x10, 0, dispatch_id=1),
            make_host_trap_record(7, 0x10, 0, dispatch_id=1),
        ]
    else:
        samples = [
            make_record(5, 0x10, 0, dispatch_id=0, wave_issued=True),
            make_record(
                5,
                0x10,
                0,
                dispatch_id=0,
                wave_issued=False,
                stall_reason=f"{PREFIX}WAITCNT",
            ),
            make_record(
                7,
                0x10,
                0,
                dispatch_id=1,
                wave_issued=False,
                stall_reason=f"{PREFIX}ALU_DEPENDENCY",
            ),
            make_record(
                7,
                0x10,
                0,
                dispatch_id=1,
                wave_issued=False,
                stall_reason=f"{PREFIX}WAITCNT",
            ),
        ]
    tool_data = make_tool_data(
        **{method: samples},
        instructions=["v_mov"],
        comments=["/src/shared.cpp:10"],
        kernel_symbols=[
            make_kernel_symbol(100, 5, "sharedKernel"),
            make_kernel_symbol(101, 7, "sharedKernel"),
        ],
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 101)],
    )

    df = load_pc_sampling_data(schema.Workload(), [tool_data])

    expected_columns = (
        HOST_TRAP_DISPLAY_COLUMNS
        if method == "host_trap"
        else STOCHASTIC_DISPLAY_COLUMNS
    )
    assert list(df.columns) == expected_columns
    assert list(df["Kernel_Name"]) == ["sharedKernel"]
    assert list(df["count"]) == [4]
    if method == "stochastic":
        assert list(df["issue_count"]) == [1]
        assert list(df["stall_count"]) == [3]
        assert list(df["stall_reason"]) == [[("WAITCNT", 2), ("ALU_DEPENDENCY", 1)]]


@pytest.mark.parametrize("method", ["stochastic", "host_trap"])
def test_load_pc_sampling_data_no_filter_schema_parity(method: str) -> None:
    """No-filter has the same columns as the single-kernel view, with more rows."""
    samples = [
        make_record(5, 0x10, 0, dispatch_id=0),
        make_record(5, 0x10, 0, dispatch_id=0),
        make_record(5, 0x20, 1, dispatch_id=1),
    ]
    # vecCopy (kernel 100) and vecAdd (kernel 101) share code object 5 at distinct
    # offsets, so each row's kernel resolves via dispatch correlation.
    tool_data = make_tool_data(
        instructions=["v_mov_b32 v0 v1", "s_waitcnt vmcnt(0)"],
        comments=["/src/vcopy.cpp:42", "/src/vadd.cpp:99"],
        kernel_symbols=[
            make_kernel_symbol(100, 5, "vecCopy"),
            make_kernel_symbol(101, 5, "vecAdd"),
        ],
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 101)],
        **{method: samples},
    )
    kernel_top_df = pd.DataFrame({"Kernel_Name": ["vecCopy", "vecAdd"]})
    no_filter = load_pc_sampling_data(
        schema.Workload(),
        [tool_data],
    )
    # Index 1 selects the second kernel-top row, not the first.
    single = load_pc_sampling_data(
        schema.Workload(
            filter_kernel_ids=[1], dfs={PMC_KERNEL_TOP_TABLE_ID: kernel_top_df}
        ),
        [tool_data],
    )
    assert list(no_filter.columns) == list(single.columns)
    assert "Kernel_Name" in no_filter.columns
    assert set(no_filter["Kernel_Name"]) == {"vecCopy", "vecAdd"}
    assert set(single["Kernel_Name"]) == {"vecAdd"}
    assert len(no_filter) > len(single)
    counts_by_kernel = dict(zip(no_filter["Kernel_Name"], no_filter["count"]))
    assert counts_by_kernel == {"vecCopy": 2, "vecAdd": 1}


def test_load_pc_sampling_data_multiple_kernels_error() -> None:
    """Return an empty DataFrame and log an error when >1 kernel ID is filtered."""
    tool_data = make_tool_data(stochastic=[make_record(100, 0x10, 0, dispatch_id=0)])
    workload = schema.Workload(filter_kernel_ids=[0, 1])
    with patch("utils.parser.console_error"):
        df = load_pc_sampling_data(workload, [tool_data])
    assert df.empty


def test_load_pc_sampling_data_single_kernel_valid() -> None:
    """Return per-kernel data when exactly one valid kernel ID is filtered."""
    tool_data = make_tool_data(
        stochastic=[make_record(100, 0x10, 0, dispatch_id=0)],
        instructions=["v_mov_b32"],
        comments=["/src/vcopy.cpp:42"],
        kernel_symbols=[make_kernel_symbol(100, 100, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
    )
    workload = schema.Workload(
        filter_kernel_ids=[0],
        dfs={PMC_KERNEL_TOP_TABLE_ID: pd.DataFrame({"Kernel_Name": ["vecCopy"]})},
    )
    df = load_pc_sampling_data(workload, [tool_data])
    assert not df.empty


def test_load_pc_sampling_data_single_kernel_out_of_bounds() -> None:
    """Return an empty DataFrame when the filtered kernel ID exceeds kernel-top."""
    tool_data = make_tool_data(
        stochastic=[make_record(100, 0x10, 0, dispatch_id=0)],
        kernel_symbols=[make_kernel_symbol(100, 100, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
    )
    workload = schema.Workload(
        filter_kernel_ids=[99],
        dfs={
            PMC_KERNEL_TOP_TABLE_ID: pd.DataFrame({
                "Kernel_Name": ["vecCopy", "vecAdd"]
            })
        },
    )
    df = load_pc_sampling_data(workload, [tool_data])
    assert df.empty


def test_load_pc_sampling_data_method_not_detected() -> None:
    """Return an empty DataFrame when neither pc_sample array is populated."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(100, 100, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
    )
    workload = schema.Workload(
        filter_kernel_ids=[0],
        dfs={PMC_KERNEL_TOP_TABLE_ID: pd.DataFrame({"Kernel_Name": ["vecCopy"]})},
    )
    df = load_pc_sampling_data(workload, [tool_data])
    assert df.empty


def test_load_pc_sampling_data_detects_method_after_empty_record() -> None:
    """A zero-sample first process does not hide later sampled processes."""
    empty_tool_data = make_tool_data(
        kernel_dispatch=[make_dispatch(0, 100)],
        pid=101,
    )
    sampled_tool_data = make_tool_data(
        stochastic=[make_record(5, 0x10, 0, dispatch_id=0)],
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
        code_objects=[make_code_object(5)],
        pid=202,
    )

    expected = load_pc_sampling_data(
        schema.Workload(),
        [sampled_tool_data],
    )
    actual = load_pc_sampling_data(
        schema.Workload(),
        [empty_tool_data, sampled_tool_data],
    )

    pd.testing.assert_frame_equal(actual, expected)


def test_load_pc_sampling_data_rejects_conflicting_methods() -> None:
    """Records from one invocation must not mix PC sampling methods."""
    host_trap_tool_data = setup_pc_sampling_data(method="host_trap")
    stochastic_tool_data = setup_pc_sampling_data(method="stochastic")

    with patch("utils.parser.console_error") as console_error_mock:
        df = load_pc_sampling_data(
            schema.Workload(),
            [host_trap_tool_data, stochastic_tool_data],
        )

    assert df.empty
    console_error_mock.assert_called_once()
    assert "conflicting" in console_error_mock.call_args.args[0]
    assert console_error_mock.call_args.kwargs == {"exit": False}


@pytest.mark.parametrize(
    "populated, expected_column_count",
    [
        ("host_trap", 3),  # host_trap-only is detected
        ("both", 7),  # stochastic wins when both arrays are populated
    ],
)
def test_load_pc_sampling_data_method_detection(
    populated: str,
    expected_column_count: int,
) -> None:
    """Single-kernel method detection: host_trap-only and stochastic-priority."""
    kwargs = {"host_trap": [make_record(5, 0x10, 0, dispatch_id=0)]}
    if populated == "both":
        kwargs["stochastic"] = [make_record(5, 0x10, 0, dispatch_id=0)]
    tool_data = make_tool_data(
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
        **kwargs,
    )
    workload = schema.Workload(
        filter_kernel_ids=[0],
        dfs={PMC_KERNEL_TOP_TABLE_ID: pd.DataFrame({"Kernel_Name": ["vecCopy"]})},
    )
    df = load_pc_sampling_data(workload, [tool_data])
    assert len(df.columns) == expected_column_count


def test_load_pc_sampling_data_no_filter_instruction_out_of_range() -> None:
    """No-filter: an inst_index past the instruction table still counts."""
    tool_data = make_tool_data(
        stochastic=[make_record(5, 0x10, 1, dispatch_id=0)],
        instructions=["v_mov"],  # len 1; inst_index 1 is out of range
        comments=["/s/a.cpp:1", "/s/a.cpp:2"],  # len 2; inst_index 1 in range
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
    )
    df = load_pc_sampling_data(schema.Workload(), [tool_data])
    assert df["count"].tolist() == [1]


def test_load_pc_sampling_data_merges_rows_by_kernel_name() -> None:
    """Merge rows that share a kernel name, even when their instructions or source
    lines differ."""
    tool_data_records = [
        make_display_row_tool_data(
            "host_trap",
            code_object_id=5,
            kernel_name="sharedKernel",
            instruction="v_add",
            source_line="/src/shared.cpp:10",
            pid=101,
        ),
        make_display_row_tool_data(
            "host_trap",
            code_object_id=7,
            kernel_name="sharedKernel",
            instruction="v_mul",
            source_line="/src/shared.cpp:10",
            pid=202,
        ),
        make_display_row_tool_data(
            "host_trap",
            code_object_id=9,
            kernel_name="sharedKernel",
            instruction="v_add",
            source_line="/src/other.cpp:20",
            pid=303,
        ),
        make_display_row_tool_data(
            "host_trap",
            code_object_id=11,
            kernel_name="otherKernel",
            instruction="v_add",
            source_line="/src/shared.cpp:10",
            pid=404,
        ),
    ]

    df = load_pc_sampling_data(
        schema.Workload(),
        tool_data_records,
    )

    actual_rows = set(df[["Kernel_Name", "count"]].itertuples(index=False, name=None))
    assert actual_rows == {("sharedKernel", 3), ("otherKernel", 1)}


def test_load_pc_sampling_data_retains_missing_instruction_metadata() -> None:
    """Count samples even when their instruction metadata is missing."""
    tool_data_records = [
        make_display_row_tool_data(
            "host_trap",
            code_object_id=5,
            kernel_name="sharedKernel",
            instruction=None,
            source_line="/src/shared.cpp:10",
            pid=101,
        ),
        make_display_row_tool_data(
            "host_trap",
            code_object_id=7,
            kernel_name="sharedKernel",
            instruction=None,
            source_line="/src/shared.cpp:10",
            pid=202,
        ),
    ]

    df = load_pc_sampling_data(
        schema.Workload(),
        tool_data_records,
    )

    assert list(df["Kernel_Name"]) == ["sharedKernel"]
    assert list(df["count"]) == [2]


def test_load_pc_sampling_data_merges_multi_process_rows_by_kernel() -> None:
    """Merge rows from separate processes that share a kernel name."""
    first_tool_data = make_tool_data(
        stochastic=[
            make_record(
                5,
                0x10,
                0,
                dispatch_id=0,
                wave_issued=False,
                stall_reason=f"{PREFIX}WAITCNT",
                wave_cnt=8,
            ),
            make_record(
                5,
                0x10,
                0,
                dispatch_id=0,
                wave_issued=False,
                stall_reason=f"{PREFIX}WAITCNT",
                wave_cnt=8,
            ),
            make_record(6, 0x20, 1, dispatch_id=1, wave_issued=True),
        ],
        instructions=["v_mov", "v_add"],
        comments=["/src/shared.cpp:10", "/src/distinct.cpp:20"],
        kernel_symbols=[
            make_kernel_symbol(100, 5, "sharedKernel"),
            make_kernel_symbol(101, 6, "distinctKernel"),
        ],
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 101)],
        code_objects=[make_code_object(5), make_code_object(6)],
        pid=101,
    )
    second_tool_data = make_tool_data(
        stochastic=[
            make_record(7, 0x10, 0, dispatch_id=0, wave_issued=True, wave_cnt=16),
            make_record(
                7,
                0x10,
                0,
                dispatch_id=0,
                wave_issued=False,
                stall_reason=f"{PREFIX}ALU_DEPENDENCY",
                wave_cnt=16,
            ),
            make_record(
                7,
                0x10,
                0,
                dispatch_id=0,
                wave_issued=False,
                stall_reason=f"{PREFIX}WAITCNT",
                wave_cnt=16,
            ),
        ],
        instructions=["v_mov"],
        comments=["/src/shared.cpp:10"],
        kernel_symbols=[make_kernel_symbol(200, 7, "sharedKernel")],
        kernel_dispatch=[make_dispatch(0, 200)],
        code_objects=[make_code_object(7)],
        pid=202,
    )

    df = load_pc_sampling_data(
        schema.Workload(sys_info=pd.DataFrame([{"max_waves_per_cu": "32"}])),
        [first_tool_data, second_tool_data],
    )

    assert set(df["Kernel_Name"]) == {"sharedKernel", "distinctKernel"}
    shared_row = df[df["Kernel_Name"] == "sharedKernel"].iloc[0]
    # Both processes sampled sharedKernel, in code objects that only happen to
    # be numbered differently. Their counts sum into one row.
    assert shared_row["count"] == 5
    assert shared_row["issue_count"] == 1
    assert shared_row["stall_count"] == 4
    assert shared_row["stall_reason"] == [("WAITCNT", 3), ("ALU_DEPENDENCY", 1)]
    # 2 samples at 25% and 3 samples at 50% average to 40%, not 37.5%.
    assert shared_row["wave_occupancy_percent"] == 40.0


def test_load_pc_sampling_data_applies_top_n_across_process_rows() -> None:
    """Apply the row limit to the kernel rows merged across processes."""
    first_tool_data = make_tool_data(
        host_trap=[
            *[make_host_trap_record(5, 0x10, 0, dispatch_id=0) for _ in range(3)],
            *[make_host_trap_record(6, 0x20, 1, dispatch_id=1) for _ in range(5)],
        ],
        instructions=["shared", "first_leader"],
        comments=["/src/shared.cpp:10", "/src/first.cpp:20"],
        kernel_symbols=[
            make_kernel_symbol(100, 5, "sharedKernel"),
            make_kernel_symbol(101, 6, "firstLeader"),
        ],
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 101)],
        pid=101,
    )
    second_tool_data = make_tool_data(
        host_trap=[
            *[make_host_trap_record(7, 0x10, 0, dispatch_id=0) for _ in range(3)],
            *[make_host_trap_record(8, 0x30, 1, dispatch_id=1) for _ in range(4)],
        ],
        instructions=["shared", "second_leader"],
        comments=["/src/shared.cpp:10", "/src/second.cpp:30"],
        kernel_symbols=[
            make_kernel_symbol(200, 7, "sharedKernel"),
            make_kernel_symbol(201, 8, "secondLeader"),
        ],
        kernel_dispatch=[make_dispatch(0, 200), make_dispatch(1, 201)],
        pid=202,
    )

    df = load_pc_sampling_data(
        schema.Workload(),
        [first_tool_data, second_tool_data],
        num_rows=1,
    )

    # sharedKernel sums to 6 across processes, so it outranks firstLeader's 5.
    assert len(df) == 1
    assert df.iloc[0]["Kernel_Name"] == "sharedKernel"
    assert df.iloc[0]["count"] == 6


# ═══════════════════════════════════════════════════════════════
# nullify_unevaluated_metric_values
# ═══════════════════════════════════════════════════════════════


def test_nullify_unevaluated_metrics_metric_table_nullified() -> None:
    """
    Replace Value/Avg/Min/Max with 'N/A' in metric tables
    while preserving Metric_ID and Metric.
    """
    df = pd.DataFrame({
        "Metric_ID": ["1.1.0", "1.1.1"],
        "Metric": ["Wavefronts", "VALU Insts"],
        "Value": [
            "AVG(SQ_WAVES)",
            "AVG(SQ_INSTS_VALU)",
        ],
        "Avg": ["formula1", "formula2"],
        "Min": ["formula3", "formula4"],
        "Max": ["formula5", "formula6"],
    })
    workload = schema.Workload(
        dfs={10: df},
        dfs_type={10: "metric_table"},
    )
    nullify_unevaluated_metric_values(workload)
    for col in ["Value", "Avg", "Min", "Max"]:
        assert (workload.dfs[10][col] == "N/A").all()
    assert workload.dfs[10]["Metric_ID"].iloc[0] == "1.1.0"
    assert workload.dfs[10]["Metric"].iloc[0] == "Wavefronts"


def test_nullify_unevaluated_metrics_non_metric_table_untouched() -> None:
    """Leave non-metric-table DataFrames unchanged."""
    df = pd.DataFrame({"Value": [42, 99]})
    workload = schema.Workload(
        dfs={20: df},
        dfs_type={20: "raw_csv_table"},
    )
    nullify_unevaluated_metric_values(workload)
    assert workload.dfs[20]["Value"].tolist() == [42, 99]


def test_nullify_unevaluated_metrics_empty_df_skipped() -> None:
    """Skip empty DataFrames without error even when typed as metric_table."""
    df = pd.DataFrame()
    workload = schema.Workload(
        dfs={30: df},
        dfs_type={30: "metric_table"},
    )
    nullify_unevaluated_metric_values(workload)
    assert workload.dfs[30].empty


# ═══════════════════════════════════════════════════════════════
# load_pc_sampling_results
# ═══════════════════════════════════════════════════════════════


def test_load_pc_sampling_results_loads_all_pid_files_in_numeric_order(
    tmp_path: Path,
) -> None:
    """Load only numeric PID result files in PID order."""
    write_results_json(tmp_path / "101_ps_file_results.json", pid=101)
    write_results_json(tmp_path / "3_ps_file_results.json", pid=3)
    write_results_json(tmp_path / "20_ps_file_results.json", pid=20)

    nested_path = tmp_path / "nested"
    nested_path.mkdir()
    nested_result_path = nested_path / "1_ps_file_results.json"
    write_results_json(nested_result_path, pid=1)
    (tmp_path / "1_ps_file_results.json").symlink_to(nested_result_path)
    write_results_json(tmp_path / "worker_ps_file_results.json", pid=2)
    write_results_json(tmp_path / "4_ps_file_results.json.backup", pid=4)
    (tmp_path / "5_ps_file_results.json").mkdir()

    tool_data_records = load_pc_sampling_results(str(tmp_path))

    assert [record["metadata"]["pid"] for record in tool_data_records] == [
        1,
        3,
        20,
        101,
    ]


@pytest.mark.parametrize(
    "directory_exists",
    [
        pytest.param(True, id="empty_directory"),
        pytest.param(False, id="missing_directory"),
    ],
)
def test_load_pc_sampling_results_returns_empty_without_result_files(
    tmp_path: Path,
    directory_exists: bool,
) -> None:
    """Return no records when the directory or its result files are absent."""
    workload_path = tmp_path if directory_exists else tmp_path / "missing"

    assert load_pc_sampling_results(str(workload_path)) == []


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param({}, id="missing_pid"),
        pytest.param({"pid": None}, id="null_pid"),
    ],
)
def test_load_pc_sampling_results_single_record_requires_process_id(
    tmp_path: Path,
    metadata: dict,
) -> None:
    """Require a concrete metadata PID for every result record."""
    tool_data = make_tool_data()
    tool_data["metadata"] = metadata
    result_path = tmp_path / "42_ps_file_results.json"
    result_path.write_text(
        json.dumps({"rocprofiler-sdk-tool": [tool_data]}), encoding="utf-8"
    )

    with pytest.raises(SystemExit):
        load_pc_sampling_results(str(tmp_path))


def test_load_pc_sampling_results_rejects_duplicate_process_ids(
    tmp_path: Path,
) -> None:
    """Reject result records that share the same metadata PID."""
    write_results_json(tmp_path / "101_ps_file_results.json", pid=101)
    write_results_json(tmp_path / "202_ps_file_results.json", pid=101)

    with pytest.raises(SystemExit):
        load_pc_sampling_results(str(tmp_path))


# ═══════════════════════════════════════════════════════════════
# process_pc_sampling_kernel_trace
# ═══════════════════════════════════════════════════════════════


def test_process_pc_sampling_none_returns_empty() -> None:
    """Return empty DataFrame with expected columns when tool_data is None."""
    df = process_pc_sampling_kernel_trace(None)
    assert df.empty
    assert list(df.columns) == [
        "Dispatch_Id",
        "PID",
        "Kernel_Name",
        "Start_Timestamp",
        "End_Timestamp",
        "GPU_ID",
    ]


def test_process_pc_sampling_with_agent_info() -> None:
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

    df = process_pc_sampling_kernel_trace(tool_data)

    # Correct shape and columns
    assert len(df) == 3
    assert list(df.columns) == [
        "Dispatch_Id",
        "PID",
        "Kernel_Name",
        "Start_Timestamp",
        "End_Timestamp",
        "GPU_ID",
    ]

    # Multi-GPU mapping: handle 20 -> GPU 0, handle 30 -> GPU 1, unknown -> 0
    assert df["GPU_ID"].tolist() == [0, 1, 0]
    assert df["PID"].tolist() == [42, 42, 42]
    assert df["Kernel_Name"].tolist() == ["vecCopy", "vecAdd", "vecMul"]

    # Timestamps passed through unchanged
    assert df["Start_Timestamp"].iloc[0] == 1981199661678356
    assert df["End_Timestamp"].iloc[0] == 1981199662835032


def test_process_pc_sampling_no_gpu_agents() -> None:
    """Default GPU_ID to 0 when no GPU agents are present."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(12, 2, "vecCopy")],
        kernel_dispatch=[make_dispatch(1, 12, agent_handle=99, start=1000, end=2000)],
        agents=[make_agent(handle=10, node_id=1, agent_type=1)],
    )
    df = process_pc_sampling_kernel_trace(tool_data)
    assert len(df) == 1
    assert df["GPU_ID"].iloc[0] == 0


def test_process_pc_sampling_unmapped_kernel_id() -> None:
    """A dispatch whose kernel_id is absent from kernel_symbols maps to None."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(12, 2, "vecCopy")],
        kernel_dispatch=[make_dispatch(1, 999, agent_handle=20, start=1, end=2)],
        agents=[make_agent(handle=20, node_id=2, agent_type=2)],
    )
    df = process_pc_sampling_kernel_trace(tool_data)
    assert len(df) == 1
    assert df.iloc[0]["Kernel_Name"] is None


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
# load_pc_sampling_tool_data / calc_dispatch_data
# ═══════════════════════════════════════════════════════════════


def make_db_analysis(workload_path: str) -> db_analysis:
    """Construct a db_analysis whose only populated state is _runs."""
    instance = db_analysis.__new__(db_analysis)
    instance._runs = {workload_path: schema.Workload()}
    return instance


def test_load_pc_sampling_tool_data_gate(tmp_path: Path) -> None:
    """Tool data loads whenever PC sampling was collected, else returns empty."""
    write_results_json(
        tmp_path / "42_ps_file_results.json", **sample_tool_data_kwargs()
    )
    instance = make_db_analysis(str(tmp_path))

    instance._profiling_config = {"filter_blocks": ["21", "2"]}  # mixed
    assert instance.pc_sampling_collected() is True
    assert instance.pc_sampling_only() is False
    assert instance.load_pc_sampling_tool_data(str(tmp_path))

    instance._profiling_config = {"filter_blocks": ["21"]}  # pc sampling only
    assert instance.pc_sampling_only() is True
    assert instance.load_pc_sampling_tool_data(str(tmp_path))

    instance._profiling_config = {"filter_blocks": ["2"]}  # counters only
    assert instance.pc_sampling_collected() is False
    assert instance.load_pc_sampling_tool_data(str(tmp_path)) == []


def test_pc_sampling_kernel_traces_renumber_colliding_dispatch_ids() -> None:
    """Give every process's dispatch an id unique across the workload."""
    combined_trace = process_pc_sampling_kernel_traces(
        make_multiprocess_dispatch_tool_data()
    )

    # Both records carry a process-local dispatch 0.
    assert combined_trace["Dispatch_Id"].tolist() == [1, 2, 3]
    assert combined_trace["PID"].tolist() == [101, 101, 202]
    assert combined_trace["Dispatch_Id"].is_unique


def test_pc_sampling_kernel_traces_preserve_single_process_ids() -> None:
    """Leave a lone process's dispatch ordering untouched."""
    single_record = make_multiprocess_dispatch_tool_data()[:1]

    combined_trace = process_pc_sampling_kernel_traces(single_record)

    assert combined_trace["Dispatch_Id"].tolist() == [1, 2]


def test_pc_sampling_multiprocess_dispatch_statistics_include_every_row(
    tmp_path: Path,
) -> None:
    """Include every process-local dispatch in workload statistics."""
    workload = schema.Workload()
    args = argparse.Namespace(time_unit="ns")
    instance = make_db_analysis(str(tmp_path))

    instance.build_pc_sampling_only_workload(
        workload,
        str(tmp_path),
        args,
        make_multiprocess_dispatch_tool_data(),
    )

    assert workload.raw_pmc["Dispatch_ID"].tolist() == [1, 2, 3]
    assert workload.raw_pmc["PID"].tolist() == [101, 101, 202]
    kernel_top = workload.dfs[PMC_KERNEL_TOP_TABLE_ID].iloc[0]
    assert kernel_top["Count"] == 3
    assert kernel_top["Sum(ns)"] == 60
    dispatch_info = workload.dfs[PMC_DISPATCH_INFO_TABLE_ID]
    assert dispatch_info["Dispatch_ID"].tolist() == [1, 2, 3]
    assert dispatch_info["PID"].tolist() == [101, 101, 202]


def test_pc_sampling_dispatch_filter_selects_one_process(
    tmp_path: Path,
) -> None:
    """Resolve a filtered dispatch ID to exactly one process's dispatch."""
    workload = schema.Workload(filter_dispatch_ids=["3"])
    args = argparse.Namespace(time_unit="ns")
    instance = make_db_analysis(str(tmp_path))

    instance.build_pc_sampling_only_workload(
        workload,
        str(tmp_path),
        args,
        make_multiprocess_dispatch_tool_data(),
    )

    # Dispatch 3 is the second process's only dispatch; before renumbering it
    # shared id 1 with the first process and both were selected.
    kernel_top = workload.dfs[PMC_KERNEL_TOP_TABLE_ID].iloc[0]
    assert kernel_top["Count"] == 1
    assert kernel_top["Sum(ns)"] == 30
    dispatch_info = workload.dfs[PMC_DISPATCH_INFO_TABLE_ID]
    assert dispatch_info["Dispatch_ID"].tolist() == [3]
    assert dispatch_info["PID"].tolist() == [202]


def test_load_table_data_forwards_pc_sampling_tool_data() -> None:
    """load_table_data forwards tool data to load_non_mertrics_table."""
    sentinel = [{"sentinel": True}]
    args = argparse.Namespace(debug_metric_expression=False)
    workload = schema.Workload()
    workload.sys_info = pd.DataFrame([{"gpu_arch": "gfx942"}])
    with patch("utils.parser.load_non_mertrics_table") as mock_load_non_metrics:
        with patch("utils.parser.eval_metric"):
            with patch("utils.parser.apply_filters"):
                load_table_data(
                    workload=workload,
                    dir_path="dir",
                    args=args,
                    dfs_expressions={},
                    pc_sampling_tool_data=sentinel,
                )
    mock_load_non_metrics.assert_called_once()
    assert mock_load_non_metrics.call_args.args[3] is sentinel


def test_load_non_mertrics_table_populates_pc_sampling_from_tool_data(
    tmp_path: Path,
) -> None:
    """A ``from_pc_sampling`` table is populated when tool data is provided."""
    args = argparse.Namespace(pc_sampling_rows=10)
    workload = schema.Workload()
    workload.dfs = {2101: pd.DataFrame({"from_pc_sampling": [True]})}
    tool_data = make_tool_data(**sample_tool_data_kwargs())
    load_non_mertrics_table(
        workload, str(tmp_path), args, pc_sampling_tool_data=[tool_data]
    )
    assert not workload.dfs[2101].empty


def test_load_non_mertrics_table_pc_sampling_empty_without_tool_data(
    tmp_path: Path,
) -> None:
    """Without tool data the ``from_pc_sampling`` table stays empty (no crash)."""
    args = argparse.Namespace(pc_sampling_rows=10)
    workload = schema.Workload()
    workload.dfs = {2101: pd.DataFrame({"from_pc_sampling": [True]})}
    load_non_mertrics_table(workload, str(tmp_path), args)
    assert workload.dfs[2101].empty


# ═══════════════════════════════════════════════════════════════
# aggregate_pc_sample_records / load_aggregated_pc_sampling
# ═══════════════════════════════════════════════════════════════


def test_aggregate_adds_inst_type_dict() -> None:
    """The shared aggregation carries a per-group inst_type count dict."""
    tool_data = make_tool_data(
        stochastic=[
            make_record(5, 0x10, 0, dispatch_id=0, inst_type=f"{INST_PREFIX}VALU"),
            make_record(5, 0x10, 0, dispatch_id=0, inst_type=f"{INST_PREFIX}VALU"),
            make_record(5, 0x10, 0, dispatch_id=0, inst_type=f"{INST_PREFIX}FLAT"),
        ],
    )
    records_df = load_pc_sample_records(tool_data)
    aggregated = aggregate_pc_sample_records(
        records_df, group_by=["code_object_id", "code_object_offset"], sys_info={}
    )
    assert aggregated.iloc[0]["inst_type"] == {"VALU": 2, "FLAT": 1}


def test_normalize_missing_tool_data_returns_empty() -> None:
    """An empty tool record yields no code-object records."""
    assert load_aggregated_pc_sampling(make_tool_data(), {}) == []


def test_normalize_groups_by_code_object_with_catalog() -> None:
    """Records group per code object carrying load_base."""
    tool_data = make_tool_data(
        stochastic=[
            make_record(5, 0x10, 0, dispatch_id=0, inst_type=f"{INST_PREFIX}VALU"),
            make_record(5, 0x20, 1, dispatch_id=1, inst_type=f"{INST_PREFIX}FLAT"),
            make_record(6, 0x30, 2, dispatch_id=2, inst_type=f"{INST_PREFIX}VALU"),
        ],
        instructions=["v_mov", "v_add", "v_sub"],
        comments=["/s/a.cpp:1", "/s/a.cpp:2", "/s/b.cpp:1"],
        kernel_symbols=[
            make_kernel_symbol(100, 5, "vecCopy"),
            make_kernel_symbol(101, 5, "vecAdd"),
            make_kernel_symbol(102, 6, "vecSub"),
        ],
        kernel_dispatch=[
            make_dispatch(0, 100),
            make_dispatch(1, 101),
            make_dispatch(2, 102),
        ],
        code_objects=[
            make_code_object(5, load_base=0x1000),
            make_code_object(6, load_base=0x2000),
        ],
    )
    records = {r.code_object_id: r for r in load_aggregated_pc_sampling(tool_data, {})}
    assert records[5].load_base == 0x1000
    assert len(records[5].instruction_lines) == 2
    assert len(records[6].instruction_lines) == 1


def test_normalize_attributes_line_to_kernel_via_dispatch() -> None:
    """Each offset in a shared code object is attributed to its dispatch kernel."""
    # code object 5 holds vecCopy (kernel 100) and vecAdd (kernel 101) at
    # distinct offsets; names resolve via kernel_id (dispatch correlation).
    tool_data = make_tool_data(
        stochastic=[
            make_record(5, 0x10, 0, dispatch_id=0, inst_type=f"{INST_PREFIX}VALU"),
            make_record(5, 0x20, 1, dispatch_id=1, inst_type=f"{INST_PREFIX}FLAT"),
        ],
        instructions=["v_mov", "v_add"],
        comments=["/s/a.cpp:1", "/s/a.cpp:2"],
        kernel_symbols=[
            make_kernel_symbol(100, 5, "vecCopy"),
            make_kernel_symbol(101, 5, "vecAdd"),
        ],
        kernel_dispatch=[make_dispatch(0, 100), make_dispatch(1, 101)],
        code_objects=[make_code_object(5)],
    )
    lines = load_aggregated_pc_sampling(tool_data, {})[0].instruction_lines
    by_offset = {line.code_object_offset: line.kernel_name for line in lines}
    assert by_offset[0x10] == "vecCopy"
    assert by_offset[0x20] == "vecAdd"


def test_normalize_instruction_line_counts_and_dicts() -> None:
    """A sampled line carries totals, issue/stall counts, and typed dicts."""
    tool_data = make_tool_data(
        stochastic=[
            make_record(
                5,
                0x10,
                0,
                dispatch_id=0,
                wave_issued=True,
                inst_type=f"{INST_PREFIX}VALU",
            ),
            make_record(
                5,
                0x10,
                0,
                dispatch_id=0,
                wave_issued=False,
                stall_reason=f"{PREFIX}WAITCNT",
                inst_type=f"{INST_PREFIX}VALU",
            ),
        ],
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
        code_objects=[make_code_object(5)],
    )
    line = load_aggregated_pc_sampling(tool_data, {})[0].instruction_lines[0]
    assert line.code_object_offset == 0x10
    assert line.instruction == "v_mov"
    assert line.total_count == 2
    assert line.issue_count == 1
    assert line.stall_count == 1
    assert line.stall_reasons == {"WAITCNT": 1}
    assert line.inst_types == {"VALU": 2}


def test_normalize_host_trap_line_has_null_issue_stall() -> None:
    """host_trap lines have no issue/stall info and no stall-reason dict."""
    tool_data = make_tool_data(
        host_trap=[make_host_trap_record(5, 0x10, 0, dispatch_id=0)],
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        code_objects=[make_code_object(5)],
    )
    line = load_aggregated_pc_sampling(tool_data, {})[0].instruction_lines[0]
    assert line.total_count == 1
    assert line.issue_count is None
    assert line.stall_count is None
    assert line.stall_reasons == {}


def test_normalize_unmapped_dispatch_yields_none_kernel() -> None:
    """A sample whose dispatch has no kernel mapping yields a None kernel_name."""
    tool_data = make_tool_data(
        stochastic=[make_record(999, 0x10, 0, dispatch_id=0)],
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 100, "vecCopy")],
        code_objects=[make_code_object(999)],
    )
    record = load_aggregated_pc_sampling(tool_data, {})[0]
    assert record.code_object_id == 999
    assert record.instruction_lines[0].kernel_name is None


def test_calc_dispatch_data_uses_provided_tool_data(tmp_path: Path) -> None:
    """calc_dispatch_data builds PC-sampling dispatch rows from the provided map."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100, agent_handle=20, start=10, end=20)],
        agents=[make_agent(handle=20, node_id=2, agent_type=2)],
    )
    instance = make_db_analysis(str(tmp_path))
    instance._profiling_config = {"filter_blocks": ["21"]}  # pc_sampling_only -> True
    result = instance.calc_dispatch_data({str(tmp_path): [tool_data]})
    df = result[str(tmp_path)]
    assert list(df.columns) == [
        "dispatch_id",
        "kernel_name",
        "gpu_id",
        "start_timestamp",
        "end_timestamp",
    ]
    assert df.iloc[0]["kernel_name"] == "vecCopy"
    assert df.iloc[0]["gpu_id"] == 0


def test_calc_dispatch_data_warns_for_empty_pc_sampling_results(
    tmp_path: Path,
) -> None:
    """An empty collection emits the missing-results warning."""
    instance = make_db_analysis(str(tmp_path))
    instance._profiling_config = {"filter_blocks": ["21"]}

    with patch("utils.file_io.console_warning") as warning:
        result = instance.calc_dispatch_data({str(tmp_path): []})

    assert result[str(tmp_path)].empty
    warning.assert_called_once_with(
        "PC sampling results not found. Cannot build dispatch data."
    )


def test_calc_dispatch_data_stitches_pc_sampling_tool_records(
    tmp_path: Path,
) -> None:
    """Combine dispatch rows from all PC sampling tool records."""
    instance = make_db_analysis(str(tmp_path))
    instance._profiling_config = {"filter_blocks": ["21"]}

    result = instance.calc_dispatch_data({
        str(tmp_path): make_multiprocess_dispatch_tool_data()
    })

    df = result[str(tmp_path)]
    assert df["kernel_name"].tolist() == ["vecCopy", "vecCopy", "vecCopy"]
    assert df["dispatch_id"].tolist() == [1, 2, 3]
