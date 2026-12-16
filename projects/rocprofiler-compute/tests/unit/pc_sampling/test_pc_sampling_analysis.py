# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import pandas as pd
import pytest
from common import (
    make_agent,
    make_code_object,
    make_dispatch,
    make_host_trap_record,
    make_kernel_symbol,
    make_multiprocess_dispatch_tool_data,
    make_record,
    make_tool_data,
)

from pc_sampling import pc_sampling_analysis
from pc_sampling.pc_samples import (
    ARBITER_BIT_COLUMNS,
    SAMPLE_COLUMNS,
    PcSamples,
    load_pc_sample_records,
    map_raw_types_to_pipelines,
    pc_samples_from_sdk_json,
)
from pc_sampling.pc_sampling_analysis import (
    aggregate_instruction_lines,
    aggregate_pc_sample_records,
    enrich_with_metadata,
    load_aggregated_pc_sampling,
    pick_hardware_instruction_types,
    sum_pipeline_active_percent,
    total_sample_weight,
    weigh_samples,
)
from rocprof_compute_analyze.analysis_db import db_analysis
from utils import schema
from utils.file_io import load_pc_sampling_results
from utils.parser import (
    PMC_DISPATCH_INFO_TABLE_ID,
    PMC_KERNEL_TOP_TABLE_ID,
    load_pc_sampling_data,
    nullify_unevaluated_metric_values,
)
from utils.utils_common import is_only_pc_sampling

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
    "hole_percent",
    "active_percent",
    "hotspot_percent",
    "valu_active_percent",
    "matrix_active_percent",
    "stall_reason",
]


# ── Helpers for building synthetic JSON / records ────────────


def make_instruction_line_record(
    total_count: int,
    issue_count: Optional[int],
    stall_reasons: Dict[str, int],
    active_thread_percent: Optional[float],
    wave_occupancy_percent: Optional[float],
    hole_percent: Optional[float] = None,
    active_percent: Optional[float] = None,
    hotspot_percent: Optional[float] = None,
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
        hardware_instruction_type=None,
        hole_percent=hole_percent,
        active_percent=active_percent,
        hotspot_percent=hotspot_percent,
    )


def weigh_records(records: pd.DataFrame) -> pd.DataFrame:
    """Weigh records of the SDK JSON, which no sample classifier applies to."""
    return weigh_samples(records.reindex(columns=SAMPLE_COLUMNS), None)


GFX942_SYS_INFO = {"gpu_arch": "gfx942", "wave_size": 64, "max_waves_per_cu": 32}
# The samples of the worked example in the PC sampling tutorial. Offset 0x10 is
# a buffer_load_dword, and offset 0x20 is an s_waitcnt.
TUTORIAL_SAMPLES = [
    (0x10, "TEX", None, 1, ("vmem_tex",), (), 32),
    (0x10, "TEX", "ARBITER_WIN_EX_STALL", 0, ("vmem_tex",), ("vmem_tex",), 32),
    (0x10, "NO_INST", "ALU_DEPENDENCY", 0, ("vmem_tex",), (), 16),
    (0x10, "NO_INST", "ALU_DEPENDENCY", 0, (), (), 16),
    (0x10, "NO_INST", "ALU_DEPENDENCY", 0, ("vmem_tex",), ("vmem_tex",), 32),
    (0x20, "NO_INST", "WAITCNT", 0, (), (), 8),
    (0x20, "NO_INST", "WAITCNT", 0, ("valu",), (), 32),
]


def make_stochastic_samples(
    samples: List[tuple], kernel_id: int = 7, active_lanes: int = 64
) -> pd.DataFrame:
    """Build the stochastic samples of one kernel on gfx942, as the native tool
    writes them.

    Each sample holds its offset, raw type, stall reason, wave_issued, the
    pipelines that issued and stalled, and its wave count.
    """
    rows = []
    for (
        offset,
        raw_type,
        stall_reason,
        wave_issued,
        issued_pipelines,
        stalled_pipelines,
        wave_count,
    ) in samples:
        row = {
            "code_object_id": 1,
            "code_object_offset": offset,
            "dispatch_id": 1,
            "kernel_id": kernel_id,
            "wave_issued": wave_issued,
            "exec_mask": (1 << active_lanes) - 1,
            "wave_cnt": wave_count,
            "stall_reason": None if stall_reason is None else f"{PREFIX}{stall_reason}",
            "inst_type": f"{INST_PREFIX}{raw_type}",
        }
        for column in ARBITER_BIT_COLUMNS:
            _, _, state, pipeline = column.split("_", 3)
            row[column] = pipeline in (
                issued_pipelines if state == "issue" else stalled_pipelines
            )
        rows.append(row)
    frame = pd.DataFrame(rows).astype({
        "wave_issued": "Int64",
        "exec_mask": "UInt64",
        "wave_cnt": "Float64",
        "stall_reason": "string",
        "inst_type": "string",
        **{column: "boolean" for column in ARBITER_BIT_COLUMNS},
    })
    frame["pipeline"] = map_raw_types_to_pipelines(frame["inst_type"], "gfx942")
    return frame[SAMPLE_COLUMNS]


def make_stochastic_process(
    samples: pd.DataFrame, kernel_names: Dict[int, str], pid: int = 100
) -> PcSamples:
    """Wrap the samples of one process with the kernels that they name."""
    return PcSamples(
        pid=pid,
        samples=samples,
        dispatches=pd.DataFrame(),
        kernels=pd.DataFrame({
            "kernel_id": list(kernel_names),
            "kernel_name": list(kernel_names.values()),
        }),
        load_bases={1: 0},
        instructions={},
        disassemblies=[],
    )


def percents_of(record) -> Tuple[float, float, float]:
    """Return the hotspot, hole and active percents of a record, rounded to 0.1."""
    return (
        round(record.hotspot_percent, 1),
        round(record.hole_percent, 1),
        round(record.active_percent, 1),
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
    instruction: Optional[str],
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


# ═══════════════════════════════════════════════════════════════
# is_only_pc_sampling
# ═══════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "pc_sampling, filter_blocks, expected",
    [
        (True, [], True),
        (True, ["2"], False),
        (False, [], False),
        (False, ["2"], False),
    ],
)
def test_is_only_pc_sampling(
    pc_sampling: bool, filter_blocks: List[str], expected: bool
) -> None:
    """True only for --pc-sampling without any -b."""
    assert is_only_pc_sampling(pc_sampling, filter_blocks) is expected


@pytest.mark.parametrize(
    "profiling_config, expected",
    [
        ({"pc_sampling": True, "filter_blocks": []}, True),
        ({"pc_sampling": True, "filter_blocks": ["2"]}, True),
        ({"pc_sampling": False, "filter_blocks": ["2"]}, False),
        ({"filter_blocks": ["2"]}, False),
    ],
)
def test_pc_sampling_collected(
    profiling_config: dict, expected: bool, tmp_path: Path
) -> None:
    """True when the workload was profiled with --pc-sampling, mixed or not."""
    instance = make_db_analysis(str(tmp_path))
    instance._profiling_config = profiling_config
    assert instance.pc_sampling_collected() is expected


# ═══════════════════════════════════════════════════════════════
# aggregate_pc_sample_records
# ═══════════════════════════════════════════════════════════════


def test_aggregate_empty_records_returns_columns() -> None:
    """Aggregating an empty record df returns the expected (empty) columns."""
    empty = load_pc_sample_records(make_tool_data())
    result = aggregate_pc_sample_records(
        weigh_records(empty),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={},
        total_weight=None,
    )
    assert result.empty
    for column in ("count", "issue_count", "stall_count", "stall_reason"):
        assert column in result.columns
    # kernel_id is carried since it is not a group key.
    assert "kernel_id" in result.columns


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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={},
        total_weight=None,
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={},
        total_weight=None,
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={},
        total_weight=None,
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset", "kernel_id"],
        sys_info={},
        total_weight=None,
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
        total_weight=None,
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
        total_weight=None,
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
    exec_mask: Optional[int],
    wave_cnt: Optional[int],
    expected_active_thread_percent: Optional[float],
    expected_wave_occupancy_percent: Optional[float],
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
        total_weight=None,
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
        total_weight=None,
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
        hole_percent=None,
        active_percent=None,
        hotspot_percent=None,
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

    result = aggregate_pc_sample_records(
        weigh_records(records), group_by=group_by, sys_info={}, total_weight=None
    )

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
    sys_info: Dict[str, str],
    expected_active_thread_percent: Optional[float],
    expected_wave_occupancy_percent: Optional[float],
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info=sys_info,
        total_weight=None,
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
            weigh_records(records),
            group_by=["code_object_id", "code_object_offset"],
            sys_info={"wave_size": "32"},
            total_weight=None,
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "32"},
        total_weight=None,
    )

    with patch("pc_sampling.pc_sampling_analysis.console_warning") as warning_mock:
        aggregate_pc_sample_records(
            weigh_records(records),
            group_by=["code_object_id", "code_object_offset"],
            sys_info={"wave_size": "32"},
            total_weight=None,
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
        weigh_records(records),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={"wave_size": "64", "max_waves_per_cu": "32"},
        total_weight=None,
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
            weigh_records(records),
            group_by=["code_object_id", "code_object_offset"],
            sys_info={"wave_size": "64"},
            total_weight=None,
        )

    warning_mock.assert_not_called()


# ═══════════════════════════════════════════════════════════════
# enrich_with_metadata
# ═══════════════════════════════════════════════════════════════


def make_aggregated_row(
    code_object_id: int = 5, offset: int = 0x10, kernel_id: int = 100
) -> pd.DataFrame:
    """A one-row aggregated df suitable for enrichment."""
    return pd.DataFrame([
        {
            "code_object_id": code_object_id,
            "code_object_offset": offset,
            "kernel_id": kernel_id,
        }
    ])


def test_enrich_attach_subset_only_adds_requested_columns() -> None:
    """Only the requested attach columns are added."""
    tool_data = make_tool_data(
        stochastic=[make_record(5, 0x10, 0, dispatch_id=0)],
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
    )
    df = enrich_with_metadata(
        make_aggregated_row(),
        pc_samples_from_sdk_json(tool_data, []),
        attach={"instruction"},
    )
    assert "instruction" in df.columns
    assert "source_line" not in df.columns
    assert "kernel_name" not in df.columns


def test_enrich_source_line_out_of_range_is_na() -> None:
    """An inst_index past the comment table yields the 'N/A' sentinel, not ''."""
    tool_data = make_tool_data(
        stochastic=[make_record(5, 0x10, 5, dispatch_id=0)],
        instructions=["v_mov"],
        comments=["/s/a.cpp:1"],
    )
    df = enrich_with_metadata(
        make_aggregated_row(),
        pc_samples_from_sdk_json(tool_data, []),
        attach={"source_line"},
    )
    assert df.iloc[0]["source_line"] == "N/A"


def test_enrich_empty_source_line_is_na() -> None:
    """An empty comment string yields the 'N/A' sentinel, not ''."""
    tool_data = make_tool_data(
        stochastic=[make_record(5, 0x10, 0, dispatch_id=0)],
        instructions=["v_mov"],
        comments=[""],
    )
    df = enrich_with_metadata(
        make_aggregated_row(),
        pc_samples_from_sdk_json(tool_data, []),
        attach={"source_line"},
    )
    assert df.iloc[0]["source_line"] == "N/A"


def test_enrich_kernel_name_unmapped_is_none() -> None:
    """A kernel_id absent from kernel_symbols maps to a None kernel_name."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
    )
    df = enrich_with_metadata(
        make_aggregated_row(kernel_id=999),
        pc_samples_from_sdk_json(tool_data, []),
        attach={"kernel_name"},
    )
    assert df.iloc[0]["kernel_name"] is None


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
    line = load_aggregated_pc_sampling(
        pc_samples_from_sdk_json(tool_data, []), {}, total_weight=None
    )[0].instruction_lines[0]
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

    display_frame = load_pc_sampling_data(
        workload, [pc_samples_from_sdk_json(tool_data, [])], method
    )
    assert display_frame.iloc[0]["active_thread_percent"] == 6.25
    if method == "stochastic":
        assert display_frame.iloc[0]["wave_occupancy_percent"] == 25.0

    line = load_aggregated_pc_sampling(
        pc_samples_from_sdk_json(tool_data, []), sys_info, total_weight=None
    )[0].instruction_lines[0]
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
    df = load_pc_sampling_data(
        make_pc_sampling_workload(), [pc_samples_from_sdk_json(tool_data, [])], method
    )
    assert list(df.columns) == expected_columns
    assert df["Kernel_Name"].tolist() == ["vecCopy"]
    assert df["count"].tolist() == [2]


@pytest.mark.parametrize("num_rows, expected_rows", [(1, 1), (0, 2), (None, 2)])
def test_load_pc_sampling_data_num_rows_limit(
    num_rows: Optional[int],
    expected_rows: int,
) -> None:
    """num_rows caps the kernel rows after sorting; 0 or None keeps every row."""
    df = load_pc_sampling_data(
        schema.Workload(),
        [pc_samples_from_sdk_json(setup_pc_sampling_data(), [])],
        "host_trap",
        num_rows=num_rows,
    )
    assert len(df) == expected_rows


def make_pc_sampling_guard_data(
    instructions: Optional[list],
    comments: Optional[list],
    indices: Tuple[int, int] = (0, 1),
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
    instructions: Optional[list],
    comments: Optional[list],
    indices: Tuple[int, int],
) -> None:
    """An inst_index past a string table still counts toward its kernel row."""
    tool_data = make_pc_sampling_guard_data(instructions, comments, indices)
    df = load_pc_sampling_data(
        make_pc_sampling_workload(),
        [pc_samples_from_sdk_json(tool_data, [])],
        "host_trap",
    )
    assert df["count"].tolist() == [2]


@pytest.mark.parametrize(
    "instructions, comments",
    [
        pytest.param(None, ["/s/a.cpp:1", "/s/a.cpp:2"], id="empty_instructions"),
        pytest.param(["v_mov", "v_add"], None, id="empty_comments"),
    ],
)
def test_load_pc_sampling_data_filtered_empty_string_table_keeps_the_kernel(
    instructions: Optional[list],
    comments: Optional[list],
) -> None:
    """Count a kernel's samples even when an instruction or comment table is empty."""
    tool_data = make_pc_sampling_guard_data(instructions, comments)
    with patch("utils.parser.console_warning") as console_warning_mock:
        df = load_pc_sampling_data(
            make_pc_sampling_workload(),
            [pc_samples_from_sdk_json(tool_data, [])],
            "host_trap",
        )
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
    df = load_pc_sampling_data(
        make_pc_sampling_workload(),
        [pc_samples_from_sdk_json(tool_data, [])],
        "stochastic",
    )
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
    df = load_pc_sampling_data(
        make_pc_sampling_workload("nonexistent"),
        [pc_samples_from_sdk_json(tool_data, [])],
        "host_trap",
    )
    assert df.empty


def test_load_pc_sampling_data_no_tool_data() -> None:
    """Return an empty DataFrame when no parsed tool data is provided."""
    df = load_pc_sampling_data(schema.Workload(), None)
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

    df = load_pc_sampling_data(
        schema.Workload(), [pc_samples_from_sdk_json(tool_data, [])], method
    )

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
        [pc_samples_from_sdk_json(tool_data, [])],
        method,
    )
    # Index 1 selects the second kernel-top row, not the first.
    single = load_pc_sampling_data(
        schema.Workload(
            filter_kernel_ids=[1], dfs={PMC_KERNEL_TOP_TABLE_ID: kernel_top_df}
        ),
        [pc_samples_from_sdk_json(tool_data, [])],
        method,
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
        df = load_pc_sampling_data(
            workload, [pc_samples_from_sdk_json(tool_data, [])], "stochastic"
        )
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
    df = load_pc_sampling_data(
        workload, [pc_samples_from_sdk_json(tool_data, [])], "stochastic"
    )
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
    df = load_pc_sampling_data(
        workload, [pc_samples_from_sdk_json(tool_data, [])], "stochastic"
    )
    assert df.empty


def test_load_pc_sampling_data_method_not_named() -> None:
    """Return an empty DataFrame when the profiling config names no method."""
    tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(100, 100, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
    )
    workload = schema.Workload(
        filter_kernel_ids=[0],
        dfs={PMC_KERNEL_TOP_TABLE_ID: pd.DataFrame({"Kernel_Name": ["vecCopy"]})},
    )
    with patch("utils.parser.console_warning") as console_warning_mock:
        df = load_pc_sampling_data(
            workload, [pc_samples_from_sdk_json(tool_data, [])], None
        )
    assert df.empty
    console_warning_mock.assert_called_once_with(
        "PC sampling: the profiling config has no PC sampling method."
    )


def test_load_pc_sampling_data_no_filter_instruction_out_of_range() -> None:
    """No-filter: an inst_index past the instruction table still counts."""
    tool_data = make_tool_data(
        stochastic=[make_record(5, 0x10, 1, dispatch_id=0)],
        instructions=["v_mov"],  # len 1; inst_index 1 is out of range
        comments=["/s/a.cpp:1", "/s/a.cpp:2"],  # len 2; inst_index 1 in range
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 100)],
    )
    df = load_pc_sampling_data(
        schema.Workload(), [pc_samples_from_sdk_json(tool_data, [])], "stochastic"
    )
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
        [pc_samples_from_sdk_json(tool_data, []) for tool_data in tool_data_records],
        "host_trap",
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
        [pc_samples_from_sdk_json(tool_data, []) for tool_data in tool_data_records],
        "host_trap",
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
        [
            pc_samples_from_sdk_json(first_tool_data, []),
            pc_samples_from_sdk_json(second_tool_data, []),
        ],
        "stochastic",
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
        [
            pc_samples_from_sdk_json(first_tool_data, []),
            pc_samples_from_sdk_json(second_tool_data, []),
        ],
        "host_trap",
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
# load_pc_sampling_tool_data / calc_dispatch_data
# ═══════════════════════════════════════════════════════════════


def make_db_analysis(workload_path: str) -> db_analysis:
    """Construct a db_analysis whose only populated state is _runs and its args."""
    instance = db_analysis.__new__(db_analysis)
    instance._runs = {
        workload_path: schema.Workload(sys_info=pd.DataFrame([{"gpu_arch": "gfx90a"}]))
    }
    instance._OmniAnalyze_Base__args = argparse.Namespace(
        debug_pc_sampling_instruction_types=False
    )
    return instance


def test_load_pc_sampling_gate(tmp_path: Path) -> None:
    """PC sampling loads whenever it was collected, else it is None."""
    write_results_json(
        tmp_path / "42_ps_file_results.json", **sample_tool_data_kwargs()
    )
    instance = make_db_analysis(str(tmp_path))

    instance._profiling_config = {"pc_sampling": True, "filter_blocks": ["2"]}  # mixed
    assert instance.pc_sampling_collected() is True
    assert instance.pc_sampling_only() is False
    mixed = instance.load_collected_pc_samples(str(tmp_path))
    assert [process_samples.pid for process_samples in mixed] == [42]

    instance._profiling_config = {"pc_sampling": True, "filter_blocks": []}  # only
    assert instance.pc_sampling_only() is True
    sampling_only = instance.load_collected_pc_samples(str(tmp_path))
    assert [process_samples.pid for process_samples in sampling_only] == [42]

    instance._profiling_config = {"filter_blocks": ["2"]}  # counters only
    assert instance.pc_sampling_collected() is False
    assert instance.load_collected_pc_samples(str(tmp_path)) == []


def test_pc_sampling_multiprocess_dispatch_statistics_include_every_row(
    tmp_path: Path,
) -> None:
    """Include every process-local dispatch in workload statistics."""
    workload = schema.Workload()
    args = argparse.Namespace(time_unit="ns", pc_sampling_rows=10)
    instance = make_db_analysis(str(tmp_path))

    instance.build_pc_sampling_only_workload(
        workload,
        str(tmp_path),
        args,
        [
            pc_samples_from_sdk_json(tool_data, [])
            for tool_data in make_multiprocess_dispatch_tool_data()
        ],
        "stochastic",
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
    args = argparse.Namespace(time_unit="ns", pc_sampling_rows=10)
    instance = make_db_analysis(str(tmp_path))

    instance.build_pc_sampling_only_workload(
        workload,
        str(tmp_path),
        args,
        [
            pc_samples_from_sdk_json(tool_data, [])
            for tool_data in make_multiprocess_dispatch_tool_data()
        ],
        "stochastic",
    )

    # Dispatch 3 is the second process's only dispatch; before renumbering it
    # shared id 1 with the first process and both were selected.
    kernel_top = workload.dfs[PMC_KERNEL_TOP_TABLE_ID].iloc[0]
    assert kernel_top["Count"] == 1
    assert kernel_top["Sum(ns)"] == 30
    dispatch_info = workload.dfs[PMC_DISPATCH_INFO_TABLE_ID]
    assert dispatch_info["Dispatch_ID"].tolist() == [3]
    assert dispatch_info["PID"].tolist() == [202]


def test_build_pc_sampling_only_workload_fills_pc_sampling_table(
    tmp_path: Path,
) -> None:
    """The PC sampling table is stored on the workload."""
    workload = schema.Workload()
    args = argparse.Namespace(time_unit="ns", pc_sampling_rows=10)
    instance = make_db_analysis(str(tmp_path))

    instance.build_pc_sampling_only_workload(
        workload,
        str(tmp_path),
        args,
        [pc_samples_from_sdk_json(make_tool_data(**sample_tool_data_kwargs()), [])],
        "stochastic",
    )

    assert not workload.pc_sampling.empty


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
        weigh_records(records_df),
        group_by=["code_object_id", "code_object_offset"],
        sys_info={},
        total_weight=None,
    )
    assert aggregated.iloc[0]["inst_type"] == {"VALU": 2, "FLAT": 1}


def test_normalize_missing_tool_data_returns_empty() -> None:
    """An empty tool record yields no code-object records."""
    assert (
        load_aggregated_pc_sampling(
            pc_samples_from_sdk_json(make_tool_data(), []), {}, total_weight=None
        )
        == []
    )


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
    records = {
        r.code_object_id: r
        for r in load_aggregated_pc_sampling(
            pc_samples_from_sdk_json(tool_data, []), {}, total_weight=None
        )
    }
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
    lines = load_aggregated_pc_sampling(
        pc_samples_from_sdk_json(tool_data, []), {}, total_weight=None
    )[0].instruction_lines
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
    line = load_aggregated_pc_sampling(
        pc_samples_from_sdk_json(tool_data, []), {}, total_weight=None
    )[0].instruction_lines[0]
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
    line = load_aggregated_pc_sampling(
        pc_samples_from_sdk_json(tool_data, []), {}, total_weight=None
    )[0].instruction_lines[0]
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
    record = load_aggregated_pc_sampling(
        pc_samples_from_sdk_json(tool_data, []), {}, total_weight=None
    )[0]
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
    instance._profiling_config = {"pc_sampling": True, "filter_blocks": []}
    result = instance.calc_dispatch_data({
        str(tmp_path): [pc_samples_from_sdk_json(tool_data, [])]
    })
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
    instance._profiling_config = {"pc_sampling": True, "filter_blocks": []}

    with patch("pc_sampling.pc_samples.console_warning") as warning:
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
    instance._profiling_config = {"pc_sampling": True, "filter_blocks": []}

    result = instance.calc_dispatch_data({
        str(tmp_path): [
            pc_samples_from_sdk_json(tool_data, [])
            for tool_data in make_multiprocess_dispatch_tool_data()
        ]
    })

    df = result[str(tmp_path)]
    assert df["kernel_name"].tolist() == ["vecCopy", "vecCopy", "vecCopy"]
    assert df["dispatch_id"].tolist() == [1, 2, 3]


# ═══════════════════════════════════════════════════════════════
# Hole, active and hotspot
# ═══════════════════════════════════════════════════════════════


def test_worked_example_of_the_tutorial_gives_its_percents() -> None:
    """The percents of the tutorial's worked example, for each line and the kernel."""
    process_samples = make_stochastic_process(
        make_stochastic_samples(TUTORIAL_SAMPLES), {7: "kernel"}
    )
    total_weight = total_sample_weight([process_samples], "gfx942")

    (code_object,) = load_aggregated_pc_sampling(
        process_samples, GFX942_SYS_INFO, total_weight
    )
    buffer_load, waitcnt = code_object.instruction_lines

    assert total_weight == 168
    assert buffer_load.hardware_instruction_type == "VMEM_TEX"
    assert percents_of(buffer_load) == (76.2, 28.6, 19.0)
    assert waitcnt.hardware_instruction_type is None
    assert percents_of(waitcnt) == (23.8, 4.8, 0.0)
    assert percents_of(aggregate_instruction_lines(code_object.instruction_lines)) == (
        100.0,
        33.3,
        19.0,
    )


def test_percents_are_shares_of_the_weight_of_every_process() -> None:
    """A process's percents use the total of all processes of the workload."""
    processes = [
        make_stochastic_process(
            make_stochastic_samples(TUTORIAL_SAMPLES[:1]), {7: "kernel"}, pid=pid
        )
        for pid in (100, 101)
    ]
    total_weight = total_sample_weight(processes, "gfx942")

    (code_object,) = load_aggregated_pc_sampling(
        processes[0], GFX942_SYS_INFO, total_weight
    )

    assert total_weight == 64
    assert code_object.instruction_lines[0].hotspot_percent == 50


@pytest.mark.parametrize("gpu_arch", ["gfx90a", None])
def test_samples_without_a_sample_classifier_have_no_weight(gpu_arch) -> None:
    """Only a GPU with a sample classifier gets percents."""
    samples = make_stochastic_samples(TUTORIAL_SAMPLES)
    process_samples = make_stochastic_process(
        samples.assign(
            pipeline=map_raw_types_to_pipelines(samples["inst_type"], gpu_arch)
        ),
        {7: "kernel"},
    )

    (code_object,) = load_aggregated_pc_sampling(
        process_samples, {**GFX942_SYS_INFO, "gpu_arch": gpu_arch}, 168
    )

    assert total_sample_weight([process_samples], gpu_arch) is None
    assert [
        (line.hotspot_percent, line.hardware_instruction_type)
        for line in code_object.instruction_lines
    ] == [(None, None), (None, None)]


def test_hardware_instruction_type_is_the_pipeline_of_the_most_common_raw_type():
    """NO_INST samples do not count. A tie goes to the raw type that sorts first."""
    samples = make_stochastic_samples([
        (0x10, "BRANCH_TAKEN", None, 1, (), (), 32),
        (0x10, "BRANCH_TAKEN", None, 1, (), (), 32),
        (0x10, "SCALAR", None, 1, (), (), 32),
        (0x10, "NO_INST", "ALU_DEPENDENCY", 0, (), (), 32),
        (0x10, "NO_INST", "ALU_DEPENDENCY", 0, (), (), 32),
        (0x10, "NO_INST", "ALU_DEPENDENCY", 0, (), (), 32),
        (0x20, "VALU", None, 1, (), (), 32),
        (0x20, "MATRIX", None, 1, (), (), 32),
        (0x30, "NO_INST", "WAITCNT", 0, (), (), 32),
    ])

    hardware_instruction_types = pick_hardware_instruction_types(samples)

    assert hardware_instruction_types.fillna("").tolist() == [
        *(["MISC"] * 6),
        "MATRIX",
        "MATRIX",
        "",
    ]


def test_active_threads_weighs_each_sample_by_its_wave_count() -> None:
    """Active threads is what an average wave sees. Wave occupancy is not weighed."""
    samples = pd.concat(
        [
            make_stochastic_samples(
                [(0x10, "VALU", None, 1, ("valu",), (), 1)], active_lanes=16
            ),
            make_stochastic_samples([(0x10, "VALU", None, 1, ("valu",), (), 32)]),
        ],
        ignore_index=True,
    )
    process_samples = make_stochastic_process(samples, {7: "kernel"})

    (code_object,) = load_aggregated_pc_sampling(
        process_samples,
        GFX942_SYS_INFO,
        total_sample_weight([process_samples], "gfx942"),
    )
    (line,) = code_object.instruction_lines

    assert line.active_thread_percent == pytest.approx((16 + 32 * 64) / 33 / 64 * 100)
    assert line.wave_occupancy_percent == pytest.approx((1 + 32) / 2 / 32 * 100)


def test_aggregate_instruction_lines_sums_percents_and_weighs_active_threads():
    """Active threads of a group is weighed by hotspot percent where it exists."""
    records = [
        make_instruction_line_record(
            10,
            5,
            {},
            25.0,
            50.0,
            hole_percent=1.0,
            active_percent=2.0,
            hotspot_percent=10.0,
        ),
        make_instruction_line_record(
            30,
            5,
            {},
            75.0,
            50.0,
            hole_percent=3.0,
            active_percent=4.0,
            hotspot_percent=30.0,
        ),
    ]

    counts = aggregate_instruction_lines(records)

    assert (counts.hole_percent, counts.active_percent, counts.hotspot_percent) == (
        4.0,
        6.0,
        40.0,
    )
    assert counts.active_thread_percent == pytest.approx((25 * 10 + 75 * 30) / 40)


def test_sum_pipeline_active_percent_sums_the_lines_of_one_pipeline() -> None:
    """A pipeline without lines has 0. Lines without active percents give None."""
    records = [
        make_instruction_line_record(1, 1, {}, None, None, active_percent=2.0)._replace(
            hardware_instruction_type="VALU"
        ),
        make_instruction_line_record(1, 1, {}, None, None, active_percent=3.0)._replace(
            hardware_instruction_type="VALU"
        ),
        make_instruction_line_record(1, 1, {}, None, None, active_percent=4.0)._replace(
            hardware_instruction_type="SCALAR"
        ),
    ]

    assert sum_pipeline_active_percent(records, "VALU") == 5.0
    assert sum_pipeline_active_percent(records, "MATRIX") == 0
    assert (
        sum_pipeline_active_percent(
            [make_instruction_line_record(1, 1, {}, None, None)], "VALU"
        )
        is None
    )


def test_load_pc_sampling_data_kernel_filter_keeps_the_percents() -> None:
    """The total covers the kernels that -k filters out."""
    samples = pd.concat(
        [
            make_stochastic_samples(
                [(0x10, "VALU", None, 1, ("valu",), (), 32)], kernel_id=7
            ),
            make_stochastic_samples(
                [(0x20, "MATRIX", None, 1, ("matrix",), (), 32)] * 3, kernel_id=8
            ),
        ],
        ignore_index=True,
    )
    workload = make_pc_sampling_workload("vecCopy")
    workload.sys_info = pd.DataFrame([GFX942_SYS_INFO])

    table = load_pc_sampling_data(
        workload,
        [make_stochastic_process(samples, {7: "vecCopy", 8: "vecAdd"})],
        "stochastic",
    )

    assert table[
        [
            "Kernel_Name",
            "hotspot_percent",
            "valu_active_percent",
            "matrix_active_percent",
        ]
    ].values.tolist() == [["vecCopy", 25.0, 25.0, 0.0]]
