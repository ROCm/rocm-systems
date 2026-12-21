# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Aggregate PC samples into instruction lines, and instruction lines into
groups such as source lines and kernels."""

from collections import Counter
from typing import Any, Dict, Hashable, List, NamedTuple, Optional

import pandas as pd

from pc_sampling.instruction_types import StallReason
from pc_sampling.pc_sample_metrics import (
    INSTRUCTION_KEY,
    WAVE_COUNT_METRICS,
    add_sample_metrics,
)
from pc_sampling.pc_samples import PcSamples, WorkloadPcSamples
from utils.logger import console_warning

SOURCE_LINE_MISSING = "N/A"

MAX_WAVE_OCCUPANCY_PERCENT = 100.0

PERCENT_COLUMNS = [f"{metric}_percent" for metric in WAVE_COUNT_METRICS]
# The columns of each group that aggregate_pc_sample_records returns
AGGREGATED_COLUMNS = [
    "count",
    "issue_count",
    "stall_count",
    "stall_reason",
    "sdk_instruction_type",
    "active_thread_percent",
    "wave_occupancy_percent",
    "hardware_instruction_type",
    "sample_waves",
    *PERCENT_COLUMNS,
]
# The columns of instruction lines that hold no value until a sample sets them
INSTRUCTION_LINE_DTYPES = {
    "issue_count": "Int64",
    "stall_count": "Int64",
    "active_thread_percent": "Float64",
    "wave_occupancy_percent": "Float64",
    "sample_waves": "Float64",
    **{column: "Float64" for column in PERCENT_COLUMNS},
}


class InstructionLineRecord(NamedTuple):
    """One sampled offset attributed to one kernel, with aggregated counts."""

    code_object_offset: int
    kernel_name: Optional[str]
    instruction: Optional[str]
    source: str
    total_count: int
    # Host trap samples do not say whether the wave issued.
    issue_count: Optional[int]
    stall_count: Optional[int]
    stall_reasons: Dict[str, int]
    sdk_instruction_types: Dict[str, int]
    active_thread_percent: Optional[float]
    wave_occupancy_percent: Optional[float]
    # The execution pipeline reported by the hardware for the instruction
    hardware_instruction_type: Optional[str]
    # The waves that the samples stand for. A group averages the active threads
    # of its instruction lines in proportion to these waves.
    sample_waves: float
    # Percents of the waves of all samples of the workload: the waves that were
    # lost (hole), that issued (active), all of them (hotspot), and those that
    # issued on the VALU and MATRIX execution pipelines.
    hole_percent: Optional[float]
    active_percent: Optional[float]
    hotspot_percent: Optional[float]
    valu_active_percent: Optional[float]
    matrix_active_percent: Optional[float]


class CodeObjectRecord(NamedTuple):
    """A code object and the sampled instruction lines it owns."""

    code_object_id: int
    load_base: Optional[int]
    instruction_lines: List[InstructionLineRecord]


class ProcessRecord(NamedTuple):
    """The sampled code objects of one process."""

    pid: int
    code_objects: List[CodeObjectRecord]


class SampleCountsRecord(NamedTuple):
    """The PC sampling counts of a group of instruction lines, such as one source
    line or one kernel."""

    total_count: int
    issue_count: Optional[int]
    stall_count: Optional[int]
    stall_reasons: Dict[str, int]
    active_thread_percent: Optional[float]
    wave_occupancy_percent: Optional[float]
    hole_percent: Optional[float]
    active_percent: Optional[float]
    hotspot_percent: Optional[float]
    valu_active_percent: Optional[float]
    matrix_active_percent: Optional[float]


def aggregate_pc_sampling(
    workload: WorkloadPcSamples, sys_info: Dict[str, Any]
) -> List[ProcessRecord]:
    """Aggregate the samples of every process of a workload into instruction lines.

    Each sample is grouped by code object, offset and kernel. Every hole, active
    and hotspot percent is a share of the waves of all samples of the workload,
    so the share of a kernel does not change when -k filters other kernels out.
    """
    workload = add_sample_metrics(workload)
    _warn_about_lanes_beyond_wave_size(workload, sys_info)
    total_waves = sum(
        process_samples.samples["hotspot_waves"].sum()
        for process_samples in workload.processes
    )
    return [
        ProcessRecord(
            pid=process_samples.pid,
            code_objects=_aggregate_process(process_samples, sys_info, total_waves),
        )
        for process_samples in workload.processes
    ]


def aggregate_pc_sample_records(
    samples: pd.DataFrame,
    group_by: List[str],
    sys_info: Dict[str, Any],
    total_waves: float,
) -> pd.DataFrame:
    """Return one row of AGGREGATED_COLUMNS per group of samples.

    samples holds the columns that add_sample_metrics adds.
    """
    # All samples in a group share one kernel_id. Keep it when it is not a
    # group key.
    carried = [] if "kernel_id" in group_by else ["kernel_id"]
    samples = samples.assign(
        # wave_issued is 1 when the wave issued, so 1 - wave_issued counts stalls.
        stalled=1 - samples["wave_issued"],
        # Each sample adds its active lanes once per wave that it stands for.
        lane_waves=samples["active_lanes"] * samples["sample_waves"],
        lane_sample_waves=samples["sample_waves"].where(
            samples["active_lanes"].notna()
        ),
    )
    # dropna=False keeps the samples of an unmapped kernel_id.
    groups = samples.groupby(group_by, dropna=False)
    summed_columns = [
        "wave_issued",
        "stalled",
        "sample_waves",
        "lane_waves",
        "lane_sample_waves",
        *(f"{metric}_waves" for metric in WAVE_COUNT_METRICS),
    ]
    aggregated = groups.agg(
        count=("code_object_offset", "size"),
        stall_reason=("stall_reason", _count_stall_reasons),
        sdk_instruction_type=("sdk_instruction_type", _count_values),
        mean_wave_count=("wave_count", "mean"),
        # All samples of a group share one instruction.
        hardware_instruction_type=("execution_pipeline", "first"),
        **{column: (column, "first") for column in carried},
    ).join(groups[summed_columns].sum(min_count=1))

    # A spec missing from sysinfo.csv leaves the percent that it divides unknown.
    wave_size, max_waves_per_cu = pd.to_numeric(
        pd.Series([sys_info.get("wave_size"), sys_info.get("max_waves_per_cu")]),
        errors="coerce",
    ).astype("Float64")
    # A workload without stochastic samples has no waves to share out.
    percent_per_wave = 100 / total_waves if total_waves else pd.NA
    aggregated = aggregated.assign(
        issue_count=aggregated["wave_issued"],
        stall_count=aggregated["stalled"],
        active_thread_percent=aggregated["lane_waves"]
        / aggregated["lane_sample_waves"]
        / wave_size
        * 100,
        wave_occupancy_percent=(
            aggregated["mean_wave_count"] / max_waves_per_cu * 100
        ).clip(upper=MAX_WAVE_OCCUPANCY_PERCENT),
        **{
            f"{metric}_percent": aggregated[f"{metric}_waves"] * percent_per_wave
            for metric in WAVE_COUNT_METRICS
        },
    )
    return aggregated.reset_index()[[*group_by, *AGGREGATED_COLUMNS, *carried]]


def enrich_with_metadata(
    aggregated_df: pd.DataFrame,
    pc_samples: PcSamples,
    attach: set[str],
) -> pd.DataFrame:
    """Add the columns named in attach, looked up in pc_samples."""
    df = aggregated_df.copy()
    sampled_instructions = [
        pc_samples.instructions.get((code_object_id, code_object_offset), (None, None))
        for code_object_id, code_object_offset in zip(
            df["code_object_id"], df["code_object_offset"]
        )
    ]

    if "instruction" in attach:
        df["instruction"] = [instruction for instruction, _ in sampled_instructions]
    if "source_line" in attach:
        # A missing source line becomes "N/A", not "". The caller then trims
        # only real text, and the display keeps the column.
        df["source_line"] = [
            source if source else SOURCE_LINE_MISSING
            for _, source in sampled_instructions
        ]
    if "kernel_name" in attach:
        kernel_id_to_name = dict(
            zip(pc_samples.kernels["kernel_id"], pc_samples.kernels["kernel_name"])
        )
        # .get (not .map) so an unmapped kernel_id yields None, not NaN.
        df["kernel_name"] = df["kernel_id"].apply(kernel_id_to_name.get)

    return df


def aggregate_instruction_line_groups(
    lines_by_group: Dict[Hashable, List[InstructionLineRecord]],
) -> Dict[Hashable, SampleCountsRecord]:
    """Aggregate each group of instruction lines, such as one source line or one
    kernel.

    Counts and percents are sums. Active threads is averaged over the waves that
    the samples stand for, and wave occupancy over the samples.
    """
    group_keys = list(lines_by_group)
    lines = pd.DataFrame(
        [record for records in lines_by_group.values() for record in records],
        columns=InstructionLineRecord._fields,
    ).astype(INSTRUCTION_LINE_DTYPES)
    # Each instruction line adds its average once per wave or sample behind it.
    lines = lines.assign(
        group=[
            position
            for position, records in enumerate(lines_by_group.values())
            for _ in records
        ],
        thread_numerator=lines["active_thread_percent"] * lines["sample_waves"],
        thread_denominator=lines["sample_waves"].where(
            lines["active_thread_percent"].notna()
        ),
        occupancy_numerator=lines["wave_occupancy_percent"] * lines["total_count"],
        occupancy_denominator=lines["total_count"].where(
            lines["wave_occupancy_percent"].notna()
        ),
    )
    groups = lines.groupby("group")
    sums = groups[
        [
            "total_count",
            "issue_count",
            "stall_count",
            "thread_numerator",
            "thread_denominator",
            "occupancy_numerator",
            "occupancy_denominator",
            *PERCENT_COLUMNS,
        ]
    ].sum(min_count=1)
    aggregated = sums.assign(
        stall_reasons=groups["stall_reasons"].agg(_sum_counts),
        active_thread_percent=sums["thread_numerator"] / sums["thread_denominator"],
        wave_occupancy_percent=sums["occupancy_numerator"]
        / sums["occupancy_denominator"],
    )
    return {
        group_keys[position]: SampleCountsRecord(**{
            field: getattr(row, field) for field in SampleCountsRecord._fields
        })
        for position, row in zip(aggregated.index, _with_none_for_missing(aggregated))
    }


def _warn_about_lanes_beyond_wave_size(
    workload: WorkloadPcSamples, sys_info: Dict[str, Any]
) -> None:
    """Warn once when a sample has more active lanes than the wave size of the GPU."""
    wave_size = pd.to_numeric(sys_info.get("wave_size"), errors="coerce")
    # rocminfo reports one wave size per GPU, so a wave64 kernel on a GPU that
    # reports 32 shows twice its true active threads.
    if any(
        (process_samples.samples["active_lanes"] > wave_size).any()
        for process_samples in workload.processes
    ):
        console_warning(
            "PC sampling: some samples have more active lanes than the wave size "
            f"of {wave_size} that rocminfo reports for this GPU. Their kernels were "
            "built for wave64, so their active_thread_percent is twice the true "
            "value."
        )


def _aggregate_process(
    process_samples: PcSamples, sys_info: Dict[str, Any], total_waves: float
) -> List[CodeObjectRecord]:
    """Build the code object records of one process.

    Samples are grouped by code object, offset and kernel, so each instruction
    line belongs to the kernel of its dispatch.
    """
    aggregated = enrich_with_metadata(
        aggregate_pc_sample_records(
            process_samples.samples,
            group_by=[*INSTRUCTION_KEY, "kernel_id"],
            sys_info=sys_info,
            total_waves=total_waves,
        ),
        process_samples,
        attach={"instruction", "source_line", "kernel_name"},
    )
    return [
        CodeObjectRecord(
            code_object_id=int(code_object_id),
            load_base=process_samples.load_bases.get(code_object_id),
            instruction_lines=[
                InstructionLineRecord(
                    code_object_offset=row.code_object_offset,
                    kernel_name=row.kernel_name,
                    instruction=row.instruction,
                    source=row.source_line,
                    total_count=row.count,
                    issue_count=row.issue_count,
                    stall_count=row.stall_count,
                    stall_reasons=row.stall_reason or {},
                    sdk_instruction_types=row.sdk_instruction_type or {},
                    active_thread_percent=row.active_thread_percent,
                    wave_occupancy_percent=row.wave_occupancy_percent,
                    hardware_instruction_type=row.hardware_instruction_type,
                    sample_waves=row.sample_waves,
                    **{column: getattr(row, column) for column in PERCENT_COLUMNS},
                )
                for row in _with_none_for_missing(code_object_lines)
            ],
        )
        for code_object_id, code_object_lines in aggregated.groupby(
            "code_object_id", dropna=False
        )
    ]


def _with_none_for_missing(frame: pd.DataFrame) -> List[Any]:
    """Return the rows of a frame as named tuples, with None for missing values."""
    return list(frame.astype(object).where(frame.notna(), None).itertuples(index=False))


def _count_stall_reasons(stall_reasons: pd.Series) -> Optional[Dict[str, int]]:
    """Count the stall reasons of a group, most frequent first.

    None for host trap samples, which have no stall reasons. A reason outside
    StallReason is dropped.
    """
    present = stall_reasons.dropna()
    if present.empty:
        return None
    return (
        present[present.isin([reason.value for reason in StallReason])]
        .value_counts()
        .to_dict()
    )


def _count_values(values: pd.Series) -> Optional[Dict[str, int]]:
    """Count the values of a group, most frequent first. None when all are missing."""
    present = values.dropna()
    if present.empty:
        return None
    return present.value_counts().to_dict()


def _sum_counts(counts: pd.Series) -> Dict[str, int]:
    """Sum the counts of several {name: count} dicts, name by name."""
    total = Counter()
    for count_by_name in counts:
        total.update(count_by_name)
    return dict(total)
