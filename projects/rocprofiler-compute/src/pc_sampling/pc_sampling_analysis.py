# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""PC sampling analysis utilities.

Helpers that aggregate the samples of a PcSamplingProcess into instruction
lines.
"""

from collections import Counter
from typing import Any, Callable, Dict, List, NamedTuple, Optional

import numpy as np
import pandas as pd

from pc_sampling.pc_sampling_process import PcSamplingProcess
from utils.logger import console_warning

PC_SAMPLING_NOT_ISSUE_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_"
PC_SAMPLING_INST_TYPE_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_"

# Canonical not-issued stall reasons (rocprofiler-sdk enum, prefix stripped).
# Reasons outside this set are dropped during aggregation.
STALL_REASON_KEYS = frozenset({
    "NONE",
    "NO_INSTRUCTION_AVAILABLE",
    "ALU_DEPENDENCY",
    "WAITCNT",
    "INTERNAL_INSTRUCTION",
    "BARRIER_WAIT",
    "ARBITER_NOT_WIN",
    "ARBITER_WIN_EX_STALL",
    "OTHER_WAIT",
    "SLEEP_WAIT",
    "LAST",
})

SOURCE_LINE_MISSING = "N/A"

MAX_ACTIVE_THREAD_PERCENT = 100.0
MAX_WAVE_OCCUPANCY_PERCENT = 100.0

# A kernel built for wave64 running on a device that reports a wave size of 32
# sets more lanes than that size. Nothing in the sampled data says which wave
# size a kernel was built for, so the percentage is capped and warned about once.
WAVE_SIZE_CLAMP_WARNED = False


class InstructionLineRecord(NamedTuple):
    """One sampled offset attributed to one kernel, with aggregated counts."""

    code_object_offset: int
    kernel_name: Optional[str]
    instruction: Optional[str]
    source: str
    total_count: int
    issue_count: Optional[int]
    stall_count: Optional[int]
    stall_reasons: dict[str, int]
    inst_types: dict[str, int]
    active_thread_percent: Optional[float]
    wave_occupancy_percent: Optional[float]


class CodeObjectRecord(NamedTuple):
    """A code object and the sampled instruction lines it owns."""

    code_object_id: int
    load_base: Optional[int]
    instruction_lines: list[InstructionLineRecord]


class SampleCountsRecord(NamedTuple):
    """The PC sampling counts of a group of instruction lines, such as one source
    line or one kernel."""

    total_count: int
    issue_count: Optional[int]
    stall_count: Optional[int]
    stall_reasons: Dict[str, int]
    active_thread_percent: Optional[float]
    wave_occupancy_percent: Optional[float]


def aggregate_pc_sample_records(
    records_df: pd.DataFrame,
    group_by: list[str],
    sys_info: dict[str, Any],
) -> pd.DataFrame:
    """Group normalized records into per-group counts, stall reasons, inst types."""
    # kernel_id is constant within a group; carry the first when it is not a
    # group key.
    carried = [column for column in ("kernel_id",) if column not in group_by]
    if records_df.empty:
        return pd.DataFrame(
            columns=[
                *group_by,
                "count",
                "issue_count",
                "stall_count",
                "stall_reason",
                "inst_type",
                "active_thread_percent",
                "wave_occupancy_percent",
                *carried,
            ]
        )

    records_with_active_lanes = records_df.assign(
        active_lanes=_count_set_bits(records_df["exec_mask"])
    )
    aggregations = {
        "count": ("code_object_offset", "size"),
        "issue_count": ("wave_issued", _aggregate_issue_count),
        "stall_count": ("wave_issued", _aggregate_stall_count),
        "stall_reason": ("stall_reason", _aggregate_stall_reason),
        "inst_type": ("inst_type", _aggregate_inst_type),
        # mean skips missing values, so a sample without the field does not
        # count against the ones that have it.
        "active_thread_percent": ("active_lanes", "mean"),
        "wave_occupancy_percent": ("wave_cnt", "mean"),
    }
    for column in carried:
        aggregations[column] = (column, "first")

    # dropna=False keeps samples whose kernel_id is unmapped (None) instead of
    # silently dropping them from the all-kernel view.
    aggregated = records_with_active_lanes.groupby(
        group_by, as_index=False, dropna=False
    ).agg(**aggregations)

    # A spec missing from sysinfo.csv reads as NaN, which carries through the
    # division and leaves that percentage unknown.
    wave_size = pd.to_numeric(sys_info.get("wave_size"), errors="coerce")
    max_waves_per_cu = pd.to_numeric(sys_info.get("max_waves_per_cu"), errors="coerce")
    active_thread_percent = aggregated["active_thread_percent"] / wave_size * 100

    global WAVE_SIZE_CLAMP_WARNED
    if (
        not WAVE_SIZE_CLAMP_WARNED
        and (active_thread_percent > MAX_ACTIVE_THREAD_PERCENT).any()
    ):
        WAVE_SIZE_CLAMP_WARNED = True
        console_warning(
            "PC sampling: some instructions set more lanes than the wave size "
            "reported for this machine, so their active thread percent was "
            f"capped at {MAX_ACTIVE_THREAD_PERCENT:.0f}."
        )

    # An unknown percentage stays unknown rather than becoming a capped one.
    aggregated["active_thread_percent"] = np.minimum(
        active_thread_percent, MAX_ACTIVE_THREAD_PERCENT
    )
    wave_occupancy_percent = np.minimum(
        aggregated["wave_occupancy_percent"] / max_waves_per_cu * 100,
        MAX_WAVE_OCCUPANCY_PERCENT,
    )
    # np.minimum on an object-dtype NaN silently replaces it with the bound
    # (100.0) because the underlying Python comparison nan < 100.0 is False.
    # Active thread percent is already Float64 from _count_set_bits; wave
    # occupancy comes from the mean of a nullable column whose raw dtype
    # depends on the input, so force both to a nullable float type so that
    # NaN stays NaN through the cap.
    aggregated["wave_occupancy_percent"] = wave_occupancy_percent.astype("Float64")
    aggregated["active_thread_percent"] = aggregated["active_thread_percent"].astype(
        "Float64"
    )
    return aggregated


def enrich_with_metadata(
    aggregated_df: pd.DataFrame,
    process: PcSamplingProcess,
    attach: set[str],
) -> pd.DataFrame:
    """Attach the columns named in *attach*, looked up in *process*."""
    df = aggregated_df.copy()
    sampled_instructions = [
        process.instructions.get((code_object_id, code_object_offset), (None, None))
        for code_object_id, code_object_offset in zip(
            df["code_object_id"], df["code_object_offset"]
        )
    ]

    if "instruction" in attach:
        df["instruction"] = [instruction for instruction, _ in sampled_instructions]
    if "source_line" in attach:
        # Keep the raw comment; "N/A" (not "") when empty or unknown so the
        # caller trims real strings and display code keeps the column.
        df["source_line"] = [
            source if source else SOURCE_LINE_MISSING
            for _, source in sampled_instructions
        ]
    if "kernel_name" in attach:
        kernel_id_to_name = dict(
            zip(process.kernels["kernel_id"], process.kernels["kernel_name"])
        )
        # .get (not .map) so an unmapped kernel_id yields None, not NaN.
        df["kernel_name"] = df["kernel_id"].apply(kernel_id_to_name.get)

    return df


def load_aggregated_pc_sampling(
    process: PcSamplingProcess,
    sys_info: dict[str, Any],
) -> list[CodeObjectRecord]:
    """Build the normalized code-object tree the analysis DB inserts.

    Runs aggregate -> enrich, grouping samples by
    (code_object_id, offset, kernel_id) so each line is attributed to the kernel
    its dispatch ran, then adds the load_base of each code object.
    """
    aggregated_df = aggregate_pc_sample_records(
        process.samples,
        group_by=["code_object_id", "code_object_offset", "kernel_id"],
        sys_info=sys_info,
    )
    aggregated_df = enrich_with_metadata(
        aggregated_df,
        process,
        attach={"instruction", "source_line", "kernel_name"},
    )

    records = []
    for code_object_id, group in aggregated_df.groupby("code_object_id", dropna=False):
        records.append(
            CodeObjectRecord(
                code_object_id=int(code_object_id),
                load_base=process.load_bases.get(code_object_id),
                instruction_lines=[
                    _to_instruction_line_record(row) for row in group.itertuples()
                ],
            )
        )
    return records


def aggregate_instruction_lines(
    instruction_records: List[InstructionLineRecord],
) -> SampleCountsRecord:
    """Aggregate the counts of a group of instruction lines.

    Counts and stall reasons are summed. Each percentage is averaged, weighted
    by the sample count of each instruction line. An instruction line without
    the percentage adds no weight.
    """
    stall_reasons = Counter()
    for instruction_record in instruction_records:
        stall_reasons.update(instruction_record.stall_reasons)

    return SampleCountsRecord(
        total_count=sum(record.total_count for record in instruction_records),
        issue_count=_sum_known([record.issue_count for record in instruction_records]),
        stall_count=_sum_known([record.stall_count for record in instruction_records]),
        stall_reasons=dict(stall_reasons),
        active_thread_percent=_sample_weighted_average(
            instruction_records, lambda record: record.active_thread_percent
        ),
        wave_occupancy_percent=_sample_weighted_average(
            instruction_records, lambda record: record.wave_occupancy_percent
        ),
    )


def _sum_known(counts: List[Optional[int]]) -> Optional[int]:
    """Return the sum of the known counts, or None when no count is known."""
    known_counts = [count for count in counts if count is not None]
    return sum(known_counts) if known_counts else None


def _sample_weighted_average(
    instruction_records: List[InstructionLineRecord],
    percent_of: Callable[[InstructionLineRecord], Optional[float]],
) -> Optional[float]:
    """Average one percentage of instruction lines, weighted by sample count."""
    weighted_percents = [
        (percent_of(record), record.total_count)
        for record in instruction_records
        if percent_of(record) is not None
    ]
    if not weighted_percents:
        return None
    return sum(percent * count for percent, count in weighted_percents) / sum(
        count for _, count in weighted_percents
    )


def _to_instruction_line_record(row: Any) -> InstructionLineRecord:  # noqa: ANN401
    """Convert one aggregated dataframe row into an InstructionLineRecord."""
    return InstructionLineRecord(
        code_object_offset=int(row.code_object_offset),
        kernel_name=row.kernel_name,
        instruction=row.instruction,
        source=row.source_line,
        total_count=int(row.count),
        issue_count=None if pd.isna(row.issue_count) else int(row.issue_count),
        stall_count=None if pd.isna(row.stall_count) else int(row.stall_count),
        stall_reasons={} if pd.isna(row.stall_reason) else row.stall_reason,
        inst_types={} if pd.isna(row.inst_type) else row.inst_type,
        active_thread_percent=(
            None
            if pd.isna(row.active_thread_percent)
            else float(row.active_thread_percent)
        ),
        wave_occupancy_percent=(
            None
            if pd.isna(row.wave_occupancy_percent)
            else float(row.wave_occupancy_percent)
        ),
    )


def _count_set_bits(exec_masks: pd.Series) -> pd.Series:
    """Count the set lanes of every mask, leaving missing masks missing."""
    set_bits = pd.Series(pd.NA, index=exec_masks.index, dtype="Float64")
    present = exec_masks.notna()
    masks = np.asarray(exec_masks[present], dtype=np.uint64)
    if masks.size:
        # One byte per column, so each row unpacks to the 64 bits of one mask.
        bits = np.unpackbits(masks.view(np.uint8).reshape(-1, 8), axis=1)
        set_bits[present] = bits.sum(axis=1)
    return set_bits


def _aggregate_issue_count(wave_issued: pd.Series) -> Optional[int]:
    """Sum issued waves; None when no wave_issued info exists (host_trap)."""
    if wave_issued.isnull().all():
        return None
    return int(wave_issued.sum())


def _aggregate_stall_count(wave_issued: pd.Series) -> Optional[int]:
    """Count not-issued waves; None when no wave_issued info exists (host_trap)."""
    if wave_issued.isnull().all():
        return None
    return int(wave_issued.count() - wave_issued.sum())


def _aggregate_stall_reason(stall_reason: pd.Series) -> Optional[dict[str, int]]:
    """Count valid not-issued stall reasons as a descending {reason: count} dict.

    None when no stall info exists (host_trap). Reasons outside
    ``STALL_REASON_KEYS`` (e.g. malformed or unknown enum values) are dropped.
    """
    present = stall_reason.dropna()
    if present.empty:
        return None
    stripped = present.str[len(PC_SAMPLING_NOT_ISSUE_PREFIX) :]
    valid = stripped[stripped.isin(STALL_REASON_KEYS)]
    return valid.value_counts().to_dict()


def _aggregate_inst_type(inst_type: pd.Series) -> Optional[dict[str, int]]:
    """Count sampled instruction types as a descending {type: count} dict.

    None when no inst_type info exists. The raw SDK enum prefix is stripped so
    stored values read as VALU, FLAT, NO_INST, etc.
    """
    present = inst_type.dropna()
    if present.empty:
        return None
    stripped = present.str[len(PC_SAMPLING_INST_TYPE_PREFIX) :]
    return stripped.value_counts().to_dict()
