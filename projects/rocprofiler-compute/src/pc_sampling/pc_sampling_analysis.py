# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""PC sampling analysis utilities.

Helpers for building a normalized PC sampling dataframe from a parsed
``rocprofiler-sdk-tool[0]`` dict.
"""

from collections import Counter
from typing import Any, Callable, Dict, List, NamedTuple, Optional

import numpy as np
import pandas as pd

from pc_sampling.pc_samples_derived_stats.pc_sample_classifier import (
    PCSampleClassifier,
)
from pc_sampling.pc_samples_derived_stats.pc_sample_pipeline import (
    PHYSICAL_PIPELINES,
    PCSamplePipeline,
    issue_column_name,
    stall_column_name,
)
from pc_sampling.pc_samples_derived_stats.pc_sample_weight import PCSampleWeight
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

# Normalized column of each snapshot bit that tells what the GPU pipelines did
# in the sampled cycle, mapped to the field name the SDK writes.
ARBITER_STATE_FIELDS = {
    "dual_issue_valu": "dual_issue_valu",
    **{
        issue_column_name(pipe): f"arb_state_issue_{pipe.name.lower()}"
        for pipe in PHYSICAL_PIPELINES
    },
    **{
        stall_column_name(pipe): f"arb_state_stall_{pipe.name.lower()}"
        for pipe in PHYSICAL_PIPELINES
    },
}

NORMALIZED_RECORD_COLUMNS = [
    "inst_index",
    "code_object_id",
    "code_object_offset",
    "dispatch_id",
    "kernel_id",
    "wave_issued",
    "exec_mask",
    "wave_cnt",
    "stall_reason",
    "inst_type",
    *ARBITER_STATE_FIELDS,
]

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


def detect_pc_sampling_method(tool_data: dict[str, Any]) -> Optional[str]:
    """Detect the PC sampling method from the populated buffer record array.

    Prioritizes stochastic over host_trap. Returns None when neither array
    holds any samples.
    """
    buffer_records = tool_data["buffer_records"]
    if buffer_records["pc_sample_stochastic"]:
        return "stochastic"
    if buffer_records["pc_sample_host_trap"]:
        return "host_trap"
    return None


def load_pc_sample_records(tool_data: dict[str, Any]) -> pd.DataFrame:
    """Flatten the PC sample arrays into normalized per-sample rows."""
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
        snapshot = record.get("snapshot", {})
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
                else _strip_prefix(
                    snapshot.get("stall_reason"), PC_SAMPLING_NOT_ISSUE_PREFIX
                )
            ),
            "inst_type": _strip_prefix(
                record.get("inst_type"), PC_SAMPLING_INST_TYPE_PREFIX
            ),
            **{
                column: snapshot.get(field)
                for column, field in ARBITER_STATE_FIELDS.items()
            },
        })

    df = pd.DataFrame(rows, columns=NORMALIZED_RECORD_COLUMNS)
    # The SDK writes flags as 0 or 1, and a host-trap sample has none. The
    # nullable boolean type keeps both the flag and its absence.
    flag_columns = ["wave_issued", *ARBITER_STATE_FIELDS]
    df[flag_columns] = df[flag_columns].astype("boolean")
    # A column holding both integers and missing values is inferred as float64,
    # which cannot hold a 64-bit mask exactly. UInt64 keeps every bit.
    df["exec_mask"] = pd.array([row["exec_mask"] for row in rows], dtype="UInt64")
    # When wave_cnt is always None, pandas leaves the column as object dtype,
    # and np.minimum on an object-dtype NaN silently replaces it with the
    # scalar bound (100.0) instead of preserving NaN. Float64 keeps the type
    # nullable and lets the ufunc propagate it correctly.
    df["wave_cnt"] = df["wave_cnt"].astype("Float64")
    return df


def add_sample_weight(records_df: pd.DataFrame, sys_info: dict[str, Any]) -> None:
    """Add the weight of each sample, the share of a CU's wave slots in use."""
    max_waves_per_cu = pd.to_numeric(sys_info.get("max_waves_per_cu"), errors="coerce")
    # A spec that is missing or not positive leaves the weight unknown, like
    # the other percentages that depend on it.
    if not max_waves_per_cu > 0:
        records_df["weight"] = pd.Series(pd.NA, index=records_df.index, dtype="Float64")
        return
    records_df["weight"] = PCSampleWeight(max_waves_per_cu).calculate(
        records_df["wave_cnt"]
    )


def add_sample_pipeline(records_df: pd.DataFrame) -> None:
    """Add the pipeline that runs the instruction of each sample.

    A sample without an instruction type, such as a host-trap sample, gets none.
    An instruction type that has no pipeline raises a ValueError.
    """
    has_inst_type = records_df["inst_type"].notna()
    records_df["pipeline"] = PCSamplePipeline().calculate(records_df[has_inst_type])


def add_sample_class(records_df: pd.DataFrame) -> None:
    """Add the class of each sample: latency, issued or indeterminate.

    The records need the pipeline column from add_sample_pipeline. A sample with
    no pipeline or no arbiter state, such as a host-trap sample, gets no class.
    """
    pipe_state_columns = [
        column_name(pipe)
        for pipe in PHYSICAL_PIPELINES
        for column_name in (issue_column_name, stall_column_name)
    ]
    can_classify = records_df["pipeline"].notna() & records_df[
        pipe_state_columns
    ].notna().all(axis=1)
    classifiable = records_df[can_classify].astype(
        dict.fromkeys(pipe_state_columns, bool)
    )
    records_df["sample_class"] = PCSampleClassifier().classify(classifiable)


def aggregate_pc_sample_records(
    records_df: pd.DataFrame,
    group_by: list[str],
    sys_info: dict[str, Any],
) -> pd.DataFrame:
    """Group normalized records into per-group counts, stall reasons, inst types."""
    # inst_index and kernel_id are constant within a group; carry the first when
    # they are not group keys.
    carried = [
        column for column in ("inst_index", "kernel_id") if column not in group_by
    ]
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
        active_lanes=_count_set_bits(records_df["exec_mask"]),
        # A nullable boolean column makes groupby cast the issue and stall
        # counts back to booleans, so aggregate it as plain objects.
        wave_issued=records_df["wave_issued"].astype(object),
    )
    aggregations = {
        "count": ("inst_index", "size"),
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
    tool_data: dict[str, Any],
    attach: set[str],
) -> pd.DataFrame:
    """Attach the columns named in *attach* by index into *tool_data*."""
    df = aggregated_df.copy()
    strings = tool_data["strings"]
    instructions = strings["pc_sample_instructions"]
    comments = strings["pc_sample_comments"]

    if "instruction" in attach:
        df["instruction"] = df["inst_index"].apply(
            lambda index: instructions[index] if index < len(instructions) else None
        )
    if "source_line" in attach:
        # Keep the raw comment; "N/A" (not "") when empty or out of range so the
        # caller trims real strings and display code keeps the column.
        df["source_line"] = df["inst_index"].apply(
            lambda index: (
                comments[index]
                if index < len(comments) and comments[index]
                else SOURCE_LINE_MISSING
            )
        )
    if "kernel_name" in attach:
        kernel_id_to_name = {
            symbol["kernel_id"]: symbol["formatted_kernel_name"]
            for symbol in tool_data["kernel_symbols"]
        }
        # .get (not .map) so an unmapped kernel_id yields None, not NaN.
        df["kernel_name"] = df["kernel_id"].apply(kernel_id_to_name.get)

    return df


def load_aggregated_pc_sampling(
    tool_data: dict[str, Any],
    sys_info: dict[str, Any],
) -> list[CodeObjectRecord]:
    """Build the normalized code-object tree the analysis DB inserts.

    Runs load -> aggregate -> enrich, grouping samples by
    (code_object_id, offset, kernel_id) so each line is attributed to the kernel
    its dispatch ran, then joins the code object catalog (load_base).
    """
    records_df = load_pc_sample_records(tool_data)
    add_sample_weight(records_df, sys_info)
    add_sample_pipeline(records_df)
    add_sample_class(records_df)
    aggregated_df = aggregate_pc_sample_records(
        records_df,
        group_by=["code_object_id", "code_object_offset", "kernel_id"],
        sys_info=sys_info,
    )
    aggregated_df = enrich_with_metadata(
        aggregated_df,
        tool_data,
        attach={"instruction", "source_line", "kernel_name"},
    )

    catalog = {
        code_object["code_object_id"]: code_object
        for code_object in tool_data.get("code_objects", [])
    }

    records = []
    for code_object_id, group in aggregated_df.groupby("code_object_id", dropna=False):
        catalog_entry = catalog.get(code_object_id, {})
        records.append(
            CodeObjectRecord(
                code_object_id=int(code_object_id),
                load_base=catalog_entry.get("load_base"),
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


def _strip_prefix(name: Optional[str], prefix: str) -> Optional[str]:
    """Remove the SDK enum prefix from a name, leaving a missing name missing."""
    if name is not None and name.startswith(prefix):
        return name[len(prefix) :]
    return name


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
    valid = present[present.isin(STALL_REASON_KEYS)]
    return valid.value_counts().to_dict()


def _aggregate_inst_type(inst_type: pd.Series) -> Optional[dict[str, int]]:
    """Count sampled instruction types as a descending {type: count} dict.

    None when no inst_type info exists. The loader has already stripped the SDK
    enum prefix, so stored values read as VALU, FLAT, NO_INST, etc.
    """
    present = inst_type.dropna()
    if present.empty:
        return None
    return present.value_counts().to_dict()
