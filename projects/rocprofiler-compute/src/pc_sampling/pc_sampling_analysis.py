# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Aggregate PC samples into instruction lines."""

from collections import Counter
from typing import Any, Callable, Dict, List, NamedTuple, Optional

import numpy as np
import pandas as pd

from pc_sampling.pc_samples import (
    ARBITER_BIT_COLUMNS,
    PC_SAMPLING_INST_TYPE_PREFIX,
    PC_SAMPLING_NOT_ISSUE_PREFIX,
    PcSamples,
)
from pc_sampling.sample_classifiers import SAMPLE_CLASSIFIER_BY_ARCH
from utils.logger import console_warning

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

# The samples of one instruction of one process share these columns.
INSTRUCTION_KEY = ["code_object_id", "code_object_offset"]
# The pipelines with an active percent of their own in the per-kernel output
KERNEL_ACTIVE_PIPELINES = ("VALU", "MATRIX")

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
    # The pipeline of the most common real raw type of the samples
    hardware_instruction_type: Optional[str]
    hole_percent: Optional[float]
    active_percent: Optional[float]
    hotspot_percent: Optional[float]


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
    hole_percent: Optional[float]
    active_percent: Optional[float]
    hotspot_percent: Optional[float]


def total_sample_weight(
    pc_samples: List[PcSamples], gpu_arch: Optional[str]
) -> Optional[float]:
    """Return the weight of all samples of all processes of a workload.

    Every hole, active and hotspot percent is a share of this total. It is None
    when no sample has a weight.
    """
    total_weight = 0.0
    for process_samples in pc_samples:
        samples = process_samples.samples
        total_weight += float(samples["wave_cnt"][_has_weight(samples, gpu_arch)].sum())
    return total_weight if total_weight > 0 else None


def weigh_samples(samples: pd.DataFrame, gpu_arch: Optional[str]) -> pd.DataFrame:
    """Add the hardware instruction type of each sample, and its weight in the
    hotspot, hole and active metrics.

    The weight of a sample is the number of waves on its CU. Only stochastic
    samples of the native tool on a GPU with a sample classifier have a weight.
    The other samples keep their weights missing.
    """
    hardware_instruction_types = pick_hardware_instruction_types(samples)
    has_weight = _has_weight(samples, gpu_arch)
    weights = samples["wave_cnt"].astype("Float64").where(has_weight)
    weighted_samples = samples.assign(
        hardware_instruction_type=hardware_instruction_types,
        hotspot_weight=weights,
        hole_weight=weights,
        active_weight=weights.where(
            samples["wave_issued"].eq(1).fillna(False), 0.0
        ).where(has_weight),
    )
    if not has_weight.any():
        return weighted_samples

    classifier = SAMPLE_CLASSIFIER_BY_ARCH[gpu_arch]
    weighed = samples[has_weight]
    sample_classes = classifier.classify_samples(
        pd.DataFrame(
            {
                "hardware_instruction_type": hardware_instruction_types[has_weight],
                "raw_type": weighed["inst_type"].str[
                    len(PC_SAMPLING_INST_TYPE_PREFIX) :
                ],
                "stall_reason": weighed["stall_reason"].str[
                    len(PC_SAMPLING_NOT_ISSUE_PREFIX) :
                ],
                **{column: weighed[column] for column in ARBITER_BIT_COLUMNS},
            },
            index=weighed.index,
        )
    )
    weighted_samples.loc[has_weight, "hole_weight"] = weights[has_weight].where(
        sample_classes["is_latency"], 0.0
    )
    return weighted_samples


def pick_hardware_instruction_types(samples: pd.DataFrame) -> pd.Series:
    """Return the hardware instruction type of the instruction of each sample.

    It is the pipeline of the most common real raw type among the samples of the
    instruction. It is missing when no sample of the instruction has a real
    type. A tie goes to the raw type whose name sorts first.
    """
    typed_samples = samples.loc[
        samples["pipeline"].notna(), [*INSTRUCTION_KEY, "inst_type", "pipeline"]
    ]
    if typed_samples.empty:
        return pd.Series(pd.NA, index=samples.index, dtype="string")

    type_counts = (
        typed_samples
        .groupby(typed_samples.columns.tolist(), observed=True)
        .size()
        .reset_index(name="count")
    )
    most_common_types = type_counts.sort_values(
        ["count", "inst_type"], ascending=[False, True], kind="stable"
    ).drop_duplicates(INSTRUCTION_KEY)
    # A left merge keeps the rows of samples in their order.
    return (
        samples[INSTRUCTION_KEY]
        .merge(
            most_common_types[[*INSTRUCTION_KEY, "pipeline"]],
            on=INSTRUCTION_KEY,
            how="left",
        )["pipeline"]
        .astype("string")
        .set_axis(samples.index)
    )


def aggregate_pc_sample_records(
    records_df: pd.DataFrame,
    group_by: list[str],
    sys_info: dict[str, Any],
    total_weight: Optional[float],
) -> pd.DataFrame:
    """Group weighed records into per-group counts, stall reasons, inst types.

    records_df holds the columns that weigh_samples adds. The hole, active and
    hotspot percents of a group are shares of total_weight.
    """
    # All samples in a group share one kernel_id. Keep it when it is not a
    # group key.
    carried = [] if "kernel_id" in group_by else ["kernel_id"]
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
                "hardware_instruction_type",
                "hole_percent",
                "active_percent",
                "hotspot_percent",
                *carried,
            ]
        )

    active_lanes = _count_set_bits(records_df["exec_mask"])
    records_with_active_lanes = records_df.assign(
        active_lanes=active_lanes,
        weighted_active_lanes=active_lanes * records_df["hotspot_weight"],
        active_lane_weight=records_df["hotspot_weight"].where(active_lanes.notna()),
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
        # All samples of a group share one instruction.
        "hardware_instruction_type": ("hardware_instruction_type", "first"),
        "weighed_sample_count": ("hotspot_weight", "count"),
        "hotspot_weight": ("hotspot_weight", "sum"),
        "hole_weight": ("hole_weight", "sum"),
        "active_weight": ("active_weight", "sum"),
        "weighted_active_lanes": ("weighted_active_lanes", "sum"),
        "active_lane_weight": ("active_lane_weight", "sum"),
    }
    for column in carried:
        aggregations[column] = (column, "first")

    # dropna=False keeps samples whose kernel_id is unmapped (None) instead of
    # silently dropping them from the all-kernel view.
    aggregated = records_with_active_lanes.groupby(
        group_by, as_index=False, dropna=False
    ).agg(**aggregations)

    # A sum over no weighed sample is 0, so it is marked unknown.
    has_weight = aggregated["weighed_sample_count"] > 0
    for metric in ("hole", "active", "hotspot"):
        aggregated[f"{metric}_percent"] = _percent_of_total(
            aggregated[f"{metric}_weight"].where(has_weight), total_weight
        )

    # A weighed group averages the active lanes of what an average wave sees.
    active_lanes = (
        aggregated["weighted_active_lanes"].astype("Float64")
        / aggregated["active_lane_weight"]
    ).where(has_weight, aggregated["active_thread_percent"])

    # A spec missing from sysinfo.csv reads as NaN, which carries through the
    # division and leaves that percentage unknown.
    wave_size = pd.to_numeric(sys_info.get("wave_size"), errors="coerce")
    max_waves_per_cu = pd.to_numeric(sys_info.get("max_waves_per_cu"), errors="coerce")
    active_thread_percent = active_lanes / wave_size * 100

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
    return aggregated.drop(
        columns=[
            "weighed_sample_count",
            "hotspot_weight",
            "hole_weight",
            "active_weight",
            "weighted_active_lanes",
            "active_lane_weight",
        ]
    )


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


def load_aggregated_pc_sampling(
    pc_samples: PcSamples,
    sys_info: dict[str, Any],
    total_weight: Optional[float],
) -> list[CodeObjectRecord]:
    """Build the code object records that the analysis database inserts.

    Samples are grouped by code object, offset and kernel, so each instruction
    line belongs to the kernel of its dispatch. total_weight is the weight of
    all samples of the workload.
    """
    aggregated_df = aggregate_pc_sample_records(
        weigh_samples(pc_samples.samples, sys_info.get("gpu_arch")),
        group_by=[*INSTRUCTION_KEY, "kernel_id"],
        sys_info=sys_info,
        total_weight=total_weight,
    )
    aggregated_df = enrich_with_metadata(
        aggregated_df,
        pc_samples,
        attach={"instruction", "source_line", "kernel_name"},
    )

    records = []
    for code_object_id, group in aggregated_df.groupby("code_object_id", dropna=False):
        records.append(
            CodeObjectRecord(
                code_object_id=int(code_object_id),
                load_base=pc_samples.load_bases.get(code_object_id),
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

    Counts, stall reasons and the hole, active and hotspot percents are summed.
    Wave occupancy is averaged, weighted by the sample count of each instruction
    line. Active threads is averaged, weighted by hotspot percent where it
    exists, else by sample count. An instruction line without the averaged
    percentage adds no weight.
    """
    stall_reasons = Counter()
    for instruction_record in instruction_records:
        stall_reasons.update(instruction_record.stall_reasons)

    hotspot_percent = _sum_known([
        record.hotspot_percent for record in instruction_records
    ])
    return SampleCountsRecord(
        total_count=sum(record.total_count for record in instruction_records),
        issue_count=_sum_known([record.issue_count for record in instruction_records]),
        stall_count=_sum_known([record.stall_count for record in instruction_records]),
        stall_reasons=dict(stall_reasons),
        active_thread_percent=_weighted_average(
            instruction_records,
            lambda record: record.active_thread_percent,
            (
                (lambda record: record.total_count)
                if hotspot_percent is None
                else (lambda record: record.hotspot_percent)
            ),
        ),
        wave_occupancy_percent=_weighted_average(
            instruction_records,
            lambda record: record.wave_occupancy_percent,
            lambda record: record.total_count,
        ),
        hole_percent=_sum_known([
            record.hole_percent for record in instruction_records
        ]),
        active_percent=_sum_known([
            record.active_percent for record in instruction_records
        ]),
        hotspot_percent=hotspot_percent,
    )


def sum_pipeline_active_percent(
    instruction_records: List[InstructionLineRecord], pipeline: str
) -> Optional[float]:
    """Return the active percent of the instruction lines of one pipeline.

    It is the sum of the active percents of the instruction lines whose
    hardware instruction type is pipeline. It is None when no instruction line
    has an active percent.
    """
    if all(record.active_percent is None for record in instruction_records):
        return None
    return sum(
        (
            record.active_percent
            for record in instruction_records
            if record.hardware_instruction_type == pipeline
            and record.active_percent is not None
        ),
        0.0,
    )


def _has_weight(samples: pd.DataFrame, gpu_arch: Optional[str]) -> pd.Series:
    """Select the samples that have a weight.

    They are the stochastic samples of the native tool on a GPU with a sample
    classifier.
    """
    if gpu_arch not in SAMPLE_CLASSIFIER_BY_ARCH:
        return pd.Series(False, index=samples.index)
    return (
        samples[ARBITER_BIT_COLUMNS].notna().all(axis=1) & samples["wave_cnt"].notna()
    )


def _percent_of_total(weights: pd.Series, total_weight: Optional[float]) -> pd.Series:
    """Return each weight as a percent of total_weight, unknown without a total."""
    if total_weight is None:
        return pd.Series(pd.NA, index=weights.index, dtype="Float64")
    return weights.astype("Float64") / total_weight * 100


def _sum_known(values: List[Optional[float]]) -> Optional[float]:
    """Return the sum of the known values, or None when no value is known."""
    known_values = [value for value in values if value is not None]
    return sum(known_values) if known_values else None


def _weighted_average(
    instruction_records: List[InstructionLineRecord],
    percent_of: Callable[[InstructionLineRecord], Optional[float]],
    weight_of: Callable[[InstructionLineRecord], Optional[float]],
) -> Optional[float]:
    """Average one percentage of instruction lines, weighted by weight_of."""
    weighted_percents = [
        (percent_of(record), weight_of(record))
        for record in instruction_records
        if percent_of(record) is not None and weight_of(record) is not None
    ]
    total_weight = sum(weight for _, weight in weighted_percents)
    if not total_weight:
        return None
    return sum(percent * weight for percent, weight in weighted_percents) / total_weight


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
        hardware_instruction_type=(
            None
            if pd.isna(row.hardware_instruction_type)
            else str(row.hardware_instruction_type)
        ),
        hole_percent=_known_float(row.hole_percent),
        active_percent=_known_float(row.active_percent),
        hotspot_percent=_known_float(row.hotspot_percent),
    )


def _known_float(value: Any) -> Optional[float]:  # noqa: ANN401
    """Return value as a float, or None when it is missing."""
    return None if pd.isna(value) else float(value)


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
