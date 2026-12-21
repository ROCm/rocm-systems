# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Add to each PC sample the values that the PC sampling metrics sum.

A stochastic sample picks one wave of a compute unit (CU), and it stands for
every wave on that CU. So it counts as many times as its wave count, the number
of waves on the CU. Hotspot, active and hole sum these wave counts. A host trap
sample has no wave count, so it counts once in averages and adds nothing to
those three metrics.
"""

from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd

from pc_sampling.instruction_types import ExecutionPipeline
from pc_sampling.pc_samples import (
    ISSUE_BIT_COLUMNS,
    STALL_BIT_COLUMNS,
    PcSamples,
    WorkloadPcSamples,
)
from pc_sampling.sample_classifier import SampleClassifier, sample_classifier_for
from utils.logger import console_warning

# The samples of one instruction of one process share these columns.
INSTRUCTION_KEY = ["code_object_id", "code_object_offset"]
# Each sample adds its wave count to the column <metric>_waves of each metric.
WAVE_COUNT_METRICS = ("hole", "active", "hotspot", "valu_active", "matrix_active")


def add_sample_metrics(workload: WorkloadPcSamples) -> WorkloadPcSamples:
    """Add the metric columns to the samples of every process of a workload.

    The columns are execution_pipeline, active_lanes, sample_waves, and
    <metric>_waves for each of WAVE_COUNT_METRICS. Without a sample classifier,
    execution_pipeline, hole_waves and the VALU and MATRIX active waves stay
    missing.
    """
    classifier = _usable_sample_classifier(workload)
    if classifier is not None:
        _warn_about_unmapped_sdk_instruction_types(workload, classifier)
    return replace(
        workload,
        processes=[
            replace(
                process_samples,
                samples=_add_process_sample_metrics(process_samples, classifier),
            )
            for process_samples in workload.processes
        ],
    )


def _usable_sample_classifier(
    workload: WorkloadPcSamples,
) -> Optional[SampleClassifier]:
    """Return the sample classifier of the workload, or None with a warning.

    A workload without stochastic samples needs no classifier.
    """
    stochastic_samples = [
        process_samples.samples[process_samples.samples["wave_count"].notna()]
        for process_samples in workload.processes
    ]
    if all(samples.empty for samples in stochastic_samples):
        return None

    classifier = sample_classifier_for(workload.gpu_arch)
    if classifier is None:
        console_warning(
            "PC sampling: analyze cannot classify the samples of "
            f"{workload.gpu_arch}, so hole_percent, valu_active_percent, "
            "matrix_active_percent and the hardware instruction type stay empty."
        )
    return classifier


def _warn_about_unmapped_sdk_instruction_types(
    workload: WorkloadPcSamples, classifier: SampleClassifier
) -> None:
    """Warn once about the SDK instruction types that the classifier cannot map."""
    # Count the instruction types of all processes at once, so one warning lists
    # every instruction type that the classifier does not know.
    unmapped = classifier.unmapped_sdk_instruction_types(
        pd.concat([
            process_samples.samples["sdk_instruction_type"]
            for process_samples in workload.processes
        ])
    )
    if unmapped.empty:
        return
    console_warning(
        "PC sampling: analyze does not know these instruction types that the SDK "
        f"reported on {workload.gpu_arch}, with their sample counts: "
        + ", ".join(f"{name} ({count})" for name, count in unmapped.items())
        + ". It treats them as NO_INST."
    )


def _add_process_sample_metrics(
    process_samples: PcSamples, classifier: Optional[SampleClassifier]
) -> pd.DataFrame:
    """Return the samples of one process with the metric columns added."""
    samples = process_samples.samples
    wave_count = samples["wave_count"]
    # wave_issued is 1 for a wave that issued, 0 for one that did not, and
    # missing for a host trap sample.
    active_waves = wave_count * samples["wave_issued"]
    samples = samples.assign(
        active_lanes=_count_set_bits(samples["exec_mask"]),
        sample_waves=wave_count.fillna(1),
        hotspot_waves=wave_count,
        active_waves=active_waves,
        execution_pipeline=pd.Series(pd.NA, index=samples.index, dtype="string"),
        hole_waves=pd.Series(pd.NA, index=samples.index, dtype="Float64"),
        valu_active_waves=pd.Series(pd.NA, index=samples.index, dtype="Float64"),
        matrix_active_waves=pd.Series(pd.NA, index=samples.index, dtype="Float64"),
    )
    if classifier is None:
        return samples

    execution_pipelines = _instruction_execution_pipelines(samples, classifier)
    # The native tool writes the issue and stall bits of every stochastic sample.
    classified = (
        samples[[*ISSUE_BIT_COLUMNS.values(), *STALL_BIT_COLUMNS.values()]]
        .notna()
        .all(axis=1)
    )
    sample_classes = classifier.classify(
        samples[classified].assign(execution_pipeline=execution_pipelines[classified])
    )
    hole_waves = samples["hole_waves"].copy()
    hole_waves[classified] = wave_count[classified].where(
        sample_classes["is_latency"], 0.0
    )
    return samples.assign(
        execution_pipeline=execution_pipelines,
        hole_waves=hole_waves,
        # An instruction counts toward the active percent of its execution
        # pipeline only.
        valu_active_waves=active_waves
        * execution_pipelines.isin([ExecutionPipeline.VALU.value]),
        matrix_active_waves=active_waves
        * execution_pipelines.isin([ExecutionPipeline.MATRIX.value]),
    )


def _instruction_execution_pipelines(
    samples: pd.DataFrame, classifier: SampleClassifier
) -> pd.Series:
    """Return, for each sample, the execution pipeline of its instruction.

    It is the execution pipeline that the hardware reported most often in the
    samples of the instruction. A tie goes to the name that sorts first. It is
    missing when no sample of the instruction reported one, for example at an
    s_waitcnt, where the wave never has an instruction ready.
    """
    reported = samples[INSTRUCTION_KEY].assign(
        execution_pipeline=classifier.execution_pipelines(
            samples["sdk_instruction_type"]
        )
    )
    most_frequent = (
        reported
        .value_counts()
        .rename("count")
        .reset_index()
        .sort_values(
            ["count", "execution_pipeline"], ascending=[False, True], kind="stable"
        )
        .drop_duplicates(INSTRUCTION_KEY)
    )
    # Look up the instruction of each sample, keeping the order of the samples.
    return (
        samples[INSTRUCTION_KEY]
        .merge(most_frequent[[*INSTRUCTION_KEY, "execution_pipeline"]], how="left")[
            "execution_pipeline"
        ]
        .astype("string")
        .set_axis(samples.index)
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
