# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Classify each stochastic PC sample as issued, latency or indeterminate.

- Issued: the execution pipeline of the sampled instruction accepted an
  instruction in that cycle, from this wave or another one. The SIMD did useful
  work, so no time was lost.
- Latency: that execution pipeline accepted nothing. The time was lost, and
  hole_percent counts it.
- Indeterminate: that execution pipeline stalled, and another wave may have
  caused the stall.

An instruction without an execution pipeline, such as s_waitcnt, is issued when
any execution pipeline of the SIMD accepted an instruction.
"""

from abc import ABC, abstractmethod
from typing import ClassVar, Dict, Optional, Tuple

import pandas as pd

from pc_sampling.instruction_types import (
    ExecutionPipeline,
    SdkInstructionType,
    StallReason,
)
from pc_sampling.pc_samples import ISSUE_BIT_COLUMNS, STALL_BIT_COLUMNS


def sample_classifier_for(gpu_arch: str) -> Optional["SampleClassifier"]:
    """Return the sample classifier of a GPU, or None when it has none."""
    if gpu_arch in Gfx9SampleClassifier.GPU_ARCHS:
        return Gfx9SampleClassifier()
    return None


def _bits_by_execution_pipeline(
    samples: pd.DataFrame, bit_columns: Dict[str, str]
) -> pd.DataFrame:
    """Return one column of issue or stall bits per execution pipeline."""
    return samples[list(bit_columns.values())].set_axis(list(bit_columns), axis=1)


class SampleClassifier(ABC):
    """Classifies the stochastic PC samples of the GPUs in GPU_ARCHS."""

    GPU_ARCHS: ClassVar[Tuple[str, ...]] = ()
    # NO_INST has no execution pipeline, so it maps to None.
    EXECUTION_PIPELINE_BY_SDK_INSTRUCTION_TYPE: ClassVar[
        Dict[SdkInstructionType, Optional[ExecutionPipeline]]
    ] = {}

    def execution_pipelines(self, sdk_instruction_types: pd.Series) -> pd.Series:
        """Return the execution pipeline of each SDK instruction type.

        It is missing for NO_INST and for SDK instruction types that the
        classifier cannot map.
        """
        execution_pipeline_by_name = {
            sdk_instruction_type.value: pipeline.value if pipeline else None
            for sdk_instruction_type, pipeline in (
                self.EXECUTION_PIPELINE_BY_SDK_INSTRUCTION_TYPE.items()
            )
        }
        return sdk_instruction_types.map(execution_pipeline_by_name).astype("string")

    def unmapped_sdk_instruction_types(
        self, sdk_instruction_types: pd.Series
    ) -> pd.Series:
        """Return the number of samples of each SDK instruction type that the
        classifier cannot map."""
        mapped = [
            sdk_instruction_type.value
            for sdk_instruction_type in self.EXECUTION_PIPELINE_BY_SDK_INSTRUCTION_TYPE
        ]
        return (
            sdk_instruction_types[~sdk_instruction_types.isin(mapped)]
            .dropna()
            .value_counts()
        )

    @abstractmethod
    def classify(self, samples: pd.DataFrame) -> pd.DataFrame:
        """Return the boolean columns is_issued, is_latency and is_indeterminate.

        samples holds the execution_pipeline of the instruction of each sample,
        its sdk_instruction_type and stall_reason, and its issue and stall bits.
        """


class Gfx9SampleClassifier(SampleClassifier):
    """Classifies the stochastic PC samples of gfx942 and gfx950."""

    GPU_ARCHS = ("gfx942", "gfx950")
    EXECUTION_PIPELINE_BY_SDK_INSTRUCTION_TYPE = {
        SdkInstructionType.VALU: ExecutionPipeline.VALU,
        SdkInstructionType.MATRIX: ExecutionPipeline.MATRIX,
        SdkInstructionType.SCALAR: ExecutionPipeline.SCALAR,
        SdkInstructionType.TEX: ExecutionPipeline.VMEM_TEX,
        SdkInstructionType.LDS: ExecutionPipeline.LDS,
        SdkInstructionType.FLAT: ExecutionPipeline.FLAT,
        SdkInstructionType.MESSAGE: ExecutionPipeline.MISC,
        SdkInstructionType.BARRIER: ExecutionPipeline.MISC,
        SdkInstructionType.BRANCH_TAKEN: ExecutionPipeline.MISC,
        SdkInstructionType.BRANCH_NOT_TAKEN: ExecutionPipeline.MISC,
        SdkInstructionType.JUMP: ExecutionPipeline.MISC,
        SdkInstructionType.OTHER: ExecutionPipeline.MISC,
        SdkInstructionType.NO_INST: None,
    }

    def classify(self, samples: pd.DataFrame) -> pd.DataFrame:
        """Return the boolean columns is_issued, is_latency and is_indeterminate."""
        issued = _bits_by_execution_pipeline(samples, ISSUE_BIT_COLUMNS)
        stalled = _bits_by_execution_pipeline(samples, STALL_BIT_COLUMNS)
        # True only in the column of the execution pipeline of the instruction
        runs_instruction = pd.get_dummies(samples["execution_pipeline"]).reindex(
            columns=issued.columns, fill_value=False
        )
        instruction_pipeline_issued = (issued & runs_instruction).any(axis=1)
        instruction_pipeline_stalled = (stalled & runs_instruction).any(axis=1)
        # An execution pipeline accepted an instruction, so the SIMD did work.
        any_pipeline_accepted = (issued & ~stalled).any(axis=1)
        # This wave reported no execution pipeline, as at NO_INST when it had no
        # instruction ready, or it lost arbitration to another wave.
        stall_may_be_another_wave = self.execution_pipelines(
            samples["sdk_instruction_type"]
        ).isna() | samples["stall_reason"].isin([StallReason.ARBITER_NOT_WIN.value])
        has_pipeline = samples["execution_pipeline"].notna()

        is_issued = (instruction_pipeline_issued & ~instruction_pipeline_stalled).where(
            has_pipeline, any_pipeline_accepted
        )
        is_indeterminate = (
            has_pipeline
            & instruction_pipeline_issued
            & instruction_pipeline_stalled
            & stall_may_be_another_wave
        )
        return pd.DataFrame({
            "is_issued": is_issued,
            "is_latency": ~(is_issued | is_indeterminate),
            "is_indeterminate": is_indeterminate,
        })
