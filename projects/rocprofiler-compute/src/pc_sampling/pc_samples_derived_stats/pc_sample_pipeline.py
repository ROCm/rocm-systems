# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Pipeline of each PC sample."""

import enum

import pandas as pd


class Pipeline(enum.Flag):
    """Execution pipelines of the GPU, as bit flags."""

    NONE = enum.auto()
    VALU = enum.auto()
    MATRIX = enum.auto()
    LDS = enum.auto()
    SCALAR = enum.auto()
    VMEM_TEX = enum.auto()
    FLAT = enum.auto()
    MISC = enum.auto()


PHYSICAL_PIPELINES = [pipeline for pipeline in Pipeline if pipeline != Pipeline.NONE]

NO_INSTRUCTION = "NO_INST"

INSTRUCTION_TYPE_TO_PIPELINE = {
    NO_INSTRUCTION: Pipeline.NONE,
    "VALU": Pipeline.VALU,
    "MATRIX": Pipeline.MATRIX,
    "SCALAR": Pipeline.SCALAR,
    "FLAT": Pipeline.FLAT,
    "LDS": Pipeline.LDS,
    "TEX": Pipeline.VMEM_TEX,
    "BARRIER": Pipeline.MISC,
    "BRANCH_TAKEN": Pipeline.MISC,
    "BRANCH_NOT_TAKEN": Pipeline.MISC,
    "JUMP": Pipeline.MISC,
    "OTHER": Pipeline.MISC,
    "MESSAGE": Pipeline.MISC,
}


def issue_column_name(pipe: Pipeline) -> str:
    """Return the name of the column that tells if a pipe issued, as in issue_valu."""
    return f"issue_{pipe.name.lower()}"


def stall_column_name(pipe: Pipeline) -> str:
    """Return the name of the column that tells if a pipe stalled, as in stall_valu."""
    return f"stall_{pipe.name.lower()}"


class PCSamplePipeline:
    """Pipeline that runs the instruction of each PC sample."""

    def calculate(self, samples: pd.DataFrame) -> pd.Series:
        """Return the pipeline of each sample, from the instruction type at its PC."""
        self._check_instruction_types_are_known(samples["inst_type"])
        instruction_types = self._instruction_type_at_each_pc(samples)
        return instruction_types.map(INSTRUCTION_TYPE_TO_PIPELINE)

    @staticmethod
    def _check_instruction_types_are_known(instruction_types: pd.Series) -> None:
        unknown = set(instruction_types) - INSTRUCTION_TYPE_TO_PIPELINE.keys()
        if unknown:
            msg = f"Unknown instruction types: {sorted(unknown)}"
            raise ValueError(msg)

    @staticmethod
    def _instruction_type_at_each_pc(samples: pd.DataFrame) -> pd.Series:
        """Give every sample the first real instruction type seen at its PC."""
        real_types = samples["inst_type"].where(samples["inst_type"] != NO_INSTRUCTION)
        pc = [samples["code_object_id"], samples["code_object_offset"]]
        return real_types.groupby(pc).transform("first").fillna(NO_INSTRUCTION)
