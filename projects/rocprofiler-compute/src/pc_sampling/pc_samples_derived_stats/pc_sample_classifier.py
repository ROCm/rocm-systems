# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Classification of each PC sample as latency, issued or indeterminate."""

import enum
from typing import Callable

import numpy as np
import pandas as pd

from pc_sampling.pc_samples_derived_stats.pc_sample_pipeline import (
    NO_INSTRUCTION,
    Pipeline,
    issue_column_name,
    stall_column_name,
)

ARBITER_NOT_WIN = "ARBITER_NOT_WIN"

PHYSICAL_PIPELINES = [pipeline for pipeline in Pipeline if pipeline != Pipeline.NONE]


class SampleClass(enum.Enum):
    """What a PC sample says about the pipeline it was taken in."""

    LATENCY = enum.auto()
    ISSUED = enum.auto()
    INDETERMINATE = enum.auto()


class PCSampleClassifier:
    """Classifies each PC sample from the arbiter state of the GPU pipelines."""

    def classify(self, samples: pd.DataFrame) -> pd.Series:
        """Return the result of each sample."""
        results = pd.Series(SampleClass.LATENCY, index=samples.index, dtype=object)
        results[self._is_issued(samples)] = SampleClass.ISSUED
        results[self._is_indeterminate(samples)] = SampleClass.INDETERMINATE
        return results

    def _is_issued(self, samples: pd.DataFrame) -> pd.Series:
        """Find samples whose pipeline issued without a stall.

        An internal instruction has no pipeline of its own, so any pipeline counts.
        """
        is_internal = samples["pipeline"] == Pipeline.NONE
        own_pipe_issued = self._own_pipe_state(samples, issue_column_name) & ~(
            self._own_pipe_state(samples, stall_column_name)
        )
        return pd.Series(
            np.where(
                is_internal,
                self._any_pipe_issued_without_stall(samples),
                own_pipe_issued,
            ),
            index=samples.index,
        )

    def _is_indeterminate(self, samples: pd.DataFrame) -> pd.Series:
        """Find samples where the pipeline stall cannot be blamed on the wave."""
        wave_not_to_blame = (samples["inst_type"] == NO_INSTRUCTION) | (
            samples["stall_reason"] == ARBITER_NOT_WIN
        )
        return (
            self._own_pipe_state(samples, issue_column_name)
            & self._own_pipe_state(samples, stall_column_name)
            & wave_not_to_blame
        )

    @staticmethod
    def _any_pipe_issued_without_stall(samples: pd.DataFrame) -> np.ndarray:
        issue_columns = [issue_column_name(pipe) for pipe in PHYSICAL_PIPELINES]
        stall_columns = [stall_column_name(pipe) for pipe in PHYSICAL_PIPELINES]
        issued_without_stall = (
            samples[issue_columns].to_numpy() & ~samples[stall_columns].to_numpy()
        )
        return issued_without_stall.any(axis=1)

    @staticmethod
    def _own_pipe_state(
        samples: pd.DataFrame, column_name_of: Callable[[Pipeline], str]
    ) -> pd.Series:
        """Read the issue or stall flag of the pipeline each sample ran in."""
        state = pd.Series(False, index=samples.index)
        for pipe in PHYSICAL_PIPELINES:
            is_pipe = samples["pipeline"] == pipe
            state[is_pipe] = samples.loc[is_pipe, column_name_of(pipe)]
        return state
