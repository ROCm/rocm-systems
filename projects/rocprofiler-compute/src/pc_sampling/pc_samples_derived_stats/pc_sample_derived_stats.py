# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Metrics derived from classified and weighted PC samples."""

import math

import pandas as pd

from pc_sampling.pc_samples_derived_stats.pc_sample_classifier import (
    PHYSICAL_PIPELINES,
    SampleClass,
)
from pc_sampling.pc_samples_derived_stats.pc_sample_pipeline import (
    Pipeline,
    issue_column_name,
    stall_column_name,
)


class PCSampleDerivedStats:
    """Metrics derived from PC samples that have a weight and a sample class."""

    def __init__(self, samples: pd.DataFrame) -> None:
        self.samples = samples

    def hole(self) -> float:
        """Return the percent of the total sample weight that is latency."""
        return self._percent_of_total_weight(self._is_latency())

    def pipe_hole(self, pipe: Pipeline) -> float:
        """Return the percent of the total sample weight that is latency in a pipe."""
        return self._percent_of_total_weight(self._is_pipe_hole(pipe))

    def active(self) -> float:
        """Return the percent of the total sample weight where the wave issued."""
        return self._percent_of_total_weight(self.samples["wave_issued"])

    def pipe_active(self, pipe: Pipeline) -> float:
        """Return the percent of the total sample weight where a pipe issued."""
        return self._percent_of_total_weight(
            self.samples["wave_issued"] & self._is_in_pipe(pipe)
        )

    def pipe_hotspot(self, pipe: Pipeline) -> float:
        """Return the percent of the total sample weight that is in a pipe."""
        return self._percent_of_total_weight(self._is_in_pipe(pipe))

    def average_ipc(self) -> float:
        """Return the average number of instructions issued per sample."""
        issued_pipes = sum(
            self.samples[issue_column_name(pipe)]
            & ~self.samples[stall_column_name(pipe)]
            for pipe in PHYSICAL_PIPELINES
        )
        dual_issued_valu = (
            self.samples[issue_column_name(Pipeline.VALU)]
            & self.samples["dual_issue_valu"]
        )
        return self._weighted_average(issued_pipes + dual_issued_valu)

    def dual_issue_valu_hole(self) -> float:
        """Return the percent of total weight where VALU failed to dual-issue."""
        return self._percent_of_total_weight(
            self._is_in_pipe(Pipeline.VALU)
            & ~self.samples["wave_issued"]
            & self.samples[issue_column_name(Pipeline.VALU)]
            & ~self.samples[stall_column_name(Pipeline.VALU)]
            & ~self.samples["dual_issue_valu"]
        )

    def other_pipe_availability(self, pipe: Pipeline, other_pipe: Pipeline) -> float:
        """Return the percent of total weight in holes where another pipe was free."""
        if other_pipe == pipe:
            msg = f"Other pipe must differ from the pipe, got {pipe.name} twice"
            raise ValueError(msg)
        return self._percent_of_total_weight(
            self._is_pipe_hole(pipe) & self._did_not_issue(other_pipe)
        )

    def _is_latency(self) -> pd.Series:
        return self.samples["sample_class"] == SampleClass.LATENCY

    def _did_not_issue(self, pipe: Pipeline) -> pd.Series:
        return ~self.samples[issue_column_name(pipe)]

    def _is_pipe_hole(self, pipe: Pipeline) -> pd.Series:
        return self._is_latency() & self._is_in_pipe(pipe)

    def _is_in_pipe(self, pipe: Pipeline) -> pd.Series:
        return self.samples["pipeline"].map(lambda pipeline: bool(pipeline & pipe))

    def _percent_of_total_weight(self, is_selected: pd.Series) -> float:
        return 100 * self._weighted_average(is_selected)

    def _weighted_average(self, values: pd.Series) -> float:
        weights = self.samples["weight"]
        total_weight = weights.sum()
        if total_weight == 0:
            return math.nan
        return (weights * values).sum() / total_weight
