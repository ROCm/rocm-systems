# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Metrics derived from classified and weighted PC samples."""

import math

import pandas as pd

from pc_sampling.pc_samples_derived_stats.pc_sample_classifier import SampleClass


class PCSampleDerivedStats:
    """Metrics derived from PC samples that have a weight and a sample class."""

    def __init__(self, samples: pd.DataFrame) -> None:
        self.samples = samples

    def hole(self) -> float:
        """Return the percent of the total sample weight that is latency."""
        weights = self.samples["weight"]
        total_weight = weights.sum()
        if total_weight == 0:
            return math.nan
        is_latency = self.samples["sample_class"] == SampleClass.LATENCY
        return 100 * weights[is_latency].sum() / total_weight
