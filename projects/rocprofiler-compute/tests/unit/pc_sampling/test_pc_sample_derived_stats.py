# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import math

import pandas as pd
import pytest

from pc_sampling.pc_samples_derived_stats.pc_sample_classifier import SampleClass
from pc_sampling.pc_samples_derived_stats.pc_sample_derived_stats import (
    PCSampleDerivedStats,
)


def make_samples(weights, sample_classes):
    """Build a dataframe of samples with their weight and sample class."""
    return pd.DataFrame({"weight": weights, "sample_class": sample_classes})


class TestPCSampleDerivedStats:
    def test_when_samples_are_latency__hole_is_their_percent_of_total_weight(self):
        samples = make_samples(
            weights=[0.25, 0.75],
            sample_classes=[SampleClass.LATENCY, SampleClass.ISSUED],
        )

        hole = PCSampleDerivedStats(samples).hole()

        assert hole == 25.0

    def test_when_samples_are_not_latency__they_are_not_part_of_hole(self):
        samples = make_samples(
            weights=[0.5, 0.25, 0.25],
            sample_classes=[
                SampleClass.LATENCY,
                SampleClass.ISSUED,
                SampleClass.INDETERMINATE,
            ],
        )

        hole = PCSampleDerivedStats(samples).hole()

        assert hole == 50.0

    @pytest.mark.filterwarnings("error")
    def test_when_there_are_no_samples__hole_is_nan(self):
        samples = make_samples(weights=[], sample_classes=[])

        hole = PCSampleDerivedStats(samples).hole()

        assert math.isnan(hole)
