# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import pandas as pd
import pytest

from pc_sampling.pc_samples_derived_stats.pc_sample_weight import PCSampleWeight

MAX_OCCUPANCY = 32


class TestPCSampleWeight:
    def test_when_wave_counts_are_given__weight_is_wave_count_over_max_occupancy(
        self,
    ):
        wave_counts = pd.Series([8, 32])

        weights = PCSampleWeight(max_occupancy=MAX_OCCUPANCY).calculate(wave_counts)

        assert weights.tolist() == [0.25, 1.0]

    def test_when_wave_counts_are_missing__weights_are_missing_nullable_floats(self):
        wave_counts = pd.Series([None, None])

        weights = PCSampleWeight(max_occupancy=MAX_OCCUPANCY).calculate(wave_counts)

        assert weights.dtype == "Float64"
        assert weights.isna().all()

    def test_when_there_are_no_samples__there_are_no_weights(self):
        wave_counts = pd.Series([], dtype="Float64")

        weights = PCSampleWeight(max_occupancy=MAX_OCCUPANCY).calculate(wave_counts)

        assert weights.empty
        assert weights.dtype == "Float64"

    @pytest.mark.parametrize("max_occupancy", [0, -1])
    def test_when_max_occupancy_is_not_positive__value_error_is_raised(
        self, max_occupancy
    ):
        with pytest.raises(ValueError, match="max_occupancy"):
            PCSampleWeight(max_occupancy=max_occupancy)
