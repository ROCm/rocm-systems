# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import math

import pandas as pd
import pytest

from pc_sampling.pc_samples_derived_stats.pc_sample_classifier import SampleClass
from pc_sampling.pc_samples_derived_stats.pc_sample_derived_stats import (
    PCSampleDerivedStats,
)
from pc_sampling.pc_samples_derived_stats.pc_sample_pipeline import Pipeline

DUAL_ISSUE_VALU_HOLE_STATE = {
    "wave_issued": False,
    "issue_valu": True,
    "stall_valu": False,
    "dual_issue_valu": False,
}


def make_samples(weights, sample_classes=None, pipelines=None, **columns):
    """Build a dataframe of samples with their weight, class, pipeline and more."""
    samples = pd.DataFrame({"weight": weights})
    if sample_classes is not None:
        samples["sample_class"] = sample_classes
    if pipelines is not None:
        samples["pipeline"] = pipelines
    for name, values in columns.items():
        samples[name] = values
    return samples


def make_dual_issue_valu_samples(weights, pipelines, **columns):
    """Build samples that are dual-issue VALU holes, except for the given columns."""
    return make_samples(
        weights=weights,
        sample_classes=[SampleClass.ISSUED] * len(weights),
        pipelines=pipelines,
        **{**DUAL_ISSUE_VALU_HOLE_STATE, **columns},
    )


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

    def test_when_samples_of_pipe_are_latency__pipe_hole_is_their_percent_of_total(
        self,
    ):
        samples = make_samples(
            weights=[0.25, 0.75],
            sample_classes=[SampleClass.LATENCY, SampleClass.ISSUED],
            pipelines=[Pipeline.VALU, Pipeline.VALU],
        )

        pipe_hole = PCSampleDerivedStats(samples).pipe_hole(Pipeline.VALU)

        assert pipe_hole == 25.0

    def test_when_samples_are_latency_in_another_pipe__they_are_not_in_pipe_hole(
        self,
    ):
        samples = make_samples(
            weights=[0.25, 0.25, 0.5],
            sample_classes=[
                SampleClass.LATENCY,
                SampleClass.LATENCY,
                SampleClass.ISSUED,
            ],
            pipelines=[Pipeline.VALU, Pipeline.SCALAR, Pipeline.VALU],
        )

        pipe_hole = PCSampleDerivedStats(samples).pipe_hole(Pipeline.VALU)

        assert pipe_hole == 25.0

    def test_when_samples_of_pipe_are_not_latency__they_are_not_in_pipe_hole(self):
        samples = make_samples(
            weights=[0.5, 0.25, 0.25],
            sample_classes=[
                SampleClass.LATENCY,
                SampleClass.ISSUED,
                SampleClass.INDETERMINATE,
            ],
            pipelines=[Pipeline.VALU, Pipeline.VALU, Pipeline.VALU],
        )

        pipe_hole = PCSampleDerivedStats(samples).pipe_hole(Pipeline.VALU)

        assert pipe_hole == 50.0

    @pytest.mark.filterwarnings("error")
    def test_when_there_are_no_samples__pipe_hole_is_nan(self):
        samples = make_samples(weights=[], sample_classes=[], pipelines=[])

        pipe_hole = PCSampleDerivedStats(samples).pipe_hole(Pipeline.VALU)

        assert math.isnan(pipe_hole)

    def test_when_other_pipe_did_not_issue_in_pipe_hole__availability_is_their_percent(
        self,
    ):
        samples = make_samples(
            weights=[0.25, 0.25, 0.5],
            sample_classes=[
                SampleClass.LATENCY,
                SampleClass.LATENCY,
                SampleClass.ISSUED,
            ],
            pipelines=[Pipeline.VALU, Pipeline.VALU, Pipeline.VALU],
            issue_scalar=[False, True, False],
        )

        availability = PCSampleDerivedStats(samples).other_pipe_availability(
            Pipeline.VALU, Pipeline.SCALAR
        )

        assert availability == 25.0

    def test_when_other_pipe_issued_in_pipe_hole__it_was_not_available(self):
        samples = make_samples(
            weights=[0.5, 0.5],
            sample_classes=[SampleClass.LATENCY, SampleClass.ISSUED],
            pipelines=[Pipeline.VALU, Pipeline.VALU],
            issue_scalar=[True, False],
        )

        availability = PCSampleDerivedStats(samples).other_pipe_availability(
            Pipeline.VALU, Pipeline.SCALAR
        )

        assert availability == 0.0

    def test_when_other_pipe_is_the_pipe__value_error_is_raised(self):
        samples = make_samples(
            weights=[1.0],
            sample_classes=[SampleClass.LATENCY],
            pipelines=[Pipeline.VALU],
            issue_valu=[False],
        )

        with pytest.raises(ValueError, match="VALU"):
            PCSampleDerivedStats(samples).other_pipe_availability(
                Pipeline.VALU, Pipeline.VALU
            )

    def test_when_samples_wait_at_valu_without_dual_issue__hole_is_their_percent(
        self,
    ):
        samples = make_dual_issue_valu_samples(
            weights=[0.25, 0.75], pipelines=[Pipeline.VALU, Pipeline.SCALAR]
        )

        hole = PCSampleDerivedStats(samples).dual_issue_valu_hole()

        assert hole == 25.0

    def test_when_wave_issued_at_valu__it_is_not_in_dual_issue_valu_hole(self):
        samples = make_dual_issue_valu_samples(
            weights=[0.25, 0.75],
            pipelines=[Pipeline.VALU, Pipeline.VALU],
            wave_issued=[False, True],
        )

        hole = PCSampleDerivedStats(samples).dual_issue_valu_hole()

        assert hole == 25.0

    def test_when_valu_did_not_issue__it_is_not_in_dual_issue_valu_hole(self):
        samples = make_dual_issue_valu_samples(
            weights=[0.25, 0.75],
            pipelines=[Pipeline.VALU, Pipeline.VALU],
            issue_valu=[True, False],
        )

        hole = PCSampleDerivedStats(samples).dual_issue_valu_hole()

        assert hole == 25.0

    def test_when_valu_stalled__it_is_not_in_dual_issue_valu_hole(self):
        samples = make_dual_issue_valu_samples(
            weights=[0.25, 0.75],
            pipelines=[Pipeline.VALU, Pipeline.VALU],
            stall_valu=[False, True],
        )

        hole = PCSampleDerivedStats(samples).dual_issue_valu_hole()

        assert hole == 25.0

    def test_when_valu_dual_issued__it_is_not_in_dual_issue_valu_hole(self):
        samples = make_dual_issue_valu_samples(
            weights=[0.25, 0.75],
            pipelines=[Pipeline.VALU, Pipeline.VALU],
            dual_issue_valu=[False, True],
        )

        hole = PCSampleDerivedStats(samples).dual_issue_valu_hole()

        assert hole == 25.0

    @pytest.mark.filterwarnings("error")
    def test_when_there_are_no_samples__dual_issue_valu_hole_is_nan(self):
        samples = make_dual_issue_valu_samples(weights=[], pipelines=[])

        hole = PCSampleDerivedStats(samples).dual_issue_valu_hole()

        assert math.isnan(hole)

    def test_when_waves_issued__active_is_their_percent_of_total_weight(self):
        samples = make_samples(weights=[0.25, 0.75], wave_issued=[True, False])

        active = PCSampleDerivedStats(samples).active()

        assert active == 25.0

    @pytest.mark.filterwarnings("error")
    def test_when_there_are_no_samples__active_is_nan(self):
        samples = make_samples(weights=[], wave_issued=[])

        active = PCSampleDerivedStats(samples).active()

        assert math.isnan(active)

    def test_when_waves_issued_in_pipe__pipe_active_is_their_percent_of_total_weight(
        self,
    ):
        samples = make_samples(
            weights=[0.25, 0.75],
            pipelines=[Pipeline.VALU, Pipeline.VALU],
            wave_issued=[True, False],
        )

        pipe_active = PCSampleDerivedStats(samples).pipe_active(Pipeline.VALU)

        assert pipe_active == 25.0

    def test_when_waves_issued_in_another_pipe__they_are_not_in_pipe_active(self):
        samples = make_samples(
            weights=[0.25, 0.75],
            pipelines=[Pipeline.VALU, Pipeline.SCALAR],
            wave_issued=[True, True],
        )

        pipe_active = PCSampleDerivedStats(samples).pipe_active(Pipeline.VALU)

        assert pipe_active == 25.0

    @pytest.mark.filterwarnings("error")
    def test_when_there_are_no_samples__pipe_active_is_nan(self):
        samples = make_samples(weights=[], pipelines=[], wave_issued=[])

        pipe_active = PCSampleDerivedStats(samples).pipe_active(Pipeline.VALU)

        assert math.isnan(pipe_active)
