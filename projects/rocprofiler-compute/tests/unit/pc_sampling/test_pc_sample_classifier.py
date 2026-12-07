# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import pandas as pd
import pytest

from pc_sampling.pc_samples_derived_stats.pc_sample_classifier import (
    PCSampleClassifier,
    SampleResult,
)
from pc_sampling.pc_samples_derived_stats.pc_sample_pipeline import Pipeline

PHYSICAL_PIPELINES = [pipeline for pipeline in Pipeline if pipeline != Pipeline.NONE]


def make_samples(
    pipeline, issuing=(), stalled=(), inst_type="VALU", stall_reason="NONE"
):
    """Build a one-sample dataframe with the arbiter state of every pipeline."""
    sample = {
        "pipeline": pipeline,
        "inst_type": inst_type,
        "stall_reason": stall_reason,
    }
    for physical in PHYSICAL_PIPELINES:
        name = physical.name.lower()
        sample[f"issue_{name}"] = physical in issuing
        sample[f"stall_{name}"] = physical in stalled
    return pd.DataFrame([sample])


class TestPCSampleClassifier:
    def test_when_internal_sample_and_a_pipe_issued_without_stall__result_is_issued(
        self,
    ):
        samples = make_samples(
            Pipeline.NONE, issuing=[Pipeline.VALU], inst_type="NO_INST"
        )

        results = PCSampleClassifier().classify(samples)

        assert results.tolist() == [SampleResult.ISSUED]

    def test_when_internal_sample_and_no_pipe_issued_without_stall__result_is_latency(
        self,
    ):
        samples = make_samples(
            Pipeline.NONE,
            issuing=[Pipeline.VALU],
            stalled=[Pipeline.VALU],
            inst_type="NO_INST",
        )

        results = PCSampleClassifier().classify(samples)

        assert results.tolist() == [SampleResult.LATENCY]

    def test_when_pipe_of_sample_did_not_issue__result_is_latency(self):
        samples = make_samples(Pipeline.VALU, issuing=[Pipeline.SCALAR])

        results = PCSampleClassifier().classify(samples)

        assert results.tolist() == [SampleResult.LATENCY]

    def test_when_pipe_of_sample_issued_without_stall__result_is_issued(self):
        samples = make_samples(Pipeline.VALU, issuing=[Pipeline.VALU])

        results = PCSampleClassifier().classify(samples)

        assert results.tolist() == [SampleResult.ISSUED]

    def test_when_pipe_stalled_and_sample_has_no_instruction__result_is_indeterminate(
        self,
    ):
        samples = make_samples(
            Pipeline.VALU,
            issuing=[Pipeline.VALU],
            stalled=[Pipeline.VALU],
            inst_type="NO_INST",
        )

        results = PCSampleClassifier().classify(samples)

        assert results.tolist() == [SampleResult.INDETERMINATE]

    def test_when_pipe_stalled_and_wave_lost_arbitration__result_is_indeterminate(
        self,
    ):
        samples = make_samples(
            Pipeline.VALU,
            issuing=[Pipeline.VALU],
            stalled=[Pipeline.VALU],
            stall_reason="ARBITER_NOT_WIN",
        )

        results = PCSampleClassifier().classify(samples)

        assert results.tolist() == [SampleResult.INDETERMINATE]

    def test_when_pipe_stalled_and_sample_waits_on_something_else__result_is_latency(
        self,
    ):
        samples = make_samples(
            Pipeline.VALU,
            issuing=[Pipeline.VALU],
            stalled=[Pipeline.VALU],
            stall_reason="WAITCNT",
        )

        results = PCSampleClassifier().classify(samples)

        assert results.tolist() == [SampleResult.LATENCY]

    @pytest.mark.parametrize("pipeline", PHYSICAL_PIPELINES)
    def test_when_any_pipeline_issued_without_stall__result_is_issued(self, pipeline):
        samples = make_samples(pipeline, issuing=[pipeline])

        results = PCSampleClassifier().classify(samples)

        assert results.tolist() == [SampleResult.ISSUED]
