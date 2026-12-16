# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for gfx942_sample_classifier.py."""

import pandas as pd
import pytest

from pc_sampling.gfx942_sample_classifier import classify_samples
from pc_sampling.pc_samples import ARBITER_BIT_COLUMNS

SAMPLE_CLASSES = ["is_latency", "is_issued", "is_indeterminate"]


def make_sample(
    hardware_instruction_type,
    raw_type="TEX",
    stall_reason=None,
    issued_pipelines=(),
    stalled_pipelines=(),
):
    """Build one classifier input row. The pipelines are named in lowercase."""
    sample = {
        "hardware_instruction_type": hardware_instruction_type,
        "raw_type": raw_type,
        "stall_reason": stall_reason,
    }
    for column in ARBITER_BIT_COLUMNS:
        _, _, state, pipeline = column.split("_", 3)
        pipelines = issued_pipelines if state == "issue" else stalled_pipelines
        sample[column] = pipeline in pipelines
    return sample


def classify_one(sample):
    """Return the name of the one class of a sample."""
    sample_classes = classify_samples(
        pd.DataFrame([sample]).astype({
            "hardware_instruction_type": "string",
            "raw_type": "string",
            "stall_reason": "string",
            **{column: "boolean" for column in ARBITER_BIT_COLUMNS},
        })
    )
    assert sample_classes.columns.tolist() == SAMPLE_CLASSES
    (sample_class,) = [name for name in SAMPLE_CLASSES if sample_classes.loc[0, name]]
    return sample_class


@pytest.mark.parametrize(
    "sample, expected_class",
    [
        pytest.param(
            make_sample(None, "NO_INST", "WAITCNT", issued_pipelines=("valu",)),
            "is_issued",
            id="no-pipeline-another-pipeline-issued",
        ),
        pytest.param(
            make_sample(
                None,
                "NO_INST",
                "WAITCNT",
                issued_pipelines=("valu",),
                stalled_pipelines=("valu",),
            ),
            "is_latency",
            id="no-pipeline-no-pipeline-issued-without-a-stall",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX", "NO_INST", "ALU_DEPENDENCY", issued_pipelines=("valu",)
            ),
            "is_latency",
            id="own-pipeline-idle",
        ),
        pytest.param(
            make_sample("VMEM_TEX", "TEX", None, issued_pipelines=("vmem_tex",)),
            "is_issued",
            id="own-pipeline-issued",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX",
                "NO_INST",
                "ALU_DEPENDENCY",
                issued_pipelines=("vmem_tex",),
                stalled_pipelines=("vmem_tex",),
            ),
            "is_indeterminate",
            id="own-pipeline-stalled-wave-not-ready",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX",
                "TEX",
                "ARBITER_NOT_WIN",
                issued_pipelines=("vmem_tex",),
                stalled_pipelines=("vmem_tex",),
            ),
            "is_indeterminate",
            id="own-pipeline-stalled-arbiter-lost",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX",
                "TEX",
                "ARBITER_WIN_EX_STALL",
                issued_pipelines=("vmem_tex",),
                stalled_pipelines=("vmem_tex",),
            ),
            "is_latency",
            id="own-pipeline-stalled-pushed-back",
        ),
    ],
)
def test_classify_samples_follows_the_decision_tree(sample, expected_class):
    assert classify_one(sample) == expected_class


def test_classify_samples_keeps_the_index_of_the_samples():
    samples = pd.DataFrame(
        [
            make_sample("VALU", "VALU", None, issued_pipelines=("valu",)),
            make_sample("VALU", "NO_INST", "ALU_DEPENDENCY"),
        ],
        index=[7, 3],
    ).astype({column: "boolean" for column in ARBITER_BIT_COLUMNS})

    sample_classes = classify_samples(samples)

    assert sample_classes.index.tolist() == [7, 3]
    assert sample_classes["is_issued"].tolist() == [True, False]
    assert sample_classes["is_latency"].tolist() == [False, True]
