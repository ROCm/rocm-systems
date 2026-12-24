# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for sample_classifier.py."""

import pandas as pd
import pytest

from pc_sampling.instruction_types import SdkInstructionType
from pc_sampling.pc_samples import ISSUE_BIT_COLUMNS, STALL_BIT_COLUMNS
from pc_sampling.sample_classifier import Gfx9SampleClassifier, sample_classifier_for

SAMPLE_CLASSES = ["is_issued", "is_latency", "is_indeterminate"]
BIT_COLUMNS = [*ISSUE_BIT_COLUMNS.values(), *STALL_BIT_COLUMNS.values()]


def make_sample(
    execution_pipeline,
    sdk_instruction_type="TEX",
    stall_reason=None,
    issued_pipelines=(),
    stalled_pipelines=(),
):
    """Build one classifier input row from execution pipeline names."""
    sample = {
        "execution_pipeline": execution_pipeline,
        "sdk_instruction_type": sdk_instruction_type,
        "stall_reason": stall_reason,
    }
    for pipeline, column in ISSUE_BIT_COLUMNS.items():
        sample[column] = pipeline in issued_pipelines
    for pipeline, column in STALL_BIT_COLUMNS.items():
        sample[column] = pipeline in stalled_pipelines
    return sample


def make_samples(rows, index=None):
    """Build the classifier input with the types of the sample frame."""
    return pd.DataFrame(rows, index=index).astype({
        "execution_pipeline": "string",
        "sdk_instruction_type": "string",
        "stall_reason": "string",
        **{column: "boolean" for column in BIT_COLUMNS},
    })


def classify_one(sample):
    """Return the name of the one class of a sample."""
    sample_classes = Gfx9SampleClassifier().classify(make_samples([sample]))
    assert sample_classes.columns.tolist() == SAMPLE_CLASSES
    (sample_class,) = [name for name in SAMPLE_CLASSES if sample_classes.loc[0, name]]
    return sample_class


@pytest.mark.parametrize(
    "sample, expected_class",
    [
        pytest.param(
            make_sample(None, "NO_INST", "WAITCNT", issued_pipelines=("VALU",)),
            "is_issued",
            id="no-pipeline-another-pipeline-issued",
        ),
        pytest.param(
            make_sample(
                None,
                "NO_INST",
                "WAITCNT",
                issued_pipelines=("VALU",),
                stalled_pipelines=("VALU",),
            ),
            "is_latency",
            id="no-pipeline-no-pipeline-issued-without-a-stall",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX", "NO_INST", "ALU_DEPENDENCY", issued_pipelines=("VALU",)
            ),
            "is_latency",
            id="instruction-pipeline-idle",
        ),
        pytest.param(
            make_sample("VMEM_TEX", "TEX", None, issued_pipelines=("VMEM_TEX",)),
            "is_issued",
            id="instruction-pipeline-issued",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX",
                "NO_INST",
                "ALU_DEPENDENCY",
                issued_pipelines=("VMEM_TEX",),
                stalled_pipelines=("VMEM_TEX",),
            ),
            "is_indeterminate",
            id="instruction-pipeline-stalled-wave-not-ready",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX",
                "NONE",
                "ALU_DEPENDENCY",
                issued_pipelines=("VMEM_TEX",),
                stalled_pipelines=("VMEM_TEX",),
            ),
            "is_indeterminate",
            id="instruction-pipeline-stalled-unmapped-sdk-instruction-type",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX",
                "TEX",
                "ARBITER_NOT_WIN",
                issued_pipelines=("VMEM_TEX",),
                stalled_pipelines=("VMEM_TEX",),
            ),
            "is_indeterminate",
            id="instruction-pipeline-stalled-arbiter-lost",
        ),
        pytest.param(
            make_sample(
                "VMEM_TEX",
                "TEX",
                "ARBITER_WIN_EX_STALL",
                issued_pipelines=("VMEM_TEX",),
                stalled_pipelines=("VMEM_TEX",),
            ),
            "is_latency",
            id="instruction-pipeline-stalled-pushed-back",
        ),
    ],
)
def test_classify_follows_the_decision_tree(sample, expected_class):
    assert classify_one(sample) == expected_class


def test_classify_keeps_the_index_of_the_samples():
    samples = make_samples(
        [
            make_sample("VALU", "VALU", None, issued_pipelines=("VALU",)),
            make_sample("VALU", "NO_INST", "ALU_DEPENDENCY"),
        ],
        index=[7, 3],
    )

    sample_classes = Gfx9SampleClassifier().classify(samples)

    assert sample_classes.index.tolist() == [7, 3]
    assert sample_classes["is_issued"].tolist() == [True, False]
    assert sample_classes["is_latency"].tolist() == [False, True]


def test_execution_pipelines_map_each_sdk_instruction_type():
    sdk_instruction_types = pd.Series(
        [
            SdkInstructionType.TEX.value,
            SdkInstructionType.BRANCH_NOT_TAKEN.value,
            SdkInstructionType.MATRIX.value,
        ],
        dtype="string",
    )

    execution_pipelines = Gfx9SampleClassifier().execution_pipelines(
        sdk_instruction_types
    )

    assert execution_pipelines.tolist() == ["VMEM_TEX", "MISC", "MATRIX"]


@pytest.mark.parametrize(
    "sdk_instruction_type",
    [SdkInstructionType.NO_INST, SdkInstructionType.NONE],
    ids=["no-inst", "unmapped"],
)
def test_execution_pipelines_map_no_inst_and_unmapped_types_to_missing(
    sdk_instruction_type,
):
    sdk_instruction_types = pd.Series(
        [sdk_instruction_type.value, SdkInstructionType.VALU.value],
        dtype="string",
    )

    execution_pipelines = Gfx9SampleClassifier().execution_pipelines(
        sdk_instruction_types
    )

    assert pd.isna(execution_pipelines.iloc[0])
    assert execution_pipelines.iloc[1] == "VALU"


def test_unmapped_sdk_instruction_types_counts_their_samples():
    sdk_instruction_types = pd.Series(
        [
            SdkInstructionType.VALU.value,
            SdkInstructionType.NONE.value,
            SdkInstructionType.NONE.value,
            SdkInstructionType.DUAL_VALU.value,
            None,
        ],
        dtype="string",
    )

    unmapped = Gfx9SampleClassifier().unmapped_sdk_instruction_types(
        sdk_instruction_types
    )

    assert unmapped.to_dict() == {
        SdkInstructionType.NONE.value: 2,
        SdkInstructionType.DUAL_VALU.value: 1,
    }


@pytest.mark.parametrize("gpu_arch", ["gfx942", "gfx950"])
def test_sample_classifier_for_a_gfx9_gpu(gpu_arch):
    assert isinstance(sample_classifier_for(gpu_arch), Gfx9SampleClassifier)


def test_sample_classifier_for_a_gpu_without_one():
    assert sample_classifier_for("gfx90a") is None
