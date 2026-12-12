# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import pandas as pd
import pytest

from pc_sampling.pc_samples_derived_stats.pc_sample_pipeline import (
    PCSamplePipeline,
    Pipeline,
    issue_column_name,
    stall_column_name,
)

INSTRUCTION_TYPE_PIPELINES = [
    ("NO_INST", Pipeline.NONE),
    ("VALU", Pipeline.VALU),
    ("MATRIX", Pipeline.MATRIX),
    ("SCALAR", Pipeline.SCALAR),
    ("FLAT", Pipeline.FLAT),
    ("LDS", Pipeline.LDS),
    ("TEX", Pipeline.VMEM_TEX),
    ("BARRIER", Pipeline.MISC),
    ("BRANCH_TAKEN", Pipeline.MISC),
    ("BRANCH_NOT_TAKEN", Pipeline.MISC),
    ("JUMP", Pipeline.MISC),
    ("OTHER", Pipeline.MISC),
    ("MESSAGE", Pipeline.MISC),
]


class TestPCSamplePipeline:
    @pytest.mark.parametrize(
        ("instruction_type", "pipeline"), INSTRUCTION_TYPE_PIPELINES
    )
    def test_when_instruction_type_is_given__pipeline_is_the_one_that_runs_it(
        self, instruction_type, pipeline
    ):
        samples = pd.DataFrame({
            "code_object_id": [1],
            "code_object_offset": [0x100],
            "inst_type": [instruction_type],
        })

        pipelines = PCSamplePipeline().calculate(samples)

        assert pipelines.tolist() == [pipeline]

    def test_when_instruction_type_is_valu__pipeline_is_valu(self):
        samples = pd.DataFrame({
            "code_object_id": [1],
            "code_object_offset": [0x100],
            "inst_type": ["VALU"],
        })

        pipelines = PCSamplePipeline().calculate(samples)

        assert pipelines.tolist() == [Pipeline.VALU]

    def test_when_sample_has_no_instruction__pipeline_is_taken_from_same_pc(self):
        samples = pd.DataFrame({
            "code_object_id": [1, 1],
            "code_object_offset": [0x100, 0x100],
            "inst_type": ["NO_INST", "VALU"],
        })

        pipelines = PCSamplePipeline().calculate(samples)

        assert pipelines.tolist() == [Pipeline.VALU, Pipeline.VALU]

    def test_when_no_sample_at_pc_has_instruction__pipeline_is_none(self):
        samples = pd.DataFrame({
            "code_object_id": [1, 1],
            "code_object_offset": [0x100, 0x100],
            "inst_type": ["NO_INST", "NO_INST"],
        })

        pipelines = PCSamplePipeline().calculate(samples)

        assert pipelines.tolist() == [Pipeline.NONE, Pipeline.NONE]

    def test_when_same_pc_is_in_another_code_object__pipeline_is_not_shared(self):
        samples = pd.DataFrame({
            "code_object_id": [1, 2],
            "code_object_offset": [0x100, 0x100],
            "inst_type": ["NO_INST", "VALU"],
        })

        pipelines = PCSamplePipeline().calculate(samples)

        assert pipelines.tolist() == [Pipeline.NONE, Pipeline.VALU]

    def test_when_instruction_type_is_unknown__value_error_is_raised(self):
        samples = pd.DataFrame({
            "code_object_id": [1],
            "code_object_offset": [0x100],
            "inst_type": ["NOT_A_TYPE"],
        })

        with pytest.raises(ValueError, match="NOT_A_TYPE"):
            PCSamplePipeline().calculate(samples)


class TestIssueColumnName:
    @pytest.mark.parametrize(
        ("pipeline", "column_name"),
        [(Pipeline.VALU, "issue_valu"), (Pipeline.VMEM_TEX, "issue_vmem_tex")],
    )
    def test_when_pipeline_is_given__column_is_issue_and_lowercase_pipeline(
        self, pipeline, column_name
    ):
        assert issue_column_name(pipeline) == column_name


class TestStallColumnName:
    @pytest.mark.parametrize(
        ("pipeline", "column_name"),
        [(Pipeline.VALU, "stall_valu"), (Pipeline.VMEM_TEX, "stall_vmem_tex")],
    )
    def test_when_pipeline_is_given__column_is_stall_and_lowercase_pipeline(
        self, pipeline, column_name
    ):
        assert stall_column_name(pipeline) == column_name
