# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for pipeline_comparison.py."""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from pc_sampling import pipeline_comparison
from pc_sampling.pc_samples import PcSamples
from pc_sampling.pipeline_comparison import (
    PIPELINE_COMPARISON_FILE_NAME,
    compare_pipelines,
    write_pipeline_comparison,
)

TYPE_PREFIX = "ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_"
LLVM_PIPELINE_BY_MNEMONIC = {
    "buffer_load_dword": "VMEM",
    "s_sendmsg": "EXP",
    "s_waitcnt": "INTERNAL",
}


def make_process_samples(pid, sampled_instructions):
    """Build the PC samples of one process.

    sampled_instructions holds (offset, instruction, raw type, pipeline) per sample.
    """
    samples = pd.DataFrame([
        {
            "code_object_id": 1,
            "code_object_offset": offset,
            "inst_type": f"{TYPE_PREFIX}{raw_type}",
            "pipeline": pipeline,
        }
        for offset, _, raw_type, pipeline in sampled_instructions
    ]).astype({"inst_type": "string", "pipeline": "string"})
    return PcSamples(
        pid=pid,
        samples=samples,
        dispatches=pd.DataFrame(),
        kernels=pd.DataFrame(),
        load_bases={1: 0},
        instructions={
            (1, offset): (instruction, None)
            for offset, instruction, _, _ in sampled_instructions
        },
        disassemblies=[],
    )


@pytest.fixture
def llvm_pipelines(monkeypatch):
    """Answer LLVM pipeline lookups from a small table."""
    monkeypatch.setattr(
        pipeline_comparison.InstructionPipelines,
        "lookup",
        lambda instruction, gpu_arch=None: LLVM_PIPELINE_BY_MNEMONIC.get(
            instruction.split()[0]
        ),
    )


def test_compare_pipelines_puts_both_pipelines_in_the_hardware_names(llvm_pipelines):
    pc_samples = make_process_samples(
        42,
        [
            (0x10, "buffer_load_dword v1, v2", "TEX", "VMEM_TEX"),
            (0x10, "buffer_load_dword v1, v2", "NO_INST", None),
            (0x20, "s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)", "MESSAGE", "MISC"),
            (0x30, "v_unknown_op v1", "VALU", "VALU"),
        ],
    )

    comparison = compare_pipelines([pc_samples], "gfx942")

    assert comparison.to_dict("records") == [
        {
            "pid": 42,
            "code_object_id": 1,
            "code_object_offset": 0x10,
            "instruction": "buffer_load_dword v1, v2",
            "llvm_pipeline": "VMEM_TEX",
            "hardware_instruction_type": "VMEM_TEX",
        },
        {
            "pid": 42,
            "code_object_id": 1,
            "code_object_offset": 0x20,
            "instruction": "s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)",
            "llvm_pipeline": "EXP",
            "hardware_instruction_type": "MISC",
        },
        {
            "pid": 42,
            "code_object_id": 1,
            "code_object_offset": 0x30,
            "instruction": "v_unknown_op v1",
            "llvm_pipeline": "UNKNOWN",
            "hardware_instruction_type": "VALU",
        },
    ]


def test_compare_pipelines_lists_only_instructions_with_a_hardware_type(
    llvm_pipelines,
):
    pc_samples = make_process_samples(
        42,
        [
            (0x10, "s_waitcnt vmcnt(0)", "NO_INST", None),
            (0x20, "buffer_load_dword v1, v2", "TEX", "VMEM_TEX"),
        ],
    )

    comparison = compare_pipelines([pc_samples], "gfx942")

    assert comparison["code_object_offset"].tolist() == [0x20]


def test_compare_pipelines_keeps_the_instructions_of_each_process(llvm_pipelines):
    pc_samples = [
        make_process_samples(42, [(0x10, "s_sendmsg", "MESSAGE", "MISC")]),
        make_process_samples(43, [(0x10, "buffer_load_dword", "TEX", "VMEM_TEX")]),
    ]

    comparison = compare_pipelines(pc_samples, "gfx942")

    assert comparison[["pid", "hardware_instruction_type"]].values.tolist() == [
        [42, "MISC"],
        [43, "VMEM_TEX"],
    ]


def test_write_pipeline_comparison_writes_into_the_workload_folder(
    tmp_path, monkeypatch, llvm_pipelines
):
    console_warning = MagicMock()
    monkeypatch.setattr(pipeline_comparison, "console_warning", console_warning)
    pc_samples = make_process_samples(42, [(0x10, "s_sendmsg", "MESSAGE", "MISC")])

    write_pipeline_comparison(tmp_path, [pc_samples], "gfx942")

    comparison_path = tmp_path / PIPELINE_COMPARISON_FILE_NAME
    assert pd.read_csv(comparison_path)["llvm_pipeline"].tolist() == ["EXP"]
    console_warning.assert_called_once_with(f"Created file: {comparison_path}")
