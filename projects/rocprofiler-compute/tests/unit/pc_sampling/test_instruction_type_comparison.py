# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for instruction_type_comparison.py."""

import pytest

from pc_sampling import instruction_type_comparison
from pc_sampling.instruction_type_comparison import (
    COMPARISON_COLUMNS,
    compare_instruction_types,
)
from pc_sampling.instruction_types import LlvmInstructionType
from pc_sampling.pc_sampling_analysis import (
    CodeObjectRecord,
    InstructionLineRecord,
    ProcessRecord,
)

LLVM_INSTRUCTION_TYPE_BY_MNEMONIC = {
    "buffer_load_dword": LlvmInstructionType.VMEM,
    "s_branch": LlvmInstructionType.BRANCH,
    "s_sendmsg": LlvmInstructionType.EXP,
    "s_waitcnt": LlvmInstructionType.INTERNAL,
}


def make_line(offset, instruction, hardware_instruction_type):
    """Build an instruction line that carries only what the comparison reads."""
    return InstructionLineRecord(
        code_object_offset=offset,
        kernel_name="kernel",
        instruction=instruction,
        source="",
        total_count=1,
        issue_count=1,
        stall_count=0,
        stall_reasons={},
        sdk_instruction_types={},
        active_thread_percent=None,
        wave_occupancy_percent=None,
        hardware_instruction_type=hardware_instruction_type,
        sample_waves=1.0,
        hole_percent=None,
        active_percent=None,
        hotspot_percent=None,
        valu_active_percent=None,
        matrix_active_percent=None,
    )


def make_process(pid, lines, code_object_id=1):
    """Build a process with one code object that holds the instruction lines."""
    return ProcessRecord(pid, [CodeObjectRecord(code_object_id, 0, lines)])


@pytest.fixture
def llvm_instruction_types(monkeypatch):
    """Answer the compiler type lookups from a small table."""
    monkeypatch.setattr(
        instruction_type_comparison.InstructionPipelines,
        "lookup",
        lambda instruction, gpu_arch=None: LLVM_INSTRUCTION_TYPE_BY_MNEMONIC.get(
            instruction.split()[0]
        ),
    )


def test_compare_instruction_types_names_both_types_after_execution_pipelines(
    llvm_instruction_types,
):
    process = make_process(
        42,
        [
            make_line(0x10, "buffer_load_dword v1, v2", "VMEM_TEX"),
            make_line(0x20, "s_branch label", "MISC"),
        ],
    )

    comparison = compare_instruction_types("workload_a", [process], "gfx942")

    assert comparison[
        ["llvm_instruction_type", "hardware_instruction_type"]
    ].values.tolist() == [
        ["VMEM_TEX", "VMEM_TEX"],
        ["MISC", "MISC"],
    ]


def test_compare_instruction_types_leaves_the_compiler_type_empty_without_a_pipeline(
    llvm_instruction_types,
):
    process = make_process(
        42,
        [
            make_line(0x10, "s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)", "MISC"),
            make_line(0x20, "s_waitcnt vmcnt(0)", "MISC"),
            make_line(0x30, "v_unknown_op v1", "VALU"),
        ],
    )

    comparison = compare_instruction_types("workload_a", [process], "gfx942")

    assert comparison["llvm_instruction_type"].isna().tolist() == [True, True, True]


def test_compare_instruction_types_lists_only_instructions_with_a_hardware_type(
    llvm_instruction_types,
):
    process = make_process(
        42,
        [
            make_line(0x10, "s_waitcnt vmcnt(0)", None),
            make_line(0x20, "buffer_load_dword v1, v2", "VMEM_TEX"),
        ],
    )

    comparison = compare_instruction_types("workload_a", [process], "gfx942")

    assert comparison["code_object_offset"].tolist() == [0x20]


def test_compare_instruction_types_keeps_the_rows_of_each_process(
    llvm_instruction_types,
):
    processes = [
        make_process(42, [make_line(0x10, "s_branch label", "MISC")]),
        make_process(43, [make_line(0x10, "buffer_load_dword v1", "VMEM_TEX")]),
    ]

    comparison = compare_instruction_types("workload_a", processes, "gfx942")

    assert comparison[["pid", "hardware_instruction_type"]].values.tolist() == [
        [42, "MISC"],
        [43, "VMEM_TEX"],
    ]


def test_compare_instruction_types_fills_the_workload_column(llvm_instruction_types):
    process = make_process(42, [make_line(0x10, "s_branch label", "MISC")])

    comparison = compare_instruction_types("workload_a", [process], "gfx942")

    assert comparison.columns.tolist() == COMPARISON_COLUMNS
    assert comparison["workload"].tolist() == ["workload_a"]
