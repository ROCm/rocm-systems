# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Compare the instruction type that the compiler assigns to each sampled
instruction with the execution pipeline reported by the hardware."""

from typing import Dict, List, Optional

import pandas as pd

from pc_sampling.code_object_analysis import InstructionPipelines
from pc_sampling.instruction_types import ExecutionPipeline, LlvmInstructionType
from pc_sampling.pc_sampling_analysis import ProcessRecord

COMPARISON_COLUMNS = [
    "workload",
    "pid",
    "code_object_id",
    "code_object_offset",
    "instruction",
    "llvm_instruction_type",
    "hardware_instruction_type",
]
# The execution pipeline that runs each instruction type assigned by the
# compiler. The hardware reports no execution pipeline for INTERNAL and EXP.
EXECUTION_PIPELINE_BY_LLVM_INSTRUCTION_TYPE: Dict[
    LlvmInstructionType, Optional[str]
] = {
    LlvmInstructionType.VALU: ExecutionPipeline.VALU.value,
    LlvmInstructionType.MATRIX: ExecutionPipeline.MATRIX.value,
    LlvmInstructionType.SCALAR: ExecutionPipeline.SCALAR.value,
    LlvmInstructionType.LDS: ExecutionPipeline.LDS.value,
    LlvmInstructionType.FLAT: ExecutionPipeline.FLAT.value,
    LlvmInstructionType.VMEM: ExecutionPipeline.VMEM_TEX.value,
    LlvmInstructionType.BRANCH: ExecutionPipeline.MISC.value,
    LlvmInstructionType.BARRIER: ExecutionPipeline.MISC.value,
    LlvmInstructionType.EXP: None,
    LlvmInstructionType.INTERNAL: None,
}


def compare_instruction_types(
    workload: str, process_records: List[ProcessRecord], gpu_arch: str
) -> pd.DataFrame:
    """Return one row of COMPARISON_COLUMNS per sampled instruction with an
    execution pipeline reported by the hardware.

    Both types use the names of the execution pipelines. The compiler type is
    empty when it maps to no execution pipeline, for example at s_waitcnt.
    """
    instructions = pd.DataFrame(
        [
            (
                workload,
                process.pid,
                code_object.code_object_id,
                line.code_object_offset,
                line.instruction,
                line.hardware_instruction_type,
            )
            for process in process_records
            for code_object in process.code_objects
            for line in code_object.instruction_lines
            if line.hardware_instruction_type is not None
        ],
        columns=[
            "workload",
            "pid",
            "code_object_id",
            "code_object_offset",
            "instruction",
            "hardware_instruction_type",
        ],
    ).drop_duplicates(["pid", "code_object_id", "code_object_offset"])
    # The compiler assigns a type per mnemonic, so look up each instruction once.
    llvm_pipeline_by_instruction = {
        instruction: EXECUTION_PIPELINE_BY_LLVM_INSTRUCTION_TYPE.get(
            InstructionPipelines.lookup(instruction, gpu_arch)
        )
        for instruction in instructions["instruction"].unique()
    }
    return instructions.assign(
        llvm_instruction_type=instructions["instruction"].map(
            llvm_pipeline_by_instruction
        )
    ).sort_values(["pid", "code_object_id", "code_object_offset"])[COMPARISON_COLUMNS]
