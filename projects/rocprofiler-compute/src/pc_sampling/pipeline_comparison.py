# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Compare the LLVM pipeline of each sampled instruction with its hardware
instruction type.

Both sides use the pipeline names of the hardware instruction type. EXP and NONE
come only from the LLVM side.
"""

from pathlib import Path
from typing import List, Optional

import pandas as pd

from pc_sampling.code_object_analysis import InstructionPipelines
from pc_sampling.pc_samples import PcSamples
from pc_sampling.pc_sampling_analysis import (
    INSTRUCTION_KEY,
    pick_hardware_instruction_types,
)
from utils.logger import console_warning

PIPELINE_COMPARISON_FILE_NAME = "debug_pc_sampling_instruction_types.csv"
# The name of each LLVM pipeline in the hardware instruction type names
HARDWARE_NAME_BY_LLVM_PIPELINE = {
    "VALU": "VALU",
    "MATRIX": "MATRIX",
    "SCALAR": "SCALAR",
    "LDS": "LDS",
    "FLAT": "FLAT",
    "VMEM": "VMEM_TEX",
    "BRANCH": "MISC",
    "BARRIER": "MISC",
    "EXP": "EXP",
    "INTERNAL": "NONE",
}
# Names the LLVM pipeline of a mnemonic without a matching prefix
UNKNOWN_PIPELINE = "UNKNOWN"
COMPARISON_COLUMNS = [
    "pid",
    *INSTRUCTION_KEY,
    "instruction",
    "llvm_pipeline",
    "hardware_instruction_type",
]


def compare_pipelines(
    pc_samples: List[PcSamples], gpu_arch: Optional[str]
) -> pd.DataFrame:
    """Return one row per instruction that has a hardware instruction type.

    Each row holds the LLVM pipeline and the hardware instruction type of one
    instruction of one process.
    """
    comparisons = [
        _compare_process_pipelines(process_samples, gpu_arch)
        for process_samples in pc_samples
    ]
    if not comparisons:
        return pd.DataFrame(columns=COMPARISON_COLUMNS)
    return pd.concat(comparisons, ignore_index=True)


def write_pipeline_comparison(
    workload_path: Path, pc_samples: List[PcSamples], gpu_arch: Optional[str]
) -> None:
    """Write the pipeline comparison of a workload into its folder."""
    comparison_path = workload_path / PIPELINE_COMPARISON_FILE_NAME
    compare_pipelines(pc_samples, gpu_arch).to_csv(comparison_path, index=False)
    console_warning(f"Created file: {comparison_path}")


def _compare_process_pipelines(
    process_samples: PcSamples, gpu_arch: Optional[str]
) -> pd.DataFrame:
    """Return the pipeline comparison of the instructions of one process."""
    samples = process_samples.samples.assign(
        hardware_instruction_type=pick_hardware_instruction_types(
            process_samples.samples
        )
    )
    instructions = (
        samples
        .loc[
            samples["hardware_instruction_type"].notna(),
            [*INSTRUCTION_KEY, "hardware_instruction_type"],
        ]
        .drop_duplicates(INSTRUCTION_KEY)
        .sort_values(INSTRUCTION_KEY)
    )
    instruction_texts = [
        process_samples.instructions.get(instruction_key, (None, None))[0]
        for instruction_key in instructions[INSTRUCTION_KEY].itertuples(
            index=False, name=None
        )
    ]
    return pd.DataFrame(
        {
            "pid": process_samples.pid,
            "code_object_id": instructions["code_object_id"].to_numpy(),
            "code_object_offset": instructions["code_object_offset"].to_numpy(),
            "instruction": instruction_texts,
            "llvm_pipeline": [
                _llvm_pipeline(instruction_text, gpu_arch)
                for instruction_text in instruction_texts
            ],
            "hardware_instruction_type": instructions[
                "hardware_instruction_type"
            ].to_numpy(),
        },
        columns=COMPARISON_COLUMNS,
    )


def _llvm_pipeline(instruction: Optional[str], gpu_arch: Optional[str]) -> str:
    """Return the LLVM pipeline of an instruction in the hardware names."""
    llvm_pipeline = InstructionPipelines.lookup(instruction, gpu_arch)
    return HARDWARE_NAME_BY_LLVM_PIPELINE.get(llvm_pipeline, UNKNOWN_PIPELINE)
