# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Names that PC sampling gives to instructions and samples.

The SDK reports an instruction type and a stall reason for each stochastic
sample. The hardware runs each instruction on one execution pipeline. The
compiler assigns each instruction an LLVM instruction type.

pandas does not match a member of these enums against a string column with ==,
so code passes member.value to pandas.
"""

from enum import Enum


class SdkInstructionType(str, Enum):
    """Instruction type that the SDK reports for a sample, without its prefix."""

    NONE = "NONE"
    VALU = "VALU"
    MATRIX = "MATRIX"
    SCALAR = "SCALAR"
    TEX = "TEX"
    LDS = "LDS"
    LDS_DIRECT = "LDS_DIRECT"
    FLAT = "FLAT"
    EXPORT = "EXPORT"
    MESSAGE = "MESSAGE"
    BARRIER = "BARRIER"
    BRANCH_NOT_TAKEN = "BRANCH_NOT_TAKEN"
    BRANCH_TAKEN = "BRANCH_TAKEN"
    JUMP = "JUMP"
    OTHER = "OTHER"
    # The wave had no instruction ready to issue.
    NO_INST = "NO_INST"
    DUAL_VALU = "DUAL_VALU"


class StallReason(str, Enum):
    """Reason that the SDK reports for a wave that did not issue."""

    NONE = "NONE"
    NO_INSTRUCTION_AVAILABLE = "NO_INSTRUCTION_AVAILABLE"
    ALU_DEPENDENCY = "ALU_DEPENDENCY"
    WAITCNT = "WAITCNT"
    INTERNAL_INSTRUCTION = "INTERNAL_INSTRUCTION"
    BARRIER_WAIT = "BARRIER_WAIT"
    ARBITER_NOT_WIN = "ARBITER_NOT_WIN"
    ARBITER_WIN_EX_STALL = "ARBITER_WIN_EX_STALL"
    OTHER_WAIT = "OTHER_WAIT"
    SLEEP_WAIT = "SLEEP_WAIT"
    LAST = "LAST"


class ExecutionPipeline(str, Enum):
    """Execution pipeline of a SIMD that runs an instruction."""

    VALU = "VALU"
    MATRIX = "MATRIX"
    SCALAR = "SCALAR"
    VMEM_TEX = "VMEM_TEX"
    FLAT = "FLAT"
    LDS = "LDS"
    MISC = "MISC"


class LlvmInstructionType(str, Enum):
    """Instruction type that the compiler assigns to an instruction."""

    VALU = "VALU"
    MATRIX = "MATRIX"
    SCALAR = "SCALAR"
    LDS = "LDS"
    FLAT = "FLAT"
    VMEM = "VMEM"
    BRANCH = "BRANCH"
    BARRIER = "BARRIER"
    EXP = "EXP"
    # Instructions that no execution pipeline runs, such as s_waitcnt
    INTERNAL = "INTERNAL"
