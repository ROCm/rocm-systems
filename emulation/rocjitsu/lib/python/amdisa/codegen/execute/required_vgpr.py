# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared rejection guard for execution paths requiring a VGPR operand."""


def append_required_vgpr_offset(lines: list[str], name: str, operand: str) -> None:
    """Resolve a banked tuple, reporting failure before the caller uses it."""
    lines.append(f'  auto {name} = {operand}.encoded_vgpr_offset(wf);')
    lines.append(f'  if (!{name}) {{')
    lines.append('    wf.report_instruction_execution_error(')
    lines.append('        amdgpu::InstructionExecutionError::UnsupportedOperandValue);')
    lines.append('    return;')
    lines.append('  }')
