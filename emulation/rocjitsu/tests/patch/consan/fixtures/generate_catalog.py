# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Add independent native kernels to the multi-entry simulator fixture."""

from pathlib import Path
import sys


def main():
    template, output = (Path(value) for value in sys.argv[1:3])
    extra_entries, argument_count = map(int, sys.argv[3:])
    kernarg_bytes = 4 * argument_count
    arguments = ' []\n'
    if argument_count:
        arguments = '\n' + ''.join(
            f'      - .name: arg{index}\n'
            f'        .offset: {4 * index}\n'
            '        .size: 4\n'
            '        .value_kind: by_value\n'
            for index in range(argument_count)
        )

    code = []
    metadata = []
    for index in range(extra_entries):
        name = f'catalog_{index}'
        code.append(f"""
.text
.globl {name}
.type {name},@function
.p2align 8
{name}:
  s_endpgm
.size {name}, .-{name}
  descriptor {name}, {kernarg_bytes}, 16, 8, 0
""")
        metadata.append(f"""  - .name: {name}
    .symbol: {name}.kd
    .kernarg_segment_size: {kernarg_bytes}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 8
    .wavefront_size: 32
    .max_flat_workgroup_size: 64
    .args:{arguments}""")

    source = template.read_text()
    note = '\n.amdgpu_metadata\n'
    kernels = '\namdhsa.kernels:\n'
    assert source.count(note) == source.count(kernels) == 1
    source = source.replace(note, ''.join(code) + note)
    output.write_text(source.replace(kernels, kernels + ''.join(metadata)))


if __name__ == '__main__':
    main()
