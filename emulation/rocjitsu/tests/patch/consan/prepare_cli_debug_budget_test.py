# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the image-copy budget with debug data and mostly native entries."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    prepare, assembler, linker, root = (Path(value).resolve() for value in sys.argv[1:])
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='prepare-debug-budget-', dir=root))
    print(f'evidence: {directory}', flush=True)
    names = ['lds_kernel', *(f'native_{index}' for index in range(54))]
    assembly = directory / 'debug-budget.s'
    code = []
    metadata = []
    for name in names:
        body = (
            'v_mov_b32 v1, 0\n  ds_store_b32 v1, v1\n  s_wait_dscnt 0\n  '
            if name == 'lds_kernel'
            else ''
        )
        code.append(f"""
.text
.globl {name}
.type {name},@function
.p2align 8
{name}:
  {body}s_endpgm
.size {name}, .-{name}
.rodata
.p2align 6
.amdhsa_kernel {name}
  .amdhsa_group_segment_fixed_size 256
  .amdhsa_kernarg_size 8
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_user_sgpr_count 15
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_next_free_vgpr 8
  .amdhsa_next_free_sgpr 16
  .amdhsa_wavefront_size32 1
  .amdhsa_reserve_vcc 1
.end_amdhsa_kernel
""")
        metadata.append(f"""
  - .name: {name}
    .symbol: {name}.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 256
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .vgpr_count: 8
    .wavefront_size: 32
    .max_flat_workgroup_size: 64
    .args:
      - .name: seed
        .size: 4
        .offset: 0
        .value_kind: by_value""")
    assembly.write_text(
        '.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"\n'
        + ''.join(code)
        + '.amdgpu_metadata\n---\namdhsa.version: [1, 2]\n'
        + 'amdhsa.target: "amdgcn-amd-amdhsa--gfx1250"\namdhsa.kernels:'
        + ''.join(metadata)
        + '\n...\n.end_amdgpu_metadata\n'
        + '.section .debug_info,"",@progbits\n.space 5 * 1024 * 1024\n'
    )
    obj = assembly.with_suffix('.o')
    image = assembly.with_suffix('.hsaco')
    subprocess.run(
        [
            assembler,
            '-target',
            'amdgcn-amd-amdhsa',
            '-mcpu=gfx1250',
            '-mcode-object-version=5',
            '-c',
            assembly,
            '-o',
            obj,
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([linker, '-shared', obj, '-o', image], check=True, timeout=60)
    budget = 256 * 1024 * 1024
    assert image.stat().st_size < budget < len(names) * image.stat().st_size

    automatic = directory / 'automatic'
    command = [prepare, image, 'gfx1250', automatic]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result
    report = json.loads((automatic / 'preparation.json').read_text())
    assert report['requested_coverage'] == 'complete', report
    assert report['inventory_entries'] == report['requested'] == len(names), report
    assert (
        report['instrumented'] == 1 and report['no_probes_needed'] == len(names) - 1
    ), report
    assert report['blocked'] == 0 and (automatic / 'ready').is_file(), report
    assert [
        row['entry']
        for row in report['entries']
        if row['disposition'] == 'instrumented'
    ] == ['lds_kernel'], report

    trace = directory / 'trace'
    result = subprocess.run(
        [prepare, image, 'gfx1250', trace, '--profile', 'execution-trace'],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2, result
    assert (
        'selected input copies exceed bounded image analysis budget' in result.stderr
    ), result
    assert not trace.exists(), result


if __name__ == '__main__':
    main()
