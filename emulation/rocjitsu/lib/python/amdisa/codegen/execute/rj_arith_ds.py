# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Register-only DS routing; memory scheduling remains in rocjitsu."""

from . import ExecuteContext
from .rj_arith_names import wave_api

DS_ARCHITECTURES = (
    'cdna1',
    'cdna2',
    'cdna3',
    'cdna4',
    'cdna5',
    'rdna1',
    'rdna2',
    'rdna3',
    'rdna3_5',
    'rdna4',
)

DS_NAMES = {'DS_PERMUTE_B32', 'DS_BPERMUTE_B32', 'DS_BPERMUTE_FI_B32', 'DS_SWIZZLE_B32'}


def gen_ds(ctx: ExecuteContext) -> str | None:
    arch, mnemonic = ctx.arch_name, ctx.inst.name
    dst, src = ctx.dst_ops, ctx.src_ops
    if arch not in DS_ARCHITECTURES or mnemonic not in DS_NAMES or len(dst) != 1:
        return None
    if arch not in ('rdna4', 'cdna5') and mnemonic == 'DS_BPERMUTE_FI_B32':
        return None
    swizzle = mnemonic == 'DS_SWIZZLE_B32'
    if len(src) != (1 if swizzle else 2):
        return None
    offset = '  const uint16_t offset = inst_.offset0 | (inst_.offset1 << 8);\n'
    flags = 'wf.cu().arithmetic_flags()'
    if swizzle:
        return (
            offset
            + f'  amdgpu::arith::execute_ds_swizzle(wf, {flags}, {dst[0]}, {src[0]}, offset);'
        )
    func = 'rj_internal_arith_' + mnemonic.lower()
    # CDNA and gfx12 span Wave64; older Radeon profiles use two 32-lane groups.
    wave64 = func + (
        '_gfx12'
        if arch not in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5')
        and mnemonic != 'DS_BPERMUTE_FI_B32'
        else ''
    )
    backward = 'BPERMUTE' in mnemonic
    inactive = '_FI_' in mnemonic
    return offset + (
        f'  amdgpu::arith::execute_ds_permute<{str(backward).lower()}, {str(inactive).lower()}>(\n'
        f'      wf, {wave_api(func, 32)}, {wave_api(wave64, 64)}, {flags},\n'
        f'      {dst[0]}, {src[0]}, {src[1]}, offset);'
    )
