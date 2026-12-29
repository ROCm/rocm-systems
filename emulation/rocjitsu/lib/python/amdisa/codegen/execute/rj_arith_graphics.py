# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from . import ExecuteContext
from .rj_arith_names import wave_api

CUBE_NAMES = {'V_CUBEID_F32', 'V_CUBESC_F32', 'V_CUBETC_F32', 'V_CUBEMA_F32'}

INTERP_NAMES = {
    'V_INTERP_P10_F32',
    'V_INTERP_P2_F32',
    'V_INTERP_P10_F16_F32',
    'V_INTERP_P2_F16_F32',
    'V_INTERP_P10_RTZ_F16_F32',
    'V_INTERP_P2_RTZ_F16_F32',
}

# Architecture suffix of the MULLIT entry points. RDNA3 and RDNA3.5 own the unsuffixed entry
# and RDNA4 the _gfx12 entry; all three accept bit-exact semantics. gfx1250 inherits the same
# model through a loose-only entry until its captures are reviewed.
MULLIT_ARCH_SUFFIX = {
    'rdna1': '_gfx10',
    'rdna2': '_gfx10',
    'rdna3_5': '',
    'rdna3': '',
    'rdna4': '_gfx12',
    'cdna5': '_gfx1250',
}


def gen_interp(ctx: ExecuteContext) -> str | None:
    arch, mnemonic = ctx.arch_name, ctx.inst.name
    dst, src, enc_name = ctx.dst_ops, ctx.src_ops, ctx.enc_name
    if arch not in ('rdna3', 'rdna3_5', 'rdna4') or mnemonic not in INTERP_NAMES:
        return None
    if enc_name != 'ENC_VINTERP' or len(dst) != 1 or len(src) != 3:
        return None
    half = 'F16' in mnemonic
    p2 = '_P2_' in mnemonic
    func = 'rj_internal_arith_' + mnemonic.lower()
    terms = [
        f'((inst_.neg & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_NEG_{letter} : 0u)'
        for i, letter in enumerate('ABC')
    ]
    terms += [
        '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
    ]
    if half:
        opsel = 'inst_.opsel' if arch == 'rdna4' else 'inst_.op_sel'
        terms += [f'(({opsel} & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u)']
        terms += [
            f'(({opsel} & {8 if p2 else 4}) ? RJ_INTERNAL_ARITH_ALU_HIGH_{"D" if p2 else "C"} : 0u)'
        ]
    controls = 'wf.cu().arithmetic_flags()'
    wave32, wave64 = wave_api(func, 32), wave_api(func, 64)
    return '\n'.join(
        [
            '  const uint64_t modifiers = ' + ' | '.join(terms) + ';',
            f'  amdgpu::arith::execute_interp<{str(p2).lower()}, {str(half).lower()}>(',
            f'      wf, {wave32}, {wave64},',
            f'      {controls}, modifiers,',
            f'      {dst[0]}, {", ".join(src)});',
        ]
    )


def gen_cube(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch
        not in (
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
        or mnemonic not in CUBE_NAMES
        or not is_vop3
    ):
        return None
    if len(dst) != 1 or len(src) != 3:
        return None
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch in ('rdna4', 'cdna5') else '')
    )
    lines = [
        '  uint64_t flags = wf.cu().arithmetic_flags();',
        '  flags |= uint64_t(wf.fp_round_mode_f32()) << 24;',
        '  if (wf.ieee_mode()) flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;',
    ]
    if arch not in ('rdna4', 'cdna5'):
        lines += [
            '  if (!wf.dx10_clamp()) flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;'
        ]
    lines += [
        '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
        '      ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |',
        '      ((inst_.abs & 4) ? RJ_INTERNAL_ARITH_ALU_ABS_C : 0u) |',
        '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        '      ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |',
        '      ((inst_.neg & 4) ? RJ_INTERNAL_ARITH_ALU_NEG_C : 0u) |',
        '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
        '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
    ]
    from .rj_arith_float import RjArithBody

    def emit(routed: bool) -> str:
        helper = 'execute_dpp_ternary32' if routed else 'execute_ternary32'
        tail = (
            'amdgpu::arith::decode_native_dpp(*this, wf)'
            if routed
            else ('0xF, 0xF, wf.exec() & wf.vgpr_write_mask()')
        )
        return '\n'.join(
            [
                *lines,
                f'  amdgpu::arith::{helper}(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
                f'      {dst[0]}, {", ".join(src)}, {tail});',
            ]
        )

    body = RjArithBody(emit(False))
    if arch in ('rdna3', 'rdna3_5', 'rdna4'):
        body.native_dpp = emit(True) + '\n'
    return body


def gen_mullit(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch not in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4', 'cdna5')
        or mnemonic != 'V_MULLIT_F32'
        or not is_vop3
    ):
        return None
    if len(dst) != 1 or len(src) != 3:
        return None
    func = 'rj_internal_arith_v_mullit_f32' + MULLIT_ARCH_SUFFIX[arch]
    terms = []
    for i, letter in enumerate('ABC'):
        terms += [
            f'((inst_.abs & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_ABS_{letter} : 0u)',
            f'((inst_.neg & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_NEG_{letter} : 0u)',
        ]
    terms += [
        '(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)',
        '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
    ]
    from .rj_arith_float import RjArithBody

    pre12 = str(arch not in ('rdna4', 'cdna5')).lower()

    def emit(native: bool) -> str:
        setup = (
            ['  const auto route = amdgpu::arith::decode_native_dpp(*this, wf);']
            if native
            else []
        )
        return '\n'.join(
            setup
            + [
                '  const uint64_t modifiers = ' + ' | '.join(terms) + ';',
                f'  amdgpu::arith::execute_float_ternary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                '      wf.cu().arithmetic_flags(), modifiers,',
                f'      {dst[0]}, {", ".join(src)}, {pre12}{", &route" if native else ""});',
            ]
        )

    body = RjArithBody(emit(False))
    if arch in ('rdna3', 'rdna3_5', 'rdna4'):
        body.native_dpp = emit(True) + '\n'
    return body
