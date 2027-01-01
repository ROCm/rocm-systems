# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rj-arith comparison bindings with decoder-owned mask result commits."""

from .rj_arith_float import RjArithBody
from . import ExecuteContext
from .rj_arith_float import RjArithBody
from .rj_arith_names import wave_api

INTEGER_COMPARISONS = {}


for prefix in ('V_CMP', 'V_CMPX'):
    for dtype in ('I16', 'U16', 'I32', 'U32', 'I64', 'U64'):
        bits = int(dtype[1:])
        for predicate in ('LT', 'EQ', 'LE', 'GT', 'NE', 'GE'):
            INTEGER_COMPARISONS[f'{prefix}_{predicate}_{dtype}'] = (bits, False)
        for predicate in ('F', 'T'):
            INTEGER_COMPARISONS[f'{prefix}_{predicate}_{dtype}'] = (bits, True)


def supports_integer_compare(arch, mnemonic):
    """Whether this profile and operand width use the shared comparison API."""
    if mnemonic not in INTEGER_COMPARISONS:
        return False
    return arch in ('rdna3', 'rdna4', 'cdna3', 'cdna4', 'cdna5') or (
        arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5')
        and INTEGER_COMPARISONS[mnemonic][0] in (16, 32, 64)
    )


def mask_result_writer(mnemonic, dst, result_writer, cmpx_writes_vcc):
    if cmpx_writes_vcc and mnemonic.startswith('V_CMPX_'):
        # GFX9 CMPX writes the scalar mask destination as well as EXEC.
        # Keep the decoder's EXEC writer, which also applies modifier masks.
        mask_write = (
            f'amdgpu::write_wave_mask_scalar({dst[0]}, wf, result);'
            if dst
            else 'wf.set_vcc_mask(result);'
        )
        exec_write = (
            f'{result_writer}(result);' if result_writer else 'wf.set_exec(result);'
        )
        result_writer = f'[&](uint64_t result) {{ {mask_write} {exec_write} }}'
        return result_writer
    if result_writer is None:
        if mnemonic.startswith('V_CMPX_'):
            write = 'wf.set_exec(result);'
        elif dst:
            write = f'amdgpu::write_wave_mask_scalar({dst[0]}, wf, result);'
        else:
            write = 'wf.set_vcc_mask(result);'
        result_writer = f'[&](uint64_t result) {{ {write} }}'
    return result_writer


def gen_integer_compare(ctx: ExecuteContext) -> str | None:
    arch, mnemonic = ctx.arch_name, ctx.inst.name
    dst, src = ctx.dst_ops, ctx.src_ops
    is_vop3, result_writer = ctx.is_vop3, ctx.result_writer
    if not supports_integer_compare(arch, mnemonic):
        return None
    if len(src) != 2 or len(dst) > 1:
        return None
    bits, constant = INTEGER_COMPARISONS[mnemonic]
    lines = []
    modifiers = '0'
    if bits == 16 and is_vop3 and ctx.profile.uses_true16_vop3_opsel:
        lines += [
            '  const uint32_t opsel = amdgpu::vop3_opsel(inst_);',
            '  const uint64_t modifiers = ((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |',
            '                             ((opsel & 2) ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u);',
        ]
        modifiers = 'modifiers'
    result_writer = mask_result_writer(
        mnemonic, dst, result_writer, ctx.cmpx_writes_vcc
    )
    func = 'rj_internal_arith_' + mnemonic.lower()
    lines += [
        f'  amdgpu::arith::execute_compare<{bits}>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {src[0]}, {src[1]}, {str(constant).lower()}, {result_writer});',
    ]
    return '\n'.join(lines)


FLOAT_PREDICATES = (
    'F',
    'LT',
    'EQ',
    'LE',
    'GT',
    'LG',
    'GE',
    'O',
    'U',
    'NGE',
    'NLG',
    'NGT',
    'NLE',
    'NEQ',
    'NLT',
    'T',
)


FLOAT_COMPARISONS = {
    f'{prefix}_{predicate}_F{bits}': (bits, predicate in ('F', 'T'))
    for prefix in ('V_CMP', 'V_CMPX')
    for bits in (16, 32, 64)
    for predicate in FLOAT_PREDICATES
}


# GFX9/GFX10 XML spells the floating always-true predicate TRU rather than T.
for prefix in ('V_CMP', 'V_CMPX'):
    for bits in (16, 32, 64):
        FLOAT_COMPARISONS[f'{prefix}_TRU_F{bits}'] = (bits, True)


CLASS_COMPARISONS = {
    f'{prefix}_CLASS_F{bits}': bits
    for prefix in ('V_CMP', 'V_CMPX')
    for bits in (16, 32, 64)
}


def with_float_compare_routing(ctx: ExecuteContext, body: str) -> RjArithBody:
    """Bind native SDWA on GFX10 or native DPP on newer RDNA vector compares."""
    result = RjArithBody(body)
    bits, constant = FLOAT_COMPARISONS[ctx.inst.name]
    if not ctx.arch_name.startswith('rdna') or bits == 64:
        return result
    gfx10 = ctx.arch_name in ('rdna1', 'rdna2')
    if gfx10 and ctx.is_vop3:
        return result
    mnemonic = ctx.inst.name
    skip = (
        '!amdgpu::rdna_constant_compare_reads_inputs(wf.cu().arithmetic_flags(), wf.dx10_clamp())'
        if constant
        else 'false'
    )
    if mnemonic.startswith('V_CMPX_'):
        write = 'wf.set_exec(result);'
    elif gfx10:
        write = (
            'if (sdwa_sd_) amdgpu::write_explicit_lane_mask(wf.sgpr_alloc().base + sdwa_sdst_, wf, result); '
            'else wf.set_vcc_mask(result);'
        )
    elif ctx.is_vop3:
        write = f'amdgpu::write_wave_mask_scalar({ctx.dst_ops[0]}, wf, result);'
    else:
        write = 'wf.set_vcc_mask(result);'
    writer = f'[&](uint64_t result) {{ {write} }}'
    if gfx10:
        func = f'rj_internal_arith_v_cmp_sdwa_f{bits}'
        pred = mnemonic.split('_')[2].replace('TRU', 'T')
        index = FLOAT_PREDICATES.index(pred)
        result.native_sdwa = (
            f'  amdgpu::arith::execute_sdwa_float_compare<{bits}>(*this, wf, {func}_w32_gfx10, {func}_w64_gfx10, '
            f'{", ".join(ctx.src_ops)}, {index}, {skip}, {writer});\n'
        )
    else:
        func = (
            'rj_internal_arith_'
            + mnemonic.lower()
            + ('_gfx12' if ctx.arch_name == 'rdna4' else '_gfx1150')
        )
        result.native_dpp = (
            f'  amdgpu::arith::execute_dpp_float_compare<{bits}>(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)}, '
            f'{", ".join(ctx.src_ops)}, {str(ctx.arch_name != "rdna4").lower()}, {skip}, {writer});\n'
        )
    return result


def gen_float_compare(ctx: ExecuteContext) -> str | None:
    arch, mnemonic = ctx.arch_name, ctx.inst.name
    dst, src = ctx.dst_ops, ctx.src_ops
    is_vop3, result_writer = ctx.is_vop3, ctx.result_writer
    if (
        arch
        not in (
            'rdna1',
            'rdna2',
            'rdna3',
            'rdna3_5',
            'rdna4',
            'cdna1',
            'cdna2',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in FLOAT_COMPARISONS
    ):
        return None
    if len(src) != 2 or len(dst) > 1:
        return None
    bits, constant = FLOAT_COMPARISONS[mnemonic]
    gfx10 = arch in ('rdna1', 'rdna2')
    if '_TRU_' in mnemonic and not (arch.startswith('cdna') or gfx10):
        return None
    # GFX12 removed the constant predicates; their rj-arith APIs describe RDNA3.
    if arch == 'rdna4' and constant:
        return None
    lines = []
    modifiers = '0'
    if is_vop3:
        lines += [
            '  uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '                       ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |',
            '                       ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            '                       ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |',
            '                       (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
        ]
        if bits == 16 and not gfx10:
            lines += [
                '  const uint32_t opsel = amdgpu::vop3_opsel(inst_);',
                '  modifiers |= ((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |',
                '               ((opsel & 2) ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u);',
            ]
        modifiers = 'modifiers'
    result_writer = mask_result_writer(
        mnemonic, dst, result_writer, ctx.cmpx_writes_vcc
    )
    if arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5'):
        suffix = '_gfx10' if gfx10 else '_gfx1150'
        func = 'rj_internal_arith_' + mnemonic.lower().replace('_tru_', '_t_') + suffix
        skip_inputs = str(constant).lower()
        if constant:
            skip_inputs = (
                '!amdgpu::rdna_constant_compare_reads_inputs('
                'wf.cu().arithmetic_flags(), wf.dx10_clamp())'
            )
        lines += [
            f'  amdgpu::arith::execute_float_compare<{bits}>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            '      wf.cu().arithmetic_flags() | (wf.dx10_clamp() ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF),',
            f'      {modifiers}, {src[0]}, {src[1]}, {skip_inputs},',
            f'      {result_writer}, exec_mask, /*observe_full_exec=*/false);',
        ]
        return '\n'.join(lines)
    if arch in ('cdna3', 'cdna4'):
        func = (
            'rj_internal_arith_' + mnemonic.lower().replace('_tru_', '_t_') + '_gfx950'
        )
        skip_inputs = (
            '!amdgpu::arith::gfx950_constant_compare_reads_inputs('
            'wf.cu().arithmetic_flags(), wf.dx10_clamp())'
            if constant
            else 'false'
        )
        lines += [
            f'  amdgpu::arith::execute_float_compare<{bits}>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            '      wf.cu().arithmetic_flags() | (wf.dx10_clamp() ? 0 : RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF),',
            f'      {modifiers}, {src[0]}, {src[1]}, {skip_inputs},',
            f'      {result_writer}, exec_mask, /*observe_full_exec=*/false);',
        ]
        return '\n'.join(lines)
    # CDNA retains the inherited numerical model without claiming gfx12 FP status.
    func = (
        'rj_internal_arith_'
        + mnemonic.lower().replace('_tru_', '_t_')
        + ('_gfx12' if arch == 'rdna4' else '')
    )
    if arch == 'cdna1':
        skip_inputs = str(constant).lower()
        call = f'execute_float_compare_wave64<{bits}>(wf, {wave_api(func, 64)}_gfx908,'
        lines += [
            f'  amdgpu::arith::{call}',
            f'      wf.cu().arithmetic_flags(), {modifiers},',
            f'      {src[0]}, {src[1]}, {skip_inputs},',
            f'      {result_writer}, exec_mask);',
        ]
        return '\n'.join(lines)
    lines += [
        f'  amdgpu::arith::execute_float_compare<{bits}>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {src[0]}, {src[1]}, {str(constant).lower()},',
        f'      {result_writer}, exec_mask);',
    ]
    return '\n'.join(lines)


def gen_class_compare(ctx: ExecuteContext) -> str | None:
    arch, mnemonic = ctx.arch_name, ctx.inst.name
    dst, src = ctx.dst_ops, ctx.src_ops
    is_vop3, result_writer = ctx.is_vop3, ctx.result_writer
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
        or mnemonic not in CLASS_COMPARISONS
    ):
        return None
    if len(src) != 2 or len(dst) > 1:
        return None
    bits = CLASS_COMPARISONS[mnemonic]
    lines = []
    modifiers = '0'
    if is_vop3:
        lines += [
            '  uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '                       ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            '                       (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
        ]
        if bits == 16 and ctx.profile.uses_true16_vop3_opsel:
            lines += [
                '  const uint32_t opsel = amdgpu::vop3_opsel(inst_);',
                '  modifiers |= ((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |',
                '               ((opsel & 2) ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u);',
            ]
        modifiers = 'modifiers'
        if arch == 'cdna4':
            lines += [
                '  if (inst_.clamp && wf.exec() &&',
                '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==',
                '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
                '    wf.report_instruction_execution_error(',
                '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
                '    return;',
                '  }',
            ]
    # RDNA and CDNA3/CDNA4 CLASS/CMPX_CLASS identify raw classes and preserve sticky status.
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch.startswith('rdna') or arch in ('cdna3', 'cdna4') else '')
    )
    result_writer = mask_result_writer(
        mnemonic, dst, result_writer, ctx.cmpx_writes_vcc
    )
    lines += [
        f'  amdgpu::arith::execute_compare<{bits}, {min(bits, 32)}>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {src[0]}, {src[1]}, false, {result_writer});',
    ]
    body = RjArithBody('\n'.join(lines))
    if (
        not is_vop3
        and bits != 64
        and (arch == 'cdna4' or (arch == 'cdna3' and mnemonic.startswith('V_CMPX_')))
    ):
        body.dpp_prefix = (
            '  if (inst_.src0 == amdgpu::SRC_SDWA && wf.exec() &&\n'
            '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==\n'
            '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {\n'
            '    wf.report_instruction_execution_error(\n'
            '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);\n'
            '    return;\n'
            '  }\n'
        )
    if arch in ('rdna1', 'rdna2') and not is_vop3 and bits != 64:
        write = (
            'wf.set_exec(result);'
            if mnemonic.startswith('V_CMPX_')
            else 'if (sdwa_sd_) amdgpu::write_explicit_lane_mask(wf.sgpr_alloc().base + sdwa_sdst_, wf, result); '
            'else wf.set_vcc_mask(result);'
        )
        func = f'rj_internal_arith_v_cmp_class_sdwa_f{bits}'
        body.native_sdwa = (
            f'  amdgpu::arith::execute_sdwa_class<{bits}>(*this, wf, {func}_w32_gfx10, '
            f'{func}_w64_gfx10, {src[0]}, {src[1]}, [&](uint64_t result) {{ {write} }});\n'
        )
    if arch in ('rdna3', 'rdna3_5', 'rdna4') and bits != 64:
        write = (
            'wf.set_exec(result);'
            if mnemonic.startswith('V_CMPX_')
            else (
                f'amdgpu::write_wave_mask_scalar({dst[0]}, wf, result);'
                if is_vop3
                else 'wf.set_vcc_mask(result);'
            )
        )
        body.native_dpp = (
            f'  amdgpu::arith::execute_dpp_class<{bits}>(*this, wf, {wave_api(func, 32)}, '
            f'{wave_api(func, 64)}, {src[0]}, {src[1]}, [&](uint64_t result) {{ {write} }});\n'
        )
    return body


COMPARE_NAMES = (
    set(INTEGER_COMPARISONS) | set(FLOAT_COMPARISONS) | set(CLASS_COMPARISONS)
)
