# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT


import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from amdisa.codegen.execute import ExecuteContext
from amdisa.isa_profile import Cdna4Profile, CdnaProfile, Rdna1Profile, Rdna2Profile
from amdisa.codegen.execute.rj_arith_float import (
    FMA_F32,
    CDNA_MATH_F16,
    CDNA_MATH_F32,
    CDNA_MATH_F64,
    gen_float_unary16,
    gen_float_unary64,
    gen_float_fma32,
    gen_float_binary32,
    gen_float_unary32,
)
from rj_arith_headers import (
    assert_not_routes_symbol,
    assert_routes_symbol,
    assert_routes_to,
    public_headers,
    routes_symbol,
)

# Expected architecture routing of the shared entry points. RDNA3 owns the unsuffixed
# entries, RDNA4 the _gfx12 entries, CDNA3 (gfx942) the _gfx942 entries, and CDNA4
# (gfx950) the _gfx950 entries. Gfx10 conversions accept numeric mode 2 based on
# RDNA1/2 captures. CDNA1/2 use _gfx9. RDNA 3.5 shares the RDNA3 conversion
# entries measured on gfx1151.
# These are spelled out rather than imported so changing the map fails these tests.
CONVERSION_SUFFIX = {
    'rdna3': '',
    'rdna3_5': '',
    'rdna4': '_gfx12',
    'cdna1': '_gfx9',
    'cdna2': '_gfx9',
    'cdna3': '_gfx942',
    'cdna4': '_gfx950',
    'cdna5': '_gfx1250',
    'rdna1': '_gfx10',
    'rdna2': '_gfx10',
}

# Byte and nibble conversions predate the per-architecture split: every architecture shares
# the two RDNA entries, which carry no MODE-dependent behaviour to qualify.
BYTE_SUFFIX = {
    'rdna3': '',
    'rdna4': '_gfx12',
    'cdna3': '',
    'cdna4': '',
    'cdna5': '_gfx12',
    'cdna1': '',
    'cdna2': '',
    'rdna1': '',
    'rdna2': '',
    'rdna3_5': '',
}

FMA64_SUFFIX = {
    'rdna2': '_gfx10',
    'rdna3': '',
    'rdna3_5': '',
    'rdna4': '_gfx12',
    'cdna3': '_gfx942',
    'cdna4': '_gfx950',
    'cdna5': '_gfx1250',
    'cdna1': '_gfx950',
    'cdna2': '_gfx950',
    'rdna1': '_gfx1010',
}


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_generated_float_methods_use_policy_and_no_legacy_fast_path(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    for encoding in ('vop1', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            native = 'arith::execute_dpp_selection<32' in body and re.match(
                r'V(?:Frexp|Ceil|Rndne|Floor|Trunc)', match[1]
            )
            native_fract = 'arith::execute_dpp_sfu<32, true>(' in body
            native_sfu = 'arith::execute_dpp_sfu<32>(' in body
            native_sqrt = 'arith::execute_dpp_sqrt_f32(' in body
            if (
                'arith::execute_float_unary32' not in body
                and not native
                and not native_fract
                and not native_sfu
                and not native_sqrt
            ):
                continue

            assert 'try_execute_' not in body, match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            if native_fract:
                assert re.fullmatch(r'VFractF32Vop[13]', match[1])
            elif native_sfu:
                assert re.fullmatch(
                    r'V(RcpIflag|Rcp|Rsq|Exp|Log|Sin|Cos)F32Vop[13]', match[1]
                )
            elif native_sqrt:
                assert match[1] in ('VSqrtF32Vop1', 'VSqrtF32Vop3')
            else:
                assert native or 'arithmetic_flags()' in body, match[1]
            checked += 1
    assert checked == 60


@pytest.mark.parametrize('arch,count', [('rdna3', 30), ('rdna4', 34)])
def test_generated_binary_float_methods_have_no_legacy_bypass(arch, count):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            native = 'arith::execute_dpp_selection<32' in body and re.fullmatch(
                r'V(?:Min|Max)(?:Num|imum)?F32Vop[23]', match[1]
            )
            if 'arith::execute_dpp_ldexp_or_fixup<false>' in body:
                assert match[1] == 'VLdexpF32Vop3'
                assert 'execute_modifier_impl' in match[0]
            elif not native and not any(
                call in body
                for call in (
                    'arith::execute_float_binary32',
                    'arith::execute_dpp_binary_f32',
                )
            ):
                continue

            assert 'try_execute_' not in body, match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            checked += 1
    assert checked == count


def context(
    arch,
    name,
    dst,
    src,
    *,
    is_vop3=False,
    enc_name='',
    opsel_exprs=('', ''),
    op_sel_hi_2_expr='',
    profile=None,
):
    return ExecuteContext(
        inst=SimpleNamespace(name=name),
        sem=None,
        dst_ops=dst,
        src_ops=src,
        profile=profile,
        enc_name=enc_name,
        is_vop3=is_vop3,
        has_abs=is_vop3,
        arch_name=arch,
        opsel_exprs=opsel_exprs,
        op_sel_hi_2_expr=op_sel_hi_2_expr,
    )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna3_5', 'rdna4'])
@pytest.mark.parametrize('name', sorted(FMA_F32))
def test_fma_operands_modifiers_and_optional_state(arch, name):
    accumulate = name in ('V_FMAC_F32', 'V_FMAC_DX9_ZERO_F32')
    literal = name in ('V_FMAAK_F32', 'V_FMAMK_F32')
    sources = ['a', 'b'] if accumulate else ['a', 'b', 'c']
    body = gen_float_fma32(context(arch, name, ['dst'], sources, is_vop3=not literal))
    if arch == 'rdna4' and name == 'V_FMAC_DX9_ZERO_F32':
        assert body is None
        return
    assert 'dst, a, b, dst' in body if accumulate else 'dst, a, b, c' in body
    assert ('RJ_INTERNAL_ARITH_ALU_NEG_C' in body) == (not accumulate and not literal)
    assert ('RJ_INTERNAL_ARITH_ALU_ABS_C' in body) == (not accumulate and not literal)
    suffix = '_gfx12' if arch == 'rdna4' else ''
    if arch in ('rdna3', 'rdna3_5') and (
        literal or name == 'V_FMA_F32' or (arch == 'rdna3_5' and name == 'V_FMAC_F32')
    ):
        suffix = '_gfx10'
    operation = 'fma_dx9_zero' if 'DX9_ZERO' in name else 'fma'
    for wave in (32, 64):
        assert re.search(
            rf'rj_internal_arith_v_{operation}_f32_w{wave}{suffix}\b', body
        )
    assert 'arithmetic_flags()' in body
    assert (
        gen_float_fma32(context('cdna2', name, ['dst'], sources, is_vop3=not literal))
        is None
    ) == ('DX9_ZERO' in name)
    assert (
        gen_float_fma32(
            context(arch, name, ['dst'], sources + ['extra'], is_vop3=not literal)
        )
        is None
    )


def test_literal_fma_sources_keep_their_arithmetic_order():
    assert 'dst, a, literal, b' in gen_float_fma32(
        context('rdna4', 'V_FMAMK_F32', ['dst'], ['a', 'literal', 'b'], is_vop3=False)
    )
    assert 'dst, a, b, literal' in gen_float_fma32(
        context('rdna3', 'V_FMAAK_F32', ['dst'], ['a', 'b', 'literal'], is_vop3=False)
    )


@pytest.mark.parametrize('arch,count', [('rdna3', 12), ('rdna4', 10)])
def test_generated_fma_forms_use_rj_arith_without_legacy_arithmetic(arch, count):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if 'arith::execute_float_fma32' not in body and not (
                re.fullmatch(r'VFma(?:c|Dx9Zero)?F32Vop[23]', match[1])
                and 'arith::execute_dpp_float_operands<false, true,' in body
            ):
                continue

            assert 'try_execute_' not in body, match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            assert 'ScopedEnvironment' not in body, match[1]
            checked += 1
    assert checked == count


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_packed_fma_routes_modes_and_inline_sources(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_packed_fma16

    body = gen_packed_fma16(
        context(
            arch,
            'V_PK_FMA_F16',
            ['d'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('low', 'high'),
            op_sel_hi_2_expr='high_c',
        )
    )
    suffix = '_gfx1201' if arch == 'rdna4' else '_gfx11'
    for wave in (32, 64):
        assert re.search(rf'rj_internal_arith_v_pk_fma_f16_w{wave}{suffix}\b', body)
    assert 'execute_packed_fma16<false>' in body
    assert (
        'RJ_INTERNAL_ARITH_PK_NEG_LO_C' in body
        and 'RJ_INTERNAL_ARITH_PK_NEG_HI_C' in body
    )
    assert 'pk16_src_needs_narrowing(inst_.src2, c.size_bits())' in body
    assert 'replicate_sources = 0' in body
    body = gen_packed_fma16(
        context(
            arch,
            'V_PK_FMAC_F16',
            ['d'],
            ['a', 'b'],
            enc_name='ENC_VOP2',
            opsel_exprs=('low', 'high'),
            op_sel_hi_2_expr='high_c',
        )
    )
    for wave in (32, 64):
        assert_routes_symbol(body, f'rj_internal_arith_v_pk_fmac_f16_w{wave}{suffix}')
    assert 'execute_packed_fma16<true>' in body
    assert 'd, a, b, d' in body
    assert 'dot2_src_needs_half_replication(inst_.src0)' in body
    assert 'inst_.src1' not in body


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
@pytest.mark.parametrize('name', ['V_PK_ADD_F16', 'V_PK_MUL_F16'])
def test_packed_binary_routes_modes_inline_sources_and_policy(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_packed_binary16

    body = gen_packed_binary16(
        context(
            arch,
            name,
            ['d'],
            ['a', 'b'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('low', 'high'),
        )
    )
    arch_suffix = '_gfx12' if arch == 'rdna4' else ''
    func = 'rj_internal_arith_' + name.lower()
    assert_routes_to(body, func, arch_suffix)
    for source in 'AB':
        for control in (
            'LO_' + source + '_HIGH',
            'HI_' + source + '_LOW',
            'NEG_LO_' + source,
            'NEG_HI_' + source,
        ):
            assert 'RJ_INTERNAL_ARITH_PK_' + control in body
    assert 'RJ_INTERNAL_ARITH_PK_CLAMP' in body
    assert 'pk16_src_needs_narrowing(inst_.src0, a.size_bits())' in body
    assert 'pk16_src_needs_narrowing(inst_.src1, b.size_bits())' in body
    assert 'arithmetic_flags()' in body
    assert (
        gen_packed_binary16(
            context(
                arch,
                name,
                ['d'],
                ['a', 'b'],
                enc_name='ENC_VOP3',
                opsel_exprs=('low', 'high'),
            )
        )
        is None
    )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_generated_packed_binary_methods_have_no_legacy_arithmetic(arch):
    source = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
        / 'vop3p_exec.cpp'
    ).read_text()
    checked = 0
    for match in re.finditer(r'void (\w+)::execute_impl\([^)]*\)\s*\{', source):
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        body = source[match.end() : end - 1]
        if 'arith::execute_packed_binary16' not in body:
            continue
        assert 'try_execute_' not in body, match[1]
        assert 'packed_binary_f16' not in body, match[1]
        assert 'ScopedEnvironment' not in body, match[1]
        checked += 1
    assert checked == (4 if arch == 'rdna3' else 6)


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
@pytest.mark.parametrize(
    'name',
    [
        'V_PK_MIN_F16',
        'V_PK_MAX_F16',
        'V_PK_MIN_NUM_F16',
        'V_PK_MAX_NUM_F16',
        'V_PK_MINIMUM_F16',
        'V_PK_MAXIMUM_F16',
    ],
)
def test_packed_selection_architecture_and_state_binding(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_packed_binary16

    body = gen_packed_binary16(
        context(
            arch,
            name,
            ['d'],
            ['a', 'b'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('low', 'high'),
        )
    )
    legacy = name in ('V_PK_MIN_F16', 'V_PK_MAX_F16')
    if legacy != (arch == 'rdna3'):
        assert body is None
        return
    func = 'rj_internal_arith_' + name.lower()
    assert_routes_to(body, func, '_gfx10' if legacy else '_gfx12')
    assert 'narrow_sources' in body
    assert 'arithmetic_flags()' in body


@pytest.mark.parametrize(
    'name',
    [
        'V_DOT4_F32_FP8_FP8',
        'V_DOT4_F32_FP8_BF8',
        'V_DOT4_F32_BF8_FP8',
        'V_DOT4_F32_BF8_BF8',
    ],
)
def test_dot4_formats_and_c_modifiers(name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_dot32

    body = gen_float_dot32(
        context(
            'rdna4',
            name,
            ['d'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('low', 'high'),
        )
    )
    assert_routes_to(body, 'rj_internal_arith_' + name.lower())
    assert body.masked_ternary
    assert 'inst_.neg & 4' in body and 'RJ_INTERNAL_ARITH_DOT_NEG_C' in body
    assert 'inst_.neg_hi & 4' in body and 'RJ_INTERNAL_ARITH_DOT_ABS_C' in body
    assert 'arithmetic_flags()' in body
    assert (
        gen_float_dot32(
            context(
                'rdna3',
                name,
                ['d'],
                ['a', 'b', 'c'],
                enc_name='ENC_VOP3P',
                opsel_exprs=('low', 'high'),
            )
        )
        is None
    )


@pytest.mark.parametrize('arch, count', [('rdna3', 6), ('rdna3_5', 6), ('rdna4', 12)])
def test_generated_float_dot_methods_replace_all_legacy_paths(arch, count):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    for encoding in ('vop2', 'vop3p'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (VDot(?:2(?:acc)?F32|4F32)\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            source,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            assert 'arith::execute_' in body, match[1]

            assert 'amdgpu::execute_v_dot' not in body, match[1]
            assert 'amdgpu::gfx' not in body, match[1]
            checked += 1
    assert checked == count


@pytest.mark.parametrize('arch', ['rdna3', 'rdna3_5', 'rdna4'])
@pytest.mark.parametrize('name', ['V_DOT2_F16_F16', 'V_DOT2_BF16_BF16'])
def test_half_dot_packed_sources_and_partial_accumulator(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_half_dot

    body = gen_half_dot(context(arch, name, ['d'], ['a', 'b', 'c'], is_vop3=True))
    arch_suffix = '_gfx12' if arch == 'rdna4' else ''
    func = 'rj_internal_arith_' + name.lower()
    assert_routes_to(body, func, arch_suffix)
    for source in 'ABC':
        assert 'RJ_INTERNAL_ARITH_ALU_ABS_' + source in body
        assert 'RJ_INTERNAL_ARITH_ALU_NEG_' + source in body
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_C' in body
        and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
    )
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_A' not in body
        and 'RJ_INTERNAL_ARITH_ALU_HIGH_B' not in body
    )
    assert 'pk16_src_needs_narrowing(inst_.src0, a.size_bits())' in body
    assert 'dot2_src_needs_half_replication(inst_.src1)' in body
    assert 'dot2_src_needs_half_replication(inst_.src2) ? 4u : 0u' in body
    assert 'arithmetic_flags()' in body
    assert (
        gen_half_dot(context('cdna4', name, ['d'], ['a', 'b', 'c'], is_vop3=True))
        is None
    )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna3_5', 'rdna4'])
def test_generated_half_dot_regular_and_dpp_bodies_use_rj_arith(arch):
    source = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
        / 'vop3_exec.cpp'
    ).read_text()
    checked = 0
    for match in re.finditer(
        r'void (VDot2(?:F16F16|Bf16Bf16)Vop3)::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
        source,
    ):
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        body = source[match.end() : end - 1]
        assert 'arith::execute_dot2_f16' in body
        assert 'fp_mode::dot2_' not in body

        checked += 1
    assert checked == 4


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
@pytest.mark.parametrize(
    'name', ['V_ADD_F16', 'V_SUB_F16', 'V_SUBREV_F16', 'V_MUL_F16', 'V_LDEXP_F16']
)
def test_half_binary_arithmetic_modes_and_selectors(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_binary16

    body = gen_float_binary16(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
    arch_suffix = '_gfx12' if arch == 'rdna4' else ''
    func = 'rj_internal_arith_' + name.lower()
    if name == 'V_LDEXP_F16':
        assert_routes_to(body, func, arch_suffix)
    if name != 'V_LDEXP_F16':
        assert_routes_to(body, func, '_gfx1201' if arch == 'rdna4' else '_gfx11')
    for control in (
        'ABS_A',
        'ABS_B',
        'NEG_A',
        'NEG_B',
        'HIGH_A',
        'HIGH_B',
        'HIGH_D',
        'OMOD_2',
        'CLAMP',
    ):
        if name == 'V_LDEXP_F16' and control in ('ABS_B', 'NEG_B'):
            assert 'RJ_INTERNAL_ARITH_ALU_' + control not in body
        else:
            assert 'RJ_INTERNAL_ARITH_ALU_' + control in body
    assert 'arithmetic_flags()' in body
    vop2 = gen_float_binary16(context(arch, name, ['d'], ['a', 'b'], is_vop3=False))
    assert 'inst_.op' not in vop2 and 'RJ_INTERNAL_ARITH_ALU_HIGH' not in vop2
    older = gen_float_binary16(context('rdna1', name, ['d'], ['a', 'b'], is_vop3=True))
    assert_routes_to(
        older,
        'rj_internal_arith_' + name.lower(),
        '_gfx10' if name == 'V_LDEXP_F16' else '_gfx11',
    )


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
def test_native_dpp_routes_apply_bound_ctrl_in_wait_footprint(arch):
    # The RDNA1/2 profile keeps ordinary DPP's FI=0 zero fetch; native division
    # and SQRT routes skip the lane instead, and the wait footprint must agree per opcode.
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    opcodes = {
        name: int(value)
        for name, value in re.findall(
            r'inline constexpr uint16_t k(\w+) = (\d+);',
            (root / 'opcodes.h').read_text(),
        )
    }
    routed = {}
    for path in root.glob('*_exec.cpp'):
        source = path.read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if (
                'arith::execute_dpp_ldexp_or_fixup' in body
                or 'arith::execute_dpp_sqrt_f32' in body
                or 'arith::execute_dpp_sfu<' in body
            ):
                encoding = re.fullmatch(r'V\w+?(Vop\w+)', match[1])[1]
                routed.setdefault(encoding, set()).add(opcodes[match[1]])
    assert set(routed) == {'Vop1', 'Vop2'}
    assert opcodes['VSqrtF32Vop1'] in routed['Vop1']
    assert routed['Vop2'] == {opcodes['VLdexpF16Vop2']}
    footprints = {}
    for match in re.finditer(
        r'^class (\w+) |inactive_uses_bound_ctrl =\s*([^;]*);',
        (root / 'encodings.h').read_text(),
        re.M,
    ):
        if match[1]:
            encoding = match[1]
        else:
            footprints[encoding] = ' '.join(match[2].split())
    assert set(routed) <= set(footprints)
    profile = {'rdna1': Rdna1Profile, 'rdna2': Rdna2Profile}[arch]()
    if profile.dpp_bound_ctrl_applies_to_inactive_sources:
        assert set(footprints.values()) == {'true'}
        return
    for encoding, expression in footprints.items():
        ops = {int(op) for op in re.findall(r'inst_\.op == (\d+)', expression)}
        for first, last in re.findall(
            r'inst_\.op >= (\d+) && inst_\.op <= (\d+)', expression
        ):
            ops.update(range(int(first), int(last) + 1))
        if encoding in routed:
            assert ops == routed[encoding], encoding
        else:
            assert expression == 'false', encoding


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_half_binary_all_encoding_bodies_route_rj_arith(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    count = 0
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (V(?:Add|Sub|Subrev|Mul|Ldexp)F16Vop[23])::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            source,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if match[1].startswith('VLdexp') and 'execute_modifier_impl' in match[0]:
                assert 'arith::execute_dpp_ldexp_or_fixup<true>' in body
                assert 'apply_dpp' not in body
            elif 'execute_modifier_impl' in match[0]:
                assert 'arith::execute_dpp_float_operands<true, true, false>' in body
            else:
                assert 'arith::execute_float_binary16' in body, match[1]
            assert 'fp_mode::arithmetic_f16' not in body

            count += 1
    assert count == 20


@pytest.mark.parametrize(
    'arch,names,count',
    [
        ('rdna3', ('V_MIN_F16', 'V_MAX_F16'), 8),
        (
            'rdna4',
            ('V_MIN_NUM_F16', 'V_MAX_NUM_F16', 'V_MINIMUM_F16', 'V_MAXIMUM_F16'),
            12,
        ),
    ],
)
def test_half_selection_uses_architecture_specific_names_and_all_bodies(
    arch, names, count
):
    from amdisa.codegen.execute.rj_arith_float import gen_float_binary16

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    for name in names:
        body = gen_float_binary16(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
        func = 'rj_internal_arith_' + name.lower()
        assert_routes_to(body, func)
        assert 'arithmetic_flags()' in body
        assert (
            gen_float_binary16(
                context(
                    'rdna4' if arch == 'rdna3' else 'rdna3',
                    name,
                    ['d'],
                    ['a', 'b'],
                    is_vop3=True,
                )
            )
            is None
        )
    checked = 0
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (V(?:Min|Max)(?:Num|imum)?F16Vop[23])::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            source,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            assert (
                'arith::execute_float_binary16' in body
                or 'arith::execute_dpp_selection<16' in body
            )
            assert 'std::fmin' not in body and 'std::fmax' not in body

            checked += 1
    assert checked == count


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2', 'rdna3_5', 'rdna3', 'rdna4'])
@pytest.mark.parametrize(
    'name', ['V_FMA_F16', 'V_FMAC_F16', 'V_FMAAK_F16', 'V_FMAMK_F16']
)
def test_half_fma_explicit_accumulator_literal_order_and_modifiers(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma16

    accumulate = name == 'V_FMAC_F16'
    inputs = (
        ['a', 'b']
        if accumulate
        else ['a', 'literal', 'c'] if name == 'V_FMAMK_F16' else ['a', 'b', 'c']
    )
    body = gen_float_fma16(
        context(arch, name, ['d'], inputs, is_vop3=name in ('V_FMA_F16', 'V_FMAC_F16'))
    )
    arch_suffix = '_gfx1201' if arch == 'rdna4' else '_gfx11'
    func = 'rj_internal_arith_v_fma_f16'
    assert_routes_to(body, func, arch_suffix)
    assert 'd, ' + ', '.join(inputs + ['d'] if accumulate else inputs) in body
    assert 'arithmetic_flags()' in body
    if accumulate:
        assert '((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_C' in body
        assert (
            'RJ_INTERNAL_ARITH_ALU_NEG_C' not in body
            and 'RJ_INTERNAL_ARITH_ALU_ABS_C' not in body
        )
    elif name == 'V_FMA_F16':
        assert '((opsel & 4) ? RJ_INTERNAL_ARITH_ALU_HIGH_C' in body
        assert (
            'RJ_INTERNAL_ARITH_ALU_NEG_C' in body
            and 'RJ_INTERNAL_ARITH_ALU_ABS_C' in body
        )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_all_half_fma_bodies_route_rj_arith(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    count = 0
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (VFma(?:c|ak|mk)?F16Vop[23])::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            source,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if 'execute_modifier_impl' in match[0] and arch.startswith('rdna'):
                assert 'arith::execute_dpp_float_operands<true, true,' in body
            else:
                assert 'arith::execute_float_ternary16' in body
            assert 'fp_mode::fma_f16' not in body
            count += 1
    assert count == 8


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_trig_all_encodings_route_rj_arith_instead_of_shared_legacy_helpers(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    count = 0
    for encoding in ('vop1', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void V(?:Sin|Cos)F(16|32)Vop[13]::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            source,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if f'arith::execute_dpp_sfu<{match[1]}>(' in body:
                assert 'execute_modifier_impl' in match[0]
            else:
                assert 'arith::execute_float_unary' + match[1] in body
                assert 'arithmetic_flags()' in body
            assert 'amdgpu::execute_v_' not in body
            assert 'try_execute_' not in body
            count += 1
    assert count == 16


@pytest.mark.parametrize('arch,count', [('rdna3', 20), ('rdna3_5', 20), ('rdna4', 36)])
def test_ternary_selection_routes_all_encodings_and_modifiers(arch, count):
    from amdisa.codegen.execute.rj_arith_float import (
        TERNARY_SELECTION_RDNA3,
        TERNARY_SELECTION_RDNA4,
        gen_float_ternary_selection,
    )

    names = TERNARY_SELECTION_RDNA4 if arch == 'rdna4' else TERNARY_SELECTION_RDNA3
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    classes = {
        'V' + ''.join(part.title() for part in name.split('_')[1:]) for name in names
    }
    for name in names:
        body = gen_float_ternary_selection(
            context(arch, name, ['d'], ['a', 'b', 'c'], is_vop3=True)
        )
        suffix = '_gfx12' if arch == 'rdna4' else '_gfx10'
        assert_routes_symbol(
            body, 'rj_internal_arith_' + name.lower() + '_w64' + suffix
        )
        assert 'arithmetic_flags()' in body
        for letter in 'ABC':
            for flag in ('ABS_', 'NEG_'):
                assert 'RJ_INTERNAL_ARITH_ALU_' + flag + letter in body
        if name.endswith('_F16'):
            for letter in 'ABCD':
                assert 'RJ_INTERNAL_ARITH_ALU_HIGH_' + letter in body
        else:
            assert 'RJ_INTERNAL_ARITH_ALU_HIGH' not in body
        cdna2 = gen_float_ternary_selection(
            context('cdna2', name, ['d'], ['a', 'b', 'c'], is_vop3=True)
        )
        if name in {
            'V_MIN3_F16',
            'V_MAX3_F16',
            'V_MED3_F16',
            'V_MIN3_F32',
            'V_MAX3_F32',
            'V_MED3_F32',
        }:
            assert '_gfx942' in cdna2
        else:
            assert cdna2 is None
    source = (root / 'vop3_exec.cpp').read_text()
    seen = 0
    for match in re.finditer(
        r'void (V\w+F(?:16|32))Vop3::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
    ):
        if match[1] not in classes:
            continue
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        body = source[match.end() : end - 1]
        assert (
            'arith::execute_float_ternary' in body
            or 'arith::execute_dpp_selection<' in body
        )

        seen += 1
    assert seen == count


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
@pytest.mark.parametrize('name', ['V_LDEXP_F64', 'V_TRIG_PREOP_F64'])
def test_float64_word_uses_pair_and_integer_adapter(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_float64_word

    body = gen_float64_word(context(arch, name, ['dst'], ['a', 'b'], is_vop3=True))
    assert 'execute_float64_word' in body
    assert 'arithmetic_flags()' in body
    assert 'RJ_INTERNAL_ARITH_ALU_ABS_B' not in body
    assert 'RJ_INTERNAL_ARITH_ALU_NEG_B' not in body
    inherited = gen_float64_word(
        context('cdna2', name, ['dst'], ['a', 'b'], is_vop3=True)
    )
    # The independent FP64 arithmetic and native-math owners are both present.
    assert inherited is not None
    assert gen_float64_word(context(arch, name, ['dst'], ['a'], is_vop3=True)) is None
    assert ('/*ldexp=*/true' in body) == (name == 'V_LDEXP_F64')
    path = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
        / 'vop3_exec.cpp'
    )
    source = path.read_text()
    cls = 'VLdexpF64' if name == 'V_LDEXP_F64' else 'VTrigPreopF64'
    start = source.index('void ' + cls + 'Vop3::execute_impl')
    end = source.index('\n}', start)
    body = source[start:end]
    assert 'execute_float64_word' in body
    assert 'try_execute_' not in body
    assert 'amdgpu::execute_v_' not in body


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_fp64_selection_pair_adapter(arch):
    from amdisa.codegen.execute.rj_arith_float import SELECTION_F64, gen_float_binary64

    for name in SELECTION_F64[arch]:
        body = gen_float_binary64(
            context(arch, name, ['dst'], ['a', 'b'], is_vop3=True)
        )
        assert 'execute_float_binary64' in body
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
        assert 'arithmetic_flags()' in body
        for modifier in ('ABS_A', 'ABS_B', 'NEG_A', 'NEG_B', 'OMOD_2', 'CLAMP'):
            assert 'RJ_INTERNAL_ARITH_ALU_' + modifier in body
        assert (
            gen_float_binary64(context(arch, name, ['dst'], ['a'], is_vop3=True))
            is None
        )
        assert 'modifiers = 0' in gen_float_binary64(
            context(arch, name, ['dst'], ['a', 'b'], is_vop3=False)
        )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna3', 'cdna4', 'cdna5'])
def test_fp64_binary_arithmetic_adapter(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_binary64

    for name in ('V_ADD_F64', 'V_MUL_F64'):
        for vop3 in (False, True):
            body = gen_float_binary64(
                context(arch, name, ['dst'], ['a', 'b'], is_vop3=vop3)
            )
            arch_suffix = '_gfx12' if arch in ('rdna4', 'cdna5') else ''
            if name in ('V_ADD_F64', 'V_MUL_F64') and arch.startswith('cdna'):
                arch_suffix = (
                    '_gfx1250'
                    if arch == 'cdna5'
                    else '_gfx950' if arch == 'cdna4' else '_gfx942'
                )
            func = 'rj_internal_arith_' + name.lower()
            for wave in (32, 64):
                assert func + f'_w{wave}' + arch_suffix + ',' in body
            assert 'execute_float_binary64' in body
            assert 'arithmetic_flags()' in body


@pytest.mark.parametrize(
    'arch',
    [
        'cdna1',
        'cdna2',
        'rdna1',
        'rdna2',
        'rdna3_5',
        'rdna3',
        'rdna4',
        'cdna3',
        'cdna4',
        'cdna5',
    ],
)
def test_byte_conversion_policy_and_selected_read_byte(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_byte_nibble_conversion

    for index in range(5):
        byte = index % 4
        name = f'V_CVT_F32_UBYTE{index}' if index < 4 else 'V_CVT_OFF_F32_I4'
        for vop3 in (False, True):
            body = gen_byte_nibble_conversion(
                context(arch, name, ['dst'], ['src'], is_vop3=vop3)
            )
            assert_routes_to(
                body, 'rj_internal_arith_' + name.lower(), BYTE_SUFFIX[arch]
            )
            assert 'execute_unary32' in body
            assert f'dst, src, {1 << byte}' in body
            assert 'arithmetic_flags()' in body
            assert 'RJ_INTERNAL_ARITH_FP_IEEE_MODE' in body
            assert 'RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS' in body
            assert ('inst_.omod' in body) == vop3
            assert 'inst_.abs' not in body and 'inst_.neg' not in body
            assert ('execute_byte_conversion_sdwa' in body) == (
                arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2', 'cdna3', 'cdna4')
                and not vop3
            )


@pytest.mark.parametrize('packed', [False, True])
def test_fp8_widen_selectors_and_pair_result(packed):
    from amdisa.codegen.execute.rj_arith_float import gen_fp8_widen

    for kind in ('FP8', 'BF8'):
        name = 'V_CVT_' + ('PK_' if packed else '') + 'F32_' + kind
        for vop3 in (False, True):
            body = gen_fp8_widen(context('rdna4', name, ['dst'], ['src'], is_vop3=vop3))
            assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
            assert ('execute_widen32_to_pair' if packed else 'execute_unary32') in body
            assert body.native_dpp_complete == (not packed)
            if not packed:
                assert 'execute_dpp_conversion<false>' in body.native_dpp
                assert 'dst, src);' in body.native_dpp
                assert 'uint64_t(byte) << 16' in body.native_dpp
                assert_routes_symbol(
                    body.native_dpp, 'rj_internal_arith_' + name.lower() + '_w64'
                )

            assert 'arithmetic_flags()' in body
            assert ('amdgpu::vop3_opsel(inst_)' in body) == vop3
            assert 'source_bytes' in body
            assert 'arithmetic_reports_fp_status' not in body
            assert 'inst_.clamp' not in body
        assert (
            gen_fp8_widen(context('rdna3', name, ['dst'], ['src'], is_vop3=True))
            is None
        )
        for arch, suffix in [
            ('cdna3', 'gfx942'),
            ('cdna4', 'gfx950'),
            ('cdna5', 'gfx1250'),
        ]:
            for vop3 in (False, True):
                body = gen_fp8_widen(
                    context(arch, name, ['dst'], ['src'], is_vop3=vop3)
                )
                assert_routes_symbol(
                    body, f'rj_internal_arith_{name.lower()}_w64_{suffix}'
                )
                assert not body.native_dpp_complete
                assert ('inst_.clamp' in body) == (
                    vop3 and arch == 'cdna5' and name == 'V_CVT_F32_FP8'
                )
                assert ('execute_fp8_widen_sdwa' in body) == (
                    not packed and not vop3 and arch != 'cdna5'
                )
        assert gen_fp8_widen(context('rdna4', name, ['dst'], [], is_vop3=True)) is None


@pytest.mark.parametrize('stochastic', [False, True])
def test_fp8_narrow_modes_and_partial_destination(stochastic):
    from amdisa.codegen.execute.rj_arith_float import gen_fp8_narrow

    for kind in ('FP8', 'BF8'):
        name = 'V_CVT_' + ('SR_' if stochastic else 'PK_') + kind + '_F32'
        body = gen_fp8_narrow(context('rdna4', name, ['dst'], ['a', 'b'], is_vop3=True))
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
        assert 'execute_float_pack(wf' in body
        assert 'RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS' in body
        assert body.native_dpp_complete
        assert 'execute_float_pack<true>' in body.native_dpp
        assert 'decode_native_dpp(*this, wf)' in body.native_dpp
        assert 'dst, a, b, /*half_sources=*/false, destination_bytes' in body.native_dpp
        assert_routes_symbol(
            body.native_dpp, 'rj_internal_arith_' + name.lower() + '_w64'
        )
        assert 'arithmetic_flags()' in body
        assert 'RJ_INTERNAL_ARITH_FP16_OVFL' in body
        assert (
            'RJ_INTERNAL_ARITH_ALU_ABS_A' in body
            and 'RJ_INTERNAL_ARITH_ALU_NEG_A' in body
        )
        assert ('RJ_INTERNAL_ARITH_ALU_ABS_B' in body) != stochastic
        assert ('RJ_INTERNAL_ARITH_ALU_NEG_B' in body) != stochastic
        assert 'destination_bytes' in body
        assert 'arithmetic_reports_fp_status' not in body
        assert 'inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP' in body
        assert 'inst_.omod' not in body
        assert (
            gen_fp8_narrow(context('rdna3', name, ['dst'], ['a', 'b'], is_vop3=True))
            is None
        )
        for arch, suffix in [
            ('cdna3', 'gfx942'),
            ('cdna4', 'gfx950'),
            ('cdna5', 'gfx950'),
        ]:
            if arch == 'cdna5':
                suffix = 'gfx1250'
            body = gen_fp8_narrow(
                context(arch, name, ['dst'], ['a', 'b'], is_vop3=True)
            )
            assert_routes_symbol(body, f'rj_internal_arith_{name.lower()}_w64_{suffix}')
            assert 'amdgpu::vop3_opsel(inst_)' in body
            # gfx1250 passes CLAMP for FP8 and BF8 so bit-exact modes can refuse it.
            assert ('inst_.clamp' in body) == (suffix == 'gfx1250')
            # MI300X and MI350X flush tiny FP8/BF8 results when MODE[7] is clear.
            assert ('!(wf.fp_denorm_mode_f16_f64() & 2)' in body) == (
                arch in ('cdna3', 'cdna4')
            )
            assert 'fp_denorm_mode_f32' not in body
            assert 'UnsupportedOperandValue' not in body
        assert (
            gen_fp8_narrow(context('rdna4', name, ['dst'], ['a', 'b'], is_vop3=False))
            is None
        )


@pytest.mark.parametrize(
    'arch',
    [
        'cdna1',
        'cdna2',
        'rdna1',
        'rdna2',
        'rdna3_5',
        'rdna3',
        'rdna4',
        'cdna3',
        'cdna4',
        'cdna5',
    ],
)
def test_conversion64_operand_layouts_and_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        CONVERSION64_NAMES,
        gen_conversion64,
    )

    for name in CONVERSION64_NAMES:
        output, source = name.split('_')[-2:]
        from_integer = source in ('I32', 'U32')
        for vop3 in (False, True):
            body = gen_conversion64(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
            assert_routes_to(
                body, 'rj_internal_arith_' + name.lower(), CONVERSION_SUFFIX[arch]
            )
            assert 'arithmetic_flags()' in body
            assert (
                'execute_widen32_to_pair'
                if from_integer
                else 'execute_float_conversion'
            ) in body
            assert 'arithmetic_reports_fp_status' not in body
            assert ('RJ_INTERNAL_ARITH_ALU_ABS_A' in body) == (
                vop3 and not from_integer
            )
            assert ('RJ_INTERNAL_ARITH_ALU_NEG_A' in body) == (
                vop3 and not from_integer
            )
            assert ('inst_.omod' in body) == vop3
            assert (
                'RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS' in body
            ) == output.startswith('F')
        assert gen_conversion64(context(arch, name, ['dst'], [], is_vop3=True)) is None


@pytest.mark.parametrize(
    'arch',
    [
        'cdna1',
        'cdna2',
        'rdna1',
        'rdna2',
        'rdna3_5',
        'rdna3',
        'rdna4',
        'cdna3',
        'cdna4',
        'cdna5',
    ],
)
def test_conversion32_modifiers_and_state_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        CONVERSION32_NAMES,
        gen_conversion32,
    )

    for name in CONVERSION32_NAMES:
        to_float = name in ('V_CVT_F32_I32', 'V_CVT_F32_U32')
        fixed_round = name in ('V_CVT_NEAREST_I32_F32', 'V_CVT_FLOOR_I32_F32')
        for vop3 in (False, True):
            body = gen_conversion32(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
            # Fixed-rounding forms share one RDNA entry; CDNA still reaches its wrapper.
            arch_suffix = (
                '' if fixed_round and arch == 'rdna4' else CONVERSION_SUFFIX[arch]
            )
            assert_routes_to(body, 'rj_internal_arith_' + name.lower(), arch_suffix)
            assert 'float32_flags' in body
            assert 'arithmetic_flags()' in body
            assert 'arithmetic_reports_fp_status' not in body
            assert ('inst_.omod' in body) == (vop3 and not fixed_round)
            assert ('RJ_INTERNAL_ARITH_ALU_ABS_A' in body) == (vop3 and not to_float)
            assert ('RJ_INTERNAL_ARITH_ALU_NEG_A' in body) == (vop3 and not to_float)
            guarded_e32_mode3 = fixed_round and arch in ('cdna3', 'cdna4') and not vop3
            assert (
                'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS' in body
            ) == guarded_e32_mode3
            assert bool(getattr(body, 'dpp_prefix', '')) == guarded_e32_mode3
            if guarded_e32_mode3:
                assert (
                    'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
                    in body.dpp_prefix
                )
        assert gen_conversion32(context(arch, name, ['dst'], [], is_vop3=True)) is None


@pytest.mark.parametrize('arch', ['rdna3_5', 'rdna3', 'rdna4'])
def test_conversion16_halves_and_guest_modes(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        CONVERSION16_NAMES,
        gen_conversion16,
    )

    for name in CONVERSION16_NAMES:
        output, source = name.split('_')[-2:]
        for vop3 in (False, True):
            body = gen_conversion16(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
            assert_routes_to(
                body, 'rj_internal_arith_' + name.lower(), CONVERSION_SUFFIX[arch]
            )
            assert 'execute_float_conversion' in body
            assert 'arithmetic_flags()' in body
            assert 'arithmetic_reports_fp_status' not in body
            assert ('RJ_INTERNAL_ARITH_FP16_OVFL' in body) == (output == 'F16')
            assert ('RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body) == (arch != 'rdna4')
            if output.startswith('F'):
                rounding = (
                    'fp_round_mode_f32' if output == 'F32' else 'fp_round_mode_f16_f64'
                )
                assert f'wf.{rounding}()' in body
            assert ('((opsel & 1)' in body) == (vop3 and source != 'F32')
            assert ('((opsel & 8)' in body) == (vop3 and output != 'F32')
            assert ('RJ_INTERNAL_ARITH_ALU_ABS_A' in body) == (
                vop3 and source.startswith('F')
            )
            assert 'source_bytes, destination_bytes' in body
            assert ('e32_word_operand(src)' in body) == (not vop3)
            assert ('e32_word_operand(dst)' in body) == (not vop3)
            if not vop3:
                assert 'flags, modifiers, word_destination, word_source,' in body
                assert ('src.encoding_value() & 0x80' in body) == (source != 'F32')
                assert ('dst.encoding_value() & 0x80' in body) == (output != 'F32')
        assert gen_conversion16(context(arch, name, ['dst'], [], is_vop3=True)) is None


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna3', 'cdna4', 'cdna5'])
def test_packed_conversion_uses_fixed_rounding_and_optional_state(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        PACKED_CONVERSION_NAMES,
        gen_packed_conversion,
    )

    for name in PACKED_CONVERSION_NAMES:
        for vop3 in (False, True):
            body = gen_packed_conversion(
                context(arch, name, ['dst'], ['a', 'b'], is_vop3=vop3)
            )
            assert_routes_to(
                body, 'rj_internal_arith_' + name.lower(), CONVERSION_SUFFIX[arch]
            )
            assert 'arithmetic_flags()' in body
            assert 'arithmetic_reports_fp_status' not in body
            assert 'execute_float_pack' in body
            assert '/*half_sources=*/false' in body
            assert 'RJ_INTERNAL_ARITH_ALU_HIGH' not in body
            assert ('RJ_INTERNAL_ARITH_ALU_ABS_B' in body) == vop3
            assert ('RJ_INTERNAL_ARITH_ALU_NEG_A' in body) == vop3
            assert ('RJ_INTERNAL_ARITH_ALU_CLAMP' in body) == vop3
            assert ('RJ_INTERNAL_ARITH_ALU_OMOD_2' in body) == (
                vop3 and '_RTZ_' in name
            )
        if name == 'V_CVT_PK_RTZ_F16_F32':
            assert gen_packed_conversion(
                context(
                    arch,
                    name.replace('_PK_RTZ_', '_PKRTZ_'),
                    ['dst'],
                    ['a', 'b'],
                    is_vop3=True,
                )
            ) == gen_packed_conversion(
                context(arch, name, ['dst'], ['a', 'b'], is_vop3=True)
            )
        assert (
            gen_packed_conversion(context(arch, name, ['dst'], ['a'], is_vop3=True))
            is None
        )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna3', 'cdna4', 'cdna5'])
def test_normalized_conversion_layouts_and_state_contract(arch):
    from amdisa.codegen.execute.rj_arith_float import NORMALIZED_NAMES, gen_normalized

    for name in NORMALIZED_NAMES:
        packed = '_PK_' in name
        half = name.endswith('_F16')
        sources = ['a', 'b'] if packed else ['a']
        for vop3 in (False, True):
            body = gen_normalized(context(arch, name, ['d'], sources, is_vop3=vop3))
            # Half-input forms have an RDNA4-specific entry; the other RDNA forms share
            # one entry. Every CDNA form reaches its own loose-only wrapper.
            arch_suffix = (
                CONVERSION_SUFFIX[arch]
                if arch not in ('rdna3', 'rdna4')
                else '_gfx12' if half and arch == 'rdna4' else ''
            )
            assert_routes_to(body, 'rj_internal_arith_' + name.lower(), arch_suffix)
            cdna_unary_status = not packed and arch in ('cdna3', 'cdna4')
            assert 'arithmetic_flags()' in body
            assert 'arithmetic_reports_fp_status' not in body
            assert ('execute_float_conversion' in body) == (
                not packed and (arch.startswith('rdna') or cdna_unary_status)
            )
            assert ('RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body) == (
                not packed
                and (
                    arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5') or cdna_unary_status
                )
            )
            assert (getattr(body, 'dpp_prefix', '') != '') == (
                cdna_unary_status and not vop3
            )
            if cdna_unary_status and not vop3:
                assert (
                    'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
                    in body.dpp_prefix
                )
                assert (
                    'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
                    in body[body.index('SRC_SDWA') :]
                )
            assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (
                half and (vop3 or not packed)
            )
            assert ('RJ_INTERNAL_ARITH_ALU_HIGH_B' in body) == (
                packed and half and vop3
            )
            assert ('RJ_INTERNAL_ARITH_ALU_HIGH_D' in body) == (
                not packed or (vop3 and half and arch in ('rdna3', 'rdna4'))
            )
            # Unary RDNA and CDNA3/4 VOP3 forward OMOD/CLAMP to gate FP status reporting.
            assert ('RJ_INTERNAL_ARITH_ALU_OMOD_2' in body) == (
                vop3 and not packed and (arch.startswith('rdna') or cdna_unary_status)
            )
            assert ('RJ_INTERNAL_ARITH_ALU_CLAMP' in body) == (
                vop3 and (packed or arch.startswith('rdna') or cdna_unary_status)
            )
            assert 'fp_round_mode' not in body
        if packed and arch in ('cdna3', 'cdna4'):
            assert gen_normalized(
                context(
                    arch,
                    name.replace('_PK_NORM_', '_PKNORM_'),
                    ['d'],
                    sources,
                    is_vop3=True,
                )
            ) == gen_normalized(context(arch, name, ['d'], sources, is_vop3=True))
        assert gen_normalized(context(arch, name, ['d'], [], is_vop3=True)) is None


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_generated_float_pack_methods_have_no_legacy_bypass(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if 'arith::execute_float_pack' not in body:
                continue

            assert 'try_execute_' not in body, match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            checked += 1
    assert checked == (24 if arch == 'rdna4' else 16)


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna3', 'cdna4', 'cdna5'])
def test_bit_pack_input_layouts_and_state_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import BIT_PACK_NAMES, gen_bit_pack

    for name in BIT_PACK_NAMES:
        half = name == 'V_PACK_B32_F16'
        sources = ['a', 'b'] if half else ['a', 'b', 'c']
        body = gen_bit_pack(context(arch, name, ['d'], sources, is_vop3=True))
        routed = arch in ('rdna3', 'rdna3_5', 'rdna4')
        assert body.native_dpp_complete == routed
        assert ('decode_native_dpp(*this, wf)' in body.native_dpp) == routed
        if routed:
            assert ('0xf, route' if half else 'd, a, b, c, &route') in body.native_dpp
        assert_routes_to(
            body, 'rj_internal_arith_' + name.lower(), CONVERSION_SUFFIX[arch]
        )
        assert 'arithmetic_flags()' in body
        assert 'arithmetic_reports_fp_status' not in body
        if half and arch in ('rdna3', 'rdna3_5', 'rdna4'):
            assert body.native_dpp_complete
            assert 'execute_float_pack<true>' in body.native_dpp
            assert 'decode_native_dpp(*this, wf)' in body.native_dpp
        assert ('execute_float_pack' in body) == half
        assert ('execute_byte_pack' in body) == (not half)
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_B' in body) == half
        assert ('RJ_INTERNAL_ARITH_ALU_ABS_B' in body) == half
        assert ('RJ_INTERNAL_ARITH_ALU_CLAMP' in body) == (
            not half or arch.startswith('rdna')
        )
        assert ('RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body) == (
            half and arch in ('cdna3', 'cdna4', 'rdna1', 'rdna2', 'rdna3', 'rdna3_5')
        )
        assert ('inst_.clamp && wf.exec()' in body) == (
            half and arch in ('cdna3', 'cdna4')
        )
        assert 'RJ_INTERNAL_ARITH_ALU_OMOD' not in body
        assert 'RJ_INTERNAL_ARITH_ALU_NEG_C' not in body
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' not in body

        assert gen_bit_pack(context(arch, name, ['d'], sources, is_vop3=False)) is None
        assert gen_bit_pack(context(arch, name, ['d'], [], is_vop3=True)) is None


@pytest.mark.parametrize(
    'arch',
    [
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
    ],
)
def test_fma64_pair_layout_modifiers_and_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import FLOAT_NAMES, gen_float_fma64

    body = gen_float_fma64(
        context(arch, 'V_FMA_F64', ['d'], ['a', 'b', 'c'], is_vop3=True)
    )
    arch_suffix = FMA64_SUFFIX[arch]
    func = 'rj_internal_arith_v_fma_f64'
    for wave in (32, 64):
        assert func + f'_w{wave}' + arch_suffix + ',' in body
    assert 'execute_float_ternary64' in body
    assert 'd, a, b, c,' in body
    for source in 'ABC':
        assert 'RJ_INTERNAL_ARITH_ALU_ABS_' + source in body
        assert 'RJ_INTERNAL_ARITH_ALU_NEG_' + source in body
    assert 'RJ_INTERNAL_ARITH_ALU_OMOD_2' in body
    assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in body
    assert 'arithmetic_flags()' in body
    assert 'V_FMA_F64' in FLOAT_NAMES
    assert (
        gen_float_fma64(context(arch, 'V_FMA_F64', ['d'], ['a', 'b'], is_vop3=True))
        is None
    )
    assert (
        gen_float_fma64(
            context(arch, 'V_FMA_F64', ['d'], ['a', 'b', 'c'], is_vop3=False)
        )
        is None
    )

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    source = '\n'.join(p.read_text() for p in (root / arch).glob('vop3_exec*.cpp'))
    matches = list(
        re.finditer(
            r'void VFmaF64Vop3::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        )
    )
    assert matches
    for match in matches:
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        body = source[match.end() : end - 1]
        assert 'execute_float_ternary64' in body
        for wave in (32, 64):
            assert (
                f'rj_internal_arith_v_fma_f64_w{wave}' + FMA64_SUFFIX[arch] + ','
                in body
            )
        assert 'try_execute_' not in body
        assert 'amdgpu::execute_v_' not in body


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna5'])
def test_mixed_fma_formats_abs_partial_outputs_and_routing(arch):
    from amdisa.codegen.execute.rj_arith_float import MIXED_FMA_NAMES, gen_mixed_fma

    for name in MIXED_FMA_NAMES:
        body = gen_mixed_fma(
            context(
                arch,
                name,
                ['d'],
                ['a', 'b', 'c'],
                enc_name='ENC_VOP3P',
                opsel_exprs=('low', 'high'),
                op_sel_hi_2_expr='high_c',
            )
        )
        assert body.native_dpp_complete == (arch in ('rdna3', 'rdna3_5', 'rdna4'))
        if body.native_dpp_complete:
            assert 'decode_native_dpp(*this, wf)' in body.native_dpp
            assert 'narrow_sources' in body.native_dpp and '&route);' in body.native_dpp
        assert 'execute_mixed_fma' in body
        assert 'arithmetic_flags()' in body
        for operand in 'ABC':
            assert 'RJ_INTERNAL_ARITH_MIX_F16_' + operand in body
            assert 'RJ_INTERNAL_ARITH_ALU_HIGH_' + operand in body
            assert 'RJ_INTERNAL_ARITH_ALU_ABS_' + operand in body
        assert 'inst_.neg_hi' in body and 'is_inline_float_src' in body
        assert 'RJ_INTERNAL_ARITH_ALU_OMOD' not in body
        byte_mask = (
            '0xF' if name == 'V_FMA_MIX_F32' else '0xC' if 'MIXHI' in name else '0x3'
        )
        assert 'narrow_sources, ' + byte_mask in body
        # gfx1250 shares RDNA4's values but not its exception-status qualification, so it must
        # route to the isolated _gfx1250 entries rather than the shared _gfx12 ones.
        suffix = {'rdna3': '', 'rdna4': '_gfx12', 'cdna5': '_gfx1250'}[arch]
        assert f'rj_internal_arith_{name.lower()}_w32{suffix},' in body
        assert f'rj_internal_arith_{name.lower()}_w64{suffix},' in body
        assert (
            gen_mixed_fma(
                context(
                    'cdna4',
                    name,
                    ['d'],
                    ['a', 'b', 'c'],
                    enc_name='ENC_VOP3P',
                    opsel_exprs=('low', 'high'),
                    op_sel_hi_2_expr='high_c',
                )
            )
            is None
        )
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    source = (root / arch / 'vop3p_exec.cpp').read_text()
    checked = 0
    for match in re.finditer(
        r'void (VFmaMix(?:F32|loF16|hiF16)Vop3p)::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
        source,
    ):
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        body = source[match.end() : end - 1]
        assert 'execute_mixed_fma' in body
        assert 'try_execute_' not in body and 'amdgpu::execute_v_' not in body
        checked += 1
    assert checked == 6


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_fused_public_header_bindings(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    declarations = public_headers()
    functions = set()
    for path in root.glob('vop*_exec.cpp'):
        functions.update(
            re.findall(r'\brj_internal_arith_v_[a-z0-9_]+', path.read_text())
        )
    assert functions
    for function in functions:
        assert re.search(r'\bint ' + function + r'\(', declarations), function


@pytest.mark.parametrize('arch,expected', [('rdna3', 'true'), ('rdna4', 'false')])
@pytest.mark.parametrize(
    'name,gfx12',
    [
        ('V_ADD_F32', True),
        ('V_MUL_F32', True),
        ('V_LDEXP_F32', True),
        ('V_MIN_NUM_F32', False),
        ('V_MAXIMUM_F32', False),
    ],
)
def test_binary32_architecture_argument(arch, expected, name, gfx12):
    body = gen_float_binary32(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
    if arch == 'rdna3' and not gfx12:
        assert body is None  # These selection mnemonics are RDNA4-only.
        return
    suffix = '_gfx12' if arch == 'rdna4' and gfx12 else ''
    for wave in (32, 64):
        symbol = f'rj_internal_arith_{name.lower()}_w{wave}{suffix}'
        if arch == 'rdna3' and name in {'V_ADD_F32', 'V_MUL_F32'}:
            assert symbol + '_gfx10,' in body
            assert symbol + '_gfx10,' in body.native_dpp
        else:
            assert symbol + ',' in body
    assert f'/*rdna3=*/{expected}' in body


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_frexp32_architecture_suffix(arch):
    name = 'V_FREXP_EXP_I32_F32'
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary32

    body = gen_float_unary32(context(arch, name, ['d'], ['a']))
    suffix = '_gfx12' if arch == 'rdna4' else '_gfx10'
    for wave in (32, 64):
        assert f'rj_internal_arith_{name.lower()}_w{wave}{suffix},' in body


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'rdna3_5', 'cdna5'])
@pytest.mark.parametrize(
    'name', ['V_DOT4_I32_IU8', 'V_DOT4_U32_U8', 'V_DOT8_I32_IU4', 'V_DOT8_U32_U4']
)
def test_integer_dot_dispatch(arch, name):
    from amdisa.codegen import CodeGenerator
    from amdisa.gpuisa import Instruction, Operand
    from amdisa.isa_profile import (
        Rdna3Profile,
        Rdna4Profile,
        Rdna3_5Profile,
        Cdna5Profile,
    )
    from amdisa.semantics import derive_semantics

    profiles = {
        'rdna3': Rdna3Profile,
        'rdna4': Rdna4Profile,
        'rdna3_5': Rdna3_5Profile,
        'cdna5': Cdna5Profile,
    }
    generator = object.__new__(CodeGenerator)
    generator.isa_spec = SimpleNamespace(
        arch_name=arch, profile=profiles[arch](), inst_encodings=[], encoding_map={}
    )
    operands = [Operand('vdst', 32, 'OPR_VGPR', False, True, False, False, 0)]
    operands += [
        Operand(f'src{i}', 32, 'OPR_SRC', True, False, False, False, i + 1)
        for i in range(3)
    ]
    inst = Instruction(name, 'ENC_VOP3P', 0, operands)
    body = generator._gen_execute_body(
        inst, derive_semantics(name, 'ENC_VOP3P'), 'ENC_VOP3P'
    )
    assert 'arith::execute_ternary32' in body
    assert 'wf.cu().arithmetic_flags(),' in body
    for flag in ('CLAMP', 'LO_A_HIGH', 'LO_B_HIGH', 'HI_A_LOW', 'HI_B_LOW'):
        assert 'RJ_INTERNAL_ARITH_DOT_' + flag in body
    for operand in ('A', 'B'):
        assert ('RJ_INTERNAL_ARITH_DOT_SIGNED_' + operand in body) == ('_I32_' in name)
    suffix = '_gfx1250' if arch == 'cdna5' and 'DOT4' in name else ''
    for wave in (32, 64):
        assert f'rj_internal_arith_{name.lower()}_w{wave}{suffix},' in body

    assert 'amdgpu::execute_v_dot' not in body


@pytest.mark.parametrize(
    'arch,encoding',
    [
        ('rdna3', 'ENC_VOP3'),
        ('rdna4', 'ENC_VOP3'),
    ],
)
def test_integer_dot_helper_declines_other_architectures_and_encodings(arch, encoding):
    from amdisa.codegen.execute.rj_arith_vector import gen_integer_dot

    assert (
        gen_integer_dot(
            context(
                arch,
                'V_DOT4_I32_IU8',
                ['d'],
                ['a', 'b', 'c'],
                enc_name=encoding,
                opsel_exprs=('low', 'high'),
            )
        )
        is None
    )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
@pytest.mark.parametrize('name', ['V_RCP_IFLAG_F32', 'V_SQRT_F32', 'V_RCP_F32'])
def test_unary_status_scope_dispatch(arch, name):
    from amdisa.codegen import CodeGenerator
    from amdisa.gpuisa import Instruction, Operand
    from amdisa.isa_profile import Rdna3Profile, Rdna4Profile
    from amdisa.semantics import derive_semantics

    generator = object.__new__(CodeGenerator)
    profile = Rdna3Profile() if arch == 'rdna3' else Rdna4Profile()
    generator.isa_spec = SimpleNamespace(
        arch_name=arch, profile=profile, inst_encodings=[], encoding_map={}
    )
    inst = Instruction(
        name,
        'ENC_VOP1',
        0,
        [
            Operand('vdst', 32, 'OPR_VGPR', False, True, False, False, 0),
            Operand('src0', 32, 'OPR_SRC', True, False, False, False, 1),
        ],
    )
    body = generator._gen_execute_body(
        inst, derive_semantics(name, 'ENC_VOP1'), 'ENC_VOP1'
    )
    assert 'arith::execute_float_unary32' in body


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4'])
def test_generated_rcp_iflag_f32_dpp_passes_encoded_route_to_arithmetic(arch):
    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    gfx10 = arch in ('rdna1', 'rdna2')
    suffix = '_gfx10' if gfx10 else '_gfx12' if arch == 'rdna4' else ''
    for encoding in (['vop1'] if gfx10 else ['vop1', 'vop3']):
        source = (generated / f'{encoding}_exec.cpp').read_text()
        method = f'VRcpIflagF32{encoding.capitalize()}::execute_modifier_impl'
        body = source.split(method, 1)[1].split('\n}', 1)[0]
        assert 'arith::execute_dpp_sfu<32>(' in body
        assert 'dpp::apply_dpp' not in body
        for width in (32, 64):
            assert f'rj_internal_arith_v_rcp_iflag_f32_w{width}{suffix},' in body


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4'])
def test_half_sfu_dpp_uses_original_operands_and_preserves_sdwa(arch):
    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    gfx10 = arch in ('rdna1', 'rdna2')
    suffix = '_gfx10' if gfx10 else '_gfx12' if arch == 'rdna4' else ''
    for encoding in (['vop1'] if gfx10 else ['vop1', 'vop3']):
        source = (generated / f'{encoding}_exec.cpp').read_text()
        for operation in ('sqrt', 'rcp', 'rsq', 'exp', 'log', 'sin', 'cos'):
            method = f'V{operation.capitalize()}F16{encoding.capitalize()}::execute_modifier_impl'
            body = source.split(method, 1)[1].split('\n}', 1)[0]
            assert 'arith::execute_dpp_sfu<16>(' in body
            assert 'dpp::apply_dpp' not in body
            assert f'rj_internal_arith_v_{operation}_f16_w32{suffix},' in body
            assert f'rj_internal_arith_v_{operation}_f16_w64{suffix},' in body
            if gfx10:
                assert 'execute_half_unary_sdwa' in body


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4'])
def test_generated_sqrt_f32_dpp_passes_encoded_route_to_arithmetic(arch):
    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    gfx10 = arch in ('rdna1', 'rdna2')
    suffix = '_gfx10' if gfx10 else '_gfx12' if arch == 'rdna4' else ''
    for encoding in (['vop1'] if gfx10 else ['vop1', 'vop3']):
        source = (generated / f'{encoding}_exec.cpp').read_text()
        method = f'VSqrtF32{encoding.capitalize()}::execute_modifier_impl'
        body = source.split(method, 1)[1].split('\n}', 1)[0]
        assert 'arith::execute_dpp_sqrt_f32(' in body
        assert 'dpp::apply_dpp' not in body
        for width in (32, 64):
            assert f'rj_internal_arith_v_sqrt_f32_w{width}{suffix},' in body


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna5'])
def test_pseudo_scalar_routing_and_semantics(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        PSEUDO_SCALAR_NAMES,
        gen_pseudo_scalar,
    )

    for name in PSEUDO_SCALAR_NAMES:
        body = gen_pseudo_scalar(context(arch, name, ['d'], ['a'], is_vop3=True))
        if arch not in ('rdna4', 'cdna5'):
            assert body is None
            continue
        assert 'execute_pseudo_scalar' in body
        suffix = '_gfx1250' if arch == 'cdna5' else ''
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + suffix)
        assert 'arithmetic_flags()' in body
        assert 'arithmetic_reports_fp_status' not in body
        assert 'wave64' not in body and 'exec_mask' not in body
        selects_half = arch == 'rdna4' and name.endswith('_F16')
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == selects_half
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_D' in body) == selects_half
        assert (
            gen_pseudo_scalar(context(arch, name, ['d'], ['a'], is_vop3=False)) is None
        )
    if arch == 'rdna4':
        root = (
            Path(__file__).resolve().parents[3]
            / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        )
        source = (root / arch / 'vop3_exec.cpp').read_text()
        bodies = re.findall(
            r'void VS(?:Exp|Log|Rcp|Rsq|Sqrt)F(?:16|32)Vop3::execute_impl\([^)]*\)\s*\{([^}]+)\}',
            source,
        )
        assert len(bodies) == 10
        for body in bodies:
            assert 'execute_pseudo_scalar' in body
            assert 'transcendental::' not in body and 'amdgpu::execute_v_' not in body


@pytest.mark.parametrize('arch', ['rdna4', 'cdna3', 'cdna4', 'cdna5'])
def test_f16_to_fp8_migration(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_fp8_narrow

    for stochastic in (False, True):
        for kind in ('FP8', 'BF8'):
            name = 'V_CVT_' + ('SR_' if stochastic else 'PK_') + kind + '_F16'
            body = gen_fp8_narrow(
                context(
                    arch,
                    name,
                    ['d'],
                    ['a', 'seed'] if stochastic else ['a'],
                    is_vop3=True,
                )
            )
            if arch != 'cdna5':
                assert body is None
                continue
            # MI455X: FP16_OVFL saturates infinities, MODE[6] clear flushes FP16 sources.
            assert 'flags |= RJ_INTERNAL_ARITH_FP16_OVFL' in body
            assert (
                'if (!(wf.fp_denorm_mode_f16_f64() & 1)) { flags |= '
                'RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS; }' in body
            )
            assert 'FLUSH_OUTPUT' not in body and 'fp_denorm_mode_f32' not in body
            assert_routes_symbol(
                body, 'rj_internal_arith_' + name.lower() + '_w64_gfx1250'
            )
            assert ('execute_binary32' in body) == stochastic
            assert ('execute_unary32' in body) == (not stochastic)
            assert ('ALU_HIGH_A' in body) == stochastic
            # BF8 passes CLAMP too so bit-exact modes can refuse it.
            assert 'inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP' in body
            assert 'destination_bytes' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_fp8_to_f16_migration(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_fp8_widen

    for packed in (False, True):
        for kind in ('FP8', 'BF8'):
            name = 'V_CVT_' + ('PK_' if packed else '') + 'F16_' + kind
            body = gen_fp8_widen(context(arch, name, ['d'], ['a'], is_vop3=True))
            if arch != 'cdna5':
                assert body is None
                continue
            assert 'execute_unary32' in body
            assert 'FP16_OVFL' in body
            # MI455X flushes FP16 subnormal results when MODE.FP_DENORM disallows FP16 outputs.
            assert (
                'if (!(wf.fp_denorm_mode_f16_f64() & 2)) '
                'flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;' in body
            )
            assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w32')
            assert ('ALU_HIGH_D' in body) == (not packed)
            assert ('ALU_CLAMP' in body) == (not packed and kind == 'FP8')
            assert ('source_bytes, (selector & 8) ? 0xC : 0x3' in body) == (not packed)


def test_fp8_to_f16_vop1_true16_selection():
    from amdisa.codegen.execute.rj_arith_float import gen_fp8_widen

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna5/vop1_exec.cpp'
    ).read_text()
    for packed in (False, True):
        for kind in ('FP8', 'BF8'):
            name = 'V_CVT_' + ('PK_' if packed else '') + 'F16_' + kind
            body = gen_fp8_widen(context('cdna5', name, ['d'], ['a']))
            assert 'e32_word_operand(a)' in body
            assert 'e32_word_operand(d)' in body
            assert f'e32_packed_vgpr_operand({"a" if packed else "d"})' in body
            assert 'inst_.opsel' not in body
            assert 'ALU_CLAMP' not in body
            assert 'RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS' in body
            assert_routes_symbol(
                generated, 'rj_internal_arith_' + name.lower() + '_w32'
            )


@pytest.mark.parametrize('arch', ['cdna2', 'cdna3', 'cdna4'])
@pytest.mark.parametrize(
    'name', ['V_MAD_MIX_F32', 'V_MAD_MIXLO_F16', 'V_MAD_MIXHI_F16']
)
def test_cdna_mixed_mad_bridge(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_mixed_fma

    body = gen_mixed_fma(
        context(
            arch,
            name,
            ['dst'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('inst_.op_sel', 'inst_.op_sel_hi'),
            op_sel_hi_2_expr='inst_.op_sel_hi_2',
        )
    )
    suffix = {'cdna2': '', 'cdna3': '_gfx942', 'cdna4': '_gfx950'}[arch]
    assert f'rj_internal_arith_{name.lower()}_w32{suffix},' in body
    assert f'rj_internal_arith_{name.lower()}_w64{suffix},' in body
    assert 'is_inline_float_src' in body


@pytest.mark.parametrize(
    'name', ['V_FMA_MIX_F32_BF16', 'V_FMA_MIXLO_BF16', 'V_FMA_MIXHI_BF16']
)
def test_cdna_mixed_bf16_preserves_raw_inline_halves(name):
    from amdisa.codegen.execute.rj_arith_float import gen_mixed_fma

    body = gen_mixed_fma(
        context(
            'cdna5',
            name,
            ['d'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('low', 'high'),
            op_sel_hi_2_expr='high_c',
        )
    )
    assert 'execute_mixed_bf16' in body
    assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w32')
    assert 'narrow_sources' not in body and 'is_inline_float_src' not in body
    for source in 'ABC':
        assert 'RJ_INTERNAL_ARITH_MIX_BF16_' + source in body
        assert 'RJ_INTERNAL_ARITH_ALU_ABS_' + source in body
    for arch in ('cdna3', 'cdna4'):
        assert (
            gen_mixed_fma(
                context(
                    arch,
                    name,
                    ['d'],
                    ['a', 'b', 'c'],
                    enc_name='ENC_VOP3P',
                    opsel_exprs=('low', 'high'),
                    op_sel_hi_2_expr='high_c',
                )
            )
            is None
        )


@pytest.mark.parametrize('arch', ['cdna2', 'cdna3', 'cdna4', 'cdna5'])
def test_packed_f32_fma_pair_selectors(arch):
    from amdisa.codegen.execute.rj_arith_packed_f32 import gen_packed_f32

    body = gen_packed_f32(
        context(
            arch,
            'V_PK_FMA_F32',
            ['dst'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('inst_.op_sel', 'inst_.op_sel_hi'),
            op_sel_hi_2_expr='inst_.op_sel_hi_2',
        )
    )
    assert 'dst, a, b, c' in body
    assert 'inst_.op_sel_hi_2 ? 0u : RJ_INTERNAL_ARITH_PK_HI_C_LOW' in body
    assert 'RJ_INTERNAL_ARITH_PK_NEG_HI_C' in body
    target = 'gfx1250' if arch == 'cdna5' else 'gfx950' if arch == 'cdna4' else 'gfx942'
    assert_routes_symbol(body, f'rj_internal_arith_v_pk_fma_f32_w32_{target}')
    assert routes_symbol(body, f'rj_internal_arith_v_pk_fma_f32_w64_{target}') == (
        arch != 'cdna5'
    )
    for binary_name in ('V_PK_ADD_F32', 'V_PK_MUL_F32'):
        binary_body = gen_packed_f32(
            context(
                arch,
                binary_name,
                ['dst'],
                ['a', 'b'],
                enc_name='ENC_VOP3P',
                opsel_exprs=('inst_.op_sel', 'inst_.op_sel_hi'),
            )
        )
        assert_routes_symbol(
            binary_body, f'rj_internal_arith_{binary_name.lower()}_w32_{target}'
        )
        assert routes_symbol(
            binary_body, f'rj_internal_arith_{binary_name.lower()}_w64_{target}'
        ) == (arch != 'cdna5')
    assert (
        gen_packed_f32(context(arch, 'V_PK_FMA_F32', ['dst'], ['a', 'b', 'c'])) is None
    )


@pytest.mark.parametrize('operation', ['Add', 'Mul', 'Fma', 'MinNum', 'MaxNum'])
def test_cdna_packed_bf16_uses_raw_word_adapter(operation):
    root = Path(__file__).resolve().parents[3] / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu'
    source = (root / 'generated/cdna5/vop3p_exec.cpp').read_text()
    body = re.search(
        rf'void VPk{operation}Bf16Vop3p::execute_impl\([^)]*\)\s*\{{(.*?)\n\}}',
        source,
        re.S,
    )[1]
    assert f'execute_packed_bf16<{str(operation == "Fma").lower()}>' in body
    mnemonic = operation.lower().replace('num', '_num')
    assert_routes_symbol(body, f'rj_internal_arith_v_pk_{mnemonic}_bf16_w32')
    for operand in 'ABC' if operation == 'Fma' else 'AB':
        for flag in ('LO_{}_HIGH', 'HI_{}_LOW', 'NEG_LO_{}', 'NEG_HI_{}'):
            assert 'RJ_INTERNAL_ARITH_PK_' + flag.format(operand) in body
    assert 'RJ_INTERNAL_ARITH_PK_CLAMP' in body
    assert 'fp_mode::' not in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
def test_cdna_byte_accumulator_keeps_legacy_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_bit_pack

    body = gen_bit_pack(
        context(arch, 'V_CVT_PKACCUM_U8_F32', ['d'], ['a', 'b'], is_vop3=True)
    )
    suffix = '_gfx950' if arch == 'cdna4' else '_gfx942'
    assert 'd, a, b, d' in body
    assert_routes_symbol(body, f'rj_internal_arith_v_cvt_pkaccum_u8_f32_w64{suffix}')
    assert 'fp_round_mode_f32' in body
    assert 'RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS' in body
    assert 'RJ_INTERNAL_ARITH_ALU_ABS_A' in body
    assert 'RJ_INTERNAL_ARITH_ALU_OMOD_2' in body
    assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_float16_conversion_architectures_and_layouts(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        FLOAT16_CONVERSION_NAMES,
        gen_float16_conversion,
    )

    for name in FLOAT16_CONVERSION_NAMES:
        widen = name == 'V_CVT_F32_BF16'
        packed_sr = name in ('V_CVT_SR_PK_BF16_F32', 'V_CVT_SR_PK_F16_F32')
        single_sr = name in ('V_CVT_SR_BF16_F32', 'V_CVT_SR_F16_F32')
        sources = ['a'] if widen else ['a', 'b', 'seed'] if packed_sr else ['a', 'b']
        for vop3 in (False, True):
            body = gen_float16_conversion(
                context(arch, name, ['d'], sources, is_vop3=vop3)
            )
            supported = (
                arch != 'cdna3'
                and (widen or vop3)
                and not (
                    (single_sr and arch != 'cdna4') or (packed_sr and arch != 'cdna5')
                )
            )
            if not supported:
                assert body is None
                continue
            # gfx1250 BF16 widening and packed RNE share the MI350X entries;
            # gfx1250 packed SR BF16 has its own calibrated entry; CDNA4 single
            # SR BF16 has one MI350X model under the unsuffixed name.
            if name == 'V_CVT_SR_BF16_F32':
                suffix = ''
            elif arch == 'cdna4' or name in ('V_CVT_F32_BF16', 'V_CVT_PK_BF16_F32'):
                suffix = '_gfx950'
            elif name == 'V_CVT_SR_PK_BF16_F32':
                suffix = '_gfx1250'
            else:
                suffix = ''
            for lanes in ('_w32', '_w64'):
                assert_routes_symbol(
                    body, 'rj_internal_arith_' + name.lower() + lanes + suffix
                )
            assert ('RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS' in body) == (
                name == 'V_CVT_PK_F16_F32'
            )
            assert ('RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS' in body) == (
                name
                in ('V_CVT_PK_BF16_F32', 'V_CVT_SR_BF16_F32', 'V_CVT_SR_PK_BF16_F32')
            )
            # Widening takes the guest FP32 denormal, rounding and clamp controls.
            assert ('float32_flags' in body) == widen
            assert 'FP16_OVFL' in body
            assert ('execute_bf16_widen_sdwa' in body) == (
                widen and not vop3 and arch == 'cdna4'
            )
            assert ('amdgpu::dpp::ROW_SHARE_BASE' in body) == (
                widen and not vop3 and arch == 'cdna4'
            )
            if widen and not vop3 and arch == 'cdna4':
                assert 'flags, d, a' in body
            assert ('execute_ternary32' in body) == packed_sr
            assert ('? 0xC : 0x3' in body) == (widen or single_sr)
            assert ('inst_.abs & 1' in body) == (
                (widen and vop3 and arch == 'cdna4') or (not widen and not packed_sr)
            )
            assert ('inst_.abs & 2' in body) == (
                not widen and not packed_sr and not single_sr
            )
            # gfx1250 widening and packed SR BF16 drop ABS/NEG, so strict modes
            # refuse those encodings (no MI455X capture sets them).
            refuses_signs = (
                arch == 'cdna5'
                and vop3
                and name in ('V_CVT_F32_BF16', 'V_CVT_SR_PK_BF16_F32')
            )
            assert ('(inst_.abs | inst_.neg)' in body) == refuses_signs
            if refuses_signs:
                guard = body[: body.index('uint64_t flags')]
                assert f'(inst_.abs | inst_.neg) & {1 if widen else 3})' in guard
                assert (
                    'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
                    in guard
                )
                assert 'UnsupportedOperandValue' in guard


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_half_conversion_layout_and_sdwa(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        CONVERSION16_NAMES,
        gen_conversion16,
    )

    for name in CONVERSION16_NAMES:
        output = name.split('_')[-2]
        for vop3 in (False, True):
            body = gen_conversion16(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
            assert_routes_to(
                body, 'rj_internal_arith_' + name.lower(), CONVERSION_SUFFIX[arch]
            )
            assert ('execute_conversion16_sdwa' in body) == (
                arch != 'cdna5' and not vop3
            )
            assert ('amdgpu::dpp::ROW_SHARE_BASE' in body) == (
                arch == 'cdna4' and not vop3
            )
            cdna_int_status = arch in ('cdna3', 'cdna4') and name in (
                'V_CVT_I16_F16',
                'V_CVT_U16_F16',
            )
            assert ('RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body) == (
                arch != 'cdna5' and (output.startswith('F') or cdna_int_status)
            )
            assert (getattr(body, 'dpp_prefix', '') != '') == (
                cdna_int_status and not vop3
            )
            if cdna_int_status and not vop3:
                assert (
                    'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
                    in body.dpp_prefix
                )
                assert (
                    'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
                    in body[body.index('SRC_SDWA') :]
                )
            if arch != 'cdna5' and output != 'F32':
                assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 0xC : 0xF' in body


@pytest.mark.parametrize(
    'arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5', 'cdna3', 'cdna4', 'cdna5']
)
def test_cdna_conversion32_legacy_names_and_sdwa(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_conversion32

    for old, current in [('RPI', 'nearest'), ('FLR', 'floor')]:
        for vop3 in (False, True):
            body = gen_conversion32(
                context(arch, f'V_CVT_{old}_I32_F32', ['dst'], ['src'], is_vop3=vop3)
            )
            assert_routes_symbol(
                body,
                f'rj_internal_arith_v_cvt_{current}_i32_f32_w64{CONVERSION_SUFFIX[arch]}',
            )
            assert ('execute_conversion32_sdwa' in body) == (
                arch not in ('cdna5', 'rdna3_5') and not vop3
            )


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_integer_conversion_bindings(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        gen_vector32,
        gen_widening_integer,
    )

    for signed in ('I', 'U'):
        name = f'V_CVT_PK_{signed}16_{signed}32'
        body = gen_widening_integer(
            context(arch, name, ['d'], ['a', 'b'], is_vop3=True)
        )
        assert f'rj_internal_arith_{name.lower()}_w64,' in body
        assert '0u, d, a, b);' in body
        name = f'V_CVT_{signed}32_{signed}16'
        body = gen_vector32(context(arch, name, ['d'], ['a']))
        if arch != 'cdna5':
            assert body is None
        else:
            assert f'rj_internal_arith_{name.lower()}_w32,' in body
            assert 'e32_word_operand(a)' in body
            assert 'RJ_INTERNAL_ARITH_ALU_HIGH_A' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
def test_cdna_integer_dot_bindings(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        gen_integer_dot,
        CDNA_INTEGER_DOT_NAMES,
        ACCUMULATING_INTEGER_DOT_NAMES,
    )

    for name in sorted(CDNA_INTEGER_DOT_NAMES):
        body = gen_integer_dot(
            context(
                arch,
                name,
                ['d'],
                ['a', 'b', 'c'],
                enc_name='ENC_VOP3P',
                opsel_exprs=('low', 'high'),
            )
        )
        assert f'rj_internal_arith_{name.lower()}_w64,' in body
        assert 'RJ_INTERNAL_ARITH_DOT_SIGNED_' not in body
        assert 'RJ_INTERNAL_ARITH_DOT_CLAMP' in body
    for name in sorted(ACCUMULATING_INTEGER_DOT_NAMES):
        for encoding in ('ENC_VOP2', 'ENC_VOP3'):
            body = gen_integer_dot(
                context(arch, name, ['d'], ['a', 'b'], enc_name=encoding)
            )
            func = name.lower().replace('c_i32', '_i32')
            assert f'rj_internal_arith_{func}_w64,' in body
            if encoding == 'ENC_VOP3':
                assert (
                    '(inst_.clamp ? RJ_INTERNAL_ARITH_DOT_CLAMP : 0u), d, a, b, d);'
                    in body
                )
            else:
                assert '0, d, a, b, d);' in body
                assert 'inst_.' not in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_fp32_arithmetic_routes_guest_modes_and_state(arch):
    from amdisa.codegen.execute.rj_arith_float import CDNA_FP32_ARITHMETIC

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    generated = '\n'.join(p.read_text() for p in root.glob('vop*_exec*.cpp'))
    for name in sorted(CDNA_FP32_ARITHMETIC):
        accumulate = name == 'V_FMAC_F32'
        fma = name in FMA_F32
        sources = ['a', 'b'] if accumulate or not fma else ['a', 'b', 'c']
        emitter = gen_float_fma32 if fma else gen_float_binary32
        body = emitter(context(arch, name, ['d'], sources, is_vop3=True))
        func = 'rj_internal_arith_' + ('v_fma_f32' if fma else name.lower())
        suffix = (
            '_gfx1250'
            if arch == 'cdna5'
            else (
                '_gfx950'
                if name == 'V_LDEXP_F32' and arch == 'cdna4'
                else '_gfx942' if name == 'V_LDEXP_F32' else ''
            )
        )
        assert_routes_to(body, func, suffix)
        assert_routes_to(generated, func, suffix)
        if name in {'V_ADD_F32', 'V_SUB_F32', 'V_SUBREV_F32', 'V_MUL_F32'}:
            for encoding in ('ENC_VOP2', 'ENC_VOP3'):
                routed = emitter(
                    context(
                        arch,
                        name,
                        ['d'],
                        sources,
                        enc_name=encoding,
                        is_vop3=encoding == 'ENC_VOP3',
                    )
                )
                guard = routed.index(
                    'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
                )
                assert (
                    (
                        re.search(
                            r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', routed
                        )
                        is not None
                    )
                ) == (arch != 'cdna4' or encoding == 'ENC_VOP2')
                assert (
                    guard
                    < routed.index('return;', guard)
                    < routed.index('amdgpu::arith::execute_')
                )
        assert 'arithmetic_flags()' in body
        if fma:
            assert ('d, a, b, d' if accumulate else 'd, a, b, c') in body
        if fma:
            assert body.endswith(str(arch != 'cdna5').lower() + ');')
        else:
            assert 'rdna3=*/' + str(arch != 'cdna5').lower() in body

    for name in ('V_FMAC_F32', 'V_FMAMK_F32', 'V_FMAAK_F32'):
        sources = ['a', 'b'] if name == 'V_FMAC_F32' else ['a', 'b', 'c']
        body = gen_float_fma32(context(arch, name, ['d'], sources))
        for wave in (32, 64):
            func = f'rj_internal_arith_v_fma_f32_w{wave}' + (
                '_gfx1250' if arch == 'cdna5' else ''
            )
            assert func + ',' in body
        assert (
            re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
            is not None
        ) == (arch != 'cdna4' or name == 'V_FMAC_F32')
        source = (root / 'vop2_exec.cpp').read_text()
        method = (
            'void '
            + ''.join(word.title() for word in name.lower().split('_'))
            + 'Vop2::execute_impl'
        )
        method_body = source.split(method, 1)[1].split('\n}', 1)[0]
        for wave in (32, 64):
            suffix = '_gfx1250' if arch == 'cdna5' else ''
            assert f'rj_internal_arith_v_fma_f32_w{wave}{suffix},' in method_body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_ldexp64_guest_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float64_word

    body = gen_float64_word(
        context(arch, 'V_LDEXP_F64', ['d'], ['a', 'exponent'], is_vop3=True)
    )
    suffix = (
        '_gfx1250' if arch == 'cdna5' else '_gfx950' if arch == 'cdna4' else '_gfx942'
    )
    for wave in (32, 64):
        assert f'rj_internal_arith_v_ldexp_f64_w{wave}{suffix},' in body
    assert 'd, a, exponent, ' + str(arch != 'cdna5').lower() in body
    assert 'RJ_INTERNAL_ARITH_ALU_NEG_B' not in body
    assert 'RJ_INTERNAL_ARITH_ALU_ABS_B' not in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_unary_methods_use_arithmetic_bridge(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    body = '\n'.join(p.read_text() for p in root.glob('*exec*.cpp'))
    for name in (
        'VTruncF64',
        'VCeilF64',
        'VRndneF64',
        'VFloorF64',
        'VFractF64',
        'VFrexpMantF64',
        'VFrexpExpI32F64',
        'VFrexpExpI32F32',
    ):
        matches = list(
            re.finditer(r'void ' + name + r'Vop[13]::execute_impl\([^)]*\)\s*\{', body)
        )
        assert len(matches) == 2, (arch, name)
        for match in matches:
            start, end, depth = match.end(), match.end(), 1
            while depth:
                depth += (body[end] == '{') - (body[end] == '}')
                end += 1
            assert any(
                helper in body[start:end]
                for helper in (
                    'amdgpu::arith::execute_float_unary',
                    'amdgpu::arith::execute_cdna_float_unary',
                )
            ), (arch, name)


@pytest.mark.parametrize(
    'arch,name,suffix',
    [
        ('cdna3', 'V_MUL_LEGACY_F32', ''),
        ('cdna4', 'V_MUL_LEGACY_F32', '_gfx950'),
        ('cdna5', 'V_MUL_DX9_ZERO_F32', '_gfx1250'),
    ],
)
def test_legacy_multiply_migration(arch, name, suffix):
    body = gen_float_binary32(context(arch, name, ['dst'], ['a', 'b'], is_vop3=True))
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}', suffix)
    assert 'RJ_INTERNAL_ARITH_ALU_OMOD_2' in body
    assert f'/*rdna3=*/{str(arch != "cdna5").lower()}' in body
    assert gen_float_binary32(context('cdna2', name, ['dst'], ['a', 'b'])) is None


def test_cdna_dx9_fma_reuses_gfx12_policy():
    body = gen_float_fma32(
        context('cdna5', 'V_FMA_DX9_ZERO_F32', ['d'], ['a', 'b', 'c'], is_vop3=True)
    )
    assert 'execute_float_fma32<true>' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_fma_dx9_zero_f32_w32_gfx12')
    assert 'arithmetic_flags()' in body
    assert (
        'RJ_INTERNAL_ARITH_ALU_OMOD_2' in body and 'RJ_INTERNAL_ARITH_ALU_ABS_C' in body
    )
    for arch in ('cdna3', 'cdna4'):
        assert (
            gen_float_fma32(
                context(
                    arch, 'V_FMA_DX9_ZERO_F32', ['d'], ['a', 'b', 'c'], is_vop3=True
                )
            )
            is None
        )


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
def test_cdna_nan_quieting_adapters(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_unary64,
        gen_float_binary32,
    )

    unary64_suffix = '_gfx950' if arch == 'cdna4' else '_gfx942'
    for name in ('TRUNC', 'CEIL', 'RNDNE', 'FLOOR', 'FRACT', 'FREXP_MANT'):
        body = gen_float_unary64(
            context(arch, f'V_{name}_F64', ['d'], ['a'], is_vop3=True)
        )
        for lanes in (32, 64):
            assert (
                f'rj_internal_arith_v_{name.lower()}_f64_w{lanes}{unary64_suffix},'
                in body
            )
    body = gen_float_binary32(
        context(arch, 'V_LDEXP_F32', ['d'], ['a', 'b'], is_vop3=True)
    )
    for lanes in (32, 64):
        assert f'rj_internal_arith_v_ldexp_f32_w{lanes}{unary64_suffix},' in body


@pytest.mark.parametrize('vop3', [False, True])
def test_gfx1250_mul_encodings_use_target_status_policy(vop3):
    body = gen_float_binary32(
        context('cdna5', 'V_MUL_F32', ['d'], ['a', 'b'], is_vop3=vop3)
    )
    suffix = 'Vop3' if vop3 else 'Vop2'
    filename = 'vop3_exec_alu.cpp' if vop3 else 'vop2_exec.cpp'
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna5'
    )
    source = (root / filename).read_text()
    bodies = [body]
    for method in ('execute_impl', 'execute_modifier_impl'):
        start = source.index(f'void VMulF32{suffix}::{method}(')
        bodies.append(source[start : source.index('\n}', start)])
    for body in bodies:
        for wave in (32, 64):
            assert f'rj_internal_arith_v_mul_f32_w{wave}_gfx1250,' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5'])
def test_cdna_binary_selection_policy_mapping(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        SELECTION_F32,
        SELECTION_F64,
        gen_float_binary64,
    )

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    generated = '\n'.join(p.read_text() for p in root.glob('vop*_exec*.cpp'))
    for names, emitter in [
        (SELECTION_F32[arch], gen_float_binary32),
        (SELECTION_F64[arch], gen_float_binary64),
    ]:
        for name in names:
            body = emitter(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
            # MI300X and MI350X return the first of two NaNs like the unsuffixed entries.
            suffix = (
                '_gfx1250'
                if arch == 'cdna5'
                else '' if arch in ('cdna3', 'cdna4') else '_gfx942'
            )
            assert_routes_to(body, 'rj_internal_arith_' + name.lower(), suffix)
            assert_routes_to(generated, 'rj_internal_arith_' + name.lower(), suffix)
            assert 'RJ_INTERNAL_ARITH_ALU_OMOD_2' in body
            assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
def test_cdna_legacy_selection_routes_first_nan_entries(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_binary64

    # MI300X and MI350X return the first of two NaNs.
    suffix = ''
    for name in ('V_MIN_F32', 'V_MAX_F32'):
        for vop3 in (False, True):
            body = gen_float_binary32(
                context(arch, name, ['d'], ['a', 'b'], is_vop3=vop3)
            )
            assert_routes_to(body, 'rj_internal_arith_' + name.lower(), suffix)
            assert ('execute_sdwa_selection<32' in body) == (not vop3)
            assert_fp_status_only_guard(body, True)
    for name in ('V_MIN_F64', 'V_MAX_F64'):
        body = gen_float_binary64(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
        assert_routes_to(body, 'rj_internal_arith_' + name.lower(), suffix)
        assert_fp_status_only_guard(body, True)
    # The DPP/SDWA handlers and every VOP3 form must leave the inherited entries too.
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    generated = '\n'.join(p.read_text() for p in root.glob('vop*_exec*.cpp'))
    for name in ('v_min_f32', 'v_max_f32', 'v_min_f64', 'v_max_f64'):
        for wave in ('_w32', '_w64'):
            assert_not_routes_symbol(
                generated, f'rj_internal_arith_{name}{wave}_gfx942'
            )


def assert_fp_status_only_guard(body, guarded):
    # The unsuffixed entries do not reject mode 3 on their own once they report RDNA status.
    guard = 'if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {'
    assert (guard in body) == guarded
    assert 'semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||' not in body
    assert ('UnsupportedOperandValue' in body) == guarded


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4', 'rdna1', 'rdna2'])
def test_sdwa_selection_output_modifiers_in_core_only_on_cdna3(arch):
    # MI300X applies SDWA OMOD/CLAMP to MIN/MAX F32 as VOP3 does. Since #17784 the CDNA3 bit-exact
    # modes already produce that result; this flag makes CDNA3 Loose match it too.
    for name in ('V_MIN_F32', 'V_MAX_F32'):
        body = gen_float_binary32(context(arch, name, ['d'], ['a', 'b']))
        assert ('execute_sdwa_selection<32, true>' in body) == (arch == 'cdna3')
        assert ('execute_sdwa_selection<32>' in body) == (arch != 'cdna3')


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_ternary_selection_mapping(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        CDNA_TERNARY_SELECTION,
        TERNARY_SELECTION_RDNA4,
        gen_float_ternary_selection,
    )

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    generated = '\n'.join(p.read_text() for p in root.glob('vop3_exec*.cpp'))
    for name in (
        TERNARY_SELECTION_RDNA4 if arch == 'cdna5' else CDNA_TERNARY_SELECTION
    ):
        body = gen_float_ternary_selection(
            context(arch, name, ['d'], ['a', 'b', 'c'], is_vop3=True)
        )
        for wave in (32, 64):
            # MI300A (CDNA3) MIN3/MAX3/MED3 match MI350X and preserve D[31:16].
            func = (
                'rj_internal_arith_'
                + name.lower()
                + '_w'
                + str(wave)
                + ('' if arch == 'cdna5' else '_gfx950')
            )
            assert_routes_symbol(body, func)
            assert_routes_symbol(generated, func)
            if arch == 'cdna3':
                inherited = f'rj_internal_arith_{name.lower()}_w{wave}_gfx942'
                assert_not_routes_symbol(body, inherited)
                assert_not_routes_symbol(generated, inherited)
        if name.endswith('_F16'):
            assert ', true, true);' not in body
        assert (
            'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS' in body
        ) == (arch == 'cdna3')
        assert 'RJ_INTERNAL_ARITH_ALU_NEG_C' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
def test_cdna_half_selection_vop2_clears_upper_half(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_binary16

    for name in ('V_MIN_F16', 'V_MAX_F16'):
        body = gen_float_binary16(context(arch, name, ['d'], ['a', 'b']))
        assert 'd, a, b, true, true);' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_half_selection_policy_mapping(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_binary16,
        gen_packed_binary16,
    )

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    generated = '\n'.join(p.read_text() for p in root.glob('vop*_exec*.cpp'))
    for packed, emitter in [(False, gen_float_binary16), (True, gen_packed_binary16)]:
        for op in (
            ('MIN_NUM', 'MAX_NUM', 'MINIMUM', 'MAXIMUM')
            if arch == 'cdna5'
            else ('MIN', 'MAX')
        ):
            name = 'V_' + ('PK_' if packed else '') + op + '_F16'
            body = emitter(
                context(
                    arch,
                    name,
                    ['d'],
                    ['a', 'b'],
                    is_vop3=not packed,
                    enc_name='ENC_VOP3P' if packed else 'ENC_VOP3',
                    opsel_exprs=('low', 'high'),
                )
            )
            # MI300X (CDNA3) V_MIN_F16/V_MAX_F16 match MI350X; packed forms do not.
            suffix = (
                '_gfx1250'
                if arch == 'cdna5' and (not packed or op in ('MINIMUM', 'MAXIMUM'))
                else (
                    '_gfx950'
                    if arch == 'cdna4' or (arch == 'cdna3' and not packed)
                    else '_gfx942' if arch == 'cdna3' else ''
                )
            )
            assert_routes_to(body, 'rj_internal_arith_' + name.lower(), suffix)
            assert_routes_to(generated, 'rj_internal_arith_' + name.lower(), suffix)
            assert 'CLAMP' in body


@pytest.mark.parametrize('arch', ['cdna4', 'cdna5'])
@pytest.mark.parametrize('op', ['MINIMUM3', 'MAXIMUM3', 'MIN3_NUM', 'MAX3_NUM'])
def test_cdna_packed_ternary_selection(arch, op):
    from amdisa.codegen.execute.rj_arith_float import gen_packed_fma16

    name = f'V_PK_{op}_F16'
    body = gen_packed_fma16(
        context(
            arch,
            name,
            ['d'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('low', 'high'),
            op_sel_hi_2_expr='high_c',
        )
    )
    if arch == 'cdna4' and '_NUM' in op:
        assert body is None
        return
    suffix = '_gfx950' if arch == 'cdna4' else ''
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}', suffix)
    for operand in 'ABC':
        assert f'RJ_INTERNAL_ARITH_PK_NEG_HI_{operand}' in body
        assert f'RJ_INTERNAL_ARITH_PK_LO_{operand}_HIGH' in body
    assert 'high_c ? 0u : RJ_INTERNAL_ARITH_PK_HI_C_LOW' in body
    assert 'narrow_sources, replicate_sources' in body


@pytest.mark.parametrize('name', ['V_MINIMUM3_F32', 'V_MAXIMUM3_F32'])
def test_cdna4_propagating_selection(name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_ternary_selection

    body = gen_float_ternary_selection(
        context('cdna4', name, ['d'], ['a', 'b', 'c'], is_vop3=True)
    )
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}', '_gfx950')
    assert 'a, b, c, true);' in body
    assert (
        gen_float_ternary_selection(
            context('cdna3', name, ['d'], ['a', 'b', 'c'], is_vop3=True)
        )
        is None
    )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5'])
def test_cdna_half_arithmetic_modes_and_destination(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_binary16,
        BINARY_ARITHMETIC_F16,
    )

    for name in sorted(BINARY_ARITHMETIC_F16):
        body = gen_float_binary16(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
        if arch == 'cdna5':
            suffix = '_gfx1250'
        else:
            suffix = (
                '_gfx950'
                if arch == 'cdna4'
                else (
                    '_gfx942' if arch == 'cdna3' or name == 'V_LDEXP_F16' else '_gfx908'
                )
            )
        if arch == 'cdna5' and name == 'V_MUL_F16':
            suffix = '_gfx1250'
        for lanes in (32, 64):
            assert f'rj_internal_arith_{name.lower()}_w{lanes}{suffix},' in body
        assert (
            'd, a, b, false);' if arch == 'cdna5' else 'd, a, b, true, true);'
        ) in body
        assert ('RJ_INTERNAL_ARITH_ALU_NEG_B' in body) == (name != 'V_LDEXP_F16')
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_B' in body
        body = gen_float_binary16(context(arch, name, ['d'], ['a', 'b']))
        assert (', true, true);' in body) == (arch != 'cdna5')
        assert ('execute_float_binary16_sdwa' in body) == (arch != 'cdna5')
    selection = gen_float_binary16(context(arch, 'V_MIN_F16', ['d'], ['a', 'b']))
    assert (selection is not None) == (arch != 'cdna5')
    if selection:
        assert 'execute_sdwa_selection<16>' in selection
        assert 'execute_float_binary16_sdwa' not in selection


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
@pytest.mark.parametrize('vop3', [False, True])
def test_cdna_half_exponent_bindings(arch, vop3):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    body = gen_float_unary16(
        context(arch, 'V_FREXP_EXP_I16_F16', ['d'], ['a'], is_vop3=vop3)
    )
    suffix = '_gfx1250' if arch == 'cdna5' else ''
    assert_routes_symbol(body, 'rj_internal_arith_v_frexp_exp_i16_f16_w64' + suffix)
    assert ('execute_half_exponent_sdwa' in body) == (arch != 'cdna5' and not vop3)
    operands = (
        'word_destination, word_source' if arch == 'cdna5' and not vop3 else 'd, a'
    )
    assert (
        f'{operands}, true, /*guest_rounding=*/false, /*zero_extend_low=*/true, amdgpu::arith::HalfUnaryWriter{{true}}'
        if arch != 'cdna5'
        else f'{operands}, false, /*guest_rounding=*/false, /*zero_extend_low=*/false'
    ) in body
    assert 'RJ_INTERNAL_ARITH_ALU_OMOD' not in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_half_fma_policy_and_destination(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma16

    body = gen_float_fma16(
        context(arch, 'V_FMA_F16', ['d'], ['a', 'b', 'c'], is_vop3=True)
    )
    suffix = '_gfx1250' if arch == 'cdna5' else ''
    for lanes in (32, 64):
        assert f'rj_internal_arith_v_fma_f16_w{lanes}{suffix},' in body
    assert ('d, a, b, c, false);' if arch == 'cdna5' else 'd, a, b, c, true);') in body
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_C' in body
    # Legacy MAD has a different intermediate rounding contract.
    assert gen_float_fma16(context(arch, 'V_MAD_F16', ['d'], ['a', 'b', 'c'])) is None
    if arch == 'cdna5':
        body = gen_float_fma16(
            context(arch, 'V_FMAC_F16', ['d'], ['a', 'b'], is_vop3=True)
        )
        assert 'd, a, b, d, false);' in body
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_C' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
@pytest.mark.parametrize('name', ['V_FMA_LEGACY_F16', 'V_MAC_F16'])
def test_cdna_legacy_half_fma_reuses_architectural_model(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma16

    inputs = ['a', 'b'] if name == 'V_MAC_F16' else ['a', 'b', 'c']
    body = gen_float_fma16(context(arch, name, ['d'], inputs, is_vop3=True))
    if arch == 'cdna4' and name == 'V_MAC_F16':
        assert_routes_to(body, 'rj_internal_arith_v_mad_f16', '_gfx950')
        assert 'const uint64_t semantics' not in body
        assert 'UnsupportedOperandValue' not in body
        assert not getattr(body, 'dpp_prefix', '')
    else:
        assert_routes_to(body, 'rj_internal_arith_v_fma_f16')
        assert body.index('if (!wf.exec())') < body.index('const uint64_t semantics')
    assert ('d, a, b, d' if name == 'V_MAC_F16' else 'd, a, b, c') in body
    assert 'true, true' in body
    if name == 'V_MAC_F16':
        body = gen_float_fma16(context(arch, name, ['d'], inputs, enc_name='ENC_VOP2'))
        assert 'd, a, b, d, true, true' in body
        if arch == 'cdna4':
            assert 'const uint64_t semantics' not in body
            assert bool(getattr(body, 'dpp_prefix', ''))
            assert (
                'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
                in body.dpp_prefix
            )
            assert 'amdgpu::dpp::ROW_SHARE_BASE' in body.dpp_prefix
        else:
            assert body.index('if (!wf.exec())') < body.index(
                'const uint64_t semantics'
            )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4'])
@pytest.mark.parametrize('name', ['V_MAD_F16', 'V_MAD_LEGACY_F16'])
def test_cdna_half_mad_preserves_its_distinct_intermediate(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma16

    body = gen_float_fma16(context(arch, name, ['d'], ['a', 'b', 'c'], is_vop3=True))
    suffix = '_gfx950' if arch == 'cdna4' else '_gfx90a' if arch == 'cdna2' else ''
    assert f'rj_internal_arith_{name.lower()}_w64{suffix},' in body
    assert 'rj_internal_arith_v_fma_f16' not in body
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body and 'RJ_INTERNAL_ARITH_ALU_ABS_C' in body
    )
    assert 'RJ_INTERNAL_ARITH_ALU_OMOD_2' in body
    assert 'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS' not in body
    assert (
        'd, a, b, c, true);' if name == 'V_MAD_F16' else 'd, a, b, c, true, true);'
    ) in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4'])
def test_cdna_half_mad_and_fma_keep_destination_high_half(arch):
    # MI100, MI210, MI300A and MI350X: with VDST = 0xa5a51234 and OPSEL[3] = 0, v_mad_f16 and
    # v_fma_f16 return 0xa5a5xxxx; the legacy, MAC and literal forms return 0x0000xxxx.
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma16

    forms = [
        ('V_MAD_F16', ['a', 'b', 'c'], True, False),
        ('V_FMA_F16', ['a', 'b', 'c'], True, False),
        ('V_MAD_LEGACY_F16', ['a', 'b', 'c'], True, True),
        ('V_FMA_LEGACY_F16', ['a', 'b', 'c'], True, True),
        ('V_MAC_F16', ['a', 'b'], True, True),
        ('V_MAC_F16', ['a', 'b'], False, True),
        ('V_MADMK_F16', ['a', 'literal', 'b'], False, True),
        ('V_MADAK_F16', ['a', 'b', 'literal'], False, True),
    ]
    for name, sources, is_vop3, zero_extend in forms:
        body = gen_float_fma16(
            context(
                arch,
                name,
                ['d'],
                sources,
                is_vop3=is_vop3,
                enc_name='' if is_vop3 else 'ENC_VOP2',
            )
        )
        operands = 'd, ' + ', '.join(sources + (['d'] if name == 'V_MAC_F16' else []))
        assert f'{operands}, true{", true" if zero_extend else ""});' in body, (
            name,
            is_vop3,
        )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4'])
@pytest.mark.parametrize('name', ['V_MADMK_F16', 'V_MADAK_F16'])
def test_cdna_literal_half_mad_reuses_mad_arithmetic(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma16

    sources = ['a', 'literal', 'b'] if name == 'V_MADMK_F16' else ['a', 'b', 'literal']
    body = gen_float_fma16(context(arch, name, ['d'], sources))
    suffix = '_gfx90a' if arch == 'cdna2' else ('_gfx950' if arch == 'cdna4' else '')
    assert f'rj_internal_arith_v_mad_f16_w64{suffix},' in body
    assert 'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS' not in body
    assert re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body) is None
    assert 'arithmetic_flags(), 0,' in body
    assert 'd, ' + ', '.join(sources) + ', true, true' in body
    assert gen_float_fma16(context(arch, name, ['d'], sources, is_vop3=True)) is None


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
@pytest.mark.parametrize('encoding', ['ENC_VOP2', 'ENC_VOP3'])
def test_cdna_packed_fmac_retains_modifiers_and_omod(arch, encoding):
    from amdisa.codegen.execute.rj_arith_float import gen_packed_fma16

    body = gen_packed_fma16(
        context(arch, 'V_PK_FMAC_F16', ['d'], ['a', 'b'], enc_name=encoding)
    )
    suffix = (
        '_gfx1250' if arch == 'cdna5' else '_gfx950' if arch == 'cdna4' else '_gfx942'
    )
    for wave in (32, 64):
        assert f'rj_internal_arith_v_pk_fmac_f16_w{wave}{suffix},' in body
    assert 'execute_packed_fma16<true>' in body
    assert 'd, a, b, d' in body
    assert ('RJ_INTERNAL_ARITH_ALU_OMOD_2' in body) == (arch != 'cdna5')
    assert ('RJ_INTERNAL_ARITH_ALU_ABS_A' in body) == (encoding == 'ENC_VOP3')
    if encoding == 'ENC_VOP2':
        assert 'inst_.src1' not in body
        assert 'sdwa::output_modifier' not in body
        assert ('inst_.src0 == amdgpu::SRC_SDWA ? sdwa_omod_ : 0u' in body) == (
            arch != 'cdna5'
        )
    assert 'dot2_src_needs_half_replication(inst_.src0)' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_packed_half_arithmetic(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_packed_binary16,
        gen_packed_fma16,
    )

    for name in ('V_PK_ADD_F16', 'V_PK_MUL_F16', 'V_PK_FMA_F16'):
        fma = name == 'V_PK_FMA_F16'
        emit = gen_packed_fma16 if fma else gen_packed_binary16
        body = emit(
            context(
                arch,
                name,
                ['d'],
                ['a', 'b', 'c'] if fma else ['a', 'b'],
                enc_name='ENC_VOP3P',
                opsel_exprs=('inst_.lo', 'inst_.hi'),
                op_sel_hi_2_expr='inst_.hi_c',
            )
        )
        suffix = (
            '_gfx1250'
            if arch == 'cdna5'
            else '_gfx950' if arch == 'cdna4' else '' if fma else '_gfx942'
        )
        for lanes in (32, 64):
            assert f'rj_internal_arith_{name.lower()}_w{lanes}{suffix},' in body
        assert 'pk16_src_needs_narrowing' in body
        assert 'RJ_INTERNAL_ARITH_PK_HI_A_LOW' in body
        assert 'RJ_INTERNAL_ARITH_PK_NEG_HI_B' in body
    # Promoted FMAC has a separate modifier policy from VOP3P FMA.
    assert (
        gen_packed_fma16(
            context(arch, 'V_PK_FMAC_F16', ['d'], ['a', 'b'], enc_name='ENC_VOP3')
        )
        is not None
    )


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_half_fma_qualification_precedes_execution(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_fma16,
        gen_packed_binary16,
        gen_packed_fma16,
    )

    for name, emit, sources in (
        ('V_FMA_F16', gen_float_fma16, ['a', 'b', 'c']),
        ('V_PK_FMA_F16', gen_packed_fma16, ['a', 'b', 'c']),
        ('V_PK_FMAC_F16', gen_packed_fma16, ['a', 'b']),
        ('V_PK_ADD_F16', gen_packed_binary16, ['a', 'b']),
    ):
        body = emit(
            context(
                arch,
                name,
                ['d'],
                sources,
                enc_name='ENC_VOP3P',
                is_vop3=name == 'V_FMA_F16',
            )
        )
        if name == 'V_PK_ADD_F16' and arch != 'cdna5':
            continue  # Its CDNA3/CDNA4 API enforces its own qualification boundary.
        guard = body.index(
            'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
        )
        assert (
            (
                re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
                is not None
            )
        ) == (arch != 'cdna4')
        assert guard < body.index('amdgpu::arith::execute_')


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
@pytest.mark.parametrize('vop3', [False, True])
def test_cdna_half_exponent_qualification(arch, vop3):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_binary16,
        gen_float_unary16,
    )

    cases = [('V_FREXP_EXP_I16_F16', gen_float_unary16, ['a'])]
    if arch in ('cdna4', 'cdna5'):
        cases.append(('V_LDEXP_F16', gen_float_binary16, ['a', 'b']))
    for name, emit, sources in cases:
        body = emit(context(arch, name, ['d'], sources, is_vop3=vop3))
        assert body.index(
            'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
        ) < body.index('amdgpu::arith::execute_')
        assert (
            (
                re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
                is not None
            )
        ) == (arch != 'cdna4' or not vop3)


def test_scaled_widen_gfx950_bindings_and_gates():
    from amdisa.codegen.execute.rj_arith_float import (
        SCALED_WIDEN_NAMES,
        gen_scaled_widen,
    )

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna4/vop3_exec.cpp'
    ).read_text()
    assert (
        sum(
            generated.count('rj_internal_arith_' + name.lower() + '_w')
            for name in SCALED_WIDEN_NAMES
        )
        == 26
    )
    assert len(SCALED_WIDEN_NAMES) == 13
    for name in sorted(SCALED_WIDEN_NAMES):
        body = gen_scaled_widen(
            context('cdna4', name, ['dst'], ['a', 'b'], is_vop3=True)
        )
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64_gfx950')
        assert_routes_symbol(
            generated, 'rj_internal_arith_' + name.lower() + '_w64_gfx950'
        )
        pair = '_PK_F32_' in name
        assert (
            f'execute_scaled_conversion<false, false, false, {str(pair).lower()}>'
            in body
        )
        assert 'RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS' in body
        expected_denorm = (
            'fp_denorm_mode_f16_f64' if '_F16_' in name else 'fp_denorm_mode_f32'
        )
        other_denorm = (
            'fp_denorm_mode_f32' if '_F16_' in name else 'fp_denorm_mode_f16_f64'
        )
        assert f'!(wf.{expected_denorm}() & 2)' in body
        assert other_denorm not in body
        assert (
            'uint64_t(inst_.op_sel & 3) << 16' in body
            if '_PK_' not in name or name.endswith('_FP4')
            else 'RJ_INTERNAL_ARITH_ALU_HIGH_A' in body
        )
        if '_PK_' not in name and '_F16_' in name:
            assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
            assert '? 0xC : 0x3' in body
        for arch in ('rdna4', 'cdna3', 'cdna5'):
            assert (
                gen_scaled_widen(context(arch, name, ['dst'], ['a', 'b'], is_vop3=True))
                is None
            )
        assert (
            gen_scaled_widen(context('cdna4', name, ['dst'], ['a'], is_vop3=True))
            is None
        )
        assert gen_scaled_widen(context('cdna4', name, ['dst'], ['a', 'b'])) is None


def test_scaled_fp6_widen_bindings_and_gates():
    from amdisa.codegen.execute.rj_arith_float import (
        SCALED_FP6_WIDEN_NAMES,
        gen_wide_scaled_widen,
    )

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna4/vop3_exec.cpp'
    ).read_text()
    assert len(SCALED_FP6_WIDEN_NAMES) == 6
    for name in SCALED_FP6_WIDEN_NAMES:
        body = gen_wide_scaled_widen(
            context('cdna4', name, ['d'], ['a', 'b'], is_vop3=True)
        )
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64_gfx950')
        assert_routes_symbol(
            generated, 'rj_internal_arith_' + name.lower() + '_w64_gfx950'
        )
        assert 'execute_wide_scaled_widen' in body
        expected_denorm = (
            'fp_denorm_mode_f16_f64' if '_F16_' in name else 'fp_denorm_mode_f32'
        )
        other_denorm = (
            'fp_denorm_mode_f32' if '_F16_' in name else 'fp_denorm_mode_f16_f64'
        )
        assert f'!(wf.{expected_denorm}() & 2)' in body
        assert other_denorm not in body
        assert 'source_base, b, ' + ('32' if '_F32_' in name else '16') in body
        assert 'inst_.op_sel' not in body and 'inst_.neg' not in body
        assert body.count('resolved_vgpr_offset') == 2
        for arch in ('cdna3', 'cdna5', 'rdna4'):
            assert (
                gen_wide_scaled_widen(
                    context(arch, name, ['d'], ['a', 'b'], is_vop3=True)
                )
                is None
            )
        assert (
            gen_wide_scaled_widen(context('cdna4', name, ['d'], ['a'], is_vop3=True))
            is None
        )
        assert gen_wide_scaled_widen(context('cdna4', name, ['d'], ['a', 'b'])) is None


def test_scaled_fp6_widen_gfx1250_bindings_and_gates():
    from amdisa.codegen.execute.rj_arith_float import (
        WIDE_SCALED_WIDEN_GFX1250_NAMES,
        gen_wide_scaled_widen,
    )

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna5/vop3_exec_cvt.cpp'
    ).read_text()
    assert len(WIDE_SCALED_WIDEN_GFX1250_NAMES) == 15
    for name in WIDE_SCALED_WIDEN_GFX1250_NAMES:
        body = gen_wide_scaled_widen(
            context('cdna5', name, ['d'], ['a', 'b'], is_vop3=True)
        )
        assert 'execute_wide_scaled_widen<true>' in body
        assert (
            'resolved_vgpr_offset(wf, a.opr_type_, a.encoding_value_, a.vgpr_msb_role())'
            in body
        )
        assert 'apply_gpr_idx' not in body
        assert 'CvtScaleSelection::' in body
        assert_routes_symbol(
            generated, 'rj_internal_arith_' + name.lower() + '_w32_gfx1250'
        )
        elements = 8 if '_PK8_' in name else 16
        assert (
            'source_base, b, ' + str(elements if '_F32_' in name else elements // 2)
            in body
        )
        for arch in ('cdna3', 'cdna4', 'rdna4'):
            assert (
                gen_wide_scaled_widen(
                    context(arch, name, ['d'], ['a', 'b'], is_vop3=True)
                )
                is None
            )


def test_scaled_narrow_gfx950_bindings_and_gates():
    from amdisa.codegen.execute.rj_arith_float import (
        SCALED_NARROW_NAMES,
        gen_scaled_narrow,
    )

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna4/vop3_exec.cpp'
    ).read_text()
    assert (
        sum(
            generated.count('rj_internal_arith_' + name.lower() + '_w')
            for name in SCALED_NARROW_NAMES
        )
        == 36
    )
    assert len(SCALED_NARROW_NAMES) == 18
    for name in sorted(SCALED_NARROW_NAMES):
        fp4 = '_FP4_' in name
        stochastic = '_SR_' in name
        f32 = name.endswith('_F32')
        sources = ['a', 'b', 'c'] if stochastic or f32 else ['a', 'b']
        body = gen_scaled_narrow(context('cdna4', name, ['dst'], sources, is_vop3=True))
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64_gfx950')
        assert_routes_symbol(
            generated, 'rj_internal_arith_' + name.lower() + '_w64_gfx950'
        )
        ternary = len(sources) == 3
        pair_a = fp4 and stochastic and f32
        special_policy = (
            f', false, {str(fp4).lower()}, {str(stochastic).lower()}'
            if fp4 or stochastic
            else ''
        )
        assert (
            f'execute_scaled_conversion<true, {str(ternary).lower()}, {str(pair_a).lower()}{special_policy}>'
            in body
        )
        assert 'RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS' in body
        uses_f16_denorm = (
            name.endswith('_F16') or name == 'V_CVT_SCALEF32_SR_PK_FP4_BF16'
        )
        expected_denorm = (
            'fp_denorm_mode_f16_f64' if uses_f16_denorm else 'fp_denorm_mode_f32'
        )
        other_denorm = (
            'fp_denorm_mode_f32' if uses_f16_denorm else 'fp_denorm_mode_f16_f64'
        )
        assert f'!(wf.{expected_denorm}() & 1)' in body
        assert other_denorm not in body
        assert ('RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body) == (
            not fp4 and not name.endswith('_BF16')
        )
        source_bytes = '0x3' if stochastic and not f32 and not fp4 else '0xF'
        assert f'{source_bytes}, destination_bytes' in body
        if not f32 and source_bytes == '0xF':
            bf16 = str(name.endswith('_BF16')).lower()
            assert (
                f'pk16_src_needs_narrowing(inst_.src0, a.size_bits()), {bf16}' in body
            )
        else:
            assert 'pk16_src_needs_narrowing' not in body
        assert (
            '(inst_.op_sel >> 2) & 3' in body
            if stochastic or fp4
            else 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
        )
        for arch in ('rdna4', 'cdna3', 'cdna5'):
            assert (
                gen_scaled_narrow(context(arch, name, ['dst'], sources, is_vop3=True))
                is None
            )
        assert (
            gen_scaled_narrow(
                context('cdna4', name, ['dst'], sources[:-1], is_vop3=True)
            )
            is None
        )
        assert gen_scaled_narrow(context('cdna4', name, ['dst'], sources)) is None


def test_scaled_fp6_narrow_bindings_and_gates():
    from amdisa.codegen.execute.rj_arith_float import (
        SCALED_FP6_NARROW_NAMES,
        gen_wide_scaled_narrow,
    )

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna4/vop3_exec.cpp'
    ).read_text()
    assert len(SCALED_FP6_NARROW_NAMES) == 12
    for name in SCALED_FP6_NARROW_NAMES:
        ternary = '_SR_' in name or name.endswith('_F32')
        sources = ['a', 'b', 'c'] if ternary else ['a', 'b']
        body = gen_wide_scaled_narrow(
            context('cdna4', name, ['d'], sources, is_vop3=True)
        )
        assert f'execute_wide_scaled_narrow<{str(ternary).lower()}>' in body
        expected_denorm = (
            'fp_denorm_mode_f16_f64' if name.endswith('_F16') else 'fp_denorm_mode_f32'
        )
        other_denorm = (
            'fp_denorm_mode_f32' if name.endswith('_F16') else 'fp_denorm_mode_f16_f64'
        )
        assert f'!(wf.{expected_denorm}() & 1)' in body
        assert other_denorm not in body
        assert_routes_symbol(
            generated, 'rj_internal_arith_' + name.lower() + '_w64_gfx950'
        )
        assert 'resolved_vgpr_offset' in body
        for arch in ('rdna3', 'rdna4', 'cdna3', 'cdna5'):
            assert (
                gen_wide_scaled_narrow(
                    context(arch, name, ['d'], sources, is_vop3=True)
                )
                is None
            )
        assert gen_wide_scaled_narrow(context('cdna4', name, ['d'], sources)) is None
        assert (
            gen_wide_scaled_narrow(context('cdna4', name, ['d'], [], is_vop3=True))
            is None
        )


def test_gfx1250_scaled_fp6_narrow_bindings():
    from amdisa.codegen.execute.rj_arith_float import (
        WIDE_SCALED_NARROW_GFX1250_NAMES,
        gen_wide_scaled_narrow,
    )

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna5/vop3_exec_cvt.cpp'
    ).read_text()
    assert len(WIDE_SCALED_NARROW_GFX1250_NAMES) == 30
    for name in WIDE_SCALED_NARROW_GFX1250_NAMES:
        sr = '_SR_' in name
        sources = ['a', 'b', 'c'] if sr else ['a', 'b']
        body = gen_wide_scaled_narrow(
            context('cdna5', name, ['d'], sources, is_vop3=True)
        )
        policy = ', 1' if '_PK8_FP4_' in name else ', 2' if '_PK8_' in name else ''
        assert f'execute_wide_scaled_narrow<{str(sr).lower()}, true{policy}>' in body
        assert ('RJ_INTERNAL_ARITH_FP16_OVFL' in body) == (
            '_PK8_' in name and '_FP4_' not in name
        )
        assert 'resolved_vgpr_offset(wf,' in body
        assert 'nullptr' in body
        assert_routes_symbol(
            generated, 'rj_internal_arith_' + name.lower() + '_w32_gfx1250'
        )
        for arch in ('rdna3', 'rdna4', 'cdna3', 'cdna4'):
            assert (
                gen_wide_scaled_narrow(
                    context(arch, name, ['d'], sources, is_vop3=True)
                )
                is None
            )
        assert gen_wide_scaled_narrow(context('cdna5', name, ['d'], sources)) is None
        assert (
            gen_wide_scaled_narrow(context('cdna5', name, ['d'], [], is_vop3=True))
            is None
        )


@pytest.mark.parametrize(
    'name', ['V_MIN_NUM_F32', 'V_MAX_NUM_F32', 'V_MINIMUM_F32', 'V_MAXIMUM_F32']
)
def test_gfx1250_selection_uses_numeric_only_selection(name):
    body = gen_float_binary32(context('cdna5', name, ['d'], ['a', 'b'], is_vop3=True))
    for wave in (32, 64):
        assert f'rj_internal_arith_{name.lower()}_w{wave}_gfx1250,' in body
    assert 'BinaryFpOperation' not in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
@pytest.mark.parametrize('accumulate', [False, True])
def test_older_packed_fma_uses_inherited_policy(arch, accumulate):
    from amdisa.codegen.execute.rj_arith_float import gen_packed_fma16

    cdna = arch.startswith('cdna')
    name = 'V_PK_FMAC_F16' if accumulate else 'V_PK_FMA_F16'
    encodings = (
        ['ENC_VOP2', 'ENC_VOP3']
        if accumulate and cdna
        else ['ENC_VOP2'] if accumulate else ['ENC_VOP3P']
    )
    for enc in encodings:
        body = gen_packed_fma16(
            context(
                arch,
                name,
                ['d'],
                ['a', 'b'] if accumulate else ['a', 'b', 'c'],
                enc_name=enc,
                opsel_exprs=('lo', 'hi'),
                op_sel_hi_2_expr='hi_c',
            )
        )
        suffix = '_gfx942' if accumulate and cdna else ''
        qualified = not cdna
        if qualified:
            suffix = '_gfx11'
        assert_routes_to(body, f'rj_internal_arith_{name.lower()}', suffix)
        assert ('UnsupportedOperandValue' in body) == (not qualified)
        if qualified and accumulate:
            assert 'execute_dpp_packed_fmac<false>' in body.native_dpp
            assert_routes_to(
                body.native_dpp, 'rj_internal_arith_v_pk_fmac_f16', '_gfx10'
            )
        assert 'pk16_src_needs_narrowing' in body
        assert ('execute_packed_fmac_sdwa' in body) == (
            accumulate and cdna and enc == 'ENC_VOP2'
        )
        assert ('RJ_INTERNAL_ARITH_ALU_OMOD_2' in body) == (accumulate and cdna)
        assert 'sdwa::output_modifier<' not in body
        if accumulate and cdna and enc == 'ENC_VOP2':
            assert '(inst_.src0 == amdgpu::SRC_SDWA ? sdwa_omod_ : 0u)' in body


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
@pytest.mark.parametrize(
    'name', ['V_FMA_MIX_F32', 'V_FMA_MIXLO_F16', 'V_FMA_MIXHI_F16']
)
def test_older_radeon_mixed_uses_guest_denormal_modes(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_mixed_fma

    body = gen_mixed_fma(
        context(
            arch,
            name,
            ['d'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('lo', 'hi'),
            op_sel_hi_2_expr='hi_c',
        )
    )
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}')
    assert 'UnsupportedOperandValue' not in body
    # The RDNA bridge consults the FP32 and FP16 denormal fields separately.
    destination_bytes = {
        'V_FMA_MIX_F32': '0xF',
        'V_FMA_MIXLO_F16': '0x3',
        'V_FMA_MIXHI_F16': '0xC',
    }[name]
    assert f'narrow_sources, {destination_bytes}, true, false);' in body
    assert 'RJ_INTERNAL_ARITH_MIX_F16_C' in body
    assert 'is_inline_float_src(inst_.src2)' in body


@pytest.mark.parametrize('arch', ['rdna4', 'cdna5'])
@pytest.mark.parametrize(
    'name', ['V_FMA_MIX_F32', 'V_FMA_MIXLO_F16', 'V_FMA_MIXHI_F16']
)
def test_gfx12_mixed_follows_guest_half_denormals(arch, name):
    # MI455X flushes mixed FP32 inputs and FP16 results by MODE, like RDNA4.
    from amdisa.codegen.execute.rj_arith_float import gen_mixed_fma

    body = gen_mixed_fma(
        context(
            arch,
            name,
            ['d'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('lo', 'hi'),
            op_sel_hi_2_expr='hi_c',
        )
    )
    suffix = {'rdna4': '_gfx12', 'cdna5': '_gfx1250'}[arch]
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}', suffix)
    assert body.endswith(', false, false);')
    assert 'UnsupportedOperandValue' not in body


@pytest.mark.parametrize(
    'name', ['V_MAD_MIX_F32', 'V_MAD_MIXLO_F16', 'V_MAD_MIXHI_F16']
)
def test_gfx908_mixed_fma_routes_independent_rounding_model(name):
    from amdisa.codegen.execute.rj_arith_float import gen_mixed_fma

    body = gen_mixed_fma(
        context(
            'cdna1',
            name,
            ['d'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('inst_.op_sel', 'inst_.op_sel_hi'),
            op_sel_hi_2_expr='inst_.op_sel_hi_2',
        )
    )
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}', '_gfx908')
    assert 'true, true);' in body


def test_mixed_fma_has_no_legacy_dispatch_for_any_registered_profile():
    from amdisa.__main__ import _PROFILES
    from amdisa.codegen.execute import DISPATCH
    from amdisa.codegen.execute.rj_arith_float import (
        MIXED_FMA_NAMES,
        MIXED_BF16_NAMES,
        gen_mixed_fma,
    )

    assert not any(name.startswith('mad_mix') for name in DISPATCH)
    for profile in _PROFILES:
        if profile == 'cdna':
            continue
        arch = profile.replace('.', '_')
        names = MIXED_FMA_NAMES
        if arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4'):
            names = {name.replace('FMA', 'MAD') for name in names}
        elif arch == 'cdna5':
            names = names | MIXED_BF16_NAMES
        for name in names:
            body = gen_mixed_fma(
                context(
                    arch,
                    name,
                    ['d'],
                    ['a', 'b', 'c'],
                    enc_name='ENC_VOP3P',
                    opsel_exprs=('lo', 'hi'),
                    op_sel_hi_2_expr='hi_c',
                )
            )
            assert body and 'arith::execute_mixed_' in body, (arch, name)


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_older_native_half_fma_routes_and_qualification(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma16

    for name, inputs in [
        ('V_FMA_F16', ['a', 'b', 'c']),
        ('V_FMA_LEGACY_F16', ['a', 'b', 'c']),
        ('V_FMAC_F16', ['a', 'b']),
    ]:
        if ('LEGACY' in name) != arch.startswith('cdna') and name != 'V_FMA_F16':
            continue
        body = gen_float_fma16(context(arch, name, ['d'], inputs, is_vop3=True))
        assert 'execute_float_ternary16' in body
        if not arch.startswith('cdna') and name in ('V_FMA_F16', 'V_FMAC_F16'):
            assert_routes_to(body, 'rj_internal_arith_v_fma_f16', '_gfx11')
            assert 'UnsupportedOperandValue' not in body
            continue
        assert_routes_to(body, 'rj_internal_arith_v_fma_f16')
        assert body.index('if (!wf.exec())') < body.index('const uint64_t semantics')
        assert (
            re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
            is not None
        )
        assert 'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS)' in body
        assert ('const uint32_t opsel = 0;' in body) == (
            arch in ('rdna1', 'rdna2') and name == 'V_FMAC_F16'
        )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_generated_older_native_half_fma_has_no_legacy_bypass(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    names = {'VFmaF16Vop3'}
    if arch.startswith('cdna'):
        names.add('VFmaLegacyF16Vop3')
        if arch == 'cdna1':
            names |= {'VMacF16Vop2', 'VMacF16Vop3'}
    else:
        names |= {'VFmacF16Vop2', 'VFmacF16Vop3', 'VFmamkF16Vop2', 'VFmaakF16Vop2'}
    found = set()
    for encoding in ('vop2', 'vop3'):
        source = (root / f'{encoding}_exec.cpp').read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            if match[1] not in names:
                continue
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if 'execute_modifier_impl' in match[0] and arch.startswith('rdna'):
                assert 'arith::execute_dpp_float_operands<true, true,' in body
            else:
                assert 'arith::execute_float_ternary16' in body
            assert 'fp_mode::fma_f16' not in body

            assert 'execute_v_' not in body
            found.add(match[1])
    assert found == names


def test_generated_gfx908_half_mad_has_no_legacy_bypass():
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna1'
    )
    names = {'VMadF16Vop3', 'VMadLegacyF16Vop3', 'VMadmkF16Vop2', 'VMadakF16Vop2'}
    found = set()
    for encoding in ('vop2', 'vop3'):
        source = (root / f'{encoding}_exec.cpp').read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            if match[1] not in names:
                continue
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            assert 'arith::execute_float_ternary16' in body
            assert 'rj_internal_arith_v_mad_' in body
            assert 'rj_internal_arith_v_fma_' not in body

            found.add(match[1])
    assert found == names


@pytest.mark.parametrize('encoding', ['ENC_VOP2', 'ENC_VOP3'])
def test_cdna2_half_mac_keeps_its_separate_rounding(encoding):
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma16

    body = gen_float_fma16(
        context(
            'cdna2',
            'V_MAC_F16',
            ['d'],
            ['a', 'b'],
            enc_name=encoding,
            is_vop3=encoding == 'ENC_VOP3',
        )
    )
    assert_routes_symbol(body, 'rj_internal_arith_v_mad_f16_w64_gfx90a')
    assert 'd, a, b, d, true, true' in body


def test_cdna2_half_mad_has_no_retired_evaluator():
    generated = (
        Path(__file__).resolve().parents[3] / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu'
    )
    # The production generated bindings, not just an emitter result, use the new API.
    for encoding in ('vop2', 'vop3'):
        text = (generated / f'generated/cdna2/{encoding}_exec.cpp').read_text()
        assert_routes_symbol(text, 'rj_internal_arith_v_mad_f16_w64_gfx90a')
        assert 'execute_cdna2_mad_f16' not in text
        assert 'MadVop2::Accumulate, true' not in text
    assert 'cdna2_mad_f16' not in (generated / 'shared/operand_adapters.h').read_text()


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna2', 'cdna3', 'cdna4'])
def test_host_model_float_dot_bindings(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_dot32

    for fmt in ('F16', 'BF16'):
        for accumulate in (False, True):
            name = f'V_DOT2{"C" if accumulate else ""}_F32_{fmt}'
            for encoding in (
                ('ENC_VOP2', 'ENC_VOP3') if accumulate else ('ENC_VOP3P',)
            ):
                body = gen_float_dot32(
                    context(
                        arch,
                        name,
                        ['d'],
                        ['a', 'b'] if accumulate else ['a', 'b', 'c'],
                        enc_name=encoding,
                        opsel_exprs=('low', 'high'),
                    )
                )
                if arch != 'cdna4' and fmt == 'BF16':
                    assert body is None
                    continue
                suffix = (
                    'gfx950'
                    if arch == 'cdna4'
                    else 'gfx1030' if arch == 'rdna2' else 'gfx942'
                )
                assert re.search(
                    rf'\brj_internal_arith_v_dot2_f32_{fmt.lower()}_w32_{suffix}\b',
                    body,
                )
                assert re.search(
                    rf'\brj_internal_arith_v_dot2_f32_{fmt.lower()}_w64_{suffix}\b',
                    body,
                )
                if arch == 'rdna2':
                    assert not re.search(
                        r'\brj_internal_arith_v_dot2_f32_f16_w(?:32|64)_gfx942\b', body
                    )
                assert 'const unsigned replicate_sources = 0;' in body
                if accumulate:
                    if arch == 'rdna2':
                        assert (
                            'pk16_src_needs_narrowing(inst_.src0, a.size_bits())'
                            in body
                        )
                        assert 'pk16_src_needs_narrowing(inst_.src1' not in body
                    else:
                        assert 'const unsigned narrow_sources = 0;' in body
                    if arch == 'rdna2' and encoding == 'ENC_VOP2':
                        assert 'inst_.src0 == amdgpu::SRC_DPP' in body
                        for index, source in enumerate('AB'):
                            assert f'dpp_modifiers_.negate & {1 << index}' in body
                            assert f'dpp_modifiers_.absolute & {1 << index}' in body
                            assert f'RJ_INTERNAL_ARITH_DOT_NEG_LO_{source}' in body
                            assert f'RJ_INTERNAL_ARITH_DOT_NEG_HI_{source}' in body
                    else:
                        assert 'const uint64_t modifiers = 0;' in body
                    assert ', d, ' in body
                else:
                    assert 'pk16_src_needs_narrowing' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna2'])
def test_older_float_dot_generated_routes(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    suffix = 'gfx1030' if arch == 'rdna2' else 'gfx942'
    for source in root.glob('*_exec.cpp'):
        text = source.read_text()
        for match in re.finditer(
            r'void (VDot2(?:c)?F32F16\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            text,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (text[end] == '{') - (text[end] == '}')
                end += 1
            body = text[match.end() : end - 1]
            assert_routes_symbol(
                body, f'rj_internal_arith_v_dot2_f32_f16_w32_{suffix}', match[1]
            )
            assert_routes_symbol(
                body, f'rj_internal_arith_v_dot2_f32_f16_w64_{suffix}', match[1]
            )
            assert 'arith::execute_dot2_f32' in body, match[1]

            assert 'amdgpu::execute_v_dot' not in body, match[1]
            assert 'shared/rj_arith_float_exec.h' in text, source
            checked += 1
    assert checked == (3 if arch == 'rdna2' else 4)


def test_gfx1150_bf16_inline_uses_upper_float_half():
    from amdisa.codegen.execute.rj_arith_float import gen_float_dot32

    body = gen_float_dot32(
        context(
            'rdna3_5',
            'V_DOT2_F32_BF16',
            ['d'],
            ['a', 'b', 'c'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('low', 'high'),
        )
    )
    assert 'rj_internal_arith_v_dot2_f32_bf16_w32,' in body
    assert 'dot2_src_needs_half_replication(inst_.src0)' in body
    assert 'is_inline_float_src' not in body
    assert (
        'RJ_INTERNAL_ARITH_DOT_ABS_C' in body and 'RJ_INTERNAL_ARITH_DOT_NEG_C' in body
    )


@pytest.mark.parametrize(
    'name,half,accumulate',
    [
        ('V_DOT2_F32_F16', False, False),
        ('V_DOT2_F32_BF16', False, False),
        ('V_DOT2_F16_F16', True, False),
        ('V_DOT2_BF16_BF16', True, False),
        ('V_DOT2ACC_F32_F16', False, True),
    ],
)
def test_gfx1150_float_dot_accepts_strict_replay(name, half, accumulate):
    from amdisa.codegen.execute.rj_arith_float import gen_float_dot32, gen_half_dot

    body = (gen_half_dot if half else gen_float_dot32)(
        context(
            'rdna3_5',
            name,
            ['d'],
            ['a', 'b'] if accumulate else ['a', 'b', 'c'],
            is_vop3=half,
            enc_name='ENC_VOP3' if half else 'ENC_VOP2' if accumulate else 'ENC_VOP3P',
            opsel_exprs=('low', 'high'),
        )
    )
    assert 'execute_dot2_' in body
    assert 'UnsupportedOperandValue' not in body
    assert 'if (!wf.exec())' not in body


def test_gfx1150_half_fma_and_mixed_match_rdna3_qualification():
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_fma16,
        gen_mixed_fma,
        gen_packed_fma16,
    )

    for name in ('V_FMA_MIX_F32', 'V_FMA_MIXLO_F16', 'V_FMA_MIXHI_F16'):
        body = gen_mixed_fma(
            context(
                'rdna3_5',
                name,
                ['d'],
                ['a', 'b', 'c'],
                enc_name='ENC_VOP3P',
                opsel_exprs=('lo', 'hi'),
                op_sel_hi_2_expr='hi_c',
            )
        )
        assert (
            f'rj_internal_arith_{name.lower()}_w32, rj_internal_arith_{name.lower()}_w64,'
            in body
        )
        assert 'UnsupportedOperandValue' not in body
        assert 'true, false);' in body
    for name, inputs, enc in (
        ('V_PK_FMA_F16', ['a', 'b', 'c'], 'ENC_VOP3P'),
        ('V_PK_FMAC_F16', ['a', 'b'], 'ENC_VOP2'),
    ):
        body = gen_packed_fma16(
            context(
                'rdna3_5',
                name,
                ['d'],
                inputs,
                enc_name=enc,
                opsel_exprs=('lo', 'hi'),
                op_sel_hi_2_expr='hi_c',
            )
        )
        assert_routes_to(body, f'rj_internal_arith_{name.lower()}', '_gfx11')
        assert 'UnsupportedOperandValue' not in body
        assert 'if (!wf.exec())' not in body
    for name, inputs in (('V_FMA_F16', ['a', 'b', 'c']), ('V_FMAC_F16', ['a', 'b'])):
        body = gen_float_fma16(context('rdna3_5', name, ['d'], inputs, is_vop3=True))
        assert_routes_to(body, 'rj_internal_arith_v_fma_f16', '_gfx11')
        assert 'UnsupportedOperandValue' not in body
        assert 'if (!wf.exec())' not in body


@pytest.mark.parametrize('name', ['V_ADD_F64', 'V_MUL_F64', 'V_MIN_F64', 'V_MAX_F64'])
def test_gfx1150_fp64_binary_uses_qualified_rdna3_model(name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_binary64

    body = gen_float_binary64(context('rdna3_5', name, ['d'], ['a', 'b'], is_vop3=True))
    assert_routes_to(body, 'rj_internal_arith_' + name.lower(), '')
    assert 'UnsupportedOperandValue' not in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
@pytest.mark.parametrize('op', ['TRUNC', 'CEIL', 'RNDNE', 'FLOOR'])
def test_older_half_rounding_keeps_policy_and_layout(arch, op):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    body = gen_float_unary16(context(arch, f'V_{op}_F16', ['d'], ['a'], is_vop3=True))
    rdna = arch in ('rdna1', 'rdna2')
    assert_routes_to(
        body, f'rj_internal_arith_v_{op.lower()}_f16', '' if rdna else '_gfx908'
    )
    assert ('RJ_INTERNAL_ARITH_ALU_HIGH_D' in body) == (arch not in ('rdna1', 'rdna2'))
    assert body.index('if (!wf.exec())') < body.index('arithmetic_flags()')
    assert ('RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT' in body) == (not rdna)
    assert 'execute_float_unary16' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
@pytest.mark.parametrize('name', ['V_FREXP_MANT_F16', 'V_FREXP_EXP_I16_F16'])
def test_older_half_frexp_preserves_operand_and_output_policy(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    body = gen_float_unary16(context(arch, name, ['d'], ['a'], is_vop3=True))
    assert 'execute_float_unary16' in body
    assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (arch not in ('rdna1', 'rdna2'))
    assert ('_gfx908' in body) == (
        arch.startswith('cdna') and name == 'V_FREXP_MANT_F16'
    )
    assert ('inst_.clamp' in body) == (
        arch.startswith('rdna') or name == 'V_FREXP_MANT_F16'
    )
    body = gen_float_unary16(context(arch, name, ['d'], ['a'], is_vop3=False))
    expected = (
        'execute_half_exponent_sdwa'
        if name == 'V_FREXP_EXP_I16_F16'
        else 'execute_half_unary_sdwa'
    )
    assert expected in body


@pytest.mark.parametrize('op', ['FREXP_EXP_I16'])
@pytest.mark.parametrize('vop3', [False, True])
def test_gfx1250_half_exponent_preserves_its_qualification_and_halves(op, vop3):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    body = gen_float_unary16(
        context('cdna5', f'V_{op}_F16', ['d'], ['a'], is_vop3=vop3)
    )
    assert_routes_symbol(body, f'rj_internal_arith_v_{op.lower()}_f16_w32_gfx1250')
    assert body.index('if (!wf.exec())') < body.index('arithmetic_flags()')
    assert (
        re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body) is not None
    )
    assert 'zero_extend_low=*/false' in body
    assert ('word_source' in body) == (not vop3)
    assert ('e32_packed_vgpr_operand' in body) == (not vop3)
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_A' in body
        and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
    )
    assert ('inst_.clamp' in body) == (vop3 and not op.startswith('FREXP_EXP'))


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_older_half_fract_uses_rounded_result_adapter(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    for vop3 in (False, True):
        body = gen_float_unary16(
            context(
                arch,
                'V_FRACT_F16',
                ['d'],
                ['a'],
                is_vop3=vop3,
                enc_name='ENC_VOP3' if vop3 else 'ENC_VOP1',
            )
        )
        rdna = arch in ('rdna1', 'rdna2')
        assert_routes_to(
            body, 'rj_internal_arith_v_fract_f16', '_gfx11' if rdna else '_gfx908'
        )
        if rdna and not vop3:
            assert_routes_to(body, 'rj_internal_arith_v_fract_f16', '_gfx10')
            assert 'RJ_INTERNAL_ARITH_ALU_SDWA' in body
        assert ('UnsupportedOperandValue' in body) == (not rdna)
        assert ('execute_half_unary_sdwa' in body) == (not vop3)


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4'])
def test_rdna_fract_routed_modifiers_use_original_exec_and_guest_rounding(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    gfx10 = arch in ('rdna1', 'rdna2')
    for bits in (16, 32):
        for enc in (('vop1',) if gfx10 else ('vop1', 'vop3')):
            generated = (root / f'{enc}_exec.cpp').read_text()
            name = f'VFractF{bits}{enc.upper().title()}::execute_modifier_impl'
            modifier = generated.split(name, 1)[1].split('\n}', 1)[0]
            assert f'execute_dpp_sfu<{bits}, true>' in modifier
            suffix = 'gfx1201' if arch == 'rdna4' else 'gfx11'
            for wave in (32, 64):
                assert f'rj_internal_arith_v_fract_f{bits}_w{wave}_{suffix}' in modifier
            assert 'apply_dpp' not in modifier
            assert ('SRC_SDWA' in modifier) == gfx10
            if gfx10:
                helper = (
                    'execute_half_unary_sdwa('
                    if bits == 16
                    else 'execute_float_unary_sdwa<true>('
                )
                assert helper in modifier


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_half_unary_uses_the_decoded_route(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    for name in ('FLOOR', 'FREXP_MANT', 'FRACT'):
        assert gen_float_unary16(context(arch, f'V_{name}_F16', ['d'], ['a'])) is None
        func = f'rj_internal_arith_v_{name.lower()}_f16_w' + (
            '32_gfx1250'
            if arch == 'cdna5'
            else '64_gfx950' if arch == 'cdna4' else '64_gfx942'
        )
        class_name = 'V' + ''.join(word.title() for word in name.split('_')) + 'F16'
        for encoding in ('vop1', 'vop3'):
            text = '\n'.join(p.read_text() for p in root.glob(f'{encoding}_exec*.cpp'))
            start = text.index(
                'void ' + class_name + encoding.title() + '::execute_impl('
            )
            end = text.index('\n}', start)
            assert_routes_symbol(text[start:end], func)


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_bit_packing_reuses_guest_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_bit_pack

    half = gen_bit_pack(
        context(arch, 'V_PACK_B32_F16', ['dst'], ['a', 'b'], is_vop3=True)
    )
    assert_routes_symbol(
        half, 'rj_internal_arith_v_pack_b32_f16_w64' + CONVERSION_SUFFIX[arch]
    )
    assert 'RJ_INTERNAL_ARITH_FP_IEEE_MODE' in half
    assert 'wf.fp_denorm_mode_f16_f64()' in half
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_B' in half
    byte = gen_bit_pack(
        context(arch, 'V_CVT_PK_U8_F32', ['dst'], ['a', 'b', 'c'], is_vop3=True)
    )
    assert 'wf.fp_round_mode_f32()' in byte
    assert 'RJ_INTERNAL_ARITH_ALU_ABS_A' in byte
    if arch.startswith('cdna'):
        accum = gen_bit_pack(
            context(arch, 'V_CVT_PKACCUM_U8_F32', ['dst'], ['a', 'b'], is_vop3=True)
        )
        assert_routes_symbol(accum, 'rj_internal_arith_v_cvt_pkaccum_u8_f32_w64')
        assert 'dst, a, b, dst' in accum
        assert 'fp_round_mode' not in accum


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_normalized_layout_and_sdwa_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_normalized

    cdna = arch in ('cdna1', 'cdna2')
    legacy_e32 = cdna or arch in ('rdna1', 'rdna2')
    for vop3 in (False, True):
        body = gen_normalized(
            context(arch, 'V_CVT_NORM_I16_F16', ['dst'], ['a'], is_vop3=vop3)
        )
        assert 'RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS' in body
        assert ('execute_normalized_sdwa' in body) == (legacy_e32 and not vop3)
        assert ('auto word_source' in body) == (not legacy_e32 and not vop3)
        assert_routes_to(
            body, 'rj_internal_arith_v_cvt_norm_i16_f16', CONVERSION_SUFFIX[arch]
        )
        assert '_gfx942' not in body
        for half in (False, True):
            name = 'V_CVT_PKNORM_U16_' + ('F16' if half else 'F32')
            packed = gen_normalized(
                context(arch, name, ['dst'], ['a', 'b'], is_vop3=vop3)
            )
            assert 'rj_internal_arith_v_cvt_pk_norm_u16_' in packed
            assert ('execute_float_pack' in packed) == half
            if arch in ('rdna1', 'rdna2') and vop3:
                assert 'vop3_opsel' not in body
                assert ('RJ_INTERNAL_ARITH_ALU_HIGH_D' in packed) == half


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
@pytest.mark.parametrize('name', sorted(CDNA_MATH_F32))
@pytest.mark.parametrize('vop3', [False, True])
def test_cdna_math_preserves_destination_and_status_policy(arch, name, vop3):
    body = gen_float_unary32(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
    suffix = 'gfx1250' if arch == 'cdna5' else 'gfx950' if arch == 'cdna4' else 'gfx942'
    assert_routes_symbol(body, f'rj_internal_arith_{name.lower()}_w32_{suffix}')
    if arch == 'cdna5':
        assert 'nullptr' in body
    else:
        assert_routes_symbol(body, f'rj_internal_arith_{name.lower()}_w64_{suffix}')
    assert 'guest_rounding=*/false' in body
    if arch != 'cdna5' and not vop3:
        assert 'execute_cdna_float_unary(' in body
        assert ('amdgpu::dpp::ROW_SHARE_BASE' in body) == (arch == 'cdna4')
    else:
        assert 'execute_cdna_float_unary' not in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
@pytest.mark.parametrize('name', sorted(CDNA_MATH_F64))
@pytest.mark.parametrize('vop3', [False, True])
def test_cdna_fp64_math_uses_shared_guest_policy(arch, name, vop3):
    body = gen_float_unary64(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
    suffix = (
        '_gfx1250' if arch == 'cdna5' else '_gfx950' if arch == 'cdna4' else '_gfx942'
    )
    for wave in ((32,) if arch == 'cdna5' else (32, 64)):
        assert f'rj_internal_arith_{name.lower()}_w{wave}{suffix},' in body
    assert 'arithmetic_flags()' in body
    assert ('RJ_INTERNAL_ARITH_ALU_OMOD_2' in body) == vop3
    assert ('RJ_INTERNAL_ARITH_ALU_ABS_A' in body) == vop3
    assert ('dst, src, false)' if arch == 'cdna5' else 'dst, src, true)') in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
@pytest.mark.parametrize('name', sorted(CDNA_MATH_F16))
@pytest.mark.parametrize('vop3', [False, True])
def test_cdna_half_math_binding(arch, name, vop3):
    body = gen_float_unary16(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
    suffix = 'gfx1250' if arch == 'cdna5' else 'gfx950' if arch == 'cdna4' else 'gfx942'
    assert_routes_symbol(body, f'rj_internal_arith_{name.lower()}_w32_{suffix}')
    if arch == 'cdna5':
        assert 'nullptr' in body
    else:
        assert_routes_symbol(body, f'rj_internal_arith_{name.lower()}_w64_{suffix}')
    assert 'guest_rounding=*/false' in body
    assert ('RJ_INTERNAL_ARITH_ALU_SDWA' in body) == (arch != 'cdna5' and not vop3)
    if arch != 'cdna5':
        if vop3:
            assert 'HalfUnaryWriter{true}' in body
        else:
            assert 'sdwa_half_math_writer(*this)' in body
            assert 'sdwa_omod_' in body and 'sdwa_clamp_' in body
            assert ('amdgpu::dpp::ROW_SHARE_BASE' in body) == (arch == 'cdna4')
        assert ('UnsupportedOperandValue' in body) == (arch == 'cdna4' and not vop3)


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
@pytest.mark.parametrize('name', ['V_EXP_LEGACY_F32', 'V_LOG_LEGACY_F32'])
@pytest.mark.parametrize('vop3', [False, True])
def test_cdna_legacy_math_keeps_sdwa_policy(arch, name, vop3):
    profile = Cdna4Profile() if arch == 'cdna4' else CdnaProfile()
    body = gen_float_unary32(
        context(arch, name, ['dst'], ['src'], is_vop3=vop3, profile=profile)
    )
    suffix = '_gfx950' if arch == 'cdna4' else '_gfx942'
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}', suffix)
    assert ('execute_cdna_float_unary' in body) == (not vop3)
    assert ('amdgpu::dpp::ROW_SHARE_BASE' in body) == (arch == 'cdna4' and not vop3)
    assert bool(getattr(body, 'dpp_prefix', '')) == (not vop3)
    if not vop3:
        assert (
            'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS'
            in body.dpp_prefix
        )
        assert ('dpp_selects_inactive_source' in body.dpp_prefix) == (
            not profile.dpp_bound_ctrl_applies_to_inactive_sources
        )
        if arch == 'cdna3':
            no_bc = SimpleNamespace(dpp_bound_ctrl_applies_to_inactive_sources=False)
            with_bc = SimpleNamespace(dpp_bound_ctrl_applies_to_inactive_sources=True)
            assert (
                'dpp_selects_inactive_source'
                in gen_float_unary32(
                    context(arch, name, ['dst'], ['src'], profile=no_bc)
                ).dpp_prefix
            )
            assert (
                'dpp_selects_inactive_source'
                not in gen_float_unary32(
                    context(arch, name, ['dst'], ['src'], profile=with_bc)
                ).dpp_prefix
            )
    assert (
        gen_float_unary32(context('cdna5', name, ['dst'], ['src'], is_vop3=vop3))
        is None
    )


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_trig_preop_preserves_omod_rounding(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float64_word

    body = gen_float64_word(
        context(arch, 'V_TRIG_PREOP_F64', ['dst'], ['a', 'b'], is_vop3=True)
    )
    suffix = 'gfx1250' if arch == 'cdna5' else 'gfx950' if arch == 'cdna4' else 'gfx942'
    assert_routes_symbol(body, f'rj_internal_arith_v_trig_preop_f64_w32_{suffix}')
    assert '/*preop_rounding=*/true' in body
    assert ('nullptr' in body) == (arch == 'cdna5')
    ldexp = gen_float64_word(
        context(arch, 'V_LDEXP_F64', ['dst'], ['a', 'b'], is_vop3=True)
    )
    assert '/*ldexp=*/true' in ldexp
    assert '/*preop_rounding=*/true' not in ldexp

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    filename = 'vop3_exec_misc.cpp' if arch == 'cdna5' else 'vop3_exec.cpp'
    source = (generated / filename).read_text()
    start = source.index('void VTrigPreopF64Vop3::execute_impl')
    body = source[start : source.index('\n}', start)]
    assert_routes_symbol(body, f'rj_internal_arith_v_trig_preop_f64_w32_{suffix}')
    assert '/*preop_rounding=*/true' in body


@pytest.mark.parametrize(
    'op', ['RCP', 'RSQ', 'SQRT', 'EXP', 'LOG', 'SIN', 'COS', 'TANH']
)
@pytest.mark.parametrize('vop3', [False, True])
def test_gfx1250_bf16_math_uses_wave32_api(op, vop3):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    ctx = context('cdna5', f'V_{op}_BF16', ['dst'], ['src'], is_vop3=vop3)
    body = gen_float_unary16(ctx)
    assert f'rj_internal_arith_v_{op.lower()}_bf16_w32_gfx1250, nullptr' in body
    assert '/*guest_rounding=*/false' in body
    assert ('RJ_INTERNAL_ARITH_ALU_HIGH_D' in body) == vop3
    assert ('RJ_INTERNAL_ARITH_ALU_OMOD_2' in body) == vop3


@pytest.mark.parametrize('width', [16, 32])
@pytest.mark.parametrize('vop3', [False, True])
def test_gfx1250_tanh_uses_wave32_api(width, vop3):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    handler = gen_float_unary16 if width == 16 else gen_float_unary32
    body = handler(context('cdna5', f'V_TANH_F{width}', ['dst'], ['src'], is_vop3=vop3))
    assert f'rj_internal_arith_v_tanh_f{width}_w32_gfx1250, nullptr' in body
    assert '/*guest_rounding=*/false' in body
    assert ('RJ_INTERNAL_ARITH_ALU_OMOD_2' in body) == vop3


def test_cdna_half_dispatch_does_not_mutate_shared_names():
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    original = frozenset(CDNA_MATH_F16)
    assert gen_float_unary16(context('cdna3', 'V_RCP_F16', ['d'], ['a'], is_vop3=True))
    assert frozenset(CDNA_MATH_F16) == original


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
@pytest.mark.parametrize(
    'name', ['V_PK_ADD_F16', 'V_PK_MUL_F16', 'V_PK_MIN_F16', 'V_PK_MAX_F16']
)
def test_older_packed_half_routes_inherited_model(arch, name):
    from amdisa.codegen.execute.rj_arith_float import gen_packed_binary16

    body = gen_packed_binary16(
        context(
            arch,
            name,
            ['d'],
            ['a', 'b'],
            enc_name='ENC_VOP3P',
            opsel_exprs=('low', 'high'),
        )
    )
    arithmetic = name in ('V_PK_ADD_F16', 'V_PK_MUL_F16')
    qualified = not arch.startswith('cdna')
    suffix = '_gfx942' if not qualified else '_gfx11' if arithmetic else '_gfx10'
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}', suffix)
    assert 'd, a, b, true, narrow_sources' in body
    assert ('UnsupportedOperandValue' in body) == (not qualified)
    if not qualified:
        assert body.index('if (!wf.exec())') < body.index('UnsupportedOperandValue')
    assert 'RJ_INTERNAL_ARITH_PK_HI_A_LOW' in body
    assert 'pk16_src_needs_narrowing(inst_.src1, b.size_bits())' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2'])
def test_older_cdna_half_binary_handlers_have_no_legacy_route(arch):
    from amdisa.codegen.execute.rj_arith_float import BINARY_ARITHMETIC_F16

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        assert 'shared/rj_arith_float_exec.h"' in source
        for mnemonic in BINARY_ARITHMETIC_F16:
            suffix = 'gfx942' if mnemonic == 'V_LDEXP_F16' else 'gfx908'
            assert_routes_symbol(
                source, f'rj_internal_arith_{mnemonic.lower()}_w64_{suffix}'
            )
            assert f'amdgpu::execute_{mnemonic.lower()}_{encoding}(' not in source
        if encoding == 'vop2':
            assert 'execute_float_binary16_sdwa' in source


def test_gfx1150_half_arithmetic_shares_rdna3_exact_entries():
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_binary16,
        BINARY_ARITHMETIC_F16,
    )

    for name in sorted(BINARY_ARITHMETIC_F16):
        for vop3 in (False, True):
            body = gen_float_binary16(
                context('rdna3_5', name, ['d'], ['a', 'b'], is_vop3=vop3)
            )
            if name == 'V_LDEXP_F16':
                assert_routes_to(body, 'rj_internal_arith_' + name.lower(), '')
            if name != 'V_LDEXP_F16':
                assert_routes_to(body, 'rj_internal_arith_' + name.lower(), '_gfx11')
            assert 'd, a, b, true);' in body
            assert 'execute_float_binary16_sdwa' not in body
            assert ('RJ_INTERNAL_ARITH_ALU_HIGH_D' in body) == vop3
            assert 'UnsupportedOperandValue' not in body
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/rdna3_5'
    )
    checked = 0
    for source in root.glob('vop[23]_exec.cpp'):
        text = source.read_text()
        for match in re.finditer(
            r'void (V(?:Add|Sub|Subrev|Mul|Ldexp)F16Vop[23])::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            text,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (text[end] == '{') - (text[end] == '}')
                end += 1
            body = text[match.end() : end - 1]
            if match[1].startswith('VLdexp') and 'execute_modifier_impl' in match[0]:
                assert 'arith::execute_dpp_ldexp_or_fixup<true>' in body
                assert 'apply_dpp' not in body
            elif 'execute_modifier_impl' in match[0]:
                assert (
                    'arith::execute_dpp_float_operands<true, true, false>' in body
                ), match[1]
            else:
                assert 'arith::execute_float_binary16' in body, match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            assert 'shared/rj_arith_float_exec.h' in text, source
            checked += 1
    assert checked == 20


@pytest.mark.parametrize('arch,suffix', [('rdna1', 'gfx1010'), ('rdna2', 'gfx1030')])
@pytest.mark.parametrize('vop3', [False, True])
def test_gfx10_half_arithmetic_policy_and_sdwa(arch, suffix, vop3):
    from amdisa.codegen.execute.rj_arith_float import (
        BINARY_ARITHMETIC_F16,
        gen_float_binary16,
    )

    for name in sorted(BINARY_ARITHMETIC_F16):
        body = gen_float_binary16(context(arch, name, ['d'], ['a', 'b'], is_vop3=vop3))
        model = '_gfx10' if name == 'V_LDEXP_F16' else '_gfx11'
        assert_routes_to(body, f'rj_internal_arith_{name.lower()}', model)
        assert ('execute_float_binary16_sdwa' in body) == (not vop3)
        assert 'execute_sdwa_float_binary16' not in body
        assert 'HalfBinaryOperation' not in body
        assert 'd, a, b, true);' in body
        if vop3:
            assert 'const uint32_t opsel = 0;' in body
            assert 'vop3_opsel(inst_)' not in body


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
def test_generated_gfx10_half_has_no_legacy_arithmetic_or_status(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    for encoding in ('vop2', 'vop3'):
        source = (root / f'{encoding}_exec.cpp').read_text()
        assert (
            '#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_float_exec.h"' in source
        )
        for match in re.finditer(
            r'void (V(?:Add|Sub|Subrev|Mul|Ldexp)F16Vop[23])::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            source,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            assert 'arith::execute_float_binary16' in body, match[1]
            assert 'record_gfx10_add' not in body

            assert 'HalfBinaryOperation' not in body
            checked += 1
    assert checked == 15


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_selection_routes_with_fp32_and_fp64_arithmetic_enabled(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        OLDER_SELECTION_NAMES,
        gen_float_binary64,
        gen_float_ternary_selection,
    )

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    suffix = '_gfx942' if arch.startswith('cdna') else ''
    found = set()
    for source in root.glob('vop*_exec.cpp'):
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source.read_text()
        ):
            text = source.read_text()
            end, depth = match.end(), 1
            while depth:
                depth += (text[end] == '{') - (text[end] == '}')
                end += 1
            body = text[match.end() : end - 1]
            for name in OLDER_SELECTION_NAMES:
                instruction = ''.join(
                    part.capitalize() for part in name.lower().split('_')
                )
                if not match[1].startswith(instruction + 'Vop'):
                    continue
                found.add(name)
                active_suffix = (
                    '_gfx10'
                    if not arch.startswith('cdna')
                    and name in {'V_MIN3_F32', 'V_MAX3_F32', 'V_MED3_F32'}
                    else suffix
                )
                for wave in (32, 64):
                    assert (
                        f'rj_internal_arith_{name.lower()}_w{wave}{active_suffix},'
                        in body
                    ), match[1]
                assert 'amdgpu::execute_v_' not in body, match[1]
                assert (
                    'arithmetic_flags()' in body
                    or 'arith::execute_dpp_selection<' in body
                )
    assert found == OLDER_SELECTION_NAMES
    for name in ('V_ADD_F32', 'V_MUL_F32', 'V_ADD_F64', 'V_MUL_F64'):
        emitter = gen_float_binary64 if name.endswith('F64') else gen_float_binary32
        assert emitter(context(arch, name, ['d'], ['a', 'b'], is_vop3=True)) is not None
    for name in ('V_MIN3_F32', 'V_MAX3_F32', 'V_MED3_F32'):
        body = gen_float_ternary_selection(
            context(arch, name, ['d'], ['a', 'b', 'c'], is_vop3=True)
        )
        assert 'RJ_INTERNAL_ARITH_ALU_NEG_C' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_half_selection_model_and_production_routes(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_binary16,
        gen_float_ternary_selection,
    )

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    for name in (
        'MIN',
        'MAX',
        'MIN3',
        'MAX3',
        'MED3',
        *(['MINMAX', 'MAXMIN'] if arch == 'rdna3_5' else []),
    ):
        binary = name in ('MIN', 'MAX')
        mnemonic = f'V_{name}_F16'
        emitter = gen_float_binary16 if binary else gen_float_ternary_selection
        for encoding in (('vop2', 'vop3') if binary else ('vop3',)):
            body = emitter(
                context(
                    arch,
                    mnemonic,
                    ['d'],
                    ['a', 'b'] if binary else ['a', 'b', 'c'],
                    is_vop3=encoding == 'vop3',
                )
            )
            func = f'rj_internal_arith_v_{name.lower()}_f16_w64' + (
                '_gfx942' if arch.startswith('cdna') else '' if binary else '_gfx10'
            )
            assert_routes_symbol(body, func)
            assert (
                (
                    re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
                    is not None
                )
            ) == arch.startswith('cdna')
            assert ('UnsupportedOperandValue' in body) == arch.startswith('cdna')
            source = (root / f'{encoding}_exec.cpp').read_text()
            class_name = 'V' + name.title() + 'F16' + encoding.title()
            production = source.split(f'void {class_name}::execute_impl', 1)[1].split(
                'void ', 1
            )[0]
            assert_routes_symbol(production, func)

            if binary and arch in ('rdna1', 'rdna2') and encoding == 'vop3':
                assert 'const uint32_t opsel = 0;' in body
    # Shared evaluators lose their final production callers on this migration.
    shared = (root.parent / 'shared/execute_shared.h').read_text()
    for name in ('min', 'max', 'min3', 'max3', 'med3'):
        assert f'execute_v_{name}_f16_' not in shared


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_older_selection_rejects_unqualified_strict_requests(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_binary64,
        gen_float_ternary_selection,
    )

    for name, emitter, sources in (
        ('V_MIN_F32', gen_float_binary32, ['a', 'b']),
        ('V_MIN_F64', gen_float_binary64, ['a', 'b']),
        ('V_MIN3_F32', gen_float_ternary_selection, ['a', 'b', 'c']),
    ):
        for vop3 in (True, False) if name == 'V_MIN_F32' else (True,):
            body = emitter(context(arch, name, ['d'], sources, is_vop3=vop3))
            if arch.startswith('rdna') and name == 'V_MIN3_F32':
                assert 'UnsupportedOperandValue' not in body
                assert_routes_to(body, 'rj_internal_arith_' + name.lower(), '_gfx10')
                continue
            if arch.startswith('rdna'):
                assert 'UnsupportedOperandValue' not in body
                assert_routes_to(body, 'rj_internal_arith_' + name.lower(), '')
                continue
            assert body.index('!wf.exec()') < body.index('UnsupportedOperandValue')
            assert (
                re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
                is not None
            )
            assert body.index('UnsupportedOperandValue') < body.index(
                'amdgpu::arith::execute_'
            )


@pytest.mark.parametrize(
    'arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'cdna3', 'cdna4', 'cdna5']
)
def test_legacy_half_conversion_layout_and_sdwa(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        CONVERSION16_NAMES,
        gen_conversion16,
    )

    for name in CONVERSION16_NAMES:
        output = name.split('_')[-2]
        for vop3 in (False, True):
            body = gen_conversion16(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
            assert_routes_to(
                body, 'rj_internal_arith_' + name.lower(), CONVERSION_SUFFIX[arch]
            )
            assert ('execute_conversion16_sdwa' in body) == (
                arch != 'cdna5' and not vop3
            )
            if arch != 'cdna5' and not vop3 and output != 'F32':
                assert (
                    'rj_internal_arith_'
                    + name.lower()
                    + '_w64'
                    + CONVERSION_SUFFIX[arch]
                    + ', flags'
                    in body
                )
            if arch not in ('cdna5', 'rdna1', 'rdna2') and output != 'F32':
                assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 0xC : 0xF' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_packed_rtz_routes_existing_kernels_and_sdwa(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_packed_conversion

    for vop3 in (False, True):
        body = gen_packed_conversion(
            context(arch, 'V_CVT_PKRTZ_F16_F32', ['dst'], ['a', 'b'], is_vop3=vop3)
        )
        # Check the ordinary call itself: the SDWA call can carry a different
        # suffix, so searching the whole body does not establish either route.
        ordinary = re.search(r'execute_float_pack\(wf, ([^;]+);', body)
        assert ordinary is not None
        assert_routes_to(
            ordinary.group(1),
            'rj_internal_arith_v_cvt_pk_rtz_f16_f32',
            CONVERSION_SUFFIX[arch],
        )
        sdwa = re.search(r'execute_packed_rtz_sdwa\(\*this, wf, ([^;]+);', body)
        if arch in ('rdna1', 'rdna2') and not vop3:
            assert sdwa is not None
            assert_routes_to(
                sdwa.group(1), 'rj_internal_arith_v_cvt_pk_rtz_f16_f32', '_gfx10'
            )
        else:
            assert sdwa is None
        assert 'RJ_INTERNAL_ARITH_FP16_OVFL' in body
        assert 'RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS' in body
        assert 'RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS' in body
        assert ('execute_packed_rtz_sdwa' in body) == (
            arch in ('rdna1', 'rdna2') and not vop3
        )
        if arch in ('rdna1', 'rdna2') and not vop3:
            assert (
                'execute_packed_rtz_sdwa(*this, wf, '
                'rj_internal_arith_v_cvt_pk_rtz_f16_f32_w32_gfx10, '
                'rj_internal_arith_v_cvt_pk_rtz_f16_f32_w64_gfx10,' in body
            )
        assert ('RJ_INTERNAL_ARITH_ALU_ABS_B' in body) == vop3


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2'])
def test_old_cdna_conversion_half_selectors(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        CONVERSION16_NAMES,
        gen_conversion16,
    )

    for name in CONVERSION16_NAMES:
        body = gen_conversion16(context(arch, name, ['dst'], ['src'], is_vop3=True))
        assert 'opsel = amdgpu::vop3_opsel(inst_)' in body
        if not name.startswith('V_CVT_F32_'):
            assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 0xC : 0xF' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2'])
def test_gfx9_native_fp64_and_fp32_routes_each_encoding(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_binary64,
        gen_float64_word,
    )

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    expected = {'VAddF64', 'VMulF64', 'VFmaF64', 'VLdexpF64'}
    if arch == 'cdna2':
        expected.add('VFmacF64')
    found = set()
    for source in root.glob('vop*_exec.cpp'):
        text = source.read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', text
        ):
            operation = re.sub(r'Vop[23]$', '', match[1])
            if operation not in expected:
                continue
            end, depth = match.end(), 1
            while depth:
                depth += (text[end] == '{') - (text[end] == '}')
                end += 1
            body = text[match.end() : end - 1]
            found.add(operation)
            assert 'amdgpu::execute_v_' not in body, match[1]
            if operation == 'VFmacF64':
                assert 'execute_fmac64<true>' in body
                assert 'vdst, src0,' in body
                assert 'RJ_INTERNAL_ARITH_ALU_NEG_C' not in body
            else:
                for wave in (32, 64):
                    suffix = '_gfx942' if operation == 'VLdexpF64' else '_gfx950'
                    func = (
                        'rj_internal_arith_v_'
                        + operation[1:-3].lower()
                        + f'_f64_w{wave}{suffix},'
                    )
                    assert func in body, (match[1], func)
    assert found == expected
    for name in ('V_ADD_F32', 'V_MUL_F32'):
        assert (
            gen_float_binary32(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
            is not None
        )
    for name in ('V_ADD_F64', 'V_MUL_F64'):
        assert gen_float_binary64(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
    body = gen_float64_word(
        context(arch, 'V_LDEXP_F64', ['d'], ['a', 'exponent'], is_vop3=True)
    )
    assert 'RJ_INTERNAL_ARITH_ALU_ABS_B' not in body
    assert 'RJ_INTERNAL_ARITH_ALU_NEG_B' not in body
    assert '/*ldexp=*/true' in body


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
def test_older_radeon_fp64_routes_and_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float64_word

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    source = (root / 'vop3_exec.cpp').read_text()
    expected = {
        'VAddF64': 'add',
        'VMulF64': 'mul',
        'VFmaF64': 'fma',
        'VLdexpF64': 'ldexp',
    }
    found = set()
    for match in re.finditer(
        r'void (\w+)Vop3::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
    ):
        if match[1] not in expected:
            continue
        found.add(match[1])
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        body = source[match.end() : end - 1]
        suffix = (
            '_gfx10'
            if match[1] == 'VLdexpF64'
            else '_gfx1010' if arch == 'rdna1' and match[1] == 'VFmaF64' else '_gfx10'
        )
        for wave in (32, 64):
            assert (
                f'rj_internal_arith_v_{expected[match[1]]}_f64_w{wave}{suffix},' in body
            )
        if match[1] in ('VAddF64', 'VMulF64', 'VFmaF64'):
            assert 'UnsupportedOperandValue' not in body
        assert 'arithmetic_flags()' in body
        assert 'amdgpu::execute_v_' not in body
    assert found == expected.keys()
    for name in ('V_ADD_F32', 'V_MUL_F32'):
        assert (
            gen_float_binary32(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
            is not None
        )
    for name in ('V_LDEXP_F64', 'V_TRIG_PREOP_F64'):
        body = gen_float64_word(
            context(arch, name, ['d'], ['a', 'exponent'], is_vop3=True)
        )
        if name == 'V_TRIG_PREOP_F64':
            policy = 'legacy_numeric' if arch in ('rdna1', 'rdna2') else 'true'
            assert f'/*preop_rounding=*/{policy}' in body
        else:
            assert 'RJ_INTERNAL_ARITH_ALU_ABS_B' not in body
            assert 'RJ_INTERNAL_ARITH_ALU_NEG_B' not in body
            assert '/*ldexp=*/true' in body


@pytest.mark.parametrize(
    'arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2']
)
def test_remaining_integral_f64_keeps_legacy_nan_and_architecture_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary64

    for op in ('TRUNC', 'CEIL', 'RNDNE', 'FLOOR'):
        for vop3 in (False, True):
            body = gen_float_unary64(
                context(arch, f'V_{op}_F64', ['dst'], ['src'], is_vop3=vop3)
            )
            suffix = {
                'cdna1': '_gfx908',
                'cdna2': '_gfx908',
                'cdna3': '_gfx942',
                'cdna4': '_gfx950',
                'cdna5': '_gfx1250',
            }.get(arch, '')
            assert_routes_to(body, f'rj_internal_arith_v_{op.lower()}_f64', suffix)
            assert ('inst_.omod' in body) == vop3
            assert 'wf.cu().arithmetic_flags()' in body


@pytest.mark.parametrize(
    'arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2']
)
def test_inherited_exponents_preserve_integer_output_and_qualification(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_unary32,
        gen_float_unary64,
    )

    for bits, generate in [(32, gen_float_unary32), (64, gen_float_unary64)]:
        for vop3 in (False, True):
            body = generate(
                context(
                    arch, f'V_FREXP_EXP_I32_F{bits}', ['dst'], ['src'], is_vop3=vop3
                )
            )
            suffix = '_gfx1250' if arch == 'cdna5' else ''
            qualified = arch.startswith('rdna')
            if qualified:
                suffix = '_gfx10'
            assert_routes_symbol(
                body, f'rj_internal_arith_v_frexp_exp_i32_f{bits}_w32{suffix}'
            )
            assert (
                'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS' in body
            ) == (not qualified)
            assert (
                (
                    re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
                    is not None
                )
            ) == (not qualified and (arch != 'cdna4' or (bits == 32 and not vop3)))
            assert ('UnsupportedOperandValue' in body) == (not qualified)
            assert ('inst_.omod' in body) == (qualified and vop3)
            assert ('inst_.clamp' in body) == (qualified and vop3)
            assert ('execute_exponent_sdwa' in body) == (bits == 32 and not vop3)
            assert ('sdwa_float_modifiers(*this)' in body) == (
                qualified and bits == 32 and not vop3
            )
            if bits == 64:
                assert 'execute_float_unary64' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_remaining_integral_f32_uses_legacy_nan_policy(arch):
    for op in ('TRUNC', 'CEIL', 'RNDNE', 'FLOOR'):
        for vop3 in (False, True):
            body = gen_float_unary32(
                context(arch, f'V_{op}_F32', ['dst'], ['src'], is_vop3=vop3)
            )
            suffix = 'gfx12' if arch == 'cdna5' else 'gfx908'
            if arch in ('rdna1', 'rdna2'):
                assert_routes_symbol(body, f'rj_internal_arith_v_{op.lower()}_f32_w32')
                assert ('_gfx908' in body) == (not vop3)
            else:
                assert_routes_symbol(
                    body, f'rj_internal_arith_v_{op.lower()}_f32_w32_{suffix}'
                )
            assert '/*guest_rounding=*/true' in body
            assert ('execute_float_round_sdwa' in body) != vop3
            assert ('inst_.omod' in body) == vop3


@pytest.mark.parametrize(
    'arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2']
)
def test_inherited_mantissas_use_legacy_nan_and_guest_output_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_unary32,
        gen_float_unary64,
    )

    for bits, generate in [(32, gen_float_unary32), (64, gen_float_unary64)]:
        # CDNA FP32 production dispatch selects gen_cdna_integral_unary first.
        if bits == 32 and arch in ('cdna3', 'cdna4', 'cdna5'):
            continue
        for vop3 in (False, True):
            body = generate(
                context(arch, f'V_FREXP_MANT_F{bits}', ['dst'], ['src'], is_vop3=vop3)
            )
            suffix = (
                '_gfx1250'
                if arch == 'cdna5'
                else (
                    CONVERSION_SUFFIX[arch]
                    if bits == 64 and arch in ('cdna3', 'cdna4')
                    else '_gfx908'
                )
            )
            if arch.startswith('rdna'):
                suffix = '_gfx10'
            assert_routes_symbol(
                body, f'rj_internal_arith_v_frexp_mant_f{bits}_w32{suffix}'
            )
            assert ('execute_float_unary_sdwa' in body) == (bits == 32 and not vop3)
            if arch == 'cdna5':
                assert (
                    re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
                    is not None
                )
            if vop3:
                assert 'inst_.omod' in body and 'inst_.clamp' in body


@pytest.mark.parametrize(
    'arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2']
)
def test_inherited_fract_preserves_guest_rounding_and_legacy_output_policy(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        gen_float_unary32,
        gen_float_unary64,
    )

    for bits, generate in [(32, gen_float_unary32), (64, gen_float_unary64)]:
        # CDNA FP32 production dispatch selects gen_cdna_integral_unary first.
        if bits == 32 and arch in ('cdna3', 'cdna4', 'cdna5'):
            continue
        for vop3 in (False, True):
            body = generate(
                context(
                    arch,
                    f'V_FRACT_F{bits}',
                    ['dst'],
                    ['src'],
                    is_vop3=vop3,
                    enc_name='ENC_VOP3' if vop3 else 'ENC_VOP1',
                )
            )
            suffix = (
                '_gfx12'
                if arch == 'cdna5'
                else (
                    CONVERSION_SUFFIX[arch]
                    if bits == 64 and arch in ('cdna3', 'cdna4')
                    else '_gfx908'
                )
            )
            if bits == 64 and arch in ('rdna1', 'rdna2', 'cdna5'):
                suffix = '_gfx1250' if arch == 'cdna5' else '_gfx10'
            if arch in ('rdna1', 'rdna2') and bits == 32:
                assert_routes_to(body, 'rj_internal_arith_v_fract_f32', '_gfx11')
                if not vop3:
                    assert_routes_to(body, 'rj_internal_arith_v_fract_f32', '_gfx10')
            else:
                assert_routes_symbol(
                    body, f'rj_internal_arith_v_fract_f{bits}_w32{suffix}'
                )
            assert ('execute_float_unary_sdwa' in body) == (bits == 32 and not vop3)
            if bits == 32:
                assert '/*guest_rounding=*/true' in body
            if arch == 'cdna5':
                assert (
                    re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
                    is not None
                )
            if vop3:
                assert 'inst_.omod' in body and 'inst_.clamp' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_older_ldexp32_binding(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_older_ldexp32

    body = gen_older_ldexp32(
        context(arch, 'V_LDEXP_F32', ['dst'], ['a', 'b'], is_vop3=True)
    )
    suffix = '_gfx10' if arch.startswith('rdna') else '_gfx942'
    assert_routes_to(body, 'rj_internal_arith_v_ldexp_f32', suffix)
    assert 'RJ_INTERNAL_ARITH_ALU_ABS_B' not in body
    assert 'RJ_INTERNAL_ARITH_ALU_NEG_B' not in body
    assert '/*rdna3=*/true' in body
    assert gen_older_ldexp32(context(arch, 'V_LDEXP_F32', ['dst'], ['a', 'b'])) is None


@pytest.mark.parametrize(
    'name',
    [
        'V_ADD_F32',
        'V_SUB_F32',
        'V_SUBREV_F32',
        'V_MUL_F32',
        'V_FMA_F32',
        'V_FMAC_F32',
        'V_FMAMK_F32',
        'V_FMAAK_F32',
    ],
)
def test_gfx1150_native_fp32_method_routes(name):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/rdna3_5'
    )
    fused = name.startswith(('V_FMA', 'V_FMAC'))
    literal = name in ('V_FMAMK_F32', 'V_FMAAK_F32')
    encodings = (
        ('vop2',) if literal else ('vop3',) if name == 'V_FMA_F32' else ('vop2', 'vop3')
    )
    for encoding in encodings:
        source = (root / (encoding + '_exec.cpp')).read_text()
        cls = ''.join(word.title() for word in (name + '_' + encoding).split('_'))
        methods = re.findall(
            r'void ' + cls + r'::execute(?:_modifier)?_impl\([^)]*\)\s*\{(.*?)\n}',
            source,
            re.S,
        )
        assert len(methods) == (1 if literal else 2)
        for body in methods:
            func = 'v_fma_f32' if fused else name.lower()
            if 'execute_dpp_binary_f32' in body:
                assert name in ('V_ADD_F32', 'V_SUB_F32', 'V_SUBREV_F32', 'V_MUL_F32')
                assert_routes_to(body, f'rj_internal_arith_{func}', '_gfx10')
                continue
            if 'execute_dpp_float_operands<false, true,' in body:
                assert fused and not literal
                assert_routes_to(body, f'rj_internal_arith_{func}', '_gfx10')
                continue
            if not fused:
                assert_routes_to(body, f'rj_internal_arith_{func}', '_gfx10')
                assert 'arith::execute_float_binary32' in body
                continue
            if literal:
                assert_routes_to(body, f'rj_internal_arith_{func}', '_gfx10')
                continue
            assert_routes_to(body, f'rj_internal_arith_{func}', '')
            assert '_gfx1150' not in body
            assert 'wf.cu().arithmetic_flags()' in body
            if fused:
                invoke = body.split('amdgpu::arith::execute_float_fma32<', 1)[1]
                assert invoke.split(';', 1)[0].rstrip().endswith('true)')
            assert 'amdgpu::execute_v_' not in body
            assert 'try_execute_' not in body
            assert 'arithmetic_flags<' not in body


@pytest.mark.parametrize('arch,count', [('cdna1', 6), ('cdna2', 6), ('rdna1', 8)])
def test_older_mad_bindings_keep_each_form_and_wave(arch, count):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for m in re.finditer(
            r'void (V(?:Mac(?:Legacy)?|Mad(?:Legacy|mk|ak)?)F32Vop[23])::execute_impl\([^)]*\)\s*\{',
            source,
        ):
            end, depth = m.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[m.end() : end - 1]
            body = re.sub(r'\s+', ' ', body)
            func = (
                'rj_internal_arith_v_mad'
                + ('_legacy' if 'Legacy' in m[1] else '')
                + '_f32'
            )
            suffix = '_gfx1010' if arch == 'rdna1' else ''
            for wave in (32, 64):
                assert re.search(rf'\b{func}_w{wave}{suffix}\b', body), m[1]
            assert 'execute_float_fma32<false>(' in body
            assert 'try_execute_' not in body
            if 'Madmk' in m[1]:
                assert 'vdst, src0, simm32, vsrc1' in body
            elif 'Madak' in m[1]:
                assert 'vdst, src0, vsrc1, simm32' in body
            elif 'Mac' in m[1]:
                assert ('src1, vdst' if encoding == 'vop3' else 'vsrc1, vdst') in body
                assert 'RJ_INTERNAL_ARITH_ALU_NEG_C' not in body
            checked += 1
    assert checked == count


@pytest.mark.parametrize('arch', ['cdna2', 'cdna3', 'cdna4', 'rdna1', 'rdna2'])
def test_older_binary_fp32_routes(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    expected = {
        op + encoding
        for op in ('VAddF32', 'VSubF32', 'VSubrevF32', 'VMulF32')
        for encoding in ('Vop2', 'Vop3')
    }
    found = set()
    for encoding in ('vop2', 'vop3'):
        text = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', text
        ):
            if match[1] not in expected:
                continue
            end, depth = match.end(), 1
            while depth:
                depth += (text[end] == '{') - (text[end] == '}')
                end += 1
            body = ' '.join(text[match.end() : end - 1].split())
            found.add(match[1])
            op = re.sub(r'Vop[23]$', '', match[1])[1:-3].lower()
            for wave in (32, 64):
                func = f'rj_internal_arith_v_{op}_f32_w{wave}'
                if arch in ('rdna1', 'rdna2'):
                    assert func + '_gfx10,' in body
                else:
                    assert func + ',' in body
            assert 'arithmetic_flags()' in body
            assert 'amdgpu::execute_v_' not in body
            assert '/*rdna3=*/true' in body
            assert (
                re.search(r'execute_sdwa_binary32\(\s*\*this, wf', body) is not None
            ) == (encoding == 'vop2')
            if encoding == 'vop3':
                for operand in 'AB':
                    assert 'RJ_INTERNAL_ARITH_ALU_ABS_' + operand in body
                    assert 'RJ_INTERNAL_ARITH_ALU_NEG_' + operand in body
                assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in body
                assert 'RJ_INTERNAL_ARITH_ALU_OMOD_2' in body
    assert found == expected
    assert (
        gen_float_binary32(
            context(arch, 'V_LDEXP_F32', ['d'], ['a', 'exponent'], is_vop3=True)
        )
        is not None
    ) == (arch in ('cdna3', 'cdna4'))


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_older_legacy_multiply_bindings(arch):
    name = 'V_MUL_LEGACY_F32'
    for vop3 in ([True] if arch == 'cdna2' else [False, True]):
        body = gen_float_binary32(
            context(
                arch,
                name,
                ['dst'],
                ['a', 'b'],
                is_vop3=vop3,
                enc_name='ENC_VOP3' if vop3 else 'ENC_VOP2',
            )
        )
        assert 'execute_legacy_multiply32' in body
        if arch.startswith('rdna'):
            assert_routes_to(body, 'rj_internal_arith_v_mul_dx9_zero_f32', '_gfx11')
        else:
            assert_routes_to(body, 'rj_internal_arith_v_mul_legacy_f32')


def test_gfx1150_generated_migrated_arithmetic_uses_unsuffixed_rdna3():
    """Check the emitted RDNA 3.5 arithmetic calls, including the DX9 status entry."""
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/rdna3_5'
    )
    for encoding, instruction in (
        ('vop2', 'V_ADD_F32'),
        ('vop2', 'V_MUL_F32'),
        ('vop3', 'V_FMA_F32'),
        ('vop3', 'V_FMA_F64'),
        ('vop3', 'V_ADD_F64'),
        ('vop3', 'V_MIN_F64'),
        ('vop1', 'V_RCP_F32'),
        ('vop1', 'V_FLOOR_F32'),
        ('vop3', 'V_LDEXP_F16'),
        ('vop3', 'V_DIV_FIXUP_F16'),
    ):
        source = (root / f'{encoding}_exec.cpp').read_text()
        cls = ''.join(
            word.title() for word in (instruction + '_' + encoding).split('_')
        )
        body = source.split(f'void {cls}::execute_impl', 1)[1].split('\n}', 1)[0]
        suffix = '_gfx10' if instruction in ('V_ADD_F32', 'V_MUL_F32') else ''
        assert_routes_to(body, 'rj_internal_arith_' + instruction.lower(), suffix)
        assert 'UnsupportedOperandValue' not in body
    # Spot-check V_MUL_DX9_ZERO_F32 routes off legacy multiply onto the reporting DX9 entry.
    for vop3 in (False, True):
        body = gen_float_binary32(
            context('rdna3_5', 'V_MUL_DX9_ZERO_F32', ['dst'], ['a', 'b'], is_vop3=vop3)
        )
        assert_routes_to(body, 'rj_internal_arith_v_mul_dx9_zero_f32', '_gfx11')
        assert 'execute_float_binary32' in body
        assert 'execute_legacy_multiply32' not in body


@pytest.mark.parametrize(
    'name', ['V_ADD_F32', 'V_SUB_F32', 'V_SUBREV_F32', 'V_MUL_F32']
)
def test_gfx908_binary32_methods_forward_policy_and_scaling(name):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna1'
    )
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        cls = ''.join(word.title() for word in (name + '_' + encoding).split('_'))
        methods = re.findall(
            r'void ' + cls + r'::execute(?:_modifier)?_impl\([^)]*\)\s*\{(.*?)\n}',
            source,
            re.S,
        )
        assert len(methods) == (2 if encoding == 'vop2' else 1)
        for body in methods:
            suffix = '_gfx908' if name in ('V_ADD_F32', 'V_MUL_F32') else ''
            for wave in (32, 64):
                assert f'rj_internal_arith_{name.lower()}_w{wave}{suffix},' in body
            assert 'wf.cu().arithmetic_flags()' in body
            assert 'classify_binary_f32' not in body
            assert 'amdgpu::execute_v_' not in body
            assert 'try_execute_' not in body


def test_rdna2_ordinary_fma_uses_arithmetic_library():
    from amdisa.codegen.execute.rj_arith_float import gen_float_fma32

    for name, sources, vop3 in (
        ('V_FMA_F32', ['a', 'b', 'c'], True),
        ('V_FMAC_F32', ['a', 'b'], False),
        ('V_FMAC_F32', ['a', 'b'], True),
        ('V_FMAMK_F32', ['a', 'b', 'c'], False),
        ('V_FMAAK_F32', ['a', 'b', 'c'], False),
    ):
        assert (
            gen_float_fma32(context('rdna2', name, ['d'], sources, is_vop3=vop3))
            is not None
        )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_older_native_fma_bindings(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    expected = {'VFmaF32Vop3', 'VFmacF32Vop2', 'VFmacF32Vop3'}
    if arch.startswith('rdna'):
        expected |= {'VFmamkF32Vop2', 'VFmaakF32Vop2'}
    found = set()
    for encoding in ('vop2', 'vop3'):
        source = (root / (encoding + '_exec.cpp')).read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            if match[1] not in expected:
                continue
            found.add(match[1])
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = ' '.join(source[match.end() : end - 1].split())
            for wave in (32, 64):
                qualified = arch.startswith('rdna')
                symbol = f'rj_internal_arith_v_fma_f32_w{wave}'
                assert symbol + ('_gfx10' if qualified else ',') in body
                if qualified and match[1] == 'VFmacF32Vop2':
                    if 'execute_modifier_impl' in match[0]:
                        assert 'execute_dpp_float_operands<false, true, true>' in body
                    else:
                        assert 'UnsupportedOperandValue' in body
            assert 'arith::execute_' in body
            assert 'amdgpu::execute_v_' not in body
            assert 'ScopedEnvironment' not in body
            if 'Fmac' in match[1]:
                assert 'RJ_INTERNAL_ARITH_ALU_NEG_C' not in body
                assert (
                    'vdst, src0, '
                    + ('vsrc1' if encoding == 'vop2' else 'src1')
                    + ', vdst'
                    in body
                )
            if match[1] == 'VFmaF32Vop3':
                for operand in 'ABC':
                    assert 'RJ_INTERNAL_ARITH_ALU_NEG_' + operand in body
                    assert 'RJ_INTERNAL_ARITH_ALU_ABS_' + operand in body
                assert 'RJ_INTERNAL_ARITH_ALU_OMOD_2' in body
                assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in body
            if 'Fmamk' in match[1]:
                assert 'vdst, src0, simm32, vsrc1,' in body
            if 'Fmaak' in match[1]:
                assert 'vdst, src0, vsrc1, simm32,' in body
    assert found == expected
    # The combined migrations also enable ordinary binary arithmetic.
    for name in ('V_ADD_F32', 'V_MUL_F32'):
        assert (
            gen_float_binary32(context(arch, name, ['d'], ['a', 'b'], is_vop3=True))
            is not None
        )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2'])
def test_older_fp32_fma_and_mad_reject_active_unqualified_strict_modes(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_mad32

    cases = [(gen_float_fma32, 'V_FMA_F32'), (gen_float_mad32, 'V_MAD_F32')]
    for generate, name in cases:
        body = generate(
            context(
                arch,
                name,
                ['vdst'],
                ['src0', 'src1', 'src2'],
                is_vop3=True,
            )
        )
        assert body.index('if (!wf.exec())') < body.index('const uint64_t semantics')
        assert (
            re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body)
            is not None
        )
        assert 'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS)' in body
        assert 'UnsupportedOperandValue' in body


@pytest.mark.parametrize(
    'name,vop3,expected_stem',
    [
        ('V_MAC_F32', False, 'rj_internal_arith_v_mad_f32'),
        ('V_MAC_F32', True, 'rj_internal_arith_v_mad_f32'),
        ('V_MAC_LEGACY_F32', False, 'rj_internal_arith_v_mad_legacy_f32'),
        ('V_MAC_LEGACY_F32', True, 'rj_internal_arith_v_mad_legacy_f32'),
        ('V_MAD_F32', True, 'rj_internal_arith_v_mad_f32'),
        ('V_MAD_LEGACY_F32', True, 'rj_internal_arith_v_mad_legacy_f32'),
        ('V_MADAK_F32', False, 'rj_internal_arith_v_mad_f32'),
        ('V_MADMK_F32', False, 'rj_internal_arith_v_mad_f32'),
    ],
)
def test_rdna1_fp32_mac_mad_routes_to_gfx1010_without_unqualified_guard(
    name, vop3, expected_stem
):
    import re
    from amdisa.codegen.execute.rj_arith_float import gen_float_mad32

    src = ['src0', 'src1', 'src2'] if vop3 else ['src0', 'vsrc1']
    body = gen_float_mad32(context('rdna1', name, ['vdst'], src, is_vop3=vop3))
    if name == 'V_MAC_F32' and not vop3:
        assert 'execute_dpp_float_operands<false, true, true>' in body.native_dpp
        assert 'true, vdst, src0, vsrc1, vdst' in body.native_dpp
    else:
        assert not body.native_dpp
    assert body is not None
    assert re.search(rf'\b{expected_stem}_w32_gfx1010\b', body)
    assert re.search(rf'\b{expected_stem}_w64_gfx1010\b', body)
    assert not re.search(rf'\b{expected_stem}_w32\b', body)
    assert not re.search(rf'\b{expected_stem}_w64\b', body)
    assert 'UnsupportedOperandValue' not in body

    for cdna in ('cdna1', 'cdna2'):
        cdna_body = gen_float_mad32(context(cdna, name, ['vdst'], src, is_vop3=vop3))
        assert cdna_body is not None
        assert re.search(rf'\b{expected_stem}_w32\b', cdna_body)
        assert re.search(rf'\b{expected_stem}_w64\b', cdna_body)
        assert '_gfx1010' not in cdna_body
        assert 'UnsupportedOperandValue' in cdna_body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
@pytest.mark.parametrize('name', ['V_EXP_F32', 'V_LOG_F32', 'V_SIN_F32', 'V_COS_F32'])
@pytest.mark.parametrize('vop3', [False, True])
def test_older_special_math_reuses_existing_policy(arch, name, vop3):
    body = gen_float_unary32(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
    suffix = '_gfx10' if arch.startswith('rdna') else '_gfx908'
    assert_routes_to(body, 'rj_internal_arith_' + name.lower(), suffix)
    assert 'guest_rounding=*/false' in body
    assert ('UnsupportedOperandValue' in body) == (arch in ('cdna1', 'cdna2'))
    if not vop3:
        assert 'execute_cdna_float_unary(' in body
    else:
        assert 'execute_cdna_float_unary' not in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_older_trig_preop_reuses_legacy_table_alongside_ldexp(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float64_word

    body = gen_float64_word(
        context(arch, 'V_TRIG_PREOP_F64', ['dst'], ['src', 'selector'], is_vop3=True)
    )
    assert_routes_to(body, 'rj_internal_arith_v_trig_preop_f64', '_gfx908')
    if arch in ('rdna1', 'rdna2'):
        assert_routes_to(body, 'rj_internal_arith_v_trig_preop_f64')
        assert '/*preop_rounding=*/legacy_numeric' in body
    else:
        assert '/*preop_rounding=*/true' in body
    assert 'true, /*ldexp=*/false' in body
    # Integer-exponent scaling is already supplied by the merged FP64 arithmetic owner.
    assert (
        gen_float64_word(
            context(arch, 'V_LDEXP_F64', ['dst'], ['src', 'exponent'], is_vop3=True)
        )
        is not None
    )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2'])
@pytest.mark.parametrize('name', ['V_EXP_LEGACY_F32', 'V_LOG_LEGACY_F32'])
@pytest.mark.parametrize('vop3', [False, True])
def test_older_legacy_exp_log_reuses_the_ordinary_math_model(arch, name, vop3):
    body = gen_float_unary32(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
    for wave in (32, 64):
        assert f'rj_internal_arith_{name.lower()}_w{wave}_gfx908,' in body
    assert ('execute_cdna_float_unary(' in body) == (not vop3)


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
def test_older_native_f64_reuses_raw_host_model(arch):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary64

    for operation in ('RCP', 'RSQ', 'SQRT'):
        for vop3 in (False, True):
            body = gen_float_unary64(
                context(arch, f'V_{operation}_F64', ['dst'], ['src'], is_vop3=vop3)
            )
            for width in (32, 64):
                native = f'rj_internal_arith_v_{operation.lower()}_f64_w{width}'
                assert_routes_symbol(body, native + '_gfx908')
                if arch.startswith('rdna'):
                    assert f'legacy_numeric ? {native}_gfx908 : {native}' in body
                    assert 'policy == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE' in body
            assert 'execute_float_unary64' in body
            if vop3:
                assert 'inst_.omod' in body and 'inst_.clamp' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
@pytest.mark.parametrize(
    'name', ['V_RCP_F32', 'V_RCP_IFLAG_F32', 'V_RSQ_F32', 'V_SQRT_F32']
)
@pytest.mark.parametrize('vop3', [False, True])
def test_older_root_architecture_routes(arch, name, vop3):
    body = gen_float_unary32(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
    suffix = '_gfx10' if arch.startswith('rdna') else '_gfx908'
    assert_routes_to(body, 'rj_internal_arith_' + name.lower(), suffix)
    assert 'guest_rounding=*/false' in body
    assert ('UnsupportedOperandValue' in body) == (arch in ('cdna1', 'cdna2'))
    if not vop3:
        assert 'execute_cdna_float_unary(' in body
    else:
        assert 'execute_cdna_float_unary' not in body


@pytest.mark.parametrize('vop3', [False, True])
@pytest.mark.parametrize('op', ['RCP', 'RSQ', 'SQRT', 'EXP', 'LOG'])
def test_gfx1250_half_roots_keep_qualification_and_true16_layout(vop3, op):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    body = gen_float_unary16(
        context('cdna5', f'V_{op}_F16', ['d'], ['a'], is_vop3=vop3)
    )
    assert_routes_symbol(body, f'rj_internal_arith_v_{op.lower()}_f16_w32_gfx1250')
    assert 'nullptr' in body
    assert body.index('if (!wf.exec())') < body.index('arithmetic_flags()')
    assert 'guest_rounding=*/false' in body
    if vop3:
        assert (
            'RJ_INTERNAL_ARITH_ALU_HIGH_A' in body
            and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
        )
    else:
        # Native E32 operands retain half selection in their operand views.
        assert 'd, a,' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
@pytest.mark.parametrize('op', ['RCP', 'RSQ', 'SQRT', 'EXP', 'LOG'])
def test_older_half_roots_use_fixed_rounding_and_staged_sdwa(arch, op):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    for vop3 in (False, True):
        body = gen_float_unary16(
            context(arch, f'V_{op}_F16', ['d'], ['a'], is_vop3=vop3)
        )
        rdna = arch.startswith('rdna')
        suffix = '_gfx10' if rdna else '_gfx908'
        assert_routes_symbol(body, f'rj_internal_arith_v_{op.lower()}_f16_w32{suffix}')
        assert '/*guest_rounding=*/false' in body
        assert ('execute_half_unary_sdwa' in body) == (not vop3)
        assert (
            bool(re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body))
            != rdna
        )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2'])
@pytest.mark.parametrize('op', ['SIN', 'COS'])
def test_older_half_trig_inherits_policy_and_staged_sdwa(arch, op):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    for vop3 in (False, True):
        body = gen_float_unary16(
            context(arch, f'V_{op}_F16', ['d'], ['a'], is_vop3=vop3)
        )
        rdna = arch.startswith('rdna')
        suffix = '_gfx10' if rdna else '_gfx908'
        assert_routes_symbol(body, f'rj_internal_arith_v_{op.lower()}_f16_w32{suffix}')
        assert '/*guest_rounding=*/false' in body
        assert ('execute_half_unary_sdwa' in body) == (not vop3)
        assert (
            bool(re.search(r'\bRJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT\b', body))
            != rdna
        )


@pytest.mark.parametrize('vop3', [False, True])
@pytest.mark.parametrize('op', ['SIN', 'COS'])
def test_gfx1250_half_trig_keeps_qualification_and_true16_layout(vop3, op):
    from amdisa.codegen.execute.rj_arith_float import gen_float_unary16

    body = gen_float_unary16(
        context('cdna5', f'V_{op}_F16', ['d'], ['a'], is_vop3=vop3)
    )
    assert_routes_symbol(body, f'rj_internal_arith_v_{op.lower()}_f16_w32_gfx1250')
    assert 'nullptr' in body
    assert body.index('if (!wf.exec())') < body.index('arithmetic_flags()')
    assert 'guest_rounding=*/false' in body
    if vop3:
        assert (
            'RJ_INTERNAL_ARITH_ALU_HIGH_A' in body
            and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
        )
    else:
        # E32 operands carry their native half selection into the shared adapter.
        assert 'd, a,' in body


@pytest.mark.parametrize('arch', ['rdna3_5'])
@pytest.mark.parametrize('name', ['V_RCP_IFLAG_F32', 'V_SQRT_F32'])
@pytest.mark.parametrize('vop3', [False, True])
def test_rdna35_root_mode3_reaches_arithmetic(arch, name, vop3):
    body = gen_float_unary32(context(arch, name, ['dst'], ['src'], is_vop3=vop3))
    assert_routes_to(body, 'rj_internal_arith_' + name.lower(), '')
    assert 'RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT' not in body
    # Mode 3 reaches the gfx1100 status model; neither body refuses it.
    assert 'UnsupportedOperandValue' not in body
    encoding = 'vop3' if vop3 else 'vop1'
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    source = (root / arch / f'{encoding}_exec.cpp').read_text()
    cls = ''.join(word.title() for word in (name + '_' + encoding).split('_'))
    execute = source.split(f'void {cls}::execute_impl', 1)[1].split('\n}', 1)[0]
    assert 'UnsupportedOperandValue' not in execute


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4'])
def test_rdna_conversion_routes_pass_original_operands(arch):
    from amdisa.codegen.execute.rj_arith_float import (
        CONVERSION16_NAMES,
        CONVERSION32_NAMES,
        gen_conversion16,
        gen_conversion32,
        gen_normalized,
        gen_packed_conversion,
        gen_byte_nibble_conversion,
    )

    modern = arch in ('rdna3', 'rdna3_5', 'rdna4')
    cases = [(gen_conversion16, name, ['a']) for name in CONVERSION16_NAMES]
    cases += [(gen_conversion32, name, ['a']) for name in CONVERSION32_NAMES]
    cases += [
        (gen_normalized, 'V_CVT_NORM_I16_F16', ['a']),
        (gen_packed_conversion, 'V_CVT_PK_RTZ_F16_F32', ['a', 'b']),
        (gen_byte_nibble_conversion, 'V_CVT_F32_UBYTE2', ['a']),
    ]
    for vop3 in ([False, True] if modern else [False]):
        for generate, name, inputs in cases:
            body = generate(context(arch, name, ['d'], inputs, is_vop3=vop3))
            assert body.native_dpp_complete
            assert (
                'execute_dpp_conversion' in body.native_dpp
                or 'execute_float_pack<true>' in body.native_dpp
            )
            assert 'StagedOperand' not in body.native_dpp
    if modern:
        body = gen_normalized(
            context(arch, 'V_CVT_PK_NORM_I16_F32', ['d'], ['a', 'b'], is_vop3=True)
        )
        assert body.native_dpp_complete
        assert 'execute_float_pack<true>' in body.native_dpp


@pytest.mark.parametrize(
    'arch,name',
    [
        ('rdna1', 'VFrexpMantF16Vop1'),
        ('rdna3', 'VMin3F16Vop3'),
        ('rdna4', 'VMax3NumF32Vop3'),
    ],
)
def test_routed_selection_passes_descriptor_and_original_operands(arch, name):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    encoding = 'vop1' if name.endswith('Vop1') else 'vop3'
    text = (root / arch / f'{encoding}_exec.cpp').read_text()
    routed = text.split(f'void {name}::execute_modifier_impl(', 1)[1].split('\n}', 1)[0]
    assert 'execute_dpp_selection<' in routed
    assert 'dpp::apply_dpp' not in routed
    native = routed.split('return;', 1)[0]
    assert 'StagedOperand' not in native
    assert 'vdst, src0' in ' '.join(native.split())
