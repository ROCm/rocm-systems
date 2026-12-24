# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path
from types import SimpleNamespace
from amdisa.codegen.execute import ExecuteContext
from amdisa.__main__ import _PROFILES
import re

from rj_arith_headers import (
    assert_routes_symbol,
    assert_routes_to,
    public_headers,
    routes_symbol,
)

import pytest

from amdisa.codegen.execute.rj_arith_vector import (
    ACCUMULATOR_MOVES,
    BINARY32,
    CDNA5_COMBINED32,
    UNARY32,
    TERNARY32,
    UNMODIFIED_MULTIPLIES,
    CARRY32_NAMES,
    gen_carry32,
    gen_vector32,
)


def context(
    arch,
    name,
    dst,
    src,
    is_vop3,
    result_writer=None,
    *,
    enc_name='',
    opsel_exprs=('', ''),
    op_sel_hi_2_expr='',
):
    return ExecuteContext(
        inst=SimpleNamespace(name=name),
        sem=None,
        profile=_PROFILES[arch.replace("rdna3_5", "rdna3.5")](),
        arch_name=arch,
        dst_ops=dst,
        src_ops=src,
        enc_name=enc_name,
        opsel_exprs=opsel_exprs,
        op_sel_hi_2_expr=op_sel_hi_2_expr,
        is_vop3=is_vop3,
        has_abs=is_vop3,
        result_writer=result_writer,
    )


@pytest.mark.parametrize(
    'arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4', 'cdna1', 'cdna2']
)
@pytest.mark.parametrize('name', sorted(BINARY32))
def test_binary_bindings_have_both_wave_apis_and_clamp(arch, name):
    body = gen_vector32(context(arch, name, ['dst'], ['a', 'b'], True))
    func = 'rj_internal_arith_' + name.lower()
    header = public_headers()
    for function in (func + '_w32', func + '_w64'):
        assert_routes_symbol(body, function)
        assert re.search(r'\bint ' + function + r'\(', header)
    assert ('inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u' in body) == (
        name not in UNMODIFIED_MULTIPLIES and name != 'V_MOV_B32'
    )
    assert 'dst, a, b' in body
    assert 'arithmetic_flags()' in body
    assert 'inst_.clamp' not in gen_vector32(
        context(arch, name, ['dst'], ['a', 'b'], False)
    )


@pytest.mark.parametrize(
    'arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4', 'cdna5', 'cdna3', 'cdna4']
)
def test_wave32_vop3_operand_specializations(arch):
    add = gen_vector32(context(arch, 'V_ADD_LSHL_U32', ['d'], ['a', 'b', 's'], True))
    select = gen_vector32(context(arch, 'V_CNDMASK_B32', ['d'], ['a', 'b', 's'], True))
    wave32 = arch.startswith('rdna') or arch == 'cdna5'
    assert ('try_add_shift2(wf, d, a, b)' in add) == wave32
    assert ('try_cndmask_inplace_ones(wf, d, b, condition_mask)' in select) == wave32
    assert select.count('read_wave_mask_scalar(s, wf)') == 1
    assert_routes_symbol(add, 'rj_internal_arith_v_add_lshl_u32_w64')
    assert_routes_symbol(select, 'rj_internal_arith_v_cndmask_b32_w64')


def test_unmigrated_routing_and_operand_shapes_keep_existing_path():
    for arch in ('rdna1', 'rdna2', 'rdna3_5', 'cdna1', 'cdna2'):
        assert (
            gen_vector32(context(arch, 'V_MOV_B32', ['dst'], ['a'], False)) is not None
        )
    assert (
        gen_vector32(context('rdna4', 'V_AND_B32', ['dst', 'scc'], ['a', 'b'], False))
        is None
    )
    assert (
        gen_vector32(context('rdna4', 'V_ADD_F32', ['dst'], ['a', 'b'], False)) is None
    )


@pytest.mark.parametrize(
    'name,count,kind',
    [
        (name, 1, 'unary')
        for name in sorted(UNARY32 - ACCUMULATOR_MOVES - {'V_SCREEN_PARTITION_4SE_B32'})
    ]
    + [(name, 2, 'binary') for name in sorted(BINARY32)]
    + [(name, 3, 'ternary') for name in sorted(TERNARY32)],
)
def test_single_vgpr_integer_bindings_match_public_signatures(name, count, kind):
    header = public_headers()
    for suffix, mask in (('_w32', 'uint32_t'), ('_w64', 'uint64_t')):
        func = 'rj_internal_arith_' + name.lower() + suffix
        declaration = re.search(r'\bint ' + func + r'\(([^;]+)\);', header)
        assert declaration is not None
        parameters = declaration[1].split(',')
        assert len(parameters) == count + 4
        assert parameters[1].strip().startswith(mask + ' ')
        assert parameters[3].strip() == 'uint32_t *d'
        for source in parameters[4:]:
            assert re.fullmatch(r'const uint32_t \*\w+', source.strip())
    sources = [f'src{i}' for i in range(count)]
    architectures = (
        ('cdna5',)
        if name in CDNA5_COMBINED32
        else (
            ('cdna4', 'cdna5')
            if name == 'V_PRNG_B32'
            else (
                ('rdna3', 'rdna4')
                if name == 'V_MOV_B32'
                else ('rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4', 'cdna1', 'cdna2')
            )
        )
    )
    for arch in architectures:
        body = gen_vector32(context(arch, name, ['dst'], sources, True))
        assert f'arith::execute_{kind}32' in body
        assert ('inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u' in body) == (
            name not in UNMODIFIED_MULTIPLIES and name != 'V_MOV_B32'
        )
        assert ', '.join(['dst'] + sources) in body
        assert (
            gen_vector32(context(arch, name, ['dst'], sources + ['extra'], True))
            is None
        )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna3', 'cdna4', 'cdna5'])
def test_generated_vector_instructions_call_rj_arith(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = {'unary': 0, 'binary': 0, 'ternary': 0, 'carry': 0}
    for path in root.glob('*exec*.cpp'):
        source = path.read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            kind = re.search(
                r'arith::execute_(unary|binary|ternary|carry|conditional)(?:32|<)', body
            )
            # Identify the instruction independently of the dispatch in its body:
            # restoring a legacy implementation must not remove it from this test.
            from amdisa.codegen.execute.rj_arith_vector import VECTOR32_NAMES

            expected = {
                ''.join(part.title() for part in name.split('_')): name
                for name in VECTOR32_NAMES | CARRY32_NAMES
                # Routing and conversions migrate on separate CDNA branches.
                if not (
                    arch.startswith('cdna')
                    and name
                    in {
                        'V_MOV_B32',
                        'V_CNDMASK_B32',
                        'V_CNDMASK_B16',
                        'V_CVT_I32_I16',
                        'V_CVT_U32_U16',
                        'V_SAT_PK_U8_I16',
                    }
                )
            }
            instruction = re.sub(r'Vop[123](?:SdstEnc)?$', '', match[1])
            if instruction not in expected:
                continue
            if (
                expected[instruction] in CARRY32_NAMES
                and '::execute_modifier_impl' in match[0]
            ):
                func = 'rj_internal_arith_' + expected[instruction].lower()
                if 'execute_native_dpp_carry' in body:
                    reverse = 'true' if 'SUBREV' in expected[instruction] else 'false'
                    assert f'arith::execute_native_dpp_carry<{reverse}>' in body
                    for width in (32, 64):
                        assert_routes_symbol(body, f'{func}_w{width}')
                    assert 'try_execute_' not in body
                    continue
            if (
                expected[instruction] == 'V_MOV_B32'
                and '::execute_modifier_impl' in match[0]
            ):
                assert 'arith::execute_dpp_move<false>' in body
                assert 'try_execute_' not in body
                continue
            if expected[instruction] == 'V_ACCVGPR_MOV_B32' or (
                expected[instruction] == 'V_MOV_B32' and match[1].endswith('Vop1')
            ):
                # Moves use a bit-preserving adapter rather than numeric source acquisition.
                assert 'arith::execute_move32(' in body
                assert 'amdgpu::execute_v_' not in body
                assert 'try_execute_' not in body
                continue
            assert kind is not None, (path.name, match[1])
            mnemonic = expected[instruction]
            func = 'rj_internal_arith_' + mnemonic.lower()
            for wave in ('w32', 'w64'):
                assert_routes_symbol(
                    body, func + '_' + wave, f'{path.name} {match[1]} {wave}'
                )

            assert 'try_execute_' not in body.replace(
                'arith::try_execute_sdwa_integer32', ''
            ), match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            if kind[1] in checked:
                checked[kind[1]] += 1
    # Other instruction families add users of these adapters as they migrate.
    assert all(count > 0 for count in checked.values())


@pytest.mark.parametrize(
    'arch',
    [
        'rdna3',
        'rdna4',
        'cdna3',
        'cdna4',
        'cdna5',
        'cdna1',
        'cdna2',
        'rdna1',
        'rdna2',
        'rdna3_5',
    ],
)
@pytest.mark.parametrize('name', sorted(CARRY32_NAMES))
@pytest.mark.parametrize('vop3', [False, True])
def test_carry_bindings_keep_decoder_commit_and_snapshot_input(arch, name, vop3):
    with_carry = '_CI_' in name
    dst = ['vdst', 'sdst'] if vop3 else ['vdst']
    src = ['a', 'b', 'cin'] if vop3 and with_carry else ['a', 'b']
    body = gen_carry32(context(arch, name, dst, src, vop3, 'commit_result'))
    carry_policy = (
        ', false' if arch.startswith('cdna') or arch in ('rdna1', 'rdna2') else ''
    )
    assert f'execute_carry32<{str(with_carry).lower()}{carry_policy}>' in body
    assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
    assert 'input_carry, commit_result' in body
    assert ('inst_.clamp' in body) == vop3
    if with_carry:
        assert ('read_wave_mask_scalar(cin, wf)' if vop3 else 'wf.vcc()') in body
    else:
        assert 'input_carry = 0u' in body


@pytest.mark.parametrize(
    'arch',
    [
        'rdna3',
        'rdna4',
        'cdna3',
        'cdna4',
        'cdna5',
        'cdna1',
        'cdna2',
        'rdna1',
        'rdna2',
        'rdna3_5',
    ],
)
def test_wide_integer_bindings_and_generated_routing(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        SHIFT64_NAMES,
        MAD64_NAMES,
        gen_wide_integer,
    )

    for name in SHIFT64_NAMES:
        body = gen_wide_integer(context(arch, name, ['d'], ['a', 'b'], True))
        assert 'execute_shift64(wf, rj_internal_arith_' + name.lower() in body
        assert_routes_to(body, 'rj_internal_arith_' + name.lower())
        assert 'inst_.clamp' in body
        assert (
            gen_wide_integer(context(arch, name, ['d'], ['a', 'b'], True, 'commit'))
            is None
        )
    for name in MAD64_NAMES:
        body = gen_wide_integer(
            context(arch, name, ['d', 'sdst'], ['a', 'b', 'c'], True, 'commit')
        )
        assert 'execute_mad64(wf, rj_internal_arith_' + name.lower() in body
        assert_routes_to(body, 'rj_internal_arith_' + name.lower())
        assert 'd, a, b, c, commit' in body

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = {'shift': 0, 'mad': 0}
    for path in root.glob('*exec*.cpp'):
        source = path.read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            kind = re.search(r'arith::execute_(shift|mad)64', body)
            # Identify the instruction independently of the dispatch in its body:
            # restoring a legacy implementation must not remove it from this test.
            from amdisa.codegen.execute.rj_arith_vector import VECTOR32_NAMES

            expected = {
                ''.join(part.title() for part in name.split('_')): name
                for name in SHIFT64_NAMES | MAD64_NAMES
            }
            instruction = re.sub(r'Vop[123](?:SdstEnc)?$', '', match[1])
            if instruction not in expected:
                continue
            assert kind is not None, (path.name, match[1])
            mnemonic = expected[instruction]
            func = 'rj_internal_arith_' + mnemonic.lower()
            for wave in ('w32', 'w64'):
                assert_routes_symbol(
                    body, func + '_' + wave, f'{path.name} {match[1]} {wave}'
                )

            assert 'try_execute_' not in body.replace(
                'arith::try_execute_sdwa_integer32', ''
            ), match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            if kind[1] in checked:
                checked[kind[1]] += 1
    assert checked == {
        'shift': 8 if arch == 'cdna5' else 4 if arch == 'rdna4' else 3,
        'mad': 4 if arch == 'cdna5' else 2,
    }


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_integer16_bindings_own_arithmetic_but_not_dpp_routing(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        UNARY16,
        BINARY16,
        TERNARY16,
        gen_integer16,
    )

    for names, count in ((UNARY16, 1), (BINARY16, 2), (TERNARY16, 3)):
        for name in names:
            sources = ['a', 'b', 'c'][:count]
            body = gen_integer16(context(arch, name, ['d'], sources, True))
            assert (
                f'execute_integer16<{count}>(wf, rj_internal_arith_{name.lower()}_w32,'
                in body
            )
            assert_routes_to(body, f'rj_internal_arith_{name.lower()}')
            assert (
                'RJ_INTERNAL_ARITH_ALU_CLAMP' in body
                and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
            )
            for index, selector in enumerate('ABC'):
                assert (f'RJ_INTERNAL_ARITH_ALU_HIGH_{selector}' in body) == (
                    index < count
                )
            assert 'RJ_INTERNAL_ARITH_DPP' not in body
            older = gen_integer16(context('cdna2', name, ['d'], sources, True))
            assert (older is None) == (name == 'V_MOV_B16')
            assert (
                gen_integer16(context(arch, name, ['d'], sources + ['extra'], True))
                is None
            )
    body = gen_integer16(context(arch, 'V_NOT_B16', ['d'], ['a'], False))
    assert 'modifiers = 0' in body
    assert 'inst_.clamp' not in body and 'opsel' not in body
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    counts = {1: 0, 2: 0, 3: 0}
    half_move_dpp = set()
    for path in root.glob('*exec*.cpp'):
        source = path.read_text()
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if match[1].startswith('VMovB16') and '::execute_modifier_impl' in match[0]:
                assert 'arith::execute_dpp_move<true>' in body
                half_move_dpp.add(match[1])
                continue
            count = re.search(r'arith::execute_integer16<([123])>', body)
            if count is None:
                continue

            assert 'try_execute_' not in body.replace(
                'arith::try_execute_sdwa_integer32', ''
            ), match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            counts[int(count[1])] += 1
    assert half_move_dpp == {'VMovB16Vop1', 'VMovB16Vop3'}
    assert counts == {1: 6, 2: 2 * len(BINARY16), 3: 2 * len(TERNARY16)}


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_widening_integer_keeps_full_word_accumulator_and_destination(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        gen_widening_integer,
        WIDENING_INTEGER_NAMES,
    )

    for name in WIDENING_INTEGER_NAMES:
        mad = 'MAD' in name
        sources = ['a', 'b', 'c'] if mad else ['a', 'b']
        body = gen_widening_integer(context(arch, name, ['d'], sources, True))
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
        assert (
            'RJ_INTERNAL_ARITH_ALU_HIGH_C' not in body
            and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' not in body
        )
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == mad
        assert ('RJ_INTERNAL_ARITH_ALU_CLAMP' in body) == mad
        assert 'execute_integer16' not in body
        body = gen_widening_integer(context('cdna4', name, ['d'], sources, True))
        assert body is not None
        assert (
            gen_widening_integer(context('cdna2', name, ['d'], sources, True))
            is not None
        )
        assert gen_widening_integer(context(arch, name, ['d'], sources, False)) is None


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_packed_integer_selector_mapping_and_arithmetic_flags(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        PACKED_INTEGER_NAMES,
        CDNA5_PACKED_TERNARY,
        PACKED_INTEGER_TERNARY,
        gen_packed_integer,
    )

    for name in PACKED_INTEGER_NAMES:
        count = 3 if name in PACKED_INTEGER_TERNARY else 2
        body = gen_packed_integer(
            context(
                arch,
                name,
                ['d'],
                ['a', 'b', 'c'][:count],
                False,
                enc_name='ENC_VOP3P',
                opsel_exprs=('low', 'high'),
                op_sel_hi_2_expr='high_c',
            )
        )
        if name in CDNA5_PACKED_TERNARY:
            assert body is None
            continue
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
        assert '(high & 1) ? 0u : RJ_INTERNAL_ARITH_PK_HI_A_LOW' in body
        assert ('high_c ? 0u : RJ_INTERNAL_ARITH_PK_HI_C_LOW' in body) == (count == 3)
        assert 'packed_integer_negations(wf.cu().arch(), inst_)' in body
        assert 'RJ_INTERNAL_ARITH_PK_NEG' not in body
        assert 'arithmetic_flags()' in body


@pytest.mark.parametrize('arch', ['rdna3_5', 'rdna3', 'rdna4'])
def test_integer_dot_signedness_bits_are_not_negation_or_half_selectors(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        MODERN_INTEGER_DOT_NAMES,
        gen_integer_dot,
    )

    for name in MODERN_INTEGER_DOT_NAMES:
        body = gen_integer_dot(
            context(
                arch,
                name,
                ['d'],
                ['a', 'b', 'c'],
                False,
                enc_name='ENC_VOP3P',
                opsel_exprs=('low', 'high'),
            )
        )
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
        assert 'RJ_INTERNAL_ARITH_DOT_CLAMP' in body
        assert ('RJ_INTERNAL_ARITH_DOT_SIGNED_A' in body) == ('_I32_' in name)
        assert ('RJ_INTERNAL_ARITH_DOT_SIGNED_B' in body) == ('_I32_' in name)
        assert 'RJ_INTERNAL_ARITH_PK_' not in body and 'opsel' not in body
        if '_I32_IU' in name:
            assert (
                gen_integer_dot(
                    context(
                        'rdna1',
                        name,
                        ['d'],
                        ['a', 'b', 'c'],
                        False,
                        enc_name='ENC_VOP3P',
                        opsel_exprs=('low', 'high'),
                    )
                )
                is None
            )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
@pytest.mark.parametrize('name', ['V_CVT_I32_I16', 'V_CVT_U32_U16'])
def test_integer_widening_half_selection_and_ignored_modifiers(arch, name):
    for vop3 in (False, True):
        body = gen_vector32(context(arch, name, ['dst'], ['src'], vop3))
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
        assert 'execute_unary32' in body
        assert ('vop3_opsel' in body) == vop3
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_A ? 0xC : 0x3' in body
        assert 'arithmetic_flags()' in body
        for ignored in ('inst_.abs', 'inst_.neg', 'inst_.omod', 'inst_.clamp'):
            assert ignored not in body


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna5'])
def test_packed_saturation_reads_word_and_writes_selected_half(arch):
    for vop3 in (False, True):
        body = gen_vector32(context(arch, 'V_SAT_PK_U8_I16', ['dst'], ['src'], vop3))
        assert_routes_symbol(body, 'rj_internal_arith_v_sat_pk_u8_i16_w64')
        assert 'execute_unary32' in body
        assert ('vop3_opsel(inst_) & 8' in body) == vop3
        assert '0xF, modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC : 0x3' in body
        assert 'inst_.abs' not in body and 'inst_.neg' not in body


@pytest.mark.parametrize(
    'arch',
    [
        'rdna3',
        'rdna4',
        'cdna3',
        'cdna4',
        'cdna5',
        'cdna1',
        'cdna2',
        'rdna1',
        'rdna2',
        'rdna3_5',
    ],
)
def test_qsad_register_layouts_and_no_legacy_bypass(arch):
    from amdisa.codegen.execute.rj_arith_vector import QSAD_NAMES, gen_wide_integer

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    source = '\n'.join(
        path.read_text() for path in sorted((root / arch).glob('vop3_exec*.cpp'))
    )
    for name in QSAD_NAMES:
        body = gen_wide_integer(context(arch, name, ['d'], ['a', 'b', 'c'], True))
        assert 'execute_qsad' in body
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
        assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in body
        assert (
            'RJ_INTERNAL_ARITH_ALU_ABS' not in body
            and 'RJ_INTERNAL_ARITH_ALU_NEG' not in body
        )
        assert ', ' + str(name != 'V_MQSAD_U32_U8').lower() + ');' in body
        assert 'arithmetic_flags()' in body
        assert (
            gen_wide_integer(context(arch, name, ['d'], ['a', 'b', 'c'], False)) is None
        )
        assert gen_wide_integer(context(arch, name, ['d'], ['a', 'b'], True)) is None
        assert (
            gen_wide_integer(
                context(arch, name, ['d'], ['a', 'b', 'c'], True, 'commit')
            )
            is None
        )
    bodies = re.findall(
        r'void V(?:QsadPkU16U8|MqsadPkU16U8|MqsadU32U8)Vop3::execute_impl\([^)]*\)\s*\{([^}]+)\}',
        source,
    )
    assert len(bodies) == 3
    for body in bodies:
        assert 'execute_qsad' in body
        assert 'try_execute_' not in body and 'amdgpu::execute_v_' not in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
def test_cdna_saturation_writes_full_word_and_retains_sdwa(arch):
    for vop3 in (False, True):
        body = gen_vector32(context(arch, 'V_SAT_PK_U8_I16', ['dst'], ['src'], vop3))
        assert_routes_symbol(body, 'rj_internal_arith_v_sat_pk_u8_i16_w64_gfx942')
        assert ('vop3_opsel(inst_) & 8' in body) == vop3
        assert ('execute_saturating_pack_sdwa' in body) == (not vop3)
        assert 'arithmetic_flags(), modifiers, dst, src' in body
        for ignored in ('inst_.abs', 'inst_.neg', 'inst_.omod', 'inst_.clamp'):
            assert ignored not in body


@pytest.mark.parametrize(
    'name', ['V_CVT_I32_I16', 'V_CVT_U32_U16', 'V_CVT_PK_I16_I32', 'V_CVT_PK_U16_U32']
)
def test_gfx1250_integer_conversion_bindings(name):
    from amdisa.codegen.execute.rj_arith_vector import gen_widening_integer

    packed = '_PK_' in name
    generator = gen_widening_integer if packed else gen_vector32
    src = ['a', 'b'] if packed else ['a']
    body = generator(context('cdna5', name, ['d'], src, True))
    assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w32')
    assert ('vop3_opsel' in body) == (not packed)
    for ignored in ('inst_.abs', 'inst_.neg', 'inst_.omod', 'inst_.clamp'):
        assert ignored not in body
    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/cdna5/vop3_exec_cvt.cpp'
    ).read_text()
    assert_routes_symbol(generated, 'rj_internal_arith_' + name.lower() + '_w32')
    for arch in ('cdna3', 'cdna4'):
        assert (generator(context(arch, name, ['d'], src, True)) is not None) == packed
    assert (generator(context('cdna5', name, ['d'], src, False)) is None) == packed
    assert generator(context('cdna5', name, [], src, True)) is None


@pytest.mark.parametrize('name', ['V_SAT_PK4_I4_I8', 'V_SAT_PK4_U4_U8'])
@pytest.mark.parametrize('vop3', [False, True])
def test_gfx1250_nibble_pack_placement(name, vop3):
    body = gen_vector32(context('cdna5', name, ['dst'], ['src'], vop3))
    assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w32')
    assert '0xF, modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC : 0x3' in body
    if vop3:
        assert (
            '(amdgpu::vop3_opsel(inst_) & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u'
            in body
        )
    else:
        assert 'e32_word_operand(dst)' in body
        assert 'dst.encoding_value() & 0x80' in body
    for arch in ('rdna3', 'rdna4', 'cdna3', 'cdna4'):
        assert gen_vector32(context(arch, name, ['dst'], ['src'], vop3)) is None


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
@pytest.mark.parametrize('name', ['V_CVT_I32_I16', 'V_CVT_U32_U16', 'V_SAT_PK_U8_I16'])
def test_routing_migration_preserves_integer_conversions(arch, name):
    for vop3 in (False, True):
        body = gen_vector32(context(arch, name, ['dst'], ['src'], vop3))
        if name == 'V_SAT_PK_U8_I16' or arch == 'cdna5':
            suffix = (
                '_gfx942'
                if name == 'V_SAT_PK_U8_I16' and arch in ('cdna3', 'cdna4')
                else ''
            )
            assert_routes_symbol(
                body, 'rj_internal_arith_' + name.lower() + '_w32' + suffix
            )
        else:
            assert body is None


@pytest.mark.parametrize(
    'arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4', 'cdna3', 'cdna4', 'cdna5']
)
def test_vop3_move_source_modifiers_follow_architecture(arch):
    body = gen_vector32(context(arch, 'V_MOV_B32', ['dst'], ['a'], True))
    for modifier in ('RJ_INTERNAL_ARITH_ALU_ABS_A', 'RJ_INTERNAL_ARITH_ALU_NEG_A'):
        assert (modifier in body) == (arch.startswith('rdna') or arch == 'cdna5')


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_integer_aliases_preserve_arithmetic_and_carry_snapshot(arch):
    from amdisa.codegen.execute.rj_arith_vector import CDNA_INTEGER_ALIASES

    for name, func in CDNA_INTEGER_ALIASES.items():
        if '_CO_' in name:
            body = gen_carry32(
                context(arch, name, ['d', 'sdst'], ['a', 'b', 'cin'], True, 'commit')
            )
            assert 'read_wave_mask_scalar(cin, wf)' in body
            assert 'input_carry, commit' in body
        elif name.endswith(('U16', 'I16')):
            from amdisa.codegen.execute.rj_arith_vector import gen_integer16

            src = ['a', 'b', 'c'] if name.startswith('V_MAD_') else ['a', 'b']
            body = gen_integer16(context(arch, name, ['d'], src, True))
            if name.startswith('V_MAD_LEGACY_'):
                # MI300A/MI350X saturate clamped legacy MAD; CDNA5 keeps the wrapping default.
                assert ('RJ_INTERNAL_ARITH_ALU_CLAMP' in body) == (arch != 'cdna5')
                assert 'RJ_INTERNAL_ARITH_ALU_HIGH_C' in body
            if name == 'V_SUBREV_U16' and arch != 'cdna5':
                assert 'modifiers, d, b, &a' in body
        else:
            src = ['a'] if name.startswith('V_FFB') else ['a', 'b']
            body = gen_vector32(context(arch, name, ['d'], src, True))
        assert_routes_symbol(body, 'rj_internal_arith_' + func.lower() + '_w64')
        assert 'wf.cu().arithmetic_flags()' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_cdna_halfword_destination_policy_and_packed_dispatch(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        gen_integer16,
        gen_packed_integer,
        gen_widening_integer,
    )

    body = gen_integer16(context(arch, 'V_MIN_U16', ['d'], ['a', 'b'], True))
    shape = '2' if arch == 'cdna5' else '2, true'
    assert f'execute_integer16<{shape}>' in body
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_A' in body
        and 'RJ_INTERNAL_ARITH_ALU_HIGH_B' in body
    )
    body = gen_packed_integer(
        context(
            arch,
            'V_PK_ADD_U16',
            ['d'],
            ['a', 'b'],
            False,
            enc_name='ENC_VOP3P',
            opsel_exprs=('inst_.op_sel', 'inst_.op_sel_hi'),
        )
    )
    assert_routes_symbol(body, 'rj_internal_arith_v_pk_add_u16_w64')
    body = gen_widening_integer(
        context(arch, 'V_MAD_U32_U16', ['d'], ['a', 'b', 'c'], True)
    )
    assert_routes_symbol(body, 'rj_internal_arith_v_mad_u32_u16_w64')


@pytest.mark.parametrize('arch', ['cdna4', 'cdna5'])
def test_byte_shift_reads_full_words_and_selects_only_destination(arch):
    from amdisa.codegen.execute.rj_arith_vector import gen_integer16

    for name in ('V_ASHR_PK_I8_I32', 'V_ASHR_PK_U8_I32'):
        body = gen_integer16(context(arch, name, ['d'], ['a', 'b', 'c'], True))
        zero_high = str(arch == 'cdna4').lower()
        assert f'execute_integer16<3, {zero_high}, true>' in body
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_A' not in body
        assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' not in body


def test_noncarry_mad64_has_no_scalar_result_callback():
    from amdisa.codegen.execute.rj_arith_vector import gen_wide_integer

    for name in ('V_MAD_NC_U64_U32', 'V_MAD_NC_I64_I32'):
        body = gen_wide_integer(context('cdna5', name, ['d'], ['a', 'b', 'c'], True))
        assert 'execute_mad64_nc' in body
        assert_routes_symbol(body, f'rj_internal_arith_{name.lower()}_w32')
        assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in body
        assert 'read_wave_mask_scalar' not in body
        assert 'write_wave_mask_scalar' not in body
        assert (
            gen_wide_integer(
                context('cdna5', name, ['d'], ['a', 'b', 'c'], True, 'commit')
            )
            is None
        )


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_wide_binary_and_shift_add_bindings(arch):
    from amdisa.codegen.execute.rj_arith_vector import gen_wide_integer, BINARY64_NAMES

    for name in BINARY64_NAMES | {'V_LSHL_ADD_U64'}:
        shift_add = name == 'V_LSHL_ADD_U64'
        sources = ['a', 'b', 'c'] if shift_add else ['a', 'b']
        body = gen_wide_integer(context(arch, name, ['d'], sources, True))
        assert ('execute_shift_add64' if shift_add else 'execute_binary64') in body
        assert_routes_symbol(body, f'rj_internal_arith_{name.lower()}_w64')
        assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in body
        assert 'write_wave_mask_scalar' not in body


@pytest.mark.parametrize('arch', ['cdna4', 'cdna5'])
def test_cdna_prng_reuses_unary_bridge(arch):
    body = gen_vector32(context(arch, 'V_PRNG_B32', ['dst'], ['src'], True))
    assert 'execute_unary32' in body
    assert_routes_to(body, 'rj_internal_arith_v_prng_b32')
    assert gen_vector32(context('cdna3', 'V_PRNG_B32', ['dst'], ['src'], True)) is None


@pytest.mark.parametrize('arch', ['cdna4', 'cdna5'])
@pytest.mark.parametrize('bits', [16, 32])
def test_bitop3_truth_table_and_destination_contract(arch, bits):
    from amdisa.codegen.execute.rj_arith_vector import gen_bitop3

    body = gen_bitop3(
        context(arch, f'V_BITOP3_B{bits}', ['dst'], ['a', 'b', 'c'], True)
    )
    assert '(inst_.omod << 6) | (inst_.abs << 3) | inst_.neg' in body
    assert_routes_to(body, f'rj_internal_arith_v_bitop3_b{bits}')
    assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (arch == 'cdna5' and bits == 16)
    if bits == 16:
        assert f'execute_integer16<3, {str(arch == "cdna4").lower()}>' in body
    else:
        assert 'execute_ternary32' in body


@pytest.mark.parametrize(
    'name',
    ['V_MAD_U32', 'V_ADD_MIN_I32', 'V_ADD_MIN_U32', 'V_ADD_MAX_I32', 'V_ADD_MAX_U32'],
)
def test_cdna5_combined_integer_bindings(name):
    body = gen_vector32(context('cdna5', name, ['dst'], ['a', 'b', 'c'], True))
    assert 'execute_ternary32' in body
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}')
    for arch in ('cdna3', 'cdna4'):
        assert gen_vector32(context(arch, name, ['dst'], ['a', 'b', 'c'], True)) is None


@pytest.mark.parametrize('op', ['ADD_MIN', 'ADD_MAX', 'MIN3', 'MAX3'])
@pytest.mark.parametrize('dtype', ['I16', 'U16'])
def test_cdna5_packed_ternary_bindings(op, dtype):
    from amdisa.codegen.execute.rj_arith_vector import gen_packed_integer

    name = f'V_PK_{op}_{dtype}'
    body = gen_packed_integer(
        context(
            'cdna5',
            name,
            ['dst'],
            ['a', 'b', 'c'],
            False,
            enc_name='ENC_VOP3P',
            opsel_exprs=('inst_.opsel', 'inst_.opsel_hi'),
            op_sel_hi_2_expr='inst_.opsel_hi_2',
        )
    )
    assert 'execute_ternary32' in body
    assert_routes_to(body, f'rj_internal_arith_{name.lower()}')
    assert 'inst_.opsel_hi_2' in body
    assert 'RJ_INTERNAL_ARITH_PK_CLAMP' in body
    for arch in ('cdna3', 'cdna4'):
        assert (
            gen_packed_integer(
                context(
                    arch, name, ['dst'], ['a', 'b', 'c'], False, enc_name='ENC_VOP3P'
                )
            )
            is None
        )


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4', 'cdna5'])
def test_integer_migration_preserves_routing_boundary_and_conversions(arch):
    from amdisa.codegen.execute.rj_arith_vector import (
        gen_integer16,
        gen_widening_integer,
    )

    for name, sources in [
        ('V_MOV_B32', ['a']),
        ('V_CNDMASK_B32', ['a', 'b', 'condition']),
        ('V_CVT_I32_I16', ['a']),
        ('V_CVT_U32_U16', ['a']),
        ('V_SAT_PK_U8_I16', ['a']),
    ]:
        body = gen_vector32(context(arch, name, ['d'], sources, True))
        deferred = name in ('V_CVT_I32_I16', 'V_CVT_U32_U16') and arch != 'cdna5'
        assert (body is None) == deferred
    assert (gen_integer16(context(arch, 'V_MOV_B16', ['d'], ['a'], True)) is None) == (
        arch != 'cdna5'
    )
    for name in ['V_CVT_PK_I16_I32', 'V_CVT_PK_U16_U32']:
        assert (
            gen_widening_integer(context(arch, name, ['d'], ['a', 'b'], True))
            is not None
        )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4', 'cdna3', 'cdna4', 'cdna5'])
def test_integer_sdwa_destination_placement(arch):
    for name, sources in [('V_NOT_B32', ['a']), ('V_OR_B32', ['a', 'b'])]:
        for vop3 in (False, True):
            body = gen_vector32(context(arch, name, ['d'], sources, vop3))
            assert ('try_execute_sdwa_integer32' in body) == (
                arch in ('cdna3', 'cdna4') and not vop3
            )


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2', 'cdna3', 'cdna4', 'cdna5'])
def test_unsigned_halfword_multiply_uses_architectural_clamp_policy(arch):
    from amdisa.codegen.execute.rj_arith_vector import gen_integer16, gen_packed_integer

    unpacked = gen_integer16(
        context(arch, 'V_MUL_LO_U16', ['d'], ['a', 'b'], True, enc_name='ENC_VOP3')
    )
    packed = gen_packed_integer(
        context(
            arch,
            'V_PK_MUL_LO_U16',
            ['d'],
            ['a', 'b'],
            False,
            enc_name='ENC_VOP3P',
            opsel_exprs=('inst_.op_sel', 'inst_.op_sel_hi'),
        )
    )
    for body in [unpacked, packed]:
        assert body is not None
        assert ('_gfx942' in body) == (arch == 'cdna3')


def test_gfx942_half_multiply_forwards_sdwa_clamp():
    from amdisa.codegen.execute.rj_arith_vector import gen_integer16

    body = gen_integer16(
        context('cdna3', 'V_MUL_LO_U16', ['d'], ['a', 'b'], False, enc_name='ENC_VOP2')
    )
    assert 'inst_.src0 == amdgpu::SRC_SDWA && sdwa_clamp_' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_mul_lo_u16_w64_gfx942')


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4'])
def test_accumulator_transfers_keep_bank_resolution_in_operands(arch):
    names = ['V_ACCVGPR_READ', 'V_ACCVGPR_WRITE']
    if arch != 'cdna1':
        names.append('V_ACCVGPR_MOV_B32')
    for name in names:
        body = gen_vector32(context(arch, name, ['d'], ['a'], True))
        assert body == '  amdgpu::arith::execute_move32(*this, wf, d, a);'
        assert gen_vector32(context('rdna3', name, ['d'], ['a'], True)) is None
    if arch in ('cdna1', 'cdna2'):
        assert (
            gen_vector32(context(arch, 'V_AND_B32', ['d'], ['a', 'b'], False))
            is not None
        )


def test_gfx1150_half_conditional_keeps_selected_half_controls():
    body = gen_vector32(
        context('rdna3_5', 'V_CNDMASK_B16', ['d'], ['a', 'b', 'mask'], True)
    )
    assert 'execute_conditional<true>' in body
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_A' in body
        and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
    )
    assert 'read_wave_mask_scalar(mask, wf)' in body
    assert (
        gen_vector32(
            context('rdna3_5', 'V_CNDMASK_B32', ['d'], ['a', 'b', 'mask'], True)
        )
        is not None
    )


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
@pytest.mark.parametrize('vop3', [False, True])
def test_older_word_routing_reuses_apis_without_enabling_neighboring_arithmetic(
    arch, vop3
):
    move = gen_vector32(context(arch, 'V_MOV_B32', ['d'], ['a'], vop3))
    sources = ['a', 'b', 'mask'] if vop3 else ['a', 'b']
    select = gen_vector32(context(arch, 'V_CNDMASK_B32', ['d'], sources, vop3))
    assert ('rj_internal_arith_v_mov_b32_w64,' if vop3 else 'execute_move32') in move
    sign_controls = vop3 and arch.startswith('rdna')
    assert ('inst_.abs' in move) == sign_controls
    assert ('inst_.neg' in move) == sign_controls
    assert 'rj_internal_arith_v_cndmask_b32_w32,' in select
    assert 'rj_internal_arith_v_cndmask_b32_w64,' in select
    assert ('read_wave_mask_scalar(mask, wf)' in select) == vop3
    assert ('inst_.abs' in select) == vop3
    assert gen_vector32(context(arch, 'V_AND_B32', ['d'], ['a', 'b'], vop3)) is not None


@pytest.mark.parametrize(
    'name',
    [
        'V_MIN3_I16',
        'V_MIN3_U16',
        'V_MAX3_I16',
        'V_MAX3_U16',
        'V_MED3_I16',
        'V_MED3_U16',
    ],
)
@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
def test_gfx10_native_half_selection_keeps_opsel(arch, name):
    from amdisa.codegen.execute.rj_arith_vector import gen_integer16

    ctx = context(arch, name, ['d'], ['a', 'b', 'c'], is_vop3=True)
    ctx.uses_vop3_half_selectors = True
    body = gen_integer16(ctx)
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
    assert all(f'RJ_INTERNAL_ARITH_ALU_HIGH_{letter}' in body for letter in 'ABC')
    assert 'execute_integer16<3>' in body


@pytest.mark.parametrize('name', ['V_ADD_NC_U16', 'V_SUB_NC_U16', 'V_MUL_LO_U16'])
@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
def test_gfx10_native_binary_uses_decoder_half_policy(arch, name):
    from amdisa.codegen.execute.rj_arith_vector import gen_integer16

    ctx = context(arch, name, ['d'], ['a', 'b'], is_vop3=True)
    ctx.uses_vop3_half_selectors = True
    body = gen_integer16(ctx)
    assert all(f'RJ_INTERNAL_ARITH_ALU_HIGH_{letter}' in body for letter in 'ABD')
    assert 'execute_integer16<2>' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2'])
def test_native_half_metadata_keeps_cdna_word_valued_result(arch):
    from amdisa.codegen.execute.rj_arith_vector import gen_integer16

    ctx = context(arch, 'V_ADD_U16', ['d'], ['a', 'b'], is_vop3=True)
    ctx.uses_vop3_half_selectors = True
    assert 'execute_integer16<2, true>' in gen_integer16(ctx)


@pytest.mark.parametrize('arch', ['cdna2', 'cdna3', 'cdna4'])
def test_cdna_vop3_only_integer16_preserves_destination_high_half(arch):
    from amdisa.codegen.execute.rj_arith_vector import gen_integer16

    # MI210/MI300A/MI350X keep VDST[31:16] = 0xa5a5 for these VOP3-only forms.
    for name, count in [
        ('V_ADD_I16', 2),
        ('V_SUB_I16', 2),
        ('V_MIN3_I16', 3),
        ('V_MIN3_U16', 3),
        ('V_MAX3_I16', 3),
        ('V_MAX3_U16', 3),
        ('V_MED3_I16', 3),
        ('V_MED3_U16', 3),
    ]:
        sources = ['a', 'b', 'c'][:count]
        body = gen_integer16(context(arch, name, ['d'], sources, is_vop3=True))
        assert f'execute_integer16<{count}>' in body, name
    # Promoted VOP2 forms and legacy MAD still clear the high half.
    body = gen_integer16(context(arch, 'V_ADD_U16', ['d'], ['a', 'b'], is_vop3=True))
    assert 'execute_integer16<2, true>' in body
    body = gen_integer16(
        context(arch, 'V_MAD_LEGACY_U16', ['d'], ['a', 'b', 'c'], is_vop3=True)
    )
    assert 'execute_integer16<3, true>' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_integer_dot_routes_preserve_modifiers(arch):
    from amdisa.codegen.execute.rj_arith_vector import gen_integer_dot

    names = (
        ('V_DOT4_I32_IU8', 'V_DOT4_U32_U8', 'V_DOT8_I32_IU4')
        if arch == 'rdna3_5'
        else ('V_DOT4_I32_I8', 'V_DOT4_U32_U8', 'V_DOT8_I32_I4')
    )
    for name in names:
        body = gen_integer_dot(
            context(
                arch,
                name,
                ['d'],
                ['a', 'b', 'c'],
                False,
                enc_name='ENC_VOP3P',
                opsel_exprs=('low', 'high'),
            )
        )
        assert_routes_symbol(body, f'rj_internal_arith_{name.lower()}_w64')
        assert 'RJ_INTERNAL_ARITH_DOT_CLAMP' in body
        assert 'RJ_INTERNAL_ARITH_DOT_LO_A_HIGH' in body
        assert 'RJ_INTERNAL_ARITH_DOT_HI_B_LOW' in body
        assert ('RJ_INTERNAL_ARITH_DOT_SIGNED' in body) == ('_I32_IU' in name)
    if arch != 'rdna3_5':
        for encoding in ('ENC_VOP2', 'ENC_VOP3'):
            body = gen_integer_dot(
                context(
                    arch,
                    'V_DOT4C_I32_I8',
                    ['d'],
                    ['a', 'b'],
                    encoding == 'ENC_VOP3',
                    enc_name=encoding,
                )
            )
            assert_routes_symbol(body, 'rj_internal_arith_v_dot4_i32_i8_w64')
            clamps = encoding == 'ENC_VOP3' and arch == 'cdna2'
            assert ('RJ_INTERNAL_ARITH_DOT_CLAMP' in body) == clamps
            if not clamps:
                assert '0, d, a, b, d' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4'])
def test_cdna_vop3_accumulating_integer_dot_forwards_clamp(arch):
    # MI210/MI300A/MI350X saturate VOP3 DOTC with CLAMP; VOP2 has no clamp bit.
    # CDNA1 has no capture and keeps wrapping.
    from amdisa.codegen.execute.rj_arith_vector import gen_integer_dot

    for name in ('V_DOT2C_I32_I16', 'V_DOT4C_I32_I8', 'V_DOT8C_I32_I4'):
        func = 'rj_internal_arith_' + name.lower().replace('c_i32', '_i32')
        for encoding in ('ENC_VOP2', 'ENC_VOP3'):
            body = gen_integer_dot(
                context(
                    arch,
                    name,
                    ['d'],
                    ['a', 'b'],
                    encoding == 'ENC_VOP3',
                    enc_name=encoding,
                )
            )
            assert_routes_symbol(body, f'{func}_w32')
            assert_routes_symbol(body, f'{func}_w64')
            if encoding == 'ENC_VOP3' and arch != 'cdna1':
                assert (
                    '(inst_.clamp ? RJ_INTERNAL_ARITH_DOT_CLAMP : 0u), d, a, b, d'
                    in body
                )
            else:
                assert 'RJ_INTERNAL_ARITH_DOT_CLAMP' not in body
                assert '0, d, a, b, d' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_integer_dot_generated_methods_have_no_legacy_route(arch):
    import re
    from pathlib import Path

    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    count = 0
    for source in root.glob('*_exec.cpp'):
        text = source.read_text()
        for match in re.finditer(
            r'void (VDot[248]c?(?:I32|U32)\w*)::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
            text,
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (text[end] == '{') - (text[end] == '}')
                end += 1
            body = text[match.end() : end - 1]
            assert 'execute_ternary32' in body, match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            assert 'try_execute_' not in body, match[1]
            assert 'shared/rj_arith_vector_exec.h"' in text
            count += 1
    assert count > 0


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_saturation_retains_word_or_selected_half_policy(arch):
    for vop3 in (False, True):
        body = gen_vector32(context(arch, 'V_SAT_PK_U8_I16', ['dst'], ['a'], vop3))
        legacy = arch != 'rdna3_5'
        assert (
            routes_symbol(body, 'rj_internal_arith_v_sat_pk_u8_i16_w64_gfx942')
            == legacy
        )
        assert ('execute_saturating_pack_sdwa' in body) == (legacy and not vop3)
        assert ('vop3_opsel' in body) == (vop3 and arch not in ('rdna1', 'rdna2'))
        assert ('word_destination' in body) == (not legacy and not vop3)
    # The independent word-integer migration remains separate.
    assert (
        gen_vector32(context(arch, 'V_ADD_NC_U32', ['dst'], ['a', 'b'], True))
        is not None
    )
