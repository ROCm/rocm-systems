# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from amdisa.__main__ import _PROFILES
from amdisa.codegen.execute import ExecuteContext
from amdisa.__main__ import _PROFILES


from rj_arith_headers import assert_routes_symbol, assert_routes_to, public_headers

from pathlib import Path
import re

import pytest

from amdisa.codegen.execute.rj_arith_compare import (
    INTEGER_COMPARISONS,
    FLOAT_COMPARISONS,
    CLASS_COMPARISONS,
    gen_integer_compare,
    gen_float_compare,
    gen_class_compare,
)


def context(arch, name, dst, src, *, is_vop3=False, result_writer=None):
    return ExecuteContext(
        inst=SimpleNamespace(name=name),
        sem=None,
        profile=_PROFILES[arch.replace('_', '.')](),
        arch_name=arch,
        dst_ops=dst,
        src_ops=src,
        enc_name='',
        is_vop3=is_vop3,
        has_abs=is_vop3,
        result_writer=result_writer,
    )


@pytest.mark.parametrize('name', sorted(INTEGER_COMPARISONS))
def test_integer_compare_signatures_and_result_commit(name):
    bits, constant = INTEGER_COMPARISONS[name]
    header = public_headers()
    for suffix, width in (('_w32', 32), ('_w64', 64)):
        func = 'rj_internal_arith_' + name.lower() + suffix
        declaration = re.search(r'\bint ' + func + r'\(([^;]+)\);', header)
        assert declaration is not None
        parameters = declaration[1].split(',')
        assert len(parameters) == 6
        assert parameters[1].strip().startswith(f'uint{width}_t ')
        assert parameters[3].strip().startswith(f'uint{width}_t *')
    for arch in ('rdna3', 'rdna4'):
        body = gen_integer_compare(
            context(
                arch,
                name,
                ['dst'],
                ['a', 'b'],
                is_vop3=True,
                result_writer='commit_result',
            )
        )
        assert f'execute_compare<{bits}>' in body
        assert f'a, b, {str(constant).lower()}, commit_result' in body
        assert 'wf.set_exec' not in body and 'wf.set_vcc' not in body
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (bits == 16)
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_B' in body) == (bits == 16)
        implicit = gen_integer_compare(
            context(arch, name, [], ['a', 'b'], is_vop3=False)
        )
        assert ('wf.set_exec(result)' in implicit) == name.startswith('V_CMPX_')
        assert ('wf.set_vcc_mask(result)' in implicit) == name.startswith('V_CMP_')
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH' not in implicit
    assert (
        gen_integer_compare(context('cdna2', name, [], ['a', 'b'], is_vop3=False))
        is not None
    ) == (bits in (16, 32, 64))


@pytest.mark.parametrize(
    'arch,kind,count',
    [
        ('rdna3', 'integer', 144),
        ('rdna4', 'integer', 120),
        ('rdna1', 'float', {'vopc': 160, 'vop3': 96}),
        ('rdna2', 'float', {'vopc': 160, 'vop3': 96}),
        ('rdna3', 'float', 160),
        ('rdna3_5', 'float', 160),
        ('cdna1', 'float', {'vopc': 160, 'vop3': 96}),
        ('cdna2', 'float', {'vopc': 160, 'vop3': 96}),
        ('rdna4', 'float', 140),
        ('rdna3', 'class', 10),
        ('rdna4', 'class', 10),
    ],
)
def test_generated_comparisons_cannot_bypass_rj_arith(arch, kind, count):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    for encoding in ('vopc', 'vop3'):
        source = (root / f'{encoding}_exec.cpp').read_text()
        checked = 0
        for match in re.finditer(
            r'void (\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
        ):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if re.search(
                r'arith::execute_(?:(?:dpp|sdwa)_)?float_compare(?:_wave64)?<', body
            ):
                family = 'float'
            elif (
                'arith::execute_compare<' in body or 'arith::execute_dpp_class<' in body
            ):
                family = (
                    'class'
                    if re.search(r'rj_internal_arith_v_cmpx?_class_f', body)
                    else 'integer'
                )
            else:
                continue
            if family != kind:
                continue

            assert 'try_execute_' not in body, match[1]
            assert 'amdgpu::execute_v_' not in body, match[1]
            if '::execute_modifier_impl(' in match[0]:
                if 'dpp_new_result' in body:
                    assert 'if (wf.instruction_execution_failed())' in body
                if kind == 'float' and arch in ('cdna1', 'cdna2'):
                    assert 'if (wf.instruction_execution_failed())' in body
                    assert 'wf.set_vcc_raw(dpp_old_vcc_)' in body
                elif kind == 'float':
                    route = 'sdwa' if arch in ('rdna1', 'rdna2') else 'dpp'
                    assert f'execute_{route}_float_compare<' in body
                    assert 'StagedOperand' not in body
                    assert 'ScopedOperandDelegate' not in body
                    rhs = 'vsrc1' if encoding == 'vopc' else 'src1'
                    assert re.search(rf'src0,\s*{rhs},', body)
                    assert ('wf.set_exec(result)' in body) == ('Cmpx' in match[1])
            checked += 1
        assert checked == (count[encoding] if isinstance(count, dict) else count)


@pytest.mark.parametrize('name', sorted(FLOAT_COMPARISONS))
def test_float_comparisons_preserve_policy_modifiers_and_state_signature(name):
    bits, constant = FLOAT_COMPARISONS[name]
    header = public_headers()
    for arch in ('rdna3', 'rdna4'):
        body = gen_float_compare(
            context(
                arch,
                name,
                ['dst'],
                ['a', 'b'],
                is_vop3=True,
                result_writer='commit_result',
            )
        )
        if (arch == 'rdna4' and constant) or '_TRU_' in name:
            assert body is None
            continue
        func = 'rj_internal_arith_' + name.lower().replace('_tru_', '_t_')
        arch_suffix = '_gfx12' if arch == 'rdna4' else '_gfx1150'
        for suffix, width in (('_w32', 32), ('_w64', 64)):
            declaration = re.search(
                r'\bint ' + func + suffix + arch_suffix + r'\(([^;]+)\);', header
            )
            assert declaration is not None
            parameters = declaration[1].split(',')
            assert len(parameters) == 7
            assert parameters[1].strip().startswith(f'uint{width}_t ')
            assert parameters[3].strip().startswith(f'uint{width}_t *')
            assert parameters[-1].strip() == (
                'uint32_t *excp_flag_user' if arch == 'rdna4' else 'uint32_t *trapsts'
            )
        assert f'execute_float_compare<{bits}>' in body
        assert 'arithmetic_flags()' in body
        assert 'commit_result' in body
        for modifier in ('ABS_A', 'ABS_B', 'NEG_A', 'NEG_B', 'CLAMP'):
            assert 'RJ_INTERNAL_ARITH_ALU_' + modifier in body
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (bits == 16)
        if constant:
            assert 'a, b, !amdgpu::rdna_constant_compare_reads_inputs' in body
        else:
            assert 'a, b, false' in body
        implicit = gen_float_compare(context(arch, name, [], ['a', 'b'], is_vop3=False))
        assert 'inst_.abs' not in implicit
        assert ('wf.set_exec(result)' in implicit) == name.startswith('V_CMPX_')


@pytest.mark.parametrize('name', sorted(CLASS_COMPARISONS))
def test_class_comparisons_use_one_word_class_masks_without_optional_state(name):
    bits = CLASS_COMPARISONS[name]
    header = public_headers()
    for suffix in ('_w32', '_w64'):
        declaration = re.search(
            r'\bint rj_internal_arith_' + name.lower() + suffix + r'\(([^;]+)\);',
            header,
        )
        assert declaration is not None
        assert len(declaration[1].split(',')) == 6
    for arch in ('rdna3', 'rdna4'):
        body = gen_class_compare(
            context(
                arch,
                name,
                ['dst'],
                ['a', 'b'],
                is_vop3=True,
                result_writer='commit_result',
            )
        )
        assert_routes_to(body, f'rj_internal_arith_{name.lower()}', '_gfx12')

        assert f'execute_compare<{bits}, {min(bits, 32)}>' in body
        assert (
            'RJ_INTERNAL_ARITH_ALU_ABS_A' in body
            and 'RJ_INTERNAL_ARITH_ALU_NEG_A' in body
        )
        assert (
            'RJ_INTERNAL_ARITH_ALU_ABS_B' not in body
            and 'RJ_INTERNAL_ARITH_ALU_NEG_B' not in body
        )
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_B' in body) == (bits == 16)
        assert 'arithmetic_reports_fp_status' not in body
        assert 'false, commit_result' in body
    for arch in (
        'rdna1',
        'rdna2',
        'rdna3_5',
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
        'cdna5',
    ):
        body = gen_class_compare(context(arch, name, [], ['a', 'b'], is_vop3=False))
        assert_routes_to(
            body,
            f'rj_internal_arith_{name.lower()}',
            '_gfx12' if arch.startswith('rdna') or arch in ('cdna3', 'cdna4') else '',
        )
        if name != 'V_CMP_CLASS_F64' and name != 'V_CMPX_CLASS_F64':
            expected_sdwa_guard = arch == 'cdna4' or (
                arch == 'cdna3' and name.startswith('V_CMPX_')
            )
            assert bool(getattr(body, 'dpp_prefix', '')) == expected_sdwa_guard


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_every_vopc_handler_routes_through_rj_arith(arch):
    source = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
        / 'vopc_exec.cpp'
    ).read_text()
    assert 'amdgpu::execute_v_cmp' not in source


@pytest.mark.parametrize('bits', [16, 64])
@pytest.mark.parametrize(
    'arch', ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2', 'rdna3_5')
)
@pytest.mark.parametrize('cmpx', (False, True))
@pytest.mark.parametrize('explicit_destination', (False, True))
def test_cdna_integer_compare_architectural_destinations(
    arch, cmpx, explicit_destination, bits
):
    name = f'V_CMPX_EQ_U{bits}' if cmpx else f'V_CMP_EQ_U{bits}'
    dst = ['dst'] if explicit_destination else []
    body = gen_integer_compare(context(arch, name, dst, ['a', 'b']))
    assert f'execute_compare<{bits}>' in body
    assert ('wf.set_exec(result)' in body) == cmpx
    writes_scalar = not cmpx or _PROFILES[arch.replace('_', '.')]().cmpx_writes_vcc
    assert ('write_wave_mask_scalar(dst' in body) == (
        writes_scalar and explicit_destination
    )
    assert ('wf.set_vcc_mask(result)' in body) == (
        writes_scalar and not explicit_destination
    )
    custom = gen_integer_compare(
        context(arch, name, dst, ['a', 'b'], result_writer='commit_result')
    )
    assert 'commit_result' in custom
    assert ('write_wave_mask_scalar(dst' in custom) == (
        cmpx and writes_scalar and explicit_destination
    )
    assert 'wf.set_exec' not in custom


@pytest.mark.parametrize('arch', ('cdna3', 'cdna4', 'cdna5'))
@pytest.mark.parametrize(
    'generator,name',
    ((gen_float_compare, 'V_CMPX_EQ_F32'), (gen_class_compare, 'V_CMPX_CLASS_F32')),
)
def test_cdna_float_compare_reuses_numeric_model_without_gfx12_status(
    arch, generator, name
):
    body = generator(
        context(
            arch, name, ['dst'], ['a', 'b'], is_vop3=True, result_writer='commit_result'
        )
    )
    suffix = (
        '_gfx950'
        if arch in ('cdna3', 'cdna4') and generator is gen_float_compare
        else (
            '_gfx12'
            if arch in ('cdna3', 'cdna4') and generator is gen_class_compare
            else ''
        )
    )
    assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64' + suffix)
    assert ('_gfx12' in body) == (
        arch in ('cdna3', 'cdna4') and generator is gen_class_compare
    )
    assert ('write_wave_mask_scalar(dst' in body) == (arch in ('cdna3', 'cdna4'))
    assert 'commit_result' in body
    assert 'RJ_INTERNAL_ARITH_ALU_ABS_A' in body


@pytest.mark.parametrize('arch,count', (('cdna3', 396), ('cdna4', 396), ('cdna5', 324)))
def test_all_cdna_comparison_encodings_use_arithmetic_library(arch, count):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    checked = 0
    for path in root.glob('*exec*.cpp'):
        source = path.read_text()
        for match in re.finditer(r'void (VCmp\w+)::execute_impl\([^)]*\)\s*\{', source):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            assert 'amdgpu::arith::execute_' in source[match.end() : end], match[1]
            checked += 1
    assert checked == count


@pytest.mark.parametrize('name', [n for n in FLOAT_COMPARISONS if '_TRU_' not in n])
def test_gfx1150_comparison_bindings_own_signaling_policy(name):
    bits, constant = FLOAT_COMPARISONS[name]
    func = 'rj_internal_arith_' + name.lower()
    for vop3 in (False, True):
        body = gen_float_compare(
            context(
                'rdna3_5',
                name,
                ['dst'] if vop3 else [],
                ['a', 'b'],
                is_vop3=vop3,
                result_writer='commit_result' if vop3 else None,
            )
        )
        assert f'{func}_w32_gfx1150, {func}_w64_gfx1150,' in body
        assert f'execute_float_compare<{bits}>' in body
        assert 'RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body
        assert '/*observe_full_exec=*/false' in body
        assert ('rdna_constant_compare_reads_inputs' in body) == constant
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (bits == 16 and vop3)
        assert 'execute_compare_with_exceptions' not in body
        if name.startswith('V_CMPX_'):
            assert 'wf.set_vcc_mask' not in body


@pytest.mark.parametrize('arch', ('cdna3', 'cdna4'))
@pytest.mark.parametrize(
    'name',
    [
        n
        for n in FLOAT_COMPARISONS
        if not n.endswith('_T_F16')
        and not n.endswith('_T_F32')
        and not n.endswith('_T_F64')
    ],
)
def test_gfx950_comparison_bindings_own_dx10_clamp_and_mode3_status(arch, name):
    bits, constant = FLOAT_COMPARISONS[name]
    func = 'rj_internal_arith_' + name.lower().replace('_tru_', '_t_')
    for vop3 in (False, True):
        body = gen_float_compare(
            context(
                arch,
                name,
                ['dst'] if vop3 else [],
                ['a', 'b'],
                is_vop3=vop3,
                result_writer='commit_result' if vop3 else None,
            )
        )
        assert f'{func}_w32_gfx950, {func}_w64_gfx950,' in body
        assert f'execute_float_compare<{bits}>' in body
        assert 'RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body
        assert '/*observe_full_exec=*/false' in body
        assert ('gfx950_constant_compare_reads_inputs' in body) == constant
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (bits == 16 and vop3)
        if name.startswith('V_CMPX_') and not vop3:
            assert 'wf.set_vcc_mask(result);' in body
            assert 'wf.set_exec(result);' in body


@pytest.mark.parametrize('encoding', ['vopc', 'vop3'])
def test_gfx1150_compare_translation_units_include_the_bridge_directly(encoding):
    source = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated/rdna3_5'
        / f'{encoding}_exec.cpp'
    ).read_text()
    assert (
        '#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_compare_exec.h"' in source
    )
    assert 'signaling_compare.h' not in source


@pytest.mark.parametrize('arch', ('cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'))
@pytest.mark.parametrize('bits', (16, 32, 64))
@pytest.mark.parametrize('cmpx', (False, True))
def test_older_class_compare_profile_contract(arch, bits, cmpx):
    name = ('V_CMPX' if cmpx else 'V_CMP') + f'_CLASS_F{bits}'
    body = gen_class_compare(context(arch, name, ['dst'], ['a', 'b'], is_vop3=True))
    assert f'execute_compare<{bits}, {min(bits, 32)}>' in body
    assert ('wf.set_exec(result)' in body) == cmpx
    profile = _PROFILES[arch.replace('_', '.')]()
    assert ('write_wave_mask_scalar(dst' in body) == (
        not cmpx or profile.cmpx_writes_vcc
    )
    assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (
        bits == 16 and profile.uses_true16_vop3_opsel
    )
    assert 'excp_flag_user' not in body and 'trapsts' not in body


@pytest.mark.parametrize('name', sorted(FLOAT_COMPARISONS))
def test_gfx90a_float_comparisons_use_shared_numeric_policy(name):
    bits, constant = FLOAT_COMPARISONS[name]
    for vop3 in (False, True):
        body = gen_float_compare(
            context(
                'cdna2',
                name,
                ['dst'] if vop3 else [],
                ['a', 'b'],
                is_vop3=vop3,
                result_writer='commit_result' if vop3 else None,
            )
        )
        func = 'rj_internal_arith_' + name.lower().replace('_tru_', '_t_')
        assert f'{func}_w32, {func}_w64,' in body
        assert f'execute_float_compare<{bits}>' in body
        assert f'a, b, {str(constant).lower()},' in body
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_A' in body) == (bits == 16 and vop3)
        assert (
            'wf.set_exec(result)' in body or 'commit_result(result)' in body
        ) == name.startswith('V_CMPX_')
        if name.startswith('V_CMPX_'):
            assert (
                'write_wave_mask_scalar(dst, wf, result)'
                if vop3
                else 'wf.set_vcc_mask(result)'
            ) in body
        assert 'execute_compare_with_exceptions' not in body


@pytest.mark.parametrize('name', sorted(FLOAT_COMPARISONS))
def test_gfx908_float_comparisons_have_no_legacy_status_bypass(name):
    bits, constant = FLOAT_COMPARISONS[name]
    func = 'rj_internal_arith_' + name.lower().replace('_tru_', '_t_') + '_w64_gfx908'
    assert func + '(' in public_headers()
    for vop3 in (False, True):
        body = gen_float_compare(
            context(
                'cdna1',
                name,
                ['dst'] if vop3 else [],
                ['a', 'b'],
                is_vop3=vop3,
                result_writer='commit_result' if vop3 else None,
            )
        )
        assert f'execute_float_compare_wave64<{bits}>(wf, {func},' in body
        assert 'record_signaling_compare' not in body
        if name.startswith('V_CMPX_'):
            assert (
                'write_wave_mask_scalar(dst, wf, result)'
                if vop3
                else 'wf.set_vcc_mask(result)'
            ) in body
            assert ('commit_result(result)' if vop3 else 'wf.set_exec(result)') in body


@pytest.mark.parametrize('prefix', ['V_CMP', 'V_CMPX'])
def test_tru_alias_matches_profile_spelling(prefix):
    for arch in ['rdna1', 'rdna2', 'rdna3', 'rdna4', 'cdna3', 'cdna4', 'cdna5']:
        body = gen_float_compare(
            context(arch, prefix + '_TRU_F32', ['d'], ['a', 'b'], is_vop3=True)
        )
        assert (body is None) == (arch in ('rdna3', 'rdna4'))


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
@pytest.mark.parametrize('encoding,count', [('vopc', 96), ('vop3', 64)])
def test_gfx10_native_float_ownership_per_method(arch, encoding, count):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    source = (root / arch / f'{encoding}_exec.cpp').read_text()
    checked = 0
    for match in re.finditer(
        r'void (VCmpx?\w+F(?:32|64)Vop\w*)::execute(?:_modifier)?_impl\([^)]*\)\s*\{',
        source,
    ):
        if 'Class' in match[1]:
            continue
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        body = source[match.end() : end - 1]
        assert '_gfx10,' in body, match[1]
        routed = '::execute_modifier_impl' in match[0]
        helper = 'execute_sdwa_float_compare' if routed else 'execute_float_compare'
        assert f'arith::{helper}<' in body, match[1]
        if routed:
            assert 'rj_internal_arith_v_cmp_sdwa_f32_' in body
            assert 'StagedOperand' not in body
        assert not any(
            token in body
            for token in (
                'execute_compare_with_exceptions',
                'execute_v_cmp',
            )
        ), match[1]
        checked += 1
    assert checked == count


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
@pytest.mark.parametrize(
    'name',
    [
        n
        for n, (b, _) in FLOAT_COMPARISONS.items()
        if b in (16, 32, 64) and '_TRU_' not in n
    ],
)
def test_gfx10_float_comparisons_use_library_status(arch, name):
    bits, constant = FLOAT_COMPARISONS[name]
    for vop3 in (False, True):
        body = gen_float_compare(
            context(
                arch,
                name,
                ['dst'] if vop3 else [],
                ['a', 'b'],
                is_vop3=vop3,
                result_writer='commit_result' if vop3 else None,
            )
        )
        func = 'rj_internal_arith_' + name.lower()
        assert f'{func}_w32_gfx10, {func}_w64_gfx10,' in body
        assert f'execute_float_compare<{bits}>' in body
        assert 'execute_compare_with_exceptions' not in body
        assert 'RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body
        assert ('rdna_constant_compare_reads_inputs' in body) == constant
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH' not in body
        if name.startswith('V_CMPX_'):
            assert ('commit_result' if vop3 else 'wf.set_exec(result)') in body
            assert 'wf.set_vcc_mask(result)' not in body


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
@pytest.mark.parametrize('encoding,count', [('vopc', 64), ('vop3', 32)])
def test_gfx10_half_float_ownership_per_method(arch, encoding, count):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    source = (root / arch / f'{encoding}_exec.cpp').read_text()
    checked = 0
    for match in re.finditer(
        r'void (VCmpx?\w+F16Vop\w*)::execute(?:_modifier)?_impl\([^)]*\)\s*\{', source
    ):
        if 'Class' in match[1]:
            continue
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        body = source[match.end() : end - 1]
        assert '_gfx10,' in body, match[1]
        routed = '::execute_modifier_impl' in match[0]
        helper = 'execute_sdwa_float_compare' if routed else 'execute_float_compare'
        assert f'{helper}<16>' in body, match[1]
        if routed:
            assert 'rj_internal_arith_v_cmp_sdwa_f16_' in body
            assert 'StagedOperand' not in body
        assert 'execute_compare_with_exceptions' not in body, match[1]
        assert 'CapturedArithmeticSource' not in body, match[1]
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH' not in body, match[1]
        checked += 1
    assert checked == count


@pytest.mark.parametrize('arch', ('rdna1', 'rdna2', 'cdna2', 'cdna3', 'cdna4'))
def test_gfx10_class_sdwa_owns_original_operand_selection(arch):
    source = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
        / 'vopc_exec.cpp'
    ).read_text()
    for bits in (16, 32):
        for cmp in ('Cmp', 'Cmpx'):
            start = source.index(f'void V{cmp}ClassF{bits}Vopc::execute_modifier_impl(')
            body = source[start : source.index('\n}', start)]
            if arch.startswith('rdna'):
                assert f'execute_sdwa_class<{bits}>' in body
                for width in (32, 64):
                    assert (
                        f'rj_internal_arith_v_cmp_class_sdwa_f{bits}_w{width}_gfx10'
                        in body
                    )
                assert 'stage_source(' not in body
                assert ('wf.set_exec(result)' in body) == (cmp == 'Cmpx')
                assert ('write_explicit_lane_mask' in body) == (cmp == 'Cmp')
            else:
                assert 'stage_source(' in body
                assert 'execute_sdwa_class' not in body
