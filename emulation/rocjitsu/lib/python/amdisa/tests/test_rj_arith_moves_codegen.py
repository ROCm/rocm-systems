# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from amdisa.codegen.execute import ExecuteContext
from amdisa.__main__ import _PROFILES


from pathlib import Path
import re

import pytest

from amdisa.codegen.execute.rj_arith_scalar import MOVES, gen_scalar
from amdisa.codegen.execute.rj_arith_vector import gen_vector32, gen_integer16
from rj_arith_headers import assert_routes_symbol


def context(arch, name, dst, src, *, is_vop3=False, result_writer=None):
    return ExecuteContext(
        inst=SimpleNamespace(name=name),
        sem=None,
        profile=_PROFILES[arch.replace('rdna3_5', 'rdna3.5')](),
        arch_name=arch,
        dst_ops=dst,
        src_ops=src,
        enc_name='',
        is_vop3=is_vop3,
        has_abs=is_vop3,
        result_writer=result_writer,
    )


@pytest.mark.parametrize('name', sorted(MOVES))
def test_scalar_moves_preserve_conditional_observation(name):
    for arch in ('rdna3', 'rdna4'):
        body = gen_scalar(context(arch, name, ['d'], ['a']))
        assert f'rj_internal_arith_{name.lower()}(' in body
        assert 'wf.write_scc' not in body
        assert 'read_scalar(d)' not in body
        if name.startswith('S_CMOV'):
            assert body.index('if (!input_scc) return;') < body.index(
                'RegisterAccess registers'
            )
        else:
            assert 'read_scc' not in body
        assert ('uint16_t(a.encoding_value())' in body) == ('MOVK' in name)
        assert body.index('status != RJ_INTERNAL_ARITH_SUCCESS') < body.index(
            'registers.write_scalar'
        )
    assert gen_scalar(context('cdna2', name, ['d'], ['a'])) is None


@pytest.mark.parametrize('arch', ['rdna3', 'rdna3_5', 'rdna4', 'cdna5'])
def test_vector_move_and_conditional_controls(arch):
    word = gen_vector32(context(arch, 'V_MOV_B32', ['d'], ['a'], is_vop3=True))
    assert_routes_symbol(word, 'rj_internal_arith_v_mov_b32_w64')
    assert 'inst_.clamp' not in word
    # gfx942/gfx950 MOV preserves bits; RDNA and gfx1250 apply sign modifiers.
    for modifier in ('RJ_INTERNAL_ARITH_ALU_NEG_A', 'RJ_INTERNAL_ARITH_ALU_ABS_A'):
        assert (modifier in word) == (arch.startswith('rdna') or arch == 'cdna5')
    half = gen_integer16(context(arch, 'V_MOV_B16', ['d'], ['a'], is_vop3=True))
    assert_routes_symbol(half, 'rj_internal_arith_v_mov_b16_w64')
    assert 'RJ_INTERNAL_ARITH_ALU_ABS_A' in half
    assert 'RJ_INTERNAL_ARITH_ALU_NEG_A' in half
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_A' in half
        and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in half
    )
    for bits in (16, 32):
        body = gen_vector32(
            context(
                arch, f'V_CNDMASK_B{bits}', ['d'], ['a', 'b', 'condition'], is_vop3=True
            )
        )
        assert_routes_symbol(body, f'rj_internal_arith_v_cndmask_b{bits}_w64')
        assert 'read_wave_mask_scalar(condition, wf)' in body
        assert 'if (!wf.exec()) return;' in body
        assert 'vgpr_write_mask' not in body
        for modifier in ('ABS_A', 'ABS_B', 'NEG_A', 'NEG_B'):
            assert 'RJ_INTERNAL_ARITH_ALU_' + modifier in body
        assert ('RJ_INTERNAL_ARITH_ALU_HIGH_D' in body) == (bits == 16)
    assert 'wf.vcc_mask()' in gen_vector32(
        context(arch, 'V_CNDMASK_B32', ['d'], ['a', 'b'], is_vop3=False)
    )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna3_5', 'rdna4', 'cdna5'])
def test_half_move_uses_encoding_specific_half_selectors(arch):
    packed = gen_integer16(context(arch, 'V_MOV_B16', ['d'], ['a']))
    assert 'try_move_vgpr_half(wf, d, a, halves)' in packed
    vop3 = gen_integer16(context(arch, 'V_MOV_B16', ['d'], ['a'], is_vop3=True))
    assert 'try_move_vgpr_half(wf, d, a, modifiers)' in vop3


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_all_move_and_selection_encodings_route_to_rj_arith(arch):
    root = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
        / arch
    )
    count = 0
    for file in ('sop1', 'sopk', 'vop1', 'vop2', 'vop3'):
        source = (root / (file + '_exec.cpp')).read_text()
        pattern = r'void ((?:S(?:Mov|Cmov)(?:B32|B64|kI32)|VMovB(?:16|32)|VCndmaskB(?:16|32))\w+)::execute(?:_modifier)?_impl\([^)]*\)\s*\{'
        for match in re.finditer(pattern, source):
            end, depth = match.end(), 1
            while depth:
                depth += (source[end] == '{') - (source[end] == '}')
                end += 1
            body = source[match.end() : end - 1]
            if match[1].startswith('VMov') and '::execute_modifier_impl' in match[0]:
                half = 'true' if match[1].startswith('VMovB16') else 'false'
                assert f'amdgpu::arith::execute_dpp_move<{half}>' in body
            else:
                assert re.search(
                    r'\b(?:rj_internal_arith_|rj_arith::|amdgpu::arith::execute_move32\()',
                    body,
                ), match[1]
            assert 'try_execute_' not in body
            assert 'amdgpu::execute_s_' not in body
            assert 'amdgpu::execute_v_' not in body
            count += 1
    assert count == 20  # Six scalar methods, eight MOV and six CNDMASK methods.


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4'])
def test_accumulator_moves_reuse_raw_word_copy(arch):
    from amdisa.codegen.execute.rj_arith_vector import ACCUMULATOR_MOVES

    for name in ACCUMULATOR_MOVES:
        body = gen_vector32(context(arch, name, ['acc_dst'], ['acc_src'], is_vop3=True))
        assert 'execute_move32(*this, wf, acc_dst, acc_src)' in body
        assert 'inst_.' not in body
