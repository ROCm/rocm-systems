# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate the RDNA-only rj-arith selection and public API bindings."""

import re
from types import SimpleNamespace

import pytest

from rj_arith_headers import assert_routes_to, public_headers
from amdisa.isa_profile import MatrixLayout, SwmmacLayout

from amdisa.codegen.execute.rj_arith_matrix import gen_dense_wmma


def context(name, arch):
    return SimpleNamespace(
        arch_name=arch,
        profile=SimpleNamespace(
            uses_rj_arith_matrix=arch in ('rdna3', 'rdna4'),
            wave_size=32,
            wave_size_max=64,
            matrix_layout=(
                MatrixLayout.WMMA_REPLICATED_HALFWAVE
                if arch == 'rdna3'
                else MatrixLayout.WMMA_SPLIT_K
            ),
            swmmac_layout=(
                SwmmacLayout.RUNTIME_WAVE if arch == 'rdna4' else SwmmacLayout.NONE
            ),
        ),
        inst=SimpleNamespace(name=name),
        dst_ops=['vdst'],
        src_ops=['src0', 'src1', 'src2'],
    )


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
@pytest.mark.parametrize(
    'result,factors',
    [
        ('F32', 'F16'),
        ('F32', 'BF16'),
        ('F16', 'F16'),
        ('BF16', 'BF16'),
        ('I32', 'IU8'),
        ('I32', 'IU4'),
    ],
)
def test_shared_dense_forms_bind_both_public_wave_widths(arch, result, factors):
    name = f'V_WMMA_{result}_16X16X16_{factors}'
    body = gen_dense_wmma(context(name, arch))
    suffix = '_gfx12' if arch == 'rdna4' else ''
    func = 'rj_internal_arith_' + name.lower()
    assert f'if (lanes == 32) execute({func}_w32{suffix});' in body
    assert f'else execute({func}_w64{suffix});' in body
    assert_routes_to(body, func, suffix)
    declarations = public_headers()
    for function in (func + '_w32' + suffix, func + '_w64' + suffix):
        assert re.search(r'\bint ' + function + r'\(', declarations)
    assert 'exec_mask' not in body
    assert 'arithmetic_flags()' in body


@pytest.mark.parametrize('arch', ['rdna3_5', 'cdna4', 'cdna5'])
def test_other_architectures_keep_their_existing_generators(arch):
    assert gen_dense_wmma(context('V_WMMA_F32_16X16X16_F16', arch)) is None


def test_packed_rdna3_preserves_half_selection_and_inline_replication():
    body = gen_dense_wmma(context('V_WMMA_F16_16X16X16_F16', 'rdna3'))
    assert 'RJ_INTERNAL_ARITH_WMMA_HIGH_C_D' in body
    assert 'high ? 0xc : 0x3' in body
    assert 'inline_word<false>' in body
    assert '8, 256 / lanes' in body


def test_rdna4_packed_outputs_use_adjacent_rows():
    body = gen_dense_wmma(context('V_WMMA_BF16_16X16X16_BF16', 'rdna4'))
    assert 'HIGH_C_D' not in body
    assert '128 / lanes' in body
    assert 'inline_word<true>' in body


def test_wave64_iu4_retains_its_single_partial_factor_register():
    body = gen_dense_wmma(context('V_WMMA_I32_16X16X16_IU4', 'rdna4'))
    assert '(32 + lanes - 1) / lanes, 256 / lanes' in body
    assert 'std::nullopt, 0xf, 32);' in body


@pytest.mark.parametrize(
    'arch,name',
    [
        ('rdna2', 'V_WMMA_F32_16X16X16_F16'),
        ('rdna3_5', 'V_WMMA_F32_16X16X16_F16'),
        ('cdna5', 'V_WMMA_F32_16X16X16_F16'),
        ('rdna3', 'V_WMMA_F32_16X16X16_FP8_FP8'),
        ('rdna3', 'V_WMMA_I32_16X16X32_IU4'),
        ('rdna4', 'V_WMMA_F16_16X16X16_BF16'),
        ('rdna4', 'V_WMMA_F32_16X16X32_F16'),
        ('rdna4', 'V_MFMA_F32_16X16X16_F16'),
    ],
)
def test_unsupported_architectures_and_formats_keep_existing_dispatch(arch, name):
    assert gen_dense_wmma(context(name, arch)) is None


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_dense_layout_does_not_depend_on_profile_name(arch):
    ctx = context('V_WMMA_F16_16X16X16_F16', arch)
    expected = gen_dense_wmma(ctx)
    ctx.arch_name = 'renamed'
    assert gen_dense_wmma(ctx) == expected.replace(arch + '::', 'renamed::')
    ctx.profile.matrix_layout = MatrixLayout.MFMA_ACCUMULATOR
    with pytest.raises(ValueError, match='Unsupported rj-arith matrix layout'):
        gen_dense_wmma(ctx)
