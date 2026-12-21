# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Keep rj-arith public names and emitted wave suffixes consistent with BuiltinsAMDGPU."""

from rj_arith_headers import (
    assert_not_routes_symbol,
    assert_routes_symbol,
    assert_routes_to,
    public_headers,
    routes_symbol,
)

import re

import pytest

from amdisa.codegen.execute.rj_arith_names import wave_api


@pytest.mark.parametrize(
    'stem,width,expected',
    [
        (
            'rj_internal_arith_v_wmma_f32_16x16x16_f16',
            32,
            'rj_internal_arith_v_wmma_f32_16x16x16_f16_w32',
        ),
        (
            'rj_internal_arith_v_wmma_f32_16x16x16_f16',
            64,
            'rj_internal_arith_v_wmma_f32_16x16x16_f16_w64',
        ),
        (
            'rj_internal_arith_v_wmma_f32_16x16x16_f16_gfx12',
            32,
            'rj_internal_arith_v_wmma_f32_16x16x16_f16_w32_gfx12',
        ),
        (
            'rj_internal_arith_v_wmma_f32_16x16x16_f16_gfx12',
            64,
            'rj_internal_arith_v_wmma_f32_16x16x16_f16_w64_gfx12',
        ),
        (
            'rj_internal_arith_ds_permute_b32_gfx12',
            64,
            'rj_internal_arith_ds_permute_b32_w64_gfx12',
        ),
        (
            'rj_internal_arith_v_dual_mul_f32_gfx12',
            32,
            'rj_internal_arith_v_dual_mul_f32_w32_gfx12',
        ),
    ],
)
def test_wave_suffix_precedes_architecture(stem, width, expected):
    assert wave_api(stem, width) == expected


def test_all_public_instruction_names_follow_the_convention():
    header = public_headers()
    names = re.findall(r'^int (rj_internal_arith_\w+)\(', header, re.M)
    assert names
    assert len(names) == len(set(names))
    for name in names:
        assert '_rdna' not in name and '_wave' not in name, name
        if name.startswith(('rj_internal_arith_s_', 'rj_internal_arith_v_s_')):
            assert not re.search(r'_w(?:32|64)(?:_|$)', name), name
        else:
            assert re.search(r'_w(?:32|64)(?:_gfx[0-9]+[a-z]?)?$', name), name


def test_exact_routing_helpers_reject_prefix_matches():
    gfx1250_body = (
        'execute(wf, rj_internal_arith_v_cvt_f32_f16_w32_gfx1250, '
        'rj_internal_arith_v_cvt_f32_f16_w64_gfx1250);'
    )
    assert routes_symbol(gfx1250_body, 'rj_internal_arith_v_cvt_f32_f16_w32_gfx1250')
    assert not routes_symbol(gfx1250_body, 'rj_internal_arith_v_cvt_f32_f16_w32_gfx12')
    assert not routes_symbol(gfx1250_body, 'rj_internal_arith_v_cvt_f32_f16_w32')
    assert_routes_to(gfx1250_body, 'rj_internal_arith_v_cvt_f32_f16', '_gfx1250')
    assert_not_routes_symbol(gfx1250_body, 'rj_internal_arith_v_cvt_f32_f16_w32_gfx12')
    with pytest.raises(
        AssertionError, match='rj_internal_arith_v_cvt_f32_f16_w32_gfx12 not routed'
    ):
        assert_routes_symbol(gfx1250_body, 'rj_internal_arith_v_cvt_f32_f16_w32_gfx12')
    with pytest.raises(
        AssertionError,
        match='rj_internal_arith_v_cvt_f32_f16_w32_gfx1250 unexpectedly routed',
    ):
        assert_not_routes_symbol(
            gfx1250_body, 'rj_internal_arith_v_cvt_f32_f16_w32_gfx1250'
        )

    gfx942_body = 'execute(wf, rj_internal_arith_v_add_f16_w32_gfx942, rj_internal_arith_v_add_f16_w64_gfx942);'
    assert not routes_symbol(gfx942_body, 'rj_internal_arith_v_add_f16_w64')
    with pytest.raises(
        AssertionError, match='rj_internal_arith_v_add_f16_w64 not routed'
    ):
        assert_routes_symbol(gfx942_body, 'rj_internal_arith_v_add_f16_w64')

    gfx10_body = 'execute(wf, rj_internal_arith_v_fma_f16_w32_gfx10, rj_internal_arith_v_fma_f16_w64_gfx10);'
    assert not routes_symbol(gfx10_body, 'rj_internal_arith_v_fma_f16_w32')
    with pytest.raises(
        AssertionError, match='rj_internal_arith_v_fma_f16_w32 not routed'
    ):
        assert_routes_to(gfx10_body, 'rj_internal_arith_v_fma_f16')
