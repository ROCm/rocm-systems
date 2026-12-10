# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Eligibility and determinism of shared operand constructors."""

from dataclasses import replace

import pytest

from amdisa.codegen.operand_constructors import (
    OpcodeClass,
    OperandConstructor,
    instruction_classes,
    shared_layouts,
)

FORM = OperandConstructor(
    base='Vop3',
    base_initializer='Vop3',
    members=(('vdst', '16'), ('src0', '16')),
    body='src_operands_[0] = &src0;',
    file_stem='vop3',
)
WIDE = replace(FORM, members=(('vdst', '32'), ('src0', '32')))
LAYOUT = 'Vop3VdstSrc0Operands'


def opcodes(forms):
    return [
        OpcodeClass(
            name=f'Op{i}',
            operands=form,
            mnemonic=f'"op{i}"',
            callback=f'selected_exec_fn(InstructionExecutionId::Op{i})',
            has_execution_id=True,
            metadata=f'set_amdgpu_operation(operation{i});',
            public=[],
            private=[],
        )
        for i, form in enumerate(forms)
    ]


def test_thresholds_count_only_qualifying_forms():
    assert not shared_layouts(opcodes([FORM] * 15))
    assert not shared_layouts(opcodes([FORM] * 9 + [WIDE] * 7))
    assert shared_layouts(opcodes([FORM] * 16 + [WIDE] * 7)) == {LAYOUT: [FORM]}
    assert shared_layouts(opcodes([FORM] * 8 + [WIDE] * 8)) == {LAYOUT: [FORM, WIDE]}


@pytest.mark.parametrize(
    'other',
    [WIDE, replace(FORM, body=''), replace(FORM, file_stem='vop3_bit')],
)
def test_binding_and_source_group_distinguish_overloads(other):
    ops = opcodes([FORM] * 8 + [other] * 8)
    layouts = shared_layouts(ops)
    assert set(layouts[LAYOUT]) == {FORM, other}
    assert shared_layouts(ops[::-1]) == layouts


@pytest.mark.parametrize(
    'other',
    [
        replace(FORM, members=FORM.members[::-1]),
        replace(FORM, base='Vop1', base_initializer='Vop1'),
    ],
)
def test_layout_requires_identical_base_and_ordered_members(other):
    assert not shared_layouts(opcodes([FORM] * 8 + [other] * 8))
    assert shared_layouts(opcodes([other] * 16 + [FORM] * 16))[LAYOUT] == [FORM]


def test_empty_and_custom_layouts_stay_direct():
    for form in (replace(FORM, members=()), replace(FORM, base='ImageAddress<Vop3>')):
        assert not shared_layouts(opcodes([form] * 16))


def test_model_only_opcode_stays_direct_even_when_siblings_share():
    ops = opcodes([FORM] * 17)
    ops[0] = replace(ops[0], has_execution_id=False, callback='nullptr')
    assert not shared_layouts(ops[:-1])
    _, constructors, shared = instruction_classes(ops)
    assert shared
    direct = str(constructors[0][0])
    assert 'nullptr' in direct and FORM.body in direct
    binding, leaf = map(str, constructors[1])
    assert FORM.body in binding and 'operation1' not in binding
    assert FORM.body not in leaf and 'operation1' in leaf
    assert 'InstructionExecutionId::Op1' in leaf


def test_layout_name_collision_is_diagnosed():
    ops = opcodes([FORM] * 16)
    ops[0] = replace(ops[0], name=LAYOUT)
    with pytest.raises(ValueError, match=LAYOUT):
        shared_layouts(ops)
