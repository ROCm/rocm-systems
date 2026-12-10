# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Generate shared operand constructors without merging concrete opcode types."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import cgen

# A shared constructor adds a call. Its polymorphic base also adds a vtable,
# RTTI and relocations, so amortize both costs across common forms only.
_MIN_OPCODES_PER_CONSTRUCTOR = 8
_MIN_OPCODES_PER_LAYOUT = 16


@dataclass(frozen=True)
class OperandConstructor:
    """Everything that must match to reuse an operand binding implementation.

    Binding runs while the base is under construction. It must use only the
    encoding and operands. Put code requiring the concrete opcode in metadata.
    """

    base: str
    base_initializer: str
    members: tuple[tuple[str, str], ...]
    body: str
    file_stem: str | None

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.members)

    def initializers(self, mnemonic: str, callback: str) -> str:
        return ', '.join(
            [
                f'{self.base_initializer}({mnemonic}, '
                f'reinterpret_cast<const OpEncoding*>(inst), {callback})',
                *(f'{name}({args})' for name, args in self.members),
            ]
        )


@dataclass
class OpcodeClass:
    name: str
    operands: OperandConstructor
    mnemonic: str
    callback: str
    has_execution_id: bool
    metadata: str
    public: list[object]
    private: list[object]


def shared_layouts(opcodes: list[OpcodeClass]) -> dict[str, list[OperandConstructor]]:
    """Group common binding implementations by their ordered C++ declarations."""
    counts = Counter(op.operands for op in opcodes if op.has_execution_id)
    layouts = defaultdict(list)
    for form, count in counts.items():
        # Custom image bases already implement their own layout.
        if (
            form.members
            and form.base == form.base_initializer
            and count >= _MIN_OPCODES_PER_CONSTRUCTOR
        ):
            layouts[form.base, form.fields].append(form)

    names = {op.name for op in opcodes}
    result = {}
    for (base, fields), forms in sorted(layouts.items()):
        if sum(counts[form] for form in forms) < _MIN_OPCODES_PER_LAYOUT:
            continue
        name = (
            base
            + ''.join(field.title().replace('_', '') for field in fields)
            + 'Operands'
        )
        if name in names:
            raise ValueError(f'duplicate operand layout name: {name}')
        names.add(name)
        # Reordering opcodes must not rename bases or renumber their overloads.
        result[name] = sorted(
            forms,
            key=lambda form: (
                form.members,
                form.body,
                form.file_stem is not None,
                form.file_stem,
            ),
        )
    return result


def instruction_classes(
    opcodes: list[OpcodeClass],
) -> tuple[list[object], list[list[object]], bool]:
    """Return header declarations and constructor definitions in opcode order."""
    layouts = shared_layouts(opcodes)
    classes = []
    shared = {}
    definitions = {}
    if layouts:
        classes.append(cgen.Statement('enum class InstructionExecutionId : size_t'))
    for name, forms in layouts.items():
        declarations = [cgen.Line('protected:')]
        for index, form in enumerate(forms):
            shared[form] = name, index
            signature = (
                f'{name}(std::in_place_index_t<{index}>, std::string_view mnemonic, '
                'const MachineInst *inst, InstructionExecutionId id)'
            )
            declarations.append(cgen.Statement(signature))
            initializers = form.initializers('mnemonic', 'selected_exec_fn(id)')
            definitions[form] = cgen.Line(
                f'{name}::{signature} : {initializers} {{{form.body}}}'
            )
        declarations.append(cgen.Line('public:'))
        declarations.extend(
            cgen.Statement(f'Operand {field}') for field in forms[0].fields
        )
        classes.append(cgen.Struct(f'{name} : public {forms[0].base}', declarations))

    constructors = []
    for op in opcodes:
        form = op.operands
        impls = []
        if op.has_execution_id and form in shared:
            base, index = shared[form]
            # Keep each implementation in its original source group, which
            # may provide helpers private to that translation unit.
            if form in definitions:
                impls.append(definitions.pop(form))
            initializers = (
                f'{base}(std::in_place_index<{index}>, {op.mnemonic}, inst, '
                f'InstructionExecutionId::{op.name})'
            )
            fields = []
            body = ''
        else:
            base = form.base
            initializers = form.initializers(op.mnemonic, op.callback)
            fields = [cgen.Statement(f'Operand {field}') for field in form.fields]
            body = form.body
        classes.append(
            cgen.Struct(
                f'{op.name} : public {base}', [*op.public, *fields, *op.private]
            )
        )
        impls.append(
            cgen.Line(
                f'{op.name}::{op.name}(const MachineInst *inst) : {initializers} '
                f'{{{body}{op.metadata}}}'
            )
        )
        constructors.append(impls)
    return classes, constructors, bool(layouts)
