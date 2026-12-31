# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import xml.etree.ElementTree as elem_tree
import os
from dataclasses import replace
from functools import cache, lru_cache
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from amdisa.__main__ import (
    _collect_shared_execute_body_variants,
    _run,
    _unshared_execute_keys_from_variants,
)
from amdisa.codegen import CodeGenerator
from amdisa.codegen._generator import _ImageInstructionForm
from amdisa.codegen.config import CodegenConfig
from amdisa.codegen.execute import ExecuteContext
from amdisa.codegen.execute.vector_special import (
    gen_vector_movrel,
)
from amdisa.codegen.execute.matrix import gen_mfma as emit_mfma
from rj_arith_headers import (
    assert_not_routes_symbol,
    assert_routes_symbol,
    assert_routes_to,
)
from amdisa.cross_isa import CrossIsaAnalyzer
from amdisa.gpuisa import Instruction, Operand
from amdisa.isa_profile import (
    Cdna1Profile,
    Cdna2Profile,
    Cdna4Profile,
    CdnaProfile,
    Cdna5Profile,
    DppOpcodeRule,
    MatrixLayout,
    Rdna1Profile,
    Rdna2Profile,
    Rdna3_5Profile,
    Rdna3Profile,
    Rdna4Profile,
    SwmmacLayout,
)
from amdisa.parser import Parser
from amdisa.semantics import (
    INTEGER_RESULT_OPERATIONS,
    InstructionSemantics,
    derive_all_semantics,
    derive_semantics,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[6]


def _mrisa_dir() -> Path:
    default = _repo_root() / 'shared' / 'machine-readable-isa' / 'isa'
    return Path(os.environ.get('MRISA_PATH', default))


@cache
def _matrix_signatures(arch_name):
    """Use real operand widths so emitter tests reach the production binding."""
    spec = Parser(
        str(_mrisa_dir() / f'amdgpu_isa_{arch_name}.xml'), _profile_for_arch(arch_name)
    ).parse()
    return {inst.name: inst for enc in spec.inst_encodings for inst in enc.insts}


def _gen_mfma(
    inst: Instruction,
    arch_name: str,
    profile=None,
    enc_field_names: set[str] | None = None,
    op_sel_hi_2_expr: str = 'inst_.op_sel_hi_2',
) -> str:
    profiles = {
        'cdna1': Cdna1Profile,
        'cdna2': Cdna2Profile,
        'cdna3': CdnaProfile,
        'cdna4': CdnaProfile,
        'rdna3': Rdna3Profile,
        'rdna3_5': Rdna3_5Profile,
        'rdna4': Rdna4Profile,
        'cdna5': Cdna5Profile,
    }
    profile = profile or profiles[arch_name]()
    if not inst.operands and arch_name in profiles:
        inst = _matrix_signatures(arch_name).get(inst.name, inst)
    return emit_mfma(
        ExecuteContext(
            inst=inst,
            sem=InstructionSemantics(inst.name, 'mfma'),
            dst_ops=['vdst'],
            src_ops=['src0', 'src1', 'src2'],
            profile=profile,
            enc_name=inst.enc_name,
            is_vop3=True,
            has_abs=False,
            arch_name=arch_name,
            enc_field_names=set() if enc_field_names is None else enc_field_names,
            op_sel_hi_2_expr=op_sel_hi_2_expr,
        )
    )


def _matrix_profile(
    *,
    uses_vgpr_msb_indexing: bool = False,
    swmmac_layout: SwmmacLayout = SwmmacLayout.NONE,
    matrix_layout: MatrixLayout = MatrixLayout.MFMA_ACCUMULATOR,
    wave_size: int = 64,
    wave_size_max: int | None = None,
    supports_gpr_idx: bool = False,
    uses_rj_arith_matrix: bool = False,
    tied_destination_def_widths: dict[str, int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        uses_rj_arith_matrix=uses_rj_arith_matrix,
        uses_vgpr_msb_indexing=uses_vgpr_msb_indexing,
        swmmac_layout=swmmac_layout,
        matrix_layout=matrix_layout,
        wave_size=wave_size,
        wave_size_max=wave_size if wave_size_max is None else wave_size_max,
        supports_gpr_idx=supports_gpr_idx,
        tied_destination_def_widths=tied_destination_def_widths or {},
    )


def _matrix_profile_for_arch(
    arch_name: str,
    *,
    uses_vgpr_msb_indexing: bool,
) -> SimpleNamespace:
    if arch_name == 'cdna5':
        return _matrix_profile(
            uses_vgpr_msb_indexing=uses_vgpr_msb_indexing,
            swmmac_layout=SwmmacLayout.FIXED_WAVE,
            tied_destination_def_widths=Cdna5Profile().tied_destination_def_widths,
            matrix_layout=MatrixLayout.WMMA_SPLIT_K,
            wave_size=32,
            wave_size_max=32,
        )
    if arch_name == 'rdna4':
        return _matrix_profile(
            uses_rj_arith_matrix=True,
            uses_vgpr_msb_indexing=uses_vgpr_msb_indexing,
            swmmac_layout=SwmmacLayout.RUNTIME_WAVE,
            matrix_layout=MatrixLayout.WMMA_SPLIT_K,
            wave_size=32,
            wave_size_max=64,
        )
    if arch_name in ('rdna3', 'rdna3_5'):
        return _matrix_profile(
            uses_rj_arith_matrix=True,
            uses_vgpr_msb_indexing=uses_vgpr_msb_indexing,
            matrix_layout=MatrixLayout.WMMA_REPLICATED_HALFWAVE,
            wave_size=32,
            wave_size_max=64,
        )
    return _matrix_profile(uses_vgpr_msb_indexing=uses_vgpr_msb_indexing)


@pytest.fixture
def amdgpu_root(rocjitsu_source_root: Path) -> Path:
    return (
        rocjitsu_source_root
        / 'lib'
        / 'rocjitsu'
        / 'src'
        / 'rocjitsu'
        / 'isa'
        / 'arch'
        / 'amdgpu'
    )


@pytest.fixture
def amdgpu_generated_root(amdgpu_root: Path) -> Path:
    return amdgpu_root / 'generated'


@pytest.fixture
def execute_shared_path(amdgpu_generated_root: Path) -> Path:
    return amdgpu_generated_root / 'shared' / 'execute_shared.h'


@pytest.fixture
def gfx1250_generated_root(amdgpu_generated_root: Path) -> Path:
    profile = Cdna5Profile()
    assert profile.generated_arch_name is not None
    return amdgpu_generated_root / _generated_dir_name(profile.generated_arch_name)


def _generated_dir_name(arch_name: str) -> str:
    profile = Cdna5Profile()
    if arch_name in ('gfx1250', profile.generated_arch_name):
        assert profile.generated_dir_name is not None
        return profile.generated_dir_name
    return arch_name


def _profile_for_arch(arch_name: str):
    profile_types = {
        'cdna1': Cdna1Profile,
        'cdna2': Cdna2Profile,
        'cdna3': CdnaProfile,
        'cdna4': Cdna4Profile,
        'rdna1': Rdna1Profile,
        'rdna2': Rdna2Profile,
        'rdna3': Rdna3Profile,
        'rdna3_5': Rdna3_5Profile,
        'rdna4': Rdna4Profile,
        'cdna5': Cdna5Profile,
        'gfx1250': Cdna5Profile,
    }
    return profile_types[arch_name]()


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2', 'rdna3', 'rdna3_5'])
def test_sopk_wait_threshold_uses_the_architectural_operands(
    arch, amdgpu_generated_root
):
    source = (amdgpu_generated_root / arch / 'sopk_exec.cpp').read_text()
    for counter in ('vmcnt', 'vscnt', 'expcnt', 'lgkmcnt'):
        body = _generated_function_body(
            source, f'void SWaitcnt{counter.capitalize()}Sopk::execute_impl('
        )
        assert ('read_scalar(sdst) +' in body) == (arch in ('rdna1', 'rdna2'))
        assert (
            f'.{counter} = static_cast<uint8_t>(threshold & amdgpu::WaitCounters::{counter.upper()}_MAX)'
            in body
        )


@pytest.mark.parametrize('arch', ['rdna4', 'cdna5'])
def test_combined_wait_decodes_each_counter_from_its_encoded_byte(
    arch, amdgpu_generated_root
):
    spec = Parser(
        str(_mrisa_dir() / f'amdgpu_isa_{arch}.xml'), _profile_for_arch(arch)
    ).parse()
    semantics = derive_all_semantics(spec)
    generator = CodeGenerator(spec, '', semantics)
    sopp = next(
        encoding for encoding in spec.inst_encodings if encoding.enc_name == 'ENC_SOPP'
    )
    source = (amdgpu_generated_root / arch / 'sopp_exec.cpp').read_text()
    for op, cls, counter in (
        ('S_WAIT_LOADCNT_DSCNT', 'SWaitLoadcntDscntSopp', 'vmcnt'),
        ('S_WAIT_STORECNT_DSCNT', 'SWaitStorecntDscntSopp', 'vscnt'),
    ):
        inst = next(inst for inst in sopp.insts if inst.name == op)
        emitted = generator._gen_execute_body(
            inst, semantics.instructions[op], sopp.enc_name
        )
        body = _generated_function_body(source, f'void {cls}::execute_impl(')
        assert ''.join(emitted.split()) in ''.join(body.split())
        assert (
            f'.{counter} = static_cast<uint8_t>((imm >> 8) & amdgpu::WaitCounters::{counter.upper()}_MAX)'
            in body
        )
        assert (
            '.dscnt = static_cast<uint8_t>(imm & amdgpu::WaitCounters::DSCNT_MAX)'
            in body
        )


@pytest.mark.parametrize(
    'arch_name',
    (
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
        'rdna1',
        'rdna2',
        'rdna3',
        'rdna3_5',
        'rdna4',
    ),
)
def test_shared_scalar_pair_selector_contract_matches_in_tree_isas(
    arch_name: str,
) -> None:
    spec = Parser(
        str(_mrisa_dir() / f'amdgpu_isa_{arch_name}.xml'),
        _profile_for_arch(arch_name),
    ).parse()

    CodeGenerator(spec, '')._validate_shared_scalar_pair_selector_contract()


def test_shared_scalar_pair_selector_contract_rejects_value_drift() -> None:
    arch_name = 'cdna4'
    spec = Parser(
        str(_mrisa_dir() / f'amdgpu_isa_{arch_name}.xml'),
        _profile_for_arch(arch_name),
    ).parse()
    selector = next(
        item for item in spec.opnd_selectors if item.operand_type == 'OPR_SSRC'
    )
    selector.op_sel_vals = [
        (name, '105' if name == 'OPR_SSRC_VCC_LO' else value)
        for name, value in selector.op_sel_vals
    ]

    with pytest.raises(ValueError, match=r'OPR_SSRC_VCC_LO=106'):
        CodeGenerator(spec, '')._validate_shared_scalar_pair_selector_contract()


def gen_mfma(
    inst: Instruction,
    dst: list[str],
    src: list[str],
    arch_name: str,
    *,
    supports_gpr_idx: bool | None = None,
    enc_field_names: set[str] | None = None,
    op_sel_hi_2_expr: str = 'inst_.op_sel_hi_2',
) -> str:
    """Call the matrix emitter with the selected ISA profile capability."""
    profile = _profile_for_arch(arch_name)
    if supports_gpr_idx is not None:
        profile = _matrix_profile(
            uses_rj_arith_matrix=profile.uses_rj_arith_matrix,
            tied_destination_def_widths=profile.tied_destination_def_widths,
            uses_vgpr_msb_indexing=profile.uses_vgpr_msb_indexing,
            swmmac_layout=profile.swmmac_layout,
            matrix_layout=profile.matrix_layout,
            wave_size=profile.wave_size,
            wave_size_max=profile.wave_size_max,
            supports_gpr_idx=supports_gpr_idx,
        )
    return _gen_mfma(
        inst,
        arch_name,
        profile,
        enc_field_names=enc_field_names,
        op_sel_hi_2_expr=op_sel_hi_2_expr,
    )


@pytest.fixture
def rdna4_generated_root(amdgpu_generated_root: Path) -> Path:
    return amdgpu_generated_root / 'rdna4'


@pytest.fixture
def cdna4_generated_root(amdgpu_generated_root: Path) -> Path:
    return amdgpu_generated_root / 'cdna4'


def _shared_execute_body(
    execute_shared: str, name: str, next_name: str | None = None
) -> str:
    start = execute_shared.index(f'inline void execute_{name}')
    if next_name is None:
        return execute_shared[start : execute_shared.index('\n}', start) + 2]
    end_marker = f'inline void execute_{next_name}' if next_name else '\n}\n'
    end = execute_shared.index(end_marker, start)
    return execute_shared[start:end]


def _generated_method_body(cpp: str, class_name: str, next_class_name: str) -> str:
    start = cpp.index(f'void {class_name}::execute_impl')
    end_markers = (
        f'{next_class_name}::{next_class_name}',
        f'void {next_class_name}::execute_impl',
    )
    end = min(
        cpp.index(marker, start) for marker in end_markers if marker in cpp[start:]
    )
    return cpp[start:end]


def _generated_function_body(cpp: str, signature: str) -> str:
    start = cpp.index(signature)
    opening = cpp.index('{', start)
    depth = 0
    for offset, char in enumerate(cpp[opening:], start=opening):
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return cpp[start : offset + 1]
    raise AssertionError(f'unterminated generated function: {signature}')


def _generated_class_body(header: str, class_name: str) -> str:
    start = header.index(f'class {class_name} ')
    end = header.index('\n};', start)
    return header[start : end + 3]


def _generated_inline_method_body(header: str, class_name: str, signature: str) -> str:
    return _generated_function_body(
        _generated_class_body(header, class_name), signature
    )


def test_gfx1250_addtid_uses_m0_byte_base_addresses(
    gfx1250_generated_root: Path,
) -> None:
    vds = (gfx1250_generated_root / 'vds_exec.cpp').read_text()
    store_body = _generated_method_body(
        vds, 'DsStoreAddtidB32Vds', 'DsLoadAddtidB32Vds'
    )
    load_body = _generated_method_body(vds, 'DsLoadAddtidB32Vds', 'DsPermuteB32Vds')
    for body in (store_body, load_body):
        assert 'uint32_t byte_base = (m0 & 0xfffffu) + offset;' in body
        assert 'byte_base + lane * 4u + wf.lds_base()' in body
        assert 'ds_stride_bytes' not in body


def test_gfx1250_returning_two_address_exchange_b32_uses_dual_atomic_state(
    gfx1250_generated_root: Path,
) -> None:
    vds = (gfx1250_generated_root / 'vds_exec.cpp').read_text()
    body = _generated_method_body(
        vds,
        'DsStorexchg2addrRtnB32Vds',
        'DsStorexchg2addrStride64RtnB32Vds',
    )
    assert 'd->wf_size = wf.wf_size();' in body
    assert 'd->ds2_active = true;' in body
    assert 'd->ds2_per_lane_addr[lane]' in body
    assert 'd->ds2_store_data' in body
    assert 'd->ds2_dst_reg_base' in body


def test_gfx1250_profile_scopes_special_ds_semantics() -> None:
    names = (
        'DS_STORE_ADDTID_B32',
        'DS_STOREXCHG_2ADDR_RTN_B32',
        'DS_STOREXCHG_2ADDR_RTN_B64',
        'DS_STOREXCHG_2ADDR_STRIDE64_RTN_B32',
        'DS_STOREXCHG_2ADDR_STRIDE64_RTN_B64',
    )

    def semantics_for(profile):
        spec = SimpleNamespace(
            profile=profile,
            inst_encodings=[
                SimpleNamespace(
                    enc_name='ENC_VDS',
                    insts=[SimpleNamespace(name=name) for name in names],
                )
            ],
        )
        return derive_all_semantics(spec)

    gfx1250 = semantics_for(Cdna5Profile())
    assert Cdna5Profile().ds_addtid_m0_base_bits == 20
    assert gfx1250['DS_STORE_ADDTID_B32'].semantic_class == 'ds_write_addtid'
    for name in names[1:]:
        assert gfx1250[name].semantic_class == 'ds_atomic2'
        assert gfx1250[name].operation == 'swap'

    rdna4 = semantics_for(Rdna4Profile())
    assert Rdna4Profile().ds_addtid_m0_base_bits == 16
    assert rdna4['DS_STORE_ADDTID_B32'].semantic_class == 'ds_write_addtid'
    for name in names[1:]:
        assert rdna4[name].semantic_class == 'ds_atomic2'


@pytest.mark.parametrize(
    ('profile', 'expected_kind'),
    [
        (Cdna4Profile(), 3),
        (Rdna4Profile(), 6),
        (Cdna5Profile(), 7),
    ],
)
def test_b8_transpose_aliases_share_profile_routing(profile, expected_kind) -> None:
    names = ('DS_LOAD_TR8_B64', 'DS_LOAD_B64_TR_B8', 'DS_LOAD_TR_B64')
    spec = SimpleNamespace(
        profile=profile,
        inst_encodings=[
            SimpleNamespace(
                enc_name='ENC_VDS',
                insts=[SimpleNamespace(name=name) for name in names],
            )
        ],
    )

    semantics = derive_all_semantics(spec)

    assert {semantics[name].transpose_kind for name in names} == {expected_kind}


@pytest.mark.parametrize(
    ('profile', 'arch', 'encoding', 'name', 'class_name', 'expected_kind'),
    [
        (Cdna4Profile(), 'cdna4', 'ds', 'DS_READ_B64_TR_B4', 'DsReadB64TrB4Ds', 8),
        (Cdna4Profile(), 'cdna4', 'ds', 'DS_READ_B96_TR_B6', 'DsReadB96TrB6Ds', 9),
        (Cdna5Profile(), 'cdna5', 'vds', 'DS_LOAD_TR4_B64', 'DsLoadTr4B64Vds', 1),
        (Cdna5Profile(), 'cdna5', 'vds', 'DS_LOAD_TR6_B96', 'DsLoadTr6B96Vds', 2),
    ],
)
def test_subbyte_transpose_selects_architecture_layout(
    profile, arch, encoding, name, class_name, expected_kind
) -> None:
    spec = SimpleNamespace(
        profile=profile,
        inst_encodings=[
            SimpleNamespace(
                enc_name=f'ENC_{encoding.upper()}',
                insts=[SimpleNamespace(name=name)],
            )
        ],
    )
    assert derive_all_semantics(spec)[name].transpose_kind == expected_kind

    generated = (
        _repo_root()
        / 'emulation/rocjitsu/lib/rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    cpp = (generated / arch / f'{encoding}_exec.cpp').read_text()
    body = cpp.split(f'void {class_name}::execute_impl(', 1)[1].split('\n}', 1)[0]
    assert f'd->transpose = {expected_kind};' in body


@pytest.mark.parametrize(
    ('profile', 'expected_kind'),
    [
        (Cdna4Profile(), 6),
        (Rdna4Profile(), 6),
        (Cdna5Profile(), 6),
    ],
)
def test_global_b8_transpose_aliases_share_profile_routing(
    profile, expected_kind
) -> None:
    names = (
        'GLOBAL_LOAD_TR8_B64',
        'GLOBAL_LOAD_B64_TR_B8',
        'GLOBAL_LOAD_TR_B64',
    )
    spec = SimpleNamespace(
        profile=profile,
        inst_encodings=[
            SimpleNamespace(
                enc_name='ENC_VGLOBAL',
                insts=[SimpleNamespace(name=name) for name in names],
            )
        ],
    )

    semantics = derive_all_semantics(spec)

    assert profile.global_b8_transpose_kind == expected_kind
    assert {semantics[name].transpose_kind for name in names} == {expected_kind}


def test_global_b8_transpose_kind_can_be_overridden_by_profile() -> None:
    class GlobalB8Kind3Profile(Cdna5Profile):
        @property
        def global_b8_transpose_kind(self) -> int:
            return 3

    sem = derive_semantics('GLOBAL_LOAD_TR8_B64', 'ENC_VGLOBAL', GlobalB8Kind3Profile())

    assert sem is not None
    assert sem.transpose_kind == 3


def test_gfx1250_ds_b8_transpose_uses_profile_routing(
    gfx1250_generated_root: Path,
) -> None:
    vds = (gfx1250_generated_root / 'vds_exec.cpp').read_text()
    body = _generated_method_body(vds, 'DsLoadTr8B64Vds', 'DsLoadB96Vds')
    assert 'd->transpose = 7;' in body


@pytest.mark.parametrize(
    ('name', 'elem_size', 'scale', 'dst_dwords'),
    [
        ('DS_STOREXCHG_2ADDR_RTN_B32', 4, '4U', 1),
        ('DS_STOREXCHG_2ADDR_STRIDE64_RTN_B32', 4, '256U', 1),
        ('DS_STOREXCHG_2ADDR_RTN_B64', 8, '8U', 2),
        ('DS_STOREXCHG_2ADDR_STRIDE64_RTN_B64', 8, '512U', 2),
    ],
)
def test_gfx1250_dual_atomic_generator_covers_each_variant(
    name: str, elem_size: int, scale: str, dst_dwords: int
) -> None:
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='cdna5', profile=Cdna5Profile())
    codegen._vgpr_base_expr = lambda operand, **_kwargs: operand
    codegen._append_wait_counter_type = (
        lambda lines, _sem, *_args, **_kwargs: lines.append(
            '  d->wait_counter_type = amdgpu::WaitCounterType::DSCNT;'
        )
    )
    sem = InstructionSemantics(
        name, 'ds_atomic2', operation='swap', elem_size=elem_size, num_elems=1
    )
    body = codegen._gen_ds_atomic2([], [], sem)
    assert f'amdgpu::ds_address(wf.lds_base(), base, inst_.offset0 * {scale})' in body
    assert f'amdgpu::ds_address(wf.lds_base(), base, inst_.offset1 * {scale})' in body
    assert f'd->ds2_dst_reg_base = vdst + {dst_dwords};' in body
    assert 'd->ds2_active = true;' in body
    assert 'd->ds2_store_data' in body


@lru_cache(maxsize=2)
def _shared_constructor_bodies(cpp: str) -> dict[tuple[str, str], str]:
    # Profile checks visit thousands of opcodes in the same source.
    signatures = re.finditer(
        r'^(\w+Operands)::\s*\1\(\s*std::in_place_index_t<(\d+)>', cpp, re.MULTILINE
    )
    return {
        match.groups(): cpp[match.start() : cpp.index('\n\n', match.end())]
        for match in signatures
    }


def _with_shared_binding(cpp: str, body: str) -> str:
    owner = re.search(r'\)\s*:\s*(\w+Operands)\(\s*std::in_place_index<(\d+)>', body)
    if owner:
        return _shared_constructor_bodies(cpp)[owner.groups()] + '\n' + body
    return body


def _generated_constructor_body(cpp: str, class_name: str) -> str:
    start = cpp.index(f'{class_name}::{class_name}(')
    body = cpp[start : cpp.index('\n\n', start)]
    return _with_shared_binding(cpp, body)


def test_generated_operand_cannot_overwrite_an_atomic_return_view(tmp_path: Path):
    spec = Parser(str(_mrisa_dir() / 'amdgpu_isa_cdna4.xml'), Cdna4Profile()).parse()
    smem = spec.encoding_map['ENC_SMEM']
    inst = next(i for i in smem.insts if i.name == 'S_ATOMIC_CMPSWAP')
    # The generator already adds a narrower sdata_return operand for sdata.
    data = next(op for op in inst.operands if op.name == 'sdata')
    inst.operands.append(
        replace(data, name='sdata_return', order=len(inst.operands) + 1)
    )
    generator = CodeGenerator(spec, str(tmp_path), derive_all_semantics(spec))
    with pytest.raises(
        ValueError, match='S_ATOMIC_CMPSWAP.*duplicate operand.*sdata_return'
    ):
        generator.gen_insts()


def test_shared_bindings_do_not_dispatch_on_the_opcode(amdgpu_generated_root: Path):
    instruction = (amdgpu_generated_root.parents[2] / 'instruction.h').read_text()
    virtuals = set(re.findall(r'\bvirtual\s+[^;{()]+?\s+(\w+)\s*\(', instruction))
    assert 'disassemble' in virtuals
    for path in amdgpu_generated_root.glob('*/*.cpp'):
        if '_exec' in path.stem:
            continue
        for form, body in _shared_constructor_bodies(path.read_text()).items():
            # The leaf vtable is not active yet. Do not let the object escape
            # or call an instruction override from an initializer or binding.
            tokens = set(re.findall(r'\w+', body))
            assert not tokens.intersection(virtuals | {'this', 'execute'}), (path, form)


def _generated_opcode_classes(header: str):
    operands = {}
    for name, base, body in re.findall(
        r'^class (\w+)\s*:\s*public\s+(\w+)\s*\{(.*?)^\};', header, re.S | re.M
    ):
        if name.endswith('Operands'):
            operands[name] = (base, body)
            continue
        if base.endswith('Operands'):
            base, members = operands[base]
            body = members + '\n' + body
        yield name, base, body


def test_compare_operand_sharing_keeps_opcode_identity(amdgpu_generated_root: Path):
    model = (amdgpu_generated_root / 'rdna4' / 'vopc.cpp').read_text()
    signature = re.compile(r'(\w+Operands)::\s*\1\(\s*std::in_place_index_t<(\d+)>')
    forms = []
    for predicate in ('Lt', 'Eq', 'Ge'):
        name = f'VCmp{predicate}F16Vopc'
        body = _generated_constructor_body(model, name)
        owner = signature.match(body)
        assert owner is not None
        forms.append(owner.groups())
        assert f'"v_cmp_{predicate.lower()}_f16_e32"' in body
        assert f'InstructionExecutionId::{name}' in body
        assert f'amdgpu::Operation::V_CMP_{predicate.upper()}_F16' in body
        assert 'src_operands_[0] = &src0;' in body
    assert len(set(forms)) == 1
    wider = signature.match(_generated_constructor_body(model, 'VCmpLtF32Vopc'))
    assert wider is not None
    assert wider.group(1) == forms[0][0]
    assert wider.group(2) != forms[0][1]


def _generated_bool_method_body(cpp: str, class_name: str, method: str) -> str:
    start = cpp.index(f'bool {class_name}::{method}() const')
    end = cpp.index('\n\n', start)
    return cpp[start:end]


def _generated_decode_body(cpp: str, class_name: str) -> str:
    # Generated files declare every decoder before defining it.  Select the
    # definition, including when several numbered model shards are combined.
    start = cpp.rindex(f'DecodeResult decode{class_name}(')
    end = cpp.index('\n}\n} // namespace detail', start)
    return cpp[start : end + 2]


def _generated_split_model_source(arch_root: Path, stem: str) -> str:
    """Read every numbered model shard for one logical generated source."""
    paths = sorted(arch_root.glob(f'{stem}.cpp')) + sorted(
        arch_root.glob(f'{stem}_[0-9]*.cpp')
    )
    assert paths
    return '\n'.join(path.read_text() for path in paths)


def _execution_source_path(path: Path, profile) -> Path:
    """Return the source containing execution bodies for a generated file."""
    if not profile.split_execution_sources:
        return path

    stem = path.stem
    if stem.rsplit('_', 1)[-1].isdigit():
        stem = stem.rsplit('_', 1)[0]
    if stem.startswith('vop3_'):
        stem = stem.replace('vop3_', 'vop3_exec_', 1)
    elif stem.startswith('vopc_'):
        stem = stem.replace('vopc_', 'vopc_exec_', 1)
    else:
        stem += '_exec'
    return path.with_name(f'{stem}.cpp')


def test_gfx1250_vop3_generated_definition_inventory_is_exact(
    amdgpu_generated_root: Path,
):
    arch_root = amdgpu_generated_root / _generated_dir_name('gfx1250')
    header = (arch_root / 'vop3.h').read_text()
    declared = {
        name
        for name, base, _ in _generated_opcode_classes(header)
        if base.startswith('Vop3')
    }
    vop3_sources = sorted(arch_root.glob('vop3*.cpp'))
    model_sources = '\n'.join(
        path.read_text()
        for path in vop3_sources
        if (path.stem == 'vop3' or path.stem.startswith('vop3_'))
        and not path.stem.startswith('vop3_exec')
    )
    execute_sources = '\n'.join(
        path.read_text() for path in vop3_sources if path.stem.startswith('vop3_exec')
    )
    constructors = set(
        re.findall(r'^(\w+)::\1\(const MachineInst \*inst', model_sources, re.MULTILINE)
    )
    execute_definitions = set(
        re.findall(r'^void (\w+)::execute_impl\(', execute_sources, re.MULTILINE)
    )

    assert declared == constructors, (
        f'missing constructors: {sorted(declared - constructors)}; '
        f'orphan constructors: {sorted(constructors - declared)}'
    )
    assert declared == execute_definitions, (
        f'missing execute definitions: {sorted(declared - execute_definitions)}; '
        f'orphan execute definitions: {sorted(execute_definitions - declared)}'
    )


def test_gfx1250_model_sources_do_not_include_execution_headers(
    amdgpu_root: Path,
    gfx1250_generated_root: Path,
):
    forbidden_includes = (
        '#include "rocjitsu/vm/',
        '#include "rocjitsu/isa/arch/amdgpu/cdna5/addr_calc.h"',
        '#include "rocjitsu/isa/arch/amdgpu/cdna5/mma_exec.h"',
        '#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"',
        '#include "rocjitsu/isa/arch/amdgpu/generated/shared/execute_shared.h"',
        '#include "rocjitsu/isa/arch/amdgpu/shared/operand_adapters.h"',
        '#include "rocjitsu/isa/arch/amdgpu/shared/tensor_dma.h"',
    )
    model_sources = [
        path
        for path in sorted(gfx1250_generated_root.glob('*.cpp'))
        if '_exec' not in path.stem and path.name != 'addr_calc.cpp'
    ]

    assert model_sources
    for path in model_sources:
        source = path.read_text()
        for forbidden in forbidden_includes:
            assert forbidden not in source, f'{path.name} includes {forbidden}'

    for header_name in ('operand.h', 'encodings.h'):
        header = (gfx1250_generated_root / header_name).read_text()
        assert '#include "rocjitsu/vm/' not in header
        assert 'shared/dpp_sdwa_ops.h' not in header

    isa_header = (amdgpu_root / 'cdna5' / 'isa.h').read_text()
    assert '#include "rocjitsu/vm/' not in isa_header
    assert 'shared/dpp_sdwa_ops.h' not in isa_header


def test_generated_execution_helper_includes_are_scoped(
    amdgpu_generated_root: Path,
    gfx1250_generated_root: Path,
    execute_shared_path: Path,
):
    fp_include = '#include "rocjitsu/isa/arch/amdgpu/shared/fp_mode.h"'

    for path in (
        gfx1250_generated_root / 'smem_exec.cpp',
        amdgpu_generated_root / 'cdna4' / 'smem_exec.cpp',
    ):
        source = path.read_text()
        assert fp_include not in source, path

    # Unary, binary and dual CDNA math now use rj-arith.
    assert fp_include not in (gfx1250_generated_root / 'vop2_exec.cpp').read_text()
    assert fp_include not in (gfx1250_generated_root / 'vop1_exec.cpp').read_text()
    assert fp_include not in (gfx1250_generated_root / 'vopd_exec.cpp').read_text()

    shared = execute_shared_path.read_text()
    assert fp_include not in shared


def test_gfx1250_model_include_graph_does_not_reach_vm(
    rocjitsu_include_roots,
    gfx1250_generated_root: Path,
):
    model_sources = [
        path
        for path in sorted(gfx1250_generated_root.glob('*.cpp'))
        if '_exec' not in path.stem and path.name != 'addr_calc.cpp'
    ]
    pending = [(path, [path]) for path in model_sources]
    visited = set()

    while pending:
        path, chain = pending.pop()
        if path in visited:
            continue
        visited.add(path)

        for line in path.read_text().splitlines():
            stripped = line.strip()
            if not stripped.startswith('#include "'):
                continue
            include = stripped.removeprefix('#include "').split('"', 1)[0]
            assert not include.startswith(('rocjitsu/vm/', 'simdojo/')), (
                'model include graph reaches execution header: '
                + ' -> '.join(item.name for item in chain)
                + f' -> {include}'
            )
            resolved = next(
                (
                    root / include
                    for root in rocjitsu_include_roots
                    if (root / include).is_file()
                ),
                None,
            )
            if resolved is not None:
                pending.append((resolved, [*chain, resolved]))


def _parse_cdna_specs(*names: str):
    specs = []
    for name in names:
        spec = Parser(
            str(_mrisa_dir() / f'amdgpu_isa_{name}.xml'), CdnaProfile()
        ).parse()
        sem = derive_all_semantics(spec)
        specs.append((name, spec, sem))
    return specs


def test_decoder_tables_follow_cpp_namespace_independently_of_output_directory(
    tmp_path: Path,
):
    class IdentityOverrideRdna4Profile(Rdna4Profile):
        @property
        def generated_dir_name(self) -> str:
            return 'test_generated_rdna4'

        @property
        def cpp_namespace(self) -> str:
            return 'test_rdna4_namespace'

    isa_xml = _mrisa_dir() / 'amdgpu_isa_rdna4.xml'
    spec = Parser(str(isa_xml), IdentityOverrideRdna4Profile()).parse()

    assert spec.arch_name == 'rdna4'
    assert spec.generated_dir_name == 'test_generated_rdna4'
    assert spec.cpp_namespace == 'test_rdna4_namespace'

    semantics = derive_all_semantics(spec)
    for namespace in ('test_rdna4_namespace', 'other_rdna4_namespace'):
        spec.cpp_namespace = namespace
        CodeGenerator(spec, str(tmp_path), semantics).gen_decoder()
        root = tmp_path / spec.generated_dir_name
        decoder = (root / 'decoder.cpp').read_text()
        assembly = (root / 'decode_tables.S').read_text()
        assert f'namespace {namespace} {{' in decoder
        symbol = f'rj_{namespace}_table_primary_decode_table'
        assert f'RJ_DECODE_SYMBOL({symbol})' in decoder
        assert f'rj_table_begin {symbol}' in assembly


@pytest.mark.parametrize(
    'isa_name,profile_type',
    [
        ('cdna1', Cdna1Profile),
        ('cdna2', Cdna2Profile),
        ('cdna3', CdnaProfile),
        ('cdna4', Cdna4Profile),
        ('rdna1', Rdna1Profile),
        ('rdna2', Rdna2Profile),
        ('rdna3', Rdna3Profile),
        ('rdna3_5', Rdna3_5Profile),
        ('rdna4', Rdna4Profile),
        ('cdna5', Cdna5Profile),
    ],
)
def test_generated_scc_accesses_match_mrisa(isa_name, profile_type):
    isa_xml = _mrisa_dir() / f'amdgpu_isa_{isa_name}.xml'
    if not isa_xml.is_file():
        pytest.skip('MR ISA XML not available')

    parser = Parser(str(isa_xml), profile_type())
    spec = parser.parse()
    semantics = derive_all_semantics(spec)
    generator = CodeGenerator(spec, '', semantics)
    mrisa_scc_accesses = parser.implicit_operand_accesses('OPR_SSRC_SPECIAL_SCC')
    active_keys = {
        (inst.name, inst.enc_name) for enc in spec.inst_encodings for inst in enc.insts
    }
    assert set(mrisa_scc_accesses) == active_keys
    mismatches = []
    expected_exclusions = {
        'rdna4': {'S_ALLOC_VGPR'},
        'cdna5': {'S_ALLOC_VGPR'},
    }
    checked_exclusions = set()
    checked = 0
    seen = set()

    for enc in spec.inst_encodings:
        for inst in enc.insts:
            key = (inst.name, inst.enc_name)
            if key in seen or key not in mrisa_scc_accesses:
                continue
            seen.add(key)

            mrisa_reads_scc, mrisa_writes_scc = mrisa_scc_accesses[key]
            sem = semantics.instructions.get(inst.name)
            if inst.name in expected_exclusions.get(isa_name, set()):
                assert (
                    mrisa_writes_scc
                ), f'{isa_name}: stale SCC exclusion for {inst.name}'
                assert sem is not None and sem.semantic_class == 'true_nop', (
                    f'{isa_name}: implemented SCC exclusion must join the contract: '
                    f'{inst.name}'
                )
                checked_exclusions.add(inst.name)
                continue

            checked += 1
            if mrisa_reads_scc and sem is None:
                mismatches.append(
                    f'{inst.name}/{inst.enc_name}: MR ISA reads SCC but has no '
                    'derived semantics'
                )
                continue

            derived_writes_scc = sem is not None and sem.sets_scc not in (None, 'none')
            if derived_writes_scc != mrisa_writes_scc:
                mismatches.append(
                    f'{inst.name}/{inst.enc_name}: derived '
                    f'sets_scc={None if sem is None else sem.sets_scc!r}, '
                    f'MR ISA writes SCC={mrisa_writes_scc}'
                )
                continue

            if sem is not None:
                body = generator._gen_execute_body(inst, sem, enc.enc_name)
                body_reads_scc = 'read_scc()' in body
                body_writes_scc = 'write_scc(' in body
                if body_reads_scc != mrisa_reads_scc:
                    mismatches.append(
                        f'{inst.name}/{inst.enc_name}: generated body reads '
                        f'SCC={body_reads_scc}, MR ISA reads SCC={mrisa_reads_scc}'
                    )
                if body_writes_scc != mrisa_writes_scc:
                    mismatches.append(
                        f'{inst.name}/{inst.enc_name}: generated body writes '
                        f'SCC={body_writes_scc}, MR ISA writes SCC={mrisa_writes_scc}'
                    )
                if sem.semantic_class == 'scalar_addk':
                    # All AMDGPU profiles delegate ADDK's overflow result to rj-arith.
                    if f'rj_internal_arith_{inst.name.lower()}(' not in body:
                        mismatches.append(
                            f'{inst.name}/{inst.enc_name}: ADDK does not delegate signed overflow'
                        )

    assert checked > 0, f'{isa_name}: no instruction SCC contracts checked'
    assert checked_exclusions == expected_exclusions.get(isa_name, set())
    assert not mismatches, f'{isa_name}:\n' + '\n'.join(mismatches)


def test_implicit_operand_accesses_covers_filters_merging_and_compat_insts():
    parser = object.__new__(Parser)
    parser.insts_node = elem_tree.fromstring('''
        <Instructions>
          <Instruction>
            <InstructionName>READ</InstructionName>
            <InstructionEncodings>
              <InstructionEncoding>
                <EncodingName>ENC_READ</EncodingName>
                <EncodingCondition>default</EncodingCondition>
                <Operands>
                  <Operand Input="true" Output="false" IsImplicit="true">
                    <OperandType>OPR_SCC</OperandType>
                  </Operand>
                </Operands>
              </InstructionEncoding>
            </InstructionEncodings>
          </Instruction>
          <Instruction>
            <InstructionName>WRITE</InstructionName>
            <InstructionEncodings>
              <InstructionEncoding>
                <EncodingName>ENC_WRITE</EncodingName>
                <EncodingCondition>default</EncodingCondition>
                <Operands>
                  <Operand Input="false" Output="true" IsImplicit="true">
                    <OperandType>OPR_SCC</OperandType>
                  </Operand>
                </Operands>
              </InstructionEncoding>
            </InstructionEncodings>
          </Instruction>
          <Instruction>
            <InstructionName>MERGED</InstructionName>
            <InstructionEncodings>
              <InstructionEncoding>
                <EncodingName>ENC_DUP</EncodingName>
                <EncodingCondition>default</EncodingCondition>
                <Operands>
                  <Operand Input="true" Output="false" IsImplicit="true">
                    <OperandType>OPR_SCC</OperandType>
                  </Operand>
                </Operands>
              </InstructionEncoding>
              <InstructionEncoding>
                <EncodingName>ENC_DUP</EncodingName>
                <EncodingCondition>default</EncodingCondition>
                <Operands>
                  <Operand Input="false" Output="true" IsImplicit="true">
                    <OperandType>OPR_SCC</OperandType>
                  </Operand>
                </Operands>
              </InstructionEncoding>
            </InstructionEncodings>
          </Instruction>
          <Instruction>
            <InstructionName>EXPLICIT</InstructionName>
            <InstructionEncodings>
              <InstructionEncoding>
                <EncodingName>ENC_EXPLICIT</EncodingName>
                <EncodingCondition>default</EncodingCondition>
                <Operands>
                  <Operand Input="true" Output="true" IsImplicit="false">
                    <OperandType>OPR_SCC</OperandType>
                  </Operand>
                </Operands>
              </InstructionEncoding>
            </InstructionEncodings>
          </Instruction>
          <Instruction>
            <InstructionName>FILTERED</InstructionName>
            <InstructionEncodings>
              <InstructionEncoding>
                <EncodingName>ENC_SKIP</EncodingName>
                <EncodingCondition>default</EncodingCondition>
                <Operands />
              </InstructionEncoding>
              <InstructionEncoding>
                <EncodingName>ENC_COND</EncodingName>
                <EncodingCondition>skip_me</EncodingCondition>
                <Operands />
              </InstructionEncoding>
            </InstructionEncodings>
          </Instruction>
        </Instructions>
        ''')
    parser.profile = SimpleNamespace(
        skip_encodings={'ENC_SKIP'},
        skip_inst_encoding=lambda _name, condition, **_kwargs: condition == 'skip_me',
    )
    active = [
        ('READ', 'ENC_READ'),
        ('WRITE', 'ENC_WRITE'),
        ('MERGED', 'ENC_DUP'),
        ('EXPLICIT', 'ENC_EXPLICIT'),
        ('INJECTED', 'ENC_INJECTED'),
    ]
    parser.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(insts=[SimpleNamespace(name=name, enc_name=encoding)])
            for name, encoding in active
        ]
    )

    parser._unique_flat_segment_opcodes = {}
    for form in parser.insts_node.iter('InstructionEncoding'):
        opcode = elem_tree.SubElement(form, 'Opcode')
        opcode.text = '0'

    assert parser.implicit_operand_accesses('OPR_SCC') == {
        ('READ', 'ENC_READ'): (True, False),
        ('WRITE', 'ENC_WRITE'): (False, True),
        ('MERGED', 'ENC_DUP'): (True, True),
        ('EXPLICIT', 'ENC_EXPLICIT'): (False, False),
        ('INJECTED', 'ENC_INJECTED'): (False, False),
    }


def _execute_impl_body(source: str, signature: str, next_ctor: str) -> str:
    start = source.index(signature)
    end = source.index(next_ctor, start)
    return source[start:end]


def test_simm64_literals_require_operand_type():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(operand_types=['OPR_SIMM32'])
    assert not codegen._supports_simm64_literal_operands()

    codegen.isa_spec = SimpleNamespace(operand_types=['OPR_SIMM32', 'OPR_SIMM64'])
    assert codegen._supports_simm64_literal_operands()


def test_generated_literal_fixups_separate_declared_and_dynamic_true16(
    amdgpu_generated_root: Path,
):
    cdna3_vop2 = (amdgpu_generated_root / 'cdna3' / 'vop2.cpp').read_text()
    madak_ctor = _generated_constructor_body(cdna3_vop2, 'VMadakF16Vop2')
    assert 'Vop2InstLiteralMachineInst *>(inst)->simm32 & 0xFFFFu' in madak_ctor

    rdna4_vop3 = (amdgpu_generated_root / 'rdna4' / 'vop3.cpp').read_text()
    and_ctor = _generated_constructor_body(rdna4_vop3, 'VAndB16Vop3')
    assert (
        'static_cast<int>(reinterpret_cast<const Vop3InstLiteralMachineInst *>(inst)->simm32)'
        in and_ctor
    )
    assert '((amdgpu::vop3_opsel(inst_) >> 0) & 1u) * 16u' in and_ctor
    assert '((amdgpu::vop3_opsel(inst_) >> 1) & 1u) * 16u' in and_ctor

    rdna4_operand = (amdgpu_generated_root / 'rdna4' / 'operand.cpp').read_text()
    assert 'if (has_literal16_display_)' in rdna4_operand
    assert 'static_cast<uint32_t>(encoding_value_)' in rdna4_operand


def test_vop_dpp8_support_is_detected_from_machine_inst_structs():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(fmt_enc_name='Vop1Inst'),
            SimpleNamespace(fmt_enc_name='Vop2VopDpp16'),
        ]
    )
    assert not codegen._supports_vop_dpp8()

    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(fmt_enc_name='Vop1Inst'),
            SimpleNamespace(fmt_enc_name='Vop1VopDpp8'),
        ]
    )
    assert codegen._supports_vop_dpp8()


def test_machine_inst_struct_has_field_detects_dpp16_fi():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(
                fmt_enc_name='Vop1VopDpp8',
                ucode_fields=[
                    SimpleNamespace(name='src0'),
                    SimpleNamespace(name='lane_sel_0'),
                ],
            ),
            SimpleNamespace(
                fmt_enc_name='Vop1VopDpp16',
                ucode_fields=[
                    SimpleNamespace(name='src0'),
                    SimpleNamespace(name='fi'),
                ],
            ),
        ]
    )

    assert not codegen._machine_inst_struct_has_field('Vop1VopDpp8MachineInst', 'fi')
    assert codegen._machine_inst_struct_has_field('Vop1VopDpp16MachineInst', 'fi')


def test_vop3_sdst_dpp_support_is_detected_from_machine_inst_structs():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(fmt_enc_name='Vop1VopDpp16', enc_name='VOP1_VOP_DPP16'),
            SimpleNamespace(
                fmt_enc_name='Vop3SdstEncVopDpp16', enc_name='VOP3_SDST_ENC_VOP_DPP16'
            ),
            SimpleNamespace(
                fmt_enc_name='Vop3SdstEncVopDpp8', enc_name='VOP3_SDST_ENC_VOP_DPP8'
            ),
        ]
    )

    assert codegen._vop_dpp_struct_names('VOP3_SDST_ENC') == (
        'Vop3SdstEncVopDpp16MachineInst',
        'Vop3SdstEncVopDpp8MachineInst',
    )
    assert codegen._supports_vop_dpp_encoding('VOP3_SDST_ENC')


def test_vopc_dpp16_uses_vopc_layout_when_available():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(fmt_enc_name='Vop1VopDpp16', enc_name='VOP1_VOP_DPP16'),
            SimpleNamespace(fmt_enc_name='VopcVopDpp16', enc_name='VOPC_VOP_DPP16'),
            SimpleNamespace(fmt_enc_name='VopcVopDpp8', enc_name='VOPC_VOP_DPP8'),
        ]
    )

    assert codegen._vop_dpp_struct_names('ENC_VOPC') == (
        'VopcVopDpp16MachineInst',
        'VopcVopDpp8MachineInst',
    )


def test_vopc_dpp_falls_back_to_vop1_layout_for_legacy_cdna():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(fmt_enc_name='Vop1VopDpp', enc_name='VOP1_VOP_DPP'),
        ]
    )

    assert codegen._vop_dpp_struct_names('ENC_VOPC') == (
        'Vop1VopDppMachineInst',
        None,
    )


def test_vopc_dpp_requires_vopc_dpp16_on_rdna():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(enc_name='VOP1_VOP_DPP16'),
            SimpleNamespace(enc_name='VOP2_VOP_DPP16'),
        ]
    )
    assert not codegen._supports_dpp_for_encoding('ENC_VOPC')
    assert codegen._supports_dpp_for_encoding('ENC_VOP1')

    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(enc_name='VOP1_VOP_DPP16'),
            SimpleNamespace(enc_name='VOP2_VOP_DPP16'),
            SimpleNamespace(enc_name='VOPC_VOP_DPP16'),
        ]
    )
    assert codegen._supports_dpp_for_encoding('ENC_VOPC')

    codegen.isa_spec = SimpleNamespace(
        inst_encodings=[
            SimpleNamespace(enc_name='VOP1_VOP_DPP'),
            SimpleNamespace(enc_name='VOP2_VOP_DPP'),
        ]
    )
    assert codegen._supports_dpp_for_encoding('ENC_VOPC')


def test_rdna4_parser_injects_s_waitcnt_compat():
    spec = Parser(
        str(_mrisa_dir() / 'amdgpu_isa_rdna4.xml'),
        Rdna4Profile(),
    ).parse()

    sopp = spec.encoding_map['ENC_SOPP']
    waitcnt = next(
        inst for inst in sopp.insts if inst.name == 'S_WAITCNT' and inst.opcode == 9
    )
    assert waitcnt.available_encodings == frozenset({'ENC_SOPP'})
    assert 'OPR_WAITCNT' in spec.operand_types

    dt_ptr = sopp.primary_dt_ptrs[9]
    dte = spec.primary_decode_table[dt_ptr]
    assert dte.sub_decode_funcs[9] == 'decodeSWaitcntSopp'


def _decode_targets(arch_root: Path, table: str) -> list[str]:
    tables_inc = (arch_root / 'decode_tables.inc').read_text()
    macro = f'RJ_{table.upper()}_ROWS'
    definitions = dict(
        re.findall(
            rf'^#define ({macro}(?:_\d+)?)\s+(.+)$',
            tables_inc.replace('\\\n', ''),
            re.MULTILINE,
        )
    )
    rows = definitions[macro].strip()
    if len(definitions) > 1:
        chunks = rows.split()
        assert [*chunks, macro] == list(definitions)
        rows = ' '.join(definitions[chunk] for chunk in chunks)
    cases, scope, name, gaps = re.split(r'RJ_DECODE_DEFAULT\((\w+),\s*(\w+)\)', rows)
    default = f'{scope}::{name}'
    assert 'RJ_DECODE_GAP(' not in cases
    assert not re.search(r'RJ_DECODE_(?:CASE|ALIAS)\(', gaps)
    targets = {}
    alias = None
    for kind, first, count, scope, name in re.findall(
        r'RJ_DECODE_(CASE|ALIAS|GAP)\((\d+),\s*(?:(\d+),\s*)?(\w+),\s*(\w+)\)', rows
    ):
        target = f'{scope}::{name}'
        assert bool(count) == (kind == 'GAP')
        if kind == 'GAP':
            assert target == default
        # A portable alias falls through to the next returning case.
        assert alias is None or alias == target
        alias = target if kind == 'ALIAS' else None
        first_slot = int(first)
        slot_count = int(count) if count else 1
        for slot in range(first_slot, first_slot + slot_count):
            assert slot not in targets
            targets[slot] = '&' + target
    assert alias is None
    return [targets[i] for i in range(len(targets))]


def test_decode_rows_cover_each_declared_table(amdgpu_generated_root: Path):
    for source in sorted(amdgpu_generated_root.glob('*/decoder.cpp')):
        decoder = source.read_text()
        assembly = source.with_name('decode_tables.S').read_text()
        tables = re.findall(
            r'DecodeTable<DecodeFactory \*, (\d+)>\s+(\w+)\s+RJ_DECODE_SYMBOL\((\w+)\)',
            decoder,
        )
        assert tables, source
        for size, table, symbol in tables:
            macro = f'RJ_{table.upper()}_ROWS'
            switch = decoder.split(f'return {table}[', 1)[1].split('#endif', 1)[0]
            assert re.search(rf'\b{macro}\b', switch)
            assert (
                f'rj_table_begin {symbol}\n{macro}\nrj_table_end {symbol}, {size}'
                in assembly
            )
            assert len(_decode_targets(source.parent, table)) == int(size), (
                source,
                table,
            )


def test_gfx1250_generated_inventory_omits_legacy_s_waitcnt(
    gfx1250_generated_root: Path,
):
    opcodes = (gfx1250_generated_root / 'opcodes.h').read_text()

    assert 'kSWaitcntSopp' not in opcodes
    assert (
        _decode_targets(gfx1250_generated_root, 'sub_decode_sopp')[9]
        == '&DecoderImpl::decodeInvalid'
    )


def _fake_sopp_parser(arch_name: str, *, sub_decode_funcs: list[str | None] | None):
    parser = object.__new__(Parser)
    parser.profile = {
        'cdna5': Cdna5Profile(),
        'rdna3': Rdna3Profile(),
        'rdna4': Rdna4Profile(),
    }[arch_name]
    sopp = SimpleNamespace(
        insts=[
            Instruction('S_WAIT_ALU', 'ENC_SOPP', 8, []),
            Instruction('S_WAIT_IDLE', 'ENC_SOPP', 10, []),
        ],
        primary_dt_ptrs=[-1] * 10,
    )
    sopp.primary_dt_ptrs[9] = 0
    dte = SimpleNamespace(
        sub_decode_funcs=sub_decode_funcs,
        decode_func=None,
        inst_name=None,
    )
    encoding_map = {'ENC_SOPP': sopp}
    if arch_name == 'cdna5':
        encoding_map['ENC_VOP1'] = SimpleNamespace(
            insts=[Instruction('V_PERMLANE64_B32', 'ENC_VOP1', 103, [])],
            primary_dt_ptrs=[0] * 104,
        )
    parser.isa_spec = SimpleNamespace(
        arch_name=arch_name,
        encoding_map=encoding_map,
        primary_decode_table=[dte],
        operand_types=[],
    )
    return parser, sopp, dte


def _s_waitcnt_state(sopp, dte):
    return (
        list(sopp.insts),
        list(sopp.primary_dt_ptrs),
        None if dte.sub_decode_funcs is None else list(dte.sub_decode_funcs),
        dte.decode_func,
        dte.inst_name,
    )


def test_rdna4_parser_injects_s_waitcnt_compat_once_in_opcode_order():
    parser, sopp, dte = _fake_sopp_parser('rdna4', sub_decode_funcs=[None] * 16)

    parser._inject_compat_insts()
    parser._inject_compat_insts()

    assert [(inst.name, inst.opcode) for inst in sopp.insts] == [
        ('S_WAIT_ALU', 8),
        ('S_WAITCNT', 9),
        ('S_WAIT_IDLE', 10),
    ]
    assert (
        sum(inst.name == 'S_WAITCNT' and inst.opcode == 9 for inst in sopp.insts) == 1
    )
    assert dte.sub_decode_funcs[9] == 'decodeSWaitcntSopp'


def test_rdna4_parser_selects_its_compatibility_slot_by_instruction_name():
    parser, sopp, dte = _fake_sopp_parser('rdna4', sub_decode_funcs=[None] * 16)
    parser.profile = SimpleNamespace(
        compatibility_instruction_slots={
            ('ENC_OTHER', 4): 'OTHER_COMPAT',
            ('ENC_SOPP', 9): 'S_WAITCNT',
        }
    )

    parser._inject_s_waitcnt_compat()

    assert any(inst.name == 'S_WAITCNT' and inst.opcode == 9 for inst in sopp.insts)
    assert dte.sub_decode_funcs[9] == 'decodeSWaitcntSopp'


def test_gfx1250_parser_does_not_inject_legacy_s_waitcnt():
    parser, sopp, dte = _fake_sopp_parser('cdna5', sub_decode_funcs=[None] * 16)

    parser._inject_s_waitcnt_compat()

    assert [(inst.name, inst.opcode) for inst in sopp.insts] == [
        ('S_WAIT_ALU', 8),
        ('S_WAIT_IDLE', 10),
    ]
    assert dte.sub_decode_funcs[9] is None


def test_gfx1250_parser_injects_permlane64_compat_once():
    parser = object.__new__(Parser)
    parser.profile = Cdna5Profile()
    vop1 = SimpleNamespace(
        insts=[
            Instruction('V_SWAP_B16', 'ENC_VOP1', 102, []),
            Instruction('V_NOT_B16', 'ENC_VOP1', 104, []),
        ],
        primary_dt_ptrs=[-1] * 128,
    )
    vop1.primary_dt_ptrs[102] = 0
    vop1.primary_dt_ptrs[104] = 0
    dte = SimpleNamespace(sub_decode_funcs=['decodeInvalid'] * 128, decode_func=None)
    parser.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        encoding_map={'ENC_VOP1': vop1},
        primary_decode_table=[dte],
    )

    parser._inject_cdna5_permlane64_compat()
    parser._inject_cdna5_permlane64_compat()

    assert [(inst.name, inst.opcode) for inst in vop1.insts] == [
        ('V_SWAP_B16', 102),
        ('V_PERMLANE64_B32', 103),
        ('V_NOT_B16', 104),
    ]
    permlane = vop1.insts[1]
    assert permlane.available_encodings == frozenset({'ENC_VOP1'})
    assert [operand.operand_type for operand in permlane.operands] == [
        'OPR_VGPR',
        'OPR_SRC_VGPR',
    ]
    assert dte.sub_decode_funcs[103] == 'decodeVPermlane64B32Vop1'
    assert vop1.primary_dt_ptrs[103] == 0


def test_gfx1250_parser_permlane64_requires_an_unambiguous_adjacent_route():
    parser = object.__new__(Parser)
    parser.profile = Cdna5Profile()
    vop1 = SimpleNamespace(
        insts=[Instruction('V_SWAP_B16', 'ENC_VOP1', 102, [])],
        primary_dt_ptrs=[-1] * 128,
    )
    # A unique route elsewhere in the table is not evidence for opcode 103.
    vop1.primary_dt_ptrs[12] = 0
    vop1.primary_dt_ptrs[102] = 1
    vop1.primary_dt_ptrs[104] = 2
    parser.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        encoding_map={'ENC_VOP1': vop1},
        primary_decode_table=[
            SimpleNamespace(sub_decode_funcs=[None] * 128, decode_func=None)
            for _ in range(3)
        ],
    )

    with pytest.raises(ValueError, match='exactly one adjacent ENC_VOP1 decode route'):
        parser._inject_cdna5_permlane64_compat()

    assert not any(inst.name == 'V_PERMLANE64_B32' for inst in vop1.insts)
    assert vop1.primary_dt_ptrs[103] == -1


def test_gfx1250_parser_permlane64_rejects_opcode_collision_before_mutation():
    parser = object.__new__(Parser)
    parser.profile = Cdna5Profile()
    collision = Instruction('V_OTHER_B32', 'ENC_VOP1', 103, [])
    vop1 = SimpleNamespace(
        insts=[collision],
        primary_dt_ptrs=[0] * 128,
    )
    parser.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        encoding_map={'ENC_VOP1': vop1},
        primary_decode_table=[
            SimpleNamespace(sub_decode_funcs=[None] * 128, decode_func=None)
        ],
    )

    with pytest.raises(
        ValueError, match='opcode 103 is already occupied by V_OTHER_B32'
    ):
        parser._inject_cdna5_permlane64_compat()

    assert vop1.insts == [collision]
    assert vop1.primary_dt_ptrs[103] == 0


def test_gfx1250_parser_permlane64_rejects_invalid_decode_table_index_before_mutation():
    parser = object.__new__(Parser)
    parser.profile = Cdna5Profile()
    vop1 = SimpleNamespace(
        insts=[Instruction('V_SWAP_B16', 'ENC_VOP1', 102, [])],
        primary_dt_ptrs=[-1] * 128,
    )
    vop1.primary_dt_ptrs[102] = 4
    vop1.primary_dt_ptrs[104] = 4
    parser.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        encoding_map={'ENC_VOP1': vop1},
        primary_decode_table=[
            SimpleNamespace(sub_decode_funcs=[None] * 128, decode_func=None)
        ],
    )

    with pytest.raises(ValueError, match='invalid primary decode-table index 4'):
        parser._inject_cdna5_permlane64_compat()

    assert not any(inst.opcode == 103 for inst in vop1.insts)
    assert vop1.primary_dt_ptrs[103] == -1


@pytest.mark.parametrize(
    ('decode_entry', 'message'),
    [
        (
            SimpleNamespace(
                sub_decode_funcs=[None] * 103,
                decode_func=None,
                inst_name=None,
            ),
            'outside the selected subdecode table',
        ),
        (
            SimpleNamespace(
                sub_decode_funcs=[None] * 103 + ['decodeOther'],
                decode_func=None,
                inst_name=None,
            ),
            'subdecode slot is already occupied by decodeOther',
        ),
        (
            SimpleNamespace(
                sub_decode_funcs=None,
                decode_func='decodeOther',
                inst_name='V_OTHER_B32',
            ),
            'terminal decode entry is already occupied',
        ),
    ],
)
def test_gfx1250_parser_permlane64_rejects_terminal_conflicts_before_mutation(
    decode_entry, message
):
    parser = object.__new__(Parser)
    parser.profile = Cdna5Profile()
    neighbor = Instruction('V_SWAP_B16', 'ENC_VOP1', 102, [])
    vop1 = SimpleNamespace(
        insts=[neighbor],
        primary_dt_ptrs=[-1] * 128,
    )
    vop1.primary_dt_ptrs[102] = 0
    parser.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        encoding_map={'ENC_VOP1': vop1},
        primary_decode_table=[decode_entry],
    )

    with pytest.raises(ValueError, match=message):
        parser._inject_cdna5_permlane64_compat()

    assert vop1.insts == [neighbor]
    assert vop1.primary_dt_ptrs[103] == -1


@pytest.mark.parametrize(
    ('encoding_map', 'message'),
    [
        ({}, 'requires ENC_VOP1'),
        (
            {'ENC_VOP1': SimpleNamespace(insts=[], primary_dt_ptrs=None)},
            'requires an ENC_VOP1 primary decode route table',
        ),
        (
            {'ENC_VOP1': SimpleNamespace(insts=[], primary_dt_ptrs=[-1] * 103)},
            'does not contain V_PERMLANE64_B32 opcode 103',
        ),
    ],
)
def test_gfx1250_parser_permlane64_rejects_missing_route_invariants(
    encoding_map, message
):
    parser = object.__new__(Parser)
    parser.profile = Cdna5Profile()
    parser.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        encoding_map=encoding_map,
        primary_decode_table=[],
    )

    with pytest.raises(ValueError, match=message):
        parser._inject_cdna5_permlane64_compat()


def test_s_waitcnt_compat_injection_can_patch_direct_decode_entry():
    parser, sopp, dte = _fake_sopp_parser('rdna4', sub_decode_funcs=None)

    parser._inject_compat_insts()

    assert any(inst.name == 'S_WAITCNT' and inst.opcode == 9 for inst in sopp.insts)
    assert dte.decode_func == 'decodeSWaitcntSopp'
    assert dte.inst_name == 'SWaitcntSopp'


def test_rdna4_s_waitcnt_rejects_opcode_collision_before_mutation():
    parser, sopp, dte = _fake_sopp_parser('rdna4', sub_decode_funcs=[None] * 16)
    sopp.insts.insert(1, Instruction('S_OTHER', 'ENC_SOPP', 9, []))
    before = _s_waitcnt_state(sopp, dte)

    with pytest.raises(ValueError, match='opcode 9 is already occupied by S_OTHER'):
        parser._inject_s_waitcnt_compat()

    assert _s_waitcnt_state(sopp, dte) == before


@pytest.mark.parametrize(
    ('encoding_map', 'message'),
    [
        ({}, 'requires ENC_SOPP'),
        (
            {'ENC_SOPP': SimpleNamespace(insts=[], primary_dt_ptrs=None)},
            'requires an ENC_SOPP primary decode route table',
        ),
        (
            {'ENC_SOPP': SimpleNamespace(insts=[], primary_dt_ptrs=[-1] * 9)},
            'does not contain S_WAITCNT opcode 9',
        ),
    ],
)
def test_rdna4_s_waitcnt_rejects_missing_route_invariants(encoding_map, message):
    parser = object.__new__(Parser)
    parser.profile = Rdna4Profile()
    parser.isa_spec = SimpleNamespace(
        arch_name='rdna4',
        encoding_map=encoding_map,
        primary_decode_table=[],
    )

    with pytest.raises(ValueError, match=message):
        parser._inject_s_waitcnt_compat()


def test_rdna4_s_waitcnt_rejects_ambiguous_primary_routes_before_mutation():
    parser, sopp, first_dte = _fake_sopp_parser('rdna4', sub_decode_funcs=[None] * 16)
    first_dte.enc = sopp
    second_dte = SimpleNamespace(
        enc=sopp,
        sub_decode_funcs=[None] * 16,
        decode_func=None,
        inst_name=None,
    )
    parser.isa_spec.primary_decode_table.append(second_dte)
    sopp.primary_dt_ptrs[0] = 0
    sopp.primary_dt_ptrs[1] = 1
    sopp.primary_dt_ptrs[9] = -1
    before = _s_waitcnt_state(sopp, first_dte)

    with pytest.raises(
        ValueError,
        match='requires exactly one unique ENC_SOPP primary decode route',
    ):
        parser._inject_s_waitcnt_compat()

    assert _s_waitcnt_state(sopp, first_dte) == before


@pytest.mark.parametrize(
    ('dt_ptr', 'message'),
    [
        (-1, 'has no ENC_SOPP primary decode route'),
        (4, 'invalid primary decode-table index 4'),
    ],
)
def test_rdna4_s_waitcnt_rejects_invalid_decode_route_before_mutation(dt_ptr, message):
    parser, sopp, dte = _fake_sopp_parser('rdna4', sub_decode_funcs=[None] * 16)
    sopp.primary_dt_ptrs[9] = dt_ptr
    before = _s_waitcnt_state(sopp, dte)

    with pytest.raises(ValueError, match=message):
        parser._inject_s_waitcnt_compat()

    assert _s_waitcnt_state(sopp, dte) == before


@pytest.mark.parametrize(
    ('decode_entry', 'message'),
    [
        (
            SimpleNamespace(
                sub_decode_funcs=[None] * 9,
                decode_func=None,
                inst_name=None,
            ),
            'outside the selected subdecode table',
        ),
        (
            SimpleNamespace(
                sub_decode_funcs=[None] * 9 + ['decodeOther'],
                decode_func=None,
                inst_name=None,
            ),
            'subdecode slot is already occupied by decodeOther',
        ),
        (
            SimpleNamespace(
                sub_decode_funcs=None,
                decode_func='decodeOther',
                inst_name='S_OTHER',
            ),
            'terminal decode entry is already occupied',
        ),
    ],
)
def test_rdna4_s_waitcnt_rejects_terminal_conflicts_before_mutation(
    decode_entry, message
):
    parser, sopp, _ = _fake_sopp_parser('rdna4', sub_decode_funcs=[None] * 16)
    parser.isa_spec.primary_decode_table[0] = decode_entry
    before = _s_waitcnt_state(sopp, decode_entry)

    with pytest.raises(ValueError, match=message):
        parser._inject_s_waitcnt_compat()

    assert _s_waitcnt_state(sopp, decode_entry) == before


def test_s_waitcnt_compat_injection_skips_untargeted_arch():
    parser, sopp, dte = _fake_sopp_parser('rdna3', sub_decode_funcs=[None] * 16)

    parser._inject_compat_insts()

    assert [(inst.name, inst.opcode) for inst in sopp.insts] == [
        ('S_WAIT_ALU', 8),
        ('S_WAIT_IDLE', 10),
    ]
    assert dte.sub_decode_funcs[9] is None


def test_rdna4_s_waitcnt_compat_waits_for_idle_without_reading_immediate():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='rdna4',
        profile=Rdna4Profile(),
        inst_encodings=[],
        encoding_map={},
    )
    inst = Instruction(
        'S_WAITCNT',
        'ENC_SOPP',
        9,
        [Operand('simm16', 16, 'OPR_WAITCNT', True, False, False, True, 1)],
    )
    sem = InstructionSemantics('S_WAITCNT', 'waitcnt')

    body = codegen._gen_execute_body(inst, sem, 'ENC_SOPP')

    assert body == '  wf.set_wait_all();'


def test_s_trap_executes_as_nop_without_a_trap_handler():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='rdna4',
        profile=Rdna4Profile(),
        inst_encodings=[],
        encoding_map={},
    )
    inst = Instruction(
        'S_TRAP',
        'ENC_SOPP',
        18,
        [Operand('simm16', 16, 'OPR_SIMM16', True, False, False, True, 1)],
    )
    sem = InstructionSemantics('S_TRAP', 'trap')

    body = codegen._gen_execute_body(inst, sem, 'ENC_SOPP')

    assert body == '  (void)wf;'


def test_rdna4_s_waitcnt_compat_formats_with_gfx11_layout():
    decode = Rdna4Profile().waitcnt_decode

    assert 'uint32_t expcnt = encoding_value_ & 0x7;' in decode
    assert 'uint32_t lgkmcnt = (encoding_value_ >> 4) & 0x3F;' in decode
    assert 'uint32_t vmcnt = (encoding_value_ >> 10) & 0x3F;' in decode


def test_readlane_family_uses_source_vgpr_operand_type():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna3', operand_types=['OPR_VGPR', 'OPR_SRC_VGPR']
    )
    sem = InstructionSemantics('V_READFIRSTLANE_B32', 'vector_readfirstlane')
    src0 = Operand('src0', 32, 'OPR_VGPR', True, False, False, False, 0)
    vdst = Operand('vdst', 32, 'OPR_VGPR', False, True, False, False, 0)

    assert codegen._constructor_operand_type(sem, src0) == 'OPR_SRC_VGPR'
    assert codegen._constructor_operand_type(sem, vdst) == 'OPR_VGPR'


@pytest.mark.parametrize(
    'name,semantic_class,expected_type',
    [
        ('V_READFIRSTLANE_B32', 'vector_readfirstlane', 'OPR_SREG'),
        ('V_READLANE_B32', 'vector_readlane', 'OPR_SREG'),
        ('V_DIV_SCALE_F32', 'vector_div_scale', 'OPR_SREG_NOVCC'),
    ],
)
def test_readlane_family_vcc_destination_policy_is_scoped(
    name, semantic_class, expected_type
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(operand_types=['OPR_SREG', 'OPR_SREG_NOVCC'])
    sem = InstructionSemantics(name, semantic_class)
    vdst = Operand('vdst', 32, 'OPR_SREG_NOVCC', False, True, False, False, 0)
    src = Operand('src1', 32, 'OPR_SREG_NOVCC', True, False, False, False, 1)

    assert codegen._constructor_operand_type(sem, vdst) == expected_type
    assert codegen._constructor_operand_type(sem, src) == 'OPR_SREG_NOVCC'


def test_pk_mov_b32_keeps_declared_scalar_or_vector_source_types():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        operand_types=[
            'OPR_SRC_NOLIT',
            'OPR_SRC_SIMPLE',
            'OPR_SRC_VGPR_OR_ACCVGPR',
        ]
    )
    sem = derive_semantics('V_PK_MOV_B32', 'ENC_VOP3P')
    assert sem is not None
    src0 = Operand('src0', 64, 'OPR_SRC_NOLIT', True, False, False, True, 1)
    src1 = Operand('src1', 64, 'OPR_SRC_SIMPLE', True, False, False, True, 2)

    assert codegen._constructor_operand_type(sem, src0) == 'OPR_SRC_NOLIT'
    assert codegen._constructor_operand_type(sem, src1) == 'OPR_SRC_SIMPLE'


def test_readlane_family_decodes_lane_selector_as_scalar_value():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='rdna3',
        profile=Rdna3Profile(),
        inst_encodings=[],
        encoding_map={},
    )
    operands = [
        Operand('vdst', 32, 'OPR_SREG', False, True, False, False, 0),
        Operand('src0', 32, 'OPR_SRC_VGPR', True, False, False, False, 1),
        Operand('src1', 32, 'OPR_SSRC_LANESEL', True, False, False, False, 2),
    ]
    inst = Instruction('V_READLANE_B32', 'ENC_VOP3', 0, operands)
    sem = InstructionSemantics('V_READLANE_B32', 'vector_readlane')

    body = codegen._gen_execute_body(inst, sem, 'ENC_VOP3')

    assert 'uint32_t lane = amdgpu::RegisterAccess(wf).read_scalar(src1);' in body
    assert 'lane &= wf.kernel_wave_size() - 1;' not in body
    assert 'amdgpu::arith::execute_read_lane<false>' in body
    assert 'src1.encoding_value_' not in body

    inst = Instruction('V_READFIRSTLANE_B32', 'ENC_VOP1', 2, operands[:2])
    sem = InstructionSemantics('V_READFIRSTLANE_B32', 'vector_readfirstlane')
    body = codegen._gen_execute_body(inst, sem, 'ENC_VOP1')

    assert 'amdgpu::arith::execute_read_lane<true>' in body
    assert 'read_lane(src0, lane)' not in body

    operands = [
        Operand('vdst', 32, 'OPR_VGPR', False, True, False, False, 0),
        Operand('src0', 32, 'OPR_SSRC', True, False, False, False, 1),
        Operand('src1', 32, 'OPR_SSRC_LANESEL', True, False, False, False, 2),
    ]
    inst = Instruction('V_WRITELANE_B32', 'ENC_VOP3', 0, operands)
    sem = InstructionSemantics('V_WRITELANE_B32', 'vector_writelane')

    body = codegen._gen_execute_body(inst, sem, 'ENC_VOP3')

    assert 'amdgpu::arith::execute_write_lane' in body
    assert 'vdst, src0, src1' in body
    assert 'src1.encoding_value_' not in body


def test_movrel_uses_two_arg_resolver_without_vgpr_msb_indexing():
    src_body = gen_vector_movrel(
        ['vdst'], ['src0'], 'src', uses_vgpr_msb_indexing=False
    )
    dst_body = gen_vector_movrel(
        ['vdst'], ['src0'], 'dst', uses_vgpr_msb_indexing=False
    )

    assert 'Isa::resolved_vgpr_offset(src0.opr_type_, src0.encoding_value_)' in src_body
    assert 'Isa::resolved_vgpr_offset(wf, src0.opr_type_' not in src_body
    assert 'Isa::resolved_vgpr_offset(vdst.opr_type_, vdst.encoding_value_)' in dst_body
    assert 'Isa::resolved_vgpr_offset(wf, vdst.opr_type_' not in dst_body


def test_movrel_uses_wavefront_resolver_with_vgpr_msb_indexing():
    body = gen_vector_movrel(['vdst'], ['src0'], 'src', uses_vgpr_msb_indexing=True)
    assert 'Isa::resolved_vgpr_offset(wf, src0.opr_type_' in body
    assert 'src0.vgpr_msb_role()' in body


def test_matrix_resolved_dense_operands_support_vgpr_and_inline_accumulators():
    inst = Instruction('V_WMMA_F32_16X16X32_F16', 'ENC_VOP3P', 0, [])
    profile = _matrix_profile(
        uses_vgpr_msb_indexing=True,
        matrix_layout=MatrixLayout.WMMA_SPLIT_K,
        wave_size=32,
        wave_size_max=32,
    )

    body = _gen_mfma(inst, 'cdna5', profile)

    for operand in ('vdst', 'src0', 'src1', 'src2'):
        assert f'{operand}.encoded_vgpr_offset(wf)' in body
    for base in ('dst', 'src0_base', 'src1_base'):
        assert body.index(f'if (!{base}_off)') < body.index(f'vb + *{base}_off')
    assert 'InstructionExecutionError::UnsupportedOperandValue' in body
    assert 'const_acc = amdgpu::ACC_FROM_VGPR;' in body
    assert 's2 = vb + *src2_off;' in body
    assert 'const_acc = amdgpu::RegisterAccess(wf).read_scalar(src2);' in body
    assert 'amdgpu::arith::exec_dense_fp_matrix<8, 8, 32>(' in body


def test_matrix_direct_offsets_do_not_use_resolved_operand_setup():
    inst = Instruction('V_WMMA_F32_16X16X16_F16', 'ENC_VOP3P', 0, [])
    profile = _matrix_profile(
        uses_rj_arith_matrix=True,
        matrix_layout=MatrixLayout.WMMA_SPLIT_K,
        wave_size=32,
        wave_size_max=64,
    )

    body = _gen_mfma(inst, 'rdna4', profile)

    assert 'uint32_t dst = vb + vdst.encoding_value_;' in body
    assert 'Isa::resolved_vgpr_offset' not in body
    assert 'rdna4::resolve_acc(vb, dst,' in body
    assert 'amdgpu::arith::exec_wmma(wf,' in body
    assert 'flags, modifiers, dst, src0_base, src1_base, s2,' in body


@pytest.mark.parametrize('uses_vgpr_msb_indexing', [False, True])
def test_unsupported_swmmac_layout_does_not_emit_sparse_setup(
    uses_vgpr_msb_indexing,
):
    body = _gen_mfma(
        Instruction('V_SWMMAC_F32_16X16X32_F16', 'ENC_VOP3P', 0, []),
        'test_arch',
        _matrix_profile(
            uses_vgpr_msb_indexing=uses_vgpr_msb_indexing,
            swmmac_layout=SwmmacLayout.NONE,
            matrix_layout=MatrixLayout.WMMA_SPLIT_K,
            wave_size=32,
            wave_size_max=32,
        ),
    )

    assert 'index_base' not in body
    assert 'index_key' not in body
    assert 'exec_swmmac' not in body
    assert 'InstructionExecutionError::UnimplementedInstruction' in body
    assert body.endswith('  return;')
    assert 'throw ' not in body


@pytest.mark.parametrize(
    ('mnemonic', 'layout'),
    [
        ('V_MFMA_F64_16X16X4_F64', MatrixLayout.MFMA_ACCUMULATOR),
        ('V_WMMA_I32_16X16X16_IU8', MatrixLayout.WMMA_REPLICATED_HALFWAVE),
        ('V_WMMA_F32_16X16X32_F16', MatrixLayout.WMMA_REPLICATED_HALFWAVE),
        ('V_SWMMAC_F32_16X16X32_F16', MatrixLayout.WMMA_SPLIT_K),
    ],
)
def test_matrix_fallbacks_report_unimplemented_without_throwing(mnemonic, layout):
    body = _gen_mfma(
        Instruction(mnemonic, 'ENC_VOP3P', 0, []),
        'test_arch',
        _matrix_profile(matrix_layout=layout, wave_size=32, wave_size_max=32),
    )

    assert 'InstructionExecutionError::UnimplementedInstruction' in body
    assert body.endswith('  return;')
    assert 'throw ' not in body


@pytest.mark.parametrize(
    ('mnemonic', 'callee'),
    [
        ('V_WMMA_I32_16X16X64_IU8', 'arith::exec_dense_fp_matrix<8, 8, 32>'),
        ('V_WMMA_F32_16X16X32_F16', 'arith::exec_dense_fp_matrix<8, 8, 32>'),
    ],
)
def test_fixed_wave32_split_k_dense_dispatch_does_not_depend_on_arch_name(
    mnemonic,
    callee,
):
    body = _gen_mfma(
        Instruction(mnemonic, 'ENC_VOP3P', 0, []),
        'renamed_fixed_wave32_arch',
        _matrix_profile(
            matrix_layout=MatrixLayout.WMMA_SPLIT_K,
            wave_size=32,
            wave_size_max=32,
        ),
    )

    assert f'amdgpu::{callee}(' in body


def test_replicated_halfwave_dense_layout_does_not_depend_on_arch_name():
    body = _gen_mfma(
        Instruction('V_WMMA_F32_16X16X16_F16', 'ENC_VOP3P', 0, []),
        'renamed_replicated_halfwave_arch',
        _matrix_profile(
            uses_rj_arith_matrix=True,
            matrix_layout=MatrixLayout.WMMA_REPLICATED_HALFWAVE,
            wave_size=32,
            wave_size_max=64,
        ),
    )

    assert 'const uint32_t dst = vb + vdst.encoding_value_;' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_wmma_f32_16x16x16_f16_w32')


def _generated_matrix_call(body: str, callee: str) -> str:
    start = body.index(f'amdgpu::{callee}')
    end = body.index(');', start) + 2
    return ' '.join(body[start:end].split())


@pytest.mark.parametrize(
    ('mnemonic', 'arch', 'callee', 'is_sparse', 'uses_vgpr_msb_indexing'),
    [
        (*case, indexed)
        for case in [
            # Fixed-wave I32: sparse, specialized dense, and generic dense.
            (
                'V_WMMA_I32_16X16X64_IU8',
                'cdna5',
                'arith::exec_dense_fp_matrix<8, 8, 32>',
                False,
            ),
            # Runtime-wave and replicated-half-wave I32.
            ('V_WMMA_I32_16X16X16_IU4', 'rdna3', 'arith::exec_wmma', False),
            ('V_WMMA_I32_16X16X16_IU4', 'rdna4', 'arith::exec_wmma', False),
            (
                'V_WMMA_I32_16X16X32_IU4',
                'rdna4',
                'arith::exec_wmma',
                False,
            ),
            (
                'V_SWMMAC_I32_16X16X32_IU8',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_I32_16X16X32_IU4',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_I32_16X16X64_IU4',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            ('V_WMMA_I32_16X16X16_IU8', 'rdna3', 'arith::exec_wmma', False),
            ('V_WMMA_I32_16X16X16_IU8', 'rdna4', 'arith::exec_wmma', False),
            # I32 MFMA-style fallback dispatches.
            (
                'V_MFMA_I32_16X16X32_I8',
                'cdna3',
                'arith::exec_dense_fp_matrix<2, 4, 64>',
                False,
            ),
            # Dynamic matrix-format WMMA.
            (
                'V_WMMA_F32_16X16X128_F8F6F4',
                'cdna5',
                'arith::exec_dense_fp_matrix<16, 8, 32>',
                False,
            ),
            # Standalone structured-sparse SMFMAC variants.
            (
                'V_SMFMAC_F32_16X16X32_F16',
                'cdna3',
                'arith::exec_sparse_matrix',
                True,
            ),
            (
                'V_SMFMAC_F32_16X16X64_FP8_BF8',
                'cdna3',
                'arith::exec_sparse_matrix',
                True,
            ),
            ('V_SMFMAC_I32_16X16X64_I8', 'cdna3', 'arith::exec_sparse_matrix', True),
            ('V_SMFMAC_I32_32X32X32_I8', 'cdna3', 'arith::exec_sparse_matrix', True),
            ('V_SMFMAC_I32_16X16X128_I8', 'cdna4', 'arith::exec_sparse_matrix', True),
            ('V_SMFMAC_I32_32X32X64_I8', 'cdna4', 'arith::exec_sparse_matrix', True),
            # Fixed-wave sparse float result variants.
            (
                'V_SWMMAC_BF16F32_16X16X64_BF16',
                'cdna5',
                'arith::exec_sparse_matrix',
                True,
            ),
            # Runtime-wave sparse float result variants.
            (
                'V_SWMMAC_F32_16X16X32_F16',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_F32_16X16X32_BF16',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_F16_16X16X32_F16',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_BF16_16X16X32_BF16',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_F32_16X16X32_FP8_FP8',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_F32_16X16X32_FP8_BF8',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_F32_16X16X32_BF8_FP8',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            (
                'V_SWMMAC_F32_16X16X32_BF8_BF8',
                'rdna4',
                'arith::exec_swmmac',
                True,
            ),
            # Fixed-wave specialized dense result variants.
            (
                'V_WMMA_F32_16X16X32_F16',
                'cdna5',
                'arith::exec_dense_fp_matrix<8, 8, 32>',
                False,
            ),
            (
                'V_WMMA_BF16F32_16X16X32_BF16',
                'cdna5',
                'arith::exec_dense_fp_matrix<8, 4, 32, 8>',
                False,
            ),
            (
                'V_WMMA_F16_16X16X32_F16',
                'cdna5',
                'arith::exec_dense_fp_matrix<8, 4, 32, 4, true>',
                False,
            ),
            (
                'V_WMMA_BF16_16X16X32_BF16',
                'cdna5',
                'arith::exec_dense_fp_matrix<8, 4, 32, 4, true>',
                False,
            ),
            (
                'V_WMMA_F16_16X16X64_FP8_BF8',
                'cdna5',
                'arith::exec_dense_fp_matrix<8, 4, 32, 4, true>',
                False,
            ),
            # Fixed-wave generic dense result variants.
            # Replicated-half-wave and runtime-wave float dispatches.
            ('V_WMMA_F32_16X16X16_F16', 'rdna3', 'arith::exec_wmma', False),
            (
                'V_WMMA_F16_16X16X16_F16',
                'rdna3',
                'arith::exec_wmma',
                False,
            ),
            (
                'V_WMMA_BF16_16X16X16_BF16',
                'rdna3',
                'arith::exec_wmma',
                False,
            ),
            ('V_WMMA_F32_16X16X16_F16', 'rdna4', 'arith::exec_wmma', False),
            (
                'V_WMMA_F16_16X16X16_F16',
                'rdna4',
                'arith::exec_wmma',
                False,
            ),
            (
                'V_WMMA_BF16_16X16X16_BF16',
                'rdna4',
                'arith::exec_wmma',
                False,
            ),
            (
                'V_WMMA_F32_16X16X16_FP8_FP8',
                'rdna4',
                'arith::exec_wmma',
                False,
            ),
            (
                'V_WMMA_F32_16X16X16_FP8_BF8',
                'rdna4',
                'arith::exec_wmma',
                False,
            ),
            (
                'V_WMMA_F32_16X16X16_BF8_FP8',
                'rdna4',
                'arith::exec_wmma',
                False,
            ),
            (
                'V_WMMA_F32_16X16X16_BF8_BF8',
                'rdna4',
                'arith::exec_wmma',
                False,
            ),
            # MFMA specialized and generic float dispatches.
            (
                'V_MFMA_F32_16X16X32_FP8_FP8',
                'cdna3',
                'arith::exec_dense_fp_matrix<2, 4, 64>',
                False,
            ),
            (
                'V_MFMA_F32_16X16X16_F16',
                'cdna3',
                'arith::exec_dense_fp_matrix<2, 4, 64>',
                False,
            ),
        ]
        for indexed in ([False] if case[1] in ('rdna3', 'rdna4') else [False, True])
    ],
)
def test_every_matrix_executor_uses_profile_selected_operand_bases(
    mnemonic, arch, callee, is_sparse, uses_vgpr_msb_indexing
):
    # MFMA destination width determines the block count.
    operands = []
    if mnemonic == 'V_MFMA_I32_16X16X32_I8' or mnemonic.startswith('V_MFMA_F32_'):
        operands = [Operand('vdst', 128, 'OPR_VGPR', False, True, False, False, 0)]
    body = _gen_mfma(
        Instruction(mnemonic, 'ENC_VOP3P', 0, operands),
        arch,
        _matrix_profile_for_arch(
            arch,
            uses_vgpr_msb_indexing=uses_vgpr_msb_indexing,
        ),
    )
    if arch in ('rdna3', 'rdna4') and mnemonic.startswith('V_WMMA_'):
        assert 'rj_internal_arith_' + mnemonic.lower() in body
    if arch == 'rdna4' and mnemonic.startswith('V_SWMMAC_'):
        assert 'rj_internal_arith_' + mnemonic.lower() in body
    call = _generated_matrix_call(body, callee)
    is_standalone_smfmac = mnemonic.startswith('V_SMFMAC_')
    is_rdna_sparse = (
        is_sparse
        and not is_standalone_smfmac
        and callee.startswith(
            (
                'exec_rdna_swmmac_i32',
                'exec_gfx12_swmmac_dot4',
                'exec_gfx12_swmmac_dot8',
                'arith::exec_swmmac',
                'arith::exec_sparse_matrix',
            )
        )
    )

    if is_standalone_smfmac:
        expected_operands = 'dst, s0b, s1b, idx'
        if uses_vgpr_msb_indexing:
            assert 'uint32_t s0b = vb + *s0b_off;' in body
            assert 'uint32_t s1b = vb + *s1b_off;' in body
            assert 'uint32_t idx = vb + *index_off;' in body
        else:
            assert 'uint32_t s0b = amdgpu::src_base(vb, src0.encoding_value_);' in body
            assert 'uint32_t s1b = amdgpu::src_base(vb, src1.encoding_value_);' in body
            assert 'uint32_t idx = amdgpu::src_base(vb, src2.encoding_value_);' in body
            assert 'Isa::resolved_vgpr_offset' not in body
    else:
        if uses_vgpr_msb_indexing:
            expected_operands = 'dst, src0_base, src1_base, s2'
            assert 'uint32_t src0_base = vb + *src0_base_off;' in body
            assert 'uint32_t src1_base = vb + *src1_base_off;' in body
        else:
            expected_operands = 'dst, src0_base, src1_base, s2'
            assert (
                'uint32_t src0_base = amdgpu::src_base(vb, src0.encoding_value_);'
                in body
            )
            assert (
                'uint32_t src1_base = amdgpu::src_base(vb, src1.encoding_value_);'
                in body
            )
            assert 'Isa::resolved_vgpr_offset' not in body

    if is_rdna_sparse:
        expected_operands = 'dst, src0_base, src1_base, index_base'
    assert expected_operands in call
    if is_sparse and not is_standalone_smfmac:
        if is_rdna_sparse:
            if callee == 'arith::exec_sparse_matrix':
                assert 'exec_sparse_matrix<8, 16, 4, 1, 32, 8>' in body
                if uses_vgpr_msb_indexing:
                    assert 'auto dst_off = vdst_result.encoded_vgpr_offset(wf);' in body
                    assert (
                        'auto accumulator_off = vdst.encoded_vgpr_offset(wf);' in body
                    )
                    assert 'index_base, vb + *accumulator_off' in call
            elif callee == 'arith::exec_swmmac':
                assert 'uint64_t(index_key) << 7' in body
            else:
                assert 'index_base, index_key' in call
        else:
            assert f'{expected_operands}, index_base,' in call
        if uses_vgpr_msb_indexing:
            assert 'uint32_t index_base = vb + *index_off;' in body
        else:
            assert (
                'uint32_t index_base = '
                'amdgpu::src_base(vb, src2.encoding_value_);' in body
            )


def test_matrix_f64_resolved_sources_use_normalized_base_expressions():
    destination = Operand('vdst', 256, 'OPR_VGPR', False, True, False, False, 0)
    inst = Instruction('V_MFMA_F64_16X16X4_F64', 'ENC_VOP3P_MFMA', 0, [destination])
    profile = _matrix_profile(uses_vgpr_msb_indexing=True)

    body = _gen_mfma(inst, 'cdna2', profile)

    assert 'auto src0_base_off = src0.encoded_vgpr_offset(wf);' in body
    assert 'auto src1_base_off = src1.encoded_vgpr_offset(wf);' in body
    assert 'dst, src0_base, src1_base, s2,\n      inline_c' in body


def test_matrix_f64_direct_sources_use_direct_base_expressions():
    destination = Operand('vdst', 256, 'OPR_VGPR', False, True, False, False, 0)
    inst = Instruction('V_MFMA_F64_16X16X4_F64', 'ENC_VOP3P_MFMA', 0, [destination])
    profile = _matrix_profile()

    body = _gen_mfma(inst, 'cdna2', profile)

    assert 'Isa::resolved_vgpr_offset' not in body
    assert 'dst, src0_base, src1_base, s2,\n      inline_c' in body


@pytest.mark.parametrize(
    'mnemonic',
    [
        'V_SMFMAC_F32_16X16X32_BF16',
        'V_MFMA_F32_16X16X16_F16',
    ],
)
def test_matrix_acc_cd_destination_uses_encoding_field_presence(mnemonic):
    inst = Instruction(mnemonic, 'ENC_VOP3P_MFMA', 0, [])
    profile = CdnaProfile()

    with_acc_cd = _gen_mfma(inst, 'cdna3', profile, {'acc_cd'})
    without_acc_cd = _gen_mfma(inst, 'cdna3', profile, set())

    assert 'amdgpu::dst_base(vb, vdst.encoding_value_, inst_.acc_cd)' in with_acc_cd
    assert 'amdgpu::dst_base(vb, vdst.encoding_value_, 1)' not in with_acc_cd
    assert 'amdgpu::dst_base(vb, vdst.encoding_value_, 1)' in without_acc_cd
    assert 'inst_.acc_cd' not in without_acc_cd


@pytest.mark.parametrize(
    ('body', 'expected'),
    [
        ('(void)wf; throw util::UnimplementedInst(mnemonic());', False),
        (
            'wf.report_instruction_execution_error('
            'amdgpu::InstructionExecutionError::UnimplementedInstruction); return;',
            True,
        ),
        (
            '/* failure only */ (void)wf; wf.report_instruction_execution_error(\n'
            'amdgpu::InstructionExecutionError::UnimplementedInstruction); // reason\n',
            True,
        ),
        (
            'if (unsupported) { wf.report_instruction_execution_error('
            'amdgpu::InstructionExecutionError::UnimplementedInstruction); return; }',
            False,
        ),
        (
            'wf.halt(); wf.report_instruction_execution_error('
            'amdgpu::InstructionExecutionError::UnimplementedInstruction); return;',
            False,
        ),
        (
            'wf.report_instruction_execution_error('
            'amdgpu::InstructionExecutionError::UnimplementedInstruction); return; wf.halt();',
            False,
        ),
        (
            '// Unimplemented sparse matrix operation.\n'
            '(void)wf;\nthrow util::UnimplementedInst(mnemonic()); // detail',
            False,
        ),
        (
            '/* Multi-line\ncomment. */\n(void)wf;\n\n'
            'throw util::UnimplementedInst(mnemonic());',
            False,
        ),
        (
            '(void)wf; if (unsupported) throw util::UnimplementedInst(mnemonic());',
            False,
        ),
        ('(void)wf; wf.halt(); throw util::UnimplementedInst(mnemonic());', False),
        ('(void)wf; throw util::UnimplementedInst(mnemonic()); wf.halt();', False),
    ],
)
def test_unimplemented_execute_stub_requires_unconditional_failure(body, expected):
    assert CodeGenerator._is_unimplemented_execute_stub(body) is expected


@pytest.mark.parametrize(
    ('semantic_class', 'name'),
    [
        ('nop', 'S_UNSUPPORTED'),
        ('buffer_load_format_d16', 'BUFFER_LOAD_FORMAT_D16_X'),
        ('buffer_store_format_d16', 'BUFFER_STORE_FORMAT_D16_X'),
        ('future_semantics', 'UNSUPPORTED'),
        ('flat_atomic', 'FLAT_ATOMIC_UNSUPPORTED'),
        ('buffer_atomic', 'BUFFER_ATOMIC_UNSUPPORTED'),
        ('ds_atomic', 'DS_ATOMIC_UNSUPPORTED'),
        ('ds_append_consume', 'DS_APPEND_UNSUPPORTED'),
    ],
)
def test_latent_execute_fallbacks_report_failure_without_preparing_execution(
    semantic_class, name
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5', profile=Cdna5Profile(), encoding_map={}, inst_encodings=[]
    )
    inst = Instruction(name, 'ENC_SOPP', 0, [])
    sem = InstructionSemantics(name, semantic_class)
    body = codegen._gen_execute_body(inst, sem, inst.enc_name)
    assert 'throw ' not in body
    assert 'InstructionExecutionError::UnimplementedInstruction' in body
    assert 'return;' in body
    assert 'set_data(' not in body
    assert 'RegisterAccess' not in body
    assert 'wf.cu()' not in body
    assert CodeGenerator._is_unimplemented_execute_stub(body)


@pytest.mark.parametrize(
    ('name', 'profile'),
    [
        ('V_MFMA_UNSUPPORTED', _matrix_profile()),
        (
            'V_SWMMAC_F32_32X32X32_F16',
            _matrix_profile(swmmac_layout=SwmmacLayout.RUNTIME_WAVE),
        ),
    ],
)
def test_latent_matrix_fallbacks_report_failure_before_operand_setup(name, profile):
    body = _gen_mfma(Instruction(name, 'ENC_VOP3P', 0, []), 'test_arch', profile)
    assert 'throw ' not in body
    assert 'InstructionExecutionError::UnimplementedInstruction' in body
    assert 'return;' in body
    assert 'wf.cu()' not in body
    assert 'RegisterAccess' not in body
    assert 'resolved_vgpr_offset' not in body
    assert 'exec_wmma' not in body
    assert CodeGenerator._is_unimplemented_execute_stub(body)


@pytest.mark.parametrize('conditional', [False, True])
def test_failure_stub_recognition_keeps_conditional_modifier_restoration(
    tmp_path, monkeypatch, conditional
):
    spec = Parser(str(_mrisa_dir() / 'amdgpu_isa_rdna2.xml'), Rdna2Profile()).parse()
    codegen = CodeGenerator(spec, str(tmp_path), derive_all_semantics(spec))
    original = codegen._gen_execute_body
    failure = (
        '  wf.report_instruction_execution_error(\n'
        '      amdgpu::InstructionExecutionError::UnimplementedInstruction);\n'
        '  return;\n'
    )

    def emit(inst, sem, enc_name='', result_writer=None):
        body = original(inst, sem, enc_name, result_writer)
        if inst.name == 'V_MOV_B32' and enc_name == 'ENC_VOP1':
            return (
                ('  if (wf.exec() == 0) {\n' + failure + '  }\n' + body)
                if conditional
                else failure
            )
        return body

    monkeypatch.setattr(codegen, '_gen_execute_body', emit)
    codegen.gen_all()
    source = (tmp_path / 'rdna2' / 'vop1_exec.cpp').read_text()
    signature = 'void VMovB32Vop1::execute_modifier_impl'
    if conditional:
        modifier = _generated_function_body(source, signature)
        assert 'ScopedOperandDelegate' in modifier
        assert 'ScopedVgprWriteMask' in modifier
        assert 'sdwa::stage_source' in modifier
        assert '.restore();' in modifier
        # The migrated move is inline; conditional failure must retain the
        # same staging/restoration wrapper around its normal rj-arith call.
        assert 'amdgpu::arith::execute_move32' in modifier
        assert 'InstructionExecutionError::UnimplementedInstruction' in modifier
        assert 'return;' in modifier
        assert modifier.index('UnimplementedInstruction') < modifier.index(
            'execute_move32'
        )
        assert modifier.index('execute_move32') < modifier.index('.restore();')
    else:
        assert signature not in source
        body = _generated_function_body(source, 'void VMovB32Vop1::execute_impl')
        assert 'InstructionExecutionError::UnimplementedInstruction' in body
        assert 'apply_dpp' not in body
        assert 'stage_source' not in body


@pytest.mark.parametrize(
    ('arch', 'class_name'),
    [
        ('cdna3', 'VSmfmacI3216x16x64I8Vop3pMfma'),
        ('cdna3', 'VSmfmacI3232x32x32I8Vop3pMfma'),
        ('cdna4', 'VSmfmacI3216x16x128I8Vop3pMfma'),
        ('cdna4', 'VSmfmacI3232x32x64I8Vop3pMfma'),
        ('cdna4', 'VSmfmacI3216x16x64I8Vop3pMfma'),
        ('cdna4', 'VSmfmacI3232x32x32I8Vop3pMfma'),
    ],
)
def test_generated_sparse_integer_mma_dispatches_cross_lane_helper(
    amdgpu_generated_root: Path, arch: str, class_name: str
):
    source = (amdgpu_generated_root / arch / 'vop3p_exec.cpp').read_text()
    body = _generated_function_body(source, f'void {class_name}::execute_impl')
    assert 'amdgpu::arith::exec_sparse_matrix<' in body
    assert 'inst_.cbsz | (uint64_t(inst_.abid) << 3)' in body
    # MI300A and MI350X both saturate the I32 sum under MODE.FP16_OVFL.
    assert '(wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL : 0)' in body
    assert 'inst_.acc_cd' in body
    assert 'InstructionExecutionError::UnimplementedInstruction' not in body


@pytest.fixture(scope='module')
def generated_cdna3_isa(tmp_path_factory):
    output = tmp_path_factory.mktemp('cdna3')
    isa_xml = _mrisa_dir() / 'amdgpu_isa_cdna3.xml'
    if not isa_xml.is_file():
        pytest.skip('CDNA3 semantics XML not available')

    args = SimpleNamespace(
        isafiles=[f'cdna3:{isa_xml}'],
        gen_isas=True,
        gen_dbt=False,
        isa_output=str(output),
        dbt_output=None,
    )
    _run(args)
    return output / 'cdna3'


def test_generated_scalar_compare_uses_scalar_arithmetic_header(generated_cdna3_isa):
    source = (generated_cdna3_isa / 'sopc_exec.cpp').read_text()
    assert '#include "rj_arith/detail/rj_arith_scalar.h"' in source
    assert '#include "rj_arith/rj_arith.h"' not in source


def test_cdna3_real_spec_mfma_destination_uses_acc_cd(generated_cdna3_isa):
    vop3p = (generated_cdna3_isa / 'vop3p_exec.cpp').read_text()
    body = _generated_method_body(
        vop3p,
        'VMfmaF3216x16x8Xf32Vop3pMfma',
        'VMfmaF3232x32x4Xf32Vop3pMfma',
    )

    assert 'amdgpu::dst_base(vb, vdst.encoding_value_, inst_.acc_cd)' in body

    # Per-target generation owns its compact, DPP/SDWA and extended numerical
    # bodies locally. All three routes use the library's inherited status policy.
    vop2 = (generated_cdna3_isa / 'vop2_exec.cpp').read_text()
    vop3 = (generated_cdna3_isa / 'vop3_exec.cpp').read_text()
    for cls in ('Add', 'Sub', 'Subrev', 'Mul'):
        status = f'rj_internal_arith_v_{cls.lower()}_f16_w64_gfx942'
        compact = vop2.split(f'void V{cls}F16Vop2::execute_impl(', 1)[1].split(
            '\n}', 1
        )[0]
        modifier = vop2.split(f'void V{cls}F16Vop2::execute_modifier_impl(', 1)[
            1
        ].split('\n}', 1)[0]
        extended = vop3.split(f'void V{cls}F16Vop3::execute_impl(', 1)[1].split(
            '\n}', 1
        )[0]
        assert status in compact
        assert modifier.index('ScopedOperandDelegate') < modifier.index(status)
        assert status in extended


def test_gfx1250_wmma_f32_passes_c_modifier_to_accumulator_helper():
    inst = Instruction('V_WMMA_F32_16X16X32_F16', 'ENC_VOP3P', 0, [])
    body = _gen_mfma(inst, 'cdna5')

    assert 'amdgpu::arith::exec_dense_fp_matrix<8, 8, 32>(' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_wmma_f32_16x16x32_f16_w32')
    assert '(inst_.neg & 4) ? RJ_INTERNAL_ARITH_WMMA_NEG_C : 0' in body
    assert 'if (inst_.neg_hi & 4) controls |= RJ_INTERNAL_ARITH_WMMA_ABS_C' in body


def test_gfx1250_mixed_wmma_uses_public_opsel_hi_2_field():
    inst = Instruction('V_WMMA_F32_16X16X128_F8F6F4', 'ENC_VOP3P', 0, [])
    body = gen_mfma(
        inst,
        ['vdst'],
        ['src0', 'src1', 'src2'],
        'cdna5',
        op_sel_hi_2_expr='inst_.opsel_hi_2',
    )

    assert '(inst_.opsel_hi_2 << 2) | inst_.opsel_hi' in body
    assert 'pad_14' not in body


@pytest.mark.parametrize(
    ('arch_name', 'expected'),
    [('cdna5', True), ('gfx1250', False)],
)
def test_generic_wmma_accumulator_selector_uses_cdna5_logical_key(
    arch_name: str, expected: bool
) -> None:
    generator = CodeGenerator(SimpleNamespace(arch_name=arch_name), '')
    inst_sem = InstructionSemantics('V_WMMA_F32_16X16X128_FP8_FP8', 'vector_wmma')
    operand = Operand(
        'src2', 256, 'OPR_SRC_VGPR_OR_INLINE', True, False, False, False, 3
    )

    assert (
        generator._uses_generic_wmma_accumulator_selector(inst_sem, operand) is expected
    )


@pytest.mark.parametrize('k', [64, 128])
@pytest.mark.parametrize(
    ('input_type', 'a_fp8', 'b_fp8'),
    [
        ('FP8_FP8', 'true', 'true'),
        ('FP8_BF8', 'true', 'false'),
        ('BF8_FP8', 'false', 'true'),
        ('BF8_BF8', 'false', 'false'),
    ],
)
def test_gfx1250_wmma_f16_f8_passes_fp16_overflow_mode(
    k: int, input_type: str, a_fp8: str, b_fp8: str
) -> None:
    inst = Instruction(f'V_WMMA_F16_16X16X{k}_{input_type}', 'ENC_VOP3P', 0, [])
    body = _gen_mfma(inst, 'cdna5')

    assert_routes_symbol(
        body, f'rj_internal_arith_v_wmma_f16_16x16x{k}_{input_type.lower()}_w32'
    )
    assert f'exec_dense_fp_matrix<{k // 8}, 4, 32, 4, true>' in body
    assert 'if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;' in body


def test_gfx1250_wmma_f16_passes_overflow_mode() -> None:
    inst = Instruction('V_WMMA_F16_16X16X32_F16', 'ENC_VOP3P', 0, [])
    body = _gen_mfma(inst, 'cdna5')

    assert 'amdgpu::arith::exec_dense_fp_matrix<8, 4, 32, 4, true>(' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_wmma_f16_16x16x32_f16_w32')
    assert 'if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;' in body
    assert '!src2_off ? std::optional<uint32_t>(const_acc) : std::nullopt' in body


def test_rdna_wmma_uses_arch_specific_wave32_operand_layout():
    operands = [
        Operand('vdst', 256, 'OPR_VGPR', False, True, False, False, 0),
        Operand('src0', 256, 'OPR_SRC_VGPR', True, False, False, False, 1),
        Operand('src1', 256, 'OPR_SRC_VGPR', True, False, False, False, 2),
        Operand('src2', 256, 'OPR_SRC_VGPR_OR_INLINE', True, False, False, False, 3),
    ]
    inst = Instruction('V_WMMA_F32_16X16X16_F16', 'ENC_VOP3P', 0, operands)

    for arch in ('rdna3', 'rdna3_5'):
        body = _gen_mfma(inst, arch)

        assert 'uint32_t dst = vb + vdst.encoding_value_;' in body
        assert_routes_symbol(body, 'rj_internal_arith_v_wmma_f32_16x16x16_f16_w32')
        assert_routes_symbol(body, 'rj_internal_arith_v_wmma_f32_16x16x16_f16_w64')
        assert 'amdgpu::exec_f32(cu, 16, 16, 16' not in body

    body = _gen_mfma(inst, 'rdna4')
    assert 'uint32_t dst = vb + vdst.encoding_value_;' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_wmma_f32_16x16x16_f16_w32_gfx12')
    assert 'amdgpu::exec_f32(cu, 16, 16, 16' not in body


@pytest.mark.parametrize('bits', [4, 8])
@pytest.mark.parametrize('arch', ['rdna3', 'rdna3_5', 'rdna4'])
def test_rdna_wmma_i32_uses_measured_accumulation_policy(bits, arch):
    inst = Instruction(f'V_WMMA_I32_16X16X16_IU{bits}', 'ENC_VOP3P', 0, [])
    body = _gen_mfma(inst, arch)
    assert 'uint32_t dst = vb + vdst.encoding_value_;' in body
    assert 'src2.encoding_value_ < 256 ? std::optional<uint32_t>(const_acc)' in body
    suffix = '_gfx12' if arch == 'rdna4' else ''
    for wave in (32, 64):
        assert_routes_symbol(
            body, f'rj_internal_arith_v_wmma_i32_16x16x16_iu{bits}_w{wave}{suffix}'
        )
    assert (
        '(inst_.neg & 3u) | (inst_.clamp ? RJ_INTERNAL_ARITH_WMMA_CLAMP : 0u)' in body
    )
    assert 'amdgpu::exec_i32_mixed(cu, 16, 16, 16' not in body


@pytest.mark.parametrize(
    'arch, dtype', [('rdna3', 'IU4'), ('rdna3_5', 'IU4'), ('rdna4', 'IU8')]
)
def test_rdna_unmeasured_integer_shape_is_not_approximated(arch, dtype):
    inst = Instruction(f'V_WMMA_I32_16X16X32_{dtype}', 'ENC_VOP3P', 0, [])
    with pytest.raises(ValueError, match='Missing rj-arith matrix binding'):
        _gen_mfma(inst, arch)


@pytest.mark.parametrize('dtype, k', [('IU8', 64), ('IU4', 128)])
def test_rdna4_unmeasured_sparse_integer_shape_is_not_approximated(dtype, k):
    inst = Instruction(f'V_SWMMAC_I32_16X16X{k}_{dtype}', 'ENC_VOP3P', 0, [])
    with pytest.raises(ValueError, match='Missing rj-arith matrix binding'):
        _gen_mfma(inst, 'rdna4')


def test_rdna4_iu4_k32_uses_measured_saturation():
    inst = Instruction('V_WMMA_I32_16X16X32_IU4', 'ENC_VOP3P', 0, [])
    body = _gen_mfma(inst, 'rdna4')
    assert_routes_symbol(body, 'rj_internal_arith_v_wmma_i32_16x16x32_iu4_w32_gfx12')
    assert 'RJ_INTERNAL_ARITH_WMMA_CLAMP' in body
    assert 'src2.encoding_value_ < 256 ? std::optional<uint32_t>(const_acc)' in body
    assert 'exec_wmma_i32<' not in body


@pytest.mark.parametrize('bits, k', [(8, 32), (4, 32), (4, 64)])
def test_rdna4_sparse_integers_use_full_index_key_and_measured_groups(bits, k):
    inst = Instruction(f'V_SWMMAC_I32_16X16X{k}_IU{bits}', 'ENC_VOP3P', 0, [])
    body = _gen_mfma(inst, 'rdna4')
    assert_routes_to(body, f'rj_internal_arith_v_swmmac_i32_16x16x{k}_iu{bits}')
    key_mask = (
        'lanes == 32 ? 0u : 1u'
        if k == 64
        else '1u' if bits == 4 else 'lanes == 32 ? 1u : 3u'
    )
    assert f'uint32_t index_key = inst_.opsel & ({key_mask});' in body
    assert 'uint64_t(index_key) << 7' in body
    assert (
        '(inst_.neg & 3u) | (inst_.clamp ? RJ_INTERNAL_ARITH_WMMA_CLAMP : 0u)' in body
    )
    assert 'const_acc' not in body


@pytest.mark.parametrize('input_type', ['FP8_FP8', 'FP8_BF8', 'BF8_FP8', 'BF8_BF8'])
def test_rdna_wmma_f8_uses_native_eight_product_steps(input_type):
    inst = Instruction(f'V_WMMA_F32_16X16X16_{input_type}', 'ENC_VOP3P', 0, [])
    body = _gen_mfma(inst, 'rdna4')
    assert_routes_to(
        body, f'rj_internal_arith_v_wmma_f32_16x16x16_{input_type.lower()}', '_gfx12'
    )
    assert 'uint64_t modifiers = 0;' in body
    assert 'src2.encoding_value_ < 256 ? std::optional<uint32_t>(const_acc)' in body
    assert 'wmma_c_modifier' not in body


@pytest.mark.parametrize('input_type', ['FP8_FP8', 'FP8_BF8', 'BF8_FP8', 'BF8_BF8'])
def test_rdna_unmeasured_f8_shape_is_not_approximated(input_type):
    inst = Instruction(f'V_WMMA_F32_16X16X32_{input_type}', 'ENC_VOP3P', 0, [])
    with pytest.raises(ValueError, match='Missing rj-arith matrix binding'):
        _gen_mfma(inst, 'rdna4')


@pytest.mark.parametrize(
    'result_type, input_type',
    [
        ('F32', 'F16'),
        ('F32', 'BF16'),
        ('F16', 'F16'),
        ('BF16', 'BF16'),
        ('F32', 'FP8_FP8'),
        ('F32', 'FP8_BF8'),
        ('F32', 'BF8_FP8'),
        ('F32', 'BF8_BF8'),
    ],
)
def test_rdna4_sparse_float_uses_measured_arithmetic(result_type, input_type):
    inst = Instruction(
        f'V_SWMMAC_{result_type}_16X16X32_{input_type}', 'ENC_VOP3P', 0, []
    )
    body = _gen_mfma(inst, 'rdna4')
    assert_routes_to(
        body,
        f'rj_internal_arith_v_swmmac_{result_type.lower()}_16x16x32_{input_type.lower()}',
    )
    assert ('wf.fp16_ovfl()' in body) == (result_type != 'F32')
    assert 'uint64_t(index_key) << 7' in body
    assert 'uint32_t index_key = inst_.opsel & (lanes == 32 ? 1u : 3u);' in body
    if input_type in ('F16', 'BF16'):
        assert '(inst_.neg & 7u) | (uint64_t(inst_.neg_hi & 7u) << 3)' in body
    assert 'const_acc' not in body


def test_rdna4_unmeasured_sparse_float_shape_is_not_approximated():
    inst = Instruction('V_SWMMAC_F32_16X16X64_F16', 'ENC_VOP3P', 0, [])
    with pytest.raises(ValueError, match='Missing rj-arith matrix binding'):
        _gen_mfma(inst, 'rdna4')


def test_rdna_wmma_f16_bf16_use_arch_specific_wave32_dispatch():
    operands = [
        Operand('vdst', 256, 'OPR_VGPR', False, True, False, False, 0),
        Operand('src0', 256, 'OPR_SRC_VGPR', True, False, False, False, 1),
        Operand('src1', 256, 'OPR_SRC_VGPR', True, False, False, False, 2),
        Operand('src2', 256, 'OPR_SRC_VGPR_OR_INLINE', True, False, False, False, 3),
    ]

    for dtype in ('F16', 'BF16'):
        inst = Instruction(
            f'V_WMMA_{dtype}_16X16X16_{dtype}',
            'ENC_VOP3P',
            0,
            operands,
        )
        bf16 = str(dtype == 'BF16').lower()

        for arch in ('rdna3', 'rdna3_5'):
            body = _gen_mfma(inst, arch)

            assert 'uint32_t dst = vb + vdst.encoding_value_;' in body
            for wave in (32, 64):
                assert_routes_symbol(
                    body,
                    f'rj_internal_arith_v_wmma_{dtype.lower()}_16x16x16_{dtype.lower()}_w{wave}',
                )
            assert '(inst_.op_sel & 4u) != 0' in body
            assert 'RJ_INTERNAL_ARITH_WMMA_HIGH_C_D' in body
            assert 'inst_.neg | (uint64_t(inst_.neg_hi) << 3)' in body
            assert 'wf.fp16_ovfl()' in body
            assert f'dot_packed16::inline_word<{bf16}>' in body

        body = _gen_mfma(inst, 'rdna4')
        assert 'uint32_t dst = vb + vdst.encoding_value_;' in body
        assert_routes_symbol(
            body,
            f'rj_internal_arith_v_wmma_{dtype.lower()}_16x16x16_{dtype.lower()}_w32_gfx12',
        )
        assert 'inst_.neg | (uint64_t(inst_.neg_hi) << 3)' in body
        assert 'wf.fp16_ovfl()' in body
        assert f'dot_packed16::inline_word<{bf16}>' in body
        assert 'exec_gfx11_wmma' not in body


def test_cdna3_fp8_mfma_uses_library_binding():
    inst = Instruction('V_MFMA_F32_16X16X32_FP8_FP8', 'ENC_VOP3P_MFMA', 0, [])
    body = _gen_mfma(inst, 'cdna3')

    assert 'rj_internal_arith_v_mfma_f32_16x16x32_fp8_fp8_w64,' in body


def test_cdna3_fp8_smfmac_uses_fnuz_readers():
    inst = Instruction('V_SMFMAC_F32_16X16X64_FP8_BF8', 'ENC_VOP3P_MFMA', 0, [])
    body = _gen_mfma(inst, 'cdna3')

    assert 'rj_internal_arith_v_smfmac_f32_16x16x64_fp8_bf8_w64,' in body
    assert '_gfx950' not in body


def test_cdna4_fp8_mfma_uses_ocp_library_binding():
    inst = Instruction('V_MFMA_F32_16X16X32_FP8_FP8', 'ENC_VOP3P_MFMA', 0, [])
    body = _gen_mfma(inst, 'cdna4')

    assert 'rj_internal_arith_v_mfma_f32_16x16x32_fp8_fp8_w64_gfx950,' in body


def test_cdna4_matrix_bases_apply_gpr_idx_by_operand_role():
    dense = Instruction('V_MFMA_F32_16X16X4_F32', 'ENC_VOP3P_MFMA', 0, [])
    sparse = Instruction('V_SMFMAC_F32_16X16X64_BF16', 'ENC_VOP3P_MFMA', 0, [])

    profile = CdnaProfile()
    dense_body = gen_mfma(
        dense,
        ['vdst'],
        ['src0', 'src1', 'src2'],
        'cdna4',
        supports_gpr_idx=profile.supports_gpr_idx,
    )
    sparse_body = gen_mfma(
        sparse,
        ['vdst'],
        ['src0', 'src1', 'src2'],
        'cdna4',
        supports_gpr_idx=profile.supports_gpr_idx,
    )

    for role in ('Dst', 'Src0', 'Src1', 'Src2'):
        assert f'amdgpu::VgprMsbRole::{role}' in dense_body
        assert f'amdgpu::VgprMsbRole::{role}' in sparse_body
    assert 'if (src2.decoded_vgpr())' in dense_body
    assert 'apply_gpr_idx_to_mma_base' in dense_body
    assert 'apply_gpr_idx_to_mma_base' in sparse_body


def test_cdna5_matrix_bases_follow_profile_gpr_idx_policy():
    inst = Instruction('V_WMMA_I32_16X16X64_IU8', 'ENC_VOP3P', 0, [])
    profile = Cdna5Profile()

    body = gen_mfma(
        inst,
        ['vdst'],
        ['src0', 'src1', 'src2'],
        'cdna5',
        supports_gpr_idx=profile.supports_gpr_idx,
    )

    assert not profile.supports_gpr_idx
    assert 'apply_gpr_idx_to_mma_base' not in body


def test_disabled_gpr_idx_capability_reaches_sparse_and_dense_mixed_matrix_branches():
    sparse = Instruction('V_SMFMAC_F32_16X16X64_BF16', 'ENC_VOP3P_MFMA', 0, [])
    dense = Instruction('V_MFMA_F32_16X16X128_F8_F6_F4', 'ENC_VOP3P_MFMA', 0, [])

    sparse_body = gen_mfma(
        sparse,
        ['vdst'],
        ['src0', 'src1', 'src2'],
        'cdna4',
        supports_gpr_idx=False,
    )
    dense_body = gen_mfma(
        dense,
        ['vdst'],
        ['src0', 'src1', 'src2'],
        'cdna4',
        supports_gpr_idx=False,
    )

    assert 'apply_gpr_idx_to_mma_base' not in sparse_body
    assert 'apply_gpr_idx_to_mma_base' not in dense_body
    assert 'rj_internal_arith_v_mfma_f32_16x16x128_f8f6f4_w64,' in dense_body
    assert 'exec_f32_scaled_mixed' not in dense_body
    assert 'raw_words_' not in dense_body


def test_cdna_f64_mfma_uses_blgp_as_neg_immediate():
    operands = [
        Operand('vdst', 256, 'OPR_VGPR', False, True, False, False, 0),
        Operand('src0', 64, 'OPR_SRC_VGPR', True, False, False, False, 1),
        Operand('src1', 64, 'OPR_SRC_VGPR', True, False, False, False, 2),
        Operand('src2', 256, 'OPR_SRC_VGPR_OR_INLINE', True, False, False, False, 3),
    ]
    inst = Instruction('V_MFMA_F64_16X16X4_F64', 'ENC_VOP3P_MFMA', 0, operands)

    body_cdna3 = _gen_mfma(inst, 'cdna3')
    assert 'cu.arithmetic_flags(), inst_.blgp,' in body_cdna3

    body_cdna4 = _gen_mfma(inst, 'cdna4')
    assert (
        'cu.arithmetic_flags(), inst_.blgp | (uint64_t(inst_.cbsz) << 3),' in body_cdna4
    )

    body = _gen_mfma(inst, 'cdna2')
    assert 'cu.arithmetic_flags(), 0u,' in body
    assert 'inst_.blgp' not in body

    body = _gen_mfma(inst, 'cdna5')
    assert 'InstructionExecutionError::UnimplementedInstruction' in body
    assert body.endswith('  return;')
    assert 'throw ' not in body

    for arch in ('rdna3', 'rdna3_5', 'rdna4'):
        with pytest.raises(ValueError, match='Missing rj-arith matrix binding'):
            _gen_mfma(inst, arch)


def test_gfx1251_f64_wmma_uses_wave32_mode_independent_executor():
    operands = [
        Operand('vdst', 512, 'OPR_VGPR', False, True, False, False, 0),
        Operand('src0', 128, 'OPR_SRC_VGPR', True, False, False, False, 1),
        Operand('src1', 128, 'OPR_SRC_VGPR', True, False, False, False, 2),
        Operand('src2', 512, 'OPR_SRC_VGPR_OR_INLINE', True, False, False, False, 3),
    ]
    inst = Instruction('V_WMMA_F64_16X16X4_F64', 'ENC_VOP3P', 0, operands)

    body = gen_mfma(inst, ['vdst'], ['src0', 'src1', 'src2'], 'cdna5')

    assert 'exec_dense_fp_matrix<4, 16, 32, 16, false, true>' in body
    assert 'rj_internal_arith_v_wmma_f64_16x16x4_f64_w32,' in body
    assert 'inst_.neg | (uint64_t(inst_.neg_hi) << 3)' in body
    assert '!src2_off ? std::optional<uint64_t>(const_acc) : std::nullopt' in body
    assert 'amdgpu::RegisterAccess(wf).read_scalar64(src2)' in body
    assert 'wf.fp_round_mode_f16_f64()' not in body
    assert 'wf.fp_denorm_mode_f16_f64()' not in body
    assert 'wf.exec()' in body
    assert 'amdgpu::exec_f64' not in body


def test_gfx1250_profile_enables_generator_backed_quirks():
    profile = Cdna5Profile()

    assert profile.uses_packed_16bit_e32_source_selectors
    assert profile.uses_true16_vop3_opsel
    assert profile.vbuffer_store_data_uses_dst_vgpr_msb_role
    assert profile.buffer_payload_reads_use_effective_exec_mask
    assert profile.generate_scaled_wmma_vop3px2
    assert profile.smem_address_uses_access_size
    assert profile.ds_transpose_ignores_exec
    assert profile.vop3_cmp_sdst_size_bits == 32
    assert profile.vop3_cndmask_selector_size_bits == 32
    assert profile.vop3_carry_mask_size_bits == 32


@pytest.mark.parametrize(
    'enc_name,inst_name,operand_name,expected_role',
    [
        ('ENC_VOP2', 'V_FMAMK_F16', 'vsrc1', 'Src2'),
        ('ENC_VOP2', 'V_FMAMK_F32', 'vsrc1', 'Src2'),
        ('ENC_VOP2', 'V_FMAMK_F64', 'vsrc1', 'Src2'),
        ('ENC_VOP2', 'V_MADMK_F16', 'vsrc1', 'Src2'),
        ('ENC_VOP2', 'V_MADMK_F32', 'vsrc1', 'Src2'),
        ('ENC_VOP2', 'V_ADD_F32', 'vsrc1', 'Src1'),
        ('ENC_VOP1', 'V_SWAP_B32', 'src0', 'Src0'),
        ('ENC_VDS', 'DS_STORE_ADDTID_B32', 'data0', 'Src1'),
        ('ENC_VDS', 'DS_STORE_2ADDR_B32', 'data1', 'Src2'),
        ('ENC_VDS', 'DS_LOAD_TR4_B64', 'vdst', 'Dst'),
        ('ENC_VGLOBAL', 'GLOBAL_STORE_ADDTID_B32', 'vsrc', 'Src1'),
        ('ENC_VGLOBAL', 'GLOBAL_LOAD_ASYNC_TO_LDS_B8', 'vdst', 'Dst'),
        ('ENC_VGLOBAL', 'GLOBAL_LOAD_ASYNC_TO_LDS_B8', 'vaddr', 'Src0'),
    ],
)
def test_gfx1250_vgpr_msb_roles_follow_physical_encoding_slots(
    enc_name: str, inst_name: str, operand_name: str, expected_role: str
):
    codegen = object.__new__(CodeGenerator)
    operand = SimpleNamespace(name=operand_name)

    assert codegen._fixed_vgpr_msb_role(enc_name, inst_name, operand) == expected_role


def test_rdna3_profile_enables_gfx11_vop3_true16_only():
    profile = Rdna3Profile()

    assert profile.uses_packed_16bit_e32_source_selectors
    assert profile.uses_true16_vop3_opsel
    assert not profile.vbuffer_store_data_uses_dst_vgpr_msb_role
    assert not profile.buffer_payload_reads_use_effective_exec_mask


def test_rdna4_profile_enables_gfx12_true16_and_mode_hwregs_only():
    profile = Rdna4Profile()

    assert profile.uses_packed_16bit_e32_source_selectors
    assert profile.uses_true16_vop3_opsel
    assert not profile.vbuffer_store_data_uses_dst_vgpr_msb_role
    assert not profile.buffer_payload_reads_use_effective_exec_mask
    assert not profile.generate_scaled_wmma_vop3px2
    assert not profile.smem_address_uses_access_size
    assert not profile.ds_transpose_ignores_exec
    assert profile.vop3_cmp_sdst_size_bits is None
    assert profile.vop3_cndmask_selector_size_bits is None
    assert profile.vop3_carry_mask_size_bits is None


def test_gfx1250_vop3_compare_sdst_uses_wave32_mask_size():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(profile=Cdna5Profile())
    sem = SimpleNamespace(semantic_class='vector_cmp')

    dst = SimpleNamespace(is_output=True, name='vdst', operand_type='OPR_SREG')
    src = SimpleNamespace(is_output=False, name='src0', operand_type='OPR_SRC')

    assert codegen._operand_size_override('ENC_VOP3', dst, sem) == '32'
    assert codegen._operand_size_override('ENC_VOPC', dst, sem) is None
    assert codegen._operand_size_override('ENC_VOP3', src, sem) is None

    cmpx = SimpleNamespace(semantic_class='vector_cmpx')
    assert codegen._operand_size_override('ENC_VOP3', dst, cmpx) is None


def test_gfx1250_vop3_cndmask_selector_uses_wave32_mask_size():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(profile=Cdna5Profile())
    sem = SimpleNamespace(semantic_class='vector_cndmask')

    selector = SimpleNamespace(is_output=False, name='src2', operand_type='OPR_SREG')
    source = SimpleNamespace(is_output=False, name='src0', operand_type='OPR_SRC')

    assert codegen._operand_size_override('ENC_VOP3', selector, sem) == '32'
    assert codegen._operand_size_override('ENC_VOP3', source, sem) is None


def test_gfx1250_vop3_carry_operands_use_wave32_mask_size():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(profile=Cdna5Profile())
    sem = SimpleNamespace(semantic_class='vector_add_co')

    carry_out = SimpleNamespace(is_output=True, name='sdst', operand_type='OPR_SREG')
    carry_in = SimpleNamespace(is_output=False, name='src2', operand_type='OPR_SREG')
    source = SimpleNamespace(is_output=False, name='src0', operand_type='OPR_SRC')

    assert codegen._operand_size_override('ENC_VOP3', carry_out, sem) == '32'
    assert codegen._operand_size_override('ENC_VOP3', carry_in, sem) == '32'
    assert codegen._operand_size_override('ENC_VOP3', source, sem) is None
    assert codegen._operand_size_override('ENC_VOP2', carry_out, sem) is None


@pytest.mark.parametrize('semantic_class', ['vector_div_scale', 'vector_mad_64_32'])
def test_gfx1250_vop3_auxiliary_mask_outputs_use_wave32_size(semantic_class):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(profile=Cdna5Profile())
    sem = SimpleNamespace(semantic_class=semantic_class)

    mask_out = SimpleNamespace(is_output=True, name='sdst', operand_type='OPR_SREG')
    vector_out = SimpleNamespace(is_output=True, name='vdst', operand_type='OPR_VGPR')

    assert codegen._operand_size_override('ENC_VOP3', mask_out, sem) == '32'
    assert codegen._operand_size_override('ENC_VOP3', vector_out, sem) is None
    assert codegen._operand_size_override('ENC_VOP2', mask_out, sem) is None


def test_ds_swizzle_generator_uses_addr_source_for_ds_and_vds():
    def body_for(enc_name: str) -> str:
        codegen = object.__new__(CodeGenerator)
        codegen.isa_spec = SimpleNamespace(
            arch_name='cdna5',
            profile=Cdna5Profile(),
            inst_encodings=[],
            encoding_map={},
        )
        inst = Instruction(
            'DS_SWIZZLE_B32',
            enc_name,
            0,
            [
                Operand('vdst', 32, 'OPR_VGPR', False, True, False, False, 0),
                Operand('addr', 32, 'OPR_VGPR', True, False, False, False, 1),
            ],
        )
        sem = InstructionSemantics('DS_SWIZZLE_B32', 'ds_swizzle')
        return codegen._gen_execute_body(inst, sem, enc_name)

    vds_body = body_for('ENC_VDS')
    ds_body = body_for('ENC_DS')

    for body in (vds_body, ds_body):
        assert 'amdgpu::arith::execute_ds_swizzle(' in body
        assert 'vdst, addr, offset);' in body
        assert 'data0' not in body


def test_packed_16bit_source_gate_is_limited_to_e32_16bit_sources():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(profile=Cdna5Profile())

    packed_src = SimpleNamespace(
        is_input=True, is_output=False, size=16, operand_type='OPR_SRC'
    )
    packed_vgpr_src = SimpleNamespace(
        is_input=True, is_output=False, size=16, operand_type='OPR_VGPR'
    )
    wide_src = SimpleNamespace(
        is_input=True, is_output=False, size=32, operand_type='OPR_SRC'
    )
    dst = SimpleNamespace(
        name='vdst', is_input=False, is_output=True, size=16, operand_type='OPR_VGPR'
    )

    assert codegen._operand_uses_packed_16bit_source('ENC_VOP1', packed_src)
    assert codegen._operand_uses_packed_16bit_source('ENC_VOP2', packed_src)
    assert codegen._operand_uses_packed_16bit_source('ENC_VOPC', packed_src)
    assert codegen._operand_uses_packed_16bit_source('ENC_VOPC', packed_vgpr_src)
    assert not codegen._operand_uses_packed_16bit_source('ENC_VOP3', packed_src)
    assert not codegen._operand_uses_packed_16bit_source('ENC_VOP1', wide_src)
    assert not codegen._operand_uses_packed_16bit_source('ENC_VOP1', dst)
    assert codegen._operand_uses_packed_16bit_source('ENC_VOP2', dst, reads_dst=True)
    assert codegen._operand_uses_packed_16bit_dst('ENC_VOP1', dst)
    assert codegen._operand_uses_packed_16bit_dst('ENC_VOP2', dst)
    assert not codegen._operand_uses_packed_16bit_dst('ENC_VOP3', dst)


def test_output_operand_read_facts_cover_liveness_sensitive_families():
    codegen = object.__new__(CodeGenerator)
    codegen.semantics = SimpleNamespace(
        instructions={
            'V_WRITELANE_B32': InstructionSemantics(
                'V_WRITELANE_B32', 'vector_writelane'
            ),
            'V_SWAP_B32': InstructionSemantics('V_SWAP_B32', 'vector_swap'),
            'BUFFER_ATOMIC_ADD': InstructionSemantics(
                'BUFFER_ATOMIC_ADD', 'buffer_atomic'
            ),
            'S_ADDK_I32': InstructionSemantics('S_ADDK_I32', 'scalar_addk'),
            'S_CMOVK_I32': InstructionSemantics('S_CMOVK_I32', 'scalar_cmovk'),
        }
    )

    vdst = Operand('vdst', 32, 'OPR_VGPR', False, True, False, False, 0)
    swap_src0 = Operand('src0', 32, 'OPR_SRC_VGPR', False, True, False, False, 1)
    vdata = Operand('vdata', 32, 'OPR_VGPR', False, True, False, False, 0)
    sdst = Operand('sdst', 32, 'OPR_SDST', False, True, False, False, 0)
    true16_vdst = Operand('vdst', 16, 'OPR_VGPR', False, True, False, False, 0)

    assert codegen._output_operand_is_also_source(
        Instruction('V_WRITELANE_B32', 'ENC_VOP3', 0, [vdst]), vdst
    )
    assert codegen._output_operand_is_also_source(
        Instruction('V_SWAP_B32', 'ENC_VOP3', 0, [vdst, swap_src0]), vdst
    )
    assert codegen._output_operand_is_also_source(
        Instruction('V_SWAP_B32', 'ENC_VOP3', 0, [vdst, swap_src0]), swap_src0
    )
    assert codegen._output_operand_is_also_source(
        Instruction('BUFFER_ATOMIC_ADD', 'ENC_MUBUF', 0, [vdata]), vdata
    )
    assert codegen._output_operand_is_also_source(
        Instruction('S_ADDK_I32', 'ENC_SOPK', 0, [sdst]), sdst
    )
    assert codegen._output_operand_is_also_source(
        Instruction('S_CMOVK_I32', 'ENC_SOPK', 0, [sdst]), sdst
    )
    # A sub-dword (true16) destination is a partial def: the old lane value
    # survives, so it is a read too. That read is surfaced through an
    # implicit_uses() override (see _partial_def_outputs), NOT by appending the
    # destination to src_operands_ — appending it would print the destination a
    # second time in disassembly and misrepresent the architectural sources.
    # _output_operand_is_also_source therefore returns False for this case.
    assert not codegen._output_operand_is_also_source(
        Instruction('V_ADD_F16', 'ENC_VOP3', 0, [true16_vdst]), true16_vdst
    )


def test_mnemonic_fallbacks_cover_unmodeled_read_write_outputs():
    codegen = object.__new__(CodeGenerator)
    codegen.semantics = SimpleNamespace(instructions={})

    vdst = Operand('vdst', 32, 'OPR_VGPR', False, True, False, False, 0)
    vdata = Operand('vdata', 32, 'OPR_VGPR', False, True, False, False, 0)
    sdata = Operand('sdata', 32, 'OPR_SREG', False, True, False, False, 0)

    for name in (
        'V_CVT_PKACCUM_U8_F32',
        'V_PK_FMAC_F16',
        'V_SMFMAC_F32_16X16X32_BF16',
        'V_DOT2C_F32_BF16',
    ):
        assert codegen._output_operand_is_also_source(
            Instruction(name, 'ENC_VOP3', 0, [vdst]), vdst
        )

    for name, opnd in (
        ('BUFFER_ATOMIC_ADD', vdata),
        ('S_ATOMIC_ADD', sdata),
        ('S_BUFFER_ATOMIC_ADD', sdata),
    ):
        assert codegen._output_operand_is_also_source(
            Instruction(name, 'ENC_UNKNOWN', 0, [opnd]), opnd
        )


def test_gfx1250_generated_vop2_uses_packed_16bit_vsrc1(
    gfx1250_generated_root: Path,
):
    vop2_cpp = (gfx1250_generated_root / 'vop2.cpp').read_text()

    assert 'vsrc1(16, OperandType::OPR_VGPR,' in vop2_cpp
    assert (
        'static_cast<unsigned short>(reinterpret_cast<const OpEncoding *>(inst)->vsrc1), true)'
        in vop2_cpp
    )


def test_gfx1250_generated_vop1_selects_packed_destination_overload(
    gfx1250_generated_root: Path,
):
    vop1_cpp = (gfx1250_generated_root / 'vop1.cpp').read_text()

    compact_ctor = ''.join(
        _generated_constructor_body(vop1_cpp, 'VCvtF16F32Vop1').split()
    )

    assert (
        'vdst(16,OperandType::OPR_VGPR,static_cast<unsignedshort>('
        'reinterpret_cast<constOpEncoding*>(inst)->vdst),false,true)' in compact_ctor
    )


def test_gfx1250_generated_vop2_fmac_f16_reads_packed_vdst(
    gfx1250_generated_root: Path,
):
    vop2_cpp = (gfx1250_generated_root / 'vop2.cpp').read_text()

    ctor = _generated_constructor_body(vop2_cpp, 'VFmacF16Vop2')

    assert 'vdst(16, OperandType::OPR_VGPR,' in ctor
    compact_ctor = ''.join(ctor.split())
    assert (
        'vdst(16,OperandType::OPR_VGPR,static_cast<unsignedshort>('
        'reinterpret_cast<constOpEncoding*>(inst)->vdst),true,true)' in compact_ctor
    )


def test_cdna3_generated_pk_fmac_f16_preserves_accumulator_source_order(
    amdgpu_generated_root: Path,
):
    vop2_cpp = (amdgpu_generated_root / 'cdna3' / 'vop2.cpp').read_text()
    ctor = _generated_constructor_body(vop2_cpp, 'VPkFmacF16Vop2')

    assert ctor.index('src_operands_[0] = &vdst;') < ctor.index(
        'src_operands_[1] = &src0;'
    )
    assert ctor.index('src_operands_[1] = &src0;') < ctor.index(
        'src_operands_[2] = &vsrc1;'
    )


def test_gfx1250_generated_high_vgpr_paths_use_logical_operands(
    amdgpu_generated_root: Path,
    gfx1250_generated_root: Path,
    execute_shared_path: Path,
):
    vop1 = (gfx1250_generated_root / 'vop1.cpp').read_text()
    vop1_exec = (gfx1250_generated_root / 'vop1_exec.cpp').read_text()
    vop2 = (gfx1250_generated_root / 'vop2.cpp').read_text()
    vop2_exec = (gfx1250_generated_root / 'vop2_exec.cpp').read_text()
    vds = (gfx1250_generated_root / 'vds.cpp').read_text()
    vds_exec = (gfx1250_generated_root / 'vds_exec.cpp').read_text()
    vglobal = (gfx1250_generated_root / 'vglobal.cpp').read_text()
    vopd = (gfx1250_generated_root / 'vopd.cpp').read_text()
    cdna4_vop2_exec = (amdgpu_generated_root / 'cdna4' / 'vop2_exec.cpp').read_text()
    shared = execute_shared_path.read_text()

    mov_b16 = _generated_method_body(vop1_exec, 'VMovB16Vop1', 'VMovB64Vop1')
    assert 'execute_integer16<1>' in mov_b16
    assert 'modifiers, vdst, src0);' in mov_b16
    assert 'wf.vgpr_alloc().base + ((inst_.src0 - 256) & 0x7fu)' not in mov_b16

    fmac_f16 = _generated_method_body(vop2_exec, 'VFmacF16Vop2', 'VFmamkF16Vop2')
    assert 'execute_float_ternary16' in fmac_f16
    assert '0, vdst, src0, vsrc1, vdst, false);' in fmac_f16
    assert 'base + (inst_.vdst & 0x7fu), lane)' not in fmac_f16

    add_co = _generated_method_body(cdna4_vop2_exec, 'VAddCoU32Vop2', 'VSubCoU32Vop2')
    assert_routes_symbol(add_co, 'rj_internal_arith_v_add_co_u32_w64')
    assert 'execute_carry32' in add_co

    # Migrated DS routing passes logical operands to the bridge, preserving
    # the high-VGPR addressing contract instead of reconstructing raw indices.
    for name, next_name in (
        ('DsPermuteB32Vds', 'DsBpermuteB32Vds'),
        ('DsBpermuteB32Vds', 'DsBpermuteFiB32Vds'),
        ('DsBpermuteFiB32Vds', 'DsStoreB96Vds'),
    ):
        body = _generated_method_body(vds_exec, name, next_name)
        assert 'amdgpu::arith::execute_ds_permute<' in body
        assert 'vdst, addr, data0, offset);' in body
        assert 'vb + inst.inst_' not in body

    assert (
        'd->dst_reg_base =\n'
        '      wf.vgpr_alloc().base +\n'
        '      *Isa::resolved_vgpr_offset(' in vds_exec
    )
    assert 'data0.set_vgpr_msb_role(amdgpu::VgprMsbRole::Src1);' in vds
    assert 'vsrc.set_vgpr_msb_role(amdgpu::VgprMsbRole::Src1);' in vglobal
    assert 'vdst.set_vgpr_msb_role(amdgpu::VgprMsbRole::Dst);' in vglobal
    assert 'vaddr.set_vgpr_msb_role(amdgpu::VgprMsbRole::Src0);' in vglobal
    for class_name in ('VFmamkF16Vop2', 'VFmamkF32Vop2', 'VFmamkF64Vop2'):
        constructor = _generated_constructor_body(vop2, class_name)
        assert 'vsrc1.set_valu_source_role(amdgpu::VgprMsbRole::Src2);' in constructor
    assert 'src0.set_valu_source_role(amdgpu::VgprMsbRole::Src0);' in vop1
    assert 'op->set_vopd_source()' in vopd
    assert 'srcx1_.set_vgpr_msb_role(opx_ == kVopdFmamkF32' in vopd
    assert 'srcy1_.set_vgpr_msb_role(opy_ == kVopdFmamkF32' in vopd


def test_gfx1250_generated_vop3_mad_u16_uses_true16_helpers(
    gfx1250_generated_root: Path,
):
    vop3_ternary = (gfx1250_generated_root / 'vop3_exec_ternary.cpp').read_text()
    body = _generated_method_body(vop3_ternary, 'VMadU16Vop3', 'VXadU32Vop3')

    assert_routes_symbol(body, 'rj_internal_arith_v_mad_u16_w32')
    assert 'execute_integer16<3>' in body
    for selector in ('A', 'B', 'C', 'D'):
        assert f'RJ_INTERNAL_ARITH_ALU_HIGH_{selector}' in body


def test_generated_special_vop3_true16_paths_use_selected_halves(
    execute_shared_path: Path,
    amdgpu_generated_root: Path,
):
    execute_shared = execute_shared_path.read_text()

    rdna2_vop3 = (amdgpu_generated_root / 'rdna2' / 'vop3_exec.cpp').read_text()
    for name, func in [
        ('VMadU32U16Vop3', 'rj_internal_arith_v_mad_u32_u16_w32'),
        ('VMadI32I16Vop3', 'rj_internal_arith_v_mad_i32_i16_w32'),
    ]:
        body = _generated_function_body(rdna2_vop3, f'void {name}::execute_impl')
        assert_routes_symbol(body, func)
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_A' in body
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_B' in body
    div_fixup = _generated_function_body(
        rdna2_vop3, 'void VDivFixupF16Vop3::execute_impl'
    )
    assert_routes_symbol(div_fixup, 'rj_internal_arith_v_div_fixup_f16_w32_gfx10')
    assert 'execute_float_ternary16' in div_fixup

    pack = _generated_function_body(rdna2_vop3, 'void VPackB32F16Vop3::execute_impl')
    assert_routes_symbol(pack, 'rj_internal_arith_v_pack_b32_f16_w64_gfx10')
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_A' in pack
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_B' in pack
    assert '/*half_sources=*/true' in pack
    assert 'inline void execute_v_pack_b32_f16_vop3' not in execute_shared


def test_cdna_generated_vop3_b16_i16_u16_paths_use_selected_halves(
    cdna4_generated_root: Path,
):
    vop3 = (cdna4_generated_root / 'vop3_exec.cpp').read_text()
    cases = [
        ('VLshlrevB16Vop3', 'VLshrrevB16Vop3', 2),
        ('VLshrrevB16Vop3', 'VAshrrevI16Vop3', 2),
        ('VAshrrevI16Vop3', 'VMaxF16Vop3', 2),
        ('VMadU16Vop3', 'VMadI16Vop3', 3),
        ('VMadI16Vop3', 'VFmaF16Vop3', 3),
    ]

    for class_name, next_class_name, src_count in cases:
        body = _generated_method_body(vop3, class_name, next_class_name)
        assert 'amdgpu::execute_v_' not in body
        assert 'const uint32_t opsel = amdgpu::vop3_opsel(inst_);' in body
        assert f'execute_integer16<{src_count}, true>' in body
        for selector in ('A', 'B', 'C')[:src_count]:
            assert f'RJ_INTERNAL_ARITH_ALU_HIGH_{selector}' in body
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_f32_to_f64_conversion_uses_arithmetic(arch, amdgpu_generated_root: Path):
    text = (amdgpu_generated_root / arch / 'vop3_exec.cpp').read_text()
    body = text.split('void VCvtF64F32Vop3::execute_impl', 1)[1].split('\n}', 1)[0]
    suffix = (
        '' if arch == 'rdna3_5' else '_gfx9' if arch in ('cdna1', 'cdna2') else '_gfx10'
    )
    assert_routes_symbol(body, 'rj_internal_arith_v_cvt_f64_f32_w64' + suffix)
    assert 'execute_float_conversion' in body
    for field in ('inst_.abs', 'inst_.neg', 'inst_.omod', 'inst_.clamp'):
        assert field in body
    assert 'RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in body


def test_generated_vop3_f16_alu_paths_split_shared_generic_from_true16(
    execute_shared_path: Path,
    amdgpu_generated_root: Path,
    gfx1250_generated_root: Path,
):
    execute_shared = execute_shared_path.read_text()
    gfx1250_vop3_alu = (gfx1250_generated_root / 'vop3_exec_alu.cpp').read_text()
    gfx1250_vop3_ternary = (
        gfx1250_generated_root / 'vop3_exec_ternary.cpp'
    ).read_text()

    # Older generic unary forms now use the library; packed and gfx1250 users remain legacy.
    assert 'inline void execute_v_ceil_f16_vop3' not in execute_shared
    unary = _generated_function_body(
        (amdgpu_generated_root / 'rdna2' / 'vop3_exec.cpp').read_text(),
        'void VCeilF16Vop3::execute_impl',
    )
    assert_routes_symbol(unary, 'rj_internal_arith_v_ceil_f16_w32')
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_A' not in unary
    assert 'execute_float_unary16' in unary

    # No shared ADD VOP3 caller remains: gfx10 owns its status in the library,
    # while the CDNA and gfx11/12 executors bind their own numerical policies.
    assert 'inline void execute_v_add_f16_vop3(' not in execute_shared
    for arch, suffix in [('rdna1', 'gfx1010'), ('rdna2', 'gfx1030')]:
        source = (amdgpu_generated_root / arch / 'vop3_exec.cpp').read_text()
        binary = _generated_function_body(source, 'void VAddF16Vop3::execute_impl')
        assert_routes_symbol(binary, 'rj_internal_arith_v_add_f16_w32_gfx11')
        assert 'const uint32_t opsel = 0;' in binary
        assert 'read_vop3_true16_src' not in binary
        assert 'write_vop3_true16_dst' not in binary

    rdna2_vop3 = (amdgpu_generated_root / 'rdna2' / 'vop3_exec.cpp').read_text()
    ternary = _generated_function_body(rdna2_vop3, 'void VFmaF16Vop3::execute_impl')
    assert 'arith::execute_float_ternary16' in ternary
    assert_routes_symbol(ternary, 'rj_internal_arith_v_fma_f16_w32_gfx11')
    assert 'fp_mode::fma_f16' not in ternary
    assert 'read_vop3_true16_src' not in ternary
    assert 'write_vop3_true16_dst' not in ternary

    true16_unary = _generated_method_body(
        gfx1250_vop3_alu, 'VCeilF16Vop3', 'VTruncF16Vop3'
    )
    assert_routes_symbol(true16_unary, 'rj_internal_arith_v_ceil_f16_w32_gfx1250')
    assert 'execute_cdna_integral_unary<true, false>' in true16_unary
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_A' in true16_unary
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in true16_unary

    assert 'read_vop3_true16_src' not in true16_unary

    true16_binary = _generated_method_body(
        gfx1250_vop3_alu, 'VAddF16Vop3', 'VSubF16Vop3'
    )
    assert_routes_symbol(true16_binary, 'rj_internal_arith_v_add_f16_w32_gfx1250')
    assert 'execute_float_binary16' in true16_binary
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_A' in true16_binary
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_B' in true16_binary
    assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in true16_binary
    assert 'modifiers, vdst, src0, src1, false);' in true16_binary

    true16_ternary = _generated_method_body(
        gfx1250_vop3_ternary, 'VFmaF16Vop3', 'VMin3I16Vop3'
    )

    assert_routes_symbol(true16_ternary, 'rj_internal_arith_v_fma_f16_w32_gfx1250')
    assert 'execute_float_ternary16' in true16_ternary
    for operand in ('A', 'B', 'C', 'D'):
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_' + operand in true16_ternary
    assert 'modifiers, vdst, src0, src1, src2, false);' in true16_ternary


@pytest.mark.parametrize('arch_name', ['rdna3_5', 'rdna4', 'cdna5'])
def test_scalar_f16_source_lowering_uses_numeric_operand_format(arch_name):
    spec = Parser(
        str(_mrisa_dir() / f'amdgpu_isa_{arch_name}.xml'),
        _profile_for_arch(arch_name),
    ).parse()
    semantics = derive_all_semantics(spec)
    generator = CodeGenerator(spec, '', semantics)
    arithmetic = 'S_MIN_F16' if arch_name == 'rdna3_5' else 'S_ADD_F16'
    cases = [
        (arithmetic, ('ssrc0', 'ssrc1'), False),
        ('S_CVT_F32_F16', ('ssrc0',), False),
        ('S_CVT_HI_F32_F16', ('ssrc0',), True),
        ('S_SEXT_I32_I16', (), False),
        ('S_PACK_LL_B32_B16', (), False),
        ('S_PACK_LH_B32_B16', (), False),
        ('S_PACK_HH_B32_B16', (), False),
        ('S_PACK_HL_B32_B16', (), False),
    ]
    for name, numeric_sources, high in cases:
        enc, inst = next(
            (enc, inst)
            for enc in spec.inst_encodings
            for inst in enc.insts
            if inst.name == name
        )
        generator._current_inst_fields = {field.name for field in enc.ucode_fields}
        generator._current_operand_names = {operand.name for operand in inst.operands}
        generator._current_enc = enc
        body = generator._gen_execute_body(
            inst, semantics.instructions[name], enc.enc_name
        )

        for operand in inst.src_operands:
            if operand.name in numeric_sources:
                assert operand.data_format_name == 'FMT_NUM_F16', name
                suffix = ', true' if high else ''
                assert (
                    f'amdgpu::read_scalar_f16_carrier({operand.name}, wf{suffix})'
                    in body
                ), name
                assert f'.read_scalar({operand.name})' not in body, name
            else:
                assert operand.data_format_name != 'FMT_NUM_F16', name
                assert f'.read_scalar({operand.name})' in body, name
        if not numeric_sources:
            assert 'read_scalar_f16_carrier' not in body, name
        if high:
            if arch_name in ('rdna4', 'cdna5', 'rdna3_5'):
                # The rj-arith entry point selects the high half of the carrier.
                suffix = (
                    '_gfx1250'
                    if arch_name == 'cdna5'
                    else '_gfx1150' if arch_name == 'rdna3_5' else ''
                )
                assert f'rj_internal_arith_s_cvt_hi_f32_f16{suffix}(' in body
            else:
                assert '>> 16' in body, name


@pytest.mark.parametrize('arch_name', ['rdna3', 'rdna4', 'cdna4', 'cdna5'])
def test_generated_16bit_valu_inline_format_follows_each_source(
    arch_name, amdgpu_generated_root: Path
):
    spec = Parser(
        str(_mrisa_dir() / f'amdgpu_isa_{arch_name}.xml'),
        _profile_for_arch(arch_name),
    ).parse()
    generated_root = amdgpu_generated_root / _generated_dir_name(arch_name)
    source = '\n'.join(
        path.read_text()
        for path in sorted(generated_root.glob('vop*.cpp'))
        if '_exec' not in path.stem
    )
    cases = [
        ('ENC_VOP1', 'V_CVT_F16_I16', {'src0'}),
        ('ENC_VOP1', 'V_CVT_F16_U16', {'src0'}),
        ('ENC_VOP3', 'V_CVT_F16_I16', {'src0'}),
        ('ENC_VOP3', 'V_CVT_F16_U16', {'src0'}),
        ('ENC_VOP3', 'V_MAX_I16', {'src0', 'src1'}),
        ('ENC_VOP3', 'V_LSHLREV_B16', {'src0', 'src1'}),
        ('ENC_VOP2', 'V_ADD_F16', set()),
        ('ENC_VOP3', 'V_ADD_F16', set()),
        ('ENC_VOP2', 'V_LDEXP_F16', set()),
        ('ENC_VOP3', 'V_LDEXP_F16', set()),
        ('ENC_VOP3P', 'V_PK_ADD_F16', set()),
    ]
    if arch_name != 'cdna4':
        cases.extend(
            [
                ('ENC_VOP1', 'V_MOV_B16', {'src0'}),
                ('ENC_VOP3', 'V_CNDMASK_B16', {'src0', 'src1'}),
            ]
        )
    cases = [
        (encoding, name, dict.fromkeys(sources, 'F32'))
        for encoding, name, sources in cases
    ]
    bf16 = {
        'rdna3': ('ENC_VOP3', 'V_DOT2_BF16_BF16', {'src2': 'BF16'}),
        'rdna4': ('ENC_VOP3', 'V_DOT2_BF16_BF16', {'src2': 'BF16'}),
        'cdna4': ('ENC_VOP1', 'V_CVT_F32_BF16', {'src0': 'BF16'}),
        'cdna5': ('ENC_VOP1', 'V_TANH_BF16', {'src0': 'F32'}),
    }
    cases.append(bf16[arch_name])
    if arch_name in ('cdna4', 'cdna5'):
        cases.append(
            (
                'ENC_VOP3',
                'V_CVT_F32_BF16',
                {'src0': 'F32' if arch_name == 'cdna5' else 'BF16'},
            )
        )

    for encoding, name, expected_formats in cases:
        inst = next(
            inst
            for enc in spec.inst_encodings
            if enc.enc_name == encoding
            for inst in enc.insts
            if inst.name == name
        )
        constructor = _generated_constructor_body(source, inst.fmt_name)
        flagged = re.findall(
            r'(\w+)\.set_lane_inline_float_format\(Operand::LaneInlineFloatFormat::(\w+)\);',
            ''.join(constructor.split()),
        )
        assert dict(flagged) == expected_formats, inst.fmt_name
        assert len(flagged) == len(expected_formats), inst.fmt_name
        for operand in expected_formats:
            setter = constructor.index(f'{operand}.set_lane_inline_float_format(')
            assert setter > constructor.rfind(f'{operand} = '), inst.fmt_name

    operand_exec = (generated_root / 'operand_exec.cpp').read_text()
    assert 'uses_fp32_inline_constants' not in operand_exec
    chunk = operand_exec[operand_exec.index('void Operand::read_lane_chunk_exec(') :]
    chunk = chunk[: chunk.index('\n}')]
    assert 'out,count,read_lane_exec(wf,lane_base)' in ''.join(chunk.split())


@pytest.mark.parametrize(
    'arch_name',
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
def test_generated_legacy_16bit_alu_destinations_preserve_the_other_half(
    arch_name, amdgpu_generated_root: Path
):
    spec = Parser(
        str(_mrisa_dir() / f'amdgpu_isa_{arch_name}.xml'),
        _profile_for_arch(arch_name),
    ).parse()
    generated_root = amdgpu_generated_root / _generated_dir_name(arch_name)
    source = '\n'.join(
        path.read_text()
        for path in sorted(generated_root.glob('*.cpp'))
        if '_exec' not in path.stem
    )

    def constructor(encoding, name):
        inst = next(
            inst
            for enc in spec.inst_encodings
            if enc.enc_name == encoding
            for inst in enc.insts
            if inst.name == name
        )
        return inst, _generated_constructor_body(source, inst.fmt_name)

    legacy = arch_name in ('rdna1', 'rdna2')
    statement = 'vdst.set_register_byte_mask(0x3);'
    preserve = 'vdst.set_preserve_unwritten_bytes();'
    guard = (
        'if (reinterpret_cast<const OpEncoding*>(inst)->src0 != '
        f'amdgpu::SRC_SDWA) {{ {statement} {preserve} }}'
    )
    for encoding, name in [
        ('ENC_VOP1', 'V_CVT_F16_U16'),
        ('ENC_VOP2', 'V_ADD_F16'),
        ('ENC_VOP3', 'V_ADD_F16'),
        ('ENC_VOP3', 'V_MAX_I16'),
    ]:
        inst, body = constructor(encoding, name)
        destination = next(op for op in inst.dst_operands if op.name == 'vdst')
        assert destination.size == 16, inst.fmt_name
        mask_statement = statement
        if legacy and name == 'V_MAX_I16':
            mask_statement = 'vdst.set_register_byte_mask((amdgpu::vop3_opsel(inst_) & 8) ? 0xc : 0x3);'
            assert statement not in body, inst.fmt_name
        assert body.count(mask_statement) == int(legacy), inst.fmt_name
        assert body.count(preserve) == int(legacy), inst.fmt_name
        if legacy:
            guarded = ''.join(guard.split()) in ''.join(body.split())
            assert guarded == (encoding in ('ENC_VOP1', 'ENC_VOP2')), inst.fmt_name
            assert body.index(mask_statement) > body.rfind('vdst = '), inst.fmt_name

    exclusions = [
        ('ENC_SOP1', 'S_SEXT_I32_I16'),
        ('ENC_SOP2', 'S_PACK_LL_B32_B16'),
        ('ENC_VOP3P', 'V_PK_ADD_F16'),
    ]
    if legacy:
        exclusions.extend(
            [
                ('ENC_DS', 'DS_READ_I8_D16'),
                ('ENC_MUBUF', 'BUFFER_LOAD_UBYTE_D16'),
                ('ENC_FLAT', 'FLAT_LOAD_UBYTE_D16'),
                ('ENC_VOP1', 'V_SAT_PK_U8_I16'),
                ('ENC_VOP3', 'V_SAT_PK_U8_I16'),
            ]
        )
        for name, mask in [('V_FMA_MIXLO_F16', '0x3'), ('V_FMA_MIXHI_F16', '0xc')]:
            inst, body = constructor('ENC_VOP3P', name)
            masks = re.findall(r'vdst\.set_register_byte_mask\(([^)]+)\);', body)
            assert masks == [mask], inst.fmt_name
            assert 'amdgpu::SRC_SDWA' not in body, inst.fmt_name
            assert '.set_preserve_unwritten_bytes();' not in body, inst.fmt_name
    if arch_name in ('rdna3_5', 'rdna4', 'cdna5'):
        scalar = 'S_MIN_F16' if arch_name == 'rdna3_5' else 'S_ADD_F16'
        exclusions.append(('ENC_SOP2', scalar))
    for encoding, name in exclusions:
        inst, body = constructor(encoding, name)
        assert '.set_register_byte_mask(0x3);' not in body, inst.fmt_name
        assert '.set_preserve_unwritten_bytes();' not in body, inst.fmt_name
        if name == 'V_SAT_PK_U8_I16':
            assert next(op for op in inst.dst_operands if op.name == 'vdst').size == 16
            generator = CodeGenerator(spec, '', derive_all_semantics(spec))
            generator._current_inst_fields = set()
            execution = generator._gen_execute_body(
                inst, generator.semantics.instructions[name], encoding
            )
            assert_routes_symbol(
                execution, 'rj_internal_arith_v_sat_pk_u8_i16_w64_gfx942'
            )
            assert 'const uint64_t modifiers = 0u;' in execution
            assert (
                '0xF, modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D ? 0xC : 0xF' in execution
            )
            assert 'write_vop3_true16_dst' not in execution


def test_generated_pseudo_scalar_vop3_paths_ignore_exec_and_select_rdna4_half(
    execute_shared_path: Path,
    gfx1250_generated_root: Path,
    rdna4_generated_root: Path,
):
    execute_shared = execute_shared_path.read_text()
    source = (gfx1250_generated_root / 'vop3_exec_alu.cpp').read_text()
    for operation in ('Exp', 'Log', 'Rcp', 'Rsq', 'Sqrt'):
        body = _generated_function_body(
            source, f'void VS{operation}F32Vop3::execute_impl'
        )
        assert 'wf.exec()' not in body
        assert 'arith::execute_pseudo_scalar(' in body
        assert_routes_symbol(
            body, f'rj_internal_arith_v_s_{operation.lower()}_f32_gfx1250'
        )
        # The pseudo-scalar model ignores guest FP32 rounding and denorm modes.
        assert 'src0, false);' in body

    f16_generated_cases = [
        ('VSExpF16Vop3', 'VSLogF32Vop3'),
        ('VSLogF16Vop3', 'VSRcpF32Vop3'),
        ('VSRcpF16Vop3', 'VSRsqF32Vop3'),
        ('VSRsqF16Vop3', 'VSSqrtF32Vop3'),
        ('VSSqrtF16Vop3', 'VAddNcU16Vop3'),
    ]
    for generated_root, source_name in (
        (gfx1250_generated_root, 'vop3_exec_alu.cpp'),
        (rdna4_generated_root, 'vop3_exec.cpp'),
    ):
        source = (generated_root / source_name).read_text()
        constructor_source = (
            generated_root
            / (
                'vop3_alu.cpp'
                if generated_root == gfx1250_generated_root
                else 'vop3.cpp'
            )
        ).read_text()
        for class_name, next_class_name in f16_generated_cases:
            body = _generated_method_body(source, class_name, next_class_name)
            assert 'if (exec != 0)' not in body
            assert 'vop3_opsel' not in body
            assert 'read_vop3_true16_src' not in body
            assert '>> 16' not in body
            assert 'read_scalar_f16_carrier' not in body
            if generated_root in (rdna4_generated_root, gfx1250_generated_root):
                # The RDNA4 scalar handler selects the half of the full input word.
                operation = (
                    class_name.removeprefix('VS').removesuffix('F16Vop3').lower()
                )
                suffix = '_gfx1250' if generated_root == gfx1250_generated_root else ''
                assert_routes_symbol(
                    body, f'rj_internal_arith_v_s_{operation}_f16{suffix}'
                )
                assert 'amdgpu::arith::execute_pseudo_scalar(' in body
                assert 'src0, true);' in body
                bridge = (
                    generated_root.parents[1] / 'shared/rj_arith_float_exec.h'
                ).read_text()
                adapter = _generated_function_body(
                    bridge, 'inline void execute_pseudo_scalar('
                )
                assert 'wave.exec()' not in adapter
                assert 'registers.read_scalar(source)' in adapter
                assert 'registers.write_scalar(destination, result)' in adapter
                assert 'wave.fp_denorm_mode_f16_f64()' in adapter
                assert 'fp_round_mode' not in adapter  # ISA ignores guest rounding.
                rj_arith = (
                    generated_root.parents[7] / 'arith/src/scalar/pseudo_scalar.cpp'
                ).read_text()
                assert 'uint16_t(raw)' in rj_arith
                assert 'raw &= 65535' in rj_arith

            constructor = _generated_constructor_body(constructor_source, class_name)
            if generated_root == rdna4_generated_root:
                assert 'amdgpu::vop3_opsel(inst_)' in constructor
                assert 'simm32 >>' in constructor
                assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in body
            else:
                assert 'vop3_opsel' not in constructor
                assert 'simm32 & 0xFFFFu' in constructor
            assert (
                'src0.set_lane_inline_float_format(Operand::LaneInlineFloatFormat::F32);'
                in constructor
            )

        pseudo_scalar_constructors = [
            'VSExpF32Vop3',
            'VSExpF16Vop3',
            'VSLogF32Vop3',
            'VSLogF16Vop3',
            'VSRcpF32Vop3',
            'VSRcpF16Vop3',
            'VSRsqF32Vop3',
            'VSRsqF16Vop3',
            'VSSqrtF32Vop3',
            'VSSqrtF16Vop3',
        ]
        for class_name in pseudo_scalar_constructors:
            decode_body = _generated_decode_body(constructor_source, class_name)
            assert 'OpSelSdstExec::OPR_SDST_EXEC_EXEC_LO' in decode_body
            assert 'has an invalid SReg_32_XEXEC destination' in decode_body
            assert 'may not use VCC as a destination' not in decode_body
            assert decode_body.index(
                'has an invalid SReg_32_XEXEC destination'
            ) < decode_body.index('does not support DPP')
            assert '->opsel' not in decode_body
            assert 'vop3_opsel' not in decode_body
        assert constructor_source.count(
            'has an invalid SReg_32_XEXEC destination'
        ) == len(pseudo_scalar_constructors)

        generic_true16_constructor = _generated_constructor_body(
            constructor_source, 'VAddF16Vop3'
        )
        assert 'amdgpu::vop3_opsel(inst_)' in generic_true16_constructor
        assert 'may not use VCC as a destination' not in generic_true16_constructor

    ordinary_exp = _generated_function_body(
        (rdna4_generated_root / 'vop1_exec.cpp').read_text(),
        'void VExpF32Vop1::execute_impl(',
    )
    assert_routes_symbol(ordinary_exp, 'rj_internal_arith_v_exp_f32_w32_gfx12')
    assert 'amdgpu::arith::execute_float_unary32(' in ordinary_exp
    assert 'execute_pseudo_scalar' not in ordinary_exp


def test_generated_scalar_f16_arithmetic_delegates_overflow_policy(
    amdgpu_generated_root: Path,
):
    source = (amdgpu_generated_root / 'cdna5/sop2_exec.cpp').read_text()
    body = _generated_method_body(source, 'SAddF16Sop2', 'SSubF16Sop2')

    # The library keeps Compatibility's fixed narrowing; Loose may honor FP16_OVFL.
    assert 'rj_internal_arith_s_add_f16_gfx1250(flags,' in body
    assert 'flags |= RJ_INTERNAL_ARITH_FP16_OVFL' in body
    assert 'util::f32_to_f16' not in body


@pytest.fixture(scope='module', params=['local', 'shared'])
def generated_f16_sdwa_consumers(request, tmp_path_factory):
    output = tmp_path_factory.mktemp(f'f16_sdwa_{request.param}')
    architectures = ['rdna2'] if request.param == 'local' else ['rdna1', 'rdna2']
    _run(
        SimpleNamespace(
            isafiles=[
                f'{arch}:{_mrisa_dir() / f"amdgpu_isa_{arch}.xml"}'
                for arch in architectures
            ],
            gen_isas=True,
            gen_dbt=False,
            isa_output=str(output),
            dbt_output=None,
        )
    )
    return request.param, output


def test_local_true16_vop3_probe_routes_dpp_to_arithmetic(tmp_path):
    args = SimpleNamespace(
        isafiles=[f'rdna4:{_mrisa_dir() / "amdgpu_isa_rdna4.xml"}'],
        gen_isas=True,
        gen_dbt=False,
        isa_output=str(tmp_path),
        dbt_output=None,
    )

    _run(args)

    rdna4_vop3 = (tmp_path / 'rdna4' / 'vop3_exec.cpp').read_text()
    ceil_body = _generated_function_body(rdna4_vop3, 'void VCeilF16Vop3::execute_impl')
    ceil_modifier_body = _generated_function_body(
        rdna4_vop3, 'RJ_NOINLINE void VCeilF16Vop3::execute_modifier_impl'
    )

    assert 'arith::execute_float_unary16' in ceil_body
    assert_routes_symbol(ceil_body, 'rj_internal_arith_v_ceil_f16_w64_gfx12')
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_A' in ceil_body
        and 'RJ_INTERNAL_ARITH_ALU_HIGH_D' in ceil_body
    )
    assert 'inst_.src0 != amdgpu::SRC_DPP' not in ceil_body
    assert 'src0.clear_delegate();' not in ceil_body
    assert 'arith::execute_dpp_selection<16, true>' in ceil_modifier_body
    assert_routes_symbol(ceil_modifier_body, 'rj_internal_arith_v_ceil_f16_w64_gfx12')
    assert 'false, vdst, src0' in ceil_modifier_body
    assert 'ScopedOperandDelegate' not in ceil_modifier_body


def test_single_isa_cdna1_sources_preprocess_with_source_includes(
    tmp_path,
    monkeypatch,
    rocjitsu_include_roots,
):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ preprocessor is unavailable')

    monkeypatch.chdir(tmp_path)
    isa_output = Path('generated')
    generated_root = tmp_path / isa_output
    args = SimpleNamespace(
        isafiles=[f'cdna1:{_mrisa_dir() / "amdgpu_isa_cdna1.xml"}'],
        gen_isas=True,
        gen_dbt=False,
        isa_output=str(isa_output),
        dbt_output=None,
    )

    _run(args)

    shared_root = generated_root / 'shared'
    assert (shared_root / 'isa_properties.h').is_file()
    assert not (shared_root / 'execute_shared.h').exists()

    operand_adapters_include = (
        '#include "rocjitsu/isa/arch/amdgpu/shared/operand_adapters.h"'
    )
    for source_name in ('vop3_exec.cpp', 'vop3p_exec.cpp'):
        source = (generated_root / 'cdna1' / source_name).read_text()
        assert source.count(operand_adapters_include) == 1
        assert 'shared/execute_shared.h' not in source

    subprocess.run(
        [
            compiler,
            '-E',
            *(flag for root in rocjitsu_include_roots for flag in ('-I', str(root))),
            str(generated_root / 'cdna1' / 'vop3p_exec.cpp'),
            '-o',
            os.devnull,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_standard_profile_addition_compiles_against_stock_operation_catalog(
    tmp_path, rocjitsu_include_roots
):
    compiler = shutil.which('clang++') or shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ compiler is unavailable')
    additions = tmp_path / 'legacy_math.xml'
    additions.write_text(
        (_mrisa_dir() / 'amdgpu_isa_cdna1_legacy_math.xml')
        .read_text()
        .replace(
            '<InstructionName>V_EXP_LEGACY_F32</InstructionName>',
            '<InstructionName>V_EXP_LEGACY_EXAMPLE_F32</InstructionName>',
        )
    )
    output = tmp_path / 'generated'
    _run(
        SimpleNamespace(
            isafiles=[f'cdna1:{_mrisa_dir() / "amdgpu_isa_cdna1.xml"}'],
            isa_additions=[f'cdna1:{additions}'],
            gen_isas=True,
            gen_dbt=False,
            isa_output=str(output),
            dbt_output=None,
        )
    )
    source = output / 'cdna1' / 'vop1.cpp'
    body = _generated_function_body(
        source.read_text(), 'VExpLegacyExampleF32Vop1::VExpLegacyExampleF32Vop1'
    )
    assert 'set_amdgpu_operation(amdgpu::Operation::Unknown);' in body
    assert 'set_amdgpu_operation(amdgpu::Operation::V_MOV_B32);' in source.read_text()
    result = subprocess.run(
        [
            compiler,
            '-std=c++20',
            '-fsyntax-only',
            *(flag for root in rocjitsu_include_roots for flag in ('-I', str(root))),
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_custom_identity_preprocesses_with_profile_handwritten_includes(
    tmp_path, rocjitsu_include_roots
):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ preprocessor is unavailable')

    args = SimpleNamespace(
        isafiles=[f'gfx1250:{_mrisa_dir() / "amdgpu_isa_cdna5.xml"}'],
        gen_isas=True,
        gen_dbt=False,
        isa_output=str(tmp_path),
        dbt_output=None,
    )

    _run(args)

    generated_root = tmp_path / 'gfx1250'
    vop3p_header = (generated_root / 'vop3p.h').read_text()
    vop3p_source = (generated_root / 'vop3p_exec.cpp').read_text()
    vglobal_source = (generated_root / 'vglobal_exec.cpp').read_text()
    assert '#include "rocjitsu/isa/arch/amdgpu/cdna5/isa.h"' in vop3p_header
    assert '#include "rocjitsu/isa/arch/amdgpu/cdna5/mma_exec.h"' in vop3p_source
    assert '#include "rocjitsu/isa/arch/amdgpu/cdna5/addr_calc.h"' in vglobal_source

    for source_path in (
        generated_root / 'vop3p_exec.cpp',
        generated_root / 'vglobal_exec.cpp',
    ):
        subprocess.run(
            [
                compiler,
                '-E',
                *(
                    flag
                    for root in rocjitsu_include_roots
                    for flag in ('-I', str(root))
                ),
                str(source_path),
                '-o',
                os.devnull,
            ],
            check=True,
            capture_output=True,
            text=True,
        )


def test_single_isa_skips_dbt_generation(tmp_path, capsys):
    args = SimpleNamespace(
        isafiles=[f'cdna1:{_mrisa_dir() / "amdgpu_isa_cdna1.xml"}'],
        gen_isas=False,
        gen_dbt=True,
        isa_output=str(tmp_path),
        dbt_output=None,
    )

    _run(args)

    assert (
        'Skipping DBT generation: at least two ISAs are required.'
        in capsys.readouterr().err
    )
    assert not list(tmp_path.iterdir())


def test_multi_isa_dbt_output_defaults_to_isa_output(tmp_path):
    args = SimpleNamespace(
        isafiles=[
            f'rdna3_5:{_mrisa_dir() / "amdgpu_isa_rdna3_5.xml"}',
            f'rdna4:{_mrisa_dir() / "amdgpu_isa_rdna4.xml"}',
        ],
        gen_isas=False,
        gen_dbt=True,
        isa_output=str(tmp_path),
        dbt_output=None,
    )

    _run(args)

    assert (tmp_path / 'legalization_rdna3_5_to_rdna4.h').is_file()
    assert (tmp_path / 'encoding_fields.h').is_file()


@pytest.mark.parametrize('gen_isas', [False, True])
def test_encoding_translator_uses_selected_generated_include_tree(tmp_path, gen_isas):
    include_root = tmp_path / 'include'
    isa_output = include_root / 'custom' / 'generated'
    dbt_output = tmp_path / 'dbt'
    args = SimpleNamespace(
        isafiles=[
            f'cdna4:{_mrisa_dir() / "amdgpu_isa_cdna4.xml"}',
            f'rdna4:{_mrisa_dir() / "amdgpu_isa_rdna4.xml"}',
        ],
        gen_isas=gen_isas,
        gen_dbt=True,
        isa_output=str(isa_output),
        include_root=str(include_root),
        dbt_output=str(dbt_output),
    )

    _run(args)

    header = (dbt_output / 'encoding_cdna4_to_rdna4.h').read_text()
    assert '#include "custom/generated/cdna4/machine_insts.h"' in header
    assert '#include "custom/generated/rdna4/builders.h"' in header
    assert '#include "custom/generated/rdna4/machine_insts.h"' in header


def test_dbt_generation_canonicalizes_rdna35_cli_alias(tmp_path):
    generated_tables = []
    for output_name, alias in (
        ('underscore', 'rdna3_5'),
        ('documented', 'rdna3.5'),
    ):
        dbt_output = tmp_path / output_name
        args = SimpleNamespace(
            isafiles=[
                f'{alias}:{_mrisa_dir() / "amdgpu_isa_rdna3_5.xml"}',
                f'rdna4:{_mrisa_dir() / "amdgpu_isa_rdna4.xml"}',
            ],
            gen_isas=False,
            gen_dbt=True,
            isa_output=None,
            dbt_output=str(dbt_output),
        )

        _run(args)

        generated_tables.append(
            (dbt_output / 'legalization_rdna3_5_to_rdna4.h').read_text()
        )

    assert generated_tables[0] == generated_tables[1]


def test_single_isa_cndmask_routes_source_modifiers_to_rj_arith():
    spec = Parser(str(_mrisa_dir() / 'amdgpu_isa_rdna4.xml'), Rdna4Profile()).parse()
    semantics = derive_all_semantics(spec)
    generator = CodeGenerator(spec, '', semantics)
    vop3 = next(
        encoding for encoding in spec.inst_encodings if encoding.enc_name == 'ENC_VOP3'
    )
    cndmask = next(inst for inst in vop3.insts if inst.name == 'V_CNDMASK_B32')

    body = generator._gen_execute_body(
        cndmask, semantics.instructions[cndmask.name], vop3.enc_name
    )

    assert 'amdgpu::arith::execute_conditional<false>' in body
    for field, bit, flag in [
        ('abs', 1, 'ABS_A'),
        ('abs', 2, 'ABS_B'),
        ('neg', 1, 'NEG_A'),
        ('neg', 2, 'NEG_B'),
    ]:
        assert f'((inst_.{field} & {bit}) ? RJ_INTERNAL_ARITH_ALU_{flag} : 0u)' in body
    assert 'amdgpu::read_wave_mask_scalar(src2, wf)' in body


def test_rdna4_64bit_literal_widening_is_format_specific(tmp_path):
    args = SimpleNamespace(
        isafiles=[f'rdna4:{_mrisa_dir() / "amdgpu_isa_rdna4.xml"}'],
        gen_isas=True,
        gen_dbt=False,
        isa_output=str(tmp_path),
        dbt_output=None,
    )

    _run(args)

    vop3 = (tmp_path / 'rdna4' / 'vop3.cpp').read_text()
    signed_ctor = _generated_constructor_body(vop3, 'VCmpLtI64Vop3')
    unsigned_ctor = _generated_constructor_body(vop3, 'VCmpLtU64Vop3')
    operand_cpp = (tmp_path / 'rdna4' / 'operand.cpp').read_text()
    operand_exec_cpp = (tmp_path / 'rdna4' / 'operand_exec.cpp').read_text()

    assert 'Operand::make_literal32' in signed_ctor
    assert 'Operand::Literal32Widening::SignExtend' in signed_ctor
    assert 'static_cast<uint32_t>' in signed_ctor
    assert 'Operand::Literal32Widening::ZeroExtend' in unsigned_ctor
    assert 'if (literal32_widening_)' in operand_exec_cpp
    assert 'return widened_literal32_value();' in operand_exec_cpp
    assert 'case Literal32Widening::Replicate32:' in operand_cpp
    assert 'if (has_literal64_)' in operand_exec_cpp
    assert 'return literal64_value_;' in operand_exec_cpp
    assert 'uint64_t signed_literal32_value_' not in operand_cpp
    assert 'static_cast<uint32_t>(encoding_value_)' in operand_cpp
    assert (
        'std::format("0x{:x}", static_cast<uint32_t>(encoding_value_))' in operand_cpp
    )


def test_generated_literal32_widening_shapes_cover_gfx1250_and_cdna_vopc(
    gfx1250_generated_root: Path,
    tmp_path: Path,
):
    args = SimpleNamespace(
        isafiles=[f'cdna4:{_mrisa_dir() / "amdgpu_isa_cdna4.xml"}'],
        gen_isas=True,
        gen_dbt=False,
        isa_output=str(tmp_path),
        dbt_output=None,
    )
    _run(args)

    gfx_operand_exec = (gfx1250_generated_root / 'operand_exec.cpp').read_text()
    gfx_vop3_alu = _generated_split_model_source(gfx1250_generated_root, 'vop3_alu')
    gfx_vop3_data = (gfx1250_generated_root / 'vop3_data.cpp').read_text()
    gfx_vop3_ternary = (gfx1250_generated_root / 'vop3_ternary.cpp').read_text()
    gfx_vop3p = (gfx1250_generated_root / 'vop3p.cpp').read_text()
    cdna_vopc = (tmp_path / 'cdna4' / 'vopc.cpp').read_text()

    assert gfx_operand_exec.count('if (literal32_widening_)') == 2
    assert gfx_operand_exec.count('return widened_literal32_value();') == 2

    mixed_ctor = _generated_constructor_body(gfx_vop3_ternary, 'VMadNcI64I32Vop3')
    assert mixed_ctor.count('Operand::make_literal32') == 1
    assert 'src2 = Operand::make_literal32' in mixed_ctor
    assert 'Operand::Literal32Widening::SignExtend' in mixed_ctor

    packed_ctor = _generated_constructor_body(gfx_vop3p, 'VPkAddF32Vop3p')
    assert packed_ctor.count('Operand::make_literal32') == 2
    assert 'Operand::Literal32Widening::Replicate32' in packed_ctor

    cdna_vopc_ctor = _generated_constructor_body(cdna_vopc, 'VCmpLtI64Vopc')
    assert 'src0 = Operand::make_literal32' in cdna_vopc_ctor
    assert 'Operand::Literal32Widening::SignExtend' in cdna_vopc_ctor

    scalar_mask_ctors = (
        _generated_constructor_body(gfx_vop3_data, 'VCndmaskB32Vop3'),
        _generated_constructor_body(gfx_vop3_data, 'VCndmaskB16Vop3'),
        _generated_constructor_body(gfx_vop3_alu, 'VAddCoCiU32Vop3SdstEnc'),
        _generated_constructor_body(gfx_vop3_alu, 'VSubCoCiU32Vop3SdstEnc'),
        _generated_constructor_body(gfx_vop3_alu, 'VSubrevCoCiU32Vop3SdstEnc'),
    )
    for constructor in scalar_mask_ctors:
        assert 'src2 = Operand::make_literal32' not in constructor
        assert 'src2 = Operand(32, OperandType::OPR_SIMM64' not in constructor


def test_generated_rdna4_local_vop3_pack_paths_use_selected_halves(
    rdna4_generated_root: Path,
):
    rdna4_vop3 = (rdna4_generated_root / 'vop3_exec.cpp').read_text()

    for method in ('execute_impl', 'execute_modifier_impl'):
        pack = ' '.join(
            _generated_function_body(
                rdna4_vop3, f'void VPackB32F16Vop3::{method}'
            ).split()
        )
        assert '((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u)' in pack
        assert '((opsel & 2) ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u)' in pack
        assert 'execute_float_pack' in pack
        assert '/*half_sources=*/true' in pack
        assert_routes_symbol(pack, 'rj_internal_arith_v_pack_b32_f16_w64_gfx12')
        assert 'vdst, src0, src1' in pack
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' not in pack

    for kind in ('I16', 'U16'):
        for method in ('execute_impl', 'execute_modifier_impl'):
            pknorm = ' '.join(
                _generated_function_body(
                    rdna4_vop3, f'void VCvtPkNorm{kind}F16Vop3::{method}'
                ).split()
            )
            assert 'const uint32_t opsel = amdgpu::vop3_opsel(inst_);' in pknorm
            assert '((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u)' in pknorm
            assert '((opsel & 2) ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u)' in pknorm
            assert '((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u)' in pknorm
            assert 'execute_float_pack' in pknorm
            if method == 'execute_modifier_impl':
                assert 'vdst, src0, src1, true, 0xf, route' in pknorm
            else:
                assert '/*half_sources=*/true' in pknorm
            assert_routes_symbol(
                pknorm, f'rj_internal_arith_v_cvt_pk_norm_{kind.lower()}_f16_w64_gfx12'
            )
            assert 'vdst, src0, src1' in pknorm
            for operand, bit in (('A', 1), ('B', 2)):
                assert (
                    f'((inst_.abs & {bit}) ? RJ_INTERNAL_ARITH_ALU_ABS_{operand} : 0u)'
                    in pknorm
                )
                assert (
                    f'((inst_.neg & {bit}) ? RJ_INTERNAL_ARITH_ALU_NEG_{operand} : 0u)'
                    in pknorm
                )


def test_gfx1250_generated_vop3_lshrrev_b16_uses_true16_helpers(
    gfx1250_generated_root: Path,
):
    vop3_alu = (gfx1250_generated_root / 'vop3_exec_alu.cpp').read_text()
    body = _generated_method_body(vop3_alu, 'VLshrrevB16Vop3', 'VAshrrevI16Vop3')

    assert_routes_symbol(body, 'rj_internal_arith_v_lshrrev_b16_w32')
    assert 'execute_integer16<2>' in body
    for selector in ('A', 'B', 'D'):
        assert f'RJ_INTERNAL_ARITH_ALU_HIGH_{selector}' in body
    assert 'inst.vdst.write_lane' not in body


def test_gfx1250_generated_vop3_auxiliary_masks_are_wave32(
    gfx1250_generated_root: Path,
):
    source = _generated_split_model_source(gfx1250_generated_root, 'vop3_alu')

    for class_name in (
        'VDivScaleF32Vop3SdstEnc',
        'VDivScaleF64Vop3SdstEnc',
        'VMadCoU64U32Vop3SdstEnc',
        'VMadCoI64I32Vop3SdstEnc',
    ):
        ctor = _generated_constructor_body(source, class_name)
        assert 'sdst(32, OperandType::OPR_SREG' in ctor


def test_generated_operand_validates_scalar_register_selector_intervals(
    amdgpu_generated_root: Path,
):
    for arch in ('rdna1', 'rdna2'):
        operand = ''.join(
            (amdgpu_generated_root / arch / 'operand.cpp').read_text().split()
        )
        assert (
            'caseOperandType::OPR_SREG:'
            'if(!((encoding_value>=0&&encoding_value<=123)||'
            '(encoding_value>=125&&encoding_value<=125))' in operand
        )
        assert (
            'defer_encoding_error(EncodingError::InvalidScalarRegisterSelector);'
            in operand
        )


def test_generated_operand_validates_scalar_register_selector_variants(
    gfx1250_generated_root: Path, rdna4_generated_root: Path
):
    gfx1250_operand = ''.join(
        (gfx1250_generated_root / 'operand.cpp').read_text().split()
    )
    assert 'caseOperandType::OPR_SREG_M0:' in gfx1250_operand

    rdna4_operand = ''.join((rdna4_generated_root / 'operand.cpp').read_text().split())
    assert (
        'caseOperandType::OPR_SREG_LITERAL:'
        'if(!((encoding_value>=0&&encoding_value<=124)||'
        '(encoding_value>=255&&encoding_value<=255))' in rdna4_operand
    )


def test_generated_operand_validates_scalar_selector_families(
    amdgpu_generated_root: Path,
):
    operand = ''.join(
        (amdgpu_generated_root / 'cdna1' / 'operand.cpp').read_text().split()
    )

    assert (
        'caseOperandType::OPR_SDST:'
        'if(!((encoding_value>=0&&encoding_value<=124)||'
        '(encoding_value>=126&&encoding_value<=127))' in operand
    )
    assert (
        'caseOperandType::OPR_SSRC_NOLIT:'
        'if(!((encoding_value>=0&&encoding_value<=124)||'
        '(encoding_value>=126&&encoding_value<=208)||'
        '(encoding_value>=235&&encoding_value<=248)||'
        '(encoding_value>=251&&encoding_value<=253))' in operand
    )
    assert 'defer_encoding_error(EncodingError::InvalidSelector);' in operand
    assert (
        'defer_encoding_error(EncodingError::InvalidScalarSourceSelector);' in operand
    )


def test_generated_operand_validates_barrier_id_selectors(
    gfx1250_generated_root: Path, rdna4_generated_root: Path
):
    for root, negative_max in (
        (gfx1250_generated_root, 196),
        (rdna4_generated_root, 194),
    ):
        operand = ''.join((root / 'operand.cpp').read_text().split())
        assert 'caseOperandType::OPR_SSRC_BARRIER_ID:' in operand
        assert '(encoding_value>=125&&encoding_value<=125)' in operand
        assert '(encoding_value>=128&&encoding_value<=159)' in operand
        assert f'(encoding_value>=193&&encoding_value<={negative_max})' in operand

        test_encodings = (root / 'test_encodings.h').read_text()
        assert '"s_barrier_signal_isfirst", {0xBE804F80U' in test_encodings

    gfx1250_test_encodings = (gfx1250_generated_root / 'test_encodings.h').read_text()
    assert '"s_get_barrier_state", {0xBE805080U' in gfx1250_test_encodings


def test_gfx1250_barrier_init_reads_member_count_from_implicit_m0(
    gfx1250_generated_root: Path,
):
    sop1_exec = (gfx1250_generated_root / 'sop1_exec.cpp').read_text()
    body = _generated_method_body(sop1_exec, 'SBarrierInitSop1', 'SBarrierJoinSop1')

    assert 'read_scalar(ssrc0)' in body
    assert 'uint32_t member_source = wf.m0();' in body
    assert 'member_count = (member_source >> 16) & 0x7fu' in body


def test_generated_operand_validates_direct_selector_namespaces(
    amdgpu_generated_root: Path, gfx1250_generated_root: Path
):
    gfx1250_operand = ''.join(
        (gfx1250_generated_root / 'operand.cpp').read_text().split()
    )
    assert 'caseOperandType::OPR_SRC:' in gfx1250_operand
    assert '(encoding_value>=209&&encoding_value<=229)' not in gfx1250_operand
    assert 'caseOperandType::OPR_SRC_VGPR_OR_INLINE:' in gfx1250_operand
    assert '(encoding_value>=128&&encoding_value<=208)' in gfx1250_operand
    assert '(encoding_value>=240&&encoding_value<=248)' in gfx1250_operand
    assert '(encoding_value>=256&&encoding_value<=511)' in gfx1250_operand

    cdna1_operand = ''.join(
        (amdgpu_generated_root / 'cdna1' / 'operand.cpp').read_text().split()
    )
    assert (
        'caseOperandType::OPR_SMEM_OFFSET:'
        'if(!((encoding_value>=0&&encoding_value<=124))' in cdna1_operand
    )


def test_generated_restricted_operands_do_not_apply_literal_fixups(
    gfx1250_generated_root: Path,
):
    vop3_data = (gfx1250_generated_root / 'vop3_data.cpp').read_text()
    vop3p = (gfx1250_generated_root / 'vop3p.cpp').read_text()
    sop1 = (gfx1250_generated_root / 'sop1.cpp').read_text()

    readfirstlane = _generated_constructor_body(vop3_data, 'VReadfirstlaneB32Vop3')
    readlane = _generated_constructor_body(vop3_data, 'VReadlaneB32Vop3')
    wmma = _generated_constructor_body(vop3p, 'VWmmaF3216x16x128F8f6f4Vop3p')
    generic_accumulator_wmma = _generated_constructor_body(
        vop3p, 'VWmmaF3216x16x128Fp8Fp8Vop3p'
    )
    barrier = _generated_constructor_body(sop1, 'SBarrierSignalIsfirstSop1')

    for body in (readfirstlane, readlane, wmma, barrier):
        assert 'OperandType::OPR_SIMM32' not in body
        assert 'OperandType::OPR_SIMM64' not in body
    assert 'src0 == 255' not in readfirstlane
    assert 'src0 == 254' not in readfirstlane
    assert 'src0 == 255' not in readlane
    assert 'src0 == 254' not in readlane
    assert 'src1 == 255' not in readlane
    assert 'src1 == 254' not in readlane
    assert 'src2 == 255' not in wmma
    assert 'src2 == 254' not in wmma
    assert 'OperandType::OPR_SRC' in generic_accumulator_wmma
    generic_accumulator_decode = _generated_decode_body(
        vop3p, 'VWmmaF3216x16x128Fp8Fp8Vop3p'
    )
    assert 'has an invalid accumulator selector' in generic_accumulator_decode
    assert 'src2 == 255' not in generic_accumulator_wmma
    assert 'src2 == 254' not in generic_accumulator_wmma
    assert 'OperandType::OPR_SIMM32' not in generic_accumulator_wmma
    assert 'OperandType::OPR_SIMM64' not in generic_accumulator_wmma
    assert 'ssrc0 == 255' not in barrier
    assert 'ssrc0 == 254' not in barrier


def test_gfx1250_generated_operand_validates_lane_selectors(
    gfx1250_generated_root: Path,
):
    operand_types = (gfx1250_generated_root / 'operand_types.h').read_text()
    operand = (gfx1250_generated_root / 'operand.cpp').read_text()

    assert 'OPR_SSRC_LANESEL_POS_INT_MAX = 191' in operand_types
    assert '#include "util/except.h"' not in operand
    assert 'case OperandType::OPR_SSRC_LANESEL:' in operand
    assert 'EncodingError::InvalidLaneSelector' in operand


def test_gfx1250_generated_operand_rejects_invalid_exec_selector(
    gfx1250_generated_root: Path,
):
    operand = (gfx1250_generated_root / 'operand.cpp').read_text()
    assert '#include "util/except.h"' not in operand
    assert 'case OperandType::OPR_EXEC:' in operand
    assert '(encoding_value >= 126 && encoding_value <= 126)' in operand
    assert 'EncodingError::InvalidExecSelector' in operand


def test_gfx1250_generated_vop3_add_f16_applies_dpp(
    gfx1250_generated_root: Path,
):
    encodings_h = (gfx1250_generated_root / 'encodings.h').read_text()
    encodings_cpp = (gfx1250_generated_root / 'encodings.cpp').read_text()
    vop3_alu = '\n'.join(
        path.read_text()
        for path in sorted(gfx1250_generated_root.glob('vop3_alu*.cpp'))
    )
    vop3_exec_alu = (gfx1250_generated_root / 'vop3_exec_alu.cpp').read_text()

    vop3_base = encodings_h[
        encodings_h.index('class Vop3') : encodings_h.index('class Vop3p')
    ]
    assert 'uint32_t dpp_ctrl_ = 0;' in vop3_base
    assert 'uint32_t dpp_fi_ = 1;' in vop3_base
    assert 'std::array<uint32_t, 3> raw_words_{};' in vop3_base

    vop3_encoding_ctor = _generated_constructor_body(encodings_cpp, 'Vop3')
    vop3_validation = vop3_base
    assert 'has_encoded_dpp()' in vop3_encoding_ctor
    assert 'has_encoded_dpp8()' in vop3_encoding_ctor
    assert 'DPP and literal operands cannot be combined' in vop3_validation
    assert 'inst_.src0 == amdgpu::SRC_DPP' in vop3_validation
    assert 'size_ += sizeof(MachineInst);' in vop3_encoding_ctor
    assert 'std::memcpy(raw_words_.data(), inst, size_);' in vop3_encoding_ctor
    assert 'raw_encoding_ = raw_words_.data();' in vop3_encoding_ctor

    decode = _generated_decode_body(vop3_alu, 'VAddF16Vop3')
    assert 'Result validation =' in decode
    assert 'Vop3::validate_encoding(' in decode
    assert decode.index('validate_encoding(') < decode.index('validation.failed()')
    assert decode.index('validation.failed()') < decode.index('std::make_unique')

    ctor = _generated_constructor_body(vop3_alu, 'VAddF16Vop3')
    assert 'Vop3VopDpp16MachineInst' in ctor
    assert 'dpp_ctrl_ = dp->dpp_ctrl;' in ctor
    assert 'dpp_fi_ = dp->fi;' in ctor
    assert 'src_dpp8_fi' in ctor

    body = _generated_method_body(vop3_exec_alu, 'VAddF16Vop3', 'VAddNcU16Vop3')
    assert 'dpp_bound_ctrl_, dpp_fi_' in body
    assert 'apply_dpp8(src0, dpp8_lane_sel_, dpp_fi_' in body
    assert 'ScopedOperandDelegate dpp_src0_binding_(src0,' in body
    assert 'dpp_src0_ ? &*dpp_src0_ : nullptr);' in body
    assert 'src0.set_delegate(' not in body
    assert 'src0.clear_delegate();' not in body


def test_gfx1250_generator_wires_instruction_specific_integer_saturation():
    isa_xml = _mrisa_dir() / 'amdgpu_isa_cdna5.xml'
    parser = Parser(str(isa_xml), Cdna5Profile())
    spec = parser.parse()
    semantics = derive_all_semantics(spec)
    generator = CodeGenerator(spec, '', semantics)

    def generated_body(name: str, enc_name: str, *, result_writer=None) -> str:
        enc = next(enc for enc in spec.inst_encodings if enc.enc_name == enc_name)
        inst = next(inst for inst in enc.insts if inst.name == name)
        generator._current_inst_fields = {field.name for field in enc.ucode_fields}
        generator._current_operand_names = {operand.name for operand in inst.operands}
        generator._current_enc = enc
        return generator._gen_execute_body(
            inst,
            semantics.instructions[name],
            enc.enc_name,
            result_writer=result_writer,
        )

    vop3 = generated_body('V_ADD_NC_U32', 'ENC_VOP3')
    assert_routes_symbol(vop3, 'rj_internal_arith_v_add_nc_u32_w64')
    assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in vop3
    assert 'inst_.clamp' in vop3

    subrev = generated_body('V_SUBREV_NC_U32', 'ENC_VOP3')
    assert_routes_symbol(subrev, 'rj_internal_arith_v_subrev_nc_u32_w64')
    assert 'vdst, src0, src1' in subrev
    assert 'inst_.clamp' in subrev

    add_u64 = generated_body('V_ADD_NC_U64', 'ENC_VOP3')
    assert 'execute_binary64' in add_u64
    assert_routes_symbol(add_u64, 'rj_internal_arith_v_add_nc_u64_w32')
    assert 'inst_.clamp' in add_u64

    sub_u64 = generated_body('V_SUB_NC_U64', 'ENC_VOP3')
    assert 'execute_binary64' in sub_u64
    assert_routes_symbol(sub_u64, 'rj_internal_arith_v_sub_nc_u64_w32')
    assert 'inst_.clamp' in sub_u64

    # Intrinsic saturation now belongs to the library, independently of CLAMP.
    for name in ('V_ADD_MAX_I32', 'V_ADD_MAX_U32', 'V_ADD_MIN_I32', 'V_ADD_MIN_U32'):
        body = generated_body(name, 'ENC_VOP3')
        assert 'execute_ternary32' in body
        assert_routes_to(body, f'rj_internal_arith_{name.lower()}')
        assert 'vop3_integer_add_minmax' not in body

    for name, enc_name, result_writer in (
        ('V_MAD_NC_U64_U32', 'ENC_VOP3', None),
        ('V_MAD_NC_I64_I32', 'ENC_VOP3', None),
        ('V_MAD_CO_U64_U32', 'VOP3_SDST_ENC', 'commit_result'),
        ('V_MAD_CO_I64_I32', 'VOP3_SDST_ENC', 'commit_result'),
    ):
        body = generated_body(name, enc_name, result_writer=result_writer)
        if result_writer:
            assert 'execute_mad64' in body
            assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
            assert 'commit_result' in body
        else:
            assert 'execute_mad64_nc' in body
            assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
            assert 'commit_result' not in body
        assert '__int128' not in body
        assert 'inst_.clamp' in body

    for name, helper in (
        ('V_PK_MAD_I16', 'vop3_integer_mad<int16_t, 16>'),
        ('V_PK_MAD_U16', 'vop3_integer_mad<uint16_t, 16>'),
    ):
        body = generated_body(name, 'ENC_VOP3P')
        assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64')
        assert 'inst_.clamp ? RJ_INTERNAL_ARITH_PK_CLAMP' in body

    for name in ('V_QSAD_PK_U16_U8', 'V_MQSAD_PK_U16_U8', 'V_MQSAD_U32_U8'):
        body = generated_body(name, 'ENC_VOP3')
        assert 'inst_.clamp' in body

    vop2 = generated_body('V_ADD_NC_U32', 'ENC_VOP2')
    assert 'vop3_integer_add' not in vop2
    assert 'inst_.clamp' not in vop2

    carry = generated_body(
        'V_ADD_CO_U32', 'VOP3_SDST_ENC', result_writer='commit_result'
    )
    assert_routes_symbol(carry, 'rj_internal_arith_v_add_co_u32_w64')
    assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in carry
    assert 'inst_.clamp' in carry
    assert 'input_carry, commit_result' in carry


def test_rdna4_generator_uses_instruction_policy_for_integer_clamp():
    isa_xml = _mrisa_dir() / 'amdgpu_isa_rdna4.xml'
    parser = Parser(str(isa_xml), Rdna4Profile())
    spec = parser.parse()
    semantics = derive_all_semantics(spec)
    generator = CodeGenerator(spec, '', semantics)
    enc = next(enc for enc in spec.inst_encodings if enc.enc_name == 'ENC_VOP3')
    generator._current_inst_fields = {field.name for field in enc.ucode_fields}
    generator._current_enc = enc

    def generated_body(name: str) -> str:
        inst = next(inst for inst in enc.insts if inst.name == name)
        generator._current_operand_names = {operand.name for operand in inst.operands}
        return generator._gen_execute_body(
            inst, semantics.instructions[name], enc.enc_name
        )

    add3 = generated_body('V_ADD3_U32')
    assert 'vop3_integer_' not in add3
    # rj-arith accepts CLAMP but ignores it for ADD3 and OR3. The adapter forwards
    # the bit; each instruction API owns whether it saturates or ignores it.
    assert_routes_symbol(add3, 'rj_internal_arith_v_add3_u32_w32')
    assert 'inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u' in add3

    expected_helpers = {
        'V_MUL_I32_I24': 'rj_internal_arith_v_mul_i32_i24_w32',
        'V_MUL_U32_U24': 'rj_internal_arith_v_mul_u32_u24_w32',
        'V_MAD_I32_I24': 'rj_internal_arith_v_mad_i32_i24_w32',
        'V_MAD_U32_U24': 'rj_internal_arith_v_mad_u32_u24_w32',
        'V_MAD_I16': 'rj_internal_arith_v_mad_i16_w32',
        'V_MAD_U16': 'rj_internal_arith_v_mad_u16_w32',
        'V_MAD_I32_I16': 'rj_internal_arith_v_mad_i32_i16_w32',
        'V_MAD_U32_U16': 'rj_internal_arith_v_mad_u32_u16_w32',
        'V_SAD_HI_U8': 'rj_internal_arith_v_sad_hi_u8_w32',
        'V_SAD_U8': 'rj_internal_arith_v_sad_u8_w32',
        'V_SAD_U16': 'rj_internal_arith_v_sad_u16_w32',
        'V_SAD_U32': 'rj_internal_arith_v_sad_u32_w32',
        'V_MSAD_U8': 'rj_internal_arith_v_msad_u8_w32',
    }
    for name, helper in expected_helpers.items():
        body = generated_body(name)
        assert helper in body
        assert 'inst_.clamp' in body

    or3 = generated_body('V_OR3_B32')
    assert 'vop3_integer_add3' not in or3
    assert_routes_symbol(or3, 'rj_internal_arith_v_or3_b32_w32')
    assert 'inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u' in or3


def test_noop_format_validation_is_inherited(amdgpu_generated_root: Path):
    encodings_h = (amdgpu_generated_root / 'rdna4' / 'encodings.h').read_text()

    sopp_start = encodings_h.index('class Sopp ')
    sopp = encodings_h[sopp_start : encodings_h.index('\n};', sopp_start)]
    assert 'validate_encoding' not in sopp

    vop3_start = encodings_h.index('class Vop3 ')
    vop3 = encodings_h[vop3_start : encodings_h.index('\n};', vop3_start)]
    assert 'validate_encoding' in vop3


def test_generated_dpp8_disassembly_uses_encoding_state(
    amdgpu_generated_root: Path,
) -> None:
    for arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4', 'cdna5'):
        arch_root = amdgpu_generated_root / _generated_dir_name(arch)
        encodings_cpp = (arch_root / 'encodings.cpp').read_text()
        encodings_h = (arch_root / 'encodings.h').read_text()
        generated_cpp = '\n'.join(path.read_text() for path in arch_root.glob('*.cpp'))

        vop1_modifiers = _generated_inline_method_body(
            encodings_h, 'Vop1', 'void build_modifiers'
        )

        assert 'append_dpp8_disassembly' in vop1_modifiers
        assert 'auto *inst = &inst_;' not in vop1_modifiers
        for class_name in ('Vop1', 'Vop2', 'Vopc', 'Vop3', 'Vop3p', 'Vop3SdstEnc'):
            class_match = re.search(
                rf'class {class_name}\b.*?\n}};', encodings_h, flags=re.DOTALL
            )
            assert class_match is not None
            assert 'owned_mnemonic_' not in class_match.group()
        assert 'dpp8_mnemonic' not in generated_cpp
        assert 'void Vop1::append_mnemonic(std::string &out) const' in encodings_cpp
        assert 'has_encoded_dpp() || has_encoded_dpp8()' in encodings_cpp
        assert 'out += "_dpp";' in encodings_cpp
        if arch not in ('rdna1', 'rdna2'):
            assert 'void Vop3::append_mnemonic(std::string &out) const' in encodings_cpp
            assert 'out += "_e64_dpp";' in encodings_cpp


def test_gfx1250_generated_vop3_rejects_literal64_selectors(
    gfx1250_generated_root: Path,
):
    vop1 = (gfx1250_generated_root / 'vop1.cpp').read_text()
    vop3_alu = (gfx1250_generated_root / 'vop3_alu.cpp').read_text()
    vop3p = (gfx1250_generated_root / 'vop3p.cpp').read_text()

    vop1_ctor = _generated_constructor_body(vop1, 'VSqrtF16Vop1')
    assert 'src0 == 254' in vop1_ctor
    assert 'OperandType::OPR_SIMM64' in vop1_ctor

    vop3_decode = _generated_decode_body(vop3_alu, 'VSqrtF16Vop3')
    assert 'LiteralSupport::Literal32, 1' in vop3_decode
    vop3_ctor = _generated_constructor_body(vop3_alu, 'VSqrtF16Vop3')
    assert 'OperandType::OPR_SIMM64' not in vop3_ctor

    vop3p_decode = _generated_decode_body(vop3p, 'VFmaMixF32Vop3p')
    assert 'LiteralSupport::Literal32' in vop3p_decode
    vop3p_ctor = _generated_constructor_body(vop3p, 'VFmaMixF32Vop3p')
    assert 'OperandType::OPR_SIMM64' not in vop3p_ctor


def test_gfx1250_generated_literal_validation(gfx1250_generated_root: Path):
    encodings = (gfx1250_generated_root / 'encodings.cpp').read_text()
    sop1 = (gfx1250_generated_root / 'sop1.cpp').read_text()
    sop2 = (gfx1250_generated_root / 'sop2.cpp').read_text()
    vopd = (gfx1250_generated_root / 'vopd.cpp').read_text()

    sop1_encoding_ctor = _generated_constructor_body(encodings, 'Sop1')
    assert 'has_encoded_literal32()' in sop1_encoding_ctor
    sop1_literal_helper = _generated_bool_method_body(
        encodings, 'Sop1', 'has_encoded_literal32'
    )
    assert 'case 76:' not in sop1_literal_helper
    assert 'case 77:' not in sop1_literal_helper

    barrier_decode = _generated_decode_body(sop1, 'SBarrierSignalSop1')
    assert 'LiteralSupport::None' in barrier_decode
    barrier_ctor = _generated_constructor_body(sop1, 'SBarrierSignalSop1')
    assert 'OperandType::OPR_SIMM32' not in barrier_ctor
    assert 'OperandType::OPR_SIMM64' not in barrier_ctor

    sop2_decode = _generated_decode_body(sop2, 'SAddCoU32Sop2')
    assert 'may not mix 32-bit and 64-bit literals' in sop2_decode
    assert vopd.count('VOPD does not support 64-bit literals') == 1
    assert 'srcx0 == 254 || srcx0 == 255 || srcy0 == 254 || srcy0 == 255' in vopd
    assert 'VOPD3 does not support literal selectors' in vopd


@pytest.mark.parametrize('arch', ['rdna3', 'cdna5'])
def test_generated_sendmsg_return_selectors_are_not_literals(
    amdgpu_generated_root: Path,
    arch: str,
):
    generated_root = amdgpu_generated_root / _generated_dir_name(arch)
    encodings = (generated_root / 'encodings.cpp').read_text()
    sop1 = (generated_root / 'sop1.cpp').read_text()

    sop1_encoding_ctor = _generated_constructor_body(encodings, 'Sop1')
    assert 'has_encoded_literal32()' in sop1_encoding_ctor
    sop1_literal_helper = _generated_bool_method_body(
        encodings, 'Sop1', 'has_encoded_literal32'
    )
    assert 'case 76:' not in sop1_literal_helper
    assert 'case 77:' not in sop1_literal_helper

    for class_name in ('SSendmsgRtnB32Sop1', 'SSendmsgRtnB64Sop1'):
        sendmsg_ctor = _generated_constructor_body(sop1, class_name)
        assert 'OperandType::OPR_SIMM32' not in sendmsg_ctor
        assert 'OperandType::OPR_SIMM64' not in sendmsg_ctor
        if arch == 'cdna5':
            sendmsg_decode = _generated_decode_body(sop1, class_name)
            assert 'LiteralSupport::None, 0' in sendmsg_decode


def test_generated_rdna3_5_sendmsg_return_uses_symbolic_disassembly(
    amdgpu_generated_root: Path,
):
    operand = (
        amdgpu_generated_root / _generated_dir_name('rdna3_5') / 'operand.cpp'
    ).read_text()
    start = operand.index('case OperandType::OPR_SENDMSG_RTN:')
    end = operand.index('case OperandType::OPR_SIMM16:', start)
    sendmsg_return = operand[start:end]

    assert 'return "sendmsg(MSG_RTN_GET_DOORBELL)";' in sendmsg_return
    assert 'return std::format("sendmsg({}, 0, 0)", value);' in sendmsg_return


def test_gfx11_graphics_sources_use_vgpr_selectors():
    for profile in (Rdna3Profile(), Rdna3_5Profile()):
        for source in ('src0', 'src1', 'src2'):
            assert (
                profile.normalize_operand_type('ENC_VINTERP', source, 'OPR_VGPR')
                == 'OPR_SRC_VGPR'
            )
        assert (
            profile.normalize_operand_type('ENC_VINTERP', 'vdst', 'OPR_VGPR')
            == 'OPR_VGPR'
        )
        assert (
            profile.normalize_operand_type('ENC_DS', 'data0', 'OPR_VGPR') == 'OPR_VGPR'
        )
        assert profile.mimg_nsa_dword_count_expr == '1u'


def test_gfx11_profiles_share_image_operand_layout():
    rdna3 = Rdna3Profile()
    rdna3_5 = Rdna3_5Profile()

    assert rdna3.renders_gfx11_image_syntax
    assert not rdna3.split_ds_2addr_offsets
    assert not rdna3.vop3p_absolute_source_instructions
    assert not rdna3.sendmsg_return_symbolic
    assert rdna3_5.renders_gfx11_image_syntax
    assert rdna3_5.split_ds_2addr_offsets
    assert rdna3_5.vop3p_absolute_source_instructions == frozenset(
        {'V_FMA_MIX_F32', 'V_FMA_MIXLO_F16', 'V_FMA_MIXHI_F16'}
    )
    assert rdna3_5.gfx11_mimg_gather_style_instructions == frozenset(
        {'IMAGE_MSAA_LOAD'}
    )
    assert rdna3_5.sendmsg_return_symbolic


def test_generated_rdna3_5_fuzz_disassembly_rules(amdgpu_generated_root: Path):
    generated_root = amdgpu_generated_root / _generated_dir_name('rdna3_5')
    encodings = (generated_root / 'encodings.cpp').read_text()
    encodings_h = (generated_root / 'encodings.h').read_text()
    encoding_model = encodings_h + '\n' + encodings
    mimg = (generated_root / 'mimg.cpp').read_text()
    vop1 = (generated_root / 'vop1.cpp').read_text()

    assert 'if (!omits_gfx11_mimg_dim_dmask())' in encoding_model
    assert 'out += "0123456789abcdef"[inst->dmask & 0xfu];' in encoding_model
    assert 'nsa_vaddr_operand_ = vaddr;' in encoding_model
    assert 'operand != nsa_vaddr_operand_' in encoding_model
    assert 'gfx11_mimg_nsa_group_width' in encoding_model
    assert 'const Operand *nsa_vaddr_operand_ = nullptr;' in encodings_h
    assert '(reinterpret_cast<const OpEncoding *>(inst)->srsrc * 4)' in mimg
    assert '(reinterpret_cast<const OpEncoding *>(inst)->ssamp * 4)' in mimg
    assert 'mimg_vdata_bits(reinterpret_cast<const OpEncoding *>(inst)' in mimg
    assert 'mimg_vaddr_bits(reinterpret_cast<const OpEncoding *>(inst)' in mimg
    assert 'mimg_vdata_bits(reinterpret_cast<const OpEncoding *>(inst), true,' in mimg
    assert 'vdata(128, OperandType::OPR_VGPR' in _generated_constructor_body(
        mimg, 'ImageBvhIntersectRayMimg'
    )
    assert 'amdgpu::bvh_address_words(false,' in (
        _generated_constructor_body(mimg, 'ImageBvhIntersectRayMimg')
    )
    assert 'amdgpu::bvh_address_words(true,' in (
        _generated_constructor_body(mimg, 'ImageBvh64IntersectRayMimg')
    )
    assert 'capture_nsa_words(inst, &vaddr);' in mimg
    assert 'omit_repeated_destination_sources_ = true;' in _generated_constructor_body(
        mimg, 'ImageAtomicSubMimg'
    )
    assert 'inst_.op >= 46 && inst_.op <= 47' in _generated_bool_method_body(
        encodings, 'Ds', 'uses_split_ds_offsets'
    )
    assert 'out += \'-\';' in _generated_inline_method_body(
        encodings_h, 'Vop3p', 'void append_src_operand'
    )
    assert 'out += "lit(";' in _generated_inline_method_body(
        encodings_h, 'Vop3p', 'void append_src_operand'
    )
    assert 'inst_.op == 26' in _generated_inline_method_body(
        encodings_h, 'Vop3p', 'void build_modifiers'
    )
    v_swap_ctor = _generated_constructor_body(vop1, 'VSwapB16Vop1')
    assert (
        '"v_swap_b16_dpp"' in v_swap_ctor
        and ': "v_swap_b16"' in v_swap_ctor
        and 'omit_repeated_destination_sources_ = true;' in v_swap_ctor
        and 'OperandType::OPR_VGPR' in v_swap_ctor
        and 'reinterpret_cast<const OpEncoding *>(inst)->src0 & 0xffu)' in v_swap_ctor
        and 'true, true);' in v_swap_ctor
        and '& 0x7fu' not in v_swap_ctor
    )


@pytest.mark.parametrize(
    ('profile', 'ordinary', 'bvh', 'multi'),
    [
        (Cdna2Profile, False, False, False),
        (Rdna1Profile, True, False, True),
        (Rdna2Profile, True, False, True),
        (Rdna3Profile, True, False, True),
        (Rdna3_5Profile, True, False, True),
        (Rdna4Profile, False, False, False),
    ],
)
def test_mimg_r128_resource_sizing(profile, ordinary, bvh, multi):
    for name, expected in [
        ('IMAGE_LOAD', ordinary),
        ('IMAGE_BVH_INTERSECT_RAY', bvh),
        ('IMAGE_BVH64_INTERSECT_RAY', bvh),
        ('IMAGE_LOAD_BY2', multi),
    ]:
        assert profile().mimg_r128_resource(name) == expected


def test_pixel_transfer_forms_keep_target_availability_and_payload_together():
    generator = CodeGenerator(SimpleNamespace(arch_name='rdna1'), '')
    for name, pixels, raw, signed, mip in [
        ('IMAGE_LOAD_MIP_PCK_SGN', 1, True, True, True),
        ('IMAGE_STORE_PCK', 1, True, False, False),
        ('IMAGE_LOAD_BY2', 2, False, False, False),
        ('IMAGE_STORE_MIP_PCK4', 4, True, False, True),
    ]:
        form = generator._image_pixel_form(name)
        assert (form.pixels, form.raw, form.signed, form.mip) == (
            pixels,
            raw,
            signed,
            mip,
        )
        for arch in ('cdna2', 'rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4'):
            generator.isa_spec.arch_name = arch
            assert generator._uses_image_access_or_sample(name) == (
                arch in ('rdna1', 'rdna2')
                or (pixels == 1 and arch in ('cdna2', 'rdna4'))
            )
        assert (generator._graphics_image_form(name) is not None) == (pixels == 1)

    for arch in ('rdna3', 'rdna3_5'):
        generator.isa_spec.arch_name = arch
        assert not generator._uses_image_access_or_sample('IMAGE_MSAA_LOAD')
        assert generator._graphics_image_form('IMAGE_MSAA_LOAD') is not None


@pytest.mark.parametrize(
    'arch,profile_type,preparation_count',
    [('rdna2', Rdna2Profile, 1), ('rdna3', Rdna3Profile, 2)],
)
def test_extended_image_controls_emit_execution_and_source_footprints(
    tmp_path, monkeypatch, arch, profile_type, preparation_count
):
    spec = Parser(str(_mrisa_dir() / f'amdgpu_isa_{arch}.xml'), profile_type()).parse()
    semantics = derive_all_semantics(spec)
    generator = CodeGenerator(spec, str(tmp_path), semantics)
    forms = {
        'IMAGE_SAMPLE_D': _ImageInstructionForm(
            sampled=True, derivatives=True, gradient16=True, offset=True, lod_clamp=True
        ),
        'IMAGE_GATHER4_LZ': _ImageInstructionForm(
            sampled=True,
            gather=True,
            horizontal=True,
            lod_bias=True,
            offset=True,
            compare=True,
        ),
    }
    for name, form in forms.items():
        monkeypatch.setitem(generator._IMAGE_INSTRUCTION_FORMS, name, form)
    generator.gen_insts()
    header = (tmp_path / arch / 'mimg.h').read_text().replace('} ;', '};')
    instructions = next(
        enc.insts for enc in spec.inst_encodings if enc.enc_name == 'ENC_MIMG'
    )
    for name, form in forms.items():
        inst = next(inst for inst in instructions if inst.name == name)
        body = generator._gen_execute_body(
            inst, semantics.instructions[name], 'ENC_MIMG'
        )
        for flag in (
            'offset',
            'lod_clamp',
            'lod_bias',
            'compare',
            'horizontal',
            'gradient16',
        ):
            assert body.count(f'.{flag} = true') == preparation_count * getattr(
                form, flag
            )
        assert body.count(f'ImageSampleMode::{form.sample_mode}') == preparation_count

    derivative = _generated_class_body(header, 'ImageSampleDMimg')
    gather = _generated_class_body(header, 'ImageGather4LzMimg')
    axes = 'amdgpu::image_derivative_component_count(inst_.dim)'
    assert f'1 + 2 * amdgpu::image_gradient_vector_words({axes}, true)' in derivative
    assert (
        f'amdgpu::image_prefix_low16_words(1, {axes}, inst_.a16, false, true)'
        in derivative
    )
    assert 'amdgpu::image_coordinate_count(inst_.dim) + 1' in derivative
    assert '.mode = amdgpu::ImageSampleMode::Derivatives16' in derivative
    assert '.offset = true' in derivative and '.clamp = true' in derivative
    assert '.compare = true' in gather and '.gather = true' in gather
    assert '.lod_warning = bool(inst_.lwe)' in gather
    if arch == 'rdna3':
        ordinary = generator._ordinary_image_encoding()
        assert f'.linear_candidate = bool({ordinary})' in derivative
        sample = _generated_class_body(header, 'ImageSampleMimg')
        assert '.query = false' in sample
        assert (
            '.filtered_feedback_candidate = bool(inst_.dmask && !inst_.r128)' in sample
        )
        assert '.texel_fault = bool(inst_.tfe)' in sample
        query = _generated_class_body(header, 'ImageGetLodMimg')
        assert '.query = true' in query
        assert (
            '.filtered_feedback_candidate' not in query and '.texel_fault' not in query
        )
        assert f'if ({ordinary} &&' in body
    else:
        assert '.linear_candidate = false' in derivative
    for excluded in (derivative, gather):
        assert '.filtered_feedback_candidate' not in excluded
        assert '.texel_fault' not in excluded
    assert 'modifiers.image_prefix_words = 3;' in gather
    assert 'amdgpu::image_prefix_low16_words(3, 0, inst_.a16, true, true)' in gather
    assert 'amdgpu::image_coordinate_count(inst_.dim) + 0' in gather


def test_sampler_suffix_controls_are_shared_across_targets():
    generator = CodeGenerator(SimpleNamespace(arch_name='rdna1'), '')
    coarse = generator._image_sample_form('IMAGE_SAMPLE_CD_CL_O_G16')
    assert coarse.coarse_derivatives and coarse.derivatives and coarse.gradient16
    assert coarse.offset and coarse.lod_clamp and coarse.sample_mode == 'Derivatives16'
    assert '.coarse_derivatives = true' in coarse.sample_control_initializers
    assert generator._graphics_image_form('IMAGE_SAMPLE_CD_CL_O_G16') is None
    gfx12 = CodeGenerator(SimpleNamespace(arch_name='rdna4'), '')
    for name in ('IMAGE_GATHER4', 'IMAGE_GATHER4_L'):
        assert gfx12._image_instruction_form(name) == generator._image_instruction_form(
            name
        )
    bias = generator._graphics_image_form('IMAGE_SAMPLE_B_CL')
    assert bias.lod_bias and bias.lod_clamp and bias.sample_mode == 'Bias'
    for pixels in (4, 8):
        name = f'IMAGE_GATHER{pixels}H_PCK'
        form = generator._image_sample_form(name)
        assert (
            form.sampled
            and form.gather
            and form.horizontal
            and form.packed_texels == pixels
        )
        assert generator._graphics_image_form(name) is None


def test_supported_image_opcodes_have_explicit_operand_forms():
    forms = {
        'IMAGE_LOAD': (),
        'IMAGE_STORE': (),
        'IMAGE_LOAD_MIP': ('mip',),
        'IMAGE_STORE_MIP': ('mip',),
        'IMAGE_SAMPLE': (),
        'IMAGE_SAMPLE_LZ': ('zero_lod',),
        'IMAGE_SAMPLE_L': ('mip',),
        'IMAGE_SAMPLE_D': ('derivatives',),
        'IMAGE_GATHER4_LZ': ('gather', 'zero_lod'),
    }
    generator = CodeGenerator(SimpleNamespace(arch_name='rdna3'), '')
    assert set(forms) == set(generator._IMAGE_INSTRUCTION_FORMS)
    for name, flags in forms.items():
        assert generator._uses_image_access_or_sample(name)
        form = generator._image_instruction_form(name)
        assert {
            key for key, value in vars(form).items() if value and key != 'sampled'
        } == set(flags)
        sampled = name.startswith(('IMAGE_SAMPLE', 'IMAGE_GATHER'))
        assert form.sampled == sampled
        assert form.transfer_mode == (
            'Mip' if not sampled and 'mip' in flags else 'Default'
        )
        expected_sample = {
            'IMAGE_SAMPLE_L': 'Explicit',
            'IMAGE_SAMPLE_D': 'Derivatives',
            'IMAGE_SAMPLE_LZ': 'Zero',
            'IMAGE_GATHER4_LZ': 'Zero',
        }.get(name, 'Implicit')
        assert form.sample_mode == expected_sample
    for name in ('IMAGE_SAMPLE_D_CL', 'IMAGE_SAMPLE_L_O'):
        assert not generator._uses_image_access_or_sample(name)
        with pytest.raises(KeyError):
            generator._image_instruction_form(name)
    generator.isa_spec = SimpleNamespace(arch_name='cdna5')
    assert not any(generator._uses_image_access_or_sample(name) for name in forms)


@pytest.mark.parametrize(
    ('class_name', 'mip', 'derivatives', 'gather', 'mode'),
    [
        ('ImageSampleLMimg', 1, False, False, 'Explicit'),
        ('ImageSampleDMimg', 0, True, False, 'Derivatives'),
        ('ImageGather4LzMimg', 0, False, True, 'Zero'),
    ],
)
def test_generated_image_forms_agree_on_address_tuple(
    amdgpu_generated_root: Path,
    class_name: str,
    mip: int,
    derivatives: bool,
    gather: bool,
    mode: str,
):
    directory = amdgpu_generated_root / _generated_dir_name('rdna3')
    header = (directory / 'mimg.h').read_text()
    execute = (directory / 'mimg_exec.cpp').read_text()
    metadata = _generated_class_body(header, class_name)
    body = _generated_function_body(execute, f'void {class_name}::execute_impl(')
    constructor = _generated_constructor_body(
        (directory / 'mimg.cpp').read_text(), class_name
    )
    width = constructor.split('vaddr(', 1)[1].split('OperandType::OPR_VGPR', 1)[0]
    assert '32 *' in width
    assert ('amdgpu::image_derivative_component_count(' in width) == derivatives
    assert bool(re.search(r'\+\s*1u\b', width)) == bool(mip)
    assert f'amdgpu::image_coordinate_count(inst_.dim) + {mip};' in metadata
    assert ('modifiers.image_prefix_words' in metadata) == derivatives
    assert ('modifiers.set_packed_image_result' in metadata) != gather
    assert f'ImageSampleMode::{mode}' in body
    assert f'.gather = {str(gather).lower()}' in body


@pytest.mark.parametrize('arch', ['rdna3', 'rdna3_5'])
def test_generated_gfx11_image_address_width_uses_dim_and_preserves_fixed_bvh(
    amdgpu_generated_root: Path, arch: str
):
    mimg = (amdgpu_generated_root / _generated_dir_name(arch) / 'mimg.cpp').read_text()
    assert 'amdgpu::image_coordinate_register_count(' in mimg
    assert 'static constexpr uint8_t coords[]' not in mimg
    for class_name in ('ImageLoadMimg', 'ImageStoreMimg'):
        constructor = _generated_constructor_body(mimg, class_name)
        assert 'amdgpu::image_coordinate_register_count(' in constructor
        assert '(reinterpret_cast<const OpEncoding *>(inst)->srsrc * 4)' in constructor
        assert '(reinterpret_cast<const OpEncoding *>(inst)->a16 ? 64 : 96)' not in (
            constructor
        )
    image_sample = _generated_constructor_body(mimg, 'ImageSampleMimg')
    assert '(reinterpret_cast<const OpEncoding *>(inst)->srsrc * 4)' in image_sample
    assert '(reinterpret_cast<const OpEncoding *>(inst)->ssamp * 4)' in image_sample
    assert 'amdgpu::bvh_address_words(false,' in (
        _generated_constructor_body(mimg, 'ImageBvhIntersectRayMimg')
    )
    assert 'amdgpu::bvh_address_words(true,' in (
        _generated_constructor_body(mimg, 'ImageBvh64IntersectRayMimg')
    )


@pytest.mark.parametrize(
    ('arch', 'stem', 'suffix'),
    [
        ('rdna3', 'mimg', 'Mimg'),
        ('rdna3_5', 'mimg', 'Mimg'),
        ('rdna4', 'vimage', 'Vimage'),
    ],
)
def test_generated_rdna_image_load_tracks_d16_destination_preservation(
    amdgpu_generated_root: Path, arch: str, stem: str, suffix: str
):
    source = (
        amdgpu_generated_root / _generated_dir_name(arch) / f'{stem}.cpp'
    ).read_text()
    assert '#include "rocjitsu/isa/arch/amdgpu/shared/image_address.h"' in source
    assert '#include "rocjitsu/isa/arch/amdgpu/shared/image_access.h"' not in source
    image_load_uses = _generated_function_body(
        source, f'void ImageLoad{suffix}::implicit_uses'
    )
    assert 'implicit_preservation_uses(uses)' in image_load_uses
    preservation_uses = _generated_function_body(
        source, f'bool ImageLoad{suffix}::implicit_preservation_uses'
    )
    assert 'amdgpu::image_result_components(inst_.dmask, true)' in preservation_uses
    assert 'inst_.d16 && (components & 1u)' in preservation_uses
    assert 'r->index + components / 2' in preservation_uses
    assert 'image_coordinate_register_count' in preservation_uses
    assert 'registers[index] == preserved.index' in preservation_uses
    assert 'return true' in preservation_uses
    image_store_uses = _generated_function_body(
        source, f'void ImageStore{suffix}::implicit_uses'
    )
    assert 'implicit_preservation_uses(uses)' not in image_store_uses

    header = (
        amdgpu_generated_root / _generated_dir_name(arch) / f'{stem}.h'
    ).read_text()
    modifiers = _generated_inline_method_body(
        header, f'ImageLoad{suffix}', 'void amdgpu_register_modifiers'
    )
    assert (
        'modifiers.set_packed_image_result(amdgpu::image_result_components(inst_.dmask, true));'
        in ' '.join(modifiers.split())
    )


@pytest.mark.parametrize(
    ('arch', 'stem', 'suffix'),
    [
        ('rdna3', 'mimg', 'Mimg'),
        ('rdna3_5', 'mimg', 'Mimg'),
        ('rdna4', 'vimage', 'Vimage'),
    ],
)
def test_generated_rdna_image_execution_passes_dim_and_tfe(
    amdgpu_generated_root: Path, arch: str, stem: str, suffix: str
):
    execution = (
        amdgpu_generated_root / _generated_dir_name(arch) / f'{stem}_exec.cpp'
    ).read_text()
    image_load = _generated_function_body(
        execution, f'void ImageLoad{suffix}::execute_impl'
    )
    assert '.dim = inst_.dim' in image_load
    assert '.tfe = bool(inst_.tfe)' in image_load


def test_gfx11_image_metadata_does_not_leak_when_derived_semantics_are_missing(
    tmp_path: Path,
) -> None:
    spec = Parser(str(_mrisa_dir() / 'amdgpu_isa_rdna3.xml'), Rdna3Profile()).parse()
    semantics = derive_all_semantics(spec)
    semantics.instructions.pop('IMAGE_STORE_MIP')

    CodeGenerator(spec, str(tmp_path), semantics).gen_insts()

    mimg = (tmp_path / 'rdna3' / 'mimg.cpp').read_text()
    assert 'void ImageStoreMimg::implicit_uses' in mimg
    assert 'bool ImageStoreMimg::tracks_explicit_source' in mimg
    assert 'void ImageStoreMipMimg::implicit_uses' not in mimg
    assert 'bool ImageStoreMipMimg::tracks_explicit_source' not in mimg


def test_gfx1250_compact_literal_policy_precedes_extension_sizing(
    gfx1250_generated_root: Path,
):
    encodings_h = (gfx1250_generated_root / 'encodings.h').read_text()
    vop1 = (gfx1250_generated_root / 'vop1.cpp').read_text()
    vop2 = (gfx1250_generated_root / 'vop2.cpp').read_text()

    assert 'enum class LiteralSupport : uint8_t' in encodings_h
    assert 'LiteralSupport::Both' in encodings_h

    for class_name in ('Vop1', 'Vop2', 'Vopc'):
        start = encodings_h.index(f'class {class_name} ')
        body = encodings_h[start : encodings_h.index('\n};', start)]
        assert 'supports_literal(literal_support, LiteralSupport::Literal32)' in body
        assert 'supports_literal(literal_support, LiteralSupport::Literal64)' in body
        assert 'static Result validate_encoding' in body

    readfirstlane = _generated_decode_body(vop1, 'VReadfirstlaneB32Vop1')
    assert 'LiteralSupport::None' in readfirstlane
    assert readfirstlane.index('validate_encoding(') < readfirstlane.index(
        'validation.failed()'
    )
    assert readfirstlane.index('validation.failed()') < readfirstlane.index(
        'std::make_unique'
    )

    fmamk_f64 = _generated_decode_body(vop2, 'VFmamkF64Vop2')
    assert 'LiteralSupport::Literal64' in fmamk_f64
    assert fmamk_f64.index('validate_encoding(') < fmamk_f64.index(
        'validation.failed()'
    )
    assert fmamk_f64.index('validation.failed()') < fmamk_f64.index('std::make_unique')
    fmamk_f32 = _generated_decode_body(vop2, 'VFmamkF32Vop2')
    assert 'LiteralSupport::Literal32' in fmamk_f32


def test_generated_dpp_disassembly_uses_encoding_state(
    amdgpu_generated_root: Path,
) -> None:
    for arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4'):
        generated_root = amdgpu_generated_root / arch
        encodings_cpp = (generated_root / 'encodings.cpp').read_text()
        encodings_h = (generated_root / 'encodings.h').read_text()
        modifiers = _generated_inline_method_body(
            encodings_h, 'Vop1', 'void build_modifiers'
        )
        assert 'void Vop1::append_mnemonic(std::string &out) const' in encodings_cpp
        assert 'mnemonic_.ends_with("_e32")' in encodings_cpp
        assert 'out += "_dpp";' in encodings_cpp
        assert 'append_dpp16_disassembly' in modifiers
        assert 'dpp_bound_ctrl_, dpp_fi_, false,' in modifiers
        assert 'amdgpu::dpp::DppCtrlDialect::Gfx9' in modifiers

    for arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4', 'gfx1250'):
        generated_root = amdgpu_generated_root / _generated_dir_name(arch)
        encodings_cpp = (generated_root / 'encodings.cpp').read_text()
        encodings_h = (generated_root / 'encodings.h').read_text()
        modifiers = _generated_inline_method_body(
            encodings_h, 'Vop1', 'void build_modifiers'
        )
        assert 'void Vop1::append_mnemonic(std::string &out) const' in encodings_cpp
        assert 'mnemonic_.ends_with("_e32")' in encodings_cpp
        assert 'out += "_dpp";' in encodings_cpp
        assert 'append_dpp16_disassembly' in modifiers
        assert 'dpp_bound_ctrl_, dpp_fi_, true,' in modifiers
        assert 'amdgpu::dpp::DppCtrlDialect::Gfx10Plus' in modifiers
        assert 'append_dpp8_disassembly' in modifiers


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
def test_gfx10_native_dpp_footprint_matches_execute_route(
    amdgpu_generated_root: Path, arch: str
) -> None:
    root = amdgpu_generated_root / _generated_dir_name(arch)
    opcodes = dict(
        re.findall(
            r'inline constexpr uint16_t k(\w+Vop[12]) = (\d+);',
            (root / 'opcodes.h').read_text(),
        )
    )
    native_names = set()
    for stem in ('Vop1', 'Vop2'):
        execution = (root / f'{stem.lower()}_exec.cpp').read_text()
        native_names |= {
            name
            for name in re.findall(
                rf'void (\w+{stem})::execute_modifier_impl\(', execution
            )
            if re.search(
                r'amdgpu::arith::execute_dpp_\w+',
                _generated_function_body(
                    execution, f'void {name}::execute_modifier_impl('
                ),
            )
        }
    sfu = {
        f'V{op}F{bits}Vop1'
        for op in ('Rcp', 'Rsq', 'Sqrt', 'Exp', 'Log', 'Sin', 'Cos')
        for bits in (16, 32)
    }
    arithmetic = {
        'VFractF32Vop1',
        'VFractF16Vop1',
        'VAddF32Vop2',
        'VSubF32Vop2',
        'VSubrevF32Vop2',
        'VMulF32Vop2',
        'VMulLegacyF32Vop2',
        'VFmacF32Vop2',
        'VAddF16Vop2',
        'VSubF16Vop2',
        'VSubrevF16Vop2',
        'VMulF16Vop2',
        'VFmacF16Vop2',
        'VPkFmacF16Vop2',
    }
    if arch == 'rdna1':
        arithmetic.add('VMacF32Vop2')
    conversions = {
        f'VCvt{name}Vop1'
        for name in (
            'F16F32',
            'F16I16',
            'F16U16',
            'F32F16',
            'F32I32',
            'F32U32',
            'F32Ubyte0',
            'F32Ubyte1',
            'F32Ubyte2',
            'F32Ubyte3',
            'FlrI32F32',
            'I16F16',
            'I32F32',
            'NormI16F16',
            'NormU16F16',
            'OffF32I4',
            'RpiI32F32',
            'U16F16',
            'U32F32',
        )
    }
    selection = {
        f'V{op}F{bits}Vop{2 if op in ("Min", "Max") else 1}'
        for op in ('Ceil', 'Floor', 'Rndne', 'Trunc', 'FrexpMant', 'Min', 'Max')
        for bits in (16, 32)
    } | {'VFrexpExpI16F16Vop1', 'VFrexpExpI32F32Vop1'}
    # V_MOV_B32 DPP uses the native move route; VOP2 LDEXP_F16 uses the native division route;
    # rounding, FREXP and MIN/MAX use the native selection route.
    assert (
        native_names
        == sfu
        | {'VRcpIflagF32Vop1', 'VMovB32Vop1', 'VLdexpF16Vop2'}
        | arithmetic
        | conversions
        | selection
    )
    assert all(name in opcodes for name in native_names)

    # GFX10 BOUND_CTRL governs inactive DPP16 sources for every VALU, so the
    # footprint covers the native routes without an opcode filter.
    header = (root / 'encodings.h').read_text()
    source = (root / 'encodings.cpp').read_text()
    for enc in ('Vop1', 'Vop2'):
        body = ' '.join(
            _generated_inline_method_body(
                header, enc, 'void amdgpu_register_modifiers'
            ).split()
        )
        assert 'modifiers.inactive_uses_bound_ctrl = true;' in body
        preserved = ' '.join(
            _generated_function_body(source, f'void {enc}::implicit_uses').split()
        )
        assert (
            '(amdgpu::dpp::dpp_ctrl_produces_oob(dpp_ctrl_) || dpp_fi_ == 0)'
            in preserved
        )


@pytest.mark.parametrize('profile_applies', [False, True])
def test_dpp_inactive_bound_ctrl_condition_combines_profile_and_native_route(
    profile_applies: bool,
) -> None:
    generator = SimpleNamespace(
        isa_spec=SimpleNamespace(
            arch_name='rdna2',
            profile=SimpleNamespace(
                dpp_bound_ctrl_applies_to_inactive_sources=profile_applies
            ),
        ),
        _opcode_set_condition=CodeGenerator._opcode_set_condition,
    )
    routed = SimpleNamespace(
        insts=[
            SimpleNamespace(name='V_MOV_B32', opcode=1),
            SimpleNamespace(name='V_FRACT_F32', opcode=32),
            SimpleNamespace(name='V_RCP_F32', opcode=42),
            SimpleNamespace(name='V_SQRT_F32', opcode=51),
            SimpleNamespace(name='V_RCP_F16', opcode=84),
        ]
    )
    plain = SimpleNamespace(insts=[SimpleNamespace(name='V_MOV_B32', opcode=1)])
    condition = CodeGenerator._dpp_inactive_bound_ctrl_condition
    if profile_applies:
        assert condition(generator, routed) == 'true'
        assert condition(generator, plain) == 'true'
    else:
        assert (
            condition(generator, routed)
            == 'inst_.op == 32 || inst_.op == 42 || inst_.op == 51 || inst_.op == 84'
        )
        assert condition(generator, plain) == 'false'


@pytest.mark.parametrize(
    'arch',
    [
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
        'rdna1',
        'rdna2',
        'rdna3',
        'rdna3_5',
        'rdna4',
        'gfx1250',
    ],
)
def test_generated_encoding_rendering_overrides_are_inline(
    amdgpu_generated_root: Path,
    arch: str,
) -> None:
    generated_root = amdgpu_generated_root / _generated_dir_name(arch)
    encodings_h = (generated_root / 'encodings.h').read_text()
    encodings_cpp = (generated_root / 'encodings.cpp').read_text()

    scoped_override = re.compile(
        r'^void \w+::(?:build_modifiers|append_src_operand|append_dst_operand)\(',
        flags=re.MULTILINE,
    )
    assert scoped_override.search(encodings_cpp) is None
    assert 'void build_modifiers(std::string &out) const override {' in encodings_h

    if 'amdgpu::sdwa::append_' in encodings_h:
        assert (
            '#include "rocjitsu/isa/arch/amdgpu/shared/sdwa_disassembly.h"'
            in encodings_h
        )
    if 'amdgpu::append_gfx12_cache_policy' in encodings_h:
        assert (
            '#include "rocjitsu/isa/arch/amdgpu/shared/gfx12_cache_flags.h"'
            in encodings_h
        )


@pytest.mark.parametrize('inactive_uses_bound_ctrl', [False, True])
def test_rdna2_dpp_inactive_source_policy_follows_profile(
    tmp_path: Path,
    inactive_uses_bound_ctrl: bool,
) -> None:
    class Profile(Rdna2Profile):
        @property
        def dpp_bound_ctrl_applies_to_inactive_sources(self) -> bool:
            return inactive_uses_bound_ctrl

    spec = Parser(str(_mrisa_dir() / 'amdgpu_isa_rdna2.xml'), Profile()).parse()
    CodeGenerator(spec, str(tmp_path), derive_all_semantics(spec)).gen_encodings()
    header = (tmp_path / 'rdna2' / 'encodings.h').read_text()
    for encoding in ('Vop1', 'Vop2'):
        body = header.split(f'class {encoding} : public', 1)[1]
        body = body.split('amdgpu_register_modifiers', 1)[1].split('return; }', 1)[0]
        policy = body.split('modifiers.inactive_uses_bound_ctrl = ', 1)[1].split(
            ';', 1
        )[0]
        # MOV and ADD are outside the selection and SQRT opcode filter.
        assert (policy == 'true') == inactive_uses_bound_ctrl
        assert ('inst_.op' in policy) == (not inactive_uses_bound_ctrl)


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
def test_rdna12_dpp_wait_policy_matches_native_dpp_route(
    amdgpu_generated_root: Path,
    arch: str,
) -> None:
    # Native DPP keeps BC=0 inactive-source lanes unwritten, so wait prediction must too.
    root = amdgpu_generated_root / _generated_dir_name(arch)
    opcodes = dict(
        re.findall(
            r'inline constexpr uint16_t k(\w+) = (\d+);',
            (root / 'opcodes.h').read_text(),
        )
    )
    header = (root / 'encodings.h').read_text()
    for encoding in ('Vop1', 'Vop2'):
        source = (root / f'{encoding.lower()}_exec.cpp').read_text()
        starts = list(re.finditer(rf'\b(\w+{encoding})::execute\w*\(', source))
        routed = {
            int(opcodes[start.group(1)])
            for start, end in zip(starts, starts[1:] + [None])
            if re.search(
                r'execute_dpp_(?:selection|sqrt_f32)\b',
                source[start.end() : end and end.start()],
            )
        }
        assert routed
        body = header.split(f'class {encoding} : public', 1)[1]
        body = body.split('amdgpu_register_modifiers', 1)[1].split('return;', 1)[0]
        policy = body.split('modifiers.inactive_uses_bound_ctrl =', 1)[1]
        policy = policy.partition(';')[0].strip()
        if _profile_for_arch(arch).dpp_bound_ctrl_applies_to_inactive_sources:
            assert policy == 'true', encoding
            continue
        policy_opcodes = set()
        for low, high in re.findall(
            r'inst_\.op >= (\d+) && inst_\.op <= (\d+)', policy
        ):
            policy_opcodes |= set(range(int(low), int(high) + 1))
        policy_opcodes |= {int(op) for op in re.findall(r'inst_\.op == (\d+)', policy)}
        assert policy_opcodes == routed, encoding


@pytest.mark.parametrize('split_execution_sources', [False, True])
def test_generated_sdwa_formatting_has_direct_header_dependency(
    tmp_path: Path,
    split_execution_sources: bool,
) -> None:
    class Profile(Cdna4Profile):
        @property
        def split_execution_sources(self) -> bool:
            return split_execution_sources

    spec = Parser(str(_mrisa_dir() / 'amdgpu_isa_cdna4.xml'), Profile()).parse()
    CodeGenerator(spec, str(tmp_path), derive_all_semantics(spec)).gen_encodings()
    header = (tmp_path / 'cdna4' / 'encodings.h').read_text()
    source = (tmp_path / 'cdna4' / 'encodings.cpp').read_text()
    include = '#include "rocjitsu/isa/arch/amdgpu/shared/sdwa_disassembly.h"'

    assert 'amdgpu::sdwa::append_' in header
    assert include in header
    assert include not in source


@pytest.mark.parametrize('arch', ['cdna4', 'rdna4', 'gfx1250'])
def test_generated_vop3p_disassembly_uses_encoding_state(
    amdgpu_generated_root: Path,
    arch: str,
) -> None:
    generated_root = amdgpu_generated_root / _generated_dir_name(arch)
    encodings_h = (generated_root / 'encodings.h').read_text()
    encodings_cpp = (generated_root / 'encodings.cpp').read_text()
    vop3p_modifiers = _generated_inline_method_body(
        encodings_h, 'Vop3p', 'void build_modifiers'
    )
    assert 'append_vop3p_disassembly' in vop3p_modifiers
    assert 'vop3p_encoded_source_count()' in vop3p_modifiers
    assert 'inst_.op' in vop3p_modifiers
    assert 'void Vop3p::build_modifiers' not in encodings_cpp
    if arch == 'gfx1250':
        assert 'inst->opsel_hi | (inst->opsel_hi_2 << 2)' in vop3p_modifiers


def test_cdna3_accumulator_moves_omit_packed_source_modifiers(
    amdgpu_generated_root: Path,
) -> None:
    generated_root = amdgpu_generated_root / 'cdna3'
    encodings_h = (generated_root / 'encodings.h').read_text()
    encodings_cpp = (generated_root / 'encodings.cpp').read_text()
    vop3p_modifiers = _generated_inline_method_body(
        encodings_h, 'Vop3p', 'void build_modifiers'
    )
    assert 'omits_vop3p_source_modifiers() ? 0 :' in vop3p_modifiers
    assert 'void Vop3p::build_modifiers' not in encodings_cpp

    profile = CdnaProfile()
    assert profile.vop3p_source_modifier_omissions == frozenset(
        {'V_ACCVGPR_READ', 'V_ACCVGPR_WRITE'}
    )


@pytest.mark.parametrize('arch', ['cdna4', 'rdna4'])
def test_generated_vop3_disassembly_uses_encoding_state(
    amdgpu_generated_root: Path,
    arch: str,
) -> None:
    generated_root = amdgpu_generated_root / arch
    encodings_h = (generated_root / 'encodings.h').read_text()
    encodings_cpp = (generated_root / 'encodings.cpp').read_text()
    vop3_modifiers = _generated_inline_method_body(
        encodings_h, 'Vop3', 'void build_modifiers'
    )
    vop3_src = _generated_inline_method_body(
        encodings_h, 'Vop3', 'void append_src_operand'
    )
    assert 'append_vop3_disassembly' in vop3_modifiers
    assert 'vop3_encoded_source_count()' in vop3_modifiers
    assert 'displays_vop3_op_sel()' in vop3_modifiers
    assert 'mnemonic_' not in vop3_modifiers
    assert 'append_vop3_operand' in vop3_src
    assert 'void Vop3::build_modifiers' not in encodings_cpp
    assert 'void Vop3::append_src_operand' not in encodings_cpp
    assert 'void Vop3::append_dst_operand' not in encodings_cpp
    if arch == 'rdna4':
        assert 'const bool half_width = modifier_index >= 0 && true &&' in vop3_src


@pytest.mark.parametrize('arch', ['cdna4', 'rdna4', 'gfx1250'])
def test_generated_vop3_sdst_disassembly_uses_encoding_state(
    amdgpu_generated_root: Path,
    arch: str,
) -> None:
    generated_root = amdgpu_generated_root / _generated_dir_name(arch)
    encodings_h = (generated_root / 'encodings.h').read_text()
    encodings_cpp = (generated_root / 'encodings.cpp').read_text()
    modifiers = _generated_inline_method_body(
        encodings_h, 'Vop3SdstEnc', 'void build_modifiers'
    )
    src = _generated_inline_method_body(
        encodings_h, 'Vop3SdstEnc', 'void append_src_operand'
    )
    assert 'append_vop3_disassembly' in modifiers
    assert 'vop3_encoded_source_count()' in modifiers
    assert 'append_vop3_operand' in src
    assert 'void Vop3SdstEnc::build_modifiers' not in encodings_cpp
    assert 'void Vop3SdstEnc::append_src_operand' not in encodings_cpp
    assert 'void Vop3SdstEnc::append_dst_operand' not in encodings_cpp


@pytest.mark.parametrize('arch', ['rdna4', 'gfx1250'])
def test_gfx12_generated_cache_policy_disassembly(
    amdgpu_generated_root: Path,
    arch: str,
) -> None:
    generated_root = amdgpu_generated_root / _generated_dir_name(arch)
    encodings_h = (generated_root / 'encodings.h').read_text()
    encodings_cpp = (generated_root / 'encodings.cpp').read_text()
    assert (
        '#include "rocjitsu/isa/arch/amdgpu/shared/gfx12_cache_flags.h"'
        in encodings_cpp
    )
    assert 'amdgpu::Gfx12TemporalHintKind::Atomic' in encodings_h
    assert 'amdgpu::Gfx12TemporalHintKind::Store' in encodings_h
    assert (
        'amdgpu::append_gfx12_cache_policy(out, inst->th, inst->scope, hint_kind);'
        in encodings_h
    )
    vbuffer_modifiers = _generated_inline_method_body(
        encodings_h, 'Vbuffer', 'void build_modifiers'
    )
    assert vbuffer_modifiers.index('if (inst->offen)') < vbuffer_modifiers.index(
        'if (inst->idxen)'
    )
    assert vbuffer_modifiers.index('if (inst->idxen)') < vbuffer_modifiers.index(
        'if (inst->ioffset)'
    )
    assert vbuffer_modifiers.index('if (inst->ioffset)') < vbuffer_modifiers.index(
        'amdgpu::append_gfx12_cache_policy'
    )
    assert vbuffer_modifiers.index(
        'amdgpu::append_gfx12_cache_policy'
    ) < vbuffer_modifiers.index('if (inst->nv)')
    if arch == 'rdna4':
        for class_name in ('Vimage', 'Vsample'):
            body = _generated_inline_method_body(
                encodings_h, class_name, 'void build_modifiers'
            )
            assert 'append_gfx12_cache_policy' in body


def test_generated_sdwa_uses_shared_source_staging(
    amdgpu_generated_root: Path,
) -> None:
    checked_sdwa_files = 0
    for arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'rdna1', 'rdna2'):
        for filename in ('vop1.cpp', 'vop2.cpp', 'vopc.cpp'):
            path = amdgpu_generated_root / arch / filename
            assert path.exists(), f'missing generated file: {path}'
            generated = _execution_source_path(
                path, _profile_for_arch(arch)
            ).read_text()
            if 'amdgpu::SRC_SDWA' not in generated:
                continue
            checked_sdwa_files += 1
            assert 'amdgpu::sdwa::stage_source(' in generated
            assert 'sdwa_src_select(' not in generated
            assert 'std::make_unique<DppOperand>' not in generated
        encodings = (amdgpu_generated_root / arch / 'encodings.h').read_text()
        assert (
            '#include "rocjitsu/isa/arch/amdgpu/shared/sdwa_disassembly.h"' in encodings
        )
    assert checked_sdwa_files > 0


def test_cdna3_generated_disassembly_preserves_ds_and_flat_offsets(
    amdgpu_generated_root: Path,
) -> None:
    generated_root = amdgpu_generated_root / 'cdna3'
    encodings_h = (generated_root / 'encodings.h').read_text()
    encodings_cpp = (generated_root / 'encodings.cpp').read_text()

    ds_modifiers = _generated_inline_method_body(
        encodings_h, 'Ds', 'void build_modifiers'
    )
    assert 'uses_split_ds_offsets()' in ds_modifiers
    assert 'out += " offset0:"' in ds_modifiers
    assert 'out += " offset1:"' in ds_modifiers
    assert 'inst->offset0 | (inst->offset1 << 8)' in ds_modifiers
    assert 'out += " gds"' in ds_modifiers

    flat_modifiers = _generated_inline_method_body(
        encodings_h, 'Flat', 'void build_modifiers'
    )
    assert 'if (inst->seg == 0)' in flat_modifiers
    assert 'flat_offset & 0x1000' in flat_modifiers
    assert 'flat_offset -= 0x2000' in flat_modifiers
    assert 'void Ds::build_modifiers' not in encodings_cpp
    assert 'void Flat::build_modifiers' not in encodings_cpp


def test_generated_sdwa_scalar_destination_uses_explicit_lane_mask_write(
    cdna4_generated_root: Path,
) -> None:
    vopc = (cdna4_generated_root / 'vopc_exec.cpp').read_text()

    lane_mask_write = (
        'amdgpu::write_explicit_lane_mask(sb + sdwa_sdst_, wf, cmp_result);'
    )
    assert lane_mask_write in vopc
    assert 'write_sgpr(sb + sdwa_sdst_' not in vopc
    assert 'write_sgpr(sb + sdwa_sdst_ + 1' not in vopc


def test_generated_sdwa_uses_source_specific_modifier_formats(
    cdna4_generated_root: Path,
) -> None:
    vop1 = (cdna4_generated_root / 'vop1_exec.cpp').read_text()
    vop2 = (cdna4_generated_root / 'vop2_exec.cpp').read_text()
    vopc = (cdna4_generated_root / 'vopc_exec.cpp').read_text()

    cvt_f32_f16 = _generated_method_body(vop1, 'VCvtF32F16Vop1', 'VCvtRpiI32F32Vop1')
    assert 'SourceModifierFormat::F16' in cvt_f32_f16

    cvt_i32_f32 = _generated_method_body(vop1, 'VCvtI32F32Vop1', 'VCvtF16F32Vop1')
    assert 'SourceModifierFormat::F32' in cvt_i32_f32

    cvt_f32_bf16 = vop1[vop1.index('void VCvtF32Bf16Vop1::execute_impl') :]
    assert 'SourceModifierFormat::BF16' in cvt_f32_bf16

    add_f32 = _generated_method_body(vop2, 'VAddF32Vop2', 'VSubF32Vop2')
    assert add_f32.count('SourceModifierFormat::F32') == 2

    add_f16 = _generated_method_body(vop2, 'VAddF16Vop2', 'VSubF16Vop2')
    assert add_f16.count('SourceModifierFormat::F16') == 2

    pk_fmac_f16 = _generated_method_body(vop2, 'VPkFmacF16Vop2', 'VXnorB32Vop2')
    assert pk_fmac_f16.count('SourceModifierFormat::NONE') == 2
    assert 'stage_source(src0,' in pk_fmac_f16
    assert 'stage_source(vsrc1,' in pk_fmac_f16
    assert 'stage_source(vdst,' not in pk_fmac_f16

    ldexp_f16 = _generated_method_body(vop2, 'VLdexpF16Vop2', 'VAddU32Vop2')
    assert 'SourceModifierFormat::F16' in ldexp_f16
    assert 'SourceModifierFormat::NONE' in ldexp_f16

    cmp_class_f16 = _generated_method_body(
        vopc, 'VCmpClassF16Vopc', 'VCmpxClassF16Vopc'
    )
    assert 'SourceModifierFormat::F16' in cmp_class_f16
    assert 'SourceModifierFormat::NONE' in cmp_class_f16


def test_generated_operandless_vop_does_not_stage_missing_source(
    cdna4_generated_root: Path,
) -> None:
    vop1 = (cdna4_generated_root / 'vop1_exec.cpp').read_text()
    nop = _generated_method_body(vop1, 'VNopVop1', 'VMovB32Vop1')
    assert 'apply_dpp(' not in nop
    assert 'apply_dpp8(' not in nop
    assert 'stage_source(' not in nop
    assert 'src_operands_[0]' not in nop


@pytest.mark.parametrize(
    'arch,class_names',
    [
        ('cdna1', ('Vop1', 'Vopc', 'Vop2')),
        ('cdna2', ('Vop1', 'Vopc', 'Vop2')),
        ('cdna3', ('Vop1', 'Vopc', 'Vop2')),
        ('cdna4', ('Vop1', 'Vopc', 'Vop2')),
        ('rdna1', ('Vop1', 'Vop2')),
        ('rdna2', ('Vop1', 'Vop2')),
        ('rdna3', ('Vop1', 'Vopc', 'Vop2', 'Vop3', 'Vop3p', 'Vop3SdstEnc')),
        ('rdna3_5', ('Vop1', 'Vopc', 'Vop2', 'Vop3', 'Vop3p', 'Vop3SdstEnc')),
        ('rdna4', ('Vop1', 'Vopc', 'Vop2', 'Vop3', 'Vop3p', 'Vop3SdstEnc')),
        ('cdna5', ('Vop1', 'Vopc', 'Vop2', 'Vop3', 'Vop3p', 'Vop3SdstEnc')),
    ],
)
def test_generated_dpp_encodings_own_extension_words(
    amdgpu_generated_root: Path,
    arch: str,
    class_names: tuple[str, ...],
):
    arch_root = amdgpu_generated_root / _generated_dir_name(arch)
    encodings_h = (arch_root / 'encodings.h').read_text()
    encodings_cpp = (arch_root / 'encodings.cpp').read_text()

    for class_name in class_names:
        class_start = encodings_h.index(f'class {class_name} ')
        class_end = encodings_h.index('\n};', class_start)
        class_body = encodings_h[class_start:class_end]
        assert 'raw_words_' in class_body, f'{arch} {class_name}'

        constructor = _generated_constructor_body(encodings_cpp, class_name)
        assert 'std::memcpy(raw_words_.data(), inst, size_);' in constructor, (
            arch,
            class_name,
        )
        assert 'raw_encoding_ = raw_words_.data();' in constructor, (
            arch,
            class_name,
        )
        if class_name in ('Vop3', 'Vop3p', 'Vop3SdstEnc'):
            assert 'has_encoded_dpp()' in constructor, (
                arch,
                class_name,
            )
            assert 'has_encoded_dpp8()' in constructor, (
                arch,
                class_name,
            )
            assert 'size_ += sizeof(MachineInst);' in constructor, (
                arch,
                class_name,
            )


@pytest.mark.parametrize(
    'arch',
    [
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
        'rdna1',
        'rdna2',
        'rdna3',
        'rdna3_5',
        'rdna4',
        'cdna5',
    ],
)
def test_generated_scalar_literals_own_extension_words(
    amdgpu_generated_root: Path,
    arch: str,
):
    arch_root = amdgpu_generated_root / _generated_dir_name(arch)
    encodings_h = (arch_root / 'encodings.h').read_text()
    encodings_cpp = (arch_root / 'encodings.cpp').read_text()
    raw_word_counts = {
        'Sop1': 3 if arch == 'cdna5' else 2,
        'Sopc': 3 if arch == 'cdna5' else 2,
        'Sopk': 2,
        'Sop2': 3 if arch == 'cdna5' else 2,
    }

    for class_name, raw_word_count in raw_word_counts.items():
        class_start = encodings_h.index(f'class {class_name} ')
        class_end = encodings_h.index('\n};', class_start)
        class_body = encodings_h[class_start:class_end]
        assert (
            f'std::array<uint32_t, {raw_word_count}> raw_words_{{}};' in class_body
        ), (arch, class_name)

        constructor = _generated_constructor_body(encodings_cpp, class_name)
        assert 'std::memcpy(raw_words_.data(), inst, size_);' in constructor, (
            arch,
            class_name,
        )
        assert 'raw_encoding_ = raw_words_.data();' in constructor, (
            arch,
            class_name,
        )


@pytest.mark.parametrize('arch', ['rdna1', 'rdna2'])
def test_generated_early_rdna_vector_literals_own_extension_words(
    amdgpu_generated_root: Path,
    arch: str,
):
    encodings_h = (amdgpu_generated_root / arch / 'encodings.h').read_text()
    encodings_cpp = (amdgpu_generated_root / arch / 'encodings.cpp').read_text()

    for class_name, raw_word_count in {
        'Vopc': 2,
        'Vop3': 3,
        'Vop3p': 3,
        'Vop3SdstEnc': 3,
    }.items():
        class_start = encodings_h.index(f'class {class_name} ')
        class_end = encodings_h.index('\n};', class_start)
        class_body = encodings_h[class_start:class_end]
        assert (
            f'std::array<uint32_t, {raw_word_count}> raw_words_{{}};' in class_body
        ), (arch, class_name)

        constructor = _generated_constructor_body(encodings_cpp, class_name)
        assert 'std::memcpy(raw_words_.data(), inst, size_);' in constructor, (
            arch,
            class_name,
        )
        assert 'raw_encoding_ = raw_words_.data();' in constructor, (
            arch,
            class_name,
        )


def test_gfx1250_generated_vop3_owns_only_supported_extension_word(
    gfx1250_generated_root: Path,
):
    encodings_h = (gfx1250_generated_root / 'encodings.h').read_text()
    encodings_cpp = (gfx1250_generated_root / 'encodings.cpp').read_text()

    for class_name in ('Vop3', 'Vop3p'):
        class_start = encodings_h.index(f'class {class_name} ')
        class_end = encodings_h.index('\n};', class_start)
        class_body = encodings_h[class_start:class_end]
        assert 'std::array<uint32_t, 3> raw_words_{};' in class_body
        assert 'has_lit64' not in class_body

        constructor = _generated_constructor_body(encodings_cpp, class_name)
        assert 'size_ += sizeof(MachineInst);' in constructor
        assert '2 * sizeof(MachineInst)' not in constructor


def test_generated_dpp_staging_does_not_replace_architectural_operands(
    amdgpu_generated_root: Path,
):
    generated_cpp = '\n'.join(
        path.read_text() for path in sorted(amdgpu_generated_root.rglob('*.cpp'))
    )
    generated_headers = '\n'.join(
        path.read_text()
        for path in sorted(amdgpu_generated_root.rglob('*.h'))
        if path.parent.name != 'shared'
    )

    assert 'apply_dpp(src_operands_' not in generated_cpp
    assert 'apply_dpp8(src_operands_' not in generated_cpp
    assert 'src_operands_[0] = dpp_src0_.get();' not in generated_cpp
    assert 'apply_dpp(None' not in generated_cpp
    assert '.set_delegate(dpp_src' not in generated_cpp
    assert 'std::optional<StagedOperand> dpp_src0_;' not in generated_headers
    assert 'std::optional<StagedOperand> dpp_src1_;' not in generated_headers
    assert 'std::optional<StagedOperand> dpp_src0_;' in generated_cpp
    assert 'std::make_unique<StagedOperand>' not in generated_cpp
    assert 'ScopedOperandDelegate dpp_src0_binding_' in generated_cpp


def test_generated_modifier_storage_is_out_of_ordinary_vop_frames(
    amdgpu_generated_root: Path,
):
    cases = (
        ('rdna4', 'vop3_exec.cpp', 'VMovB32Vop3'),
        ('cdna1', 'vop2_exec.cpp', 'VAddF32Vop2'),
    )
    for arch, filename, class_name in cases:
        source = (amdgpu_generated_root / arch / filename).read_text()
        ordinary = _generated_function_body(source, f'void {class_name}::execute_impl')
        modified = _generated_function_body(
            source, f'RJ_NOINLINE void {class_name}::execute_modifier_impl'
        )

        assert 'execute_modifier_impl(wf);' in ordinary
        assert 'std::optional<StagedOperand>' not in ordinary
        assert 'DppPlan' not in ordinary
        assert 'ScopedOperandDelegate' not in ordinary
        assert 'ScopedVgprWriteMask' not in ordinary
        if arch == 'rdna4':
            assert 'execute_dpp_move<false>' in modified
            assert 'std::optional<StagedOperand>' not in modified
            assert 'DppPlan' not in modified
        else:
            assert 'std::optional<StagedOperand>' in modified
            assert 'DppPlan' in modified
            assert 'ScopedOperandDelegate' in modified
            assert 'ScopedVgprWriteMask' in modified
        execute_prefix = 'amdgpu::arith::execute_'
        assert execute_prefix in ordinary
        assert execute_prefix in modified

        header = (
            amdgpu_generated_root / arch / filename.replace('_exec.cpp', '.h')
        ).read_text()
        class_start = header.index(f'class {class_name} ')
        class_end = header.index('\n};', class_start)
        class_body = header[class_start:class_end]
        assert 'private:' in class_body
        assert 'void execute_modifier_impl(amdgpu::Wavefront &wf);' in class_body


def test_generated_dpp_legality_checks_are_coalesced(
    amdgpu_generated_root: Path,
):
    generated_cpp = '\n'.join(
        path.read_text() for path in sorted(amdgpu_generated_root.rglob('*.cpp'))
    )
    assert 'DPP is not supported' not in generated_cpp

    cases = (
        ('rdna4', 'vop3.cpp', 'VMulLoU32Vop3'),
        ('rdna3', 'vopc.cpp', 'VCmpEqF64Vopc'),
        ('cdna1', 'vop1.cpp', 'VCvtI32F64Vop1'),
    )
    for arch, filename, class_name in cases:
        source = (amdgpu_generated_root / arch / filename).read_text()
        constructor = _generated_constructor_body(source, class_name)
        decode_body = _generated_decode_body(source, class_name)
        assert decode_body.count('does not support DPP') == 1, class_name
        assert 'does not support DPP' not in constructor, class_name

    vop1 = (amdgpu_generated_root / 'rdna4' / 'vop1.cpp').read_text()
    assert 'does not support DPP' not in _generated_decode_body(vop1, 'VNopVop1')


def test_generated_dpp_constructor_binding_is_emitted_once(
    amdgpu_generated_root: Path,
):
    marker = 'reinterpret_cast<const OpEncoding *>(inst)->src0 == amdgpu::SRC_DPP'
    cases = (
        ('cdna5', 'vop1.cpp', 'VMovB64Vop1', True),
        ('cdna5', 'vop2.cpp', 'VAddF64Vop2', True),
        ('cdna5', 'vop3_ternary.cpp', 'VFmaF64Vop3', True),
        ('rdna4', 'vop3.cpp', 'VMovB32Vop3', False),
    )
    for arch, filename, class_name, requires_feature in cases:
        source = (amdgpu_generated_root / arch / filename).read_text()
        constructor = _generated_constructor_body(source, class_name)
        assert constructor.count(marker) == 1, class_name
        assert ('required_isa_features_' in constructor) is requires_feature


def test_generated_optional_includes_have_direct_uses(amdgpu_generated_root: Path):
    unused = []
    for path in sorted(amdgpu_generated_root.rglob('*.cpp')):
        generated = path.read_text()
        if '#include <optional>' in generated and 'std::optional' not in generated:
            unused.append(str(path.relative_to(amdgpu_generated_root)))

    assert unused == []


def test_gfx1250_generated_vop1_dpp8_uses_src0_marker_for_fi(
    gfx1250_generated_root: Path,
):
    vop1 = (gfx1250_generated_root / 'vop1.cpp').read_text()
    vop1_exec = (gfx1250_generated_root / 'vop1_exec.cpp').read_text()

    ctor = _generated_constructor_body(vop1, 'VMovB32Vop1')
    assert 'src_dpp8_fi(reinterpret_cast<const OpEncoding *>(inst)->src0)' in ctor
    assert 'dp8->fi' not in ctor
    assert 'dpp_fi_ = dp->fi;' in ctor

    body = _generated_method_body(vop1_exec, 'VMovB32Vop1', 'VReadfirstlaneB32Vop1')
    assert 'dpp_bound_ctrl_, dpp_fi_' in body
    assert 'apply_dpp8(src0, dpp8_lane_sel_, dpp_fi_' in body


def test_cdna4_generated_vop1_sdwa_availability_is_instruction_specific(
    amdgpu_generated_root: Path,
):
    vop1 = (amdgpu_generated_root / 'cdna4' / 'vop1.cpp').read_text()
    encodings_h = (amdgpu_generated_root / 'cdna4' / 'encodings.h').read_text()

    supported = _generated_constructor_body(vop1, 'VMovB32Vop1')
    unsupported = _generated_decode_body(vop1, 'VCvtF64I32Vop1')

    assert 'reinterpret_cast<const Vop1VopSdwaMachineInst *>' in supported
    assert 'sdwa_mnemonic' not in vop1
    assert re.search(r'\? "v_floor_f32_sdwa"\s*: "v_floor_f32_e32"', vop1)
    vop1_class = re.search(r'class Vop1\b.*?\n};', encodings_h, flags=re.DOTALL)
    assert vop1_class is not None
    assert 'owned_mnemonic_' not in vop1_class.group()
    assert 'V_MOV_B32 does not support SDWA' not in supported
    assert 'emit_error.emit() << "V_CVT_F64_I32 does not support SDWA"' in unsupported


def test_gfx1250_generated_vop1_dpp8_availability_is_instruction_specific(
    gfx1250_generated_root: Path,
):
    vop1 = (gfx1250_generated_root / 'vop1.cpp').read_text()
    constructor = _generated_constructor_body(vop1, 'VCvtF64I32Vop1')
    decode_body = _generated_decode_body(vop1, 'VCvtF64I32Vop1')

    assert 'reinterpret_cast<const Vop1VopDpp16MachineInst *>' in constructor
    assert 'reinterpret_cast<const Vop1VopDpp8MachineInst *>' not in constructor
    assert 'emit_error.emit() << "V_CVT_F64_I32 does not support DPP8"' in decode_body


def test_rdna4_generated_vop3_dpp_availability_is_instruction_specific(
    rdna4_generated_root: Path,
):
    vop3 = (rdna4_generated_root / 'vop3.cpp').read_text()
    vop3p = (rdna4_generated_root / 'vop3p.cpp').read_text()

    supported = _generated_constructor_body(vop3, 'VAddF32Vop3')
    unsupported_vop3 = _generated_decode_body(vop3, 'VAddF64Vop3')
    unsupported_vop3p = _generated_decode_body(vop3p, 'VPkAddF16Vop3p')

    assert 'reinterpret_cast<const Vop3VopDpp16MachineInst *>' in supported
    assert 'reinterpret_cast<const Vop3VopDpp8MachineInst *>' in supported
    assert 'V_ADD_F32 does not support DPP' not in supported
    assert 'emit_error.emit() << "V_ADD_F64 does not support DPP"' in unsupported_vop3
    assert (
        'emit_error.emit() << "V_PK_ADD_F16 does not support DPP"' in unsupported_vop3p
    )


def test_gfx1250_packed_f32_execution_and_selectors(
    gfx1250_generated_root: Path,
):
    source = (gfx1250_generated_root / 'vop3p_exec.cpp').read_text()
    assert 'literal64_value' not in source
    add_body = _generated_method_body(source, 'VPkAddF32Vop3p', 'VPkMulBf16Vop3p')
    mul_body = _generated_method_body(source, 'VPkMulF32Vop3p', 'VPkAddF32Vop3p')
    fma_body = _generated_method_body(source, 'VPkFmaF32Vop3p', 'VFmaMixF32Vop3p')

    for operation, body in (('add', add_body), ('mul', mul_body)):
        assert_routes_symbol(
            body, f'rj_internal_arith_v_pk_{operation}_f32_w32_gfx1250'
        )
        assert 'execute_packed_binary32' in body
        for operand in ('A', 'B'):
            assert 'RJ_INTERNAL_ARITH_PK_LO_' + operand + '_HIGH' in body
            assert 'RJ_INTERNAL_ARITH_PK_HI_' + operand + '_LOW' in body

        assert 'amdgpu::execute_v_pk_' not in body

    assert_routes_symbol(fma_body, 'rj_internal_arith_v_pk_fma_f32_w32_gfx1250')
    assert 'execute_packed_fma32' in fma_body
    for operand in ('A', 'B', 'C'):
        assert 'RJ_INTERNAL_ARITH_PK_LO_' + operand + '_HIGH' in fma_body
        assert 'RJ_INTERNAL_ARITH_PK_HI_' + operand + '_LOW' in fma_body


def test_gfx1251_packed_u64_decode_rejects_undefined_layouts_and_register_tuples(
    gfx1250_generated_root: Path,
):
    source = (gfx1250_generated_root / 'vop3p.cpp').read_text()

    for class_name in ('VPkAddNcU64Vop3p', 'VPkSubNcU64Vop3p'):
        body = _generated_decode_body(source, class_name)
        assert 'has an invalid packed U64 element layout' in body
        assert 'has an invalid unused src2 encoding' in body
        assert '->neg & 4u) != 0u' in body
        assert '->neg_hi & 4u) != 0u' in body
        assert 'does not support combined source negation and clamp' not in body
        assert 'vdst register tuple that exceeds the selector range' not in body
        assert 'src0 register tuple that exceeds the selector range' in body
        assert 'src1 register tuple that exceeds the selector range' in body
        assert 'invalid vdst register tuple alignment' in body
        assert 'invalid src0 register tuple alignment' in body
        assert 'invalid src1 register tuple alignment' in body
        assert 'invalid src0 packed U64 source selector' in body
        assert 'invalid src1 packed U64 source selector' in body
        for operand_name in ('src0', 'src1'):
            assert f'{operand_name} != 104u' in body
            assert f'{operand_name} == 104u' in body
            assert f'{operand_name} == 124u' in body
            assert f'{operand_name} >= 240u' in body
            assert f'{operand_name} <= 248u' in body
            assert f'{operand_name} == 255u' in body
            assert f'{operand_name} == 230u' not in body

    lshl = _generated_decode_body(source, 'VPkLshlAddU64Vop3p')
    lshl_constructor = _generated_constructor_body(source, 'VPkLshlAddU64Vop3p')
    assert 'has an invalid packed U64 element layout' in lshl
    assert 'does not support source modifiers or clamp' in lshl
    assert 'vdst register tuple that exceeds the selector range' not in lshl
    assert 'src0 register tuple that exceeds the selector range' in lshl
    assert 'src1 register tuple that exceeds the selector range' in lshl
    assert 'src2 register tuple that exceeds the selector range' in lshl
    assert 'invalid vdst register tuple alignment' in lshl
    assert 'invalid src0 register tuple alignment' in lshl
    assert 'invalid src1 register tuple alignment' in lshl
    assert 'invalid src2 register tuple alignment' in lshl
    assert 'invalid src0 packed U64 source selector' in lshl
    assert 'invalid src1 packed U64 source selector' in lshl
    assert 'invalid src2 packed U64 source selector' in lshl
    assert 'src0 != 104u' in lshl
    assert 'src0 == 104u' in lshl
    assert 'src2 != 104u' in lshl
    assert 'src2 == 104u' in lshl
    assert 'src1 == 230u' in lshl
    assert 'src1 >= 235u' in lshl
    assert 'src1 <= 236u' in lshl
    assert 'src1 == 253u' in lshl
    assert 'src1 == 231u' not in lshl
    assert 'src1(64, Operand::UnpackedSource{},' in lshl_constructor
    assert 'make_after_selector_validation' not in lshl_constructor


def test_gfx1251_packed_f64_decode_rejects_undefined_layouts_and_register_tuples(
    gfx1250_generated_root: Path, tmp_path: Path
):
    args = SimpleNamespace(
        isafiles=[f'cdna5:{_mrisa_dir() / "amdgpu_isa_cdna5.xml"}'],
        isa_additions=[f'cdna5:{_mrisa_dir() / "amdgpu_isa_cdna5_gfx1251_delta.xml"}'],
        isa_variants=[f'cdna5:{_mrisa_dir() / "amdgpu_isa_cdna5_variants.json"}'],
        gen_isas=True,
        gen_dbt=False,
        isa_output=str(tmp_path),
        dbt_output=None,
    )
    _run(args)

    for generated_root in (gfx1250_generated_root, tmp_path / 'cdna5'):
        source = (generated_root / 'vop3p.cpp').read_text()
        for class_name in (
            'VPkAddF64Vop3p',
            'VPkMulF64Vop3p',
            'VPkMaxNumF64Vop3p',
            'VPkMinNumF64Vop3p',
        ):
            body = _generated_decode_body(source, class_name)
            assert 'has an invalid packed F64 element layout' in body
            assert 'has an invalid unused src2 encoding' in body
            assert '->neg & 4u) != 0u' in body
            assert '->neg_hi & 4u) != 0u' in body
            assert 'vdst register tuple that exceeds the selector range' not in body
            assert 'src0 register tuple that exceeds the selector range' in body
            assert 'src1 register tuple that exceeds the selector range' in body
            assert 'invalid vdst register tuple alignment' in body
            assert 'invalid src0 register tuple alignment' in body
            assert 'invalid src1 register tuple alignment' in body
            assert 'invalid src0 packed F64 source selector' in body
            assert 'invalid src1 packed F64 source selector' in body
            for operand_name in ('src0', 'src1'):
                assert f'{operand_name} != 104u' in body
                assert f'{operand_name} == 104u' in body
                assert f'{operand_name} <= 100u' in body
                assert f'{operand_name} >= 108u' in body
                assert f'{operand_name} <= 120u' in body
                assert f'{operand_name} == 124u' in body
                assert f'{operand_name} >= 128u' in body
                assert f'{operand_name} <= 208u' in body
                assert f'{operand_name} >= 240u' in body
                assert f'{operand_name} <= 248u' in body
                assert f'{operand_name} == 255u' in body
                assert f'{operand_name} >= 256u' in body
                assert f'{operand_name} <= 510u' in body
                for invalid_selector in (230, 231, 235, 236, 253):
                    assert f'{operand_name} == {invalid_selector}u' not in body
            assert 'does not support source modifiers or clamp' not in body


def test_gfx1251_packed_f64_fma_rejects_undefined_layouts_and_register_tuples(
    gfx1250_generated_root: Path,
):
    source = (gfx1250_generated_root / 'vop3p.cpp').read_text()
    body = _generated_decode_body(source, 'VPkFmaF64Vop3p')

    assert 'has an invalid packed F64 element layout' in body
    assert 'has an invalid unused src2 encoding' not in body
    assert 'vdst register tuple that exceeds the selector range' not in body
    assert 'invalid vdst register tuple alignment' in body
    assert 'src0 register tuple that exceeds the selector range' in body
    assert 'invalid src0 register tuple alignment' in body
    assert 'invalid src0 packed F64 source selector' in body
    assert 'src1 register tuple that exceeds the selector range' in body
    assert 'invalid src1 register tuple alignment' in body
    assert 'invalid src1 packed F64 source selector' in body
    assert 'src2 register tuple that exceeds the selector range' in body
    assert 'invalid src2 register tuple alignment' in body
    assert 'invalid src2 packed F64 source selector' in body
    for operand_name in ('src0', 'src1', 'src2'):
        assert f'{operand_name} <= 510u' in body


def test_gfx1251_f64_wmma_validates_fields_sources_and_register_tuples(
    gfx1250_generated_root: Path,
):
    source = (gfx1250_generated_root / 'vop3p.cpp').read_text()
    body = _generated_decode_body(source, 'VWmmaF6416x16x4F64Vop3p')

    assert 'has an invalid F64 WMMA element layout' in body
    assert 'has unsupported modifier bits' in body
    assert 'vdst register tuple that exceeds the selector range' in body
    assert 'invalid vdst register tuple alignment' in body
    assert 'src0 register tuple outside the selector range' in body
    assert 'invalid src0 register tuple alignment' in body
    assert 'src1 register tuple outside the selector range' in body
    assert 'invalid src1 register tuple alignment' in body
    assert 'src0 < 256u ||' in body
    assert 'src1 < 256u ||' in body
    assert 'src0 == amdgpu::SRC_DPP ||' in body
    assert 'amdgpu::dpp::is_src_dpp8' in body
    assert 'requires a legal inline accumulator or ' in body
    assert '16-register VGPR tuple' in body
    assert 'src2 >= 128u &&' in body
    assert 'src2 <= 208u' in body
    assert 'src2 >= 240u &&' in body
    assert 'src2 <= 248u' in body
    assert 'invalid src2 register tuple alignment' in body


def test_gfx1251_packed_f64_literals_use_f64_high_bits_widening(
    gfx1250_generated_root: Path,
):
    source = (gfx1250_generated_root / 'vop3p.cpp').read_text()

    for class_name in (
        'VPkFmaF64Vop3p',
        'VPkMulF64Vop3p',
        'VPkAddF64Vop3p',
        'VPkMaxNumF64Vop3p',
        'VPkMinNumF64Vop3p',
    ):
        constructor = source.split(f'{class_name}::{class_name}(', 1)[1].split(
            '\n}', 1
        )[0]
        assert 'Operand::Literal32Widening::F64HighBits' in constructor


def test_gfx1250_matrix_codegen_uses_public_opsel_hi_2_field(
    gfx1250_generated_root: Path,
):
    source = (gfx1250_generated_root / 'vop3p.cpp').read_text()

    assert 'pad_14' not in source
    assert 'inst_.opsel_hi_2' in source
    assert 'scale_inst_.opsel_hi_2' in source


def test_gfx1250_vop3p_rejects_unencoded_literal64_selectors(
    gfx1250_generated_root: Path,
):
    encodings_h = (gfx1250_generated_root / 'encodings.h').read_text()
    vop3p = (gfx1250_generated_root / 'vop3p.cpp').read_text()
    class_start = encodings_h.index('class Vop3p ')
    validation = encodings_h[class_start : encodings_h.index('\n};', class_start)]

    assert 'num_encoded_sources > 0 && inst_.src0 == 254' in validation
    assert 'num_encoded_sources > 1 && inst_.src1 == 254' in validation
    assert 'num_encoded_sources > 2 && inst_.src2 == 254' in validation
    assert 'emit_error.emit() << "Vop3p does not support Literal64"' in validation

    for class_name in ('VPkAddF32Vop3p', 'VPkMulF32Vop3p', 'VPkFmaF32Vop3p'):
        body = _generated_constructor_body(vop3p, class_name)
        assert 'OperandType::OPR_SIMM64' not in body
        assert 'literal_word + 1' not in body

    for class_name in ('VPkAddF32Vop3p', 'VPkMulF32Vop3p'):
        body = _generated_decode_body(vop3p, class_name)
        assert 'LiteralSupport::Literal32,' in body
        assert '2);' in body
    fma_body = _generated_decode_body(vop3p, 'VPkFmaF32Vop3p')
    assert 'LiteralSupport::Literal32);' in fma_body


def test_split_execution_ids_name_and_match_callbacks(
    amdgpu_generated_root: Path,
) -> None:
    for arch_root in sorted(amdgpu_generated_root.iterdir()):
        backend_header = arch_root / 'execution_backend.h'
        backend_source = arch_root / 'execution_backend_exec.cpp'
        if not backend_header.exists():
            continue

        header = backend_header.read_text()
        source = backend_source.read_text()
        enum_body = header.split('enum class InstructionExecutionId : size_t {', 1)[
            1
        ].split('\n};', 1)[0]
        execution_ids = [
            line.strip().removesuffix(',')
            for line in enum_body.splitlines()
            if line.strip()
        ]
        assert execution_ids[-1] == 'Count'
        execution_ids = execution_ids[:-1]

        callbacks = re.findall(r'&execute_with_backend<([A-Za-z0-9_]+)>', source)
        assert execution_ids == callbacks
        assert 'static_cast<size_t>(InstructionExecutionId::Count)' in source

        selected_ids = []
        for model_source in sorted(arch_root.glob('*.cpp')):
            if model_source.name.endswith('_exec.cpp'):
                continue
            model = model_source.read_text()
            # Leaf constructors either select a callback directly or pass
            # their named ID to a shared operand constructor.
            ids = re.findall(
                r'(?:selected_exec_fn\(|,\s*inst,\s*)InstructionExecutionId::(\w+)\)',
                model,
            )
            if not ids:
                continue
            assert '#include "' in model
            assert f'/generated/{arch_root.name}/execution_backend.h"' in model
            assert not re.search(r'selected_exec_fn\(\d+\)', model)
            selected_ids.extend(ids)

        assert sorted(selected_ids) == sorted(callbacks)


def test_cdna5_variant_execution_callback_inventory(
    gfx1250_generated_root: Path,
) -> None:
    header = (gfx1250_generated_root / 'vop3p.h').read_text()
    model = (gfx1250_generated_root / 'vop3p.cpp').read_text()
    backend_header = (gfx1250_generated_root / 'execution_backend.h').read_text()
    backend_source = (gfx1250_generated_root / 'execution_backend_exec.cpp').read_text()
    execution_source = (gfx1250_generated_root / 'vop3p_exec.cpp').read_text()

    executable_classes = (
        'VPkFmaF64Vop3p',
        'VPkMulF64Vop3p',
        'VPkAddF64Vop3p',
        'VPkAddNcU64Vop3p',
        'VPkSubNcU64Vop3p',
        'VPkMaxNumF64Vop3p',
        'VPkMinNumF64Vop3p',
        'VPkLshlAddU64Vop3p',
        'VWmmaF6416x16x4F64Vop3p',
    )
    for executable_class in executable_classes:
        class_body = header.split(f'class {executable_class} ', 1)[1].split('\n};', 1)[
            0
        ]
        assert 'execute_impl' in class_body
        constructor = model.split(f'{executable_class}::{executable_class}(', 1)[
            1
        ].split('\n}', 1)[0]
        assert (
            f'selected_exec_fn(InstructionExecutionId::{executable_class})'
            in constructor
        )
        assert executable_class in backend_header
        assert executable_class in backend_source
        assert executable_class in execution_source
    assert 'PkU64Pair' not in execution_source
    assert 'PkU32Pair read_pk_u32_pair' not in execution_source
    assert 'rj_internal_arith_v_pk_lshl_add_u64_w32, 0,' in execution_source
    assert 'rj_arith_packed_u64_exec.h' in execution_source
    assert 'rj_arith_packed_f64_exec.h' in execution_source
    for operation in ('add', 'mul', 'fma', 'min_num', 'max_num'):
        assert_routes_symbol(
            execution_source, f'rj_internal_arith_v_pk_{operation}_f64_w32'
        )
    assert 'packed_register_dword_offset' not in execution_source
    assert 'make_after_selector_validation' not in execution_source
    assert_routes_symbol(
        execution_source, 'rj_internal_arith_v_wmma_f64_16x16x4_f64_w32'
    )
    execute_body = execution_source.split(
        'void VWmmaF6416x16x4F64Vop3p::execute_impl', 1
    )[1].split('void VWmmaScaleF32Vop3px2::execute_impl', 1)[0]
    assert execute_body.index(
        'is_gfx1251_wmma_execution_state_valid'
    ) < execute_body.index('encoded_vgpr_offset')
    assert 'report_instruction_execution_error' in execute_body
    assert 'InstructionExecutionError::UnsupportedOperandValue' in execute_body
    assert 'throw ' not in execute_body


def test_generated_vop_execution_has_no_instruction_storage_bypass(
    amdgpu_generated_root: Path,
):
    forbidden = (
        'read_operand_storage',
        'write_operand_storage',
        'read_vgpr_storage',
        'write_vgpr_storage',
        'sdwa_old_dst_',
    )
    model_sources = sorted(
        (arch, path)
        for arch in (
            'cdna1',
            'cdna2',
            'cdna3',
            'cdna4',
            'rdna1',
            'rdna2',
            'rdna3',
            'rdna3_5',
            'rdna4',
            'cdna5',
        )
        for path in (amdgpu_generated_root / _generated_dir_name(arch)).glob('vop*.cpp')
        if '_exec' not in path.stem
    )
    assert model_sources
    for arch, path in model_sources:
        execution_path = _execution_source_path(path, _profile_for_arch(arch))
        source = execution_path.read_text()
        for token in forbidden:
            assert token not in source, (execution_path, token)


def test_generated_legal_64bit_dpp_uses_masked_commit_for_both_dwords(
    amdgpu_generated_root: Path,
):
    for arch in ('cdna3', 'cdna4'):
        vop1 = _execution_source_path(
            amdgpu_generated_root / arch / 'vop1.cpp',
            _profile_for_arch(arch),
        ).read_text()
        mov_b64 = _generated_method_body(vop1, 'VMovB64Vop1', 'VCvtF16U16Vop1')

        assert 'ScopedVgprWriteMask dpp_write_mask_scope_' in mov_b64, arch
        assert 'dpp_write_mask_scope_.bind(' in mov_b64, arch
        assert 'read_vgpr_storage64' not in mov_b64, arch
        assert 'write_vgpr_storage64' not in mov_b64, arch

    for arch in (
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
        'rdna1',
        'rdna2',
        'rdna3',
        'rdna3_5',
        'rdna4',
        'cdna5',
    ):
        vop1 = (
            amdgpu_generated_root / _generated_dir_name(arch) / 'vop1.cpp'
        ).read_text()
        decode_body = _generated_decode_body(vop1, 'VCvtF64I32Vop1')
        if arch == 'cdna2':
            assert 'only DPP row-select controls' in decode_body
            continue
        assert 'does not support DPP' in decode_body, arch

    cdna5_vop3 = (
        amdgpu_generated_root / _generated_dir_name('cdna5') / 'vop3_exec_alu.cpp'
    ).read_text()
    add_f64 = _generated_method_body(cdna5_vop3, 'VAddF64Vop3', 'VMulF64Vop3')
    assert 'ScopedVgprWriteMask dpp_write_mask_scope_' in add_f64
    assert 'read_operand_storage64' not in add_f64
    assert 'write_operand_storage64' not in add_f64


@pytest.mark.parametrize(
    ('arch', 'inactive_uses_bound_ctrl'),
    [('cdna1', False), ('cdna2', True), ('cdna3', True), ('cdna4', True)],
)
def test_cdna_dpp_inactive_source_follows_bound_ctrl(
    amdgpu_generated_root: Path, arch: str, inactive_uses_bound_ctrl: bool
):
    # MI210, MI300A and MI350X: an inactive DPP16 source suppresses the write
    # with BOUND_CTRL=0 and reads +0 with BOUND_CTRL=1. No MI100 capture.
    arch_root = amdgpu_generated_root / arch
    vop1 = _execution_source_path(
        arch_root / 'vop1.cpp', _profile_for_arch(arch)
    ).read_text()
    body = _generated_method_body(vop1, 'VCvtF16F32Vop1', 'VCvtF32F16Vop1')
    flag = 'true' if inactive_uses_bound_ctrl else 'false'
    assert f'dpp_fi_, wf.exec(), {flag});' in body
    encodings_h = (arch_root / 'encodings.h').read_text()
    vop1_class = _generated_class_body(encodings_h, 'Vop1')
    fi_default = 0 if inactive_uses_bound_ctrl else 1
    assert f'uint32_t dpp_fi_ = {fi_default};' in vop1_class


def test_generated_dpp_commit_separates_modern_source_and_destination_masks(
    amdgpu_generated_root: Path,
):
    legacy_vop1_arches = (
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
    )
    modern_vop1_arches = ('cdna5',)
    vopc_names = {
        'rdna3': 'vopc.cpp',
        'rdna3_5': 'vopc.cpp',
        'rdna4': 'vopc.cpp',
        'cdna5': 'vopc_cmp.cpp',
    }

    for arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4'):
        arch_root = amdgpu_generated_root / _generated_dir_name(arch)
        vop1 = _execution_source_path(
            arch_root / 'vop1.cpp', _profile_for_arch(arch)
        ).read_text()
        body = _generated_method_body(vop1, 'VMovB32Vop1', 'VReadfirstlaneB32Vop1')
        assert 'execute_dpp_move<false>' in body
        assert 'apply_dpp(' not in body and 'apply_dpp8(' not in body

    for arch in legacy_vop1_arches:
        arch_root = amdgpu_generated_root / arch
        vop1 = _execution_source_path(
            arch_root / 'vop1.cpp', _profile_for_arch(arch)
        ).read_text()

        body = _generated_method_body(vop1, 'VMovB32Vop1', 'VReadfirstlaneB32Vop1')
        assert body.count('amdgpu::dpp::make_dpp_plan(') == 1
        assert 'dpp_plan_.row_bank_mask & dpp_plan_.source_write_mask' in body
        assert 'dpp_bound_ctrl_' in body
        assert 'apply_dpp(src0, dpp_plan_,' in body
        assert 'dpp_plan_.row_bank_mask' in body
        assert 'ScopedVgprWriteMask' in body
        assert 'dpp_write_mask_scope_.restore();' in body

    for arch in modern_vop1_arches:
        arch_root = amdgpu_generated_root / _generated_dir_name(arch)
        vop1 = _execution_source_path(
            arch_root / 'vop1.cpp', _profile_for_arch(arch)
        ).read_text()

        body = _generated_method_body(vop1, 'VMovB32Vop1', 'VReadfirstlaneB32Vop1')
        assert body.count('amdgpu::dpp::make_dpp_plan(') == 1
        assert 'apply_dpp(src0, dpp_plan_, dpp_old_exec_,' in body
        assert 'dpp_old_exec_ & dpp_plan_.row_bank_mask' not in body
        assert 'ScopedVgprWriteMask' in body
        assert 'wf.exec() & dpp_plan_.row_bank_mask &' in body
        assert 'dpp_plan_.source_write_mask' in body
        assert 'dpp_write_mask_scope_.restore();' in body

    for arch, vopc_name in vopc_names.items():
        arch_root = amdgpu_generated_root / _generated_dir_name(arch)
        vopc = _execution_source_path(
            arch_root / vopc_name, _profile_for_arch(arch)
        ).read_text()

        body = _generated_method_body(vopc, 'VCmpEqU32Vopc', 'VCmpLeU32Vopc')
        assert 'ScopedVgprWriteMask' not in body
        assert 'dpp_row_bank_mask_ = dpp_plan_.row_bank_mask' in body
        assert 'dpp_source_write_mask_ = dpp_plan_.source_write_mask' in body
        assert 'amdgpu::dpp::dpp_compare_result(' in body


@pytest.mark.parametrize('arch', ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'rdna1', 'rdna2'))
def test_generated_legacy_vopc_dpp_opcode_support(amdgpu_generated_root: Path, arch):
    vopc_model = (amdgpu_generated_root / arch / 'vopc.cpp').read_text()
    vopc_exec = (amdgpu_generated_root / arch / 'vopc_exec.cpp').read_text()
    assert 'SRC_SDWA' in vopc_exec
    assert 'is_src_dpp8' not in vopc_exec
    if arch in ('rdna1', 'rdna2'):
        bodies = re.split(r'void (\w+)::execute_modifier_impl\(', vopc_exec)
        assert {
            name
            for name, body in zip(bodies[1::2], bodies[2::2])
            if 'amdgpu::dpp::apply_dpp' in body
        } == {'VCmpNeI16Vopc', 'VCmpNeI32Vopc'}
    else:
        assert 'SRC_DPP' not in vopc_exec
        assert 'amdgpu::dpp::apply_dpp' not in vopc_exec
        assert 'dpp_write_mask' not in vopc_exec
    assert 'throw util::UnimplementedInst' not in vopc_exec
    ctor = _generated_decode_body(vopc_model, 'VCmpEqU32Vopc')
    assert 'emit_error.emit() << "V_CMP_EQ_U32 does not support DPP"' in ctor
    if arch in ('rdna1', 'rdna2'):
        assert 'amdgpu::dpp::is_src_dpp8(' in ctor
        assert 'reinterpret_cast<const Vop1VopDpp16MachineInst *>' not in ctor


def test_generated_cmpx_dpp_cleanup_applies_arch_compare_rules(
    amdgpu_generated_root: Path,
):
    vopc_paths = {
        'rdna3': amdgpu_generated_root / 'rdna3' / 'vopc.cpp',
        'rdna3_5': amdgpu_generated_root / 'rdna3_5' / 'vopc.cpp',
        'rdna4': amdgpu_generated_root / 'rdna4' / 'vopc.cpp',
        'cdna5': (
            amdgpu_generated_root / _generated_dir_name('cdna5') / 'vopc_cmpx.cpp'
        ),
    }

    for arch, path in vopc_paths.items():
        vopc = _execution_source_path(path, _profile_for_arch(arch)).read_text()

        body = _generated_method_body(vopc, 'VCmpxEqU32Vopc', 'VCmpxLeU32Vopc')
        assert 'uint64_t dpp_old_exec_ = wf.exec();' in body, arch
        if arch.startswith('cdna') and arch != 'cdna5':
            assert 'uint64_t new_exec = wf.exec();' in body, arch
            assert 'dpp_old_exec_ & ~dpp_write_mask_' in body, arch
            assert 'wf.set_exec(merged_exec);' in body, arch
        else:
            assert 'amdgpu::dpp::dpp_compare_result(' in body, arch
            assert 'dpp_new_result, dpp_old_exec_,' in body, arch
            assert 'dpp_old_exec_, dpp_old_exec_' not in body, arch
            assert 'wf.set_exec(dpp_cmp_result);' in body, arch


def test_generated_vop3_compare_dpp_masks_scalar_or_exec_destination(
    amdgpu_generated_root: Path, execute_shared_path: Path
):
    paths = {
        'rdna3': amdgpu_generated_root / 'rdna3' / 'vop3.cpp',
        'rdna3_5': amdgpu_generated_root / 'rdna3_5' / 'vop3.cpp',
        'rdna4': amdgpu_generated_root / 'rdna4' / 'vop3.cpp',
        'gfx1250': amdgpu_generated_root
        / _generated_dir_name('gfx1250')
        / 'vop3_cmp.cpp',
    }

    for arch, path in paths.items():
        vop3 = _execution_source_path(path, _profile_for_arch(arch)).read_text()
        cmp_body = _generated_method_body(vop3, 'VCmpEqU32Vop3', 'VCmpLeU32Vop3')
        assert 'uint64_t dpp_preserve_mask = ' not in cmp_body
        assert 'read_wave_mask_scalar(vdst, wf)' not in cmp_body
        assert 'dpp_source_write_mask_' in cmp_body
        assert cmp_body.count('commit_result') >= 2
        assert (
            cmp_body.count('amdgpu::write_wave_mask_scalar(vdst, wf, final_result)')
            == 1
        )
        assert 'amdgpu::dpp::write_vop3_compare_result(' not in cmp_body
        assert (
            'arith::execute_compare<32>(wf, rj_internal_arith_v_cmp_eq_u32_w32,'
            in cmp_body
        )
        assert re.search(r'false,\s*commit_result\);', cmp_body)
        assert 'write_vgpr_storage' not in cmp_body

        cmpx_body = _generated_method_body(vop3, 'VCmpxEqU32Vop3', 'VCmpxLeU32Vop3')
        assert 'uint64_t dpp_row_bank_mask_ = ~0ULL;' in cmpx_body
        assert 'uint64_t dpp_source_write_mask_ = ~0ULL;' in cmpx_body
        assert 'dpp_row_bank_mask_ = dpp_plan_.row_bank_mask' in cmpx_body
        assert 'dpp_source_write_mask_ = dpp_plan_.source_write_mask' in cmpx_body
        assert cmpx_body.count('commit_result') >= 2
        assert cmpx_body.count('wf.set_exec(final_result);') == 1
        assert 'wf.set_exec(result);' not in cmpx_body
        assert 'write_vgpr_storage' not in cmpx_body

        if 'void VCmpTF32Vop3::execute_impl' in vop3:
            cmp_true_body = _generated_method_body(vop3, 'VCmpTF32Vop3', 'VCmpFF64Vop3')
            assert cmp_true_body.count('commit_result') >= 2
            if arch in ('rdna3', 'rdna3_5'):
                assert 'arith::execute_float_compare<32>' in cmp_true_body
                assert 'rj_internal_arith_v_cmp_t_f32_w32_gfx1150,' in cmp_true_body
                assert 'RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF' in cmp_true_body
                assert 'execute_compare_with_exceptions' not in cmp_true_body
                assert 'RJ_INTERNAL_ARITH_ALU_CLAMP' in cmp_true_body
            else:
                assert 'execute_v_cmp_t_f32_vop3' in cmp_true_body

        cmp_class_body = _generated_method_body(
            vop3, 'VCmpClassF32Vop3', 'VCmpClassF64Vop3'
        )
        assert cmp_class_body.count('commit_result') >= 2
        cmpx_class_body = _generated_method_body(
            vop3, 'VCmpxClassF32Vop3', 'VCmpxClassF64Vop3'
        )
        assert cmpx_class_body.count('commit_result') >= 2
        if arch == 'gfx1250':
            assert cmpx_class_body.count('wf.set_exec(final_result);') == 1
        else:
            assert 'execute_dpp_class<32>' in cmp_class_body
            assert 'execute_dpp_class<32>' in cmpx_class_body
            assert 'wf.set_exec(result);' in cmpx_class_body
            assert 'wf.set_exec(raw_result);' in cmpx_class_body

    assert (
        'inline void execute_v_cmp_eq_u32_vop3' not in execute_shared_path.read_text()
    )


def test_generated_modern_dpp_source_policy_covers_non_vop1_families(
    amdgpu_generated_root: Path,
):
    rdna4 = amdgpu_generated_root / 'rdna4'
    cases = (
        ('vop2.cpp', 'VAddF32Vop2', 'VSubF32Vop2'),
        ('vop3.cpp', 'VAddF32Vop3', 'VSubF32Vop3'),
        ('vop3p.cpp', 'VFmaMixF32Vop3p', 'VFmaMixloF16Vop3p'),
    )
    for filename, class_name, next_class_name in cases:
        source = _execution_source_path(
            rdna4 / filename, _profile_for_arch('rdna4')
        ).read_text()
        body = _generated_method_body(source, class_name, next_class_name)
        if class_name == 'VFmaMixF32Vop3p':
            # Mixed FMA routes DPP through the arithmetic library's native descriptor.
            assert 'decode_native_dpp(*this, wf)' in body
            assert 'arith::execute_mixed_fma' in body
            assert_routes_symbol(body, 'rj_internal_arith_v_fma_mix_f32_w64_gfx12')
            assert 'amdgpu::dpp::make_dpp_plan(' not in body
            continue
        if class_name in ('VAddF32Vop2', 'VAddF32Vop3'):
            assert 'execute_dpp_binary_f32' in body, class_name
            assert_routes_symbol(body, 'rj_internal_arith_v_add_f32_w32_gfx12')
            continue
        assert body.count('amdgpu::dpp::make_dpp_plan(') == 1, class_name
        assert 'dpp_plan_.row_bank_mask' in body, class_name
        assert 'dpp_plan_.source_write_mask' in body, class_name
        assert 'dpp_bound_ctrl_, dpp_fi_,' in body, class_name
        assert re.search(r'wf\.exec\(\),\s*true', body), class_name

    vop3_model = (rdna4 / 'vop3.cpp').read_text()
    vop3_exec = _execution_source_path(
        rdna4 / 'vop3.cpp', _profile_for_arch('rdna4')
    ).read_text()
    sdst_constructor = _generated_constructor_body(vop3_model, 'VAddCoCiU32Vop3SdstEnc')
    assert 'Vop3SdstEncVopDpp16MachineInst' in sdst_constructor
    assert 'Vop3VopDpp16MachineInst' not in sdst_constructor
    sdst_body = _generated_function_body(
        vop3_exec, 'RJ_NOINLINE void VAddCoCiU32Vop3SdstEnc::execute_modifier_impl'
    )
    assert 'arith::execute_native_dpp_carry<false>' in sdst_body
    assert 'read_wave_mask_scalar(src2, wf)' in sdst_body
    assert 'write_wave_mask_scalar(sdst, wf, result)' in sdst_body
    assert 'apply_dpp(' not in sdst_body
    assert 'ScopedVgprWriteMask' not in sdst_body


def test_generated_rdna12_sdwa_explicit_compare_uses_wave_width_destination(
    amdgpu_generated_root: Path,
):
    for arch in ('rdna1', 'rdna2'):
        source = _execution_source_path(
            amdgpu_generated_root / arch / 'vopc.cpp', _profile_for_arch(arch)
        ).read_text()
        body = _generated_function_body(
            source, 'RJ_NOINLINE void VCmpEqU32Vopc::execute_modifier_impl'
        )
        assert (
            'amdgpu::write_explicit_lane_mask(sb + sdwa_sdst_, wf, cmp_result);' in body
        )
        assert 'sb + sdwa_sdst_ + 1' not in body
        assert 'wf.set_vcc_raw(dpp_old_vcc_);' in body


@pytest.mark.parametrize(
    ('arch', 'class_names'),
    [
        *(
            (
                arch,
                (
                    'VAddCoU32Vop2',
                    'VSubCoU32Vop2',
                    'VSubrevCoU32Vop2',
                    'VAddcCoU32Vop2',
                    'VSubbCoU32Vop2',
                    'VSubbrevCoU32Vop2',
                ),
            )
            for arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4')
        ),
        *(
            (
                arch,
                (
                    'VAddCoCiU32Vop2',
                    'VSubCoCiU32Vop2',
                    'VSubrevCoCiU32Vop2',
                ),
            )
            for arch in (
                'gfx1250',
                'rdna1',
                'rdna2',
                'rdna3',
                'rdna3_5',
                'rdna4',
            )
        ),
    ],
)
def test_generated_vop2_dpp_carry_mask(
    amdgpu_generated_root: Path,
    arch: str,
    class_names: tuple[str, ...],
):
    arch_root = amdgpu_generated_root / _generated_dir_name(arch)
    source = _execution_source_path(
        arch_root / 'vop2.cpp', _profile_for_arch(arch)
    ).read_text()
    clears_masked = arch in (
        'cdna2',
        'cdna3',
        'cdna4',
        'gfx1250',
        # Probe 7 (rdna-carry-probe-1210): a DPP-suppressed RDNA1/2 lane keeps its
        # destination but writes the carry as 0, matching RDNA3 and RDNA4.
        'rdna1',
        'rdna2',
        'rdna3',
        'rdna3_5',
        'rdna4',
    )
    carry_rule = (
        'final_result &= dpp_plan_.row_bank_mask & dpp_plan_.source_write_mask;'
        if clears_masked
        else 'amdgpu::dpp::dpp_source_suppressed_result('
    )
    classified = set()
    for class_name in re.findall(
        r'^RJ_NOINLINE void (\w+)::execute_modifier_impl', source, re.MULTILINE
    ):
        body = _generated_function_body(
            source, f'RJ_NOINLINE void {class_name}::execute_modifier_impl'
        )
        if carry_rule in body:
            classified.add(class_name)
    migrated = arch in ('rdna3', 'rdna3_5', 'rdna4')
    assert classified == (set() if migrated else set(class_names))

    for class_name in class_names:
        ordinary_body = _generated_function_body(
            source, f'void {class_name}::execute_impl'
        )
        body = _generated_function_body(
            source, f'RJ_NOINLINE void {class_name}::execute_modifier_impl'
        )

        assert 'auto commit_result = [&](uint64_t raw_result)' in ordinary_body
        if arch.startswith('rdna'):
            reverse = str('Subrev' in class_name).lower()
            assert f'arith::execute_native_dpp_carry<{reverse}>' in body
            assert 'wf.set_vcc_mask(result);' in body
        if migrated:
            assert 'apply_dpp(' not in body and 'apply_dpp8(' not in body
            assert 'dpp_old_vcc_' not in body
            continue
        if clears_masked:
            assert 'dpp_old_vcc_' not in body
            assert 'dpp_source_suppressed_result' not in body
        else:
            assert 'uint64_t dpp_old_exec_ = wf.exec();' in body
            assert 'uint64_t dpp_old_vcc_ = wf.vcc();' in body
            assert 'dpp_source_write_mask_ = dpp_plan_.source_write_mask;' in body
            merge_start = body.index(carry_rule)
            merge_end = body.index('wf.set_vcc_mask(final_result);', merge_start)
            merge = body[merge_start:merge_end]
            assert 'dpp_old_vcc_, dpp_old_exec_, dpp_source_write_mask_' in merge
            assert 'row_bank' not in merge
        assert 'ScopedVgprWriteMask' in body
        assert 'commit_result' in body


def test_generated_rdna4_rejects_opcode_illegal_dpp(
    amdgpu_generated_root: Path,
):
    rdna4 = amdgpu_generated_root / 'rdna4'
    cases = (
        ('vop1.cpp', 'VCvtF64I32Vop1', 'does not support DPP'),
        ('vop3.cpp', 'VMulLoU32Vop3', 'does not support DPP'),
        ('vopc.cpp', 'VCmpEqF64Vopc', 'does not support DPP'),
        ('vop3p.cpp', 'VPkAddU16Vop3p', 'does not support DPP'),
    )
    for filename, class_name, reason in cases:
        source = (rdna4 / filename).read_text()
        constructor = _generated_constructor_body(source, class_name)
        decode_body = _generated_decode_body(source, class_name)
        assert reason in decode_body, class_name
        assert 'emit_error.emit()' in decode_body, class_name
        assert 'util::InvalidInst' not in constructor, class_name

    vop1 = (rdna4 / 'vop1.cpp').read_text()
    v_nop_decode = _generated_decode_body(vop1, 'VNopVop1')
    assert 'does not support DPP' not in v_nop_decode

    fma_mix = (rdna4 / 'vop3p.cpp').read_text()
    legal_constructor = _generated_constructor_body(fma_mix, 'VFmaMixF32Vop3p')
    legal_decode = _generated_decode_body(fma_mix, 'VFmaMixF32Vop3p')
    assert 'Vop3pVopDpp16MachineInst' in legal_constructor
    assert 'does not support DPP' not in legal_constructor
    assert 'dpp_ctrl_is_valid(dp->dpp_ctrl, false, false, true)' in legal_decode
    assert 'reserved DPP control' in legal_decode


@pytest.mark.parametrize('arch', ['rdna4', 'gfx1250'])
def test_generated_modern_rdna_allows_independent_dpp_opsel(
    amdgpu_generated_root: Path,
    arch: str,
):
    arch_root = amdgpu_generated_root / _generated_dir_name(arch)
    vop3_filename = 'vop3_alu.cpp' if arch == 'gfx1250' else 'vop3.cpp'
    vop3 = (
        _generated_split_model_source(arch_root, 'vop3_alu')
        if arch == 'gfx1250'
        else (arch_root / vop3_filename).read_text()
    )
    vop3_decode = _generated_decode_body(vop3, 'VAddF16Vop3')
    assert 'DPP requires matching OPSEL halves' not in vop3_decode

    vop3p = (arch_root / 'vop3p.cpp').read_text()
    vop3p_decode = _generated_decode_body(vop3p, 'VFmaMixF32Vop3p')
    assert 'DPP requires low/low and high/high OPSEL' not in vop3p_decode


@pytest.mark.parametrize(
    ('arch', 'profile_type'),
    [
        ('cdna1', Cdna1Profile),
        ('cdna2', Cdna2Profile),
        ('cdna3', CdnaProfile),
        ('cdna4', CdnaProfile),
        ('rdna1', Rdna1Profile),
        ('rdna2', Rdna2Profile),
        ('rdna3', Rdna3Profile),
        ('rdna3_5', Rdna3_5Profile),
        ('rdna4', Rdna4Profile),
        ('gfx1250', Cdna5Profile),
    ],
)
def test_all_generated_valu_models_match_dpp_profile_rules(
    amdgpu_generated_root: Path, arch: str, profile_type
):
    arch_name = _generated_dir_name(arch)
    isa_xml = _mrisa_dir() / f'amdgpu_isa_{arch_name}.xml'
    if not isa_xml.is_file():
        pytest.skip('Semantics XML not available')

    spec = Parser(str(isa_xml), profile_type()).parse()
    generator = CodeGenerator(spec, '', derive_all_semantics(spec))
    arch_root = amdgpu_generated_root / arch_name
    model_source = '\n'.join(
        path.read_text()
        for path in sorted(arch_root.glob('*.cpp'))
        if '_exec' not in path.stem
    )
    constructors = {}
    for match in re.finditer(
        r'^(\w+)::\1\(const MachineInst \*inst', model_source, re.MULTILINE
    ):
        end = model_source.find('\n\n', match.start())
        constructors[match.group(1)] = model_source[match.start() : end]

    checked = 0
    for encoding in spec.inst_encodings:
        for inst in encoding.insts:
            dpp_encoding = (
                spec.profile.derive_parent_enc_name(inst.enc_name)
                if inst.is_implied_literal_enc
                else inst.enc_name
            )
            dpp16_struct, dpp8_struct = generator._vop_dpp_struct_names(dpp_encoding)
            if dpp16_struct is None and dpp8_struct is None:
                continue
            if not generator._supports_dpp_for_encoding(dpp_encoding):
                continue
            rule = generator._dpp_opcode_rule(inst, dpp_encoding)
            supports_dpp16 = bool(
                dpp16_struct is not None
                and generator._instruction_supports_dpp(inst, dpp_encoding)
            )
            supports_dpp8 = bool(
                dpp8_struct is not None
                and generator._instruction_supports_dpp8(inst, dpp_encoding)
            )
            constructor = _with_shared_binding(
                model_source, constructors[inst.fmt_name]
            )
            decode_body = _generated_decode_body(model_source, inst.fmt_name)

            if inst.is_implied_literal_enc:
                # Implied-literal/source-extension decoding is owned by the
                # general decoder-validation work, not DPP execution semantics.
                continue

            src0 = next(
                (
                    op
                    for op in inst.operands
                    if op.is_input and not op.fieldless and op.name == 'src0'
                ),
                None,
            )
            has_src0 = src0 is not None
            if not has_src0:
                assert 'does not support DPP' not in decode_body, inst.fmt_name
                continue

            if rule is DppOpcodeRule.FORBID:
                assert 'does not support DPP' in decode_body, inst.fmt_name
                assert 'does not support DPP' not in constructor, inst.fmt_name
                checked += 1
                continue

            if not supports_dpp16 and not supports_dpp8:
                if dpp16_struct is not None:
                    assert (
                        f'reinterpret_cast<const {dpp16_struct}' not in constructor
                    ), inst.fmt_name
                if dpp8_struct is not None:
                    assert (
                        f'reinterpret_cast<const {dpp8_struct}' not in constructor
                    ), inst.fmt_name
                checked += 1
                continue

            packed_dpp_source = generator._operand_uses_packed_16bit_source(
                dpp_encoding, src0
            )
            if packed_dpp_source and supports_dpp16:
                assert 'static_cast<unsigned short>(dp->vsrc0)' in constructor
            if packed_dpp_source and supports_dpp8:
                assert 'static_cast<unsigned short>(dp8->vsrc0)' in constructor

            if rule is DppOpcodeRule.ROW_SELECT_ONLY:
                assert 'only DPP row-select controls' in decode_body, inst.fmt_name
                assert 'ROW_SELECT_BASE' in decode_body, inst.fmt_name
                assert 'ROW_SELECT_MAX' in decode_body, inst.fmt_name
                if dpp8_struct is not None:
                    assert (
                        f'reinterpret_cast<const {dpp8_struct}' not in constructor
                    ), inst.fmt_name
            else:
                if supports_dpp16:
                    assert (
                        f'reinterpret_cast<const {dpp16_struct}' in constructor
                    ), inst.fmt_name
                    capabilities = ', '.join(
                        'true' if supported else 'false'
                        for supported in (
                            generator.isa_spec.profile.dpp_supports_wave_controls,
                            generator.isa_spec.profile.dpp_supports_row_broadcast_controls,
                            generator.isa_spec.profile.dpp_supports_row_xmask,
                        )
                    )
                    assert (
                        f'dpp_ctrl_is_valid(dp->dpp_ctrl, {capabilities})'
                        in decode_body
                    ), inst.fmt_name
                if supports_dpp8:
                    assert (
                        f'reinterpret_cast<const {dpp8_struct}' in constructor
                    ), inst.fmt_name
            checked += 1

    assert checked > 100


def test_generated_gfx1250_limits_64bit_dpp_to_row_select(
    amdgpu_generated_root: Path,
):
    model_source = _generated_split_model_source(
        amdgpu_generated_root / _generated_dir_name('gfx1250'), 'vop3_alu'
    )
    decode_body = _generated_decode_body(model_source, 'VAddF64Vop3')
    assert 'only DPP row-select controls' in decode_body
    assert 'amdgpu::dpp::ROW_SELECT_BASE' in decode_body
    assert 'amdgpu::dpp::ROW_SELECT_MAX' in decode_body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
def test_generated_cdna_64bit_input_dpp_is_row_only(
    amdgpu_generated_root: Path, arch: str
):
    model_source = (amdgpu_generated_root / arch / 'vop1.cpp').read_text()
    decode_body = _generated_decode_body(model_source, 'VMovB64Vop1')
    assert 'only DPP row-select controls' in decode_body
    assert 'amdgpu::dpp::ROW_SELECT_BASE' in decode_body
    assert 'amdgpu::dpp::ROW_SELECT_MAX' in decode_body


def test_shared_execute_preflight_excludes_arch_specific_fp8_calls():
    specs = _parse_cdna_specs('cdna3', 'cdna4')
    plan = CrossIsaAnalyzer().analyze(specs)
    variants = _collect_shared_execute_body_variants(specs, plan)
    # rj-arith calls stay ISA-local before shared-body comparison. The generated
    # output test below checks that each architecture calls its own format API.
    for mnemonic in ('v_cvt_f32_fp8', 'v_cvt_f32_bf8'):
        for encoding in ('ENC_VOP1', 'ENC_VOP3'):
            assert (mnemonic, encoding) not in variants


def test_multi_isa_regen_keeps_divergent_fp8_cvt_bodies_isa_local(tmp_path):
    args = SimpleNamespace(
        isafiles=[
            f'cdna3:{_mrisa_dir() / "amdgpu_isa_cdna3.xml"}',
            f'cdna4:{_mrisa_dir() / "amdgpu_isa_cdna4.xml"}',
        ],
        gen_isas=True,
        gen_dbt=False,
        isa_output=str(tmp_path),
        dbt_output=None,
    )

    _run(args)

    shared = (tmp_path / 'shared' / 'execute_shared.h').read_text()
    cdna3_vop1 = (tmp_path / 'cdna3' / 'vop1_exec.cpp').read_text()
    cdna4_vop1 = (tmp_path / 'cdna4' / 'vop1_exec.cpp').read_text()

    assert 'inline void execute_v_cvt_f32_fp8_vop1' not in shared
    assert 'inline void execute_v_cvt_f32_bf8_vop1' not in shared
    assert_not_routes_symbol(shared, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx942')

    cdna3_fp8_body = _generated_method_body(
        cdna3_vop1, 'VCvtF32Fp8Vop1', 'VCvtF32Bf8Vop1'
    )
    cdna4_fp8_body = _generated_method_body(
        cdna4_vop1, 'VCvtF32Fp8Vop1', 'VCvtF32Bf8Vop1'
    )

    assert_routes_symbol(cdna3_fp8_body, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx942')
    assert_routes_symbol(cdna4_fp8_body, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx950')
    assert_not_routes_symbol(
        cdna4_fp8_body, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx942'
    )
    assert 'amdgpu::execute_v_cvt_f32_fp8_vop1' not in cdna3_fp8_body
    assert 'amdgpu::execute_v_cvt_f32_fp8_vop1' not in cdna4_fp8_body


def test_cdna3_generated_cvt_and_mfma_use_same_fnuz_format(
    amdgpu_generated_root: Path,
):
    cdna3_vop1 = (amdgpu_generated_root / 'cdna3' / 'vop1_exec.cpp').read_text()
    cdna3_vop3 = (amdgpu_generated_root / 'cdna3' / 'vop3_exec.cpp').read_text()
    cdna3_vop3p = (amdgpu_generated_root / 'cdna3' / 'vop3p_exec.cpp').read_text()

    assert_routes_symbol(cdna3_vop1, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx942')
    assert_routes_symbol(cdna3_vop1, 'rj_internal_arith_v_cvt_f32_bf8_w64_gfx942')
    assert_routes_symbol(cdna3_vop3, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx942')
    assert_routes_symbol(cdna3_vop3, 'rj_internal_arith_v_cvt_f32_bf8_w64_gfx942')
    assert_routes_symbol(cdna3_vop3, 'rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx942')
    assert_routes_symbol(cdna3_vop3, 'rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx942')
    assert_routes_symbol(cdna3_vop3, 'rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx942')
    assert_routes_symbol(cdna3_vop3, 'rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx942')
    assert 'rj_internal_arith_v_smfmac_f32_16x16x64_fp8_bf8_w64,' in cdna3_vop3p
    assert 'rj_internal_arith_v_smfmac_f32_16x16x64_bf8_fp8_w64,' in cdna3_vop3p


def test_cdna4_generated_cvt_keeps_ocp_format(
    amdgpu_generated_root: Path,
    execute_shared_path: Path,
):
    shared = execute_shared_path.read_text()
    cdna4_vop1 = (amdgpu_generated_root / 'cdna4' / 'vop1_exec.cpp').read_text()
    cdna4_vop3 = (amdgpu_generated_root / 'cdna4' / 'vop3_exec.cpp').read_text()

    assert 'inline void execute_v_cvt_f32_fp8_vop1' not in shared
    assert 'inline void execute_v_cvt_f32_bf8_vop1' not in shared
    assert 'inline void execute_v_cvt_f32_fp8_vop3' not in shared
    assert 'inline void execute_v_cvt_f32_bf8_vop3' not in shared
    # CDNA4 selects sign-preserving OCP widening rather than gfx942 FNUZ.
    assert_routes_symbol(cdna4_vop1, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx950')
    assert_routes_symbol(cdna4_vop1, 'rj_internal_arith_v_cvt_f32_bf8_w64_gfx950')
    assert_routes_symbol(cdna4_vop3, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx950')
    assert_routes_symbol(cdna4_vop3, 'rj_internal_arith_v_cvt_f32_bf8_w64_gfx950')
    assert_routes_symbol(cdna4_vop3, 'rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx950')
    assert_routes_symbol(cdna4_vop3, 'rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx950')
    assert_routes_symbol(cdna4_vop3, 'rj_internal_arith_v_cvt_sr_fp8_f32_w64_gfx950')
    assert_routes_symbol(cdna4_vop3, 'rj_internal_arith_v_cvt_sr_bf8_f32_w64_gfx950')
    assert 'amdgpu::conversion::decode_fp8' not in cdna4_vop1 + cdna4_vop3
    assert 'amdgpu::conversion_to_fp8' not in cdna4_vop3
    assert_not_routes_symbol(shared, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx942')
    assert_not_routes_symbol(cdna4_vop1, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx942')
    assert_not_routes_symbol(cdna4_vop3, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx942')
    assert_not_routes_symbol(
        cdna4_vop3, 'rj_internal_arith_v_cvt_pk_fp8_f32_w64_gfx942'
    )
    assert_not_routes_symbol(
        cdna4_vop3, 'rj_internal_arith_v_cvt_pk_bf8_f32_w64_gfx942'
    )


def test_generated_pseudo_scalar_users_include_dependency(
    amdgpu_generated_root: Path,
):
    for source in amdgpu_generated_root.glob('*/*_exec*.cpp'):
        text = source.read_text()
        include = '#include "rocjitsu/isa/arch/amdgpu/shared/pseudo_scalar.h"'
        assert (include in text) == ('pseudo_scalar::' in text), source
        if 'amdgpu::arith::execute_pseudo_scalar(' in text:
            assert '#include "rj_arith/detail/rj_arith_scalar.h"' in text, source


def test_generated_vop3_dot2_true16_uses_rj_arith_true16_adapter(
    rdna4_generated_root: Path,
):
    vop3 = (rdna4_generated_root / 'vop3_exec.cpp').read_text()
    body = ' '.join(
        _generated_method_body(vop3, 'VDot2F16F16Vop3', 'VDot2Bf16Bf16Vop3').split()
    )
    assert 'const uint32_t opsel = amdgpu::vop3_opsel(inst_);' in body
    assert 'pk16_src_needs_narrowing(inst_.src0, src0.size_bits())' in body
    assert 'pk16_src_needs_narrowing(inst_.src1, src1.size_bits())' in body
    assert 'dot2_src_needs_half_replication(inst_.src0)' in body
    assert 'dot2_src_needs_half_replication(inst_.src2) ? 4u : 0u' in body
    assert '((opsel & 4) ? RJ_INTERNAL_ARITH_ALU_HIGH_C : 0u)' in body
    assert '((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u)' in body
    assert (
        'RJ_INTERNAL_ARITH_ALU_HIGH_A' not in body
        and 'RJ_INTERNAL_ARITH_ALU_HIGH_B' not in body
    )
    assert 'arith::execute_dot2_f16(wf,' in body
    assert_routes_to(body, 'rj_internal_arith_v_dot2_f16_f16', '_gfx12')
    assert 'modifiers, vdst, src0, src1, src2' in body
    assert 'throw util::UnimplementedInst' not in body


def test_generated_rdna4_vop3_cvt_f32_f16_applies_true16_source_modifiers(
    rdna4_generated_root: Path,
):
    vop3 = (rdna4_generated_root / 'vop3_exec.cpp').read_text()
    for method in ('execute_impl', 'execute_modifier_impl'):
        body = ' '.join(
            _generated_function_body(vop3, f'void VCvtF32F16Vop3::{method}').split()
        )
        assert 'const uint32_t opsel = amdgpu::vop3_opsel(inst_);' in body
        assert '((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u)' in body
        assert '((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u)' in body
        assert '((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)' in body
        assert 'RJ_INTERNAL_ARITH_ALU_HIGH_D' not in body
        assert (
            'const uint8_t source_bytes = (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A) ? 0xC : 0x3;'
            in body
        )
        assert 'const uint8_t destination_bytes = 0xF;' in body
        assert_routes_to(body, 'rj_internal_arith_v_cvt_f32_f16', '_gfx12')
        helper = (
            'execute_dpp_conversion'
            if method == 'execute_modifier_impl'
            else 'execute_float_conversion'
        )
        assert helper in body
        assert 'wf.fp_denorm_mode_f16_f64() & 1' in body
        assert 'RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS' in body
        assert 'wf.ieee_mode()' in body and 'RJ_INTERNAL_ARITH_FP_IEEE_MODE' in body
        assert 'source_bytes, destination_bytes' in body


def test_gfx1250_swmmac_rejects_disputed_index_bit():
    inst = Instruction(
        'V_SWMMAC_I32_16X16X128_IU8',
        'ENC_VOP3P',
        0,
        [
            Operand('vdst', 256, 'OPR_VGPR', True, True, False, False, 0),
            Operand('src0', 256, 'OPR_SRC_VGPR', True, False, False, False, 1),
            Operand('src1', 256, 'OPR_SRC_VGPR', True, False, False, False, 2),
            Operand('src2', 256, 'OPR_SRC_VGPR', True, False, False, False, 3),
        ],
    )

    body = gen_mfma(inst, ['vdst'], ['src0', 'src1', 'src2'], 'cdna5')

    assert 'amdgpu::arith::exec_sparse_matrix<8, 16, 8, 2, 32>' in body
    assert 'dst, src0_base, src1_base, index_base);' in body
    # Reject the disputed low bit while accepting the remaining reuse hints.
    assert 'index_key' not in body
    assert '(inst_.opsel & 1u) ? RJ_INTERNAL_ARITH_SWMMAC_INDEX_KEY_1 : 0' in body
    assert body.index('UnsupportedOperandValue') < body.index('exec_sparse_matrix<')


@pytest.mark.parametrize('result_type', ['F32', 'F16'])
@pytest.mark.parametrize('input_type', ['FP8_FP8', 'FP8_BF8', 'BF8_FP8', 'BF8_BF8'])
def test_gfx1250_float_swmmac_uses_32_index_entries_for_k128(result_type, input_type):
    inst = Instruction(
        f'V_SWMMAC_{result_type}_16X16X128_{input_type}', 'ENC_VOP3P', 0, []
    )
    body = _gen_mfma(inst, 'cdna5')
    outputs = 8 if result_type == 'F32' else 4
    assert f'exec_sparse_matrix<8, 16, {outputs}, 2, 32, {outputs}>' in body
    assert_routes_symbol(
        body,
        f'rj_internal_arith_v_swmmac_{result_type.lower()}_16x16x128_{input_type.lower()}_w32',
    )
    assert 'index_key' not in body
    assert '(inst_.opsel & 1u) ? RJ_INTERNAL_ARITH_SWMMAC_INDEX_KEY_1 : 0' in body
    assert body.index('UnsupportedOperandValue') < body.index('exec_sparse_matrix<')


def test_rdna4_swmmac_uses_src2_as_sparse_index_vgpr():
    inst = Instruction(
        'V_SWMMAC_F32_16X16X32_FP8_FP8',
        'ENC_VOP3P',
        0,
        [
            Operand('vdst', 256, 'OPR_VGPR', True, True, False, False, 0),
            Operand('src0', 64, 'OPR_SRC_VGPR', True, False, False, False, 1),
            Operand('src1', 128, 'OPR_SRC_VGPR', True, False, False, False, 2),
            Operand('src2', 32, 'OPR_SRC_VGPR', True, False, False, False, 3),
        ],
    )

    body = _gen_mfma(inst, 'rdna4')

    assert 'uint32_t dst = vb + vdst.encoding_value_;' in body
    assert 'const_acc' not in body
    assert 'uint32_t s2' not in body
    assert 'uint32_t index_base = amdgpu::src_base(vb, src2.encoding_value_);' in body
    assert 'index_key = inst_.opsel & (lanes == 32 ? 1u : 3u);' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_swmmac_f32_16x16x32_fp8_fp8_w32')
    assert 'flags, modifiers, dst, src0_base, src1_base, index_base,' in body
    assert 'resolve_acc' not in body


def test_gfx1250_generated_fp8_vop3_byte_select_uses_local_inst_member(
    execute_shared_path: Path,
    gfx1250_generated_root: Path,
):
    execute_shared = execute_shared_path.read_text()

    assert 'inline void execute_v_cvt_f32_fp8_vop3' not in execute_shared

    gfx1250_vop3_cvt = (gfx1250_generated_root / 'vop3_exec_cvt.cpp').read_text()
    assert 'RegisterAccess(wf.cu())' not in gfx1250_vop3_cvt

    body = _generated_method_body(gfx1250_vop3_cvt, 'VCvtF32Fp8Vop3', 'VCvtF32Bf8Vop3')

    assert 'amdgpu::vop3_opsel(inst_)' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_cvt_f32_fp8_w64_gfx1250')
    assert 'inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u' in body
    assert 'execute_unary32' in body

    body = _generated_method_body(gfx1250_vop3_cvt, 'VCvtF16Fp8Vop3', 'VCvtF16Bf8Vop3')
    assert 'const unsigned selector = amdgpu::vop3_opsel(inst_);' in body
    assert '((selector & 1) << 1) | ((selector & 2) >> 1)' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_cvt_f16_fp8_w64')
    assert 'inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u' in body
    assert 'source_bytes, (selector & 8) ? 0xC : 0x3' in body


def test_gfx1250_generated_operand_rejects_reserved_scalar_source_selectors(
    gfx1250_generated_root: Path,
):
    operand = (gfx1250_generated_root / 'operand.cpp').read_text()

    assert 'case OperandType::OPR_SSRC:' in operand
    assert '(encoding_value >= 209 && encoding_value <= 229)' not in operand
    assert 'EncodingError::InvalidScalarSourceSelector' in operand


def test_generated_execute_shared_calls_have_definitions(
    amdgpu_root: Path, amdgpu_generated_root: Path
):
    import re

    definitions = set()
    for shared_root in (
        amdgpu_root / 'shared',
        amdgpu_generated_root / 'shared',
    ):
        for path in shared_root.glob('*.h'):
            definitions.update(
                re.findall(
                    r'(?:inline\s+)?(?:void|util::Result)\s+'
                    r'(execute_[A-Za-z0-9_]+)\s*\(',
                    path.read_text(),
                )
            )

    missing = []
    for path in sorted(amdgpu_generated_root.rglob('*.cpp')):
        if 'shared' in path.parts:
            continue
        for call in re.findall(
            r'amdgpu::(execute_[A-Za-z0-9_]+)\s*\(',
            path.read_text(),
        ):
            if call not in definitions:
                missing.append(
                    (path.relative_to(amdgpu_generated_root).as_posix(), call)
                )

    assert not missing


def test_gfx1250_helper_blocks_emit_scaled_wmma_table_decoder(
    gfx1250_generated_root: Path,
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
        inst_encodings=[
            SimpleNamespace(
                enc_name='ENC_VOP3P',
                ucode_fields=[SimpleNamespace(bit_offset=14, name='opsel_hi_2')],
            )
        ],
    )

    assert codegen._supports_cdna5_scaled_wmma_vop3px2()
    assert 'VWmmaScaleF32Vop3px2' in (codegen._emit_cdna5_scaled_wmma_vop3px2_class())
    impls = codegen._emit_cdna5_scaled_wmma_vop3px2_impls()
    model_impl = ' '.join(impls.model[0].split())
    assert (
        'reinterpret_cast<const OpEncoding *>(inst + 2), '
        'selected_exec_fn(InstructionExecutionId::VWmmaScaleF32Vop3px2), '
        'Vop3p::ExtensionDecodePolicy::Skip),'
    ) in model_impl
    assert model_impl.count('cdna5_scale_operand_size_bits( inst,') == 2

    helper_model = ' '.join(codegen._emit_cdna5_matrix_fmt_helpers().model[0].split())
    assert (
        'int cdna5_scale_operand_size_bits(const MachineInst *inst, uint32_t selector)'
        in helper_model
    )
    assert (
        'return cdna5_scaled_wmma_is_scale16(inst) && is_vgpr ? 64 : 32;'
        in helper_model
    )

    helpers = codegen._emit_cdna5_scaled_wmma_vop3px2_decoder_helpers()
    assert 'isVop3pOp' in helpers
    assert 'isGfx1250WmmaScaleSource' in helpers
    assert 'isGfx1250WmmaScaleFormatPairLegal' in helpers
    assert 'isGfx1250WmmaScalePairValid' in helpers
    assert 'matrix->opsel_hi_2' in helpers
    assert 'matrix->pad_14' not in helpers
    assert 'isWmmaScaleF32Vop3px2' not in helpers

    execution_impl = impls.execution[0]
    assert '0x7f7f7f7f7f7f7f7full' in execution_impl
    assert 'byte * 0x0101010101010101ull' in execution_impl
    assert 'scale0_inline_zero ? 0 : matrix_a_scale_fmt' in execution_impl

    decoder = (gfx1250_generated_root / 'decoder.cpp').read_text()
    decode_body = re.split(
        r'DecodeResult DecoderImpl::decode\(const MachineInst \*opcode,\s+'
        r'const DecodeErrorEmitter &emit_error\) \{',
        decoder,
        maxsplit=1,
    )[1].split('DecodeResult DecoderImpl::decodeInvalid', 1)[0]
    assert 'isWmmaScaleF32Vop3px2' not in decode_body
    assert (
        _decode_targets(gfx1250_generated_root, 'sub_decode_vop3p').count(
            '&DecoderImpl::decodeVWmmaScaleF32Vop3px2'
        )
        == 2
    )
    assert 'if (!isVop3pOp(opcode[2], 0x33)' in decoder
    assert 'if (!isGfx1250WmmaScalePairValid(opcode))' in decoder


def test_generated_decoders_publish_instruction_lookahead_bounds(
    amdgpu_generated_root: Path,
) -> None:
    expected_bounds = {
        'cdna1': 2,
        'cdna2': 2,
        'cdna3': 2,
        'cdna4': 4,
        'cdna5': 4,
        'rdna1': 5,
        'rdna2': 5,
        'rdna3': 3,
        'rdna3_5': 3,
        'rdna4': 3,
    }
    emitted_bounds = {}
    for decoder_path in amdgpu_generated_root.glob('*/decoder.h'):
        match = re.search(r'kMaxInstructionWords\s*=\s*(\d+)', decoder_path.read_text())
        assert match is not None, decoder_path
        emitted_bounds[decoder_path.parent.name] = int(match.group(1))

    assert emitted_bounds == expected_bounds


@pytest.mark.parametrize(
    ('arch_name', 'profile_type', 'expected_bound'),
    [
        ('cdna1', Cdna1Profile, 2),
        ('cdna2', Cdna2Profile, 2),
        ('cdna3', CdnaProfile, 2),
        ('cdna4', Cdna4Profile, 4),
        ('cdna5', Cdna5Profile, 4),
        ('rdna1', Rdna1Profile, 5),
        ('rdna2', Rdna2Profile, 5),
        ('rdna3', Rdna3Profile, 3),
        ('rdna3_5', Rdna3_5Profile, 3),
        ('rdna4', Rdna4Profile, 3),
    ],
)
def test_instruction_lookahead_bound_is_derived_from_isa(
    arch_name: str, profile_type, expected_bound: int
) -> None:
    isa_xml = _mrisa_dir() / f'amdgpu_isa_{arch_name}.xml'
    if not isa_xml.is_file():
        pytest.skip(f'{arch_name} MR ISA XML not available')
    spec = Parser(str(isa_xml), profile_type()).parse()
    generator = CodeGenerator(spec, '', derive_all_semantics(spec))
    assert generator._max_instruction_word_count() == expected_bound


def test_instruction_lookahead_derivation_covers_each_width_source() -> None:
    def generator_for(
        *,
        bit_count: int = 32,
        conditions=(),
        implied_words=(),
        size_overrides=None,
        has_vopd: bool = False,
        arch_name: str = 'synthetic',
        scaled_wmma: bool = False,
        compound_mfma: bool = False,
        owns_dpp_extension: bool = False,
    ) -> CodeGenerator:
        instruction = SimpleNamespace(
            name='SYNTHETIC',
            enc_name='SYNTHETIC_INST',
            is_implied_literal_enc=False,
        )
        implied = dict(implied_words)
        encoding = SimpleNamespace(
            enc_name='SYNTHETIC_ENC',
            bit_cnt=bit_count,
            insts=[instruction],
            enc_conds=list(conditions),
            has_implied_literal_ops=bool(implied),
            implied_literal_ops=implied,
        )
        profile = SimpleNamespace(
            inst_size_overrides=size_overrides or {},
            has_vopd=has_vopd,
            generate_scaled_wmma_vop3px2=scaled_wmma,
            mfma_scale_vop3px2_specs=(
                (SimpleNamespace(dense_name='SYNTHETIC'),) if compound_mfma else ()
            ),
        )
        generator = object.__new__(CodeGenerator)
        generator.isa_spec = SimpleNamespace(
            arch_name=arch_name,
            profile=profile,
            inst_encodings=[encoding],
        )
        generator._vop_dpp_struct_names = lambda _name: (
            ('SyntheticDppMachineInst', None) if owns_dpp_extension else (None, None)
        )
        return generator

    assert generator_for(bit_count=96)._max_instruction_word_count() == 3
    assert generator_for(owns_dpp_extension=True)._max_instruction_word_count() == 2
    assert (
        generator_for(
            conditions=(('default_encoding', 'inst.op == 0'),)
        )._max_instruction_word_count()
        == 2
    )
    assert (
        generator_for(
            conditions=(('has_literal', 'inst.src0 == 255'),)
        )._max_instruction_word_count()
        == 2
    )
    assert (
        generator_for(conditions=(('has_lit64', 'true'),))._max_instruction_word_count()
        == 3
    )
    assert generator_for(implied_words=((1, 3),))._max_instruction_word_count() == 4
    assert (
        generator_for(size_overrides={'SYNTHETIC': 20})._max_instruction_word_count()
        == 5
    )
    assert generator_for(has_vopd=True)._max_instruction_word_count() == 3
    assert generator_for(arch_name='cdna4')._max_instruction_word_count() == 1
    assert generator_for(compound_mfma=True)._max_instruction_word_count() == 4
    assert (
        generator_for(arch_name='cdna5', scaled_wmma=True)._max_instruction_word_count()
        == 4
    )


@pytest.mark.parametrize(
    ('arch_name', 'expected_vopd_indices'),
    [
        ('rdna3', set(range(0x190, 0x198))),
        ('rdna3_5', set(range(0x190, 0x198))),
        ('rdna4', set(range(0x190, 0x198))),
        ('cdna5', set(range(0x190, 0x198)) | set(range(0x19E, 0x1A0))),
    ],
)
def test_vopd_dispatch_uses_primary_decode_table(
    amdgpu_generated_root: Path,
    arch_name: str,
    expected_vopd_indices: set[int],
):
    arch_root = amdgpu_generated_root / _generated_dir_name(arch_name)
    decoder = (arch_root / 'decoder.cpp').read_text()
    decode_body = re.split(
        r'DecodeResult DecoderImpl::decode\(const MachineInst \*opcode,\s+'
        r'const DecodeErrorEmitter &emit_error\) \{',
        decoder,
        maxsplit=1,
    )[1].split('DecodeResult DecoderImpl::decodeInvalid', 1)[0]

    assert 'Vopd::is_vopd' not in decode_body
    primary_entries = _decode_targets(arch_root, 'primary_decode_table')
    assert len(primary_entries) == 512
    actual_vopd_indices = {
        index
        for index, entry in enumerate(primary_entries)
        if entry == '&DecoderImpl::decodeVopd'
    }
    assert actual_vopd_indices == expected_vopd_indices
    assert re.search(
        r'DecoderImpl::decodeVopd\(const MachineInst \*opcode,\s+'
        r'const DecodeErrorEmitter &emit_error\)',
        decoder,
    )
    assert 'Result validation = Vopd::validate_encoding(opcode, emit_error);' in decoder
    assert 'is_vopd' not in (arch_root / 'vopd.h').read_text()
    assert 'is_vopd' not in (arch_root / 'vopd.cpp').read_text()


def test_decoder_header_keeps_dispatch_details_private(
    amdgpu_generated_root: Path,
):
    for arch_name in (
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
    ):
        arch_root = amdgpu_generated_root / _generated_dir_name(arch_name)
        decoder_header = (arch_root / 'decoder.h').read_text()
        assert 'DecodeFactory' not in decoder_header
        assert 'decodeInvalid' not in decoder_header
        assert 'primary_decode_table' not in decoder_header
        assert decoder_header.count('static DecodeResult decode(') == 1


def test_gfx1250_scaled_wmma_skips_vop3p_extension_decode(
    gfx1250_generated_root: Path,
):
    encodings_h = (gfx1250_generated_root / 'encodings.h').read_text()
    encodings_cpp = (gfx1250_generated_root / 'encodings.cpp').read_text()
    decoder_cpp = (gfx1250_generated_root / 'decoder.cpp').read_text()
    vop3p_cpp = ' '.join((gfx1250_generated_root / 'vop3p.cpp').read_text().split())

    assert 'enum class ExtensionDecodePolicy { Decode, Skip };' in encodings_h
    assert 'int num_encoded_sources = 3' in encodings_h
    assert (
        'ExtensionDecodePolicy extension_policy = ExtensionDecodePolicy::Decode'
        in encodings_h
    )

    constructor = _generated_constructor_body(encodings_cpp, 'Vop3p')
    guard = 'if (extension_policy == ExtensionDecodePolicy::Decode) {'
    guarded_suffix = constructor.split(guard, 1)[1]
    guarded_body, constructor_suffix = guarded_suffix.rsplit('\n  }\n}', 1)
    assert not constructor_suffix.strip()
    for extension_step in (
        'has_encoded_literal32()',
        'has_encoded_dpp()',
        'has_encoded_dpp8()',
        'std::memcpy(raw_words_.data(), inst, size_)',
        'raw_encoding_ = raw_words_.data()',
    ):
        assert extension_step in guarded_body

    validation_start = encodings_h.index('class Vop3p ')
    validation = encodings_h[
        validation_start : encodings_h.index('\n};', validation_start)
    ]
    assert 'emit_error.emit() << "Vop3p does not support Literal64"' in validation

    assert (
        'selected_exec_fn(InstructionExecutionId::VWmmaScaleF32Vop3px2), '
        'Vop3p::ExtensionDecodePolicy::Skip)'
    ) in vop3p_cpp
    assert 'scale->src2 == 0x080u || scale->src2 == 0x100u' in decoder_cpp
    assert '!fixed_src2_valid' in decoder_cpp
    assert '(scale->opsel & 0x2u) != 0u' in decoder_cpp
    assert '(scale->opsel_hi & 0x2u) != 0u' in decoder_cpp
    assert '(matrix->neg_hi & 0x3u) != 0u' in decoder_cpp
    assert '(matrix->neg & 0x3u) != 0u' in decoder_cpp


@pytest.mark.parametrize(
    ('arch_name', 'profile'),
    [
        ('cdna1', Cdna1Profile()),
        ('cdna2', Cdna2Profile()),
        ('cdna3', CdnaProfile()),
        ('cdna4', Cdna4Profile()),
        ('rdna1', Rdna1Profile()),
        ('rdna2', Rdna2Profile()),
        ('rdna3', Rdna3Profile()),
        ('rdna3_5', Rdna3_5Profile()),
        ('rdna4', Rdna4Profile()),
    ],
)
def test_mode_status_hwreg_semantics_call_central_vm_helpers(arch_name, profile):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name=arch_name,
        profile=profile,
        inst_encodings=[],
        encoding_map={},
    )
    getreg_inst = Instruction(
        'S_GETREG_B32',
        'ENC_SOPK',
        17,
        [
            Operand('sdst', 32, 'OPR_SDST', False, True, False, True, 1),
            Operand('simm16', 16, 'OPR_HWREG', True, False, False, True, 2),
        ],
    )
    setreg_inst = Instruction(
        'S_SETREG_B32',
        'ENC_SOPK',
        18,
        [
            Operand('simm16', 16, 'OPR_HWREG', False, True, False, True, 1),
            Operand('sdst', 32, 'OPR_SDST', True, False, False, True, 2),
        ],
    )
    setreg_imm_inst = Instruction(
        'S_SETREG_IMM32_B32',
        'SOPK_INST_LITERAL',
        20,
        [Operand('simm16', 16, 'OPR_HWREG', False, True, False, True, 1)],
        is_implied_literal_enc=True,
    )

    getreg = codegen._gen_execute_body(
        getreg_inst, InstructionSemantics('S_GETREG_B32', 'scalar_getreg')
    )
    setreg = codegen._gen_execute_body(
        setreg_inst, InstructionSemantics('S_SETREG_B32', 'scalar_setreg')
    )
    setreg_imm = codegen._gen_execute_body(
        setreg_imm_inst,
        InstructionSemantics('S_SETREG_IMM32_B32', 'scalar_setreg_imm'),
    )

    assert 'amdgpu::read_hwreg_field(wf, hwreg, reg_val)' in getreg
    assert 'amdgpu::write_hwreg_field(wf, hwreg, src)' in setreg
    assert 'amdgpu::write_hwreg_field(wf, hwreg, src)' in setreg_imm
    assert 'HwregWriteKind' not in setreg
    assert 'HwregWriteKind' not in setreg_imm
    assert 'wf.status_raw()' not in getreg
    assert 'wf.set_status_raw' not in setreg
    assert 'wf.set_status_raw' not in setreg_imm


def test_cdna5_setreg_codegen_marks_target_specific_write_kinds():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
        inst_encodings=[],
        encoding_map={},
    )
    setreg_inst = Instruction(
        'S_SETREG_B32',
        'ENC_SOPK',
        18,
        [
            Operand('simm16', 16, 'OPR_HWREG', False, True, False, True, 1),
            Operand('sdst', 32, 'OPR_SDST', True, False, False, True, 2),
        ],
    )
    setreg_imm_inst = Instruction(
        'S_SETREG_IMM32_B32',
        'SOPK_INST_LITERAL',
        20,
        [Operand('simm16', 16, 'OPR_HWREG', False, True, False, True, 1)],
        is_implied_literal_enc=True,
    )

    setreg = codegen._gen_execute_body(
        setreg_inst, InstructionSemantics('S_SETREG_B32', 'scalar_setreg')
    )
    setreg_imm = codegen._gen_execute_body(
        setreg_imm_inst,
        InstructionSemantics('S_SETREG_IMM32_B32', 'scalar_setreg_imm'),
    )

    assert (
        'amdgpu::write_hwreg_field(wf, hwreg, src, ' 'amdgpu::HwregWriteKind::Setreg)'
    ) in setreg
    assert (
        'amdgpu::write_hwreg_field(wf, hwreg, src, '
        'amdgpu::HwregWriteKind::SetregImm32)'
    ) in setreg_imm


def _hwreg_predefined_values(isa_name: str) -> dict[str, int]:
    root = elem_tree.parse(_mrisa_dir() / f'amdgpu_isa_{isa_name}.xml').getroot()
    for operand_type in root.iter('OperandType'):
        if operand_type.findtext('OperandTypeName') != 'OPR_HWREG':
            continue
        values: dict[str, int] = {}
        for predefined in operand_type.iter('PredefinedValue'):
            name = predefined.findtext('Name')
            value = predefined.findtext('Value')
            if name is not None and value is not None:
                values[name.lower()] = int(value)
        return values
    raise AssertionError(f'OPR_HWREG not found in {isa_name} XML')


def _normalized_hwreg_xml_values(isa_name: str) -> dict[int, str]:
    return {
        value: name.removeprefix('hw_reg_').upper()
        for name, value in _hwreg_predefined_values(isa_name).items()
    }


def _cpp_hwreg_table_values(source: str, table_name: str) -> dict[int, str]:
    start = source.index(f'constexpr HwregDescriptor {table_name}[] = {{')
    body = source[start : source.index('};', start)]
    return {
        int(match.group(1)): match.group(2)
        for match in re.finditer(r'\{\s*(\d+),\s*"([^"]+)"', body)
    }


@pytest.mark.parametrize(
    ('isa_name', 'table_name'),
    [
        ('cdna1', 'CDNA1_2_HWREGS'),
        ('cdna2', 'CDNA1_2_HWREGS'),
        ('cdna3', 'CDNA3_4_HWREGS'),
        ('cdna4', 'CDNA3_4_HWREGS'),
        ('rdna1', 'RDNA1_HWREGS'),
        ('rdna2', 'RDNA2_HWREGS'),
        ('rdna3', 'RDNA3_HWREGS'),
        ('rdna3_5', 'RDNA3_HWREGS'),
        ('rdna4', 'RDNA4_HWREGS'),
        ('cdna5', 'GFX1250_HWREGS'),
    ],
)
def test_hwreg_descriptor_tables_cover_checked_in_xml(
    rocjitsu_source_root: Path,
    isa_name,
    table_name,
):
    source = (
        rocjitsu_source_root
        / 'lib'
        / 'rocjitsu'
        / 'src'
        / 'rocjitsu'
        / 'vm'
        / 'amdgpu'
        / 'cu'
        / 'hwreg.cpp'
    ).read_text()
    xml_values = _normalized_hwreg_xml_values(isa_name)
    cpp_values = _cpp_hwreg_table_values(source, table_name)

    for value, name in xml_values.items():
        assert cpp_values.get(value) == name


@pytest.mark.parametrize(
    ('arch_name', 'profile'),
    [
        ('rdna3', Rdna3Profile()),
        ('rdna3_5', Rdna3_5Profile()),
        ('rdna4', Rdna4Profile()),
        ('cdna5', Cdna5Profile()),
    ],
)
def test_vopd_execution_failure_stops_before_either_slot_commits(
    tmp_path, arch_name, profile
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name=arch_name,
        generated_dir_name=arch_name,
        cpp_namespace=arch_name,
        profile=profile,
        operand_types={'OPR_SRC'},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()
    codegen.gen_vopd()
    cpp = (tmp_path / arch_name / 'vopd_exec.cpp').read_text()
    assert 'throw ' not in cpp
    # rj-arith evaluates both slots into temporaries and commits only on success.
    wave_check, invoke = cpp.split('amdgpu::arith::execute_dual_pair', 1)
    assert 'if (wf.wf_size() != 32)' in wave_check
    assert ('InvalidInstructionEncoding' in wave_check) == (
        arch_name not in ('rdna3', 'rdna3_5')
    )
    assert 'return;' in wave_check
    assert 'amdgpu::InstructionExecutionError::UnimplementedInstruction' in invoke
    assert 'return RJ_INTERNAL_ARITH_ERROR_INVALID_FLAGS;' in invoke


def test_gfx1250_vopd_template_uses_dx9_zero_and_fma(tmp_path):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        generated_dir_name='cdna5',
        cpp_namespace='cdna5',
        profile=Cdna5Profile(),
        operand_types={'OPR_SRC_SIMPLE'},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()

    codegen.gen_vopd()
    cpp = (tmp_path / 'cdna5' / 'vopd.cpp').read_text()
    exec_cpp = (tmp_path / 'cdna5' / 'vopd_exec.cpp').read_text()

    # validate_encoding() tests the same prefix; only the constructor decodes VOPD3.
    constructor = _generated_function_body(cpp, 'Vopd::Vopd(const MachineInst *inst)')
    assert '(word0 >> 24) == 0xCF' in constructor
    assert '[[maybe_unused]] bool vopd3' not in cpp
    assert 'vopd3 ? OperandType::OPR_SRC_SIMPLE : OperandType::OPR_SRC' in cpp
    assert 'literal_uses_f64_high_bits' not in cpp
    assert 'Operand::make_literal32(literal,' not in cpp
    assert 'Operand::Literal32Widening::F64HighBits' not in cpp
    assert 'make_src0(x_bits, true, false, 0, srcx0)' in cpp
    assert 'make_src0(y_bits, true, false, 0, srcy0)' in cpp
    assert 'make_src0(x_bits, false, has_literal_, literal_, srcx0)' in cpp
    assert 'make_src0(y_bits, false, has_literal_, literal_, srcy0)' in cpp
    assert 'if (!is_valid_opcode(opx, kVopdXOpcodeMask))' in cpp
    assert 'if (!is_valid_opcode(opy, kVopdYOpcodeMask))' in cpp
    assert 'if (!is_valid_opcode(opx, kVopd3XOpcodeMask))' in cpp
    assert 'if (!is_valid_opcode(opy, kVopd3YOpcodeMask))' in cpp
    assert 'return emit_error.emit() << "invalid VOPD X opcode";' in cpp
    assert 'throw util::InvalidInst' not in cpp
    assert 'if (vdstx < y_end && vdsty < x_end)' in cpp
    assert 'case 3:\n              case 7:' not in cpp
    assert 'if (lhs == 0.0f || rhs == 0.0f)' not in exec_cpp
    assert 'Vopd::execute_slot' not in cpp
    assert 'Vopd::execute_impl' not in cpp
    assert 'ROCJITSU_ISA_MODEL_ONLY' not in cpp
    for opcode, func in (
        ('MulDx9ZeroF32', 'mul_dx9_zero_f32'),
        ('FmaF32', 'fma_f32'),
        ('CndmaskB32', 'cndmask_b32'),
    ):
        body = exec_cpp.split(f'case kVopd{opcode}:', 1)[1].split('case ', 1)[0]
        assert_routes_symbol(body, f'rj_internal_arith_v_dual_{func}_w32_gfx1250')
        assert 'slot.neg & 1' in body
        assert 'slot.neg & 2' in body
        if opcode != 'CndmaskB32':
            assert 'float32_flags(wf' in body
    assert 'execute_dual_pair<2>' in exec_cpp
    assert 'constexpr uint16_t kVopdFmaF64 = 32;' in exec_cpp
    assert 'constexpr uint16_t kVopdAddF64 = 33;' in exec_cpp
    assert 'bool Vopd::is_float64_op' in cpp
    assert 'execute_registered_' not in exec_cpp
    assert 'constexpr uint16_t kVopdMulF64 = 34;' in exec_cpp
    assert 'constexpr uint16_t kVopdMaxNumF64 = 35;' in exec_cpp
    assert 'constexpr uint16_t kVopdMinNumF64 = 36;' in exec_cpp
    assert 'kVopdFmacF64' not in exec_cpp


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_vopd_subtraction_delegates_nan_policy_to_arith(tmp_path, arch):
    profile = Rdna3Profile() if arch == 'rdna3' else Rdna4Profile()
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name=arch,
        generated_dir_name=arch,
        cpp_namespace=arch,
        profile=profile,
        operand_types={'OPR_SRC'},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()
    codegen.gen_vopd()
    exec_cpp = (tmp_path / arch / 'vopd_exec.cpp').read_text()

    def body(case):
        # The last label is the execute_slot body; earlier ones list modifier support.
        start = exec_cpp.rindex(f'case {case}:')
        return exec_cpp[start : exec_cpp.index('case ', start + 1)]

    # Arithmetic owns subtrahend negation and NaN selection. Preserve source order
    # and guest FP controls here; numerical behavior is covered by fp_mode tests.
    suffix = '_gfx12' if arch == 'rdna4' else ''
    for opcode, operation in [('kVopdSubF32', 'sub'), ('kVopdSubrevF32', 'subrev')]:
        text = body(opcode)
        assert f'rj_internal_arith_v_dual_{operation}_f32_w32{suffix}(' in text
        assert f'float32_flags(wf, flags, {str(arch == "rdna3").lower()})' in text
        assert 'a(registers, wf, *slot.src0, wf.exec())' in text
        assert 'b(registers, wf, *slot.src1, wf.exec())' in text
        assert 'flags, exec_mask,' in text
        assert 'a.data, b.data, state)' in text


@pytest.mark.parametrize('arch', ['rdna3', 'rdna4'])
def test_vopd_subtraction_adds_negated_subtrahend(tmp_path, arch):
    profile = Rdna3Profile() if arch == 'rdna3' else Rdna4Profile()
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name=arch,
        generated_dir_name=arch,
        cpp_namespace=arch,
        profile=profile,
        operand_types={'OPR_SRC'},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()
    codegen.gen_vopd()
    exec_cpp = (tmp_path / arch / 'vopd_exec.cpp').read_text()

    def body(case):
        # The last label is the execute_slot body; earlier ones list modifier support.
        start = exec_cpp.rindex(f'case {case}:')
        return exec_cpp[start : exec_cpp.index('case ', start + 1)]

    # rj-arith owns subtraction ordering and NaN policy after migration.
    suffix = '_gfx12' if arch == 'rdna4' else ''
    assert f'rj_internal_arith_v_dual_sub_f32_w32{suffix}(' in body('kVopdSubF32')
    assert f'rj_internal_arith_v_dual_subrev_f32_w32{suffix}(' in body('kVopdSubrevF32')


def test_rdna4_profile_enables_generated_vopd():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='rdna4',
        profile=Rdna4Profile(),
        operand_types={'OPR_SRC'},
    )

    assert codegen._supports_generated_vopd()


def test_rdna4_vopd_template_uses_available_src_operand_type(tmp_path):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='rdna4',
        generated_dir_name='rdna4',
        cpp_namespace='rdna4',
        profile=Rdna4Profile(),
        operand_types={'OPR_SRC'},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()

    codegen.gen_vopd()
    cpp = (tmp_path / 'rdna4' / 'vopd.cpp').read_text()
    exec_cpp = (tmp_path / 'rdna4' / 'vopd_exec.cpp').read_text()

    assert 'OperandType::OPR_SRC_SIMPLE' not in cpp
    assert 'vopd3 ? OperandType::OPR_SRC : OperandType::OPR_SRC' not in cpp
    assert 'return Operand(bits, OperandType::OPR_SRC, encoded);' in cpp
    assert '(word0 >> 24) == 0xCF' not in cpp
    assert 'Format::Vopd3' not in cpp
    assert 'literal_uses_f64_high_bits' not in cpp
    assert 'is_float64_op' not in cpp
    assert 'make_src0(x_bits, false, has_literal_, literal_, srcx0)' in cpp
    assert 'make_src0(y_bits, false, has_literal_, literal_, srcy0)' in cpp
    assert 'kVopdAddF64' not in cpp
    assert 'execute_slot64' not in cpp
    assert 'constexpr uint16_t kVopdDot2AccF32F16 = 12;' in cpp
    assert 'constexpr uint16_t kVopdDot2AccF32Bf16 = 13;' in cpp
    assert '[[maybe_unused]] constexpr uint16_t kVopdDot2AccF32Bf16 = 13;' in exec_cpp
    assert 'constexpr uint16_t kVopdAndB32 = 18;' in cpp
    assert 'constexpr uint16_t kVopdBitop2B32' not in cpp
    assert 'constexpr uint16_t kVopdFmaF32' not in cpp
    assert 'v_dual_dot2acc_f32_f16' in cpp
    assert 'v_dual_max_num_f32' in cpp
    assert 'v_dual_max_f32' not in cpp


def test_rdna3_and_rdna35_vopd_generation_matches_common_profile(tmp_path):
    generated = {}
    for arch_name, profile in (
        ('rdna3', Rdna3Profile()),
        ('rdna3_5', Rdna3_5Profile()),
    ):
        codegen = object.__new__(CodeGenerator)
        codegen.isa_spec = SimpleNamespace(
            arch_name=arch_name,
            generated_dir_name=arch_name,
            cpp_namespace=arch_name,
            profile=profile,
            operand_types={'OPR_SRC'},
        )
        codegen.out_path = str(tmp_path)
        codegen.config = CodegenConfig()

        codegen.gen_vopd()
        generated[arch_name] = (tmp_path / arch_name / 'vopd.cpp').read_text()

    rdna3_cpp = generated['rdna3']
    assert 'constexpr uint16_t kVopdDot2AccF32F16 = 12;' in rdna3_cpp
    assert 'constexpr uint16_t kVopdDot2AccF32Bf16 = 13;' in rdna3_cpp
    assert 'constexpr uint16_t kVopdAndB32 = 18;' in rdna3_cpp
    assert 'constexpr uint16_t kVopdBitop2B32' not in rdna3_cpp
    assert 'constexpr uint16_t kVopdFmaF32' not in rdna3_cpp
    assert 'v_dual_max_f32' in rdna3_cpp
    assert 'v_dual_max_num_f32' not in rdna3_cpp

    normalized = {
        arch: cpp.replace('rdna3_5', 'rdnaX').replace('rdna3', 'rdnaX')
        for arch, cpp in generated.items()
    }
    # GFX11.5 tags the source operands whose out-of-range lookup preserves the bank.
    plain = '    if (op)\n      src_operands_[num_src_++] = op;'
    tagged = '    if (op) {\n      op->set_vopd_source();\n      src_operands_[num_src_++] = op;\n    }'
    assert normalized['rdna3'].count(plain) == 1
    assert normalized['rdna3_5'].count(tagged) == 1
    assert normalized['rdna3'].replace(plain, tagged) == normalized['rdna3_5']


def test_gfx1250_vopd_uses_plain_src_when_simple_src_operand_is_absent(tmp_path):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        generated_dir_name='cdna5',
        cpp_namespace='cdna5',
        profile=Cdna5Profile(),
        operand_types={'OPR_SRC'},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()

    codegen.gen_vopd()
    cpp = (tmp_path / 'cdna5' / 'vopd.cpp').read_text()

    assert '[[maybe_unused]] bool vopd3' in cpp
    assert 'OperandType::OPR_SRC_SIMPLE' not in cpp
    assert 'return Operand(bits, OperandType::OPR_SRC, encoded);' in cpp


@pytest.mark.parametrize(
    ('arch', 'profile', 'operand_type'),
    [
        ('cdna5', Cdna5Profile(), 'OPR_SRC_SIMPLE'),
        ('rdna4', Rdna4Profile(), 'OPR_SRC'),
    ],
)
def test_generated_vopd_owns_its_encoding_words(tmp_path, arch, profile, operand_type):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name=arch,
        generated_dir_name=arch,
        cpp_namespace=arch,
        profile=profile,
        operand_types={operand_type},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()

    codegen.gen_vopd()
    header = (tmp_path / arch / 'vopd.h').read_text()
    cpp = (tmp_path / arch / 'vopd.cpp').read_text()

    # Room for a literal, or for gfx1250 VOPD3's register word.
    assert 'std::array<uint32_t, 3> raw_words_{};' in header
    constructor = _generated_function_body(cpp, 'Vopd::Vopd(const MachineInst *inst)')
    copy = 'std::memcpy(raw_words_.data(), words, size_);'
    assert copy in constructor
    # Every size_ assignment precedes the copy, so it covers VOPD3's third word too.
    assert constructor.rfind('size_ = ') < constructor.index(copy)
    assert (
        'raw_encoding_ = raw_words_.data();' in constructor[constructor.index(copy) :]
    )


def test_gfx1250_vopd3_cndmask_selector_uses_wave32_mask_size(tmp_path):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        generated_dir_name='cdna5',
        cpp_namespace='cdna5',
        profile=Cdna5Profile(),
        operand_types={'OPR_SRC_SIMPLE'},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()

    codegen.gen_vopd()
    cpp = (tmp_path / 'cdna5' / 'vopd.cpp').read_text()

    assert 'Operand(32, OperandType::OPR_SREG, vsrcx2)' in cpp
    assert 'Operand(32, OperandType::OPR_SREG, vsrcy2)' in cpp
    assert 'Operand(64, OperandType::OPR_SREG' not in cpp
    assert 'srcx2_.set_wave_mask();' in cpp
    assert 'srcy2_.set_wave_mask();' in cpp


def test_bf16_mad_mix_half_updates_read_destination_operand():
    codegen = object.__new__(CodeGenerator)
    codegen.semantics = SimpleNamespace(
        instructions={
            'V_FMA_MIX_F32_BF16': SimpleNamespace(
                operation=None, semantic_class='mad_mix_f32_bf16'
            ),
            'V_FMA_MIXLO_BF16': SimpleNamespace(
                operation=None, semantic_class='mad_mixlo_bf16'
            ),
            'V_FMA_MIXHI_BF16': SimpleNamespace(
                operation=None, semantic_class='mad_mixhi_bf16'
            ),
        }
    )

    assert not codegen._dst_is_also_source(SimpleNamespace(name='V_FMA_MIX_F32_BF16'))
    assert codegen._dst_is_also_source(SimpleNamespace(name='V_FMA_MIXLO_BF16'))
    assert codegen._dst_is_also_source(SimpleNamespace(name='V_FMA_MIXHI_BF16'))


def test_addk_and_mulk_register_their_read_write_destination_as_a_source():
    codegen = object.__new__(CodeGenerator)
    codegen.semantics = SimpleNamespace(
        instructions={
            'S_ADDK_I32': SimpleNamespace(operation=None, semantic_class='scalar_addk'),
            'S_MULK_I32': SimpleNamespace(operation=None, semantic_class='scalar_mulk'),
        }
    )

    assert codegen._dst_is_also_source(SimpleNamespace(name='S_ADDK_I32'))
    assert codegen._dst_is_also_source(SimpleNamespace(name='S_MULK_I32'))


@pytest.mark.parametrize(
    ('arch_name', 'profile'),
    [
        ('cdna1', Cdna1Profile()),
        ('cdna2', Cdna2Profile()),
        ('cdna3', CdnaProfile()),
        ('cdna4', Cdna4Profile()),
        ('rdna1', Rdna1Profile()),
        ('rdna2', Rdna2Profile()),
        ('rdna3', Rdna3Profile()),
        ('rdna3_5', Rdna3_5Profile()),
        ('rdna4', Rdna4Profile()),
        ('cdna5', Cdna5Profile()),
    ],
)
def test_memory_issue_metadata_covers_every_memory_semantic(arch_name, profile):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name=arch_name, profile=profile)

    for semantic_class in CodeGenerator._MEMORY_CLASSES:
        sem = SimpleNamespace(
            name=semantic_class.upper(), semantic_class=semantic_class, operation=None
        )
        assert codegen._wait_counter_type(semantic_class) is not None
        assert codegen._memory_completion_class(sem, set()) != (
            'amdgpu::MemoryCompletionClass::UNCLASSIFIED'
        )
        assert 'set_memory_issue_info' in codegen._memory_issue_initializer(sem, set())

    assert codegen._wait_counter_type('scalar_add') is None
    with pytest.raises(ValueError, match='missing memory issue metadata'):
        codegen._append_wait_counter_type(
            [], SimpleNamespace(name='NEW_MEMORY_OP'), 'new_memory_op'
        )

    codegen.isa_spec = SimpleNamespace(
        arch_name='future',
        profile=SimpleNamespace(waitcnt_family='future'),
    )
    with pytest.raises(ValueError, match='unknown wait-counter family'):
        codegen._wait_counter_type('buffer_load')


@pytest.mark.parametrize('has_gds', [True, False], ids=['gds-field', 'fieldless'])
@pytest.mark.parametrize(
    ('name', 'semantic_class', 'arch_name', 'profile'),
    [
        ('DS_READ_B32', 'ds_read', 'cdna4', Cdna4Profile()),
        ('DS_WRITE_B32', 'ds_write', 'cdna4', Cdna4Profile()),
        ('DS_BVH_STACK_RTN_B32', 'ds_stack', 'rdna3', Rdna3Profile()),
        ('DS_BVH_STACK_PUSH4_POP1_RTN_B32', 'ds_stack', 'rdna4', Rdna4Profile()),
        ('DS_ADD_U32', 'ds_atomic', 'cdna4', Cdna4Profile()),
        ('DS_WRXCHG2_RTN_B32', 'ds_atomic2', 'cdna4', Cdna4Profile()),
        ('DS_MSKOR_B32', 'ds_mskor', 'cdna4', Cdna4Profile()),
        ('DS_APPEND', 'ds_append_consume', 'cdna4', Cdna4Profile()),
        (
            'DS_ATOMIC_BARRIER_ARRIVE_RTN_B64',
            'ds_barrier_arrive',
            'cdna5',
            Cdna5Profile(),
        ),
        ('DS_GWS_INIT', 'ds_gws', 'rdna3', Rdna3Profile()),
    ],
)
def test_ds_mode_rejection_precedes_execution(
    name, semantic_class, arch_name, profile, has_gds
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name=arch_name, profile=profile, inst_encodings=[], encoding_map={}
    )
    # VDS has no GDS mode bit. Vary field presence independently of the stack
    # layout so guard generation cannot accidentally depend on the architecture.
    enc_name = 'ENC_DS' if has_gds else 'ENC_VDS'
    codegen._current_enc = SimpleNamespace(enc_name=enc_name)
    codegen._current_inst_fields = {'gds'} if has_gds else set()
    inst = Instruction(
        name,
        enc_name,
        0,
        [
            Operand('vdst', 32, 'OPR_VGPR', False, True, False, False, 0),
            Operand('addr', 32, 'OPR_VGPR', True, False, False, False, 1),
            Operand('data0', 32, 'OPR_VGPR', True, False, False, False, 2),
            Operand('data1', 32, 'OPR_VGPR', True, False, False, False, 3),
        ],
    )
    sem = derive_semantics(name, enc_name)
    assert sem.semantic_class == semantic_class

    body = codegen._gen_execute_body(inst, sem, enc_name)

    assert 'throw ' not in body
    assert 'acquire_data<amdgpu::VectorMemState>' in body
    if not has_gds:
        assert 'inst_.gds' not in body
        assert 'report_instruction_execution_error' not in body
        return

    requires_gds = semantic_class == 'ds_gws'
    condition = '!inst_.gds' if requires_gds else 'inst_.gds'
    error = 'InvalidInstructionEncoding' if requires_gds else 'UnimplementedInstruction'
    # A complete guard at the start ensures no state acquisition, register read, stack
    # preparation or GWS state change can happen before rejection returns.
    guard = (
        f'  if ({condition}) {{\n'
        '    wf.report_instruction_execution_error(\n'
        f'        amdgpu::InstructionExecutionError::{error});\n'
        '    return;\n'
        '  }\n'
    )
    assert body.startswith(guard)
    assert body.count('report_instruction_execution_error') == 1


def test_memory_execution_sets_resolved_counter_before_operand_reads():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='cdna4', profile=Cdna4Profile())
    store = InstructionSemantics(
        'BUFFER_STORE_DWORD', 'buffer_store', elem_size=4, num_elems=1
    )

    body = codegen._gen_buffer_store([], [], store)

    assert 'before_memory_instruction' not in body
    assert body.count('d->wait_counter_type =') == 1
    assert body.index('d->wait_counter_type =') < body.index(
        'mubuf_calculate_addresses'
    )
    assert body.index('d->wait_counter_type =') < body.index('read_vgpr')


def test_generic_flat_issue_names_both_counter_obligations():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='rdna3_5', profile=Rdna3_5Profile())
    load = InstructionSemantics(
        'FLAT_LOAD_DWORD', 'flat_load', elem_size=4, num_elems=1
    )
    flat_info = codegen._memory_issue_initializer(load, {'seg'})

    assert 'amdgpu::WaitCounterType::LOADCNT' in flat_info
    assert 'inst_.seg == 0' in flat_info
    assert 'amdgpu::WaitCounterType::DSCNT' in flat_info
    assert 'amdgpu::MemoryCompletionClass::VMEM' in flat_info
    assert 'amdgpu::MemoryCompletionClass::LDS' in flat_info
    assert 'amdgpu::MemoryCompletionClass::UNORDERED' not in flat_info

    codegen.isa_spec = SimpleNamespace(arch_name='rdna4', profile=Rdna4Profile())
    global_load = InstructionSemantics(
        'GLOBAL_LOAD_DWORD', 'flat_load', elem_size=4, num_elems=1
    )
    global_info = codegen._memory_issue_initializer(global_load, set())

    assert 'amdgpu::WaitCounterType::DSCNT' not in global_info
    assert 'amdgpu::MemoryCompletionClass::VMEM' in global_info


@pytest.mark.parametrize(
    ('arch_name', 'profile'),
    [
        ('cdna1', Cdna1Profile()),
        ('cdna2', Cdna2Profile()),
        ('cdna3', CdnaProfile()),
        ('cdna4', Cdna4Profile()),
    ],
)
def test_cdna_generic_flat_requires_zero_wait_for_both_counters(arch_name, profile):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name=arch_name, profile=profile)
    load = InstructionSemantics(
        'FLAT_LOAD_DWORD', 'flat_load', elem_size=4, num_elems=1
    )

    flat_info = codegen._memory_issue_initializer(load, {'seg'})

    assert (
        'inst_.seg == 0 ? amdgpu::MemoryCompletionClass::UNORDERED : '
        'amdgpu::MemoryCompletionClass::VMEM' in flat_info
    )
    assert (
        'amdgpu::WaitCounterType::LGKMCNT, '
        'amdgpu::MemoryCompletionClass::UNORDERED' in flat_info
    )
    assert 'amdgpu::MemoryCompletionClass::LDS' not in flat_info


def test_decoded_issue_metadata_handles_exec_and_returning_atomics():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='rdna3_5', profile=Rdna3_5Profile())

    scalar = InstructionSemantics('S_LOAD_DWORD', 'smem_load')
    assert codegen._memory_issue_initializer(scalar, set()).endswith('}, false);')

    atomic = InstructionSemantics(
        'BUFFER_ATOMIC_ADD_U32', 'buffer_atomic', operation='add'
    )
    atomic_info = codegen._memory_issue_initializer(atomic, set())
    assert '(inst_.glc != 0) ? amdgpu::WaitCounterType::LOADCNT' in atomic_info
    assert '(inst_.glc != 0) ? amdgpu::MemoryCompletionClass::VMEM' in atomic_info
    assert 'MemoryCounterObligation' in atomic_info
    assert not atomic_info.endswith('false);')

    codegen.isa_spec = SimpleNamespace(arch_name='cdna5', profile=Cdna5Profile())
    transpose = InstructionSemantics('DS_READ_TR_B16', 'ds_read_tr_b16')
    assert codegen._memory_issue_initializer(transpose, set()).endswith('}, false);')


@pytest.mark.parametrize(
    ('arch_name', 'profile', 'counter', 'completion'),
    [
        (
            'cdna4',
            Cdna4Profile(),
            'amdgpu::WaitCounterType::VMCNT',
            'amdgpu::MemoryCompletionClass::VMEM',
        ),
        (
            'rdna2',
            Rdna2Profile(),
            'amdgpu::WaitCounterType::VSCNT',
            'amdgpu::MemoryCompletionClass::UNORDERED',
        ),
        (
            'rdna3',
            Rdna3Profile(),
            'amdgpu::WaitCounterType::STORECNT',
            'amdgpu::MemoryCompletionClass::UNORDERED',
        ),
        (
            'cdna5',
            Cdna5Profile(),
            'amdgpu::WaitCounterType::STORECNT',
            'amdgpu::MemoryCompletionClass::VMEM',
        ),
    ],
)
def test_vmem_store_issue_metadata_follows_arch_profile(
    arch_name, profile, counter, completion
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name=arch_name, profile=profile)
    store = InstructionSemantics(
        'BUFFER_STORE_DWORD', 'buffer_store', elem_size=4, num_elems=1
    )

    issue = codegen._memory_issue_initializer(store, set())

    assert counter in issue
    assert completion in issue


@pytest.mark.parametrize(
    'arch_name,profile',
    [
        ('cdna1', Cdna1Profile()),
        ('cdna2', Cdna2Profile()),
        ('cdna3', CdnaProfile()),
        ('cdna4', Cdna4Profile()),
        ('rdna1', Rdna1Profile()),
        ('rdna2', Rdna2Profile()),
        ('rdna3', Rdna3Profile()),
        ('rdna3_5', Rdna3_5Profile()),
        ('rdna4', Rdna4Profile()),
        ('cdna5', Cdna5Profile()),
    ],
)
def test_supported_vmem_writes_do_not_use_expcnt(arch_name, profile):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name=arch_name, profile=profile)
    for name, semantic_class, fields in (
        ('BUFFER_STORE_DWORD', 'buffer_store', set()),
        ('TBUFFER_STORE_FORMAT_X', 'tbuffer_store', set()),
        ('IMAGE_STORE', 'image_store', set()),
        ('BUFFER_ATOMIC_ADD', 'buffer_atomic', set()),
        ('FLAT_STORE_DWORD', 'flat_store', {'seg'}),
        ('FLAT_ATOMIC_ADD', 'flat_atomic', {'seg'}),
        ('GLOBAL_STORE_DWORD', 'flat_store', set()),
        ('GLOBAL_ATOMIC_ADD', 'flat_atomic', set()),
    ):
        sem = InstructionSemantics(name, semantic_class, elem_size=4, num_elems=1)
        issue = codegen._memory_issue_initializer(sem, fields)
        assert 'amdgpu::WaitCounterType::EXPCNT' not in issue, name


@pytest.mark.parametrize(
    'arch_name,profile',
    [
        ('cdna1', Cdna1Profile()),
        ('cdna2', Cdna2Profile()),
        ('cdna3', CdnaProfile()),
        ('rdna1', Rdna1Profile()),
        ('rdna2', Rdna2Profile()),
        ('rdna3', Rdna3Profile()),
        ('rdna3_5', Rdna3_5Profile()),
    ],
)
def test_legacy_gds_preserves_expcnt_obligations(arch_name, profile):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name=arch_name, profile=profile)
    ds = InstructionSemantics('DS_READ_B32', 'ds_read', elem_size=4, num_elems=1)

    ds_info = codegen._memory_issue_initializer(ds, {'gds'})
    assert 'inst_.gds != 0' in ds_info
    assert 'amdgpu::MemoryCompletionClass::GDS' in ds_info
    assert 'amdgpu::WaitCounterType::EXPCNT' in ds_info
    counts_empty_exec = arch_name in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5')
    assert ds_info.endswith(', true, inst_.gds);') == counts_empty_exec
    assert not codegen._memory_issue_initializer(ds, set()).endswith(
        ', true, inst_.gds);'
    )


@pytest.mark.parametrize(
    'name,semantic_class,fields,counter',
    [
        ('BUFFER_STORE_DWORD', 'buffer_store', set(), 'VMCNT'),
        ('BUFFER_ATOMIC_ADD', 'buffer_atomic', set(), 'VMCNT'),
        ('FLAT_STORE_DWORD', 'flat_store', {'seg'}, 'VMCNT'),
        ('FLAT_ATOMIC_ADD', 'flat_atomic', {'seg'}, 'VMCNT'),
        ('GLOBAL_STORE_DWORD', 'flat_store', set(), 'VMCNT'),
        ('GLOBAL_ATOMIC_ADD', 'flat_atomic', set(), 'VMCNT'),
        ('DS_READ_B32', 'ds_read', {'gds'}, 'LGKMCNT'),
        ('DS_WRITE_B32', 'ds_write', {'gds'}, 'LGKMCNT'),
    ],
)
def test_cdna4_memory_issue_omits_unused_expcnt(name, semantic_class, fields, counter):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='cdna4', profile=Cdna4Profile())
    sem = InstructionSemantics(name, semantic_class, elem_size=4, num_elems=1)

    issue = codegen._memory_issue_initializer(sem, fields)

    assert f'amdgpu::WaitCounterType::{counter}' in issue
    assert 'amdgpu::WaitCounterType::EXPCNT' not in issue
    if 'seg' in fields:
        assert 'amdgpu::WaitCounterType::LGKMCNT' in issue


def test_cdna5_async_completion_domains_are_explicit():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='cdna5', profile=Cdna5Profile())

    cases = (
        ('GLOBAL_LOAD_ASYNC_TO_LDS_B32', 'global_load_async_to_lds', 'ASYNC_LOAD'),
        (
            'GLOBAL_STORE_ASYNC_FROM_LDS_B32',
            'global_store_async_from_lds',
            'ASYNC_STORE',
        ),
        ('DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64', 'ds_barrier_arrive', 'ASYNC_LOAD'),
    )
    for name, semantic_class, completion in cases:
        operation = (
            'async_barrier_arrive' if semantic_class == 'ds_barrier_arrive' else None
        )
        sem = InstructionSemantics(name, semantic_class, operation=operation)
        issue = codegen._memory_issue_initializer(sem, set())
        assert 'amdgpu::WaitCounterType::ASYNCCNT' in issue
        assert f'amdgpu::MemoryCompletionClass::{completion}' in issue


def test_wide_scalar_load_contributes_two_counter_tokens():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='cdna4', profile=Cdna4Profile())
    narrow = InstructionSemantics('S_LOAD_DWORD', 'smem_load', num_elems=1)
    wide = InstructionSemantics('S_LOAD_DWORDX2', 'smem_load', num_elems=2)

    assert (
        'MemoryCompletionClass::UNORDERED, 2}'
        not in codegen._memory_issue_initializer(narrow, set())
    )
    assert 'MemoryCompletionClass::UNORDERED, 2}' in codegen._memory_issue_initializer(
        wide, set()
    )


@pytest.mark.parametrize(
    ('name', 'operation', 'elem_size', 'num_elems', 'tokens'),
    [
        ('S_ATOMIC_DEC', 'dec', 4, 1, 1),
        ('S_ATOMIC_DEC_X2', 'dec', 8, 2, 2),
        ('S_ATOMIC_CMPSWAP', 'cmpswap', 4, 2, 1),
        ('S_ATOMIC_CMPSWAP_X2', 'cmpswap', 8, 4, 2),
    ],
)
def test_scalar_atomic_counter_tokens_follow_access_width(
    name, operation, elem_size, num_elems, tokens
):
    # The access width sets the count, so an X2 atomic with GLC=0 still takes two.
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='cdna4', profile=Cdna4Profile())
    sem = InstructionSemantics(
        name,
        'smem_atomic',
        operation=operation,
        elem_size=elem_size,
        num_elems=num_elems,
    )

    assert codegen._memory_issue_counter_increment(sem, 'smem_atomic') == tokens


@pytest.mark.parametrize(
    'arch',
    ['cdna1', 'cdna2', 'cdna3', 'cdna4', 'rdna1', 'rdna2', 'rdna3', 'rdna3_5'],
)
def test_generated_segmented_flat_metadata_uses_current_encoding_fields(
    amdgpu_generated_root: Path, arch: str
):
    source = (amdgpu_generated_root / arch / 'flat.cpp').read_text()
    descriptors = re.findall(r'set_memory_issue_info\(.*?\);', source, flags=re.DOTALL)
    segmented_descriptors = [d for d in descriptors if 'inst_.seg' in d]

    assert descriptors
    assert segmented_descriptors
    assert all(
        'inst_.seg == 0 ? amdgpu::MemoryCounterObligation' in descriptor
        for descriptor in segmented_descriptors
    )


@pytest.mark.parametrize('arch', ['rdna4', 'cdna5'])
def test_generated_vflat_metadata_has_two_counter_obligations(
    amdgpu_generated_root: Path, arch: str
):
    flat_source = (amdgpu_generated_root / arch / 'vflat.cpp').read_text()
    flat_descriptors = flat_source.count('set_memory_issue_info(')
    assert flat_descriptors > 0
    assert (
        flat_source.count(
            'amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::DSCNT'
        )
        == flat_descriptors
    )

    for known_segment in ('vglobal.cpp', 'vscratch.cpp'):
        source = (amdgpu_generated_root / arch / known_segment).read_text()
        assert 'amdgpu::WaitCounterType::DSCNT' not in source


@pytest.mark.parametrize(
    ('arch', 'name', 'paths'),
    [
        ('rdna3', 'IMAGE_SAMPLE', 2),
        ('rdna3_5', 'IMAGE_SAMPLE', 2),
        ('rdna4', 'IMAGE_SAMPLE', 2),
        ('rdna3', 'IMAGE_ATOMIC_ADD', 1),
        ('rdna4', 'IMAGE_ATOMIC_ADD_UINT', 1),
        ('rdna3', 'IMAGE_BVH_INTERSECT_RAY', 1),
        ('rdna2', 'S_ATC_PROBE', 1),
        ('rdna2', 'DS_ORDERED_COUNT', 1),
        ('rdna3_5', 'DS_ORDERED_COUNT', 1),
        ('rdna3_5', 'DS_ADD_GS_REG_RTN', 1),
        ('cdna1', 'DS_ADD_SRC2_U32', 1),
        ('cdna2', 'BUFFER_STORE_LDS_DWORD', 1),
    ],
)
def test_memory_preparation_reuses_dynamic_state(tmp_path, arch, name, paths):
    addition = {'S_ATC_PROBE': 'atc_probe', 'DS_ADD_SRC2_U32': 'ds_src2'}.get(name)
    additions = (
        [str(_mrisa_dir() / f'amdgpu_isa_{arch}_{addition}.xml')] if addition else []
    )
    spec = Parser(
        str(_mrisa_dir() / f'amdgpu_isa_{arch}.xml'),
        _profile_for_arch(arch),
        additions,
    ).parse()
    generator = CodeGenerator(spec, str(tmp_path))
    encoding, inst = next(
        (encoding, inst)
        for encoding in spec.inst_encodings
        for inst in encoding.insts
        if inst.name == name
    )
    generator._current_enc = encoding
    generator._current_inst_fields = {
        field.name for field in spec.encoding_map[inst.enc_name].ucode_fields
    }
    body = generator._gen_execute_body(
        inst, derive_all_semantics(spec)[name], encoding.enc_name
    )
    if paths == 2:
        assert 'prepare_image_transfer' in body
        assert 'use_linear_image_path' in body
    assert (
        len(re.findall(r'acquire_data<amdgpu::(?:Scalar|Vector)MemState>', body))
        == paths
    )
    assert body.count('d->wait_counter_type =') == paths
    assert not re.search(r'make_unique<amdgpu::(?:Scalar|Vector)MemState>', body)


def test_generated_memory_paths_use_decoded_issue_metadata(
    amdgpu_generated_root: Path,
):
    total_states = 0
    for path in amdgpu_generated_root.rglob('*_exec*.cpp'):
        source = path.read_text()
        state_pattern = r'acquire_data<amdgpu::(?:Scalar|Vector)MemState>'
        assert not re.search(
            r'std::make_unique<amdgpu::(?:Scalar|Vector)MemState>', source
        ), path
        states = len(re.findall(state_pattern, source))
        counter_initializers = source.count('d->wait_counter_type =')
        assert 'before_memory_instruction' not in source, path
        assert counter_initializers == states, path

        # Check the independently generated model constructors as well as the
        # execution bodies.  Iterating _MEMORY_ISSUE_KINDS alone cannot detect a
        # new memory-pipeline semantic that was omitted from that mapping.
        execution_classes = set()
        current_class = None
        for line in source.splitlines():
            if match := re.match(r'void (\w+)::execute_impl\(', line):
                current_class = match.group(1)
            if re.search(state_pattern, line):
                assert current_class is not None, path
                execution_classes.add(current_class)

        if execution_classes:
            model_path = path.with_name(path.name.replace('_exec.cpp', '.cpp'))
            assert model_path.exists(), path
            model_source = model_path.read_text()
            for class_name in execution_classes:
                constructor = _generated_constructor_body(model_source, class_name)
                assert 'set_memory_issue_info(' in constructor, (path, class_name)

        total_states += states
    assert total_states > 0

    issue_descriptors = 0
    for path in amdgpu_generated_root.rglob('*.cpp'):
        if '_exec' in path.stem or path.name == 'execute_shared.h':
            continue
        source = path.read_text()
        issue_descriptors += source.count('set_memory_issue_info(')
        assert 'flags_ |= MEMORY_OP;' not in source, path
        assert 'MemoryCompletionClass::UNCLASSIFIED' not in source, path
        # Check every VMEM model, including instructions without an execution
        # body, so partial regeneration cannot leave stale EXP obligations.
        # DS and LDS-direct models have separate EXP policies.
        if path.stem in {
            'mubuf',
            'mtbuf',
            'flat',
            'mimg',
            'vbuffer',
            'vflat',
            'vglobal',
            'vscratch',
        }:
            assert 'WaitCounterType::EXPCNT' not in source, path
    assert issue_descriptors > 0


def test_gfx1250_ds_atomic_routes_data_through_vgpr_resolver():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
    )

    expr = codegen._vgpr_base_expr('data0', role='Src1')
    assert 'resolved_vgpr_offset' in expr
    assert 'VgprMsbRole::Src1' in expr

    expr_cmp = codegen._vgpr_base_expr('data1', role='Src2')
    assert 'resolved_vgpr_offset' in expr_cmp
    assert 'VgprMsbRole::Src2' in expr_cmp


@pytest.mark.parametrize(
    ('dst_operands', 'returns_data'),
    [
        (['dsmem'], False),
        (['vdst', 'dsmem'], True),
    ],
)
def test_ds_atomic_codegen_returns_only_with_explicit_vdst(
    dst_operands: list[str], returns_data: bool
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='rdna4', profile=Rdna4Profile())
    codegen._vgpr_base_expr = lambda operand, **_kwargs: operand
    codegen._append_wait_counter_type = (
        lambda lines, _sem, *_args, **_kwargs: lines.append(
            '  d->wait_counter_type = amdgpu::WaitCounterType::DSCNT;'
        )
    )
    sem = InstructionSemantics(
        'DS_ADD_RTN_U64' if returns_data else 'DS_ADD_U64',
        'ds_atomic',
        operation='add',
        elem_size=8,
        num_elems=2,
    )

    body = codegen._gen_ds_atomic(dst_operands, [], sem)

    assert f'd->is_load = {str(returns_data).lower()};' in body
    assert ('d->dst_reg_base = vdst;' in body) is returns_data


def test_rdna4_ds_atomic_uses_raw_encoding():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='rdna4',
        profile=Rdna4Profile(),
    )

    expr = codegen._vgpr_base_expr('data0', role='Src1')
    assert 'resolved_vgpr_offset' not in expr
    assert 'inst_.data0' in expr


def test_gfx1250_flat_cmpswap_payload_width_is_independent_of_element_width():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
    )

    b32 = SimpleNamespace(
        name='GLOBAL_ATOMIC_CMPSWAP_B32',
        operation='cmpswap',
        elem_size=4,
        num_elems=2,
    )
    b32_body = codegen._gen_flat_atomic([], [], b32)
    assert 'd->is_load = amdgpu::gfx12_atomic_returns(inst_.th);' in b32_body
    assert 'd->elem_size = 4;' in b32_body
    assert 'd->store_data.resize(wf.wf_size() * 8);' in b32_body
    assert 'data_base + 1' in b32_body

    b64 = SimpleNamespace(
        name='GLOBAL_ATOMIC_CMPSWAP_B64',
        operation='cmpswap',
        elem_size=8,
        num_elems=4,
    )
    b64_body = codegen._gen_flat_atomic([], [], b64)
    assert 'd->elem_size = 8;' in b64_body
    assert 'd->store_data.resize(wf.wf_size() * 16);' in b64_body
    assert 'data_base + 3' in b64_body


def test_gfx1250_flat_u64_atomic_payload_width_uses_two_dwords():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
    )

    u64 = SimpleNamespace(
        name='GLOBAL_ATOMIC_ADD_U64',
        operation='add',
        elem_size=8,
        num_elems=2,
    )
    body = codegen._gen_flat_atomic([], [], u64)
    assert 'd->elem_size = 8;' in body
    assert 'd->store_data.resize(wf.wf_size() * 8);' in body
    assert 'data_base + 1' in body


@pytest.mark.parametrize(
    ('name', 'elem_size', 'num_elems', 'd16_hi', 'expected'),
    [
        (
            'GLOBAL_STORE_DWORDX4',
            4,
            4,
            False,
            'if (data.copy_dwords_lane_major(d->store_data, exec).failed()) return;',
        ),
        (
            'GLOBAL_STORE_BYTE',
            1,
            1,
            False,
            'd->store_data[lane * 1 + 0] = static_cast<uint8_t>(val0);',
        ),
        (
            'GLOBAL_STORE_SHORT_D16_HI',
            2,
            1,
            True,
            'val0 >>= 16;',
        ),
    ],
)
def test_flat_store_snapshots_one_observed_vgpr_region(
    name: str, elem_size: int, num_elems: int, d16_hi: bool, expected: str
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna4',
        profile=Cdna4Profile(),
    )
    store = SimpleNamespace(
        name=name,
        elem_size=elem_size,
        num_elems=num_elems,
        d16_hi=d16_hi,
    )

    body = codegen._gen_flat_store([], [], store)

    data_regs = num_elems if elem_size == 4 else 1
    byte_mask = ((1 << elem_size) - 1) << (2 if d16_hi else 0)
    mask_arg = f', {byte_mask:#x}' if elem_size < 4 else ''
    assert (
        f'RegisterAccess(wf).read_vgpr_region(data_base, {data_regs}, exec{mask_arg})'
        in body
    )
    assert expected in body
    assert '.read_vgpr(' not in body


def test_gfx1250_cluster_load_generators_force_request_l1_bypass():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
    )

    cluster = SimpleNamespace(
        name='CLUSTER_LOAD_B32',
        semantic_class='flat_load',
        elem_size=4,
        num_elems=1,
        sign_extend=False,
        d16_hi=False,
        d16_lo=False,
    )
    ordinary = SimpleNamespace(
        name='GLOBAL_LOAD_B32',
        semantic_class='flat_load',
        elem_size=4,
        num_elems=1,
        sign_extend=False,
        d16_hi=False,
        d16_lo=False,
    )
    cluster_body = codegen._gen_flat_load([], [], cluster)
    ordinary_body = codegen._gen_flat_load([], [], ordinary)

    assert 'd->request_force_l1_bypass = true;' in cluster_body
    assert 'd->request_force_l1_bypass = true;' not in ordinary_body

    cluster_async = SimpleNamespace(
        name='CLUSTER_LOAD_ASYNC_TO_LDS_B32',
        elem_size=4,
        num_elems=1,
    )
    global_async = SimpleNamespace(
        name='GLOBAL_LOAD_ASYNC_TO_LDS_B32',
        elem_size=4,
        num_elems=1,
    )
    cluster_async_body = codegen._gen_global_load_async_to_lds([], [], cluster_async)
    global_async_body = codegen._gen_global_load_async_to_lds([], [], global_async)

    assert 'd->request_force_l1_bypass = true;' in cluster_async_body
    assert 'd->request_force_l1_bypass = true;' not in global_async_body


def test_gfx1250_async_lds_generators_apply_signed_ioffset():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
    )

    expected_load_address = (
        'd->per_lane_lds_addr[lane] = '
        'async_lds_lane_address(inst_, wf, lane_lds_addr, 4);'
    )

    global_async = SimpleNamespace(
        name='GLOBAL_LOAD_ASYNC_TO_LDS_B32',
        elem_size=4,
        num_elems=1,
    )
    global_async_body = codegen._gen_global_load_async_to_lds([], [], global_async)
    assert expected_load_address in global_async_body

    cluster_async_cases = [
        ('CLUSTER_LOAD_ASYNC_TO_LDS_B8', 1, 1),
        ('CLUSTER_LOAD_ASYNC_TO_LDS_B32', 4, 1),
        ('CLUSTER_LOAD_ASYNC_TO_LDS_B64', 4, 2),
        ('CLUSTER_LOAD_ASYNC_TO_LDS_B128', 4, 4),
    ]
    for name, elem_size, num_elems in cluster_async_cases:
        cluster_async = SimpleNamespace(
            name=name,
            elem_size=elem_size,
            num_elems=num_elems,
        )
        cluster_async_body = codegen._gen_global_load_async_to_lds(
            [], [], cluster_async
        )
        assert (
            'd->per_lane_lds_addr[lane] = '
            f'async_lds_lane_address(inst_, wf, lane_lds_addr, {elem_size * num_elems});'
            in cluster_async_body
        )

    global_store_cases = [
        ('GLOBAL_STORE_ASYNC_FROM_LDS_B8', 1, 1),
        ('GLOBAL_STORE_ASYNC_FROM_LDS_B32', 4, 1),
        ('GLOBAL_STORE_ASYNC_FROM_LDS_B64', 4, 2),
        ('GLOBAL_STORE_ASYNC_FROM_LDS_B128', 4, 4),
    ]
    for name, elem_size, num_elems in global_store_cases:
        global_store = SimpleNamespace(
            name=name,
            elem_size=elem_size,
            num_elems=num_elems,
        )
        global_store_body = codegen._gen_global_store_async_from_lds(
            [], [], global_store
        )
        assert (
            'const auto source = '
            f'async_lds_lane_source(inst_, wf, lane_lds_addr, {elem_size * num_elems});'
            in global_store_body
        )

    addtid_lines = []
    codegen._append_global_addtid_addresses(addtid_lines)
    assert (
        '    int64_t offset = static_cast<int64_t>(signed_ioffset(inst_.ioffset));'
        in addtid_lines
    )

    rdna4_codegen = object.__new__(CodeGenerator)
    rdna4_codegen.isa_spec = SimpleNamespace(
        arch_name='gfx1201',
        profile=Rdna4Profile(),
    )
    rdna4_addtid_lines = []
    rdna4_codegen._append_global_addtid_addresses(rdna4_addtid_lines)
    assert (
        '    int64_t offset = static_cast<int64_t>('
        'static_cast<int32_t>(inst_.ioffset << 8) >> 8);' in rdna4_addtid_lines
    )


@pytest.mark.parametrize(
    ('name', 'elem_size', 'num_elems'),
    [
        ('GLOBAL_STORE_ASYNC_FROM_LDS_B8', 1, 1),
        ('GLOBAL_STORE_ASYNC_FROM_LDS_B32', 4, 1),
        ('GLOBAL_STORE_ASYNC_FROM_LDS_B64', 4, 2),
        ('GLOBAL_STORE_ASYNC_FROM_LDS_B128', 4, 4),
    ],
)
def test_gfx1250_async_store_records_lds_source_addresses(
    name: str, elem_size: int, num_elems: int
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='cdna5', profile=Cdna5Profile())
    store = SimpleNamespace(name=name, elem_size=elem_size, num_elems=num_elems)

    body = codegen._gen_global_store_async_from_lds([], [], store)

    assert 'd->lds_src = true;' in body
    assert 'd->lds_per_lane_addr = true;' in body
    # Inactive lanes keep the invalid address and read no bytes, so consumers
    # never see a stale or zero-initialized LDS source.
    fill = 'd->per_lane_lds_addr.fill(amdgpu::kInvalidLdsAddress);'
    assert fill in body
    assert 'd->per_lane_lds_src_bytes.fill(0);' in body
    assert body.index(fill) < body.index('for (uint32_t lane = 0;')
    # Each lane reads the in-range bytes of its source, and the rest of its
    # payload stays zero: a B128 lane at offset 250 of a 256-byte allocation
    # reads six bytes. The recorded address and byte count are the ones the read
    # uses, after IOFFSET and the allocation range check.
    source = (
        'const auto source = '
        f'async_lds_lane_source(inst_, wf, lane_lds_addr, {elem_size * num_elems});'
    )
    record_address = 'd->per_lane_lds_addr[lane] = source.address;'
    record_bytes = 'd->per_lane_lds_src_bytes[lane] = source.bytes;'
    read = (
        'lds.read(source.address, '
        f'&d->store_data[lane * {elem_size * num_elems}], source.bytes);'
    )
    for line in (source, record_address, record_bytes, read):
        assert line in body, line
    assert body.index(source) < body.index(record_address) < body.index(read)
    assert 'async_lds_lane_address' not in body
    assert 'd->lds_dst = true;' not in body


@pytest.mark.parametrize(
    'name',
    [
        'GLOBAL_LOAD_ASYNC_TO_LDS_B32',
        'CLUSTER_LOAD_ASYNC_TO_LDS_B32',
    ],
)
def test_gfx1250_async_loads_do_not_mark_an_lds_source(name: str):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(arch_name='cdna5', profile=Cdna5Profile())
    load = SimpleNamespace(name=name, elem_size=4, num_elems=1)

    body = codegen._gen_global_load_async_to_lds([], [], load)

    assert 'd->lds_dst = true;' in body
    assert 'lds_src' not in body


def test_gfx1250_buffer_cmpswap_payload_width_is_independent_of_element_width():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
    )

    b64 = SimpleNamespace(
        name='BUFFER_ATOMIC_CMPSWAP_B64',
        operation='cmpswap',
        elem_size=8,
        num_elems=4,
    )
    body = codegen._gen_buffer_atomic([], [], b64)
    assert 'd->is_load = amdgpu::gfx12_atomic_returns(inst_.th);' in body
    assert 'd->elem_size = 8;' in body
    assert 'd->store_data.resize(wf.wf_size() * 16);' in body
    assert 'data_base + 3' in body


@pytest.mark.parametrize(
    'arch_name,profile,expected_exec,unexpected_exec',
    [
        ('cdna5', Cdna5Profile(), 'd->exec_mask', 'wf.exec()'),
        ('rdna4', Rdna4Profile(), 'wf.exec()', 'd->exec_mask'),
    ],
)
def test_buffer_payload_read_exec_policy_is_profile_owned(
    arch_name, profile, expected_exec, unexpected_exec
):
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name=arch_name,
        profile=profile,
    )

    store = SimpleNamespace(
        name='BUFFER_STORE_B32',
        elem_size=4,
        num_elems=1,
    )
    atomic = SimpleNamespace(
        name='BUFFER_ATOMIC_ADD_U32',
        operation='add',
        elem_size=4,
        num_elems=1,
    )

    for body in (
        codegen._gen_buffer_store([], [], store),
        codegen._gen_buffer_atomic([], [], atomic),
    ):
        assert f'uint64_t exec = {expected_exec};' in body
        assert f'uint64_t exec = {unexpected_exec};' not in body


def test_gfx1250_buffer_u64_atomic_payload_width_uses_two_dwords():
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=Cdna5Profile(),
    )

    u64 = SimpleNamespace(
        name='BUFFER_ATOMIC_ADD_U64',
        operation='add',
        elem_size=8,
        num_elems=2,
    )
    body = codegen._gen_buffer_atomic([], [], u64)
    assert 'd->elem_size = 8;' in body
    assert 'd->store_data.resize(wf.wf_size() * 8);' in body
    assert 'data_base + 1' in body


def test_ev124_125_arch_gating_in_generated_operand(
    amdgpu_root: Path, amdgpu_generated_root: Path
):
    # M0 is encoded as 125 on RDNA3+ (and gfx1250) and as 124 on the
    # older RDNA1/2 and all CDNA arches. Verify the generated operand.cpp
    # carries the correct kM0EncodingValue constant for each ISA.
    expected_m0_encoding = {
        'cdna1': 124,
        'cdna2': 124,
        'cdna3': 124,
        'cdna4': 124,
        'rdna1': 124,
        'rdna2': 124,
        'rdna3': 125,
        'rdna3_5': 125,
        'rdna4': 125,
        'cdna5': 125,
    }
    for arch, encoding in expected_m0_encoding.items():
        arch_root = amdgpu_generated_root / _generated_dir_name(arch)
        # kM0EncodingValue is emitted with execution bodies; its source is
        # profile-selected.
        op = _execution_source_path(
            arch_root / 'operand.cpp', _profile_for_arch(arch)
        ).read_text()
        assert (
            f'constexpr int kM0EncodingValue = {encoding};' in op
        ), f'{arch}: expected kM0EncodingValue = {encoding}'

        assert (
            f'can_resolve_src_scalar(ev, rocjitsu::IsaFamily::{arch.capitalize()})'
            in op
        )

    # GFX10 and GFX11 assign NULL to different slots. The shared runtime resolver
    # uses each target's selector mapping for both operand widths.
    shared_resolve = (amdgpu_root / 'shared' / 'scalar_operand_resolve.h').read_text()
    for width in ('32', '64'):
        name = 'uint' + width + '_t resolve_src_scalar'
        body = _generated_function_body(shared_resolve, name)
        assert (
            'scalar_selector_is_null(wf.cu().arch(), static_cast<uint32_t>(ev))' in body
        )
        assert 'wf.m0()' in body


def test_generated_operands_validate_vgpr_source_selectors(
    amdgpu_generated_root: Path,
):
    validation = (
        'case OperandType::OPR_SRC_VGPR:\n'
        '    if (!((encoding_value >= 256 && encoding_value <= 511))) {\n'
        '      defer_encoding_error(EncodingError::InvalidVgprSourceSelector);\n'
        '    }'
    )
    for arch in (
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
    ):
        operand = (amdgpu_generated_root / arch / 'operand.cpp').read_text()
        assert validation in operand


def test_generated_operand_constructors_preserve_selector_validation(
    amdgpu_generated_root: Path,
):
    literal16_constructor = (
        'Operand::Operand(int size_bits, OperandType opr_type, int encoding_value,\n'
        '                 uint16_t literal16_display_value, bool has_literal16_display)\n'
        '    : Operand(size_bits, opr_type, encoding_value) {'
    )
    for arch in (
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
    ):
        operand = (amdgpu_generated_root / arch / 'operand.cpp').read_text()

        # Check the validation in each overload that can construct a selector.
        def constructor(parameters: str) -> str:
            start = operand.index(f'Operand::Operand(int size_bits, {parameters}')
            return operand[start : operand.index('\n\n', start)]

        ordinary = constructor('OperandType opr_type, int encoding_value)')
        switch = ordinary.split('  switch (opr_type) {\n', 1)[1].split('\n  }', 1)[0]
        assert (
            'defer_encoding_error(EncodingError::InvalidVgprSourceSelector);' in switch
        )
        if _profile_for_arch(arch).uses_packed_16bit_e32_source_selectors:
            packed = constructor('OperandType opr_type, int encoding_value, bool')
            assert switch in packed
            assert 'packed_16bit_source_(packed_16bit_source)' in packed
            assert 'packed_16bit_dst_(packed_16bit_dst)' in packed
            assert (
                'set_register_byte_mask((encoding_value & 128) ? 0xc : 0x3);' in packed
            )
        if arch == 'cdna5':
            for tag, kind in [
                ('UnpackedVgpr', 'OPR_VGPR'),
                ('UnpackedSource', 'OPR_SRC'),
            ]:
                tagged = constructor(f'{tag}, int encoding_value)')
                assert (
                    f'constexpr OperandType opr_type = OperandType::{kind};' in tagged
                )
                assert 'constexpr bool packed_16bit_source = false;' in tagged
                assert 'constexpr bool packed_16bit_dst = false;' in tagged
                case = switch.split(f'case OperandType::{kind}:', 1)[1].split(
                    'break;', 1
                )[0]
                assert 'defer_encoding_error(EncodingError::InvalidSelector);' in case
                assert case in tagged
        assert literal16_constructor in operand


def test_all_mfma_constructors_declare_complete_matrix_register_accesses(
    amdgpu_generated_root: Path,
):
    constructors = 0
    for path in amdgpu_generated_root.glob('*/vop3p.cpp'):
        source = path.read_text()
        for class_name in re.findall(r'(\w+)::\1\(const MachineInst \*inst\)', source):
            body = _generated_constructor_body(source, class_name)
            if 'flags_ |= MFMA;' not in body:
                continue
            constructors += 1
            assert 'MATRIX_REGISTER_ACCESSES' in body, (path, class_name)
            assert 'DIRECT_REGISTER_ACCESSES' in body, (path, class_name)
    assert constructors > 100


def test_cdna5_explicit_matrix_register_accesses(amdgpu_generated_root: Path):
    source = (amdgpu_generated_root / 'cdna5' / 'vop3p.cpp').read_text()
    dense = sparse = 0
    flag = 'EXPLICIT_REGISTER_ACCESSES'
    for name in re.findall(r'(\w+)::\1\(const MachineInst \*inst\)', source):
        if name.startswith('VWmma'):
            dense += 1
            assert flag in _generated_constructor_body(source, name)
        elif name.startswith('VSwmmac'):
            sparse += 1
            assert flag not in _generated_constructor_body(source, name)
    assert dense and sparse


def test_mfma_broadcast_metadata_excludes_fields_with_other_meanings(
    amdgpu_generated_root: Path,
):
    broadcast_forms = 0
    for arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4'):
        header = (amdgpu_generated_root / arch / 'vop3p.h').read_text()
        for name, base, body in _generated_opcode_classes(header):
            if base != 'Vop3pMfma':
                continue
            single_batch_i8 = (
                arch == 'cdna4' and name.startswith('VMfmaI32') and 'bI8' not in name
            )
            broadcasts = name.startswith(('VMfmaF32', 'VMfmaI32')) and (
                'F8f6f4' not in name and not single_batch_i8
            )
            assert ('modifiers.mfma = mfma_broadcast();' in body) == broadcasts, (
                arch,
                name,
            )
            if broadcasts:
                broadcast_forms += 1
                gfx950_f32 = arch == 'cdna4' and name.endswith('F32Vop3pMfma')
                rows = int(re.search(r'VMfma[FI]32(\d+)x', name)[1])
                batched = re.search(r'x\d+(?:2|4|16)b', name) is not None
                block_lanes = (
                    rows
                    if arch == 'cdna2'
                    or gfx950_f32
                    or (arch in ('cdna3', 'cdna4') and batched)
                    else 0
                )
                assert (
                    'return {static_cast<uint8_t>(inst_.cbsz), '
                    'static_cast<uint8_t>(inst_.abid), '
                    f'static_cast<uint8_t>(inst_.blgp), {block_lanes}, {str(gfx950_f32).lower()}'
                ) in ' '.join(body.split())
    assert broadcast_forms > 80


def test_cdna4_mfma_f8f6f4_decodes_dense_and_exact_abid1_scaled_encodings(
    amdgpu_generated_root: Path,
):
    decoder = (amdgpu_generated_root / 'cdna4' / 'decoder.cpp').read_text()
    header = (amdgpu_generated_root / 'cdna4' / 'vop3p.h').read_text()
    source = (amdgpu_generated_root / 'cdna4' / 'vop3p.cpp').read_text()
    exec_source = (amdgpu_generated_root / 'cdna4' / 'vop3p_exec.cpp').read_text()

    assert 'VMfmaScaleF3216x16x128F8f6f4Vop3px2>(opcode)' in decoder
    assert 'VMfmaScaleF3232x32x64F8f6f4Vop3px2>(opcode)' in decoder
    assert 'isLegalMfmaScaleF8f6f4Selector(uint32_t selector)' in decoder
    assert 'selector >= 240 && selector <= 248' in decoder
    assert 'selector >= 256 && selector <= 511' in decoder
    assert 'auto abid2 = (opcode[2] >> 11) & 0xFu;' in decoder
    assert (
        'return enc2 == VOP3P_MFMA_ENC && (op2 == 45 || op2 == 46) && abid2 == 1u;'
        in decoder
    )
    assert 'decodeCdna4MfmaF8f6f4Suffix' in decoder
    assert (
        'DecodeResult DecoderImpl::decodeVop3pX2Prefix(const MachineInst *opcode,'
        in decoder
    )
    assert 'return decodeInvalid(opcode, emit_error);' in decoder
    assert 'reinterpret_cast<const Vop3pMfma::OpEncoding *>(opcode)' in decoder
    assert 'isLegalMfmaF8f6f4Format(uint32_t format)' in decoder
    assert (
        'op.abid != 0u || !isLegalMfmaF8f6f4Format(op.cbsz) || '
        '!isLegalMfmaF8f6f4Format(op.blgp)' in decoder
    )
    assert (
        'return std::make_unique<VMfmaF3216x16x128F8f6f4Vop3pMfma>(opcode);' in decoder
    )
    assert (
        'return std::make_unique<VMfmaF3232x32x64F8f6f4Vop3pMfma>(opcode);' in decoder
    )
    assert 'if (!isValidMfmaScaleF8f6f4(opcode))' in decoder
    assert 'return false;' in decoder
    assert 'neg_hi' not in decoder
    assert 'wmma_c_modifier' not in exec_source
    assert 'class VMfmaScaleF3216x16x128F8f6f4Vop3px2 : public Vop3pMfma' in header
    assert 'class VMfmaScaleF3232x32x64F8f6f4Vop3px2 : public Vop3pMfma' in header
    for class_name, mnemonic in (
        (
            'VMfmaScaleF3216x16x128F8f6f4Vop3px2',
            'v_mfma_scale_f32_16x16x128_f8f6f4',
        ),
        (
            'VMfmaScaleF3232x32x64F8f6f4Vop3px2',
            'v_mfma_scale_f32_32x32x64_f8f6f4',
        ),
    ):
        wrapper = _generated_constructor_body(source, class_name)
        assert f'Vop3pMfma("{mnemonic}"' in wrapper
        assert f'InstructionExecutionId::{class_name}' in wrapper
        assert wrapper.count('OperandType::OPR_SRC_SIMPLE') == 2
        assert 'reinterpret_cast<const OpEncoding *>(inst)->src0' in wrapper
        assert 'reinterpret_cast<const OpEncoding *>(inst)->src1' in wrapper
        assert 'raw_words_{inst[0], inst[1], inst[2], inst[3]}' in wrapper
        assert 'src_operands_[3] = &scale_src0;' in wrapper
        assert 'src_operands_[4] = &scale_src1;' in wrapper
        assert 'num_src_ = 5;' in wrapper
        assert f'void {class_name}::execute_impl' in exec_source
    assert 'has_vop3px2_prefix' not in header
    assert 'has_vop3px2_prefix' not in source
    assert 'cdna4_matrix_fmt_element_bits' in source
    assert 'cdna4_matrix_fmt_element_bits(fmt) / 64' in source

    for arch in (
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna5',
        'rdna1',
        'rdna2',
        'rdna3',
        'rdna3_5',
        'rdna4',
    ):
        arch_root = amdgpu_generated_root / arch
        combined = '\n'.join(
            (arch_root / rel).read_text()
            for rel in ('decoder.cpp', 'vop3p.h', 'vop3p.cpp', 'vop3p_exec.cpp')
            if (arch_root / rel).exists()
        )
        assert 'VMfmaScaleF32' not in combined
        assert 'decodeVop3pX2Prefix' not in combined
        assert 'decodeCdna4MfmaF8f6f4Suffix' not in combined
        assert 'has_vop3px2_prefix' not in combined
        assert 'exec_f32_scaled_mixed' not in combined
        assert 'v_mfma_scale_f32_16x16x128_f8f6f4' not in combined
        assert 'v_mfma_scale_f32_32x32x64_f8f6f4' not in combined

    mfma16 = source.split(
        'VMfmaF3216x16x128F8f6f4Vop3pMfma::VMfmaF3216x16x128F8f6f4Vop3pMfma'
    )[1].split('void VMfmaF3216x16x128F8f6f4Vop3pMfma::execute_impl')[0]
    mfma16 = ' '.join(mfma16.split())
    assert (
        'cdna4_matrix_fmt_operand_size_bits('
        'reinterpret_cast<const OpEncoding *>(inst)->cbsz, 16, 128)' in mfma16
    )
    assert (
        'cdna4_matrix_fmt_operand_size_bits('
        'reinterpret_cast<const OpEncoding *>(inst)->blgp, 16, 128)' in mfma16
    )

    mfma32 = source.split(
        'VMfmaF3232x32x64F8f6f4Vop3pMfma::VMfmaF3232x32x64F8f6f4Vop3pMfma'
    )[1].split('void VMfmaF3232x32x64F8f6f4Vop3pMfma::execute_impl')[0]
    mfma32 = ' '.join(mfma32.split())
    assert (
        'cdna4_matrix_fmt_operand_size_bits('
        'reinterpret_cast<const OpEncoding *>(inst)->cbsz, 32, 64)' in mfma32
    )
    assert (
        'cdna4_matrix_fmt_operand_size_bits('
        'reinterpret_cast<const OpEncoding *>(inst)->blgp, 32, 64)' in mfma32
    )


def test_generated_atomic_def_use_follows_return_control(
    amdgpu_generated_root: Path,
):
    cdna4_flat = (amdgpu_generated_root / 'cdna4' / 'flat.cpp').read_text()
    cdna4_add = _generated_constructor_body(cdna4_flat, 'FlatAtomicAddX2Flat')
    # The atomic writes memory with OPR_GPUMEM operand as the baseline
    # destination (num_dst_ = 1)
    assert 'dst_operands_[0] = &gpumem;' in cdna4_add
    assert 'num_dst_ = 1;' in cdna4_add
    assert 'if ((inst_.sc0 != 0))' in cdna4_add
    assert 'dst_operands_[num_dst_++] = &vdst;' in cdna4_add

    gfx1250_buffer = (
        amdgpu_generated_root / _generated_dir_name('cdna5') / 'vbuffer.cpp'
    ).read_text()
    gfx1250_add = _generated_constructor_body(
        gfx1250_buffer, 'BufferAtomicAddU32Vbuffer'
    )
    assert 'src_operands_[0] = &vdata;' in gfx1250_add
    # The atomic writes memory with OPR_GPUMEM operand as the destination
    assert 'dst_operands_[0] = &gpumem;' in gfx1250_add
    assert 'num_dst_ = 1;' in gfx1250_add
    assert 'if (amdgpu::gfx12_atomic_returns(inst_.th))' in gfx1250_add
    assert 'dst_operands_[num_dst_++] = &vdata;' in gfx1250_add

    for mnemonic, payload_bits, return_bits in (
        ('BufferAtomicCmpswapB32Vbuffer', 64, 32),
        ('BufferAtomicCmpswapB64Vbuffer', 128, 64),
    ):
        cmpswap = _generated_constructor_body(gfx1250_buffer, mnemonic)
        assert f'vdata({payload_bits}, Operand::UnpackedVgpr{{}},' in cmpswap
        assert f'vdata_return({return_bits}, Operand::UnpackedVgpr{{}},' in cmpswap
        assert 'src_operands_[0] = &vdata;' in cmpswap
        assert 'dst_operands_[num_dst_++] = &vdata_return;' in cmpswap

    for arch, mnemonic, payload_bits, return_bits in (
        ('rdna1', 'BufferAtomicFcmpswapMubuf', 64, 32),
        ('rdna1', 'BufferAtomicFcmpswapX2Mubuf', 128, 64),
        ('rdna2', 'BufferAtomicFcmpswapMubuf', 64, 32),
        ('rdna2', 'BufferAtomicFcmpswapX2Mubuf', 128, 64),
        ('rdna3', 'BufferAtomicCmpswapF32Mubuf', 64, 32),
        ('rdna3_5', 'BufferAtomicCmpswapF32Mubuf', 64, 32),
    ):
        buffer = (amdgpu_generated_root / arch / 'mubuf.cpp').read_text()
        cmpswap = _generated_constructor_body(buffer, mnemonic)
        assert f'vdata({payload_bits}, OperandType::OPR_VGPR' in cmpswap
        status = ' + 32u * inst_.tfe' if arch in ('rdna3', 'rdna3_5') else ''
        assert f'vdata_return({return_bits}{status}, OperandType::OPR_VGPR' in cmpswap
        assert 'src_operands_[0] = &vdata;' in cmpswap
        assert 'dst_operands_[num_dst_++] = &vdata_return;' in cmpswap


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4'])
def test_generated_smem_cmpswap_defines_only_return_width(
    amdgpu_generated_root: Path, arch: str
):
    smem = (amdgpu_generated_root / arch / 'smem.cpp').read_text()
    for mnemonic, payload_bits, return_bits in (
        ('SAtomicCmpswapSmem', 64, 32),
        ('SAtomicCmpswapX2Smem', 128, 64),
    ):
        cmpswap = _generated_constructor_body(smem, mnemonic)
        assert f'sdata({payload_bits}, OperandType::OPR_SREG' in cmpswap
        assert f'sdata_return({return_bits}, OperandType::OPR_SREG' in cmpswap
        assert 'src_operands_[0] = &sdata;' in cmpswap
        assert 'if (inst_.glc != 0)' in cmpswap
        assert 'dst_operands_[num_dst_++] = &sdata_return;' in cmpswap
        assert 'dst_operands_[num_dst_++] = &sdata;' not in cmpswap

    add = _generated_constructor_body(smem, 'SAtomicAddSmem')
    assert 'dst_operands_[num_dst_++] = &sdata;' in add
    assert 'sdata_return' not in add


def test_generated_cdna5_swmmac_tied_destination_metadata(
    amdgpu_generated_root: Path,
):
    profile = Cdna5Profile()
    assert profile.tied_destination_prefixes == ('V_SWMMAC_',)
    assert profile.tied_destination_def_widths == {
        'V_SWMMAC_BF16F32_16X16X64_BF16': 128
    }
    assert Cdna4Profile().tied_destination_prefixes == ()
    assert Cdna4Profile().tied_destination_def_widths == {}

    root = amdgpu_generated_root / _generated_dir_name('cdna5')
    header = (root / 'vop3p.h').read_text()
    source = (root / 'vop3p.cpp').read_text()

    ordinary_forms = (
        ('VSwmmacF3216x16x64F16Vop3p', 256),
        ('VSwmmacF3216x16x64Bf16Vop3p', 256),
        ('VSwmmacF1616x16x64F16Vop3p', 128),
        ('VSwmmacBf1616x16x64Bf16Vop3p', 128),
        ('VSwmmacF3216x16x128Fp8Fp8Vop3p', 256),
        ('VSwmmacF3216x16x128Fp8Bf8Vop3p', 256),
        ('VSwmmacF3216x16x128Bf8Fp8Vop3p', 256),
        ('VSwmmacF3216x16x128Bf8Bf8Vop3p', 256),
        ('VSwmmacF1616x16x128Fp8Fp8Vop3p', 128),
        ('VSwmmacF1616x16x128Fp8Bf8Vop3p', 128),
        ('VSwmmacF1616x16x128Bf8Fp8Vop3p', 128),
        ('VSwmmacF1616x16x128Bf8Bf8Vop3p', 128),
        ('VSwmmacI3216x16x128Iu8Vop3p', 256),
    )
    for class_name, destination_bits in ordinary_forms:
        constructor = _generated_constructor_body(source, class_name)
        assert f'vdst({destination_bits}, Operand::UnpackedVgpr{{}},' in constructor
        assert 'dst_operands_[0] = &vdst;' in constructor
        assert f'void {class_name}::implicit_uses(RegisterSet &uses) const' in source
        assert f'void {class_name}::implicit_use_operands(' in source

    class_name = 'VSwmmacBf16f3216x16x64Bf16Vop3p'
    constructor = _generated_constructor_body(source, class_name)
    assert 'vdst(256, Operand::UnpackedVgpr{},' in constructor
    assert 'vdst_result(128, Operand::UnpackedVgpr{},' in constructor
    assert 'dst_operands_[0] = &vdst_result;' in constructor
    assert 'vdst.set_valu_source_role(amdgpu::VgprMsbRole::Dst);' in constructor
    assert 'vdst_result.set_vgpr_msb_role(amdgpu::VgprMsbRole::Dst);' in constructor
    assert 'src_operands_[0] = &vdst' not in constructor

    declaration = next(
        body
        for name, base, body in _generated_opcode_classes(header)
        if name == class_name and base == 'Vop3p'
    )
    assert 'Operand vdst;' in declaration
    assert 'Operand vdst_result;' in declaration
    assert 'amdgpu::MatrixInputs::Rejected' in declaration
    assert 'amdgpu::MatrixInputs::WiderTied' in declaration
    assert header.count('amdgpu::MatrixInputs::WiderTied') == 1
    assert (
        'void append_dst_operand(std::string &out, uint8_t operand_index)'
        in declaration
    )
    assert 'void implicit_uses(RegisterSet &uses) const override;' in declaration
    assert 'void implicit_use_operands(' in declaration

    render = source.split(f'void {class_name}::append_dst_operand', 1)[1]
    render = render.split('\n}\n', 1)[0]
    assert 'out += vdst.name();' in render

    implicit_uses = source.split(f'void {class_name}::implicit_uses', 1)[1]
    implicit_uses = implicit_uses.split('\n}\n', 1)[0]
    assert 'vdst.to_register_ref()' in implicit_uses
    assert 'uses.expand(*r);' in implicit_uses

    implicit_operands = source.split(f'void {class_name}::implicit_use_operands', 1)[1]
    implicit_operands = implicit_operands.split('\n}\n', 1)[0]
    assert 'operands.push_back(&vdst);' in implicit_operands
    assert 'operands.push_back(&vdst_result);' not in implicit_operands


def test_generated_flat_saddr_null_selector_follows_encoding(
    amdgpu_generated_root: Path,
):
    rdna3_flat = (amdgpu_generated_root / 'rdna3' / 'flat.cpp').read_text()
    assert 'inst_.saddr != 0x7C' in rdna3_flat
    assert 'inst_.saddr != 127' in rdna3_flat
    assert 'inst_.saddr != OPR_SREG_NULL' not in rdna3_flat
    assert (
        'if (inst_.seg != 2) {\n'
        '    src_operands_[num_src_++] = &flat_scratch;\n'
        '  }' in rdna3_flat
    )

    gfx1250_root = amdgpu_generated_root / _generated_dir_name('cdna5')
    gfx1250_vflat = (gfx1250_root / 'vflat.cpp').read_text()
    gfx1250_vglobal = (gfx1250_root / 'vglobal.cpp').read_text()
    assert 'inst_.saddr != OPR_SREG_NULL' in gfx1250_vflat
    assert 'inst_.saddr != OPR_SREG_NULL' in gfx1250_vglobal


def test_conditional_wave_mask_reads_use_decoded_operands(amdgpu_generated_root: Path):
    source = (amdgpu_generated_root / 'rdna2' / 'vop3_exec.cpp').read_text()
    body = _generated_function_body(source, 'void VCndmaskB32Vop3::execute_impl')
    assert 'read_wave_mask_scalar(src2, wf)' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_cndmask_b32_w32')
    shared = (amdgpu_generated_root / 'shared' / 'execute_shared.h').read_text()
    assert 'read_wave_mask_scalar(src2, wf)' not in shared


def _preserved_dst_codegen(*, uses_vgpr_msb_indexing: bool, supports_dpp: bool):
    """Bare CodeGenerator wired just enough to exercise the two implicit hooks."""
    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name='cdna5',
        profile=SimpleNamespace(uses_vgpr_msb_indexing=uses_vgpr_msb_indexing),
    )
    codegen._supports_vop_dpp_encoding = lambda enc_name: supports_dpp
    return codegen


@pytest.mark.parametrize('supports_dpp', [False, True])
@pytest.mark.parametrize(
    'enc_name',
    [
        'ENC_VOP1',
        'ENC_VOP2',
        'ENC_VOP3',
        'ENC_VOP3P',
        'VOP3_SDST_ENC',
        'ENC_VOPC',
        'ENC_FLAT',
        'ENC_SOP1',
    ],
)
@pytest.mark.parametrize('enc_field_names', [frozenset({'vdst'}), frozenset()])
def test_implicit_use_hooks_agree_on_preserved_dst_applicability(
    enc_name, enc_field_names, supports_dpp
):
    """implicit_uses() and implicit_use_operands() must cover the same encodings.

    On gfx1250 InstDefUse clears the VGPR class from the flat implicit_uses()
    result and sources banked VGPR reads solely from implicit_use_operands(), so
    an encoding covered by one hook but not the other silently disappears from
    liveness. Both bodies come from one shared predicate; this pins that so a
    future edit to only one side fails here instead of deleting a preserve-read.
    """
    codegen = _preserved_dst_codegen(
        uses_vgpr_msb_indexing=True, supports_dpp=supports_dpp
    )
    inst_enc = SimpleNamespace(enc_name=enc_name)
    fields = set(enc_field_names)

    uses_body = codegen._encoding_implicit_uses_impl(inst_enc, fields)
    operands_body = codegen._encoding_implicit_use_operands_impl(inst_enc, fields)

    # The FLAT saddr read has no backing Operand, so it is intentionally
    # exclusive to implicit_uses(); compare only the preserved-dst predicate.
    preserved_dst_uses = 'num_dst_operands()' in uses_body
    preserved_dst_operands = 'num_dst_operands()' in operands_body
    assert preserved_dst_uses == preserved_dst_operands, (
        f'{enc_name}: implicit_uses={preserved_dst_uses} but '
        f'implicit_use_operands={preserved_dst_operands}'
    )
    if preserved_dst_uses:
        # Identical guard, differing only in how the destination is reported.
        assert uses_body.replace('uses.expand(*ref);', 'X') == operands_body.replace(
            'operands.push_back(dst);', 'X'
        )


def test_implicit_use_operands_is_gated_to_vgpr_msb_profiles():
    """Only profiles with MODE-controlled VGPR banking get the operand hook."""
    inst_enc = SimpleNamespace(enc_name='ENC_VOP1')
    fields = {'vdst'}

    banked = _preserved_dst_codegen(uses_vgpr_msb_indexing=True, supports_dpp=True)
    assert banked._encoding_implicit_use_operands_impl(inst_enc, fields)

    # The predicate itself is profile-independent; the emission site is what is
    # gated, so assert the generated text agrees (see the generated-file test).
    assert banked._encoding_implicit_uses_impl(inst_enc, fields)


def test_only_gfx1250_generates_implicit_use_operands_overrides(
    amdgpu_generated_root: Path,
):
    """The operand hook is emitted for gfx1250 and nowhere else.

    InstDefUse consults implicit_use_operands() only on the vgpr_msb != nullptr
    path, so overrides on other architectures are dead generated/compiled/vtable
    weight.
    """
    gfx1250_hits = sum(
        path.read_text().count('implicit_use_operands')
        for path in (amdgpu_generated_root / _generated_dir_name('cdna5')).rglob('*')
        if path.is_file() and path.suffix in ('.h', '.cpp')
    )
    assert gfx1250_hits > 0, 'gfx1250 must still emit the operand-backed hook'

    for arch in (
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
        'rdna1',
        'rdna2',
        'rdna3',
        'rdna3_5',
        'rdna4',
    ):
        arch_root = amdgpu_generated_root / arch
        if not arch_root.is_dir():
            continue
        offenders = [
            path.relative_to(amdgpu_generated_root).as_posix()
            for path in arch_root.rglob('*')
            if path.is_file()
            and path.suffix in ('.h', '.cpp')
            and 'implicit_use_operands' in path.read_text()
        ]
        assert not offenders, (
            f'{arch} has no VGPR-MSB banking, so implicit_use_operands() overrides '
            f'are dead weight: {offenders}'
        )


def test_generated_smem_rejects_invalid_complete_scalar_selector_ranges(
    amdgpu_generated_root: Path,
):
    """SMEM must issue only after complete address and data ranges validate."""
    for arch in (
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
        'gfx1250',
        'rdna1',
        'rdna2',
        'rdna3',
        'rdna3_5',
        'rdna4',
    ):
        smem_exec = (
            _execution_source_path(
                amdgpu_generated_root / _generated_dir_name(arch) / 'smem.cpp',
                _profile_for_arch(arch),
            )
        ).read_text()
        assert (
            'auto dst_register = amdgpu::resolve_scalar_destination_range(wf,'
            in smem_exec
        )
        assert 'd->dst_register = *dst_register;' in smem_exec
        assert 'auto address = smem_calculate_address(' in smem_exec
        assert 'if (!address)' in smem_exec
        for store in re.findall(
            r'void S(?:Buffer|Scratch)?Store\w+::execute_impl\([^)]*\) \{(.*?)\n\}',
            smem_exec,
            re.DOTALL,
        ):
            assert 'const uint32_t sdata_sel = inst_.sdata;' in store
            assert (
                'auto src_register = amdgpu::resolve_scalar_register_range(wf,' in store
            )
            assert 'read_scalar_register(wf, *src_register, i)' in store


@pytest.mark.parametrize(
    'src_file,class_name,dst_name',
    [
        ('vbuffer.cpp', 'BufferLoadD16U8Vbuffer', 'vdata'),
        ('vds.cpp', 'DsLoadU8D16Vds', 'vdst'),
        ('vflat.cpp', 'FlatLoadD16U8Vflat', 'vdst'),
        ('vglobal.cpp', 'GlobalLoadD16U8Vglobal', 'vdst'),
        ('vscratch.cpp', 'ScratchLoadD16U8Vscratch', 'vdst'),
    ],
)
def test_gfx1250_d16_load_does_not_preserve_destination(
    gfx1250_generated_root: Path, src_file, class_name, dst_name
):
    """A gfx1250 D16 load zero-fills rather than preserve-reading its destination.

    Cover every generated memory family because each independently emits its
    instruction class and hidden-use overrides.
    """
    cpp = (gfx1250_generated_root / src_file).read_text()
    ctor = _generated_constructor_body(cpp, class_name)

    assert f'dst_operands_[0] = &{dst_name};' in ctor
    assert not re.search(rf'src_operands_\[[^\]]*\]\s*=\s*&{dst_name};', ctor)

    uses_override = f'void {class_name}::implicit_uses(RegisterSet &uses) const'
    operands_override = f'void {class_name}::implicit_use_operands('
    assert uses_override not in cpp
    assert operands_override not in cpp


def test_cdna4_d16_load_does_not_preserve_destination(
    amdgpu_generated_root: Path,
):
    """CDNA4 D16 loads are full VGPR writes because gfx950 enables SRAM ECC."""
    cpp = (amdgpu_generated_root / 'cdna4' / 'mubuf.cpp').read_text()
    class_name = 'BufferLoadUbyteD16Mubuf'
    ctor = _generated_constructor_body(cpp, class_name)

    assert 'if (!inst_.lds)' in ctor
    assert 'dst_operands_[num_dst_++] = &vdata;' in ctor
    assert not re.search(r'src_operands_\[[^\]]*\]\s*=\s*&vdata;', ctor)
    assert f'void {class_name}::implicit_uses(RegisterSet &uses) const' not in cpp


@pytest.mark.parametrize(
    'arch,profile_type,instruction_name,operation',
    [
        ('cdna1', Cdna1Profile, 'GLOBAL_ATOMIC_PK_ADD_F16', 'pk_add_f16'),
        ('cdna2', Cdna2Profile, 'GLOBAL_ATOMIC_PK_ADD_F16', 'pk_add_f16'),
        ('cdna1', Cdna1Profile, 'GLOBAL_ATOMIC_ADD_F32', 'fadd'),
        ('rdna2', Rdna2Profile, 'GLOBAL_ATOMIC_CSUB', 'sub_clamp'),
        ('rdna3', Rdna3Profile, 'GLOBAL_ATOMIC_CSUB_U32', 'sub_clamp'),
        ('rdna3_5', Rdna3_5Profile, 'GLOBAL_ATOMIC_CSUB_U32', 'sub_clamp'),
    ],
)
def test_global_only_atomics_retain_segment_and_semantics(
    arch, profile_type, instruction_name, operation
):
    spec = Parser(str(_mrisa_dir() / f'amdgpu_isa_{arch}.xml'), profile_type()).parse()
    matches = [
        inst
        for enc in spec.inst_encodings
        for inst in enc.insts
        if inst.name == instruction_name
    ]
    assert len(matches) == 1
    inst = matches[0]
    assert inst.enc_name == 'ENC_FLAT'
    assert inst.required_flat_segment == 2
    sem = derive_all_semantics(spec).instructions[instruction_name]
    assert sem.semantic_class == 'flat_atomic'
    assert sem.operation == operation
    assert sem.elem_size == 4
    assert sem.num_elems == 1
    assert any(
        entry is not None
        and (
            entry.inst_name == inst.fmt_name
            or f'decode{inst.fmt_name}' in (entry.sub_decode_funcs or [])
        )
        for entry in spec.primary_decode_table
    )


@pytest.mark.parametrize('profile_type', [Cdna5Profile, Rdna4Profile])
@pytest.mark.parametrize('returning', [False, True])
def test_ds_subtraction_keeps_underflow_policy(profile_type, returning):
    suffix = '_RTN_U32' if returning else '_U32'
    for name, operation in (
        ('DS_SUB', 'sub'),
        ('DS_COND_SUB', 'cond_sub'),
        ('DS_SUB_CLAMP', 'sub_clamp'),
    ):
        sem = derive_semantics(name + suffix, 'ENC_VDS', profile_type())
        assert sem is not None
        assert sem.operation == operation


@pytest.mark.parametrize('arch_name', ['cdna3', 'rdna4'])
@pytest.mark.parametrize(
    'name',
    [
        'V_FREXP_EXP_I16_F16',
        'V_FREXP_EXP_I32_F32',
        'V_FREXP_EXP_I32_F64',
        'V_CVT_NORM_I16_F16',
        'V_CVT_NORM_U16_F16',
    ],
)
def test_vop3_integer_results_ignore_output_modifiers(
    amdgpu_generated_root, execute_shared_path, arch_name, name
):
    sem = derive_semantics(name, 'ENC_VOP3', _profile_for_arch(arch_name))
    assert sem is not None and sem.operation in INTEGER_RESULT_OPERATIONS
    class_name = ''.join(part.title() for part in name.split('_')) + 'Vop3'
    vop3 = (amdgpu_generated_root / arch_name / 'vop3_exec.cpp').read_text()
    start = vop3.index(f'void {class_name}::execute_impl(')
    body = vop3[start : vop3.index('\n}\n', start)]
    shared = f'execute_{name.lower()}_vop3('
    if shared in body:
        source = execute_shared_path.read_text()
        start = source.index(f'inline void {shared}')
        body = source[start : source.index('\n}\n', start)]
    # RDNA4 CVT_NORM and FREXP_EXP return integers but forward encoded CLAMP and OMOD, which
    # gate their exception causes.
    gates_status = arch_name == 'rdna4' and name.startswith(
        ('V_CVT_NORM_', 'V_FREXP_EXP_')
    )
    assert ('inst_.omod' in body) == gates_status
    assert ('inst_.clamp' in body) == gates_status
    assert 'output_modifier' not in body
    assert 'f32_to_f16' not in body


@pytest.mark.parametrize(
    'arch,profile_type', [('cdna3', CdnaProfile), ('cdna4', Cdna4Profile)]
)
def test_scratch_lds_and_global_lds_share_opcode_dispatch(arch, profile_type):
    spec = Parser(str(_mrisa_dir() / f'amdgpu_isa_{arch}.xml'), profile_type()).parse()
    semantics = derive_all_semantics(spec)
    flat = spec.encoding_map['ENC_FLAT']
    for opcode in range(38, 43):
        instructions = [inst for inst in flat.insts if inst.opcode == opcode]
        assert {inst.required_flat_segment for inst in instructions} == {1, 2}
        scratch = next(inst for inst in instructions if inst.required_flat_segment == 1)
        global_lds = next(
            inst for inst in instructions if inst.required_flat_segment == 2
        )
        assert semantics.instructions[scratch.name].semantic_class == 'scratch_load_lds'
        assert (
            semantics.instructions[global_lds.name].semantic_class == 'global_load_lds'
        )
        assert any(
            entry and f'decodeFlatSegment{opcode}' in (entry.sub_decode_funcs or [])
            for entry in spec.primary_decode_table
        )


@pytest.mark.parametrize(
    'name',
    ['V_WMMA_F32_16X16X16_F16', 'V_WMMA_I32_16X16X64_IU8', 'V_SWMMAC_F32_16X16X32_F16'],
)
def test_opted_in_fixed_wave_matrix_layout_is_rejected(name):
    profile = _matrix_profile(
        matrix_layout=MatrixLayout.WMMA_SPLIT_K,
        swmmac_layout=SwmmacLayout.FIXED_WAVE,
        wave_size=32,
        wave_size_max=32,
        uses_rj_arith_matrix=True,
    )
    message = (
        'Unsupported rj-arith sparse layout'
        if name.startswith('V_SWMMAC_')
        else f'Missing rj-arith matrix binding.*{name}'
    )
    with pytest.raises(ValueError, match=message):
        _gen_mfma(Instruction(name, 'ENC_VOP3P', 0, []), 'fixed_wave', profile)


@pytest.mark.parametrize('count,opcode', [(3, 126), (4, 125)])
def test_cdna4_wide_global_lds_load_semantics(count, opcode):
    spec = Parser(str(_mrisa_dir() / 'amdgpu_isa_cdna4.xml'), Cdna4Profile()).parse()
    name = f'GLOBAL_LOAD_LDS_DWORDX{count}'
    inst = next(
        inst for inst in spec.encoding_map['ENC_FLAT'].insts if inst.name == name
    )
    assert inst.opcode == opcode
    assert inst.required_flat_segment == 2
    sem = derive_all_semantics(spec).instructions[name]
    assert sem.semantic_class == 'global_load_lds'
    assert sem.elem_size == 4
    assert sem.num_elems == count
    assert not sem.sign_extend
    generator = CodeGenerator(spec, '', derive_all_semantics(spec))
    body = generator._gen_flat_load([], [], sem)
    assert f'd->num_elems = {count};' in body
    assert f'+ offset, {count * 4}, 16);' in body
    assert 'd->lds_dst = true;' in body
    assert 'dst_reg_base' not in body


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'cdna3', 'cdna4'])
@pytest.mark.parametrize('format', ['F16', 'BF16'])
@pytest.mark.parametrize(
    'shape', ['32X32X4_2B', '16X16X4_4B', '4X4X4_16B', '32X32X8', '16X16X16']
)
def test_half_mfma_migration_retains_bank_resolution(arch, format, shape):
    if format == 'BF16' and arch in ('cdna1', 'cdna2'):
        dimensions, *batch_suffix = shape.split('_')
        dimensions = dimensions.rsplit('X', 1)
        shape = 'X'.join([dimensions[0], str(int(dimensions[1]) // 2)])
        if batch_suffix:
            shape += '_' + batch_suffix[0]
    name = f'V_MFMA_F32_{shape}_{format}'
    m = int(shape.split('X')[0])
    batch = int(shape.split('_')[1][:-1]) if '_' in shape else 1
    destination = Operand(
        'vdst', m * m * batch // 2, 'OPR_VGPR', False, True, False, False, 0
    )
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'},
    )
    assert 'amdgpu::arith::exec_dense_fp_matrix<' in body
    assert ('wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL' in body) == (
        arch == 'cdna3' or arch == 'cdna4' and format == 'BF16'
    )
    assert 'inst_.acc_cd' in body
    assert f'{arch}::resolve_acc' in body
    target = (
        '_gfx908'
        if arch == 'cdna1'
        else ('_gfx90a' if arch == 'cdna2' else ('_gfx950' if arch == 'cdna4' else ''))
    )
    assert_routes_symbol(body, 'rj_internal_arith_' + name.lower() + '_w64' + target)
    assert 'arithmetic_flags()' in body
    assert 'inst_.cbsz' in body and 'inst_.abid' in body and 'inst_.blgp' in body
    assert 'std::optional<uint32_t>(const_acc)' in body
    if arch == 'cdna2':
        assert 'fp_denorm_mode_f32()' not in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
@pytest.mark.parametrize('m,k', [(16, 8), (32, 4)])
def test_xf32_mfma_library_dispatch(arch, m, k):
    name = f'V_MFMA_F32_{m}X{m}X{k}_XF32'
    destination = Operand('vdst', m * m // 2, 'OPR_VGPR', False, True, False, False, 0)
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'},
    )
    assert f'exec_dense_fp_matrix<2, {m * m // 64}, 64>' in body
    suffix = '_gfx950' if arch == 'cdna4' else ''
    assert f'rj_internal_arith_{name.lower()}_w64{suffix},' in body
    assert 'inst_.acc_cd' in body
    assert ('wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL' in body) == (arch == 'cdna3')


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
@pytest.mark.parametrize('formats', ['FP8_FP8', 'FP8_BF8', 'BF8_FP8', 'BF8_BF8'])
@pytest.mark.parametrize('m,k', [(16, 32), (32, 16)])
def test_fp8_mfma_library_dispatch_distinguishes_fnuz_and_ocp(arch, formats, m, k):
    name = f'V_MFMA_F32_{m}X{m}X{k}_{formats}'
    destination = Operand('vdst', m * m // 2, 'OPR_VGPR', False, True, False, False, 0)
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'},
    )
    suffix = '_gfx950' if arch == 'cdna4' else ''
    assert f'rj_internal_arith_{name.lower()}_w64{suffix},' in body
    assert f'exec_dense_fp_matrix<2, {m * m // 64}, 64>' in body
    assert 'inst_.acc_cd' in body
    assert ('wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL' in body) == (arch == 'cdna3')


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
@pytest.mark.parametrize(
    'm,k,batch', [(32, 1, 2), (16, 1, 4), (4, 1, 16), (32, 2, 1), (16, 4, 1)]
)
def test_f32_mfma_library_dispatch(arch, m, k, batch):
    suffix = f'_{batch}B' if batch > 1 else ''
    name = f'V_MFMA_F32_{m}X{m}X{k}{suffix}_F32'
    destination = Operand(
        'vdst', m * m * batch // 2, 'OPR_VGPR', False, True, False, False, 0
    )
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'},
    )
    assert f'exec_dense_fp_matrix<1, {m * m * batch // 64}, 64>' in body
    target_suffix = '_gfx950' if arch == 'cdna4' else ''
    assert f'rj_internal_arith_{name.lower()}_w64{target_suffix},' in body
    assert ('wf.fp_denorm_mode_f32()' in body) == (arch == 'cdna4')
    assert 'inst_.acc_cd' in body


def test_f32_gfx1250_wmma_library_dispatch():
    destination = Operand('vdst', 256, 'OPR_VGPR', False, True, False, False, 0)
    body = _gen_mfma(
        Instruction('V_WMMA_F32_16X16X4_F32', 'ENC_VOP3P', 0, [destination]),
        'cdna5',
    )
    assert 'exec_dense_fp_matrix<2, 8, 32>' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_wmma_f32_16x16x4_f32_w32')


@pytest.mark.parametrize('arch', ['cdna2', 'cdna3', 'cdna4'])
@pytest.mark.parametrize('m,batch', [(16, 1), (4, 4)])
def test_f64_mfma_library_dispatch(arch, m, batch):
    suffix = '_4B' if batch == 4 else ''
    name = f'V_MFMA_F64_{m}X{m}X4{suffix}_F64'
    outputs = m * m * batch // 32
    destination = Operand(
        'vdst', outputs * 32, 'OPR_VGPR', False, True, False, False, 0
    )
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'},
    )
    assert f'exec_dense_fp_matrix<2, {outputs}, 64, {outputs}, false, true>' in body
    target_suffix = '_gfx950' if arch == 'cdna4' else ''
    assert f'rj_internal_arith_{name.lower()}_w64{target_suffix},' in body
    if arch == 'cdna2':
        assert 'cu.arithmetic_flags(), 0u' in body
        assert 'inst_.blgp' not in body
    else:
        assert 'cu.arithmetic_flags(), inst_.blgp' in body
    assert ('inst_.cbsz' in body) == (arch == 'cdna4')
    assert 'inst_.acc_cd' in body
    assert 'amdgpu::RegisterAccess(wf).read_scalar64(src2)' in body
    assert 'std::optional<uint64_t> inline_c' in body


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
@pytest.mark.parametrize(
    'm,k,batch',
    [
        (32, 4, 2),
        (16, 4, 4),
        (4, 4, 16),
        (32, 16, 1),
        (16, 32, 1),
        (16, 64, 1),
        (32, 32, 1),
    ],
)
def test_dense_integer_mfma_library_dispatch(arch, m, k, batch):
    if arch == 'cdna3' and (m, k) in {(16, 64), (32, 32)}:
        pytest.skip('These two shapes were introduced on gfx950')
    suffix = f'_{batch}B' if batch > 1 else ''
    name = f'V_MFMA_I32_{m}X{m}X{k}{suffix}_I8'
    outputs = m * m * batch // 64
    destination = Operand(
        'vdst', outputs * 32, 'OPR_VGPR', False, True, False, False, 0
    )
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'},
    )
    assert f'exec_dense_fp_matrix<{m*k*batch//256}, {outputs}, 64>' in body
    assert 'wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL' in body
    api_suffix = (
        '_gfx950'
        if arch == 'cdna4' and (m, k, batch) in {(32, 16, 1), (16, 32, 1)}
        else ''
    )
    assert f'rj_internal_arith_{name.lower()}_w64{api_suffix},' in body
    assert 'inst_.cbsz' in body and 'inst_.blgp' in body and 'inst_.acc_cd' in body
    assert 'mfma_broadcast()' in body


@pytest.mark.parametrize('arch,target', [('cdna1', 'gfx908'), ('cdna2', 'gfx90a')])
@pytest.mark.parametrize(
    'm,k,batch', [(32, 4, 2), (16, 4, 4), (4, 4, 16), (32, 8, 1), (16, 16, 1)]
)
def test_older_integer_mfma_keeps_target_controls(arch, target, m, k, batch):
    name = f'V_MFMA_I32_{m}X{m}X{k}I8'
    outputs = m * m * batch // 64
    destination = Operand(
        'vdst', outputs * 32, 'OPR_VGPR', False, True, False, False, 0
    )
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'} if arch == 'cdna2' else set(),
    )
    batch_suffix = f'_{batch}b' if batch > 1 else ''
    assert_routes_symbol(
        body, f'rj_internal_arith_v_mfma_i32_{m}x{m}x{k}{batch_suffix}_i8_w64_{target}'
    )
    assert f'exec_dense_fp_matrix<{m*k*batch//256}, {outputs}, 64>' in body
    # MI210 saturates the I32 sum under MODE.FP16_OVFL; gfx908 has no capture and wraps.
    assert ('wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL' in body) == (arch == 'cdna2')
    assert 'mfma_broadcast()' in body
    assert 'std::optional<uint32_t>(const_acc)' in body


def test_dense_integer_gfx1250_wmma_library_dispatch():
    destination = Operand('vdst', 256, 'OPR_VGPR', False, True, False, False, 0)
    body = _gen_mfma(
        Instruction('V_WMMA_I32_16X16X64_IU8', 'ENC_VOP3P', 0, [destination]), 'cdna5'
    )
    assert 'exec_dense_fp_matrix<8, 8, 32>' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_wmma_i32_16x16x64_iu8_w32')
    assert 'inst_.neg & 3' in body and 'RJ_INTERNAL_ARITH_WMMA_CLAMP' in body


@pytest.mark.parametrize('m,k,outputs', [(16, 128, 4), (32, 64, 16)])
def test_cdna4_mixed_mfma_delegates_with_independent_operand_widths(m, k, outputs):
    body = _gen_mfma(
        Instruction(f'V_MFMA_F32_{m}X{m}X{k}_F8F6F4', 'ENC_VOP3P_MFMA', 0, []), 'cdna4'
    )
    assert_routes_symbol(body, f'rj_internal_arith_v_mfma_f32_{m}x{m}x{k}_f8f6f4_w64')
    assert f'exec_dense_fp_matrix<8, {outputs}, 64>' in body
    assert 'wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL : 0' in body
    assert 'registers_for(inst_.cbsz), registers_for(inst_.blgp)' in body
    assert 'inst_.cbsz > 4 || inst_.blgp > 4' in body
    assert 'RJ_INTERNAL_ARITH_MATRIX_FORMAT_B_SHIFT' in body


@pytest.mark.parametrize(
    'arch,m,k',
    [
        ('cdna3', 16, 64),
        ('cdna3', 32, 32),
        ('cdna4', 16, 64),
        ('cdna4', 32, 32),
        ('cdna4', 16, 128),
        ('cdna4', 32, 64),
    ],
)
def test_sparse_integer_mfma_library_dispatch(arch, m, k):
    name = f'V_SMFMAC_I32_{m}X{m}X{k}_I8'
    destination = Operand('vdst', m * m // 2, 'OPR_VGPR', False, True, False, False, 0)
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'},
    )
    assert f'exec_sparse_matrix<{m*k//512}, {m*k//256}, {m*m//64}, 1, 64>' in body
    api_suffix = '_gfx950' if arch == 'cdna4' and m * k == 1024 else ''
    assert f'rj_internal_arith_{name.lower()}_w64{api_suffix},' in body
    assert 'inst_.cbsz' in body and 'inst_.abid' in body and 'inst_.acc_cd' in body


def test_sparse_integer_gfx1250_wmma_library_dispatch():
    destination = Operand('vdst', 256, 'OPR_VGPR', False, True, False, False, 0)
    body = _gen_mfma(
        Instruction('V_SWMMAC_I32_16X16X128_IU8', 'ENC_VOP3P', 0, [destination]),
        'cdna5',
    )
    assert 'exec_sparse_matrix<8, 16, 8, 2, 32>' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_swmmac_i32_16x16x128_iu8_w32')


@pytest.mark.parametrize('arch,suffix', [('cdna3', ''), ('cdna4', '_gfx950')])
@pytest.mark.parametrize(
    'name,out_regs',
    [
        ('V_SMFMAC_F32_16X16X32_F16', 4),
        ('V_SMFMAC_F32_16X16X32_BF16', 4),
        ('V_SMFMAC_F32_32X32X16_F16', 16),
        ('V_SMFMAC_F32_32X32X16_BF16', 16),
        ('V_SMFMAC_F32_16X16X64_FP8_BF8', 4),
    ],
)
def test_sparse_fp8_library_uses_architecture_specific_encoding(
    arch, suffix, name, out_regs
):
    body = _gen_mfma(Instruction(name, 'ENC_VOP3P_MFMA', 0, []), arch)
    assert f'rj_internal_arith_{name.lower()}_w64{suffix},' in body
    assert f'exec_sparse_matrix<2, 4, {out_regs}, 1, 64>' in body
    assert 'inst_.cbsz | (uint64_t(inst_.abid) << 3)' in body
    flags = 'cu.arithmetic_flags() | (wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL : 0)'
    assert f'{flags}, controls, dst, s0b, s1b, idx' in body


def test_gfx1250_mullit_reuses_gfx12_mode_aware_adapter():
    from amdisa.codegen.execute.rj_arith_graphics import gen_mullit

    for arch in ('cdna3', 'cdna4', 'cdna5'):
        ctx = SimpleNamespace(
            arch_name=arch,
            inst=SimpleNamespace(name='V_MULLIT_F32'),
            dst_ops=['vdst'],
            src_ops=['src0', 'src1', 'src2'],
            is_vop3=True,
        )
        body = gen_mullit(ctx)
        if arch == 'cdna5':
            assert_routes_to(body, 'rj_internal_arith_v_mullit_f32', '_gfx1250')
            assert 'src0, src1, src2, false' in body
        else:
            assert body is None


def test_gfx1250_index_generation_uses_scalar_selector_library_bridge():
    from amdisa.codegen.execute.rj_arith_lane import gen_lane, LANE_HEADER_NAMES
    from types import SimpleNamespace

    ctx = SimpleNamespace(
        arch_name='cdna5',
        inst=SimpleNamespace(name='V_PERMLANE_IDX_GEN_B32'),
        dst_ops=['vdst'],
        src_ops=['src0', 'src1'],
    )
    assert (
        gen_lane(ctx)
        == '  amdgpu::arith::execute_permlane_index(wf, wf.cu().arithmetic_flags(), vdst, src0, src1);'
    )
    assert ctx.inst.name in LANE_HEADER_NAMES
    ctx.arch_name = 'cdna4'
    assert gen_lane(ctx) is None


def test_cdna_screen_partition_uses_wave64_library_bridge():
    from amdisa.codegen.execute.rj_arith_vector import gen_vector32

    for arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna4'):
        ctx = SimpleNamespace(
            arch_name=arch,
            inst=SimpleNamespace(name='V_SCREEN_PARTITION_4SE_B32'),
            dst_ops=['vdst'],
            src_ops=['src0'],
            is_vop3=False,
        )
        result = gen_vector32(ctx)
        if arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4'):
            assert 'execute_screen_partition(*this, wf, vdst, src0)' in result
        else:
            assert result is None


@pytest.mark.parametrize('arch,target', [('cdna1', 'gfx908'), ('cdna2', 'gfx90a')])
@pytest.mark.parametrize(
    'm,k,batch', [(32, 1, 2), (16, 1, 4), (4, 1, 16), (32, 2, 1), (16, 4, 1)]
)
def test_older_f32_mfma_library_controls(arch, target, m, k, batch):
    destination = Operand(
        'vdst', m * m * batch // 64 * 32, 'OPR_VGPR', False, True, False, False, 0
    )
    body = _gen_mfma(
        Instruction(f'V_MFMA_F32_{m}X{m}X{k}F32', 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'} if arch == 'cdna2' else set(),
    )
    batches = f'_{batch}b' if batch > 1 else ''
    assert_routes_symbol(
        body, f'rj_internal_arith_v_mfma_f32_{m}x{m}x{k}{batches}_f32_w64_{target}'
    )
    assert 'FP16_OVFL' not in body
    assert 'mfma_broadcast()' in body
    assert ('wf.fp_denorm_mode_f32()' in body) == (arch == 'cdna2')


@pytest.mark.parametrize('arch', ['cdna1', 'cdna2', 'rdna1', 'rdna2', 'rdna3_5'])
def test_older_half_narrowing_uses_arithmetic(arch, amdgpu_generated_root: Path):
    text = (amdgpu_generated_root / arch / 'vop1_exec.cpp').read_text()
    body = text.split('void VCvtF16F32Vop1::execute_impl', 1)[1].split('\n}', 1)[0]
    suffix = (
        '' if arch == 'rdna3_5' else '_gfx9' if arch in ('cdna1', 'cdna2') else '_gfx10'
    )
    assert_routes_symbol(body, 'rj_internal_arith_v_cvt_f16_f32_w64' + suffix)
    assert 'RJ_INTERNAL_ARITH_FP16_OVFL' in body
    assert 'execute_v_cvt_f16_f32' not in body


@pytest.mark.parametrize('missing_op', [None, 'VopdAddNcU32', 'VopdLshlrevB32'])
@pytest.mark.parametrize(
    'arch,profile', [('rdna4', Rdna4Profile), ('cdna5', Cdna5Profile)]
)
def test_vopd_arith_binding_requires_available_opcodes(
    tmp_path, missing_op, arch, profile
):
    class ReducedVopdProfile(profile):
        @property
        def vopd_slot_ops(self):
            return tuple(
                op for op in super().vopd_slot_ops if op.enum_name != missing_op
            )

        @property
        def vopd_y_slot_opcodes(self):
            return super().vopd_y_slot_opcodes.intersection(
                op.opcode for op in self.vopd_slot_ops
            )

        @property
        def vopd3_x_slot_opcodes(self):
            return super().vopd3_x_slot_opcodes.intersection(
                op.opcode for op in self.vopd_slot_ops
            )

        @property
        def vopd3_y_slot_opcodes(self):
            return super().vopd3_y_slot_opcodes.intersection(
                op.opcode for op in self.vopd_slot_ops
            )

    codegen = object.__new__(CodeGenerator)
    codegen.isa_spec = SimpleNamespace(
        arch_name=arch,
        generated_dir_name=arch,
        cpp_namespace=arch,
        profile=ReducedVopdProfile(),
        operand_types={'OPR_SRC'},
    )
    codegen.out_path = str(tmp_path)
    codegen.config = CodegenConfig()
    codegen.gen_vopd()
    exec_cpp = (tmp_path / arch / 'vopd_exec.cpp').read_text()
    if missing_op is not None:
        assert f'k{missing_op}' not in exec_cpp

    assert 'execute_dual_pair' in exec_cpp
    start = exec_cpp.index('case kVopdMovB32:')
    mov_case = exec_cpp[start : exec_cpp.index('case kVopdCndmaskB32:', start)]
    assert '*slot.src0' in mov_case
    assert '*slot.src1' not in mov_case
    assert_routes_symbol(mov_case, 'rj_internal_arith_v_dual_mov_b32_w32')


def test_native_math_stays_out_of_shared_executors(execute_shared_path: Path):
    shared = execute_shared_path.read_text()
    for operation in (
        'rcp',
        'rsq',
        'sqrt',
        'exp',
        'log',
        'cos',
        'exp_legacy',
        'log_legacy',
        'sin',
    ):
        for encoding in ('vop1', 'vop3'):
            assert f'inline void execute_v_{operation}_f32_{encoding}' not in shared


@pytest.mark.parametrize(
    'operation',
    ['ceil', 'floor', 'rcp', 'rsq', 'sqrt', 'sin', 'cos', 'exp', 'log', 'add'],
)
def test_generated_f16_sdwa_uses_arithmetic_entrypoints(
    generated_f16_sdwa_consumers, operation
):
    route, output = generated_f16_sdwa_consumers
    arch = 'rdna1' if operation == 'add' and route == 'shared' else 'rdna2'
    encoding = 'vop2' if operation == 'add' else 'vop1'
    instruction = f'V_{operation.upper()}_F16'
    source = (output / arch / f'{encoding}_exec.cpp').read_text()
    class_name = ''.join(word.title() for word in instruction.split('_'))
    body = _generated_function_body(
        source, f'void {class_name}{encoding.title()}::execute_modifier_impl('
    )
    if operation == 'add':
        assert 'execute_float_binary16_sdwa' in body
        suffix = 'gfx11'
    else:
        assert 'execute_half_unary_sdwa' in body
        suffix = 'gfx908' if operation in {'ceil', 'floor'} else 'gfx10'
    assert_routes_symbol(body, f'rj_internal_arith_v_{operation}_f16_w32_{suffix}')
    if operation in {'rcp', 'rsq', 'sqrt', 'sin', 'cos', 'exp', 'log'}:
        assert 'RJ_INTERNAL_ARITH_ALU_SDWA' in body


@pytest.mark.parametrize(
    'instruction,encoding',
    [
        ('V_FRACT_F16', 'vop1'),
        ('V_LDEXP_F16', 'vop2'),
        ('V_MIN_F16', 'vop2'),
        ('V_MAX_F16', 'vop2'),
    ],
)
def test_generated_f16_sdwa_delegates_output_controls(
    generated_f16_sdwa_consumers, instruction, encoding
):
    """Numerical output controls belong to rj-arith; the VM only places the result."""
    route, output = generated_f16_sdwa_consumers
    if instruction == 'V_FRACT_F16':
        source = (output / 'rdna2' / 'vop1_exec.cpp').read_text()
        body = _generated_function_body(
            source, 'void VFractF16Vop1::execute_modifier_impl('
        )
        assert 'execute_half_unary_sdwa' in body
        assert_routes_symbol(body, 'rj_internal_arith_v_fract_f16_w32_gfx10')
        return
    if instruction in {'V_MIN_F16', 'V_MAX_F16'}:
        # Both generation modes keep migrated arithmetic out of shared executors.
        if route == 'shared':
            shared = (output / 'shared' / 'execute_shared.h').read_text()
            assert f'execute_{instruction.lower()}_{encoding}' not in shared
        source = (output / 'rdna2/vop2_exec.cpp').read_text()
        class_name = ''.join(word.title() for word in instruction.split('_'))
        body = _generated_function_body(
            source, f'void {class_name}Vop2::execute_modifier_impl('
        )
        assert 'execute_sdwa_float_binary16' in body
        helper = (
            Path(__file__).resolve().parents[3]
            / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/shared/rj_arith_float_exec.h'
        ).read_text()
        store = _generated_function_body(
            helper, 'inline void execute_sdwa_float_binary16('
        )
        assert 'RJ_INTERNAL_ARITH_ALU_SDWA' in store
        assert 'sdwa_float_modifiers(inst)' in store
        assert 'sdwa::write_lane(inst, wave, destination, lane,' in store
        return
    arch = 'rdna1' if route == 'shared' else 'rdna2'
    source = (output / arch / 'vop2_exec.cpp').read_text()
    body = _generated_function_body(
        source, 'void VLdexpF16Vop2::execute_modifier_impl('
    )
    assert 'execute_float_binary16_sdwa' in body
    assert_routes_symbol(body, 'rj_internal_arith_v_ldexp_f16_w32_gfx10')


@pytest.mark.parametrize('arch', ['cdna3', 'cdna4'])
@pytest.mark.parametrize('fmt', ['F32', 'F16', 'BF16', 'I8'])
@pytest.mark.parametrize('m', [4, 16, 32])
def test_batched_cdna3_cdna4_mfma_selects_adjacent_a_blocks(
    arch, fmt, m, amdgpu_generated_root
):
    k = 1 if fmt == 'F32' else 4
    result = 'I32' if fmt == 'I8' else 'F32'
    name = f'V_MFMA_{result}_{m}X{m}X{k}_{64 // m}B_{fmt}'
    destination = Operand('vdst', m * 32, 'OPR_VGPR', False, True, False, False, 0)
    body = _gen_mfma(
        Instruction(name, 'ENC_VOP3P_MFMA', 0, [destination]),
        arch,
        enc_field_names={'acc_cd'},
    )
    assert 'mfma_broadcast()' in body
    header = (amdgpu_generated_root / arch / 'vop3p.h').read_text()
    class_name = f'VMfma{result}{m}x{m}x{k}{64 // m}b{fmt.title()}Vop3pMfma'
    decl = header.split(f'class {class_name} :', 1)[1].split('\n};', 1)[0]
    assert f'static_cast<uint8_t>(inst_.blgp), {m},' in ' '.join(decl.split())


@pytest.mark.parametrize(
    'filename,signature,expected_stem',
    [
        (
            'vop2_exec.cpp',
            'void VMacF32Vop2::execute_impl(',
            'rj_internal_arith_v_mad_f32',
        ),
        (
            'vop2_exec.cpp',
            'void VMacF32Vop2::execute_modifier_impl(',
            'rj_internal_arith_v_mad_f32',
        ),
        (
            'vop2_exec.cpp',
            'void VMacLegacyF32Vop2::execute_impl(',
            'rj_internal_arith_v_mad_legacy_f32',
        ),
        (
            'vop2_exec.cpp',
            'void VMadakF32Vop2::execute_impl(',
            'rj_internal_arith_v_mad_f32',
        ),
        (
            'vop2_exec.cpp',
            'void VMadmkF32Vop2::execute_impl(',
            'rj_internal_arith_v_mad_f32',
        ),
        (
            'vop3_exec.cpp',
            'void VMacF32Vop3::execute_impl(',
            'rj_internal_arith_v_mad_f32',
        ),
        (
            'vop3_exec.cpp',
            'void VMacLegacyF32Vop3::execute_impl(',
            'rj_internal_arith_v_mad_legacy_f32',
        ),
        (
            'vop3_exec.cpp',
            'void VMadF32Vop3::execute_impl(',
            'rj_internal_arith_v_mad_f32',
        ),
        (
            'vop3_exec.cpp',
            'void VMadLegacyF32Vop3::execute_impl(',
            'rj_internal_arith_v_mad_legacy_f32',
        ),
    ],
)
def test_generated_rdna1_fp32_mac_mad_uses_gfx1010_and_leaves_cdna_guarded(
    filename, signature, expected_stem
):
    import re

    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    rdna1_body = _generated_function_body(
        (generated / 'rdna1' / filename).read_text(), signature
    )
    assert re.search(rf'\b{expected_stem}_w32_gfx1010\b', rdna1_body)
    assert re.search(rf'\b{expected_stem}_w64_gfx1010\b', rdna1_body)
    assert not re.search(rf'\b{expected_stem}_w32\b', rdna1_body)
    assert not re.search(rf'\b{expected_stem}_w64\b', rdna1_body)
    assert 'UnsupportedOperandValue' not in rdna1_body

    if 'VMacLegacyF32' not in signature:
        for cdna in ('cdna1', 'cdna2'):
            cdna_body = _generated_function_body(
                (generated / cdna / filename).read_text(), signature
            )
            assert re.search(rf'\b{expected_stem}_w32\b', cdna_body)
            assert re.search(rf'\b{expected_stem}_w64\b', cdna_body)
            assert '_gfx1010' not in cdna_body
            assert 'UnsupportedOperandValue' in cdna_body


def test_older_rdna_native_dpp_routes_apply_bound_ctrl_to_inactive_sources():
    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )

    def evaluate(condition: str, opcode: int) -> bool:
        expression = (
            condition.replace('inst_.op', str(opcode))
            .replace('&&', ' and ')
            .replace('||', ' or ')
            .replace('true', 'True')
            .replace('false', 'False')
        )
        return eval(expression, {'__builtins__': {}})

    routed_total = 0
    for arch in ('rdna1', 'rdna2'):
        root = generated / arch
        opcodes = dict(
            re.findall(
                r'inline constexpr uint16_t k(\w+) = (\d+);',
                (root / 'opcodes.h').read_text(),
            )
        )
        encodings = (root / 'encodings.h').read_text()
        routed: dict[str, list[str]] = {}
        for source in root.glob('*_exec.cpp'):
            text = source.read_text()
            for match in re.finditer(
                r'void (\w+?(Vop1|Vop2|Vopc))::execute(?:_modifier)?_impl\(', text
            ):
                body = _generated_function_body(text, match.group(0))
                # execute_dpp_sqrt_f32 decodes the native DPP route itself.
                if 'decode_native_dpp' in body or 'execute_dpp_sqrt_f32' in body:
                    routed.setdefault(match.group(2), []).append(match.group(1))
        profile_default = _profile_for_arch(
            arch
        ).dpp_bound_ctrl_applies_to_inactive_sources
        for encoding in ('Vop1', 'Vop2', 'Vopc'):
            condition = re.search(
                r'modifiers\.inactive_uses_bound_ctrl = ([^;]+);',
                _generated_class_body(encodings, encoding),
            ).group(1)
            names = sorted(set(routed.get(encoding, [])))
            routed_total += len(names)
            if profile_default:
                assert condition == 'true', (arch, encoding, condition)
                continue
            for name in names:
                assert evaluate(condition, int(opcodes[name])), (arch, name)
            # Opcodes outside the native route keep the profile default.
            routed_opcodes = {int(opcodes[name]) for name in names}
            others = [
                int(value)
                for name, value in opcodes.items()
                if name.endswith(encoding) and int(value) not in routed_opcodes
            ]
            assert others
            for opcode in others:
                assert evaluate(condition, opcode) == profile_default, (
                    arch,
                    encoding,
                    opcode,
                )
    assert routed_total


def test_rdna2_dot2_f32_f16_routes_to_gfx1030_exact_entries():
    generated = (
        Path(__file__).resolve().parents[3]
        / 'rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated'
    )
    rdna2_vop3p = (generated / 'rdna2/vop3p_exec.cpp').read_text()
    rdna2_vop2 = (generated / 'rdna2/vop2_exec.cpp').read_text()
    for body in (
        _generated_function_body(rdna2_vop3p, 'void VDot2F32F16Vop3p::execute_impl('),
        _generated_function_body(rdna2_vop2, 'void VDot2cF32F16Vop2::execute_impl('),
        _generated_function_body(
            rdna2_vop2, 'void VDot2cF32F16Vop2::execute_modifier_impl('
        ),
    ):
        assert re.search(r'\brj_internal_arith_v_dot2_f32_f16_w32_gfx1030\b', body)
        assert re.search(r'\brj_internal_arith_v_dot2_f32_f16_w64_gfx1030\b', body)
        assert not re.search(
            r'\brj_internal_arith_v_dot2_f32_f16_w(?:32|64)_gfx942\b', body
        )

    cdna3_vop3p = (generated / 'cdna3/vop3p_exec.cpp').read_text()
    cdna3_body = _generated_function_body(
        cdna3_vop3p, 'void VDot2F32F16Vop3p::execute_impl('
    )
    assert re.search(r'\brj_internal_arith_v_dot2_f32_f16_w32_gfx942\b', cdna3_body)
    assert re.search(r'\brj_internal_arith_v_dot2_f32_f16_w64_gfx942\b', cdna3_body)
    assert not re.search(
        r'\brj_internal_arith_v_dot2_f32_f16_w(?:32|64)_gfx1030\b', cdna3_body
    )
