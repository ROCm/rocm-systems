# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Trace one original Tensile library GEMM and replay its closed capture."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from consan_iree_prefill_e2e import (
    Commands,
    clean_environment,
    digest,
    offline_replay,
    require,
)
from consan_tensile_driver import TORCH_VERSION

SELECTED = (
    'Cijk_Alik_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT32x32x16_MI16x16x1_SN_LDSB0_AFC1'
    '_AG0_AGGSUA0_AGNTAB0_AFEM1_AFEM1_ASEM1_BL1_BS1_CD1_1_CLR1_CLS0_CADS0_DTLA0_D'
    'TLB0_DTLM0_DTVA0_DTVB0_DTVMXSA0_DTVMXSB0_DTVSM0_DPLB0_EPS0_ELFLR0_EMLLn1_FDS'
    'I0_GRPM1_GRVWA1_GRVWB1_GSUAMB_GLS0_HPLR0_ISA1250_ICIW1_IU1_K1_LDSTI0_LBSPPA1'
    '28_LBSPPB128_LBSPPMXSA0_LBSPPMXSB0_LBSPPM0_LPA8_LPB8_LPMXSA0_LPMXSB0_LPM0_LR'
    'VW4_LWPMn1_MIAV1_MIWT1_1_MXLIBL_MXSFNS_MO40_MGRIPM1_NTn1_NTA0_NTB0_NTC0_NTD0'
    '_NTE0_NTMXSA0_NTMXSB0_NTM0_NTWS0_NVn1_NVA0_NVB0_NVC0_NVD0_NVE0_NVMXSA0_NVMXS'
    'B0_NVM0_NVWS0_NEPBS0_NLCA1_NLCB1_ONLL1_PAP0_PGL0_PGR2_PLR1_PKA1_SGROB0_SIA3_'
    'SS0_SPO0_SRVW0_SSO0_SVW8_SK0_SKFTR0_SKFDPO0_SKWS0_SKXCCM0_SNLL0_SIP1_SGRO0_T'
    'DMI0_TDMIM0_TDMS0_TIN0_THn1_THA0_THB0_THC0_THD0_THE0_THMXSA0_THMXSB0_THM0_TH'
    'WS0_TLDS1_TLDSM1_ULSGRO0_USL1_USLMX0_UDFMAC0_UIOFGRO0_UPLRP0_USFGROn1_USI0_V'
    'Sn1_VWA1_VWB1_WSGRA0_WSGRB0_WS32_WG32_4_1_WGMXCC1'
)
SELECTED_SHA256 = '8f9359e5a965216473dd4c42b09e4e8847170e174be13cc6725b02c9eed472c3'
ROCCLR_SHA256 = '16edb2205884bf83bab6dcd4b3fe466c43e2ba7c7502bcd7c83814d203aa879f'
CATALOG_SHA256 = 'a929c8506a55fe9babbf73031a6509b27ef9d42e20ad60afaacfa52c1d7e7dfa'


def inspect_image(commands, readelf, image, label):
    rows = json.loads(
        commands.run(
            label,
            [
                readelf,
                '--elf-output-style=JSON',
                '--file-header',
                '--sections',
                '--symbols',
                image,
            ],
        )
    )
    require(len(rows) == 1, 'ambiguous readelf image inventory')
    row = rows[0]
    header = row['ElfHeader']
    ident = header['Ident']
    require(
        ident['Class']['Value'] == 2
        and ident['DataEncoding']['Value'] == 1
        and ident['OS/ABI']['Value'] == 64
        and ident['ABIVersion'] in (2, 3, 4)
        and header['Machine']['Value'] == 224
        and header['Flags']['Value'] & 0xFF == 0x49,
        'unexpected original ELF target or ABI',
    )
    sections = {part['Section']['Index']: part['Section'] for part in row['Sections']}
    kernels = {}
    for part in row['Symbols']:
        symbol = part['Symbol']
        name = symbol['Name']['Name']
        if not name.endswith('.kd'):
            continue
        require(symbol['Size'] == 64, 'unexpected kernel descriptor size')
        section = sections[symbol['Section']['Value']]
        key = section['Offset'] + symbol['Value'] - section['Address']
        require(0 <= key <= image.stat().st_size - 64, 'descriptor outside image')
        require(
            name[:-3] not in kernels or kernels[name[:-3]] == key,
            'ambiguous descriptor',
        )
        kernels[name[:-3]] = key
    require(kernels, 'image has no kernel descriptors')
    return {
        'code_object_abi': ident['ABIVersion'] + 2,
        'entries': kernels,
        'sha256': digest(image),
    }


def classify_images(inventories):
    # Keep the original V4 GEMM separate from the exact native V5/V6 helpers.
    expected = {SELECTED_SHA256, ROCCLR_SHA256, CATALOG_SHA256}
    require(
        {row['sha256'] for row in inventories.values()} == expected
        and len(inventories) == 3,
        'pinned GEMM, ROCclr and Tensile catalog images differ',
    )
    by_digest = {row['sha256']: image for image, row in inventories.items()}
    original, helper, catalog = (
        by_digest[key] for key in (SELECTED_SHA256, ROCCLR_SHA256, CATALOG_SHA256)
    )
    require(
        inventories[original]['code_object_abi'] == 4
        and set(inventories[original]['entries']) == {SELECTED},
        'expected original V4 single-entry GEMM',
    )
    require(
        inventories[helper]['code_object_abi'] == 5
        and len(inventories[helper]['entries']) == 13
        and all(
            name.startswith('__amd_rocclr_') for name in inventories[helper]['entries']
        ),
        'native ROCclr helper inventory differs',
    )
    require(
        inventories[catalog]['code_object_abi'] == 6
        and len(inventories[catalog]['entries']) == 1093,
        'Tensile helper catalog inventory differs',
    )
    return original, helper, catalog


def validate_oracle(oracle, selected):
    require(
        oracle['torch'] == TORCH_VERSION
        and oracle['arch'].split(':')[0] == 'gfx1250'
        and oracle['shape'] == [33, 33, 65]
        and oracle['dtype'] == 'torch.float32'
        and oracle['elements'] == 1089
        and oracle['finite'] is True
        and oracle['byte_equal'] is True
        and oracle['passed'] is True
        and oracle['max_abs_error'] == 0,
        'complete Tensile numerical oracle failed',
    )
    if selected:
        require(
            oracle.get('tool_loaded') is True and oracle.get('finish') == 0,
            'selected tool did not load and finish successfully',
        )


def capture_identity(capture):
    require(
        capture.is_file() and capture.stat().st_size > 0,
        'finish did not publish a nonempty capture',
    )
    return {'sha256': digest(capture), 'bytes': capture.stat().st_size}


def execution_command(args, command):
    if args.launcher:
        return [
            args.launcher,
            '--config',
            args.config,
            '--cpu-thread-budget',
            args.cpu_thread_budget,
            '--',
            *command,
        ]
    return command


def probe_agent(commands, args, probe):
    output = commands.run(
        'agent-probe',
        execution_command(
            args,
            [
                probe,
                '--probe-target',
                'gfx1250',
                *([] if args.launcher else ['--uuid']),
            ],
        ),
        allowed_exits=(0, 77),
    )
    if commands.records[-1]['exit'] == 77:
        require(
            not args.launcher and not args.require_agent,
            'required simulated gfx1250 agent unavailable',
        )
        return False
    if not args.launcher:
        identity = output.strip()
        require(
            re.fullmatch(r'GPU-[0-9a-fA-F]{16}', identity) is not None,
            'physical agent probe did not identify one GPU',
        )
        # The probe respects the caller's ROCR visibility. Bind only its selected
        # agent, so Torch cannot initialize unrelated targets or ordinal masks.
        commands.environment['ROCR_VISIBLE_DEVICES'] = identity
        for name in (
            'HIP_VISIBLE_DEVICES',
            'CUDA_VISIBLE_DEVICES',
            'GPU_DEVICE_ORDINAL',
        ):
            commands.environment.pop(name, None)
    return True


def validate_trace(analysis, original, profile):
    require(
        analysis['scope'] == 'execution_trace'
        and analysis['lds_analysis'] == 'not_performed'
        and analysis['transport_complete'] is True
        and analysis['original_sha256'] == original['sha256']
        and analysis['selection_profile'] == profile,
        'trace scope, completion or image identity differs',
    )
    key = original['entries'][SELECTED]
    require(
        analysis['entries']
        == [{'entry': SELECTED, 'entry_key': key, 'disposition': 'selected'}],
        'selected image entry inventory differs',
    )
    require(len(analysis['executions']) == 1, 'expected one selected GEMM dispatch')
    execution = analysis['executions'][0]
    require(
        execution['serial'] == 1
        and execution['entry'] == SELECTED
        and execution['entry_key'] == key
        and execution['grid'] == [512, 1, 1]
        and execution['workgroup'] == [128, 1, 1],
        'selected execution identity or geometry differs',
    )
    counts = ('expected_rows', 'completed_rows', 'entry_events', 'exit_events')
    require(
        all(execution[field] == 16 and analysis[field] == 16 for field in counts)
        and execution['integrity_events'] == 0
        and not execution['issues'],
        'selected GPU entry/exit observations differ',
    )


def tensile_environment(inherited):
    environment = clean_environment(inherited)
    environment.pop('HSA_OVERRIDE_GFX_VERSION', None)
    # CLR's small staging blits attach dispatch completions. Use SDMA for
    # these copies and keep both launches on the default ConSan signal policy.
    environment.update(
        HIP_TARGET='gfx1250',
        GPU_FORCE_BLIT_COPY_SIZE='0',
        DEBUG_CLR_AQL_DEV_QUEUE='0',
        DEBUG_CLR_DEV_SIGNALS='0',
    )
    return environment


def run(args):
    cache = (args.build / 'CMakeCache.txt').read_text()
    require(
        f'CMAKE_HOME_DIRECTORY:INTERNAL={args.source}\n' in cache,
        'mixed-checkout build',
    )
    tools = {
        'launcher': args.build / 'tools/rocjitsu/rocjitsu',
        'agent_probe': args.build / 'tests/patch/consan/consan_hsa_runner',
        'prepare': args.build / 'tools/rj_consan_prepare',
        'analyze': args.build / 'tools/rj_consan_analyze',
        'plugin': args.build
        / 'lib/rocjitsu/src/rocjitsu/hooks/consan/libhsa_consan.so',
    }
    require(
        all(path.resolve().is_relative_to(args.build) for path in tools.values()),
        'tools resolve outside their owning build',
    )
    if args.launcher:
        require(
            args.launcher == tools['launcher'].resolve(),
            'launcher differs from its owning build',
        )
    args.root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='tensile-fp32-', dir=args.root))
    print(directory, flush=True)
    inputs = directory / 'original'
    images = inputs / 'images'
    images.mkdir(parents=True)
    environment = tensile_environment(os.environ)
    if args.launcher:
        for name in (
            'ROCR_VISIBLE_DEVICES',
            'HIP_VISIBLE_DEVICES',
            'CUDA_VISIBLE_DEVICES',
            'GPU_DEVICE_ORDINAL',
        ):
            environment.pop(name, None)
    if args.rocm_root:
        environment.update(
            LD_LIBRARY_PATH=str(args.rocm_root / 'lib')
            + os.pathsep
            + environment.get('LD_LIBRARY_PATH', ''),
            HIPBLASLT_TENSILE_LIBPATH=str(
                args.rocm_root / 'lib/hipblaslt/library/gfx1250'
            ),
            ROCBLAS_TENSILE_LIBPATH=str(args.rocm_root / 'lib/rocblas/library'),
        )
    mode = 'simulator' if args.launcher else 'physical'
    commands = Commands(directory, args.source, environment, args.timeout)
    if not probe_agent(commands, args, tools['agent_probe']):
        skipped = {
            'skipped': True,
            'reason': 'gfx1250 HSA agent unavailable',
            'execution_environment': mode,
        }
        (directory / 'skipped.json').write_text(json.dumps(skipped, indent=2) + '\n')
        print(json.dumps(skipped), flush=True)
        return 77
    require(args.python.is_file(), 'Torch Python interpreter unavailable')
    if args.rocm_root:
        require(
            Path(environment['HIPBLASLT_TENSILE_LIBPATH']).is_dir()
            and Path(environment['ROCBLAS_TENSILE_LIBPATH']).is_dir(),
            'Tensile SDK library assets unavailable',
        )
    (directory / 'inputs.json').write_text(
        json.dumps(
            {
                'tools': {
                    name: {'path': str(path), 'sha256': digest(path)}
                    for name, path in tools.items()
                },
                'readelf': {'path': str(args.readelf), 'sha256': digest(args.readelf)},
                'python': str(args.python),
                'harness_python': sys.executable,
                'execution_environment': mode,
                'physical_agent_uuid': (
                    environment.get('ROCR_VISIBLE_DEVICES')
                    if not args.launcher
                    else None
                ),
                'torch_version': TORCH_VERSION,
                'frontend_environment': {
                    name: environment.get(name)
                    for name in (
                        'PYTHONPATH',
                        'LD_LIBRARY_PATH',
                        'HIPBLASLT_TENSILE_LIBPATH',
                        'ROCBLAS_TENSILE_LIBPATH',
                        'GPU_FORCE_BLIT_COPY_SIZE',
                        'DEBUG_CLR_AQL_DEV_QUEUE',
                        'DEBUG_CLR_DEV_SIGNALS',
                    )
                },
            },
            indent=2,
        )
        + '\n'
    )
    driver = Path(__file__).with_name('consan_tensile_driver.py')

    def application(label, bindings):
        output = directory / label
        output.mkdir()
        commands.run(
            label,
            execution_command(
                args,
                [
                    args.python,
                    driver,
                    '--output',
                    output,
                    *(['--plugin', tools['plugin']] if label == 'instrumented' else []),
                ],
            ),
            environment | bindings,
            cwd=images if label == 'baseline' else None,
        )
        oracle = json.loads((output / 'oracle.json').read_text())
        validate_oracle(oracle, label == 'instrumented')
        return output, oracle

    baseline, baseline_oracle = application(
        'baseline', {'LOADER_OPTIONS_APPEND': '-dump-code'}
    )
    unique = {digest(image): image for image in images.glob('amdcode*.hsaco')}
    inventories = {
        image: inspect_image(commands, args.readelf, image, f'original-image-{index}')
        for index, image in enumerate(unique.values())
    }
    original, helper, catalog = classify_images(inventories)
    inventory = inventories[original]
    (directory / 'original-images.json').write_text(
        json.dumps(
            {str(image): value for image, value in inventories.items()}, indent=2
        )
        + '\n'
    )
    artifact = directory / 'artifact'
    prepared = commands.run(
        'prepare',
        [
            tools['prepare'],
            original,
            'gfx1250',
            artifact,
            '--profile',
            'execution-trace',
            '--entry',
            SELECTED,
        ],
    )
    profiles = [
        word.split('=', 1)[1]
        for word in prepared.split()
        if word.startswith('selection_profile=')
    ]
    require(
        len(profiles) == 1
        and len(profiles[0]) == 64
        and all(char in '0123456789abcdef' for char in profiles[0]),
        'missing selection identity',
    )
    replacement = inspect_image(
        commands, args.readelf, artifact / 'prepared.hsaco', 'prepared-image'
    )
    require(
        replacement['code_object_abi'] == 4
        and set(replacement['entries']) == {SELECTED},
        'prepared ABI or entry identity changed',
    )
    capture = directory / 'capture.bin'
    bindings = {
        'HSA_TOOLS_LIB': str(tools['plugin']),
        # Match the qualified Torch launch while retaining explicit tools loading.
        'HSA_TOOLS_DISABLE_REGISTER': '1',
        'RJ_CONSAN_APPLICATION_PROFILE': '1',
        'RJ_CONSAN_ARTIFACT_DIR': str(artifact),
        'RJ_CONSAN_SELECTION_PROFILE': profiles[0],
        'RJ_CONSAN_NATIVE_IMAGES': ':'.join(str(image) for image in (helper, catalog)),
        'RJ_CONSAN_CAPTURE_PATH': str(capture),
    }
    (directory / 'instrumented-environment.json').write_text(
        json.dumps(bindings, indent=2) + '\n'
    )
    instrumented, instrumented_oracle = application(
        'instrumented',
        bindings,
    )
    for name in ('left', 'right', 'bias', 'expected', 'actual'):
        require(
            (baseline / (name + '.npy')).read_bytes()
            == (instrumented / (name + '.npy')).read_bytes(),
            f'complete {name} tensor changed',
        )
    saved_capture = capture_identity(capture)
    before = commands.run('analyze', [tools['analyze'], capture])
    analysis = json.loads(before)
    validate_trace(analysis, inventory, profiles[0])
    offline_replay(commands, tools['analyze'], capture, (inputs, artifact), before)
    (directory / 'result.json').write_text(
        json.dumps(
            {
                'passed': True,
                'execution_environment': mode,
                'baseline': baseline_oracle,
                'instrumented': instrumented_oracle,
                'analysis': analysis,
                'original_images': {
                    str(image): value for image, value in inventories.items()
                },
                'prepared_image': replacement,
                'native_images': [
                    {
                        'path': str(image),
                        'sha256': inventories[image]['sha256'],
                        'code_object_abi': inventories[image]['code_object_abi'],
                        'entries': len(inventories[image]['entries']),
                        'disposition': 'native_uncovered',
                    }
                    for image in (helper, catalog)
                ],
                'capture': saved_capture,
                'fresh_replay_identical': True,
            },
            indent=2,
        )
        + '\n'
    )
    print(
        json.dumps({'passed': True, 'artifact_directory': str(directory)}), flush=True
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'build', 'root', 'readelf'):
        parser.add_argument(
            '--' + name, type=lambda value: Path(value).resolve(), required=True
        )
    # Keep the interpreter's venv path: resolving its symlink loses the venv.
    parser.add_argument(
        '--python',
        type=lambda value: Path(value).absolute(),
        default=os.environ.get('RJ_CONSAN_TENSILE_PYTHON', sys.executable),
    )
    parser.add_argument(
        '--rocm-root',
        type=lambda value: Path(value).resolve(),
        default=os.environ.get('RJ_CONSAN_TENSILE_ROCM_ROOT'),
    )
    parser.add_argument('--launcher', type=lambda value: Path(value).resolve())
    parser.add_argument('--config', type=lambda value: Path(value).resolve())
    parser.add_argument('--require-agent', action='store_true')
    parser.add_argument('--cpu-thread-budget', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=60)
    args = parser.parse_args()
    require(args.cpu_thread_budget > 0 and args.timeout > 0, 'budgets must be positive')
    require(
        bool(args.launcher) == bool(args.config), 'launcher and config must be paired'
    )
    require(not args.require_agent or args.launcher, 'required agent needs a simulator')
    return run(args)


if __name__ == '__main__':
    sys.exit(main())
