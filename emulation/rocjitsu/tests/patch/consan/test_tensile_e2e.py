# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Reject incomplete Tensile evidence without requiring Torch or a GPU."""

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import consan_tensile_e2e as tensile
from consan_tensile_driver import select_target_device

ORIGINAL = {'sha256': 'a' * 64, 'entries': {tensile.SELECTED: 7168}}
PROFILE = 'b' * 64


def complete_trace():
    return {
        'scope': 'execution_trace',
        'lds_analysis': 'not_performed',
        'transport_complete': True,
        'original_sha256': ORIGINAL['sha256'],
        'selection_profile': PROFILE,
        'entries': [
            {'entry': tensile.SELECTED, 'entry_key': 7168, 'disposition': 'selected'}
        ],
        'executions': [
            {
                'serial': 1,
                'entry': tensile.SELECTED,
                'entry_key': 7168,
                'grid': [512, 1, 1],
                'workgroup': [128, 1, 1],
                'expected_rows': 16,
                'completed_rows': 16,
                'entry_events': 16,
                'exit_events': 16,
                'integrity_events': 0,
                'issues': [],
            }
        ],
        'expected_rows': 16,
        'completed_rows': 16,
        'entry_events': 16,
        'exit_events': 16,
    }


class TensileEvidence(unittest.TestCase):
    def test_selected_trace_requires_exact_inventory_and_gpu_observations(self):
        tensile.validate_trace(complete_trace(), ORIGINAL, PROFILE)
        for field, value in (
            ('scope', 'native_lds'),
            ('lds_analysis', 'performed'),
            ('transport_complete', False),
            ('original_sha256', 'c' * 64),
            ('selection_profile', 'c' * 64),
            ('entries', []),
            ('executions', []),
            ('completed_rows', 1),
            ('entry_events', 0),
            ('exit_events', 0),
        ):
            analysis = complete_trace()
            analysis[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                tensile.validate_trace(analysis, ORIGINAL, PROFILE)
        empty = complete_trace()
        for field in ('expected_rows', 'completed_rows', 'entry_events', 'exit_events'):
            empty[field] = empty['executions'][0][field] = 0
        with self.assertRaisesRegex(ValueError, 'observations differ'):
            tensile.validate_trace(empty, ORIGINAL, PROFILE)
        for field, value in (
            ('serial', 2),
            ('entry', 'another_gemm'),
            ('entry_key', 7232),
            ('grid', [64, 1, 1]),
            ('workgroup', [64, 1, 1]),
            ('expected_rows', 2),
            ('completed_rows', 2),
            ('entry_events', 0),
            ('exit_events', 0),
            ('integrity_events', 1),
            ('issues', ['invalid_entry_exit_row_0']),
        ):
            analysis = complete_trace()
            analysis['executions'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                tensile.validate_trace(analysis, ORIGINAL, PROFILE)

    def test_native_numerical_success_cannot_substitute_for_selected_finish(self):
        oracle = {
            'torch': tensile.TORCH_VERSION,
            'arch': 'gfx1250:sramecc+:xnack-',
            'shape': [33, 33, 65],
            'dtype': 'torch.float32',
            'elements': 1089,
            'finite': True,
            'byte_equal': True,
            'passed': True,
            'max_abs_error': 0.0,
        }
        tensile.validate_oracle(oracle, False)
        with self.assertRaisesRegex(ValueError, 'finish'):
            tensile.validate_oracle(oracle, True)
        oracle['finish'] = 0
        with self.assertRaisesRegex(ValueError, 'load and finish'):
            tensile.validate_oracle(oracle, True)
        oracle['tool_loaded'] = True
        tensile.validate_oracle(oracle, True)
        for field, value in (
            ('torch', 'another version'),
            ('arch', 'gfx1100'),
            ('shape', [16, 16, 32]),
            ('dtype', 'torch.float16'),
            ('elements', 256),
            ('finite', False),
            ('byte_equal', False),
            ('passed', False),
            ('max_abs_error', 0.125),
            ('finish', 1),
            ('tool_loaded', False),
        ):
            wrong = oracle | {field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                tensile.validate_oracle(wrong, True)

    def test_readelf_inventory_uses_actual_abi_and_descriptor_file_offset(self):
        row = {
            'ElfHeader': {
                'Ident': {
                    'Class': {'Value': 2},
                    'DataEncoding': {'Value': 1},
                    'OS/ABI': {'Value': 64},
                    'ABIVersion': 2,
                },
                'Machine': {'Value': 224},
                'Flags': {'Value': 0x549},
            },
            'Sections': [{'Section': {'Index': 1, 'Offset': 128, 'Address': 4096}}],
            'Symbols': [
                {
                    'Symbol': {
                        'Name': {'Name': 'kernel.kd'},
                        'Size': 64,
                        'Value': 4100,
                        'Section': {'Value': 1},
                    }
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / 'original.hsaco'
            image.write_bytes(bytes(256))
            commands = mock.Mock()

            def inspect(value):
                commands.run.return_value = json.dumps([value])
                return tensile.inspect_image(
                    commands, Path('/own/llvm-readelf'), image, 'image'
                )

            inventory = inspect(row)
            self.assertEqual(inventory['code_object_abi'], 4)
            self.assertEqual(inventory['entries'], {'kernel': 132})
            self.assertEqual(inventory['sha256'], tensile.digest(image))
            changed = copy.deepcopy(row)
            changed['ElfHeader']['Ident']['ABIVersion'] = 3
            self.assertEqual(inspect(changed)['code_object_abi'], 5)
            changed['ElfHeader']['Ident']['ABIVersion'] = 4
            self.assertEqual(inspect(changed)['code_object_abi'], 6)
            for abi in (0, 1, 5):
                changed['ElfHeader']['Ident']['ABIVersion'] = abi
                with self.subTest(abi=abi), self.assertRaises(ValueError):
                    inspect(changed)
            changed = copy.deepcopy(row)
            changed['ElfHeader']['Flags']['Value'] = 0x541
            with self.assertRaisesRegex(ValueError, 'target or ABI'):
                inspect(changed)
            changed = copy.deepcopy(row)
            changed['Symbols'][0]['Symbol']['Value'] = 8192
            with self.assertRaisesRegex(ValueError, 'outside image'):
                inspect(changed)

    def test_both_exact_native_helpers_are_distinct_from_the_selected_image(self):
        images = {
            Path('gemm'): {
                'sha256': tensile.SELECTED_SHA256,
                'code_object_abi': 4,
                'entries': {tensile.SELECTED: 7168},
            },
            Path('rocclr'): {
                'sha256': tensile.ROCCLR_SHA256,
                'code_object_abi': 5,
                'entries': {f'__amd_rocclr_{index}': index * 64 for index in range(13)},
            },
            Path('catalog'): {
                'sha256': tensile.CATALOG_SHA256,
                'code_object_abi': 6,
                'entries': {f'catalog_{index}': index * 64 for index in range(1093)},
            },
        }
        self.assertEqual(
            tensile.classify_images(images),
            (Path('gemm'), Path('rocclr'), Path('catalog')),
        )
        for image in images:
            missing = copy.deepcopy(images)
            del missing[image]
            with self.subTest(image=image), self.assertRaises(ValueError):
                tensile.classify_images(missing)
        changed = copy.deepcopy(images)
        changed[Path('catalog')]['sha256'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'images differ'):
            tensile.classify_images(changed)
        changed = copy.deepcopy(images)
        changed[Path('catalog')]['code_object_abi'] = 5
        with self.assertRaisesRegex(ValueError, 'catalog inventory'):
            tensile.classify_images(changed)

    def test_successful_finish_requires_a_published_nonempty_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root / 'capture.bin'
            (root / 'capture.bin.partial.123').write_bytes(b'unpublished')
            with self.assertRaisesRegex(ValueError, 'publish'):
                tensile.capture_identity(capture)
            capture.touch()
            with self.assertRaisesRegex(ValueError, 'nonempty'):
                tensile.capture_identity(capture)
            capture.write_bytes(b'published bytes; format is checked by the analyzer')
            self.assertEqual(
                tensile.capture_identity(capture),
                {'sha256': tensile.digest(capture), 'bytes': capture.stat().st_size},
            )


class TensileExecution(unittest.TestCase):
    def test_staging_copies_do_not_require_tracked_dispatch_completions(self):
        inherited = {
            'GPU_FORCE_BLIT_COPY_SIZE': '16',
            'DEBUG_CLR_AQL_DEV_QUEUE': '1',
            'DEBUG_CLR_DEV_SIGNALS': '1',
            'RJ_CONSAN_APPLICATION_TRACKED_COMPLETIONS': '1',
        }
        environment = tensile.tensile_environment(inherited)
        self.assertEqual(environment['GPU_FORCE_BLIT_COPY_SIZE'], '0')
        self.assertEqual(environment['DEBUG_CLR_AQL_DEV_QUEUE'], '0')
        self.assertEqual(environment['DEBUG_CLR_DEV_SIGNALS'], '0')
        self.assertNotIn('RJ_CONSAN_APPLICATION_TRACKED_COMPLETIONS', environment)
        self.assertEqual(inherited['GPU_FORCE_BLIT_COPY_SIZE'], '16')

    def test_physical_command_has_no_simulator_fallback(self):
        command = [Path('/venv/bin/python'), Path('/source/driver.py')]
        args = SimpleNamespace(launcher=None, config=None, cpu_thread_budget=4)
        self.assertEqual(tensile.execution_command(args, command), command)
        args.launcher = Path('/build/rocjitsu')
        args.config = Path('/source/gfx1250.json')
        self.assertEqual(
            tensile.execution_command(args, command),
            [
                args.launcher,
                '--config',
                args.config,
                '--cpu-thread-budget',
                4,
                '--',
                *command,
            ],
        )

    def test_only_the_unavailable_physical_probe_can_skip(self):
        args = SimpleNamespace(
            launcher=None, config=None, cpu_thread_budget=4, require_agent=False
        )
        commands = mock.Mock(records=[{'exit': 77}], environment={})
        commands.run.return_value = ''
        self.assertFalse(tensile.probe_agent(commands, args, Path('/build/probe')))
        args.launcher = Path('/build/rocjitsu')
        args.config = Path('/source/gfx1250.json')
        with self.assertRaisesRegex(ValueError, 'required simulated'):
            tensile.probe_agent(commands, args, Path('/build/probe'))
        args.launcher = None
        args.config = None
        commands.run.side_effect = ValueError('agent-probe: exit 3')
        with self.assertRaisesRegex(ValueError, 'exit 3'):
            tensile.probe_agent(commands, args, Path('/build/probe'))

    def test_physical_processes_bind_the_probed_visible_agent(self):
        args = SimpleNamespace(launcher=None, require_agent=False)
        environment = {
            'ROCR_VISIBLE_DEVICES': '2,3',
            'HIP_VISIBLE_DEVICES': '1',
            'CUDA_VISIBLE_DEVICES': '1',
            'GPU_DEVICE_ORDINAL': '1',
        }
        commands = mock.Mock(records=[{'exit': 0}], environment=environment)

        def probed(*unused, **options):
            self.assertEqual(environment['ROCR_VISIBLE_DEVICES'], '2,3')
            self.assertEqual(options['allowed_exits'], (0, 77))
            return 'GPU-0123456789abcdef\n'

        commands.run.side_effect = probed
        self.assertTrue(tensile.probe_agent(commands, args, Path('/build/probe')))
        self.assertEqual(environment, {'ROCR_VISIBLE_DEVICES': 'GPU-0123456789abcdef'})
        commands.run.side_effect = None
        for bad in ('', 'GPU-?', 'GPU-0123456789abcdeg', 'GPU-0123456789abcdef\nextra'):
            with self.subTest(identity=bad), self.assertRaisesRegex(
                ValueError, 'one GPU'
            ):
                commands.run.return_value = bad
                tensile.probe_agent(commands, args, Path('/build/probe'))

    def test_missing_dependencies_after_a_matching_probe_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, build = root / 'source', root / 'build'
            source.mkdir()
            build.mkdir()
            (build / 'CMakeCache.txt').write_text(
                f'CMAKE_HOME_DIRECTORY:INTERNAL={source}\n'
            )
            args = SimpleNamespace(
                source=source,
                build=build,
                root=root / 'evidence',
                readelf=root / 'readelf',
                python=root / 'missing-python',
                rocm_root=None,
                launcher=None,
                config=None,
                require_agent=False,
                timeout=10,
            )
            with mock.patch.object(tensile, 'probe_agent', return_value=False):
                self.assertEqual(tensile.run(args), 77)
            with mock.patch.object(tensile, 'probe_agent', return_value=True):
                with self.assertRaisesRegex(
                    ValueError, 'Python interpreter unavailable'
                ):
                    tensile.run(args)
            self.assertFalse(list(args.root.glob('*/result.json')))

    def test_selects_the_matching_visible_torch_device(self):
        torch = mock.Mock()
        torch.cuda.device_count.return_value = 2
        other = SimpleNamespace(gcnArchName='gfx1100')
        selected = SimpleNamespace(gcnArchName='gfx1250:sramecc+:xnack-')
        torch.cuda.get_device_properties.side_effect = [other, selected]
        self.assertIs(select_target_device(torch), selected)
        torch.cuda.set_device.assert_called_once_with(1)
        torch.cuda.device_count.return_value = 0
        with self.assertRaisesRegex(ValueError, 'not visible to Torch'):
            select_target_device(torch)

    def test_application_python_keeps_its_venv_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python = root / 'python'
            python.symlink_to(sys.executable)
            argv = ['tensile']
            for name in ('source', 'build', 'root', 'readelf'):
                argv.extend(['--' + name, str(root / name)])
            argv.extend(['--python', str(python)])
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(
                tensile, 'run', return_value=0
            ) as run:
                self.assertEqual(tensile.main(), 0)
            self.assertEqual(run.call_args.args[0].python, python.absolute())
            self.assertNotEqual(run.call_args.args[0].python, python.resolve())


if __name__ == '__main__':
    unittest.main()
