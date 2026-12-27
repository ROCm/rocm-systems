# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check integration-driver preconditions without requiring an HSA device."""

import argparse
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import consan_runtime_e2e
from consan_runtime_e2e import Driver, HardwareUnavailable, parse_target_arguments

GDB_ATTACH_ERROR = r'(?m)^ptrace: .+'


def probe_gdb_attach(gdb):
    # Use a separate process that grants access without the driver's hook.
    command = [
        sys.executable,
        '-c',
        'import ctypes, os, time\n'
        'PR_SET_PTRACER = 0x59616D61\n'
        'zero = ctypes.c_ulong(0)\n'
        'ctypes.CDLL(None).prctl('
        'PR_SET_PTRACER, ctypes.c_ulong(os.getppid()), zero, zero, zero)\n'
        'print("ready", flush=True)\n'
        'time.sleep(30)\n',
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as sleeper:
        try:
            if sleeper.stdout.readline() != 'ready\n':
                raise AssertionError('the GDB attachment probe did not start')
            return subprocess.run(
                [
                    gdb,
                    '-nx',
                    '-batch',
                    '-iex',
                    'set debuginfod enabled off',
                    '-ex',
                    f'attach {sleeper.pid}',
                    '-ex',
                    'bt',
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        finally:
            sleeper.kill()


def exits_within(pid, seconds):
    # A killed process that is not our child may still be exiting, or may be
    # reaped by its new parent while we read its state.
    stat = Path('/proc') / str(pid) / 'stat'
    deadline = time.monotonic() + seconds
    while True:
        try:
            state = consan_runtime_e2e.stat_fields(stat.read_text())[0]
        except (FileNotFoundError, ProcessLookupError):
            return True
        if state in ('Z', 'X'):
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)


class RuntimeIntegration(unittest.TestCase):
    def test_tracer_grant_names_the_driver(self):
        with mock.patch('consan_runtime_e2e.os.getppid', return_value=1234), mock.patch(
            'consan_runtime_e2e.ctypes.CDLL'
        ) as libc:
            consan_runtime_e2e.allow_driver_tracer()
        request, tracer, *zeros = libc.return_value.prctl.call_args.args
        self.assertEqual(request, consan_runtime_e2e.PR_SET_PTRACER)
        self.assertEqual(tracer.value, 1234)
        self.assertEqual([arg.value for arg in zeros], [0, 0, 0])

    def test_atomic_flat_and_publication_geometry_uses_two_full_waves(self):
        for wave in (32, 64):
            cases = (
                ('atomic_u32_count', None),
                ('atomic_u32_read', None),
                ('flat_load_overlap', None),
                ('publication', 'gfx1100'),
                ('publication_no_release', 'gfx1100'),
                ('publication_wrong_token', 'gfx1100'),
                ('publication', 'gfx1201'),
            )
            if wave == 64:
                cases += (
                    ('publication_upper_exec', 'gfx1201'),
                    ('publication', 'gfx942'),
                    ('publication', 'gfx950'),
                )
            for case, target in cases:
                with self.subTest(wave=wave, case=case, target=target):
                    argv = ['--case', case, '--wave-size', str(wave)]
                    if target:
                        argv += ['--target', target]
                    for extra in ([], ['--threads', str(2 * wave)]):
                        args = parse_target_arguments(
                            argparse.ArgumentParser(), argv + extra
                        )
                        self.assertEqual((args.threads, args.workgroups), (2 * wave, 1))
                    for extra in (
                        ['--threads', str(wave)],
                        ['--threads', str(2 * wave - 1)],
                        ['--threads', str(2 * wave + 1)],
                        ['--workgroups', '2'],
                    ):
                        parser = argparse.ArgumentParser()
                        with mock.patch.object(
                            parser, 'error', side_effect=ValueError
                        ) as error:
                            with self.assertRaises(ValueError):
                                parse_target_arguments(parser, argv + extra)
                        self.assertIn(
                            f'--workgroups 1 --threads {2 * wave}',
                            error.call_args.args[0],
                        )

    def test_upper_exec_requires_gfx1201_wave64(self):
        for target, wave in (('gfx1100', 64), ('gfx1201', 32)):
            with self.subTest(target=target, wave=wave):
                argv = [
                    '--case',
                    'publication_upper_exec',
                    '--target',
                    target,
                    '--wave-size',
                    str(wave),
                ]
                parser = argparse.ArgumentParser()
                with mock.patch.object(
                    parser, 'error', side_effect=ValueError
                ) as error:
                    with self.assertRaises(ValueError):
                        parse_target_arguments(parser, argv)
                self.assertIn(
                    '--target gfx1201 --wave-size 64', error.call_args.args[0]
                )

    def test_ordinary_geometry_keeps_its_default_and_explicit_overrides(self):
        argv = ['--case', 'grouped_disjoint', '--wave-size', '64']
        args = parse_target_arguments(argparse.ArgumentParser(), argv)
        self.assertEqual((args.threads, args.workgroups), (64, 1))
        args = parse_target_arguments(
            argparse.ArgumentParser(), argv + ['--threads', '129', '--workgroups', '4']
        )
        self.assertEqual((args.threads, args.workgroups), (129, 4))

    def test_preparation_failures_cannot_continue_the_pipeline(self):
        for status in (0, 2):
            with self.subTest(
                status=status
            ), tempfile.TemporaryDirectory() as directory:
                driver = Driver(
                    argparse.Namespace(root=Path(directory), case='disjoint')
                )
                command = ['prepare', 'original', 'target', 'entry', 'artifact']
                with mock.patch('consan_runtime_e2e.subprocess.Popen') as popen:
                    process = popen.return_value.__enter__.return_value
                    process.communicate.return_value = ('prepared', 'rejected')
                    process.returncode = status
                    if status:
                        with self.assertRaisesRegex(
                            AssertionError, 'expected exit 0, got 2'
                        ):
                            driver.run('prepare', command)
                    else:
                        self.assertEqual(driver.run('prepare', command), 'prepared')
                self.assertEqual(popen.call_args.args[0], command)
                self.assertEqual(driver.commands[-1]['exit_status'], status)
                self.assertEqual(
                    (driver.directory / 'prepare.stderr').read_text(), 'rejected'
                )

    def test_hung_commands_are_described_and_their_process_group_killed(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            consan_runtime_e2e, 'RUN_TIMEOUT_SECONDS', 0.5
        ), mock.patch.object(consan_runtime_e2e.shutil, 'which', return_value=None):
            driver = Driver(argparse.Namespace(root=Path(directory), case='disjoint'))
            # The background process releases the pipes so that collecting the
            # output does not wait for it to exit by itself.
            command = [
                'sh',
                '-c',
                'echo started; sleep 30 >/dev/null 2>&1 & exec sleep 31',
            ]
            with self.assertRaisesRegex(
                AssertionError, 'prepare: no exit after 0.5 seconds'
            ) as raised:
                driver.run('prepare', command)
            report = (driver.directory / 'prepare.hang').read_text()
            self.assertIn('sleep 30', report)
            self.assertIn('sleep 31', report)
            self.assertIn('state S', report)
            self.assertIn('gdb not found', report)
            self.assertIn('--- stdout ---\nstarted\n', str(raised.exception))
            self.assertEqual(
                (driver.directory / 'prepare.stdout').read_text(), 'started\n'
            )
            record = driver.commands[-1]
            self.assertEqual((record['exit_status'], record['timed_out']), (None, True))
            pids = [
                int(line.split()[1][:-1])
                for line in report.splitlines()
                if line.startswith('process ')
            ]
            self.assertEqual(len(pids), 2)
            for pid in pids:
                self.assertTrue(exits_within(pid, 5), f'process {pid} survived')

    def test_timeout_keeps_the_command_when_diagnostics_fail(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            consan_runtime_e2e, 'RUN_TIMEOUT_SECONDS', 0.5
        ), mock.patch.object(
            consan_runtime_e2e,
            'process_group_members',
            side_effect=PermissionError(13, 'Permission denied'),
        ):
            driver = Driver(argparse.Namespace(root=Path(directory), case='disjoint'))
            command = [
                sys.executable,
                '-c',
                'import os, time; os.write(1, bytes([226])); time.sleep(30)',
            ]
            with self.assertRaisesRegex(
                AssertionError, 'prepare: no exit after 0.5 seconds'
            ) as raised:
                driver.run('prepare', command)
            message = str(raised.exception)
            self.assertIn(f'command: {command!r}', message)
            self.assertIn('process list unavailable: Permission denied', message)
            self.assertIn('--- stdout ---\n\\xe2\n--- stderr ---', message)
            self.assertEqual((driver.directory / 'prepare.stdout').read_text(), r'\xe2')

    def test_unreadable_proc_files_keep_clean_thread_fields(self):
        self.assertEqual(consan_runtime_e2e.stat_fields('<Permission denied>'), [])
        with mock.patch.object(
            Path, 'read_text', side_effect=PermissionError(13, 'Permission denied')
        ), mock.patch.object(
            Path, 'iterdir', return_value=[Path('/proc/1234/task/1234')]
        ):
            lines = consan_runtime_e2e.describe_hung_process(1234, None, 0)
        self.assertEqual(
            lines,
            [
                'process 1234: <Permission denied>',
                '  thread 1234 <Permission denied>: state ?, '
                'wchan <Permission denied>, syscall <Permission denied>',
                '  gdb not found; no user-space backtraces',
            ],
        )
        with mock.patch.object(
            consan_runtime_e2e, 'process_group_members', return_value=[]
        ):
            self.assertEqual(
                consan_runtime_e2e.describe_hung_group(1234),
                'no live processes found in process group\n',
            )

    def test_hang_report_includes_both_threads(self):
        command = [
            sys.executable,
            '-c',
            'import os, threading, time\n'
            'worker = threading.Thread(target=time.sleep, args=(30,))\n'
            'worker.start()\n'
            'print(os.getpid(), worker.native_id, flush=True)\n'
            'time.sleep(30)\n',
        ]
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            consan_runtime_e2e, 'RUN_TIMEOUT_SECONDS', 1
        ), mock.patch.dict('os.environ', {'LC_ALL': 'C'}):
            gdb = shutil.which('gdb')
            attachment_failed = False
            if gdb:
                probe = probe_gdb_attach(gdb)
                attachment_failed = not re.search(r'(?m)^#0 ', probe.stdout)
                if attachment_failed:
                    self.assertRegex(probe.stderr, GDB_ATTACH_ERROR, probe.stdout)
            driver = Driver(argparse.Namespace(root=Path(directory), case='disjoint'))
            with self.assertRaisesRegex(AssertionError, 'no exit after'):
                driver.run('prepare', command)
            report = (driver.directory / 'prepare.hang').read_text()
            main_tid, worker_tid = (
                (driver.directory / 'prepare.stdout').read_text().split()
            )
            self.assertNotEqual(main_tid, worker_tid)
            for tid in (main_tid, worker_tid):
                self.assertRegex(report, rf'(?m)^  thread {tid} ')
            if attachment_failed:
                self.assertRegex(report, GDB_ATTACH_ERROR)
            elif gdb:
                for tid in (main_tid, worker_tid):
                    self.assertRegex(report, rf'(?m)^Thread .*\(LWP {tid}\).*:\n#0 ')

    def test_gdb_shares_one_timeout_across_the_process_group(self):
        with mock.patch.object(
            consan_runtime_e2e, 'process_group_members', return_value=[-1, -2, -3]
        ), mock.patch.object(
            consan_runtime_e2e.shutil, 'which', return_value='gdb'
        ), mock.patch.object(
            consan_runtime_e2e.time, 'monotonic', side_effect=[100, 100, 125, 130]
        ), mock.patch.object(
            consan_runtime_e2e.subprocess,
            'run',
            side_effect=[
                subprocess.CompletedProcess([], 0, 'backtrace', ''),
                subprocess.TimeoutExpired('gdb', 5, output=b'#0 partial\xe2'),
                subprocess.CompletedProcess([], 0, '', ''),
            ],
        ) as run:
            report = consan_runtime_e2e.describe_hung_group(-1)
        self.assertEqual(
            [call.kwargs['timeout'] for call in run.call_args_list], [30, 5]
        )
        self.assertIn('backtrace', report)
        self.assertRegex(
            report, r'(?s)#0 partial\ufffd.*gdb did not finish within 5 seconds'
        )
        self.assertIn('gdb time budget exhausted', report)
        self.assertIn('process -3:', report)

    def test_interrupted_commands_are_killed(self):
        # The command runs in its own session, so a terminal interrupt reaches
        # only the driver.
        processes = []

        def interrupt(process, timeout=None):
            processes.append(process)
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            consan_runtime_e2e.subprocess.Popen, 'communicate', interrupt
        ):
            driver = Driver(argparse.Namespace(root=Path(directory), case='disjoint'))
            with self.assertRaises(KeyboardInterrupt):
                driver.run('prepare', ['sleep', '31'])
        (process,) = processes
        try:
            self.assertEqual(process.wait(timeout=5), -signal.SIGKILL)
            self.assertTrue(process.stdout.closed)
            self.assertTrue(process.stderr.closed)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_grouped_scenarios_keep_their_original_fixtures(self):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            source = build / 'source'
            source.mkdir()
            (build / 'CMakeCache.txt').write_text(
                f'CMAKE_HOME_DIRECTORY:INTERNAL={source.parent}\n'
                f'rocm_jit_suite_SOURCE_DIR:STATIC={source}\n'
            )
            binaries = {}
            for name in ('prepare', 'runner', 'inspect', 'plugin'):
                binaries[name] = build / name
                binaries[name].write_bytes(b'test driver input')
            fixtures = build / 'fixtures'
            for gpu, wave_size in (
                ('gfx942', 64),
                ('gfx950', 64),
                ('gfx1100', 32),
                ('gfx1100', 64),
                ('gfx1201', 32),
                ('gfx1201', 64),
                ('gfx1250', 32),
            ):
                target = fixtures / 'targets' / gpu / f'wave{wave_size}'
                target.mkdir(parents=True)
                for number in (1, 2, 3):
                    (target / f'group-{number}.hsaco').write_bytes(
                        b'fixture selection only'
                    )
                cases = [
                    ('grouped_disjoint', 1),
                    ('grouped_race', 3),
                    ('grouped_repeat', 2),
                    ('grouped_barrier', 2),
                ]
                for case, number in cases:
                    with self.subTest(gpu=gpu, wave_size=wave_size, case=case):
                        args = argparse.Namespace(
                            **binaries,
                            source=source,
                            fixtures=fixtures,
                            root=build / 'evidence',
                            case=case,
                            fixture_kind='assembly',
                            target=gpu,
                            wave_size=wave_size,
                            threads=2 * wave_size + 1,
                            workgroups=4,
                            launcher=None,
                            test_statistics=False,
                        )
                        driver = Driver(args)
                        with mock.patch.object(
                            driver,
                            'prepare_original',
                            side_effect=RuntimeError('stop before preparation'),
                        ) as prepare:
                            with self.assertRaisesRegex(
                                RuntimeError, 'stop before preparation'
                            ):
                                driver.execute()
                        prepare.assert_called_once_with(
                            target / f'group-{number}.hsaco',
                            driver.directory / 'original.hsaco',
                        )

    def test_wave64_grouped_rows_include_the_partial_third_wave(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = Driver(
                argparse.Namespace(
                    root=Path(directory),
                    case='grouped_disjoint',
                    threads=129,
                    wave_size=64,
                    workgroups=4,
                )
            )
            rows = []
            for group in range(4):
                for wave in range(3):
                    rows.append(
                        {
                            'serial': 1,
                            'workgroup_x': group,
                            'wave': wave,
                            'status': 3,
                            'loss': 0,
                            'final_sequence': 2,
                            'records': [
                                {
                                    'site': site,
                                    'sequence': site + 1,
                                    'offset': wave * 4,
                                    'commit': 0x43534143,
                                    'flags': 1,
                                    'width': 4,
                                    'mask': 1,
                                }
                                for site in range(2)
                            ],
                        }
                    )
            decoded = {
                'sites': [{'access': 2}, {'access': 1}],
                'executions': [
                    {
                        'serial': 1,
                        'argument_u32': 7,
                        'grid_x': 516,
                        'workgroup_size_x': 129,
                        'rows': rows,
                    }
                ],
            }
            driver.assert_workgroup_observations(decoded, 'grouped_disjoint')
            decoded['executions'][0]['rows'].pop()
            with self.assertRaises(AssertionError):
                driver.assert_workgroup_observations(decoded, 'grouped_disjoint')

    def test_grouped_output_requires_the_full_tracked_allocation(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = Driver(
                argparse.Namespace(
                    root=Path(directory),
                    case='grouped_race',
                    threads=65,
                    wave_size=32,
                    workgroups=16,
                )
            )
            with self.assertRaisesRegex(AssertionError, '12 bytes.*192 bytes'):
                driver.assert_workgroup_output_allocation(
                    {'output_allocation_bytes': 12}
                )
            for allocated_bytes in (192, 4096):
                driver.assert_workgroup_output_allocation(
                    {'output_allocation_bytes': allocated_bytes}
                )

    def test_grouped_output_extent_uses_the_actual_wave_size(self):
        for threads, required_bytes in ((65, 32), (129, 48)):
            with self.subTest(
                threads=threads
            ), tempfile.TemporaryDirectory() as directory:
                driver = Driver(
                    argparse.Namespace(
                        root=Path(directory),
                        case='grouped_isolation',
                        threads=threads,
                        wave_size=64,
                        workgroups=4,
                    )
                )
                driver.assert_workgroup_output_allocation(
                    {'output_allocation_bytes': required_bytes}
                )
                with self.assertRaisesRegex(AssertionError, 'ROCr output allocation'):
                    driver.assert_workgroup_output_allocation(
                        {'output_allocation_bytes': required_bytes - 1}
                    )

    def test_missing_statistics_checks_the_requested_agent_first(self):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            source = build / 'source'
            source.mkdir()
            (build / 'CMakeCache.txt').write_text(
                f'CMAKE_HOME_DIRECTORY:INTERNAL={source.parent}\n'
                f'rocm_jit_suite_SOURCE_DIR:STATIC={source}\n'
            )
            binaries = {}
            for name in ('prepare', 'runner', 'inspect', 'plugin'):
                binaries[name] = build / name
                binaries[name].write_bytes(b'test driver input')
            fixtures = build / 'fixtures'
            fixture = fixtures / 'targets' / 'gfx950' / 'wave64' / 'native-2.hsaco'
            fixture.parent.mkdir(parents=True)
            fixture.write_bytes(b'preflight fixture; never executed by this unit test')
            args = argparse.Namespace(
                **binaries,
                source=source,
                fixtures=fixtures,
                root=build / 'evidence',
                case='missing-statistics',
                fixture_kind='assembly',
                target='gfx950',
                wave_size=64,
                threads=128,
                launcher=None,
                test_statistics=False,
                amd_signals=False,
            )
            driver = Driver(args)
            with mock.patch.object(
                driver, 'run', side_effect=HardwareUnavailable
            ) as run:
                with self.assertRaises(HardwareUnavailable):
                    driver.execute()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], 'original-baseline')
            self.assertIn('--baseline', run.call_args.args[1])
            self.assertFalse((driver.directory / 'artifact').exists())


if __name__ == '__main__':
    unittest.main()
