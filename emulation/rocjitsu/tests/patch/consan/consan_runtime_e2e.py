# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise separate preparation, real HSA recording, and capture-reader processes."""

import argparse
import ctypes
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

from cell_selection_oracle import CELL_CASES, check_cell_records
from group_flat_width_oracle import FLAT_WIDTH_CASES, assert_flat_width_observations

# Row publication flags from the shared ConSan wire contract.
ROW_ENTERED = 1
ROW_EXITED = 2
ROW_EXHAUSTED = 4

# Every command normally finishes in about a second. The diagnostics taken
# after a timeout must also fit within the 120-second CTest limit.
RUN_TIMEOUT_SECONDS = 60
GDB_TIMEOUT_SECONDS = 30

# Yama lets the named tracer and its descendants attach. Naming the driver
# allows the gdb process it launches.
PR_SET_PTRACER = 0x59616D61

REPEATED_RECORDING_SECOND_LANES = {
    'recording_distinct_lanes': 1,
    'recording_repeated_lane_four': 4,
    'recording_repeated_disjoint': 0,
    'recording_repeated_same_lane': 0,
}


def recording_group_count(case, wave_size):
    return wave_size if case == 'recording_full_wave' else 5


def recording_peer_offset(case, wave_size):
    if case == 'recording_full_wave':
        return 4 * (wave_size - 1)
    return {
        'recording_fourth_address': 12,
        'recording_groups_disjoint': 20,
        'recording_repeated_disjoint': 32,
    }.get(case, 16)


SITE_SELECTION = {
    'site_dense': (1, 0),
    'site_first': (4, 0),
    'site_second': (4, 1),
    'site_none': (4, 3),
    'barrier_site_none': (4, 3),
}

# The two-group fixture runs twice with serials 1 and 2. For stride two
# the low hash bit is group X xor serial. At stride four, the product by
# 0x85ebca6b maps the first dispatch to residues 3 and 0.
WORKGROUP_SELECTION = {
    'grouped_sample_even': (2, 0),
    'grouped_sample_odd': (2, 1),
    'grouped_sample_empty': (4, 1),
}

PUBLICATION_CASES = (
    'publication',
    'publication_no_release',
    'publication_earlier_ds_wait',
    'publication_wrong_token',
    'publication_sampled_out',
    'publication_upper_exec',
)

# Materialize every tile in issue order before selecting an element and iteration.
# Each entry is an LDS byte offset, or None for a masked scatter source.
TENSOR_TILES = {
    'tensor_load_b32_rank2': [[4 * (2 * y + x) for y in range(2) for x in range(2)]],
    'tensor_store_b32_rank2': [
        [4 * (2 * y + x) if x == 0 else None for y in range(2) for x in range(2)]
    ],
    'tensor_load_b32_padding': [[4 * (3 * y + x) for y in range(2) for x in range(2)]],
    'tensor_load_b32_gather': [[4 * slot for slot in range(3)]],
    'tensor_store_b32_scatter': [
        [
            4 * slot if row < 2 else None
            for slot, row in enumerate((1, 1, 3, 3, 3, 3, 3, 0x10001))
        ]
    ],
    'tensor_load_b32_iterate': [
        [4 * (4 * iteration + z) for z in range(2)] for iteration in range(2)
    ],
    'tensor_store_b32_iterate': [
        [4 * (4 * iteration + z) if z == 0 else None for z in range(2)]
        for iteration in range(2)
    ],
    'tensor_load_b32_iterate_alias': [[4 * z for z in range(2)] for _ in range(2)],
}

CASES = (
    *PUBLICATION_CASES,
    *(
        f'{prefix}_{case}'
        for prefix in ('direct_lds', 'async_to_lds', 'async_from_lds')
        for case in ('correct', 'racy', 'overlap', 'adjacent')
    ),
    *(
        f'tensor_pipeline_{case}'
        for case in ('full', 'partial', 'zero', 'no_a', 'no_b', 'loop')
    ),
    'tensor_load_b8_overlap',
    'tensor_load_b16_overlap',
    'tensor_load_b32_overlap',
    'tensor_load_b32_two_writers',
    'tensor_load_b64_adjacent',
    'tensor_load_multi',
    'tensor_load_cell',
    *TENSOR_TILES,
    'tensor_load_b32_extent',
    'tensor_store_b8_readread',
    'tensor_store_b16_overlap',
    'tensor_store_b32_mixed',
    'tensor_store_b32_masked',
    'tensor_store_b64_adjacent',
    'async_to_lds_bounds',
    'async_from_lds_readread',
    *CELL_CASES,
    *WORKGROUP_SELECTION,
    *SITE_SELECTION,
    'race',
    'disjoint',
    'read_read',
    'collision',
    'uniform_store_read',
    'uniform_store_write',
    'uniform_store_varying',
    *(
        f'uniform_b{bits}_{half}_{variant}'
        for bits in (8, 16)
        for half in ('low', 'high')
        for variant in ('read', 'varying')
    ),
    *(
        f'uniform_b{bits}_{case}'
        for bits in (64, 96, 128)
        for case in ('read', 'varying')
    ),
    'single_lane',
    'repeat',
    'repeat_race',
    'alias',
    'immediate',
    'recording_distinct_lanes',
    'recording_repeated_lane_four',
    'recording_repeated_disjoint',
    'recording_groups_disjoint',
    'recording_fourth_address',
    'recording_fifth_address',
    'recording_full_wave',
    'recording_repeated_same_lane',
    'four_ranges',
    'exhausted',
    'empty',
    'branched',
    'high_lane',
    'barrier',
    'barrier_empty',
    'barrier_high',
    'barrier_separated',
    'barrier_multiple',
    'barrier_missing_second',
    'loop_zero',
    'loop_one',
    'loop_three',
    'loop_access_loss',
    'loop_sync_loss',
    'loop_no_b0',
    'loop_no_b0_full_journal',
    'loop_no_b0_sync_loss',
    'loop_no_b1',
    'loop_late',
    *(
        f'transpose_{bits}_{scenario}'
        for bits in (4, 6, 8, 16)
        for scenario in ('full', 'empty', 'partial', 'overlap', 'adjacent', 'short')
    ),
    *(
        f'atomic_{form}_{peer}'
        for form in ('u32', 'u64', 'f32', 'f64', 'cas')
        for peer in ('count', 'read', 'write', 'atomic', 'adjacent')
    ),
    *(
        f'flat_{direction}_{mode}'
        for direction in ('load', 'store')
        for mode in ('scalar', 'backward')
    ),
    *(
        f'flat_load_{scenario}'
        for scenario in (
            'overlap',
            'adjacent',
            'empty',
            'ordered',
            'offset',
            'readread',
            'likely',
            'strict',
            'helper',
            'helperordered',
            'helperstrict',
            'provenstrict',
            'alternate',
            'unknown',
            'unknownstrict',
            'nongroup',
            'nongroupstrict',
        )
    ),
    *(
        f'flat_store_{scenario}'
        for scenario in (
            'overlap',
            'adjacent',
            'ordered',
            'tail',
            'helper',
            'helperordered',
            'helperstrict',
        )
    ),
    *FLAT_WIDTH_CASES,
    'wide_u8',
    'wide_i8_alias_high',
    'wide_d16_u8',
    'wide_d16_i8_high',
    'wide_d16_u16',
    'wide_d16_overlap',
    'wide_d16_adjacent',
    'wide_b8_overlap',
    'wide_b8_adjacent',
    'wide_b8_disjoint',
    'wide_u16',
    'wide_i16',
    'wide_b64',
    'wide_dual_b32_normal_collision',
    *(
        f'wide_dual_b{bits}_{spacing}_{scenario}'
        for bits in (32, 64)
        for spacing in ('normal', 'stride64')
        for scenario in ('values_high', 'overlap', 'gap')
    ),
    'wide_b96',
    'wide_b96_alias_high',
    'wide_b96_overlap',
    'wide_b96_adjacent',
    'wide_b96_disjoint',
    'wide_b128',
    'wide_u16_high',
    'wide_i16_high',
    'wide_b64_high',
    'wide_b128_high',
    'wide_alias',
    'wide_collision',
    'mixed_overlap',
    'mixed_b16',
    'mixed_disjoint',
    'mixed_read_read',
    'mixed_barrier',
    'grouped_disjoint',
    'grouped_barrier',
    'grouped_empty',
    'grouped_race',
    'grouped_read_read',
    'grouped_isolation',
    'grouped_repeat',
    'grouped_oversized',
    'grouped_edge',
    'grouped_missing_id',
    'single_missing_id',
    'wrong-artifact',
    'bad-geometry',
    'profiling',
    'reused-signal',
    'missing-statistics',
    'batch-barrier-and',
    'batch-barrier-or',
    'late-barrier-and',
    'late-barrier-or',
)


def identity(path):
    content = path.read_bytes()
    return {
        'path': str(path),
        'bytes': len(content),
        'sha256': hashlib.sha256(content).hexdigest(),
    }


def build_root(path):
    for parent in path.parents:
        if (parent / 'CMakeCache.txt').is_file():
            return parent
    raise AssertionError(f'no worktree CMake build owns {path}')


def uniform_store_width(case):
    if case.startswith('uniform_b'):
        return int(case.split('_')[1][1:]) // 8
    return 4


def uniform_store_masks(wave_size):
    return (3 << 62, 1 << 63) if wave_size == 64 else (3, 1)


def allow_driver_tracer():
    driver_pid = ctypes.c_ulong(os.getppid())
    zero = ctypes.c_ulong(0)
    ctypes.CDLL(None).prctl(PR_SET_PTRACER, driver_pid, zero, zero, zero)


def read_proc(path):
    try:
        return path.read_text(errors='replace').strip()
    except OSError as error:
        return f'<{error.strerror or error}>'


def stat_fields(text):
    # Fields after the parenthesized command name, starting with the state.
    end = text.rfind(')')
    return [] if end < 0 else text[end + 2 :].split()


def process_group_members(group):
    members = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        fields = stat_fields(read_proc(entry / 'stat'))
        if len(fields) > 2 and fields[2] == str(group):
            members.append(int(entry.name))
    return sorted(members)


def describe_hung_process(pid, gdb, deadline):
    process = Path('/proc') / str(pid)
    command = read_proc(process / 'cmdline').replace('\0', ' ').strip()
    lines = [f'process {pid}: {command}']
    try:
        tasks = sorted((process / 'task').iterdir(), key=lambda task: int(task.name))
    except OSError as error:
        tasks = []
        lines.append(f'  threads unavailable: {error.strerror or error}')
    for task in tasks:
        state = (stat_fields(read_proc(task / 'stat')) or ['?'])[0]
        syscall_text = read_proc(task / 'syscall')
        syscall = (
            syscall_text
            if syscall_text.startswith('<')
            else (syscall_text.split() or ['?'])[0]
        )
        lines.append(
            f'  thread {task.name} {read_proc(task / "comm")}: state {state}, '
            f'wchan {read_proc(task / "wchan")}, syscall {syscall}'
        )
    if gdb is None:
        lines.append('  gdb not found; no user-space backtraces')
        return lines
    timeout = deadline - time.monotonic()
    if timeout <= 0:
        lines.append('  gdb time budget exhausted')
        return lines
    try:
        result = subprocess.run(
            [
                gdb,
                '-nx',
                '-batch',
                '-iex',
                'set debuginfod enabled off',
                '-p',
                str(pid),
                '-ex',
                'thread apply all bt',
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors='replace',
            timeout=timeout,
            check=False,
        )
        lines += [result.stdout, result.stderr]
        if result.returncode:
            lines.append(f'  gdb exited with status {result.returncode}')
    except subprocess.TimeoutExpired as error:
        # Keep the stacks GDB printed before the deadline. The exception holds
        # them as bytes, or None, even with text=True.
        lines += [
            (output or b'').decode(errors='replace')
            for output in (error.stdout, error.stderr)
        ]
        lines.append(f'  gdb did not finish within {timeout:g} seconds')
    except OSError as error:
        lines.append(f'  gdb could not start: {error.strerror or error}')
    return lines


def describe_hung_group(group):
    gdb = shutil.which('gdb')
    deadline = time.monotonic() + GDB_TIMEOUT_SECONDS
    try:
        members = process_group_members(group)
    except OSError as error:
        return f'process list unavailable: {error.strerror or error}\n'
    if not members:
        return 'no live processes found in process group\n'
    lines = []
    for pid in members:
        lines += describe_hung_process(pid, gdb, deadline)
    return '\n'.join(lines) + '\n'


class Driver:
    def __init__(self, args):
        self.args = args
        args.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        self.directory = Path(
            tempfile.mkdtemp(prefix=f'{stamp}-runtime-{args.case}-', dir=args.root)
        )
        self.commands = []
        self.inputs = {}
        self.environment = os.environ.copy()
        for name in (
            'HSA_TOOLS_LIB',
            'RJ_CONSAN_PLUGIN_PATH',
            'RJ_CONSAN_ARTIFACT_DIR',
            'RJ_CONSAN_CAPTURE_PATH',
            'RJ_CONSAN_SELECTION_PROFILE',
            'CONSAN_PROCESS_MAPS',
        ):
            self.environment.pop(name, None)

    def run(self, label, command, expected=0, environment=None):
        argv = [str(item) for item in command]
        if label in ('application', 'original-baseline'):
            argv += [
                '--target',
                self.args.target,
                '--wave-size',
                str(self.args.wave_size),
                '--threads',
                str(self.args.threads),
                '--workgroups',
                str(self.args.workgroups),
            ]
            if self.args.case == 'cell_even':
                argv += ['--dynamic-group-bytes', '4']
            if self.args.amd_signals:
                argv.append('--amd-signals')
            if self.args.case.startswith('wide_') and self.args.case.endswith('_high'):
                argv.append('--high-lane')
            if self.args.launcher:
                config = self.args.config
                if self.args.case in PUBLICATION_CASES:
                    mix = json.loads(config.read_text())
                    directory = self.directory / label
                    directory.mkdir()
                    mix['plugins'] = {'instruction-mix': {}}
                    mix['sinks'] = {'types': ['file'], 'dir': str(directory)}
                    config = directory / 'config.json'
                    config.write_text(json.dumps(mix))
                argv = [
                    str(self.args.launcher),
                    '--config',
                    str(config),
                    '--',
                    *argv,
                ]
        started = time.perf_counter()
        hang = None
        with subprocess.Popen(
            argv,
            env=environment or self.environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # Killing the command can leave a partial multibyte character.
            errors='backslashreplace',
            start_new_session=True,
            preexec_fn=allow_driver_tracer,
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=RUN_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                hang = describe_hung_group(process.pid)
            finally:
                # Terminal interrupts do not reach the command's own session.
                if process.returncode is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            if hang is not None:
                stdout, stderr = process.communicate()
        (self.directory / f'{label}.stdout').write_text(stdout)
        (self.directory / f'{label}.stderr').write_text(stderr)
        self.commands.append(
            {
                'label': label,
                'argv': argv,
                'exit_status': None if hang is not None else process.returncode,
                'timed_out': hang is not None,
                'elapsed_seconds': time.perf_counter() - started,
            }
        )
        if hang is not None:
            (self.directory / f'{label}.hang').write_text(hang)
            stdout_tail = '' if not stdout or stdout.endswith('\n') else '\n'
            raise AssertionError(
                f'{label}: no exit after {RUN_TIMEOUT_SECONDS} seconds\n'
                f'command: {argv!r}\n{hang}'
                f'--- stdout ---\n{stdout}{stdout_tail}--- stderr ---\n{stderr}'
            )
        if process.returncode == 77:
            if self.args.require_agent:
                raise AssertionError(
                    f'{label}: required simulated {self.args.target} agent unavailable'
                )
            raise HardwareUnavailable()
        assert (
            process.returncode == expected
        ), f'{label}: expected exit {expected}, got {process.returncode}\n{stderr}'
        return stdout

    def execute(self):
        args = self.args
        binaries = [args.prepare, args.runner, args.inspect, args.plugin]
        fixture_name = {
            **{case: config[0] for case, config in CELL_CASES.items()},
            'tensor_load_cell': 'tensor_load_multi',
            'repeat': 'disjoint',
            'repeat_race': 'race',
            'barrier_site_none': 'barrier',
            **dict.fromkeys(WORKGROUP_SELECTION, 'grouped_barrier'),
            'publication_sampled_out': 'publication',
            'grouped_repeat': 'grouped_barrier',
            'grouped_oversized': 'grouped_disjoint',
            'grouped_edge': 'grouped_disjoint',
            'single_missing_id': 'disjoint',
            'wrong-artifact': 'race',
            'bad-geometry': 'disjoint',
            'profiling': 'disjoint',
            'reused-signal': 'disjoint',
            'missing-statistics': 'disjoint',
            'batch-barrier-and': 'disjoint',
            'batch-barrier-or': 'disjoint',
            'late-barrier-and': 'disjoint',
            'late-barrier-or': 'disjoint',
        }.get(args.case, args.case)
        fixture_directory = (
            args.fixtures / 'targets' / args.target / f'wave{args.wave_size}'
        )
        if getattr(args, 'code_object_version', None) is not None:
            fixture_directory /= f'code-object-v{args.code_object_version}'
        if args.fixture_kind == 'named-assembly':
            fixture = fixture_directory / f'{fixture_name}.hsaco'
        elif fixture_name in SITE_SELECTION:
            fixture = fixture_directory / 'native-site-stores.hsaco'
        elif fixture_name.startswith(('transpose_', 'atomic_', 'flat_')):
            # Run both policies against identical original bytes.
            source_name = {
                'flat_load_helperstrict': 'flat_load_helper',
                'flat_store_helperstrict': 'flat_store_helper',
                'flat_load_strict': 'flat_load_likely',
                'flat_load_provenstrict': 'flat_load_overlap',
                'flat_load_unknownstrict': 'flat_load_unknown',
                'flat_load_nongroupstrict': 'flat_load_nongroup',
            }.get(fixture_name, fixture_name)
            fixture = fixture_directory / (
                'width-' + source_name.replace('_', '-') + '.hsaco'
            )
        elif fixture_name.startswith('wide_'):
            name = {'wide_alias': 'b128-alias', 'wide_collision': 'b64-collision'}.get(
                fixture_name, fixture_name.removeprefix('wide_').replace('_', '-')
            )
            fixture = fixture_directory / f'width-{name}.hsaco'
        elif fixture_name.startswith('mixed_'):
            number = {
                'mixed_overlap': 1,
                'mixed_b16': 2,
                'mixed_disjoint': 3,
                'mixed_read_read': 4,
                'mixed_barrier': 5,
            }[fixture_name]
            fixture = fixture_directory / f'mixed-{number}.hsaco'
        elif args.case == 'single_missing_id':
            fixture = fixture_directory / 'native-no-workgroup-id.hsaco'
        elif fixture_name.startswith('grouped_'):
            name = (
                'native-no-workgroup-id'
                if fixture_name == 'grouped_missing_id'
                else 'group-'
                + str(
                    {
                        'grouped_disjoint': 1,
                        'grouped_barrier': 2,
                        'grouped_race': 3,
                        'grouped_read_read': 4,
                        'grouped_empty': 5,
                        'grouped_isolation': 6,
                    }[fixture_name]
                )
            )
            fixture = fixture_directory / f'{name}.hsaco'
        else:
            case_number = {
                'race': 1,
                'disjoint': 2,
                'read_read': 3,
                'alias': 6,
                'high_lane': 14,
                'barrier': 15,
                'barrier_empty': 16,
                'barrier_high': 20,
                'barrier_separated': 21,
                'barrier_multiple': 24,
                'barrier_missing_second': 39,
                'loop_zero': 25,
                'loop_one': 26,
                'loop_three': 27,
                'loop_access_loss': 28,
                'loop_sync_loss': 29,
                'loop_no_b0': 30,
                'loop_no_b0_full_journal': 34,
                'loop_no_b0_sync_loss': 35,
                'loop_no_b1': 31,
                'loop_late': 32,
            }[fixture_name]
            prefix = 'hip' if args.fixture_kind == 'hip' else 'native'
            fixture = fixture_directory / f'{prefix}-{case_number}.hsaco'
        if args.launcher:
            binaries.append(args.launcher)
            assert args.config.is_file()
        roots = {build_root(path) for path in [*binaries, fixture]}
        assert len(roots) == 1, 'mixed build trees'
        cache = (roots.pop() / 'CMakeCache.txt').read_text()
        assert (
            f'rocm_jit_suite_SOURCE_DIR:STATIC={args.source}' in cache.splitlines()
        ), 'wrong source checkout'
        for path in [*binaries, fixture]:
            self.inputs[str(path)] = identity(path)
        original = self.directory / 'original.hsaco'
        entry = self.prepare_original(fixture, original)
        original_version = None
        if getattr(args, 'code_object_version', None) is not None:
            original_version = self.code_object_version(original, 'original-version')
        artifact = self.directory / 'artifact'
        launches = (
            2
            if args.case
            in (
                'repeat',
                'repeat_race',
                'branched',
                'reused-signal',
                'grouped_repeat',
                'barrier_multiple',
            )
            or args.case in WORKGROUP_SELECTION
            or args.case.startswith('loop_')
            else 1
        )
        defined = (
            fixture_name in ('disjoint', 'alias') or fixture_name in SITE_SELECTION
        )
        synchronized = fixture_name.startswith('barrier') or (
            fixture_name.startswith('loop_')
            and not fixture_name.startswith('loop_no_b0')
            and fixture_name != 'loop_no_b1'
        )
        mode = 'synchronized' if synchronized else ('defined' if defined else 'observe')
        wide = fixture_name.startswith('wide_')
        if fixture_name.startswith('publication') or fixture_name.startswith(
            ('transpose_', 'tensor_')
        ):
            mode = fixture_name
        if fixture_name.startswith('uniform_b'):
            mode = (
                fixture_name
                if uniform_store_width(fixture_name) < 4
                else 'wide_' + fixture_name.split('_')[1]
            )
        if fixture_name.startswith(('uniform_store_', 'recording_')):
            mode = 'defined'
        if fixture_name.startswith(('direct_lds_', 'async_to_lds_', 'async_from_lds_')):
            mode = (
                fixture_name
                if fixture_name.endswith('_correct')
                else fixture_name.rsplit('_', 1)[0] + '_unordered'
            )
        if fixture_name.startswith('atomic_'):
            mode = fixture_name if fixture_name.endswith('_count') else 'defined'
        if fixture_name.startswith('flat_'):
            mode = (
                fixture_name.replace('flat_saddr', 'flat_')
                if fixture_name in FLAT_WIDTH_CASES and fixture_name.endswith('_values')
                else 'defined'
            )
        if wide:
            mode = (
                'wide_b128'
                if fixture_name == 'wide_alias'
                else (
                    'wide_b64'
                    if fixture_name == 'wide_collision'
                    else fixture_name.removesuffix('_high')
                )
            )
        if fixture_name in ('wide_d16_overlap', 'wide_d16_adjacent'):
            mode = 'wide_d16_peer'
        if fixture_name.startswith('wide_b8_'):
            mode = 'wide_b8_peer'
        if fixture_name == 'wide_i8_alias_high':
            mode = 'wide_i8'
        if fixture_name.startswith('wide_dual_'):
            # A dual b32 operation returns two dwords, a dual b64 four.
            mode = 'wide_b64' if '_b32_' in fixture_name else 'wide_b128'
        if fixture_name.startswith('wide_b96'):
            mode = 'wide_b96'
        if fixture_name == 'mixed_barrier':
            mode = 'mixed'
        grouped = fixture_name in (
            'grouped_disjoint',
            'grouped_barrier',
            'grouped_empty',
        )
        if grouped:
            mode = 'grouped' if fixture_name == 'grouped_disjoint' else 'grouped_sync'
        # The missing-statistics diagnostic precedes device admission in the
        # runner. Check the requested agent first so an unavailable physical
        # target cannot pass that control without a matching device.
        if (
            fixture_name in SITE_SELECTION
            or fixture_name.startswith('publication')
            or synchronized
            or wide
            or fixture_name.startswith(
                (
                    'transpose_',
                    'tensor_',
                    'atomic_',
                    'flat_',
                    'uniform_',
                    'recording_',
                    'direct_lds_',
                    'async_to_lds_',
                    'async_from_lds_',
                )
            )
            or fixture_name == 'mixed_barrier'
            or (grouped and args.case not in ('grouped_oversized', 'grouped_edge'))
            or (
                defined
                and args.case
                in (
                    'disjoint',
                    'alias',
                    'repeat',
                    'single_missing_id',
                    'missing-statistics',
                )
            )
        ):
            self.run(
                'original-baseline',
                [args.runner, original, entry, launches, mode, '--baseline'],
            )
        quota_options = []
        if args.address_groups_per_site is not None:
            quota_options.append(
                f'--address-groups-per-site={args.address_groups_per_site}'
            )
        command = [args.prepare, original, args.target, entry, artifact, *quota_options]
        if args.case not in ('preset_higher', 'preset_high_empty'):
            # Start dense so each control exercises only its intended filters.
            command.append('--sampling-preset=max')
        if args.case.startswith('flat_') and args.case.endswith('strict'):
            command.append('--flat-policy=strict')
        if args.case in SITE_SELECTION and args.case != 'site_dense':
            stride, offset = SITE_SELECTION[args.case]
            command.extend([f'--site-stride={stride}', f'--site-offset={offset}'])
        if args.case in WORKGROUP_SELECTION:
            stride, offset = WORKGROUP_SELECTION[args.case]
            command.extend(
                [f'--workgroup-stride={stride}', f'--workgroup-offset={offset}']
            )
        if args.case == 'publication_sampled_out':
            # Workgroup 0 at serial 1 hashes to the odd residue.
            command.extend(['--workgroup-stride=2', '--workgroup-offset=0'])
        if args.case in ('preset_higher', 'preset_high_empty'):
            positive = args.case == 'preset_higher'
            _, stride, offset = CELL_CASES[args.case]
            explicit = self.directory / 'explicit-artifact'
            self.run(
                'prepare-explicit',
                [
                    args.prepare,
                    original,
                    args.target,
                    explicit,
                    '--entry',
                    entry,
                    *quota_options,
                    f'--workgroup-stride={1 if positive else 16}',
                    f'--cell-stride={stride}',
                    f'--cell-offset={offset}',
                ],
            )
            command.extend(
                ['--cell-offset=3', '--sampling-preset=higher']
                if positive
                else ['--sampling-preset=high']
            )
        elif args.case == 'tensor_load_b32_extent':
            command.extend(['--cell-stride=4', '--cell-offset=2'])
        elif args.case in ('tensor_store_b8_readread', 'tensor_store_b16_overlap'):
            # Keep the DMA and its peer (136/137) while excluding the wider
            # initialization store starting at 128 from the pair count.
            command.extend(['--cell-stride=4', '--cell-offset=2'])
        elif args.case == 'tensor_load_cell':
            command.extend(['--cell-stride=2', '--cell-offset=1'])
        elif args.case in CELL_CASES:
            _, stride, offset = CELL_CASES[args.case]
            command.extend([f'--cell-stride={stride}', f'--cell-offset={offset}'])
            if args.case == 'cell_ordered':
                command.extend(['--workgroup-stride=2', '--workgroup-offset=0'])
        preparation = self.run('prepare', command)
        profile = next(
            token.split('=', 1)[1]
            for token in preparation.split()
            if token.startswith('selection_profile=')
        )
        assert len(profile) == 64 and all(
            char in '0123456789abcdef' for char in profile
        )
        for name in ('prepared.hsaco', 'facts.bin', 'ready'):
            self.inputs[name] = identity(artifact / name)
            if args.case in ('preset_higher', 'preset_high_empty'):
                assert (artifact / name).read_bytes() == (explicit / name).read_bytes()
        if fixture_name.startswith('publication'):
            guest = original.read_bytes()
            prepared = (artifact / 'prepared.hsaco').read_bytes()
            atomic = struct.pack('<III', 0xEE0D407C, 0x02180005, 2)
            cdna = args.target in ('gfx942', 'gfx950')
            if cdna:
                atomic = struct.pack('<II', 0xDD098000, 0x001E0100)
            elif args.target == 'gfx1100':
                atomic = struct.pack('<II', 0xDCD64000, 0x001E0100)
            assert guest.count(atomic) == prepared.count(atomic) == 1
            pc, final = guest.index(atomic), prepared.index(atomic)
            nop, load, store, ds, xcnt = (
                0xBF800000,
                0xBFC00000,
                0xBFC10000,
                0xBFC60000,
                0xBFC50000,
            )
            wb = [0xEE0B007C, 0x00080000, 0]
            earlier_ds_wait = fixture_name == 'publication_earlier_ds_wait'
            weak = fixture_name == 'publication_no_release' or earlier_ds_wait
            branch_opcode = 0xBFA0
            if cdna:
                load = 0xBF8C0F70
                release = [0xE0A08000, 0, 0xBF8C0070]
                prefix = struct.pack('<3I', *([nop] * 3 if weak else release))
                acquire = struct.pack('<2I', 0xE0A48000, 0)
                branch_opcode = 0xBF82
            elif args.target == 'gfx1100':
                load = 0xBF8903F7
                prefix = struct.pack('<2I', 0xBC7C0000, nop if weak else 0xBF89FC07)
                acquire = struct.pack('<4I', 0xE0B00000, 0, 0xE0AC0000, 0)
            elif args.target == 'gfx1201':
                prefix = struct.pack('<2I', store, nop if weak else 0xBFC80000)
                acquire = struct.pack('<3I', 0xEE0AC07C, 0x00080000, 0)
            else:
                prefix = struct.pack(
                    '<9I',
                    load,
                    store,
                    *([nop] * 3 if weak else wb),
                    store,
                    load,
                    nop if weak else ds,
                    xcnt,
                )
                acquire = struct.pack('<5I', 0xEE0AC07C, 0x00080000, 0, load, ds)
            if earlier_ds_wait:
                # The original LDS drain precedes the addend definition.
                wait_distance = 16 if args.target == 'gfx1201' else 44
                if cdna:
                    wait_distance = 28
                guest_wait = pc - wait_distance
                prepared_wait = final - wait_distance
                assert (
                    guest[guest_wait : guest_wait + 4]
                    == prepared[prepared_wait : prepared_wait + 4]
                    == struct.pack('<I', 0xBF8CC07F if cdna else ds)
                )
            assert (
                guest[pc - len(prefix) : pc]
                == prepared[final - len(prefix) : final]
                == prefix
            )
            start = pc + len(atomic) + 4
            relocated = final + len(atomic) + 4
            assert (
                guest[start : start + len(acquire)]
                == prepared[relocated : relocated + len(acquire)]
                == acquire
            )
            branch, opcode = struct.unpack_from('<hH', prepared, final + len(atomic))
            assert opcode == branch_opcode
            target = relocated + branch * 4
            assert (
                prepared[target : target + 4]
                == guest[start - 4 : start]
                == struct.pack('<I', load)
            )
        if fixture_name.startswith(('async_to_lds_', 'async_from_lds_')):
            guest_image = original.read_bytes()
            prepared_image = (artifact / 'prepared.hsaco').read_bytes()
            # Each original 12-byte issue is immediately followed by ASYNC=0.
            wait = struct.pack('<I', 0xBFCA0000)
            if fixture_name.startswith('async_from_lds_'):
                # Stores use LDS v2 in VSRC and global v3 + s[4:5].
                issues = tuple(
                    (0xEE18C004 + index * 0x4000, 2 << 23, 3) for index in range(4)
                )
            else:
                # Loads use LDS v2 in VDST. B32 uses global v[8:9],
                # and the other widths use global v3 + s[4:5].
                issues = (
                    (0xEE17C004, 2, 3),
                    (0xEE18007C, 2, 8),
                    (0xEE184004, 2, 3),
                    (0xEE188004, 2, 3),
                )
            for words in issues:
                issue = struct.pack('<III', *words)
                assert guest_image.count(issue + wait) == 1
                assert prepared_image.count(issue) == 1
        if fixture_name.startswith('tensor_pipeline_'):
            guest = original.read_bytes()
            prepared = (artifact / 'prepared.hsaco').read_bytes()
            wait = struct.pack('<I', 0xBFCB0000)
            successor = wait + struct.pack('<I', 0x9807806A)
            assert guest.count(wait) == prepared.count(wait) == 2
            targets = []
            for opcode in (0xD0710001, 0xD0714001):
                issue = struct.pack('<III', opcode, 0x7C000000, 0x7C7C0800)
                assert guest.count(issue + successor) == prepared.count(issue) == 1
                branch = prepared.index(issue) + len(issue)
                displacement, opcode = struct.unpack_from('<hH', prepared, branch)
                assert opcode == 0xBFA0
                target = branch + 4 + 4 * displacement
                assert prepared[target : target + len(successor)] == successor
                targets.append(target)
            assert targets[0] < targets[1]
        elif fixture_name.startswith('tensor_'):
            store = fixture_name.startswith('tensor_store_')
            groups = 0x7C7C0800  # null D2 and D3
            if fixture_name.endswith(('_gather', '_scatter', '_iterate')):
                groups = 0x14100800  # s[16:19], s[20:23]
            elif fixture_name.endswith('_iterate_alias'):
                groups = 0x10100800  # same SGPR tuple for both optional groups
            issue = struct.pack(
                '<III', 0xD0714001 if store else 0xD0710001, 0x7C000000, groups
            )
            wait = struct.pack('<I', 0xBFCB0000)
            guest = original.read_bytes()
            prepared = (artifact / 'prepared.hsaco').read_bytes()
            continuation = struct.pack('<I', 0x9807806A)  # s_cselect_b32 s7, vcc_lo, 0
            if store:
                # Check pristine guest bytes: callable spills can add their own DS drains.
                producer = struct.pack('<II', 0xDB7C0000, 0x00000802)  # ds_store_b128
                ready = struct.pack('<I', 0xBFC60000)  # s_wait_dscnt 0
                assert guest.count(producer + ready) == 1
                assert guest.index(producer + ready) < guest.index(issue)
            assert guest.count(issue + continuation + wait) == 1
            assert prepared.count(issue) == prepared.count(wait) == 1
            # The trampoline resumes the scalar instruction before the original wait.
            branch = prepared.index(issue) + len(issue)
            displacement, opcode = struct.unpack_from('<hH', prepared, branch)
            assert opcode == 0xBFA0
            assert branch + 4 + 4 * displacement == prepared.index(continuation + wait)
        if original_version is not None:
            prepared_version = self.code_object_version(
                artifact / 'prepared.hsaco', 'prepared-version'
            )
            assert (
                prepared_version == original_version
            ), 'prepared code-object version changed'
            (self.directory / 'code-object-versions.json').write_text(
                json.dumps(
                    {'original': original_version, 'prepared': prepared_version},
                    indent=2,
                )
            )
        capture = self.directory / 'capture.bin'
        environment = self.environment | {
            'HSA_TOOLS_LIB': str(args.plugin),
            'RJ_CONSAN_PLUGIN_PATH': str(args.plugin),
            'RJ_CONSAN_ARTIFACT_DIR': str(artifact),
            'RJ_CONSAN_CAPTURE_PATH': str(capture),
            'RJ_CONSAN_SELECTION_PROFILE': profile,
            'CONSAN_PROCESS_MAPS': str(self.directory / 'process-maps.txt'),
        }
        options = {
            'bad-geometry': ['--bad-geometry'],
            'grouped_edge': ['--bad-geometry'],
            'profiling': ['--profiling'],
            'reused-signal': ['--reuse-signal'],
            'batch-barrier-and': ['--batch-barrier-and'],
            'batch-barrier-or': ['--batch-barrier-or'],
            'late-barrier-and': [
                '--batch-barrier-and',
                '--separate-barrier',
                '--bad-geometry',
            ],
            'late-barrier-or': [
                '--batch-barrier-or',
                '--separate-barrier',
                '--bad-geometry',
            ],
        }.get(args.case, [])
        if args.test_statistics:
            options.append('--test-statistics')
        if args.case == 'missing-statistics':
            assert not args.test_statistics
            self.run(
                'application',
                [args.runner, original, entry, launches, mode, '--test-statistics'],
                3,
                environment,
            )
            assert (
                'required ConSan test statistics interface is unavailable'
                in (self.directory / 'application.stderr').read_text()
            )
            assert not capture.exists(), 'missing test API published a capture'
            return
        expected_status = (
            20
            if args.case == 'wrong-artifact'
            else (
                21
                if args.case
                in (
                    'bad-geometry',
                    'grouped_edge',
                    'grouped_oversized',
                    'grouped_missing_id',
                    'reused-signal',
                    'batch-barrier-and',
                    'batch-barrier-or',
                    'late-barrier-and',
                    'late-barrier-or',
                )
                else 0
            )
        )
        if args.case == 'wrong-artifact':
            # A different, valid original image safely exercises exact matching.
            wrong = fixture_directory / 'disjoint.hsaco'
            self.inputs['mismatched-original'] = identity(wrong)
            shutil.copyfile(wrong, original)
        output = self.run(
            'application',
            [args.runner, original, entry, launches, mode, *options],
            expected_status,
            environment,
        )
        statistics = json.loads(output.splitlines()[-1])
        assert statistics['app_status'] == expected_status
        if expected_status:
            if args.case.startswith(('batch-barrier-', 'late-barrier-')):
                assert statistics['barrier_completion'] == -1
            count = 1 if args.case == 'reused-signal' else 0
            if args.test_statistics:
                assert statistics['submitted'] == count
            assert statistics['completed'] == count
            assert statistics['finish_status'] != 0
            assert not capture.exists(), 'failed run published a successful capture'
            return
        assert statistics['finish_status'] == 0
        assert statistics['completed'] == launches
        if fixture_name.startswith('grouped_'):
            self.assert_workgroup_output_allocation(statistics)
        counter_fields = ('submitted', 'forwarded', 'copied', 'written', 'reused')
        if args.test_statistics:
            for field in counter_fields[:-1]:
                assert statistics[field] == launches, (field, statistics)
            if launches > 1:
                assert statistics['reused'] == launches - 1
        else:
            assert not set(counter_fields) & statistics.keys(), statistics
        if args.case == 'profiling':
            assert statistics['profiling_status'] != 0
        maps = (self.directory / 'process-maps.txt').read_text()
        assert str(args.plugin) in maps, 'runtime DSO was not loaded'
        for forbidden in (
            ('libhsa_dbt.so', 'libhsa_dbi.so')
            if args.launcher
            else ('librocjitsu.so', 'libhsa_dbt.so', 'libhsa_dbi.so')
        ):
            assert forbidden not in maps, f'unexpected runtime dependency {forbidden}'
        # Consumer has no path to the runtime artifact store or original object.
        artifact.rename(self.directory / 'retired-artifact')
        original.rename(self.directory / 'retired-original.hsaco')
        result = self.run('inspect', [args.inspect, capture])
        assert result == self.run('inspect-replay', [args.inspect, capture])
        decoded = json.loads(result)
        assert decoded['execution_conditions'] == 15
        assert len(decoded['executions']) == launches
        if args.case in CELL_CASES:
            check_cell_records(
                args.case,
                decoded['executions'][0],
                args.wave_size,
                args.address_groups_per_site or 4,
            )
        else:
            self.assert_observations(decoded, fixture_name)
        if launches > 1:
            first, second = decoded['executions']
            assert first['slot'] == second['slot']
            assert first['report_address'] == second['report_address']
            assert second['generation'] == first['generation'] + 1
        self.inputs['capture'] = identity(capture)
        if args.case == 'disjoint':
            truncated = self.directory / 'truncated.bin'
            truncated.write_bytes(capture.read_bytes()[:-1])
            self.run('reject-truncated', [args.inspect, truncated], 2)
            missing = bytearray(capture.read_bytes())
            struct.pack_into('<Q', missing, 40, 0)
            missing[-32:] = hashlib.sha256(missing[:-32]).digest()
            missing_path = self.directory / 'missing-facts.bin'
            missing_path.write_bytes(missing)
            self.run(
                'reject-missing-facts-valid-checksum', [args.inspect, missing_path], 2
            )

    def prepare_original(self, fixture, original):
        shutil.copyfile(fixture, original)
        return 'lds_producer_consumer'

    def code_object_version(self, image, label):
        data = image.read_bytes()
        assert len(data) >= 64 and data[:4] == b'\x7fELF'
        assert data[4:6] == bytes((2, 1)), 'expected ELF64 little endian'
        version = self.args.code_object_version
        assert (
            data[7] == 64 and data[8] == version - 2
        ), 'unexpected emitted ELF ABI version'
        notes = self.run(label, [self.args.readelf, '--notes', image])
        metadata = re.findall(
            r'^amdhsa.version:\s*\n\s*- (\d+)\s*\n\s*- (\d+)', notes, re.M
        )
        assert len(metadata) == 1, 'expected one AMDHSA metadata version'
        metadata_version = [int(value) for value in metadata[0]]
        assert metadata_version == [1, 2], 'unexpected emitted AMDHSA metadata version'
        return {
            'code_object_version': version,
            'elf_abi': data[8],
            'metadata_version': metadata_version,
        }

    def assert_workgroup_output_allocation(self, statistics):
        waves = (self.args.threads + self.args.wave_size - 1) // self.args.wave_size
        required_bytes = self.args.workgroups * waves * 4
        allocated_bytes = statistics['output_allocation_bytes']
        assert allocated_bytes >= required_bytes, (
            f'ROCr output allocation has {allocated_bytes} bytes; '
            f'{self.args.workgroups} workgroups of {self.args.threads} threads '
            f'at wave{self.args.wave_size} require {required_bytes} bytes'
        )

    def assert_loop_observations(self, decoded, fixture):
        iterations = {
            'loop_zero': 0,
            'loop_one': 1,
            'loop_three': 3,
            'loop_access_loss': 6,
            'loop_sync_loss': 20,
            'loop_no_b0': 3,
            'loop_no_b0_full_journal': 16,
            'loop_no_b0_sync_loss': 20,
            'loop_no_b1': 3,
            'loop_late': 10,
        }[fixture]
        groups = 1 if fixture.startswith('loop_no_b0') or fixture == 'loop_no_b1' else 2
        late = fixture == 'loop_late'
        retained = 1 if late else min(iterations, 4)
        for index, execution in enumerate(decoded['executions']):
            assert execution['serial'] == index + 1
            assert execution['argument_u32'] == 7 + 16 * index
            assert len(execution['rows']) == 2
            for wave, row in enumerate(execution['rows']):
                assert row['serial'] == index + 1 and row['wave'] == wave
                assert row['final_sequence'] == (1 if late else iterations) + (
                    wave == 0
                )
                assert row['final_phase'] == groups * iterations
                assert row['loss'] == (0 if late else iterations - retained)
                assert row['sync_loss'] == max(groups * iterations - 16, 0)
                assert row['counter_exhausted'] == 0
                assert len(row['completions']) == min(groups * iterations, 16)
                for slot, completion in enumerate(row['completions']):
                    assert completion['commit'] == 0x43534243
                    assert completion['group'] == slot % groups
                    assert completion['occurrence'] == slot // groups + 1
                    assert completion['phase'] == slot + 1
                    assert completion['participants'] == 2
                assert len(row['records']) == retained + (wave == 0)
                for bank, record in enumerate(row['records'][:retained]):
                    assert record['commit'] == 0x43534143
                    assert record['site'] == wave
                    assert record['sequence'] == bank + 1
                    assert record['offset'] == 0 and record['width'] == 4
                    assert record['mask'] == 1 << bank and record['flags'] == 1
                    iteration = 9 if late else bank
                    assert record['phase'] == groups * iteration + (
                        wave == 1 and not fixture.startswith('loop_no_b0')
                    )
                if wave == 0:
                    tail = row['records'][-1]
                    assert (
                        tail['site'] == 2 and tail['offset'] == 4 and tail['mask'] == 1
                    )
                    assert tail['sequence'] == row['final_sequence']
                assert row['status'] == 3 + (
                    4 if row['loss'] or row['sync_loss'] else 0
                )

    def assert_transpose_observations(self, decoded, fixture):
        _, bits, scenario = fixture.split('_')
        wave_size = self.args.wave_size
        cdna4 = self.args.target == 'gfx950'
        width = 12 if bits == '6' else 16 if bits == '16' and not cdna4 else 8
        full = (1 << wave_size) - 1
        architectural = {'empty': 0, 'partial': 1 << (wave_size - 1), 'short': 15}.get(
            scenario, full
        )
        requests = architectural if cdna4 else full
        peer = scenario in ('overlap', 'adjacent')
        assert len(decoded['executions']) == 1
        assert len(decoded['sites']) == 2
        site = decoded['sites'][0 if peer else 1]
        assert site['transpose_bits'] == int(bits)
        rows = decoded['executions'][0]['rows']
        assert len(rows) == (2 if peer else 1)
        for wave, row in enumerate(rows):
            expected = []
            if peer and wave == 1:
                offset = 2112 + width - (4 if scenario == 'overlap' else 0)
                expected = [(1, 1, 2, 4, offset, 1, None)]
                loss = 0
            else:
                if not peer:
                    expected = [
                        (0, 1, 2, 16, 2048 + 16 * lane, 1 << lane, None)
                        for lane in range(4)
                    ]
                source_lanes = [
                    lane for lane in range(wave_size) if requests & (1 << lane)
                ]
                for lane in source_lanes[:4]:
                    mask = (
                        sum(1 << bit for bit in range(lane, wave_size, 4))
                        if peer
                        else 1 << lane
                    )
                    if scenario == 'short' and lane == 0:
                        mask = full ^ 0xE
                    offset = 2048 + lane * (32 if peer else 16)
                    expected.append(
                        (
                            0 if peer else 1,
                            1 if peer else 2,
                            1,
                            width,
                            offset,
                            mask,
                            architectural,
                        )
                    )
                loss = (
                    0 if peer or scenario == 'short' else 1 + (requests.bit_count() > 4)
                )
            assert row['status'] == ROW_ENTERED | ROW_EXITED | (
                ROW_EXHAUSTED if loss else 0
            )
            assert row['wave'] == wave and row['serial'] == 1
            assert row['loss'] == loss and row['final_sequence'] == expected[-1][1]
            assert len(row['records']) == len(expected)
            for record, (site, seq, kind, size, address, mask, anchor) in zip(
                row['records'], expected
            ):
                assert record['site'] == site and record['sequence'] == seq
                assert record['commit'] == 0x43534143
                assert decoded['sites'][site]['access'] == kind
                assert decoded['sites'][site]['width'] == record['width'] == size
                assert record['offset'] == address and record['mask'] == mask
                if anchor is None:
                    assert record['flags'] == 1
                else:
                    assert record['flags'] == 4 and record['anchor_exec'] == anchor

    def assert_atomic_observations(self, decoded, fixture):
        _, form, scenario = fixture.split('_')
        width = 8 if form in ('u64', 'f64') else 4
        high = 1 << (self.args.wave_size - 1)
        if scenario == 'count':
            kinds = [2, 3, 1]
            expected_rows = [
                [
                    (0, address, high),
                    (1, address, high if form == 'cas' else high | (high >> 1)),
                    (2, address, high),
                ]
                for address in (1024 - 3 * width, 1024 - width)
            ]
        else:
            kinds = [3, {'read': 1, 'write': 2, 'atomic': 3, 'adjacent': 2}[scenario]]
            start = 1024 - 2 * width
            peer = start if scenario == 'atomic' else start + width - 4
            expected_rows = [
                [(0, start, high)],
                [(1, peer + 4 if scenario == 'adjacent' else peer, high)],
            ]
        widths = [width] * len(kinds)
        if scenario not in ('count', 'atomic'):
            widths[1] = 4
        assert [(site['access'], site['width']) for site in decoded['sites']] == list(
            zip(kinds, widths)
        )
        (execution,) = decoded['executions']
        assert len(execution['rows']) == len(expected_rows)
        for wave, (row, expected) in enumerate(zip(execution['rows'], expected_rows)):
            assert row['wave'] == wave and row['serial'] == execution['serial'] == 1
            assert row['status'] == ROW_ENTERED | ROW_EXITED and row['loss'] == 0
            assert row['final_phase'] == 0 and not row['completions']
            assert row['final_sequence'] == len(row['records']) == len(expected)
            for sequence, (record, (site, address, mask)) in enumerate(
                zip(row['records'], expected), 1
            ):
                assert record['site'] == site and record['sequence'] == sequence
                assert record['commit'] == 0x43534143 and record['flags'] == 1
                assert (record['width'], record['offset'], record['mask']) == (
                    widths[site],
                    address,
                    mask,
                )

    def assert_flat_observations(self, decoded, fixture):
        _, direction, scenario = fixture.split('_')
        flat_store = direction == 'store'
        high = 1 << (self.args.wave_size - 1)
        ordered = scenario.endswith('ordered')
        omitted = scenario in (
            'helperstrict',
            'strict',
            'unknown',
            'unknownstrict',
            'nongroup',
            'nongroupstrict',
        )
        expected = [(1 if scenario == 'readread' or (flat_store and omitted) else 2, 4)]
        if not omitted:
            expected.append((1, 8 if scenario == 'tail' else 4))
            flat = decoded['sites'][0 if flat_store else 1]
            assert flat['origin'] == 'group_flat'
            assert flat['confidence'] == (
                'conservative'
                if scenario in ('likely', 'alternate', 'helper', 'helperordered')
                else 'exact'
            )
        assert [(s['access'], s['width']) for s in decoded['sites']] == expected
        (execution,) = decoded['executions']
        assert (
            execution['grid_x']
            == execution['workgroup_size_x']
            == 2 * self.args.wave_size
        )
        assert len(execution['rows']) == 2
        for wave, row in enumerate(execution['rows']):
            assert row['wave'] == wave and row['serial'] == execution['serial'] == 1
            assert row['status'] == ROW_ENTERED | ROW_EXITED and row['loss'] == 0
            assert row['final_phase'] == len(row['completions']) == int(ordered)
            if ordered:
                (barrier,) = row['completions']
                assert barrier['commit'] == 0x43534243 and barrier['participants'] == 2
                assert barrier['sequence'] == 1 - wave
            if (wave == 1 and scenario == 'empty') or (
                omitted and wave == int(not flat_store)
            ):
                assert row['final_sequence'] == 0 and not row['records']
                continue
            (record,) = row['records']
            assert (
                record['site'] == (0 if omitted else wave)
                and row['final_sequence'] == record['sequence'] == 1
            )
            assert record['commit'] == 0x43534143 and record['flags'] == 1
            assert record['phase'] == int(ordered and wave == 1)
            if wave and scenario == 'alternate':
                # This branch reads the global output buffer through its valid full pointer.
                # Its low dword is allocator-dependent; it is never an exact LDS observation.
                assert (record['width'], record['mask']) == (4, high)
                continue
            writer_collision = (
                flat_store and scenario in ('overlap', 'helper') and wave == 0
            )
            assert (record['width'], record['offset'], record['mask']) == (
                8 if wave and scenario == 'tail' else 4,
                1016 if wave and scenario in ('adjacent', 'tail') else 1020,
                high | (high >> 1) if writer_collision else high,
            )

    def assert_transfer_observations(self, decoded, fixture):
        sparse = fixture.endswith(('_overlap', '_adjacent', '_bounds', '_readread'))
        ordered = fixture.endswith('_correct')
        adjacent = fixture.endswith('_adjacent')
        from_lds = fixture.startswith('async_from_lds_')
        async_copy = from_lds or fixture.startswith('async_to_lds_')
        # Each tuple is the LDS array base, slot stride and transfer width.
        if async_copy:
            arrays = [(0, 4, 1), (128, 4, 4), (256, 8, 8), (512, 16, 16)]
        else:
            arrays = [(0, 4, 4)]
            if self.args.target == 'gfx950':
                arrays.append((256, 16, 16))
        peer_width = 1 if async_copy else 4
        high_lane = 29 if async_copy else 37
        lanes = [high_lane] if sparse else range(self.args.wave_size)
        transfer = [(1 if from_lds else 2, width) for _, _, width in arrays]
        peer_kind = 2 if from_lds and not fixture.endswith('_readread') else 1
        peer = [(peer_kind, peer_width if sparse else width) for _, _, width in arrays]
        sites = peer + transfer if from_lds else transfer + peer
        assert [(s['access'], s['width']) for s in decoded['sites']] == sites
        (execution,) = decoded['executions']
        writer, reader = execution['rows']
        for wave, row in enumerate((writer, reader)):
            assert row['wave'] == wave and row['status'] == ROW_ENTERED | ROW_EXITED
            assert row['loss'] == 0 and row['final_phase'] == int(ordered)
            assert len(row['completions']) == int(ordered)
            if ordered:
                (barrier,) = row['completions']
                assert (
                    barrier['participants'],
                    barrier['phase'],
                    barrier['occurrence'],
                ) == (2, 1, 1)
            expected = []
            for lane in lanes:
                for index, (base, stride, width) in enumerate(arrays):
                    offset = base + stride * lane
                    if fixture.endswith('_bounds') and not wave and width == 16:
                        offset += 0x10000
                    if wave == int(not from_lds) and sparse:
                        offset += width if adjacent else width - peer_width
                    expected.append((index + wave * len(arrays), offset, 1 << lane))
            assert sorted(
                (r['site'], r['offset'], r['mask']) for r in row['records']
            ) == sorted(expected)
            assert all(r['phase'] == int(ordered and wave) for r in row['records'])

    def assert_tensor_observations(self, decoded, fixture):
        (execution,) = decoded['executions']
        writer, peer = execution['rows']
        multi = fixture == 'tensor_load_multi'
        width = 4 if multi else int(fixture.split('_')[2][1:]) // 8
        store = fixture.startswith('tensor_store_')
        mixed = fixture.endswith('_mixed')
        masked = fixture.endswith('_masked')
        tiles = TENSOR_TILES.get(fixture)
        base = 136 if store and tiles is None else 128
        # In these fixtures an LDS initialization precedes the DMA.
        site = int(multi or store or tiles is not None)
        assert (decoded['sites'][site]['access'], decoded['sites'][site]['width']) == (
            1 if store else 2,
            0,
        )
        if fixture == 'tensor_load_b32_extent':
            # Cell filtering excludes every ordinary access. The tensor extent
            # qualification still reaches the row-level replay diagnostic.
            assert all(
                not row['records'] and row['loss'] == 0 for row in (writer, peer)
            )
            return
        if fixture == 'tensor_load_b32_two_writers':
            assert len(decoded['sites']) == 1
            for base, row in zip((128, 132), (writer, peer)):
                records = row['records']
                assert row['loss'] == 0
                assert sum(r['mask'].bit_count() for r in records) == 32
                assert len({r['offset'] for r in records}) == len(records)
                assert all(
                    (r['site'], r['width'], r['flags']) == (site, 4, 8)
                    and base <= r['offset'] < base + 512
                    and (r['offset'] - base) % 4 == 0
                    for r in records
                )
            return
        selected = {}
        # First dispatch, workgroup X/wave/phase zero.
        seed = 0x9E3779B9 ^ (site * 0x85EBCA6B)
        count = 8 if multi else 32 if mixed else 1
        for lane in range(32):
            # Group samples by first requesting lane, the recorder's quota order.
            value = ((seed ^ lane) * 0x9E3779B9) & 0xFFFFFFFF
            value ^= value >> 16
            if tiles:
                iteration_hash = (value * 0x85EBCA6B + 0x9E3779B9) & 0xFFFFFFFF
                tile = tiles[(iteration_hash * len(tiles)) >> 32]
                offset = tile[(value * len(tile)) >> 32]
            else:
                index = (value * count) >> 32
                offset = None if masked or (mixed and index != 0) else width * index
            if offset is None:
                continue
            address = base + offset
            if self.args.case == 'tensor_load_cell' and (address // 4) % 2 != 1:
                continue
            selected[address] = selected.get(address, 0) | (1 << lane)
        quota = self.args.address_groups_per_site or 4
        records = [r for r in writer['records'] if r['site'] == site]
        assert [(r['offset'], r['mask']) for r in records] == list(selected.items())[
            :quota
        ]
        assert all(r['width'] == width and r['flags'] == 8 for r in records)
        assert writer['loss'] == int(len(selected) > quota)
        assert not any(r['site'] == site for r in peer['records'])
        if tiles:
            # Check both 16-byte initialization and readback groups on the issuing
            # wave, and the disjoint single-byte peer beyond the eight-word tile.
            assert [
                (r['site'], r['offset'], r['width'], r['mask'])
                for r in writer['records']
                if r['site'] != site
            ] == [
                (ordinary, base + 16 * lane, 16, 1 << lane)
                for ordinary in (0, 2)
                for lane in range(2)
            ]
            assert [
                (r['site'], r['offset'], r['width'], r['mask']) for r in peer['records']
            ] == [(3, base + 32, 1, 1 << 29)]
            return
        if store:
            peer_site = site + 1
            assert decoded['sites'][peer_site]['access'] == (
                1 if fixture.endswith('_readread') else 2
            )
            assert all(r['site'] == peer_site for r in peer['records'])
            filtered = fixture.endswith(('_readread', '_overlap'))
            assert [
                (r['offset'], r['width'], r['mask'])
                for r in writer['records']
                if r['site'] != site
            ] == ([] if filtered else [(128, 16, 1)])
            peer_address = base + (
                0
                if fixture.endswith('_readread')
                else 1 if fixture.endswith('_overlap') else 8
            )
        else:
            peer_address = base + (
                32 if multi else width - int(fixture.endswith('_overlap'))
            )
        expected_peer = (
            [] if self.args.case == 'tensor_load_cell' else [(peer_address, 1, 1 << 29)]
        )
        assert [
            (r['offset'], r['width'], r['mask']) for r in peer['records']
        ] == expected_peer

    def assert_observations(self, decoded, fixture):
        if fixture.startswith('publication'):
            if self.args.launcher:
                for label in ('original-baseline', 'application'):
                    path = self.directory / label / 'instruction-mix.log'
                    (dispatch,) = (
                        r
                        for r in map(json.loads, path.read_text().splitlines())
                        if r['record'] == 'dispatch'
                    )
                    assert dispatch['kernel_name'] == 'lds_producer_consumer'
                    assert dispatch['waves_per_workgroup'] == 2
                    mnemonic = (
                        'global_atomic_add'
                        if self.args.target in ('gfx942', 'gfx950')
                        else 'global_atomic_add_u32'
                    )
                    assert dispatch['mnemonics'][mnemonic]['executions'] == 2
            (execution,) = decoded['executions']
            rows = execution['rows']
            assert len(rows) == 2
            output = (self.directory / 'application.stdout').read_text()
            values = re.search(r'output=(\d+),(\d+)', output)
            address = int(re.search(r'counter_address=(\d+)', output)[1])
            assert sorted(int(values[i]) for i in (1, 2)) == [0, 1]
            sampled_out = self.args.case == 'publication_sampled_out'
            upper_exec = fixture == 'publication_upper_exec'
            for wave, row in enumerate(rows):
                assert row['wave'] == wave
                old = int(values[wave + 1])
                assert row['publication'] == [
                    0x43535041,
                    0 if upper_exec else 1,
                    address + (4 * wave if fixture == 'publication_wrong_token' else 0),
                    old,
                    old + 1,
                    0 if sampled_out else 1,
                    1,
                ]
                expected_records = []
                if not sampled_out:
                    expected_records.append((wave * 4, 1))
                    if old:
                        expected_records.extend([(0, 1), (4, 1)])
                else:
                    assert row['final_sequence'] == 0
                assert [
                    (record['offset'], record['mask']) for record in row['records']
                ] == expected_records
            return
        if fixture.startswith('tensor_pipeline_'):
            no_a, no_b = fixture.endswith('_no_a'), fixture.endswith('_no_b')
            loop = fixture.endswith('_loop')
            phases = 2 - no_a - no_b
            sites = [(2, 0), (2 if loop else 1, 4), (1 if loop else 2, 4), (1, 0)]
            assert [(s['access'], s['width']) for s in decoded['sites']] == sites
            (execution,) = decoded['executions']
            assert len(execution['rows']) == 3
            full = 0xFFFFFFFF
            records = [
                [(0, 32, full, 0)],
                (
                    [(1, 64, 1, 0), (2, 32, 1, 2)]
                    if loop
                    else [(1, 32, 1, int(not no_a)), (2, 64, 1, int(not no_a))]
                ),
                [(3, 64, full, phases)],
            ]
            for wave, row in enumerate(execution['rows']):
                assert row['wave'] == wave and row['status'] == ROW_ENTERED | ROW_EXITED
                assert row['loss'] == 0 and row['final_phase'] == phases
                assert [
                    (r['site'], r['offset'], r['mask'], r['phase'])
                    for r in row['records']
                ] == records[wave]
                assert all(r['width'] == 4 for r in row['records'])
                for completion in row['completions']:
                    assert completion['commit'] == 0x43534243
                    assert completion['sequence'] == sum(
                        phase < completion['phase'] for _, _, _, phase in records[wave]
                    )
                assert [
                    (c['group'], c['occurrence'], c['phase'], c['participants'])
                    for c in row['completions']
                ] == [
                    (0 if loop else i, i + 1 if loop else 1, i + 1, 3)
                    for i in range(phases)
                ]
            return
        if fixture.startswith('tensor_'):
            self.assert_tensor_observations(decoded, fixture)
            return
        if fixture.startswith(('direct_lds_', 'async_to_lds_', 'async_from_lds_')):
            self.assert_transfer_observations(decoded, fixture)
            return
        if fixture.startswith('recording_'):
            (execution,) = decoded['executions']
            writer, reader = execution['rows']
            quota = self.args.address_groups_per_site or 4
            second_lane = REPEATED_RECORDING_SECOND_LANES.get(fixture)
            repeated = second_lane is not None
            group_count = recording_group_count(fixture, self.args.wave_size)
            complete = 0 < second_lane < quota if repeated else quota >= group_count
            assert execution['address_groups_per_site'] == quota
            assert execution['report_bytes'] == 64 + 2 * (
                64 + 2 * quota * 64 + 512 * repeated
            )
            assert [row['wave'] for row in (writer, reader)] == [0, 1]
            assert [row['loss'] for row in (writer, reader)] == [int(not complete), 0]
            if repeated:
                expected = [(0, 0, 1, 0, 1)]
                if complete:
                    expected.append((0, 16, 1 << second_lane, 1, 2))
            else:
                expected = [
                    (0, 4 * lane, 1 << lane, 0, 1)
                    for lane in range(min(group_count, quota))
                ]
            peer = recording_peer_offset(fixture, self.args.wave_size)
            expected.append((1, peer, 1, int(repeated), 1))
            assert len(reader['records']) == 1
            assert all(
                record['width'] == 4
                for row in (writer, reader)
                for record in row['records']
            )
            assert [
                (r['site'], r['offset'], r['mask'], r['phase'], r['sequence'])
                for row in (writer, reader)
                for r in row['records']
            ] == expected
            return
        if self.args.case == 'barrier_site_none':
            assert decoded['sites'] == []
            (execution,) = decoded['executions']
            assert len(execution['rows']) == 2
            for row in execution['rows']:
                assert row['status'] == ROW_ENTERED | ROW_EXITED and row['loss'] == 0
                assert row['records'] == []
                assert row['final_phase'] == len(row['completions']) == 1
            return
        if fixture in SITE_SELECTION:
            stride, residue = SITE_SELECTION[fixture]
            ordinals = [i for i in range(3) if i % stride == residue]
            assert [site['access'] for site in decoded['sites']] == [
                (2, 2, 1)[ordinal] for ordinal in ordinals
            ]
            (execution,) = decoded['executions']
            assert len(execution['rows']) == 2
            for wave, row in enumerate(execution['rows']):
                assert row['status'] == ROW_ENTERED | ROW_EXITED and row['loss'] == 0
                assert [
                    (r['site'], r['offset'], r['mask']) for r in row['records']
                ] == [
                    (site, 4 * wave, 1)
                    for site, ordinal in enumerate(ordinals)
                    if ordinal in (wave, 2)
                ]
            return
        if fixture in FLAT_WIDTH_CASES:
            assert_flat_width_observations(
                decoded, fixture, self.args.wave_size, ROW_ENTERED | ROW_EXITED
            )
            return
        if fixture.startswith('flat_'):
            self.assert_flat_observations(decoded, fixture)
            return
        if fixture.startswith('atomic_'):
            self.assert_atomic_observations(decoded, fixture)
            return
        if fixture.startswith('transpose_'):
            self.assert_transpose_observations(decoded, fixture)
            return
        if fixture.startswith('loop_'):
            self.assert_loop_observations(decoded, fixture)
            return
        if fixture.startswith('wide_dual_'):
            self.assert_dual_observations(decoded, fixture)
            return
        if fixture.startswith(('wide_', 'mixed_')):
            self.assert_width_observations(decoded, fixture)
            return
        if fixture.startswith('grouped_'):
            self.assert_workgroup_observations(decoded, fixture)
            return
        expected = {
            'race': 2,
            'high_lane': 2,
            'barrier': 2,
            'barrier_empty': 2,
            'barrier_high': 2,
            'barrier_separated': 2,
            'barrier_multiple': 3,
            'barrier_missing_second': 3,
            'disjoint': 4,
            'read_read': 2,
            'collision': 1,
            'uniform_store_read': 2,
            'uniform_store_write': 2,
            'uniform_store_varying': 2,
            'single_lane': 1,
            'alias': 4,
            'immediate': 2,
            'four_ranges': 4,
            'exhausted': 4,
            'empty': 0,
        }
        kinds = {site['id']: site['access'] for site in decoded['sites']}
        store_width = uniform_store_width(fixture)
        subword = store_width < 4
        for index, execution in enumerate(decoded['executions']):
            assert execution['serial'] == index + 1
            assert execution['argument_u32'] == 7 + 16 * index
            rows = execution['rows']
            wave_count = (
                self.args.threads + self.args.wave_size - 1
            ) // self.args.wave_size
            assert len(rows) == wave_count
            observations = []
            for wave, row in enumerate(rows):
                assert row['wave'] == wave and row['serial'] == index + 1
                if fixture.startswith('barrier'):
                    phases = 2 if fixture == 'barrier_multiple' else 1
                    assert row['final_phase'] == phases
                    assert len(row['completions']) == phases
                    for group, completion in enumerate(row['completions']):
                        assert completion['commit'] == 0x43534243
                        assert (
                            completion['group'] == group
                            and completion['occurrence'] == 1
                        )
                        assert completion['phase'] == group + 1
                        assert completion['participants'] == wave_count
                        assert completion['sequence'] == (
                            1 if wave == 0 else (group if wave == 1 else 0)
                        )
                exhausted = fixture == 'exhausted' and wave == 0
                assert row['status'] == (
                    ROW_ENTERED | ROW_EXITED | (ROW_EXHAUSTED if exhausted else 0)
                )
                assert row['loss'] == (1 if exhausted else 0)
                sequences = set()
                for record in row['records']:
                    assert record['commit'] == 0x43534143
                    if subword:
                        width = (4, 2, store_width, store_width, 4)[record['site']]
                    else:
                        width = store_width if record['site'] < 2 else 4
                    assert record['width'] == width and record['flags'] == 1
                    assert record['site'] in kinds
                    assert record['mask'] > 0
                    sequences.add(record['sequence'])
                    observations.append((wave, kinds[record['site']], record))
                assert sequences == set(range(1, row['final_sequence'] + 1))
            count = (
                (index + 1)
                if fixture == 'branched'
                else (
                    2 * wave_count
                    if fixture in ('disjoint', 'alias')
                    else (
                        wave_count
                        if self.args.fixture_kind == 'hip' and fixture == 'read_read'
                        else (
                            (7 if subword else 3)
                            if fixture.startswith('uniform_b')
                            else expected[fixture]
                        )
                    )
                )
            )
            assert len(observations) == count, observations
            if fixture.startswith('uniform_'):
                writer_mask, peer_mask = uniform_store_masks(self.args.wave_size)
                if subword:
                    first_lane = writer_mask & -writer_mask
                    expected_rows = [
                        (0, kind, site, mask, offset)
                        for site, kind in ((0, 2), (1, 1))
                        for mask, offset in ((first_lane, 32), (first_lane << 1, 36))
                    ]
                    expected_rows += [
                        (0, 2, 2, writer_mask, 0),
                        (0, 1, 3, writer_mask, 0),
                        (1, 1, 4, peer_mask, 0),
                    ]
                else:
                    expected_rows = [(0, 2, 0, writer_mask, 0)]
                    if store_width > 4:
                        expected_rows.append((0, 1, 1, writer_mask, 0))
                    peer_kind = 2 if fixture == 'uniform_store_write' else 1
                    expected_rows.append(
                        (1, peer_kind, len(expected_rows), peer_mask, store_width - 4)
                    )
                assert [
                    (wave, kind, record['site'], record['mask'], record['offset'])
                    for wave, kind, record in observations
                ] == expected_rows
            if fixture in ('race', 'read_read', 'high_lane'):
                assert [
                    (wave, kind, record['mask'], record['offset'])
                    for wave, kind, record in observations
                ] == [
                    (
                        wave,
                        1 if fixture == 'read_read' or wave else 2,
                        (
                            (1 << (self.args.wave_size - 1))
                            if fixture == 'high_lane'
                            else 1
                        ),
                        0,
                    )
                    for wave in range(wave_count)
                ]
            if fixture in ('barrier_multiple', 'barrier_missing_second'):
                assert [
                    (wave, kind, record['site'], record['phase'], record['sequence'])
                    for wave, kind, record in observations
                ] == [
                    (0, 2, 0, 0, 1),
                    (0, 2, 2, 2 if fixture == 'barrier_multiple' else 1, 2),
                    (1, 1, 1, 1, 1),
                ]
                assert all(
                    record['mask'] == 1 and record['offset'] == 0
                    for _, _, record in observations
                )
            if fixture in ('disjoint', 'alias'):
                assert [
                    (wave, kind, record['mask'], record['offset'])
                    for wave, kind, record in observations
                ] == [
                    (wave, kind, 1, 4 * wave)
                    for wave in range(wave_count)
                    for kind in (2, 1)
                ]
            if fixture in ('collision', 'single_lane'):
                wave, kind, record = observations[0]
                assert (wave, kind, record['mask'], record['offset']) == (
                    0,
                    2,
                    3 if fixture == 'collision' else 1,
                    0,
                )
            if fixture in ('four_ranges', 'exhausted'):
                assert [
                    (wave, kind, record['mask'], record['offset'])
                    for wave, kind, record in observations
                ] == [(0, 2, 1 << lane, 4 * lane) for lane in range(4)]

    def assert_d16_row(self, decoded, fixture, wave, records):
        high = fixture.endswith('_high')
        wave_size = self.args.wave_size
        mask = (1 << (wave_size - 1)) if high else 1
        if fixture in ('wide_d16_overlap', 'wide_d16_adjacent'):
            expected = (
                [
                    (0, 2, 1, 3),
                    (1, 2, 2, 2),
                    (2, 1, 1, 3),
                    (3, 1, 1, 3),
                    (4, 1, 1, 3),
                    (5, 1, 1, 3),
                    (6, 1, 2, 2),
                    (7, 1, 2, 2),
                ]
                if wave == 0
                else [(8, 2, 4, 0 if fixture == 'wide_d16_overlap' else 4)]
            )
        else:
            base = 1012 + 4 * wave
            width = 2 if fixture == 'wide_d16_u16' else 1
            address = base + 4 - width
            expected = [
                (0, 2, 4, base),
                (1, 2, width, address),
                (2, 1, width, address),
                (3, 1, width, address),
                (4, 1, 4, base),
            ]
            if high and (wave + 1) * wave_size > self.args.threads:
                expected = []
        assert len(records) == len(expected)
        for seq, (record, (site_id, kind, width, address)) in enumerate(
            zip(records, expected), 1
        ):
            assert record['site'] == site_id and record['sequence'] == seq
            assert decoded['sites'][site_id]['access'] == kind
            assert decoded['sites'][site_id]['width'] == record['width'] == width
            assert record['offset'] == address and record['mask'] == mask

    def assert_dual_observations(self, decoded, fixture):
        width = 4 if '_b32_' in fixture else 8
        scale = width * (64 if '_stride64_' in fixture else 1)
        offsets = [3 * scale, 5 * scale]
        if fixture.endswith('_collision'):
            (site,) = decoded['sites']
            assert (site['access'], site['width'], site['range_offsets']) == (
                2,
                4,
                offsets,
            )
            (execution,) = decoded['executions']
            (row,) = execution['rows']
            assert row['status'] == ROW_ENTERED | ROW_EXITED and row['loss'] == 0
            assert row['final_sequence'] == 1
            assert sorted(
                (rec['site'], rec['sequence'], rec['offset'], rec['width'], rec['mask'])
                for rec in row['records']
            ) == [(0, 1, 8, 4, 1), (0, 1, 16, 4, 2)]
            return
        values = fixture.endswith('_values_high')
        mask = 1 << (self.args.wave_size - 1) if values else 1
        if values:
            # Wave zero seeds the two elements with independent ordinary writes.
            # Wave one reads both elements back with independent ordinary loads.
            sites = [
                (2, width),
                (2, width),
                (1, width),
                (2, width),
                (1, width),
                (1, width),
            ]
            dual_sites = (2, 3)
            rows = [
                [(0, 8 + offsets[0]), (1, 8 + offsets[1]), (2, 8)],
                [(3, 40), (4, 40 + offsets[0]), (5, 40 + offsets[1])],
                [],
            ]
        else:
            sites = [(2, width), (1, width), (2, 4)]
            dual_sites = (0, 1)
            peer = 8 + (5 if fixture.endswith('_overlap') else 4) * scale
            rows = [[(0, 8), (1, 8)], [(2, peer)]]
        assert [(site['access'], site['width']) for site in decoded['sites']] == sites
        for ordinal in dual_sites:
            assert decoded['sites'][ordinal]['range_offsets'] == offsets
        for execution in decoded['executions']:
            assert len(execution['rows']) == len(rows)
            for wave, (row, expected) in enumerate(zip(execution['rows'], rows)):
                assert row['wave'] == wave
                assert row['status'] == ROW_ENTERED | ROW_EXITED and row['loss'] == 0
                assert row['final_sequence'] == len(expected) == len(row['records'])
                for sequence, (record, (site, base)) in enumerate(
                    zip(row['records'], expected), 1
                ):
                    assert (record['site'], record['offset'], record['width']) == (
                        site,
                        base,
                        sites[site][1],
                    )
                    assert record['sequence'] == sequence and record['mask'] == mask

    def assert_width_observations(self, decoded, fixture):
        wave_size = self.args.wave_size
        waves = (self.args.threads + wave_size - 1) // wave_size
        wide = fixture.startswith('wide_')
        width = (
            2
            if '16' in fixture
            else (16 if '128' in fixture or fixture == 'wide_alias' else 8)
        )
        if fixture.startswith('wide_b96'):
            width = 12
        peer_offset = {
            'wide_b96_overlap': 24,
            'wide_b96_adjacent': 28,
            'wide_b96_disjoint': 32,
        }.get(fixture)
        byte_stride = {
            'wide_b8_overlap': 0,
            'wide_b8_adjacent': 1,
            'wide_b8_disjoint': 2,
        }.get(fixture)
        high = fixture.endswith('_high')
        for index, execution in enumerate(decoded['executions']):
            assert execution['serial'] == index + 1
            assert len(execution['rows']) == waves
            total = 0
            for wave, row in enumerate(execution['rows']):
                assert row['wave'] == wave and row['serial'] == index + 1
                assert row['status'] == ROW_ENTERED | ROW_EXITED and row['loss'] == 0
                records = row['records']
                if fixture.startswith('wide_d16_'):
                    assert row['final_sequence'] == len(records)
                    self.assert_d16_row(decoded, fixture, wave, records)
                elif byte_stride is not None:
                    assert waves == 2
                    assert row['final_sequence'] == len(records) == 1
                    record = records[0]
                    assert record['sequence'] == record['mask'] == record['width'] == 1
                    assert record['site'] == 0
                    assert decoded['sites'][0]['access'] == 2
                    assert decoded['sites'][0]['width'] == 1
                    assert record['offset'] == 1020 + wave * byte_stride
                elif fixture in ('wide_u8', 'wide_i8_alias_high'):
                    mask = (1 << (wave_size - 1)) if high else 1
                    base = 1012 + 4 * wave
                    expected = [
                        (2, 4, base),
                        (2, 1, base + 3),
                        (1, 1, base + 3),
                        (1, 4, base),
                    ]
                    if high and (wave + 1) * wave_size > self.args.threads:
                        expected = []
                    assert row['final_sequence'] == len(records) == len(expected)
                    for site_id, (record, (access, size, offset)) in enumerate(
                        zip(records, expected)
                    ):
                        assert (
                            record['sequence'] == site_id + 1
                            and record['site'] == site_id
                        )
                        assert decoded['sites'][site_id]['access'] == access
                        assert (
                            decoded['sites'][site_id]['width']
                            == record['width']
                            == size
                        )
                        assert record['offset'] == offset and record['mask'] == mask
                elif peer_offset is not None:
                    assert waves == 2
                    assert row['final_sequence'] == len(records) == 1
                    record = records[0]
                    assert record['mask'] == record['sequence'] == 1
                    site = decoded['sites'][record['site']]
                    assert site['access'] == 2
                    assert site['width'] == record['width'] == (4 if wave else 12)
                    assert record['offset'] == (peer_offset if wave else 16)
                elif wide:
                    active = (
                        not high or wave * wave_size + wave_size - 1 < self.args.threads
                    )
                    assert row['final_sequence'] == (2 if active else 0)
                    assert len(records) == (2 if active else 0)
                    mask = (
                        (1 << (wave_size - 1))
                        if high
                        else (
                            3
                            if fixture == 'wide_collision'
                            and wave * wave_size + 1 < self.args.threads
                            else 1
                        )
                    )
                    for sequence, record in enumerate(records, 1):
                        assert record['sequence'] == sequence
                        assert record['mask'] == mask
                        assert decoded['sites'][record['site']]['access'] == (
                            2 if sequence == 1 else 1
                        )
                        assert record['width'] == width
                        assert (
                            record['offset']
                            == wave * 16 + {2: 2, 8: 8, 12: 16, 16: 16}[width]
                        )
                        assert (
                            record['width'] == decoded['sites'][record['site']]['width']
                        )
                else:
                    assert len(records) == (1 if wave < 2 else 0)
                    assert row['final_sequence'] == (1 if wave < 2 else 0)
                    if records:
                        record = records[0]
                        widths = (4, 2) if fixture == 'mixed_b16' else (8, 4)
                        assert record['width'] == widths[wave] and record['mask'] == 1
                        assert record['offset'] == (
                            0
                            if wave == 0
                            else (
                                2
                                if fixture == 'mixed_b16'
                                else 8 if fixture == 'mixed_disjoint' else 4
                            )
                        )
                        assert decoded['sites'][record['site']]['access'] == (
                            1 if wave or fixture == 'mixed_read_read' else 2
                        )
                for record in records:
                    assert record['commit'] == 0x43534143 and record['flags'] == 1
                total += len(records)
            assert total > 0

    def assert_workgroup_observations(self, decoded, fixture):
        groups = self.args.workgroups
        waves = (self.args.threads + self.args.wave_size - 1) // self.args.wave_size
        for index, execution in enumerate(decoded['executions']):
            assert execution['serial'] == index + 1
            assert execution['argument_u32'] == 7 + 16 * index
            assert execution['grid_x'] == groups * self.args.threads
            assert execution['workgroup_size_x'] == self.args.threads
            assert len(execution['rows']) == groups * waves
            selected = set(range(groups))
            if self.args.case in WORKGROUP_SELECTION:
                # Expected physical X, independently enumerated for both serials.
                selected = {
                    'grouped_sample_even': ({1}, {0}),
                    'grouped_sample_odd': ({0}, {1}),
                    'grouped_sample_empty': (set(), {1}),
                }[self.args.case][index]
            total = 0
            for row_index, row in enumerate(execution['rows']):
                group, wave = divmod(row_index, waves)
                assert (
                    row['serial'] == index + 1
                    and row['workgroup_x'] == group
                    and row['wave'] == wave
                )
                assert row['status'] == ROW_ENTERED | ROW_EXITED and row['loss'] == 0
                records = row['records']
                if group not in selected:
                    assert not records and not row['completions']
                    assert (
                        row['final_sequence']
                        == row['final_phase']
                        == row['sync_loss']
                        == 0
                    )
                    continue
                if fixture in ('grouped_disjoint', 'grouped_barrier', 'grouped_empty'):
                    assert len(records) == row['final_sequence'] == 2
                    for site, record in enumerate(records):
                        assert record['site'] == site and record['sequence'] == site + 1
                        assert record['offset'] == (
                            wave * 4
                            if site == 0 or fixture == 'grouped_disjoint'
                            else 0
                        )
                    if fixture != 'grouped_disjoint':
                        assert row['completions'][0]['commit'] == 0x43534243
                        assert (
                            row['completions'][0]['group'] == 0
                            and row['completions'][0]['occurrence'] == 1
                        )
                        assert (
                            row['completions'][0]['participants'] == waves
                            and row['completions'][0]['sequence'] == 1
                        )
                else:
                    expected = (
                        (wave < 2)
                        if fixture != 'grouped_isolation'
                        else (wave == (0 if group == 0 else 1))
                    )
                    assert len(records) == row['final_sequence'] == int(expected)
                    if records:
                        assert records[0]['site'] == (0 if wave == 0 else 1)
                        assert records[0]['offset'] == 0 and records[0]['sequence'] == 1
                for record in records:
                    assert record['commit'] == 0x43534143 and record['flags'] == 1
                    assert record['width'] == 4 and record['mask'] == 1
                    kind = decoded['sites'][record['site']]['access']
                    assert kind == (
                        1
                        if fixture == 'grouped_read_read' or record['site'] == 1
                        else 2
                    )
                total += len(records)
            assert total == (
                2 * len(selected) * waves
                if fixture in ('grouped_disjoint', 'grouped_barrier', 'grouped_empty')
                else groups if fixture == 'grouped_isolation' else 2 * groups
            )


def parse_target_arguments(parser, argv=None):
    parser.add_argument(
        '--address-groups-per-site', type=int, choices=(1, 2, 4, 8, 16, 32, 64)
    )
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--test-statistics', action='store_true')
    parser.add_argument('--amd-signals', action='store_true')
    parser.add_argument(
        '--target',
        default='gfx1100',
        choices=('gfx942', 'gfx950', 'gfx1100', 'gfx1201', 'gfx1250'),
    )
    parser.add_argument('--wave-size', type=int, choices=(32, 64), default=32)
    parser.add_argument(
        '--threads',
        type=int,
        help=(
            'threads per workgroup. tensor_pipeline_* requires one workgroup of three '
            'full waves, which is the default for those cases. Publication, atomic, '
            'Group-FLAT, and other LDS transfer cases default to two waves. '
            'Remaining cases default to 64 threads.'
        ),
    )
    parser.add_argument('--workgroups', type=int, default=1)
    parser.add_argument('--code-object-version', type=int, choices=(6,))
    parser.add_argument('--readelf', type=lambda value: Path(value).resolve())
    parser.add_argument(
        '--fixture-kind',
        choices=('named-assembly', 'assembly', 'hip'),
        default='named-assembly',
    )
    parser.add_argument('--launcher', type=lambda value: Path(value).resolve())
    parser.add_argument('--config', type=lambda value: Path(value).resolve())
    parser.add_argument('--require-agent', action='store_true')
    args = parser.parse_args(argv)
    if (args.address_groups_per_site or 4) > args.wave_size:
        parser.error('--address-groups-per-site must not exceed --wave-size')
    if args.case == 'publication_upper_exec' and (args.target, args.wave_size) != (
        'gfx1201',
        64,
    ):
        parser.error('publication_upper_exec requires --target gfx1201 --wave-size 64')
    two_waves = args.case in PUBLICATION_CASES or args.case.startswith(
        (
            'atomic_',
            'flat_',
            'direct_lds_',
            'async_to_lds_',
            'async_from_lds_',
            'tensor_load_',
            'tensor_store_',
        )
    )
    if args.case.startswith('tensor_pipeline_'):
        if args.threads is None:
            args.threads = 3 * args.wave_size
        if args.threads != 3 * args.wave_size or args.workgroups != 1:
            parser.error(f'{args.case} requires one workgroup of three full waves')
    if args.threads is None:
        args.threads = 2 * args.wave_size if two_waves else 64
    if two_waves and (args.threads != 2 * args.wave_size or args.workgroups != 1):
        parser.error(
            f'{args.case} requires one workgroup of two full waves '
            f'(--workgroups 1 --threads {2 * args.wave_size})'
        )
    return args


class HardwareUnavailable(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        'prepare',
        'runner',
        'inspect',
        'plugin',
        'fixtures',
        'source',
        'root',
    ):
        parser.add_argument(
            f'--{name}', type=lambda value: Path(value).resolve(), required=True
        )
    driver = Driver(parse_target_arguments(parser))
    status = 1
    try:
        driver.execute()
        status = 0
    except HardwareUnavailable:
        status = 77
        print(
            f'{driver.args.target}/ROCm unavailable; physical coverage skipped',
            file=sys.stderr,
        )
    except (
        AssertionError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        subprocess.SubprocessError,
    ) as error:
        status = 1
        print(str(error), file=sys.stderr)
    finally:
        (driver.directory / 'result.json').write_text(
            json.dumps(
                {
                    'status': status,
                    'case': driver.args.case,
                    'commands': driver.commands,
                    'identities': driver.inputs,
                },
                indent=2,
            )
            + '\n'
        )
        print(f'evidence: {driver.directory}')
    return status


if __name__ == '__main__':
    sys.exit(main())
