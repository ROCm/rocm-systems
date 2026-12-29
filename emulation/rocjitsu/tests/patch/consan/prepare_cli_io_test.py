# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise bounded input and expected filesystem failures at the CLI boundary."""

import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile


def limit_child_output():
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    _, hard_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024, hard_limit))


def check_sampling_presets(prepare, fixture, directory):
    entry = 'lds_producer_consumer'
    cases = [
        ([f'--sampling-preset={name}'], wg, 0, cell, 0)
        for name, wg, cell in (
            ('low', 1024, 1024),
            ('default', 256, 256),
            ('high', 16, 16),
            ('HiGhEr', 1, 4),
            ('max', 1, 1),
        )
    ] + [
        ([], 256, 0, 256, 0),
        (['--workgroup-stride=1', '--cell-offset=255'], 1, 0, 256, 255),
        (['--cell-stride=1', '--workgroup-offset=255'], 256, 255, 1, 0),
        (['--runtime-offset=255'], 256, 255, 256, 255),
        (
            ['--workgroup-stride=8', '--cell-offset=3', '--sampling-preset=higher'],
            8,
            0,
            4,
            3,
        ),
        (
            ['--sampling-preset=high', '--workgroup-offset=9', '--cell-stride=2'],
            16,
            9,
            2,
            0,
        ),
        (['--runtime-offset=0', '--sampling-preset=higher'], 1, 0, 1, 0),
        (['--sampling-preset=high', '--runtime-offset=7'], 16, 7, 16, 7),
        (['--runtime-stride=8', '--sampling-preset=high'], 8, 0, 8, 0),
        (['--runtime-offset=2', '--runtime-stride=4', '--site-stride=2'], 4, 2, 4, 2),
        (['--sampling-preset=higher', '--address-groups-per-site=8'], 1, 0, 4, 0),
    ]
    for i, (options, wg, wg_offset, cell, cell_offset) in enumerate(cases):
        named = directory / f'named-{i}'
        explicit = directory / f'explicit-{i}'
        base = [prepare, fixture, 'gfx1100']
        named_result = subprocess.run(
            [*base, named, '--entry', entry, *options],
            check=True,
            capture_output=True,
            timeout=60,
        )
        selectors = [
            f'--workgroup-stride={wg}',
            f'--workgroup-offset={wg_offset}',
            f'--cell-stride={cell}',
            f'--cell-offset={cell_offset}',
            *(
                flag
                for flag in options
                if flag.startswith(('--site-', '--address-groups-per-site='))
            ),
        ]
        explicit_result = subprocess.run(
            [*base, entry, explicit, *selectors],
            check=True,
            capture_output=True,
            timeout=60,
        )
        assert named_result.stdout == explicit_result.stdout, options
        for filename in ('prepared.hsaco', 'facts.bin', 'ready'):
            assert (named / filename).read_bytes() == (
                explicit / filename
            ).read_bytes(), options


def check_quota_preparation_report(prepare, fixture, directory):
    entry = 'lds_producer_consumer'
    base = [prepare, fixture, 'gfx1100']
    quota4 = directory / 'report-quota4'
    quota8 = directory / 'report-quota8'
    selection_profiles = []
    for destination, command in (
        (quota4, [*base, entry, quota4, '--address-groups-per-site=4']),
        (quota8, [*base, quota8, '--address-groups-per-site=8']),
    ):
        result = subprocess.run(
            [*command, '--sampling-preset=max', '--require-all'],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        report = json.loads((destination / 'preparation.json').read_text())
        assert report['outcome'] == 'instrumented', report
        assert (
            report['inventory_entries'],
            report['requested'],
            report['instrumented'],
        ) == (
            1,
            1,
            1,
        ), report
        assert report['entries'][0]['entry'] == entry, report
        profile = report['selection_profile']
        assert (
            len(profile) == 64
            and f'selection_profile={profile}' in result.stdout.splitlines()
        )
        selection_profiles.append(profile)
    assert selection_profiles[0] != selection_profiles[1], selection_profiles


def main():
    prepare, fixture, root = (Path(value).resolve() for value in sys.argv[1:])
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='prepare-io-', dir=root))
    print(f'evidence: {directory}', flush=True)
    check_sampling_presets(prepare, fixture, directory)
    check_quota_preparation_report(prepare, fixture, directory)
    for quota in (1, 2):
        destination = directory / f'quota-{quota}'
        command = [
            prepare,
            fixture,
            'gfx1100',
            'lds_producer_consumer',
            destination,
            f'--address-groups-per-site={quota}',
        ]
        subprocess.run(command, check=True, capture_output=True, timeout=60)
        assert (destination / 'ready').exists(), command
    for name in ('distant-entry', 'dense-sites'):
        original = fixture.parent / 'targets/gfx1100/wave32' / f'native-{name}.hsaco'
        native = directory / (name + '-native')
        native_command = [
            str(prepare),
            str(original),
            'gfx1100',
            str(native),
            '--sampling-preset=max',
            '--entry',
            'lds_producer_consumer',
        ]
        native_result = subprocess.run(
            native_command, capture_output=True, text=True, timeout=60, check=False
        )
        native_record = {
            'command': native_command,
            'exit_status': native_result.returncode,
            'stdout': native_result.stdout,
            'stderr': native_result.stderr,
        }
        (directory / (name + '-native.json')).write_text(
            json.dumps(native_record, indent=2) + '\n'
        )
        assert native_result.returncode == 0, native_record
        report = json.loads((native / 'preparation.json').read_text())
        assert (
            report['outcome'] == 'native_only'
            and report['requested_coverage'] == 'not_performed'
        ), report
        assert (report['requested'], report['instrumented'], report['skipped']) == (
            1,
            0,
            1,
        ), report
        assert (
            report['entries'][0]['reason_code'] == 'unsupported_control_transfer_range'
        ), report
        assert (native / 'original.hsaco').read_bytes() == original.read_bytes()
        assert not any(
            (native / artifact).exists()
            for artifact in ('ready', 'facts.bin', 'prepared.hsaco')
        )
        destination = directory / name
        # This rejection control explicitly requires every requested entry;
        # best-effort capacity fallback is checked independently above.
        command = [
            str(prepare),
            str(original),
            'gfx1100',
            str(destination),
            '--sampling-preset=max',
            '--entry',
            'lds_producer_consumer',
            '--require-all',
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=60, check=False
        )
        record = dict(
            command=command, exit_status=result.returncode, stderr=result.stderr
        )
        (directory / f'{name}.json').write_text(json.dumps(record, indent=2) + '\n')
        assert result.returncode == 2, record
        assert 'branch' in result.stderr, record
        assert not destination.exists(), record
    empty = directory / 'empty.hsaco'
    empty.touch()
    oversized = directory / 'oversized.hsaco'
    with oversized.open('wb') as stream:
        stream.truncate(256 * 1024 * 1024 + 1)
    occupied = directory / 'occupied'
    occupied.mkdir()
    sentinel = occupied / 'sentinel'
    sentinel.write_bytes(b'preserve existing destination')
    parent_file = directory / 'parent-file'
    parent_file.touch()
    cases = [
        ('missing', directory / 'missing.hsaco', directory / 'missing-output', 2),
        ('empty', empty, directory / 'empty-output', 2),
        ('oversized', oversized, directory / 'oversized-output', 2),
        ('occupied', fixture, occupied, 3),
        ('parent-file', fixture, parent_file / 'artifact', 3),
        ('missing-parent', fixture, directory / 'absent-parent' / 'artifact', 3),
    ]
    for name, original, destination, expected in cases:
        command = [
            str(prepare),
            str(original),
            'gfx1100',
            'lds_producer_consumer',
            str(destination),
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=60, check=False
        )
        record = {
            'command': command,
            'exit_status': result.returncode,
            'stdout': result.stdout,
            'stderr': result.stderr,
            'ready_exists': (destination / 'ready').exists(),
        }
        (directory / f'{name}.json').write_text(json.dumps(record, indent=2) + '\n')
        assert result.returncode == expected, record
        assert result.stderr, record
        assert not (destination / 'ready').exists(), record
        if name != 'occupied':
            assert not destination.exists(), record
    for i, options in enumerate(
        (
            ['--sampling-preset='],
            ['--sampling-preset'],
            ['--sampling-preset=medium'],
            ['--sampling-preset=max', '--sampling-preset=max'],
            ['--runtime-offset'],
            ['--runtime-stride='],
            ['--runtime-stride=-1'],
            ['--runtime-stride=4294967296'],
            ['--runtime-stride=3'],
            ['--runtime-stride=2', '--runtime-offset=2'],
            ['--runtime-offset=1', '--sampling-preset=higher'],
            ['--sampling-preset=higher', '--cell-offset=4'],
            ['--runtime-offset=0', '--runtime-offset=0'],
            *(
                [coupled, independent]
                for coupled in ('--runtime-stride=1', '--runtime-offset=0')
                for independent in (
                    '--cell-stride=1',
                    '--cell-offset=0',
                    '--workgroup-stride=1',
                    '--workgroup-offset=0',
                )
            ),
            ['--cell-stride=0'],
            ['--cell-stride=3'],
            ['--cell-stride=33554432'],
            ['--cell-stride=2', '--cell-offset=2'],
            ['--cell-offset=-1'],
            ['--cell-stride=4294967296'],
            ['--cell-offset=1', '--cell-offset=1'],
            ['--workgroup-stride=0'],
            ['--workgroup-stride=3'],
            ['--workgroup-stride=33554432'],
            ['--workgroup-offset=256'],
            ['--workgroup-stride=2', '--workgroup-offset=2'],
            ['--workgroup-stride=2', '--workgroup-stride=2'],
            ['--site-stride=0'],
            ['--site-stride=2', '--site-offset=2'],
            ['--site-stride=-1'],
            ['--site-offset=-1'],
            ['--site-stride=4294967296'],
            ['--site-offset=4294967296'],
            ['--site-stride=2junk'],
            ['--profile', 'execution-trace', '--site-stride=1'],
            ['--profile', 'execution-trace', '--workgroup-stride=2'],
            ['--profile', 'execution-trace', '--workgroup-offset=0'],
            *[
                [f'--address-groups-per-site={value}']
                for value in ('0', '5', '64', '128', '-8', '8x', '', '4294967296')
            ],
            ['--address-groups-per-site=4', '--address-groups-per-site=8'],
        )
    ):
        destination = directory / f'invalid-selection-{i}'
        command = [
            str(prepare),
            str(fixture),
            'gfx1100',
            'lds_producer_consumer',
            str(destination),
            *options,
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 2 and not destination.exists(), (
            command,
            result.stderr,
        )
    trace_prepare = [prepare, fixture.with_name('multi-entry.hsaco'), 'gfx1250', 'mk_a']
    trace_profile = ['--profile', 'execution-trace']
    destination = directory / 'trace-default'
    result = subprocess.run(
        [*trace_prepare, destination, *trace_profile],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0 and (destination / 'ready').is_file(), result.stderr
    cell_diagnostic = 'Cell selection applies only to the LDS profile'
    preset_diagnostic = (
        'Sampling presets and runtime selection apply only to the LDS profile'
    )
    quota_diagnostic = 'Address groups per site apply only to the LDS profile'
    for option, diagnostic in (
        ('--cell-stride=1', cell_diagnostic),
        ('--cell-offset=0', cell_diagnostic),
        ('--sampling-preset=max', preset_diagnostic),
        ('--runtime-stride=1', preset_diagnostic),
        ('--runtime-offset=0', preset_diagnostic),
        ('--address-groups-per-site=4', quota_diagnostic),
        ('--address-groups-per-site=8', quota_diagnostic),
    ):
        destination = directory / f'trace-{option[2:]}'
        command = [*trace_prepare, destination, *trace_profile, option]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=60, check=False
        )
        assert result.returncode == 2 and not destination.exists(), (
            command,
            result.stderr,
        )
        assert diagnostic in result.stderr, (command, result.stderr)
    for target in ('gfx1150', 'GFX1100', ''):
        destination = directory / f'unknown-target-{target}'
        command = [
            str(prepare),
            str(fixture),
            target,
            'lds_producer_consumer',
            str(destination),
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=60, check=False
        )
        record = {
            'command': command,
            'exit_status': result.returncode,
            'stdout': result.stdout,
            'stderr': result.stderr,
        }
        (directory / f'unknown-target-{target}.json').write_text(
            json.dumps(record, indent=2) + '\n'
        )
        assert result.returncode == 2, record
        assert 'unsupported concrete native LDS target' in result.stderr, record
        assert not destination.exists(), record
    original_name = b'lds_producer_consumer'
    invalid_name = b'\xff' + original_name[1:]
    image = fixture.read_bytes()
    assert image.count(original_name) >= 3
    invalid = directory / 'invalid-entry.hsaco'
    invalid.write_bytes(image.replace(original_name, invalid_name))
    destination = directory / 'invalid-entry-output'
    command = [
        str(prepare),
        str(invalid),
        'gfx1100',
        os.fsdecode(invalid_name),
        str(destination),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=60, check=False
    )
    record = {
        'command': command,
        'exit_status': result.returncode,
        'stderr': result.stderr,
    }
    (directory / 'invalid-entry.json').write_text(json.dumps(record, indent=2) + '\n')
    assert result.returncode == 2, record
    assert 'entry name is not valid UTF-8 for JSON output' in result.stderr, record
    assert not destination.exists(), record
    for name, limited in (('normal-write', False), ('limited-write', True)):
        destination = directory / name
        command = [
            str(prepare),
            str(fixture),
            'gfx1100',
            'lds_producer_consumer',
            str(destination),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            preexec_fn=limit_child_output if limited else None,
        )
        files = (
            {child.name: child.stat().st_size for child in destination.iterdir()}
            if destination.exists()
            else {}
        )
        record = {
            'command': command,
            'exit_status': result.returncode,
            'stdout': result.stdout,
            'stderr': result.stderr,
            'files': files,
            'file_size_limit': 1024 if limited else None,
            'sigxfsz_ignored': limited,
        }
        (directory / f'{name}.json').write_text(json.dumps(record, indent=2) + '\n')
        assert destination.is_dir(), record
        if limited:
            assert result.returncode == 3, record
            assert 'Artifact write/close failed' in result.stderr, record
            assert files.get('prepared.hsaco') == 1024, record
            assert 'facts.bin' not in files and 'ready' not in files, record
        else:
            assert result.returncode == 0, record
            assert files.get('prepared.hsaco', 0) > 1024, record
            assert files.get('facts.bin', 0) > 0 and files.get('ready') == 16, record
    assert sentinel.read_bytes() == b'preserve existing destination'
    assert list(occupied.iterdir()) == [sentinel]
    print(
        f'{len(cases)} I/O failure cases plus 3 unknown targets and 2 write controls; ready only on success'
    )


if __name__ == '__main__':
    main()
