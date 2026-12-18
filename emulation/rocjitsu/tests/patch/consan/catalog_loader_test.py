# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise explicit catalog admission through ROCr's HSA_TOOLS_LIB loader."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

HSA_PROBE = """
import ctypes
import sys

runtime = ctypes.CDLL(sys.argv[1])
status = runtime.hsa_init()
if status != 0:
    sys.exit(f'hsa_init failed with status {status}')
print('application reached after hsa_init', flush=True)
sys.exit(runtime.hsa_shut_down() != 0)
"""
INIT_MARKER = 'application reached after hsa_init'


def wire_path(path):
    encoded = str(path).encode('utf-8')
    return struct.pack('<I', len(encoded)) + encoded


def run(args):
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith('RJ_CONSAN_') and name != 'HSA_TOOLS_LIB'
    }
    producer = bytes.fromhex(
        subprocess.check_output(
            [args.prepare, '--producer-contract'],
            env=environment,
            text=True,
            timeout=15,
        )
    )
    with tempfile.TemporaryDirectory(prefix='consan-catalog-loader-') as temporary:
        directory = Path(temporary).resolve()
        artifact = directory / 'artifact'
        shutil.copytree(args.artifact, artifact)
        original = artifact / 'original.hsaco'
        shutil.copyfile(args.original, original)
        facts = json.loads((artifact / 'preparation.json').read_text())
        capture = directory / 'capture.bin'
        # Current catalog wire format for one Selected record.
        payload = (
            b'RJCSAPP0'
            + producer
            + struct.pack('<I', 1)
            + bytes.fromhex(facts['original_sha256'])
            + struct.pack('<QII', facts['original_bytes'], facts['target'], 1)
            + wire_path(artifact)
            + bytes.fromhex(facts['selection_profile'])
            + wire_path(capture)
        )
        catalog = directory / 'application.bin'
        valid_catalog = payload + hashlib.sha256(payload).digest()
        catalog.write_bytes(valid_catalog)
        active = environment | {
            'HSA_TOOLS_LIB': str(args.plugin),
            'RJ_CONSAN_APPLICATION_PROFILE': '1',
            'RJ_CONSAN_APPLICATION_CATALOG': str(catalog),
        }
        command = [*args.launcher, sys.executable, '-c', HSA_PROBE, args.runtime]

        def launch():
            return subprocess.run(
                command, env=active, capture_output=True, text=True, timeout=30
            )

        control = launch()
        assert control.returncode == 0 and INIT_MARKER in control.stdout, control
        assert '[consan]' not in control.stderr, control.stderr

        failures = []

        def expect_rejected(reason):
            result = launch()
            if (
                result.returncode != 1
                or INIT_MARKER in result.stdout
                or reason not in result.stderr
                or '[consan] application catalog installation failed'
                not in result.stderr
            ):
                failures.append(
                    f'{reason}: exit {result.returncode}\n{result.stdout}{result.stderr}'
                )

        catalog.write_bytes(valid_catalog[:-1] + bytes([valid_catalog[-1] ^ 1]))
        expect_rejected('application catalog checksum differs')

        catalog.write_bytes(valid_catalog)
        original.unlink()
        validation = subprocess.run(
            [args.prepare, '--validate-application-catalog', catalog],
            env=environment,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert (
            validation.returncode == 0 and validation.stdout.strip() == 'images=1'
        ), validation
        expect_rejected(f'missing or oversized artifact file: {original}')
        assert not failures, '\n'.join(failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepare', 'artifact', 'original', 'plugin', 'runtime'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('launcher', nargs=argparse.REMAINDER)
    run(parser.parse_args())
