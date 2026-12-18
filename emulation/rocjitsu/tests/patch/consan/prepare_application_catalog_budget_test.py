# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Require catalog preparation to stop when either image budget is exhausted."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    prepare, coordinator, fixtures, root = (
        Path(value).resolve() for value in sys.argv[1:]
    )
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='prepare-catalog-budget-', dir=root))
    print(f'evidence: {directory}', flush=True)
    cases = (
        ('wide', 'preparation entry inventory is empty or oversized'),
        ('dense', 'preparation metadata cannot be parsed'),
    )
    results = []
    for variant, diagnostic in cases:
        image = fixtures / f'multi-entry-catalog-{variant}.hsaco'
        output = directory / variant
        result = subprocess.run(
            [
                sys.executable,
                coordinator,
                '--prepare',
                prepare,
                '--target',
                'gfx1250',
                '--profile',
                'execution-trace',
                '--output',
                output,
                fixtures / 'multi-entry.hsaco',
                image,
            ],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        (directory / f'{variant}.stderr').write_text(result.stderr)
        results.append((image, output, diagnostic, result.returncode))

    for image, output, diagnostic, status in results:
        commands = json.loads((output / 'commands.json').read_text())
        rejected = commands[-1]
        assert Path(rejected['argv'][1]) == image, commands
        assert status == rejected['exit'] == 2, rejected
        assert (
            f'Preparation rejected input: {diagnostic}' in rejected['stderr']
        ), rejected
        assert not Path(rejected['argv'][3]).exists(), rejected
        assert not (output / 'application.bin').exists(), output
        assert not (output / 'application.json').exists(), output
        assert not (output / 'launch-environment.json').exists(), output


if __name__ == '__main__':
    main()
