# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check the runner's physical probe exit codes with a controlled HSA runtime."""

import os
import subprocess
import sys


def main():
    runner, *preloads = sys.argv[1:]
    runtime = os.pathsep.join(preloads)
    failures = []
    for scenario, target, expected in (
        ('match', 'gfx1250', 0),
        ('absent', 'gfx1100', 77),
        ('iterate', 'gfx1250', 3),
        ('after_match', 'gfx1250', 3),
        ('device', 'gfx1250', 3),
        ('isa', 'gfx1250', 3),
        ('length', 'gfx1250', 3),
        ('oversized', 'gfx1250', 3),
        ('name', 'gfx1250', 3),
        ('malformed', 'gfx1250', 3),
    ):
        result = subprocess.run(
            [runner, '--probe-target', target, '--uuid'],
            env=dict(os.environ, LD_PRELOAD=runtime, RJ_PROBE_SCENARIO=scenario),
            stdout=subprocess.PIPE,
            text=True,
            check=False,
        )
        output = 'GPU-0123456789abcdef\n' if expected == 0 else ''
        if (result.returncode, result.stdout) != (expected, output):
            failures.append(
                f'{scenario}: expected {expected} {output!r}, '
                f'got {result.returncode} {result.stdout!r}'
            )
    if failures:
        sys.exit('\n'.join(failures))


if __name__ == '__main__':
    main()
