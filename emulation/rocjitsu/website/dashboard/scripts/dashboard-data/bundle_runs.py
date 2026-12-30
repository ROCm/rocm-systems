# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Publish indexed runs in bundles so a cold dashboard load makes fewer requests.

Each full group of RUNS_PER_BUNDLE consecutive entries, counted from the start
of the index's runFiles, becomes one bundle: a JSON array of those run files'
bytes in index order, named by the SHA-256 of its contents. Runs after the last
full group stay individual files until their group fills. The individual run
files stay published, so readers that ignore `bundles` are unaffected.

Usage: python bundle_runs.py <data-dir>
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

RUNS_PER_BUNDLE = 64
RUN_FILE = re.compile(
    r'^runs/(default-branch|side-branches)/[A-Za-z0-9][A-Za-z0-9._-]*\.json$'
)


def regular_file(path):
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f'Expected a regular publication file: {path}')
    return path


def bundle_content(data_dir, run_files):
    members = []
    for name in run_files:
        if not RUN_FILE.match(name):
            raise SystemExit(f'Invalid run filename: {name}')
        members.append(regular_file(data_dir / name).read_bytes().strip())
    return b'[\n' + b',\n'.join(members) + b'\n]\n'


def update_bundles(data_dir, runs_per_bundle=RUNS_PER_BUNDLE):
    bundle_dir = data_dir / 'bundles'
    runs_dir = data_dir / 'runs'
    for directory in (
        data_dir,
        bundle_dir,
        runs_dir,
        runs_dir / 'default-branch',
        runs_dir / 'side-branches',
    ):
        if directory.is_symlink():
            raise SystemExit(f'Publication path is a symbolic link: {directory}')
    index_file = regular_file(data_dir / 'index.json')
    index = json.loads(index_file.read_text())
    run_files = index['runFiles']
    bundles = []
    for start in range(0, len(run_files) - runs_per_bundle + 1, runs_per_bundle):
        content = bundle_content(data_dir, run_files[start : start + runs_per_bundle])
        name = f'bundles/{hashlib.sha256(content).hexdigest()}.json'
        path = data_dir / name
        if path.exists() or path.is_symlink():
            if regular_file(path).read_bytes() != content:
                raise SystemExit(f'Conflicting immutable bundle: {path}')
        else:
            bundle_dir.mkdir(exist_ok=True)
            with open(path, 'xb') as bundle:
                bundle.write(content)
        bundles.append({'file': name, 'runCount': runs_per_bundle})
    # Rewrite the index only when its bundles change, so a publication retry leaves it untouched.
    if index.get('bundles', []) != bundles:
        index['bundles'] = bundles
        with TemporaryDirectory(dir=data_dir, prefix='.index.bundles.') as temporary:
            updated_index = Path(temporary) / 'index.json'
            updated_index.write_text(json.dumps(index, indent=2) + '\n')
            os.replace(updated_index, index_file)
    return bundles


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    published = update_bundles(Path(sys.argv[1]))
    print(f'{len(published)} bundles of {RUNS_PER_BUNDLE} runs')
