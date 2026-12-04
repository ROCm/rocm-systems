# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Publish formatted ISA output while keeping timestamps on identical files."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

OUTPUT_DIRS = (
    Path('rocjitsu/isa/arch/amdgpu/generated'),
    Path('rocjitsu/code/dbt/generated'),
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def contents(root):
    return {
        str(path.relative_to(root)): digest(path)
        for directory in OUTPUT_DIRS
        for path in (root / directory).rglob('*')
        if path.is_file()
    }


@contextmanager
def lock_source(source, mode):
    # Lock the stable directory inode without leaving a lock file in the checkout.
    fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, mode)
        yield
    finally:
        os.close(fd)


def modified_files(source):
    # Both the index and working tree can contain unformatted generator output.
    names = set()
    for options in ([], ['--cached']):
        paths = subprocess.check_output(
            [
                'git',
                'diff',
                *options,
                '--relative',
                '--name-only',
                '-z',
                '--',
                *OUTPUT_DIRS,
            ],
            cwd=source,
        )
        names.update(os.fsdecode(path) for path in paths.split(b'\0') if path)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'format', 'publish'))
    parser.add_argument('source', type=Path)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    manifest = args.stage / 'original-files.json'
    if args.action == 'stage':
        # Seed the private tree so the generator can remove obsolete source shards.
        with lock_source(args.source, fcntl.LOCK_SH):
            for directory in OUTPUT_DIRS:
                shutil.copytree(args.source / directory, args.stage / directory)
        manifest.write_text(json.dumps(contents(args.stage)))
        return

    before = json.loads(manifest.read_text())
    after = contents(args.stage)
    if args.action == 'format':
        modified = modified_files(args.source)
        for name, checksum in after.items():
            if name in modified or checksum != before.get(name):
                sys.stdout.buffer.write(os.fsencode(args.stage / name) + b'\0')
        return

    with lock_source(args.source, fcntl.LOCK_EX):
        # Validate even unchanged files to avoid combining disjoint regenerations.
        current = contents(args.source)
        changes = []
        for name in before.keys() | after.keys() | current.keys():
            if current.get(name) == after.get(name):
                continue
            if current.get(name) != before.get(name):
                raise SystemExit(
                    f'{args.source / name} changed during ISA regeneration'
                )
            changes.append(name)

        for name in changes:
            target = args.source / name
            if name in after:
                target.parent.mkdir(parents=True, exist_ok=True)
                (args.stage / name).replace(target)
            else:
                target.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
