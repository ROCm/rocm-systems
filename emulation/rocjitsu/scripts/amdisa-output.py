# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Publish formatted ISA output while keeping timestamps on identical files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'format', 'publish'))
    parser.add_argument('source', type=Path)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    manifest = args.stage / 'original-files.json'
    if args.action == 'stage':
        # Seed the private tree so the generator can remove obsolete source shards.
        for directory in OUTPUT_DIRS:
            shutil.copytree(args.source / directory, args.stage / directory)
        manifest.write_text(json.dumps(contents(args.stage)))
        return

    before = json.loads(manifest.read_text())
    after = contents(args.stage)
    if args.action == 'format':
        for name, checksum in after.items():
            if checksum != before.get(name):
                sys.stdout.buffer.write(os.fsencode(args.stage / name) + b'\0')
        return

    changes = [
        name
        for name in before.keys() | after.keys()
        if before.get(name) != after.get(name)
    ]
    for name in changes:
        target = args.source / name
        current = digest(target) if target.is_file() else None
        if current not in (before.get(name), after.get(name)):
            raise SystemExit(f'{target} changed during ISA regeneration')
    for name in changes:
        target = args.source / name
        if name in after:
            target.parent.mkdir(parents=True, exist_ok=True)
            (args.stage / name).replace(target)
        else:
            target.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
