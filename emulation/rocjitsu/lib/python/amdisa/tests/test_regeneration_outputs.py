# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
from pathlib import Path
import subprocess
import sys

import pytest

HELPER = Path(__file__).resolve().parents[4] / 'scripts' / 'amdisa-output.py'
ISA = Path('rocjitsu/isa/arch/amdgpu/generated')
DBT = Path('rocjitsu/code/dbt/generated')


def test_publish_formatted_outputs_and_remove_obsolete_shards(tmp_path):
    source, stage = tmp_path / 'source', tmp_path / 'stage'
    for directory in (ISA, DBT):
        (source / directory).mkdir(parents=True)
    unchanged = source / ISA / 'unchanged.cpp'
    unchanged.write_text('formatted')
    os.utime(unchanged, ns=(1234567890, 1234567890))
    changed = source / DBT / 'table.h'
    changed.write_text('old')
    stale = source / ISA / 'old_shard.cpp'
    stale.touch()

    def run(action):
        return subprocess.check_output([sys.executable, HELPER, action, source, stage])

    run('stage')
    (stage / ISA / unchanged.name).write_text('unformatted')
    (stage / DBT / changed.name).write_text('new')
    added = stage / ISA / 'new_shard.cpp'
    added.write_text('shard')
    (stage / ISA / stale.name).unlink()
    assert set(run('format').split(b'\0')[:-1]) == {
        os.fsencode(p)
        for p in (added, stage / DBT / changed.name, stage / ISA / unchanged.name)
    }
    (stage / ISA / unchanged.name).write_text('formatted')
    changed.write_text('concurrent edit')
    with pytest.raises(subprocess.CalledProcessError):
        run('publish')
    assert changed.read_text() == 'concurrent edit'
    assert stale.exists()

    changed.write_text('old')
    run('publish')
    assert unchanged.stat().st_mtime_ns == 1234567890
    assert changed.read_text() == 'new'
    assert (source / ISA / added.name).read_text() == 'shard'
    assert not stale.exists()
