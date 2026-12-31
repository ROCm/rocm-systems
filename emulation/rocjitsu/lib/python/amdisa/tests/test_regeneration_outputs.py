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
    subprocess.run(['git', 'init', '-q', source], check=True)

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


@pytest.mark.parametrize('indexed', [False, True])
def test_format_locally_modified_output(tmp_path, indexed):
    source, stage = tmp_path / 'source', tmp_path / 'stage'
    for directory in (ISA, DBT):
        (source / directory).mkdir(parents=True)
    name = ISA / 'decoder.cpp'

    def git(*args):
        subprocess.run(['git', *args], cwd=tmp_path, check=True)

    git('init', '-q')
    (source / name).write_text('formatted')
    git('add', 'source')
    git(
        '-c',
        'user.name=Test',
        '-c',
        'user.email=test@example.org',
        'commit',
        '-qm',
        'base',
    )
    (source / name).write_text('raw')
    if indexed:
        git('add', 'source')
    subprocess.check_call([sys.executable, HELPER, 'stage', source, stage])
    files = subprocess.check_output([sys.executable, HELPER, 'format', source, stage])
    assert files == os.fsencode(stage / name) + b'\0'


def test_concurrent_disjoint_publications(tmp_path):
    source = tmp_path / 'source'
    stages = [tmp_path / 'first', tmp_path / 'second']
    for directory in (ISA, DBT):
        (source / directory).mkdir(parents=True)
    for stage in stages:
        subprocess.check_call([sys.executable, HELPER, 'stage', source, stage])
        (stage / ISA / stage.name).touch()
    publishers = [
        subprocess.Popen([sys.executable, HELPER, 'publish', source, stage])
        for stage in stages
    ]
    assert sorted(p.wait(timeout=10) for p in publishers) == [0, 1]
    assert len(list((source / ISA).iterdir())) == 1
