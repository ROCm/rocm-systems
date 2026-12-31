# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Bundling of published runs for the dashboard's cold load."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bundle_runs import update_bundles  # noqa: E402


def publish(data_dir, count):
    run_files = [f'runs/side-branches/run-{number}.json' for number in range(count)]
    for number, name in enumerate(run_files):
        (data_dir / name).parent.mkdir(parents=True, exist_ok=True)
        # Byte-exact embedding keeps each run's original numeric tokens.
        (data_dir / name).write_text(f'{{\n  "id": {number},\n  "value": 1.50e-9\n}}\n')
    index = {'generatedAt': '2026-01-01T00:00:00Z', 'runFiles': run_files}
    (data_dir / 'index.json').write_text(json.dumps(index, indent=2) + '\n')
    return run_files


def test_bundles_full_groups_in_index_order_and_leaves_the_rest(tmp_path):
    run_files = publish(tmp_path, 7)
    bundles = update_bundles(tmp_path, runs_per_bundle=3)
    assert [bundle['runCount'] for bundle in bundles] == [3, 3]
    index = json.loads((tmp_path / 'index.json').read_text())
    assert index['runFiles'] == run_files
    assert index['bundles'] == bundles
    for position, bundle in enumerate(bundles):
        content = (tmp_path / bundle['file']).read_bytes()
        assert bundle['file'] == f'bundles/{hashlib.sha256(content).hexdigest()}.json'
        members = run_files[3 * position : 3 * position + 3]
        assert (
            content
            == b'[\n'
            + b',\n'.join((tmp_path / name).read_bytes().strip() for name in members)
            + b'\n]\n'
        )
        assert [run['id'] for run in json.loads(content)] == [
            3 * position,
            3 * position + 1,
            3 * position + 2,
        ]


def test_repeating_bundling_leaves_publication_unchanged(tmp_path):
    publish(tmp_path, 4)
    update_bundles(tmp_path, runs_per_bundle=3)
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    update_bundles(tmp_path, runs_per_bundle=3)
    assert {
        path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()
    } == before


def test_fewer_runs_than_a_bundle_leave_the_index_untouched(tmp_path):
    publish(tmp_path, 2)
    before = (tmp_path / 'index.json').read_bytes()
    assert update_bundles(tmp_path, runs_per_bundle=3) == []
    assert (tmp_path / 'index.json').read_bytes() == before
    assert not (tmp_path / 'bundles').exists()


def test_refuses_to_replace_a_conflicting_bundle(tmp_path):
    publish(tmp_path, 3)
    [bundle] = update_bundles(tmp_path, runs_per_bundle=3)
    (tmp_path / bundle['file']).write_text('[]\n')
    with pytest.raises(SystemExit, match='Conflicting immutable bundle'):
        update_bundles(tmp_path, runs_per_bundle=3)


def test_refuses_a_linked_run_file(tmp_path):
    run_files = publish(tmp_path, 3)
    outside = tmp_path / 'outside.json'
    outside.write_text('{}\n')
    (tmp_path / run_files[1]).unlink()
    (tmp_path / run_files[1]).symlink_to(outside)
    with pytest.raises(SystemExit, match='regular publication file'):
        update_bundles(tmp_path, runs_per_bundle=3)


@pytest.mark.parametrize('directory', ['runs', 'runs/side-branches'])
def test_refuses_a_linked_run_directory(tmp_path, directory):
    data_dir = tmp_path / 'data'
    publish(data_dir, 3)
    linked_path = data_dir / directory
    outside = tmp_path / 'outside'
    linked_path.rename(outside)
    linked_path.symlink_to(outside, target_is_directory=True)
    before = (data_dir / 'index.json').read_bytes()
    with pytest.raises(SystemExit, match='symbolic link'):
        update_bundles(data_dir, runs_per_bundle=3)
    assert (data_dir / 'index.json').read_bytes() == before
    assert not (data_dir / 'bundles').exists()


def test_index_rewrite_leaves_preexisting_temporary_path_alone(tmp_path):
    data_dir = tmp_path / 'data'
    publish(data_dir, 3)
    outside = tmp_path / 'outside.json'
    outside.write_text('{}\n')
    old_temporary = data_dir / '.index.bundles.tmp'
    old_temporary.symlink_to(outside)
    [bundle] = update_bundles(data_dir, runs_per_bundle=3)
    assert outside.read_text() == '{}\n'
    assert old_temporary.is_symlink()
    assert json.loads((data_dir / 'index.json').read_text())['bundles'] == [bundle]
