# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Publication-only gate: run with CANDIDATE_FILE after workflow enrichment."""

import json
import math
import os
from pathlib import Path

import pytest


@pytest.fixture(scope='module')
def candidate():
    filename = os.environ.get('CANDIDATE_FILE')
    if not filename:
        pytest.skip('CANDIDATE_FILE is supplied by the publication workflow')
    return json.loads(Path(filename).read_text())


@pytest.mark.parametrize(
    'field',
    [
        'publication.id',
        'publication.source.branch',
        'publication.source.message',
        'publication.trigger',
        'publication.machine_label',
        'publication.workflow_commit_sha',
        'publication.tensile_commit_sha',
        'provenance.rocjitsu.rocjitsu_commit_sha',
        'provenance.rocjitsu.rocjitsu_commit_timestamp',
    ],
)
def test_required_publication_field(candidate, field):
    value = candidate
    for key in field.split('.'):
        assert isinstance(value, dict) and key in value, f'{field} is required'
        value = value[key]
    assert (
        isinstance(value, str) and value.strip()
    ), f'{field} must be a nonempty string (not null)'


def test_optional_build_time(candidate):
    publication = candidate['publication']
    if 'build_time' not in publication:
        return
    build = publication['build_time']
    assert isinstance(build, dict)
    for field in ('recipe', 'clang_version', 'cmake_version', 'ninja_version'):
        assert isinstance(build.get(field), str) and build[field].strip(), field
    jobs = build.get('parallel_jobs')
    assert type(jobs) is int and jobs > 0
    seconds = build.get('seconds')
    assert type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0
