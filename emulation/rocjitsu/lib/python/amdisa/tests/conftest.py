# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Source-tree headers used by standalone C++ consumers of generated instructions."""

import os
from pathlib import Path

import pytest


@pytest.fixture
def rocjitsu_source_root() -> Path:
    return Path(__file__).resolve().parents[4]


@pytest.fixture
def rocjitsu_include_roots(rocjitsu_source_root: Path) -> tuple[Path, ...]:
    lib = rocjitsu_source_root / 'lib'
    runtime = Path(
        os.environ.get(
            'RJ_RUNTIME_API_HEADERS_SOURCE_DIR',
            rocjitsu_source_root.parents[1] / 'runtimes/api-headers',
        )
    )
    return (
        lib / 'rocjitsu/src',
        lib / 'rocjitsu/include',
        runtime.resolve() / 'include',
        *(
            lib / name / 'include'
            for name in ('arith', 'array', 'cpu', 'util', 'simdojo')
        ),
    )
