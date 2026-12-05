# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Source configuration selection for the recorded counter replay."""

from pathlib import Path

import pytest

from replay import load_definitions


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--sdk-counter-config",
        default=str(
            Path(__file__).parents[2] / "source/share/rocprofiler-sdk/config.yaml"
        ),
    )


@pytest.fixture(scope="module")
def config_file(request: pytest.FixtureRequest) -> Path:
    return Path(request.config.getoption("--sdk-counter-config"))


@pytest.fixture(scope="module")
def definitions(config_file: Path):
    return load_definitions(config_file, "gfx1100")
