# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""
Shared test fixtures for the util scripts.

The scripts' file names use hyphens, so they can't be imported with a normal
``import`` statement. ``importlib.import_module()`` takes any name, and
pytest.ini puts the util directory on the path for it.
"""

import importlib

import pytest


@pytest.fixture(scope="session", name="assemble")
def assemble_fixture():
    """The assemble-changelog.py script loaded as a module."""
    return importlib.import_module("assemble-changelog")


@pytest.fixture(scope="session", name="release")
def release_fixture():
    """The hipfile-release.py script loaded as a module."""
    return importlib.import_module("hipfile-release")
