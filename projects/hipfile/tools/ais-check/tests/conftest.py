# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""
Shared test fixtures for the ais-check suite.

The tool ships as an executable named ``ais-check`` (no ``.py`` extension and a
hyphen), so it cannot be imported with a normal ``import`` statement. This shim
loads it from source as a module named ``ais_check`` and exposes it as a
session-scoped fixture.
"""

import importlib.util
import os
import subprocess
from importlib.machinery import SourceFileLoader

import pytest

_SCRIPT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ais-check")


def _load_ais_check():
    # The script has no .py extension, so spec_from_file_location can't infer a
    # loader; supply a source loader explicitly.
    loader = SourceFileLoader("ais_check", _SCRIPT_PATH)
    spec = importlib.util.spec_from_loader("ais_check", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


# Each fixture's function name differs from the fixture name, so a fixture that
# requests another one by name doesn't shadow a module-level function.
@pytest.fixture(scope="session", name="ais_check")
def ais_check_fixture():
    """The ais-check script loaded as an importable module."""
    return _load_ais_check()


@pytest.fixture(name="patch_run")
def patch_run_fixture(monkeypatch, ais_check):
    """
    A setter that replaces subprocess.run with a fake that raises `exc`, or
    otherwise returns `stdout` and `returncode`. The fake fails the test if the
    caller didn't pass ais-check's subprocess timeout.
    """

    def configure(*, stdout="", returncode=0, exc=None):
        def fake_run(args, **kwargs):
            assert kwargs["timeout"] == ais_check.SUBPROCESS_TIMEOUT
            if exc is not None:
                raise exc
            return subprocess.CompletedProcess(args, returncode, stdout)

        monkeypatch.setattr(ais_check.subprocess, "run", fake_run)

    return configure
