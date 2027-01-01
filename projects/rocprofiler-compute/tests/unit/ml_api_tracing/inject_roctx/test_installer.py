# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for workload-time backend installation."""

import sys
import types

import pytest

from ml_api_tracing.inject_roctx import installer
from ml_api_tracing.inject_roctx.installer import install_global_wraps

BACKENDS_PACKAGE = "ml_api_tracing.inject_roctx.backends"


class WarningRecorder:
    """Stand in for console_warning: keep every complete argument tuple."""

    def __init__(self):
        self.warnings = []

    def __call__(self, *args):
        self.warnings.append(args)


def add_backend_module(monkeypatch, name, install):
    """Make backends.<name> importable as a module with the given install()."""
    module = types.ModuleType(f"{BACKENDS_PACKAGE}.{name}")
    module.install = install
    monkeypatch.setitem(sys.modules, module.__name__, module)


def fail_install():
    raise RuntimeError("boom")


@pytest.fixture
def captured_warnings(monkeypatch):
    """Capture complete installer warning arguments for each test."""
    recorder = WarningRecorder()
    monkeypatch.setattr(installer, "console_warning", recorder)
    monkeypatch.setattr(installer, "console_log", lambda *args: None)
    return recorder.warnings


@pytest.fixture
def roctx_loaded(monkeypatch):
    monkeypatch.setattr(installer.marker_ranges, "ensure_python_tier", lambda: True)


def test_install_global_wraps_empty_input_loads_nothing(monkeypatch, captured_warnings):
    loads = []
    monkeypatch.setattr(
        installer.marker_ranges, "ensure_python_tier", lambda: loads.append(True)
    )

    install_global_wraps([])

    assert loads == []


def test_install_global_wraps_installs_each_backend_once_in_order(
    monkeypatch, captured_warnings, roctx_loaded
):
    calls = []
    add_backend_module(monkeypatch, "alpha", lambda: calls.append("alpha"))
    add_backend_module(monkeypatch, "beta", lambda: calls.append("beta"))

    install_global_wraps(["alpha", "beta", "alpha"])

    assert calls == ["alpha", "beta"]


def test_install_global_wraps_continues_after_backend_failure(
    monkeypatch, captured_warnings, roctx_loaded
):
    calls = []
    add_backend_module(monkeypatch, "bad", fail_install)
    add_backend_module(monkeypatch, "good", lambda: calls.append("good"))

    install_global_wraps(["bad", "good"])

    assert calls == ["good"]
    assert captured_warnings == [
        ("inject_roctx", "backend 'bad' install failed; continuing: boom")
    ]


def test_install_global_wraps_warns_on_unknown_backend(captured_warnings, roctx_loaded):
    install_global_wraps(["does_not_exist_zzz"])

    assert len(captured_warnings) == 1
    assert "does_not_exist_zzz" in captured_warnings[0][1]


def test_install_global_wraps_skips_backends_without_roctx(
    monkeypatch, captured_warnings
):
    calls = []
    add_backend_module(monkeypatch, "alpha", lambda: calls.append("alpha"))
    monkeypatch.setattr(installer.marker_ranges, "ensure_python_tier", lambda: False)

    install_global_wraps(["alpha"])

    assert calls == []
    assert len(captured_warnings) == 1
    assert "ROCTX bindings not found" in captured_warnings[0][1]
