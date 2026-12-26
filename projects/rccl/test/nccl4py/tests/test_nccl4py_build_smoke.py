# *************************************************************************
#  * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#  *
#  * See LICENSE.txt for license information
#  ************************************************************************
"""Build and runtime smoke tests for the nccl4py uv/CMake build path.

These validate the NCCL 2.29.7 "Added CMake for NCCL4Py build" feature as
adopted by RCCL: the ``BUILD_NCCL4PY`` CMake option and the ``nccl4py``
target (backed by ``uv build``) produce an importable wheel, and the
CPU-only pytest modules under ``bindings/nccl4py/tests`` pass against it.
GPU-backed modules are included as optional cases; each self-skips
without enough HIP devices, and is then reported as skipped here.
"""

import importlib.util
import os
import re
import subprocess
import sys

import pytest

CPU_SMOKE_TESTS = (
    "tests/test_rocm_extensions.py",
    "tests/test_version_and_codegen.py",
    "tests/test_comm_properties_facade.py",
    "tests/test_nvls_host_mode_config.py",
    "tests/test_gin_custom_peers.py",
    "tests/test_encryption.py",
    "tests/test_bindings_version.py",
    "tests/test_version_check.py",
    "tests/test_struct_buffer_semantics.py",
    "tests/test_flydsl_abi_check.py",
    "tests/test_flydsl_b128_lowering.py",
    "tests/test_flydsl_bitcode_select.py",
    "tests/test_flydsl_bitcode_slim.py",
    "tests/test_flydsl_ir_export_lists.py",
    "tests/test_flydsl_ops_bind.py",
    "tests/test_flydsl_armed.py",
)

GPU_SMOKE_TESTS = (
    "tests/test_shim_surface.py",
    "tests/test_group_window.py",
    "tests/test_window_flags.py",
    "tests/test_coll_config.py",
    "tests/test_comm_config.py",
    "tests/test_bindings_version.py",
    "tests/test_flydsl_coop.py",
    "tests/test_flydsl_ir_fixes.py",
    "tests/test_flydsl_peer_pointer.py",
)


def _skip_reason(log):
    """Why the module's pytest run in ``log`` passed no test, or None if one passed."""
    with open(log) as fh:
        text = fh.read()
    if re.search(r"\b\d+ passed\b", text):
        return None
    reasons = re.findall(r"^SKIPPED \[\d+\] (.*)$", text, re.MULTILINE)
    return "; ".join(dict.fromkeys(reasons)) or "no test ran"


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """A fresh copy of conftest.py's module, run in ``tmp_path`` with a clean environment."""
    for var in ("RCCL_DEVICE_BC", "ROCM_PATH", "NCCL4PY_EXTRA_PACKAGES", "NCCL4PY_VENV"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RCCL_BUILD", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def load():
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conftest.py")
        spec = importlib.util.spec_from_file_location("nccl4py_harness_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.mark.nccl4py
@pytest.mark.nccl4py_cpu
def test_runtime_env_passes_the_bitcode_and_rocm_path(harness, tmp_path, monkeypatch):
    """The modules get the build's bitcode, if built, unless the caller names another."""
    env = harness()._runtime_env()
    assert env["ROCM_PATH"] == "/opt/rocm"
    assert "RCCL_DEVICE_BC" not in env, "no bitcode was built"

    bitcode = tmp_path / "lib" / "librccl_device.bc"
    bitcode.parent.mkdir()
    bitcode.touch()
    assert harness()._runtime_env()["RCCL_DEVICE_BC"] == str(bitcode)
    monkeypatch.setenv("RCCL_DEVICE_BC", "/other/librccl_device.bc")
    assert harness()._runtime_env()["RCCL_DEVICE_BC"] == "/other/librccl_device.bc"


@pytest.mark.nccl4py
@pytest.mark.nccl4py_cpu
def test_extra_packages_reach_the_venv(harness, monkeypatch):
    """$NCCL4PY_EXTRA_PACKAGES is installed in the wheel's venv, with pip."""
    monkeypatch.setenv("NCCL4PY_EXTRA_PACKAGES", "torch==2.11.0 flydsl")
    module = harness()
    commands = []

    def run_logged(args, *_, **__):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(module, "_run_logged", run_logged)
    module._uv_env_python("nccl.whl")
    assert commands[-1] == [os.path.join(module.NCCL4PY_VENV, "bin", "python"),
                            "-m", "pip", "install", "torch==2.11.0", "flydsl"]


@pytest.mark.nccl4py
@pytest.mark.nccl4py_cpu
@pytest.mark.parametrize("body,passed", [
    ("import pytest\npytest.importorskip('no_such_module')\n", False),   # exit 5
    ("import pytest\n@pytest.mark.skip(reason='no GPU')\ndef test_a(): pass\n", False),   # exit 0
    ("import pytest\n@pytest.mark.skip\ndef test_a(): pass\ndef test_b(): pass\n", True),
], ids=["import_skip", "all_skipped", "one_passed"])
def test_skip_reason(body, passed, tmp_path):
    """A module that passed no test is told apart from one that did."""
    (tmp_path / "test_module.py").write_text(body)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "--color=no", "-p", "no:cacheprovider",
         "test_module.py"],
        cwd=tmp_path, capture_output=True, universal_newlines=True, timeout=120)
    assert proc.returncode in (0, 5), proc.stdout
    log = tmp_path / "module.log"
    log.write_text(proc.stdout)
    reason = _skip_reason(log)
    assert (reason is None) == passed, reason
    if not passed:
        assert "no_such_module" in reason or "no GPU" in reason


@pytest.mark.nccl4py
@pytest.mark.nccl4py_cpu
def test_cmake_target_builds_wheel(nccl4py_wheel):
    """The uv/CMake nccl4py target produced a wheel artifact."""
    assert nccl4py_wheel.endswith(".whl"), nccl4py_wheel
    assert os.path.isfile(nccl4py_wheel), nccl4py_wheel
    assert os.path.getsize(nccl4py_wheel) > 0, nccl4py_wheel


@pytest.mark.nccl4py
@pytest.mark.nccl4py_cpu
def test_import_nccl_bindings(nccl4py_env):
    """The wheel installed into the uv env exposes an importable nccl.bindings."""
    proc = subprocess.run(
        [nccl4py_env, "-c", "import nccl.bindings"],
        capture_output=True,
        universal_newlines=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.nccl4py
@pytest.mark.nccl4py_cpu
@pytest.mark.parametrize(
    "relative_test_path",
    CPU_SMOKE_TESTS,
    ids=[p.split("/")[-1] for p in CPU_SMOKE_TESTS],
)
def test_cpu_smoke_modules(relative_test_path, run_nccl4py_pytest):
    """Run CPU-only nccl4py smoke modules against the uv/CMake-built wheel."""
    log_name = relative_test_path.replace("/", "_").replace(".py", ".log")
    proc, log = run_nccl4py_pytest(relative_test_path, log_name)
    assert proc.returncode == 0, f"{relative_test_path} failed, see {log}"


@pytest.mark.nccl4py
@pytest.mark.nccl4py_gpu
@pytest.mark.parametrize(
    "relative_test_path",
    GPU_SMOKE_TESTS,
    ids=[p.split("/")[-1] for p in GPU_SMOKE_TESTS],
)
def test_gpu_smoke_modules(relative_test_path, run_nccl4py_pytest):
    """Run optional GPU-backed modules (each skips without enough HIP devices).

    A module that ran nothing is a skip here, not a pass, with its reasons.
    """
    log_name = relative_test_path.replace("/", "_").replace(".py", ".log")
    proc, log = run_nccl4py_pytest(relative_test_path, log_name)
    # Exit 0 means pass or skip-all; 5 is pytest's "no tests collected", when
    # the module bails at import time on CPU-only hosts or without torch.
    assert proc.returncode in (0, 5), f"{relative_test_path} failed, see {log}"
    reason = _skip_reason(log)
    if reason is not None:
        pytest.skip(f"{relative_test_path}: {reason}")
